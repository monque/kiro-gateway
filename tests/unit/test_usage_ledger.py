# -*- coding: utf-8 -*-

"""
Unit tests for the token usage ledger (kiro.usage_ledger).

Covers: record building, JSONL appending, disabled mode, I/O failure
resilience, reading/summarizing, and edge cases. All file operations
are isolated in tmp_path.
"""

import json
from datetime import datetime

import pytest

from kiro import config
from kiro.usage_ledger import (
    API_ANTHROPIC,
    API_OPENAI,
    SOURCE_ESTIMATED,
    SOURCE_SUBTRACTION,
    SOURCE_TIKTOKEN,
    _build_record,
    get_record_credits,
    read_ledger,
    record_usage,
    summarize_records,
)


@pytest.fixture
def ledger_file(tmp_path):
    """Ledger path isolated in a temporary directory."""
    return tmp_path / "ledger" / "usage_ledger.jsonl"


@pytest.fixture
def enabled_config(monkeypatch, ledger_file):
    """Point the ledger config at the temporary file with ledger enabled."""
    monkeypatch.setattr(config, "USAGE_LEDGER_ENABLED", True)
    monkeypatch.setattr(config, "USAGE_LEDGER_FILE", str(ledger_file))


class TestBuildRecord:
    """Tests for _build_record."""

    def test_build_record_contains_all_base_fields(self):
        """
        What it does: Builds a record with all base fields.
        Purpose: Ensure every documented field is present with correct value.
        """
        record = _build_record(
            api=API_OPENAI,
            streaming=True,
            model="claude-sonnet-4.5",
            account="/tmp/creds.json",
            input_tokens=100,
            output_tokens=50,
            input_token_source=SOURCE_SUBTRACTION,
            stop_reason="stop",
        )

        assert record["api"] == "openai"
        assert record["streaming"] is True
        assert record["model"] == "claude-sonnet-4.5"
        assert record["account"] == "/tmp/creds.json"
        assert record["input_tokens"] == 100
        assert record["output_tokens"] == 50
        assert record["total_tokens"] == 150
        assert record["input_token_source"] == "subtraction"
        assert record["stop_reason"] == "stop"

    def test_build_record_timestamp_is_parseable_iso_utc(self):
        """
        What it does: Verifies the timestamp parses as ISO 8601 with timezone.
        Purpose: Ledger timestamps must be machine-readable for auditing.
        """
        record = _build_record(
            api=API_ANTHROPIC, streaming=False, model="m", account="a",
            input_tokens=1, output_tokens=1,
            input_token_source=SOURCE_ESTIMATED, stop_reason="end_turn",
        )

        parsed = datetime.fromisoformat(record["timestamp"])
        assert parsed.tzinfo is not None

    def test_build_record_merges_extra_usage_fields(self):
        """
        What it does: Merges extra_usage into the record.
        Purpose: Cache tokens and credits must appear in the ledger line.
        """
        record = _build_record(
            api=API_ANTHROPIC, streaming=True, model="m", account="a",
            input_tokens=10, output_tokens=5,
            input_token_source=SOURCE_ESTIMATED, stop_reason="end_turn",
            extra_usage={
                "cache_read_input_tokens": 7,
                "cache_creation_input_tokens": 3,
                "credits_used": 0.42,
            },
        )

        assert record["cache_read_input_tokens"] == 7
        assert record["cache_creation_input_tokens"] == 3
        assert record["credits_used"] == 0.42

    def test_build_record_skips_none_extra_values(self):
        """
        What it does: Omits extra_usage entries whose value is None.
        Purpose: Keep ledger lines free of noise; absent upstream data
        must not be recorded as null.
        """
        record = _build_record(
            api=API_OPENAI, streaming=False, model="m", account="a",
            input_tokens=1, output_tokens=1,
            input_token_source=SOURCE_TIKTOKEN, stop_reason="stop",
            extra_usage={"credits_used": None, "cache_read_input_tokens": 4},
        )

        assert "credits_used" not in record
        assert record["cache_read_input_tokens"] == 4

    def test_build_record_zero_tokens_are_kept(self):
        """
        What it does: Builds a record with zero token counts.
        Purpose: Zero consumption (e.g. empty response) is valid data and
        must not be dropped or turned into None.
        """
        record = _build_record(
            api=API_OPENAI, streaming=True, model="m", account="a",
            input_tokens=0, output_tokens=0,
            input_token_source=SOURCE_ESTIMATED, stop_reason="stop",
        )

        assert record["input_tokens"] == 0
        assert record["output_tokens"] == 0
        assert record["total_tokens"] == 0

    def test_build_record_is_json_serializable(self):
        """
        What it does: Serializes the record to JSON without errors.
        Purpose: Every record must be writable as a single JSONL line.
        """
        record = _build_record(
            api=API_ANTHROPIC, streaming=True, model="модель", account="аккаунт",
            input_tokens=1, output_tokens=2,
            input_token_source=SOURCE_ESTIMATED, stop_reason="end_turn",
            extra_usage={"credits_used": 1.5},
        )

        line = json.dumps(record, ensure_ascii=False)
        assert json.loads(line) == record


class TestClientSessionFields:
    """Tests for client session attribution in ledger records."""

    def test_build_record_includes_client_session_fields(self):
        """
        What it does: Builds a record with a client session ID and source.
        Purpose: Future analysis must be able to separate real client sessions
                 from content-fingerprint groups.
        """
        record = _build_record(
            api=API_OPENAI,
            streaming=True,
            model="claude-sonnet-4.5",
            account="acct",
            input_tokens=100,
            output_tokens=10,
            input_token_source=SOURCE_SUBTRACTION,
            stop_reason="stop",
            conversation_id="abc123",
            client_session_id="session-42",
            conversation_id_source="header:x-session-id",
        )

        assert record["conversation_id"] == "abc123"
        assert record["client_session_id"] == "session-42"
        assert record["conversation_id_source"] == "header:x-session-id"

    def test_build_record_omits_client_session_fields_when_absent(self):
        """
        What it does: Builds a record without client session data.
        Purpose: Fingerprint-only records must not get empty fields.
        """
        record = _build_record(
            api=API_ANTHROPIC,
            streaming=False,
            model="claude-sonnet-4.5",
            account="acct",
            input_tokens=100,
            output_tokens=10,
            input_token_source=SOURCE_TIKTOKEN,
            stop_reason="end_turn",
            conversation_id="abc123",
            conversation_id_source="fingerprint",
        )

        assert "client_session_id" not in record
        assert record["conversation_id_source"] == "fingerprint"

    def test_record_usage_persists_client_session_fields(
        self, enabled_config, ledger_file
    ):
        """
        What it does: Writes a record and reads it back.
        Purpose: The fields must survive JSONL serialization.
        """
        record_usage(
            api=API_OPENAI,
            streaming=True,
            model="claude-sonnet-4.5",
            account="acct",
            input_tokens=100,
            output_tokens=10,
            input_token_source=SOURCE_SUBTRACTION,
            stop_reason="stop",
            conversation_id="abc123",
            client_session_id="session-42",
            conversation_id_source="body:session_id",
        )

        record = read_ledger(ledger_file)[0]
        assert record["client_session_id"] == "session-42"
        assert record["conversation_id_source"] == "body:session_id"


class TestRecordUsageSuccess:
    """Tests for successful record_usage calls."""

    def test_record_usage_writes_single_jsonl_line(self, enabled_config, ledger_file):
        """
        What it does: Records one request and reads the file back.
        Purpose: The ledger must contain exactly one valid JSON line.
        """
        result = record_usage(
            api=API_OPENAI,
            streaming=True,
            model="claude-sonnet-4.5",
            account="/tmp/creds.json",
            input_tokens=120,
            output_tokens=80,
            input_token_source=SOURCE_SUBTRACTION,
            stop_reason="stop",
        )

        assert result is True
        content = ledger_file.read_text(encoding="utf-8")
        lines = [line for line in content.splitlines() if line]
        assert len(lines) == 1

        record = json.loads(lines[0])
        assert record["model"] == "claude-sonnet-4.5"
        assert record["streaming"] is True
        assert record["total_tokens"] == 200

    def test_record_usage_appends_without_truncating(self, enabled_config, ledger_file):
        """
        What it does: Records two requests sequentially.
        Purpose: Ledger is append-only; old lines must survive.
        """
        for i in range(2):
            record_usage(
                api=API_ANTHROPIC if i else API_OPENAI,
                streaming=bool(i),
                model=f"model-{i}",
                account="acct",
                input_tokens=i,
                output_tokens=i * 10,
                input_token_source=SOURCE_ESTIMATED,
                stop_reason="end_turn",
            )

        records = read_ledger(ledger_file)
        assert len(records) == 2
        assert records[0]["model"] == "model-0"
        assert records[1]["model"] == "model-1"

    def test_record_usage_creates_parent_directories(self, enabled_config, ledger_file):
        """
        What it does: Records into a path whose parent does not exist yet.
        Purpose: Custom USAGE_LEDGER_FILE with nested dirs must work.
        """
        assert not ledger_file.parent.exists()

        result = record_usage(
            api=API_OPENAI, streaming=False, model="m", account="a",
            input_tokens=1, output_tokens=1,
            input_token_source=SOURCE_ESTIMATED, stop_reason="stop",
        )

        assert result is True
        assert ledger_file.exists()

    def test_record_usage_preserves_existing_file_content(self, enabled_config, ledger_file):
        """
        What it does: Pre-creates the ledger with one line, then records.
        Purpose: A pre-existing ledger (e.g. from previous run) must be
        appended to, not overwritten.
        """
        ledger_file.parent.mkdir(parents=True)
        existing = {"timestamp": "2026-01-01T00:00:00+00:00", "model": "old"}
        ledger_file.write_text(json.dumps(existing) + "\n", encoding="utf-8")

        record_usage(
            api=API_OPENAI, streaming=True, model="new", account="a",
            input_tokens=5, output_tokens=5,
            input_token_source=SOURCE_ESTIMATED, stop_reason="stop",
        )

        records = read_ledger(ledger_file)
        assert len(records) == 2
        assert records[0]["model"] == "old"
        assert records[1]["model"] == "new"

    def test_record_usage_explicit_path_overrides_config(
        self, monkeypatch, tmp_path, ledger_file
    ):
        """
        What it does: Records with an explicit ledger_file argument while
        config points elsewhere.
        Purpose: The explicit path argument must win (used by tests and
        tooling).
        """
        monkeypatch.setattr(config, "USAGE_LEDGER_ENABLED", True)
        monkeypatch.setattr(config, "USAGE_LEDGER_FILE", str(tmp_path / "other.jsonl"))
        explicit = tmp_path / "explicit.jsonl"

        record_usage(
            api=API_OPENAI, streaming=True, model="m", account="a",
            input_tokens=1, output_tokens=1,
            input_token_source=SOURCE_ESTIMATED, stop_reason="stop",
            ledger_file=explicit,
        )

        assert explicit.exists()
        assert not (tmp_path / "other.jsonl").exists()


class TestRecordUsageDisabled:
    """Tests for the disabled ledger mode."""

    def test_record_usage_disabled_writes_nothing(self, monkeypatch, ledger_file):
        """
        What it does: Calls record_usage with USAGE_LEDGER_ENABLED=False.
        Purpose: Disabled ledger must not create files and must report False.
        """
        monkeypatch.setattr(config, "USAGE_LEDGER_ENABLED", False)
        monkeypatch.setattr(config, "USAGE_LEDGER_FILE", str(ledger_file))

        result = record_usage(
            api=API_OPENAI, streaming=True, model="m", account="a",
            input_tokens=1, output_tokens=1,
            input_token_source=SOURCE_ESTIMATED, stop_reason="stop",
        )

        assert result is False
        assert not ledger_file.exists()

    def test_record_usage_disabled_checked_before_explicit_path(
        self, monkeypatch, tmp_path
    ):
        """
        What it does: Disables the ledger but passes an explicit path.
        Purpose: The enabled flag is the master switch; explicit path must
        not bypass it.
        """
        monkeypatch.setattr(config, "USAGE_LEDGER_ENABLED", False)
        explicit = tmp_path / "explicit.jsonl"

        result = record_usage(
            api=API_ANTHROPIC, streaming=False, model="m", account="a",
            input_tokens=1, output_tokens=1,
            input_token_source=SOURCE_ESTIMATED, stop_reason="end_turn",
            ledger_file=explicit,
        )

        assert result is False
        assert not explicit.exists()


class TestRecordUsageErrors:
    """Tests for I/O failure resilience: ledger must never raise."""

    def test_record_usage_unwritable_directory_does_not_raise(self, monkeypatch, tmp_path):
        """
        What it does: Points the ledger at a path inside a read-only directory.
        Purpose: Write failures must be swallowed (return False), never
        propagated into request serving.
        """
        monkeypatch.setattr(config, "USAGE_LEDGER_ENABLED", True)
        target_dir = tmp_path / "readonly"
        target_dir.mkdir()
        target_dir.chmod(0o500)  # Remove write permission

        try:
            result = record_usage(
                api=API_OPENAI, streaming=True, model="m", account="a",
                input_tokens=1, output_tokens=1,
                input_token_source=SOURCE_ESTIMATED, stop_reason="stop",
                ledger_file=target_dir / "usage.jsonl",
            )
            assert result is False
        finally:
            target_dir.chmod(0o700)  # Restore for cleanup

    @pytest.mark.skipif(
        hasattr(__import__("os"), "geteuid") and __import__("os").geteuid() == 0,
        reason="running as root ignores permission bits",
    )
    def test_record_usage_path_is_a_directory_does_not_raise(
        self, monkeypatch, tmp_path
    ):
        """
        What it does: Points the ledger at an existing directory path.
        Purpose: OSError (IsADirectoryError) must be swallowed.
        """
        monkeypatch.setattr(config, "USAGE_LEDGER_ENABLED", True)
        target_dir = tmp_path / "iam_a_dir"
        target_dir.mkdir()

        result = record_usage(
            api=API_OPENAI, streaming=True, model="m", account="a",
            input_tokens=1, output_tokens=1,
            input_token_source=SOURCE_ESTIMATED, stop_reason="stop",
            ledger_file=target_dir,
        )

        assert result is False

    def test_record_usage_survives_disappeared_parent(
        self, monkeypatch, tmp_path
    ):
        """
        What it does: Deletes the parent directory between mkdir and write.
        Purpose: Races with external cleanup must not crash serving.
        """
        import unittest.mock as mock

        monkeypatch.setattr(config, "USAGE_LEDGER_ENABLED", True)
        target = tmp_path / "gone" / "usage.jsonl"

        real_open = open

        def open_that_fails_after_mkdir(*args, **kwargs):
            import os
            if os.fspath(args[0]) == str(target):
                raise OSError("directory vanished")
            return real_open(*args, **kwargs)

        with mock.patch("builtins.open", side_effect=open_that_fails_after_mkdir):
            result = record_usage(
                api=API_ANTHROPIC, streaming=True, model="m", account="a",
                input_tokens=1, output_tokens=1,
                input_token_source=SOURCE_ESTIMATED, stop_reason="end_turn",
                ledger_file=target,
            )

        assert result is False


class TestReadLedger:
    """Tests for read_ledger."""

    def test_read_ledger_missing_file_returns_empty_list(self, tmp_path):
        """
        What it does: Reads a non-existent ledger.
        Purpose: Missing ledger is a normal state (no requests yet).
        """
        assert read_ledger(tmp_path / "nope.jsonl") == []

    def test_read_ledger_skips_corrupted_lines(self, ledger_file):
        """
        What it does: Writes one valid, one corrupted, one blank, one valid line.
        Purpose: Partial corruption must not prevent reading the rest.
        """
        ledger_file.parent.mkdir(parents=True)
        valid = json.dumps({"model": "ok-1", "input_tokens": 1, "output_tokens": 1})
        ledger_file.write_text(
            valid + "\n" + "{corrupted!!!\n" + "\n" + valid.replace("ok-1", "ok-2") + "\n",
            encoding="utf-8",
        )

        records = read_ledger(ledger_file)

        assert [r["model"] for r in records] == ["ok-1", "ok-2"]

    def test_read_ledger_unreadable_file_returns_empty_list(self, monkeypatch, tmp_path):
        """
        What it does: Makes open() raise OSError while reading.
        Purpose: Read failures must degrade to an empty result, not raise.
        """
        import unittest.mock as mock

        target = tmp_path / "usage.jsonl"
        target.write_text("{}", encoding="utf-8")

        with mock.patch("builtins.open", side_effect=OSError("disk error")):
            records = read_ledger(target)

        assert records == []

    def test_read_ledger_uses_config_path_when_no_override(
        self, monkeypatch, ledger_file
    ):
        """
        What it does: Reads via config.USAGE_LEDGER_FILE without explicit path.
        Purpose: Default auditing path must come from config.
        """
        monkeypatch.setattr(config, "USAGE_LEDGER_FILE", str(ledger_file))
        ledger_file.parent.mkdir(parents=True)
        ledger_file.write_text(
            json.dumps({"model": "from-config"}) + "\n", encoding="utf-8"
        )

        records = read_ledger()

        assert len(records) == 1
        assert records[0]["model"] == "from-config"


class TestSummarizeRecords:
    """Tests for summarize_records."""

    def test_summarize_empty_records(self):
        """
        What it does: Summarizes an empty record list.
        Purpose: Fresh ledger must yield zeroed summary without errors.
        """
        summary = summarize_records([])

        assert summary["total_requests"] == 0
        assert summary["total_tokens"] == 0
        assert summary["models"] == {}

    def test_summarize_aggregates_per_model(self):
        """
        What it does: Summarizes records for two models with different counts.
        Purpose: Auditing needs correct per-model totals.
        """
        records = [
            {"model": "claude-sonnet-4.5", "input_tokens": 100, "output_tokens": 50},
            {"model": "claude-sonnet-4.5", "input_tokens": 200, "output_tokens": 100},
            {"model": "glm-5", "input_tokens": 10, "output_tokens": 5},
        ]

        summary = summarize_records(records)

        assert summary["total_requests"] == 3
        assert summary["total_input_tokens"] == 310
        assert summary["total_output_tokens"] == 155
        assert summary["total_tokens"] == 465

        sonnet = summary["models"]["claude-sonnet-4.5"]
        assert sonnet["requests"] == 2
        assert sonnet["total_tokens"] == 450

        glm = summary["models"]["glm-5"]
        assert glm["requests"] == 1
        assert glm["total_tokens"] == 15

    def test_summarize_handles_missing_and_none_fields(self):
        """
        What it does: Summarizes records with missing/None token fields.
        Purpose: Manually edited or older ledger lines must not crash the
        summary.
        """
        records = [
            {"model": "x"},
            {"model": "y", "input_tokens": None, "output_tokens": None},
            {"input_tokens": 5, "output_tokens": 5},  # no model at all
        ]

        summary = summarize_records(records)

        assert summary["total_requests"] == 3
        assert summary["total_tokens"] == 10
        assert summary["models"]["x"]["requests"] == 1
        assert summary["models"]["y"]["requests"] == 1
        assert summary["models"]["unknown"]["requests"] == 1


class TestConcurrency:
    """Tests for concurrent append safety."""

    def test_many_threads_append_all_lines(self, enabled_config, ledger_file):
        """
        What it does: Appends 50 records from 50 threads concurrently.
        Purpose: The threading.Lock must serialize appends so no record
        is lost or interleaved.
        """
        import threading

        def write_one(i: int) -> None:
            record_usage(
                api=API_OPENAI, streaming=True, model=f"m-{i}", account="a",
                input_tokens=i, output_tokens=i,
                input_token_source=SOURCE_ESTIMATED, stop_reason="stop",
            )

        threads = [threading.Thread(target=write_one, args=(i,)) for i in range(50)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        records = read_ledger(ledger_file)
        assert len(records) == 50
        models = {r["model"] for r in records}
        assert len(models) == 50


class TestCreditFields:
    """Tests for detailed per-request credit accounting."""

    def test_build_record_adds_credits_block_and_ratios(self):
        """
        What it does: Builds a record with upstream credit metering.
        Purpose: Credits, unit, events and efficiency ratios must be stored.
        """
        record = _build_record(
            api=API_OPENAI,
            streaming=True,
            model="claude-opus-5.5",
            account="acct",
            input_tokens=2000,
            output_tokens=500,
            input_token_source=SOURCE_SUBTRACTION,
            stop_reason="tool_calls",
            credits_used=0.5,
            credits_unit="credit",
            credits_events=1,
        )

        assert record["credits_used"] == 0.5
        assert record["credits"]["used"] == 0.5
        assert record["credits"]["unit"] == "credit"
        assert record["credits"]["events"] == 1
        assert record["credits"]["source"] == "upstream_metering"
        assert record["credits"]["per_1k_input"] == 0.25
        assert record["credits"]["per_1k_output"] == 1.0
        assert record["credits"]["per_1k_total"] == 0.2

    def test_build_record_preserves_metering_breakdown(self):
        """
        What it does: Stores per-event metering values.
        Purpose: Multiple metering frames must remain auditable.
        """
        breakdown = [
            {"unit": "credit", "credits": 0.1},
            {"unit": "credit", "credits": 0.2},
        ]
        record = _build_record(
            api=API_ANTHROPIC,
            streaming=False,
            model="m",
            account="a",
            input_tokens=10,
            output_tokens=5,
            input_token_source=SOURCE_ESTIMATED,
            stop_reason="end_turn",
            credits_used=0.3,
            credits_unit="credit",
            credits_events=2,
            credits_breakdown=breakdown,
        )

        assert record["credits"]["breakdown"] == breakdown

    def test_build_record_zero_credits_is_recorded(self):
        """
        What it does: Records an explicitly metered zero-credit request.
        Purpose: Zero is different from "no metering data available".
        """
        record = _build_record(
            api=API_OPENAI,
            streaming=True,
            model="m",
            account="a",
            input_tokens=10,
            output_tokens=5,
            input_token_source=SOURCE_SUBTRACTION,
            stop_reason="stop",
            credits_used=0.0,
            credits_events=1,
        )

        assert "credits" in record
        assert record["credits"]["used"] == 0.0
        assert "per_1k_output" in record["credits"]

    def test_build_record_omits_credits_when_not_metered(self):
        """
        What it does: Builds a record without metering data.
        Purpose: Older/unsupported upstreams must not produce fake credits.
        """
        record = _build_record(
            api=API_OPENAI,
            streaming=True,
            model="m",
            account="a",
            input_tokens=10,
            output_tokens=5,
            input_token_source=SOURCE_SUBTRACTION,
            stop_reason="stop",
        )

        assert "credits" not in record
        assert "credits_used" not in record

    def test_build_record_skips_ratios_when_token_base_is_zero(self):
        """
        What it does: Builds a record with zero tokens but metered credits.
        Purpose: Derived ratios must not divide by zero.
        """
        record = _build_record(
            api=API_OPENAI,
            streaming=True,
            model="m",
            account="a",
            input_tokens=0,
            output_tokens=0,
            input_token_source=SOURCE_SUBTRACTION,
            stop_reason="stop",
            credits_used=0.01,
            credits_events=1,
        )

        assert "per_1k_input" not in record["credits"]
        assert "per_1k_output" not in record["credits"]
        assert "per_1k_total" not in record["credits"]

    def test_build_record_includes_session_and_context_fields(self):
        """
        What it does: Builds a record with all diagnostic fields.
        Purpose: Conversations, upstream model and context usage are needed
        to explain credit consumption later.
        """
        record = _build_record(
            api=API_ANTHROPIC,
            streaming=True,
            model="claude-opus-5.5",
            upstream_model="claude-opus-5.5",
            account="a",
            input_tokens=100,
            output_tokens=20,
            input_token_source=SOURCE_SUBTRACTION,
            stop_reason="end_turn",
            conversation_id="conv-123",
            request_id="msg-456",
            status="refused",
            duration_ms=1234,
            thinking_tokens=7,
            context_usage_percentage=9.1234567,
            context_window=200000,
        )

        assert record["conversation_id"] == "conv-123"
        assert record["upstream_model"] == "claude-opus-5.5"
        assert record["request_id"] == "msg-456"
        assert record["status"] == "refused"
        assert record["duration_ms"] == 1234
        assert record["thinking_tokens"] == 7
        assert record["context_usage_percentage"] == 9.123457
        assert record["context_window"] == 200000

    def test_build_record_defaults_status_to_completed(self):
        """
        What it does: Builds a record without an explicit status.
        Purpose: Normal completions should be explicitly labelled.
        """
        record = _build_record(
            api=API_OPENAI,
            streaming=True,
            model="m",
            account="a",
            input_tokens=1,
            output_tokens=1,
            input_token_source=SOURCE_TIKTOKEN,
            stop_reason="stop",
        )

        assert record["status"] == "completed"

    def test_record_usage_persists_credit_fields(self, enabled_config, ledger_file):
        """
        What it does: Appends a metered record and reads it back.
        Purpose: The detailed credit data must survive JSONL serialization.
        """
        assert record_usage(
            api=API_OPENAI,
            streaming=True,
            model="claude-sonnet-4.6",
            account="acct",
            input_tokens=1000,
            output_tokens=100,
            input_token_source=SOURCE_SUBTRACTION,
            stop_reason="stop",
            conversation_id="conv-1",
            upstream_model="claude-sonnet-4.6",
            request_id="chatcmpl-1",
            status="completed",
            duration_ms=500,
            thinking_tokens=10,
            context_usage_percentage=1.5,
            context_window=200000,
            credits_used=0.25,
            credits_unit="credit",
            credits_events=1,
            credits_breakdown=[{"unit": "credit", "credits": 0.25}],
            ledger_file=ledger_file,
        )

        records = read_ledger(ledger_file)
        assert len(records) == 1
        record = records[0]
        assert record["credits"]["used"] == 0.25
        assert record["credits_used"] == 0.25
        assert record["conversation_id"] == "conv-1"
        assert record["credits"]["breakdown"][0]["credits"] == 0.25

    def test_get_record_credits_prefers_detailed_block(self):
        """
        What it does: Reads credits from a record with both shapes.
        Purpose: The detailed block is authoritative when present.
        """
        record = {
            "credits": {"used": 0.75},
            "credits_used": 0.5,
        }

        assert get_record_credits(record) == 0.75

    def test_get_record_credits_falls_back_to_flat_alias(self):
        """
        What it does: Reads credits from an older flat record.
        Purpose: Backward compatibility with pre-detail ledgers.
        """
        assert get_record_credits({"credits_used": 0.5}) == 0.5

    def test_get_record_credits_handles_missing_and_invalid_values(self):
        """
        What it does: Reads credits from missing/invalid records.
        Purpose: Manually edited ledgers must not crash reports.
        """
        assert get_record_credits({}) is None
        assert get_record_credits({"credits": {}}) is None
        assert get_record_credits({"credits": {"used": "bad"}}) is None
        assert get_record_credits({"credits_used": object()}) is None


class TestSummarizeCredits:
    """Tests for credit aggregation in summarize_records."""

    def test_summarize_accumulates_credits_by_model(self):
        """
        What it does: Aggregates credits for two models.
        Purpose: Per-model credit totals drive optimization decisions.
        """
        records = [
            {"model": "a", "credits": {"used": 0.1}, "input_tokens": 10, "output_tokens": 5},
            {"model": "a", "credits": {"used": 0.2}, "input_tokens": 20, "output_tokens": 10},
            {"model": "b", "credits_used": 0.3, "input_tokens": 30, "output_tokens": 15},
        ]

        summary = summarize_records(records)

        assert summary["total_credits"] == 0.6
        assert summary["requests_with_credits"] == 3
        assert summary["models"]["a"]["credits"] == 0.30000000000000004
        assert summary["models"]["b"]["credits"] == 0.3

    def test_summarize_tracks_requests_without_credits(self):
        """
        What it does: Aggregates a mix of metered and unmetered records.
        Purpose: Missing credits must be visible, not treated as zero-cost.
        """
        records = [
            {"model": "a", "credits": {"used": 0.1}},
            {"model": "a"},
        ]

        summary = summarize_records(records)

        assert summary["total_requests"] == 2
        assert summary["requests_with_credits"] == 1
        assert summary["models"]["a"]["requests"] == 2
        assert summary["models"]["a"]["requests_with_credits"] == 1

    def test_summarize_groups_by_day_conversation_and_status(self):
        """
        What it does: Aggregates credits into day/conversation/status buckets.
        Purpose: These dimensions explain when and where credits were spent.
        """
        records = [
            {
                "timestamp": "2026-11-25T01:00:00+00:00",
                "model": "a",
                "conversation_id": "conv-1",
                "status": "completed",
                "credits": {"used": 0.1},
                "output_tokens": 10,
            },
            {
                "timestamp": "2026-11-25T02:00:00+00:00",
                "model": "a",
                "conversation_id": "conv-1",
                "status": "refused",
                "credits": {"used": 0.2},
                "output_tokens": 0,
            },
            {
                "timestamp": "2026-11-26T03:00:00+00:00",
                "model": "a",
                "conversation_id": "conv-2",
                "status": "completed",
                "credits": {"used": 0.3},
                "output_tokens": 30,
            },
        ]

        summary = summarize_records(records)

        assert summary["by_day"]["2026-11-25"]["credits"] == 0.30000000000000004
        assert summary["by_day"]["2026-11-26"]["credits"] == 0.3
        assert summary["by_conversation"]["conv-1"]["credits"] == 0.30000000000000004
        assert summary["by_conversation"]["conv-2"]["credits"] == 0.3
        assert summary["by_status"]["completed"]["credits"] == 0.4
        assert summary["by_status"]["refused"]["credits"] == 0.2

    def test_summarize_handles_missing_timestamp_and_conversation(self):
        """
        What it does: Aggregates records without timestamp/conversation.
        Purpose: Older ledger lines must land in an "unknown" bucket.
        """
        summary = summarize_records([{"model": "a", "credits": {"used": 0.1}}])

        assert summary["by_day"]["unknown"]["credits"] == 0.1
        assert summary["by_conversation"]["unknown"]["credits"] == 0.1
