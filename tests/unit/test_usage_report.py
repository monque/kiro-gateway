# -*- coding: utf-8 -*-

"""
Unit tests for kiro.usage_report.

Tests for:
- build_report() aggregation and filtering
- render_text() output
- main() CLI behavior
"""

import json

import pytest

from kiro.usage_report import build_report, main, render_text


def _record(
    timestamp="2026-11-25T01:00:00+00:00",
    model="claude-opus-5.5",
    conversation_id="conv-1",
    status="completed",
    input_tokens=100,
    output_tokens=10,
    thinking_tokens=0,
    credits=0.1,
):
    """Build a compact ledger record for report tests."""
    record = {
        "timestamp": timestamp,
        "api": "openai",
        "streaming": True,
        "model": model,
        "account": "acct",
        "conversation_id": conversation_id,
        "status": status,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "thinking_tokens": thinking_tokens,
        "total_tokens": input_tokens + output_tokens,
    }
    if credits is not None:
        record["credits"] = {"used": credits}
    return record


class TestBuildReport:
    """Tests for credit report aggregation."""

    def test_groups_by_day_with_credit_totals(self):
        """
        What it does: Aggregates two days of records.
        Purpose: Daily credit totals are the primary optimization view.
        """
        records = [
            _record(timestamp="2026-11-25T01:00:00+00:00", credits=0.1),
            _record(timestamp="2026-11-25T02:00:00+00:00", credits=0.2),
            _record(timestamp="2026-11-26T03:00:00+00:00", credits=0.3),
        ]

        report = build_report(records, group_by="day")

        assert report["totals"]["requests"] == 3
        assert report["totals"]["credits"] == pytest.approx(0.6)
        assert report["groups"][0]["key"] == "2026-11-25"
        assert report["groups"][0]["credits"] == pytest.approx(0.30000000000000004)
        assert report["groups"][1]["key"] == "2026-11-26"
        assert report["groups"][1]["credits"] == pytest.approx(0.3)

    def test_groups_by_model_sorted_by_credits_desc(self):
        """
        What it does: Aggregates by model.
        Purpose: The most expensive model should be visible first.
        """
        records = [
            _record(model="cheap", credits=0.1),
            _record(model="expensive", credits=0.9),
            _record(model="expensive", credits=0.1),
        ]

        report = build_report(records, group_by="model")

        assert [group["key"] for group in report["groups"]] == ["expensive", "cheap"]
        assert report["groups"][0]["credits"] == pytest.approx(1.0)

    def test_computes_per_request_and_per_1k_output_metrics(self):
        """
        What it does: Verifies derived efficiency metrics.
        Purpose: Credits per request/output token guide model choices.
        """
        records = [
            _record(input_tokens=1000, output_tokens=100, credits=0.5),
            _record(input_tokens=1000, output_tokens=300, credits=1.5),
        ]

        report = build_report(records, group_by="day")
        totals = report["totals"]

        assert totals["credits_per_request"] == pytest.approx(1.0)
        assert totals["credits_per_1k_input"] == pytest.approx(1.0)
        assert totals["credits_per_1k_output"] == pytest.approx(5.0)
        assert totals["credits_per_1k_total"] == pytest.approx(2.0 / 2400 * 1000)

    def test_filters_by_since_and_until_dates(self):
        """
        What it does: Filters records with date bounds.
        Purpose: Users need to inspect a specific week.
        """
        records = [
            _record(timestamp="2026-11-18T23:59:59+00:00", credits=1.0),
            _record(timestamp="2026-11-19T00:00:00+00:00", credits=2.0),
            _record(timestamp="2026-11-26T12:00:00+00:00", credits=3.0),
            _record(timestamp="2026-11-27T00:00:00+00:00", credits=4.0),
        ]

        report = build_report(
            records, group_by="day", since="2026-11-19", until="2026-11-26"
        )

        assert report["totals"]["requests"] == 2
        assert report["totals"]["credits"] == pytest.approx(5.0)
        assert [group["key"] for group in report["groups"]] == [
            "2026-11-19",
            "2026-11-26",
        ]

    def test_top_limits_groups_after_sorting(self):
        """
        What it does: Limits the number of conversation groups.
        Purpose: Conversation reports can be very large.
        """
        records = [
            _record(conversation_id=f"conv-{i}", credits=float(i))
            for i in range(1, 6)
        ]

        report = build_report(records, group_by="conversation", top=2)

        assert len(report["groups"]) == 2
        assert [group["key"] for group in report["groups"]] == ["conv-5", "conv-4"]

    def test_groups_by_client_session(self):
        """
        What it does: Aggregates records by client-provided session ID.
        Purpose: Client IDs are the reliable session dimension when present.
        """
        first = _record(credits=0.1)
        first["client_session_id"] = "s1"
        second = _record(credits=0.2)
        second["client_session_id"] = "s2"
        third = _record(credits=0.3)
        third["client_session_id"] = "s1"

        report = build_report([first, second, third], group_by="client_session")

        totals = {group["key"]: group["credits"] for group in report["groups"]}
        assert totals["s1"] == pytest.approx(0.4)
        assert totals["s2"] == pytest.approx(0.2)

    def test_groups_by_conversation_source(self):
        """
        What it does: Aggregates records by conversation ID source.
        Purpose: Makes fingerprint fallbacks visible in cost reports.
        """
        first = _record(credits=0.1)
        first["conversation_id_source"] = "header:x-session-id"
        second = _record(credits=0.2)
        second["conversation_id_source"] = "fingerprint"

        report = build_report([first, second], group_by="conversation_source")

        totals = {group["key"]: group["credits"] for group in report["groups"]}
        assert totals["header:x-session-id"] == pytest.approx(0.1)
        assert totals["fingerprint"] == pytest.approx(0.2)

    def test_handles_records_without_credits(self):
        """
        What it does: Aggregates records missing credits.
        Purpose: Missing metering must not be treated as zero consumption.
        """
        records = [
            _record(credits=None),
            _record(credits=0.5),
        ]

        report = build_report(records, group_by="day")

        assert report["totals"]["requests"] == 2
        assert report["totals"]["requests_with_credits"] == 1
        assert report["totals"]["credits"] == pytest.approx(0.5)

    def test_groups_by_status(self):
        """
        What it does: Groups by request status.
        Purpose: Refused/error requests can explain hidden consumption.
        """
        records = [
            _record(status="completed", credits=0.1),
            _record(status="refused", credits=0.2),
        ]

        report = build_report(records, group_by="status")

        assert {group["key"] for group in report["groups"]} == {"completed", "refused"}
        assert report["totals"]["status_counts"] == {"completed": 1, "refused": 1}

    def test_rejects_unknown_group_by(self):
        """
        What it does: Calls build_report with an unsupported dimension.
        Purpose: Fail fast with an actionable error.
        """
        with pytest.raises(ValueError, match="Unsupported group_by"):
            build_report([], group_by="nope")


class TestRenderText:
    """Tests for the text renderer."""

    def test_render_includes_totals_and_groups(self):
        """
        What it does: Renders a small report.
        Purpose: The CLI output must be readable and contain key figures.
        """
        report = build_report([_record(credits=0.123456)], group_by="day")

        text = render_text(report)

        assert "Kiro Gateway credit usage report" in text
        assert "Group by: day" in text
        assert "Credits: 0.123456" in text
        assert "2026-11-25" in text


class TestMain:
    """Tests for the CLI entry point."""

    def test_main_json_outputs_report(self, tmp_path, capsys):
        """
        What it does: Runs the CLI with --json against a temp ledger.
        Purpose: Machine-readable output is needed for dashboards.
        """
        ledger = tmp_path / "usage_ledger.jsonl"
        ledger.write_text(
            json.dumps(_record(credits=0.25)) + "\n",
            encoding="utf-8",
        )

        exit_code = main(["--ledger", str(ledger), "--json"])

        assert exit_code == 0
        output = json.loads(capsys.readouterr().out)
        assert output["totals"]["credits"] == pytest.approx(0.25)

    def test_main_text_output(self, tmp_path, capsys):
        """
        What it does: Runs the CLI with default text output.
        Purpose: Verify the human-readable path works end to end.
        """
        ledger = tmp_path / "usage_ledger.jsonl"
        ledger.write_text(
            json.dumps(_record(credits=0.5)) + "\n",
            encoding="utf-8",
        )

        exit_code = main(["--ledger", str(ledger), "--group-by", "model"])

        assert exit_code == 0
        output = capsys.readouterr().out
        assert "Group by: model" in output
        assert "claude-opus-5.5" in output
