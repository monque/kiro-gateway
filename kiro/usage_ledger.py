# -*- coding: utf-8 -*-

# Kiro Gateway
# https://github.com/jwadow/kiro-gateway
# Copyright (C) 2025 Jwadow
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program. If not, see <https://www.gnu.org/licenses/>.

"""
Token usage ledger.

Append-only JSONL log recording token consumption for every completed
model request. One JSON object per line, covering both API surfaces
(OpenAI and Anthropic) and both modes (streaming and non-streaming).

Ledger record fields:
- timestamp: UTC ISO 8601 timestamp of when the request completed
- api: API surface ("openai" or "anthropic")
- streaming: Whether the request was served in streaming mode
- model: Model name as reported to the client
- upstream_model: Model ID actually sent to Kiro (optional)
- account: Credential source identifier (matches Account.id in state.json)
- conversation_id: Stable conversation/session identifier (optional)
- client_session_id: Raw client-provided session ID (optional)
- conversation_id_source: "fingerprint", "header:<name>" or "body:<key>"
- request_id: Gateway response ID (optional)
- status: Outcome ("completed", "refused", "error", "client_disconnected")
- input_tokens: Prompt tokens (from upstream context usage when available)
- output_tokens: Completion tokens (tiktoken count of generated content)
- thinking_tokens: Visible reasoning/thinking tokens (optional)
- total_tokens: input_tokens + output_tokens
- input_token_source: How input tokens were determined
  ("subtraction" = derived from Kiro context_usage percentage,
   "tiktoken" = local estimate fallback)
- stop_reason: Final stop/finish reason (end_turn/stop, tool_use/tool_calls, max_tokens/length)
- duration_ms: Wall-clock request duration (optional)
- context_usage_percentage / context_window: Kiro context usage data (optional)
- cache_read_input_tokens / cache_creation_input_tokens: Upstream prompt cache fields (optional)
- credits: Detailed upstream metering block:
  {"used", "unit", "events", "source", "per_1k_input",
   "per_1k_output", "per_1k_total", "breakdown"}
- credits.per_1k_input: Observable prompt-cache proxy. Kiro does not report
  cache-hit token counts, but a falling credits-per-1K-input value across
  turns of the same conversation implies the prefix cache is being used.
- credits_used: Flat backward-compatible alias of credits.used

Design notes:
- Ledger failures must NEVER break request serving: all I/O errors are
  logged and swallowed.
- File is opened in append mode per record: each completed request is
  immediately durable, and the ledger survives crashes without buffering.
- A threading.Lock (not asyncio.Lock) guards the append: request serving is
  single-threaded async, but the lock also protects against any future
  thread-based callers without binding to a specific event loop.
- Kiro API does not report token usage directly; numbers are the same
  estimates the gateway reports to clients in the "usage" field.

Not recorded (by design):
- /v1/messages/count_tokens endpoint: estimation-only, no upstream consumption
- MCP tool summaries (web_search): tool metadata, not model token consumption
- Requests that fail before completion (no tokens were consumed upstream)
"""

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from loguru import logger

from kiro import config

# Canonical API surface names recorded in the ledger
API_OPENAI = "openai"
API_ANTHROPIC = "anthropic"

# Canonical input token sources recorded in the ledger
SOURCE_SUBTRACTION = "subtraction"
SOURCE_TIKTOKEN = "tiktoken"
SOURCE_ESTIMATED = "estimated"

# Guard against concurrent appends from any thread
_WRITE_LOCK = threading.Lock()


def _ratio(value: float, base: int, per: int = 1000) -> Optional[float]:
    """
    Compute a per-unit ratio, guarding against division by zero.

    Args:
        value: Numerator (e.g. credits used)
        base: Denominator in tokens
        per: Scale factor (default 1000 = per 1K tokens)

    Returns:
        Rounded ratio, or None when base is not positive
    """
    if base <= 0:
        return None
    return round((value / base) * per, 6)


def _build_credits_block(
    credits_used: float,
    input_tokens: int,
    output_tokens: int,
    credits_unit: Optional[str] = None,
    credits_events: Optional[int] = None,
    credits_breakdown: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Build the detailed per-request credits block for a ledger record.

    The block is intentionally self-contained so later analysis does not
    have to recompute common ratios:

        {
            "used": 0.00026,
            "unit": "credit",
            "events": 1,
            "source": "upstream_metering",
            "per_1k_input": 0.00054,
            "per_1k_output": 0.26,
            "per_1k_total": 0.00054,
            "breakdown": [{"unit": "credit", "credits": 0.00026}]
        }

    Args:
        credits_used: Total credits billed upstream for this request
        input_tokens: Prompt token count
        output_tokens: Completion token count
        credits_unit: Metering unit reported by upstream ("credit")
        credits_events: Number of metering events received
        credits_breakdown: Optional per-event metering values

    Returns:
        Dictionary with credits usage and derived efficiency ratios
    """
    block: Dict[str, Any] = {
        "used": round(float(credits_used), 10),
        "unit": credits_unit or "credit",
        "events": int(credits_events or 0),
        "source": "upstream_metering",
    }

    total_tokens = input_tokens + output_tokens
    for key, ratio in (
        ("per_1k_input", _ratio(credits_used, input_tokens)),
        ("per_1k_output", _ratio(credits_used, output_tokens)),
        ("per_1k_total", _ratio(credits_used, total_tokens)),
    ):
        if ratio is not None:
            block[key] = ratio

    if credits_breakdown:
        block["breakdown"] = credits_breakdown

    return block


def _build_record(
    api: str,
    streaming: bool,
    model: str,
    account: str,
    input_tokens: int,
    output_tokens: int,
    input_token_source: str,
    stop_reason: str,
    extra_usage: Optional[Dict[str, Any]] = None,
    *,
    conversation_id: Optional[str] = None,
    client_session_id: Optional[str] = None,
    conversation_id_source: Optional[str] = None,
    upstream_model: Optional[str] = None,
    request_id: Optional[str] = None,
    status: str = "completed",
    duration_ms: Optional[int] = None,
    thinking_tokens: Optional[int] = None,
    context_usage_percentage: Optional[float] = None,
    context_window: Optional[int] = None,
    credits_used: Optional[float] = None,
    credits_unit: Optional[str] = None,
    credits_events: Optional[int] = None,
    credits_breakdown: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Build a single ledger record dictionary.

    Args:
        api: API surface name (API_OPENAI or API_ANTHROPIC)
        streaming: True if request was served in streaming mode
        model: Model name reported to the client
        account: Credential source identifier (auth_manager.account_identifier)
        input_tokens: Prompt token count
        output_tokens: Completion token count
        input_token_source: How input tokens were determined
            (SOURCE_SUBTRACTION, SOURCE_TIKTOKEN or SOURCE_ESTIMATED)
        stop_reason: Final stop/finish reason of the response
        extra_usage: Optional additional fields to merge into the record
            (e.g. cache tokens). None values are skipped.
        conversation_id: Stable conversation/session identifier used to group
            turns of one agent loop
        client_session_id: Raw client-provided session ID (None when the
            gateway fell back to content fingerprinting)
        conversation_id_source: Where conversation_id came from
            ("fingerprint", "header:<name>" or "body:<key>")
        upstream_model: Model ID actually sent to Kiro (after normalization)
        request_id: Gateway response ID (chatcmpl-.../msg_...)
        status: Request outcome ("completed", "refused", "error",
            "client_disconnected")
        duration_ms: Wall-clock duration of the request in milliseconds
        thinking_tokens: Visible reasoning/thinking tokens (tiktoken estimate)
        context_usage_percentage: Kiro-reported context usage percentage
        context_window: Model max input tokens used to convert the percentage
        credits_used: Upstream metered credits for this request
        credits_unit: Metering unit reported by upstream
        credits_events: Number of metering events received
        credits_breakdown: Optional per-event metering values

    Returns:
        Dictionary ready to be serialized as one JSONL line

    Examples:
        >>> r = _build_record("openai", True, "claude-sonnet-4.5", "acct",
        ...                   100, 50, "subtraction", "stop")
        >>> r["total_tokens"]
        150
    """
    record: Dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "api": api,
        "streaming": streaming,
        "model": model,
        "account": account,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "input_token_source": input_token_source,
        "stop_reason": stop_reason,
        "status": status,
    }

    if conversation_id:
        record["conversation_id"] = conversation_id
    if client_session_id:
        record["client_session_id"] = client_session_id
    if conversation_id_source:
        record["conversation_id_source"] = conversation_id_source
    if upstream_model:
        record["upstream_model"] = upstream_model
    if request_id:
        record["request_id"] = request_id
    if duration_ms is not None:
        record["duration_ms"] = int(duration_ms)
    if thinking_tokens is not None:
        record["thinking_tokens"] = int(thinking_tokens)
    if context_usage_percentage is not None:
        record["context_usage_percentage"] = round(float(context_usage_percentage), 6)
    if context_window is not None:
        record["context_window"] = int(context_window)

    if credits_used is not None:
        credits_block = _build_credits_block(
            credits_used=credits_used,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            credits_unit=credits_unit,
            credits_events=credits_events,
            credits_breakdown=credits_breakdown,
        )
        record["credits"] = credits_block
        # Backward-compatible flat alias for older consumers.
        record["credits_used"] = credits_block["used"]

    if extra_usage:
        for key, value in extra_usage.items():
            if value is not None:
                record[key] = value

    return record


def record_usage(
    api: str,
    streaming: bool,
    model: str,
    account: str,
    input_tokens: int,
    output_tokens: int,
    input_token_source: str,
    stop_reason: str,
    extra_usage: Optional[Dict[str, Any]] = None,
    ledger_file: Optional[Union[str, Path]] = None,
    *,
    conversation_id: Optional[str] = None,
    client_session_id: Optional[str] = None,
    conversation_id_source: Optional[str] = None,
    upstream_model: Optional[str] = None,
    request_id: Optional[str] = None,
    status: str = "completed",
    duration_ms: Optional[int] = None,
    thinking_tokens: Optional[int] = None,
    context_usage_percentage: Optional[float] = None,
    context_window: Optional[int] = None,
    credits_used: Optional[float] = None,
    credits_unit: Optional[str] = None,
    credits_events: Optional[int] = None,
    credits_breakdown: Optional[List[Dict[str, Any]]] = None,
) -> bool:
    """
    Append one usage record to the token usage ledger.

    Reads USAGE_LEDGER_ENABLED / USAGE_LEDGER_FILE from kiro.config at call
    time (patchable in tests). Never raises: ledger failures are logged and
    swallowed so that bookkeeping can never break request serving.

    Args:
        api: API surface name (API_OPENAI or API_ANTHROPIC)
        streaming: True if request was served in streaming mode
        model: Model name reported to the client
        account: Credential source identifier (auth_manager.account_identifier)
        input_tokens: Prompt token count
        output_tokens: Completion token count
        input_token_source: How input tokens were determined
        stop_reason: Final stop/finish reason of the response
        extra_usage: Optional additional fields (cache tokens)
        ledger_file: Optional explicit ledger path override (used by tests);
            defaults to config.USAGE_LEDGER_FILE
        conversation_id: Stable conversation/session identifier
        client_session_id: Raw client-provided session ID, if any
        conversation_id_source: Where conversation_id came from
        upstream_model: Model ID actually sent to Kiro
        request_id: Gateway response ID
        status: Request outcome
        duration_ms: Wall-clock request duration in milliseconds
        thinking_tokens: Visible reasoning/thinking token estimate
        context_usage_percentage: Kiro-reported context usage percentage
        context_window: Model max input tokens
        credits_used: Upstream metered credits for this request
        credits_unit: Metering unit reported by upstream
        credits_events: Number of metering events received
        credits_breakdown: Optional per-event metering values

    Returns:
        True if the record was appended, False otherwise (ledger disabled
        or write failed)
    """
    if not config.USAGE_LEDGER_ENABLED:
        return False

    file_path = Path(ledger_file) if ledger_file else Path(config.USAGE_LEDGER_FILE)

    record = _build_record(
        api=api,
        streaming=streaming,
        model=model,
        account=account,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        input_token_source=input_token_source,
        stop_reason=stop_reason,
        extra_usage=extra_usage,
        conversation_id=conversation_id,
        client_session_id=client_session_id,
        conversation_id_source=conversation_id_source,
        upstream_model=upstream_model,
        request_id=request_id,
        status=status,
        duration_ms=duration_ms,
        thinking_tokens=thinking_tokens,
        context_usage_percentage=context_usage_percentage,
        context_window=context_window,
        credits_used=credits_used,
        credits_unit=credits_unit,
        credits_events=credits_events,
        credits_breakdown=credits_breakdown,
    )

    try:
        line = json.dumps(record, ensure_ascii=False)
    except (TypeError, ValueError) as e:
        logger.error(f"[UsageLedger] Failed to serialize usage record: {e}")
        return False

    try:
        with _WRITE_LOCK:
            file_path.parent.mkdir(parents=True, exist_ok=True)
            with open(file_path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
    except OSError as e:
        logger.error(f"[UsageLedger] Failed to append usage record to {file_path}: {e}")
        return False

    logger.debug(
        f"[UsageLedger] Recorded {api} request: model={model}, "
        f"input_tokens={input_tokens}, output_tokens={output_tokens}"
    )
    return True


def read_ledger(ledger_file: Optional[Union[str, Path]] = None) -> list:
    """
    Read all records from the usage ledger file.

    Convenience helper for auditing: parses each JSONL line into a
    dictionary. Corrupted lines (if any) are skipped with a warning
    instead of failing the whole read.

    Args:
        ledger_file: Optional explicit ledger path override;
            defaults to config.USAGE_LEDGER_FILE

    Returns:
        List of record dictionaries in chronological order
    """
    file_path = Path(ledger_file) if ledger_file else Path(config.USAGE_LEDGER_FILE)

    if not file_path.exists():
        return []

    records = []
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            for line_number, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as e:
                    logger.warning(
                        f"[UsageLedger] Skipping corrupted line {line_number} "
                        f"in {file_path}: {e}"
                    )
    except OSError as e:
        logger.error(f"[UsageLedger] Failed to read ledger {file_path}: {e}")
        return []

    return records


def get_record_credits(record: Dict[str, Any]) -> Optional[float]:
    """
    Extract the credits value from a ledger record.

    Supports the detailed ``credits.used`` block introduced for newer
    records and the flat ``credits_used`` alias used by older consumers.

    Args:
        record: Ledger record dictionary

    Returns:
        Credits used, or None when the record has no metering data
    """
    credits_block = record.get("credits")
    if isinstance(credits_block, dict):
        value = credits_block.get("used")
        if value is not None:
            try:
                return float(value)
            except (TypeError, ValueError):
                pass

    value = record.get("credits_used")
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def summarize_records(records: list) -> Dict[str, Any]:
    """
    Aggregate ledger records into a usage summary with credit details.

    Args:
        records: List of record dictionaries (as returned by read_ledger)

    Returns:
        Dictionary with totals, per-model, per-day and per-conversation
        breakdowns. Credits are only accumulated for records that contain
        upstream metering data; ``requests_with_credits`` tells how many
        records contributed to ``total_credits``.

        {
            "total_requests": int,
            "requests_with_credits": int,
            "total_input_tokens": int,
            "total_output_tokens": int,
            "total_thinking_tokens": int,
            "total_tokens": int,
            "total_credits": float,
            "models": {
                "<model>": {
                    "requests": int,
                    "input_tokens": int,
                    "output_tokens": int,
                    "thinking_tokens": int,
                    "total_tokens": int,
                    "credits": float,
                    "requests_with_credits": int
                }
            },
            "by_day": {...}, "by_conversation": {...}, "by_status": {...}
        }
    """
    summary: Dict[str, Any] = {
        "total_requests": 0,
        "requests_with_credits": 0,
        "total_input_tokens": 0,
        "total_output_tokens": 0,
        "total_thinking_tokens": 0,
        "total_tokens": 0,
        "total_credits": 0.0,
        "models": {},
        "by_day": {},
        "by_conversation": {},
        "by_status": {},
    }

    def _blank_bucket() -> Dict[str, Any]:
        return {
            "requests": 0,
            "requests_with_credits": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "thinking_tokens": 0,
            "total_tokens": 0,
            "credits": 0.0,
        }

    def _add(bucket: Dict[str, Any], input_tokens: int, output_tokens: int,
             thinking_tokens: int, credits: Optional[float]) -> None:
        bucket["requests"] += 1
        bucket["input_tokens"] += input_tokens
        bucket["output_tokens"] += output_tokens
        bucket["thinking_tokens"] += thinking_tokens
        bucket["total_tokens"] += input_tokens + output_tokens
        if credits is not None:
            bucket["requests_with_credits"] += 1
            bucket["credits"] += credits

    for record in records:
        input_tokens = int(record.get("input_tokens", 0) or 0)
        output_tokens = int(record.get("output_tokens", 0) or 0)
        thinking_tokens = int(record.get("thinking_tokens", 0) or 0)
        credits = get_record_credits(record)

        summary["total_requests"] += 1
        summary["total_input_tokens"] += input_tokens
        summary["total_output_tokens"] += output_tokens
        summary["total_thinking_tokens"] += thinking_tokens
        summary["total_tokens"] += input_tokens + output_tokens
        if credits is not None:
            summary["requests_with_credits"] += 1
            summary["total_credits"] += credits

        model = str(record.get("model", "unknown"))
        _add(
            summary["models"].setdefault(model, _blank_bucket()),
            input_tokens, output_tokens, thinking_tokens, credits,
        )

        timestamp = str(record.get("timestamp", ""))
        day = timestamp[:10] if len(timestamp) >= 10 else "unknown"
        _add(
            summary["by_day"].setdefault(day, _blank_bucket()),
            input_tokens, output_tokens, thinking_tokens, credits,
        )

        conversation = str(record.get("conversation_id") or "unknown")
        _add(
            summary["by_conversation"].setdefault(conversation, _blank_bucket()),
            input_tokens, output_tokens, thinking_tokens, credits,
        )

        status = str(record.get("status") or "completed")
        _add(
            summary["by_status"].setdefault(status, _blank_bucket()),
            input_tokens, output_tokens, thinking_tokens, credits,
        )

    summary["total_credits"] = round(summary["total_credits"], 10)
    return summary
