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
Credit usage report for the Kiro Gateway usage ledger.

Reads the append-only JSONL ledger and aggregates upstream-billed credits
by day, model, conversation, API surface, status or account. The report is
meant to answer practical optimization questions:

- Which day/model/conversation burned the most credits?
- How much credit does each request cost on average?
- How many credits are spent per 1K generated output tokens?
- Are refusals/errors contributing to consumption?

Usage:
    python -m kiro.usage_report
    python -m kiro.usage_report --since 2026-11-19 --group-by model
    python -m kiro.usage_report --group-by conversation --top 20
    python -m kiro.usage_report --group-by client_session --top 20
    python -m kiro.usage_report --group-by conversation_source
    python -m kiro.usage_report --json
"""

from __future__ import annotations

import argparse
import json
from typing import Any, Callable, Dict, List, Optional, Sequence

from kiro.usage_ledger import get_record_credits, read_ledger

# Supported grouping dimensions: name -> extractor
GROUP_FIELDS: Dict[str, Callable[[Dict[str, Any]], str]] = {
    "day": lambda record: str(record.get("timestamp", ""))[:10] or "unknown",
    "model": lambda record: str(record.get("model") or "unknown"),
    "upstream_model": lambda record: str(
        record.get("upstream_model") or record.get("model") or "unknown"
    ),
    "conversation": lambda record: str(record.get("conversation_id") or "unknown"),
    "client_session": lambda record: str(
        record.get("client_session_id") or "unknown"
    ),
    "conversation_source": lambda record: str(
        record.get("conversation_id_source") or "unknown"
    ),
    "api": lambda record: str(record.get("api") or "unknown"),
    "status": lambda record: str(record.get("status") or "completed"),
    "account": lambda record: str(record.get("account") or "unknown"),
}


def _blank_bucket() -> Dict[str, Any]:
    """
    Create an empty aggregation bucket.

    Returns:
        Bucket with all counters initialized to zero
    """
    return {
        "requests": 0,
        "requests_with_credits": 0,
        "credits": 0.0,
        "input_tokens": 0,
        "output_tokens": 0,
        "thinking_tokens": 0,
        "total_tokens": 0,
        # Token totals restricted to records that actually reported credits,
        # so efficiency ratios are not diluted by pre-metering ledger rows.
        "metered_input_tokens": 0,
        "metered_output_tokens": 0,
        "metered_total_tokens": 0,
        "status_counts": {},
    }


def _add_record(bucket: Dict[str, Any], record: Dict[str, Any]) -> None:
    """
    Add one ledger record to an aggregation bucket.

    Args:
        bucket: Bucket to mutate
        record: Ledger record
    """
    input_tokens = int(record.get("input_tokens", 0) or 0)
    output_tokens = int(record.get("output_tokens", 0) or 0)
    thinking_tokens = int(record.get("thinking_tokens", 0) or 0)

    bucket["requests"] += 1
    bucket["input_tokens"] += input_tokens
    bucket["output_tokens"] += output_tokens
    bucket["thinking_tokens"] += thinking_tokens
    bucket["total_tokens"] += input_tokens + output_tokens

    credits = get_record_credits(record)
    if credits is not None:
        bucket["requests_with_credits"] += 1
        bucket["credits"] += credits
        bucket["metered_input_tokens"] += input_tokens
        bucket["metered_output_tokens"] += output_tokens
        bucket["metered_total_tokens"] += input_tokens + output_tokens

    status = str(record.get("status") or "completed")
    bucket["status_counts"][status] = bucket["status_counts"].get(status, 0) + 1


def _per_1k(value: float, base: int) -> Optional[float]:
    """
    Compute a per-1K-token ratio.

    Args:
        value: Numerator (credits)
        base: Denominator in tokens

    Returns:
        Rounded ratio, or None when base is not positive
    """
    if base <= 0:
        return None
    return round((value / base) * 1000, 6)


def _finalize_bucket(bucket: Dict[str, Any]) -> Dict[str, Any]:
    """
    Add derived efficiency metrics to a bucket.

    Args:
        bucket: Aggregation bucket (mutated in place)

    Returns:
        The same bucket with derived metrics
    """
    metered_requests = bucket["requests_with_credits"]
    credits = bucket["credits"]
    bucket["credits"] = round(credits, 10)
    bucket["credits_per_request"] = (
        round(credits / metered_requests, 6) if metered_requests > 0 else None
    )
    bucket["credits_per_1k_input"] = _per_1k(
        credits, bucket["metered_input_tokens"]
    )
    bucket["credits_per_1k_output"] = _per_1k(
        credits, bucket["metered_output_tokens"]
    )
    bucket["credits_per_1k_total"] = _per_1k(
        credits, bucket["metered_total_tokens"]
    )
    return bucket


def _in_range(timestamp: str, since: Optional[str], until: Optional[str]) -> bool:
    """
    Check whether a record timestamp is inside the requested range.

    Args:
        timestamp: ISO 8601 record timestamp
        since: Inclusive lower bound (date or ISO timestamp)
        until: Inclusive upper bound (date or ISO timestamp)

    Returns:
        True when the timestamp is in range
    """
    if since and timestamp < since:
        return False
    if until:
        if len(until) == 10:
            if timestamp[:10] > until:
                return False
        elif timestamp > until:
            return False
    return True


def build_report(
    records: List[Dict[str, Any]],
    group_by: str = "day",
    since: Optional[str] = None,
    until: Optional[str] = None,
    top: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Build a credit usage report from ledger records.

    Args:
        records: Ledger records (as returned by read_ledger)
        group_by: Grouping dimension; one of GROUP_FIELDS
        since: Optional inclusive lower bound (YYYY-MM-DD or ISO timestamp)
        until: Optional inclusive upper bound (YYYY-MM-DD or ISO timestamp)
        top: Optional limit on the number of groups returned

    Returns:
        Report dictionary with totals and grouped breakdowns

    Raises:
        ValueError: If group_by is not supported
    """
    if group_by not in GROUP_FIELDS:
        valid = ", ".join(sorted(GROUP_FIELDS))
        raise ValueError(f"Unsupported group_by={group_by!r}; choose one of: {valid}")

    extractor = GROUP_FIELDS[group_by]
    totals = _blank_bucket()
    groups: Dict[str, Dict[str, Any]] = {}

    timestamps: List[str] = []
    for record in records:
        timestamp = str(record.get("timestamp", ""))
        if not _in_range(timestamp, since, until):
            continue
        if timestamp:
            timestamps.append(timestamp)

        _add_record(totals, record)
        key = extractor(record)
        _add_record(groups.setdefault(key, _blank_bucket()), record)

    finalized_groups = [
        {"key": key, **_finalize_bucket(bucket)}
        for key, bucket in groups.items()
    ]

    if group_by == "day":
        finalized_groups.sort(key=lambda item: item["key"])
    else:
        finalized_groups.sort(
            key=lambda item: (-item["credits"], item["key"])
        )

    if top is not None and top > 0:
        finalized_groups = finalized_groups[:top]

    report = {
        "group_by": group_by,
        "since": since,
        "until": until,
        "first_timestamp": min(timestamps) if timestamps else None,
        "last_timestamp": max(timestamps) if timestamps else None,
        "totals": _finalize_bucket(totals),
        "groups": finalized_groups,
    }
    return report


def render_text(report: Dict[str, Any]) -> str:
    """
    Render a report as human-readable text.

    Args:
        report: Report returned by build_report

    Returns:
        Multi-line text report
    """
    totals = report["totals"]
    per_request = totals["credits_per_request"]
    per_1k_input = totals["credits_per_1k_input"]
    per_1k_output = totals["credits_per_1k_output"]
    per_1k_total = totals["credits_per_1k_total"]
    lines = [
        "Kiro Gateway credit usage report",
        f"Group by: {report['group_by']}",
        (
            f"Range: {report.get('first_timestamp') or 'n/a'} .. "
            f"{report.get('last_timestamp') or 'n/a'}"
        ),
        (
            f"Requests: {totals['requests']} "
            f"({totals['requests_with_credits']} with credits)  "
            f"Credits: {totals['credits']:.6f}  "
            f"Credits/request: {per_request if per_request is not None else 'n/a'}"
        ),
        (
            f"Tokens: input={totals['input_tokens']:,} "
            f"output={totals['output_tokens']:,} "
            f"thinking={totals['thinking_tokens']:,} "
            f"total={totals['total_tokens']:,}"
        ),
        (
            f"Credits per 1K input: "
            f"{per_1k_input if per_1k_input is not None else 'n/a'}  "
            f"output: {per_1k_output if per_1k_output is not None else 'n/a'}  "
            f"total: {per_1k_total if per_1k_total is not None else 'n/a'}"
        ),
        f"Statuses: {totals['status_counts']}",
        "Ratios use only requests that reported upstream credits.",
        "",
        (
            f"{'GROUP':<28} {'REQ':>6} {'CREDITS':>12} "
            f"{'CR/REQ':>9} {'CR/1K-IN':>9} {'INPUT':>10} {'OUTPUT':>8} {'THINK':>8}"
        ),
        "-" * 98,
    ]

    for group in report["groups"]:
        credits_per_request = group["credits_per_request"]
        cr_per_req_display = (
            f"{credits_per_request:.6f}"
            if credits_per_request is not None
            else "-"
        )
        cr_per_1k_input = group["credits_per_1k_input"]
        cr_per_1k_input_display = (
            f"{cr_per_1k_input:.6f}" if cr_per_1k_input is not None else "-"
        )
        lines.append(
            f"{group['key'][:28]:<28} "
            f"{group['requests']:>6} "
            f"{group['credits']:>12.6f} "
            f"{cr_per_req_display:>9} "
            f"{cr_per_1k_input_display:>9} "
            f"{group['input_tokens']:>10,} "
            f"{group['output_tokens']:>8,} "
            f"{group['thinking_tokens']:>8,}"
        )

    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """
    CLI entry point for the credit usage report.

    Args:
        argv: Optional argument override (used by tests)

    Returns:
        Process exit code
    """
    parser = argparse.ArgumentParser(
        description="Report Kiro Gateway credit usage from the JSONL ledger."
    )
    parser.add_argument(
        "--ledger",
        default=None,
        help="Path to the usage ledger (defaults to USAGE_LEDGER_FILE)",
    )
    parser.add_argument(
        "--group-by",
        default="day",
        choices=sorted(GROUP_FIELDS),
        help="Grouping dimension (default: day)",
    )
    parser.add_argument(
        "--since",
        default=None,
        help="Inclusive lower bound (YYYY-MM-DD or ISO timestamp)",
    )
    parser.add_argument(
        "--until",
        default=None,
        help="Inclusive upper bound (YYYY-MM-DD or ISO timestamp)",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=None,
        help="Limit the number of groups (useful with --group-by conversation)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the report as JSON instead of text",
    )
    args = parser.parse_args(argv)

    records = read_ledger(args.ledger)
    report = build_report(
        records,
        group_by=args.group_by,
        since=args.since,
        until=args.until,
        top=args.top,
    )

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(render_text(report))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
