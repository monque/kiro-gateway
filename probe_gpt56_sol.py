#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Empirically measure the effective context window of gpt-5.6-sol via the gateway.

Method
------
Kiro never exposes the window size, only ``contextUsagePercentage`` after a
turn. The gateway records that raw percentage in ``usage_ledger.jsonl``.

1. Calibration: send two requests with different padding sizes. The slope of
   pct vs padding gives the window in "padding characters" without needing to
   know the tokenizer:
       W_chars = (C2 - C1) / ((pct2 - pct1) / 100)
   The same slope, applied to tiktoken counts of the padding, yields the window
   in tokens under the cl100k / o200k tokenizers.

2. Boundary: push single-request padding up to the predicted limit and find the
   first HTTP 4xx (context overflow). This gives the practical max input size.

All requests go through the local gateway. Auth comes from .env.
"""

import argparse
import asyncio
import json
import os
import random
import string
import sys
import time
from datetime import datetime, timezone
from typing import Optional

import httpx
import tiktoken
from dotenv import load_dotenv

ALPHABET = string.ascii_letters + string.digits + " .,\n"
BASE_QUESTION = "Reply with exactly: OK"


def make_padding(length: int, seed: int) -> str:
    """Deterministic pseudo-random printable padding (~0.7 tokens/char)."""
    rng = random.Random(seed)
    return "".join(rng.choices(ALPHABET, k=length))


def content_for(size: int, seed: int) -> str:
    """Wrap a padding block with a fixed, harmless question."""
    return f"{make_padding(size, seed)}\n\n{BASE_QUESTION}"


def token_count(text: str, encoding_name: str) -> int:
    """Count tokens with the given tiktoken encoding."""
    enc = tiktoken.get_encoding(encoding_name)
    return len(enc.encode(text))


def new_ledger_entries(path: str, offset: int, model: str) -> list:
    """Read ledger entries appended after ``offset`` for ``model``."""
    try:
        with open(path, "rb") as f:
            f.seek(offset)
            raw = f.read()
    except OSError:
        return []
    entries = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        if entry.get("model") == model:
            entries.append(entry)
    return entries


async def call_openai(client: httpx.AsyncClient, base: str, key: str, model: str,
                      content: str, stream: bool, timeout: float) -> tuple:
    """Call the OpenAI-compatible endpoint and return (status, body_snippet)."""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "stream": stream,
        "max_tokens": 16,
        "reasoning_effort": "none",
    }
    headers = {"Authorization": f"Bearer {key}"}
    url = f"{base}/v1/chat/completions"
    t0 = time.time()
    if stream:
        async with client.stream("POST", url, json=payload, headers=headers) as resp:
            status = resp.status_code
            chunks = []
            async for chunk in resp.aiter_bytes():
                chunks.append(chunk)
        return status, b"".join(chunks).decode("utf-8", "replace")[:400], time.time() - t0
    resp = await client.post(url, json=payload, headers=headers, timeout=timeout)
    return resp.status_code, resp.text[:400], time.time() - t0


async def call_anthropic(client: httpx.AsyncClient, base: str, key: str, model: str,
                         content: str, stream: bool, timeout: float) -> tuple:
    """Call the Anthropic-compatible endpoint and return (status, body_snippet)."""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": 16,
        "stream": stream,
    }
    headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
    url = f"{base}/v1/messages"
    t0 = time.time()
    if stream:
        async with client.stream("POST", url, json=payload, headers=headers) as resp:
            status = resp.status_code
            chunks = []
            async for chunk in resp.aiter_bytes():
                chunks.append(chunk)
        return status, b"".join(chunks).decode("utf-8", "replace")[:400], time.time() - t0
    resp = await client.post(url, json=payload, headers=headers, timeout=timeout)
    return resp.status_code, resp.text[:400], time.time() - t0


CALLERS = {
    "openai": call_openai,
    "anthropic": call_anthropic,
}


async def measure(client: httpx.AsyncClient, args, method: str, size: int) -> dict:
    """Send one request of ``size`` padding chars and read the ledger result."""
    content = content_for(size, args.seed)
    ledger = args.ledger
    offset = os.path.getsize(ledger) if os.path.exists(ledger) else 0

    api, stream_mode = method.split("-")
    stream = stream_mode == "stream"
    caller = CALLERS[api]
    status, body, elapsed = await caller(
        client, args.base_url, args.api_key, args.model, content, stream, args.timeout
    )

    # The ledger write happens right after the response; give it a moment.
    pct = None
    reported = {}
    for _ in range(20):
        entries = new_ledger_entries(ledger, offset, args.model)
        with_pct = [e for e in entries if e.get("context_usage_percentage") is not None]
        if with_pct:
            entry = with_pct[-1]
            pct = entry.get("context_usage_percentage")
            reported = {
                "input_tokens": entry.get("input_tokens"),
                "total_tokens": entry.get("total_tokens"),
                "credits": entry.get("credits_used"),
                "duration_ms": entry.get("duration_ms"),
            }
            break
        await asyncio.sleep(0.1)

    result = {
        "method": method,
        "chars": size,
        "status": status,
        "pct": pct,
        "elapsed": round(elapsed, 1),
        **reported,
    }
    if status != 200:
        result["error"] = body
    return result


def window_estimates(row1: dict, row2: dict, seed: int) -> dict:
    """Estimate the window (chars and tokens) from two pct measurements."""
    dp = (row2["pct"] or 0) - (row1["pct"] or 0)
    dc = row2["chars"] - row1["chars"]
    if dp <= 0:
        return {}
    w_chars = dc / (dp / 100.0)

    c1 = make_padding(row1["chars"], seed)
    c2 = make_padding(row2["chars"], seed)  # c2 starts with the same deterministic stream
    t1_cl = token_count(c1, "cl100k_base")
    t2_cl = token_count(c2, "cl100k_base")
    t1_o = token_count(c1, "o200k_base")
    t2_o = token_count(c2, "o200k_base")
    return {
        "w_chars": round(w_chars),
        "w_cl100k": round((t2_cl - t1_cl) / (dp / 100.0)),
        "w_o200k": round((t2_o - t1_o) / (dp / 100.0)),
        "pad_tokens_cl100k_delta": t2_cl - t1_cl,
        "pad_tokens_o200k_delta": t2_o - t1_o,
    }


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="gpt-5.6-sol")
    parser.add_argument("--base-url", default="http://127.0.0.1:27991")
    parser.add_argument("--ledger", default="usage_ledger.jsonl")
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--phase", choices=("calibrate", "boundary", "all"),
                        default="calibrate")
    parser.add_argument("--calib-sizes", default="40000,100000")
    parser.add_argument("--methods", default="openai-nostream,openai-stream,anthropic-nostream,anthropic-stream")
    parser.add_argument("--w-chars", type=float, default=None,
                        help="override window-in-chars for phase b")
    parser.add_argument("--boundary-fracs", default="0.92,0.97,1.00,1.02")
    parser.add_argument("--boundary-method", default="openai-nostream",
                        help="method used for boundary probes")
    parser.add_argument("--bisect-rounds", type=int, default=2)
    args = parser.parse_args()

    load_dotenv(".env")
    args.api_key = os.getenv("PROXY_API_KEY")
    if not args.api_key:
        print("PROXY_API_KEY not found in .env", file=sys.stderr)
        return 1

    sizes = [int(s) for s in args.calib_sizes.split(",") if s.strip()]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]

    async with httpx.AsyncClient() as client:
        calib = {}
        if args.phase in ("calibrate", "all"):
            print(f"=== calibration on {args.model} ({len(methods)} methods) ===")
            for method in methods:
                rows = []
                for size in sizes:
                    row = await measure(client, args, method, size)
                    rows.append(row)
                    print(f"[calib] {method:<18} {size:>9,} chars -> "
                          f"HTTP {row['status']} pct={row['pct']} "
                          f"({row['elapsed']}s)")
                    if row["status"] != 200:
                        print(f"         error: {row.get('error')}")
                        break
                    # Let the gateway finish flushing the ledger entry.
                    await asyncio.sleep(0.5)
                if len(rows) == 2 and rows[1]["status"] == 200 and rows[0]["pct"] and rows[1]["pct"]:
                    est = window_estimates(rows[0], rows[1], args.seed)
                    calib[method] = est
                    print(f"[calib] {method:<18} window: {est['w_chars']:,} chars "
                          f"| cl100k={est['w_cl100k']:,} tok | o200k={est['w_o200k']:,} tok")
                print()

            if calib:
                vals = [c["w_chars"] for c in calib.values()]
                print(f"=== calibration summary: window = "
                      f"{min(vals):,.0f} .. {max(vals):,.0f} chars ===")

        if args.phase == "boundary":
            if args.w_chars is None:
                if not calib:
                    print("phase boundary needs --w-chars or a calibration run", file=sys.stderr)
                    return 1
                w_chars = sum(c["w_chars"] for c in calib.values()) / len(calib)
            else:
                w_chars = args.w_chars

            print(f"\n=== boundary search on {args.model} (W_chars={w_chars:,.0f}) ===")
            fracs = [float(f) for f in args.boundary_fracs.split(",") if f.strip()]
            lo: Optional[dict] = None    # largest accepted
            hi: Optional[dict] = None    # smallest rejected
            for frac in fracs:
                size = int(w_chars * frac)
                row = await measure(client, args, args.boundary_method, size)
                verdict = "ACCEPTED" if row["status"] == 200 else f"REJECTED ({row['status']})"
                print(f"[bound] {frac*100:5.1f}% -> {size:>9,} chars: {verdict} "
                      f"pct={row['pct']} ({row['elapsed']}s)")
                if row["status"] != 200:
                    print(f"         error: {row.get('error')}")
                    hi = row
                    break
                lo = row
                await asyncio.sleep(1)

            # Narrow [lo, hi] with a real bisection.
            for _ in range(args.bisect_rounds):
                if not lo or not hi:
                    break
                mid = (lo["chars"] + hi["chars"]) // 2
                if mid <= lo["chars"] or mid >= hi["chars"]:
                    break
                row = await measure(client, args, args.boundary_method, mid)
                verdict = "ACCEPTED" if row["status"] == 200 else f"REJECTED ({row['status']})"
                print(f"[bound] bisect   -> {mid:>9,} chars: {verdict} pct={row['pct']}")
                if row["status"] == 200:
                    lo = row
                else:
                    hi = row
                await asyncio.sleep(1)

            if lo:
                print(f"=== max accepted: {lo['chars']:,} chars "
                      f"(pct={lo['pct']}) ===")
            if hi:
                print(f"=== first rejected: {hi['chars']:,} chars ===")

    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
