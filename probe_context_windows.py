#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Probe the effective context windows of Kiro models through the local gateway.

Method
------
Kiro does not expose model context windows anywhere; it only reports a
``contextUsagePercentage`` (how full the model's window is) after each turn.
The gateway records that raw percentage in ``usage_ledger.jsonl``
(``context_usage_percentage``) with 6-decimal precision, and scales the
client-facing usage numbers by a 200,000-token window.

Two probes answer the question:

1. **Quick scan (phase a)** - for every model, send one tiny request and one
   request with a large padding block. The percentage delta per padding token
   gives a ±20% estimate of the true window (the padding tokenizer assumption
   is the only imprecision).

2. **Boundary search (phase b)** - for each model, append padding blocks as
   new turns of ONE conversation (the first user message is fixed, so the
   gateway keeps the same conversation id and Kiro's prefix cache keeps the
   cost low). Each accepted turn raises the cumulative padding; the first
   rejected turn marks the practical limit. The result is reported in
   gateway-reported tokens (``usage.total_tokens`` from the ledger), which is
   exactly the scale clients like OpenCode compare their context-window
   setting against.

Safety notes:
- All requests go through the local gateway, so credentials are never read
  by this script and no token refresh races the running gateway.
- Padding is pseudo-random printable ASCII (~1 token/char), so payload size
  stays far below API limits while padding tokens accumulate quickly.
- Each probe adds entries to ``usage_ledger.jsonl`` (same as normal usage)
  and consumes a small number of credits; prefix caching keeps it modest.

Usage:
    .venv/bin/python probe_context_windows.py                    # all models, both phases
    .venv/bin/python probe_context_windows.py --phase a          # quick scan only
    .venv/bin/python probe_context_windows.py --models gpt-5.6-sol,claude-sonnet-5.5
"""

import argparse
import asyncio
import json
import os
import random
import string
import sys
import time

import httpx
from dotenv import load_dotenv

# Models served by this gateway: the user's kiro-gateway provider config plus
# the gateway's own fallback model list.
DEFAULT_MODELS = [
    "auto",
    "claude-fable-5.1",
    "claude-fable-5.2",
    "claude-opus-5.5",
    "claude-opus-5",
    "claude-opus-4.8",
    "claude-opus-4.7",
    "claude-opus-4.6",
    "claude-opus-4.5",
    "claude-sonnet-5.5",
    "claude-sonnet-5",
    "claude-sonnet-4.6",
    "claude-sonnet-4.5",
    "claude-sonnet-4",
    "claude-haiku-5.5",
    "claude-haiku-4.5",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-5.6-luna",
    "gpt-5.5",
    "gpt-5.4",
    "grok-4.7",
    "kimi-k3",
    "deepseek-3.2",
    "glm-5",
    "minimax-m2.1",
    "minimax-m2.5",
    "qwen3-coder-next",
]

# First user message, kept identical across all turns of one model's boundary
# search so the gateway derives the same conversation id (=> Kiro prefix cache).
BASE_PROMPT = "Reply with exactly: OK"

# Characters used for the padding blocks (tokenizer-neutral pseudo-random text).
PADDING_ALPHABET = string.ascii_letters + string.digits + " .,\n"


def make_padding(length: int, seed: int) -> str:
    """Generate a deterministic pseudo-random padding block of ``length`` chars."""
    rng = random.Random(seed)
    return "".join(rng.choices(PADDING_ALPHABET, k=length))


def ledger_entries(path: str) -> list:
    """Read all entries of the usage ledger (best-effort, skips corrupt lines)."""
    entries = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    except OSError as e:
        print(f"[warn] cannot read ledger {path}: {e}", file=sys.stderr)
    return entries


def latest_usage(entries: list, model: str) -> dict:
    """Return the latest ledger entry for ``model`` with context usage data."""
    best = None
    for entry in entries:
        if entry.get("model") != model:
            continue
        if entry.get("context_usage_percentage") is None:
            continue
        if best is None or entry.get("timestamp", "") >= best.get("timestamp", ""):
            best = entry
    return best or {}


class Prober:
    """Async client for the local gateway with a small amount of backoff."""

    def __init__(self, base_url: str, api_key: str, timeout: float):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    async def chat(self, model: str, messages: list, sem: asyncio.Semaphore) -> tuple:
        """
        POST a non-streaming chat completion and return (status_code, body_text).

        Retries transport errors (e.g. the gateway being restarted) and backs
        off on 429/5xx. Returns (None, error_text) after exhausting retries.
        """
        payload = {"model": model, "messages": messages, "stream": False}
        headers = {"Authorization": f"Bearer {self.api_key}"}
        url = f"{self.base_url}/chat/completions"
        async with sem:
            for attempt in range(4):
                try:
                    async with httpx.AsyncClient(timeout=self.timeout) as client:
                        response = await client.post(url, json=payload, headers=headers)
                    status = response.status_code
                    body = response.text
                    if status in (429, 500, 502, 503, 504) and attempt < 3:
                        wait = 15 * (attempt + 1)
                        print(f"    [backoff] {model}: HTTP {status}, waiting {wait}s...")
                        await asyncio.sleep(wait)
                        continue
                    return status, body
                except httpx.HTTPError as exc:
                    if attempt < 3:
                        print(f"    [retry] {model}: transport error: {exc}")
                        await asyncio.sleep(10 * (attempt + 1))
                        continue
                    return None, f"transport error: {exc}"
        return None, "unreachable"


async def probe_phase_a(prober: Prober, ledger_path: str, model: str, padding: int,
                        sem: asyncio.Semaphore, seed: int) -> dict:
    """
    Quick scan: tiny request + one padding request; derive window estimates.

    Returns a result dict for one model.
    """
    result = {"model": model}

    status, body = await prober.chat(model, [{"role": "user", "content": BASE_PROMPT}], sem)
    result["base_status"] = status
    if status != 200:
        result["error"] = body[:160]
        return result
    base_usage = latest_usage(ledger_entries(ledger_path), model)
    result["base_pct"] = base_usage.get("context_usage_percentage")

    block = make_padding(padding, seed)
    content = f"{block}\n\n{BASE_PROMPT}"
    status, body = await prober.chat(model, [{"role": "user", "content": content}], sem)
    result["pad_status"] = status
    if status != 200:
        result["error"] = body[:160]
        return result
    pad_usage = latest_usage(ledger_entries(ledger_path), model)
    result["pad_pct"] = pad_usage.get("context_usage_percentage")
    result["pad_total_tokens"] = pad_usage.get("total_tokens")
    result["pad_chars"] = padding

    delta_pct = (result["pad_pct"] or 0) - (result["base_pct"] or 0)
    if delta_pct > 0:
        # ~1 token per char of the pseudo-random block in modern tokenizers
        result["window_estimate"] = round(padding / (delta_pct / 100))
    return result


def step_sequence(cap: int) -> list:
    """
    Cumulative padding step sizes for the boundary search.

    Coarse steps first (cheap to approach the limit), smaller steps near the
    typical 200K area so the overshoot stays reasonable, capped by ``cap``.
    """
    return [20_000, 20_000, 40_000, 40_000, 40_000, 40_000, 30_000, 20_000, 10_000,
            10_000, 10_000, 10_000, 20_000, 20_000, 30_000, 30_000, 40_000, 40_000,
            40_000, 40_000, 40_000, 40_000, 40_000]


async def probe_phase_b(prober: Prober, ledger_path: str, model: str,
                        sem: asyncio.Semaphore, seed: int, cap: int) -> dict:
    """
    Boundary search: append padding turns to one conversation until rejection.

    Returns a result dict with the largest accepted cumulative padding and the
    gateway-reported usage at that point.
    """
    result = {"model": model}
    messages = [{"role": "user", "content": BASE_PROMPT}]
    cumulative = 0
    last_ok = None
    last_error = None

    for step in step_sequence(cap):
        if cumulative + step > cap:
            result["capped"] = cap
            break
        block = make_padding(step, seed + cumulative)
        messages.append({"role": "assistant", "content": "OK"})
        messages.append({"role": "user", "content": f"{block}\n\n{BASE_PROMPT}"})
        status, body = await prober.chat(model, messages, sem)
        if status == 200:
            cumulative += step
            usage = latest_usage(ledger_entries(ledger_path), model)
            last_ok = {
                "cumulative_pad_chars": cumulative,
                "pct": usage.get("context_usage_percentage"),
                "total_tokens": usage.get("total_tokens"),
                "input_tokens": usage.get("input_tokens"),
            }
            print(f"    {model}: accepted {cumulative:,} chars "
                  f"(pct={last_ok['pct']}, gateway total_tokens={last_ok['total_tokens']})")
        else:
            last_error = {"status": status, "body": body[:160]}
            print(f"    {model}: REJECTED at {cumulative + step:,} chars "
                  f"(HTTP {status}: {body[:120]})")
            break
        await asyncio.sleep(1)

    if last_ok is None:
        result["error"] = last_error.get("body") if last_error else "no probe succeeded"
        if last_error:
            result["reject_status"] = last_error["status"]
        return result

    result.update(last_ok)
    result["rejected_at_chars"] = cumulative + step if last_error else None
    result["reject_status"] = last_error["status"] if last_error else None
    result["reject_body"] = last_error["body"] if last_error else None
    return result


def print_results(rows: list, phase: str) -> None:
    """Print results as a readable table."""
    print(f"\n===== results: phase {phase} =====")
    if not rows:
        print("(no results)")
        return
    if phase == "a":
        header = (f"{'model':<22} {'base%':>8} {'pad%':>8} {'delta%':>8} "
                  f"{'pad_total_tokens':>17} {'window_est':>12}  status")
        print(header)
        for r in rows:
            base = "" if r.get("base_pct") is None else f"{r['base_pct']:.4f}"
            pad = "" if r.get("pad_pct") is None else f"{r['pad_pct']:.4f}"
            delta = ""
            if r.get("pad_pct") is not None and r.get("base_pct") is not None:
                delta = f"{r['pad_pct'] - r['base_pct']:.4f}"
            window = r.get("window_estimate", "")
            status = r.get("base_status")
            if r.get("error"):
                status = f"{status} ERR:{r['error']}"
            print(f"{r['model']:<22} {base:>8} {pad:>8} {delta:>8} "
                  f"{str(r.get('pad_total_tokens') or ''):>17} {str(window):>12}  {status}")
    else:
        header = (f"{'model':<22} {'max_pad_chars':>13} {'pct_at_max':>10} "
                  f"{'gateway_total_tokens':>21} {'rejected_at':>12}  result")
        print(header)
        for r in rows:
            chars = r.get("cumulative_pad_chars", "")
            pct = "" if r.get("pct") is None else f"{r['pct']:.4f}"
            tokens = r.get("total_tokens", "")
            rejected = r.get("rejected_at_chars") or ""
            note = "capped, no limit found" if r.get("capped") else (
                "ok (rejected above)" if r.get("reject_status") else "error")
            if r.get("error"):
                note = f"error: {r['error']}"
            print(f"{r['model']:<22} {str(chars):>13} {pct:>10} "
                  f"{str(tokens):>21} {str(rejected):>12}  {note}")


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", default=",".join(DEFAULT_MODELS),
                        help="comma-separated model list (default: all known models)")
    parser.add_argument("--phase", choices=("a", "b", "all"), default="all",
                        help="a = quick scan, b = boundary search, all = both")
    parser.add_argument("--padding", type=int, default=40_000,
                        help="phase-a padding size in chars (default: 40000)")
    parser.add_argument("--cap", type=int, default=500_000,
                        help="max cumulative padding chars in phase b (default: 500000)")
    parser.add_argument("--concurrency", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--base-url", default="http://127.0.0.1:27991/v1")
    parser.add_argument("--ledger", default="usage_ledger.jsonl")
    args = parser.parse_args()

    load_dotenv(".env")
    api_key = os.getenv("PROXY_API_KEY")
    if not api_key:
        print("PROXY_API_KEY not found in .env", file=sys.stderr)
        return 1

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    sem = asyncio.Semaphore(max(1, args.concurrency))
    prober = Prober(args.base_url, api_key, args.timeout)
    print(f"target: {args.base_url} | models: {len(models)} | "
          f"phase: {args.phase} | concurrency: {args.concurrency}")

    if args.phase in ("a", "all"):
        print("\n--- phase a: quick scan ---")
        results = []
        for model in models:
            print(f"[a] {model}...")
            row = await probe_phase_a(prober, args.ledger, model, args.padding, sem, args.seed)
            results.append(row)
            await asyncio.sleep(1)
        print_results(results, "a")

    if args.phase in ("b", "all"):
        print("\n--- phase b: boundary search ---")
        results = []
        for model in models:
            print(f"[b] {model}...")
            row = await probe_phase_b(prober, args.ledger, model, sem, args.seed, args.cap)
            results.append(row)
            await asyncio.sleep(1)
        print_results(results, "b")

    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
