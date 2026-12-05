#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
One-shot direct probe: send a ~800K-token padded prompt for one model straight
to the Kiro API (bypassing the local gateway) and read the raw response.

Uses the access token already present in the credentials file (never refreshes,
so it cannot race the running gateway) and the gateway's own converters/parsers
so the payload is byte-for-byte what the gateway would send.

Usage:
    .venv/bin/python probe_one_shot.py --model gpt-5.6-sol --padding 800000
"""

import argparse
import asyncio
import json
import os
import random
import string
import time

import httpx
from dotenv import load_dotenv

from kiro.auth import KiroAuthManager
from kiro.config import PROFILE_ARN
from kiro.converters_openai import build_kiro_payload
from kiro.models_openai import ChatCompletionRequest, ChatMessage
from kiro.streaming_core import parse_kiro_stream
from kiro.utils import get_kiro_headers

PADDING_ALPHABET = string.ascii_letters + string.digits + " .,\n"


def make_padding(length: int, seed: int) -> str:
    rng = random.Random(seed)
    return "".join(rng.choices(PADDING_ALPHABET, k=length))


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gpt-5.6-sol")
    parser.add_argument("--padding", type=int, default=800_000)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--timeout", type=float, default=1500.0)
    args = parser.parse_args()

    load_dotenv(".env")
    profile_arn = PROFILE_ARN or ""

    creds_file = os.path.expanduser("~/.aws/sso/cache/kiro-auth-token.json")
    auth_manager = KiroAuthManager(creds_file=creds_file)
    token = auth_manager._access_token
    if not token:
        print("no access token found in credentials file", flush=True)
        return 1
    print(f"token from credentials file (expires {auth_manager._expires_at})", flush=True)

    padding = make_padding(args.padding, args.seed)
    # Reference token counts of the padding block (informational only)
    try:
        import tiktoken
        enc_cl100k = tiktoken.get_encoding("cl100k_base")
        enc_o200k = tiktoken.get_encoding("o200k_base")
        tk_cl100k = len(enc_cl100k.encode(padding))
        tk_o200k = len(enc_o200k.encode(padding))
        print(f"padding: {args.padding:,} chars | cl100k={tk_cl100k:,} tokens | o200k={tk_o200k:,} tokens", flush=True)
    except Exception as exc:
        tk_cl100k = tk_o200k = None
        print(f"(tiktoken unavailable: {exc})", flush=True)

    content = f"{padding}\n\nReply with exactly: OK"
    request_data = ChatCompletionRequest(
        model=args.model,
        messages=[ChatMessage(role="user", content=content)],
    )
    payload = build_kiro_payload(
        request_data,
        conversation_id="probe-800k-" + args.model,
        profile_arn=profile_arn,
    )
    body_bytes = json.dumps(payload).encode("utf-8")
    print(f"payload: {len(body_bytes):,} bytes", flush=True)

    url = f"{auth_manager.api_host}/generateAssistantResponse"
    headers = get_kiro_headers(auth_manager, token)
    headers["Connection"] = "close"
    print(f"POST {url}", flush=True)

    t0 = time.time()
    first_token_at = None
    pct = None
    content_parts = []
    metering = []
    refusals = []

    try:
        timeout = httpx.Timeout(connect=60.0, read=args.timeout, write=120.0, pool=30.0)
        async with httpx.AsyncClient(timeout=timeout) as client:
            req = client.build_request("POST", url, headers=headers, content=body_bytes)
            response = await client.send(req, stream=True)
            print(f"HTTP {response.status_code} (t={time.time()-t0:.1f}s)", flush=True)
            if response.status_code != 200:
                raw = (await response.aread()).decode("utf-8", errors="replace")
                print("body:", raw[:600], flush=True)
                return 0
            async for event in parse_kiro_stream(response, first_token_timeout=args.timeout, enable_thinking_parser=False):
                if first_token_at is None:
                    first_token_at = time.time() - t0
                    print(f"first event after {first_token_at:.1f}s ({event.type})", flush=True)
                if event.type == "content" and event.content:
                    content_parts.append(event.content)
                elif event.type == "context_usage" and event.context_usage_percentage is not None:
                    pct = event.context_usage_percentage
                elif event.type == "metering" and event.metering:
                    metering.append(event.metering)
                elif event.type == "refusal" and event.refusal:
                    refusals.append(event.refusal)
    except Exception as exc:
        print(f"ERROR after {time.time()-t0:.1f}s: {type(exc).__name__}: {exc}", flush=True)
        return 1

    elapsed = time.time() - t0
    answer = "".join(content_parts)
    print(f"\n===== result ({args.model}) =====", flush=True)
    print(f"elapsed: {elapsed:.1f}s | first token: {first_token_at and round(first_token_at,1)}s", flush=True)
    print(f"contextUsagePercentage: {pct}", flush=True)
    print(f"answer: {answer[:200]!r}", flush=True)
    if metering:
        print(f"metering: {metering}", flush=True)
    if refusals:
        print(f"refusals: {refusals}", flush=True)
    if pct is not None and pct > 0:
        if tk_cl100k:
            print(f"window estimate (cl100k): {tk_cl100k / (pct / 100):,.0f} tokens", flush=True)
        if tk_o200k:
            print(f"window estimate (o200k):  {tk_o200k / (pct / 100):,.0f} tokens", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
