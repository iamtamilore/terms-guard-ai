#!/usr/bin/env python3
"""Free NVIDIA NIM calls for the scheduled TermsGuard corpus pipeline.

All model traffic goes through ~/.llm/ask.py. The corpus route is pinned to
``nvidia/nemotron-3.5-super-vl-120b-a12b`` on the local NVIDIA NIM endpoint,
so the scheduled run has no paid fallback.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import subprocess
from pathlib import Path

MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
ENDPOINT = "nvidia_nim"
JOB = "research"
COST_USD = 0.0
ASK = Path.home() / ".llm" / "ask.py"
CACHE_RE = re.compile(r"full response cached at\s+([^\]\s]+\.json)", re.MULTILINE)
LEDGER_RE = re.compile(r"\[ledger id=(\d+)\]")


def _log_call(record: dict) -> None:
    """Append one call record to the run-local lineage log when configured."""
    path = os.environ.get("CORPUS_NIM_LOG")
    if not path:
        return
    with Path(path).open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")


def call_nim(
    prompt: str,
    *,
    task: str,
    purpose: str,
    max_tokens: int = 2048,
    timeout: int = 240,
) -> dict:
    """Call free NIM through ask.py and return text plus lineage metadata."""
    started = dt.datetime.now(dt.timezone.utc).isoformat()
    # ask.py's reasoning-burn guard requires at least 2000 output tokens for
    # this model unless effort is disabled. Use off and a 2000-token floor so
    # a short JSON verdict is not misclassified as a burn.
    max_tokens = max(2000, int(max_tokens))
    cmd = [
        "python3", str(ASK), "call", JOB, prompt,
        "--model", MODEL,
        "--max-tokens", str(max_tokens),
        "--effort", "off",
        "--task", task,
        "--purpose", purpose,
        "--quiet",
    ]
    record = {
        "started_at": started,
        "task": task,
        "purpose": purpose,
        "job": JOB,
        "endpoint": ENDPOINT,
        "model": MODEL,
        "cost_usd": COST_USD,
        "prompt_version": "corpus-nim-v2-nemotron",
    }
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except Exception as exc:
        record.update({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        _log_call(record)
        raise RuntimeError(record["error"]) from exc

    output = (proc.stdout or "") + "\n" + (proc.stderr or "")
    ledger = LEDGER_RE.search(output)
    cache = CACHE_RE.search(output)
    record["ledger_id"] = int(ledger.group(1)) if ledger else None
    record["cache_path"] = cache.group(1).strip() if cache else None
    record["gateway_output"] = output[-4000:]
    if proc.returncode != 0:
        record.update({"ok": False, "error": f"ask.py exited {proc.returncode}"})
        _log_call(record)
        raise RuntimeError(record["error"])

    try:
        if not record["cache_path"]:
            raise ValueError("ask.py did not report a cache path")
        cached = json.loads(Path(record["cache_path"]).read_text(encoding="utf-8"))
        text = cached.get("text", "")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("NIM returned empty content")
    except Exception as exc:
        record.update({"ok": False, "error": f"invalid NIM response: {exc}"})
        _log_call(record)
        raise RuntimeError(record["error"]) from exc

    record.update({"ok": True, "response_chars": len(text), "usage": cached.get("usage", {})})
    _log_call(record)
    return {"text": text.strip(), "lineage": record}


def parse_json_array(text: str) -> list:
    """Parse a JSON array from strict or fenced model output."""
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE)
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("["), cleaned.rfind("]")
        if start < 0 or end <= start:
            raise ValueError("no JSON array in NIM response")
        array_text = cleaned[start:end + 1]
        try:
            value = json.loads(array_text)
        except json.JSONDecodeError:
            # NIM occasionally emits valid-looking JSON with bare object keys,
            # for example ``reason:"..."``. Quote those keys and parse again.
            repaired = re.sub(
                r"([,{]\s*)([A-Za-z_][A-Za-z0-9_]*)\"?\s*:",
                lambda m: f'{m.group(1)}"{m.group(2)}":',
                array_text,
            )
            repaired = re.sub(r",\s*([}\]])", r"\1", repaired)
            value = json.loads(repaired)
    if isinstance(value, dict):
        for key in ("verdicts", "results", "items"):
            if isinstance(value.get(key), list):
                return value[key]
        raise ValueError("NIM response object did not contain a verdict array")
    if not isinstance(value, list):
        raise ValueError("NIM response was not a JSON array")
    return value
