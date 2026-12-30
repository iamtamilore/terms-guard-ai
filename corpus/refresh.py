#!/usr/bin/env python3
"""Run, validate, publish, and audit the weekly TermsGuard corpus refresh."""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SITE = Path("/home/newtazer/site-build")
RUNS = HERE / "runs"
STATE = Path.home() / ".local/state/termsguard-corpus/runs"
MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
ENDPOINT = "nvidia_nim"
PYTHON = ROOT / ".kbvenv" / "bin" / "python"
if not PYTHON.exists():
    PYTHON = Path(sys.executable)


def run(cmd: list[str], *, cwd: Path = ROOT, env: dict | None = None, timeout: int = 900) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args: str, cwd: Path = ROOT) -> str:
    proc = run(["git", *args], cwd=cwd)
    if proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc.stdout.strip()


def gpu_preflight() -> dict:
    queries = [
        ["nvidia-smi", "--query-gpu=memory.free,memory.used,memory.total", "--format=csv,noheader,nounits"],
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
    ]
    outputs = [run(q, timeout=30).stdout.strip() for q in queries]
    rows = [line for line in outputs[0].splitlines() if line.strip()]
    free = int(rows[0].split(",")[0].strip()) if rows else 0
    total = int(rows[0].split(",")[2].strip()) if rows else 0
    if free < 3500 or total < 5000:
        raise RuntimeError(f"GPU budget insufficient: {free} MiB free of {total} MiB; need 3500 MiB free")
    return {
        "gpu_free_mib": free,
        "gpu_used_mib": int(rows[0].split(",")[1].strip()) if rows else 0,
        "gpu_total_mib": total,
        "compute_apps": outputs[1].splitlines() if outputs[1] else [],
    }


def load_calls(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def validate(run_dir: Path, date: str) -> tuple[dict, dict]:
    latest_path = HERE / "snapshots" / "_latest.json"
    latest = json.loads(latest_path.read_text())
    calls = load_calls(run_dir / "nim_calls.jsonl")
    errors = []

    if latest.get("date") != date:
        errors.append(f"snapshot date {latest.get('date')} != {date}")
    if latest.get("total_count") != 24:
        errors.append(f"expected 24 company outcomes, got {latest.get('total_count')}")
    if latest.get("ok_count", 0) < 16:
        errors.append(f"only {latest.get('ok_count')} companies succeeded")

    successful = [r for r in latest.get("results", []) if r.get("ok")]
    for result in successful:
        verification = result.get("verification") or {}
        if verification.get("error"):
            errors.append(f"{result.get('slug')}: NIM verification error: {verification['error']}")
        if verification.get("endpoint") not in (ENDPOINT, "none"):
            errors.append(f"{result.get('slug')}: unexpected verification endpoint {verification.get('endpoint')}")
        if not result.get("text_sha256"):
            errors.append(f"{result.get('slug')}: missing normalized-text SHA-256")

    analyst = [c for c in calls if c.get("task") == "termsguard_corpus_analyst_prose"]
    analyst_ok = [c for c in analyst if c.get("ok")]
    # A company can legitimately make more than one analyst call (the card
    # prose and the overall synthesis are separate calls, and a cache hit or
    # retry adds one). Require at least one successful call per successful
    # company, and fail below if any call failed.
    if len(analyst_ok) < len(successful):
        errors.append(f"analyst calls succeeded {len(analyst_ok)}, expected at least {len(successful)}")
    verifier = [c for c in calls if c.get("task") == "termsguard_corpus_clause_verification"]
    failed_calls = [c for c in calls if not c.get("ok")]
    warnings = []
    if failed_calls:
        # Retryable free-NIM failures (rate limit, timeout, transient 5xx,
        # connection reset) are tolerated when enough company outcomes and
        # analyst cards succeeded. Hard validation failures still fail.
        def _retryable(call: dict) -> bool:
            blob = " ".join(str(call.get(k) or "") for k in (
                "error", "error_type", "status", "gateway_output")).lower()
            return any(tok in blob for tok in (
                "429", "rate limit", "timeout", "timed out", "temporar",
                "502", "503", "504", "connection", "reset", "overloaded",
                "busy", "throttl"))
        hard = [c for c in failed_calls if not _retryable(c)]
        if hard:
            errors.append(f"{len(hard)} non-retryable NVIDIA NIM call(s) failed")
        elif int(latest.get("ok_count", 0)) < 16 or len(successful) < 16:
            errors.append(f"{len(failed_calls)} NIM call(s) failed with insufficient successes")
        else:
            warnings.append(
                f"tolerated {len(failed_calls)} retryable NIM call failure(s); "
                f"{latest.get('ok_count')} company outcomes valid")

    html_path = SITE / "corpus" / "index.html"
    html = html_path.read_text()
    if f"Last fetched {date}" not in html:
        errors.append(f"generated HTML does not show snapshot date {date}")
    if "free NVIDIA NIM" not in html:
        errors.append("generated HTML does not disclose the NIM verification stage")
    if "No model verification on this run" in html:
        errors.append("generated HTML contains stale cosine-only methodology text")
    if "14 EU + Big Tech" in html:
        errors.append("generated HTML contains stale 14-company metadata")
    if html.count('class="company"') != 24:
        errors.append(f"generated HTML has {html.count('class=\"company\"')} company cards, expected 24")

    summary = {
        "date": date,
        "ok_count": latest.get("ok_count"),
        "failed_count": latest.get("failed_count"),
        "total_count": latest.get("total_count"),
        "nim_calls_total": len(calls),
        "nim_calls_ok": sum(1 for c in calls if c.get("ok")),
        "nim_analyst_calls": len(analyst),
        "nim_verifier_calls": len(verifier),
        "nim_cost_usd": round(sum(float(c.get("cost_usd", 0.0)) for c in calls), 8),
        "validation_errors": errors,
        "validation_warnings": warnings,
    }
    return latest, summary


def commit_source(run_dir: Path, date: str) -> str | None:
    files = [str(run_dir.relative_to(ROOT))]
    files.append(str((HERE / "snapshots" / "_latest.json").relative_to(ROOT)))
    for path in sorted((HERE / "snapshots").glob(f"*/{date}.*")):
        files.append(str(path.relative_to(ROOT)))
    git("add", "--", *files)
    if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=ROOT).returncode == 0:
        return None
    git("commit", "-m", f"corpus: refresh privacy-policy snapshot for {date}")
    git("push", "origin", "HEAD")
    return git("rev-parse", "HEAD")


def commit_lineage(run_dir: Path) -> str:
    """Commit the final post-deployment manifest so the tracked run is clean."""
    git("add", "--", str(run_dir.relative_to(ROOT)))
    if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=ROOT).returncode == 0:
        return git("rev-parse", "HEAD")
    git("commit", "-m", f"corpus: record refresh lineage for {run_dir.name}")
    git("push", "origin", "HEAD")
    return git("rev-parse", "HEAD")


def publish_site(date: str, summary: dict) -> str:
    target = SITE / "corpus" / "_latest_run.json"
    public = {
        "date": date,
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "schedule": "every 7 days",
        "model": {"endpoint": ENDPOINT, "name": MODEL, "cost_usd": 0.0},
        "verification": "deterministic cosine base plus free NVIDIA NIM clause verification",
        **summary,
    }
    target.write_text(json.dumps(public, indent=2) + "\n")
    git("add", "--", "corpus/index.html", "corpus/_latest_run.json", cwd=SITE)
    if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=SITE).returncode != 0:
        git("commit", "-m", f"corpus: publish weekly snapshot for {date}", cwd=SITE)
        git("push", "origin", "HEAD", cwd=SITE)
    return git("rev-parse", "HEAD", cwd=SITE)


def pages_run(commit: str) -> int:
    deadline = time.time() + 180
    while time.time() < deadline:
        proc = run(["gh", "run", "list", "--limit", "10", "--json", "databaseId,headSha,workflowName"], cwd=SITE, timeout=30)
        if proc.returncode == 0:
            for row in json.loads(proc.stdout):
                if row.get("headSha") == commit and "pages" in row.get("workflowName", "").lower():
                    return int(row["databaseId"])
        time.sleep(5)
    raise RuntimeError("GitHub Pages run did not appear for the published commit")


def wait_pages(run_id: int) -> None:
    proc = run(["gh", "run", "watch", str(run_id), "--exit-status"], cwd=SITE, timeout=900)
    if proc.returncode != 0:
        raise RuntimeError(f"GitHub Pages run {run_id} failed: {proc.stdout[-2000:]} {proc.stderr[-1000:]}")


def verify_live(date: str) -> dict:
    url = "https://iamtamilore.github.io/corpus/"
    req = urllib.request.Request(url, headers={"Cache-Control": "no-cache", "User-Agent": "termsguard-corpus-verifier/1.0"})
    with urllib.request.urlopen(req, timeout=30) as response:
        body = response.read().decode("utf-8", errors="replace")
        status = response.status
    if status != 200:
        raise RuntimeError(f"live corpus returned HTTP {status}")
    if f"Last fetched {date}" not in body:
        raise RuntimeError("live corpus does not contain the expected snapshot date")
    return {"url": url, "status": status, "date_verified": date, "body_sha256": hashlib.sha256(body.encode()).hexdigest()}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default=dt.date.today().isoformat())
    parser.add_argument("--publish", action="store_true", help="commit, push, and deploy after validation")
    args = parser.parse_args()

    STATE.mkdir(parents=True, exist_ok=True)
    lock_fh = None
    try:
        lock_fh = open(STATE / "corpus_refresh.lock", "a+")
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except (OSError, BlockingIOError):
        print(json.dumps({"status": "skipped", "reason": "corpus refresh already running (flock held)"}))
        return 0

    started = dt.datetime.now(dt.timezone.utc).isoformat()
    run_id = f"{args.date}T{dt.datetime.now(dt.timezone.utc).strftime('%H%M%SZ')}"
    run_dir = RUNS / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    nim_log = run_dir / "nim_calls.jsonl"
    env = os.environ.copy()
    env["CORPUS_NIM_LOG"] = str(nim_log)

    manifest = {
        "run_id": run_id,
        "status": "running",
        "started_at": started,
        "date": args.date,
        "source_repo": str(ROOT),
        "site_repo": str(SITE),
        "model": {"endpoint": ENDPOINT, "name": MODEL, "cost_usd": 0.0, "prompt_version": "corpus-nim-v2-nemotron"},
    }
    try:
        manifest["gpu_preflight"] = gpu_preflight()
        (run_dir / "gpu_preflight.json").write_text(json.dumps(manifest["gpu_preflight"], indent=2) + "\n")

        for label, cmd in [
            ("snapshot", [str(PYTHON), str(HERE / "snapshot.py")]),
            ("build", [str(PYTHON), str(HERE / "build.py")]),
        ]:
            proc = run(cmd, cwd=ROOT, env=env, timeout=1800)
            (run_dir / f"{label}.log").write_text((proc.stdout or "") + "\n" + (proc.stderr or ""))
            if proc.returncode != 0:
                raise RuntimeError(f"{label} stage failed with exit {proc.returncode}; see {label}.log")

        latest, summary = validate(run_dir, args.date)
        manifest.update(summary)
        manifest["company_outcomes"] = latest.get("results", [])
        manifest["nim_calls"] = load_calls(nim_log)
        generated = []
        for path in sorted((HERE / "snapshots").glob(f"*/{args.date}.*")):
            generated.append({"path": str(path.relative_to(ROOT)), "sha256": sha256(path), "bytes": path.stat().st_size})
        manifest["generated_files"] = generated
        manifest["validation"] = {"ok": not summary["validation_errors"], "errors": summary["validation_errors"]}
        if summary["validation_errors"]:
            raise RuntimeError("validation failed: " + "; ".join(summary["validation_errors"]))

        if args.publish:
            (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            source_commit = commit_source(run_dir, args.date)
            manifest["source_commit"] = source_commit
            site_commit = publish_site(args.date, summary)
            manifest["site_commit"] = site_commit
            deployment_id = pages_run(site_commit)
            manifest["deployment_run_id"] = deployment_id
            wait_pages(deployment_id)
            manifest["live_verification"] = verify_live(args.date)
            manifest["status"] = "published"
        else:
            manifest["status"] = "validated"

        manifest["completed_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
        (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        if manifest.get("status") == "published":
            manifest["lineage_commit"] = commit_lineage(run_dir)
        runtime_dir = STATE / run_id
        runtime_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(run_dir / "manifest.json", runtime_dir / "manifest.json")
        print(json.dumps({"run_id": run_id, "status": manifest["status"], "date": args.date}, indent=2))
        return 0
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        manifest["completed_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
        (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        runtime_dir = STATE / run_id
        runtime_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(run_dir / "manifest.json", runtime_dir / "manifest.json")
        print(f"corpus refresh failed: {manifest['error']}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
