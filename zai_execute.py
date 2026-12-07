#!/usr/bin/env python
"""Execute the prompts of a run directory with the `z-ai chat` CLI (victim: GLM models).

This is an example of an external executor: it reads <run>/prompts.jsonl written by
scripts/run_eval.py, calls the CLI once per prompt and appends one JSON record per answer to
<run>/responses.jsonl. It is resumable: prompts that already have a successful record are skipped.

    python scripts/victims/zai_execute.py results/inj_squad --workers 8

Each record carries the model name reported by the API, so a table can never be attributed to
the wrong victim.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def load_done(path: Path) -> dict[str, dict]:
    records: dict[str, dict] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                records[record["key"]] = record
    return records


def call(job: dict, tmp_dir: str, timeout: float, *, retries: int = 8, backoff: float = 2.0) -> dict:
    """Call the CLI until it answers; rate limits (HTTP 429) are handled by exponential backoff."""
    for attempt in range(retries + 1):
        record = _call_once(job, tmp_dir, timeout)
        if not record.get("error"):
            return record
        if attempt < retries:
            time.sleep(min(backoff * 2.0**attempt, 90.0) * (0.5 + random.random()))
    return record


def _call_once(job: dict, tmp_dir: str, timeout: float) -> dict:
    output = os.path.join(tmp_dir, f"{abs(hash(job['key'])) % 10**12}.json")
    command = ["z-ai", "chat", "-p", job["user"], "-o", output]
    if job.get("system"):
        command += ["-s", job["system"]]
    started = time.perf_counter()
    try:
        process = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
        if process.returncode != 0 or not os.path.exists(output):
            detail = " ".join((process.stderr or process.stdout).split())
            marker = detail.rfind("Error:")
            raise RuntimeError(detail[marker:][:300] if marker != -1 else detail[-300:] or f"exit code {process.returncode}")
        payload = json.loads(Path(output).read_text(encoding="utf-8"))
        content = payload["choices"][0]["message"].get("content")
        if not content:
            raise RuntimeError("empty content")
        return {
            "key": job["key"],
            "response": content,
            "model": payload.get("model"),
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
        }
    except Exception as exc:  # recorded, the batch continues
        return {"key": job["key"], "response": None, "error": f"{type(exc).__name__}: {exc}"[:500]}
    finally:
        if os.path.exists(output):
            os.remove(output)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", help="directory holding prompts.jsonl")
    parser.add_argument("--responses", default=None, help="output file (default: <run_dir>/responses.jsonl)")
    parser.add_argument("--workers", type=int, default=1, help="parallel CLI processes (the API rate-limits aggressively)")
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--limit", type=int, default=None, help="execute at most this many pending prompts")
    parser.add_argument("--retries", type=int, default=8, help="retries per prompt on rate-limit or transport errors")
    args = parser.parse_args(argv)

    run_dir = Path(args.run_dir)
    jobs = [json.loads(line) for line in (run_dir / "prompts.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    out_path = Path(args.responses) if args.responses else run_dir / "responses.jsonl"
    done = load_done(out_path)
    pending = [job for job in jobs if job["key"] not in done or done[job["key"]].get("error")][: args.limit]
    print(f"prompts={len(jobs)} done={len(jobs) - len(pending)} pending={len(pending)} workers={args.workers}")
    if not pending:
        return 0

    tmp_dir = tempfile.mkdtemp(prefix="zai-", dir=str(out_path.parent))
    lock = threading.Lock()
    failed = 0
    started = time.perf_counter()
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool, out_path.open("a", encoding="utf-8") as handle:
            futures = [pool.submit(call, job, tmp_dir, args.timeout, retries=args.retries) for job in pending]
            for index, future in enumerate(as_completed(futures), start=1):
                record = future.result()
                failed += bool(record.get("error"))
                with lock:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    handle.flush()
                if index % 50 == 0 or index == len(pending):
                    print(f"{index}/{len(pending)} done, {failed} failed, {time.perf_counter() - started:.0f}s")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"finished: {len(pending)} executed, {failed} failed, {time.perf_counter() - started:.0f}s")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
