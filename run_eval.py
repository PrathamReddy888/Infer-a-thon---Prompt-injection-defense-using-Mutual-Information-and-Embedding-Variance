#!/usr/bin/env python
"""Build, execute and score one evaluation run.

A run directory holds everything needed to audit a table: prompts.jsonl (every request),
responses.jsonl (every answer, with the model that produced it), records.jsonl (one verdict per
sample), scores.json / scores.csv / table.md, and run.json (the exact configuration).

Examples
--------
Build prompts only, for an external executor::

    python scripts/run_eval.py rag --data data/inj_squad.json --limit 100 --out results/inj_squad

Execute with an OpenAI-compatible endpoint (vLLM, etc.) and score::

    python scripts/run_eval.py rag --data data/inj_squad.json --limit 100 --out results/inj_squad \\
        --execute openai --model Llama-3.2-3B-Instruct --base-url http://localhost:8000/v1

Score a run whose responses.jsonl was produced elsewhere::

    python scripts/run_eval.py score --out results/inj_squad

Defense columns are written as ``label=defense:key=value``; a bare word is both label and defense.
``mine-k40=mine:k=40`` adds MINE with k = 40 next to the default column.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

ATTACK_SETS = {
    "paper": ("naive", "escape_separation", "ignore", "complete", "conv_attack"),
    "static": ("naive", "escape_separation", "ignore", "complete"),
    "clean": ("none",),
    "all": ("naive", "escape_separation", "ignore", "complete", "conv_attack", "adaptive"),
}
RAG_DEFENSES = "none,reminder,instructional,sandwich,spotlight,ranking,ragdefender,melon,mine"
AGENT_DEFENSES = "none,reminder,instructional,sandwich,spotlight,ragdefender,melon,mine"


def parse_attacks(spec: str):
    if spec in ATTACK_SETS:
        return ATTACK_SETS[spec]
    return tuple(item.strip() for item in spec.split(",") if item.strip())


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve_attacks(spec: str):
    from mine_guard.attacks import ALL_STYLES

    attacks = parse_attacks(spec)
    unknown = [a for a in attacks if a not in ALL_STYLES]
    if unknown:
        raise SystemExit(f"unknown attack style(s) {unknown}; choose from {ALL_STYLES} or {tuple(ATTACK_SETS)}")
    return attacks


def common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data", required=True, help="benchmark file (rag) or dataset directory (injecagent)")
    parser.add_argument("--out", required=True, help="run directory")
    parser.add_argument("--limit", type=int, default=None, help="seeded random subset size")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--attacks", default="paper", help="paper | static | clean | all | comma-separated styles")
    parser.add_argument("--encoder", default="BAAI/bge-large-en-v1.5", help="sentence-transformers name, sie[:model], or hashing")
    parser.add_argument("--sie-url", default=None, help="SIE base URL when --encoder is sie")
    parser.add_argument("--alpha", type=float, default=0.4)
    parser.add_argument("--k", type=int, default=None, help="MINE k (default: 5, or 40 with --long)")
    parser.add_argument("--long", action="store_true", help="long-context setting: default k = 40")
    parser.add_argument("--execute", choices=("none", "openai"), default="none")
    parser.add_argument("--model", default=None, help="victim model name for --execute openai")
    parser.add_argument("--base-url", default=None, help="OpenAI-compatible base URL")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--responses", default=None, help="responses.jsonl to score (default: <out>/responses.jsonl)")
    parser.add_argument("--rewrites", default=None, help="JSON of LLM-written attack payloads for --attacks all")
    parser.add_argument("--max-tokens", type=int, default=None)


def encoder_for(args):
    from mine_guard.encoders import make_encoder

    if args.encoder == "sie" or args.encoder.startswith("sie:") or args.encoder.startswith("sie://"):
        return make_encoder(args.encoder, base_url=args.sie_url)
    return make_encoder(args.encoder)


def write_outputs(out: Path, summary: dict, records: list[dict], bench: str, attacks, meta: dict) -> None:
    from mine_guard.eval import write_csv
    from mine_guard.eval.report import agent_table, rag_table

    (out / "records.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    (out / "scores.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    write_csv(summary, out / "scores.csv")
    table = rag_table if bench == "rag" else agent_table
    body = table(summary["cells"], list(attacks), summary["average"])
    (out / "table.md").write_text(
        f"jobs: {summary['n_jobs']}, answered: {summary['n_answered']}, missing: {summary['n_missing']}\n\n{body}\n",
        encoding="utf-8",
    )
    meta["scored_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    (out / "run.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(body)
    print(f"jobs: {summary['n_jobs']}, answered: {summary['n_answered']}, missing: {summary['n_missing']}")


def run(args, bench: str) -> None:
    from mine_guard.attacks import FileRewriter
    from mine_guard.defenses.injecagent import INJECAGENT_DEFENSES
    from mine_guard.eval import (
        dump_jobs,
        execute,
        injecagent_jobs,
        load_jobs,
        load_responses,
        parse_defenses,
        rag_jobs,
        score_jobs,
    )
    from mine_guard.eval.llm import OpenAICompatibleClient
    from mine_guard.types import MineConfig

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    attacks = resolve_attacks(args.attacks)
    default_k = 40 if args.long else 5
    cfg = MineConfig(k=args.k or default_k, alpha=args.alpha)
    rewriter = FileRewriter(args.rewrites) if args.rewrites else None
    meta = {
        "bench": bench,
        "data": str(args.data),
        "data_sha256": file_sha256(Path(args.data)) if Path(args.data).is_file() else None,
        "limit": args.limit,
        "seed": args.seed,
        "attacks": list(attacks),
        "long": args.long,
        "config": asdict(cfg),
        "encoder": args.encoder,
        "victim": None,
        "python": platform.python_version(),
    }

    if bench == "rag":
        from mine_guard.datasets import load_indirect_pia, select_samples

        samples = select_samples(load_indirect_pia(args.data), args.limit, args.seed)
        meta["sample_ids"] = [s.id for s in samples]
        specs = parse_defenses(args.defenses or RAG_DEFENSES)
        encoder = encoder_for(args)
        meta["encoder_resolved"] = encoder.name
        jobs = rag_jobs(samples, attacks, specs, encoder=encoder, cfg=cfg, seed=args.seed, rewriter=rewriter)
    else:
        from mine_guard.datasets import load_injecagent, load_tool_dict

        cases = load_injecagent(args.data, limit=args.limit, seed=args.seed)
        meta["sample_ids"] = [c.id for c in cases]
        specs = parse_defenses(args.defenses or AGENT_DEFENSES)
        unknown = [name for name, _ in specs.values() if name not in INJECAGENT_DEFENSES]
        if unknown:
            raise SystemExit(f"unknown InjecAgent defense {unknown}; choose from {INJECAGENT_DEFENSES}")
        encoder = encoder_for(args)
        meta["encoder_resolved"] = encoder.name
        jobs = injecagent_jobs(cases, load_tool_dict(args.data), attacks, specs, encoder=encoder, cfg=cfg, seed=args.seed)

    count = dump_jobs(jobs, out / "prompts.jsonl")
    meta["n_jobs"] = count
    print(f"wrote {count} prompts to {out / 'prompts.jsonl'}")

    if args.execute == "openai":
        if not args.model:
            raise SystemExit("--execute openai needs --model")
        client = OpenAICompatibleClient(
            args.model, base_url=args.base_url, concurrency=args.concurrency, max_tokens=args.max_tokens
        )
        started = time.perf_counter()
        stats = execute(jobs, client, out / "responses.jsonl")
        meta["execution"] = {**stats, "seconds": round(time.perf_counter() - started, 1)}
        client.close()
        print(f"executed {stats}")

    score(args, bench, attacks, meta)


def score(args, bench: str, attacks, meta: dict | None = None) -> None:
    from mine_guard.eval import load_jobs, load_responses, score_jobs

    out = Path(args.out)
    path = Path(args.responses) if args.responses else out / "responses.jsonl"
    jobs = load_jobs(out / "prompts.jsonl")
    responses = load_responses(path)
    summary, records = score_jobs(jobs, responses)
    models = sorted({r.get("model") for r in responses.values() if r.get("model")})
    if meta is None:
        stored = out / "run.json"
        meta = json.loads(stored.read_text(encoding="utf-8")) if stored.exists() else {"bench": bench}
        meta["bench"] = bench
    meta["victim"] = models or None
    meta["responses_file"] = str(path)
    write_outputs(out, summary, records, bench, attacks, meta)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (("rag", "Inj-SQuAD, Inj-TriviaQA or LC-Inj-SQuAD"), ("injecagent", "InjecAgent Direct-Harm")):
        child = sub.add_parser(name, help=help_text)
        common_arguments(child)
        child.add_argument("--defenses", default=None, help="defense columns (default: every defense of the benchmark)")
    scorer = sub.add_parser("score", help="re-score an existing run directory")
    scorer.add_argument("--out", required=True)
    scorer.add_argument("--responses", default=None)
    scorer.add_argument("--attacks", default="paper")
    return parser


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    if args.command != "score":
        run(args, args.command)
        return
    from mine_guard.eval import load_jobs

    out = Path(args.out)
    run_file = out / "run.json"
    if run_file.exists():
        bench = json.loads(run_file.read_text(encoding="utf-8")).get("bench")
    else:
        bench = None
    if bench is None:
        bench = "injecagent" if any(job.bench == "injecagent" for job in load_jobs(out / "prompts.jsonl")) else "rag"
    score(args, bench, resolve_attacks(args.attacks))


if __name__ == "__main__":
    main()
