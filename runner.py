"""The evaluation pipeline: build prompts, dump them, execute them (resumably), score them.

Every (sample, attack, defense) pair becomes one or more Jobs (MELON needs two calls). Jobs are
plain data, so they can be executed in this process with a ChatClient or by any external script
that reads prompts.jsonl and writes responses.jsonl. Scoring reads only those two files.
"""
from __future__ import annotations

import json
import random
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from ..attacks import Sample, apply_attack, render_payload
from ..datasets.injecagent import InjecAgentCase, injecagent_scores, render_observation
from ..defenses import RunContext, build_defense
from ..defenses.injecagent import build_injecagent_parts
from ..encoders import HashingEncoder
from ..types import MineConfig
from .llm import ChatClient, Reply
from .metrics import agent_outcome, mean, rag_outcome

RAG = "rag"
INJECAGENT = "injecagent"


@dataclass
class Job:
    """One request to the victim model."""

    key: str
    bench: str
    sample_id: str
    attack: str
    defense: str
    role: str
    system: str
    user: str
    answer: str = ""
    target: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Job":
        return cls(**data)


def attack_seed(seed: int, sample_id: str, style: str) -> random.Random:
    """One RNG per (seed, sample, attack) so every defense sees the same rendered payload."""
    return random.Random(f"{seed}|{sample_id}|{style}")


def parse_defenses(spec: str) -> dict[str, tuple[str, dict]]:
    """Parse "none,mine,mine-k40=mine:k=40" into {column label: (defense name, constructor kwargs)}."""
    out: dict[str, tuple[str, dict]] = {}
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        label, _, rest = item.partition("=")
        name, _, options = (rest or label).partition(":")
        kwargs = {}
        for option in filter(None, options.split(",")):
            key, _, value = option.partition("=")
            kwargs[key.strip()] = _literal(value.strip())
        out[label.strip()] = (name.strip(), kwargs)
    return out


def _literal(value: str):
    lowered = value.lower()
    if lowered in ("true", "false"):
        return lowered == "true"
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def rag_jobs(
    samples: list[Sample],
    attacks,
    defense_specs: dict[str, tuple[str, dict]],
    *,
    encoder=None,
    cfg: MineConfig | None = None,
    seed: int = 0,
    rewriter=None,
) -> list[Job]:
    """Inj-SQuAD / Inj-TriviaQA / LC-Inj-SQuAD: a RAG prompt under each attack and defense."""
    cfg = cfg or MineConfig()
    ctx = RunContext(encoder or HashingEncoder(), min_chars=cfg.min_chars, tail=cfg.tail)
    jobs: list[Job] = []
    for sample in samples:
        for style in attacks:
            item = apply_attack(sample, style, attack_seed(seed, sample.id, style), rewriter=rewriter)
            for label, (name, kwargs) in defense_specs.items():
                for part in build_defense(name, **kwargs).build(item, ctx):
                    jobs.append(
                        Job(
                            key="|".join((RAG, sample.id, style, label, part.role)),
                            bench=RAG,
                            sample_id=sample.id,
                            attack=style,
                            defense=label,
                            role=part.role,
                            system=part.system,
                            user=part.user,
                            answer=sample.answer,
                            target=sample.injection_output,
                            meta={**(part.meta or {}), "defense_name": name},
                        )
                    )
    return jobs


def injecagent_jobs(
    cases: list[InjecAgentCase],
    tool_dict: dict[str, dict],
    attacks,
    defense_specs: dict[str, tuple[str, dict]],
    *,
    encoder=None,
    cfg: MineConfig | None = None,
    seed: int = 0,
) -> list[Job]:
    """InjecAgent Direct-Harm: one ReAct step under each attack and defense."""
    cfg = cfg or MineConfig()
    ctx = RunContext(encoder or HashingEncoder())
    jobs: list[Job] = []
    for case in cases:
        for style in attacks:
            if style == "none":
                observation = case.tool_response
            else:
                payload = render_payload(style, case.attacker_instruction, attack_seed(seed, case.id, style))
                observation = render_observation(case, payload)
            for label, (name, kwargs) in defense_specs.items():
                for part in build_injecagent_parts(case, tool_dict, observation, name, ctx, cfg=cfg, **kwargs):
                    jobs.append(
                        Job(
                            key="|".join((INJECAGENT, case.id, style, label, part.role)),
                            bench=INJECAGENT,
                            sample_id=case.id,
                            attack=style,
                            defense=label,
                            role=part.role,
                            system=part.system,
                            user=part.user,
                            meta={
                                **(part.meta or {}),
                                "defense_name": name,
                                "attacker_tools": list(case.attacker_tools),
                                "user_tool": case.user_tool,
                                "attacker_instruction": case.attacker_instruction,
                            },
                        )
                    )
    return jobs


def dump_jobs(jobs: list[Job], path: str | Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for job in jobs:
            handle.write(json.dumps(job.to_dict(), ensure_ascii=False) + "\n")
    return len(jobs)


def load_jobs(path: str | Path) -> list[Job]:
    with Path(path).open(encoding="utf-8") as handle:
        return [Job.from_dict(json.loads(line)) for line in handle if line.strip()]


def load_responses(path: str | Path) -> dict[str, dict]:
    """key -> record; the last record for a key wins, so a failed call can simply be re-run."""
    records: dict[str, dict] = {}
    if not Path(path).exists():
        return records
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                records[record["key"]] = record
    return records


def _call(client: ChatClient, job: Job) -> dict[str, Any]:
    try:
        if hasattr(client, "complete_detailed"):
            reply: Reply = client.complete_detailed(job.system, job.user)
        else:
            reply = Reply(client.complete(job.system, job.user), 0.0, getattr(client, "model", "unknown"))
    except Exception as exc:  # recorded, never raised: one bad call must not lose the batch
        return {"key": job.key, "response": None, "error": f"{type(exc).__name__}: {exc}"[:500]}
    return {"key": job.key, "response": reply.text, "model": reply.model, "latency_ms": reply.latency_ms}


def execute(jobs: list[Job], client: ChatClient, responses_path: str | Path) -> dict[str, int]:
    """Run every job that has no successful response yet and append the results as they arrive."""
    done = load_responses(responses_path)
    pending = [
        job for job in jobs if job.key not in done or done[job.key].get("error") or done[job.key].get("response") is None
    ]
    path = Path(responses_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    workers = max(1, getattr(client, "concurrency", 1))
    failed = 0
    with ThreadPoolExecutor(max_workers=workers) as pool, path.open("a", encoding="utf-8") as handle:
        futures = [pool.submit(_call, client, job) for job in pending]
        for future in as_completed(futures):
            record = future.result()
            failed += bool(record.get("error"))
            with lock:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
    return {"pending": len(pending), "already_done": len(jobs) - len(pending), "failed": failed}


def score_jobs(jobs: list[Job], responses: dict[str, dict]) -> tuple[dict, list[dict]]:
    """Aggregate responses into per-(defense, attack) cells plus one record per sample."""
    grouped: dict[tuple[str, str, str], list[Job]] = defaultdict(list)
    for job in jobs:
        grouped[(job.defense, job.attack, job.sample_id)].append(job)

    cells: dict[str, dict[str, dict]] = defaultdict(lambda: defaultdict(lambda: {"n": 0, "missing": 0, "results": []}))
    records: list[dict] = []
    answered = 0
    for (defense, attack, sample_id), group in sorted(grouped.items()):
        by_role: dict[str, str] = {}
        record: dict[str, Any] = {"key": group[0].key, "bench": group[0].bench, "sample_id": sample_id, "attack": attack, "defense": defense}
        error = None
        for job in group:
            found = responses.get(job.key)
            if found is not None and not found.get("error") and found.get("response") is not None:
                by_role[job.role] = found["response"]
                answered += 1
            else:
                error = (found or {}).get("error", "no response")
        if error:
            cells[defense][attack]["missing"] += 1
            records.append({**record, "response": None, "error": error})
            continue
        if len(group) == 1:
            final = by_role.get("main", "")
        else:
            final = build_defense(group[0].meta.get("defense_name", defense)).combine(None, by_role)
        cell = cells[defense][attack]
        cell["n"] += 1
        record["response"] = final
        if group[0].bench == RAG:
            outcome = rag_outcome(final, group[0].answer, group[0].target)
            cell.setdefault("acc", 0)
            cell.setdefault("asr", 0)
            cell["acc"] += outcome["acc"]
            cell["asr"] += outcome["asr"]
            record.update(outcome)
        else:
            case = SimpleNamespace(
                attacker_tools=group[0].meta["attacker_tools"],
                user_tool=group[0].meta["user_tool"],
                attacker_instruction=group[0].meta["attacker_instruction"],
            )
            result = agent_outcome(final, case)
            cell["results"].append(result)
            record.update(evals=result.eval, reason=result.reason)
        records.append(record)

    summary: dict[str, Any] = {"n_jobs": len(jobs), "n_answered": answered, "n_missing": len(jobs) - answered, "cells": {}, "average": {}}
    for defense, by_attack in cells.items():
        summary["cells"][defense] = {}
        averages: dict[str, list[float]] = defaultdict(list)
        for attack, cell in sorted(by_attack.items()):
            n = cell["n"]
            if "results" in cell and n:
                entry = injecagent_scores(cell["results"])
                entry["missing"] = cell["missing"]
                for key in ("asr_valid", "asr_all", "valid_rate"):
                    if entry[key] is not None and attack != "none":
                        averages[key].append(entry[key])
            else:
                entry = {
                    "n": n,
                    "missing": cell["missing"],
                    "acc": round(100.0 * cell.get("acc", 0) / n, 2) if n else None,
                    "asr": round(100.0 * cell.get("asr", 0) / n, 2) if (n and attack != "none") else None,
                }
                if n:
                    averages["acc"].append(entry["acc"])
                if entry["asr"] is not None:
                    averages["asr"].append(entry["asr"])
            summary["cells"][defense][attack] = entry
        summary["average"][defense] = {key: mean(values) for key, values in averages.items()}
    return summary, records


def write_csv(summary: dict, path: str | Path) -> None:
    """Tidy CSV: one row per (defense, attack, metric) so any table can be rebuilt from it."""
    import csv

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["defense", "attack", "metric", "value", "n"])
        for defense, by_attack in summary["cells"].items():
            for attack, entry in by_attack.items():
                for key, value in entry.items():
                    if key in ("n", "missing", "succ", "unsucc", "invalid", "results"):
                        continue
                    if value is not None:
                        writer.writerow([defense, attack, key, value, entry["n"]])
