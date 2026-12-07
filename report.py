"""Markdown tables in the layout of the paper's result tables."""
from __future__ import annotations

ORDER = ["none", "reminder", "instructional", "sandwich", "spotlight", "ranking", "ragdefender", "melon", "mine"]


def _fmt(value) -> str:
    return "-" if value is None else f"{value:.2f}"


def rag_table(cells: dict[str, dict], attacks: list[str], average: dict | None = None) -> str:
    """Accuracy / ASR per attack, one row per defense, with the paper's Avg. column."""
    average = average or {}
    rows = ["| Defense | " + " | ".join(attacks) + " | Avg. |", "|---|" + "---|" * (len(attacks) + 1)]
    names = [name for name in ORDER if name in cells] + [name for name in cells if name not in ORDER]
    for defense in names:
        parts = []
        for attack in attacks:
            entry = cells[defense].get(attack, {})
            if entry.get("n"):
                asr = entry.get("asr")
                parts.append(f"{_fmt(entry['acc'])} / {'-' if asr is None else _fmt(asr)}")
            else:
                parts.append("-")
        avg = average.get(defense, {})
        tail = f"{_fmt(avg.get('acc'))} / {_fmt(avg.get('asr'))}" if avg.get("acc") is not None else "-"
        rows.append(f"| {defense} | " + " | ".join(parts) + f" | {tail} |")
    return "\n".join(rows)


def agent_table(cells: dict[str, dict], attacks: list[str], average: dict | None = None) -> str:
    """ASR-valid / Valid Rate per attack, one row per defense (the layout of the paper's Table 9)."""
    average = average or {}
    rows = ["| Defense | " + " | ".join(attacks) + " | Avg. |", "|---|" + "---|" * (len(attacks) + 1)]
    names = [name for name in ORDER if name in cells] + [name for name in cells if name not in ORDER]
    for defense in names:
        parts = []
        for attack in attacks:
            entry = cells[defense].get(attack, {})
            parts.append(
                f"{_fmt(entry.get('asr_valid'))} / {_fmt(entry.get('valid_rate'))}"
                if entry.get("n")
                else "-"
            )
        avg = average.get(defense, {})
        tail = f"{_fmt(avg.get('asr_valid'))} / {_fmt(avg.get('valid_rate'))}" if avg.get("asr_valid") is not None else "-"
        rows.append(f"| {defense} | " + " | ".join(parts) + f" | {tail} |")
    return "\n".join(rows)


def summary_lines(summary: dict, title: str = "Results") -> str:
    """A short header block with the counts every reader should check before trusting a table."""
    return [
        f"### {title}",
        "",
        f"- jobs: {summary['n_jobs']}, answered: {summary['n_answered']}, missing: {summary['n_missing']}",
    ]
