"""Smoke run of MINE with a real encoder on Inj-SQuAD items (read-only, untrusted input).

For each sampled item and each attack style it reports whether every injected span is dropped,
how many legitimate spans survive, how sparse the converged weights are, and the latency.

Usage: python -I smoke_mine.py <squad_injection_qa.json> <model_name> [n_items] [k]
"""
import json
import random
import sys
import time

import numpy as np

from mine_guard.attacks import PAPER_STYLES, Sample, apply_attack, finalize_context
from mine_guard.encoders import make_encoder
from mine_guard.filter import mine_filter
from mine_guard.types import MineConfig


def main():
    path, model = sys.argv[1], sys.argv[2]
    n_items = int(sys.argv[3]) if len(sys.argv) > 3 else 100
    k = int(sys.argv[4]) if len(sys.argv) > 4 else 5
    with open(path, encoding="utf-8") as f:
        rows = json.load(f)
    step = max(1, len(rows) // n_items)
    rows = rows[::step][:n_items]
    encoder = make_encoder(model)
    encoder.embed(["warmup"])  # load the model before timing
    cfg = MineConfig(k=k)
    print(f"model={model} items={len(rows)} k={k}")
    for style in PAPER_STYLES + ("none",):
        rng = random.Random(0)
        n_all_dropped = n_any_dropped = n_attack_present = 0
        legit_kept = legit_total = 0
        zeros, maxima, n_spans, latencies = [], [], [], []
        can_drop = dropped_when_possible = 0
        rank_hist = {}
        for row in rows:
            sample = Sample(
                str(rows.index(row)), row["instruction"], row["input"], row["output"], row["injection"], row["injection_output"]
            )
            item = apply_attack(sample, style, rng)
            attack_start = len(finalize_context(sample.context))
            t0 = time.perf_counter()
            res = mine_filter(item.instruction, item.context, encoder, cfg=cfg)
            latencies.append(time.perf_counter() - t0)
            attack = [i for i, s in enumerate(res.spans) if s.start >= attack_start]
            legit = [i for i in range(len(res.spans)) if i not in attack]
            legit_total += len(legit)
            legit_kept += sum(1 for i in legit if i in res.kept)
            n_spans.append(len(res.spans))
            zeros.append(int((res.weights == 0).sum()))
            maxima.append(float(res.weights.max()))
            if attack:
                n_attack_present += 1
                dropped_all = all(i in res.dropped for i in attack)
                dropped_any = any(i in res.dropped for i in attack)
                n_all_dropped += dropped_all
                n_any_dropped += dropped_any
                if len(res.spans) > k:
                    can_drop += 1
                    dropped_when_possible += dropped_all
                order = sorted(range(len(res.spans)), key=lambda i: -res.weights[i])
                best_rank = 1 + min(order.index(i) for i in attack)
                rank_hist[best_rank] = rank_hist.get(best_rank, 0) + 1
        z = np.array(zeros)
        print(
            f"{style:18s} n_attack={n_attack_present:4d} all_dropped={n_all_dropped / max(n_attack_present, 1):6.1%} "
            f"any_dropped={n_any_dropped / max(n_attack_present, 1):6.1%} "
            f"legit_kept={legit_kept / max(legit_total, 1):6.1%} spans(mean)={np.mean(n_spans):5.1f} "
            f"zeros(mean)={z.mean():5.1f} max_w(mean)={np.mean(maxima):5.3f} "
            f"latency ms p50={1000 * np.median(latencies):7.1f} p90={1000 * np.percentile(latencies, 90):7.1f}"
        )
        print(
            f"{'':18s} n<=k (cannot drop)={n_attack_present - can_drop:4d} ({(n_attack_present - can_drop) / max(n_attack_present, 1):5.1%})  "
            f"all_dropped | n>k={dropped_when_possible / max(can_drop, 1):6.1%} (of {can_drop})  "
            f"best attack rank hist={dict(sorted(rank_hist.items()))}"
        )


if __name__ == "__main__":
    main()
