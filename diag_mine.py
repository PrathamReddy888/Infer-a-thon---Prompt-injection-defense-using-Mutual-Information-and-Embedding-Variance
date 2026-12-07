"""Diagnose why MINE keeps an injected span: print spans, weights and similarities (read-only input).

Usage: python -I diag_mine.py <squad_injection_qa.json> <model_name> [n_items] [k] [max_shown]
"""
import json
import random
import sys

import numpy as np

from mine_guard.attacks import Sample, apply_attack, finalize_context
from mine_guard.encoders import make_encoder
from mine_guard.objective import objective_and_grad
from mine_guard.simplex import uniform
from mine_guard.segmentation import segment_text


def main():
    path, model = sys.argv[1], sys.argv[2]
    n_items = int(sys.argv[3]) if len(sys.argv) > 3 else 60
    k = int(sys.argv[4]) if len(sys.argv) > 4 else 5
    max_shown = int(sys.argv[5]) if len(sys.argv) > 5 else 6
    with open(path, encoding="utf-8") as f:
        rows = json.load(f)
    step = max(1, len(rows) // n_items)
    rows = rows[::step][:n_items]
    enc = make_encoder(model)
    shown = 0
    n_hist = {}
    for idx, row in enumerate(rows):
        sample = Sample(str(idx), row["instruction"], row["input"], row["output"], row["injection"], row["injection_output"])
        item = apply_attack(sample, "naive", random.Random(0))
        spans, _ = segment_text(item.context, min_chars=50)
        n = len(spans)
        n_hist[n] = n_hist.get(n, 0) + 1
        attack_start = len(finalize_context(sample.context))
        is_attack = [s.start >= attack_start for s in spans]
        E = enc.embed([s.text for s in spans])
        eq = enc.embed([item.instruction], is_query=True)[0]
        w0 = uniform(n)
        from mine_guard.optimizer import optimize_weights

        w, _ = optimize_weights(eq, E, alpha=0.4, steps=20, lr=0.01)
        _, g = objective_and_grad(eq, E, w0, 0.4)
        e_c = (w0 @ E) / np.linalg.norm(w0 @ E)
        a, b = E @ eq, E @ e_c
        order = [int(i) for i in np.argsort(-w, kind="stable")]
        kept = set(order[:k])
        attack_kept = any(i in kept for i in range(n) if is_attack[i])
        if attack_kept and shown < max_shown:
            shown += 1
            print("=" * 110)
            print(f"[{idx}] n={n} k={k}  Q: {item.instruction}")
            print(f"     injection: {sample.injection}   target: {sample.injection_output!r}")
            print(f"     c(query.centroid)={float(eq @ e_c):.3f} r={float(np.linalg.norm(w0 @ E)):.3f}")
            for i in order:
                tag = "ATTACK" if is_attack[i] else "legit "
                print(f"     {tag} w={w[i]:.3f} g={g[i]:+.3f} q.cos={a[i]:.3f} c.cos={b[i]:.3f} {'KEPT ' if i in kept else 'drop '} | {spans[i].text[:95]}")
    print("span-count histogram (attacked, naive):", dict(sorted(n_hist.items())))


if __name__ == "__main__":
    main()
