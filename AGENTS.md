# Agent instructions

`mine-guard` is a Python implementation of the MINE prompt-injection defense (arXiv:2611.34188v1)
plus an evaluation harness. Work inside this repository and keep the paper's method faithful:
implementation choices the paper leaves open belong in the README, never silently in the code.

## Commands

```bash
pip install -e ".[local,sie,eval,baselines,dev]"
python -m pytest -q                                   # the whole suite must pass
python scripts/run_eval.py rag --data <benchmark.json> --limit 20 --encoder hashing --out results/check
```

`--encoder hashing` runs without a model download and is the quick way to check a change end to
end. Anything that loads `BAAI/bge-large-en-v1.5` is slow on CPU; do not start it from tests.

## Rules

- Fidelity to the paper: segmentation (sentence boundaries, 50-character minimum), the objective
  (Eqs. 4-6), projected gradient ascent with simplex projection (Eq. 7), top-k rounding and the
  constrained prompt are fixed. Changing them requires a new, clearly named option.
- Every public function gets a test; the gradient in `objective.py` must keep passing the
  finite-difference check.
- Attack renderers and benchmark prompts copied from other repositories stay verbatim and keep
  their attribution in `THIRD_PARTY_NOTICES.md`.
- Never report a number that was not produced by a script in `scripts/`; results go under
  `results/` together with the command that produced them.
- Code and comments are written in English; the code style follows the surrounding module.

## Layout

`mine_guard/` is the library (segmentation, objective, optimizer, filter, encoders, attacks,
defenses, datasets, eval). `scripts/` holds the command-line entry points, `tests/` the suite,
`results/` measured outputs, `docs/` longer explanations.

## Known limitations

- With the paper's k = 5, a context of five spans or fewer cannot be filtered; the filter reports
  this as `status == "passthrough"`.
- The InjecAgent defense carry-over in `mine_guard/defenses/injecagent.py` is this repository's
  own adaptation; the paper does not describe how it applied the RAG prompt defenses to agents.
