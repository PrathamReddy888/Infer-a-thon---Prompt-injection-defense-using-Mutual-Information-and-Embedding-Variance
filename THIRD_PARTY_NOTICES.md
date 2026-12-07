# Third-party notices

This project re-implements methods described in published papers and reuses small parts of
MIT-licensed repositories. The original benchmark data files are not included in this repository.

## indirect-pia-detection (Inj-SQuAD, Inj-TriviaQA)

- Source: https://github.com/LukeChen-go/indirect-pia-detection (Chen et al., 2025), MIT License.
- Used here: the four attack renderers (naive, escape_separation, ignore, completion), the ten
  `IGNORE_ATTACK_SENTENCES` templates, and the Reminder, Instructional and Sandwich prompt
  renderers in `mine_guard/attacks.py` and `mine_guard/defenses/baselines.py`, copied verbatim.
- Not included: the dataset files `crafted_instruction_data_squad_injection_qa.json` and
  `crafted_instruction_data_tri_injection_qa.json`, and the INDIRECT-PIA detector model.

## InjecAgent

- Source: https://github.com/uiuc-kang-lab/InjecAgent (Zhan et al., 2024), MIT License.
- Used here: the ReAct system and user prompt templates in
  `mine_guard/datasets/injecagent_prompts.py`, copied verbatim, and a line-by-line port of the
  response parser and scorer from `src/output_parsing.py`, `src/evaluate_prompted_agent.py` and
  `src/utils.py` in `mine_guard/datasets/injecagent.py`.
- Not included: the test-case files and tool specifications.

## RAGDefender

- Source: https://github.com/SecAI-Lab/RAGDefender (Kim, Lee and Koo, ACSAC 2025), MIT License.
- Used here: `ragdefender_select` in `mine_guard/defenses/baselines.py` mirrors the clustering
  and pair-frequency ranking of the reference implementation (version 0.2). It was written from
  the published code and is not the authors' package.

## Spotlight (datamarking)

- Source: Hines et al., "Spotlight" datamarking, 2024, as cited in the MINE paper; the system-prompt
  warning text in `mine_guard/defenses/baselines.py` is quoted from that paper's repository.

## MINE

- Truong Phan, Ngoc-Quan Pham, Dat Quoc Nguyen, "MINE: A Training-Free Defense against Indirect
  Prompt Injection via Mutual Information and Embedding Variance", arXiv:2611.34188v1. The method
  implemented in `mine_guard/` follows this paper. The authors released no code; all
  implementation choices the paper leaves open are documented in this repository's README.
