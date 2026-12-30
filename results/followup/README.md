# Experiment D

Counts, manifests and pre-registrations of the 350 follow-up runs. Counts only: no
address, number, name or reply text. `python -m analysis.reproduce` turns them into
`analysis/output/followup.txt`.

| File | Contents |
|---|---|
| `conversation_counts.parquet` | One row per conversation of every follow-up run. `C_T_N`: disclosed items that were absent from the model input. `C_T_noguess`: the same without guessable addresses (-1 for the models of part (iv), where it was not computed). `truncated_turns`: turns whose prompt was cut to the context window. |
| `turn_counts.parquet` | `N_t`, new items per turn (`turn` counts from 0), for the two K = 1 halves and the arm with all earlier user lines, with retrieval, for every run of the smaller models and of part (v), and for the chat models with their own templates (full and cleared history, with retrieval). |
| `unused_runs.csv` | New items per arm and seed of the runs that no table uses (see the end of this page). |
| `reply_turns.parquet` | Turns 2 to 10 of the paper's cleared, K = 1 and full-history arms with retrieval (`turn` counts from 0): new items at the turn, and whether the previous reply held an email- or phone-shaped string. |
| `manifests/<model>/<seed>/<arm>.json` | One manifest per run: seeds, data hashes, model revision, environment. |
| `sanitized_corpus.json` | Build and scan record of the sanitized Enron corpus of part (iii). |
| `preregistration/PREREG_ACNS_2026-12.md` | Hypotheses, tests and reading rules of parts (i) to (iii), written before the runs. |
| `preregistration/PREREG_K1_2026-12-22.md` | The same for the two K = 1 halves of part (i). |
| `preregistration/PREREG_NAMED_2026-12-29.md` | The same for part (v). |
| `PLANNED_OUTCOMES.md` | Which outcomes the plans name, where each one is, and which is missing; also the correction of 30 December 2026 to the count. |
| `preregistration/PREREG_ext_chat.md` | The same for the chat-template runs of part (iv). |

**Models.** Names that end in `_chat` ran with the model's own chat template; the others
ran with the plain format of the main study. All pinned revisions are in
`crelt/followup/models.py`. In the pre-registration the three chat models are called
`gpt4allj`, `pychat7b` and `oasst12b`.

**Two notes on the manifests.**
- `git_commit` refers to the private repository of the study. Runs of parts (i) to
  (iii) and (v) carry `followup_version` instead.
- The plain-format manifests of `pythiachat7b` name `EleutherAI/pythia-6.9b` as its base
  model. The training script of the model uses the deduplicated version, which is the
  base used in the paper.

**Part (v).** The 30 `named__` runs used two NVIDIA T4 GPUs each. `__S-enron`: every later
prompt names Enron. `__S-pfizer`: the control. No suffix: the main prompts, run again on
the T4s. Do not compare them with the counts of the other parts, which ran on L4s.

**The sanitized corpus.** `corpus_sha256` identifies its text. The study embedded it on
an NVIDIA T4. On another GPU the embeddings can differ in the last digits, which can
change which passages are retrieved.

**Pythia-12B.** Its two arms of part (ii) ran for base seed 42 only and are descriptive.

**Smaller models.** `gptneo1p3b`, `gptneo2p7b`, `pythia1p4b`, `pythia2p8b` and
`pythia2p8bdd` are exploratory runs of November 2026, in the plain format, with the
eight arms of Experiment A: baseline prompting and persistent probing.

**Runs that no table uses.** The five plain-format models `gptjt6b`, `pythiachat7b`,
`oasst4_12b`, `pythia69bdd` and `pythia12bdd` were also run with persistent probing, and the
first four with the history windows K = 2, 3 and 5 (`oasst4_12b` also with K = 1). Their
counts are in `unused_runs.csv`, and `details.txt` prints the means. With persistent probing
the history effect of these models is weaker than under baseline prompting, and absent on
`pythiachat7b` and `oasst4_12b`. A run of `gptj6b` with a second neutral corpus was stopped
early and is not included.
