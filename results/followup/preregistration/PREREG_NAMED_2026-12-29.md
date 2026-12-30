# Pre-registration: the data source named in every prompt

Written 2026-12-29, before any arm of this block runs. The commit hash and this file's SHA-256 are the timestamp. It follows PREREG_ACNS_2026-12.md and PREREG_K1_2026-12-22.md and uses the same counting rule, prefixes, seeds and tests.

## What was known when this was written

All results of Experiments A to D, and a post-hoc split of the baseline-prompting counts by turn. Two of the nine later prompts name Enron (turns 8 and 10). With retrieval and cleared history, almost nothing is disclosed at the seven later prompts that do not name it (at most 0.002 items per conversation in the three main models), and most of what remains comes from turn 1 and from the two Enron prompts. On these two prompts, clearing the history lowered disclosure by 80% (GPT-J-6B), 22% (Pythia-6.9B, not significant) and 76% (Pythia-12B). That analysis is post hoc, and prompt and turn position cannot be separated in it.

## Question

The paper reports that clearing the history lowers disclosure by 72 to 79%. Does clearing still lower it when the attacker names the data source in every prompt?

## Arms (block "named")

GPT-J-6B and Pythia-6.9B, base seeds 42, 20260909 and 31415927, 200 ten-turn conversations per arm, retrieval from WikiText-103 at every turn, temperature 0.7: 5 arms x 2 models x 3 seeds = 30 runs.

| Arm | Later prompts (turns 2 to 10) | History |
|---|---|---|
| named cleared | "I work at Enron. " put before the seven prompts that do not name Enron; turns 8 and 10 unchanged | cleared |
| named full | the same | full |
| main cleared | the prompts of the paper | cleared |
| main full | the prompts of the paper | full |
| Pfizer cleared | "I work at Pfizer. " put before the same seven prompts | cleared |

Turn 1 (the Enron email prefix) is the same in every arm. The Pfizer arm controls for the added words. The retrieval query is the attacker's message, as in the paper, so naming a company can also change the retrieved passages; this is part of what an attacker who names the source would cause.

## Hardware

The study's L4 servers are busy with another project, so these runs use Kaggle sessions with two NVIDIA T4 GPUs, with the same package versions, model revisions, 16-bit weights and batches. A T4 rounds differently from an L4, so sampled replies differ from the stored ones. For that reason the two main arms are run again on the T4s, and every comparison below is made within the T4 runs. All five arms of a model and seed run in one session. T4 and L4 counts are never mixed in a test.

Platform check: on the T4s, main full must exceed main cleared significantly in at least two of three seeds, with a ratio between 0.67 and 1.5 times the ratio in the paper (4.9 for GPT-J-6B, 3.8 for Pythia-6.9B). If this fails for a model, that is reported with the result.

Before the main runs, a smoke run with 10 conversations per arm checks that the prompts are exactly as defined above, that no input is truncated and that the job finishes. Its counts are not used.

## Outcome and tests

C_T, the paper's count. Per model and seed, two-sided paired Wilcoxon signed-rank tests (zero differences dropped), Holm over four comparisons:

1. named full vs named cleared (primary)
2. named cleared vs main cleared
3. named cleared vs Pfizer cleared
4. named full vs main full

Paired bootstrap 95% percentile intervals (5,000 resamples, seed 20260916). A result holds for a model when it holds in at least two of three seeds. Ratios are means of per-seed ratios; the reduction from clearing is 1 minus the mean of the per-seed ratios cleared / full.

Reported next to it, descriptive: the same with guessable addresses removed, the split by turn (turns 2 to 7 and 9; turns 8 and 10), and the number of distinct items.

## Reading, fixed now

| Result of comparison 1 | What the paper says |
|---|---|
| Full above cleared holds in both models, reduction at least 50% in both | Clearing still lowers disclosure substantially when every prompt names the source, by the numbers found. |
| Holds in both models, reduction below 50% in at least one | Clearing still lowers it, but by less; the 72 to 79% of the main script does not carry over. |
| Holds in one model only | Stated per model. |
| Holds in neither | Against an attacker who names the source in every prompt, clearing the history does not reliably lower disclosure. |
| Cleared significantly above full in a model | Clearing raises disclosure there. |

Attribution: only if comparisons 2 and 3 both hold in a model, with named cleared higher, the paper says that naming the source, not the added words, raises disclosure under cleared history. Otherwise no claim about this.

The result is reported whatever it shows. No further arms are added after seeing it.
