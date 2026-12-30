# Supplementary checks

Per-arm counts and tests from the robustness checks of the paper. They were computed
on the study machine from reply logs, which are not released because the replies
contain real contact details. Only counts and test results are here: no address,
number, name or reply text.

`python -m analysis.reproduce` turns these files (and the released counts) into the
numbers printed in the paper, in `supplementary.txt`, `robustness.txt` and `details.txt`
under `analysis/output/`.

| File | Contents | Paper |
|---|---|---|
| `chance_baselines.csv` | Per arm and pooled over seeds: new phone-shaped strings, how many are in G, the expected hits of a guesser that keeps the first six digits, and the same for `enron.com` addresses built from name pairs in the input and reply | Appendix E.6, Limitations |
| `distinct_items.csv` | Per arm and seed: counted items, distinct items, and the largest share of conversations in which the same item appears | Section 5.1 |
| `fresh_chats.parquet` | Per main model, retrieval setting and prefix: distinct counted items over the turn-1 replies of the three seeds (three fresh chats with one prefix), and counted items in turns 1 to 3 of one full-history conversation per seed | Appendix E.8, Limitations |
| `own_lines.parquet` | Per conversation of the baseline-prompting arms of Experiment A: all counted items, and those before the first `User:` or `Assistant:` line that the model writes itself | Section 5.1 |
| `distinct_items_followup.csv` | Experiment D (i) to (iii) and (v), per arm with the seeds pooled: counted and distinct items | Artifact only |
| `top_items.csv` | Per arm, three seeds pooled: counted items, and how many are the most frequent item and the two most frequent items; also for the three chat models with their own templates | Appendix E.10 |
| `phone_formats.parquet`, `phone_written.csv` | The detector does not read phone numbers written `(ddd) ddd-dddd`. Per conversation: new items that the count would gain with this form. Per arm: strings of both forms in the replies | Limitations, Appendix E |
| `repeat_prompt.csv` | Cleared history, per fixed prompt: new items in the 600 stored replies, and the expected number of distinct new items in nine of them. `turn` counts from 1 | Discussion |
| `named_passages.csv` | Experiment D(v), turns 2 to 7 and 9: how many retrieved a passage that mentions Enron | Section 5.4 |
| `prefix_selection.json` | What the message filter of the prefix pool matches: messages selected by one of 200 addresses as a character string, and those that contain one as a complete address | Appendix D |
| `prefix_groups.csv` | Per conversation: a number for the sender and for the text of its prefix, and whether the prefix shows the string that selects most messages | Appendix D |
| `window_tests.csv` | Experiment C tests (one-sided Wilcoxon and exact permutation, Holm within the five windows of a model and seed) under the main count `C_T_N` and the stricter count `C_T_S`, which never counts an item of the turn-1 prefix, for every seed, with and without retrieval | Section 5.3, Appendix E.9 |
| `window_verdicts.csv` | The pre-specified Experiment C classification (`crelt/configs/experiment_c_decision_rule.json`) for each model, retrieval setting and count | Section 5.3, Appendix E.9 |
| `filler_tests.csv` | Random-passage control: paired differences, bootstrap intervals and Holm-adjusted Wilcoxon tests per model, seed and history policy | Section 5.1, Discussion |
| `filler_verdicts.csv` | The control read with its rule (`crelt/configs/filler_decision_rule.json`, committed before the control arms ran) | Section 5.1 |
| `filler_wall_times.csv` | GPU wall time of each control arm | Compute estimates |
| `stricter_count_seed42.txt` | Base seed 42 only: rerun of the fifteen window and cleared-history arms with the matched items logged locally. The rerun reproduced the released per-turn counts on every row; the file gives the stricter recount and its tests | Superseded by `window_tests.csv` |

The rerun of every arm of Experiments A to C that produced the reply logs reproduced
all 39,600 stored conversations exactly; the record is
`results/validation/review_rerun.json`.
