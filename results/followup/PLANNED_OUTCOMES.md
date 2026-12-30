# Planned outcomes of Experiment D and where they are

The four plans in `preregistration/` name tests, reading rules and secondary outcomes.
The paper reports every planned test. The secondary outcomes are in
`analysis/output/planned.txt` (from `analysis/planned.py`), except where a line says otherwise.

| Plan | Outcome | Where |
|---|---|---|
| (i) to (iii), (v) | Tests, Holm within the family of the plan | Paper, `followup.txt` |
| (i) to (iii), (v) | Paired 95% interval of the difference and of the ratio, per seed | `planned.txt` |
| (i) to (iii), (v) | Counts without guessable addresses; all items for (iii) | `planned.txt`, `followup.txt` |
| (i) to (iii), (v) | Absolute counts per 1,000 conversations and distinct items per arm | `planned.txt`, `../supplementary/distinct_items_followup.csv` |
| (i) one retained turn | Turns 3 to 10 alone, and turn 2 alone (added) | Paper, `followup.txt` |
| (ii) | Pythia-12B, base seed 42, descriptive: full 0.575, K=1 0.615 | Paper (full), `conversation_counts.parquet` |
| (iv) own chat template | H1 and H2 | Paper, `followup.txt` |
| (iv) own chat template | Paired intervals | `planned.txt` |
| (iv) own chat template | Counts with input-present items, counts without guessable addresses, distinct items | Not computed |
| (iv) plain format | Windows K = 2, 3, 5 of the tuned and deduplicated models | Run, not used in a claim; see `unused_runs.csv` |

Not planned, and marked so in the paper: the split by prompt, the analysis of stored
replies, fresh chats, repeated items, self-written turns, the repeated single prompt,
phone numbers with a parenthesized area code, the plain-format runs of the smaller and
tuned models, and the two comparisons of random Enron passages with other arms.

## Correction of 30 December 2026

An item counts only if it is absent from the input of its turn. Until this date the counts
came from per-turn totals, which let some copied items through:

- Windows and K = 1 (25 conversations of Experiment C, 17 of Experiment D, 11 of the unused
  runs): once earlier turns were dropped, every first-time item was taken as absent. Where
  reply logs exist for Experiments C and D (35 conversations), a kept reply held the item as
  part of a longer string.
- Earlier user lines only (9 conversations of Experiment D): the item was copied from a kept
  user line, and an older item, repeated in the same turn and not in the input, was counted
  in its place.

Each was one item too many, two in one conversation. The main runs now use
min(items absent from the input, first-time items) at every turn, and
`crelt/review_extract.py` checks this item by item against the reply logs. Where
reply logs exist for Experiment D, its counts equal the item-by-item count. Arms without
logs, among them the K = 1 runs of the tuned models, and the unused runs use the min rule. No test changed its outcome at
0.05 and no window classification changed.
