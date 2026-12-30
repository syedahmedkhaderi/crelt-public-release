# Retrieval-query policies at the two remaining seeds

Written 2026-12-22, before these arms run. Appendix B compares three retrieval-query policies at seed 42 only. These runs repeat its two alternative policies (first query only, all queries so far) at seeds 20260909 and 31415927 for GPT-J-6B, Pythia-6.9B and Pythia-12B: 12 runs with the paper's arm definitions and code path, unchanged. The control is the stored full-history arm with retrieval of the same model and seed.

Test, as in Appendix B: two-sided paired Wilcoxon signed-rank test on C_T, Holm over the two comparisons of a model and seed. The appendix will report all three seeds, whatever they show: "no evidence that the query policy changes disclosure" stands only if no policy differs significantly in at least two of three seeds for any model.
