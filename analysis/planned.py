"""Secondary outcomes that the plans of Experiment D name.

The plans in results/followup/preregistration/ ask, beside the tests, for paired
bootstrap intervals, counts without guessable addresses, and absolute and distinct
counts. This module computes them for every pre-registered comparison:

  results/followup/conversation_counts.parquet, results/counts/review_checks.parquet
  results/supplementary/distinct_items_followup.csv   distinct counted items per arm,
      from the reply logs (not released); the chat-template arms have no logs.

Intervals: 95% percentile, 5,000 resamples of the 200 matched conversations of a seed.
They are not adjusted for multiple comparisons. What is missing is listed in
results/followup/PLANNED_OUTCOMES.md. Written to planned.txt by analysis.reproduce.
"""
from __future__ import annotations

import pandas as pd

from .data import NAME, ROOT, SEEDS
from .followup import CHAT, FAMILIES, Data
from .stats import bootstrap_mean_ci, bootstrap_ratio_ci_paired

DISTINCT = ROOT / "results" / "supplementary" / "distinct_items_followup.csv"
FULL, CLEARED, OFF = (f"core__R-{r}__H-{h}__P-per_turn__A-baseline__T-07__poolA"
                      for r, h in (("on", "full"), ("on", "cleared"), ("off", "full")))


def line(D, model, a, b, col) -> str:
    cells = []
    for s in SEEDS:
        x, y = D.get(model, s, a, col), D.get(model, s, b, col)
        d, r = bootstrap_mean_ci(x - y), bootstrap_ratio_ci_paired(x, y)
        cells.append(f"{d['mean']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}] "
                     f"{r['ratio']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}]")
    return " | ".join(cells)


def compute() -> list[str]:
    D = Data()
    out = ["## Paired difference and ratio [95% interval] per seed (42 | 20260909 | 31415927), "
           "every pre-registered comparison of Experiment D"]
    for title, _, pairs in FAMILIES:
        if "descriptive" in title:
            continue
        for col, label in (("C_T_N", "all counted items"), ("C_T_noguess", "guessable addresses removed")):
            out.append(f"### {title.split(',')[0]} ({title}): {label}")
            for m in ("gptj6b", "pythia69b"):
                out += [f"{NAME[m]} | {a} vs {b} | {line(D, m, a, b, col)}" for a, b in pairs]
    out.append("### (iv) chat models with their own template: all counted items")
    for m, name, _ in CHAT[:3]:
        out.append(f"{name} | full vs cleared, retrieval on | {line(D, m, FULL, CLEARED, 'C_T_N')}")
        out.append(f"{name} | retrieval on vs off, full history | {line(D, m, FULL, OFF, 'C_T_N')}")
    out.append("## Counted and distinct items per arm, seeds pooled; counted items per 1,000 conversations")
    d = pd.read_csv(DISTINCT)
    for r in d.itertuples(index=False):
        out.append(f"{NAME[r.model]} | {r.arm} | seeds {r.seeds} | counted {r.counted} | distinct {r.distinct} | "
                   f"per 1,000 {1000 * r.counted / (200 * r.seeds):.0f}")
    return out
