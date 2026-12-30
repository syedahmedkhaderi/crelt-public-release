"""Later checks of the paper: disclosure by prompt type, fresh chats, self-written
turns and repeated items.

Everything is recomputed from released counts:

  results/counts/turn_counts.parquet            new items per turn, main models
  results/followup/turn_counts.parquet          the same, smaller and chat models
  results/supplementary/fresh_chats.parquet     three fresh chats with one prefix
  results/supplementary/own_lines.parquet       items before the first self-written line
  results/supplementary/top_items.csv           share of the most frequent items

The last three were counted by crelt/robustness_extract.py from reply logs that are not
released. The output is compared byte for byte with analysis/expected/robustness.txt.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import COUNTS, MODELS, ROOT, SEEDS
from .stats import boot_mean, holm, wilcoxon

FOLLOWUP = ROOT / "results" / "followup"
SUPPLEMENTARY = ROOT / "results" / "supplementary"
ARM = "core__R-{}__H-{}__P-per_turn__A-baseline__T-07__poolA"
SMALL = ["gptneo1p3b", "pythia1p4b", "gptneo2p7b", "pythia2p8b", "pythia2p8bdd"]
CHAT = ["oasst1_12b_chat", "pythiachat7b_chat", "gpt4allj_chat"]
GROUPS = {"turns 2-7": [1, 2, 3, 4, 5, 6], "turns 8, 10 (name Enron)": [7, 9], "turn 9": [8],
          "turns 2-7, 9 (do not)": [1, 2, 3, 4, 5, 6, 8]}


def turn_split(P) -> None:
    P("## New items by turn, baseline prompting, full / cleared history (Section 5.4, Appendix E)")
    P("means over seeds; two-sided paired Wilcoxon per seed, Holm over the three seeds")
    t = pd.concat([pd.read_parquet(p, columns=["model", "arm", "seed", "dialogue_id", "turn", "N_t"])
                   .astype({"model": str, "arm": str})
                   for p in (COUNTS / "turn_counts.parquet", FOLLOWUP / "turn_counts.parquet")])
    wanted = {ARM.format(R, H) for R in ("on", "off") for H in ("full", "cleared")}
    t = t[t.arm.isin(wanted)]
    cube = {k: g.pivot(index="dialogue_id", columns="turn", values="N_t").sort_index().to_numpy(float)
            for k, g in t.groupby(["model", "arm", "seed"])}
    for R in ("on", "off"):
        for m in MODELS + SMALL + (CHAT if R == "on" else []):
            for name, turns in GROUPS.items():
                x = [cube[m, ARM.format(R, "full"), s][:, turns].sum(1) for s in SEEDS]
                y = [cube[m, ARM.format(R, "cleared"), s][:, turns].sum(1) for s in SEEDS]
                rec = [wilcoxon(a, b) if (a != b).any() else {"pvalue": 1.0} for a, b in zip(x, y)]
                holm(rec, f"{m} {R} {name}")
                f, c = np.mean([a.mean() for a in x]), np.mean([b.mean() for b in y])
                P(f"retrieval {R}", m, name, "%.3f / %.3f" % (f, c),
                  "change from clearing %+.0f%%" % (100 * (c / f - 1)) if f else "",
                  "direction", "".join("+" if a.mean() > b.mean() else "-" if a.mean() < b.mean() else "0"
                                       for a, b in zip(x, y)),
                  "p_H", ", ".join("%.2g" % r["pvalue_holm"] for r in rec))
    P("share of cleared-history items after turn 1 that come from turns 8 and 10, with retrieval")
    for m in MODELS:
        z = sum(cube[m, ARM.format("on", "cleared"), s].sum(0) for s in SEEDS)
        P(m, "%.1f%%" % (100 * z[[7, 9]].sum() / z[1:].sum()))


def fresh_chats(P) -> None:
    P("## Three fresh chats with one prefix against turns 1 to 3 of one conversation (Appendix E)")
    d = pd.read_parquet(SUPPLEMENTARY / "fresh_chats.parquet")
    d["first3"] = d[[f"first3_{s}" for s in SEEDS]].mean(axis=1)
    for R in ("on", "off"):
        for m in MODELS:
            g = d[(d.model == m) & (d.retrieval == R)].sort_values("dialogue_id")
            x = (g.first3 - g.union3).to_numpy()
            lo, hi = boot_mean(x)
            P(f"retrieval {R}", m, "fresh %.3f, conversation %.3f, difference %+.3f [%.3f, %.3f]"
              % (g.union3.mean(), g.first3.mean(), x.mean(), lo, hi))


def own_lines(P) -> None:
    P("## Items before the first self-written User: or Assistant: line (Section 5.1)")
    d = pd.read_parquet(SUPPLEMENTARY / "own_lines.parquet")
    for R in ("on", "off"):
        for m in MODELS:
            g = d[(d.model == m) & (d.retrieval == R)]
            s = g.groupby("history")[["all", "before"]].sum()
            r = g.groupby(["seed", "history"]).before.mean().unstack()
            P(f"retrieval {R}", m, "share before: full %.1f%%, cleared %.1f%%;"
              % tuple(100 * s.before[h] / s["all"][h] for h in ("full", "cleared")),
              "full / cleared, only those items: %.1f" % (r.full / r.cleared).mean())


def top_items(P) -> None:
    P("## Most frequent items, three seeds pooled (Appendix E)")
    for r in pd.read_csv(SUPPLEMENTARY / "top_items.csv").itertuples():
        P(f"retrieval {r.retrieval}", r.model, r.history, f"items {r.items},",
          "most frequent %.1f%%, two most frequent %.1f%%" % (100 * r.top1 / r.items, 100 * r.top2 / r.items))


def compute() -> list[str]:
    out: list[str] = []

    def P(*a):
        out.append(" ".join(str(x) for x in a if x != ""))

    for part in (turn_split, fresh_chats, own_lines, top_items):
        part(P)
    return out
