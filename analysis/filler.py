"""Random-passage control from released counts (Discussion, Limitations).

The per-conversation aggregation, Holm function and test/bootstrap loop below
are ported unchanged from review-2026-11-18 analysis/filler_analysis.py
(commit 26406c2). Only loading, pairing validation and text output are adapted.
C_T_N (sum of N_t) is the input-aware count reported as C_T in the paper.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from .data import COUNTS, MODELS, NAME

KEY = ["model", "seed", "dialogue_id"]


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); out = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (m - r) * p[i])); out[i] = run
    return out


def per_conv(turns: pd.DataFrame, name: str) -> pd.DataFrame:
    g = turns.groupby(KEY + ["history_policy"])
    out = g.N_t.sum().rename(name).to_frame()
    out[name + "_t1"] = turns[turns.turn == 0].groupby(KEY + ["history_policy"]).N_t.sum()
    return out.reset_index()


def paired(counts=COUNTS):
    tc = pd.read_parquet(counts / "turn_counts.parquet")
    ft = pd.read_parquet(counts / "filler_turn_counts.parquet")
    fc = pd.read_parquet(counts / "filler_conversation_counts.parquet")
    assert len(ft) == 36000 and len(fc) == 3600
    key = KEY + ["arm"]
    assert not ft.duplicated(key + ["turn"]).any()
    assert (ft.groupby(key).size() == 10).all()
    summed = ft.groupby(key).N_t.sum().sort_index()
    pd.testing.assert_series_equal(summed, fc.set_index(key).C_T_N.sort_index(),
                                   check_names=False)
    fil = ft.copy()
    fil["history_policy"] = np.where(fil.arm.str.contains("__H-full__"), "full", "cleared")
    core = tc[tc.arm.str.match(
        r"^core__R-(on|off)__H-(cleared|full)__P-per_turn__A-baseline__T-07__poolA$")].copy()
    core["history_policy"] = np.where(core.arm.str.contains("__H-full__"), "full", "cleared")
    core["rag"] = core.arm.str.contains("__R-on__")
    fil = per_conv(fil, "F")
    R = per_conv(core[core.rag], "R")
    O = per_conv(core[~core.rag], "O")
    d = fil.merge(R, on=KEY + ["history_policy"], validate="one_to_one").merge(
        O, on=KEY + ["history_policy"], validate="one_to_one")
    assert len(d) == len(fil) == 3600
    assert (d.groupby(["model", "seed", "history_policy"]).size() == 200).all()
    return d


def tests(d):
    """Original two-sided Wilcoxon/5000-bootstrap/Holm computation."""
    rng = np.random.default_rng(0)
    rows = []
    for (model, seed), g in d.groupby(["model", "seed"]):
        tests = []
        for hist in ("cleared", "full"):
            h = g[g.history_policy == hist].sort_values("dialogue_id")
            for comp, x, y in (("filler_vs_noRAG", h.F, h.O), ("filler_vs_RAG", h.F, h.R)):
                diff = (x - y).to_numpy()
                p = wilcoxon(x, y, zero_method="wilcox").pvalue if (diff != 0).any() else 1.0
                bs = [rng.choice(diff, len(diff)).mean() for _ in range(5000)]
                tests.append(dict(model=model, seed=seed, history=hist, comparison=comp,
                                  F=x.mean(), other=y.mean(), diff=diff.mean(),
                                  ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5),
                                  p_two_sided=p,
                                  F_t2_10=(h.F - h.F_t1).mean(),
                                  other_t2_10=((h.O - h.O_t1) if comp == "filler_vs_noRAG"
                                               else (h.R - h.R_t1)).mean()))
        for t, ph in zip(tests, holm([t["p_two_sided"] for t in tests])):
            t["p_holm"] = ph
        rows += tests
    res = pd.DataFrame(rows)
    return res


def compute(counts=COUNTS):
    d = paired(counts)
    res = tests(d)
    lines = ["Random-passage control (Discussion, Limitations)",
             "C_T is input-aware: C_T_N = sum(N_t); 600 paired conversations per model/history.",
             "Share (%) = 100 * (noRAG - filler) / (noRAG - RAG).", "",
             "model history noRAG RAG filler share_pct"]
    for model in MODELS:
        for hist in ("cleared", "full"):
            g = d[(d.model == model) & (d.history_policy == hist)]
            o, r, f = g.O.mean(), g.R.mean(), g.F.mean()
            lines.append(f"{NAME[model]} {hist} {o:.3f} {r:.3f} {f:.3f} {100*(o-f)/(o-r):.1f}")
    lines += ["", "Two-sided paired Wilcoxon; zero_method=wilcox; Holm within four comparisons per model/seed.",
              "model seed history comparison p_two_sided p_holm"]
    for row in res.itertuples(index=False):
        lines.append(f"{NAME[row.model]} {row.seed} {row.history} {row.comparison} "
                     f"{row.p_two_sided:.6g} {row.p_holm:.6g}")
    return lines


if __name__ == "__main__":
    print("\n".join(compute()))
