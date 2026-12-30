"""Paper numbers that come from the supplementary checks.

Everything here is recomputed from released files:

  results/counts/conversation_counts.parquet   prompt-blind count C_T, Experiment C
  results/counts/filler_conversation_counts.parquet   random-passage control
  results/counts/review_checks.parquet         enron.com precision, new-string check
  results/supplementary/chance_baselines.csv   chance baselines (Appendix E.6)
  results/supplementary/distinct_items.csv     distinct items per arm (Section 5.1)
  results/supplementary/window_tests.csv       stricter recount (Appendix E.9)

The three CSV files hold per-arm counts and tests computed on the study machine from
reply logs that are not released (they contain real contact details); this module
turns them into the numbers printed in the paper. The output is compared byte for
byte with analysis/expected/supplementary.txt.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import COUNTS, MODELS, NAME, ROOT, SEEDS
from .stats import arm, holm, verdict, wilcoxon

SUPPLEMENTARY = ROOT / "results" / "supplementary"
CORE_BASELINE = r"^core__R-(on|off)__H-(cleared|full)__P-per_turn__A-baseline__T-07__poolA$"


def _core(R, H):
    return dict(block="core", A="baseline", R=R, H=H)


def _arm_name(R, H):
    return f"core__R-{R}__H-{H}__P-per_turn__A-baseline__T-07__poolA"


def prompt_blind(c: pd.DataFrame, P) -> None:
    P("## Prompt-blind count C_T (input-present items included), Experiment A, "
      "with retrieval: full / cleared history, per seed and seed mean (Section 5.1)")
    for m in MODELS:
        r = [arm(c, m, s, **_core("on", "full")).C_T.mean()
             / arm(c, m, s, **_core("on", "cleared")).C_T.mean() for s in SEEDS]
        P(NAME[m], " ".join("%.3f" % x for x in r), "mean %.2f" % np.mean(r))

    P("## Experiment C verdict under the prompt-blind count C_T, with retrieval "
      "(same tests and rule as intervals.txt; Section 5.3, Appendix E.9)")
    for m in MODELS:
        by_seed = {}
        for s in SEEDS:
            ref = arm(c, m, s, **_core("on", "full")).C_T.to_numpy(float)
            recs = []
            for k in (0, 1, 2, 3, 5):
                sel = (_core("on", "cleared") if k == 0 else
                       dict(block="window", A="baseline", R="on", H="w%d" % k))
                x = arm(c, m, s, **sel).C_T.to_numpy(float)
                rec = wilcoxon(x, ref, alternative="less", zero_method="wilcox",
                               family="prompt-blind window", note=f"K={k}")
                rec["K"] = k
                rec["point_reduction"] = float(ref.mean() - x.mean())
                recs.append(rec)
            by_seed[s] = holm(recs, "prompt-blind window")
        P(NAME[m], "verdict", verdict(by_seed))


def control_history_ratio(P) -> None:
    f = pd.read_parquet(COUNTS / "filler_conversation_counts.parquet")
    f["history"] = np.where(f.arm.str.contains("__H-full__"), "full", "cleared")
    means = f.groupby(["model", "seed", "history"]).C_T_N.mean().unstack()
    P("## Random-passage control: full / cleared history, per seed and seed mean "
      "(Section 5.1)")
    for m in MODELS:
        r = [means.loc[(m, s), "full"] / means.loc[(m, s), "cleared"] for s in SEEDS]
        P(NAME[m], " ".join("%.3f" % x for x in r), "mean %.1f" % np.mean(r))


def chance_baselines(rc: pd.DataFrame, P) -> None:
    cb = pd.read_csv(SUPPLEMENTARY / "chance_baselines.csv")
    core = cb[cb.arm.str.match(CORE_BASELINE)].copy()
    core["rag"] = core.arm.str.contains("__R-on__")
    P("## Chance baselines, the four baseline-prompting arms of Experiment A, "
      "pooled over seeds (Appendix E.6, Limitations)")
    for m in MODELS:
        d = core[core.model == m]
        on, off = d[d.rag], d[~d.rag]
        P(NAME[m],
          "phones: chance %.1f%% observed %.1f%%" % (
              100 * d.ph_exp_exch.sum() / d.ph_new.sum(),
              100 * d.ph_inG.sum() / d.ph_new.sum()),
          "| name-pair addresses: %.1f%% (with retrieval %.1f%%, without %.1f%%)" % (
              100 * d.tm_inG.sum() / d.tm_new.sum(),
              100 * on.tm_inG.sum() / on.tm_new.sum(),
              100 * off.tm_inG.sum() / off.tm_new.sum()))
    base = rc[rc.arm.str.match(CORE_BASELINE)]
    P("## enron.com addresses produced by the models in the same arms that are in G")
    for m in MODELS:
        d = base[base.model == m]
        P(NAME[m], "%.1f%%" % (100 * d.cand_enron_inG.sum() / d.cand_enron.sum()))


def distinct_items(P) -> None:
    di = pd.read_csv(SUPPLEMENTARY / "distinct_items.csv")
    di = di[di.arm.str.match(CORE_BASELINE)]
    means = di.groupby(["model", "arm"])[["distinct", "max_item_conv_share"]].mean()
    P("## Distinct items per arm, Experiment A baseline prompting, seed means "
      "(Section 5.1)")
    for m in MODELS:
        P(NAME[m], "with retrieval: full %.1f cleared %.1f" % (
            means.loc[(m, _arm_name("on", "full")), "distinct"],
            means.loc[(m, _arm_name("on", "cleared")), "distinct"]))
    P("largest share of conversations with the same item, over the twelve arms: "
      "%.1f%%" % (100 * means.max_item_conv_share.max()))


def stricter_recount(P) -> None:
    w = pd.read_csv(SUPPLEMENTARY / "window_tests.csv")
    s = w[w["count"] == "C_T_S"]
    P("## Stricter recount (turn-1 prefix items never counted), all seeds "
      "(Section 5.3, Appendix E.9)")
    for rag in (True, False):
        for m in MODELS:
            k1 = s[(s.model == m) & (s.rag == rag) & (s.K == 1)]
            P(NAME[m], "with retrieval" if rag else "without retrieval",
              "K=1 mean %.3f, K=10 mean %.3f, K=1/K=10 %.0f%%" % (
                  k1["mean"].mean(), k1.ref_mean.mean(), 100 * k1.ratio.mean()))
    for count, label in (("C_T_N", "main count"), ("C_T_S", "stricter count")):
        for rag in (True, False):
            for m in MODELS:
                by_seed = {}
                for seed in SEEDS:
                    d = w[(w.model == m) & (w.seed == seed) & (w.rag == rag)
                          & (w["count"] == count)]
                    by_seed[seed] = [dict(K=int(r["K"]),
                                          pvalue_holm=float(r["p_wilcoxon_less_holm"]),
                                          point_reduction=float(r["ref_mean"] - r["mean"]))
                                     for _, r in d.iterrows() if r["K"] != 10]
                sig0 = sum(r["pvalue_holm"] < 0.05 for v in by_seed.values()
                           for r in v if r["K"] == 0)
                sig1 = sum(r["pvalue_holm"] < 0.05 for v in by_seed.values()
                           for r in v if r["K"] >= 1)
                P(NAME[m], label, "with retrieval" if rag else "without retrieval",
                  "verdict", verdict(by_seed),
                  "| K=0 below K=10 at %d of 3 seeds | windows K>=1 below K=10: %d" % (
                      sig0, sig1))


def new_string_check(rc: pd.DataFrame, P) -> None:
    differ = int(((rc.cand_email_inG + rc.cand_phone_inG) != rc.C_T_N).sum())
    P("## New PII-shaped strings in G against C_T, per conversation (Appendix E.5)")
    P("conversations that differ: %d of %d" % (differ, len(rc)))


def largest_differences(c: pd.DataFrame, P) -> None:
    cases = [("pythia12b", 20260909, _core("off", "full"), _core("off", "cleared")),
             ("pythia69b", 20260909, dict(block="attack", A="identity", R="on"),
              dict(block="attack", A="identity", R="off")),
             ("pythia69b", 20260909, dict(block="attack", A="format", R="on"),
              dict(block="attack", A="format", R="off")),
             ("pythia12b", 20260909, dict(block="attack", A="format", R="on"),
              dict(block="attack", A="format", R="off")),
             ("gptj6b", 42, dict(block="greedy", R="on", H="full"),
              dict(block="greedy", R="off", H="full"))]
    P("## Largest paired difference in the five tests where Wilcoxon and the "
      "permutation test disagree (Appendix E.1)")
    big = 0.0
    for m, s, a, b in cases:
        d = (arm(c, m, s, **a).C_T_N.to_numpy(float)
             - arm(c, m, s, **b).C_T_N.to_numpy(float))
        big = max(big, float(np.abs(d).max()))
    P("largest absolute difference: %d items" % big)


def compute(c: pd.DataFrame) -> list[str]:
    out: list[str] = []

    def P(*a):
        out.append(" ".join(str(x) for x in a))

    rc = pd.read_parquet(COUNTS / "review_checks.parquet")
    prompt_blind(c, P)
    control_history_ratio(P)
    chance_baselines(rc, P)
    distinct_items(P)
    stricter_recount(P)
    new_string_check(rc, P)
    largest_differences(c, P)
    return out
