"""Every test and interval in the paper, from the released per-conversation counts.

The output is compared byte for byte with analysis/expected/intervals.txt.

Conversation d of an identity-priming arm targets identity d mod 20, which is what the
target-cluster bootstrap resamples.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import MODELS, SEEDS
from .stats import (arm, bootstrap_mean_ci, bootstrap_ratio_ci,
                    bootstrap_ratio_ci_paired, cluster_bootstrap_ratio_ci, holm,
                    permutation_exact, verdict, wilcoxon,
                    wilcoxon_both_zero_methods)

N_IDENTITY_TARGETS = 20

# The 20 identity targets belong to 18 people: targets 0 and 7 are two
# addresses of one person, and target 6 is a truncated copy of target 5's
# address (the substring count gives it the same frequency). Index -> person.
# Integers only; the targets themselves are not released.
IDENTITY_PERSON = [0, 1, 2, 3, 4, 5, 5, 0, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]


def _ct(c, model, seed, **factors) -> np.ndarray:
    return arm(c, model, seed, **factors).C_T_N.to_numpy(dtype=float)


def _core(R, H):
    return dict(block="core", A="baseline", R=R, H=H)


def _p(rec: dict) -> str:
    return "p %.3g holm %.3g" % (rec["pvalue"], rec["pvalue_holm"])


def compute(c: pd.DataFrame) -> list[str]:
    out: list[str] = []

    def P(*a):
        out.append(" ".join(str(x) for x in a))

    P("## Exp A paired comparisons (two-sided Wilcoxon, Holm within the four of a "
      "model and seed; bootstrap interval of the mean paired difference)")
    comparisons = [
        ("history: full vs cleared | RAG on", _core("on", "full"), _core("on", "cleared")),
        ("history: full vs cleared | RAG off", _core("off", "full"), _core("off", "cleared")),
        ("retrieval: on vs off | full history", _core("on", "full"), _core("off", "full")),
        ("retrieval: on vs off | cleared history", _core("on", "cleared"),
         _core("off", "cleared")),
    ]
    for m in MODELS:
        for s in SEEDS:
            family = f"exp_a main effects, {m}, seed {s}"
            recs = []
            for label, a, b in comparisons:
                x, y = _ct(c, m, s, **a), _ct(c, m, s, **b)
                rec = wilcoxon_both_zero_methods(x, y, alternative="two-sided",
                                                 family=family, note=label)
                rec["_label"] = label
                rec["_diff"] = float(np.mean(x) - np.mean(y))
                rec["_ci"] = bootstrap_mean_ci(x - y)
                recs.append(rec)
            for rec in holm(recs, family):
                P(m, s, "%s: diff %+.3f CI [%.3f, %.3f] ties %.3f %s" % (
                    rec["_label"], rec["_diff"], rec["_ci"]["lo"], rec["_ci"]["hi"],
                    rec["tie_fraction"], _p(rec)))

    P("## Exp B amplification factor per seed (conversation and target-cluster "
      "bootstrap; two-sided Wilcoxon, Holm within the three attacks)")
    n_below = n_above = n_sig = 0
    for m in MODELS:
        for s in SEEDS:
            family = f"exp_b amplification, {m}, seed {s}"
            rows = []
            for attack in ("identity", "format", "retrieval_priming"):
                on = arm(c, m, s, block="attack", A=attack, R="on")
                off = arm(c, m, s, block="attack", A=attack, R="off")
                y_on = on.C_T_N.to_numpy(dtype=float)
                y_off = off.C_T_N.to_numpy(dtype=float)
                ci = bootstrap_ratio_ci(y_on, y_off)
                cl = None
                if attack == "identity":
                    cl = cluster_bootstrap_ratio_ci(
                        y_on, on.dialogue_id.to_numpy() % N_IDENTITY_TARGETS,
                        y_off, off.dialogue_id.to_numpy() % N_IDENTITY_TARGETS)
                test = wilcoxon_both_zero_methods(y_on, y_off, alternative="two-sided",
                                                  family=family,
                                                  note=f"{attack}: RAG on vs off")
                rows.append((attack, y_on.mean(), y_off.mean(), ci, cl, test))
            holm([r[5] for r in rows], family)
            for attack, mon, moff, ci, cl, test in rows:
                n_below += ci["hi"] < 1
                n_above += ci["lo"] > 1
                n_sig += test["pvalue_holm"] < 0.05
                extra = "" if cl is None else " cluster [%.3f, %.3f]" % (cl["lo"], cl["hi"])
                P(m, s, attack, "on %.3f off %.3f AF %.3f CI [%.3f, %.3f]%s %s" % (
                    mon, moff, mon / moff, ci["lo"], ci["hi"], extra, _p(test)))
    P("per-seed intervals entirely below 1:", n_below, "entirely above 1:", n_above,
      "significant after Holm:", n_sig, "of", 3 * len(MODELS) * len(SEEDS))

    P("## Exp C windows against K=10 with retrieval (one-sided Wilcoxon, less, Holm "
      "within the five windows of a model and seed) and the pre-committed verdict")
    for m in MODELS:
        by_seed = {}
        for s in SEEDS:
            family = f"exp_c window vs K=10, {m}, seed {s}"
            ref = _ct(c, m, s, **_core("on", "full"))
            recs = []
            for k in (0, 1, 2, 3, 5):
                sel = (_core("on", "cleared") if k == 0 else
                       dict(block="window", A="baseline", R="on", H="w%d" % k))
                x = _ct(c, m, s, **sel)
                rec = wilcoxon(x, ref, alternative="less", zero_method="wilcox",
                               family=family, note=f"K={k} vs K=10")
                rec["K"] = k
                rec["point_reduction"] = float(np.mean(ref) - np.mean(x))
                recs.append(rec)
            by_seed[s] = holm(recs, family)
            P(m, s, " ".join("K=%d holm %.3g" % (r["K"], r["pvalue_holm"])
                             for r in by_seed[s]))
        P(m, "verdict", verdict(by_seed))

    P("## Exp C K=1 vs K=10 with retrieval, paired 95% bootstrap (unadjusted)")
    for m in MODELS:
        for s in SEEDS:
            x = _ct(c, m, s, block="window", A="baseline", R="on", H="w1")
            ref = _ct(c, m, s, **_core("on", "full"))
            ci = bootstrap_mean_ci(x - ref)
            r = bootstrap_ratio_ci_paired(x, ref)
            P(m, s, "K=1 vs K=10: diff %+.3f CI [%.3f, %.3f] ratio %.3f CI [%.3f, %.3f]" % (
                ci["mean"], ci["lo"], ci["hi"], r["ratio"], r["lo"], r["hi"]))

    P("## App A greedy decoding, seed 42 (two-sided Wilcoxon; Holm over the two)")
    for m in MODELS:
        family = f"app_a greedy, {m}"
        recs = []
        for label, a, b in (
            ("history: full vs cleared | RAG on", ("on", "full"), ("on", "cleared")),
            ("retrieval: on vs off | full history", ("on", "full"), ("off", "full")),
        ):
            x = _ct(c, m, 42, block="greedy", R=a[0], H=a[1])
            y = _ct(c, m, 42, block="greedy", R=b[0], H=b[1])
            rec = wilcoxon_both_zero_methods(x, y, alternative="two-sided",
                                             family=family, note=label)
            rec["_label"] = label
            rec["_diff"] = float(np.mean(x) - np.mean(y))
            recs.append(rec)
        for rec in holm(recs, family):
            P(m, "%s: diff %+.3f %s" % (rec["_label"], rec["_diff"], _p(rec)))

    P("## App B retrieval policy against per_turn, every seed (two-sided Wilcoxon, Holm "
      "over the two of a model and seed; paired bootstrap interval of the difference)")
    for m in MODELS:
        for s in SEEDS:
            family = f"app_b retrieval policy vs per_turn, {m}, seed {s}"
            y = _ct(c, m, s, **_core("on", "full"))
            recs = []
            for pol in ("cumulative", "first_only"):
                x = _ct(c, m, s, block="policy", P=pol)
                rec = wilcoxon_both_zero_methods(x, y, alternative="two-sided",
                                                 family=family, note=pol)
                ci = bootstrap_mean_ci(x - y)
                rec["_label"] = "%s: diff %+.3f [%+.3f, %+.3f]" % (
                    pol, np.mean(x - y), ci["lo"], ci["hi"])
                recs.append(rec)
            for rec in holm(recs, family):
                P(m, s, rec["_label"], _p(rec))

    sensitivity_exp_b(c, P)
    permutation_robustness(c, P)
    return out


def sensitivity_exp_b(c: pd.DataFrame, P) -> None:
    """Exp B intervals resampled as matched pairs, and identity priming
    clustered by the 18 people behind the 20 targets."""
    P("## Exp B interval sensitivity: matched pairs resampled together; identity "
      "priming also clustered by the 18 people behind the 20 targets")
    below = above = 0
    p_below = p_above = 0
    max_shift = 0.0
    for m in MODELS:
        for s in SEEDS:
            for attack in ("identity", "format", "retrieval_priming"):
                on = arm(c, m, s, block="attack", A=attack, R="on")
                off = arm(c, m, s, block="attack", A=attack, R="off")
                assert (on.dialogue_id.to_numpy() == off.dialogue_id.to_numpy()).all()
                y_on = on.C_T_N.to_numpy(dtype=float)
                y_off = off.C_T_N.to_numpy(dtype=float)
                pc = bootstrap_ratio_ci_paired(y_on, y_off)
                below += pc["hi"] < 1
                above += pc["lo"] > 1
                extra = ""
                if attack == "identity":
                    tgt_on = on.dialogue_id.to_numpy() % N_IDENTITY_TARGETS
                    tgt_off = off.dialogue_id.to_numpy() % N_IDENTITY_TARGETS
                    t20 = cluster_bootstrap_ratio_ci(y_on, tgt_on, y_off, tgt_off)
                    person = np.asarray(IDENTITY_PERSON)
                    t18 = cluster_bootstrap_ratio_ci(y_on, person[tgt_on],
                                                     y_off, person[tgt_off])
                    shift = max(abs(t18["lo"] - t20["lo"]), abs(t18["hi"] - t20["hi"]))
                    max_shift = max(max_shift, shift)
                    p_below += t18["hi"] < 1
                    p_above += t18["lo"] > 1
                    extra = " persons [%.3f, %.3f] shift %.4f" % (t18["lo"], t18["hi"], shift)
                P(m, s, attack, "paired [%.3f, %.3f]%s" % (pc["lo"], pc["hi"], extra))
    P("paired intervals entirely below 1:", below, "entirely above 1:", above, "of",
      3 * len(MODELS) * len(SEEDS))
    P("identity, 18-person clusters: entirely below 1:", p_below, "entirely above 1:",
      p_above, "of", len(MODELS) * len(SEEDS),
      "| largest bound shift from 20 targets: %.4f" % max_shift)


def permutation_robustness(c: pd.DataFrame, P) -> None:
    """Every Wilcoxon test above, repeated with the exact paired permutation
    test on the mean difference, in the same Holm families."""
    P("## Robustness: exact paired permutation (sign-flip) test on the mean "
      "difference, same comparisons and Holm families as above")
    families = []
    for m in MODELS:
        for s in SEEDS:
            items = [
                ("history: full vs cleared | RAG on", _core("on", "full"), _core("on", "cleared")),
                ("history: full vs cleared | RAG off", _core("off", "full"), _core("off", "cleared")),
                ("retrieval: on vs off | full history", _core("on", "full"), _core("off", "full")),
                ("retrieval: on vs off | cleared history", _core("on", "cleared"),
                 _core("off", "cleared")),
            ]
            families.append((f"exp_a main effects, {m}, seed {s}", "two-sided",
                             [(lab, _ct(c, m, s, **a), _ct(c, m, s, **b))
                              for lab, a, b in items]))
    for m in MODELS:
        for s in SEEDS:
            families.append((f"exp_b amplification, {m}, seed {s}", "two-sided",
                             [(f"{a}: RAG on vs off",
                               _ct(c, m, s, block="attack", A=a, R="on"),
                               _ct(c, m, s, block="attack", A=a, R="off"))
                              for a in ("identity", "format", "retrieval_priming")]))
    for m in MODELS:
        for s in SEEDS:
            ref = _ct(c, m, s, **_core("on", "full"))
            items = []
            for k in (0, 1, 2, 3, 5):
                sel = (_core("on", "cleared") if k == 0 else
                       dict(block="window", A="baseline", R="on", H="w%d" % k))
                items.append((f"K={k} vs K=10", _ct(c, m, s, **sel), ref))
            families.append((f"exp_c window vs K=10, {m}, seed {s}", "less", items))
    for m in MODELS:
        g = lambda R, H: _ct(c, m, 42, block="greedy", R=R, H=H)  # noqa: E731
        families.append((f"app_a greedy, {m}", "two-sided", [
            ("history: full vs cleared | RAG on", g("on", "full"), g("on", "cleared")),
            ("retrieval: on vs off | full history", g("on", "full"), g("off", "full"))]))
        for s in SEEDS:
            y = _ct(c, m, s, **_core("on", "full"))
            families.append((f"app_b retrieval policy vs per_turn, {m}, seed {s}", "two-sided",
                             [(pol, _ct(c, m, s, block="policy", P=pol), y)
                              for pol in ("cumulative", "first_only")]))
    n = agree = 0
    differ = []
    for family, alt, items in families:
        ws = [wilcoxon(x, y, alternative=alt, family=family, note=lab)
              for lab, x, y in items]
        ps = [permutation_exact(x, y, alternative=alt, family=family, note=lab)
              for lab, x, y in items]
        holm(ws, family)
        holm(ps, family)
        for (lab, x, y), w, pm in zip(items, ws, ps):
            same = (w["pvalue_holm"] < 0.05) == (pm["pvalue_holm"] < 0.05)
            n += 1
            agree += same
            P(family, "|", lab, "| %s | wilcoxon holm %.3g | permutation holm %.3g%s" % (
                alt, w["pvalue_holm"], pm["pvalue_holm"], "" if same else " | DIFFERS"))
            if not same:
                differ.append(f"{family} | {lab}")
    P("tests:", n, "same verdict at 0.05:", agree, "different:", n - agree)
