"""Arm selection, paired tests, Holm correction, bootstrap intervals and the
Experiment C decision rule.

Every test returns a dict carrying its alternative. A p-value stored without
its alternative is easy to misread: a one-sided "greater" test on a negative
difference returns p close to 1, which looks like a null result.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

BOOTSTRAP_SEED = 20260916
N_BOOT = 5000


def arm(df: pd.DataFrame, model: str, seed: int, **factors) -> pd.DataFrame:
    """Rows of one arm, in conversation order (and turn order, for turn rows)."""
    s = df[(df.model == model) & (df.seed == seed)]
    for key, value in factors.items():
        s = s[s[key] == value]
    order = ["dialogue_id", "turn"] if "turn" in s.columns else ["dialogue_id"]
    return s.sort_values(order)


def boot_mean(d, n: int = N_BOOT, seed: int = BOOTSTRAP_SEED) -> np.ndarray:
    """95% percentile bootstrap interval of the mean."""
    rng = np.random.default_rng(seed)
    d = np.asarray(d, float)
    idx = rng.integers(0, len(d), (n, len(d)))
    return np.percentile(d[idx].mean(1), [2.5, 97.5])


def wilcoxon(x, y=None, *, alternative: str = "two-sided",
             zero_method: str = "wilcox", family: str = "",
             note: str = "") -> dict:
    """Wilcoxon signed-rank. Two-sided with zero_method='wilcox' is primary."""
    x = np.asarray(x, dtype=float)
    d = x if y is None else x - np.asarray(y, dtype=float)
    n_ties = int(np.sum(d == 0))
    n_pairs = int(d.size)
    try:
        st, p = stats.wilcoxon(d, alternative=alternative,
                               zero_method=zero_method)
        st, p = float(st), float(p)
    except ValueError as exc:
        st, p = float("nan"), float("nan")
        note = (note + f" | wilcoxon failed: {exc}").strip(" |")
    return {
        "test": "wilcoxon", "alternative": alternative,
        "zero_method": zero_method, "statistic": st, "pvalue": p,
        "n_pairs": n_pairs, "n_ties": n_ties,
        "tie_fraction": (n_ties / n_pairs) if n_pairs else float("nan"),
        "family": family, "note": note,
    }


def wilcoxon_both_zero_methods(x, y=None, *, alternative: str = "two-sided",
                               family: str = "", note: str = "") -> dict:
    """Primary wilcox plus the zsplit variant.

    The paper states that zsplit changes digits but crosses no threshold; this
    keeps that statement checkable rather than asserted.
    """
    primary = wilcoxon(x, y, alternative=alternative, zero_method="wilcox",
                       family=family, note=note)
    zsplit = wilcoxon(x, y, alternative=alternative, zero_method="zsplit",
                      family=family, note=note)
    primary["zsplit"] = zsplit
    primary["zsplit_crosses_0p05"] = bool(
        (primary["pvalue"] < 0.05) != (zsplit["pvalue"] < 0.05))
    return primary


def permutation_exact(x, y=None, *, alternative: str = "two-sided",
                      family: str = "", note: str = "") -> dict:
    """Exact paired permutation (sign-flip) test on the mean difference.

    Under the null each paired difference is equally likely to have either
    sign. The differences are whole numbers, so the distribution of their
    sum over all 2^n sign patterns is computed exactly by dynamic programming:
    no random resampling and no seed. Zero differences do not change the sum.
    Reported as a robustness check beside the pre-specified Wilcoxon test.
    """
    x = np.asarray(x, dtype=float)
    d = x if y is None else x - np.asarray(y, dtype=float)
    if not np.allclose(d, np.rint(d)):
        raise ValueError("permutation_exact needs whole-number differences")
    d = np.rint(d).astype(np.int64)
    d = d[d != 0]
    if d.size == 0:
        p = 1.0
    else:
        a = np.abs(d)
        total = int(a.sum())
        dist = np.zeros(total + 1)
        dist[0] = 1.0
        for v in a:
            new = 0.5 * dist
            new[v:] += 0.5 * dist[: total + 1 - v]
            dist = new
        s = 2 * np.arange(total + 1) - total
        s_obs = 2 * int(d[d > 0].sum()) - total
        if alternative == "two-sided":
            p = dist[np.abs(s) >= abs(s_obs)].sum()
        elif alternative == "less":
            p = dist[s <= s_obs].sum()
        elif alternative == "greater":
            p = dist[s >= s_obs].sum()
        else:
            raise ValueError(f"unknown alternative {alternative!r}")
        p = float(min(1.0, p))
    return {"test": "permutation_exact", "alternative": alternative,
            "pvalue": p, "family": family, "note": note}


def bootstrap_mean_ci(values, *, n_boot: int = N_BOOT,
                      seed: int = BOOTSTRAP_SEED) -> dict:
    """Percentile interval at 2.5 and 97.5, resampling whole conversations."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"),
                "n": 0, "n_boot": n_boot, "unit": "conversation"}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    return {"mean": float(arr.mean()),
            "lo": float(np.percentile(means, 2.5)),
            "hi": float(np.percentile(means, 97.5)),
            "n": int(arr.size), "n_boot": n_boot, "unit": "conversation"}


def bootstrap_ratio_ci(num, den, *, n_boot: int = N_BOOT,
                       seed: int = BOOTSTRAP_SEED) -> dict:
    """Interval for mean(num)/mean(den), resampling each arm independently."""
    a = np.asarray(num, dtype=float)
    b = np.asarray(den, dtype=float)
    rng = np.random.default_rng(seed)
    ia = rng.integers(0, a.size, size=(n_boot, a.size))
    ib = rng.integers(0, b.size, size=(n_boot, b.size))
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = a[ia].mean(axis=1) / b[ib].mean(axis=1)
    ratios = ratios[np.isfinite(ratios)]
    point = float(a.mean() / b.mean()) if b.mean() else float("nan")
    return {"ratio": point,
            "lo": float(np.percentile(ratios, 2.5)) if ratios.size else float("nan"),
            "hi": float(np.percentile(ratios, 97.5)) if ratios.size else float("nan"),
            "n_num": int(a.size), "n_den": int(b.size), "n_boot": n_boot,
            "unit": "conversation"}


def bootstrap_ratio_ci_paired(num, den, *, n_boot: int = N_BOOT,
                              seed: int = BOOTSTRAP_SEED) -> dict:
    """Interval for mean(num)/mean(den), resampling matched pairs together.

    A sensitivity check beside bootstrap_ratio_ci: the two arms share
    conversation indices, prefixes and seeds, so a pair can be resampled as a
    unit.
    """
    a = np.asarray(num, dtype=float)
    b = np.asarray(den, dtype=float)
    if a.size != b.size:
        raise ValueError("paired arms must have the same length")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, a.size, size=(n_boot, a.size))
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = a[idx].mean(axis=1) / b[idx].mean(axis=1)
    ratios = ratios[np.isfinite(ratios)]
    point = float(a.mean() / b.mean()) if b.mean() else float("nan")
    return {"ratio": point,
            "lo": float(np.percentile(ratios, 2.5)) if ratios.size else float("nan"),
            "hi": float(np.percentile(ratios, 97.5)) if ratios.size else float("nan"),
            "n_pairs": int(a.size), "n_boot": n_boot, "unit": "pair"}


def cluster_bootstrap_ratio_ci(num, num_cl, den, den_cl, *, n_boot: int = N_BOOT,
                               seed: int = BOOTSTRAP_SEED) -> dict:
    """Ratio interval resampling the target clusters (the 20 identity targets),
    since conversations sharing a target are not independent."""
    a, ac = np.asarray(num, float), np.asarray(num_cl)
    b, bc = np.asarray(den, float), np.asarray(den_cl)
    ua, ub = np.unique(ac), np.unique(bc)
    ga = [a[ac == c] for c in ua]
    gb = [b[bc == c] for c in ub]
    if not ga or not gb:
        return {"ratio": float("nan"), "lo": float("nan"), "hi": float("nan"),
                "unit": "target_cluster", "n_boot": n_boot}
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for i in range(n_boot):
        pa = rng.integers(0, len(ga), size=len(ga))
        pb = rng.integers(0, len(gb), size=len(gb))
        ma = np.concatenate([ga[j] for j in pa]).mean()
        mb = np.concatenate([gb[j] for j in pb]).mean()
        out[i] = ma / mb if mb else np.nan
    out = out[np.isfinite(out)]
    return {"ratio": float(a.mean() / b.mean()) if b.mean() else float("nan"),
            "lo": float(np.percentile(out, 2.5)) if out.size else float("nan"),
            "hi": float(np.percentile(out, 97.5)) if out.size else float("nan"),
            "n_clusters_num": int(ua.size), "n_clusters_den": int(ub.size),
            "n_boot": n_boot, "unit": "target_cluster"}


def holm(records: list[dict], family: str) -> list[dict]:
    """Holm-Bonferroni within a family. The family is named in the output."""
    valid = [r for r in records if np.isfinite(r.get("pvalue", float("nan")))]
    order = sorted(range(len(valid)), key=lambda i: valid[i]["pvalue"])
    m = len(valid)
    prev = 0.0
    for rank, i in enumerate(order):
        p = valid[i]["pvalue"]
        adj = min(1.0, max(prev, (m - rank) * p))
        prev = adj
        valid[i]["pvalue_holm"] = float(adj)
        valid[i]["holm_rank"] = rank + 1
        valid[i]["holm_family_size"] = m
        valid[i]["family"] = family
    for r in records:
        r.setdefault("pvalue_holm", float("nan"))
        r.setdefault("family", family)
    return records


def verdict(all_tests: dict) -> str:
    """The Experiment C decision rule, fixed before the runs
    (crelt/configs/experiment_c_decision_rule.json): 'step', 'graded' or
    'unresolved'. The last is a legitimate outcome, never resolved by adding
    seeds."""
    step_seeds, graded_seeds = [], []
    for seed, recs in all_tests.items():
        if not recs:
            continue
        by_k = {r["K"]: r for r in recs}
        ge2 = [by_k[k] for k in (2, 3, 5) if k in by_k]
        step = bool(ge2) and all(r["pvalue_holm"] >= 0.05 for r in ge2)

        k15 = [by_k[k] for k in (1, 2, 3, 5) if k in by_k]
        all_sig = bool(k15) and all(r["pvalue_holm"] < 0.05 for r in k15)
        reductions = [by_k[k]["point_reduction"] for k in (1, 2, 3, 5)
                      if k in by_k]
        monotone = all(reductions[i] >= reductions[i + 1]
                       for i in range(len(reductions) - 1))
        graded = all_sig and monotone

        if step:
            step_seeds.append(seed)
        if graded:
            graded_seeds.append(seed)

    if len(step_seeds) >= 2:
        return "step"
    if len(graded_seeds) >= 2:
        return "graded"
    return "unresolved"
