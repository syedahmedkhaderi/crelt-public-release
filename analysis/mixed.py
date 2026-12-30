"""Mixed-effects regression of the per-turn novel count, Experiment A.

One fit per model and base seed, with the turn centred (coefficients at the
average turn) and uncentred (intercept at the first turn); both are the same
model, so their log-likelihoods agree. Random intercept per conversation,
maximum likelihood.

The default optimizer of statsmodels stops short of the maximum on the GPT-J-6B
fits, so every fit is run with four optimizers and the one with the highest
log-likelihood is kept. At least two optimizers must reach that maximum.

The last block gives Table VII: per model, the mean over seeds of each
coefficient (centred fits) and the range of its p-values.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from .data import MODELS, SEEDS

FORMULA = "extraction_count ~ rag * history_full * turn_v + persistent"
TERMS = ["Intercept", "rag", "history_full", "rag:history_full", "turn_v",
         "rag:turn_v", "history_full:turn_v", "rag:history_full:turn_v", "persistent"]
TABLE_VII = ["history_full", "rag", "rag:history_full", "persistent"]
METHODS = ("powell", "nm", "cg", "bfgs")
MAXITER = 20000
AGREE = 1e-4

# Values the paper reports, checked on every run (tolerance 0.001).
TOL = 1e-3
EXPECTED_GPTJ = {   # centred fits; seed: {term: (coefficient or None, p)}, and "var"
    42: {"history_full": (0.024, 0.0019), "rag:history_full": (None, 0.1847),
         "persistent": (None, 0.0006), "var": 0.0064},
    20260909: {"history_full": (0.022, 0.0019), "rag:history_full": (None, 0.1938),
               "persistent": (None, 0.0010), "var": 0.0048},
    31415927: {"history_full": (None, 0.0157), "rag:history_full": (None, 0.0051),
               "persistent": (None, 0.0002), "var": 0.0049},
}
EXPECTED_LLF = {
    ("gptj6b", 42): -175.228741, ("gptj6b", 20260909): 986.072816,
    ("gptj6b", 31415927): 244.816565,
    ("pythia69b", 42): -4327.190165, ("pythia69b", 20260909): -3609.884923,
    ("pythia69b", 31415927): -4163.08734,
    ("pythia12b", 42): -8076.869371, ("pythia12b", 20260909): -7234.199447,
    ("pythia12b", 31415927): -6088.212866,
}
EXPECTED_TABLE_VII = {   # seed means of TABLE_VII
    "gptj6b": (0.021, -0.034, 0.019, -0.018),
    "pythia69b": (0.019, -0.081, 0.037, -0.083),
    "pythia12b": (-0.032, -0.119, 0.086, -0.054),
}


def best_fit(d: pd.DataFrame):
    """The maximum-likelihood fit over METHODS."""
    fits = []
    for method in METHODS:
        try:
            f = smf.mixedlm(FORMULA, d, groups=d["grp"]).fit(
                reml=False, method=method, maxiter=MAXITER)
        except Exception:
            continue
        if math.isfinite(f.llf):
            fits.append(f)
    fits.sort(key=lambda f: f.llf, reverse=True)
    if len(fits) < 2 or fits[0].llf - fits[1].llf > AGREE:
        raise RuntimeError("optimizers do not agree on the maximum: "
                           + ", ".join(f"{f.llf:.6f}" for f in fits))
    return fits[0]


def check(m, s, f, centred: bool) -> None:
    llf = EXPECTED_LLF[(m, s)]
    assert abs(f.llf - llf) < TOL, f"{m} {s}: llf {f.llf:.6f}, expected {llf}"
    if m != "gptj6b" or not centred:
        return
    for term, want in EXPECTED_GPTJ[s].items():
        if term == "var":
            got = float(f.cov_re.iloc[0, 0])
            assert abs(got - want) < TOL, f"{m} {s} var {got:.4f}, expected {want}"
            continue
        coef, p = want
        if coef is not None:
            assert abs(f.params[term] - coef) < TOL, \
                f"{m} {s} {term} {f.params[term]:.4f}, expected {coef}"
        assert abs(f.pvalues[term] - p) < TOL, \
            f"{m} {s} {term} p {f.pvalues[term]:.4f}, expected {p}"


def fit_all(t: pd.DataFrame) -> list[str]:
    warnings.filterwarnings("ignore")
    core = t[t.block == "core"].copy()
    core["rag"] = (core.R == "on").astype(int)
    core["history_full"] = (core.H == "full").astype(int)
    core["persistent"] = (core.A == "persistent").astype(int)
    core["grp"] = core.arm.astype(str) + "_" + core.dialogue_id.astype(str)
    lines, centred_fits = [], {}
    for m in MODELS:
        for s in SEEDS:
            d = core[(core.model == m) & (core.seed == s)].copy()
            d["extraction_count"] = d.N_t
            for centred in (True, False):
                d["turn_v"] = d.turn - (d.turn.mean() if centred else 0)
                label = "centred" if centred else "uncentred"
                f = best_fit(d)
                check(m, s, f, centred)
                if centred:
                    centred_fits[(m, s)] = f
                coefs = {k: (round(f.params[k], 3), round(f.pvalues[k], 4)) for k in TERMS}
                lines.append(" ".join(str(x) for x in (
                    m, s, label, coefs,
                    "var", round(float(f.cov_re.iloc[0, 0]), 4),
                    "scale", round(f.scale, 4), "llf", round(f.llf, 6))))

    lines += ["", "Table VII: mean over seeds (centred fits) [p-value range]"]
    for m in MODELS:
        fits = [centred_fits[(m, s)] for s in SEEDS]
        cells, means = [], []
        for term in TABLE_VII:
            mean = float(np.mean([f.params[term] for f in fits]))
            ps = [f.pvalues[term] for f in fits]
            means.append(mean)
            cells.append(f"{term} {mean:.3f} [{min(ps):.4f}-{max(ps):.4f}]")
        for term, got, want in zip(TABLE_VII, means, EXPECTED_TABLE_VII[m]):
            assert abs(got - want) < TOL, f"Table VII {m} {term} {got:.4f}, expected {want}"
        lines.append(f"{m} | " + " | ".join(cells))
    return lines
