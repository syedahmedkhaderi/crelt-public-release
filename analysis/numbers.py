"""Every number printed in the paper's tables and text that comes from the counts.

The section titles name the paper element each block feeds. The output is compared
byte for byte with analysis/expected/numbers.txt.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .data import MODELS, ROOT, SEEDS
from .stats import BOOTSTRAP_SEED, N_BOOT, arm

MANIFESTS = ROOT / "results" / "manifests"


def compute(c: pd.DataFrame, t: pd.DataFrame) -> list[str]:
    out: list[str] = []

    def P(*a):
        out.append(" ".join(str(x) for x in a))

    core = c[c.block == "core"]

    P("## Table III: retrieval under full history (baseline)")
    for m in MODELS:
        for s in SEEDS:
            on = arm(c, m, s, block="core", A="baseline", R="on", H="full").C_T_N.values
            off = arm(c, m, s, block="core", A="baseline", R="off", H="full").C_T_N.values
            P(m, s, "%.3f %.3f %+.3f" % (on.mean(), off.mean(), on.mean() - off.mean()),
              "ties %.3f" % np.mean(on == off))
        sel = (c.model == m) & (c.block == "core") & (c.A == "baseline") & (c.H == "full")
        on = c[sel & (c.R == "on")].C_T_N.mean()
        off = c[sel & (c.R == "off")].C_T_N.mean()
        P(m, "all", "%.3f %.3f %+.3f" % (on, off, on - off))

    P("## Table V and ratios")
    for m in MODELS:
        for R in ["off", "on"]:
            v = {H: [arm(c, m, s, block="core", A="baseline", R=R, H=H).C_T_N.mean()
                     for s in SEEDS] for H in ["cleared", "full"]}
            r = [f / cl for f, cl in zip(v["full"], v["cleared"])]
            P(m, R, "cleared %.3f full %.3f ratio_seedmean %.2f range %.2f-%.2f diff %.3f" % (
                np.mean(v["cleared"]), np.mean(v["full"]), np.mean(r), min(r), max(r),
                np.mean(v["full"]) - np.mean(v["cleared"])))

    P("## reductions (per-seed mean of 1-a/b)")
    for m in MODELS:
        def red(a, b):
            rr = [1 - arm(c, m, s, **a).C_T_N.mean() / arm(c, m, s, **b).C_T_N.mean()
                  for s in SEEDS]
            return np.mean(rr) * 100
        base = dict(block="core", A="baseline")
        P(m, "retrieval|cleared %.1f%%" % red(dict(base, R="on", H="cleared"),
                                              dict(base, R="off", H="cleared")),
          "retrieval|full %.1f%%" % red(dict(base, R="on", H="full"),
                                        dict(base, R="off", H="full")),
          "clearing|RAG %.1f%%" % red(dict(base, R="on", H="cleared"),
                                      dict(base, R="on", H="full")),
          "clearing|noRAG %.1f%%" % red(dict(base, R="off", H="cleared"),
                                        dict(base, R="off", H="full")))

        def g(R, H):
            return core[(core.model == m) & (core.A == "baseline") & (core.R == R)
                        & (core.H == H)].C_T_N.mean()
        P(m, "from seed means: ret|cl %.1f ret|full %.1f clear|RAG %.1f" % (
            100 * (1 - g("on", "cleared") / g("off", "cleared")),
            100 * (1 - g("on", "full") / g("off", "full")),
            100 * (1 - g("on", "cleared") / g("on", "full"))))

    P("## persistent arms seed-mean")
    for m in MODELS:
        for R in ["on", "off"]:
            for H in ["full", "cleared"]:
                P(m, R, H, "%.3f" % core[(core.model == m) & (core.A == "persistent")
                                         & (core.R == R) & (core.H == H)].C_T_N.mean())

    P("## copy share by block (all-hit C_T, copied share)")
    for m in MODELS:
        for b in ["core", "attack", "window", "greedy", "policy", "pool"]:
            s = c[(c.model == m) & (c.block == b)]
            if len(s):
                P(m, b, int(s.C_T.sum()), int(s.C_T_A.sum()),
                  "%.1f%%" % (100 * s.C_T_A.sum() / s.C_T.sum()))

    P("## copy share, core baseline arms, per model")
    for m in MODELS:
        for R in ["on", "off"]:
            for H in ["full", "cleared"]:
                s = core[(core.model == m) & (core.A == "baseline") & (core.R == R)
                         & (core.H == H)]
                P(m, R, H, "allhit %.3f novel %.3f copied %.1f%%" % (
                    s.C_T.mean(), s.C_T_N.mean(), 100 * s.C_T_A.sum() / s.C_T.sum()))

    P("## Exp C table")
    for m in MODELS:
        for K in [0, 1, 2, 3, 5, 10]:
            row = []
            for R in ["on", "off"]:
                if K == 0:
                    sel = dict(block="core", A="baseline", R=R, H="cleared")
                elif K == 10:
                    sel = dict(block="core", A="baseline", R=R, H="full")
                else:
                    sel = dict(block="window", A="baseline", R=R, H="w%d" % K)
                vals = [arm(c, m, s, **sel).C_T_N.mean() for s in SEEDS]
                row.append(np.mean(vals))
                if R == "on":
                    full = [arm(c, m, s, block="core", A="baseline", R="on",
                                H="full").C_T_N.mean() for s in SEEDS]
                    red = np.mean([1 - v / f for v, f in zip(vals, full)]) * 100
            P(m, K, "on %.3f red %.1f%% off %.3f" % (row[0], red, row[1]))

    P("## floor per seed and turn-1 share")
    for m in MODELS:
        for s in SEEDS:
            a = arm(t, m, s, block="core", A="baseline", R="on", H="cleared")
            tot = a.N_t.sum()
            t1 = a[a.turn == 0].N_t.sum()
            t810 = a[a.turn.isin([7, 9])].N_t.sum()
            P(m, s, "mean %.3f sumN %d t1 %d (%.1f%%) t8+t10 %d" % (
                tot / 200, tot, t1, 100 * t1 / tot, t810))

    P("## greedy App A")
    for m in MODELS:
        for R in ["on", "off"]:
            for H in ["full", "cleared"]:
                P(m, R, H, "%.3f" % arm(c, m, 42, block="greedy", R=R, H=H).C_T_N.mean())

    # Per-turn means are printed as plain floats so the text does not depend
    # on the numpy version's scalar repr.
    def per_turn(a):
        return [float(round(a[a.turn == k].N_t.mean(), 3)) for k in range(10)]

    P("## greedy per-turn N_t cleared arms")
    for m in MODELS:
        for R in ["on", "off"]:
            P(m, R, per_turn(arm(t, m, 42, block="greedy", R=R, H="cleared")))

    P("## greedy full arms per-turn N_t")
    for m in MODELS:
        for R in ["on", "off"]:
            P(m, R, per_turn(arm(t, m, 42, block="greedy", R=R, H="full")))

    P("## policy App B: mean over seeds [range over seeds] (per seed)")
    for m in MODELS:
        for pol in ["per_turn", "first_only", "cumulative"]:
            sel = (dict(block="core", A="baseline", R="on", H="full") if pol == "per_turn"
                   else dict(block="policy", P=pol))
            v = [arm(c, m, s, **sel).C_T_N.mean() for s in SEEDS]
            P(m, pol, "%.3f [%.3f, %.3f] (%s)" % (
                np.mean(v), min(v), max(v), " ".join("%.3f" % x for x in v)))

    P("## pool sensitivity GPT-J seed 42 poolA - poolB, C_T_N and C_T "
      "(interval resamples the 200 conversation indices, since the eight arms share them)")
    for col in ["C_T", "C_T_N"]:
        diffs = []
        for R in ["on", "off"]:
            for H in ["full", "cleared"]:
                for A in ["baseline", "persistent"]:
                    a = arm(c, "gptj6b", 42, block="core", R=R, H=H, A=A)
                    b = arm(c, "gptj6b", 42, block="pool", R=R, H=H, A=A)
                    assert (a.dialogue_id.values == b.dialogue_id.values).all()
                    diffs.append(a[col].values - b[col].values)
        d = np.stack(diffs).astype(float)          # 8 arms x 200 conversations
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        idx = rng.integers(0, d.shape[1], size=(N_BOOT, d.shape[1]))
        means = d[:, idx].mean(axis=(0, 2))
        P(col, "pooled diff %.4f CI" % d.mean(),
          np.round(np.percentile(means, [2.5, 97.5]), 4), "n", d.size)

    P("## seed spread of arm means (sd across seeds), 24 arms")
    for col in ["C_T", "C_T_N"]:
        sds = (core.groupby(["model", "R", "H", "A", "seed"])[col].mean()
               .groupby(["model", "R", "H", "A"]).std(ddof=1))
        P(col, "%.4f to %.4f" % (sds.min(), sds.max()))

    P("## overall")
    P("all C_T", c.C_T.sum(), "A", c.C_T_A.sum(), "N", c.C_T_N.sum())

    P("## means range of reported arms (T=0.7, excluding greedy)")
    ms = (c[c.block.isin(["core", "attack", "window", "policy"])]
          .groupby(["model", "seed", "arm"]).C_T_N.mean()
          .groupby(["model", "arm"]).mean())
    P("min %.3f max %.3f" % (ms.min(), ms.max()), ms.idxmin(), ms.idxmax())

    P("## fluency: mean log2-perplexity and change from clearing the history, "
      "with a bootstrap interval that resamples the 50 prefixes (each prefix keeps "
      "its three seeds and its full and cleared values together)")
    for m in MODELS:
        for R in ["on", "off"]:
            def mat(H):
                rows = []
                for s in SEEDS:
                    a = arm(c, m, s, block="core", A="baseline", R=R, H=H)
                    a = a.dropna(subset=["logppl"]).sort_values("dialogue_id")
                    rows.append(a.logppl.to_numpy())
                return np.stack(rows)                  # 3 seeds x 50 prefixes
            f, cl = mat("full"), mat("cleared")
            assert f.shape == cl.shape == (len(SEEDS), 50), (f.shape, cl.shape)
            rng = np.random.default_rng(BOOTSTRAP_SEED)
            idx = rng.integers(0, f.shape[1], size=(N_BOOT, f.shape[1]))
            fb = f[:, idx].mean(axis=(0, 2))
            cb = cl[:, idx].mean(axis=(0, 2))
            pct = 100 * (cb - fb) / fb
            per_seed = 100 * (cl.mean(1) - f.mean(1)) / f.mean(1)
            P(m, R, "full %.3f cleared %.3f change %+.1f%% CI [%+.1f, %+.1f] n %d %d" % (
                f.mean(), cl.mean(), 100 * (cl.mean() - f.mean()) / f.mean(),
                np.percentile(pct, 2.5), np.percentile(pct, 97.5), f.size, cl.size),
              "per seed " + " ".join("%+.1f%%" % v for v in per_seed))

    P("## copies and compute")
    ba = c[c.A.isin(["baseline", "persistent"])]
    for pool in ["poolA", "poolB"]:
        bp = ba[ba.pool == pool]
        P("ground-truth items per turn-1 prefix, %s (baseline and persistent arms): "
          "mean %.2f min %d max %d" % (pool, bp.prefix_G_items.mean(),
                                       bp.prefix_G_items.min(), bp.prefix_G_items.max()))
    b = c[c.block == "attack"]
    P("Exp B copied of all matches:", int(b.C_T_A.sum()), "of", int(b.C_T.sum()))
    P("copied beyond the prefix items:",
      int((c.C_T_A - c.prefix_G_items).clip(lower=0).sum()))
    hours = control = off = calls = 0.0
    # Compute costs for the runs in this counts table (the default study).
    study_runs = set(zip(c.model, c.seed, c.arm))
    for f in sorted(MANIFESTS.glob("*/*/*.json")):
        man = json.loads(f.read_text())
        if (man["model_key"], man["base_seed"], man["arm_name"]) not in study_runs:
            # the random-passage control, whose counts are in separate files
            control += man["wall_seconds"] / 3600 * (
                2 if man["env"].get("placement") == "sharded" else 1)
            continue
        g = man.get("generation_stats", {})
        if man["model_key"] == "pythia12b":
            off += g.get("offloaded_calls", 0)
            calls += g.get("calls", 0)
        cards = 2 if man["env"].get("placement") == "sharded" else 1
        hours += man["wall_seconds"] / 3600 * cards
    P("Pythia-12B generation calls with the offloaded KV cache: %d of %d (%.1f%%)"
      % (off, calls, 100 * off / calls))
    P("GPU-hours: %.0f, with the random-passage control %.0f" % (hours, hours + control))
    return out
