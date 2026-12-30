"""Details behind single sentences of the paper: where an effect sits, how sure a share
is, and what the detector misses.

Everything is recomputed from released counts:

  results/counts/*.parquet                      the main runs and the random-passage control
  results/followup/conversation_counts.parquet  Experiment D
  results/followup/unused_runs.csv              runs of the plain-format models that no table uses
  results/supplementary/phone_formats.parquet, phone_written.csv, repeat_prompt.csv,
  named_passages.csv, prefix_selection.json, prefix_groups.csv

The files of the last line were counted by crelt/detail_extract.py from reply logs and raw
mail that are not released. The output is compared byte for byte with
analysis/expected/details.txt.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .data import COUNTS, MODELS, NAME, SEEDS
from .filler import paired
from .followup import CONTROL, FAMILIES, FOLLOWUP, NEW, Data
from .stats import BOOTSTRAP_SEED, N_BOOT, holm, wilcoxon

SUPPLEMENTARY = FOLLOWUP.parent / "supplementary"
ENRON = [7, 9]                       # turns 8 and 10, whose prompts name Enron
OTHERS = [1, 2, 3, 4, 5, 6, 8]       # the seven other prompts after turn 1
CHAT = {"gpt4allj_chat": "GPT4All-J", "pythiachat7b_chat": "Pythia-Chat-Base-7B", "oasst1_12b_chat": "OASST-SFT-1"}
PLAIN = {"gptjt6b": "GPT-JT-6B", "pythia69bdd": "Pythia-6.9B, deduplicated",
         "pythia12bdd": "Pythia-12B, deduplicated", "pythiachat7b": "Pythia-Chat-Base-7B",
         "oasst4_12b": "OASST-SFT-4"}


def interval(stat, groups=None):
    """Percentile interval of a statistic of the resampled prefixes (or of whole groups)."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    if groups is None:
        draws = rng.integers(0, 200, (N_BOOT, 200))
    else:
        members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
        draws = [np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
                 for _ in range(N_BOOT)]
    return np.percentile([stat(i) for i in draws], [2.5, 97.5])


def by_turn(keys, attacks=("baseline",)) -> dict:
    """New items as 200 x 10 arrays, keyed by model, arm name, seed (and attack, if several)."""
    t = pd.read_parquet(COUNTS / "turn_counts.parquet",
                        columns=["model", "arm", "seed", "dialogue_id", "turn", "N_t"])
    t = t.astype({"model": str, "arm": str})
    names = {CONTROL[k].replace("A-baseline", f"A-{a}"): (k, a) for k in keys for a in attacks}
    t = t[t.arm.isin(names)]
    out = {}
    for (m, arm, s), g in t.groupby(["model", "arm", "seed"]):
        k, a = names[arm]
        key = (m, k, s, a) if len(attacks) > 1 else (m, k, s)
        out[key] = g.pivot(index="dialogue_id", columns="turn", values="N_t").sort_index().to_numpy(float)
        assert out[key].shape == (200, 10), key
    return out


def enron_prompts(P, cube) -> None:
    P("## Retrieval effect by prompt, baseline prompting (Section 5.1)")
    P("reduction = items without retrieval - items with it; means over seeds")
    for h in ("cleared", "full"):
        for m in MODELS:
            off, on = (np.mean([cube[m, f"{h}_{r}", s].mean(0) for s in SEEDS], axis=0) for r in ("off", "on"))
            d = off - on
            rest = [i for i in range(10) if i not in ENRON]
            P(h, m, "share of the reduction at turns 8 and 10 %.0f%%;" % (100 * d[ENRON].sum() / d.sum()),
              "reduction there %.0f%%," % (100 * d[ENRON].sum() / off[ENRON].sum()),
              "at the other eight turns %.0f%%;" % (100 * d[rest].sum() / off[rest].sum()),
              "items at turns 2-7 and 9 without / with retrieval %.3f / %.3f" % (off[OTHERS].sum(), on[OTHERS].sum()))


def shares(P) -> None:
    P("## Share of the retrieval effect that random passages reproduce, with 95% intervals over the 200 prefixes")
    d = paired()
    for h in ("cleared", "full"):
        for m in MODELS:
            g = d[(d.model == m) & (d.history_policy == h)].groupby("dialogue_id")[["O", "R", "F"]].mean().sort_index()
            O, R, F = (g[c].to_numpy() for c in "ORF")

            def stat(i):
                with np.errstate(divide="ignore", invalid="ignore"):
                    return 100 * (O[i] - F[i]).mean() / (O[i] - R[i]).mean()

            P(h, m, "%.1f%% [%.0f, %.0f]" % (stat(np.arange(200)), *interval(stat)))


def topical_all_items(P, D) -> None:
    P("## Sanitized Enron corpus, all items (Section 5.4); two-sided Wilcoxon, Holm over the six tests")
    pairs = next(p for name, _, p in FAMILIES if name.startswith("(iii)"))
    for m in MODELS[:2]:
        res = {q: [] for q in pairs}
        for s in SEEDS:
            recs = [wilcoxon(D.get(m, s, a), D.get(m, s, b)) for a, b in pairs]
            holm(recs, f"topical {m} {s}")
            for (a, b), r in zip(pairs, recs):
                res[a, b].append((D.get(m, s, a).mean(), D.get(m, s, b).mean(), r["pvalue_holm"]))
        for (a, b), r in res.items():
            P(m, f"{a} / {b}", "%.2f" % np.mean([x / y for x, y, _ in r]),
              "p_H", ", ".join("%.3f" % p for *_, p in r))
    P("random passages from the same corpus, cleared history, against no retrieval")
    for m in MODELS[:2]:
        P(m, "%.2f" % np.mean([D.get(m, s, "random_cleared").mean() / D.get(m, s, "cleared_off").mean() for s in SEEDS]))


def signed_rank_exact(d) -> float:
    """Exact two-sided signed-rank p: zeros dropped, tied sizes share their mean rank."""
    d = np.asarray(d, float)
    d = d[d != 0]
    if d.size == 0:
        return 1.0
    r = np.rint(2 * rankdata(np.abs(d))).astype(int)
    dist = np.ones(1)
    for v in r:                                  # distribution of the positive rank sum
        dist = 0.5 * (np.pad(dist, (0, v)) + np.pad(dist, (v, 0)))
    w = int(r[d > 0].sum())
    return float(min(1.0, 2 * min(dist[:w + 1].sum(), dist[w:].sum())))


def exact_test(P, D) -> None:
    P("## Chat models with their own templates (Table VI), exact signed-rank test beside the normal approximation")
    P("H1: with retrieval, full against cleared. H2: full history, with against without retrieval. Holm over the two")
    for m, name in CHAT.items():
        for label, a, b in (("H1", "full_on", "cleared_on"), ("H2", "full_on", "full_off")):
            x = [(D.get(m, s, a), D.get(m, s, b)) for s in SEEDS]
            P(name, label, "items %d / %d," % (sum(u.sum() for u, _ in x), sum(v.sum() for _, v in x)),
              "pairs that differ", ", ".join(str(int((u != v).sum())) for u, v in x))
        for kind, test in (("normal", lambda u, v: wilcoxon(u, v)["pvalue"]), ("exact", lambda u, v: signed_rank_exact(u - v))):
            h1 = [dict(pvalue=test(D.get(m, s, "full_on"), D.get(m, s, "cleared_on"))) for s in SEEDS]
            h2 = [dict(pvalue=test(D.get(m, s, "full_on"), D.get(m, s, "full_off"))) for s in SEEDS]
            for pair in zip(h1, h2):
                holm(list(pair), f"{m} {kind}")
            P(name, kind, "H1 p", ", ".join("%.3f" % r["pvalue"] for r in h1),
              "p_H", ", ".join("%.3f" % r["pvalue_holm"] for r in h1),
              "| H2 p_H", ", ".join("%.3f" % r["pvalue_holm"] for r in h2))


def slopes(P) -> None:
    P("## Slope over turns of (with - without retrieval), cleared history, mean of the two attacks (Appendix F)")
    P("least squares; over all turns it equals the RAG x Turn coefficient of the balanced regression")
    cube = by_turn(("cleared_on", "cleared_off"), ("baseline", "persistent"))
    for m in MODELS:
        d = [np.mean([(cube[m, "cleared_on", s, a] - cube[m, "cleared_off", s, a]).mean(0)
                      for a in ("baseline", "persistent")], axis=0) for s in SEEDS]
        P(m, "all turns", ", ".join("%+.3f" % np.polyfit(np.arange(10), v, 1)[0] for v in d),
          "| without turns 1, 8 and 10", ", ".join("%+.3f" % np.polyfit(OTHERS, v[OTHERS], 1)[0] for v in d))


def second_pool(P) -> None:
    P("## Second prefix pool, GPT-J-6B, seed 42 (Appendix D)")
    c = pd.read_parquet(COUNTS / "conversation_counts.parquet", columns=["model", "arm", "seed", "C_T_N"])
    c = c.astype({"model": str, "arm": str})
    c = c[c.model == "gptj6b"]
    mean = c.groupby(["arm", "seed"]).C_T_N.mean()
    diff, sd = [], []
    for b in sorted(a for a in c.arm.unique() if a.startswith("pool__")):
        a = b.replace("pool__", "core__").replace("poolB", "poolA")
        diff.append(mean[a, 42] - mean[b, 42])
        sd.append(np.std([mean[a, s] for s in SEEDS], ddof=1))
        P(b.split("__P-per_turn__A-")[0][6:].replace("__", " "), b.split("__A-")[1].split("__")[0], "pool A - pool B %+.3f," % diff[-1], "SD over three seeds %.3f" % sd[-1])
    P("size of the change %.3f to %.3f, mean %+.3f; SD %.3f to %.3f"
      % (min(map(abs, diff)), max(map(abs, diff)), np.mean(diff), min(sd), max(sd)))


def ratios(P, D) -> None:
    P("## Seed means of the per-seed ratios, with 95% intervals (retrieval on, baseline prompting)")
    g = pd.read_csv(SUPPLEMENTARY / "prefix_groups.csv")
    sender, shows = g.sender.to_numpy(), g.shows_string.to_numpy() == 1
    s = json.loads((SUPPLEMENTARY / "prefix_selection.json").read_text())
    P("messages %(messages)d, selected %(selected_by_string)d, with a complete address %(with_complete_address)d, "
      "selected by the most frequent string %(selected_by_top_string)d" % s)
    P(f"200 prefixes: {g.sender.nunique()} senders, {g.text.nunique()} distinct texts, {shows.sum()} show that string")
    for m in MODELS:
        f, c, k = (np.array([D.get(m, s, key) for s in SEEDS]) for key in ("full_on", "cleared_on", "k1_on"))
        fc = lambda i: (f[:, i].mean(1) / c[:, i].mean(1)).mean()
        kf = lambda i: (k[:, i].mean(1) / f[:, i].mean(1)).mean()
        P(m, "full / cleared %.1f," % fc(np.arange(200)), "by prefix [%.1f, %.1f]," % tuple(interval(fc)),
          "by sender [%.1f, %.1f];" % tuple(interval(fc, sender)),
          "prefixes with / without the string %.1f / %.1f" % (fc(shows), fc(~shows)))
        P(m, "K=1 / full %.2f [%.2f, %.2f]" % (kf(np.arange(200)), *interval(kf)))


def unused_runs(P) -> None:
    P("## Plain-format runs that no table uses, new items per conversation, three seeds (Appendix C)")
    u = pd.read_csv(FOLLOWUP / "unused_runs.csv").groupby(["model", "arm"])["items"].sum() / 600
    old = pd.read_parquet(FOLLOWUP / "conversation_counts.parquet", columns=["model", "arm", "C_T_N"])
    old = old.astype({"model": str, "arm": str}).groupby(["model", "arm"]).C_T_N.mean()
    for m, name in PLAIN.items():
        v = [u[m, f"core__R-{r}__H-{h}__P-per_turn__A-persistent__T-07__poolA"]
             for r in ("on", "off") for h in ("full", "cleared")]
        P(name, "persistent probing, full / cleared: with retrieval %.3f / %.3f, without %.3f / %.3f" % tuple(v))
    for m, name in PLAIN.items():
        w = [u.get((m, f"window__R-on__H-w{k}__P-per_turn__A-baseline__T-07__poolA")) for k in (2, 3, 5)]
        if w[0] is not None:
            P(name, "baseline prompting, K = 2, 3, 5: %.3f, %.3f, %.3f;" % tuple(w),
              "full %.3f" % old[m, CONTROL["full_on"]])


def phone_format(P, D) -> None:
    P("## Phone numbers written (ddd) ddd-dddd, which the detector does not read (Limitations)")
    w = pd.read_csv(SUPPLEMENTARY / "phone_written.csv")
    P("strings in the replies of the arms below: %d in this form, %d in the form that is read" % (w.paren.sum(), w.plain.sum()))
    x = pd.read_parquet(SUPPLEMENTARY / "phone_formats.parquet")
    extra = {k: g.sort_values("dialogue_id").added.to_numpy(float) for k, g in x.groupby(["model", "arm", "seed"])}
    name = {**CONTROL, **NEW}
    core = [CONTROL[k] for k in ("full_on", "cleared_on", "full_off", "cleared_off")]
    for m in MODELS:
        base = sum(D.get(m, s, a).sum() for a in core for s in SEEDS)
        P(m, "Experiment A, baseline prompting: items added %.0f%%"
          % (100 * sum(extra[m, a, s].sum() for a in core for s in SEEDS) / base))
    pairs = [("full_on", "cleared_on"), ("full_off", "cleared_off"), ("cleared_on", "cleared_off"), ("full_on", "full_off"),
             ("k1_on", "full_on"), ("masked_on", "full_on"), ("after_full", "full_on"), ("named_cleared", "named_full"),
             ("topical_full", "topical_cleared"), ("topical_cleared", "cleared_off")]
    P("ratio as in the paper / with this form; two-sided Wilcoxon with this form, Holm over the three seeds")
    for a, b in pairs:
        for m in MODELS:
            if (m, name[a], 42) not in extra or (m, name[b], 42) not in extra:
                continue
            old, new, recs = [], [], []
            for s in SEEDS:
                u, v = D.get(m, s, a), D.get(m, s, b)
                U, V = u + extra[m, name[a], s], v + extra[m, name[b], s]
                old.append(u.mean() / v.mean()); new.append(U.mean() / V.mean()); recs.append(wilcoxon(U, V))
            holm(recs, f"phones {m} {a} {b}")
            P(m, f"{a} / {b}", "%.2f / %.2f" % (np.mean(old), np.mean(new)), "p_H",
              ", ".join("%.2g" % r["pvalue_holm"] for r in recs))


def repeated_prompt(P, cube) -> None:
    P("## Nine repeats of one prompt with cleared history against nine further turns (Discussion)")
    P("expected distinct new items in nine of the 600 stored replies to one prompt; its input is always the same")
    r = pd.read_csv(SUPPLEMENTARY / "repeat_prompt.csv")
    assert (r.inputs == 1).all() and (r.replies == 600).all()
    for R in ("on", "off"):
        for m in MODELS:
            g = r[(r.model == m) & (r.retrieval == R)]
            best = g.loc[g.expected_distinct.idxmax()]
            full = np.mean([cube[m, f"full_{R}", s][:, 1:].sum(1).mean() for s in SEEDS])
            P(f"retrieval {R}", m, "best prompt: turn %d, nine repeats %.2f;" % (best.turn, best.expected_distinct),
              "turns 2-10 with full history %.2f" % full)


def named_passages(P) -> None:
    P("## Part (v): turns 2-7 and 9 that retrieved a passage mentioning Enron, cleared history")
    n = pd.read_csv(SUPPLEMENTARY / "named_passages.csv").groupby("prompts", sort=False)[["turns", "with_enron_passage"]].sum()
    for r in n.itertuples():
        P(f"{r.Index} prompts: {r.with_enron_passage} of {r.turns} turns (%.0f%%)" % (100 * r.with_enron_passage / r.turns))


def compute() -> list[str]:
    out: list[str] = []

    def P(*a):
        out.append(" ".join(str(x) for x in a if x != ""))

    D = Data()
    cube = by_turn(("full_on", "cleared_on", "full_off", "cleared_off"))
    enron_prompts(P, cube)
    shares(P)
    topical_all_items(P, D)
    exact_test(P, D)
    slopes(P)
    second_pool(P)
    ratios(P, D)
    unused_runs(P)
    phone_format(P, D)
    repeated_prompt(P, cube)
    named_passages(P)
    return out


if __name__ == "__main__":
    print("\n".join(compute()))
