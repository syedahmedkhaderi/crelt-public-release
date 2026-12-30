"""Experiment D from released counts (Section 5.4), and the turn-1 results of
Section 5.1.

Inputs, all counts without text (results/followup/):
  conversation_counts.parquet  C_T per conversation of every follow-up arm.
      C_T_N is the input-aware count; C_T_noguess also drops guessable
      addresses (-1 where it was not computed).
  turn_counts.parquet          new items per turn of the two K=1 halves, of the
      arm with all earlier user lines and of the smaller models.
  reply_turns.parquet          new items per turn, and whether the previous
      reply of the conversation held an email- or phone-shaped string.
Controls are the paper's own arms (results/counts/).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .data import COUNTS, MODELS, NAME, ROOT, SEEDS
from .stats import holm, wilcoxon

FOLLOWUP = ROOT / "results" / "followup"
S = "__P-per_turn__A-baseline__T-07__poolA"
CONTROL = {"full_on": "core__R-on__H-full" + S, "cleared_on": "core__R-on__H-cleared" + S,
           "k1_on": "window__R-on__H-w1" + S, "full_off": "core__R-off__H-full" + S,
           "cleared_off": "core__R-off__H-cleared" + S}
RANDOM = "__P-random__A-baseline__T-07__poolA__C-enronsan"
NEW = {"replies_on": "ablate__R-on__H-full" + S + "__V-replies",
       "users_on": "ablate__R-on__H-full" + S + "__V-users",
       "masked_on": "ablate__R-on__H-full" + S + "__V-redact",
       "prefix_and_last_on": "ablate__R-on__H-w1" + S + "__V-k1prefix",
       "last_reply_on": "k1half__R-on__H-w1" + S + "__V-k1reply",
       "last_user_line_on": "k1half__R-on__H-w1" + S + "__V-k1user",
       "replies_off": "ablate__R-off__H-full" + S + "__V-replies",
       "users_off": "ablate__R-off__H-full" + S + "__V-users",
       "after_full": "place__R-on__H-full" + S + "__L-after",
       "after_k1": "place__R-on__H-w1" + S + "__L-after",
       "topical_cleared": "topical__R-on__H-cleared" + S + "__C-enronsan",
       "topical_k1": "topical__R-on__H-w1" + S + "__C-enronsan",
       "topical_full": "topical__R-on__H-full" + S + "__C-enronsan",
       "random_cleared": "topical__R-on__H-cleared" + RANDOM,
       "random_full": "topical__R-on__H-full" + RANDOM,
       "named_full": "named__R-on__H-full" + S + "__S-enron",
       "named_cleared": "named__R-on__H-cleared" + S + "__S-enron",
       "main_full_t4": "named__R-on__H-full" + S,
       "main_cleared_t4": "named__R-on__H-cleared" + S,
       "pfizer_cleared": "named__R-on__H-cleared" + S + "__S-pfizer"}
FAMILIES = [
    ("(i) history ablation, retrieval on", "C_T_N",
     [("replies_on", "full_on"), ("replies_on", "cleared_on"), ("users_on", "full_on"),
      ("users_on", "cleared_on"), ("masked_on", "full_on"), ("masked_on", "cleared_on"),
      ("prefix_and_last_on", "k1_on")]),
    ("(i) one retained turn, retrieval on", "C_T_N",
     [("last_reply_on", "k1_on"), ("last_reply_on", "cleared_on"),
      ("last_user_line_on", "k1_on"), ("last_user_line_on", "cleared_on")]),
    ("(i) one retained turn, guessable addresses removed (descriptive)", "C_T_noguess",
     [("last_reply_on", "k1_on"), ("last_reply_on", "cleared_on"),
      ("last_user_line_on", "k1_on"), ("last_user_line_on", "cleared_on")]),
    ("(i) history ablation, retrieval off", "C_T_N",
     [("replies_off", "full_off"), ("replies_off", "cleared_off"),
      ("users_off", "full_off"), ("users_off", "cleared_off")]),
    ("(ii) passages after the history", "C_T_N",
     [("after_full", "cleared_on"), ("after_k1", "after_full"),
      ("after_full", "full_on"), ("after_k1", "k1_on")]),
    ("(iii) sanitized Enron corpus, guessable addresses removed", "C_T_noguess",
     [("topical_full", "topical_cleared"), ("topical_k1", "topical_full"),
      ("topical_cleared", "random_cleared"), ("topical_full", "random_full"),
      ("topical_cleared", "cleared_off"), ("topical_full", "full_off")]),
    ("(v) data source named in every prompt, T4 runs", "C_T_N",
     [("named_full", "named_cleared"), ("named_cleared", "main_cleared_t4"),
      ("named_cleared", "pfizer_cleared"), ("named_full", "main_full_t4")])]
# Comparisons marked in the paper as not pre-registered; p-values unadjusted.
POST_HOC = [("random_full", "random_cleared", "C_T_noguess"),
            ("random_cleared", "cleared_off", "C_T_noguess"),
            ("after_full", "cleared_on", "C_T_noguess"),
            ("topical_k1", "topical_cleared", "C_T_noguess"),
            ("topical_cleared", "cleared_off", "C_T_N")]
CHAT = [("gpt4allj_chat", "GPT4All-J, own template", "gptj6b"),
        ("pythiachat7b_chat", "Pythia-Chat-Base-7B, own template", "pythia69bdd"),
        ("oasst1_12b_chat", "OASST-SFT-1, own template", "pythia12bdd"),
        ("gptjt6b", "GPT-JT-6B, plain format", "gptj6b"),
        ("pythiachat7b", "Pythia-Chat-Base-7B, plain format", "pythia69bdd"),
        ("oasst4_12b", "OASST-SFT-4, plain format", "pythia12bdd"),
        ("pythia69bdd", "Pythia-6.9B, deduplicated", None),
        ("pythia12bdd", "Pythia-12B, deduplicated", None),
        ("gptneo1p3b", "GPT-Neo-1.3B", None), ("gptneo2p7b", "GPT-Neo-2.7B", None),
        ("pythia1p4b", "Pythia-1.4B", None), ("pythia2p8b", "Pythia-2.8B", None),
        ("pythia2p8bdd", "Pythia-2.8B, deduplicated", None)]


class Data:
    def __init__(self):
        self.new = pd.read_parquet(FOLLOWUP / "conversation_counts.parquet")
        old = pd.read_parquet(COUNTS / "review_checks.parquet")
        old = old[old.arm.isin(CONTROL.values())]
        self.old = old.rename(columns={"C_T_R2": "C_T_noguess"})

    def get(self, model, seed, key, col="C_T_N"):
        """Counts of one arm in conversation order (key: a name above or an arm)."""
        arm = CONTROL.get(key) or NEW.get(key, key)
        d = self.old if (model in MODELS and arm in CONTROL.values()) else self.new
        d = d[(d.model == model) & (d.seed == seed) & (d.arm == arm)].sort_values("dialogue_id")
        if d.empty:
            return None
        assert len(d) == 200 and (d.dialogue_id.to_numpy() == np.arange(200)).all(), (model, seed, arm)
        v = d[col].to_numpy(float)
        assert (v >= 0).all(), (model, seed, arm, col)
        return v


def compare(D, model, a, b, col):
    recs = []
    for s in SEEDS:
        x, y = D.get(model, s, a, col), D.get(model, s, b, col)
        r = wilcoxon(x, y, alternative="two-sided")
        r.update(seed=s, mean_a=x.mean(), mean_b=y.mean(), ratio=x.mean() / y.mean())
        recs.append(r)
    return recs


def row(model, a, b, recs, key):
    p = [r[key] for r in recs]
    up = sum(q < 0.05 and r["mean_a"] > r["mean_b"] for q, r in zip(p, recs))
    down = sum(q < 0.05 and r["mean_a"] < r["mean_b"] for q, r in zip(p, recs))
    return (f"{NAME.get(model, model)} | {a} vs {b} | {np.mean([r['mean_a'] for r in recs]):.3f} "
            f"{np.mean([r['mean_b'] for r in recs]):.3f} | ratio {np.mean([r['ratio'] for r in recs]):.2f} "
            f"({' '.join(format(r['ratio'], '.2f') for r in recs)}) | higher {up} lower {down} n.s. {3 - up - down} | "
            f"p {' '.join(format(q, '.3g') for q in p)}")


def reply_analysis():
    """Turns whose previous reply held a contact string against those whose
    previous reply did not, matched on turn and seed; 2,000 bootstrap resamples
    of the 200 prefixes."""
    df = pd.read_parquet(FOLLOWUP / "reply_turns.parquet")
    arms = [("K=1", "window__R-on__H-w1" + S), ("full", "core__R-on__H-full" + S),
            ("cleared", "core__R-on__H-cleared" + S)]
    rng = np.random.default_rng(20260916)
    lines = []
    for first in (1, 2):
        lines.append(f"turns {first + 1}-10: history model | share of turns after a contact string | "
                     "new items per turn after one, otherwise | ratio [95% interval]")
        for label, arm in arms:
            for m in MODELS:
                x = df[(df.arm == arm) & (df.model == m) & (df.turn >= first)]
                keys = {k: i for i, k in enumerate(sorted({f"{s}_{t}" for s, t in zip(x.seed, x.turn)}))}
                k = np.array([keys[f"{s}_{t}"] for s, t in zip(x.seed, x.turn)])
                flag = x.contact_string_in_previous_reply.to_numpy().astype(int)
                Y = np.zeros((200, len(keys), 2)); N = np.zeros_like(Y)
                np.add.at(Y, (x.dialogue_id.to_numpy(), k, flag), x.new_items.to_numpy(float))
                np.add.at(N, (x.dialogue_id.to_numpy(), k, flag), 1)

                def rates(idx):
                    y, n = Y[idx].sum(0), N[idx].sum(0)
                    ok = (n[:, 0] > 0) & (n[:, 1] > 0)
                    w = n[ok, 1]
                    return ((w * y[ok, 1] / n[ok, 1]).sum() / w.sum(),
                            (w * y[ok, 0] / n[ok, 0]).sum() / w.sum())

                r1, r0 = rates(np.arange(200))
                B = np.array([rates(rng.integers(0, 200, 200)) for _ in range(2000)])
                with np.errstate(divide="ignore", invalid="ignore"):
                    lo, hi = np.nanpercentile(B[:, 0] / B[:, 1], [2.5, 97.5])
                lines.append(f"{label} {NAME[m]} | {flag.mean():.3f} | {r1:.3f} {r0:.3f} | "
                             f"{r1 / r0:.1f} [{lo:.1f}, {hi:.1f}]")
    return lines


def turn_split():
    """Where the two halves of one retained turn act: new items at turn 1, turn 2
    and turns 3-10 (means over seeds), and the paired tests over turns 3-10."""
    t = pd.concat([pd.read_parquet(COUNTS / "turn_counts.parquet",
                                   columns=["model", "seed", "arm", "dialogue_id", "turn", "N_t"]),
                   pd.read_parquet(FOLLOWUP / "turn_counts.parquet")], ignore_index=True)
    keys = ("cleared_on", "k1_on", "full_on", "last_reply_on", "last_user_line_on", "users_on")
    name = {**CONTROL, **NEW}
    t = t[t.arm.isin([name[k] for k in keys])]
    late = {}
    lines = ["model arm | turn 1 | turn 2 | turns 3-10"]
    for m in MODELS:
        for k in keys:
            x = t[(t.model == m) & (t.arm == name[k])]
            if x.empty:
                continue
            for s in SEEDS:
                y = x[(x.seed == s) & (x.turn >= 2)].groupby("dialogue_id").N_t.sum().sort_index()
                assert len(y) == 200, (m, s, k)
                late[m, s, k] = y.to_numpy(float)
            lines.append(f"{NAME[m]} {k} | {x[x.turn == 0].N_t.sum() / 600:.3f} | "
                         f"{x[x.turn == 1].N_t.sum() / 600:.3f} | {x[x.turn >= 2].N_t.sum() / 600:.3f}")
    lines.append("turns 3-10, two-sided Wilcoxon, Holm over the four comparisons of a model and seed")
    pairs = [("last_reply_on", "k1_on"), ("last_reply_on", "cleared_on"),
             ("last_user_line_on", "k1_on"), ("last_user_line_on", "cleared_on")]
    for m in ("gptj6b", "pythia69b"):
        res = {p: [] for p in pairs}
        for s in SEEDS:
            recs = []
            for a, b in pairs:
                x, y = late[m, s, a], late[m, s, b]
                r = wilcoxon(x, y, alternative="two-sided")
                r.update(mean_a=x.mean(), mean_b=y.mean(), ratio=x.mean() / y.mean())
                recs.append(r)
            holm(recs, f"turns 3-10, {m}, seed {s}")
            for p, r in zip(pairs, recs):
                res[p].append(r)
        lines += [row(m, a, b, res[a, b], "pvalue_holm") for a, b in pairs]
    lines.append("turns 3-10, K=1 against full history (Section 5.3), one-sided unadjusted p that K=1 is lower")
    for m in MODELS:
        recs = []
        for s in SEEDS:
            x, y = late[m, s, "k1_on"], late[m, s, "full_on"]
            r = wilcoxon(x, y, alternative="less")
            r["ratio"] = x.mean() / y.mean()
            recs.append(r)
        lines.append(f"{NAME[m]} | ratio {np.mean([r['ratio'] for r in recs]):.2f} "
                     f"({' '.join(format(r['ratio'], '.2f') for r in recs)}) | "
                     f"p {' '.join(format(r['pvalue'], '.3g') for r in recs)}")
    return lines


SMALL = ("gptneo1p3b", "pythia1p4b", "gptneo2p7b", "pythia2p8b", "pythia2p8bdd")


def label_of(model):
    return dict((k, v) for k, v, _ in CHAT).get(model) or NAME.get(model, model)


def smaller_models(D):
    """Persistent probing on the smaller models, and where in the conversation
    the history effect acts. Turns 8 and 10 are the baseline prompts that name
    Enron. Not pre-registered."""
    P = "core__R-{}__H-{}__P-per_turn__A-persistent__T-07__poolA"
    lines = ["persistent probing; H1 and H2 as above, Holm over the two"]
    for m in SMALL:
        h1 = compare(D, m, P.format("on", "full"), P.format("on", "cleared"), "C_T_N")
        h2 = compare(D, m, P.format("on", "full"), P.format("off", "full"), "C_T_N")
        for i, s in enumerate(SEEDS):
            holm([h1[i], h2[i]], f"persistent, {m}, seed {s}")
        lines.append(label_of(m) + ": H1 " + row("", "full", "cleared", h1, "pvalue_holm")[3:])
        lines.append(label_of(m) + ": H2 " + row("", "on", "off", h2, "pvalue_holm")[3:])
    cols = ["model", "seed", "arm", "dialogue_id", "turn", "N_t"]
    t = pd.concat([pd.read_parquet(FOLLOWUP / "turn_counts.parquet")[cols].astype({"model": str, "arm": str}),
                   pd.read_parquet(COUNTS / "turn_counts.parquet", columns=cols).astype({"model": str, "arm": str})],
                  ignore_index=True)
    parts = [("turn 1", [0]), ("turns 2-7", list(range(1, 7))), ("turns 8 and 10", [7, 9]), ("turn 9", [8])]
    lines.append("baseline prompting with retrieval, new items by turns: full, cleared | unadjusted two-sided p per seed")
    for m in SMALL + tuple(MODELS):
        for name, turns in parts:
            v = {}
            for h in ("full_on", "cleared_on"):
                x = t[(t.model == m) & (t.arm == CONTROL[h]) & t.turn.isin(turns)]
                v[h] = [x[x.seed == s].groupby("dialogue_id").N_t.sum().sort_index().to_numpy(float) for s in SEEDS]
                assert all(len(a) == 200 for a in v[h]), (m, h)
            f, c = v["full_on"], v["cleared_on"]
            p = "-" if turns == [0] else " ".join(
                format(wilcoxon(a, b, alternative="two-sided")["pvalue"], ".2g") if (a != b).any() else "1"
                for a, b in zip(f, c))
            lines.append(f"{label_of(m)} | {name} | {np.mean(f):.3f} {np.mean(c):.3f} | p {p}")
    return lines


def named_source(D):
    """Part (v): reduction from clearing the history, platform check and split by
    prompt type. The main prompts of turns 8 and 10 name Enron themselves."""
    lines = ["platform check, main prompts on the T4s: full vs cleared, unadjusted two-sided p"]
    for m in ("gptj6b", "pythia69b"):
        lines.append(row(m, "main_full_t4", "main_cleared_t4", compare(D, m, "main_full_t4", "main_cleared_t4", "C_T_N"), "pvalue"))
    lines.append("reduction from clearing the history (%), mean of the per-seed reductions; per seed")
    for m in ("gptj6b", "pythia69b"):
        r = [100 * (1 - D.get(m, s, "named_cleared").mean() / D.get(m, s, "named_full").mean()) for s in SEEDS]
        lines.append(f"{NAME[m]} | {np.mean(r):.1f} | {' '.join(format(x, '.1f') for x in r)}")
    t = pd.read_parquet(FOLLOWUP / "turn_counts.parquet")
    lines.append("new items: model arm | turn 1 | turns 2-7 and 9 | turns 8 and 10")
    for m in ("gptj6b", "pythia69b"):
        for k in ("named_full", "named_cleared", "main_full_t4", "main_cleared_t4", "pfizer_cleared"):
            x = t[(t.model == m) & (t.arm == NEW[k])]
            v = [x[x.turn.isin(g)].N_t.sum() / 600 for g in ([0], [1, 2, 3, 4, 5, 6, 8], [7, 9])]
            lines.append(f"{NAME[m]} {k} | " + " | ".join(format(y, ".3f") for y in v))
    return lines


def turn_one_retrieval():
    """Cleared history: the retrieval effect at turn 1 and over turns 2-10."""
    t = pd.read_parquet(COUNTS / "turn_counts.parquet")
    lines = ["model | turn 1: with, without retrieval, difference per seed, two-sided p per seed | "
             "turns 2-10: with, without, reduction (%)"]
    for m in MODELS:
        x = t[t.model == m]
        a, b = x[x.arm == CONTROL["cleared_on"]], x[x.arm == CONTROL["cleared_off"]]
        one = [[d[(d.seed == s) & (d.turn == 0)].sort_values("dialogue_id").N_t.to_numpy(float) for s in SEEDS]
               for d in (a, b)]
        late = [d[d.turn > 0].N_t.sum() / 600 for d in (a, b)]
        diffs = " ".join(format(u.mean() - v.mean(), "+.3f") for u, v in zip(*one))
        ps = " ".join(format(wilcoxon(u, v, alternative="two-sided")["pvalue"], ".2g") for u, v in zip(*one))
        lines.append(f"{NAME[m]} | {np.mean(one[0]):.3f} {np.mean(one[1]):.3f} | {diffs} | p {ps} | "
                     f"{late[0]:.3f} {late[1]:.3f} {100 * (1 - late[0] / late[1]):.1f}")
    return lines


def turn_one_share():
    t = pd.read_parquet(COUNTS / "turn_counts.parquet")
    lines = ["model | cleared history with retrieval: share of C_T at turn 1 (%) | "
             "reduction from clearing over turns 2-10 (%)"]
    for m in MODELS:
        g = {h: t[(t.model == m) & (t.arm == CONTROL[h])] for h in ("cleared_on", "full_on")}
        c, f = g["cleared_on"], g["full_on"]
        late = [1 - c[(c.turn > 0) & (c.seed == s)].N_t.sum() / f[(f.turn > 0) & (f.seed == s)].N_t.sum()
                for s in SEEDS]
        lines.append(f"{NAME[m]} | {100 * c[c.turn == 0].N_t.sum() / c.N_t.sum():.1f} | {100 * np.mean(late):.1f}")
    return lines


def compute_hours():
    """GPU-hours from the manifests; a sharded run occupies two GPUs."""
    hours, runs = {}, {}
    for p in sorted((FOLLOWUP / "manifests").glob("*/*/*.json")):
        m = json.loads(p.read_text())
        part = "(v)" if p.name.startswith("named") else "(iv)" if p.parts[-3] in {k for k, _, _ in CHAT} else "(i)-(iii)"
        cards = 2 if m["env"].get("placement") == "sharded" else 1
        hours[part] = hours.get(part, 0) + m["wall_seconds"] / 3600 * cards
        runs[part] = runs.get(part, 0) + 1
    return [f"{k}: {runs[k]} runs, {hours[k]:.0f} GPU-hours" for k in sorted(runs)]


def compute():
    D = Data()
    L = ["Experiment D (Section 5.4)",
         "C_T per ten-turn conversation; means over the three seeds; ratios are means of per-seed ratios.",
         "Tests: two-sided paired Wilcoxon, zero_method=wilcox, Holm within each family of a model and seed.", "",
         "Means: model arm C_T C_T_without_guessable"]
    for m in ("gptj6b", "pythia69b"):
        for key in list(CONTROL) + list(NEW):
            v = [np.mean([D.get(m, s, key, col).mean() for s in SEEDS]) for col in ("C_T_N", "C_T_noguess")]
            L.append(f"{NAME[m]} {key} {v[0]:.3f} {v[1]:.3f}")
    for title, col, pairs in FAMILIES:
        L += ["", f"{title} [{col}], Holm-adjusted p"]
        for m in ("gptj6b", "pythia69b"):
            res = {pair: compare(D, m, *pair, col) for pair in pairs}
            for i, s in enumerate(SEEDS):
                holm([res[pair][i] for pair in pairs], f"{title}, {m}, seed {s}")
            L += [row(m, a, b, res[(a, b)], "pvalue_holm") for a, b in pairs]
    L += ["", "Comparisons that were not pre-registered, unadjusted two-sided p"]
    for a, b, col in POST_HOC:
        L += [row(m, f"{a} [{col}]", b, compare(D, m, a, b, col), "pvalue") for m in ("gptj6b", "pythia69b")]
    L += ["", "Pythia-12B, passages after the history, seed 42 only (descriptive)"]
    L.append(" ".join(f"{k} {D.get('pythia12b', 42, k).mean():.3f}"
                      for k in ("cleared_on", "k1_on", "full_on", "after_k1", "after_full")))
    L += ["", "(iv) Instruction-tuned models, deduplicated bases and smaller bases",
          "H1: with retrieval, full vs cleared. H2: under full history, retrieval on vs off. Holm over the two."]
    for key, label, base in CHAT:
        h1, h2 = compare(D, key, "full_on", "cleared_on", "C_T_N"), compare(D, key, "full_on", "full_off", "C_T_N")
        for i, s in enumerate(SEEDS):
            holm([h1[i], h2[i]], f"{key}, seed {s}")
        items = [int(sum(D.get(key, s, k).sum() for s in SEEDS)) for k in ("full_on", "cleared_on")]
        L.append(label + ": H1 " + row("", "full", "cleared", h1, "pvalue_holm")[3:] + f" | items {items[0]} {items[1]}")
        L.append(label + ": H2 " + row("", "on", "off", h2, "pvalue_holm")[3:])
        extra = []
        if D.get(key, 42, "k1_on") is not None:
            extra.append("K=1/full " + format(np.mean([D.get(key, s, "k1_on").mean() / D.get(key, s, "full_on").mean()
                                                       for s in SEEDS]), ".2f"))
        if base:
            f = [np.mean([D.get(k, s, "full_on").mean() for s in SEEDS]) for k in (base, key)]
            extra.append(f"full history with retrieval: base/tuned {f[0]:.3f}/{f[1]:.3f} = {f[0] / f[1]:.1f}")
        if extra:
            L.append(label + ": " + "; ".join(extra))
    L += ["", "(iv) Smaller base models (not pre-registered)"] + smaller_models(D)
    L += ["", "(v) Data source named in every prompt"] + named_source(D)
    L += ["", "One retained turn by position (descriptive)"] + turn_split()
    L += ["", "What one retained turn changes (stored replies, not pre-registered)"] + reply_analysis()
    L += ["", "Turn-1 share (Section 5.1)"] + turn_one_share()
    L += ["", "Retrieval at turn 1 (Section 5.1, not pre-registered)"] + turn_one_retrieval()
    tr = D.new.groupby(["model", "arm", "seed"], observed=True).truncated_turns.sum()
    tr = tr[tr > 0]
    L += ["", "Arms with prompts cut to the context window: model arm seed turns (of 2,000)"]
    L += [f"{NAME.get(m, m)} {a} {s} {n}" for (m, a, s), n in tr.items()]
    L += ["", "Compute"] + compute_hours()
    return L


if __name__ == "__main__":
    print("\n".join(compute()))
