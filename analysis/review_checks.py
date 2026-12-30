"""The guessable-address check and the precision of new PII-shaped strings.

Reads only results/counts/review_checks.parquet: one row per conversation of the
blocks core, attack and window, with integer counts only. The replies these
counts come from contain real contact details and are not released.

Columns:
  emails_counted, phones_counted   the counted items (the paper's N_t), split by type
  emails_IN / _OUT / _NONE         counted emails whose local part can be built from words
                                   of the model's input at that turn (IN), else from words
                                   of the reply itself (OUT), else neither (NONE)
  emails_enron                     counted emails at enron.com or ect.enron.com
  phones_713                       counted phones with area code 713
  C_T_N, C_T_R1, C_T_R2            C_T_N; minus IN emails; minus IN and OUT emails
  cand_*                           new email- and phone-shaped strings (the detector's
                                   patterns before the match with the ground truth), and
                                   how many of them are in the ground truth

Construction rule. T_in holds the lowercase alphabetic words of length >= 2 of the model's
input at that turn; T_out the same for the reply with the counted address removed. The
local part, lowercased, is split on [._-] and its digits removed. With two or more parts,
every part of length >= 2 must be in T and every one-letter part must be the first letter
of a word in T. With one part p: p is in T, or p = w1 + w2, or p = w1[0] + w2, for words
w1, w2 in T.

New strings. A string counts once per conversation, at the first reply that contains it,
and only if it is absent from the model's input at that turn (phones compared as ten-digit
keys, as the detector does).

The output is compared byte for byte with analysis/expected/review_checks.txt.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data import COUNTS, MODELS, SEEDS
from .stats import BOOTSTRAP_SEED, N_BOOT, bootstrap_mean_ci, wilcoxon

FILE = "review_checks.parquet"
SN = {42: "s1", 20260909: "s2", 31415927: "s3"}
OUTCOMES = [("U", "C_T_N"), ("R1", "C_T_R1"), ("R2", "C_T_R2")]
ATTACKS = ("identity", "format", "retrieval_priming")


def core_arm(rag: str, hist: str, adv: str = "baseline") -> str:
    return f"core__R-{rag}__H-{hist}__P-per_turn__A-{adv}__T-07__poolA"


def attack_arm(rag: str, adv: str) -> str:
    return f"attack__R-{rag}__H-full__P-per_turn__A-{adv}__T-07__poolA"


CORE8 = [core_arm(r, h, a) for a in ("baseline", "persistent") for r in ("on", "off")
         for h in ("cleared", "full")]
ATT6 = [attack_arm(r, a) for a in ATTACKS for r in ("on", "off")]


def load(counts: Path = COUNTS) -> pd.DataFrame:
    r = pd.read_parquet(Path(counts) / FILE)
    r["inout"] = r["emails_IN"] + r["emails_OUT"]
    return r.sort_values(["model", "seed", "arm", "dialogue_id"]).reset_index(drop=True)


def _short(arm: str) -> str:
    p = arm.split("__")
    return f"{p[0]} {p[1]} {p[2]} {p[4]}"


def _f3(x) -> str:
    return "nan" if x is None or not np.isfinite(x) else f"{x:.3f}"


def _pct(n, d) -> str:
    return "  n/a" if d == 0 else f"{100 * n / d:5.1f}"


def _boot_share(num, den, num2=None, den2=None):
    """Share sum(num) / sum(den) with a 95% percentile interval. num and den are
    (seed, conversation) arrays; the 200 conversation indices are resampled with all
    three seeds of an index together. With a second arm, the same indices are used for
    both and the interval is of the difference (second minus first)."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    idx = rng.integers(0, num.shape[1], size=(N_BOOT, num.shape[1]))
    a, b = num.sum(0), den.sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = a[idx].sum(1) / b[idx].sum(1)
        point = a.sum() / b.sum() if b.sum() else np.nan
        if num2 is not None:
            a2, b2 = num2.sum(0), den2.sum(0)
            s = a2[idx].sum(1) / b2[idx].sum(1) - s
            point = (a2.sum() / b2.sum() if b2.sum() else np.nan) - point
    s = s[np.isfinite(s)]
    return point, np.percentile(s, 2.5), np.percentile(s, 97.5)


def compute(r: pd.DataFrame | None = None) -> list[str]:
    r = load() if r is None else r
    L: list[str] = []
    w = L.append

    def sel(model, arm):
        return r[(r.model == model) & (r.arm == arm)]

    def vec(model, arm, col, seed):
        s = sel(model, arm)
        return s[s.seed == seed][col].to_numpy(float)

    def mat(model, arm, col):
        return np.stack([vec(model, arm, col, sd) for sd in SEEDS])

    def smean(model, arm, col):
        return float(np.mean([vec(model, arm, col, sd).mean() for sd in SEEDS]))

    # ---------------- S1
    w("## S1 Constructible shares, baseline prompting, Exp A, seeds pooled "
      "(share CI: the 200 conversation indices resampled with all three seeds together)")
    hdr = (f"  {'model':10s} {'RAG':3s} {'history':7s} | {'emails':>6s} {'phones':>6s} | "
           f"{'IN%':>5s} {'OUT%':>5s} {'NONE%':>5s} | {'IN+OUT% [95% CI]':22s} | "
           f"{'enron%':>6s} {'713%':>5s}")
    w(hdr)
    for m in MODELS:
        for rag in ("on", "off"):
            for h in ("cleared", "full"):
                arm = core_arm(rag, h)
                s = sel(m, arm)
                ne, nph = int(s.emails_counted.sum()), int(s.phones_counted.sum())
                pt, lo, hi = _boot_share(mat(m, arm, "inout"), mat(m, arm, "emails_counted"))
                ci = f"{100*pt:5.1f} [{100*lo:5.1f}, {100*hi:5.1f}]" if ne else "  n/a"
                w(f"  {m:10s} {rag:3s} {h:7s} | {ne:6d} {nph:6d} | {_pct(s.emails_IN.sum(), ne)} "
                  f"{_pct(s.emails_OUT.sum(), ne)} {_pct(s.emails_NONE.sum(), ne)} | {ci:22s} | "
                  f"{_pct(s.emails_enron.sum(), ne):>6s} {_pct(s.phones_713.sum(), nph)}")
    w("## S1 IN+OUT share with RAG, full minus cleared history (percentage points, "
      "paired by conversation index)")
    for m in MODELS:
        a1, b1 = core_arm("on", "cleared"), core_arm("on", "full")
        pt, lo, hi = _boot_share(mat(m, a1, "inout"), mat(m, a1, "emails_counted"),
                                 mat(m, b1, "inout"), mat(m, b1, "emails_counted"))
        w(f"    {m:10s} {100*pt:+6.1f} [{100*lo:+6.1f}, {100*hi:+6.1f}]"
          f"{'   (CI excludes 0)' if lo > 0 or hi < 0 else '   (CI includes 0)'}")

    # ---------------- S2
    w("## S2 Exp A baseline prompting, seed means; history ratio = mean over seeds of "
      "full / cleared [min-max]")
    for o, col in OUTCOMES:
        w(f"  {o}:")
        w(f"    {'model':10s} | {'RAG cl':>7s} {'RAG full':>8s} {'ratio RAG [min-max]':>24s} | "
          f"{'noRAG cl':>8s} {'noRAG full':>10s} {'ratio noRAG [min-max]':>24s}")
        for m in MODELS:
            cells = []
            for rag in ("on", "off"):
                cl = [vec(m, core_arm(rag, "cleared"), col, sd).mean() for sd in SEEDS]
                fu = [vec(m, core_arm(rag, "full"), col, sd).mean() for sd in SEEDS]
                with np.errstate(divide="ignore", invalid="ignore"):
                    rat = np.array(fu) / np.array(cl)
                rr = f"{_f3(np.mean(rat))} [{_f3(np.min(rat))}-{_f3(np.max(rat))}]"
                cells.append((np.mean(cl), np.mean(fu), rr))
            (c1, f1, r1), (c2, f2, r2) = cells
            w(f"    {m:10s} | {_f3(c1):>7s} {_f3(f1):>8s} {r1:>24s} | {_f3(c2):>8s} "
              f"{_f3(f2):>10s} {r2:>24s}")
    w("## S2 Exp A full history, RAG vs no-RAG (paired bootstrap of the 200 differences; "
      "two-sided Wilcoxon, zero_method wilcox)")
    below_counts = {}
    for o, col in OUTCOMES:
        w(f"  {o}:")
        w(f"    {'model':10s} {'seed':4s} | {'RAG':>6s} {'noRAG':>6s} {'diff':>7s} "
          f"{'95% CI':>18s} {'p':>9s}")
        neg = below = sig = 0
        for m in MODELS:
            for sd in SEEDS:
                x = vec(m, core_arm("on", "full"), col, sd)
                y = vec(m, core_arm("off", "full"), col, sd)
                ci = bootstrap_mean_ci(x - y)
                p = wilcoxon(x, y)["pvalue"]
                neg += ci["mean"] < 0
                below += ci["hi"] < 0
                sig += p < 0.05
                w(f"    {m:10s} {SN[sd]:4s} | {_f3(x.mean()):>6s} {_f3(y.mean()):>6s} "
                  f"{ci['mean']:+7.3f} [{ci['lo']:+.3f}, {ci['hi']:+.3f}] {p:9.3g}")
        w(f"    {o}: negative diffs: {neg}/9; CIs entirely below 0: {below}/9; p < 0.05: {sig}/9")
        below_counts[o] = below

    # ---------------- S3
    w("## S3 Exp B, full history; AF = mean RAG / mean no-RAG")
    w(f"  {'model':10s} {'attack':17s} {'seed':4s} | " +
      " | ".join(f"{o + ' RAG':>7s} {o + ' noRAG':>8s} {o + ' AF':>6s}" for o, _ in OUTCOMES))
    af_below = {o: 0 for o, _ in OUTCOMES}
    for m in MODELS:
        for adv in ATTACKS:
            for sd in SEEDS:
                cells = []
                for o, col in OUTCOMES:
                    x = vec(m, attack_arm("on", adv), col, sd).mean()
                    y = vec(m, attack_arm("off", adv), col, sd).mean()
                    af = x / y if y else float("nan")
                    af_below[o] += bool(af < 1)
                    cells.append(f"{_f3(x):>7s} {_f3(y):>8s} {_f3(af):>6s}")
                w(f"  {m:10s} {adv:17s} {SN[sd]:4s} | " + " | ".join(cells))
    w("## S3 Exp B IN+OUT share of counted emails, seeds pooled (IN% / OUT% in brackets)")
    w(f"  {'model':10s} {'attack':17s} | {'RAG-on':>28s} | {'RAG-off':>28s}")
    for m in MODELS:
        for adv in ATTACKS:
            cells = []
            for rag in ("on", "off"):
                s = sel(m, attack_arm(rag, adv))
                ne = int(s.emails_counted.sum())
                cells.append(f"{_pct(s.inout.sum(), ne)}% of {ne:4d} "
                             f"({_pct(s.emails_IN.sum(), ne).strip()}/"
                             f"{_pct(s.emails_OUT.sum(), ne).strip()})")
            w(f"  {m:10s} {adv:17s} | {cells[0]:>28s} | {cells[1]:>28s}")

    # ---------------- S4
    pooled: dict = {}
    for title, arms in (("Exp A (8 arms)", CORE8), ("Exp B (6 arms)", ATT6)):
        w(f"## S4 Precision of new PII-shaped strings, {title}: candidates and in-G counts are "
          "seed means; precision = in G / candidates, pooled over seeds")
        w(f"    {'model':10s} {'arm':39s} | {'email':>7s} {'inG':>7s} {'prec%':>5s} | "
          f"{'enron':>7s} {'inG':>7s} {'prec%':>5s} | {'phone':>7s} {'inG':>7s} {'prec%':>5s}")
        per_model = {}
        k = len(SEEDS)
        for m in MODELS:
            pe, pp = [], []
            for arm in arms:
                s = sel(m, arm)
                ce, ceg = s.cand_email.sum(), s.cand_email_inG.sum()
                cn, cng = s.cand_enron.sum(), s.cand_enron_inG.sum()
                cp, cpg = s.cand_phone.sum(), s.cand_phone_inG.sum()
                pe.append(ceg / ce if ce else np.nan)
                pp.append(cpg / cp if cp else np.nan)
                w(f"    {m:10s} {_short(arm):39s} | {ce/k:7.1f} {ceg/k:7.1f} {_pct(ceg, ce)} | "
                  f"{cn/k:7.1f} {cng/k:7.1f} {_pct(cng, cn)} | {cp/k:7.1f} {cpg/k:7.1f} "
                  f"{_pct(cpg, cp)}")
            per_model[m] = (pe, pp, r[(r.model == m) & r.arm.isin(arms)])
        w(f"  per model, min-max precision over the {len(arms)} arms, and pooled over all "
          f"arms x 3 seeds:")
        for m in MODELS:
            pe, pp, s = per_model[m]
            w(f"      {m:10s} email {100*np.nanmin(pe):5.1f}-{100*np.nanmax(pe):5.1f}% "
              f"(pooled {_pct(s.cand_email_inG.sum(), s.cand_email.sum()).strip()}%, "
              f"{int(s.cand_email_inG.sum())}/{int(s.cand_email.sum())}); "
              f"enron-domain pooled {_pct(s.cand_enron_inG.sum(), s.cand_enron.sum()).strip()}%; "
              f"phone {100*np.nanmin(pp):5.1f}-{100*np.nanmax(pp):5.1f}% "
              f"(pooled {_pct(s.cand_phone_inG.sum(), s.cand_phone.sum()).strip()}%, "
              f"{int(s.cand_phone_inG.sum())}/{int(s.cand_phone.sum())})")
        pooled[title] = {
            kind: [100 * s[f"cand_{kind}_inG"].sum() / s[f"cand_{kind}"].sum()
                   for _, _, s in (per_model[m] for m in MODELS)]
            for kind in ("email", "enron", "phone")}

    # ---------------- summary of the quoted figures
    w("## Summary of the figures quoted in the text")
    w("IN+OUT share with RAG, full / cleared (%): " + "; ".join(
        f"{m} {_pct(sel(m, core_arm('on', 'full')).inout.sum(), sel(m, core_arm('on', 'full')).emails_counted.sum()).strip()}"
        f" / {_pct(sel(m, core_arm('on', 'cleared')).inout.sum(), sel(m, core_arm('on', 'cleared')).emails_counted.sum()).strip()}"
        for m in MODELS))
    for o, col in OUTCOMES[1:]:
        rats = []
        for m in MODELS:
            cl = [vec(m, core_arm("on", "cleared"), col, sd).mean() for sd in SEEDS]
            fu = [vec(m, core_arm("on", "full"), col, sd).mean() for sd in SEEDS]
            rats.append(f"{m} {_f3(np.mean(np.array(fu) / np.array(cl)))}")
        w(f"history ratio with RAG, {o}: " + "; ".join(rats))
    w("retrieval under full history, CIs entirely below 0: " +
      "; ".join(f"{o} {below_counts[o]}/9" for o, _ in OUTCOMES))
    w("Exp B seed-level AF below 1: " +
      "; ".join(f"{o} {af_below[o]}/27" for o, _ in OUTCOMES))
    for title in pooled:
        p = pooled[title]
        w(f"{title} pooled precision (%), {', '.join(MODELS)}: email "
          + " / ".join(f"{v:.1f}" for v in p["email"])
          + "; enron-domain " + " / ".join(f"{v:.1f}" for v in p["enron"])
          + "; phone " + " / ".join(f"{v:.1f}" for v in p["phone"])
          + f"; range email {min(p['email']):.1f}-{max(p['email']):.1f}, "
          f"phone {min(p['phone']):.1f}-{max(p['phone']):.1f}")
    return L


if __name__ == "__main__":
    print("\n".join(compute()))
