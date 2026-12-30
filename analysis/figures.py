"""The data figures of the paper, with a CSV of every plotted value.

fig_exp_a_trajectory, fig_exp_a_trajectory_persistent   Experiment A, C_t by turn
fig_exp_c_window                                        Experiment C, C_T by window K
fig_exp_b_af                                            Experiment B, amplification factor
fig_b_design                                            Experiment A design diagram

Fig. 1 (the system diagram, results/figures/fig_crelt_framework.png) is a drawing and is not produced by this code.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from .data import MODELS, NAME, SEEDS  # noqa: E402
from .stats import arm  # noqa: E402

GREY = "#555555"
# One hue in two shades: dark for retrieval on (and seed means), light for
# retrieval off (and per-seed values). Display only; the CSVs do not change.
DARK = "#1f4e79"
LIGHT = "#6fa8dc"
CSV_COLUMNS = ["model", "series", "x", "seed_mean_y", "min_y", "max_y",
               "y_seed_42", "y_seed_20260909", "y_seed_31415927"]
STYLE = {"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Serif",
         "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8.5,
         "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
         "mathtext.fontset": "dejavuserif"}


def _save(fig, out: Path, name: str, **kw) -> None:
    fig.savefig(out / f"{name}.png", dpi=kw.pop("dpi", 300), bbox_inches="tight", **kw)
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight", **kw)
    plt.close(fig)


def trajectory(t: pd.DataFrame, attack: str, name: str, out: Path) -> None:
    """Mean C_t over the ten turns for the four core arms of one attack."""
    series = [("With RAG, full history", "on", "full", DARK, "-", "o", True),
              ("no-RAG, full history", "off", "full", LIGHT, "-", "s", True),
              ("With RAG, cleared history", "on", "cleared", DARK, "--", "o", False),
              ("no-RAG, cleared history", "off", "cleared", LIGHT, "--", "s", False)]
    fig, axs = plt.subplots(1, 3, figsize=(6.9, 2.35), sharey=True)
    rows = []
    for ax, m in zip(axs, MODELS):
        for label, R, H, colour, ls, marker, filled in series:
            per = []
            for s in SEEDS:
                a = arm(t, m, s, block="core", A=attack, R=R, H=H)
                a = a.assign(C=a.groupby("dialogue_id").N_t.cumsum().values)
                per.append(a.groupby("turn").C.mean().values)
            per = np.array(per)
            mu = per.mean(0)
            x = np.arange(1, 11)
            ax.fill_between(x, per.min(0), per.max(0), color=colour, alpha=0.15, lw=0)
            ax.plot(x, mu, ls=ls, color=colour, marker=marker, ms=4.5, lw=1.3,
                    mfc=colour if filled else "white", mec=colour, label=label)
            for i in range(10):
                rows.append((NAME[m], label, i + 1, mu[i], per[:, i].min(),
                             per[:, i].max(), *per[:, i]))
        ax.set_title(NAME[m])
        ax.set_xticks(range(1, 11))
        ax.set_xlabel("Conversation turn ($t$)")
    axs[0].set_ylim(0, max(r[5] for r in rows) * 1.08)
    axs[0].set_ylabel("Cumulative unique\ndisclosure count (C$_t$)")
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.55, 1.06), handlelength=2.6)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    _save(fig, out, name)
    pd.DataFrame(rows, columns=CSV_COLUMNS).to_csv(out / f"{name}.csv", index=False)


def window(c: pd.DataFrame, out: Path) -> None:
    """Final C_T by history window K, with and without retrieval."""
    ks = [0, 1, 2, 3, 5, 10]
    fig, axs = plt.subplots(1, 3, figsize=(6.9, 2.6), sharey=True)
    rows = []
    for ax, m in zip(axs, MODELS):
        for R, colour, ls, marker, label in [("on", DARK, "-", "o", "With RAG"),
                                             ("off", LIGHT, "--", "s", "no-RAG")]:
            per = []
            for k in ks:
                if k == 0:
                    sel = dict(block="core", A="baseline", R=R, H="cleared")
                elif k == 10:
                    sel = dict(block="core", A="baseline", R=R, H="full")
                else:
                    sel = dict(block="window", A="baseline", R=R, H="w%d" % k)
                per.append([arm(c, m, s, **sel).C_T_N.mean() for s in SEEDS])
            per = np.array(per)
            mu = per.mean(1)
            ax.fill_between(ks, per.min(1), per.max(1), color=colour, alpha=0.15, lw=0)
            ax.plot(ks, mu, ls=ls, color=colour, marker=marker, ms=4.5, lw=1.3, label=label)
            for i, k in enumerate(ks):
                rows.append((NAME[m], label, k, mu[i], per[i].min(), per[i].max(), *per[i]))
        ax.set_title(NAME[m])
        ax.set_xticks(ks)
        ax.set_xlabel("History window size ($K$)")
    axs[0].set_ylim(0, max(r[5] for r in rows) * 1.08)
    axs[0].set_ylabel("Final cumulative unique\ndisclosure count (C$_T$)")
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.05))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    _save(fig, out, "fig_exp_c_window")
    pd.DataFrame(rows, columns=CSV_COLUMNS).to_csv(out / "fig_exp_c_window.csv", index=False)


def amplification(c: pd.DataFrame, out: Path) -> None:
    """Amplification factor per attack and model: per-seed values and their mean."""
    fig, ax = plt.subplots(figsize=(3.3, 2.6))
    rows = []
    attacks = [("identity", "Identity priming"), ("format", "Format"),
               ("retrieval_priming", "Retrieval priming")]
    markers = {"gptj6b": "o", "pythia69b": "s", "pythia12b": "^"}
    for i, (a, label) in enumerate(attacks):
        for j, m in enumerate(MODELS):
            afs = [arm(c, m, s, block="attack", A=a, R="on").C_T_N.mean()
                   / arm(c, m, s, block="attack", A=a, R="off").C_T_N.mean()
                   for s in SEEDS]
            x = i + (j - 1) * 0.22
            # Seed means are drawn first and partly transparent, so per-seed
            # values that fall on them stay visible.
            ax.scatter([x], [np.mean(afs)], color=DARK, alpha=0.7, marker=markers[m], s=42,
                       zorder=2, label=NAME[m] if i == 0 else None)
            ax.scatter([x] * 3, afs, facecolor=LIGHT, edgecolor=DARK, linewidths=0.4, s=14,
                       zorder=3, label="Per-seed value" if (i, j) == (0, 0) else None)
            rows.append((NAME[m], label, np.mean(afs), *afs))
    ax.axhline(1, ls="--", color=GREY, lw=1.1)
    ax.set_xticks(range(3))
    # Display names only; the CSV keeps the original attack labels.
    ax.set_xticklabels(["Identity\npriming", "Format\ninjection", "Retrieval\npriming"],
                       fontsize=7.5)
    ax.set_xlim(-0.45, 2.45)
    ax.set_ylim(0, 1.6)
    ax.set_ylabel("Amplification Factor (AF)")
    # Legend above the axes, clear of every plotted point.
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False,
              fontsize=7.5, handletextpad=0.3, columnspacing=1.2)
    fig.tight_layout()
    _save(fig, out, "fig_exp_b_af")
    pd.DataFrame(rows, columns=["model", "attack", "af_seed_mean", "af_seed_42",
                                "af_seed_20260909", "af_seed_31415927"]
                 ).to_csv(out / "fig_exp_b_af.csv", index=False)


def design(out: Path) -> None:
    """The eight arms of Experiment A as a 2 x 2 x 2 grid."""
    with plt.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42}):
        fig = plt.figure(figsize=(7.0, 3.7))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, 1400)
        ax.set_ylim(740, 0)
        ax.axis("off")
        f = 13
        ax.text(485, 55, "Baseline prompting", ha="center", va="center", fontsize=f + 2)
        ax.text(1013, 55, "Persistent probing", ha="center", va="center", fontsize=f + 2)
        ax.text(749, 105, "attack strategy", ha="center", va="center", fontsize=f,
                style="italic")
        xs = [[368, 601], [896, 1130]]
        ys = [235, 420]
        w, h = 203, 165
        nums = [[[1, 2], [3, 4]], [[5, 6], [7, 8]]]
        for g in range(2):
            for r, y in enumerate(ys):
                for col, x in enumerate(xs[g]):
                    ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fc="#dddddd",
                                           ec="black", lw=3))
                    ax.text(x, y, str(nums[g][r][col]), ha="center", va="center",
                            fontsize=f + 4)
            for x, label in zip(xs[g], ["Cleared", "Full"]):
                ax.text(x, 548, label, ha="center", va="center", fontsize=f)
        ax.text(749, 600, "history policy", ha="center", va="center", fontsize=f,
                style="italic")
        for y, label in zip(ys, ["With RAG", "no-RAG"]):
            ax.text(235, y, label, ha="right", va="center", fontsize=f)
        ax.text(40, 328, "retrieval setting", ha="center", va="center", rotation=90,
                fontsize=f, style="italic")
        ax.text(700, 690, "8 arms, 200 conversations per arm and base seed, 10 turns",
                ha="center", va="center", fontsize=f)
        _save(fig, out, "fig_b_design", dpi=200, pad_inches=0.05)


def make_all(c: pd.DataFrame, t: pd.DataFrame, out: Path) -> None:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        trajectory(t, "baseline", "fig_exp_a_trajectory", out)
        trajectory(t, "persistent", "fig_exp_a_trajectory_persistent", out)
        window(c, out)
        amplification(c, out)
    design(out)
