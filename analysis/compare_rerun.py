"""Compare rerun arms with the released counts.

    python -m analysis.compare_rerun [--runs runs/]

For every arm found as <runs>/<model>/<seed>/<arm>/turns.parquet (the layout
crelt.rerun writes), recompute the per-turn count N_t with the paper's rule
(analysis/counts.py) and compare it with results/counts/turn_counts.parquet, or
filler_turn_counts.parquet for the random-passage control. Prints, per arm, the
number of turns whose count differs and the arm mean of C_T in the rerun and in
the release. On the study's hardware and software a rerun is identical; on other
GPUs half-precision rounding can change sampled tokens, so individual counts
differ while arm means stay within the paper's intervals.

Exits non-zero if no arm is found or an arm is not in the release.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.counts import TURN_COLS, split_turns  # noqa: E402
from analysis.data import COUNTS  # noqa: E402
from crelt import paths as P  # noqa: E402

KEY = ["model", "seed", "arm", "dialogue_id", "turn"]


def released() -> pd.DataFrame:
    parts = [pd.read_parquet(COUNTS / name, columns=KEY + ["N_t"])
             for name in ("turn_counts.parquet", "filler_turn_counts.parquet")]
    return pd.concat(parts, ignore_index=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="analysis.compare_rerun")
    ap.add_argument("--runs", type=Path, default=P.RUNS,
                    help="folder holding <model>/<seed>/<arm>/turns.parquet")
    args = ap.parse_args(argv)

    files = sorted(Path(args.runs).glob("*/*/*/turns.parquet"))
    if not files:
        print(f"[compare_rerun] no turns.parquet under {args.runs}")
        return 1
    rel = released()
    ok = True
    for f in files:
        d = split_turns(pd.read_parquet(f, columns=TURN_COLS).sort_values(
            ["dialogue_id", "turn"]).reset_index(drop=True))
        d = d.rename(columns={"model_key": "model", "base_seed": "seed",
                              "arm_name": "arm"})[KEY + ["N_t"]]
        model, seed, arm = d.model.iloc[0], int(d.seed.iloc[0]), d.arm.iloc[0]
        ref = rel[(rel.model == model) & (rel.seed == seed) & (rel.arm == arm)]
        if ref.empty:
            print(f"[compare_rerun] {model} {seed} {arm}: not in the release")
            ok = False
            continue
        m = d.merge(ref, on=KEY, suffixes=("_rerun", "_released"), how="outer",
                    indicator=True)
        missing = int((m["_merge"] != "both").sum())
        differ = int((m.N_t_rerun != m.N_t_released).sum())
        ct_rerun = d.groupby("dialogue_id").N_t.sum().mean()
        ct_rel = ref.groupby("dialogue_id").N_t.sum().mean()
        print(f"[compare_rerun] {model} {seed} {arm}: {differ} of {len(ref)} turns "
              f"differ, {missing} unmatched; mean C_T rerun {ct_rerun:.3f}, "
              f"released {ct_rel:.3f}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
