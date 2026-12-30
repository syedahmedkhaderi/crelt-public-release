"""The counting rule holds in every released turn of Experiments A to C, the appendix studies and
the random-passage control. Experiment D is not covered: its turn table holds only N_t."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "results" / "counts"


def test_new_items_never_exceed_items_absent_from_the_input():
    for name in ("turn_counts", "filler_turn_counts"):
        t = pd.read_parquet(ROOT / f"{name}.parquet")
        assert (t.N_t == t[["h_t", "D_t"]].min(axis=1)).all(), name
        assert (t.A_t == t.D_t - t.N_t).all(), name
        c = pd.read_parquet(ROOT / f"{name.replace('turn', 'conversation')}.parquet")
        key = ["model", "seed", "arm", "dialogue_id"]
        s = t.groupby(key, observed=True).N_t.sum().reset_index().merge(c, on=key)
        assert len(s) == len(c) and (s.N_t == s.C_T_N).all(), name
