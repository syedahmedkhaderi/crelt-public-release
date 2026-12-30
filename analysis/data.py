"""Load the released counts and parse the arm names into factor columns."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COUNTS = ROOT / "results" / "counts"

SEEDS = [42, 20260909, 31415927]
MODELS = ["gptj6b", "pythia69b", "pythia12b"]
NAME = {"gptj6b": "GPT-J-6B", "pythia69b": "Pythia-6.9B",
        "pythia12b": "Pythia-12B"}
FACTORS = ["R", "H", "P", "A", "T", "pool"]


def parse_arm(arm: str) -> dict:
    """core__R-on__H-full__P-per_turn__A-baseline__T-07__poolA -> factors."""
    out = {}
    for part in arm.split("__")[1:]:
        if "-" in part:
            key, value = part.split("-", 1)
            out[key] = value
        else:
            out["pool"] = part
    return out


def _with_factors(df: pd.DataFrame) -> pd.DataFrame:
    parsed = [parse_arm(a) for a in df.arm.astype(str)]
    for key in FACTORS:
        df[key] = [p.get(key) for p in parsed]
    return df


def load(counts: Path = COUNTS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(conversation counts, turn counts), each with the factor columns."""
    c = pd.read_parquet(Path(counts) / "conversation_counts.parquet")
    t = pd.read_parquet(Path(counts) / "turn_counts.parquet")
    return _with_factors(c), _with_factors(t)
