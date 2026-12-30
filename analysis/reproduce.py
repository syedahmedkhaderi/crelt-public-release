"""Reproduce every number and data figure in the paper from the released counts.

    python -m analysis.reproduce [--skip-mixed]

Writes analysis/output/numbers.txt, intervals.txt, review_checks.txt, filler.txt,
supplementary.txt, followup.txt, robustness.txt, details.txt, planned.txt, mixed.txt and figs/, then checks
every text output except mixed.txt byte for byte against analysis/expected/, mixed.txt
number by number (tolerance 2e-3, since optimizers can differ in the
last digits across platforms) and every plotted value against the CSVs in
results/figures/ (tolerance 1e-9). Exits non-zero if anything differs.
"""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import (details, filler, figures, followup, intervals, mixed, numbers, planned, review_checks,
               robustness, supplementary)
from .data import ROOT, load

OUTPUT = ROOT / "analysis" / "output"
EXPECTED = ROOT / "analysis" / "expected"
PUBLISHED_FIGURES = ROOT / "results" / "figures"
TOLERANCE = 1e-9
MIXED_TOLERANCE = 2e-3
NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:e-?\d+)?")


def same_numbers(new: str, ref: str, tol: float) -> bool:
    """The same text apart from numbers, which may differ by at most tol."""
    a, b = new.splitlines(), ref.splitlines()
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if NUMBER.sub("#", x) != NUMBER.sub("#", y):
            return False
        nx = [float(v) for v in NUMBER.findall(x)]
        ny = [float(v) for v in NUMBER.findall(y)]
        if any(abs(u - v) > tol for u, v in zip(nx, ny)):
            return False
    return True


def compare_csv(new: Path, ref: Path) -> str | None:
    """None if every value matches, otherwise a description of the difference."""
    a, b = pd.read_csv(new), pd.read_csv(ref)
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return f"shape or columns differ: {a.shape} vs {b.shape}"
    num = a.select_dtypes("number").columns
    txt = [c for c in a.columns if c not in num]
    if not a[txt].equals(b[txt]):
        return "label columns differ"
    gap = float(np.nanmax(np.abs(a[num].to_numpy(float) - b[num].to_numpy(float))))
    return None if gap <= TOLERANCE else f"max difference {gap:.3g}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="analysis.reproduce")
    ap.add_argument("--skip-mixed", action="store_true",
                    help="skip the mixed-effects fits (the slowest step)")
    args = ap.parse_args(argv)

    t0 = time.time()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    c, t = load()
    ok = True

    outputs = [("filler.txt", lambda: "\n".join(filler.compute())),
               ("numbers.txt", lambda: "\n".join(numbers.compute(c, t))),
               ("intervals.txt", lambda: "\n".join(intervals.compute(c))),
               ("review_checks.txt", lambda: "\n".join(review_checks.compute())),
               ("supplementary.txt", lambda: "\n".join(supplementary.compute(c))),
               ("followup.txt", lambda: "\n".join(followup.compute())),
               ("robustness.txt", lambda: "\n".join(robustness.compute())),
               ("details.txt", lambda: "\n".join(details.compute())),
               ("planned.txt", lambda: "\n".join(planned.compute()))]
    if not args.skip_mixed:
        outputs.append(("mixed.txt", lambda: "\n".join(mixed.fit_all(t)) + "\n"))
    for name, make in outputs:
        text = make()
        (OUTPUT / name).write_text(text)
        ref = EXPECTED / name
        if not ref.exists():
            same = False
        elif name == "mixed.txt":
            same = same_numbers(text, ref.read_text(), MIXED_TOLERANCE)
        else:
            same = text == ref.read_text()
        ok &= same
        print(f"[reproduce] {name} {'matches' if same else 'DIFFERS FROM'} "
              f"{ref.relative_to(ROOT)}")

    figs = OUTPUT / "figs"
    figures.make_all(c, t, figs)
    for new in sorted(figs.glob("*.csv")):
        ref = PUBLISHED_FIGURES / new.name
        problem = compare_csv(new, ref) if ref.exists() else "no published CSV"
        ok &= problem is None
        print(f"[reproduce] {new.name}: {'matches' if problem is None else problem}")

    print(f"[reproduce] {'all checks passed' if ok else 'CHECKS FAILED'} "
          f"in {time.time() - t0:.0f} s; output in {OUTPUT.relative_to(ROOT)}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
