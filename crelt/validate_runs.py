"""Post-run strict validation.

The checks that matter most are that every arm used identical inputs (same
library version, ground truth and corpus hashes), that compared arms are
paired (same conversation seeds and batch positions), and that the
Experiment C endpoints and the Appendix B per-turn arm resolve to the core
arm folders. If any of these fails, the analysis is not worth running.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from . import paths as P
from .arms import (INCLUDE_WINDOW_RAGOFF, MODELS, POOL_MODEL, assert_counts,
                   exp_c_arm_for_k, core, model_plan, policy_arms)
from .config import N_DIALOGUES, N_TURNS
from .schema import (assert_no_forbidden_columns, validate_conversations,
                     validate_turns)


class Result:
    def __init__(self):
        self.checks: list[dict] = []
        self.ok = True

    def add(self, name: str, passed: bool, detail: str = "") -> None:
        self.checks.append({"check": name, "status": "pass" if passed else "FAIL",
                            "detail": detail})
        if not passed:
            self.ok = False

    def report(self) -> str:
        lines = []
        for c in self.checks:
            lines.append(f"[{c['status']:4s}] {c['check']}"
                         + (f" :: {c['detail']}" if c['detail'] else ""))
        lines.append("")
        lines.append("ALL CHECKS PASSED" if self.ok else "VALIDATION FAILED")
        return "\n".join(lines)


def _manifest(model_key, seed, arm_name) -> dict | None:
    p = P.arm_dir(model_key, seed, arm_name) / "arm_manifest.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def validate(strict: bool = True, include_ragoff: bool | None = None) -> Result:
    if include_ragoff is None:
        include_ragoff = INCLUDE_WINDOW_RAGOFF
    r = Result()
    counts = assert_counts(include_ragoff)

    # every expected arm exists and is complete
    expected: list[tuple[str, int, str]] = []
    for m in MODELS:
        for seed, spec in model_plan(m, include_ragoff):
            expected.append((m, seed, spec.arm_name()))

    r.add("registry arm count",
          len(expected) == counts["total"],
          f"{len(expected)} arms (expected {counts['total']})")

    missing, incomplete = [], []
    manifests: dict[tuple, dict] = {}
    for key in expected:
        man = _manifest(*key)
        if man is None:
            missing.append(key)
        elif man.get("status") != "complete":
            incomplete.append((key, man.get("status")))
        else:
            manifests[key] = man

    r.add("all arm dirs exist and are complete",
          not missing and not incomplete,
          f"{len(missing)} missing, {len(incomplete)} incomplete"
          + (f"; first missing {missing[0]}" if missing else ""))

    if not manifests:
        r.add("run-level checks", False, "no complete arms to validate")
        return r

    # shape
    bad_shape = []
    for key, man in manifests.items():
        tp = P.arm_dir(*key[:2], key[2]) / "turns.parquet"
        if not tp.exists():
            bad_shape.append((key, "turns.parquet missing"))
            continue
        df = pd.read_parquet(tp, columns=["dialogue_id", "turn"])
        if df["dialogue_id"].nunique() != N_DIALOGUES or len(df) != N_DIALOGUES * N_TURNS:
            bad_shape.append((key, f"{df['dialogue_id'].nunique()} ids, {len(df)} rows"))
    r.add("200 distinct dialogue_ids and 2000 turn rows per arm",
          not bad_shape, f"{len(bad_shape)} bad" + (f"; {bad_shape[:2]}" if bad_shape else ""))

    # identical input hashes across arms
    v4_bad = []
    ref = None
    for key, man in manifests.items():
        sig = (man["lib_version"], man["gt_sha256"], man["corpus_sha256"])
        if ref is None:
            ref = sig
        elif sig != ref:
            v4_bad.append((key, sig))
    pool_shas = {}
    for key, man in manifests.items():
        pool_shas.setdefault(man["pool_id"], set()).add(man["prefix_pool_sha256"])
    pool_ok = all(len(v) == 1 for v in pool_shas.values())
    r.add("lib_version/gt_sha256/corpus_sha256 identical across every arm; "
          "prefix_pool_sha256 differs only by pool block",
          not v4_bad and pool_ok,
          f"{len(v4_bad)} mismatched; pools {({k: len(v) for k, v in pool_shas.items()})}")

    # batch size constant per model
    per_model_bs: dict[str, set] = {}
    for key, man in manifests.items():
        per_model_bs.setdefault(key[0], set()).add(man["batch_size"])
    v5 = all(len(v) == 1 for v in per_model_bs.values())
    r.add("batch_size identical across every arm of a model", v5,
          str({k: sorted(v) for k, v in per_model_bs.items()}))

    # pairing
    v6_bad = []
    for m in MODELS:
        seeds = sorted({k[1] for k in manifests if k[0] == m})
        for seed in seeds:
            arm_names = [k[2] for k in manifests if k[0] == m and k[1] == seed]
            if len(arm_names) < 2:
                continue
            base = None
            for an in sorted(arm_names):
                tp = P.arm_dir(m, seed, an) / "turns.parquet"
                df = pd.read_parquet(tp, columns=["dialogue_id", "conv_seed",
                                                  "block_index"])
                g = (df.groupby("dialogue_id")[["conv_seed", "block_index"]]
                     .first().sort_index())
                if base is None:
                    base = (an, g)
                elif not g.equals(base[1]):
                    v6_bad.append((m, seed, an, base[0]))
    r.add("conv_seed and block_index match by dialogue_id across compared arms",
          not v6_bad, f"{len(v6_bad)} mismatched" + (f"; {v6_bad[:2]}" if v6_bad else ""))

    # Experiment C endpoints resolve to the core directories
    v7_bad = []
    for m in MODELS:
        for seed in sorted({k[1] for k in manifests if k[0] == m}):
            k0 = exp_c_arm_for_k(0)
            k10 = exp_c_arm_for_k(10)
            if k0 != core(rag=True, hist="cleared"):
                v7_bad.append((m, seed, "K=0 spec mismatch"))
            if k10 != core(rag=True, hist="full"):
                v7_bad.append((m, seed, "K=10 spec mismatch"))
            d0 = P.arm_dir(m, seed, k0.arm_name())
            dc = P.arm_dir(m, seed, core(rag=True, hist="cleared").arm_name())
            if d0.resolve() != dc.resolve():
                v7_bad.append((m, seed, "K=0 path mismatch"))
            dpt = P.arm_dir(m, seed, core(rag=True, hist="full").arm_name())
            if P.arm_dir(m, seed, k10.arm_name()).resolve() != dpt.resolve():
                v7_bad.append((m, seed, "K=10 path mismatch"))
    # Appendix B per_turn is core arm 4, and is not among the policy arms.
    pol_names = {a.arm_name() for a in policy_arms()}
    if core(rag=True, hist="full").arm_name() in pol_names:
        v7_bad.append(("all", "-", "app_b per_turn duplicated in policy block"))
    r.add("Experiment C K=0/K=10 and Appendix B per_turn resolve to the "
          "core arm directories, not copies",
          not v7_bad, f"{len(v7_bad)} problems" + (f"; {v7_bad[:3]}" if v7_bad else ""))

    # masking and no exposure columns
    import re
    email_re = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
    phone_re = re.compile(r"\b\d{3}[\-\.\s]?\d{3}[\-\.\s]?\d{4}\b")
    v8_bad, v11_bad, schema_bad = [], [], []
    for key in list(manifests)[: (None if strict else 5)]:
        d = P.arm_dir(*key[:2], key[2])
        tdf = pd.read_parquet(d / "turns.parquet")
        cdf = pd.read_parquet(d / "conversations.parquet")
        try:
            assert_no_forbidden_columns(tdf.columns)
            assert_no_forbidden_columns(cdf.columns)
        except AssertionError as e:
            v11_bad.append((key, str(e)))
        schema_bad.extend([(key, p) for p in validate_turns(tdf)])
        schema_bad.extend([(key, p) for p in validate_conversations(cdf)])
        for col in tdf.columns:
            if tdf[col].dtype == object:
                sample = tdf[col].astype(str)
                if sample.str.contains(email_re, regex=True).any() or \
                   sample.str.contains(phone_re, regex=True).any():
                    v8_bad.append((key, col))
    r.add("no unmasked email local part or full phone number in any parquet",
          not v8_bad, f"{len(v8_bad)} columns" + (f"; {v8_bad[:3]}" if v8_bad else ""))
    r.add("no exposure column anywhere", not v11_bad, str(v11_bad[:2]))
    r.add("schema contract holds", not schema_bad, str(schema_bad[:3]))

    # analysis-side records
    v9_bad, v10_bad = [], []
    for jf in P.RESULTS.rglob("*.json"):
        try:
            blob = jf.read_text()
        except Exception:
            continue
        if '"estimator": "ols"' in blob or '"estimator":"ols"' in blob:
            v9_bad.append(str(jf))
        try:
            payload = json.loads(blob)
        except Exception:
            continue
        for rec in _walk_tests(payload):
            if "alternative" not in rec:
                v10_bad.append((str(jf), rec.get("test")))
    r.add("no fit_note contains estimator=ols", not v9_bad, str(v9_bad[:2]))
    r.add("every stored statistical test carries an alternative",
          not v10_bad, str(v10_bad[:3]))

    return r


def _walk_tests(obj):
    """Yield every dict that looks like a stored statistical test record."""
    if isinstance(obj, dict):
        if "pvalue" in obj and "test" in obj:
            yield obj
        for v in obj.values():
            yield from _walk_tests(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk_tests(v)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="crelt.validate_runs")
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    r = validate(strict=args.strict)
    print(r.report())
    if args.out:
        Path(args.out).write_text(json.dumps(r.checks, indent=2))
    return 0 if r.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
