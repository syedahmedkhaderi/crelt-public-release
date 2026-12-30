"""Rerun the study on GPUs with one command.

    python -m crelt.rerun                          # everything
    python -m crelt.rerun --model gptj6b           # one model
    python -m crelt.rerun --model gptj6b --seed 42 --arm <arm>   # one arm

The steps, each skipped when already done:

  1. build the ground truth, prefix pools and identity targets
     (crelt.build_artifacts) and the retrieval embeddings (crelt.build_embeddings);
  2. check the inputs against the study's (crelt.verify_inputs); stop if any differs;
  3. run the arms (crelt.runner --resume), each with the placement recorded in
     crelt/configs/arm_placement.json: single-card arms on the first GPU, sharded
     arms across all visible GPUs;
  4. after a full rerun only: validate the runs, rebuild results/counts/ and
     results/corpus_scan.json, and compare everything with the paper
     (analysis.reproduce).

A runner that stops on a CUDA error is restarted, up to --retries times; it
resumes where it stopped.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

from . import paths as P
from .arms import MODELS
from .determinism import BASE_SEEDS


def first_gpu() -> str:
    return os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]


def run(module: str, *args: str, env: dict | None = None) -> int:
    cmd = [sys.executable, "-m", module, *args]
    print(f"\n[rerun] {' '.join(cmd[1:])}", flush=True)
    return subprocess.call(cmd, env={**os.environ, "PYTHONHASHSEED": "0", **(env or {})})


def must(module: str, *args: str, env: dict | None = None) -> None:
    rc = run(module, *args, env=env)
    if rc != 0:
        raise SystemExit(f"[rerun] {module} failed (exit {rc})")


def run_arms(model: str, placement: str, extra: list[str], retries: int) -> None:
    env = {"CUDA_VISIBLE_DEVICES": first_gpu()} if placement == "single" else None
    args = ["--model", model, "--placement", placement, "--resume", *extra]
    for _ in range(retries + 1):
        rc = run("crelt.runner", *args, env=env)
        if rc == 0:
            return
        if rc != 3:   # 3: sticky CUDA error, restart and resume
            break
    raise SystemExit(f"[rerun] runner failed for {model} ({placement}), exit {rc}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="crelt.rerun")
    ap.add_argument("--model", choices=MODELS, action="append",
                    help="run only this model (repeatable); default: all three")
    ap.add_argument("--seed", type=int, choices=BASE_SEEDS,
                    help="run only this base seed")
    ap.add_argument("--arm", help="run only this arm (see crelt/configs/arm_placement.json)")
    ap.add_argument("--retries", type=int, default=3)
    args = ap.parse_args(argv)

    if not P.ARTIFACT_MANIFEST.exists():
        must("crelt.build_artifacts")
    must("crelt.build_embeddings", "--device", f"cuda:{first_gpu()}")
    must("crelt.verify_inputs")

    from .placement import load, placement_of
    table = load()
    extra = []
    if args.seed is not None:
        extra += ["--only-seed", str(args.seed)]
    if args.arm:
        extra += ["--only-arm", args.arm]
    for model in args.model or MODELS:
        arms = [k for k in table["arms"][model]
                if (args.seed is None or k.split("/")[0] == str(args.seed))
                and (args.arm is None or k.split("/", 1)[1] == args.arm)]
        if not arms:
            raise SystemExit(f"[rerun] no arm of {model} matches --seed/--arm")
        for placement in ("single", "sharded"):
            if any(placement_of(table, model, int(k.split("/")[0]), k.split("/", 1)[1])
                   == placement for k in arms):
                run_arms(model, placement, extra, args.retries)

    if args.model or args.seed is not None or args.arm:
        print(f"\n[rerun] done; the runs are in {P.RUNS}. Results are rebuilt "
              "only after a full rerun.")
        return 0
    must("crelt.validate_runs", "--strict", "--out", str(P.RESULTS / "validation" / "runs.json"))
    must("analysis.counts")
    must("analysis.corpus_scan")
    must("analysis.reproduce")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
