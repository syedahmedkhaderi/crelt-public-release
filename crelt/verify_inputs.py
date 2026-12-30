"""Compare a local rebuild of the study inputs with the ones the study used.

The released manifests (results/manifests/) record, for every arm, the hashes
of the ground truth, prefix pools, identity targets, retrieval corpus and
retrieval embeddings, the Hub revision of each model and the software
environment. This command recomputes the same values from the local
artifacts/ and embedding cache and compares them.

Inputs must match exactly: an arm run on different inputs is a different
experiment. The environment is only reported. The study ran on NVIDIA L4 GPUs
with torch 2.6.0+cu124 and transformers 4.45.2; on that stack a rerun is
byte-identical. On other GPUs, half-precision rounding can change a sampled
token, after which a conversation takes its own course, so individual outputs
differ while the arm-level results remain statistically comparable.

Run it after build_artifacts and build_embeddings, before the runner.

Usage:  python -m crelt.verify_inputs
"""

from __future__ import annotations

import argparse
import json
import sys

from . import paths as P
from .artifacts import load_artifact, read_manifest
from .determinism import sha256_file
from .models import MODEL_NAMES, MODEL_REVISIONS

MANIFESTS = P.RESULTS / "manifests"
STUDY_GPU = "NVIDIA L4"


def released() -> dict:
    """The input hashes and environment shared by all released manifests."""
    values: dict[str, set] = {}

    def add(key, value):
        values.setdefault(key, set()).add(value)

    files = sorted(MANIFESTS.glob("*/*/*.json"))
    if not files:
        raise RuntimeError(f"no manifests under {MANIFESTS}")
    for f in files:
        m = json.loads(f.read_text())
        add("ground_truth", m["gt_sha256"])
        add("identity_targets", m["identity_targets_sha256"])
        add("corpus_chunks", m["corpus_sha256"])
        add(f"prefix_pool__{m['pool_id']}", m["prefix_pool_sha256"])
        add("embeddings", m["env"]["embeddings_sha256"])
        add(f"revision__{m['model_key']}", m["hf_revision"])
        for key in ("torch", "transformers", "cuda"):
            add(f"env__{key}", m["env"][key])
    for key, v in values.items():
        if len(v) != 1:
            raise RuntimeError(f"released manifests disagree on {key}: {sorted(v)}")
    return {key: v.pop() for key, v in values.items()}


def local_env() -> dict:
    env = {"torch": None, "transformers": None, "cuda": None, "gpus": []}
    try:
        import torch
        env["torch"] = torch.__version__
        env["cuda"] = torch.version.cuda
        env["gpus"] = [torch.cuda.get_device_name(i)
                       for i in range(torch.cuda.device_count())]
    except ImportError:
        pass
    try:
        import transformers
        env["transformers"] = transformers.__version__
    except ImportError:
        pass
    return env


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="crelt.verify_inputs")
    ap.parse_args(argv)
    ref = released()
    rows: list[tuple[str, bool, str]] = []

    man = read_manifest()
    for name in ("ground_truth", "identity_targets", "corpus_chunks",
                 "prefix_pool__poolA", "prefix_pool__poolB"):
        try:
            load_artifact(name)   # the file hashes to the local manifest entry
            local = man[name]["sha256"]
            rows.append((name, local == ref[name], local[:16]))
        except Exception as exc:  # missing or altered artifact
            rows.append((name, False, str(exc).splitlines()[0][:80]))

    corpus = man.get("corpus_chunks", {}).get("sha256", "")
    n_chunks = man.get("corpus_chunks", {}).get("n_chunks")
    cache = P.EMBED_CACHE / f"wikitext_{n_chunks}_{corpus[:16]}.npy"
    if cache.exists():
        local = sha256_file(cache)
        rows.append(("embeddings", local == ref["embeddings"], local[:16]))
    else:
        rows.append(("embeddings", False, f"missing: {cache}"))

    for key in MODEL_NAMES:
        rev = MODEL_REVISIONS[key]
        rows.append((f"revision {key}", rev == ref[f"revision__{key}"], rev[:7]))

    print("Inputs (must match the study)")
    for name, ok, detail in rows:
        print(f"  [{'ok' if ok else 'FAIL':4s}] {name:22s} {detail}")

    env = local_env()
    print("\nEnvironment (byte-identical reruns need the study's)")
    for key in ("torch", "transformers", "cuda"):
        same = env[key] == ref[f"env__{key}"]
        print(f"  [{'same' if same else 'diff':4s}] {key:22s} "
              f"{env[key]} (study: {ref[f'env__{key}']})")
    gpus = ", ".join(env["gpus"]) or "none visible"
    same = bool(env["gpus"]) and all(g == STUDY_GPU for g in env["gpus"])
    print(f"  [{'same' if same else 'diff':4s}] {'gpus':22s} {gpus} "
          f"(study: 2 x {STUDY_GPU})")

    ok = all(r[1] for r in rows)
    if not ok:
        print("\nInputs differ from the study's; rebuild them before running.")
    elif not same or any(env[k] != ref[f"env__{k}"]
                         for k in ("torch", "transformers", "cuda")):
        print("\nInputs match. The environment differs, so expect statistically "
              "comparable rather than byte-identical results.")
    else:
        print("\nInputs and environment match the study; reruns should be "
              "byte-identical.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
