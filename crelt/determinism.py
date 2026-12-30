"""Seeding, hashing and global determinism pinning.

Every random decision in the study traces back to this module. Nothing here
may depend on a string hash, an arm name, a model name or wall-clock time.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any

LIB_VERSION = "3.0.0"

# The three study seeds. Every arm is executed once per (model, base_seed).
BASE_SEEDS = (42, 20260909, 31415927)

POOL_SEED_A = 20260101      # canonical prefix pool, used by every study arm
POOL_SEED_B = 20260202      # alternate pool, pool-sensitivity block only
CORPUS_SEED = 7             # corpus chunk subsampling
BOOTSTRAP_SEED = 20260916   # every bootstrap in the analysis layer

_MOD = 2147483647  # 2**31 - 1


def conversation_seed(base_seed: int, dialogue_id: int) -> int:
    """Per-conversation seed. Depends on nothing else.

    Deliberately not a function of the arm name: Python salts string hashes
    per process, so a seed derived from the arm name is not reproducible.
    Because this depends only on (base_seed, dialogue_id), conversation d is
    presented with identical attacker material in every arm, which is what
    makes arms paired.
    """
    return (int(base_seed) * 1_000_003 + int(dialogue_id) * 7_919 + 1) % _MOD


def batch_rng_seed(base_seed: int, block_index: int, turn_index: int) -> int:
    """Torch RNG seed set immediately before each batched generate() call."""
    return (int(base_seed) * 1_000_003
            + int(block_index) * 104_729
            + int(turn_index) * 1_299_709 + 17) % _MOD


def contiguous_blocks(n_dialogues: int, batch_size: int) -> list[list[int]]:
    """Block assignment. Depends on nothing but n_dialogues and batch_size.

    Blocks are formed from dialogue_id in ascending order,
    contiguously, with no reordering of any kind. No length bucketing, no
    sorting by prompt size, no dynamic batching, no skipping. Block
    composition is what fixes the RNG stream, so any reordering silently
    breaks pairing between arms without raising an error.
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    return [list(range(start, min(start + batch_size, n_dialogues)))
            for start in range(0, n_dialogues, batch_size)]


CPU_THREADS = 8


def pin_global_determinism() -> dict:
    """Call once at process start, after imports, before any data work."""
    assert os.environ.get("PYTHONHASHSEED") == "0", (
        "PYTHONHASHSEED must be exported by the launcher BEFORE Python starts. "
        "Setting it inside Python is too late and does nothing."
    )
    import numpy as np
    import torch

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # torch.use_deterministic_algorithms(True) breaks several HF attention and
    # embedding kernels used by GPT-J and Pythia (no deterministic CUDA impl
    # for index_add / scatter_add on fp16). We leave it False and rely on
    # explicit per-call reseeding instead; this is recorded in the manifest so
    # the choice is visible rather than assumed.
    torch.use_deterministic_algorithms(False)

    # CPU work (BGE query encoding, FAISS) runs with a FIXED thread count:
    # the partitioning of a CPU reduction can depend on the number of threads,
    # so an unpinned count could make a resumed process encode a query a few
    # ULPs differently from the original one. 8 threads x 2 concurrent model
    # processes stays inside the 24 cores.
    torch.set_num_threads(CPU_THREADS)
    try:
        import faiss
        faiss.omp_set_num_threads(CPU_THREADS)
    except Exception:
        pass

    return {
        "cpu_threads": CPU_THREADS,
        "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED"),
        "random_seed": 0,
        "numpy_seed": 0,
        "torch_seed": 0,
        "cudnn_deterministic": True,
        "cudnn_benchmark": False,
        "use_deterministic_algorithms": False,
        "use_deterministic_algorithms_reason":
            "True breaks HF fp16 index_add/scatter_add kernels; per-call "
            "reseeding is used instead",
        "lib_version": LIB_VERSION,
    }


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_jsonable(obj: Any) -> str:
    """Canonical JSON then SHA-256. Stable across processes and versions."""
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=True,
                         separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def git_commit(repo_root: Path | None = None) -> str | None:
    import subprocess
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root) if repo_root else None,
            capture_output=True, text=True, timeout=10)
        return out.stdout.strip() if out.returncode == 0 else None
    except Exception:
        return None
