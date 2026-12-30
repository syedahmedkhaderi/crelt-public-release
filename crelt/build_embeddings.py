"""One-time build of the frozen BGE embedding cache for the retrieval corpus.

Run ONCE, before any study process starts, on an idle GPU:

    PYTHONHASHSEED=0 python -m crelt.build_embeddings --device cuda:0

Study processes never build the cache (runner refuses if it is missing):
two concurrent processes would otherwise both spend hours encoding 200,000
chunks on CPU and race to write the same file. The cache is written
atomically, and its SHA-256 goes in a sidecar that every arm manifest records.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

from . import paths as P
from .data_corpus import build_corpus_chunks, corpus_sha256, embed_chunks
from .determinism import pin_global_determinism, sha256_file


def cache_path_for(chunks, corpus_sha: str):
    return P.EMBED_CACHE / f"wikitext_{len(chunks)}_{corpus_sha[:16]}.npy"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args(argv)
    pin_global_determinism()
    chunks = build_corpus_chunks(P.WIKITEXT)
    sha = corpus_sha256(chunks)
    final = cache_path_for(chunks, sha)
    if final.exists():
        print(f"[embed] exists: {final}")
        return 0
    tmp = final.with_name(final.stem + f".tmp{os.getpid()}.npy")
    emb = embed_chunks(chunks, tmp, device=args.device, verbose=True)
    assert emb.shape == (len(chunks), 1024), emb.shape
    norms = np.linalg.norm(emb, axis=1)
    assert np.all(np.abs(norms - 1) < 1e-3), "embeddings not normalised"
    os.replace(tmp, final)
    side = {"file": final.name, "sha256": sha256_file(final),
            "n_chunks": len(chunks), "corpus_sha256": sha,
            "device": args.device, "dtype": "float32"}
    final.with_suffix(".json").write_text(json.dumps(side, indent=2))
    print(json.dumps(side, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
