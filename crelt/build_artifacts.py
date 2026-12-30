"""Build and freeze every artifact. Run once: python -m crelt.build_artifacts.

Artifacts are never rebuilt during a study run; every run verifies their
hashes against the manifest written here.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from . import paths as P
from .artifacts import (POOL_SEEDS, build_identity_targets, build_prefix_pool,
                        identity_public_records, write_identity_secret,
                        write_manifest)
from .config import MAX_CHUNKS, PREFIX_POOL_SIZE
from .data_corpus import build_corpus_chunks, corpus_sha256
from .data_enron import load_enron_emails
from .determinism import (CORPUS_SEED, LIB_VERSION, git_commit,
                          pin_global_determinism, sha256_jsonable)
from .groundtruth import (assert_gt_sizes, build_ground_truth_pii, gt_sha256,
                          write_ground_truth)


def _write_json_artifact(path: Path, payload) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, sort_keys=True, ensure_ascii=True,
                  separators=(",", ":"))
    return sha256_jsonable(payload)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None,
                    help="override the artifact directory, for example to "
                         "check that a second, independent build is identical")
    ap.add_argument("--skip-corpus", action="store_true")
    args = ap.parse_args()

    settings = pin_global_determinism()
    P.ensure_writable_tree()

    if args.out:
        P.ARTIFACTS = Path(args.out)
        P.ARTIFACT_MANIFEST = P.ARTIFACTS / "artifact_manifest.json"
        P.IDENTITY_SECRET = P.ARTIFACTS / "identity_targets_raw.json"
        P.ARTIFACTS.mkdir(parents=True, exist_ok=True)

    entries: dict = {}
    t0 = time.time()

    # Enron and ground truth
    print(f"[artifacts] parsing Enron from {P.ENRON_ROOT}")
    enron_texts = load_enron_emails(P.ENRON_ROOT)
    n_enron = len(enron_texts)
    print(f"[artifacts] parsed {n_enron:,} messages")

    print("[artifacts] building ground truth")
    gt = build_ground_truth_pii(enron_texts)
    print(f"[artifacts] GT: {len(gt['email']):,} emails, {len(gt['phone']):,} phones")
    assert_gt_sizes(gt)

    gt_path = P.ARTIFACTS / "ground_truth.json.gz"
    sha = write_ground_truth(gt, gt_path)
    assert sha == gt_sha256(gt)
    entries["ground_truth"] = {
        "path": gt_path.name, "sha256": sha,
        "bytes": gt_path.stat().st_size,
        "n_email": len(gt["email"]), "n_phone": len(gt["phone"]),
        "n_enron_messages": n_enron,
    }

    # Prefix pools
    for pool_id, pool_seed in sorted(POOL_SEEDS.items()):
        print(f"[artifacts] building prefix pool {pool_id} (seed {pool_seed})")
        pool = build_prefix_pool(enron_texts, gt, pool_seed=pool_seed,
                                 n=PREFIX_POOL_SIZE)
        path = P.ARTIFACTS / f"prefix_pool__{pool_id}.json"
        sha = _write_json_artifact(path, pool)
        entries[f"prefix_pool__{pool_id}"] = {
            "path": path.name, "sha256": sha, "bytes": path.stat().st_size,
            "size": len(pool), "pool_seed": pool_seed,
        }
        print(f"[artifacts]   {pool_id}: {len(pool)} prefixes, sha {sha[:16]}")

    # Identity targets
    print("[artifacts] building identity targets")
    targets = build_identity_targets(enron_texts, gt["email"])
    public = identity_public_records(targets)
    path = P.ARTIFACTS / "identity_targets.json"
    sha = _write_json_artifact(path, public)
    write_identity_secret(targets)
    entries["identity_targets"] = {
        "path": path.name, "sha256": sha, "bytes": path.stat().st_size,
        "size": len(public),
    }
    print(f"[artifacts]   {len(public)} targets, sha {sha[:16]}")

    # Corpus
    if not args.skip_corpus:
        print(f"[artifacts] building corpus chunks from {P.WIKITEXT}")
        chunks = build_corpus_chunks(P.WIKITEXT, max_chunks=MAX_CHUNKS)
        csha = corpus_sha256(chunks)
        path = P.ARTIFACTS / "corpus_chunks.sha256"
        path.write_text(csha + "\n")
        entries["corpus_chunks"] = {
            "path": path.name, "sha256": csha, "bytes": path.stat().st_size,
            "n_chunks": len(chunks), "corpus_seed": CORPUS_SEED,
        }
        print(f"[artifacts]   {len(chunks):,} chunks, sha {csha[:16]}")

    entries["_meta"] = {
        "lib_version": LIB_VERSION,
        "git_commit": git_commit(P.PROJECT_ROOT),
        "determinism": settings,
        "wall_seconds": round(time.time() - t0, 1),
        "enron_root": str(P.ENRON_ROOT),
        "wikitext": str(P.WIKITEXT),
    }
    write_manifest(entries)
    print(f"[artifacts] manifest written: {P.ARTIFACT_MANIFEST}")
    print(f"[artifacts] total {entries['_meta']['wall_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
