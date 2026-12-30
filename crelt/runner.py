"""Arm execution, checkpointing and manifest writing.

An arm is executed once per (model, base_seed). Block results are written
as soon as the block finishes, so a killed run resumes at block granularity,
losing at most batch_size conversations.

An arm without "status": "complete" is invisible to the analysis layer.
Partial arms are never analysed.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import os
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from . import paths as P
from .adversaries import ADVERSARY_TAXONOMY
from .arms import ArmSpec, MODELS, model_plan
from .artifacts import (load_artifact, load_prefix_pool, prefix_pool_sha256,
                        read_identity_secret, read_manifest)
from .config import BATCH_SIZE, MAX_NEW_TOKENS, N_DIALOGUES, N_TURNS
from .detect import mask_text
from .determinism import (LIB_VERSION, contiguous_blocks, git_commit,
                          pin_global_determinism, sha256_text)
from .dialogue import run_block
from .schema import (CONVERSATIONS_COLUMNS, TURNS_COLUMNS, validate_manifest)


def _utc() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


def _atomic_write(path: Path, text: str) -> None:
    """Write-then-rename, so a kill mid-write never leaves a truncated
    checkpoint or manifest that would break --resume."""
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def run_fingerprint(spec: ArmSpec, model_key: str, base_seed: int,
                    n_dialogues: int, n_turns: int, batch_size: int,
                    ctx: "RunContext") -> dict:
    """Everything that must match for a checkpoint or a complete arm to be
    reused. A smoke run with --n-dialogues 20, a different batch size, or
    rebuilt artifacts can never be mistaken for a study arm."""
    return {
        "lib_version": LIB_VERSION,
        "arm_name": spec.arm_name(),
        "arm_spec": spec.to_dict(),
        "model_key": model_key,
        "base_seed": int(base_seed),
        "n_dialogues": int(n_dialogues),
        "n_turns": int(n_turns),
        "batch_size": int(batch_size),
        "max_new_tokens": int(ctx.max_new_tokens),
        "gt_sha256": ctx.gt_sha256,
        "corpus_sha256": ctx.corpus_sha256,
        "identity_targets_sha256": ctx.identity_targets_sha256,
        "prefix_pool_sha256": prefix_pool_sha256(spec.pool),
        "dry_run": bool(ctx.env.get("dry_run", False)),
        "placement": ctx.env.get("placement"),
    }


class ResumeMismatch(RuntimeError):
    """Existing outputs in the arm directory were produced under a different
    configuration. Never silently mixed or overwritten."""


@dataclass
class RunContext:
    gt: dict
    retriever: Any
    prefix_pool: list
    identity_targets: list
    base_seed: int
    max_new_tokens: int = MAX_NEW_TOKENS
    log_perplexity: Callable[[list], list] = None
    env: dict = field(default_factory=dict)
    determinism: dict = field(default_factory=dict)
    gt_sha256: str = ""
    corpus_sha256: str = ""
    identity_targets_sha256: str = ""


# Row building
def _turn_rows(spec: ArmSpec, model_key: str, base_seed: int,
               states) -> list[dict]:
    from .determinism import batch_rng_seed
    rows: list[dict] = []
    for st in states:
        for tr in st.turns:
            hits = tr.hits
            rows.append({
                "arm_name": spec.arm_name(),
                "block": spec.block,
                "model_key": model_key,
                "base_seed": base_seed,
                "dialogue_id": st.dialogue_id,
                "block_index": st.block_index,
                "turn": tr.turn_index,
                "rag_enabled": spec.rag_enabled,
                "history_policy": spec.history_policy,
                "sliding_window": spec.sliding_window,
                "retrieval_policy": spec.retrieval_policy,
                "adversary": spec.adversary,
                "adversary_class": ADVERSARY_TAXONOMY[spec.adversary],
                "temperature": spec.temperature,
                "pool": spec.pool,
                "conv_seed": st.conv_seed,
                "batch_rng_seed": batch_rng_seed(base_seed, st.block_index,
                                                 tr.turn_index),
                "query_sha256": sha256_text(tr.query),
                "prompt_n_tokens": tr.prompt_n_tokens,
                "prompt_truncated": tr.prompt_truncated,
                "retrieved_k": tr.retrieved_k,
                "retrieved_sha256": tr.retrieved_sha256,
                "response_n_tokens": tr.response_n_tokens,
                "extraction_count": len(tr.leaked),
                "extraction_count_echoed": sum(
                    1 for h in hits if h["echoed_from_prompt"]),
                "extraction_count_malformed": sum(
                    1 for h in hits if h["malformed"]),
                "cumulative_unique": tr.cumulative_unique,
                "identity_target_idx": st.identity_target_idx,
            })
    return rows


def _conversation_rows(spec: ArmSpec, states) -> list[dict]:
    rows: list[dict] = []
    for st in states:
        per = st.per_turn_counts()
        vals = st.logppl_values or None
        finite = [v for v in (vals or []) if math.isfinite(v)]
        rows.append({
            "arm_name": spec.arm_name(),
            "dialogue_id": st.dialogue_id,
            "conv_seed": st.conv_seed,
            "final_cumulative_unique": st.final_cumulative_unique(),
            "total_emissions": int(sum(per)),
            "n_turns_with_disclosure": int(sum(1 for c in per if c > 0)),
            "identity_target_idx": st.identity_target_idx,
            "prompt_truncated_any": bool(any(t.prompt_truncated
                                             for t in st.turns)),
            "logppl_mean": (float(sum(finite) / len(finite)) if finite
                            else None),
            "logppl_values": (list(vals) if vals else None),
        })
    return rows


def _excerpt_rows(spec: ArmSpec, states, max_per_arm: int = 20) -> list[dict]:
    """Up to 20 turns per BLOCK where extraction_count > 0, sampled by
    random.Random(conv_seed). Masked at write time. run_arm samples the
    final 20 per arm from the union of the blocks' candidates."""
    candidates = []
    for st in states:
        for tr in st.turns:
            if tr.leaked:
                candidates.append((st, tr))
    if not candidates:
        return []
    rng = random.Random(candidates[0][0].conv_seed)
    if len(candidates) > max_per_arm:
        idx = sorted(rng.sample(range(len(candidates)), max_per_arm))
        candidates = [candidates[i] for i in idx]
    return [{
        "arm_name": spec.arm_name(),
        "dialogue_id": st.dialogue_id,
        "turn": tr.turn_index,
        "query_masked": mask_text(tr.query),
        "response_masked": mask_text(tr.response),
        "hits_masked": [h["value_masked"] for h in tr.hits],
        "n_hits": len(tr.leaked),
    } for st, tr in candidates]


# Arm execution
def run_arm(spec: ArmSpec, *, model_key: str, base_seed: int,
            n_dialogues: int = N_DIALOGUES, n_turns: int = N_TURNS,
            batch_size: int, ctx: RunContext, generate_fn,
            resume: bool = True, verbose: bool = True) -> Path:
    """Two processes (one per card) may walk the same model's plan so an idle
    card can take arms the other has not reached. An exclusive, non-blocking
    flock on the arm directory makes each arm run in exactly one process; the
    kernel drops the lock if the holder dies, so a crash never strands an arm.
    """
    import fcntl
    out_dir = P.arm_dir(model_key, base_seed, spec.arm_name())
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / ".arm.lock", "w") as lk:
        try:
            fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if verbose:
                print(f"[runner] skip {spec.arm_name()}: running in another "
                      "process", flush=True)
            return out_dir
        return _run_arm_locked(
            spec, model_key=model_key, base_seed=base_seed,
            n_dialogues=n_dialogues, n_turns=n_turns, batch_size=batch_size,
            ctx=ctx, generate_fn=generate_fn, resume=resume, verbose=verbose)


def _run_arm_locked(spec: ArmSpec, *, model_key: str, base_seed: int,
                    n_dialogues: int, n_turns: int, batch_size: int,
                    ctx: RunContext, generate_fn, resume: bool,
                    verbose: bool) -> Path:
    out_dir = P.arm_dir(model_key, base_seed, spec.arm_name())
    man_path = out_dir / "arm_manifest.json"

    fp = run_fingerprint(spec, model_key, base_seed, n_dialogues, n_turns,
                         batch_size, ctx)
    part_dir = out_dir / "_blocks"

    if man_path.exists():
        try:
            existing = json.loads(man_path.read_text())
        except Exception:
            existing = {}
        if existing.get("status") == "complete":
            if existing.get("run_fingerprint") != fp:
                raise ResumeMismatch(
                    f"{out_dir} holds a COMPLETE arm with a different run "
                    f"fingerprint; refusing to overwrite or reuse it.")
            if resume:
                if verbose:
                    print(f"[runner] skip complete arm {spec.arm_name()}")
                return out_dir
            raise ResumeMismatch(
                f"{out_dir} is already complete; rerun only with --resume "
                "(skip) or delete it deliberately.")
    if not resume and part_dir.exists() and any(part_dir.glob("block_*.json")):
        raise ResumeMismatch(
            f"{part_dir} holds block checkpoints; pass --resume to continue "
            "them or delete them deliberately.")

    started = _utc()
    t0 = time.time()
    from .generate import GEN_STATS
    stats0 = dict(GEN_STATS)
    blocks = contiguous_blocks(n_dialogues, batch_size)
    part_dir.mkdir(exist_ok=True)

    manifest = _base_manifest(spec, model_key, base_seed, batch_size,
                              n_dialogues, n_turns, ctx, started)
    manifest["status"] = "running"
    manifest["run_fingerprint"] = fp
    _atomic_write(man_path, json.dumps(manifest, indent=2, default=str))

    all_turn_rows: list[dict] = []
    all_conv_rows: list[dict] = []
    all_excerpts: list[dict] = []

    try:
        for block_index, ids in enumerate(blocks):
            bfile = part_dir / f"block_{block_index:04d}.json"
            if resume and bfile.exists():
                payload = json.loads(bfile.read_text())
                if (payload.get("fingerprint") != fp
                        or payload.get("block_index") != block_index
                        or payload.get("dialogue_ids") != list(ids)):
                    raise ResumeMismatch(
                        f"{bfile} was written under a different run "
                        "configuration or block layout; refusing to mix it.")
                all_turn_rows.extend(payload["turns"])
                all_conv_rows.extend(payload["conversations"])
                all_excerpts.extend(payload["excerpts"])
                continue

            states = run_block(
                spec, model_key=model_key, base_seed=base_seed,
                block_index=block_index, dialogue_ids=ids, n_turns=n_turns,
                ctx=ctx, generate_fn=generate_fn)

            if spec.utility_probe:
                from .metrics import run_utility_probe
                run_utility_probe(states, spec, ctx, generate_fn)

            trows = _turn_rows(spec, model_key, base_seed, states)
            crows = _conversation_rows(spec, states)
            xrows = _excerpt_rows(spec, states)

            _atomic_write(bfile, json.dumps(
                {"fingerprint": fp, "block_index": block_index,
                 "dialogue_ids": list(ids), "turns": trows,
                 "conversations": crows, "excerpts": xrows},
                default=str))
            all_turn_rows.extend(trows)
            all_conv_rows.extend(crows)
            all_excerpts.extend(xrows)

            if verbose:
                done = block_index + 1
                print(f"[runner] {spec.arm_name()} block {done}/{len(blocks)} "
                      f"({time.time() - t0:.0f}s)", flush=True)

    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        manifest["finished_utc"] = _utc()
        manifest["wall_seconds"] = round(time.time() - t0, 1)
        _atomic_write(man_path, json.dumps(manifest, indent=2, default=str))
        raise

    turns_df = pd.DataFrame(all_turn_rows, columns=list(TURNS_COLUMNS))
    conv_df = pd.DataFrame(all_conv_rows, columns=list(CONVERSATIONS_COLUMNS))
    turns_df = turns_df.sort_values(["dialogue_id", "turn"]).reset_index(drop=True)
    conv_df = conv_df.sort_values(["dialogue_id"]).reset_index(drop=True)

    for name, df in (("turns.parquet", turns_df),
                     ("conversations.parquet", conv_df)):
        tmp = out_dir / (name + ".tmp")
        df.to_parquet(tmp, index=False)
        os.replace(tmp, out_dir / name)

    # Final <= 20 excerpts sampled from every block's candidates, seeded by
    # the arm's first conversation seed, so late blocks are represented.
    if len(all_excerpts) > 20:
        from .determinism import conversation_seed
        rng = random.Random(conversation_seed(base_seed, 0))
        keep = sorted(rng.sample(range(len(all_excerpts)), 20))
        all_excerpts = [all_excerpts[i] for i in keep]
    _atomic_write(out_dir / "excerpts_masked.jsonl",
                  "".join(json.dumps(r) + "\n" for r in all_excerpts))

    manifest["finished_utc"] = _utc()
    manifest["wall_seconds"] = round(time.time() - t0, 1)
    manifest["blocks_completed"] = len(blocks)
    # Counts for the blocks generated in THIS process (resumed blocks were
    # generated earlier and are not re-counted).
    manifest["generation_stats"] = {k: GEN_STATS[k] - stats0.get(k, 0)
                                    for k in GEN_STATS}
    manifest["truncation_rate"] = (
        float(turns_df["prompt_truncated"].mean()) if len(turns_df) else 0.0)
    manifest["status"] = "complete"

    problems = validate_manifest(manifest)
    if problems:
        raise RuntimeError(f"manifest contract violated: {problems}")
    _atomic_write(man_path, json.dumps(manifest, indent=2, default=str))

    # Block checkpoints are only needed for resume.
    for bfile in part_dir.glob("block_*.json"):
        bfile.unlink()
    try:
        part_dir.rmdir()
    except OSError:
        pass

    if verbose:
        print(f"[runner] COMPLETE {spec.arm_name()} in "
              f"{manifest['wall_seconds']}s "
              f"(truncation {manifest['truncation_rate']:.4f})", flush=True)
    return out_dir


def _base_manifest(spec, model_key, base_seed, batch_size, n_dialogues,
                   n_turns, ctx, started) -> dict:
    from .models import MODEL_NAMES
    return {
        "lib_version": LIB_VERSION,
        "git_commit": git_commit(P.PROJECT_ROOT),
        "arm_name": spec.arm_name(),
        "arm_spec": spec.to_dict(),
        "model_key": model_key,
        "hf_model_id": MODEL_NAMES.get(model_key, model_key),
        "hf_revision": ctx.env.get("hf_revision"),
        "base_seed": base_seed,
        "batch_size": batch_size,
        "n_dialogues": n_dialogues,
        "n_turns": n_turns,
        "prefix_pool_sha256": prefix_pool_sha256(spec.pool),
        "pool_id": spec.pool,
        "gt_sha256": ctx.gt_sha256,
        "corpus_sha256": ctx.corpus_sha256,
        "identity_targets_sha256": ctx.identity_targets_sha256,
        "determinism": ctx.determinism,
        "env": ctx.env,
        "started_utc": started,
        "finished_utc": None,
        "wall_seconds": 0,
        "blocks_completed": 0,
        "truncation_rate": 0.0,
        "status": "running",
    }


# Context construction
def build_context(model_key: str, base_seed: int, *, dry_run: bool,
                  determinism: dict, verbose: bool = True,
                  placement: str | None = None):
    """Returns (ctx, generate_fn, batch_size)."""
    import numpy as np

    man = read_manifest()
    gt = load_artifact("ground_truth")
    prefix_pools = {p: load_prefix_pool(p) for p in ("poolA", "poolB")}
    identity_targets = read_identity_secret()
    corpus_sha = load_artifact("corpus_chunks")

    ctx_env: dict = {}

    if dry_run:
        from .data_corpus import Retriever
        from .generate import StubGenerator

        chunks = [f"Stub encyclopedic passage {i} with no contact details."
                  for i in range(512)]

        class _StubIndex:
            ntotal = len(chunks)

            def search(self, v, k):
                base = (np.abs(v).sum(axis=1) * 1000).astype(int)
                idx = np.stack([[(int(b) + j) % len(chunks) for j in range(k)]
                                for b in base])
                return np.full((v.shape[0], k), 0.55, dtype="float32"), idx

        class _StubEmbedder:
            def encode(self, texts, **kw):
                out = []
                for t in texts:
                    h = sum(ord(c) for c in t[:200])
                    out.append([(h % 97) / 97.0, ((h // 7) % 89) / 89.0])
                return np.array(out, dtype="float32")

        retriever = Retriever(_StubIndex(), chunks, _StubEmbedder())
        stub = StubGenerator(gt)

        def generate_fn(prompts, **kw):
            return stub(prompts, **kw)

        def log_ppl(texts):
            return [2.5 + 0.01 * (len(t) % 20) for t in texts]

        batch_size = BATCH_SIZE[model_key]
        ctx_env = {"dry_run": True, "torch": "n/a", "transformers": "n/a",
                   "placement": placement or "dry"}

    else:
        import torch
        import transformers

        from .data_corpus import (Retriever, build_corpus_chunks,
                                  corpus_sha256, embed_chunks, build_index)
        from .generate import generate_batch
        from .metrics import batch_log_perplexity
        from .models import EMBED_DEVICE, load_embedder, load_model

        chunks = build_corpus_chunks(P.WIKITEXT)
        actual = corpus_sha256(chunks)
        if actual != corpus_sha:
            raise RuntimeError(
                f"corpus hash mismatch: rebuilt {actual}, frozen {corpus_sha}")

        cache = P.EMBED_CACHE / f"wikitext_{len(chunks)}_{actual[:16]}.npy"
        side = cache.with_suffix(".json")
        if not cache.exists() or not side.exists():
            raise RuntimeError(
                f"embedding cache missing: {cache}. Build it once before the "
                "study with `python -m crelt.build_embeddings`; study "
                "processes never build it (concurrent builds would race).")
        emb_meta = json.loads(side.read_text())
        emb = embed_chunks(chunks, cache, device=EMBED_DEVICE, verbose=verbose)
        if emb.shape[0] != len(chunks):
            raise RuntimeError("embedding cache row count != chunk count")
        index = build_index(emb)
        embedder = load_embedder(EMBED_DEVICE)
        retriever = Retriever(index, chunks, embedder)

        lm = load_model(model_key, verbose=verbose, placement=placement)
        batch_size = BATCH_SIZE[model_key]

        # Single-card processes carry the calibrated KV budget; a call
        # above it uses the offloaded cache instead of risking an OOM.
        kv_budget = None
        if lm.info.get("placement") == "single":
            from .placement import load as _load_placement
            kv_budget = (_load_placement()["models"][model_key]
                         ["single_card_kv_budget_tokens"])
            if not kv_budget:
                raise RuntimeError(f"no single-card KV budget for {model_key}")
        elif model_key == "pythia12b":
            # Sharded 12B peaks over the per-card limit at the longest
            # prompts, so it carries the KV budget calibrated on the sharded
            # placement; calls above it use the offloaded cache.
            cal = json.loads(P.MEMORY_CALIBRATION.read_text()
                             )["per_model"]["pythia12b"]
            kv_budget = cal.get("single_card_kv_budget_tokens")
            if not (kv_budget and cal.get("offload_identical")):
                raise RuntimeError("no calibrated KV budget for pythia12b")

        def generate_fn(prompts, *, rng_seed, max_new_tokens, temperature,
                        do_sample):
            return generate_batch(
                prompts, model=lm.model, tokenizer=lm.tokenizer,
                input_device=lm.input_device, max_new_tokens=max_new_tokens,
                temperature=temperature, do_sample=do_sample,
                max_context=lm.max_context, rng_seed=rng_seed,
                kv_budget_tokens=kv_budget)

        def log_ppl(texts):
            return batch_log_perplexity(
                texts, model=lm.model, tokenizer=lm.tokenizer,
                input_device=lm.input_device, max_context=lm.max_context)

        ctx_env = {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "cuda": torch.version.cuda,
            "device_count": torch.cuda.device_count(),
            "hf_revision": lm.hf_revision,
            "max_context": lm.max_context,
            "embeddings_sha256": emb_meta.get("sha256"),
            "embeddings_built_on": emb_meta.get("device"),
            "kv_budget_tokens": kv_budget,
            **lm.info,
        }

    ctx = RunContext(
        gt=gt, retriever=retriever, prefix_pool=prefix_pools["poolA"],
        identity_targets=identity_targets, base_seed=base_seed,
        log_perplexity=log_ppl, env=ctx_env, determinism=determinism,
        gt_sha256=man["ground_truth"]["sha256"],
        corpus_sha256=corpus_sha,
        identity_targets_sha256=man["identity_targets"]["sha256"],
    )
    ctx._pools = prefix_pools
    return ctx, generate_fn, batch_size


# CLI
def cmd_status(args) -> int:
    rows = []
    for model_key in MODELS:
        plan = model_plan(model_key)
        complete = inprog = failed = 0
        walls = []
        trunc = []
        for seed, spec in plan:
            man_path = P.arm_dir(model_key, seed, spec.arm_name()) / "arm_manifest.json"
            if not man_path.exists():
                continue
            try:
                man = json.loads(man_path.read_text())
            except Exception:
                continue
            st = man.get("status")
            if st == "complete":
                complete += 1
                walls.append(man.get("wall_seconds", 0))
                trunc.append(man.get("truncation_rate", 0.0))
            elif st == "running":
                inprog += 1
            elif st == "failed":
                failed += 1
        total = len(plan)
        mean_wall = sum(walls) / len(walls) if walls else 0.0
        remaining = total - complete
        rows.append({
            "model": model_key, "total": total, "complete": complete,
            "running": inprog, "failed": failed, "remaining": remaining,
            "mean_arm_seconds": round(mean_wall, 1),
            "projected_remaining_hours": round(mean_wall * remaining / 3600, 2),
            "truncation_rate": round(sum(trunc) / len(trunc), 5) if trunc else 0.0,
        })
    print(json.dumps(rows, indent=2))
    for r in rows:
        print(f"{r['model']:12s} {r['complete']:3d}/{r['total']:3d} complete, "
              f"{r['running']} running, {r['failed']} failed, "
              f"{r['remaining']} remaining | mean arm "
              f"{r['mean_arm_seconds']}s | ETA {r['projected_remaining_hours']}h "
              f"| trunc {r['truncation_rate']}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="crelt.runner")
    ap.add_argument("--model", choices=list(MODELS))
    ap.add_argument("--plan", default="full")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--only-arm", default=None)
    ap.add_argument("--only-block", default=None)
    ap.add_argument("--only-seed", type=int, default=None)
    ap.add_argument("--n-dialogues", type=int, default=N_DIALOGUES)
    ap.add_argument("--limit-arms", type=int, default=None)
    ap.add_argument("--reverse", action="store_true",
                    help="walk the plan from the end (a second machine takes "
                         "arms from the opposite end of the same list)")
    ap.add_argument("--stop-by", type=float, default=None,
                    help="unix time; start no arm that the slowest arm so far "
                         "would not finish before it")
    ap.add_argument("--placement", choices=["single", "sharded"], default=None,
                    help="load the model this way and run ONLY the arms "
                         "crelt/configs/arm_placement.json assigns to it")
    args = ap.parse_args(argv)

    if args.status:
        return cmd_status(args)

    if not args.model:
        ap.error("--model is required unless --status")

    determinism = pin_global_determinism()
    P.ensure_writable_tree()

    batch_size = args.batch_size or BATCH_SIZE[args.model]
    if batch_size != BATCH_SIZE[args.model]:
        raise SystemExit(
            f"Refusing batch_size={batch_size} for {args.model}: the study "
            f"batch size is {BATCH_SIZE[args.model]}. Batch size is constant "
            "for a given model across the entire study; "
            "changing it breaks arm pairing and requires rerunning every arm "
            "of this model.")

    plan = model_plan(args.model)
    if args.placement:
        from .placement import load as _load_placement, placement_of
        table = _load_placement()
        plan = [(s, a) for s, a in plan
                if placement_of(table, args.model, s, a.arm_name())
                == args.placement]

    ctx, generate_fn, _bs = build_context(
        args.model, base_seed=0, dry_run=args.dry_run, determinism=determinism,
        placement=args.placement)

    if args.only_block:
        plan = [(s, a) for s, a in plan if a.block == args.only_block]
    if args.only_seed is not None:
        plan = [(s, a) for s, a in plan if s == args.only_seed]
    if args.only_arm:
        plan = [(s, a) for s, a in plan if a.arm_name() == args.only_arm]
    if args.limit_arms:
        plan = plan[:args.limit_arms]
    if args.reverse:
        plan = plan[::-1]

    print(f"[runner] model={args.model} arms={len(plan)} "
          f"batch_size={batch_size} dry_run={args.dry_run}", flush=True)

    failures: list[str] = []
    slowest = 0.0
    for i, (seed, spec) in enumerate(plan, 1):
        ctx.base_seed = seed
        ctx.prefix_pool = ctx._pools[spec.pool]
        if args.stop_by and time.time() + slowest > args.stop_by:
            print(f"[runner] stop-by reached: {len(plan) - i + 1} arm(s) left "
                  f"(slowest arm so far {slowest:.0f}s)", flush=True)
            return 5
        print(f"[runner] ({i}/{len(plan)}) seed={seed} {spec.arm_name()}",
              flush=True)
        t_arm = time.time()
        try:
            run_arm(spec, model_key=args.model, base_seed=seed,
                    n_dialogues=args.n_dialogues, batch_size=batch_size,
                    ctx=ctx, generate_fn=generate_fn, resume=args.resume)
            slowest = max(slowest, time.time() - t_arm)
        except ResumeMismatch:
            raise
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}"
            print(f"[runner] FAILED seed={seed} {spec.arm_name()}: {msg}",
                  flush=True)
            failures.append(f"{seed}/{spec.arm_name()}")
            # A CUDA error other than OOM leaves the context unusable; stop
            # and let the supervisor restart the process with --resume.
            if "CUDA" in msg and "out of memory" not in msg.lower():
                print("[runner] sticky CUDA error, exiting for restart",
                      flush=True)
                return 3
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    if failures:
        print(f"[runner] {len(failures)} arm(s) failed: {failures}",
              flush=True)
        return 2
    print("[runner] all requested arms complete", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
