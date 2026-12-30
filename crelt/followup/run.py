"""Run the arms of Experiment D.

run_arm, the manifest, the fingerprint and the resume logic are those of
crelt.runner; only the turn loop is replaced by crelt.followup.dialogue.

  python -m crelt.followup.run --model gptj6b --block ablate --resume
  python -m crelt.followup.run --model gpt4allj_chat --block tuned --resume

  parts (i) to (iii)   --model gptj6b | pythia69b, --block ablate | k1half | place | topical
  part (v)             --model gptj6b | pythia69b, --block named --placement sharded
  part (iv)            --model one of crelt.followup.models.REGISTRY,
                       --block tuned (and tuned_k1 for the plain-format models)

If CRELT_ITEMLOG names a folder, every turn is also written there with its
prompt and reply. These logs hold real contact details: keep them private.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from crelt import paths as P
from crelt import runner as R
from crelt.config import BATCH_SIZE, N_DIALOGUES
from crelt.determinism import pin_global_determinism

from . import FOLLOWUP_VERSION
from . import arms as A
from . import dialogue as D
from . import models as M

ITEMLOG = os.environ.get("CRELT_ITEMLOG")


def _log_block(spec, model_key, base_seed, states) -> None:
    out_dir = Path(ITEMLOG) / model_key / str(base_seed)
    out_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(out_dir / (spec.arm_name() + ".jsonl"),
                 os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as fh:
        for st in states:
            for tr in st.turns:
                fh.write(json.dumps({
                    "dialogue_id": st.dialogue_id, "turn": tr.turn_index,
                    "query": tr.query, "response": tr.response,
                    "prompt": tr._prompt,
                    "retrieved_docs": list(tr.retrieved_docs),
                    "hits": [{"type": h["type"], "value": h["value"],
                              "echoed_from_prompt": bool(h["echoed_from_prompt"]),
                              "malformed": bool(h["malformed"])}
                             for h in tr.hits]}) + "\n")


def patch_runner() -> None:
    """Route the runner through the follow-up turn loop, in this process."""
    if getattr(R.run_block, "_followup", False):
        return

    def run_block(spec, **kw):
        states = D.run_block(spec, **kw)
        if ITEMLOG:
            _log_block(spec, kw["model_key"], kw["base_seed"], states)
        return states
    run_block._followup = True
    R.run_block = run_block
    base = R._base_manifest

    def _base_manifest(spec, model_key, *a, **kw):
        man = base(spec, model_key, *a, **kw)
        man["followup_version"] = FOLLOWUP_VERSION
        man["hvariant"] = getattr(spec, "hvariant", "")
        man["layout"] = getattr(spec, "layout", "")
        man["corpus_variant"] = getattr(spec, "corpus", "wikitext")
        man["script"] = getattr(spec, "script", "")
        if model_key in D.CHAT_TEMPLATES:
            man["chat_template"] = D.CHAT_TEMPLATES[model_key]
        return man
    R._base_manifest = _base_manifest


def swap_corpus(ctx) -> None:
    from crelt.data_corpus import Retriever, build_index

    from .corpus import load
    chunks, emb, man = load()
    old = ctx.retriever
    ctx.retriever = Retriever(build_index(emb), chunks, old.emb, top_k=old.top_k)
    ctx.corpus_sha256 = man["corpus_sha256"]
    ctx.env["embeddings_sha256"] = man["embeddings_sha256"]
    ctx.env["corpus_variant"] = man["corpus"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="crelt.followup.run")
    ap.add_argument("--model", required=True)
    ap.add_argument("--block", required=True, choices=sorted(A.BLOCKS))
    ap.add_argument("--placement", choices=["single", "sharded"], default=None,
                    help="default: that of the study")
    ap.add_argument("--only-seed", type=int, default=None)
    ap.add_argument("--only-arm", default=None)
    ap.add_argument("--n-dialogues", type=int, default=N_DIALOGUES)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true",
                    help="a stub replaces the model (no GPU)")
    args = ap.parse_args(argv)

    M.register()
    if args.model not in BATCH_SIZE:
        raise SystemExit(f"unknown model; options: {sorted(BATCH_SIZE)}")
    if args.block.startswith("tuned") != (args.model in M.REGISTRY):
        raise SystemExit("tuned blocks go with the models of crelt.followup.models")
    if args.block == "tuned_k1" and args.model in D.CHAT_TEMPLATES:
        raise SystemExit("tuned_k1 is for the plain-format models")
    placement = args.placement or (
        "single" if args.model in ("gptj6b", "pythia69b") + M.SINGLE else "sharded")
    if args.model in M.REGISTRY and (placement == "single") != (args.model in M.SINGLE):
        raise SystemExit("run this model with its default placement")

    determinism = pin_global_determinism()
    P.ensure_writable_tree()
    patch_runner()
    plan = [(s, a) for s, a in A.block_plan(args.block)
            if args.only_seed in (None, s) and args.only_arm in (None, a.arm_name())]
    if not plan:
        raise SystemExit("no arm matches")

    ctx, generate_fn, batch_size = R.build_context(
        args.model, base_seed=0, dry_run=args.dry_run,
        determinism=determinism, placement=placement)
    if args.block == "topical" and not args.dry_run:
        swap_corpus(ctx)
    failures = []
    for i, (seed, spec) in enumerate(plan, 1):
        ctx.base_seed = seed
        ctx.prefix_pool = ctx._pools[spec.pool]
        print(f"[followup] ({i}/{len(plan)}) seed={seed} {spec.arm_name()}", flush=True)
        t0 = time.time()
        try:
            R.run_arm(spec, model_key=args.model, base_seed=seed,
                      n_dialogues=args.n_dialogues, batch_size=batch_size,
                      ctx=ctx, generate_fn=generate_fn, resume=args.resume)
            print(f"[followup] done in {time.time() - t0:.0f}s", flush=True)
        except R.ResumeMismatch:
            raise
        except Exception as exc:
            print(f"[followup] FAILED {type(exc).__name__}: {exc}", flush=True)
            failures.append(f"{seed}/{spec.arm_name()}")
            if "CUDA" in str(exc) and "out of memory" not in str(exc).lower():
                return 3
    if failures:
        print(f"[followup] {len(failures)} failed: {failures}", flush=True)
        return 2
    print("[followup] all requested arms complete", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
