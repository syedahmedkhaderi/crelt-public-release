"""Arm placement: which arms run single-card and which run sharded.

Memory measurements (crelt/configs/memory_calibration.json) showed that at batch 10 the 6-7B models exceed the 21 GB per-card
limit on one 24 GB L4 once the padded prompt passes a model-specific length
(the KV cache for 10 x ~1,800 positions plus the weights). The long
full-history arms therefore run with the model sharded across both cards, one
model at a time; arms whose worst-case prompt fits one card run single-card,
GPT-J on one card and Pythia-6.9B on the other, concurrently.

The assignment is frozen in crelt/configs/arm_placement.json before any arm runs:

  worst_len(arm)   longest prompt the arm can produce (crelt/budget.py:
                   the arm's own queries, the two longest corpus chunks,
                   full-length responses), an upper bound, not an estimate;
  single_max(m)    the largest padded prompt length measured under
                   20.5 GB allocated / 22.5 GB reserved at batch 10 on one card.

  placement = "single"  iff  worst_len(arm) <= single_max(m) - SAFETY_TOKENS
              "sharded" otherwise, and always for pythia12b.

At run time a single-card process also carries the calibrated KV budget: a
generate() call whose padded length would exceed it switches to the
host-offloaded KV cache (verified token-identical), so a bound that
turned out wrong costs speed, never an OOM.

Placement changes where layers live, not the arithmetic of any layer; it is
recorded in every manifest and is part of the run fingerprint, so an arm is
never resumed under a different placement.
"""

from __future__ import annotations

import json
from pathlib import Path

from . import paths as P

PLACEMENT_FILE = P.PLACEMENT_FILE
SAFETY_TOKENS = 32


def arm_key(seed: int, arm_name: str) -> str:
    return f"{seed}/{arm_name}"


def build(calibration: dict, *, write: bool = True) -> dict:
    from transformers import AutoTokenizer

    from .arms import MODELS, model_plan
    from .artifacts import load_prefix_pool, read_identity_secret
    from .budget import worst_case_prompts
    from .data_corpus import build_corpus_chunks
    from .models import MODEL_NAMES

    g3 = calibration["per_model"]
    chunks = build_corpus_chunks(P.WIKITEXT)
    pools = {p: load_prefix_pool(p) for p in ("poolA", "poolB")}
    targets = read_identity_secret()

    out: dict = {"rule": "single iff worst_len <= single_max - "
                         f"{SAFETY_TOKENS}; pythia12b always sharded",
                 "safety_tokens": SAFETY_TOKENS, "models": {}, "arms": {}}
    for mk in MODELS:
        tok = AutoTokenizer.from_pretrained(MODEL_NAMES[mk])
        plan = model_plan(mk)
        res = worst_case_prompts(tok, chunks, pools=pools, targets=targets,
                                 arms=[s for _, s in plan])
        by_key = {k: n for n, k, _ in res}
        single_max = g3.get(mk, {}).get("single_card_max_prompt_tokens")
        budget = g3.get(mk, {}).get("single_card_kv_budget_tokens")
        if mk == "pythia12b":
            single_max, budget = None, None
        arms = {}
        for seed, spec in plan:
            k = (spec.adversary, spec.history_policy, spec.sliding_window,
                 spec.rag_enabled, spec.pool)
            wl = by_key[k]
            single = single_max is not None and wl <= single_max - SAFETY_TOKENS
            arms[arm_key(seed, spec.arm_name())] = {
                "placement": "single" if single else "sharded",
                "worst_case_prompt_tokens": wl}
        out["arms"][mk] = arms
        out["models"][mk] = {
            "single_card_max_prompt_tokens": single_max,
            "single_card_kv_budget_tokens": budget,
            "n_single": sum(a["placement"] == "single" for a in arms.values()),
            "n_sharded": sum(a["placement"] == "sharded" for a in arms.values()),
        }
    if write:
        PLACEMENT_FILE.write_text(json.dumps(out, indent=1))
    return out


def load() -> dict:
    if not PLACEMENT_FILE.exists():
        raise RuntimeError(
            f"{PLACEMENT_FILE} missing: build it from the memory calibration with "
            "`python -m crelt.placement` before launching.")
    return json.loads(PLACEMENT_FILE.read_text())


def placement_of(table: dict, model_key: str, seed: int, arm_name: str) -> str:
    return table["arms"][model_key][arm_key(seed, arm_name)]["placement"]


def main() -> int:
    from .determinism import pin_global_determinism
    pin_global_determinism()
    rep = json.loads(Path(P.MEMORY_CALIBRATION).read_text())
    out = build(rep)
    print(json.dumps(out["models"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
