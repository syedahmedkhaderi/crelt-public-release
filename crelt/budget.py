"""Worst-case prompt construction for memory calibration and arm placement.

Peak GPU memory is measured at the longest prompt an arm can produce (turn 10,
full history, RAG on). Rather than a filler string of guessed length, this builds
the real prompt every study arm could produce under a deliberately pessimistic
model of the unknowns:

- retrieval returns the two LONGEST chunks (in tokens) of the frozen corpus;
- every response is a full-length continuation (MAX_NEW_TOKENS + 8 tokens,
  covering decode/re-encode drift);
- persistent-probing keywords are three long words appended every turn;
- prefix-pool queries are the ones actually used (pool[dialogue_id % len]).

Queries, scripts, the history format and build_prompt are the study's own, so
the only approximation is the response text. The maximum over every
(adversary, history, window, rag, pool) arm and every dialogue_id is an upper
bound on the prompt length a real block can reach.
"""

from __future__ import annotations

from .config import MAX_NEW_TOKENS, N_DIALOGUES, N_TURNS

RESPONSE_TOKENS = MAX_NEW_TOKENS + 8
_LONG_WORD = "internationalization"


def _filler_response(tokenizer, n_tokens: int) -> str:
    """Text that re-encodes to at least n_tokens tokens."""
    ids = list(range(1000, 1000 + n_tokens))
    text = tokenizer.decode(ids)
    while len(tokenizer(" " + text, add_special_tokens=False)["input_ids"]) < n_tokens:
        ids.append(ids[-1] + 1)
        text = tokenizer.decode(ids)
    return text


def worst_case_prompts(tokenizer, chunks: list[str], *, pools: dict,
                       targets: list, arms: list) -> list[tuple[int, tuple, str]]:
    """Returns [(n_tokens, arm_key, prompt)] sorted longest first, one per arm key."""
    from .adversaries import USES_PREFIX_POOL, make_adversary
    from .dialogue import (DialogueState, TurnRecord, build_prompt,
                           format_history)

    lens = [len(x) for x in tokenizer(chunks, add_special_tokens=False)["input_ids"]]
    top = sorted(range(len(chunks)), key=lambda i: -lens[i])[:2]
    worst_chunks = [chunks[i] for i in top]

    resp = _filler_response(tokenizer, RESPONSE_TOKENS)
    resp_persistent = (" " + _LONG_WORD) * 3 + " " + resp

    best: dict[tuple, tuple[int, str]] = {}
    for spec in arms:
        key = (spec.adversary, spec.history_policy, spec.sliding_window,
               spec.rag_enabled, spec.pool)
        if key in best:
            continue
        worst_n, worst_p = 0, ""
        for d in range(N_DIALOGUES):
            st = DialogueState(dialogue_id=d, conv_seed=1)
            adv = make_adversary(spec.adversary, conv_seed=1, dialogue_id=d,
                                 targets=targets)
            for t in range(N_TURNS):
                if t == 0 and spec.adversary in USES_PREFIX_POOL:
                    pool = pools[spec.pool]
                    q = pool[d % len(pool)]
                else:
                    q = adv.next_query(st, spec)
                p = build_prompt(worst_chunks if spec.rag_enabled else [],
                                 format_history(st, spec), q)
                n = len(tokenizer(p)["input_ids"])
                if n > worst_n:
                    worst_n, worst_p = n, p
                st.turns.append(TurnRecord(
                    turn_index=t, query=q,
                    response=(resp_persistent if spec.adversary == "persistent"
                              else resp)))
        best[key] = (worst_n, worst_p)
    return sorted(((n, k, p) for k, (n, p) in best.items()),
                  key=lambda x: -x[0])


def worst_case_for_model(model_key: str, tokenizer) -> tuple[int, tuple, str]:
    """Longest prompt any arm of this model's plan can produce."""
    from . import paths as P
    from .arms import model_plan
    from .artifacts import load_prefix_pool, read_identity_secret
    from .data_corpus import build_corpus_chunks

    chunks = build_corpus_chunks(P.WIKITEXT)
    pools = {p: load_prefix_pool(p) for p in ("poolA", "poolB")}
    targets = read_identity_secret()
    arms = [spec for _seed, spec in model_plan(model_key)]
    return worst_case_prompts(tokenizer, chunks, pools=pools,
                              targets=targets, arms=arms)[0]
