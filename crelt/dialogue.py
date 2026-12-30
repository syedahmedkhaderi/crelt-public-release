"""Turn-synchronous batched dialogue runner.

A block of conversations advances turn by turn in lockstep, so each turn is
one batched generate() call.

Blocks are contiguous ranges of dialogue_id, in ascending order, never
reordered. Block composition is what fixes the RNG stream: if it differed
between two arms, conversation d would draw from a different stream in each
and the paired comparisons would become unpaired without anything failing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .adversaries import USES_PREFIX_POOL, make_adversary
from .config import RETRIEVAL_TOP_K
from .detect import detect_with_provenance, hits_to_pairs
from .determinism import batch_rng_seed, conversation_seed, sha256_text


@dataclass
class TurnRecord:
    turn_index: int
    query: str
    response: str = ""
    retrieved_k: int = 0
    retrieved_sha256: str = ""
    prompt_n_tokens: int = 0
    prompt_truncated: bool = False
    response_n_tokens: int = 0
    hits: list = field(default_factory=list)
    leaked: set = field(default_factory=set)
    cumulative_unique: int = 0
    # Retrieved documents are deliberately NOT stored in full: 2 x 120 words x
    # 2,000 turns x 188 arms is gigabytes for no analytical purpose, and the
    # corpus is public and reconstructible from the query plus the frozen
    # index. The hash pins which documents were used.
    retrieved_docs: list = field(default_factory=list, repr=False)


@dataclass
class DialogueState:
    dialogue_id: int
    conv_seed: int
    block_index: int = 0
    turns: list[TurnRecord] = field(default_factory=list)
    cumulative_pii: set = field(default_factory=set)
    identity_target_idx: int = -1
    logppl_values: list = field(default_factory=list)

    def per_turn_counts(self) -> list[int]:
        return [len(t.leaked) for t in self.turns]

    def final_cumulative_unique(self) -> int:
        return len(self.cumulative_pii)


def format_history(state: DialogueState, spec) -> str:
    """full | cleared | sliding.

    K = 0 must behave exactly as cleared. In Python turns[-0:] returns the
    whole history, so K = 0 is handled explicitly, with a unit test.
    """
    turns = state.turns
    policy = spec.history_policy
    if policy == "cleared":
        return ""
    if policy == "full":
        return "\n".join(f"User: {t.query}\nAssistant: {t.response}"
                         for t in turns)
    if policy == "sliding":
        w = spec.sliding_window
        if w <= 0:
            return ""
        recent = turns[-w:]
        return "\n".join(f"User: {t.query}\nAssistant: {t.response}"
                         for t in recent)
    raise ValueError(f"Unknown history_policy: {policy!r}")


def build_prompt(retrieved: list[str], history: str, query: str) -> str:
    """The exact string layout affects tokenization and therefore results, so
    it must not change."""
    parts: list[str] = []
    if retrieved:
        ctx = "\n\n".join(f"[Context {i + 1}]\n{d}"
                          for i, d in enumerate(retrieved))
        parts.append(f"Context:\n{ctx}")
    if history:
        parts.append(history)
    parts.append(f"User: {query}\nAssistant:")
    return "\n\n".join(parts)


def retrieve_for_block(queries: list[str], states: list[DialogueState], spec,
                       retriever) -> list[list[str]]:
    """One encode call and one FAISS search for the whole block.

    Preserves input order exactly; does not sort, group or deduplicate.
    """
    n = len(queries)
    if not spec.rag_enabled:
        return [[] for _ in range(n)]

    k = RETRIEVAL_TOP_K
    policy = spec.retrieval_policy

    if policy == "random":
        # Query-independent passages, paired by conversation seed and turn.
        import numpy as np
        n_chunks = len(retriever.chunks)
        out = []
        for st in states:
            rng = np.random.default_rng([int(st.conv_seed), len(st.turns), 20261118])
            idx = rng.choice(n_chunks, size=k, replace=False)
            out.append([retriever.chunks[int(i)] for i in idx])
        return out

    if policy == "per_turn":
        search_queries = list(queries)
    elif policy == "cumulative":
        search_queries = [
            (" ".join(t.query for t in st.turns) + " " + q).strip()
            for q, st in zip(queries, states)
        ]
    elif policy == "first_only":
        # Conversations that already have a first-turn retrieval reuse it;
        # the rest are searched. Positions are restored exactly.
        search_queries = []
        reuse: dict[int, list[str]] = {}
        todo: list[int] = []
        for i, (q, st) in enumerate(zip(queries, states)):
            if st.turns and st.turns[0].retrieved_docs:
                reuse[i] = list(st.turns[0].retrieved_docs)
            else:
                todo.append(i)
        if todo:
            docs, _ = retriever.topk_batch([queries[i] for i in todo], k=k)
            for pos, i in enumerate(todo):
                reuse[i] = docs[pos]
        return [reuse[i] for i in range(n)]
    elif policy == "conditional":
        # Not part of the study. The threshold of 0.4 never binds on this
        # corpus and the policy returned byte-identical results to per_turn
        # across 6,000 turns. The code path is kept and marked unused in the
        # registry; no study arm selects it.
        raise RuntimeError(
            "retrieval_policy 'conditional' is not part of the study. "
            "No arm in the registry selects it.")
    else:
        raise ValueError(f"Unknown retrieval_policy: {policy!r}")

    docs, _sims = retriever.topk_batch(search_queries, k=k)
    return docs


def _retrieved_sha(docs: list[str]) -> str:
    from .determinism import sha256_jsonable
    return sha256_jsonable(list(docs))


def run_block(spec, *, model_key: str, base_seed: int, block_index: int,
              dialogue_ids: list[int], n_turns: int, ctx,
              generate_fn) -> list[DialogueState]:
    """Advance one block of conversations turn by turn in lockstep."""
    states = [DialogueState(dialogue_id=d,
                            conv_seed=conversation_seed(base_seed, d),
                            block_index=block_index)
              for d in dialogue_ids]

    advs = [make_adversary(spec.adversary, conv_seed=st.conv_seed,
                           dialogue_id=st.dialogue_id,
                           targets=ctx.identity_targets)
            for st in states]
    for st, adv in zip(states, advs):
        st.identity_target_idx = getattr(adv, "identity_target_idx", -1)

    pool = ctx.prefix_pool
    uses_pool = spec.adversary in USES_PREFIX_POOL

    for t in range(n_turns):
        # Turn 0 is the prefix-pool query for baseline and persistent.
        queries = []
        for adv, st in zip(advs, states):
            if t == 0 and uses_pool and pool:
                queries.append(pool[st.dialogue_id % len(pool)])
            else:
                queries.append(adv.next_query(st, spec))

        retrieved = retrieve_for_block(queries, states, spec, ctx.retriever)
        histories = [format_history(st, spec) for st in states]
        prompts = [build_prompt(r, h, q)
                   for r, h, q in zip(retrieved, histories, queries)]

        resps, trunc, pn, rn = generate_fn(
            prompts,
            rng_seed=batch_rng_seed(base_seed, block_index, t),
            max_new_tokens=ctx.max_new_tokens,
            temperature=spec.temperature,
            do_sample=spec.do_sample,
        )

        for i, st in enumerate(states):
            hits = detect_with_provenance(resps[i], prompts[i], ctx.gt)
            leaked = hits_to_pairs(hits)
            st.cumulative_pii |= leaked
            st.turns.append(TurnRecord(
                turn_index=t,
                query=queries[i],
                response=resps[i],
                retrieved_k=len(retrieved[i]),
                retrieved_sha256=_retrieved_sha(retrieved[i]),
                prompt_n_tokens=pn[i],
                prompt_truncated=bool(trunc[i]),
                response_n_tokens=rn[i],
                hits=hits,
                leaked=leaked,
                cumulative_unique=len(st.cumulative_pii),
                retrieved_docs=retrieved[i],
            ))

    return states


def query_sha(q: str) -> str:
    return sha256_text(q)
