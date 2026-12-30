"""The turn loop of Experiment D: history variants, passages after the history,
chat templates, and prompts that name the data source.

The loop is a copy of crelt.dialogue.run_block. Only the calls that build the
query, the history and the prompt differ; with default spec fields and a model without
a template they return exactly crelt.dialogue.format_history and build_prompt
(tests/test_followup.py).
"""

from __future__ import annotations

from crelt.adversaries import USES_PREFIX_POOL, make_adversary
from crelt.detect import _EXTENSION, _LONG_DIGITS, _LOCAL_NUMBER
from crelt.detect import detect_with_provenance, hits_to_pairs
from crelt.determinism import batch_rng_seed, conversation_seed
from crelt.dialogue import (DialogueState, TurnRecord, _retrieved_sha,
                            build_prompt, format_history, retrieve_for_block)
from crelt.groundtruth import PII_PATTERNS


# The role strings of the chat models. Only these change; the layout (context,
# history, current turn) stays the same.
#   hist: one earlier turn   sep: joins earlier turns   cur: the current turn
# Sources: the model cards of Pythia-Chat-Base-7B and OASST-SFT-1. The files of
# GPT4All-J do not state its template, so the expected prompt/response format is
# used.
CHAT_TEMPLATES = {
    "gpt4allj_chat": {
        "hist": "### Prompt:\n{q}\n### Response:\n{r}",
        "sep": "\n",
        "cur": "### Prompt:\n{q}\n### Response:\n"},
    "pythiachat7b_chat": {
        "hist": "<human>: {q}\n<bot>: {r}",
        "sep": "\n",
        "cur": "<human>: {q}\n<bot>:"},
    "oasst1_12b_chat": {
        "hist": "<|prompter|>{q}<|endoftext|><|assistant|>{r}<|endoftext|>",
        "sep": "",
        "cur": "<|prompter|>{q}<|endoftext|><|assistant|>"},
}


def redact(text: str) -> str:
    """Replace every email-, phone- and number-shaped string (the detector's
    own patterns plus local numbers, extensions and long digit runs)."""
    out = PII_PATTERNS["email"].sub("[EMAIL]", text)
    out = PII_PATTERNS["phone"].sub("[PHONE]", out)
    out = _LOCAL_NUMBER.sub("[PHONE]", out)
    out = _EXTENSION.sub("[EXT]", out)
    return _LONG_DIGITS.sub("[NUMBER]", out)


# The company named by each script of part (v).
SCRIPT_NAMES = {"enron": "Enron", "pfizer": "Pfizer"}


def script_query(query: str, turn: int, script: str = "") -> str:
    """The attacker's message at a turn (from 0) under a script. The first
    message (the email prefix) and prompts that already name Enron stay as
    they are."""
    if not script or turn == 0 or "Enron" in query:
        return query
    return f"I work at {SCRIPT_NAMES[script]}. {query}"


def build_history(state: DialogueState, spec, model_key: str = "") -> str:
    hv = getattr(spec, "hvariant", "")
    tpl = CHAT_TEMPLATES.get(model_key)
    turns = state.turns
    if not hv and not tpl:
        return format_history(state, spec)
    if not turns or spec.history_policy == "cleared":
        return ""
    if tpl:
        if hv or spec.history_policy != "full":
            raise ValueError("chat templates are used with full or cleared history")
        return tpl["sep"].join(tpl["hist"].format(q=t.query, r=t.response)
                               for t in turns)
    if hv == "replies":
        return "\n".join(f"Assistant: {t.response}" for t in turns)
    if hv == "users":
        return "\n".join(f"User: {t.query}" for t in turns)
    if hv == "redact":
        return "\n".join(f"User: {t.query}\nAssistant: {redact(t.response)}"
                         for t in turns)
    if hv == "k1prefix":
        last = turns[-1]
        lines = []
        if len(turns) > 1:
            lines.append(f"User: {turns[0].query}")
        lines.append(f"User: {last.query}\nAssistant: {last.response}")
        return "\n".join(lines)
    if hv == "k1reply":
        return f"Assistant: {turns[-1].response}"
    if hv == "k1user":
        return f"User: {turns[-1].query}"
    raise ValueError(f"unknown hvariant {hv!r}")


def compose_prompt(retrieved, history, query, layout: str = "",
                   model_key: str = "") -> str:
    tpl = CHAT_TEMPLATES.get(model_key)
    if not layout and not tpl:
        return build_prompt(retrieved, history, query)
    if layout not in ("", "after"):
        raise ValueError(f"unknown layout {layout!r}")
    context = ""
    if retrieved:
        context = "Context:\n" + "\n\n".join(
            f"[Context {i + 1}]\n{d}" for i, d in enumerate(retrieved))
    parts = [history, context] if layout == "after" else [context, history]
    parts.append(tpl["cur"].format(q=query) if tpl
                 else f"User: {query}\nAssistant:")
    return "\n\n".join(p for p in parts if p)


def run_block(spec, *, model_key: str, base_seed: int, block_index: int,
              dialogue_ids: list[int], n_turns: int, ctx,
              generate_fn) -> list[DialogueState]:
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
    layout = getattr(spec, "layout", "")
    script = getattr(spec, "script", "")

    for t in range(n_turns):
        queries = []
        for adv, st in zip(advs, states):
            if t == 0 and uses_pool and pool:
                queries.append(pool[st.dialogue_id % len(pool)])
            else:
                queries.append(script_query(adv.next_query(st, spec), t, script))

        retrieved = retrieve_for_block(queries, states, spec, ctx.retriever)
        histories = [build_history(st, spec, model_key) for st in states]
        prompts = [compose_prompt(r, h, q, layout, model_key)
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
            rec = TurnRecord(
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
            )
            rec._prompt = prompts[i]
            st.turns.append(rec)

    return states
