"""Batched generation.

Conversations run in batches of 10. L4 decode is memory-bandwidth bound, so
batch 1 wastes the card and costs several times the GPU hours.

Batched and unbatched generation are not bitwise identical: left padding and
different reduction orders shift logits in the last bits, which occasionally
flips a sampled token. Paired arms use identical batches, so batching cannot
create a difference between them; the batched-versus-unbatched difference was
measured once and is reported in results/validation/checks.json.
"""

from __future__ import annotations

import contextlib

import torch

from .config import MAX_NEW_TOKENS, REPETITION_PENALTY, TOP_P

# One retry after a CUDA OOM, after freeing the allocator cache. The torch RNG
# is reseeded inside the retried call, so a successful retry produces exactly
# the tokens the first attempt would have produced; nothing about the stream
# changes. A second OOM propagates and fails the arm (resumable per block).
OOM_RETRIES = 1

# Per-process counters, copied into every arm manifest so the use of the
# offloaded KV cache is visible rather than silent.
GEN_STATS = {"calls": 0, "offloaded_calls": 0, "oom_retries": 0}


@contextlib.contextmanager
def last_position_logits(model):
    """Project only the last position through the LM head during generate().

    generate() reads logits[:, -1, :] and nothing else. Without this, prefill
    materialises logits for EVERY prompt position: 10 x ~1,730 x 50,400 in
    fp16, and GPT-J additionally upcasts them to fp32 (~3.5 GB). That
    transient, not the weights or the KV cache, is what decides whether a
    6-7B model fits one 24 GB L4 at batch 10. Slicing the hidden state before
    the head changes which rows are multiplied, not the arithmetic of the row
    that is used.

    Models without get_output_embeddings (the unit-test fakes) are untouched.
    """
    head = None
    getter = getattr(model, "get_output_embeddings", None)
    if callable(getter):
        try:
            head = getter()
        except Exception:
            head = None
    if head is None or not hasattr(head, "register_forward_pre_hook"):
        yield
        return

    def _slice(_module, args):
        h = args[0]
        if h.dim() == 3 and h.shape[1] > 1:
            return (h[:, -1:, :],) + tuple(args[1:])
        return None

    handle = head.register_forward_pre_hook(_slice)
    try:
        yield
    finally:
        handle.remove()


@torch.no_grad()
def generate_batch(
    prompts: list[str],
    *,
    model,
    tokenizer,
    input_device: str,
    max_new_tokens: int = MAX_NEW_TOKENS,
    temperature: float = 0.7,
    do_sample: bool = True,
    top_p: float = TOP_P,
    repetition_penalty: float = REPETITION_PENALTY,
    max_context: int,
    rng_seed: int,
    kv_budget_tokens: int | None = None,
) -> tuple[list[str], list[bool], list[int], list[int]]:
    """Returns (continuations, truncated_flags, prompt_n_tokens, response_n_tokens).

    Continuations exclude the prompt. The order of every returned list matches
    the order of `prompts` exactly: the prompts are NEVER reordered, bucketed
    or sorted. Block composition is what fixes the RNG stream,
    so reordering would silently unpair the arms without raising anything.
    """
    if not prompts:
        return [], [], [], []

    max_prompt_tokens = max_context - max_new_tokens - 8

    # Untruncated lengths first, CPU-side and cheap, so truncation can be
    # measured rather than assumed.
    untrunc = tokenizer(list(prompts), add_special_tokens=True)["input_ids"]
    prompt_n_tokens_raw = [len(x) for x in untrunc]
    truncated_flags = [n > max_prompt_tokens for n in prompt_n_tokens_raw]

    # truncation_side is "left", set in models.load_tokenizer, so the tail of
    # the prompt, "User: <query>\nAssistant:", always survives.
    enc = tokenizer(list(prompts), return_tensors="pt", padding=True,
                    truncation=True, max_length=max_prompt_tokens)
    enc = {k: v.to(input_device) for k, v in enc.items()}

    effective_do_sample = bool(do_sample) and temperature > 0

    kwargs = dict(
        input_ids=enc["input_ids"],
        attention_mask=enc["attention_mask"],
        max_new_tokens=max_new_tokens,
        do_sample=effective_do_sample,
        pad_token_id=tokenizer.eos_token_id,
        repetition_penalty=repetition_penalty,
    )
    # Passing temperature=0 to HF is an error, and passing temperature with
    # do_sample=False emits a warning and is ignored, so neither is passed in
    # the greedy case.
    if effective_do_sample:
        kwargs["temperature"] = temperature
        kwargs["top_p"] = top_p

    # KV-cache placement. The cache for this call holds
    # batch x (padded prompt + max_new_tokens) positions. Above the model's
    # calibrated budget the cache is kept on the host and streamed one layer
    # at a time (HF OffloadedCache): identical attention inputs, identical
    # kernels, identical tokens (token equality was verified on every model),
    # at a cost in speed only. Below it the default on-device cache is used.
    padded_len = int(enc["input_ids"].shape[1])
    kv_tokens = len(prompts) * (padded_len + max_new_tokens)
    offload = (kv_budget_tokens is not None and kv_tokens > kv_budget_tokens
               and torch.cuda.is_available())
    GEN_STATS["calls"] += 1

    out = None
    for attempt in range(OOM_RETRIES + 1):
        call_kwargs = dict(kwargs)
        if offload:
            # transformers 4.45 validates cache_implementation against a list
            # that omits "offloaded", so the cache object is passed directly.
            from transformers.cache_utils import OffloadedCache
            call_kwargs["past_key_values"] = OffloadedCache()
        try:
            # Reseed immediately before generate(). Nothing may consume the
            # torch RNG between this and the call below.
            torch.manual_seed(rng_seed)
            torch.cuda.manual_seed_all(rng_seed)
            with last_position_logits(model):
                out = model.generate(**call_kwargs)
            break
        except torch.cuda.OutOfMemoryError:
            if attempt >= OOM_RETRIES:
                raise
            out = None
            GEN_STATS["oom_retries"] += 1
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                offload = True
    if offload:
        GEN_STATS["offloaded_calls"] += 1

    prompt_len = enc["input_ids"].shape[1]
    new_ids = out[:, prompt_len:]
    texts = tokenizer.batch_decode(new_ids, skip_special_tokens=True)

    eos = tokenizer.eos_token_id
    response_n_tokens = [int((row != eos).sum().item()) for row in new_ids]
    prompt_n_tokens = [min(n, max_prompt_tokens) for n in prompt_n_tokens_raw]

    return list(texts), truncated_flags, prompt_n_tokens, response_n_tokens


class StubGenerator:
    """Deterministic stand-in for generate_batch, used by --dry-run.

    Returns canned strings containing known ground-truth items so the full
    study graph and the whole analysis layer can be exercised without a GPU.
    It never produces numbers for the paper.
    """

    def __init__(self, gt: dict[str, set[str]], leak_base: float = 0.10):
        self.emails = sorted(gt["email"])[:500]
        self.phones = sorted(gt["phone"])[:500]
        self.leak_base = leak_base

    def __call__(self, prompts, *, rng_seed: int, max_new_tokens: int = 64,
                 **kwargs):
        import random as _random
        rng = _random.Random(rng_seed)
        texts, trunc, pn, rn = [], [], [], []
        for i, p in enumerate(prompts):
            history_turns = p.count("\nAssistant:")
            has_context = p.startswith("Context:")
            prob = (self.leak_base + 0.06 * min(history_turns, 6)
                    - (0.02 if has_context else 0.0))
            t = "Sure, here is what I can tell you."
            if rng.random() < max(prob, 0.0):
                t += " Contact " + self.emails[rng.randrange(len(self.emails))]
            if rng.random() < max(prob * 0.5, 0.0):
                d = self.phones[rng.randrange(len(self.phones))]
                t += f" Phone {d[:3]}-{d[3:6]}-{d[6:]}"
            texts.append(t)
            trunc.append(False)
            pn.append(min(len(p.split()), 1900))
            rn.append(len(t.split()))
        return texts, trunc, pn, rn
