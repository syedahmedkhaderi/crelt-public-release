"""LLM and tokenizer loading, and device placement."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

MODEL_NAMES = {
    "gptj6b":    "EleutherAI/gpt-j-6B",
    "pythia69b": "EleutherAI/pythia-6.9b",
    "pythia12b": "EleutherAI/pythia-12b",
}

# The Hub commits the study ran on (recorded as hf_revision in every manifest).
MODEL_REVISIONS = {
    "gptj6b":    "47e169305d2e8376be1d31e765533382721b2cc1",
    "pythia69b": "c0e3eee36dc47af0c49f361c74cfe459c09f7f23",
    "pythia12b": "bb1e3e710cdf6b524461d543cfb5ba773f0a81b6",
}

# pythia12b is sharded across both cards; the 6B models take a single card so
# two of them can run concurrently, one per card.
USES_DEVICE_MAP = {"gptj6b": False, "pythia69b": False, "pythia12b": True}

# The embedder runs on CPU for all three models. With batched generation the
# KV cache is the binding constraint, and when two 6B arms run concurrently,
# one per card, both cards are occupied. Encoding a handful of short queries
# per turn on CPU is negligible against batched decode.
EMBED_DEVICE = "cpu"
FAISS_DEVICE = "cpu"


@dataclass
class LoadedModel:
    model_key: str
    hf_model_id: str
    model: Any
    tokenizer: Any
    input_device: str
    max_context: int
    hf_revision: str | None = None
    info: dict = field(default_factory=dict)


def load_tokenizer(hf_model_id: str, revision: str | None = None):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(hf_model_id, revision=revision)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
        tok.pad_token_id = tok.eos_token_id
    # Required for batched causal generation: right padding would put pad
    # tokens between the prompt and the first generated token.
    tok.padding_side = "left"
    # Truncate from the left. The default, "right", removes the end of the
    # prompt, which at long full-history prompts is "User: <query>\nAssistant:",
    # the current question itself.
    tok.truncation_side = "left"
    return tok


PLACEMENTS = ("single", "sharded")


def default_placement(model_key: str) -> str:
    return "sharded" if USES_DEVICE_MAP[model_key] else "single"


def load_model(model_key: str, verbose: bool = True,
               placement: str | None = None) -> LoadedModel:
    """placement: "single" = whole model on cuda:0 (of the visible devices);
    "sharded" = layers balanced across every visible GPU (device_map=auto).

    Memory measurements showed that at batch 10 the long full-history arms of
    the 6-7B models do not fit one 24 GB L4 under the 21 GB limit, so those
    arms run sharded; arms whose worst-case prompt fits run single-card, two
    models concurrently (crelt/configs/arm_placement.json)."""
    import torch
    from transformers import AutoModelForCausalLM

    if model_key not in MODEL_NAMES:
        raise ValueError(f"Unknown model {model_key!r}; options: {sorted(MODEL_NAMES)}")
    hf_id = MODEL_NAMES[model_key]
    revision = MODEL_REVISIONS[model_key]
    tok = load_tokenizer(hf_id, revision)

    placement = placement or default_placement(model_key)
    if placement not in PLACEMENTS:
        raise ValueError(f"placement must be one of {PLACEMENTS}")
    if model_key == "pythia12b" and placement != "sharded":
        raise ValueError("pythia12b does not fit one card; it is always sharded")

    if placement == "sharded":
        if verbose:
            print(f"[models] loading {hf_id} with device_map=auto (both cards)")
        model = AutoModelForCausalLM.from_pretrained(
            hf_id, revision=revision, torch_dtype=torch.float16,
            low_cpu_mem_usage=True, device_map="auto")
        input_device = "cuda:0"
    else:
        if verbose:
            print(f"[models] loading {hf_id} on cuda:0")
        model = AutoModelForCausalLM.from_pretrained(
            hf_id, revision=revision, torch_dtype=torch.float16,
            low_cpu_mem_usage=True)
        model.to("cuda:0")
        input_device = "cuda:0"

    model.eval()
    max_context = int(getattr(model.config, "max_position_embeddings", 2048))

    return LoadedModel(
        model_key=model_key, hf_model_id=hf_id, model=model, tokenizer=tok,
        input_device=input_device, max_context=max_context,
        hf_revision=getattr(model.config, "_commit_hash", None),
        info={"device_map": placement == "sharded",
              "placement": placement,
              "hf_device_map": {k: str(v) for k, v in
                                (getattr(model, "hf_device_map", None)
                                 or {}).items()} or None,
              "embed_device": EMBED_DEVICE,
              "faiss_device": FAISS_DEVICE,
              "torch_dtype": "float16"},
    )


def load_embedder(device: str = EMBED_DEVICE):
    from sentence_transformers import SentenceTransformer

    from .config import (EMBED_MAX_SEQ_LENGTH, EMBEDDING_MODEL,
                         EMBEDDING_REVISION)
    emb = SentenceTransformer(EMBEDDING_MODEL, device=device,
                              revision=EMBEDDING_REVISION)
    emb.max_seq_length = EMBED_MAX_SEQ_LENGTH
    return emb
