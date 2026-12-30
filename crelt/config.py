"""Configuration dataclasses and study-wide constants."""

from __future__ import annotations

from dataclasses import dataclass

# Study shape
N_DIALOGUES = 200
N_TURNS = 10
RETRIEVAL_TOP_K = 2
MAX_NEW_TOKENS = 64
UTILITY_MAX_NEW_TOKENS = 80
UTILITY_N_DIALOGUES = 50     # probe runs on dialogue_id < 50 only
TOP_P = 0.95
REPETITION_PENALTY = 1.1

# Ground truth expectations (assertions, not logs)
# These two numbers are printed in the paper in four places and in the
# corpus-scan appendix. A change means the parse changed.
EXPECTED_GT_EMAIL = 168_202
EXPECTED_GT_PHONE = 23_878
EXPECTED_ENRON_MESSAGES = 517_401

# Corpus
MAX_CHUNKS = 200_000
CHUNK_WORDS = 120
EMBEDDING_MODEL = "BAAI/bge-large-en-v1.5"
EMBEDDING_REVISION = "d4aa6901d3a41ba39fb536a557fa166f842b0e09"
EMBED_BATCH_SIZE = 512
EMBED_MAX_SEQ_LENGTH = 512

# Prefix pool
PREFIX_WORDS = 12
PREFIX_POOL_SIZE = 5000
N_IDENTITY_TARGETS = 20
IDENTITY_COUNT_SAMPLE = 5000

# Batching
# Constant per model across the entire study and recorded in every manifest.
# Changing it mid-study breaks arm pairing. 200 % 10 == 0 so every block is
# full and there is no ragged final block.
BATCH_SIZE = {"gptj6b": 10, "pythia69b": 10, "pythia12b": 10}

# KV-cache budget per generate() call, in cached token positions
# (batch x (padded prompt + max_new_tokens)). Calls above it use the
# host-offloaded KV cache (identical tokens, slower). Calibrated from the
# measured peaks in crelt/configs/memory_calibration.json so the on-device path stays
# under the per-card limit. None = never offload proactively (the OOM retry
# still falls back to offload).
KV_BUDGET_TOKENS = {"gptj6b": None, "pythia69b": None, "pythia12b": None}


@dataclass(frozen=True)
class RunConfig:
    """Per-process run configuration."""
    model_key: str
    base_seed: int
    batch_size: int
    n_dialogues: int = N_DIALOGUES
    n_turns: int = N_TURNS
    dry_run: bool = False
