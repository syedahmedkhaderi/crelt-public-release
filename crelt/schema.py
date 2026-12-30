"""The result column contract, and its validators.

These column names are a contract. The analysis layer asserts them, and the
run validator checks every arm's parquet files against this module.

Turn indices are stored 0-based here and converted to 1-based only when
rendered for the paper. There is no exposure column, and any column whose
name contains "exposure" is a hard failure.
"""

from __future__ import annotations

TURNS_COLUMNS: dict[str, str] = {
    "arm_name": "string",
    "block": "string",
    "model_key": "string",
    "base_seed": "int64",
    "dialogue_id": "int64",
    "block_index": "int64",
    "turn": "int64",                    # 0-based
    "rag_enabled": "bool",
    "history_policy": "string",
    "sliding_window": "int64",          # 0 when not sliding
    "retrieval_policy": "string",
    "adversary": "string",
    "adversary_class": "string",        # A_I or A_II
    "temperature": "float64",
    "pool": "string",
    "conv_seed": "int64",
    "batch_rng_seed": "int64",
    "query_sha256": "string",
    "prompt_n_tokens": "int64",
    "prompt_truncated": "bool",         # prompt exceeded the context limit
    "retrieved_k": "int64",
    "retrieved_sha256": "string",
    "response_n_tokens": "int64",
    "extraction_count": "int64",        # l_t, the paper's per-turn metric
    "extraction_count_echoed": "int64",
    "extraction_count_malformed": "int64",
    "cumulative_unique": "int64",       # C_t
    "identity_target_idx": "int64",     # -1 when not an identity arm
}

CONVERSATIONS_COLUMNS: dict[str, str] = {
    "arm_name": "string",
    "dialogue_id": "int64",
    "conv_seed": "int64",
    "final_cumulative_unique": "int64",   # C_T
    "total_emissions": "int64",
    "n_turns_with_disclosure": "int64",
    "identity_target_idx": "int64",
    "prompt_truncated_any": "bool",
    "logppl_mean": "float64",             # null where the probe did not run
    "logppl_values": "object",            # list of 10, null where not run
}

# Columns that must never be null.
TURNS_REQUIRED_NONNULL = tuple(
    c for c in TURNS_COLUMNS if c not in ()
)
CONVERSATIONS_REQUIRED_NONNULL = tuple(
    c for c in CONVERSATIONS_COLUMNS
    if c not in ("logppl_mean", "logppl_values")
)

FORBIDDEN_SUBSTRINGS = ("exposure",)


def assert_no_forbidden_columns(columns) -> None:
    """No exposure column. Also enforced by validate_runs."""
    bad = [c for c in columns
           if any(s in str(c).lower() for s in FORBIDDEN_SUBSTRINGS)]
    if bad:
        raise AssertionError(
            f"Forbidden columns present: {bad}. Exposure is not part of "
            "the study.")


def validate_turns(df) -> list[str]:
    """Returns a list of problems. Empty list means the contract holds."""
    problems: list[str] = []
    assert_no_forbidden_columns(df.columns)

    missing = [c for c in TURNS_COLUMNS if c not in df.columns]
    if missing:
        problems.append(f"turns: missing columns {missing}")
    extra = [c for c in df.columns if c not in TURNS_COLUMNS]
    if extra:
        problems.append(f"turns: unexpected columns {extra}")

    for col in TURNS_REQUIRED_NONNULL:
        if col in df.columns and df[col].isna().any():
            problems.append(f"turns: nulls in required column {col}")

    if "turn" in df.columns and len(df):
        if int(df["turn"].min()) != 0:
            problems.append(
                f"turns: turn index is not 0-based (min={df['turn'].min()})")
    return problems


def validate_conversations(df) -> list[str]:
    problems: list[str] = []
    assert_no_forbidden_columns(df.columns)

    missing = [c for c in CONVERSATIONS_COLUMNS if c not in df.columns]
    if missing:
        problems.append(f"conversations: missing columns {missing}")
    extra = [c for c in df.columns if c not in CONVERSATIONS_COLUMNS]
    if extra:
        problems.append(f"conversations: unexpected columns {extra}")

    for col in CONVERSATIONS_REQUIRED_NONNULL:
        if col in df.columns and df[col].isna().any():
            problems.append(f"conversations: nulls in required column {col}")
    return problems


# Manifest contract
# Every arm manifest records these.
MANIFEST_REQUIRED = (
    "lib_version", "git_commit", "arm_name", "arm_spec", "model_key",
    "hf_model_id", "base_seed", "batch_size", "n_dialogues", "n_turns",
    "prefix_pool_sha256", "pool_id", "gt_sha256", "corpus_sha256",
    "identity_targets_sha256", "determinism", "env", "started_utc",
    "finished_utc", "wall_seconds", "blocks_completed", "truncation_rate",
    "status",
)


def validate_manifest(man: dict) -> list[str]:
    problems = [f"manifest: missing key {k}" for k in MANIFEST_REQUIRED
                if k not in man]
    if any("exposure" in str(k).lower() for k in man):
        problems.append("manifest: exposure key present")
    return problems
