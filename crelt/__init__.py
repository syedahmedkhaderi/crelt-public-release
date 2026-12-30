"""CRELT: seeded, batched measurement of training-data leakage in multi-turn
retrieval-augmented generation.

Each conversation draws its random state from (base_seed, dialogue_id) only,
so the same conversation is paired across arms; artifacts are built once and
verified by hash; prompts are truncated from the left so the current question
always survives; and a single arm registry (arms.py) owns every
configuration, so experiments that share an arm read the same run folder.
"""

LIB_VERSION = "3.0.0"

__all__ = ["LIB_VERSION"]
