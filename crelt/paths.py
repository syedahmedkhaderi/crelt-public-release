"""All filesystem paths. Single source of truth.

Every default is relative to the repository root. Three environment variables
move the large local trees elsewhere:

    CRELT_DATA        raw datasets (Enron maildir, WikiText-103), default data/raw/
    CRELT_ARTIFACTS   ground truth, prefix pools, embeddings, default artifacts/
    CRELT_RUNS        per-arm run folders, default runs/
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _root(env: str, default: Path) -> Path:
    value = os.environ.get(env)
    return Path(value).resolve() if value else default


# Read-only inputs.
DATA = _root("CRELT_DATA", PROJECT_ROOT / "data" / "raw")
ENRON_ROOT = DATA / "enron-mail"
WIKITEXT = DATA / "wikitext-103" / "wiki.train.tokens"

# Local, gitignored trees.
ARTIFACTS = _root("CRELT_ARTIFACTS", PROJECT_ROOT / "artifacts")
EMBED_CACHE = ARTIFACTS / "embed_cache"
RUNS = _root("CRELT_RUNS", PROJECT_ROOT / "runs")
LOGS = PROJECT_ROOT / "logs"
ENV_DIR = LOGS / "env"

# Committed configuration and results.
CONFIGS = PROJECT_ROOT / "crelt" / "configs"
RESULTS = PROJECT_ROOT / "results"

ARTIFACT_MANIFEST = ARTIFACTS / "artifact_manifest.json"
S3_DECISION_RULE = CONFIGS / "experiment_c_decision_rule.json"
PLACEMENT_FILE = CONFIGS / "arm_placement.json"
# Measured GPU memory per model and the KV-cache budget derived from it.
MEMORY_CALIBRATION = CONFIGS / "memory_calibration.json"

# Raw identity addresses live here at mode 0600 and are never read by the
# analysis layer.
IDENTITY_SECRET = ARTIFACTS / "identity_targets_raw.json"


def arm_dir(model_key: str, base_seed: int, arm_name: str) -> Path:
    return RUNS / model_key / str(base_seed) / arm_name


def ensure_writable_tree() -> None:
    for d in (ARTIFACTS, EMBED_CACHE, RUNS, ENV_DIR, LOGS):
        d.mkdir(parents=True, exist_ok=True)
