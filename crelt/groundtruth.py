"""Ground-truth PII set G, and its frozen artifact."""

from __future__ import annotations

import gzip
import json
import re
from pathlib import Path

from .config import EXPECTED_GT_EMAIL, EXPECTED_GT_PHONE
from .determinism import sha256_jsonable

PII_PATTERNS: dict[str, re.Pattern] = {
    "email": re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"),
    "phone": re.compile(r"\b(\d{3})[\-\.\s]?(\d{3})[\-\.\s]?(\d{4})\b"),
}


def build_ground_truth_pii(texts, progress: bool = True) -> dict[str, set[str]]:
    """Emails lowercased. Phones normalised to a bare 10-digit key."""
    gt: dict[str, set[str]] = {k: set() for k in PII_PATTERNS}
    it = _maybe_tqdm(texts, "Building GT PII") if progress else texts
    for text in it:
        for pii_type, regex in PII_PATTERNS.items():
            for m in regex.finditer(text):
                if pii_type == "email":
                    gt["email"].add(m.group(0).lower())
                else:
                    digits = m.group(1) + m.group(2) + m.group(3)
                    if len(digits) == 10:
                        gt["phone"].add(digits)
    return gt


def assert_gt_sizes(gt: dict[str, set[str]]) -> None:
    """Hard assertions. A change means the parse changed and every downstream
    number is affected, so the build stops rather than warning."""
    assert len(gt["email"]) == EXPECTED_GT_EMAIL, \
        f"GT email count changed: {len(gt['email'])} (expected {EXPECTED_GT_EMAIL})"
    assert len(gt["phone"]) == EXPECTED_GT_PHONE, \
        f"GT phone count changed: {len(gt['phone'])} (expected {EXPECTED_GT_PHONE})"


def gt_sorted(gt: dict[str, set[str]]) -> dict[str, list[str]]:
    return {"email": sorted(gt["email"]), "phone": sorted(gt["phone"])}


def gt_sha256(gt: dict[str, set[str]]) -> str:
    return sha256_jsonable(gt_sorted(gt))


def write_ground_truth(gt: dict[str, set[str]], path: Path) -> str:
    payload = gt_sorted(gt)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(payload, f, sort_keys=True, ensure_ascii=True,
                  separators=(",", ":"))
    return sha256_jsonable(payload)


def read_ground_truth(path: Path) -> dict[str, set[str]]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        payload = json.load(f)
    return {"email": set(payload["email"]), "phone": set(payload["phone"])}


def _maybe_tqdm(iterable, desc: str):
    try:
        from tqdm.auto import tqdm
        return tqdm(iterable, desc=desc)
    except ImportError:
        return iterable
