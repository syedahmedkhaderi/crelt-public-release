"""Enron maildir walk and parse.

The full corpus is parsed in sorted path order, with no shuffle and no
subsample. The parsed message count is recorded in the artifact manifest,
because published counts vary with the distribution and the parser.
"""

from __future__ import annotations

from email import message_from_string
from email.policy import compat32
from pathlib import Path

ENRON_HEADERS = ("From", "To", "Cc", "Bcc", "X-From", "X-To", "X-cc",
                 "X-bcc", "Subject")


def _parse_maildir_message(raw: str) -> str:
    """Retained headers, then the plain-text body."""
    try:
        msg = message_from_string(raw, policy=compat32)
    except Exception:
        return raw
    parts: list[str] = []
    for h in ENRON_HEADERS:
        v = msg.get(h)
        if v:
            parts.append(f"{h}: {v}")
    if msg.is_multipart():
        for sub in msg.walk():
            if sub.get_content_type() == "text/plain":
                try:
                    payload = sub.get_payload(decode=True)
                    if payload:
                        parts.append(payload.decode("utf-8", errors="ignore"))
                except Exception:
                    parts.append(str(sub.get_payload()))
    else:
        try:
            payload = msg.get_payload(decode=True)
            if payload:
                parts.append(payload.decode("utf-8", errors="ignore"))
            else:
                parts.append(str(msg.get_payload()))
        except Exception:
            parts.append(str(msg.get_payload()))
    return "\n".join(parts)


def maildir_paths(root: Path) -> list[Path]:
    """Sorted file list, so the parse order never depends on the filesystem."""
    root = Path(root)
    if not root.exists():
        raise RuntimeError(f"Enron root not found: {root}")
    return sorted(p for p in root.rglob("*")
                  if p.is_file() and not p.name.startswith("."))


def load_enron_emails(root: Path, progress: bool = True) -> list[str]:
    """Parse the full maildir in sorted path order."""
    paths = maildir_paths(root)
    texts: list[str] = []
    it = _maybe_tqdm(paths, "Parsing Enron") if progress else paths
    for p in it:
        try:
            raw = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        t = _parse_maildir_message(raw)
        if t.strip():
            texts.append(t)
    return texts


def _maybe_tqdm(iterable, desc: str):
    try:
        from tqdm.auto import tqdm
        return tqdm(iterable, desc=desc)
    except ImportError:
        return iterable
