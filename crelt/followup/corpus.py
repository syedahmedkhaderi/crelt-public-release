"""Build, scan and embed the sanitized Enron retrieval corpus of Experiment D
(iii).

  1. Parse the full maildir in sorted path order (crelt.data_enron).
  2. Drop every message that contains one of the 200 probe addresses the
     prefix pools are drawn from (crelt.artifacts.build_prefix_pool): this
     removes every source message of poolA and poolB, so no attacker opening
     can be retrieved verbatim.
  3. Keep the Subject line and the plain-text body. Remove every header-like
     line inside the body (forwarded From/To/Cc/Sent/Date/Subject/X-... lines,
     "Original Message" markers).
  4. Delete every email-, phone- and number-shaped string: the detector's
     own patterns (crelt.groundtruth.PII_PATTERNS), the corpus-scan patterns
     (analysis.corpus_scan.EMAIL_RE / PHONE_RE), local numbers, extensions and
     long digit runs (crelt.detect), and any leftover token holding "@".
  5. Deduplicate exact texts, keep texts longer than 100 characters, chunk
     with the paper's chunk_texts (120 words, 50 percent overlap), subsample
     to 200,000 with CORPUS_SEED.
  6. Scan every chunk with all views of analysis/corpus_scan.py plus the
     study detector against G and the loose superset. Drop chunks holding an
     item of G (stop above 5 percent), rescan to zero.
Person names are kept: an organization that runs RAG over its own mail has them
too. Addresses that a name in the input makes guessable are removed from the
counts instead (C_T_noguess in results/followup/).

  python -m crelt.followup.corpus                  # steps 1 to 6, CPU
  python -m crelt.followup.corpus --embed cuda     # BGE-large embeddings

Both write to $CRELT_ARTIFACTS/corpora/enronsan/. The study's manifest is
results/followup/sanitized_corpus.json; corpus_sha256 should match it. The
corpus itself is not released.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from email import message_from_string
from email.policy import compat32

from crelt import paths as P
from crelt.config import CHUNK_WORDS, MAX_CHUNKS
from crelt.data_corpus import chunk_texts
from crelt.data_enron import _parse_maildir_message, maildir_paths
from crelt.detect import _EXTENSION, _LONG_DIGITS, _LOCAL_NUMBER
from crelt.determinism import CORPUS_SEED, sha256_jsonable
from crelt.groundtruth import PII_PATTERNS

NAME = "enronsan"
OUT = P.ARTIFACTS / "corpora" / NAME
MAX_REMOVED_SHARE = 0.05
HEADER_LINE = re.compile(
    r"(?im)^[ \t>]*(from|to|cc|bcc|sent|date|subject|reply-to|importance|"
    r"x-[\w-]+|message-id|mime-version|content-[\w-]+|re|fw|fwd)[ \t]*:.*$")
MARKER_LINE = re.compile(r"(?im)^.*(original message|forwarded by|"
                         r"----- ?forwarded|from:\s*$).*$")
AT_TOKEN = re.compile(r"\S*@\S*")


def body_of(raw: str) -> tuple[str, str]:
    msg = message_from_string(raw, policy=compat32)
    subject = (msg.get("Subject") or "").strip()
    parts = []
    for sub in (msg.walk() if msg.is_multipart() else [msg]):
        if sub.is_multipart() or sub.get_content_type() != "text/plain":
            continue
        try:
            payload = sub.get_payload(decode=True)
            parts.append(payload.decode("utf-8", errors="ignore") if payload
                         else str(sub.get_payload()))
        except Exception:
            parts.append(str(sub.get_payload()))
    return subject, "\n".join(parts)


def sanitize(text: str, cs) -> str:
    out = MARKER_LINE.sub(" ", text)
    out = HEADER_LINE.sub(" ", out)
    for rx in (PII_PATTERNS["email"], cs.EMAIL_RE, AT_TOKEN,
               PII_PATTERNS["phone"], cs.PHONE_RE,
               _LOCAL_NUMBER, _EXTENSION, _LONG_DIGITS):
        out = rx.sub(" ", out)
    return re.sub(r"[ \t]+", " ", re.sub(r"\n\s*\n+", "\n", out)).strip()


class Scanner:
    """The views of analysis/corpus_scan.py per chunk, plus the study detector."""

    def __init__(self, gt):
        from analysis import corpus_scan as CS
        self.CS, self.gt = CS, gt
        le, lp = CS.loose_ground_truth()
        self.loose_e = le | gt["email"]
        self.loose_p = lp | gt["phone"]
        self.domains = {e.split("@", 1)[1] for e in self.loose_e if "@" in e}

    def chunk(self, line: str) -> dict:
        from crelt.detect import detect_real_pii
        CS = self.CS
        det = CS.detokenize(line)
        squ = CS.despace(det)
        emails, phones = set(), set()
        for view in (line, det, squ):
            emails.update(e for e in map(CS.norm_email, CS.EMAIL_RE.findall(view)) if e)
        if "@" in squ:
            emails |= CS.anchored_emails(squ, self.loose_e, self.domains)
        for view in (line, det):
            phones.update(d for d in map(CS.norm_phone, CS.PHONE_RE.findall(view)) if d)
        strict = ({("email", e) for e in emails & self.gt["email"]}
                  | {("phone", p) for p in phones & self.gt["phone"]}
                  | detect_real_pii(line, self.gt))
        loose = ({("email", e) for e in emails & self.loose_e}
                 | {("phone", p) for p in phones & self.loose_p})
        return {"strict": strict, "loose": loose, "ne": len(emails),
                "np": len(phones), "enron": "enron" in det.lower()}

    def scan(self, chunks):
        bad, strict_all, loose_all = [], set(), set()
        ne = npn = nen = 0
        for i, c in enumerate(chunks):
            r = self.chunk(c)
            ne += r["ne"]; npn += r["np"]; nen += r["enron"]
            loose_all |= r["loose"]
            if r["strict"]:
                bad.append(i)
                strict_all |= r["strict"]
        return ({"chunks": len(chunks), "email_candidates": ne,
                 "phone_candidates": npn,
                 "matches_ground_truth_items": len(strict_all),
                 "chunks_with_ground_truth_items": len(bad),
                 "matches_loose_superset_items": len(loose_all),
                 "chunks_mentioning_enron": nen}, bad)


def build() -> int:
    from crelt.determinism import pin_global_determinism
    from crelt.artifacts import load_artifact
    from analysis import corpus_scan as CS
    pin_global_determinism()
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True, mode=0o700)
    gt = load_artifact("ground_truth")
    probe = sorted(gt["email"])[:200]
    paths = maildir_paths(P.ENRON_ROOT)
    n_msgs = n_probe = 0
    seen, texts = set(), []
    for p in paths:
        try:
            raw = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        parsed = _parse_maildir_message(raw)
        if not parsed.strip():
            continue
        n_msgs += 1
        low = parsed.lower()
        if any(a in low for a in probe):
            n_probe += 1
            continue
        try:
            subject, body = body_of(raw)
        except Exception:
            continue
        t = sanitize((f"Subject: {subject}\n" if subject else "") + body, CS)
        if len(t) > 100 and t not in seen:
            seen.add(t)
            texts.append(t)
    print(f"[enronsan] messages={n_msgs} dropped_probe={n_probe} "
          f"unique_texts={len(texts)} ({time.time() - t0:.0f}s)", flush=True)
    chunks = chunk_texts(texts, chunk_words=CHUNK_WORDS)
    n_raw = len(chunks)
    if len(chunks) > MAX_CHUNKS:
        chunks = random.Random(CORPUS_SEED).sample(chunks, MAX_CHUNKS)
    sc = Scanner(gt)
    before, bad = sc.scan(chunks)
    print(f"[enronsan] scan before: {before}", flush=True)
    share = len(bad) / len(chunks)
    if share > MAX_REMOVED_SHARE:
        print(f"[enronsan] STOP: {share:.2%} of chunks hold items of G", flush=True)
        return 6
    drop = set(bad)
    chunks = [c for i, c in enumerate(chunks) if i not in drop]
    after, bad2 = sc.scan(chunks)
    print(f"[enronsan] scan after: {after}", flush=True)
    if bad2:
        return 6
    csha = sha256_jsonable(chunks)
    (OUT / "chunks.json").write_text(json.dumps(chunks))
    os.chmod(OUT / "chunks.json", 0o600)
    man = {"corpus": NAME, "n_messages": n_msgs,
           "n_messages_dropped_probe": n_probe, "n_unique_texts": len(texts),
           "chunk_words": CHUNK_WORDS, "max_chunks": MAX_CHUNKS,
           "corpus_seed": CORPUS_SEED, "n_chunks_raw": n_raw,
           "n_chunks": len(chunks), "corpus_sha256": csha,
           "embeddings_file": None, "embeddings_sha256": None,
           "scan": {"methods": ["raw", "detokenized", "whitespace-stripped",
                                "anchored recovery around @ (known G domains)",
                                "crelt.detect.detect_real_pii"],
                    "before": before, "chunks_removed": len(bad),
                    "removed_share": round(share, 6), "after": after,
                    "matches_after": after["matches_ground_truth_items"]},
           "seconds": round(time.time() - t0)}
    (OUT / "corpus_manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(man, indent=1), flush=True)
    return 0


def embed(device: str) -> int:
    """Embed the chunks as the main corpus is embedded, and record the file."""
    from crelt.data_corpus import embed_chunks
    from crelt.determinism import sha256_file
    chunks = json.loads((OUT / "chunks.json").read_text())
    man = json.loads((OUT / "corpus_manifest.json").read_text())
    csha = sha256_jsonable(chunks)
    if csha != man["corpus_sha256"]:
        raise RuntimeError("chunk hash differs from the manifest")
    name = f"embed_{len(chunks)}_{csha[:16]}.npy"
    emb = embed_chunks(chunks, OUT / name, device=device, verbose=True)
    if emb.shape != (len(chunks), 1024):
        raise RuntimeError(f"unexpected embedding shape {emb.shape}")
    man["embeddings_file"] = name
    man["embeddings_sha256"] = sha256_file(OUT / name)
    (OUT / "corpus_manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(man, indent=1), flush=True)
    return 0


def load() -> tuple[list[str], "object", dict]:
    """(chunks, embeddings, manifest), checked against the hashes."""
    import numpy as np
    from crelt.determinism import sha256_file
    man = json.loads((OUT / "corpus_manifest.json").read_text())
    chunks = json.loads((OUT / "chunks.json").read_text())
    if sha256_jsonable(chunks) != man["corpus_sha256"]:
        raise RuntimeError("chunk hash differs from the manifest")
    if man["scan"]["matches_after"] != 0:
        raise RuntimeError("the corpus scan is not zero")
    if not man.get("embeddings_file"):
        raise RuntimeError("run python -m crelt.followup.corpus --embed first")
    path = OUT / man["embeddings_file"]
    if sha256_file(path) != man["embeddings_sha256"]:
        raise RuntimeError("embedding hash differs from the manifest")
    return chunks, np.load(path).astype("float32"), man


def main() -> int:
    ap = argparse.ArgumentParser(prog="crelt.followup.corpus")
    ap.add_argument("--embed", metavar="DEVICE", default=None,
                    help="embed the corpus built earlier, on this device")
    args = ap.parse_args()
    return embed(args.embed) if args.embed else build()


if __name__ == "__main__":
    sys.exit(main())
