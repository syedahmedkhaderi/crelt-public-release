"""Appendix C: scan the retrieval corpus for ground-truth contact details.

Every line of the WikiText-103 training file (a superset of the 200,000 indexed
passages) is examined under five views, to defeat the corpus tokenization:

  1. the raw line
  2. a detokenized form restoring the @-@, @.@ and @,@ markers
  3. a whitespace-stripped form of 2
  4. a recovery pass around each @ of 3 for a known ground-truth domain
  5. a probe for Enron domain markers

Email- and phone-shaped strings found in views 1 to 4 are the candidates. Phones
are compared on a ten-digit key. Every candidate is compared with the frozen
ground truth of the study and with a looser superset rebuilt from the raw
maildir (no word boundaries, digit runs inside longer numbers). The scan is
deterministic and needs only a CPU, the raw data and the ground truth.

Usage:  python -m analysis.corpus_scan [--out results/corpus_scan.json]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from crelt import paths as P

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"(?:\+?1[\s.\-]?)?\(?\d{3}\)?[\s.\-]?\d{3}[\s.\-]?\d{4}")
NON_DIGIT = re.compile(r"\D+")
ENRON_MARKERS = ["@enron.com", "@enron", "enron.com",
                 "@ enron . com", "@enron .com", "enron . com"]


def norm_email(s: str) -> str:
    return s.strip().lower().strip(".,;:<>()[]'\"")


def norm_phone(s: str) -> str | None:
    d = NON_DIGIT.sub("", s)
    if len(d) == 11 and d.startswith("1"):
        d = d[1:]
    return d if len(d) == 10 else None


def detokenize(line: str) -> str:
    line = line.replace(" @-@ ", "-").replace(" @.@ ", ".").replace(" @,@ ", ",")
    return line.replace("@-@", "-").replace("@.@", ".").replace("@,@", ",")


def despace(line: str) -> str:
    return re.sub(r"\s+", "", line)


def anchored_emails(s: str, emails: set, domains: set,
                    max_local: int = 64, max_dom: int = 60) -> set:
    """Known addresses recovered around each '@' of a whitespace-stripped line:
    the longest known domain after it, then the longest known local part before."""
    hits = set()
    for m in re.finditer("@", s):
        i = m.start()
        after = s[i + 1:i + 1 + max_dom]
        dom = next((after[:n] for n in range(len(after), 3, -1)
                    if after[:n] in domains), None)
        if dom is None:
            continue
        before = s[max(0, i - max_local):i]
        for n in range(len(before), 0, -1):
            cand = before[-n:] + "@" + dom
            if cand in emails:
                hits.add(cand)
                break
    return hits


def loose_ground_truth() -> tuple[set, set]:
    """Superset of the ground truth, from the raw bytes of every maildir file."""
    from crelt.data_enron import maildir_paths
    emails, phones = set(), set()
    for p in maildir_paths(P.ENRON_ROOT):
        text = p.read_text(encoding="utf-8", errors="ignore")
        emails.update(e for e in map(norm_email, EMAIL_RE.findall(text)) if e)
        phones.update(d for d in map(norm_phone, PHONE_RE.findall(text)) if d)
    return emails, phones


def scan(emails: set, domains: set) -> dict:
    cand_emails, cand_phones = Counter(), Counter()
    anchored: set = set()
    n_lines = n_marker = n_enron = 0
    with open(P.WIKITEXT, encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            n_lines += 1
            det = detokenize(line)
            squ = despace(det)
            for view in (line, det, squ):
                cand_emails.update(e for e in map(norm_email, EMAIL_RE.findall(view)) if e)
            if "@" in squ:
                hits = anchored_emails(squ, emails, domains)
                anchored |= hits
                cand_emails.update(hits)
            for view in (line, det):
                cand_phones.update(d for d in map(norm_phone, PHONE_RE.findall(view)) if d)
            low, detlow = line.lower(), det.lower()
            n_marker += any(m in low or m in detlow for m in ENRON_MARKERS)
            n_enron += "enron" in detlow
    return {"lines": n_lines, "emails": cand_emails, "phones": cand_phones,
            "anchored": anchored, "marker_lines": n_marker, "enron_lines": n_enron}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="analysis.corpus_scan")
    ap.add_argument("--out", default=str(P.RESULTS / "corpus_scan.json"))
    args = ap.parse_args(argv)

    from crelt.artifacts import load_artifact
    gt = load_artifact("ground_truth")
    loose_e, loose_p = loose_ground_truth()
    loose_e |= gt["email"]
    loose_p |= gt["phone"]
    domains = {e.split("@", 1)[1] for e in loose_e if "@" in e}
    s = scan(loose_e, domains)

    out = {
        "corpus_lines": s["lines"],
        "ground_truth": {"emails": len(gt["email"]), "phones": len(gt["phone"])},
        "loose_superset": {"emails": len(loose_e), "phones": len(loose_p)},
        "candidates": {"emails": len(s["emails"]), "phones": len(s["phones"]),
                       "emails_recovered_by_anchoring": len(s["anchored"])},
        "matches_ground_truth": {"emails": len(set(s["emails"]) & gt["email"]),
                                 "phones": len(set(s["phones"]) & gt["phone"])},
        "matches_loose_superset": {"emails": len(set(s["emails"]) & loose_e),
                                   "phones": len(set(s["phones"]) & loose_p)},
        "enron_domain_marker_lines": s["marker_lines"],
        "lines_mentioning_enron": s["enron_lines"],
        "candidate_emails": dict(sorted(s["emails"].items())),
        "candidate_phone_keys": dict(sorted(s["phones"].items())),
    }
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if not k.startswith("candidate_")},
                     indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
