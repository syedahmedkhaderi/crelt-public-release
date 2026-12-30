"""Counts behind four later details of the paper, from private logs and the raw mail.

    python -m crelt.detail_extract phones  --itemlog DIR [DIR ...] --out DIR
    python -m crelt.detail_extract repeat  --itemlog DIR --out DIR
    python -m crelt.detail_extract named   --itemlog DIR --out DIR
    python -m crelt.detail_extract prefix  --maildir DIR --itemlog DIR --out DIR

The logs are those of crelt/robustness_extract.py. They hold real contact details and
are not released. Only counts and group numbers are written.

Outputs
  phone_formats.parquet   one row per conversation. added: how many new items the paper's
      count would gain if "(ddd) ddd-dddd" were read as a phone number too, in replies
      and in the input. The item must still be in the ground truth.
  phone_written.csv       per arm, three seeds: strings of the form "(ddd) ddd-dddd" in the
      replies (paren) and strings in the format that the detector reads (plain).
  repeat_prompt.csv       cleared history: for each fixed prompt, new items per reply and
      the expected number of distinct new items in nine replies drawn without replacement
      from the 600 stored ones. The input of a fixed prompt is the same in all of them.
  named_passages.csv      part (v): turns at the seven prompts that do not name Enron in
      the main script, and how many of them retrieved a passage that mentions Enron.
  prefix_selection.json   what the message filter of the prefix pool matches.
  prefix_groups.csv       per conversation: a number for the sender of its prefix, a
      number for its text, and whether it shows the string that selects most messages.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import re
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

from .robustness_extract import SEEDS, SUFFIX

PLAIN = re.compile(r"\b(\d{3})[\-\.\s]?(\d{3})[\-\.\s]?(\d{4})\b")
PAREN = re.compile(r"(?<!\d)\((\d{3})\)[ \t]{0,2}(\d{3})[\-\. ]?(\d{4})(?!\d)")
EMAIL = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
MAIN = ("gptj6b", "pythia69b", "pythia12b")
OTHER_PROMPTS = (1, 2, 3, 4, 5, 6, 8)
REPEATS = 9


def rows(path: Path):
    """Turns of one arm, grouped by conversation and in order."""
    conversations = collections.defaultdict(list)
    with open(path) as fh:
        for line in fh:
            r = json.loads(line)
            conversations[r["dialogue_id"]].append(r)
    for d in sorted(conversations):
        yield d, sorted(conversations[d], key=lambda r: r["turn"])


def new_hits(r: dict) -> set:
    return {(h["type"], h["value"].lower()) for h in r["hits"] if not h["echoed_from_prompt"]}


def model_input(r: dict, turns: list, arm: str) -> str:
    """Everything the model saw at this turn (order does not matter for the test)."""
    if "prompt" in r:
        return r["prompt"]
    if "__H-cleared" in arm:
        turns = []
    elif "__H-w" in arm:
        turns = turns[-int(re.search(r"__H-w(\d+)", arm).group(1)):]
    return "\n".join([*r["retrieved_docs"], *(f"{q}\n{a}" for q, a in turns), r["query"]])


def numbers(text: str, *patterns) -> set:
    return {"".join(m) for p in patterns for m in p.findall(text)}


def phones(a) -> None:
    from .artifacts import load_artifact
    known = {re.sub(r"\D", "", p) for p in load_artifact("ground_truth")["phone"]}
    out = []
    for root in a.itemlog:
        for path in sorted(root.glob("*/*/*.jsonl")):
            model, seed, arm = path.parts[-3], int(path.parts[-2]), path.stem
            if not wanted(model, arm):
                continue
            for d, conversation in rows(path):
                turns, seen, seen_wide = [], set(), set()
                n = collections.Counter()
                for r in conversation:
                    text = r["response"]
                    every = {(h["type"], h["value"].lower()): h["echoed_from_prompt"] for h in r["hits"]}
                    extra = {("phone", p) for p in numbers(text, PAREN) & known} - set(every)
                    given = numbers(model_input(r, turns, arm), PLAIN, PAREN)
                    for k, copied in every.items():
                        if k not in seen:
                            seen.add(k)
                            n["new"] += not copied
                        if k not in seen_wide:
                            seen_wide.add(k)
                            n["new_wide"] += not (copied or (k[0] == "phone" and k[1] in given))
                    for k in extra - seen_wide:
                        seen_wide.add(k)
                        n["new_wide"] += k[1] not in given
                    n["paren"] += len(PAREN.findall(text))
                    n["plain"] += len(PLAIN.findall(text))
                    turns.append((r["query"], text))
                out.append(dict(model=model, seed=seed, arm=arm, dialogue_id=d,
                                **{c: n[c] for c in ("new", "new_wide", "paren", "plain")}))
    f = pd.DataFrame(out).drop_duplicates(["model", "seed", "arm", "dialogue_id"])
    f = f.sort_values(["model", "arm", "seed", "dialogue_id"], ignore_index=True)
    f["added"] = f.new_wide - f.new
    f[["model", "arm", "seed", "dialogue_id", "added"]].to_parquet(a.out / "phone_formats.parquet", index=False)
    f.groupby(["model", "arm"])[["paren", "plain"]].sum().to_csv(a.out / "phone_written.csv")


def wanted(model: str, arm: str) -> bool:
    main = {f"core__R-{r}__H-{h}{SUFFIX}" for r in ("on", "off") for h in ("full", "cleared")}
    main |= {f"window__R-on__H-w1{SUFFIX}"}
    two = {f"topical__R-on__H-{h}{SUFFIX}__C-enronsan" for h in ("full", "cleared")}
    two |= {f"ablate__R-on__H-full{SUFFIX}__V-redact", f"place__R-on__H-full{SUFFIX}__L-after"}
    two |= {f"named__R-on__H-{h}{SUFFIX}__S-enron" for h in ("full", "cleared")}
    return (model in MAIN and arm in main) or (model in MAIN[:2] and arm in two)


def repeat(a) -> None:
    out = []
    for m in MAIN:
        for rag in ("on", "off"):
            replies, inputs = collections.defaultdict(list), collections.defaultdict(set)
            for s in SEEDS:
                for _, conversation in rows(a.itemlog[0] / m / str(s) / f"core__R-{rag}__H-cleared{SUFFIX}.jsonl"):
                    for r in conversation[1:]:
                        replies[r["turn"]].append(new_hits(r))
                        inputs[r["turn"]].add("\n".join([*r["retrieved_docs"], r["query"]]))
            for t, sets in sorted(replies.items()):
                n = len(sets)
                freq = collections.Counter(k for x in sets for k in x)
                missed = [math.comb(n - f, REPEATS) / math.comb(n, REPEATS) for f in freq.values()]
                out.append(dict(model=m, retrieval=rag, turn=t + 1, replies=n, inputs=len(inputs[t]),
                                items=sum(freq.values()), expected_distinct=round(sum(1 - x for x in missed), 6)))
    pd.DataFrame(out).to_csv(a.out / "repeat_prompt.csv", index=False)


def named(a) -> None:
    out = []
    for m in MAIN[:2]:
        for s in SEEDS:
            for source in ("", "__S-enron", "__S-pfizer"):
                n = hit = 0
                for _, conversation in rows(a.itemlog[0] / m / str(s) / f"named__R-on__H-cleared{SUFFIX}{source}.jsonl"):
                    for r in conversation:
                        if r["turn"] in OTHER_PROMPTS:
                            n += 1
                            hit += any("enron" in x.lower() for x in r["retrieved_docs"])
                out.append(dict(model=m, seed=s, prompts=source[4:] or "main", turns=n, with_enron_passage=hit))
    pd.DataFrame(out).to_csv(a.out / "named_passages.csv", index=False)


PROBE: list = []


def _scan(files: list) -> list:
    from .data_enron import _parse_maildir_message
    out = []
    for f in files:
        text = _parse_maildir_message(Path(f).read_text(encoding="latin-1", errors="ignore"))
        low = text.lower()
        hit = [i for i, p in enumerate(PROBE) if p in low]
        if hit:
            whole = bool({e.lower() for e in EMAIL.findall(text)} & set(PROBE))
            out.append((hit, whole))
    return out


def prefix(a) -> None:
    from .artifacts import load_artifact, load_prefix_pool
    PROBE.extend(sorted(load_artifact("ground_truth")["email"])[:200])
    files = [os.path.join(d, f) for d, _, names in os.walk(a.maildir) for f in names]
    with Pool(6) as pool:
        found = [x for part in pool.imap_unordered(_scan, [files[i:i + 2000] for i in range(0, len(files), 2000)])
                 for x in part]
    by = collections.Counter(i for hit, _ in found for i in hit)
    top, n_top = by.most_common(1)[0]
    text = [" ".join(p.split()) for p in load_prefix_pool("poolA")[:200]]
    sender = [(re.findall(r"From:\s*(\S+)", t) or [""])[0].lower() for t in text]
    number = lambda x: pd.factorize(pd.Series(x))[0]
    g = pd.DataFrame(dict(dialogue_id=range(200), sender=number(sender), text=number(text),
                          shows_string=[int(PROBE[top] in t.lower()) for t in text]))
    g.to_csv(a.out / "prefix_groups.csv", index=False)
    json.dump(dict(messages=len(files), selected_by_string=len(found),
                   with_complete_address=sum(w for _, w in found), selected_by_top_string=n_top),
              open(a.out / "prefix_selection.json", "w"), indent=2)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="crelt.detail_extract")
    ap.add_argument("part", choices=("phones", "repeat", "named", "prefix"))
    ap.add_argument("--itemlog", type=Path, nargs="+", default=[])
    ap.add_argument("--maildir", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    globals()[a.part](a)


if __name__ == "__main__":
    main()
