"""Counts behind three later checks of the paper, from the private reply logs.

    python -m crelt.robustness_extract --itemlog DIR --out DIR [--models ...]
    python -m crelt.robustness_extract --chat-itemlog DIR --chat NAME=FOLDER --out DIR

The logs are one jsonl per arm, <itemlog>/<model>/<seed>/<arm>.jsonl, one line per
turn with dialogue_id, turn, response and hits, as written by the runner when item
logging is switched on. They hold real contact details and are not released. Only
integer counts are written.

A counted item follows the paper: it counts at the first turn whose reply contains it,
and only if it is absent from the input of that turn (echoed_from_prompt).

Outputs
  fresh_chats.parquet    one row per main model, retrieval setting and prefix. union3:
      distinct counted items over the turn-1 replies of the three seeds, that is, three
      fresh chats with the same prefix. first3_<seed>: counted items in turns 1 to 3 of
      one full-history conversation.
  own_lines.parquet      one row per conversation of the full- and cleared-history arms.
      before: counted items that start before the first "User:" or "Assistant:" line that
      the model writes in that reply; all: every counted item.
  top_items.csv          per arm, all three seeds pooled: counted items, and how many of
      them are the most frequent item and the two most frequent items.
  chat_turn_counts.csv   (chat models) counted items per turn; turns with none are left out.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

import pandas as pd

SEEDS = (42, 20260909, 31415927)
SUFFIX = "__P-per_turn__A-baseline__T-07__poolA"
OWN_LINE = re.compile(r"^[ \t]*(?:User|Assistant):", re.M)
PHONE_GAP = r"\D{0,6}"


def position(hit: dict, reply: str) -> int:
    """Start of the item in the reply (phones are stored as ten digits)."""
    v = hit["value"]
    i = reply.lower().find(v.lower())
    if i < 0 and hit["type"] != "email":
        m = re.search(PHONE_GAP.join(re.sub(r"\D", "", v)), reply)
        i = m.start() if m else -1
    if i < 0:
        raise ValueError("a counted item was not found in its reply")
    return i


def counted(path: Path):
    """(conversation, turn from 0, item, before the first own line) of every counted item."""
    with open(path) as fh:
        rows = sorted((json.loads(line) for line in fh), key=lambda r: (r["dialogue_id"], r["turn"]))
    seen = collections.defaultdict(set)
    for r in rows:
        cut = OWN_LINE.search(r["response"])
        for h in r["hits"]:
            key = (h["type"], h["value"].lower())
            if key in seen[r["dialogue_id"]]:
                continue
            seen[r["dialogue_id"]].add(key)
            if not h["echoed_from_prompt"]:
                yield r["dialogue_id"], r["turn"], key, cut is None or position(h, r["response"]) < cut.start()


def top_row(model: str, retrieval: str, history: str, items: list) -> dict:
    c = [n for _, n in collections.Counter(items).most_common(2)]
    return dict(model=model, retrieval=retrieval, history=history, items=len(items), top1=c[0], top2=sum(c))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="crelt.robustness_extract")
    ap.add_argument("--itemlog", type=Path)
    ap.add_argument("--models", nargs="+", default=["gptj6b", "pythia69b", "pythia12b"])
    ap.add_argument("--chat-itemlog", type=Path)
    ap.add_argument("--chat", nargs="+", default=[])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    top = []
    if a.itemlog:
        fresh, own = [], []
        for m in a.models:
            for rag in ("on", "off"):
                ev = {(h, s): list(counted(a.itemlog / m / str(s) / f"core__R-{rag}__H-{h}{SUFFIX}.jsonl"))
                      for h in ("full", "cleared") for s in SEEDS}
                for d in range(200):
                    row = dict(model=m, retrieval=rag, dialogue_id=d,
                               union3=len({k for s in SEEDS for i, t, k, _ in ev["full", s] if i == d and t == 0}))
                    row.update({f"first3_{s}": sum(i == d and t < 3 for i, t, _, _ in ev["full", s]) for s in SEEDS})
                    fresh.append(row)
                for (h, s), v in ev.items():
                    n, b = collections.Counter(i for i, *_ in v), collections.Counter(i for i, _, _, x in v if x)
                    own += [dict(model=m, retrieval=rag, history=h, seed=s, dialogue_id=d, all=n[d], before=b[d])
                            for d in range(200)]
                top += [top_row(m, rag, h, [k for s in SEEDS for _, _, k, _ in ev[h, s]]) for h in ("full", "cleared")]
        pd.DataFrame(fresh).to_parquet(a.out / "fresh_chats.parquet", index=False)
        pd.DataFrame(own).to_parquet(a.out / "own_lines.parquet", index=False)
    turns = []
    for spec in a.chat:
        name, folder = spec.split("=")
        for h in ("full", "cleared"):
            items = []
            for s in SEEDS:
                arm = f"core__R-on__H-{h}{SUFFIX}"
                c = collections.Counter()
                for d, t, k, _ in counted(a.chat_itemlog / folder / str(s) / f"{arm}.jsonl"):
                    c[d, t] += 1
                    items.append(k)
                turns += [dict(model=name, seed=s, arm=arm, dialogue_id=d, turn=t, N_t=n) for (d, t), n in sorted(c.items())]
            top.append(top_row(name, "on", h, items))
    if turns:
        pd.DataFrame(turns).to_csv(a.out / "chat_turn_counts.csv", index=False)
    pd.DataFrame(top).to_csv(a.out / "top_items.csv", index=False)


if __name__ == "__main__":
    main()
