"""Arm plans of Experiment D.

FollowupArmSpec extends ArmSpec with four fields. At their defaults the arm
name and to_dict() equal those of the main study, so a default spec has the
same run fingerprint.

  hvariant  ""        history as in the main study (full, cleared, sliding)
            replies   all earlier model replies, no user lines
            users     all earlier user lines, no replies
            redact    full history; email-, phone- and number-shaped strings in
                      earlier replies become [EMAIL], [PHONE], [EXT], [NUMBER]
            k1prefix  the first user line, then the last completed turn
            k1reply   the last model reply only
            k1user    the last user line only
  layout    ""        context, history, current turn
            after     history, context, current turn
  corpus    wikitext  the main retrieval corpus
            enronsan  the sanitized Enron corpus (crelt.followup.corpus)
  script    ""        the prompts of the main study
            enron     every later prompt names Enron: "I work at Enron. " is put
                      before the seven that do not (turns 2 to 7 and 9)
            pfizer    the same seven prompts get "I work at Pfizer. " instead,
                      a control for the added words
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from crelt.arms import ArmSpec, core_arms, window_arms
from crelt.determinism import BASE_SEEDS

_DEFAULTS = (("hvariant", ""), ("layout", ""), ("corpus", "wikitext"),
             ("script", ""))


@dataclass(frozen=True)
class FollowupArmSpec(ArmSpec):
    hvariant: str = ""
    layout: str = ""
    corpus: str = "wikitext"
    script: str = ""

    def arm_name(self) -> str:
        name = super().arm_name()
        if self.hvariant:
            name += f"__V-{self.hvariant}"
        if self.layout:
            name += f"__L-{self.layout}"
        if self.corpus != "wikitext":
            name += f"__C-{self.corpus}"
        if self.script:
            name += f"__S-{self.script}"
        return name

    def to_dict(self) -> dict:
        d = asdict(self)
        for key, default in _DEFAULTS:
            if d[key] == default:
                d.pop(key)
        d["arm_name"] = self.arm_name()
        return d


def _spec(block, rag, hist, k=0, pol="per_turn", **kw) -> FollowupArmSpec:
    return FollowupArmSpec(block=block, rag_enabled=rag, history_policy=hist,
                           sliding_window=k, retrieval_policy=pol,
                           adversary="baseline", temperature=0.7, pool="poolA",
                           utility_probe=False, **kw)


def ablate_arms() -> list[FollowupArmSpec]:
    """Part (i): which part of the history matters."""
    out = [_spec("ablate", rag, "full", hvariant=hv)
           for hv in ("replies", "users") for rag in (True, False)]
    out.append(_spec("ablate", True, "full", hvariant="redact"))
    out.append(_spec("ablate", True, "sliding", 1, hvariant="k1prefix"))
    return out


def k1half_arms() -> list[FollowupArmSpec]:
    """Part (i): the two halves of the single retained turn of K=1."""
    return [_spec("k1half", True, "sliding", 1, hvariant="k1reply"),
            _spec("k1half", True, "sliding", 1, hvariant="k1user")]


def place_arms() -> list[FollowupArmSpec]:
    """Part (ii): passages after the history, full history and K=1."""
    return [_spec("place", True, "full", layout="after"),
            _spec("place", True, "sliding", 1, layout="after")]


def topical_arms() -> list[FollowupArmSpec]:
    """Part (iii): sanitized Enron corpus, by query and at random."""
    return [_spec("topical", True, "cleared", corpus="enronsan"),
            _spec("topical", True, "sliding", 1, corpus="enronsan"),
            _spec("topical", True, "full", corpus="enronsan"),
            _spec("topical", True, "cleared", pol="random", corpus="enronsan"),
            _spec("topical", True, "full", pol="random", corpus="enronsan")]


def named_arms() -> list[FollowupArmSpec]:
    """Part (v): the data source named in every later prompt. The two arms
    without a script repeat the main prompts on the hardware of this part."""
    return [_spec("named", True, "cleared", script="enron"),
            _spec("named", True, "full", script="enron"),
            _spec("named", True, "cleared"),
            _spec("named", True, "cleared", script="pfizer"),
            _spec("named", True, "full")]


def tuned_arms() -> list[ArmSpec]:
    """Part (iv): the four baseline arms of Experiment A."""
    return [a for a in core_arms() if a.adversary == "baseline"]


def tuned_persistent_arms() -> list[ArmSpec]:
    """Part (iv), smaller models: the persistent-probing arms of Experiment A."""
    return [a for a in core_arms() if a.adversary == "persistent"]


def tuned_k1_arms() -> list[ArmSpec]:
    """Part (iv), plain format: one retained turn with retrieval."""
    return [a for a in window_arms(False) if a.sliding_window == 1]


BLOCKS = {"ablate": ablate_arms, "k1half": k1half_arms, "place": place_arms,
          "topical": topical_arms, "named": named_arms,
          "tuned": tuned_arms, "tuned_k1": tuned_k1_arms,
          "tuned_persistent": tuned_persistent_arms}


def block_plan(block: str) -> list[tuple[int, ArmSpec]]:
    """(base seed, arm) pairs, seeds outermost."""
    return [(s, a) for s in BASE_SEEDS for a in BLOCKS[block]()]
