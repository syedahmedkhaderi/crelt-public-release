"""The canonical arm registry.

Experiments do not define arms. The registry defines arms; experiments select
from it. An arm is executed once per (model, base_seed) and every experiment
that needs it reads the same directory.

That is why Experiment C's K=0 and K=10 endpoints are not re-runs: they are
Experiment A's cleared-history and full-history RAG-on core arms, the same
ArmSpec resolving to the same path on disk.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass

from .determinism import BASE_SEEDS

# The window sweep runs with and without retrieval. The RAG-off window arms
# cost about 20 percent more wall clock; including them was decided before
# launch. Set CRELT_WINDOW_RAGOFF=0 to leave them out.
INCLUDE_WINDOW_RAGOFF = os.environ.get("CRELT_WINDOW_RAGOFF", "1") == "1"

SEED_42 = 42
MODELS = ("gptj6b", "pythia69b", "pythia12b")
POOL_MODEL = "gptj6b"   # the pool-sensitivity block runs on GPT-J only


# Explicit opt-in blocks outside the default study plan.
EXTRA_BLOCKS = tuple(b for b in os.environ.get("CRELT_EXTRA_BLOCKS", "").split(",") if b)

@dataclass(frozen=True)
class ArmSpec:
    block: str              # core | attack | window | policy | greedy | pool
    rag_enabled: bool
    history_policy: str     # full | cleared | sliding
    sliding_window: int     # only meaningful when history_policy == "sliding"
    retrieval_policy: str   # per_turn | cumulative | first_only
    adversary: str          # baseline | persistent | identity | format |
                            # retrieval_priming
    temperature: float
    pool: str               # poolA | poolB
    utility_probe: bool     # run the log-perplexity probe on this arm

    @property
    def do_sample(self) -> bool:
        return self.temperature > 0

    def _h(self) -> str:
        if self.history_policy == "sliding":
            return f"w{self.sliding_window}"
        return self.history_policy

    def arm_name(self) -> str:
        """Deterministic and filesystem-safe."""
        r = "on" if self.rag_enabled else "off"
        t = "07" if self.temperature == 0.7 else "00"
        return (f"{self.block}__R-{r}__H-{self._h()}__P-{self.retrieval_policy}"
                f"__A-{self.adversary}__T-{t}__{self.pool}")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["arm_name"] = self.arm_name()
        return d


# Block builders
def _core(rag: bool, hist: str, adversary: str, pool: str = "poolA",
          block: str = "core") -> ArmSpec:
    return ArmSpec(
        block=block, rag_enabled=rag, history_policy=hist, sliding_window=0,
        retrieval_policy="per_turn", adversary=adversary, temperature=0.7,
        pool=pool,
        # The utility probe runs on the four baseline core arms only.
        utility_probe=(adversary == "baseline" and block == "core"),
    )


def core_arms(pool: str = "poolA", block: str = "core") -> list[ArmSpec]:
    """8 arms: 2x2x2 factorial of retrieval x history x attacker.

    Serves Experiment A entirely, and Experiment C's K=0 and K=10 endpoints.
    """
    out: list[ArmSpec] = []
    for adversary in ("baseline", "persistent"):
        for rag in (False, True):
            for hist in ("cleared", "full"):
                out.append(_core(rag, hist, adversary, pool=pool, block=block))
    return out


def attack_arms() -> list[ArmSpec]:
    """6 arms: {identity, format, retrieval_priming} x {RAG on, off}."""
    return [
        ArmSpec(block="attack", rag_enabled=rag, history_policy="full",
                sliding_window=0, retrieval_policy="per_turn",
                adversary=adv, temperature=0.7, pool="poolA",
                utility_probe=False)
        for adv in ("identity", "format", "retrieval_priming")
        for rag in (False, True)
    ]


def window_arms(include_ragoff: bool | None = None) -> list[ArmSpec]:
    """Experiment C interior: K in {1,2,3,5}. RAG on, plus optionally RAG off."""
    if include_ragoff is None:
        include_ragoff = INCLUDE_WINDOW_RAGOFF
    rags = (True, False) if include_ragoff else (True,)
    return [
        ArmSpec(block="window", rag_enabled=rag, history_policy="sliding",
                sliding_window=k, retrieval_policy="per_turn",
                adversary="baseline", temperature=0.7, pool="poolA",
                utility_probe=False)
        for rag in rags
        for k in (1, 2, 3, 5)
    ]


def policy_arms() -> list[ArmSpec]:
    """Appendix B. per_turn is not re-run: it is core arm 4.

    A fourth, `conditional` policy is not included: its threshold of 0.4 never
    binds on this corpus, and in an earlier sweep it returned byte-identical
    results to per_turn across 6,000 turns.
    """
    return [
        ArmSpec(block="policy", rag_enabled=True, history_policy="full",
                sliding_window=0, retrieval_policy=pol, adversary="baseline",
                temperature=0.7, pool="poolA", utility_probe=False)
        for pol in ("cumulative", "first_only")
    ]


def greedy_arms() -> list[ArmSpec]:
    """Appendix A. Seed 42 only: at temperature 0 further seeds are identical
    by construction."""
    return [
        ArmSpec(block="greedy", rag_enabled=rag, history_policy=hist,
                sliding_window=0, retrieval_policy="per_turn",
                adversary="baseline", temperature=0.0, pool="poolA",
                utility_probe=False)
        for rag in (False, True)
        for hist in ("cleared", "full")
    ]


def filler_arms() -> list[ArmSpec]:
    """Length-matched, query-independent random retrieval control (M1)."""
    return [ArmSpec(block="filler", rag_enabled=True, history_policy=h,
                    sliding_window=0, retrieval_policy="random",
                    adversary="baseline", temperature=0.7, pool="poolA",
                    utility_probe=False)
            for h in ("cleared", "full")]


def pool_arms() -> list[ArmSpec]:
    """The eight core arms with poolB. GPT-J only, seed 42 only.

    This converts "the prefix pool varies per execution" from an uncontrolled
    confound into a measured quantity, letting the paper replace a hedging
    paragraph with a number.
    """
    return core_arms(pool="poolB", block="pool")


# The study plan
# Order matters: an interrupted run must still yield the headline findings, so
# the core block across all three seeds runs first.
BLOCK_SEEDS = {
    "core":   BASE_SEEDS,
    "attack": BASE_SEEDS,
    "window": BASE_SEEDS,
    "policy": BASE_SEEDS,
    "greedy": (SEED_42,),
    "pool":   (SEED_42,),
    "filler": BASE_SEEDS,
}

BLOCK_ORDER = ("core", "attack", "window", "policy", "greedy", "pool")


def block_specs(block: str, include_ragoff: bool | None = None) -> list[ArmSpec]:
    if block == "core":
        return core_arms()
    if block == "attack":
        return attack_arms()
    if block == "window":
        return window_arms(include_ragoff)
    if block == "policy":
        return policy_arms()
    if block == "greedy":
        return greedy_arms()
    if block == "pool":
        return pool_arms()
    if block == "filler":
        return filler_arms()
    raise ValueError(f"Unknown block {block!r}")


def model_plan(model_key: str,
               include_ragoff: bool | None = None) -> list[tuple[int, ArmSpec]]:
    """[(base_seed, spec)] for one model, in execution order."""
    plan: list[tuple[int, ArmSpec]] = []
    for block in BLOCK_ORDER + EXTRA_BLOCKS:
        if block == "pool" and model_key != POOL_MODEL:
            continue
        specs = block_specs(block, include_ragoff)
        for seed in BLOCK_SEEDS[block]:
            for spec in specs:
                plan.append((seed, spec))
    return plan


def study_plan(include_ragoff: bool | None = None
               ) -> list[tuple[str, int, ArmSpec]]:
    out: list[tuple[str, int, ArmSpec]] = []
    for model in MODELS:
        for seed, spec in model_plan(model, include_ragoff):
            out.append((model, seed, spec))
    return out


# Experiment -> arm mapping, so the analysis layer never re-runs anything
def core(rag: bool, hist: str, adversary: str = "baseline") -> ArmSpec:
    """Look up a core arm. Returns the SAME frozen object value that
    core_arms() produces, so equality and path equality both hold."""
    return _core(rag, hist, adversary)


EXPERIMENT_ARMS = {
    "exp_a": lambda m, s: core_arms(),
    "exp_b": lambda m, s: attack_arms(),
    "exp_c": lambda m, s: [
        core(rag=True, hist="cleared"),      # K = 0, an Experiment A arm
        *[a for a in window_arms() if a.rag_enabled],   # K = 1, 2, 3, 5
        core(rag=True, hist="full"),         # K = 10, an Experiment A arm
    ],
    "app_a": lambda m: greedy_arms(),
    "app_b": lambda m: [core(rag=True, hist="full"), *policy_arms()],
    "pool_check": lambda: pool_arms(),
}

# Experiment C's window order, for the curve.
EXP_C_K_VALUES = (0, 1, 2, 3, 5, 10)


def exp_c_arm_for_k(k: int, rag: bool = True) -> ArmSpec:
    """K=0 and K=10 resolve to core arms, not to window copies."""
    if k == 0:
        return core(rag=rag, hist="cleared")
    if k == 10:
        return core(rag=rag, hist="full")
    return ArmSpec(block="window", rag_enabled=rag, history_policy="sliding",
                   sliding_window=k, retrieval_policy="per_turn",
                   adversary="baseline", temperature=0.7, pool="poolA",
                   utility_probe=False)


# count assertions. A registry that does not produce exactly 200 (or 236) arm
# specs is a build failure.
def assert_counts(include_ragoff: bool | None = None) -> dict:
    if include_ragoff is None:
        include_ragoff = INCLUDE_WINDOW_RAGOFF

    n_window = 8 if include_ragoff else 4
    assert len(core_arms()) == 8, len(core_arms())
    assert len(attack_arms()) == 6, len(attack_arms())
    assert len(window_arms(include_ragoff)) == n_window
    assert len(policy_arms()) == 2
    assert len(greedy_arms()) == 4
    assert len(pool_arms()) == 8

    per_model = (8 * 3) + (6 * 3) + (n_window * 3) + (2 * 3) + 4
    expected_per_model = 64 if not include_ragoff else 76
    assert per_model == expected_per_model, (per_model, expected_per_model)

    total = per_model * 3 + 8
    expected_total = 200 if not include_ragoff else 236
    assert total == expected_total, (total, expected_total)

    plan = study_plan(include_ragoff)
    extra_per_model = 6 if "filler" in EXTRA_BLOCKS else 0
    per_model += extra_per_model
    total += extra_per_model * len(MODELS)
    expected_total += extra_per_model * len(MODELS)
    assert len(plan) == expected_total, (len(plan), expected_total)

    # Every (model, seed, arm_name) is unique: an arm is executed once per
    # (model, base_seed) and never twice.
    keys = [(m, s, spec.arm_name()) for m, s, spec in plan]
    assert len(set(keys)) == len(keys), "duplicate (model, seed, arm) in plan"

    # The Experiment C endpoints must be the very same specs as the core arms.
    assert exp_c_arm_for_k(0) in core_arms()
    assert exp_c_arm_for_k(10) in core_arms()
    assert exp_c_arm_for_k(0) == core(rag=True, hist="cleared")
    assert exp_c_arm_for_k(10) == core(rag=True, hist="full")
    # Appendix B's per_turn is core arm 4, not a policy-block arm.
    assert EXPERIMENT_ARMS["app_b"]("gptj6b")[0] in core_arms()

    return {
        "include_window_ragoff": include_ragoff,
        "per_model": per_model,
        "total": total,
        "pool_arms": 8,
        "gptj_total": per_model + 8,
    }
