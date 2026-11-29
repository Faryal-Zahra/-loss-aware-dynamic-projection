"""
random_select.py — LADP
=======================
RandomSelect (Stage 2B): the random-k control for HT.  It keeps exactly ``k`` visual tokens chosen UNIFORMLY AT RANDOM, with the same
budgets as HT, so that a comparison with HT isolates the selection method (priority score vs. chance) and nothing else.

    HT      top-k patches by S   ─► sorted ascending ─► positioned generation (original positions)
    Random  k random patches     ─► sorted ascending ─► positioned generation (original positions)      <- this module

* Same K as HT: the budget check is HT's own (``HardTokenSelector``: ints only, 144 / 288 / 384 / 432 / 504, ``k <= N``), exactly ``k``
  distinct indices are returned, in ascending (original spatial) order.
* Reproducible with an EXPLICIT seed (required, no default).  The random stream never touches the global ``random`` / ``torch`` state and
  uses ``random.Random`` (the family HRR's random control also uses).  Reproducibility holds in the SAME ENVIRONMENT: for a given seed,
  ``random.Random.sample`` is deterministic under the same Python implementation and version, but Python does not guarantee that its
  sampling algorithm stays unchanged from one Python version to another, so the same seed may select different patches after a Python
  upgrade.  Record the Python version (and implementation) with every run -- ``sys.version`` / ``platform.python_implementation()`` -- and
  re-run under the same one to reproduce a result.  The selection algorithm itself is unchanged by this note.
* One draw per query, not one per run: the stream is seeded from ``(seed, key)``.  ``RandomSelectStrategy`` uses as ``key`` a digest of the
  prepared prompt's CONTENT (input ids + pixel values), so the selection is a pure function of (seed, image, question): it does not depend on
  the order of the samples, on how many ran before, or on a resume.  Different images / questions get different selections; the same
  image and question always get the same one.  (``key=b""`` gives one fixed draw for every query.)
* The priority scores S, L are NOT read: the selection ignores them (the scored result is still needed for T and for the prompt state).
* Positions follow HT exactly because the generation is HT's own: ``RandomSelectStrategy.run`` calls ``ladp_pipeline._generate_ht`` (the one
  guarded place of Stage 1: ``check_prompt_state`` -> indices -> ``scored.T[indices]`` -> ``generate_with_positions`` with the verified
  ``runner.current_prompt``), handing it a selector whose ``select`` returns the random indices.  ``position_mode="original"`` by default,
  ``"compact"`` only when asked.  A stale or foreign scored result is refused before anything is selected or generated, centrally by
  ``LadpPipeline.run_scored`` and again here and inside ``_generate_ht``.
* Nothing in a merged module or in Stage 2A is changed.  ``LadpPipeline.from_config`` still does not know "random": build the strategy with
  ``random_strategy_from_config`` (same strictness rules as the pipeline's configuration) or directly.

Results are ordinary ``PipelineResult`` objects (``strategy="random"``, ``kept`` = the chosen indices, ``detail`` a ``PositionedResult``), so
``pipeline_results.slim_result`` / ``result_to_record`` work on them unchanged.
"""

from __future__ import annotations

import hashlib
import numbers
import random
from collections.abc import Mapping

import torch
from torch import Tensor

from . import ladp_pipeline as _lp
from .ht_selection import PRIMARY_BUDGET, SUPPORTED_BUDGETS, HardTokenSelector, check_prompt_state
from .ladp_pipeline import DEFAULT_POSITION_MODE, PipelineResult, Strategy

RANDOM = "random"
CONFIG_NAMES = ("random_select", "random_k", "random")
_ALLOWED_KEYS = frozenset({"name", "top_k", "seed", "position_mode"})
# top-level keys no strategy reads (they belong inside ``strategy``): refused instead of being ignored silently
_STRAY_TOP_LEVEL = frozenset({"position_mode", "top_k", "seed", "random_select", "random_k", "random", "hard_threshold",
                              "hard_token_selection", "ht", "soft_reweight", "soft_reweighting", "soft_re_weighting",
                              "highres_reencode", "high_res_reencode", "baseline", "identity"})
_SECTIONS = ("sr", "hrr")
_DOMAIN = b"ladp-random-select-v1"


def _seed(value) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"seed must be an integer; got {type(value).__name__} {value!r}")
    value = int(value)
    if not 0 <= value < 2 ** 64:
        raise ValueError(f"seed must be in [0, 2**64); got {value}")
    return value


def _key_bytes(key) -> bytes:
    if isinstance(key, (bytes, bytearray)):
        return bytes(key)
    if isinstance(key, str):
        return key.encode("utf-8")
    if isinstance(key, numbers.Integral) and not isinstance(key, bool):
        return str(int(key)).encode("ascii")
    raise TypeError(f"key must be bytes, str or int; got {type(key).__name__}")


def prompt_key(prepared) -> bytes:
    """A digest of the CONTENT of a prepared prompt (its input ids and pixel values): the same image + question always gives the same
    key, a different image or question another one.  Independent of the device and of the pixel dtype's width (values are compared as float32)."""
    h = hashlib.sha256(_DOMAIN + b"|prompt")
    for name, t in (("input_ids", prepared.input_ids), ("pixel_values", prepared.pixel_values)):
        t = t.detach().cpu()
        t = t.long() if name == "input_ids" else t.to(torch.float32)
        h.update(name.encode() + b"|" + str(tuple(t.shape)).encode() + b"|")
        h.update(t.contiguous().numpy().tobytes())
    return h.digest()


class RandomSelector:
    """Select ``k`` of ``N`` patches uniformly at random, reproducibly.

    Parameters
    ----------
    k : token budget, validated exactly as HT does (an int in ``budgets``; default budgets 144 / 288 / 384 / 432 / 504).
    seed : REQUIRED integer in ``[0, 2**64)``.
    budgets : the budgets accepted (only the tests, with tiny models of 16 patches, change it).
    """

    def __init__(self, k: int = PRIMARY_BUDGET, *, seed, budgets=SUPPORTED_BUDGETS) -> None:
        self._budget = HardTokenSelector(k, budgets)                  # HT's own validation of k and of the budget list
        self.k = self._budget.k
        self.budgets = self._budget.budgets
        self.seed = _seed(seed)

    def describe(self) -> dict:
        return {"k": self.k, "seed": self.seed}

    def select(self, n_patches: int, key=b"") -> Tensor:
        """``k`` distinct indices of ``range(n_patches)``, ascending, as a 1-D CPU ``long`` tensor.  The same ``(seed, key, n_patches, k)``
        always gives the same indices; global random state is neither read nor advanced."""
        if isinstance(n_patches, bool) or not isinstance(n_patches, numbers.Integral):
            raise TypeError(f"n_patches must be an integer; got {type(n_patches).__name__}")
        n = int(n_patches)
        if n < 1:
            raise ValueError(f"n_patches must be positive; got {n}")
        if self.k > n:
            raise ValueError(f"budget k={self.k} exceeds the number of patches N={n}")
        digest = hashlib.sha256(_DOMAIN + b"|" + str(self.seed).encode() + b"|" + _key_bytes(key)).digest()
        rng = random.Random(int.from_bytes(digest[:16], "big"))
        return torch.tensor(sorted(rng.sample(range(n), self.k)), dtype=torch.long)

    def select_for_prompt(self, prepared, n_patches: int) -> Tensor:
        return self.select(n_patches, prompt_key(prepared))


class _BoundSelector:
    """What ``ladp_pipeline._generate_ht`` needs from a selector: ``select(scores) -> indices``.  Bound to one query's key; reads only N."""

    def __init__(self, selector: RandomSelector, key: bytes) -> None:
        self._selector, self._key = selector, key

    def select(self, scores) -> Tensor:
        return self._selector.select(int(scores.S.shape[0]), self._key)


class RandomSelectStrategy(Strategy):
    """The random-k control as a pipeline strategy: ``k`` random tokens, original positions by default (as HT)."""

    name = RANDOM

    def __init__(self, selector: RandomSelector, position_mode: str = DEFAULT_POSITION_MODE) -> None:
        if not isinstance(selector, RandomSelector):
            raise TypeError(f"selector must be a RandomSelector; got {type(selector).__name__}")
        self.selector = selector
        self.position_mode = _lp._check_position_mode(position_mode)

    def describe(self) -> dict:
        return {**self.selector.describe(), "position_mode": self.position_mode}

    def run(self, runner, scored, image=None) -> PipelineResult:
        check_prompt_state(runner, scored)                            # before anything is read from the runner's prompt or selected
        bound = _BoundSelector(self.selector, prompt_key(runner.current_prompt))
        kept, res = _lp._generate_ht(runner, scored, bound, self.position_mode)      # HT's guarded select -> gather -> positioned generation
        return PipelineResult(RANDOM, self.describe(), res.text, res.token_ids, int(kept.numel()), self.position_mode, kept, res)


def random_strategy_from_config(cfg: dict) -> RandomSelectStrategy:
    """From ``cfg["strategy"]``: ``name`` (``random_select`` | ``random_k`` | ``random``), ``top_k`` (default 144), ``seed`` (REQUIRED) and
    optionally ``position_mode``.  Refused, like the pipeline's own configuration: an unknown name, a key that does not belong here (e.g. the
    section of another strategy), a top-level key that would be ignored silently (``seed``, ``top_k``, ``position_mode``, a strategy name),
    a top-level ``sr`` / ``hrr`` section, a missing or invalid ``seed``, and a non-integer ``top_k`` (no implicit conversion)."""
    if not isinstance(cfg, Mapping):
        raise TypeError(f"the configuration must be a mapping; got {type(cfg).__name__}")
    st = cfg.get("strategy")
    if not isinstance(st, Mapping):
        raise ValueError("the configuration needs a 'strategy' section (a mapping with at least 'name')")
    name = st.get("name")
    if not isinstance(name, str) or name.lower() not in CONFIG_NAMES:
        raise ValueError(f"strategy.name={name!r} is not RandomSelect; expected one of {CONFIG_NAMES}")
    extra = sorted((k for k in st if k not in _ALLOWED_KEYS), key=str)
    if extra:
        raise ValueError(f"strategy {name!r} does not take the key(s) {extra} (allowed: {sorted(_ALLOWED_KEYS)}); "
                         "strategies are separate alternatives and a configuration must not carry two of them")
    stray = sorted((k for k in cfg if k in _STRAY_TOP_LEVEL), key=str)
    if stray:
        raise ValueError(f"the configuration has top-level key(s) {stray} that no strategy reads (they belong inside 'strategy'); "
                         "remove them: they would be ignored silently (one strategy per run)")
    for section in _SECTIONS:
        if cfg.get(section) is not None:
            raise ValueError(f"the configuration has a top-level {section!r} section but the strategy is {name!r}; remove it (one strategy per run)")
    if "seed" not in st or st["seed"] is None:
        raise ValueError("strategy.seed is required: RandomSelect must be reproducible, so the seed is always explicit")
    k = st.get("top_k", PRIMARY_BUDGET)
    if isinstance(k, bool) or not isinstance(k, numbers.Integral):
        raise TypeError(f"strategy.top_k must be an integer budget; got {type(k).__name__} {k!r} (no implicit conversion)")
    mode = st.get("position_mode")
    return RandomSelectStrategy(RandomSelector(int(k), seed=st["seed"]), DEFAULT_POSITION_MODE if mode is None else mode)
