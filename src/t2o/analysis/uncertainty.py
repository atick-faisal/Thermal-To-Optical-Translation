"""The GUM-style uncertainty budget for the headline measurement (uncertainty-budget ADR-01).

`goal.md:93-95` asks for one budget per headline quantity, combining three terms: training
seeds, a bootstrap over val images, and the judge detectors. ADR-01 fixed every formula here
before any number was computed, so none of them is a tuning knob:

- **u_seed = s/√n** (Type A). s is the sample sd (ddof = 1) of the per-seed values under the
  reference judge. It is the uncertainty of the seed mean the paper reports. s is kept beside it,
  as the spread one training run would show, but does not enter u_c. At n = 1 it does not exist.
- **u_image** is the larger of the two judges' bootstrap sds. Those come from
  `resolvability.seed_averaged_spread`. The caller picks the larger one, because the CSV has to
  say which judge set it (ADR-01, FLIR's epoch-1 RT-DETR).
- **u_judge = |yolo11s - RT-DETR-l| ÷ (2√3)** (Type B, rectangular). With only two judges, the
  true value is bounded by them rather than sampled from them.
- **u_c = √(u_seed² + u_image² + u_judge²)**, assuming the three are independent, and
  **U = k·u_c** with k = 2.

Everything is in mAP points, the unit `seed_averaged_spread` already returns.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

# k for the expanded uncertainty, fixed at 2 by the plan's Q3 and ADR-01. It is only nominally
# 95% at e3t's n = 3. The record says so rather than this constant being corrected.
COVERAGE_FACTOR = 2.0


class SingleSeedError(ValueError):
    """Raised when a seed term is asked of fewer than two seeds, where s/√n does not exist."""


class Quantity(StrEnum):
    """The two quantities ADR-01 budgets on each cell, both on the cell's primary classes."""

    LOOP_MAP50 = "loop_map50"  # the loop arm's absolute mAP@50, goal.md's headline
    LOOP_MINUS_CONTROL = "loop_minus_control"  # the delta that Margin and Transfer claim


@dataclass(frozen=True, slots=True)
class BudgetRow:
    """One cell-by-quantity budget, in mAP points. Built by `budget_row` so u_c and U match."""

    cell: str  # e3b, e3t, e3f or e3md
    quantity: Quantity
    seeds: tuple[int, ...]  # the training seeds used, sorted
    s: float  # the sample sd across seeds: one run's spread, reported only, not in u_c
    u_seed: float
    u_image: float
    u_judge: float
    u_c: float
    k: float
    expanded: float  # U = k·u_c


def seed_term(per_seed: Mapping[int, float]) -> tuple[float, float]:
    """Return (s, u_seed) for the per-seed values of one quantity under the reference judge."""
    if len(per_seed) < 2:
        raise SingleSeedError(
            f"u_seed needs at least 2 seeds, but got {len(per_seed)}: {dict(per_seed)}. "
            "s/√n is undefined at n = 1 (uncertainty-budget ADR-01)"
        )
    s = float(np.std(list(per_seed.values()), ddof=1))
    return s, s / math.sqrt(len(per_seed))


def judge_term(reference: float, other: float) -> float:
    """Type B rectangular term between the two judges' seed-averaged values."""
    return abs(reference - other) / (2.0 * math.sqrt(3.0))


def combine(*components: float) -> float:
    """GUM quadrature of independent standard uncertainties."""
    return math.sqrt(sum(u * u for u in components))


def budget_row(
    cell: str,
    quantity: Quantity,
    per_seed: Mapping[int, float],
    u_image: float,
    judge_values: tuple[float, float],
) -> BudgetRow:
    """Assemble one budget row from its parts.

    `per_seed` holds the reference judge's (yolo11s) value per seed. `judge_values` holds the
    (yolo11s, RT-DETR-l) seed-averaged values of the same quantity.
    """
    s, u_seed = seed_term(per_seed)
    u_judge = judge_term(*judge_values)
    u_c = combine(u_seed, u_image, u_judge)
    return BudgetRow(
        cell=cell,
        quantity=quantity,
        seeds=tuple(sorted(per_seed)),
        s=s,
        u_seed=u_seed,
        u_image=u_image,
        u_judge=u_judge,
        u_c=u_c,
        k=COVERAGE_FACTOR,
        expanded=COVERAGE_FACTOR * u_c,
    )
