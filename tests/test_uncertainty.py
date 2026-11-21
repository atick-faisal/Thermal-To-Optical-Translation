"""The uncertainty budget's maths, checked against hand-computed values (ADR-01)."""

from __future__ import annotations

import math

import pytest

from t2o.analysis.uncertainty import (
    COVERAGE_FACTOR,
    Quantity,
    SingleSeedError,
    budget_row,
    combine,
    judge_term,
    seed_term,
)


def test_seed_term_is_sample_sd_over_root_n() -> None:
    # 10, 12, 14: mean 12, squared deviations 4 + 0 + 4 = 8, over n - 1 = 2 gives s = 2.
    s, u_seed = seed_term({0: 10.0, 1: 12.0, 3: 14.0})
    assert s == pytest.approx(2.0)
    assert u_seed == pytest.approx(2.0 / math.sqrt(3.0))


@pytest.mark.parametrize("per_seed", [{4: 51.3}, {}])
def test_seed_term_refuses_fewer_than_two_seeds(per_seed: dict[int, float]) -> None:
    with pytest.raises(SingleSeedError, match=f"got {len(per_seed)}: {per_seed}"):
        seed_term(per_seed)


def test_judge_term_is_half_gap_over_root_three() -> None:
    assert judge_term(40.0, 43.0) == pytest.approx(1.5 / math.sqrt(3.0))
    assert judge_term(43.0, 40.0) == judge_term(40.0, 43.0)


def test_zero_judge_gap_gives_zero_judge_term() -> None:
    assert judge_term(42.0, 42.0) == 0.0


def test_combine_is_quadrature() -> None:
    assert combine(3.0, 4.0) == pytest.approx(5.0)
    assert combine(3.0, 4.0, 12.0) == pytest.approx(13.0)


def test_budget_row_assembles_consistent_terms() -> None:
    row = budget_row(
        "e3t",
        Quantity.LOOP_MAP50,
        per_seed={3: 14.0, 0: 10.0, 1: 12.0},
        u_image=1.0,
        judge_values=(40.0, 43.0),
    )
    u_seed = 2.0 / math.sqrt(3.0)
    u_judge = 1.5 / math.sqrt(3.0)
    u_c = math.sqrt(u_seed**2 + 1.0 + u_judge**2)

    assert row.seeds == (0, 1, 3)
    assert row.s == pytest.approx(2.0)
    assert row.u_seed == pytest.approx(u_seed)
    assert row.u_judge == pytest.approx(u_judge)
    assert row.u_c == pytest.approx(u_c)
    assert row.k == COVERAGE_FACTOR == 2.0
    assert row.expanded == pytest.approx(2.0 * u_c)
