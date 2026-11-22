"""`scripts/backbone_comparison.py` -- two backbones, paired by (arm, seed).

The run directories are written by hand, as in `tests/test_campaign_report.py`, so that each
state that matters can be built exactly: a collapsed stage, an unfinished run, a seed only one
side has, and a faithfulness column only one side has scored.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest
from scripts.backbone_comparison import (
    PRIMARY_METRIC,
    compare,
    index_runs,
    is_collapsed,
    main,
)

from t2o.analysis.aggregate import Arm, RunRecord, add_primary_mean, load_run

PRIMARY = ["bicycle", "car", "person"]


def _write_run(
    root: Path,
    name: str,
    seed: int,
    weights: list[float],
    primary: list[float],
    *,
    map50: list[float] | None = None,
    faithful: bool = False,
) -> Path:
    """One run whose 3-class primary at stage i is `primary[i]` (every primary class gets it).

    `dog` sits at 0.9 so a 4-class mean leaking into the primary column would show.
    """
    run_dir = root / name
    run_dir.mkdir(parents=True)
    stages = []
    for index, value in enumerate(primary):
        per_class = {"bicycle": value, "car": value, "person": value, "dog": 0.9}
        record: dict[str, object] = {
            "stage": index,
            "task_weight": weights[index],
            "zero_shot": {
                "map50": map50[index] if map50 else 0.3,
                "map50_95": 0.2,
                "per_class_ap50": per_class,
                "per_class_ap50_95": per_class,
            },
        }
        if faithful:
            record["faithfulness"] = {
                "false_object_rate": 0.2 + 0.01 * index,
                "missed_object_rate": 0.5,
                "detection_consistency": 0.3,
            }
        stages.append(record)
    (run_dir / "metrics.json").write_text(json.dumps(stages))
    (run_dir / "config.yaml").write_text(
        f"train:\n  seed: {seed}\ncoupling:\n  task_weights: {weights}\nruntime:\n  name: {name}\n"
    )
    return run_dir


def _campaigns(root: Path) -> None:
    """CycleGAN seeds 0-2 and pix2pix seeds 0-3, two arms each, with known differences.

    CycleGAN = pix2pix + 0.10 on the control arm and + 0.02 on the loop arm, on every seed and
    stage. pix2pix's control-s1 collapses at stage 1, and its seed 3 has no CycleGAN partner.
    """
    for seed in range(4):
        base = 0.10 + 0.01 * seed
        _write_run(
            root,
            f"e3f-control-s{seed}",
            seed,
            [0.0, 0.0, 0.0, 0.0],
            [base, base, base, base],
            map50=[0.3, 0.01, 0.3, 0.3] if seed == 1 else None,
        )
        _write_run(root, f"e3f-loop-s{seed}", seed, [0.0, 1.0, 1.0, 1.0], [base, base + 0.2] * 2)
    for seed in range(3):
        base = 0.10 + 0.01 * seed
        _write_run(
            root,
            f"e3f-cyclegan-control-s{seed}",
            seed,
            [0.0, 0.0],
            [base + 0.10, base + 0.10],
            faithful=True,
        )
        _write_run(
            root,
            f"e3f-cyclegan-loop-s{seed}",
            seed,
            [0.0, 1.0],
            [base + 0.02, base + 0.22],
            faithful=True,
        )


def _sides(root: Path) -> tuple[dict[tuple[Arm, int], RunRecord], dict[tuple[Arm, int], RunRecord]]:
    candidate = [load_run(path) for path in sorted(root.glob("e3f-cyclegan-*"))]
    baseline = [load_run(p) for p in sorted(root.glob("e3f-*-s*")) if "cyclegan" not in p.name]
    for runs in (candidate, baseline):
        add_primary_mean(runs, PRIMARY)
    return index_runs(candidate, "cyclegan"), index_runs(baseline, "pix2pix")


def test_the_paired_difference_is_over_shared_seeds_only(tmp_path: Path) -> None:
    _campaigns(tmp_path)
    rows = {(r.arm, r.stage): r for r in compare(*_sides(tmp_path), PRIMARY_METRIC, [0, 1])}

    control = rows[(Arm.CONTROL, 1)]
    assert control.seeds == (0, 1, 2)  # pix2pix's seed 3 has no partner
    assert control.differences == pytest.approx((0.10, 0.10, 0.10))
    assert rows[(Arm.LOOP, 1)].differences == pytest.approx((0.02, 0.02, 0.02))
    # The 3-class primary, not the 4-class mean: dog's 0.9 would have moved this.
    assert control.candidate[0] == pytest.approx(0.20)


def test_a_metric_one_side_never_scored_has_no_difference(tmp_path: Path) -> None:
    _campaigns(tmp_path)
    rows = compare(*_sides(tmp_path), "faithfulness.false_object_rate", [0, 1])

    for row in rows:
        assert row.seeds == ()
        assert len(row.candidate) == 3
        assert row.baseline == {}


def test_collapse_follows_the_f139_threshold(tmp_path: Path) -> None:
    _campaigns(tmp_path)
    _, baseline = _sides(tmp_path)

    assert is_collapsed(baseline[(Arm.CONTROL, 1)], 1)
    assert not is_collapsed(baseline[(Arm.CONTROL, 1)], 0)
    assert not is_collapsed(baseline[(Arm.CONTROL, 1)], 7)  # missing: unfinished, not collapsed


def test_the_report_flags_collapsed_and_unfinished_runs(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _campaigns(tmp_path)
    # A CycleGAN seed that stopped after stage 0.
    _write_run(tmp_path, "e3f-cyclegan-loop-s5", 5, [0.0, 1.0], [0.1])
    caplog.set_level(logging.INFO)

    assert (
        main(
            [
                "--candidate",
                f"{tmp_path}/e3f-cyclegan-*",
                "--baseline",
                f"{tmp_path}/e3f-control-s*",
                f"{tmp_path}/e3f-loop-s*",
                "--primary-classes",
                *PRIMARY,
            ]
        )
        == 0
    )

    out = caplog.text
    assert "unfinished: cyclegan e3f-cyclegan-loop-s5" in out
    assert "collapsed rows (zero_shot.map50 < 0.02): pix2pix e3f-control-s1 stage 1" in out
    assert "s1 +0.1000*" in out  # the collapsed pix2pix side marks its pair
    assert "s0 +0.0200, s1 +0.0200, s2 +0.0200" in out
    assert " 0.250 " in out  # three positive pairs: the n = 3 sign-flip floor
    assert "not recorded" in out  # pix2pix faithfulness at stages 0-1


def test_overlapping_run_sets_are_refused(tmp_path: Path) -> None:
    _campaigns(tmp_path)

    with pytest.raises(SystemExit):
        main(
            [
                "--candidate",
                f"{tmp_path}/e3f-cyclegan-*",
                "--baseline",
                f"{tmp_path}/e3f-*",  # one word too broad: sweeps CycleGAN in
                "--primary-classes",
                *PRIMARY,
            ]
        )
