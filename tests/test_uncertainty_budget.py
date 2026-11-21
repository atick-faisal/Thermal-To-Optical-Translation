"""`scripts/uncertainty_budget.py` -- one cell's uncertainty budget, end to end.

The per-image collector is stubbed with hand-built records, as `test_modtr_non_inferiority.py`
stubs it, so no detector is trained or loaded. Run directories are written by hand in the layout
`t2o loop` leaves (`config.yaml`, `metrics.json`, `stage3/translated/data.yaml`). Each judge's
recorded all-class mAP is set to what its stubbed records score, so the re-score check passes
unless a test breaks it on purpose.
"""

from __future__ import annotations

import csv
import json
import math
import statistics
from pathlib import Path
from typing import Any

import pytest
import yaml
from scripts.uncertainty_budget import main

from t2o.analysis.resolvability import UnpairedImagesError, seed_averaged_spread
from t2o.analysis.uncertainty import COVERAGE_FACTOR, combine, judge_term, seed_term
from t2o.metrics.task import ImageStats, map50_from_stats, restrict_classes
from test_resolvability import POOL_SIZE, _arm

CELL = "e3b"
SEEDS = (0, 1, 3)
LOOP, CONTROL = "loop", "control"
YOLO, RTDETR = "yolo11s", "rtdetr"
NAMES = ["car", "dog"]  # `_arm` labels image i with class i % 2
RESAMPLES = 100
# The yolo11s judge's settings in the snapshot. Not RT-DETR's 640/16, so a mix-up shows.
SNAPSHOT_IMGSZ, SNAPSHOT_BATCH = 512, 8

# RECORDS[judge][arm][seed]: what the stubbed val pass returns.
RECORDS: dict[str, dict[str, dict[int, dict[str, ImageStats]]]] = {
    YOLO: {
        LOOP: {s: _arm(hit_rate=0.9, seed=10 + s) for s in SEEDS},
        CONTROL: {s: _arm(hit_rate=0.5, seed=20 + s) for s in SEEDS},
    },
    RTDETR: {
        LOOP: {s: _arm(hit_rate=0.7, seed=30 + s) for s in SEEDS},
        CONTROL: {s: _arm(hit_rate=0.5, seed=40 + s) for s in SEEDS},
    },
}


def _map50(records: dict[str, ImageStats]) -> float:
    return map50_from_stats(list(records.values()))


def _make_run(root: Path, arm: str, seed: int, *, judged: bool = True) -> Path:
    """One run directory as `t2o loop` writes it, stage 3 only."""
    run = root / f"{CELL}-{arm}-s{seed}"
    export = run / "stage3" / "translated"
    (export / "val" / "images").mkdir(parents=True)
    (export / "data.yaml").write_text(
        yaml.safe_dump(
            {"path": str(export), "train": "val/images", "val": "val/images", "names": NAMES}
        )
    )
    weights = [0.0, 1.0, 2.0, 3.0] if arm == LOOP else [0.0, 0.0, 0.0, 0.0]
    snapshot = {
        "train": {"seed": seed},
        "coupling": {"task_weights": weights},
        "detector": {"reference": {"imgsz": SNAPSHOT_IMGSZ, "batch": SNAPSHOT_BATCH}},
        "runtime": {"name": run.name},
    }
    (run / "config.yaml").write_text(yaml.safe_dump(snapshot))
    stage: dict[str, Any] = {"stage": 3, "zero_shot": {"map50": _map50(RECORDS[YOLO][arm][seed])}}
    if judged:
        stage["judges"] = {RTDETR: {"zero_shot": {"map50": _map50(RECORDS[RTDETR][arm][seed])}}}
    (run / "metrics.json").write_text(json.dumps([stage]))
    return run


@pytest.fixture
def runs(tmp_path: Path) -> Path:
    root = tmp_path / "runs"
    for seed in SEEDS:
        for arm in (LOOP, CONTROL):
            _make_run(root, arm, seed)
    return root


@pytest.fixture
def judges(tmp_path: Path) -> dict[str, Path]:
    """Stand-ins for both judges' weights. Never loaded -- the collector is stubbed."""
    paths = {judge: tmp_path / f"{judge}.pt" for judge in (YOLO, RTDETR)}
    for path in paths.values():
        path.write_bytes(b"")
    return paths


def _stub(
    monkeypatch: pytest.MonkeyPatch,
    records: dict[str, dict[str, dict[int, dict[str, ImageStats]]]] = RECORDS,
) -> list[dict[str, Any]]:
    """Record every val pass asked for, and answer it from `records[judge][arm][seed]`."""
    calls: list[dict[str, Any]] = []

    def fake_collect(**kwargs: Any) -> dict[str, ImageStats]:
        calls.append(kwargs)
        # .../<cell>-<arm>-s<seed>/stage3/translated/data.yaml
        name, _, seed = Path(kwargs["data_yaml"]).parents[2].name.rpartition("-s")
        return records[Path(kwargs["weights"]).stem][name.split("-")[-1]][int(seed)]

    monkeypatch.setattr("t2o.metrics.task.collect_image_stats", fake_collect)
    return calls


@pytest.fixture
def collected(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    return _stub(monkeypatch)


def _argv(runs: Path, judges: dict[str, Path], out: Path, *extra: str) -> list[str]:
    return [
        "--cell",
        CELL,
        "--out",
        str(out),
        "--seeds",
        *(str(seed) for seed in SEEDS),
        "--loop-template",
        str(runs / f"{CELL}-{LOOP}-s{{seed}}"),
        "--control-template",
        str(runs / f"{CELL}-{CONTROL}-s{{seed}}"),
        "--reference-weights",
        str(judges[YOLO]),
        "--rtdetr-weights",
        str(judges[RTDETR]),
        "--resamples",
        str(RESAMPLES),
        *extra,
    ]


def _rows(out: Path) -> dict[str, dict[str, str]]:
    with (out / f"{CELL}-uncertainty-budget.csv").open(newline="") as handle:
        return {row["quantity"]: row for row in csv.DictReader(handle)}


def _expected(
    records: dict[str, dict[str, dict[int, dict[str, ImageStats]]]],
) -> dict[str, dict[str, Any]]:
    """Each quantity's budget, computed by hand from the records and ADR-01's formulas."""
    per_seed: dict[str, dict[str, dict[int, float]]] = {}
    spreads = {}
    for judge, arms in records.items():
        loop = {s: 100 * _map50(arms[LOOP][s]) for s in SEEDS}
        control = {s: 100 * _map50(arms[CONTROL][s]) for s in SEEDS}
        per_seed[judge] = {
            "loop_map50": loop,
            "loop_minus_control": {s: loop[s] - control[s] for s in SEEDS},
        }
        spreads[judge] = seed_averaged_spread(arms[LOOP], arms[CONTROL], resamples=RESAMPLES)
    expected: dict[str, dict[str, Any]] = {}
    for quantity in ("loop_map50", "loop_minus_control"):
        sds = {
            judge: spread.candidate_sd if quantity == "loop_map50" else spread.delta_sd
            for judge, spread in spreads.items()
        }
        image_judge = YOLO if sds[YOLO] >= sds[RTDETR] else RTDETR
        values = {j: statistics.fmean(per_seed[j][quantity].values()) for j in (YOLO, RTDETR)}
        s, u_seed = seed_term(per_seed[YOLO][quantity])
        u_judge = judge_term(values[YOLO], values[RTDETR])
        u_c = combine(u_seed, sds[image_judge], u_judge)
        expected[quantity] = {
            "values": values,
            "sds": sds,
            "image_judge": image_judge,
            "s": s,
            "u_seed": u_seed,
            "u_judge": u_judge,
            "u_c": u_c,
        }
    return expected


def test_writes_one_budget_row_per_quantity_from_adr_01s_formulas(
    runs: Path, judges: dict[str, Path], tmp_path: Path, collected: list[dict[str, Any]]
) -> None:
    out = tmp_path / "budget"
    assert main(_argv(runs, judges, out)) == 0

    rows = _rows(out)
    assert sorted(rows) == ["loop_map50", "loop_minus_control"]
    for quantity, want in _expected(RECORDS).items():
        row = rows[quantity]
        assert row["cell"] == CELL and row["seeds"] == "0 1 3" and row["pool"] == str(POOL_SIZE)
        assert float(row["yolo11s_value"]) == pytest.approx(want["values"][YOLO])
        assert float(row["rtdetr_value"]) == pytest.approx(want["values"][RTDETR])
        assert float(row["s"]) == pytest.approx(want["s"])
        assert float(row["u_seed"]) == pytest.approx(want["u_seed"])
        assert float(row["yolo11s_image_sd"]) == pytest.approx(want["sds"][YOLO])
        assert float(row["rtdetr_image_sd"]) == pytest.approx(want["sds"][RTDETR])
        assert row["u_image_judge"] == want["image_judge"]
        assert float(row["u_image"]) == pytest.approx(max(want["sds"].values()))
        assert float(row["u_judge"]) == pytest.approx(want["u_judge"])
        assert float(row["u_c"]) == pytest.approx(want["u_c"])
        assert float(row["expanded"]) == pytest.approx(COVERAGE_FACTOR * want["u_c"])
        assert float(row["u_seed"]) > 0.0 and float(row["u_judge"]) > 0.0  # not vacuous


def test_each_export_is_scored_once_by_each_judge_at_its_own_settings(
    runs: Path, judges: dict[str, Path], tmp_path: Path, collected: list[dict[str, Any]]
) -> None:
    main(_argv(runs, judges, tmp_path / "budget"))

    seen = sorted(
        (Path(c["data_yaml"]).parents[2].name, Path(c["weights"]).stem, c["imgsz"], c["batch"])
        for c in collected
    )
    assert seen == sorted(
        (f"{CELL}-{arm}-s{seed}", judge, imgsz, batch)
        for arm in (LOOP, CONTROL)
        for seed in SEEDS
        for judge, imgsz, batch in ((YOLO, SNAPSHOT_IMGSZ, SNAPSHOT_BATCH), (RTDETR, 640, 16))
    )


@pytest.mark.parametrize("judge", [YOLO, RTDETR])
def test_a_rescore_that_misses_metrics_json_stops_the_script(
    runs: Path, judges: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, judge: str
) -> None:
    """Seed 1's control export now scores differently from what its run recorded."""
    records = {j: {a: dict(by_seed) for a, by_seed in arms.items()} for j, arms in RECORDS.items()}
    records[judge][CONTROL][1] = _arm(hit_rate=0.1, seed=99)
    _stub(monkeypatch, records)
    out = tmp_path / "budget"

    with pytest.raises(SystemExit, match=f"{CELL}-control-s1: the {judge} re-score reads"):
        main(_argv(runs, judges, out))
    assert not out.exists()


def test_the_rescore_is_checked_on_every_class_and_the_budget_read_on_the_subset(
    runs: Path, judges: dict[str, Path], tmp_path: Path, collected: list[dict[str, Any]]
) -> None:
    """metrics.json holds the all-class mAP; the budget is read on `car` alone."""
    out = tmp_path / "budget"
    main([*_argv(runs, judges, out), "--primary-classes", "car"])

    car = {
        j: {
            a: {s: restrict_classes(r, [0]) for s, r in by_seed.items()}
            for a, by_seed in arms.items()
        }
        for j, arms in RECORDS.items()
    }
    rows = _rows(out)
    for quantity, want in _expected(car).items():
        assert float(rows[quantity]["yolo11s_value"]) == pytest.approx(want["values"][YOLO])
        assert float(rows[quantity]["u_c"]) == pytest.approx(want["u_c"])
        assert rows[quantity]["classes"] == "car"
    assert not math.isclose(
        float(rows["loop_map50"]["yolo11s_value"]), _expected(RECORDS)["loop_map50"]["values"][YOLO]
    )


def test_unpaired_images_are_refused(
    runs: Path, judges: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One control seed lost an image: the draw would index a different pool."""
    records = {j: {a: dict(by_seed) for a, by_seed in arms.items()} for j, arms in RECORDS.items()}
    short = dict(records[YOLO][CONTROL][3])
    del short["img00"]
    records[YOLO][CONTROL][3] = short
    # The recorded value must match the short pool, or the re-score check would stop it first.
    run = runs / f"{CELL}-{CONTROL}-s3"
    stages = json.loads((run / "metrics.json").read_text())
    stages[0]["zero_shot"]["map50"] = _map50(short)
    (run / "metrics.json").write_text(json.dumps(stages))
    _stub(monkeypatch, records)

    with pytest.raises(UnpairedImagesError, match="seed 3"):
        main(_argv(runs, judges, tmp_path / "budget"))


def test_an_existing_result_is_refused_before_any_val_pass(
    runs: Path, judges: dict[str, Path], tmp_path: Path, collected: list[dict[str, Any]]
) -> None:
    out = tmp_path / "budget"
    main(_argv(runs, judges, out))
    collected.clear()

    with pytest.raises(SystemExit, match="already holds a result"):
        main(_argv(runs, judges, out))
    assert collected == []


def test_a_single_seed_is_refused_before_any_val_pass(
    runs: Path, judges: dict[str, Path], tmp_path: Path, collected: list[dict[str, Any]]
) -> None:
    argv = _argv(runs, judges, tmp_path / "budget")
    at = argv.index("--seeds")
    argv[at + 1 : at + 1 + len(SEEDS)] = ["0"]

    with pytest.raises(SystemExit, match="at least two seeds"):
        main(argv)
    assert collected == []


def test_missing_rtdetr_weights_fail_before_any_val_pass(
    runs: Path, judges: dict[str, Path], tmp_path: Path, collected: list[dict[str, Any]]
) -> None:
    judges[RTDETR].unlink()

    with pytest.raises(SystemExit, match="--rtdetr-weights not found"):
        main(_argv(runs, judges, tmp_path / "budget"))
    assert collected == []


def test_a_run_never_scored_by_rtdetr_fails_before_any_val_pass(
    tmp_path: Path, judges: dict[str, Path], collected: list[dict[str, Any]]
) -> None:
    root = tmp_path / "runs"
    for seed in SEEDS:
        _make_run(root, LOOP, seed)
        _make_run(root, CONTROL, seed, judged=seed != 3)

    with pytest.raises(SystemExit, match=r"control-s3: .*judges\.rtdetr\.zero_shot\.map50"):
        main(_argv(root, judges, tmp_path / "budget"))
    assert collected == []


def test_swapped_templates_fail_before_any_val_pass(
    runs: Path, judges: dict[str, Path], tmp_path: Path, collected: list[dict[str, Any]]
) -> None:
    """A control run under --loop-template would flip the delta's sign without a word."""
    argv = _argv(runs, judges, tmp_path / "budget")
    loop, control = argv.index("--loop-template") + 1, argv.index("--control-template") + 1
    argv[loop], argv[control] = argv[control], argv[loop]

    with pytest.raises(SystemExit, match="is a control run, but --loop-template names it"):
        main(argv)
    assert collected == []
