"""`scripts/quality_ceiling.py` -- one arm's quality ceiling, end to end (quality-ceiling ADR-01).

The visible photos are the shared synthetic dataset's val split (`conftest.py`). Run directories
are written by hand in the layout `t2o loop` leaves (`config.yaml`, `metrics.json`,
`stage3/translated/val/images`). CLIP-IQA is stubbed with an image's mean, so nothing is
downloaded. The three weight-free scorers run for real.
"""

from __future__ import annotations

import csv
import json
import shutil
import statistics
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image
from scripts.quality_ceiling import METRICS, main
from torch import Tensor

from conftest import IMG_SIZE, VAL_STEMS
from t2o.data.dataset import load_image_tensor
from t2o.metrics import quality

CELL = "e3b"
SEEDS = (0, 1, 3)


def _make_run(root: Path, manifest: Path, seed: int, *, stage: int = 3) -> Path:
    """One run directory with a val export of random translations, one PNG per val stem."""
    run = root / f"{CELL}-loop-s{seed}"
    images = run / f"stage{stage}" / "translated" / "val" / "images"
    images.mkdir(parents=True)
    rng = np.random.default_rng(100 + seed)
    for stem in VAL_STEMS:
        array = rng.integers(0, 255, (*IMG_SIZE, 3), dtype=np.uint8)
        Image.fromarray(array, mode="RGB").save(images / f"{stem}.png")
    snapshot = {
        "train": {"seed": seed},
        "coupling": {"task_weights": [0.0, 1.0, 2.0, 3.0]},
        "data": {"manifest": str(manifest)},
        "runtime": {"name": run.name},
    }
    (run / "config.yaml").write_text(yaml.safe_dump(snapshot))
    (run / "metrics.json").write_text(json.dumps([{"stage": stage}]))
    return run


@pytest.fixture
def runs(tmp_path: Path, data_yaml: Path) -> Path:
    root = tmp_path / "runs"
    for seed in SEEDS:
        _make_run(root, data_yaml, seed)
    return root


@pytest.fixture(autouse=True)
def fake_clip_iqa(monkeypatch: pytest.MonkeyPatch) -> list[Tensor]:
    """CLIP-IQA as the image's mean, recording every image it scored."""
    seen: list[Tensor] = []

    def _fake(image: Tensor) -> float:
        seen.append(image)
        return image.mean().item()

    monkeypatch.setattr(quality, "clip_iqa", _fake)
    return seen


def _argv(runs: Path, out: Path, *extra: str) -> list[str]:
    return [
        "--cell",
        CELL,
        "--seeds",
        *(str(seed) for seed in SEEDS),
        "--loop-template",
        str(runs / f"{CELL}-loop-s{{seed}}"),
        "--out",
        str(out),
        *extra,
    ]


def _read(out: Path) -> dict[str, dict[str, str]]:
    with (out / f"{CELL}-quality-ceiling.csv").open() as handle:
        return {row["metric"]: row for row in csv.DictReader(handle)}


def test_writes_adr_01_ratio_ci_and_seed_spread(
    runs: Path, dataset_root: Path, tmp_path: Path
) -> None:
    out = tmp_path / "out"
    assert main(_argv(runs, out)) == 0
    rows = _read(out)
    assert list(rows) == list(METRICS)

    # Recompute sharpness by hand from the files on disk.
    visible = {
        stem: quality.sharpness(load_image_tensor(path, "RGB"))
        for stem in VAL_STEMS
        for path in [dataset_root / "val" / "visible" / "images" / f"{stem}.jpg"]
    }
    per_seed = {
        seed: {
            stem: quality.sharpness(
                load_image_tensor(
                    runs / f"{CELL}-loop-s{seed}/stage3/translated/val/images/{stem}.png", "RGB"
                )
            )
            for stem in VAL_STEMS
        }
        for seed in SEEDS
    }
    visible_mean = statistics.fmean(visible.values())
    seed_ratios = [statistics.fmean(per_seed[s].values()) / visible_mean for s in SEEDS]

    row = rows["sharpness"]
    assert float(row["ratio"]) == pytest.approx(statistics.fmean(seed_ratios))
    assert float(row["seed_sd"]) == pytest.approx(statistics.stdev(seed_ratios))
    assert float(row["visible_mean"]) == pytest.approx(visible_mean)
    assert float(row["ci_low"]) <= float(row["ratio"]) <= float(row["ci_high"])
    assert row["pool"] == str(len(VAL_STEMS))
    assert row["seeds"] == "0 1 3"
    assert row["resamples"] == "10000"

    assert rows["clip_iqa"]["reading"] == "directional"
    assert {rows[m]["reading"] for m in METRICS[1:]} == {"descriptive"}


def test_visible_dir_overrides_an_unreadable_snapshot_manifest(
    tmp_path: Path, dataset_root: Path
) -> None:
    root = tmp_path / "runs"
    for seed in SEEDS:
        _make_run(root, tmp_path / "server-only" / "data.yaml", seed)

    with pytest.raises(SystemExit, match="--visible-dir"):
        main(_argv(root, tmp_path / "out"))

    visible = dataset_root / "val" / "visible" / "images"
    assert main(_argv(root, tmp_path / "out", "--visible-dir", str(visible))) == 0
    assert _read(tmp_path / "out")["sharpness"]["visible_dir"] == str(visible)


def test_missing_stage_export_stops_naming_the_stage_held(
    tmp_path: Path, data_yaml: Path, fake_clip_iqa: list[Tensor]
) -> None:
    """ModTr exports at stage 0 only; asking for stage 3 must fail before any scoring."""
    root = tmp_path / "runs"
    for seed in SEEDS:
        _make_run(root, data_yaml, seed, stage=0)

    with pytest.raises(SystemExit, match="stage0"):
        main(_argv(root, tmp_path / "out"))
    assert not fake_clip_iqa
    assert main(_argv(root, tmp_path / "out", "--stage", "0")) == 0


def test_size_mismatch_stops_without_writing(runs: Path, tmp_path: Path) -> None:
    image = runs / f"{CELL}-loop-s1/stage3/translated/val/images/{VAL_STEMS[0]}.png"
    Image.open(image).resize((IMG_SIZE[1] // 2, IMG_SIZE[0] // 2)).save(image)

    out = tmp_path / "out"
    with pytest.raises(SystemExit, match="resizes nothing"):
        main(_argv(runs, out))
    assert not out.exists()


def test_existing_csv_is_never_overwritten(
    runs: Path, tmp_path: Path, fake_clip_iqa: list[Tensor]
) -> None:
    out = tmp_path / "out"
    out.mkdir()
    existing = out / f"{CELL}-quality-ceiling.csv"
    existing.write_text("an earlier result\n")

    with pytest.raises(SystemExit, match="already holds a result"):
        main(_argv(runs, out))
    assert existing.read_text() == "an earlier result\n"
    assert not fake_clip_iqa


def test_one_seed_is_refused(runs: Path, tmp_path: Path) -> None:
    argv = _argv(runs, tmp_path / "out")
    seeds_at = argv.index("--seeds")
    argv[seeds_at + 1 : seeds_at + 1 + len(SEEDS)] = ["0"]
    with pytest.raises(SystemExit, match="two seeds"):
        main(argv)


def test_seeds_covering_different_images_are_refused(runs: Path, tmp_path: Path) -> None:
    images = runs / f"{CELL}-loop-s3/stage3/translated/val/images"
    shutil.copy(images / f"{VAL_STEMS[0]}.png", images / "extra.png")
    (images / f"{VAL_STEMS[1]}.png").unlink()
    with pytest.raises(SystemExit, match="different val images"):
        main(_argv(runs, tmp_path / "out"))
