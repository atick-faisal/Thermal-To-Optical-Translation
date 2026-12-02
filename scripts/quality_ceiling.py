"""The ground-truth quality ceiling for one translator arm (quality-ceiling ADR-01).

`goal.md` asks for a measurement behind the sentence "the outputs are only as good as the
visible targets". This script provides it. Each val translation and its own visible photo are
scored with the same no-reference scorers (`t2o.metrics.quality`). The result is one CSV row per
metric, holding the ratio translation ÷ visible with a paired image-bootstrap CI.

ADR-01 fixed every rule before any score existed, so none of them is a flag:

- **R is a ratio of pool means.** Each image's translation score is first averaged over the
  arm's seeds. The visible photo has one score, since it has no seeds.
- **The CI** is `paired_ratio_bootstrap`, with 10,000 resamples, alpha = 0.05 and seed 0.
- **The seed spread** is the sample sd of the per-seed R values. It needs at least two seeds.
- **The reading:** only CLIP-IQA is directional (R < 1 means below the target). Sharpness,
  noise and total variation are descriptive: a departure from 1 is a mismatch, never better or
  worse.
- **Native resolution, from disk.** Both pools load through one `_load`, and nothing is
  resized. A translation whose shape differs from its photo stops the run, because a gap there
  would measure resampling, not translation.

**Run directories, not exports**, as in `scripts/uncertainty_budget.py`. The template names
`runs/e3b-loop-s{seed}`, and the export is `<run>/stage<N>/translated/val/images`. The visible
val photos come from the manifest in the run's config snapshot, unless `--visible-dir` overrides
it. ModTr runs export at stage 0 only (record 030), so the stage export is checked for every
run before anything is scored.

Standalone script, not part of the `t2o` package; it owns its own `logging.basicConfig`.
"""

from __future__ import annotations

import argparse
import csv
import logging
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import yaml
from torch import Tensor

from t2o.analysis.aggregate import AggregationError, load_run
from t2o.analysis.resolvability import paired_ratio_bootstrap
from t2o.config.base import CONFIG_FILENAME
from t2o.data.dataset import load_image_tensor
from t2o.data.manifest import DatasetManifest, ManifestError
from t2o.metrics import quality
from t2o.metrics.fidelity import FidelityError, _index_by_stem, _paired_stems

logger = logging.getLogger(__name__)

LOG_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"

# Plan Q3's six arms; a typo would mislabel the record.
CELLS = ("e3b", "e3t", "modtr", "e3f", "modtr-flir", "e3md")

CLIP_IQA = "clip_iqa"
METRICS = (CLIP_IQA, "sharpness", "noise_sigma", "total_variation")
DIRECTIONAL, DESCRIPTIVE = "directional", "descriptive"  # ADR-01's two readings

# ADR-01's bootstrap, pre-registered. Changing it needs a superseding ADR, not a flag.
RESAMPLES = 10000
ALPHA = 0.05
BOOTSTRAP_SEED = 0

Scores = dict[str, dict[str, float]]  # metric -> image stem -> score


@dataclass(frozen=True, slots=True)
class Row:
    """One metric's ceiling for one arm."""

    cell: str
    metric: str
    reading: str  # directional (CLIP-IQA only) or descriptive (ADR-01)
    ratio: float  # seed-averaged translation pool mean ÷ visible pool mean
    ci_low: float
    ci_high: float
    seed_sd: float  # sample sd (ddof = 1) of the per-seed ratios
    translation_mean: float
    visible_mean: float
    pool: int  # val images every draw resamples
    seeds: str  # space-separated
    stage: int
    resamples: int
    alpha: float
    bootstrap_seed: int
    loop_template: str
    visible_dir: str


def _export(args: argparse.Namespace, seed: int) -> tuple[Path, Path]:
    """One seed's run directory and its val translations, checked before any scoring."""
    run = Path(args.loop_template.format(seed=seed))
    try:
        record = load_run(run)
    except AggregationError as error:
        raise SystemExit(f"{run}: {error}") from error
    if record.seed != seed:
        raise SystemExit(f"{run} was trained with seed {record.seed}, not {seed}")
    images = run / f"stage{args.stage}" / "translated" / "val" / "images"
    if not images.is_dir():
        held = sorted(path.parent.name for path in run.glob("stage*/translated"))
        raise SystemExit(
            f"{images} does not exist. {run} holds translated exports for {held or 'no stage'}; "
            "pass the --stage it holds (ModTr exports at stage 0 only)"
        )
    return run, images


def _visible_dir(args: argparse.Namespace, runs: Sequence[Path]) -> Path:
    """The val photos: `--visible-dir`, or the val split of the manifest the runs trained on."""
    if args.visible_dir is not None:
        return Path(args.visible_dir)
    # Plain YAML, as `load_run` reads it: older snapshots would fail `Config.load`.
    manifests = {
        str(yaml.safe_load((run / CONFIG_FILENAME).read_text())["data"]["manifest"]) for run in runs
    }
    if len(manifests) > 1:
        raise SystemExit(f"the runs trained on different manifests {sorted(manifests)}")
    try:
        return DatasetManifest.load(manifests.pop()).val_images
    except ManifestError as error:
        raise SystemExit(f"{error}; pass --visible-dir to name the val photos") from error


def _load(path: Path) -> Tensor:
    """The one decode both pools go through, so a translation and its photo are read alike."""
    return load_image_tensor(path, "RGB")


def _score(image: Tensor) -> dict[str, float]:
    # Looked up on the module at call time, so the tests can stand a stub in for CLIP-IQA.
    return {
        CLIP_IQA: quality.clip_iqa(image),
        "sharpness": quality.sharpness(image),
        "noise_sigma": quality.noise_sigma(image),
        "total_variation": quality.total_variation(image),
    }


def _score_pools(
    visible: Mapping[str, Path], translated: Mapping[int, Mapping[str, Path]]
) -> tuple[Scores, dict[int, Scores]]:
    """Every image's scores in both pools, stopping at the first size mismatch."""
    visible_scores: Scores = {metric: {} for metric in METRICS}
    seed_scores: dict[int, Scores] = {seed: {m: {} for m in METRICS} for seed in translated}
    for stem in sorted(visible):
        photo = _load(visible[stem])
        for metric, score in _score(photo).items():
            visible_scores[metric][stem] = score
        for seed, paths in translated.items():
            image = _load(paths[stem])
            if image.shape != photo.shape:
                raise SystemExit(
                    f"{paths[stem]} is {tuple(image.shape)}, but its visible photo "
                    f"{visible[stem]} is {tuple(photo.shape)}. ADR-01 scores both at native "
                    "resolution and resizes nothing"
                )
            for metric, score in _score(image).items():
                seed_scores[seed][metric][stem] = score
    return visible_scores, seed_scores


def _rows(
    args: argparse.Namespace,
    visible_dir: Path,
    visible: Scores,
    by_seed: Mapping[int, Scores],
) -> list[Row]:
    seeds = sorted(by_seed)
    rows: list[Row] = []
    for metric in METRICS:
        target = visible[metric]
        averaged = {
            stem: statistics.fmean(by_seed[seed][metric][stem] for seed in seeds) for stem in target
        }
        interval = paired_ratio_bootstrap(
            averaged, target, resamples=RESAMPLES, alpha=ALPHA, seed=BOOTSTRAP_SEED
        )
        visible_mean = statistics.fmean(target.values())
        seed_ratios = [
            statistics.fmean(by_seed[seed][metric].values()) / visible_mean for seed in seeds
        ]
        rows.append(
            Row(
                cell=args.cell,
                metric=metric,
                reading=DIRECTIONAL if metric == CLIP_IQA else DESCRIPTIVE,
                ratio=interval.ratio,
                ci_low=interval.low,
                ci_high=interval.high,
                seed_sd=statistics.stdev(seed_ratios),
                translation_mean=statistics.fmean(averaged.values()),
                visible_mean=visible_mean,
                pool=len(target),
                seeds=" ".join(str(seed) for seed in seeds),
                stage=args.stage,
                resamples=RESAMPLES,
                alpha=ALPHA,
                bootstrap_seed=BOOTSTRAP_SEED,
                loop_template=args.loop_template,
                visible_dir=str(visible_dir),
            )
        )
    return rows


def _write(csv_path: Path, rows: list[Row]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[f.name for f in fields(Row)])
        writer.writeheader()
        writer.writerows(asdict(row) for row in rows)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell", required=True, choices=CELLS, help="the arm scored")
    parser.add_argument(
        "--out", type=Path, default=Path("runs/quality-ceiling"), help="output root"
    )
    # Not defaulted: the arms ran different seed sets (e3t and ModTr 0 1 3, the others 0-5),
    # and a default would silently score a subset.
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument(
        "--loop-template",
        required=True,
        help="the arm's run directory per seed, e.g. runs/e3b-loop-s{seed} or runs/modtr-s{seed}",
    )
    # ModTr runs export only stage 0; the default fails fast on them, naming the stage held.
    parser.add_argument("--stage", type=int, default=3, help="the stage whose export is scored")
    # The snapshot's manifest path is the server's; on another machine it would not resolve.
    parser.add_argument(
        "--visible-dir",
        type=Path,
        default=None,
        help="the visible val photos; defaults to the val split of the runs' snapshot manifest",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)

    # Everything checkable without scoring is checked before the first image is read.
    csv_path = Path(args.out).resolve() / f"{args.cell}-quality-ceiling.csv"
    if csv_path.is_file():
        raise SystemExit(f"{csv_path} already holds a result; pass another --out")
    seeds = sorted(set(args.seeds))
    if len(seeds) < 2:
        raise SystemExit(f"--seeds {args.seeds}: the seed-spread column needs two seeds (ADR-01)")
    exports = {seed: _export(args, seed) for seed in seeds}
    visible_dir = _visible_dir(args, [run for run, _ in exports.values()])

    try:
        visible_index = _index_by_stem(visible_dir)
        indexes = {seed: _index_by_stem(images) for seed, (_, images) in exports.items()}
        paired = {seed: _paired_stems(index, visible_index) for seed, index in indexes.items()}
    except FidelityError as error:
        raise SystemExit(str(error)) from error
    stems = paired[seeds[0]]
    if any(other != stems for other in paired.values()):
        raise SystemExit("the seeds' exports cover different val images; re-export them")

    logger.info(
        "%s: scoring %d val images, the visible photo and %d seeds each",
        args.cell,
        len(stems),
        len(seeds),
    )
    visible, by_seed = _score_pools(
        {stem: visible_index[stem] for stem in stems},
        {seed: {stem: indexes[seed][stem] for stem in stems} for seed in seeds},
    )
    rows = _rows(args, visible_dir, visible, by_seed)
    _write(csv_path, rows)
    logger.info("wrote %s", csv_path)
    for row in rows:
        logger.info(
            "%s %s (%s): R = %.4f [%.4f, %.4f], seed sd %.4f",
            row.cell,
            row.metric,
            row.reading,
            row.ratio,
            row.ci_low,
            row.ci_high,
            row.seed_sd,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
