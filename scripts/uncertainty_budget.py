"""The uncertainty budget for one E3 cell: the server half of uncertainty-budget ADR-01.

`goal.md:93-95` asks for a GUM-style budget of the headline measurement, combining three terms:
training seeds, a bootstrap over val images, and the judge detectors. ADR-01 fixed every formula
before any number existed (`t2o.analysis.uncertainty`). This script feeds those formulas. For
each seed it re-scores the loop's and the control's stage export per image under both judges,
yolo11s (the reference) and RT-DETR-l. It then writes two budget rows for the cell: the loop's
absolute mAP@50, and the loop - control delta.

**Run directories, not exports.** The templates name `runs/e3b-loop-s{seed}`, and the export is
`<run>/stage<N>/translated`. A bare export template would leave no way back to `metrics.json`.
The run's config snapshot also says which arm it is, so swapped templates are refused rather than
flipping the delta's sign.

**A re-score that misses `metrics.json` stops the script**, as in `scripts/registration_report.py`.
Each judge re-scores the same export through the same `model.val()`, so the whole all-class pool
must reproduce what was recorded:

- yolo11s must reproduce the stage's `zero_shot.map50`, at the imgsz and batch in the run's
  snapshot;
- RT-DETR-l must reproduce `judges.rtdetr.zero_shot.map50`, which record 026 wrote through
  `t2o evaluate`'s defaults (640, batch 16).

Both checks run before `restrict_classes`, because the recorded value is all-class. A gap means a
different export or judge, or a stale `labels.cache`.

**One bootstrap pass per judge serves both quantities** (`seed_averaged_spread`). Each draw
scores loop and control for every seed. The CSV keeps both judges' values and image sds, and
names the judge that set u_image. That is ADR-01's disclosure for FLIR's epoch-1 RT-DETR (F187).
On FLIR, collapsed control seeds will dominate the delta's seed term (F186). That is the measured
result, not something to work around here.

**Not resumable**, like its parent `scripts/modtr_non_inferiority.py`. The sds need every seed's
records at once. One cell is at most about 24 val passes. The CSV is written once, at the end,
and an existing one is refused rather than overwritten.

Standalone script, not part of the `t2o` package; it owns its own `logging.basicConfig`, as
`scripts/margin_resolvability.py` does.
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

from scripts.modtr_non_inferiority import _class_ids
from scripts.registration_report import RESCORE_TOLERANCE
from t2o.analysis.aggregate import AggregationError, Arm, load_run, metric_value
from t2o.analysis.resolvability import SeedAveragedSpread, seed_averaged_spread
from t2o.analysis.uncertainty import Quantity, budget_row
from t2o.config.base import CONFIG_FILENAME
from t2o.data.manifest import DatasetManifest
from t2o.metrics import task
from t2o.metrics.task import ImageStats, map50_from_stats, restrict_classes

logger = logging.getLogger(__name__)

LOG_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"

CELLS = ("e3b", "e3t", "e3f", "e3md")  # ADR-01's four E3 cells; a typo would mislabel the record

REFERENCE = "yolo11s"
RTDETR = "rtdetr"  # the judge name record 026 wrote back under (`--judge rtdetr`)
JUDGES = (REFERENCE, RTDETR)  # REFERENCE first: it wins a tie for u_image
# Where each judge's whole-pool mAP@50 sits in one stage entry of `metrics.json`.
RECORDED_METRIC = {REFERENCE: "zero_shot.map50", RTDETR: f"judges.{RTDETR}.zero_shot.map50"}
# `t2o evaluate`'s defaults, which record 026's RT-DETR re-score ran at. A different batch
# changes the letterbox padding and so the score, which the re-score check would then refuse.
RTDETR_IMGSZ = 640
RTDETR_BATCH = 16

POINTS_PER_UNIT = 100.0  # `map50_from_stats` returns a fraction; the budget is in mAP points

Records = dict[int, dict[str, ImageStats]]  # training seed -> image stem -> record


@dataclass(frozen=True, slots=True)
class Pass:
    """One judge's val pass over one export, and the whole-pool score it must reproduce."""

    judge: str
    run: Path
    export: Path  # the stage's translated export, data.yaml
    weights: Path
    imgsz: int
    batch: int
    recorded: float  # the all-class mAP@50 `metrics.json` holds for this judge, a fraction


@dataclass(frozen=True, slots=True)
class Row:
    """One cell-by-quantity budget, in mAP points, with what each term was read from."""

    cell: str
    quantity: str
    seeds: str  # space-separated
    pool: int  # val images every draw resamples, with replacement
    yolo11s_value: float  # the seed-averaged value the paper reports (reference judge)
    rtdetr_value: float  # the same quantity under RT-DETR-l; only u_judge reads it
    s: float  # one run's seed spread, reported only; u_seed = s/√n is what enters u_c
    u_seed: float
    yolo11s_image_sd: float
    rtdetr_image_sd: float
    u_image: float  # the larger of the two image sds (ADR-01)
    u_image_judge: str  # which judge set u_image; FLIR's RT-DETR is an epoch-1 checkpoint (F187)
    u_judge: float
    u_c: float
    k: float
    expanded: float  # U = k·u_c
    resamples: int
    bootstrap_seed: int
    stage: int
    classes: str  # the class set every value is over, space-separated
    loop_template: str
    control_template: str
    yolo11s_weights: str
    rtdetr_weights: str


def _passes(args: argparse.Namespace, arm: Arm, seed: int) -> dict[str, Pass]:
    """Both judges' passes over one run's export, read and checked without a GPU."""
    template = args.loop_template if arm is Arm.LOOP else args.control_template
    run = Path(template.format(seed=seed))
    try:
        record = load_run(run)
        if record.arm is not arm:
            raise SystemExit(f"{run} is a {record.arm} run, but --{arm}-template names it")
        entry = next((s for s in record.stages if int(s["stage"]) == args.stage), None)
        if entry is None:
            raise SystemExit(f"{run} has no stage {args.stage}; stages {record.stage_indices}")
        recorded = {judge: metric_value(entry, metric) for judge, metric in RECORDED_METRIC.items()}
    except AggregationError as error:
        raise SystemExit(f"{run}: {error}") from error

    # Plain YAML, as `load_run` reads it: older snapshots would fail `Config.load`.
    reference = yaml.safe_load((run / CONFIG_FILENAME).read_text())["detector"]["reference"]
    settings = {
        REFERENCE: (args.reference_weights, int(reference["imgsz"]), int(reference["batch"])),
        RTDETR: (args.rtdetr_weights, RTDETR_IMGSZ, RTDETR_BATCH),
    }
    export = run / f"stage{args.stage}" / "translated" / "data.yaml"
    return {
        judge: Pass(judge, run, export, Path(weights), imgsz, batch, recorded[judge])
        for judge, (weights, imgsz, batch) in settings.items()
    }


def _score(args: argparse.Namespace, scored: Pass, ids: Sequence[int]) -> dict[str, ImageStats]:
    """One val pass, checked against `metrics.json` on the all-class pool, then restricted."""
    # Looked up on the module at call time, so the tests can stand a stub in for the GPU.
    records = task.collect_image_stats(
        weights=scored.weights,
        data_yaml=scored.export,
        imgsz=scored.imgsz,
        batch=scored.batch,
        device=args.device,
    )
    rescored = map50_from_stats(list(records.values()))
    if abs(rescored - scored.recorded) > RESCORE_TOLERANCE:
        raise SystemExit(
            f"{scored.run}: the {scored.judge} re-score reads {rescored:.4f} mAP50, but "
            f"metrics.json recorded {scored.recorded:.4f} ({RECORDED_METRIC[scored.judge]}). "
            "Check the export, the judge weights, and delete the export's labels.cache"
        )
    return restrict_classes(records, ids)


def _per_seed(arms: Mapping[Arm, Records]) -> dict[Quantity, dict[int, float]]:
    """Each quantity's per-seed value under one judge, in mAP points."""
    loop, control = (
        {seed: POINTS_PER_UNIT * map50_from_stats(list(r.values())) for seed, r in arms[a].items()}
        for a in (Arm.LOOP, Arm.CONTROL)
    )
    return {
        Quantity.LOOP_MAP50: loop,
        # The mean of these is the mean of per-seed differences, as in seed_averaged_bootstrap.
        Quantity.LOOP_MINUS_CONTROL: {seed: loop[seed] - control[seed] for seed in loop},
    }


def _image_sd(spread: SeedAveragedSpread, quantity: Quantity) -> float:
    return spread.candidate_sd if quantity is Quantity.LOOP_MAP50 else spread.delta_sd


def _rows(
    args: argparse.Namespace,
    scored: Mapping[str, Mapping[Arm, Records]],
    spreads: Mapping[str, SeedAveragedSpread],
) -> list[Row]:
    """One budget row per quantity, each term built as ADR-01 states it."""
    per_seed = {judge: _per_seed(scored[judge]) for judge in JUDGES}
    pool = len(next(iter(scored[REFERENCE][Arm.LOOP].values())))
    rows: list[Row] = []
    for quantity in Quantity:
        means = {judge: statistics.fmean(per_seed[judge][quantity].values()) for judge in JUDGES}
        sds = {judge: _image_sd(spreads[judge], quantity) for judge in JUDGES}
        image_judge = max(JUDGES, key=sds.__getitem__)  # the first maximum, so a tie is yolo11s
        budget = budget_row(
            args.cell,
            quantity,
            per_seed[REFERENCE][quantity],
            sds[image_judge],
            (means[REFERENCE], means[RTDETR]),
        )
        rows.append(
            Row(
                cell=budget.cell,
                quantity=str(budget.quantity),
                seeds=" ".join(str(seed) for seed in budget.seeds),
                pool=pool,
                yolo11s_value=means[REFERENCE],
                rtdetr_value=means[RTDETR],
                s=budget.s,
                u_seed=budget.u_seed,
                yolo11s_image_sd=sds[REFERENCE],
                rtdetr_image_sd=sds[RTDETR],
                u_image=budget.u_image,
                u_image_judge=image_judge,
                u_judge=budget.u_judge,
                u_c=budget.u_c,
                k=budget.k,
                expanded=budget.expanded,
                resamples=args.resamples,
                bootstrap_seed=args.bootstrap_seed,
                stage=args.stage,
                classes=" ".join(args.primary_classes),
                loop_template=args.loop_template,
                control_template=args.control_template,
                yolo11s_weights=str(args.reference_weights),
                rtdetr_weights=str(args.rtdetr_weights),
            )
        )
    return rows


def _write(csv_path: Path, rows: list[Row]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[f.name for f in fields(Row)])
        writer.writeheader()
        writer.writerows(asdict(row) for row in rows)


def _log(row: Row) -> None:
    logger.info(
        "%s %s: %.2f ± %.2f mAP points (k = %g; u_seed %.2f, u_image %.2f by %s, u_judge %.2f)",
        row.cell,
        row.quantity,
        row.yolo11s_value,
        row.expanded,
        row.k,
        row.u_seed,
        row.u_image,
        row.u_image_judge,
        row.u_judge,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell", required=True, choices=CELLS, help="the E3 cell budgeted")
    parser.add_argument(
        "--out", type=Path, default=Path("runs/uncertainty-budget"), help="output root"
    )
    # Not defaulted: the cells ran different seed sets (e3t 0 1 3, the others 0-5), and a
    # default would silently budget a subset.
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument(
        "--loop-template",
        required=True,
        help="the loop's run directory per seed, e.g. runs/e3b-loop-s{seed}",
    )
    parser.add_argument(
        "--control-template",
        required=True,
        help="the control's run directory per seed, e.g. runs/e3b-control-s{seed}",
    )
    parser.add_argument("--stage", type=int, default=3, help="the stage whose export is scored")
    # Not defaulted: each dataset has its own judges, and a wrong one is caught only by the
    # re-score check, after a val pass has been paid for.
    parser.add_argument(
        "--reference-weights", type=Path, required=True, help="the cell's yolo11s judge"
    )
    parser.add_argument("--rtdetr-weights", type=Path, required=True, help="its RT-DETR-l judge")
    parser.add_argument(
        "--primary-classes",
        nargs="+",
        help="the classes the budget is read on; defaults to every class in the exports. FLIR: "
        "bicycle car person (ADR-06); msrs-day: car_stop color_cone (F168)",
    )
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=0)
    parser.add_argument("--device", default=None, help="'cuda:0', 'cpu', or omit for auto")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)

    # Everything checkable without a GPU is checked before the first val pass.
    csv_path = Path(args.out).resolve() / f"{args.cell}-uncertainty-budget.csv"
    if csv_path.is_file():
        raise SystemExit(f"{csv_path} already holds a result; pass another --out")
    if len(set(args.seeds)) < 2:
        raise SystemExit(f"--seeds {args.seeds}: u_seed = s/√n needs at least two seeds (ADR-01)")
    for flag, weights in (
        ("--reference-weights", args.reference_weights),
        ("--rtdetr-weights", args.rtdetr_weights),
    ):
        if not Path(weights).is_file():
            raise SystemExit(f"{flag} not found: {weights}")
    passes = {
        (arm, seed): _passes(args, arm, seed)
        for arm in (Arm.LOOP, Arm.CONTROL)
        for seed in sorted(set(args.seeds))
    }
    manifests = {
        str(p[REFERENCE].export): DatasetManifest.load(p[REFERENCE].export) for p in passes.values()
    }
    args.primary_classes = args.primary_classes or next(iter(manifests.values())).class_names
    ids = _class_ids(args.primary_classes, manifests)

    scored: dict[str, dict[Arm, Records]] = {j: {Arm.LOOP: {}, Arm.CONTROL: {}} for j in JUDGES}
    for (arm, seed), by_judge in passes.items():
        logger.info("seed %d: re-scoring the %s export with %s", seed, arm, " and ".join(JUDGES))
        for judge, scored_pass in by_judge.items():
            scored[judge][arm][seed] = _score(args, scored_pass, ids)

    # ADR-01: both judges draw with the same bootstrap seed.
    spreads = {
        judge: seed_averaged_spread(
            scored[judge][Arm.LOOP],
            scored[judge][Arm.CONTROL],
            resamples=args.resamples,
            seed=args.bootstrap_seed,
        )
        for judge in JUDGES
    }
    rows = _rows(args, scored, spreads)
    _write(csv_path, rows)
    logger.info("wrote %s", csv_path)
    for row in rows:
        _log(row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
