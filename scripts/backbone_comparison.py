"""Two translator backbones, same arms and seeds -> one pasteable comparison block.

Written for CycleGAN against e3f's pix2pix on FLIR (feature `cyclegan-direct-flir`, plan Q1):
CycleGAN's two-stage campaign read against the stage 0 and stage 1 rows of e3f's four-stage one.
Record 042 did that comparison by hand, on the 4-class mean only, because the logs carry no
per-class AP. This script reads both campaigns' `metrics.json` and gives the 3-class primary.

**Why not a campaign in `scripts/campaign_report.py`.** That report's endpoint is loop - control
*inside one* run set, delegated to `t2o aggregate` and its `pair_runs`. The endpoint here is
candidate - baseline *per arm*, across two run sets, paired by (arm, seed). So this is a thin
script over the same loaders (`t2o.analysis.aggregate`), not a ninth section of that one.

**The two run sets must not overlap.** `runs/e3f-*` also matches `runs/e3f-cyclegan-*`, so a
glob that is one word too broad would put CycleGAN on both sides of its own comparison.

**Collapsed and unfinished runs are flagged, never dropped** (F140: on FLIR, collapse is a draw,
not an arm). A run missing a requested stage is unfinished. A stage row whose 4-class zero-shot
mAP50 is below 0.02 is collapsed, the threshold F139 counted record 016's collapses with. Both
stay in the table, as in record 042, and a `*` marks any per-seed difference that has a
collapsed side.

**Read it as candidate vs baseline only, never against raw thermal** (plan, How to read the
result). At n = 3 the sign-flip p cannot go below 0.25; it is printed so that floor is visible,
not as a test.

Standalone script, not part of the `t2o` package -- it owns its own `logging.basicConfig`.
"""

from __future__ import annotations

import argparse
import logging
import statistics
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from t2o.analysis.aggregate import (
    AggregationError,
    Arm,
    RunRecord,
    add_primary_mean,
    load_run,
    metric_is_recorded,
    metric_value,
    sign_flip_p_value,
)
from t2o.cli import _expand_run_globs

logger = logging.getLogger(__name__)

# F139's collapse rule: a stage row below 0.02 4-class zero-shot mAP50 (record 016).
COLLAPSE_METRIC = "zero_shot.map50"
COLLAPSE_MAP50 = 0.02

PRIMARY_METRIC = "zero_shot.primary_map50"
FAITHFULNESS_METRICS = (
    "faithfulness.false_object_rate",
    "faithfulness.missed_object_rate",
    "faithfulness.detection_consistency",
)


@dataclass(frozen=True, slots=True)
class Comparison:
    """One metric at one (arm, stage), for each side: seed -> value, every seed that has one."""

    arm: Arm
    stage: int
    metric: str
    candidate: Mapping[int, float]
    baseline: Mapping[int, float]

    @property
    def seeds(self) -> tuple[int, ...]:
        """The seeds both sides recorded: the only ones a paired difference exists for."""
        return tuple(sorted(set(self.candidate) & set(self.baseline)))

    @property
    def differences(self) -> tuple[float, ...]:
        """Candidate - baseline, in `seeds` order."""
        return tuple(self.candidate[seed] - self.baseline[seed] for seed in self.seeds)


def _stage(run: RunRecord, stage: int) -> dict[str, object] | None:
    return next((record for record in run.stages if int(record["stage"]) == stage), None)


def is_collapsed(run: RunRecord, stage: int) -> bool:
    """Whether this stage row collapsed by F139's rule. A missing stage is unfinished, not this."""
    record = _stage(run, stage)
    if record is None or not metric_is_recorded(record, COLLAPSE_METRIC):
        return False
    return metric_value(record, COLLAPSE_METRIC) < COLLAPSE_MAP50


def index_runs(runs: Sequence[RunRecord], side: str) -> dict[tuple[Arm, int], RunRecord]:
    """Key runs by (arm, seed), refusing two runs in one cell.

    Two runs in one cell is what a launch that forgot `--name` leaves behind. Keeping either
    one silently would pair a seed against a run nobody chose.
    """
    cells: dict[tuple[Arm, int], RunRecord] = {}
    for run in runs:
        cell = (run.arm, run.seed)
        if cell in cells:
            raise AggregationError(
                f"{side}: two runs claim arm={run.arm} seed={run.seed}: "
                f"{cells[cell].path} and {run.path}"
            )
        cells[cell] = run
    return cells


def compare(
    candidate: Mapping[tuple[Arm, int], RunRecord],
    baseline: Mapping[tuple[Arm, int], RunRecord],
    metric: str,
    stages: Sequence[int],
) -> list[Comparison]:
    """One `Comparison` per (arm, stage), with each side's recorded values by seed."""

    def values(side: Mapping[tuple[Arm, int], RunRecord], arm: Arm, stage: int) -> dict[int, float]:
        found: dict[int, float] = {}
        for (run_arm, seed), run in side.items():
            record = _stage(run, stage)
            if run_arm is arm and record is not None and metric_is_recorded(record, metric):
                found[seed] = metric_value(record, metric)
        return found

    return [
        Comparison(
            arm=arm,
            stage=stage,
            metric=metric,
            candidate=values(candidate, arm, stage),
            baseline=values(baseline, arm, stage),
        )
        for arm in (Arm.CONTROL, Arm.LOOP)
        for stage in stages
    ]


def _spread(values: Sequence[float]) -> str:
    if not values:
        return "not recorded"
    if len(values) == 1:
        return f"{values[0]:.4f}"
    return f"{statistics.mean(values):.4f} ± {statistics.stdev(values):.4f}"


def _completeness(
    names: tuple[str, str],
    sides: tuple[Mapping[tuple[Arm, int], RunRecord], ...],
    stages: Sequence[int],
) -> None:
    logger.info("\n== COMPLETENESS -- read this first")
    logger.info(
        "%-9s %-30s %-8s %4s  %-14s %s", "backbone", "run", "arm", "seed", "stages", "flags"
    )
    unfinished: list[str] = []
    collapsed: list[str] = []
    for name, side in zip(names, sides, strict=True):
        for (arm, seed), run in sorted(side.items()):
            missing = [stage for stage in stages if stage not in run.stage_indices]
            down = [stage for stage in stages if is_collapsed(run, stage)]
            flags = [f"UNFINISHED, no stage {missing}"] if missing else []
            flags += [f"COLLAPSED at stage {down}"] if down else []
            unfinished += [f"{name} {run.name}"] if missing else []
            collapsed += [f"{name} {run.name} stage {stage}" for stage in down]
            logger.info(
                "%-9s %-30s %-8s %4d  %-14s %s",
                name,
                run.name,
                arm.value,
                seed,
                list(run.stage_indices),
                "; ".join(flags) or "ok",
            )
    logger.info(
        "\ncompleteness: %d runs; unfinished: %s; collapsed rows (%s < %.2f): %s",
        sum(len(side) for side in sides),
        ", ".join(unfinished) or "none",
        COLLAPSE_METRIC,
        COLLAPSE_MAP50,
        ", ".join(collapsed) or "none",
    )


def _table(
    rows: Sequence[Comparison],
    names: tuple[str, str],
    sides: tuple[Mapping[tuple[Arm, int], RunRecord], ...],
) -> None:
    logger.info("\n== %s -- %s - %s, paired by seed", rows[0].metric, *names)
    logger.info(
        "%-8s %5s %2s  %-17s %-17s %8s %6s  %s", "arm", "stage", "n", *names, "diff", "p", "seeds"
    )
    for row in rows:
        seeds = row.seeds
        # Each side's spread is over the paired seeds, so the two columns describe the same
        # draws the difference does. With nothing paired, each side shows what it has.
        cand = [row.candidate[s] for s in seeds] if seeds else list(row.candidate.values())
        base = [row.baseline[s] for s in seeds] if seeds else list(row.baseline.values())
        if not seeds:
            logger.info(
                "%-8s %5d %2d  %-17s %-17s %8s %6s  unpaired",
                row.arm.value,
                row.stage,
                0,
                _spread(cand),
                _spread(base),
                "--",
                "--",
            )
            continue
        per_seed = ", ".join(
            f"s{seed} {difference:+.4f}"
            + ("*" if any(is_collapsed(side[(row.arm, seed)], row.stage) for side in sides) else "")
            for seed, difference in zip(seeds, row.differences, strict=True)
        )
        logger.info(
            "%-8s %5d %2d  %-17s %-17s %+8.4f %6.3f  %s",
            row.arm.value,
            row.stage,
            len(seeds),
            _spread(cand),
            _spread(base),
            statistics.mean(row.differences),
            sign_flip_p_value(row.differences),
            per_seed,
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidate",
        nargs="+",
        required=True,
        help="the new backbone's run directories or quoted globs, e.g. 'runs/e3f-cyclegan-*'",
    )
    parser.add_argument(
        "--baseline",
        nargs="+",
        required=True,
        help="the baseline's run directories or quoted globs, e.g. 'runs/e3f-control-s*' "
        "'runs/e3f-loop-s*' -- never 'runs/e3f-*', which also matches the CycleGAN runs",
    )
    parser.add_argument(
        "--names",
        nargs=2,
        default=("cyclegan", "pix2pix"),
        metavar=("CANDIDATE", "BASELINE"),
        help="column labels for the two sides",
    )
    parser.add_argument(
        "--stages", nargs="+", type=int, default=[0, 1], help="the stages to compare"
    )
    parser.add_argument(
        "--primary-classes",
        nargs="+",
        required=True,
        help="the class subset of the headline mAP50, e.g. bicycle car person",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    # Bare format onto stdout: the output is a block to paste, not timestamped chatter.
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)

    candidate_dirs = _expand_run_globs(args.candidate)
    baseline_dirs = _expand_run_globs(args.baseline)
    overlap = {path.resolve() for path in candidate_dirs} & {
        path.resolve() for path in baseline_dirs
    }
    if overlap:
        parser.error(
            "--candidate and --baseline share runs: "
            + ", ".join(sorted(str(path) for path in overlap))
        )

    names: tuple[str, str] = (args.names[0], args.names[1])
    loaded = [load_run(path) for path in candidate_dirs], [load_run(path) for path in baseline_dirs]
    for runs in loaded:
        add_primary_mean(runs, args.primary_classes)
    sides = (index_runs(loaded[0], names[0]), index_runs(loaded[1], names[1]))

    logger.info("BACKBONE COMPARISON -- %s vs %s, paired by (arm, seed)", *names)
    logger.info("%s: %s (%d runs)", names[0], " ".join(args.candidate), len(sides[0]))
    logger.info("%s: %s (%d runs)", names[1], " ".join(args.baseline), len(sides[1]))
    logger.info("primary classes: %s", "/".join(args.primary_classes))
    _completeness(names, sides, args.stages)

    for metric in (PRIMARY_METRIC, *FAITHFULNESS_METRICS):
        _table(compare(*sides, metric, args.stages), names, sides)
    logger.info("\n* = a collapsed side. Read as %s vs %s only, never vs raw thermal.", *names)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
