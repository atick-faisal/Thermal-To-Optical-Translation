---
slug: uncertainty-budget
title: Uncertainty budget for the headline measurement
status: in-progress
created: 2026-11-21
---

# Uncertainty budget for the headline measurement

## Summary

The paper is framed for IEEE TIM as a characterised measurement procedure (`docs/goal.md:102-104`).
A measurement needs an uncertainty budget. `docs/goal.md:93-95` defines ours: for the headline
measurement (mAP@50 of a frozen judge on the translated image), a GUM-style budget combining three
components, built from existing runs:

- the spread across training seeds;
- a bootstrap over validation images;
- the spread across judge detectors.

It is the open row at `docs/roadmap.md:265-266`.

Two of the three components need no new measurement. Seed spread and judge spread can be read from
each run's `metrics.json`, which holds the yolo11s score and the `judges.rtdetr.*` re-score. The
image component is different: per-image stats are never saved to disk, so the bootstrap needs the
judge to re-score the existing stage-3 exports. No training is involved. It is a judge pass over
exports that already exist (Q5).

Coverage today is uneven:
- **Custom** (e3b seeds 0–5, e3t seeds 0, 1, 3) has image bootstraps of the loop-vs-control delta
  (record 027) and the loop-vs-ModTr delta (record 030).
- **FLIR** has only loop vs ModTr (records 031, 032).
- **msrs-day** has none.
- **No cell** has a single-arm bootstrap of the absolute score.

Two earlier findings make the combination rule matter. F192: seed spread is about as large as one
seed's image noise. F203: the judge term is partly a systematic level shift, not random scatter.
So the rule is fixed in an ADR before any number is computed.

This feature delivers the code: the budget maths and a server-facing script, both verified on
synthetic data on the Mac. The server re-score and its `/log-experiment` record follow it. They
are not tasks.

## Tech Stack / Approach

The repo's existing analysis pattern: pure maths in `src/t2o/analysis/`, a standalone
server-facing script in `scripts/`, and tests on synthetic `ImageStats` with a stubbed scorer. No
new dependency.

- **Budget maths:** a new `src/t2o/analysis/uncertainty.py`.
  - A frozen slots dataclass holds one budget row: cell, arm, quantity, the three standard
    uncertainties, the combined uncertainty, the expanded uncertainty and its coverage factor.
  - Pure functions turn each component into a standard uncertainty and combine them by the rule
    Q3 picks.
  - The image component uses the bootstrap's standard deviation directly. Deriving it from a
    percentile interval is avoided because it assumes normality.
  - It reuses `image_bootstrap`, `paired_image_bootstrap` and `seed_averaged_bootstrap`
    (`src/t2o/analysis/resolvability.py:111,148,198`). Their draw logic is extended or shared,
    never duplicated.
  - Every mAP goes through `map50_from_stats` (`src/t2o/metrics/task.py`), which keeps one AP
    path (invariant 1).
- **Bootstrap standard deviations (UNCERTAINTY-BUDGET-02):** the draw logic is shared with
  `seed_averaged_bootstrap` only. `image_bootstrap` and `paired_image_bootstrap` are untouched.
  No existing test pins an interval's value, so the byte-identity test's golden values are
  captured from the current code before the refactor. The delta stays the mean of per-seed
  differences, and the bootstrap standard deviation divides by n − 1, matching `seed_sd`.
- **Seed and judge components:** computed from the same per-image records as the image term,
  after `restrict_classes`. Under ADR-01 every export is re-scored by both judges anyway, so
  `metrics.json` serves only the re-score check below.
- **Image component:** per-image records come from `collect_image_stats`
  (`src/t2o/metrics/task.py:198`), with `device=` passed through from the script.
  - FLIR's primary uses `restrict_classes` (`:265`).
  - msrs-day's primary is its 2-class endpoint (car_stop, color_cone; F168).
- **Server script:** a new `scripts/uncertainty_budget.py`. It writes one CSV row per
  cell × arm × quantity.
  - Built on `scripts/modtr_non_inferiority.py`: seed templates, `--primary-classes`, the
    `task.collect_image_stats` stub seam, and a CSV written once and refused if present. Not
    resumable, like its parent. Each invocation covers one cell, so a crash costs at most about
    24 val passes.
  - Inputs are run-directory templates (`runs/e3b-loop-s{seed}`, `runs/e3b-control-s{seed}`)
    plus `--stage 3`, with the export derived as `<run>/stage<N>/translated`. A bare export
    template would leave no way to reach `metrics.json`. There is one weights flag per judge.
  - It checks every whole-pool re-score against the stored value, as
    `scripts/registration_report.py:206-233` does (`RESCORE_TOLERANCE`), on the all-class pool
    before `restrict_classes`:
    - yolo11s against the stage's `zero_shot.map50`, using the scorer's imgsz and batch from
      the config snapshot;
    - RT-DETR-l against `judges.rtdetr.zero_shot.map50`, which record 026 wrote for all 42
      loop and control exports through `t2o evaluate`'s defaults (640, batch 16).
  - Per judge, one bootstrap pass serves both quantities. Each draw scores loop and control
    for every seed, and the loop's seed mean and the seed-averaged delta both come from that
    one draw. This halves the CPU-bound `ap_per_class` work.
  - The CSV carries both judges' values and image standard deviations, plus which judge set
    u_image. That is ADR-01's disclosure for FLIR's epoch-1 RT-DETR (F187).
  - On FLIR, control seeds that collapsed will dominate the delta's seed term (F186). The record
    says so. It is the measured result, not a bug to work around.
  - It refuses unpaired images (`UnpairedImagesError`). Bootstraps are seeded, with 10,000
    resamples.
- **Tests:** they follow `tests/test_resolvability.py`, `tests/test_modtr_non_inferiority.py` and
  `tests/test_margin_resolvability.py`, on synthetic `ImageStats`, CPU, seconds.
- **ADR:** the combination rule and the judge-term treatment (Q3, Q4) go into this feature's
  `decisions.md` before the server run. This pre-registers them.

## Open Questions

## Resolved

### Q1: Which cells and arms does the budget cover?

- [x] The loop arm on all four E3 cells: e3b, e3t, e3f and e3md (recommended) — It covers the
  headline on every dataset. Leaving out the controls avoids F186, where mixing working and
  collapsed control seeds inflates the seed spread. It needs CPU re-scores of FLIR and msrs-day.
- [ ] Custom only (e3b, e3t) — Nothing new to re-score beyond the 153-image pool. But it leaves
  two of the three datasets without a budget, which a TIM reviewer will ask about.
- [ ] Every arm on every cell (loop, control, ModTr, and later the CycleGAN arms) — Complete, but
  it budgets collapsed controls and a paper-2 campaign that is still running. Several times the
  re-score cost.

### Q2: Which quantity is the budget for?

- [x] Both: each arm's absolute mAP@50, and the loop − control delta (recommended) — The absolute
  score is what `goal.md:93` names as the headline. The delta is what Margin and Transfer actually
  claim. Paired image draws make the delta's image term smaller than either arm's, and the
  reader should see that.
- [ ] Absolute mAP@50 only — Matches `goal.md`'s wording exactly. But it leaves the paper's
  comparative claims without a budget.
- [ ] The loop − control delta only — Matches the claims. But it budgets a quantity the goal does
  not call the headline, and judge levels differ in absolute terms (F185).

### Q3: How do the three components combine?

- [x] GUM quadrature, u_c = √(u_seed² + u_image² + u_judge²), expanded U = 2·u_c (recommended) —
  This is what `goal.md` names ("GUM-style") and what TIM readers expect. It assumes the
  components are independent, which is plausible: seeds, images and judges vary on separate
  axes. The ADR states that assumption.
- [ ] Report the three components side by side, uncombined — No independence assumption. But
  this is not a budget in the GUM sense, and it leaves the reader to combine them.
- [ ] A nested bootstrap that resamples seeds and images together, with the judge in quadrature —
  Empirical for two of the axes. But with only 3 seeds on e3t and FLIR, resampling seeds is
  coarse, and the judge term still needs a formula.

### Q4: How is the judge term treated, given only two judges?

- [x] Type B: half the yolo11s–RT-DETR gap ÷ √3 (a rectangular distribution between the two
  judges) (recommended) — The standard GUM treatment for "the true value lies somewhere between
  two bounds". It is honest about having n = 2, and it does not pretend that two judges are a
  sample.
- [ ] Type A: the sample standard deviation of the two judges — Mechanical, but with n = 2 it is
  just |gap|/√2, with one degree of freedom, and it looks more certain than it is.
- [ ] A systematic offset reported beside the budget, outside u_c — F203 shows the judge shifts
  arms by different amounts (+9.52 for ModTr, about +1.4 for E3 arms), which looks more like a
  bias than scatter. But keeping it out of u_c leaves the third component the goal names
  outside the budget.

### Q5: Where does the image re-score run while the GPUs are busy?

- [x] On GPU now — The GPUs are free (Atick, 2026-11-21), so the fast, proven path (about
  3 min a val pass, record 027) costs no wait. The script keeps `--device`, so a CPU pass is
  still possible if a GPU gets busy again.
- [ ] On CPU now, starting with one timed FLIR pass (recommended) — `goal.md`'s "built from
  existing runs" holds, and the GPUs stay with CycleGAN. If one FLIR RT-DETR-l pass takes too
  long, the runbook switches to `--device cuda` once the campaign ends. This needs no code
  change.
- [ ] Wait for the GPUs after the CycleGAN campaign — Fast and proven (about 3 min a val pass,
  record 027). But it waits up to a week behind 6 runs of about 18 h each, close to the
  2027-01-31 deadline.

## Out of Scope

- **No new training, seeds or judges.** e3t stays at n = 3 seeds (e3b, e3f and e3md have 6), and
  the judge term stays at two judges. The budget states how thin those are. It does not fix them. (A Non-Goal-adjacent
  call: the paper is the goal, and more seeds were already declined for F213 and the FLIR
  registration half.)
- **No retraining of the FLIR RT-DETR judge.** It stays the epoch-1 checkpoint (F187). The
  budget discloses that.
- **No change to the training pipeline to save per-image stats.** The re-score is a one-off
  analysis read, not a new artefact every run writes.
- **No held-out test split.** Val stays the reporting split, as settled in `docs/goal.md`
  Constraints, and the budget's wording carries that limitation.
- **No edits to past records.** What the budget does to F192, F203 or F212 goes in the findings
  ledger's `Status` and `Acts on` cells via `/log-experiment`.
- **Not the quality ceiling or the field check.** Those are separate `goal.md` obligations with
  their own feature.
- **The roadmap tick is not a task here.** The row closes when the record lands.
