# Uncertainty budget for the headline measurement — Decisions

## ADR-01 — The uncertainty budget's measurement model: quadrature of three GUM terms, with k = 2

**Date:** 2026-11-21
**Status:** accepted
**Tasks:** UNCERTAINTY-BUDGET-02, UNCERTAINTY-BUDGET-03, UNCERTAINTY-BUDGET-04

**Context**
`goal.md:93-95` requires a GUM-style uncertainty budget for the headline measurement (mAP@50 of a
frozen judge on the translated image). It has three parts: seeds, a bootstrap over validation
images, and the judge detectors. The TIM framing (`goal.md:102-104`) is what makes it a
requirement.

Three facts make the combination rule a decision rather than arithmetic:
- Seed spread is about as large as one seed's image noise (F192).
- The judge shifts arms by different amounts (F203: +9.52 for ModTr, about +1.4 for E3 arms).
- e3t has only 3 seeds (e3b, e3f and e3md have 6), and there are only two judges.

Any rule picked after seeing the numbers could be tuned to them, so this one is fixed before the
first budget is computed.

**Decision**

*What is budgeted.* On each of the four E3 cells (e3b, e3t, e3f, e3md), two quantities, each on
the cell's primary classes:
- the loop's absolute mAP@50;
- the loop − control delta.

*The three standard uncertainties, in mAP points.*
- **u_seed = s/√n.** Here s is the sample standard deviation (ddof = 1) of the per-seed values
  under the reference judge (yolo11s), and n is the number of seeds. This is the uncertainty of
  the seed mean the paper reports.
  - s itself is reported in its own column, as the spread a single training run would show. It
    does not enter u_c.
  - At n = 1, u_seed is undefined and the code raises an error.
- **u_image = the larger of the two judges' bootstrap standard deviations.** For each judge
  (yolo11s and RT-DETR-l), take the standard deviation of the seed-averaged quantity over 10,000
  seeded image resamples.
  - Within one judge, a single draw of image indices serves every seed and both arms.
  - Both judges use the same bootstrap seed.
- **u_judge = |yolo11s − RT-DETR-l| ÷ (2√3).** Type B, rectangular. It is applied to the two
  judges' seed-averaged values of the same quantity.

*How they combine.*
- **u_c = √(u_seed² + u_image² + u_judge²)**, assuming the three terms are independent.
- **U = 2·u_c**, reported as a nominal 95% coverage interval.

**Alternatives considered**
- *Quantity: absolute mAP@50 only.* Lost because the paper's comparative claims (Margin,
  Transfer) would have no budget.
- *Quantity: the delta only.* Lost because `goal.md` names the absolute judged mAP as the
  headline.
- *Scope: custom only.* Lost because two of three datasets would go unbudgeted.
- *Scope: every arm on every cell.* Lost because it would budget collapsed controls (F186) and a
  paper-2 campaign, at several times the cost.
- *Combination: three terms side by side, uncombined.* Lost because that is not a GUM budget, and
  it hands the combining to the reader.
- *Combination: a nested bootstrap over seeds and images.* Lost because resampling 3 seeds is
  coarse, and the judge term would still need a formula.
- *Judge term: Type A sample standard deviation.* Lost because at n = 2 it is |gap|/√2 with one
  degree of freedom, which looks more certain than it is.
- *Judge term: a systematic offset kept outside u_c.* Lost because it leaves one of the goal's
  three named terms out of the budget.
- *Seed term: s/√n alone, or s alone.* Lost to reporting both. s/√n alone hides the single-run
  spread a practitioner would see. s alone budgets a value the paper never reports.
- *Image term: yolo11s only.* Lost to taking the larger of the two judges. One judge's image noise
  could understate the other's.
- *Image term: the average of both judges.* Lost because averaging would mix a smaller term into
  a value the conservative rule should bound.

**Consequences**
- **Every export is re-scored twice, once by each judge.**
  - That doubles the server pass.
  - UNCERTAINTY-BUDGET-04 must also save RT-DETR's per-image records, not only read its
    whole-pool score from `metrics.json`.
- **FLIR's image term may come from an unreliable judge.** FLIR's RT-DETR judge is an epoch-1
  checkpoint (F187). If it has the larger standard deviation, the record must say so.
- **The coverage is only nominal at n = 3.** k = 2 assumes many effective degrees of freedom. With
  3 seeds, Welch–Satterthwaite would give a much larger k. So on e3t, U covers less than 95%. The record states this rather than correcting k, which the plan's Q3 fixed at 2.
- **The independence assumption is stated, not tested.** The judge term is partly systematic
  (F203), so quadrature may understate u_c where judges disagree by arm.
- **The budget row grows a column.** UNCERTAINTY-BUDGET-03's dataclass carries s alongside u_seed.
