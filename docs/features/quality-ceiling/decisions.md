# Ground-truth quality ceiling — Decisions

## ADR-01 — The quality ceiling's measurement rule: ratio of pool means, with only CLIP-IQA read as directional

**Date:** 2026-11-24
**Status:** accepted
**Tasks:** QUALITY-CEILING-01, QUALITY-CEILING-04, QUALITY-CEILING-05

**Context**
The plan settled two things:
- the ceiling is a paired translation ÷ visible ratio (Q1);
- each image's scores are averaged over seeds, with seed spread as a side column (Q4).

It left the exact rule open. That covers which ratio statistic, how each metric's ratio is read,
what the spread column holds, and which CLIP-IQA prompts are scored. Choosing any of these after
the scores are visible would let the result choose its own rule (F192). This entry fixes the rule
before QUALITY-CEILING-05's server run produces a number.

**Decision**
- **Scorers and prompt:**
  - The scorers are sharpness (variance of the Laplacian), noise (median-absolute-deviation sigma
    of the high-pass residual), total variation, and CLIP-IQA.
  - CLIP-IQA uses the `piq` model `clip_iqa` (plan Q6), scored with the default `"quality"`
    prompt pair only ("Good photo." vs "Bad photo.").
- **The ratio:** for each arm and metric, R = mean over images of the translation score ÷ mean
  over images of the visible score.
  - Each image's translation score is first averaged over that arm's seeds.
  - The visible photo has one score per image, since it has no seeds.
  - It is a ratio of pool means, never a mean or median of per-image ratios.
- **Reading:**
  - **CLIP-IQA is the only directional metric.** R < 1 means the translations score below their
    own visible targets.
  - **Sharpness, noise and total variation are descriptive.** R = 1 means the translation matches
    the target's statistic. A departure in either direction is reported as a departure, never as
    better or worse.
- **Confidence interval:**
  - A paired percentile bootstrap over images, in which every resample draws the same stems for
    both pools.
  - Each resample draws n out of n from all val images, with 10,000 resamples, alpha = 0.05 and
    seed = 0.
  - Stems are sorted before drawing, so a fixed seed reproduces the interval.
- **Seed-spread column:** compute R separately for each seed, then report the sample standard
  deviation (ddof = 1) across seeds, the same s as the uncertainty budget's ADR-01. With one seed
  the column is undefined and the script raises, not reports 0.
- **Scoring conditions:**
  - Images are scored on the val split, at native resolution, from the files on disk.
  - Both pools load through `load_image_tensor` (`src/t2o/data/dataset.py:75`), and nothing is
    resized.
  - A size mismatch between a translation and its visible photo stops the run.

**Alternatives considered**
- **Mean of per-image ratios.** It is readable per image, but a near-zero visible score (the
  sharpness or TV of a flat-sky frame) blows it up, so a handful of images would decide the
  result.
- **Median of per-image ratios.** It is robust to those blow-ups, but a median's bootstrap CI is
  lumpy on 153 images, and it reads less naturally as "the pool reaches X% of the target".
- **Every metric gets a direction**, with noise and TV inverted so all ratios read as "fraction
  of the ceiling reached". It is uniform, but it would score a blurry translation's low noise and
  low TV as better, which is the reverse of what it means.
- **Raw ratios with no committed reading.** It avoids choosing in advance, but choosing in
  advance is the point of this entry.
- **Min-max range for seed spread.** It is easy to read, but not comparable with the uncertainty
  budget's s.
- **s/√n for seed spread.** It matches the seed-averaged R, but it hides how much a single
  training run varies. The uncertainty budget reported both for this reason, and here the CI
  already covers the uncertainty of the mean.
- **More CLIP-IQA prompts** ("sharpness" and "noisiness", or "natural" and "real"). They would
  cross-check the weight-free trio or speak to invented detail, but they add columns to defend to
  a measurement journal, and the weight-free trio already measures sharpness and noise.
- **An `n = 100` bootstrap**, the default in `paired_image_bootstrap`. That default was sized for
  a held-out test split this set doesn't have. Val is the reporting split, so all of it is drawn.

**Consequences**
- **Only CLIP-IQA can be said to be "below the ceiling".** Sharpness, noise and TV can show a
  mismatch but cannot carry that claim. If CLIP-IQA's R crosses 1, the paper has no directional
  ceiling result to fall back on.
- **The pool mean leans toward high-scoring images.** A few very sharp or textured frames weigh
  more in R than flat ones, so R describes the pool, not the typical image.
- **The target's own flaws count as part of the target.** Any compression artifacts or sensor
  noise in the visible photos feed into the ceiling, because nothing is cleaned or resized first.
  If the visible photos are JPEG-sourced, as the explorer read but nobody has checked, the noise
  estimate and CLIP-IQA include JPEG artifacts. The paper has to say so.
- **CLIP-IQA's model was built on natural photos, not aerial power-line imagery.** Its absolute
  score may be off for this domain. Only the ratio between two pools from the same domain is
  interpreted.
- **The seed spread is weak for turbo,** which has 3 seeds (0, 1 and 3 in record 043). A
  single-seed arm cannot be reported with this column at all.
- **The bootstrap CI covers which images were drawn, not which training seed.** Seed variation
  appears only in the side column and is not combined into the interval.
