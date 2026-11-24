---
slug: quality-ceiling
title: Ground-truth quality ceiling
status: in-progress
created: 2026-11-24
---

# Ground-truth quality ceiling

## Summary

The paper says the translated images "are only as good as the visible targets", but nothing
measures how good those targets are. `docs/goal.md:96-98` asks for that measurement: no-reference
quality scores, sharpness and noise of the real visible photos, set against the same scores on the
translations. This feature adds the scorer and a standalone script. The script re-scores
translation exports that already exist under `runs/` on the server against the real visible
validation photos, and it writes a CSV with image-bootstrap confidence intervals. Nothing is
trained. It also gives the absolute-fidelity story of F08 (PSNR about 15.5 and FID about 90 while
detection reaches 0.87, record 003) a target-side number to stand against. The server run happens
between tasks. Its result becomes a record through `/log-experiment` and closes the roadmap row at
`docs/roadmap.md:267`.

## Tech Stack / Approach

- **New pure metrics, `src/t2o/metrics/quality.py`.** These are per-image no-reference scores
  that take one image and return one float. Every batch-averaging torchmetrics class is called one
  image at a time, so the bootstrap has one score per image to resample. The weight-free part
  needs only torch: sharpness (variance of the Laplacian), noise (a median-absolute-deviation
  estimate of sigma on the high-pass residual) and `torchmetrics.functional.image.total_variation`.
  The learned scorer is CLIP-IQA (Q2), through torchmetrics' `CLIPImageQualityAssessment` with
  its default `model_name_or_path="clip_iqa"`, which is the CLIP-IQA paper's own ResNet-50 CLIP
  loaded by `piq` (Q6). That adds **`piq>=0.8` as a new dependency**, which the human approved
  through Q6. Its weights download from piq's release URL, so they are copied to the server cache
  once, and the Mac tests stub the model. torchmetrics ships no BRISQUE or NIQE. Its only learned
  no-reference scorers are ARNIQA (`torchmetrics/image/arniqa.py`) and CLIP-IQA.
- **Image loading and pairing reused from `src/t2o/metrics/fidelity.py`:** `_index_by_stem`
  (:168), `_paired_stems` (:178) and `load_image_tensor`, as imported there. Scores are taken from
  **images on disk**: the PNGs `engine/export.py` wrote, never float tensors. The reason is the one
  fidelity.py's docstring gives: those bytes are what every reported mAP was scored on.
- **A bootstrap for a per-image scalar.** `src/t2o/analysis/resolvability.py`'s
  `paired_image_bootstrap` (:122) and `image_bootstrap` (:159) are built around `ImageStats` and
  `map50_from_stats`, so neither can resample a plain float per image. Add a small sibling there
  for a paired per-image scalar delta, with the same seeding and stem sorting. Do not reshape the
  existing two.
- **Script shape from `scripts/uncertainty_budget.py`:**
  - `--cell` and a `--*-template` with `{seed}`, resolving to `<run>/stage<N>/translated`
    (:127-152);
  - refusing to overwrite the output CSV (:304-352);
  - `logging.basicConfig` owned by the script;
  - run discovery through `src/t2o/analysis/aggregate.py`'s `load_run`.

  The new script is `scripts/quality_ceiling.py`, tested by `tests/test_quality_ceiling.py` on
  synthetic PNG pools built with `tmp_path_factory`.
- **Resize parity is a correctness check, not a detail.** The visible photos come from JPEGs and
  are not 640×480 natively. The visible pool has to pass through the same resize as the exports
  before it is scored. Otherwise the gap measures resampling, not translation quality. The script
  loads both pools through one path and fails fast on a size mismatch.
- **The server arms already exist** (record 043's commands and the ModTr records):
  - `runs/e3b-loop-s{seed}`: pix2pix, custom;
  - `runs/e3t-loop-s{seed}`: turbo, custom;
  - `runs/modtr-s{seed}`: ModTr, custom;
  - `runs/e3f-loop-s{seed}`: pix2pix, FLIR;
  - `runs/modtr-flir-s{seed}`: ModTr, FLIR;
  - `runs/e3md-loop-s{seed}`: pix2pix, MSRS-day.

  ModTr's export layout (`stage<N>/translated` or otherwise) is not yet checked. The script task
  checks it first.
- **House style** (AGENTS.md): a "why" module docstring, frozen slotted dataclasses for results,
  a custom `QualityCeilingError`, %-style lazy logging, and a failure-mode comment on every flag.

## Open Questions

## Resolved

### Q1: What number is "the ceiling"?

- [x] Paired ratio against the visible photo (recommended) — score each translation and its own
  visible photo with the same scorer, then report each metric's translation ÷ visible with a
  paired image-bootstrap CI. That puts the "only as good as the targets" sentence directly into
  numbers. Full-reference LPIPS and FID stay where they are (F08, record 003) and are cited, not
  recomputed.
- [ ] Two unpaired pools, raw scores side by side — simplest, but every reader has to do the
  comparison themselves, and an unpaired CI is wider than a paired one on the same 153 images.
- [ ] Paired ratio plus recomputed full-reference metrics — one table holds everything, but it
  recomputes what F08 already reports, and it puts a second fidelity path next to `t2o fidelity`
  (invariant 1).

### Q2: Which scorers make up the "no-reference quality score"?

- [ ] Weight-free trio plus ARNIQA from torchmetrics (recommended) — sharpness, noise and total
  variation, plus one learned no-reference score, which is what goal.md names. It adds no new
  dependency. ARNIQA's weights must be copied to the server cache once, and the Mac tests stub it,
  as `tests/` already stubs the detector.
- [ ] Weight-free trio only — the smallest and fully testable on CPU, with nothing to download.
  It drops goal.md's "quality scores" down to signal statistics, and a TIM reviewer may ask where
  the IQA score is.
- [ ] Add `pyiqa` (or `piq`) for BRISQUE and NIQE — these are the classic scores TIM reviewers
  know by name. It is a new dependency, which per CLAUDE.md is a conversation first, and NIQE and
  BRISQUE were fitted on natural photos, not aerial power-line imagery.
- [x] Weight-free trio plus CLIP-IQA — a learned score with a text-prompt story. It needs a CLIP
  checkpoint download, and `piq` for torchmetrics' import guard, so it costs more than ARNIQA for
  no clear gain.

### Q3: Which datasets and translators?

- [x] Every dataset with a translator: custom (pix2pix, turbo, ModTr), FLIR (pix2pix, ModTr) and
  MSRS-day (pix2pix) (recommended) — re-scoring costs minutes per arm, and C4's per-dataset
  bracket wants a ceiling for each set. MSRS-day's clean visible photos also give a contrast that
  makes the custom set's ceiling readable.
- [ ] Custom and FLIR only — the two sets the Margin rows report. It skips MSRS-day, where there
  is no ModTr arm to compare against.
- [ ] Custom only — the power-line set is where "the targets limit us" matters most, because the
  custom labels were drawn on visible. It leaves FLIR and MSRS-day without a ceiling for C4.

### Q4: How are seeds handled?

- [x] Average each image's score over seeds, then image-bootstrap; report seed spread as a side
  column (recommended) — the same shape as record 043's seed mean. One CI per arm, with the seed
  variation still visible.
- [ ] Report each seed separately — the most transparent, but six rows per arm, and a reader has
  to pool them anyway.
- [ ] One seed per arm (s0) — the cheapest, but it hides whether the ceiling moves with the
  training draw, and record 043 already showed the seed term is not negligible.

### Q5: Where does the evaluation live?

- [x] New `scripts/quality_ceiling.py` over pure functions in `src/t2o/metrics/quality.py`
  (recommended) — matches the standalone-analysis pattern (`uncertainty_budget.py`,
  `backbone_comparison.py`), keeps the scorer importable and unit-testable, and leaves the
  training-time evaluation path untouched.
- [ ] A new `t2o quality` subcommand in `cli.py`, next to `t2o fidelity` (:138-155) — it sits
  beside fidelity for discoverability, but `cli.py` is the experiment entrypoint, and this is a
  one-off analysis over finished runs.
- [ ] Fold the scores into `FidelityEvaluator` — one place for every image metric, but every
  future training run would pay the ARNIQA download and cost, and that changes the evaluation
  path invariant 1 protects.

### Q6: Which CLIP model backs CLIP-IQA?

Raised by Q2's answer. `torchmetrics` 1.9.0's `CLIPImageQualityAssessment` defaults to
`model_name_or_path="clip_iqa"`, which loads through `piq.clip_iqa.clip.load()`
(`torchmetrics/functional/multimodal/clip_iqa.py:79-85`). `piq` is **not installed** and is not
in `pyproject.toml`. The other four choices load through `transformers`, which is already a
dependency (`pyproject.toml:29`, `transformers>=4.45`; 5.15.0 is installed).

- [ ] `openai/clip-vit-base-patch16` through `transformers` (recommended) — no new dependency.
  One Hugging Face checkpoint (about 600 MB) is copied to the server cache once, and the Mac tests
  stub the model. ViT-B/16 is torchmetrics' smallest documented CLIP option that still has the
  finer patch grid.
- [x] `clip_iqa` through `piq` — the CLIP-IQA paper's own ResNet-50 CLIP, so the score matches
  the paper's numbers. It adds `piq`, a new dependency, and its weights download from piq's own
  release URL.
- [ ] `openai/clip-vit-large-patch14` through `transformers` — a stronger encoder, but a
  checkpoint of about 1.7 GB and slower scoring, for a score whose job here is a visible-vs-
  translation ratio, not an absolute rating.

## Out of Scope

- No training and no new runs. Only stage exports that already exist are scored.
- No recomputing of full-reference fidelity (PSNR, SSIM, LPIPS, FID, KID). F08 and `t2o fidelity`
  own that.
- No thermal-only field check. That is goal.md's separate qualitative deliverable
  (`goal.md:99-101`).
- No image enhancement or "fixing" of the visible targets. The enhancer cascade is paper 2
  (goal.md Non-Goals).
- No use of quality scores to filter or reweight training pairs. The frozen data contract
  (design.md §5) stays frozen.
- No edits to `third_party/`.
