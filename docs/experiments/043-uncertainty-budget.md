# 043 — Uncertainty budget for the headline measurement: loop stage-3 zero-shot mAP@50 carries an expanded uncertainty of 5.5–8.8 points at k = 2 on all four E3 cells, every loop − control delta clears zero (e3t by 0.04 points), and FLIR's budget is driven by its collapsed controls and its epoch-1 RT-DETR judge

**Date:** 2026-11-22 · **Task:** UNCERTAINTY-BUDGET-04 · **Machine:** VSIBMEOT05, 2× A100 (e3b then e3t on `cuda:0`; e3f then e3md on `cuda:1`) · **Wall clock:** 22 h 36 min 38 s end to end (2026-11-22 09:54:18 → 2026-11-23 08:30:56 +03:00), with the two cards running side by side. Per cell: e3b 2 h 12 min 24 s (09:54:18 → 12:06:42), e3f 9 h 01 min 16 s (09:54:53 → 18:56:09), e3t 1 h 03 min 43 s (12:46:18 → 13:50:01), e3md 1 h 30 min 44 s (2026-11-23 07:00:12 → 08:30:56). F265 splits each into GPU passes and the CPU bootstrap
**git_sha:** `pre-spec-migration-330-gd60a529` on all four, clean, no `-dirty` suffix. `git diff d60a529 HEAD` is empty for `scripts/uncertainty_budget.py` and `src/t2o/analysis/` · **W&B:** none; no W&B group appears in any log (the script does not log to W&B) · **Log:** `logs/2026-11-22-UNCERTAINTY-BUDGET-04-e3b-budget.txt`, `logs/2026-11-22-UNCERTAINTY-BUDGET-04-e3f-budget.txt`, `logs/2026-11-22-UNCERTAINTY-BUDGET-04-e3t-budget.txt`, `logs/2026-11-22-UNCERTAINTY-BUDGET-04-e3md-budget.txt`, with `logs/2026-11-22-UNCERTAINTY-BUDGET-04-e3b-budget.csv`, `logs/2026-11-22-UNCERTAINTY-BUDGET-04-e3f-budget.csv`, `logs/2026-11-22-UNCERTAINTY-BUDGET-04-e3t-budget.csv`, `logs/2026-11-22-UNCERTAINTY-BUDGET-04-e3md-budget.csv`

This is the GUM-style uncertainty budget `docs/goal.md:93-95` asks for, under the TIM framing.
Nothing was trained. `scripts/uncertainty_budget.py` re-scored every existing stage-3 loop and
control export of the four E3 cells per image, once under each judge (yolo11s and RT-DETR-l): 42
exports and 84 val passes in all. It then wrote two budget rows per cell, following the
measurement model that ADR-01 pre-registered on 2026-11-21, before any number was computed:

- **Quantities:** the loop's absolute mAP@50, and the loop − control delta. Both are seed means,
  on the cell's primary classes.
- **u_seed = s/√n:** s is the yolo11s per-seed sample sd (ddof = 1). It is reported in its own
  column and does not enter u_c.
- **u_image:** the larger of the two judges' bootstrap sds of the seed-averaged quantity. Each
  bootstrap is 10,000 image resamples with seed 0, and one draw serves every seed and both arms.
- **u_judge = |yolo11s − RT-DETR-l| ÷ (2√3):** Type B, rectangular.
- **Combination:** u_c = √(u_seed² + u_image² + u_judge²), and U = 2·u_c.

Each value is the yolo11s seed mean. RT-DETR-l enters only through u_image and u_judge.

## Command

From the provenance blocks, as run, in start order:

```
# 1. e3b (cuda:0)
uv run python scripts/uncertainty_budget.py --cell e3b --seeds 0 1 2 3 4 5 --loop-template runs/e3b-loop-s{seed} --control-template runs/e3b-control-s{seed} --stage 3 --reference-weights runs/reference-yolo11s/weights/best.pt --rtdetr-weights runs/reference-rtdetr-l/weights/best.pt --device cuda:0

# 2. e3f (cuda:1)
uv run python scripts/uncertainty_budget.py --cell e3f --seeds 0 1 2 3 4 5 --loop-template runs/e3f-loop-s{seed} --control-template runs/e3f-control-s{seed} --stage 3 --reference-weights runs/reference-flir-yolo11s/weights/best.pt --rtdetr-weights runs/reference-flir-rtdetr-l/weights/best.pt --primary-classes bicycle car person --device cuda:1

# 3. e3t (cuda:0, after e3b)
uv run python scripts/uncertainty_budget.py --cell e3t --seeds 0 1 3 --loop-template runs/e3t-loop-s{seed} --control-template runs/e3t-control-s{seed} --stage 3 --reference-weights runs/reference-yolo11s/weights/best.pt --rtdetr-weights runs/reference-rtdetr-l/weights/best.pt --device cuda:0

# 4. e3md (cuda:1, the next morning)
uv run python scripts/uncertainty_budget.py --cell e3md --seeds 0 1 2 3 4 5 --loop-template runs/e3md-loop-s{seed} --control-template runs/e3md-control-s{seed} --stage 3 --reference-weights runs/reference-msrs-day-yolo11s-s1/weights/best.pt --rtdetr-weights runs/reference-msrs-day-rtdetr-l/weights/best.pt --primary-classes car_stop color_cone --device cuda:1
```

## Environment

This is the e3b log's block. The other three blocks differ from it only in their `captured` and
`command` lines (checked with `diff` on all four). All four say `gpu0_torch`, including the two
`cuda:1` runs.

```
=== PROVENANCE ===
captured: 2026-11-22 09:54:18 +03:00
hostname: VSIBMEOT05
os: Microsoft Windows Server 2022 Standard 10.0.20348 (build 20348)
cpu: AMD EPYC 7763 64-Core Processor
cpu_logical_cores: 64
ram_total: 128.0 GB
gpu: NVIDIA A100-SXM4-40GB, 40960 MiB, 582.16; NVIDIA A100-SXM4-40GB, 40960 MiB, 582.16
cuda_driver: 13.0
git_sha: pre-spec-migration-330-gd60a529
working_dir: D:\Atick\GitHub\Thermal-To-Optical-Translation
command: uv run python scripts/uncertainty_budget.py --cell e3b --seeds 0 1 2 3 4 5 --loop-template runs/e3b-loop-s{seed} --control-template runs/e3b-control-s{seed} --stage 3 --reference-weights runs/reference-yolo11s/weights/best.pt --rtdetr-weights runs/reference-rtdetr-l/weights/best.pt --device cuda:0
python: 3.12.7
torch: 2.12.1+cu130
cuda_torch_build: 13.0
cudnn: 92000
cuda_available: True
gpu0_torch: NVIDIA A100-SXM4-40GB, 39.7 GiB, sm 8.0
=== END PROVENANCE ===
```

## Configuration

What the command lines do not already say:

- **Bootstrap:** 10,000 resamples, bootstrap seed 0, the same for both judges (CSV columns
  `resamples` and `bootstrap_seed`). k = 2.
- **Pools:** custom 153 val images, FLIR 1,013, msrs-day 179 (CSV `pool`). All are the val split.
  No test split is used.
- **Primary classes:** custom all five (Connector, Fuse, Pole, Switch, Transformer); FLIR
  bicycle, car and person; msrs-day car_stop and color_cone (CSV `classes`).
- **Judge settings:** yolo11s used the imgsz and batch from each run's config snapshot. RT-DETR-l
  used 640 and batch 16 (`scripts/uncertainty_budget.py:76-77`), the `t2o evaluate` defaults that
  record 026 wrote its `judges.rtdetr` scores under.
- **The re-score check:** each whole-pool re-score was checked against `metrics.json`
  (`zero_shot.map50` for yolo11s, `judges.rtdetr.zero_shot.map50` for RT-DETR-l) on the
  all-class pool, before `restrict_classes`. The tolerance was `RESCORE_TOLERANCE` = 5e-4
  (`scripts/registration_report.py:85`). On a miss the script exits
  (`scripts/uncertainty_budget.py:166`).
- **u_image tie-break:** `max(JUDGES, …)` with yolo11s listed first, so a tie goes to yolo11s
  (`scripts/uncertainty_budget.py:71,204`).

## Results

Each log's console output, minus the ultralytics progress bars, the `Scanning … labels.cache`
and `Slow image access` lines, the `Speed:` lines and the `t2o.data.manifest` lines. What is
left is every line matching `__main__`, a model summary, an `all` row or `captured per-image
stats`, copied byte for byte by `grep`. The full logs are in `logs/`.

Each seed's block holds two passes, yolo11s first and then RT-DETR-l (`JUDGES` order). Each
`all` row is the **all-class** pool: custom 5 classes, FLIR 4, msrs-day all of its classes. The
budget's primary-class values are only in the CSVs.

### e3b

```
2026-11-22 09:54:45,760 INFO    __main__: seed 0: re-scoring the loop export with yolo11s and rtdetr
YOLO11s summary (fused): 101 layers, 9,414,735 parameters, 0 gradients, 21.4 GFLOPs
                   all        153        423      0.855      0.783      0.855      0.568
2026-11-22 09:57:39,872 INFO    t2o.metrics.task: captured per-image stats for 153 images from runs\e3b-loop-s0\stage3\translated\data.yaml
rt-detr-l summary: 315 layers, 31,994,015 parameters, 0 gradients, 105.4 GFLOPs
                   all        153        423      0.856      0.836      0.876      0.608
2026-11-22 10:00:41,580 INFO    t2o.metrics.task: captured per-image stats for 153 images from runs\e3b-loop-s0\stage3\translated\data.yaml
2026-11-22 10:00:41,622 INFO    __main__: seed 1: re-scoring the loop export with yolo11s and rtdetr
YOLO11s summary (fused): 101 layers, 9,414,735 parameters, 0 gradients, 21.4 GFLOPs
                   all        153        423      0.878      0.774      0.848      0.573
2026-11-22 10:03:48,341 INFO    t2o.metrics.task: captured per-image stats for 153 images from runs\e3b-loop-s1\stage3\translated\data.yaml
rt-detr-l summary: 315 layers, 31,994,015 parameters, 0 gradients, 105.4 GFLOPs
                   all        153        423      0.902      0.799      0.847       0.59
2026-11-22 10:06:51,771 INFO    t2o.metrics.task: captured per-image stats for 153 images from runs\e3b-loop-s1\stage3\translated\data.yaml
2026-11-22 10:06:51,814 INFO    __main__: seed 2: re-scoring the loop export with yolo11s and rtdetr
YOLO11s summary (fused): 101 layers, 9,414,735 parameters, 0 gradients, 21.4 GFLOPs
                   all        153        423      0.896      0.765      0.869      0.566
2026-11-22 10:09:52,445 INFO    t2o.metrics.task: captured per-image stats for 153 images from runs\e3b-loop-s2\stage3\translated\data.yaml
rt-detr-l summary: 315 layers, 31,994,015 parameters, 0 gradients, 105.4 GFLOPs
                   all        153        423      0.917      0.806      0.886      0.611
2026-11-22 10:13:00,962 INFO    t2o.metrics.task: captured per-image stats for 153 images from runs\e3b-loop-s2\stage3\translated\data.yaml
2026-11-22 10:13:01,007 INFO    __main__: seed 3: re-scoring the loop export with yolo11s and rtdetr
YOLO11s summary (fused): 101 layers, 9,414,735 parameters, 0 gradients, 21.4 GFLOPs
                   all        153        423      0.839      0.802      0.847       0.57
2026-11-22 10:16:09,014 INFO    t2o.metrics.task: captured per-image stats for 153 images from runs\e3b-loop-s3\stage3\translated\data.yaml
rt-detr-l summary: 315 layers, 31,994,015 parameters, 0 gradients, 105.4 GFLOPs
                   all        153        423      0.903      0.808      0.872      0.604
2026-11-22 10:19:15,882 INFO    t2o.metrics.task: captured per-image stats for 153 images from runs\e3b-loop-s3\stage3\translated\data.yaml
2026-11-22 10:19:15,919 INFO    __main__: seed 4: re-scoring the loop export with yolo11s and rtdetr
YOLO11s summary (fused): 101 layers, 9,414,735 parameters, 0 gradients, 21.4 GFLOPs
                   all        153        423      0.832      0.789      0.826      0.542
2026-11-22 10:22:16,561 INFO    t2o.metrics.task: captured per-image stats for 153 images from runs\e3b-loop-s4\stage3\translated\data.yaml
rt-detr-l summary: 315 layers, 31,994,015 parameters, 0 gradients, 105.4 GFLOPs
                   all        153        423      0.873      0.837      0.865      0.602
2026-11-22 10:25:21,083 INFO    t2o.metrics.task: captured per-image stats for 153 images from runs\e3b-loop-s4\stage3\translated\data.yaml
2026-11-22 10:25:21,121 INFO    __main__: seed 5: re-scoring the loop export with yolo11s and rtdetr
YOLO11s summary (fused): 101 layers, 9,414,735 parameters, 0 gradients, 21.4 GFLOPs
                   all        153        423      0.882      0.768      0.847      0.569
2026-11-22 10:28:21,208 INFO    t2o.metrics.task: captured per-image stats for 153 images from runs\e3b-loop-s5\stage3\translated\data.yaml
rt-detr-l summary: 315 layers, 31,994,015 parameters, 0 gradients, 105.4 GFLOPs
                   all        153        423      0.916       0.79      0.858      0.593
2026-11-22 10:31:29,113 INFO    t2o.metrics.task: captured per-image stats for 153 images from runs\e3b-loop-s5\stage3\translated\data.yaml
2026-11-22 10:31:29,155 INFO    __main__: seed 0: re-scoring the control export with yolo11s and rtdetr
YOLO11s summary (fused): 101 layers, 9,414,735 parameters, 0 gradients, 21.4 GFLOPs
                   all        153        423      0.865      0.737      0.813      0.546
2026-11-22 10:34:32,970 INFO    t2o.metrics.task: captured per-image stats for 153 images from runs\e3b-control-s0\stage3\translated\data.yaml
rt-detr-l summary: 315 layers, 31,994,015 parameters, 0 gradients, 105.4 GFLOPs
                   all        153        423      0.851      0.794       0.83      0.584
2026-11-22 10:37:42,862 INFO    t2o.metrics.task: captured per-image stats for 153 images from runs\e3b-control-s0\stage3\translated\data.yaml
2026-11-22 10:37:42,893 INFO    __main__: seed 1: re-scoring the control export with yolo11s and rtdetr
YOLO11s summary (fused): 101 layers, 9,414,735 parameters, 0 gradients, 21.4 GFLOPs
                   all        153        423      0.869      0.795      0.844      0.566
2026-11-22 10:40:48,876 INFO    t2o.metrics.task: captured per-image stats for 153 images from runs\e3b-control-s1\stage3\translated\data.yaml
rt-detr-l summary: 315 layers, 31,994,015 parameters, 0 gradients, 105.4 GFLOPs
                   all        153        423      0.863      0.824      0.844      0.596
2026-11-22 10:43:52,630 INFO    t2o.metrics.task: captured per-image stats for 153 images from runs\e3b-control-s1\stage3\translated\data.yaml
2026-11-22 10:43:52,662 INFO    __main__: seed 2: re-scoring the control export with yolo11s and rtdetr
YOLO11s summary (fused): 101 layers, 9,414,735 parameters, 0 gradients, 21.4 GFLOPs
                   all        153        423      0.777      0.713      0.758      0.491
2026-11-22 10:46:55,723 INFO    t2o.metrics.task: captured per-image stats for 153 images from runs\e3b-control-s2\stage3\translated\data.yaml
rt-detr-l summary: 315 layers, 31,994,015 parameters, 0 gradients, 105.4 GFLOPs
                   all        153        423      0.854      0.779      0.813       0.56
2026-11-22 10:50:01,683 INFO    t2o.metrics.task: captured per-image stats for 153 images from runs\e3b-control-s2\stage3\translated\data.yaml
2026-11-22 10:50:01,718 INFO    __main__: seed 3: re-scoring the control export with yolo11s and rtdetr
YOLO11s summary (fused): 101 layers, 9,414,735 parameters, 0 gradients, 21.4 GFLOPs
                   all        153        423      0.796      0.717      0.768      0.498
2026-11-22 10:53:03,277 INFO    t2o.metrics.task: captured per-image stats for 153 images from runs\e3b-control-s3\stage3\translated\data.yaml
rt-detr-l summary: 315 layers, 31,994,015 parameters, 0 gradients, 105.4 GFLOPs
                   all        153        423      0.859       0.74      0.796       0.54
2026-11-22 10:56:10,021 INFO    t2o.metrics.task: captured per-image stats for 153 images from runs\e3b-control-s3\stage3\translated\data.yaml
2026-11-22 10:56:10,091 INFO    __main__: seed 4: re-scoring the control export with yolo11s and rtdetr
YOLO11s summary (fused): 101 layers, 9,414,735 parameters, 0 gradients, 21.4 GFLOPs
                   all        153        423      0.845      0.717      0.784      0.522
2026-11-22 10:59:12,456 INFO    t2o.metrics.task: captured per-image stats for 153 images from runs\e3b-control-s4\stage3\translated\data.yaml
rt-detr-l summary: 315 layers, 31,994,015 parameters, 0 gradients, 105.4 GFLOPs
                   all        153        423      0.832      0.771      0.816      0.568
2026-11-22 11:01:53,304 INFO    t2o.metrics.task: captured per-image stats for 153 images from runs\e3b-control-s4\stage3\translated\data.yaml
2026-11-22 11:01:53,347 INFO    __main__: seed 5: re-scoring the control export with yolo11s and rtdetr
YOLO11s summary (fused): 101 layers, 9,414,735 parameters, 0 gradients, 21.4 GFLOPs
                   all        153        423      0.819      0.772      0.818      0.551
2026-11-22 11:04:27,725 INFO    t2o.metrics.task: captured per-image stats for 153 images from runs\e3b-control-s5\stage3\translated\data.yaml
rt-detr-l summary: 315 layers, 31,994,015 parameters, 0 gradients, 105.4 GFLOPs
                   all        153        423      0.878      0.796      0.843      0.581
2026-11-22 11:07:04,323 INFO    t2o.metrics.task: captured per-image stats for 153 images from runs\e3b-control-s5\stage3\translated\data.yaml
2026-11-22 12:06:39,529 INFO    __main__: wrote D:\Atick\GitHub\Thermal-To-Optical-Translation\runs\uncertainty-budget\e3b-uncertainty-budget.csv
2026-11-22 12:06:39,529 INFO    __main__: e3b loop_map50: 84.87 ▒ 5.55 mAP points (k = 2; u_seed 0.57, u_image 2.66 by yolo11s, u_judge 0.54)
2026-11-22 12:06:39,529 INFO    __main__: e3b loop_minus_control: 5.12 ▒ 3.84 mAP points (k = 2; u_seed 1.57, u_image 1.08 by rtdetr, u_judge 0.22)
```

```
cell,quantity,seeds,pool,yolo11s_value,rtdetr_value,s,u_seed,yolo11s_image_sd,rtdetr_image_sd,u_image,u_image_judge,u_judge,u_c,k,expanded,resamples,bootstrap_seed,stage,classes,loop_template,control_template,yolo11s_weights,rtdetr_weights
e3b,loop_map50,0 1 2 3 4 5,153,84.87335642848082,86.73252608877469,1.3971943130653963,0.5704021897547795,2.661788160227872,2.3937037321447687,2.661788160227872,yolo11s,0.5366960519199262,2.7746202479173188,2.0,5.5492404958346375,10000,0,3,Connector Fuse Pole Switch Transformer,runs/e3b-loop-s{seed},runs/e3b-control-s{seed},runs\reference-yolo11s\weights\best.pt,runs\reference-rtdetr-l\weights\best.pt
e3b,loop_minus_control,0 1 2 3 4 5,153,5.121840793460542,4.353600628401073,3.8397335049264427,1.5675646392230373,1.0080982598372572,1.0840383630068269,1.0840383630068269,rtdetr,0.22177183304968368,1.9187445938809022,2.0,3.8374891877618045,10000,0,3,Connector Fuse Pole Switch Transformer,runs/e3b-loop-s{seed},runs/e3b-control-s{seed},runs\reference-yolo11s\weights\best.pt,runs\reference-rtdetr-l\weights\best.pt
```

### e3f

```
2026-11-22 09:55:21,416 INFO    __main__: seed 0: re-scoring the loop export with yolo11s and rtdetr
YOLO11s summary (fused): 101 layers, 9,414,348 parameters, 0 gradients, 21.4 GFLOPs
                   all       1013       8601      0.531      0.342      0.375      0.179
2026-11-22 09:58:24,762 INFO    t2o.metrics.task: captured per-image stats for 1013 images from runs\e3f-loop-s0\stage3\translated\data.yaml
rt-detr-l summary: 315 layers, 31,991,960 parameters, 0 gradients, 105.3 GFLOPs
                   all       1013       8601      0.498      0.358      0.418      0.207
2026-11-22 10:01:37,537 INFO    t2o.metrics.task: captured per-image stats for 1013 images from runs\e3f-loop-s0\stage3\translated\data.yaml
2026-11-22 10:01:37,908 INFO    __main__: seed 1: re-scoring the loop export with yolo11s and rtdetr
YOLO11s summary (fused): 101 layers, 9,414,348 parameters, 0 gradients, 21.4 GFLOPs
                   all       1013       8601      0.483      0.314      0.356      0.169
2026-11-22 10:04:50,654 INFO    t2o.metrics.task: captured per-image stats for 1013 images from runs\e3f-loop-s1\stage3\translated\data.yaml
rt-detr-l summary: 315 layers, 31,991,960 parameters, 0 gradients, 105.3 GFLOPs
                   all       1013       8601       0.48      0.354      0.403        0.2
2026-11-22 10:08:03,578 INFO    t2o.metrics.task: captured per-image stats for 1013 images from runs\e3f-loop-s1\stage3\translated\data.yaml
2026-11-22 10:08:03,985 INFO    __main__: seed 2: re-scoring the loop export with yolo11s and rtdetr
YOLO11s summary (fused): 101 layers, 9,414,348 parameters, 0 gradients, 21.4 GFLOPs
                   all       1013       8601      0.479      0.288      0.324      0.157
2026-11-22 10:11:10,960 INFO    t2o.metrics.task: captured per-image stats for 1013 images from runs\e3f-loop-s2\stage3\translated\data.yaml
rt-detr-l summary: 315 layers, 31,991,960 parameters, 0 gradients, 105.3 GFLOPs
                   all       1013       8601      0.496      0.385      0.411       0.21
2026-11-22 10:14:27,453 INFO    t2o.metrics.task: captured per-image stats for 1013 images from runs\e3f-loop-s2\stage3\translated\data.yaml
2026-11-22 10:14:27,826 INFO    __main__: seed 3: re-scoring the loop export with yolo11s and rtdetr
YOLO11s summary (fused): 101 layers, 9,414,348 parameters, 0 gradients, 21.4 GFLOPs
                   all       1013       8601      0.471      0.285      0.319      0.152
2026-11-22 10:17:39,693 INFO    t2o.metrics.task: captured per-image stats for 1013 images from runs\e3f-loop-s3\stage3\translated\data.yaml
rt-detr-l summary: 315 layers, 31,991,960 parameters, 0 gradients, 105.3 GFLOPs
                   all       1013       8601      0.697      0.361       0.43      0.215
2026-11-22 10:20:54,009 INFO    t2o.metrics.task: captured per-image stats for 1013 images from runs\e3f-loop-s3\stage3\translated\data.yaml
2026-11-22 10:20:54,270 INFO    __main__: seed 4: re-scoring the loop export with yolo11s and rtdetr
YOLO11s summary (fused): 101 layers, 9,414,348 parameters, 0 gradients, 21.4 GFLOPs
                   all       1013       8601      0.454      0.293      0.315      0.149
2026-11-22 10:24:00,697 INFO    t2o.metrics.task: captured per-image stats for 1013 images from runs\e3f-loop-s4\stage3\translated\data.yaml
rt-detr-l summary: 315 layers, 31,991,960 parameters, 0 gradients, 105.3 GFLOPs
                   all       1013       8601      0.594      0.361      0.405      0.205
2026-11-22 10:27:13,302 INFO    t2o.metrics.task: captured per-image stats for 1013 images from runs\e3f-loop-s4\stage3\translated\data.yaml
2026-11-22 10:27:13,594 INFO    __main__: seed 5: re-scoring the loop export with yolo11s and rtdetr
YOLO11s summary (fused): 101 layers, 9,414,348 parameters, 0 gradients, 21.4 GFLOPs
                   all       1013       8601      0.446      0.314       0.33       0.16
2026-11-22 10:30:23,658 INFO    t2o.metrics.task: captured per-image stats for 1013 images from runs\e3f-loop-s5\stage3\translated\data.yaml
rt-detr-l summary: 315 layers, 31,991,960 parameters, 0 gradients, 105.3 GFLOPs
                   all       1013       8601      0.466      0.335      0.378      0.189
2026-11-22 10:33:38,892 INFO    t2o.metrics.task: captured per-image stats for 1013 images from runs\e3f-loop-s5\stage3\translated\data.yaml
2026-11-22 10:33:39,153 INFO    __main__: seed 0: re-scoring the control export with yolo11s and rtdetr
YOLO11s summary (fused): 101 layers, 9,414,348 parameters, 0 gradients, 21.4 GFLOPs
                   all       1013       8601      0.644      0.182      0.187      0.087
2026-11-22 10:36:53,404 INFO    t2o.metrics.task: captured per-image stats for 1013 images from runs\e3f-control-s0\stage3\translated\data.yaml
rt-detr-l summary: 315 layers, 31,991,960 parameters, 0 gradients, 105.3 GFLOPs
                   all       1013       8601      0.522      0.286        0.3      0.147
2026-11-22 10:40:09,951 INFO    t2o.metrics.task: captured per-image stats for 1013 images from runs\e3f-control-s0\stage3\translated\data.yaml
2026-11-22 10:40:10,392 INFO    __main__: seed 1: re-scoring the control export with yolo11s and rtdetr
YOLO11s summary (fused): 101 layers, 9,414,348 parameters, 0 gradients, 21.4 GFLOPs
                   all       1013       8601      0.206     0.0939      0.092     0.0436
2026-11-22 10:43:18,448 INFO    t2o.metrics.task: captured per-image stats for 1013 images from runs\e3f-control-s1\stage3\translated\data.yaml
rt-detr-l summary: 315 layers, 31,991,960 parameters, 0 gradients, 105.3 GFLOPs
                   all       1013       8601      0.391      0.192       0.21        0.1
2026-11-22 10:46:31,064 INFO    t2o.metrics.task: captured per-image stats for 1013 images from runs\e3f-control-s1\stage3\translated\data.yaml
2026-11-22 10:46:31,367 INFO    __main__: seed 2: re-scoring the control export with yolo11s and rtdetr
YOLO11s summary (fused): 101 layers, 9,414,348 parameters, 0 gradients, 21.4 GFLOPs
                   all       1013       8601      0.365     0.0497     0.0374     0.0161
2026-11-22 10:49:41,889 INFO    t2o.metrics.task: captured per-image stats for 1013 images from runs\e3f-control-s2\stage3\translated\data.yaml
rt-detr-l summary: 315 layers, 31,991,960 parameters, 0 gradients, 105.3 GFLOPs
                   all       1013       8601       0.26      0.142      0.123      0.057
2026-11-22 10:52:53,168 INFO    t2o.metrics.task: captured per-image stats for 1013 images from runs\e3f-control-s2\stage3\translated\data.yaml
2026-11-22 10:52:53,462 INFO    __main__: seed 3: re-scoring the control export with yolo11s and rtdetr
YOLO11s summary (fused): 101 layers, 9,414,348 parameters, 0 gradients, 21.4 GFLOPs
                   all       1013       8601    0.00158    0.00406   0.000179   7.88e-05
2026-11-22 10:56:03,259 INFO    t2o.metrics.task: captured per-image stats for 1013 images from runs\e3f-control-s3\stage3\translated\data.yaml
rt-detr-l summary: 315 layers, 31,991,960 parameters, 0 gradients, 105.3 GFLOPs
                   all       1013       8601      0.168       0.09     0.0593     0.0246
2026-11-22 10:59:17,553 INFO    t2o.metrics.task: captured per-image stats for 1013 images from runs\e3f-control-s3\stage3\translated\data.yaml
2026-11-22 10:59:17,919 INFO    __main__: seed 4: re-scoring the control export with yolo11s and rtdetr
YOLO11s summary (fused): 101 layers, 9,414,348 parameters, 0 gradients, 21.4 GFLOPs
                   all       1013       8601      0.223      0.149     0.0867     0.0383
2026-11-22 11:02:01,334 INFO    t2o.metrics.task: captured per-image stats for 1013 images from runs\e3f-control-s4\stage3\translated\data.yaml
rt-detr-l summary: 315 layers, 31,991,960 parameters, 0 gradients, 105.3 GFLOPs
                   all       1013       8601       0.42       0.22      0.245      0.113
2026-11-22 11:04:43,578 INFO    t2o.metrics.task: captured per-image stats for 1013 images from runs\e3f-control-s4\stage3\translated\data.yaml
2026-11-22 11:04:43,906 INFO    __main__: seed 5: re-scoring the control export with yolo11s and rtdetr
YOLO11s summary (fused): 101 layers, 9,414,348 parameters, 0 gradients, 21.4 GFLOPs
                   all       1013       8601    0.00203     0.0143    0.00279   0.000875
2026-11-22 11:07:22,621 INFO    t2o.metrics.task: captured per-image stats for 1013 images from runs\e3f-control-s5\stage3\translated\data.yaml
rt-detr-l summary: 315 layers, 31,991,960 parameters, 0 gradients, 105.3 GFLOPs
                   all       1013       8601      0.334      0.143       0.11     0.0485
2026-11-22 11:09:55,533 INFO    t2o.metrics.task: captured per-image stats for 1013 images from runs\e3f-control-s5\stage3\translated\data.yaml
2026-11-22 18:56:07,259 INFO    __main__: wrote D:\Atick\GitHub\Thermal-To-Optical-Translation\runs\uncertainty-budget\e3f-uncertainty-budget.csv
2026-11-22 18:56:07,259 INFO    __main__: e3f loop_map50: 44.15 ▒ 5.78 mAP points (k = 2; u_seed 1.02, u_image 0.89 by rtdetr, u_judge 2.55)
2026-11-22 18:56:07,259 INFO    __main__: e3f loop_minus_control: 35.12 ▒ 7.08 mAP points (k = 2; u_seed 3.21, u_image 0.67 by yolo11s, u_judge 1.33)
```

```
cell,quantity,seeds,pool,yolo11s_value,rtdetr_value,s,u_seed,yolo11s_image_sd,rtdetr_image_sd,u_image,u_image_judge,u_judge,u_c,k,expanded,resamples,bootstrap_seed,stage,classes,loop_template,control_template,yolo11s_weights,rtdetr_weights
e3f,loop_map50,0 1 2 3 4 5,1013,44.14658205103891,52.97999040577067,2.506026414090726,1.0230809994098238,0.810822607185487,0.89306453833319,0.89306453833319,rtdetr,2.5499853457331354,2.8890628695885825,2.0,5.778125739177165,10000,0,3,bicycle car person,runs/e3f-loop-s{seed},runs/e3f-control-s{seed},runs\reference-flir-yolo11s\weights\best.pt,runs\reference-flir-rtdetr-l\weights\best.pt
e3f,loop_minus_control,0 1 2 3 4 5,1013,35.12216686064315,30.514035563890356,7.86314899382611,3.210117134392154,0.6716078376266701,0.5879642264213831,0.6716078376266701,yolo11s,1.3302529223206818,3.53913576193714,2.0,7.07827152387428,10000,0,3,bicycle car person,runs/e3f-loop-s{seed},runs/e3f-control-s{seed},runs\reference-flir-yolo11s\weights\best.pt,runs\reference-flir-rtdetr-l\weights\best.pt
```

### e3t

```
2026-11-22 12:46:49,311 INFO    __main__: seed 0: re-scoring the loop export with yolo11s and rtdetr
YOLO11s summary (fused): 101 layers, 9,414,735 parameters, 0 gradients, 21.4 GFLOPs
                   all        153        423       0.88      0.829      0.852      0.567
2026-11-22 12:50:02,173 INFO    t2o.metrics.task: captured per-image stats for 153 images from runs\e3t-loop-s0\stage3\translated\data.yaml
rt-detr-l summary: 315 layers, 31,994,015 parameters, 0 gradients, 105.4 GFLOPs
                   all        153        423      0.869      0.826      0.881      0.613
2026-11-22 12:53:08,262 INFO    t2o.metrics.task: captured per-image stats for 153 images from runs\e3t-loop-s0\stage3\translated\data.yaml
2026-11-22 12:53:08,301 INFO    __main__: seed 1: re-scoring the loop export with yolo11s and rtdetr
YOLO11s summary (fused): 101 layers, 9,414,735 parameters, 0 gradients, 21.4 GFLOPs
                   all        153        423      0.835      0.843      0.862      0.584
2026-11-22 12:55:46,773 INFO    t2o.metrics.task: captured per-image stats for 153 images from runs\e3t-loop-s1\stage3\translated\data.yaml
rt-detr-l summary: 315 layers, 31,994,015 parameters, 0 gradients, 105.4 GFLOPs
                   all        153        423      0.856      0.817      0.858      0.604
2026-11-22 12:58:32,846 INFO    t2o.metrics.task: captured per-image stats for 153 images from runs\e3t-loop-s1\stage3\translated\data.yaml
2026-11-22 12:58:32,893 INFO    __main__: seed 3: re-scoring the loop export with yolo11s and rtdetr
YOLO11s summary (fused): 101 layers, 9,414,735 parameters, 0 gradients, 21.4 GFLOPs
                   all        153        423      0.894      0.823      0.875      0.577
2026-11-22 13:01:13,616 INFO    t2o.metrics.task: captured per-image stats for 153 images from runs\e3t-loop-s3\stage3\translated\data.yaml
rt-detr-l summary: 315 layers, 31,994,015 parameters, 0 gradients, 105.4 GFLOPs
                   all        153        423      0.844      0.861      0.889      0.627
2026-11-22 13:03:55,455 INFO    t2o.metrics.task: captured per-image stats for 153 images from runs\e3t-loop-s3\stage3\translated\data.yaml
2026-11-22 13:03:55,502 INFO    __main__: seed 0: re-scoring the control export with yolo11s and rtdetr
YOLO11s summary (fused): 101 layers, 9,414,735 parameters, 0 gradients, 21.4 GFLOPs
                   all        153        423      0.837      0.771      0.818      0.546
2026-11-22 13:06:43,448 INFO    t2o.metrics.task: captured per-image stats for 153 images from runs\e3t-control-s0\stage3\translated\data.yaml
rt-detr-l summary: 315 layers, 31,994,015 parameters, 0 gradients, 105.4 GFLOPs
                   all        153        423      0.829      0.784      0.828      0.572
2026-11-22 13:09:35,980 INFO    t2o.metrics.task: captured per-image stats for 153 images from runs\e3t-control-s0\stage3\translated\data.yaml
2026-11-22 13:09:36,011 INFO    __main__: seed 1: re-scoring the control export with yolo11s and rtdetr
YOLO11s summary (fused): 101 layers, 9,414,735 parameters, 0 gradients, 21.4 GFLOPs
                   all        153        423      0.915      0.778       0.85      0.563
2026-11-22 13:12:27,062 INFO    t2o.metrics.task: captured per-image stats for 153 images from runs\e3t-control-s1\stage3\translated\data.yaml
rt-detr-l summary: 315 layers, 31,994,015 parameters, 0 gradients, 105.4 GFLOPs
                   all        153        423      0.841      0.835      0.855      0.593
2026-11-22 13:15:24,587 INFO    t2o.metrics.task: captured per-image stats for 153 images from runs\e3t-control-s1\stage3\translated\data.yaml
2026-11-22 13:15:24,624 INFO    __main__: seed 3: re-scoring the control export with yolo11s and rtdetr
YOLO11s summary (fused): 101 layers, 9,414,735 parameters, 0 gradients, 21.4 GFLOPs
                   all        153        423      0.796      0.805      0.829      0.562
2026-11-22 13:18:15,458 INFO    t2o.metrics.task: captured per-image stats for 153 images from runs\e3t-control-s3\stage3\translated\data.yaml
rt-detr-l summary: 315 layers, 31,994,015 parameters, 0 gradients, 105.4 GFLOPs
                   all        153        423      0.844      0.833      0.853      0.604
2026-11-22 13:21:09,737 INFO    t2o.metrics.task: captured per-image stats for 153 images from runs\e3t-control-s3\stage3\translated\data.yaml
2026-11-22 13:49:59,670 INFO    __main__: wrote D:\Atick\GitHub\Thermal-To-Optical-Translation\runs\uncertainty-budget\e3t-uncertainty-budget.csv
2026-11-22 13:49:59,670 INFO    __main__: e3t loop_map50: 86.32 ▒ 5.73 mAP points (k = 2; u_seed 0.66, u_image 2.76 by yolo11s, u_judge 0.37)
2026-11-22 13:49:59,670 INFO    __main__: e3t loop_minus_control: 3.06 ▒ 3.02 mAP points (k = 2; u_seed 0.99, u_image 1.14 by rtdetr, u_judge 0.01)
```

```
cell,quantity,seeds,pool,yolo11s_value,rtdetr_value,s,u_seed,yolo11s_image_sd,rtdetr_image_sd,u_image,u_image_judge,u_judge,u_c,k,expanded,resamples,bootstrap_seed,stage,classes,loop_template,control_template,yolo11s_weights,rtdetr_weights
e3t,loop_map50,0 1 3,153,86.32221467208147,87.59703931201359,1.1507921079733134,0.6644101333196895,2.7603146044368683,2.0982829795208757,2.7603146044368683,yolo11s,0.36801017451718876,2.8629022039310956,2.0,5.725804407862191,10000,0,3,Connector Fuse Pole Switch Transformer,runs/e3t-loop-s{seed},runs/e3t-control-s{seed},runs\reference-yolo11s\weights\best.pt,runs\reference-rtdetr-l\weights\best.pt
e3t,loop_minus_control,0 1 3,153,3.062539056717417,3.0401523783070608,1.7133388492935397,0.9891966458526689,1.1038574365465395,1.1411293292535998,1.1411293292535998,rtdetr,0.006462477403240413,1.5102079041850922,2.0,3.0204158083701844,10000,0,3,Connector Fuse Pole Switch Transformer,runs/e3t-loop-s{seed},runs/e3t-control-s{seed},runs\reference-yolo11s\weights\best.pt,runs\reference-rtdetr-l\weights\best.pt
```

### e3md

```
2026-11-23 07:01:35,068 INFO    __main__: seed 0: re-scoring the loop export with yolo11s and rtdetr
YOLO11s summary (fused): 101 layers, 9,414,735 parameters, 0 gradients, 21.4 GFLOPs
                   all        179        976      0.731      0.486       0.52      0.283
2026-11-23 07:04:21,425 INFO    t2o.metrics.task: captured per-image stats for 179 images from runs\e3md-loop-s0\stage3\translated\data.yaml
rt-detr-l summary: 315 layers, 31,994,015 parameters, 0 gradients, 105.4 GFLOPs
                   all        179        976      0.754      0.468      0.496      0.267
2026-11-23 07:07:10,298 INFO    t2o.metrics.task: captured per-image stats for 179 images from runs\e3md-loop-s0\stage3\translated\data.yaml
2026-11-23 07:07:10,340 INFO    __main__: seed 1: re-scoring the loop export with yolo11s and rtdetr
YOLO11s summary (fused): 101 layers, 9,414,735 parameters, 0 gradients, 21.4 GFLOPs
                   all        179        976      0.712      0.464      0.496      0.255
2026-11-23 07:09:57,829 INFO    t2o.metrics.task: captured per-image stats for 179 images from runs\e3md-loop-s1\stage3\translated\data.yaml
rt-detr-l summary: 315 layers, 31,994,015 parameters, 0 gradients, 105.4 GFLOPs
                   all        179        976      0.692      0.451      0.461      0.244
2026-11-23 07:12:42,668 INFO    t2o.metrics.task: captured per-image stats for 179 images from runs\e3md-loop-s1\stage3\translated\data.yaml
2026-11-23 07:12:42,716 INFO    __main__: seed 2: re-scoring the loop export with yolo11s and rtdetr
YOLO11s summary (fused): 101 layers, 9,414,735 parameters, 0 gradients, 21.4 GFLOPs
                   all        179        976      0.776      0.479      0.515      0.267
2026-11-23 07:15:25,768 INFO    t2o.metrics.task: captured per-image stats for 179 images from runs\e3md-loop-s2\stage3\translated\data.yaml
rt-detr-l summary: 315 layers, 31,994,015 parameters, 0 gradients, 105.4 GFLOPs
                   all        179        976      0.768      0.458       0.49      0.256
2026-11-23 07:18:14,029 INFO    t2o.metrics.task: captured per-image stats for 179 images from runs\e3md-loop-s2\stage3\translated\data.yaml
2026-11-23 07:18:14,151 INFO    __main__: seed 3: re-scoring the loop export with yolo11s and rtdetr
YOLO11s summary (fused): 101 layers, 9,414,735 parameters, 0 gradients, 21.4 GFLOPs
                   all        179        976      0.788      0.455      0.499      0.267
2026-11-23 07:21:08,133 INFO    t2o.metrics.task: captured per-image stats for 179 images from runs\e3md-loop-s3\stage3\translated\data.yaml
rt-detr-l summary: 315 layers, 31,994,015 parameters, 0 gradients, 105.4 GFLOPs
                   all        179        976      0.738       0.47      0.483      0.243
2026-11-23 07:24:03,507 INFO    t2o.metrics.task: captured per-image stats for 179 images from runs\e3md-loop-s3\stage3\translated\data.yaml
2026-11-23 07:24:03,562 INFO    __main__: seed 4: re-scoring the loop export with yolo11s and rtdetr
YOLO11s summary (fused): 101 layers, 9,414,735 parameters, 0 gradients, 21.4 GFLOPs
                   all        179        976      0.754      0.486      0.533      0.278
2026-11-23 07:26:54,252 INFO    t2o.metrics.task: captured per-image stats for 179 images from runs\e3md-loop-s4\stage3\translated\data.yaml
rt-detr-l summary: 315 layers, 31,994,015 parameters, 0 gradients, 105.4 GFLOPs
                   all        179        976       0.76       0.46      0.495      0.258
2026-11-23 07:29:46,024 INFO    t2o.metrics.task: captured per-image stats for 179 images from runs\e3md-loop-s4\stage3\translated\data.yaml
2026-11-23 07:29:46,075 INFO    __main__: seed 5: re-scoring the loop export with yolo11s and rtdetr
YOLO11s summary (fused): 101 layers, 9,414,735 parameters, 0 gradients, 21.4 GFLOPs
                   all        179        976      0.674      0.468      0.488      0.258
2026-11-23 07:32:36,748 INFO    t2o.metrics.task: captured per-image stats for 179 images from runs\e3md-loop-s5\stage3\translated\data.yaml
rt-detr-l summary: 315 layers, 31,994,015 parameters, 0 gradients, 105.4 GFLOPs
                   all        179        976        0.7      0.454      0.469       0.25
2026-11-23 07:35:30,922 INFO    t2o.metrics.task: captured per-image stats for 179 images from runs\e3md-loop-s5\stage3\translated\data.yaml
2026-11-23 07:35:30,970 INFO    __main__: seed 0: re-scoring the control export with yolo11s and rtdetr
YOLO11s summary (fused): 101 layers, 9,414,735 parameters, 0 gradients, 21.4 GFLOPs
                   all        179        976      0.685      0.337      0.367      0.188
2026-11-23 07:38:22,716 INFO    t2o.metrics.task: captured per-image stats for 179 images from runs\e3md-control-s0\stage3\translated\data.yaml
rt-detr-l summary: 315 layers, 31,994,015 parameters, 0 gradients, 105.4 GFLOPs
                   all        179        976      0.641      0.359      0.361      0.174
2026-11-23 07:41:19,559 INFO    t2o.metrics.task: captured per-image stats for 179 images from runs\e3md-control-s0\stage3\translated\data.yaml
2026-11-23 07:41:19,623 INFO    __main__: seed 1: re-scoring the control export with yolo11s and rtdetr
YOLO11s summary (fused): 101 layers, 9,414,735 parameters, 0 gradients, 21.4 GFLOPs
                   all        179        976      0.641      0.352      0.363      0.182
2026-11-23 07:44:11,922 INFO    t2o.metrics.task: captured per-image stats for 179 images from runs\e3md-control-s1\stage3\translated\data.yaml
rt-detr-l summary: 315 layers, 31,994,015 parameters, 0 gradients, 105.4 GFLOPs
                   all        179        976      0.608      0.315      0.329      0.168
2026-11-23 07:47:04,598 INFO    t2o.metrics.task: captured per-image stats for 179 images from runs\e3md-control-s1\stage3\translated\data.yaml
2026-11-23 07:47:04,640 INFO    __main__: seed 2: re-scoring the control export with yolo11s and rtdetr
YOLO11s summary (fused): 101 layers, 9,414,735 parameters, 0 gradients, 21.4 GFLOPs
                   all        179        976      0.636      0.324      0.348      0.175
2026-11-23 07:49:53,091 INFO    t2o.metrics.task: captured per-image stats for 179 images from runs\e3md-control-s2\stage3\translated\data.yaml
rt-detr-l summary: 315 layers, 31,994,015 parameters, 0 gradients, 105.4 GFLOPs
                   all        179        976      0.657      0.324      0.345      0.166
2026-11-23 07:52:44,000 INFO    t2o.metrics.task: captured per-image stats for 179 images from runs\e3md-control-s2\stage3\translated\data.yaml
2026-11-23 07:52:44,043 INFO    __main__: seed 3: re-scoring the control export with yolo11s and rtdetr
YOLO11s summary (fused): 101 layers, 9,414,735 parameters, 0 gradients, 21.4 GFLOPs
                   all        179        976      0.652      0.371      0.376       0.19
2026-11-23 07:55:34,178 INFO    t2o.metrics.task: captured per-image stats for 179 images from runs\e3md-control-s3\stage3\translated\data.yaml
rt-detr-l summary: 315 layers, 31,994,015 parameters, 0 gradients, 105.4 GFLOPs
                   all        179        976      0.646      0.351      0.365      0.181
2026-11-23 07:58:27,480 INFO    t2o.metrics.task: captured per-image stats for 179 images from runs\e3md-control-s3\stage3\translated\data.yaml
2026-11-23 07:58:27,533 INFO    __main__: seed 4: re-scoring the control export with yolo11s and rtdetr
YOLO11s summary (fused): 101 layers, 9,414,735 parameters, 0 gradients, 21.4 GFLOPs
                   all        179        976      0.615      0.361       0.37      0.189
2026-11-23 08:01:25,425 INFO    t2o.metrics.task: captured per-image stats for 179 images from runs\e3md-control-s4\stage3\translated\data.yaml
rt-detr-l summary: 315 layers, 31,994,015 parameters, 0 gradients, 105.4 GFLOPs
                   all        179        976      0.572      0.351      0.349      0.175
2026-11-23 08:04:29,700 INFO    t2o.metrics.task: captured per-image stats for 179 images from runs\e3md-control-s4\stage3\translated\data.yaml
2026-11-23 08:04:29,773 INFO    __main__: seed 5: re-scoring the control export with yolo11s and rtdetr
YOLO11s summary (fused): 101 layers, 9,414,735 parameters, 0 gradients, 21.4 GFLOPs
                   all        179        976      0.689      0.345      0.369      0.189
2026-11-23 08:07:31,121 INFO    t2o.metrics.task: captured per-image stats for 179 images from runs\e3md-control-s5\stage3\translated\data.yaml
rt-detr-l summary: 315 layers, 31,994,015 parameters, 0 gradients, 105.4 GFLOPs
                   all        179        976      0.617      0.347      0.343      0.169
2026-11-23 08:10:33,923 INFO    t2o.metrics.task: captured per-image stats for 179 images from runs\e3md-control-s5\stage3\translated\data.yaml
2026-11-23 08:30:53,552 INFO    __main__: wrote D:\Atick\GitHub\Thermal-To-Optical-Translation\runs\uncertainty-budget\e3md-uncertainty-budget.csv
2026-11-23 08:30:53,552 INFO    __main__: e3md loop_map50: 35.92 ▒ 8.76 mAP points (k = 2; u_seed 0.74, u_image 4.27 by rtdetr, u_judge 0.62)
2026-11-23 08:30:53,552 INFO    __main__: e3md loop_minus_control: 16.72 ▒ 5.71 mAP points (k = 2; u_seed 0.58, u_image 2.72 by yolo11s, u_judge 0.64)
```

```
cell,quantity,seeds,pool,yolo11s_value,rtdetr_value,s,u_seed,yolo11s_image_sd,rtdetr_image_sd,u_image,u_image_judge,u_judge,u_c,k,expanded,resamples,bootstrap_seed,stage,classes,loop_template,control_template,yolo11s_weights,rtdetr_weights
e3md,loop_map50,0 1 2 3 4 5,179,35.92117862472468,33.75758956205884,1.8180673320291858,0.7422228802491116,3.991530045632107,4.270723705592126,4.270723705592126,rtdetr,0.6245743638729271,4.379505555365708,2.0,8.759011110731416,10000,0,3,car_stop color_cone,runs/e3md-loop-s{seed},runs/e3md-control-s{seed},runs\reference-msrs-day-yolo11s-s1\weights\best.pt,runs\reference-msrs-day-rtdetr-l\weights\best.pt
e3md,loop_minus_control,0 1 2 3 4 5,179,16.72127623359739,14.512825970036197,1.4130041552547847,0.5768565308011008,2.719907809145051,2.711899042427841,2.719907809145051,yolo11s,0.6375246770794775,2.8525601941521592,2.0,5.7051203883043184,10000,0,3,car_stop color_cone,runs/e3md-loop-s{seed},runs/e3md-control-s{seed},runs\reference-msrs-day-yolo11s-s1\weights\best.pt,runs\reference-msrs-day-rtdetr-l\weights\best.pt
```

### The budget, in one table

Composed from the four CSVs. Values and terms are in mAP points. The shares are each term's
fraction of u_c², computed from the CSV columns.

| Cell | Quantity | Value | U (k = 2) | Interval | s | u_seed | u_image (judge) | u_judge | Shares seed / image / judge |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| e3b | loop | 84.87 | 5.55 | [79.32, 90.42] | 1.40 | 0.57 | 2.66 (yolo11s) | 0.54 | 4 / 92 / 4% |
| e3t | loop | 86.32 | 5.73 | [80.60, 92.05] | 1.15 | 0.66 | 2.76 (yolo11s) | 0.37 | 5 / 93 / 2% |
| e3f | loop | 44.15 | 5.78 | [38.37, 49.92] | 2.51 | 1.02 | 0.89 (rtdetr) | 2.55 | 13 / 10 / 78% |
| e3md | loop | 35.92 | 8.76 | [27.16, 44.68] | 1.82 | 0.74 | 4.27 (rtdetr) | 0.62 | 3 / 95 / 2% |
| e3b | loop − control | +5.12 | 3.84 | [+1.28, +8.96] | 3.84 | 1.57 | 1.08 (rtdetr) | 0.22 | 67 / 32 / 1% |
| e3t | loop − control | +3.06 | 3.02 | [+0.04, +6.08] | 1.71 | 0.99 | 1.14 (rtdetr) | 0.01 | 43 / 57 / 0% |
| e3f | loop − control | +35.12 | 7.08 | [+28.04, +42.20] | 7.86 | 3.21 | 0.67 (yolo11s) | 1.33 | 82 / 4 / 14% |
| e3md | loop − control | +16.72 | 5.71 | [+11.02, +22.43] | 1.41 | 0.58 | 2.72 (yolo11s) | 0.64 | 4 / 91 / 5% |

Re-render from the results files without re-running: `column -s, -t < logs/2026-11-22-UNCERTAINTY-BUDGET-04-<cell>-budget.csv`

## Findings

### F259 — The headline measurement carries an expanded uncertainty of 5.5–8.8 mAP points at k = 2 on every cell: loop stage-3 zero-shot mAP@50 84.87 ± 5.55 (e3b), 86.32 ± 5.73 (e3t), 44.15 ± 5.78 (e3f, 3-class) and 35.92 ± 8.76 (e3md, 2-class); on custom and msrs-day the image term alone is 92–95% of u_c²

- **Custom and msrs-day.** u_image is 2.66 (e3b), 2.76 (e3t) and 4.27 (e3md). The other two terms
  together stay at or under 8% of u_c²: u_seed 0.57 / 0.66 / 0.74 and u_judge 0.54 / 0.37 / 0.62.
  On these cells the budget is set by how few val images there are (153 and 179), not by seeds
  or judges.
- **FLIR is the exception (F263).** Its 1,013-image pool gives an image term of 0.89, about a
  third of custom's. That is a reading of pool size against the bootstrap sd. Nothing here
  varied the pool to isolate it.
- **The values match the earlier records.** The loop means are the ones those records report:
  e3f 44.15 is record 016's 0.4415 (F137), and e3md 35.92 is record 024's 0.3592.

### F260 — Every loop − control delta clears zero at k = 2: e3b +5.12 ± 3.84 [+1.28, +8.96], e3t +3.06 ± 3.02 [+0.04, +6.08], e3f +35.12 ± 7.08 [+28.04, +42.20], e3md +16.72 ± 5.71 [+11.02, +22.43]; e3t clears it by 0.04 points, at n = 3, where k = 2 covers less than 95%

- **The comparison is zero, no effect.** The deltas are the headline deltas of records 007, 010,
  016 and 024 to four digits: +0.0512, +0.0306, +0.3512 (F136) and +0.1672 (F168).
- **e3t's interval is not robust.** Its lower end is 0.04 points above zero, and any k above
  2.03 (3.0625 ÷ 1.5102) would put it below zero. It has only 3 seeds, and ADR-01's
  Consequences say k = 2 under-covers there, because Welch–Satterthwaite would give a larger k.
  This record does not compute that k: ADR-01 fixed k at 2.
- **e3b's lower end (+1.28) is under the 2-point bar F189 used.** Margin is now non-inferiority
  to ModTr, so this is context, not a verdict.

### F261 — Pairing shrinks the image term: the delta's u_image is 0.41× the absolute's on e3b (1.08 vs 2.66) and e3t (1.14 vs 2.76), 0.64× on e3md (2.72 vs 4.27) and 0.75× on e3f (0.67 vs 0.89)

- **The comparison** is the loop's own absolute image term on the same cell and pool.
- **It holds per judge too**, so the judge that set u_image is not what makes the difference.
  yolo11s gives delta against absolute 1.008 vs 2.662 (e3b), 1.104 vs 2.760 (e3t), 0.672 vs
  0.811 (e3f) and 2.720 vs 3.992 (e3md). RT-DETR-l gives 1.084 vs 2.394, 1.141 vs 2.098, 0.588
  vs 0.893 and 2.712 vs 4.271.
- **This is what plan Q2 expected.** A shared image draw cancels the part of the image noise that
  both arms see, so the delta is measured more tightly per image than either arm's level.

### F262 — The seed term is the largest in e3b's delta budget: s reproduces record 027's 3.84 points exactly (3.8397), and u_seed 1.57 against u_image 1.08 is 67% of u_c² against 32%; on e3t (43%) and e3md (4%) the image term leads instead

- **F192 is reproduced and confirmed on its own cell.** It reported an e3b paired-delta seed sd of
  3.84 from the same six seeds, and this run returns 3.8397. Under ADR-01's s/√n, that spread is
  still the largest term of the e3b delta's budget. That is F192's warning that one seed's
  image CI understates the uncertainty, now in budget form.
- **It does not hold on every cell.** On e3t the seed share is 43%, under the image term's 57%.
  On e3md it is 4%. FLIR's 82% has a separate cause (F263).

### F263 — FLIR's budget is driven by its two known weak points: the delta's seed term is 82% of u_c² because its controls collapsed, and the absolute's judge term is 78% because its RT-DETR-l is the epoch-1 checkpoint, which also set its u_image

- **The delta: collapsed controls (F186).** s = 7.86 points, 2.0–5.6× the other cells' 3.84,
  1.71 and 1.41. The all-class yolo11s re-scores of the six controls are 0.187, 0.092, 0.0374,
  0.000179, 0.0867 and 0.00279, against 0.315–0.375 for the six loop seeds (Results, e3f). Some
  controls work and some have collapsed, so the delta's seed spread mostly measures which
  controls collapsed. The plan anticipated this. It is the measured result, not a bug.
- **The absolute: the epoch-1 judge (F187).** RT-DETR-l reads the loop at 52.98 against yolo11s's
  44.15, a gap of 8.83 points. On the other cells the gap is 1.27–2.16. u_judge is therefore
  2.55, the largest term.
- **The same judge set the image term.** Its bootstrap sd was 0.893 against yolo11s's 0.811.
  ADR-01's Consequences required this disclosure.
- **What it means.** FLIR's absolute U of 5.78 rests mostly on how far a judge that F187 calls
  unreliable sits from the reference.

### F264 — All 84 whole-pool re-scores matched `metrics.json` within 5e-4 mAP50: 42 stage-3 exports × 2 judges, on all three datasets, so the per-image path reproduces RT-DETR-l's stored scores as well as yolo11s's

- **The evidence is a branch that never fired.** `scripts/uncertainty_budget.py:166` exits on
  any re-score more than `RESCORE_TOLERANCE` (5e-4) from the stored value, and all four runs
  wrote their CSV.
- **The comparison** is the stored stage-3 `zero_shot.map50` and `judges.rtdetr.zero_shot.map50`,
  which record 026 wrote.
- **This extends F191**, which showed the capture path reproducing `evaluate_detector` for yolo11s
  on 18 custom whole-pool mAP50s. It now holds for RT-DETR-l and for FLIR and msrs-day.
- **The matched values themselves are not logged.** Only the absence of a mismatch is observed.

### F265 — The GPU passes cost what the plan assumed, the CPU bootstrap did not: every judge pass took 2.9–3.1 min on every cell, from 153 to 1,013 images, but the 10,000-resample bootstrap took 20 min (e3md) to 7 h 46 min (e3f), 86% of FLIR's 9 h 01 min

Times are taken from the log lines. Passes run from the first `re-scoring` line to the last
`captured per-image stats` line. The bootstrap runs from that line to `wrote`.

| Cell | Passes | Pass phase | Per pass | Bootstrap |
| --- | --- | --- | --- | --- |
| e3b | 24 | 1 h 12 min 19 s | 3.01 min | 59 min 35 s |
| e3t | 12 | 34 min 20 s | 2.86 min | 28 min 50 s |
| e3f | 24 | 1 h 14 min 34 s | 3.11 min | 7 h 46 min 12 s |
| e3md | 24 | 1 h 08 min 58 s | 2.87 min | 20 min 20 s |

- **The plan's "about 3 min a val pass" (record 027) holds on every cell**, FLIR's 1,013 images
  included.
- **The bootstrap is what scales.** e3t has half of e3b's seeds and took half of e3b's bootstrap
  time (28.8 vs 59.6 min). FLIR's took 7.8× e3b's on 6.6× the images.
- **e3md is the outlier:** 179 images in 20 min, against e3b's 153 in 60. That is a reading
  only. It has 2 primary classes against custom's 5, and nothing here isolates class count or
  detection count as the cause.
- **The custom bootstraps shared the CPU with FLIR's**, which may have slowed both. See
  Provenance caveats.

## Provenance caveats

- **Results is an extract.** It is the matching lines of each log, copied byte for byte by
  `grep`, not the whole console. The progress bars, label-cache scans, `Slow image access`
  warnings, `Speed:` lines and manifest lines are left out. The unfiltered logs are in `logs/`.
- **The `all` rows are all-class.** FLIR's per-seed 3-class and msrs-day's per-seed 2-class
  values are not in any log. Only the seed means and the s column in the CSVs carry them.
- **FLIR's RT-DETR-l is the epoch-1 checkpoint (F187).** It set u_image for FLIR's absolute
  (0.893 vs 0.811) and drives its u_judge (F263). The budget discloses this and does not correct
  for it (plan, Out of Scope).
- **e3t has n = 3 seeds.** k = 2 under-covers there (ADR-01), and its delta interval's lower end
  is +0.04.
- **Independence is assumed, not tested.** The quadrature treats the three terms as
  independent. The judge term is partly systematic (F203), so u_c may understate the uncertainty
  where judges disagree by arm.
- **Every number is on val.** Val is the reporting split (`docs/goal.md` Constraints). These are
  in-sample budgets on the images every earlier record also reported on.
- **The re-score check is observed only as not firing (F264).** The matched values are not
  logged.
- **The timings overlap.** e3b's bootstrap (11:07–12:06) and all of e3t (12:46–13:50) ran during
  e3f's bootstrap (11:09–18:56) on the same 64-core CPU, so F265's bootstrap times include that
  contention. Whether anything else ran on the machine is not recorded.
- **`gpu0_torch` appears in all four blocks**, including the two `cuda:1` runs. Record 042's blocks show the
  same.
- **Every yolo11s pass printed `Slow image access detected`**, and every RT-DETR-l pass on the
  same export, which followed it, printed `Fast image access` (42 of each). The printed read
  speeds are garbled in the logs, so they are not quoted. This affects timing only.
- **The CSVs in `logs/` are the bundle's copies.** The originals stay on the server at
  `runs/uncertainty-budget/<cell>-uncertainty-budget.csv`.

## Next

The eight rows above are the uncertainty budget `docs/goal.md:93-95` asks for, and they go into
the paper's measurement section as they stand. The roadmap row (`docs/roadmap.md:265`) closes
with this record.

No further run follows from it. The plan's Out of Scope rules out new seeds, new judges and
retraining FLIR's RT-DETR-l. So the two thin points stay as stated: e3t's delta, whose interval
clears zero by 0.04 points at n = 3, and FLIR's absolute, which rests on the epoch-1 judge. The
budget reports them rather than fixing them.

One prediction any later budget can be checked against: when an E3-shaped cell is budgeted on a
pool of at most 200 val images, the image term will again be the largest term of its absolute
budget (here 92–95% of u_c² on all three such cells).
