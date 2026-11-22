# 042 — CycleGAN as the direct FLIR translator: the loop arm matches pix2pix at stage 1 (4-class zero-shot 0.3129 vs 0.2981, seeds 0–2, paired +0.0148), the control arm beats it and never collapses, and the detector's lift over stage 0 is about the same on both backbones

**Date:** 2026-11-17 · **Task:** CYCLEGAN-DIRECT-FLIR-01 · **Machine:** VSIBMEOT05, 2× A100 (preflight, probe and the three control seeds on `cuda:0`; the three loop seeds on `cuda:1`) · **Wall clock:** 4 d 10 h 57 min end to end (2026-11-17 21:55:40 → 2026-11-22 08:52:13 +03:00), most of it idle: the campaign itself ran 30 h 03 min (2026-11-18 09:18:17 → 2026-11-19 15:21:28), and the achieved-share read came 2 d 17 h after it. Per step: preflight 12 s, probe 2 h 39 min 37 s, loss-share 27 s, control-s0 8 h 39 min 25 s, control-s1 8 h 39 min 09 s, control-s2 8 h 41 min 37 s (`cuda:0`, back to back: 26 h 00 min), loop-s0 10 h 06 min 31 s, loop-s1 10 h 03 min 22 s, loop-s2 9 h 52 min 56 s (`cuda:1`, back to back: 30 h 03 min), achieved-share 2 min 06 s. Each campaign step includes `t2o faithfulness --write-back` on both stages
**git_sha:** `pre-spec-migration-316-g3bb5118` for the preflight, probe and loss-share; `pre-spec-migration-318-g8086363` for the six campaign runs and the achieved-share read. Both clean, no `-dirty` suffix. Between them, `git diff 3bb5118 8086363 --stat` touches only the two e3 CycleGAN configs (`grad_scale` 0.6 → 0.25 and the dose and timing comments, CYCLEGAN-DIRECT-FLIR-02) and this feature's `tasks.md` · **W&B:** group `e3f-cyclegan`, project `thermal-to-optical` on the server's self-hosted instance; runs `khlbo9ss` (probe), `ldr86v52` / `gc0g26qv` / `1cnmcnc1` (control s0 / s1 / s2), `z934ulyc` / `itlb4ocg` / `dvropaq7` (loop s0 / s1 / s2) · **Log:** `logs/2026-11-17-CYCLEGAN-DIRECT-FLIR-01-preflight.txt`, `logs/2026-11-17-CYCLEGAN-DIRECT-FLIR-01-probe.txt`, `logs/2026-11-17-CYCLEGAN-DIRECT-FLIR-01-loss-share.txt` (byte-identical copy: `logs/2026-11-18-CYCLEGAN-DIRECT-FLIR-01-loss-share.txt`), `logs/2026-11-18-CYCLEGAN-DIRECT-FLIR-01-e3f-cyclegan-control-s0-filtered.txt`, `logs/2026-11-18-CYCLEGAN-DIRECT-FLIR-01-e3f-cyclegan-control-s1-filtered.txt`, `logs/2026-11-18-CYCLEGAN-DIRECT-FLIR-01-e3f-cyclegan-control-s2-filtered.txt`, `logs/2026-11-18-CYCLEGAN-DIRECT-FLIR-01-e3f-cyclegan-loop-s0-filtered.txt`, `logs/2026-11-18-CYCLEGAN-DIRECT-FLIR-01-e3f-cyclegan-loop-s1-filtered.txt`, `logs/2026-11-18-CYCLEGAN-DIRECT-FLIR-01-e3f-cyclegan-loop-s2-filtered.txt`, `logs/2026-11-18-CYCLEGAN-DIRECT-FLIR-01-achieved-share.txt`

This is the professor's paired → unpaired question, as paper-2 exploration (plan, Standing): no
TIM claim. CycleGAN takes pix2pix's place in the e3 loop on FLIR, with 1-channel thermal as its
direct input, and is read against e3f's pix2pix (record 016) at stages 0 and 1 (plan Q1). Two
stages of 100 epochs each, two arms, three seeds (Q4, Q5):

- **control (`cuda:0`):** `task_weights [0, 0]`, no detection term in either stage.
- **loop (`cuda:1`):** `task_weights [0, 1]`; in stage 1 the frozen FLIR `yolo11n`'s loss trains
  CycleGAN's forward generator at `grad_scale` 0.25.

Before the campaign, a 50-epoch probe of the loop config at `grad_scale` 0.6 measured the detection
share, and CYCLEGAN-DIRECT-FLIR-02 set 0.25 from it. The read is CycleGAN vs pix2pix only, never
vs raw thermal (plan, How to read the result).

**The comparison is recipe against recipe**, not a controlled paired-vs-unpaired test: CycleGAN's
objective, batch size (1 vs 8), learning-rate schedule and precision (float32 vs bf16) all differ
from pix2pix's (plan Summary).

## Command

From the provenance blocks, as run:

```
# 1. preflight (git 3bb5118)
Get-Content dataset/processed/flir/data.yaml -TotalCount 2; Test-Path dataset/processed/flir/data.yaml runs/reference-flir-yolo11s/weights/best.pt runs/inloop-flir-yolo11n/weights/best.pt

# 2. dose probe (git 3bb5118)
uv run t2o loop --config experiments/e3_cyclegan_loop.yaml --data dataset/processed/flir/data.yaml --max-train-images 600 --val-loss-images 153 --workers 4 --resume --wandb --group e3f-cyclegan --task-weights 1 --epochs 50 --seed 0 --name probe-e3f-cyclegan --no-detector --device cuda:0

# 3. probe share over its constant-rate first 25 epochs (git 3bb5118)
uv run python scripts/loss_share.py --runs runs/probe-e3f-cyclegan --first-epochs 25

# 4A. control, seeds 0, 1, 2 in turn on cuda:0 (git 8086363)
uv run t2o loop --config experiments/e3_cyclegan_control.yaml --data dataset/processed/flir/data.yaml --max-train-images 600 --val-loss-images 153 --workers 4 --resume --wandb --group e3f-cyclegan --seed 0 --name e3f-cyclegan-control-s0 --device cuda:0; then t2o faithfulness on stage0 and stage1 --write-back
uv run t2o loop --config experiments/e3_cyclegan_control.yaml --data dataset/processed/flir/data.yaml --max-train-images 600 --val-loss-images 153 --workers 4 --resume --wandb --group e3f-cyclegan --seed 1 --name e3f-cyclegan-control-s1 --device cuda:0; then t2o faithfulness on stage0 and stage1 --write-back
uv run t2o loop --config experiments/e3_cyclegan_control.yaml --data dataset/processed/flir/data.yaml --max-train-images 600 --val-loss-images 153 --workers 4 --resume --wandb --group e3f-cyclegan --seed 2 --name e3f-cyclegan-control-s2 --device cuda:0; then t2o faithfulness on stage0 and stage1 --write-back

# 4B. loop, seeds 0, 1, 2 in turn on cuda:1 (git 8086363)
uv run t2o loop --config experiments/e3_cyclegan_loop.yaml --data dataset/processed/flir/data.yaml --max-train-images 600 --val-loss-images 153 --workers 4 --resume --wandb --group e3f-cyclegan --seed 0 --name e3f-cyclegan-loop-s0 --device cuda:1; then t2o faithfulness on stage0 and stage1 --write-back
uv run t2o loop --config experiments/e3_cyclegan_loop.yaml --data dataset/processed/flir/data.yaml --max-train-images 600 --val-loss-images 153 --workers 4 --resume --wandb --group e3f-cyclegan --seed 1 --name e3f-cyclegan-loop-s1 --device cuda:1; then t2o faithfulness on stage0 and stage1 --write-back
uv run t2o loop --config experiments/e3_cyclegan_loop.yaml --data dataset/processed/flir/data.yaml --max-train-images 600 --val-loss-images 153 --workers 4 --resume --wandb --group e3f-cyclegan --seed 2 --name e3f-cyclegan-loop-s2 --device cuda:1; then t2o faithfulness on stage0 and stage1 --write-back

# 5. the share the loop runs reached, over all 100 epochs per stage and over the first 25 (git 8086363)
uv run python scripts/loss_share.py --runs 'runs/e3f-cyclegan-loop-s*'; then --first-epochs 25
```

The campaign blocks' `command` lines abbreviate the faithfulness call ("then t2o faithfulness on
stage0 and stage1 --write-back"); its exact flags are not in any log.

## Environment

The preflight log's block. The other nine blocks differ from it only in their `captured`,
`command` and `git_sha` lines (checked with `diff` on every block with those three lines removed:
no differences). All ten say `gpu0_torch`, including the three `cuda:1` runs.

```
=== PROVENANCE ===
captured: 2026-11-17 21:55:40 +03:00
hostname: VSIBMEOT05
os: Microsoft Windows Server 2022 Standard 10.0.20348 (build 20348)
cpu: AMD EPYC 7763 64-Core Processor
cpu_logical_cores: 64
ram_total: 128.0 GB
gpu: NVIDIA A100-SXM4-40GB, 40960 MiB, 582.16; NVIDIA A100-SXM4-40GB, 40960 MiB, 582.16
cuda_driver: 13.0
git_sha: pre-spec-migration-316-g3bb5118
working_dir: D:\Atick\GitHub\Thermal-To-Optical-Translation
command: Get-Content dataset/processed/flir/data.yaml -TotalCount 2; Test-Path dataset/processed/flir/data.yaml runs/reference-flir-yolo11s/weights/best.pt runs/inloop-flir-yolo11n/weights/best.pt
python: 3.12.7
torch: 2.12.1+cu130
cuda_torch_build: 13.0
cudnn: 92000
cuda_available: True
gpu0_torch: NVIDIA A100-SXM4-40GB, 39.7 GiB, sm 8.0
=== END PROVENANCE ===
```

## Configuration

| Axis | Value | Where it is evidenced |
| --- | --- | --- |
| Arms | `experiments/e3_cyclegan_{control,loop}.yaml` at `8086363`, identical except `coupling.task_weights` (`[0.0, 0.0]` / `[0.0, 1.0]`) and `runtime.name` | `diff` of the two files; `tests/test_e3_cyclegan_experiments.py` |
| Translator | plain CycleGAN: `resnet_9blocks` G, `basic` D, ngf = ndf = 64, `lambda_cycle` 10, `lambda_identity` 0 (plan Q3), no paired term | the configs |
| Schedule | 2 stages × 100 epochs (Q5), batch 1, so 60,000 updates per stage; `lr` 2.0e-4, constant over stage 0 and linear to zero over stage 1 (the schedule spans the run); float32 (`amp` is not read by `cyclegan`); `hflip` 0.5; full frames | the configs; 200 `epoch N took` lines per run |
| Data | FLIR `dataset/processed/flir/data.yaml`, 4 classes; train capped 600 of 4,129, val loss on 153, export and scoring on all 1,013 val. `data.infrared_channels: 1`, `data.unpaired_visible: true`, train targets drawn by a permutation seeded with the run seed | `600 paired samples (capped from 4129)`; `permutation seeded 0` / `1` / `2` lines |
| Dose | loop stage 1 at `task_weights` 1 × `grad_scale` 0.25 = λ_eff 0.25, set by CYCLEGAN-DIRECT-FLIR-02 from the probe's 44.1% at 0.6 | the loss-share and achieved-share logs; the config comment at `8086363` |
| Seeds | 0, 1, 2 (e3f's first three), one arm per card, each seed's pair split across the two cards | the commands |
| In-loop detector | `runs/inloop-flir-yolo11n/weights/best.pt`, e3f's | the config; record 016's pre-registration |
| Zero-shot judge | `runs/reference-flir-yolo11s/weights/best.pt`, e3f's, on the 1,013 real val labels | `YOLO11s summary (fused)` before each `eval best.pt` line |
| Adapted arm | `yolo11n` fine-tuned 50 epochs on each stage's 600 train translations from the in-loop weights, scored on translated val | `detector stage0:` / `stage1:` lines |
| Faithfulness | `t2o faithfulness --write-back` on both stages, same judge, IoU 0.5, conf 0.25 | the faithfulness lines; the configs' `metrics` |
| pix2pix side | e3f (record 016), seeds 0–2 at stages 0 and 1, from `docs/results/e3f-tidy.csv` (`zero_shot.map50`, `fidelity.*`, `detector.map50`). Same data, judge, in-loop and init weights; e3f ran at `--workers 8` (result-neutral since F151–F153) | the CSV; record 016's Command |
| Config hash | not printed by any log | — |

## Results

### Steps 1–3 — preflight, dose probe, probe share

Preflight, the result lines verbatim:

```
path: D:\Atick\GitHub\Thermal-To-Optical-Translation\dataset\processed\flir
train: train/visible/images
True
True
True
```

The probe, an excerpt: the first, 25th, 26th and last epoch timing lines and the closing `t2o`
lines. Rebuilt with `grep -E 'epoch (0|24|25|49) took|stage 0 done|t2o.cli|=== FINISHED'`. Over
its 50 epochs: 167.0–206.0 s, mean 188.9 s, first 25 mean 181.4 s, last 25 mean 196.3 s; peak
7.71 GiB allocated, 8.44 GiB reserved of 39.70 GiB.

```
2026-11-17 22:01:19,188 INFO    t2o.engine.trainer: epoch 0 took 179.6 s
2026-11-17 23:14:11,391 INFO    t2o.engine.trainer: epoch 24 took 189.4 s
2026-11-17 23:17:14,811 INFO    t2o.engine.trainer: epoch 25 took 182.3 s
2026-11-18 00:36:19,623 INFO    t2o.engine.trainer: epoch 49 took 200.1 s
2026-11-18 00:36:20,312 INFO    t2o.engine.loop: stage 0 done: task_weight=1.0 epochs=50
2026-11-18 00:36:20,519 INFO    t2o.cli: stage 0 (task_weight=1.0): 50 epochs
=== FINISHED 2026-11-18 00:36:22 +03:00 ===
```

The probe's share, verbatim:

```
2026-11-18 09:05:56,271 INFO    __main__: stage runs  epochs     w lambda_eff     loss_l2  loss_lpips    loss_gan  loss_cycle    loss_idt    loss_det  loss_total     w*det   share
2026-11-18 09:05:56,271 INFO    __main__:     0    1      25   1.0     0.6000          --          --      1.1487      2.5266          --      2.8949      6.5701    2.8949   44.1%
=== FINISHED 2026-11-18 09:05:58 +03:00 ===
```

### Step 4 — the six campaign runs

An excerpt of each log: every `t2o.cli`, `t2o.metrics`, `t2o.engine.loop` and
`t2o.engine.detector_stage` line, the first and last epoch timing lines of each stage, and the
FINISHED stamp. It leaves out the other per-epoch lines, the data-loading and W&B lines, the
ultralytics output and the network-init lines. Rebuilt with
`grep -E 't2o\.(cli|metrics|engine\.(loop|detector_stage))|=== FINISHED|epoch (0|99|100|199) took' <log>`.

Every run logged 200 `epoch N took` lines and two `stage N done` lines, and none resumed. Epoch
times, measured over all 200 lines of each log:

| run | stage 0 train | stage 1 train | stage 1 median epoch | boundary after stage 0 / 1 | peak reserved |
| --- | --- | --- | --- | --- | --- |
| control-s0 | 3.98 h | 3.99 h | 143.9 s | 18 min 35 s / 17 min 20 s | 10.18 GiB |
| control-s1 | 3.98 h | 3.99 h | 143.7 s | 17 min 26 s / 17 min 59 s | 10.07 GiB |
| control-s2 | 4.00 h | 4.00 h | 144.2 s | 18 min 27 s / 17 min 57 s | 10.18 GiB |
| loop-s0 | 4.01 h | 5.39 h | 194.6 s | 18 min 50 s / 17 min 17 s | 10.18 GiB |
| loop-s1 | 3.99 h | 5.39 h | 194.4 s | 17 min 47 s / 17 min 11 s | 10.07 GiB |
| loop-s2 | 4.02 h | 5.21 h | 185.0 s | 17 min 45 s / 15 min 57 s | 10.18 GiB |

A boundary is the last epoch's timing line to `stage N done`: export, zero-shot, fidelity and the
50-epoch fine-tune together. loop-s2's stage 1 ran 27 epochs while control-s2 was still running
on `cuda:0` (mean 195.9 s) and 73 after it finished (mean 184.5 s).

control-s0:

```
2026-11-18 09:21:13,520 INFO    t2o.engine.trainer: epoch 0 took 142.4 s
2026-11-18 13:18:56,478 INFO    t2o.engine.trainer: epoch 99 took 142.3 s
2026-11-18 13:22:42,481 INFO    t2o.metrics.task: eval best.pt on data.yaml: P 0.2588  R 0.1223  mAP50 0.1102  mAP50-95 0.0469
2026-11-18 13:23:28,614 INFO    t2o.metrics.fidelity: fidelity val vs visible (1013 images): PSNR 13.05  SSIM 0.5086  LPIPS 0.5015  FID 108.34  KID 0.0690+-0.0091
2026-11-18 13:37:31,957 INFO    t2o.engine.detector_stage: detector stage0: P 0.5413  R 0.3946  mAP50 0.4433  mAP50-95 0.2174
2026-11-18 13:37:31,971 INFO    t2o.engine.loop: stage 0 done: task_weight=0.0 epochs=100
2026-11-18 13:39:59,114 INFO    t2o.engine.trainer: epoch 0 took 145.8 s
2026-11-18 17:38:09,153 INFO    t2o.engine.trainer: epoch 99 took 142.8 s
2026-11-18 17:41:44,262 INFO    t2o.metrics.task: eval best.pt on data.yaml: P 0.5878  R 0.1205  mAP50 0.1146  mAP50-95 0.0479
2026-11-18 17:42:28,124 INFO    t2o.metrics.fidelity: fidelity val vs visible (1013 images): PSNR 13.10  SSIM 0.5165  LPIPS 0.4686  FID 88.09  KID 0.0423+-0.0071
2026-11-18 17:55:29,353 INFO    t2o.engine.detector_stage: detector stage1: P 0.6030  R 0.3876  mAP50 0.4427  mAP50-95 0.2200
2026-11-18 17:55:29,363 INFO    t2o.engine.loop: stage 1 done: task_weight=0.0 epochs=100
2026-11-18 17:55:29,591 INFO    t2o.cli: stage 0 (task_weight=0.0): 100 epochs | zero-shot mAP50 0.1102 | LPIPS 0.5015 | fine-tuned mAP50 0.4433
2026-11-18 17:55:29,591 INFO    t2o.cli: stage 1 (task_weight=0.0): 100 epochs | zero-shot mAP50 0.1146 | LPIPS 0.4686 | fine-tuned mAP50 0.4427
2026-11-18 17:56:36,462 INFO    t2o.metrics.faithfulness: faithfulness val on 1013 pairs: false-object 0.3318  missed-object 0.8977  consistency 0.0943
2026-11-18 17:56:36,483 INFO    t2o.cli:   false-object rate       0.3318  (LOWER better)
2026-11-18 17:56:36,483 INFO    t2o.cli:   missed-object rate      0.8977  (LOWER better)
2026-11-18 17:56:36,483 INFO    t2o.cli:   detection-consistency   0.0943  (higher better)
2026-11-18 17:56:36,483 INFO    t2o.cli:     bicycle        false 0.5594  missed 0.8250
2026-11-18 17:56:36,483 INFO    t2o.cli:     car            false 0.2392  missed 0.8341
2026-11-18 17:56:36,483 INFO    t2o.cli:     dog            false 1.0000  missed 1.0000
2026-11-18 17:56:36,483 INFO    t2o.cli:     person         false 0.5110  missed 0.9676
2026-11-18 17:56:36,514 INFO    t2o.engine.loop: recorded faithfulness into D:\Atick\GitHub\Thermal-To-Optical-Translation\runs\e3f-cyclegan-control-s0\metrics.json stage 0
2026-11-18 17:57:40,298 INFO    t2o.metrics.faithfulness: faithfulness val on 1013 pairs: false-object 0.3929  missed-object 0.8894  consistency 0.0983
2026-11-18 17:57:40,312 INFO    t2o.cli:   false-object rate       0.3929  (LOWER better)
2026-11-18 17:57:40,313 INFO    t2o.cli:   missed-object rate      0.8894  (LOWER better)
2026-11-18 17:57:40,313 INFO    t2o.cli:   detection-consistency   0.0983  (higher better)
2026-11-18 17:57:40,313 INFO    t2o.cli:     bicycle        false 0.7692  missed 0.7917
2026-11-18 17:57:40,313 INFO    t2o.cli:     car            false 0.2531  missed 0.8390
2026-11-18 17:57:40,313 INFO    t2o.cli:     dog            false 1.0000  missed 1.0000
2026-11-18 17:57:40,314 INFO    t2o.cli:     person         false 0.3949  missed 0.9481
2026-11-18 17:57:40,345 INFO    t2o.engine.loop: recorded faithfulness into D:\Atick\GitHub\Thermal-To-Optical-Translation\runs\e3f-cyclegan-control-s0\metrics.json stage 1
=== FINISHED 2026-11-18 17:57:42 +03:00 ===
```

control-s1:

```
2026-11-18 18:00:42,856 INFO    t2o.engine.trainer: epoch 0 took 143.6 s
2026-11-18 21:58:34,667 INFO    t2o.engine.trainer: epoch 99 took 141.2 s
2026-11-18 22:02:05,977 INFO    t2o.metrics.task: eval best.pt on data.yaml: P 0.3671  R 0.2045  mAP50 0.2176  mAP50-95 0.0985
2026-11-18 22:02:47,102 INFO    t2o.metrics.fidelity: fidelity val vs visible (1013 images): PSNR 12.11  SSIM 0.5082  LPIPS 0.5110  FID 114.27  KID 0.0785+-0.0104
2026-11-18 22:16:00,092 INFO    t2o.engine.detector_stage: detector stage0: P 0.5229  R 0.3883  mAP50 0.4419  mAP50-95 0.2327
2026-11-18 22:16:00,102 INFO    t2o.engine.loop: stage 0 done: task_weight=0.0 epochs=100
2026-11-18 22:18:23,149 INFO    t2o.engine.trainer: epoch 0 took 141.9 s
2026-11-19 02:16:28,051 INFO    t2o.engine.trainer: epoch 99 took 144.7 s
2026-11-19 02:20:24,071 INFO    t2o.metrics.task: eval best.pt on data.yaml: P 0.3791  R 0.2035  mAP50 0.2023  mAP50-95 0.0913
2026-11-19 02:21:08,645 INFO    t2o.metrics.fidelity: fidelity val vs visible (1013 images): PSNR 12.11  SSIM 0.4958  LPIPS 0.4870  FID 90.14  KID 0.0456+-0.0109
2026-11-19 02:34:27,580 INFO    t2o.engine.detector_stage: detector stage1: P 0.5271  R 0.4003  mAP50 0.4521  mAP50-95 0.2327
2026-11-19 02:34:27,601 INFO    t2o.engine.loop: stage 1 done: task_weight=0.0 epochs=100
2026-11-19 02:34:27,904 INFO    t2o.cli: stage 0 (task_weight=0.0): 100 epochs | zero-shot mAP50 0.2176 | LPIPS 0.5110 | fine-tuned mAP50 0.4419
2026-11-19 02:34:27,905 INFO    t2o.cli: stage 1 (task_weight=0.0): 100 epochs | zero-shot mAP50 0.2023 | LPIPS 0.4870 | fine-tuned mAP50 0.4521
2026-11-19 02:35:39,582 INFO    t2o.metrics.faithfulness: faithfulness val on 1013 pairs: false-object 0.2210  missed-object 0.7194  consistency 0.2347
2026-11-19 02:35:39,582 INFO    t2o.cli:   false-object rate       0.2210  (LOWER better)
2026-11-19 02:35:39,591 INFO    t2o.cli:   missed-object rate      0.7194  (LOWER better)
2026-11-19 02:35:39,592 INFO    t2o.cli:   detection-consistency   0.2347  (higher better)
2026-11-19 02:35:39,592 INFO    t2o.cli:     bicycle        false 0.6602  missed 0.9028
2026-11-19 02:35:39,592 INFO    t2o.cli:     car            false 0.0792  missed 0.6673
2026-11-19 02:35:39,592 INFO    t2o.cli:     dog            false 1.0000  missed 1.0000
2026-11-19 02:35:39,592 INFO    t2o.cli:     person         false 0.3260  missed 0.7548
2026-11-19 02:35:39,628 INFO    t2o.engine.loop: recorded faithfulness into D:\Atick\GitHub\Thermal-To-Optical-Translation\runs\e3f-cyclegan-control-s1\metrics.json stage 0
2026-11-19 02:36:52,548 INFO    t2o.metrics.faithfulness: faithfulness val on 1013 pairs: false-object 0.2749  missed-object 0.7480  consistency 0.2155
2026-11-19 02:36:52,562 INFO    t2o.cli:   false-object rate       0.2749  (LOWER better)
2026-11-19 02:36:52,562 INFO    t2o.cli:   missed-object rate      0.7480  (LOWER better)
2026-11-19 02:36:52,562 INFO    t2o.cli:   detection-consistency   0.2155  (higher better)
2026-11-19 02:36:52,562 INFO    t2o.cli:     bicycle        false 0.7904  missed 0.8056
2026-11-19 02:36:52,562 INFO    t2o.cli:     car            false 0.1401  missed 0.6547
2026-11-19 02:36:52,562 INFO    t2o.cli:     dog            false 0.0000  missed 1.0000
2026-11-19 02:36:52,562 INFO    t2o.cli:     person         false 0.3260  missed 0.8359
2026-11-19 02:36:52,600 INFO    t2o.engine.loop: recorded faithfulness into D:\Atick\GitHub\Thermal-To-Optical-Translation\runs\e3f-cyclegan-control-s1\metrics.json stage 1
=== FINISHED 2026-11-19 02:36:54 +03:00 ===
```

control-s2:

```
2026-11-19 02:40:00,829 INFO    t2o.engine.trainer: epoch 0 took 145.1 s
2026-11-19 06:38:33,364 INFO    t2o.engine.trainer: epoch 99 took 143.5 s
2026-11-19 06:42:27,526 INFO    t2o.metrics.task: eval best.pt on data.yaml: P 0.3615  R 0.1786  mAP50 0.1830  mAP50-95 0.0812
2026-11-19 06:43:15,528 INFO    t2o.metrics.fidelity: fidelity val vs visible (1013 images): PSNR 12.05  SSIM 0.4972  LPIPS 0.4950  FID 103.18  KID 0.0646+-0.0124
2026-11-19 06:57:00,609 INFO    t2o.engine.detector_stage: detector stage0: P 0.4963  R 0.3828  mAP50 0.4297  mAP50-95 0.2209
2026-11-19 06:57:00,623 INFO    t2o.engine.loop: stage 0 done: task_weight=0.0 epochs=100
2026-11-19 06:59:25,682 INFO    t2o.engine.trainer: epoch 0 took 143.9 s
2026-11-19 10:58:14,228 INFO    t2o.engine.trainer: epoch 99 took 146.5 s
2026-11-19 11:02:07,319 INFO    t2o.metrics.task: eval best.pt on data.yaml: P 0.3482  R 0.1858  mAP50 0.1839  mAP50-95 0.0826
2026-11-19 11:02:48,173 INFO    t2o.metrics.fidelity: fidelity val vs visible (1013 images): PSNR 12.12  SSIM 0.4977  LPIPS 0.4821  FID 83.88  KID 0.0398+-0.0102
2026-11-19 11:16:11,177 INFO    t2o.engine.detector_stage: detector stage1: P 0.5135  R 0.3829  mAP50 0.4335  mAP50-95 0.2191
2026-11-19 11:16:11,181 INFO    t2o.engine.loop: stage 1 done: task_weight=0.0 epochs=100
2026-11-19 11:16:11,423 INFO    t2o.cli: stage 0 (task_weight=0.0): 100 epochs | zero-shot mAP50 0.1830 | LPIPS 0.4950 | fine-tuned mAP50 0.4297
2026-11-19 11:16:11,423 INFO    t2o.cli: stage 1 (task_weight=0.0): 100 epochs | zero-shot mAP50 0.1839 | LPIPS 0.4821 | fine-tuned mAP50 0.4335
2026-11-19 11:17:20,829 INFO    t2o.metrics.faithfulness: faithfulness val on 1013 pairs: false-object 0.1870  missed-object 0.7852  consistency 0.1846
2026-11-19 11:17:20,842 INFO    t2o.cli:   false-object rate       0.1870  (LOWER better)
2026-11-19 11:17:20,842 INFO    t2o.cli:   missed-object rate      0.7852  (LOWER better)
2026-11-19 11:17:20,842 INFO    t2o.cli:   detection-consistency   0.1846  (higher better)
2026-11-19 11:17:20,842 INFO    t2o.cli:     bicycle        false 0.7284  missed 0.8778
2026-11-19 11:17:20,842 INFO    t2o.cli:     car            false 0.0894  missed 0.7013
2026-11-19 11:17:20,842 INFO    t2o.cli:     dog            false 0.0000  missed 1.0000
2026-11-19 11:17:20,842 INFO    t2o.cli:     person         false 0.2454  missed 0.8607
2026-11-19 11:17:20,894 INFO    t2o.engine.loop: recorded faithfulness into D:\Atick\GitHub\Thermal-To-Optical-Translation\runs\e3f-cyclegan-control-s2\metrics.json stage 0
2026-11-19 11:18:32,031 INFO    t2o.metrics.faithfulness: faithfulness val on 1013 pairs: false-object 0.2984  missed-object 0.7538  consistency 0.2180
2026-11-19 11:18:32,043 INFO    t2o.cli:   false-object rate       0.2984  (LOWER better)
2026-11-19 11:18:32,043 INFO    t2o.cli:   missed-object rate      0.7538  (LOWER better)
2026-11-19 11:18:32,043 INFO    t2o.cli:   detection-consistency   0.2180  (higher better)
2026-11-19 11:18:32,043 INFO    t2o.cli:     bicycle        false 0.8000  missed 0.8194
2026-11-19 11:18:32,043 INFO    t2o.cli:     car            false 0.1769  missed 0.6266
2026-11-19 11:18:32,043 INFO    t2o.cli:     dog            false 1.0000  missed 1.0000
2026-11-19 11:18:32,043 INFO    t2o.cli:     person         false 0.3744  missed 0.8751
2026-11-19 11:18:32,084 INFO    t2o.engine.loop: recorded faithfulness into D:\Atick\GitHub\Thermal-To-Optical-Translation\runs\e3f-cyclegan-control-s2\metrics.json stage 1
=== FINISHED 2026-11-19 11:18:33 +03:00 ===
```

loop-s0:

```
2026-11-18 09:21:31,769 INFO    t2o.engine.trainer: epoch 0 took 143.9 s
2026-11-18 13:20:55,325 INFO    t2o.engine.trainer: epoch 99 took 143.8 s
2026-11-18 13:24:40,698 INFO    t2o.metrics.task: eval best.pt on data.yaml: P 0.2567  R 0.1183  mAP50 0.1059  mAP50-95 0.0422
2026-11-18 13:25:29,036 INFO    t2o.metrics.fidelity: fidelity val vs visible (1013 images): PSNR 12.86  SSIM 0.5246  LPIPS 0.4677  FID 91.33  KID 0.0451+-0.0086
2026-11-18 13:39:45,629 INFO    t2o.engine.detector_stage: detector stage0: P 0.5442  R 0.3814  mAP50 0.4217  mAP50-95 0.2148
2026-11-18 13:39:45,644 INFO    t2o.engine.loop: stage 0 done: task_weight=0.0 epochs=100
2026-11-18 13:43:04,086 INFO    t2o.engine.trainer: epoch 0 took 197.2 s
2026-11-18 19:04:16,555 INFO    t2o.engine.trainer: epoch 99 took 186.8 s
2026-11-18 19:08:08,366 INFO    t2o.metrics.task: eval best.pt on data.yaml: P 0.4639  R 0.2661  mAP50 0.2992  mAP50-95 0.1356
2026-11-18 19:08:52,472 INFO    t2o.metrics.fidelity: fidelity val vs visible (1013 images): PSNR 12.99  SSIM 0.5166  LPIPS 0.4570  FID 78.54  KID 0.0331+-0.0078
2026-11-18 19:21:33,588 INFO    t2o.engine.detector_stage: detector stage1: P 0.7821  R 0.3844  mAP50 0.4407  mAP50-95 0.2193
2026-11-18 19:21:33,610 INFO    t2o.engine.loop: stage 1 done: task_weight=1.0 epochs=100
2026-11-18 19:21:33,870 INFO    t2o.cli: stage 0 (task_weight=0.0): 100 epochs | zero-shot mAP50 0.1059 | LPIPS 0.4677 | fine-tuned mAP50 0.4217
2026-11-18 19:21:33,870 INFO    t2o.cli: stage 1 (task_weight=1.0): 100 epochs | zero-shot mAP50 0.2992 | LPIPS 0.4570 | fine-tuned mAP50 0.4407
2026-11-18 19:23:52,399 INFO    t2o.metrics.faithfulness: faithfulness val on 1013 pairs: false-object 0.3654  missed-object 0.9033  consistency 0.0922
2026-11-18 19:23:52,408 INFO    t2o.cli:   false-object rate       0.3654  (LOWER better)
2026-11-18 19:23:52,409 INFO    t2o.cli:   missed-object rate      0.9033  (LOWER better)
2026-11-18 19:23:52,409 INFO    t2o.cli:   detection-consistency   0.0922  (higher better)
2026-11-18 19:23:52,409 INFO    t2o.cli:     bicycle        false 0.6715  missed 0.8750
2026-11-18 19:23:52,409 INFO    t2o.cli:     car            false 0.2891  missed 0.8598
2026-11-18 19:23:52,409 INFO    t2o.cli:     dog            false 1.0000  missed 1.0000
2026-11-18 19:23:52,410 INFO    t2o.cli:     person         false 0.4146  missed 0.9491
2026-11-18 19:23:52,440 INFO    t2o.engine.loop: recorded faithfulness into D:\Atick\GitHub\Thermal-To-Optical-Translation\runs\e3f-cyclegan-loop-s0\metrics.json stage 0
2026-11-18 19:25:01,312 INFO    t2o.metrics.faithfulness: faithfulness val on 1013 pairs: false-object 0.2433  missed-object 0.6209  consistency 0.3317
2026-11-18 19:25:01,320 INFO    t2o.cli:   false-object rate       0.2433  (LOWER better)
2026-11-18 19:25:01,320 INFO    t2o.cli:   missed-object rate      0.6209  (LOWER better)
2026-11-18 19:25:01,320 INFO    t2o.cli:   detection-consistency   0.3317  (higher better)
2026-11-18 19:25:01,320 INFO    t2o.cli:     bicycle        false 0.6917  missed 0.6806
2026-11-18 19:25:01,320 INFO    t2o.cli:     car            false 0.1943  missed 0.4782
2026-11-18 19:25:01,320 INFO    t2o.cli:     dog            false 1.0000  missed 1.0000
2026-11-18 19:25:01,320 INFO    t2o.cli:     person         false 0.2128  missed 0.7577
2026-11-18 19:25:01,403 INFO    t2o.engine.loop: recorded faithfulness into D:\Atick\GitHub\Thermal-To-Optical-Translation\runs\e3f-cyclegan-loop-s0\metrics.json stage 1
=== FINISHED 2026-11-18 19:25:03 +03:00 ===
```

loop-s1:

```
2026-11-18 19:28:22,851 INFO    t2o.engine.trainer: epoch 0 took 144.0 s
2026-11-18 23:26:18,902 INFO    t2o.engine.trainer: epoch 99 took 144.2 s
2026-11-18 23:29:50,984 INFO    t2o.metrics.task: eval best.pt on data.yaml: P 0.3392  R 0.0915  mAP50 0.0921  mAP50-95 0.0387
2026-11-18 23:30:35,976 INFO    t2o.metrics.fidelity: fidelity val vs visible (1013 images): PSNR 12.82  SSIM 0.5153  LPIPS 0.4841  FID 107.84  KID 0.0625+-0.0099
2026-11-18 23:44:05,952 INFO    t2o.engine.detector_stage: detector stage0: P 0.7665  R 0.3757  mAP50 0.4339  mAP50-95 0.2202
2026-11-18 23:44:05,974 INFO    t2o.engine.loop: stage 0 done: task_weight=0.0 epochs=100
2026-11-18 23:47:18,768 INFO    t2o.engine.trainer: epoch 0 took 191.4 s
2026-11-19 05:08:56,739 INFO    t2o.engine.trainer: epoch 99 took 191.6 s
2026-11-19 05:12:33,092 INFO    t2o.metrics.task: eval best.pt on data.yaml: P 0.4771  R 0.2828  mAP50 0.3190  mAP50-95 0.1390
2026-11-19 05:13:17,638 INFO    t2o.metrics.fidelity: fidelity val vs visible (1013 images): PSNR 13.18  SSIM 0.5202  LPIPS 0.4585  FID 88.72  KID 0.0436+-0.0086
2026-11-19 05:26:07,257 INFO    t2o.engine.detector_stage: detector stage1: P 0.5981  R 0.4356  mAP50 0.4744  mAP50-95 0.2419
2026-11-19 05:26:07,269 INFO    t2o.engine.loop: stage 1 done: task_weight=1.0 epochs=100
2026-11-19 05:26:07,437 INFO    t2o.cli: stage 0 (task_weight=0.0): 100 epochs | zero-shot mAP50 0.0921 | LPIPS 0.4841 | fine-tuned mAP50 0.4339
2026-11-19 05:26:07,437 INFO    t2o.cli: stage 1 (task_weight=1.0): 100 epochs | zero-shot mAP50 0.3190 | LPIPS 0.4585 | fine-tuned mAP50 0.4744
2026-11-19 05:27:19,805 INFO    t2o.metrics.faithfulness: faithfulness val on 1013 pairs: false-object 0.2840  missed-object 0.9358  consistency 0.0595
2026-11-19 05:27:19,811 INFO    t2o.cli:   false-object rate       0.2840  (LOWER better)
2026-11-19 05:27:19,811 INFO    t2o.cli:   missed-object rate      0.9358  (LOWER better)
2026-11-19 05:27:19,811 INFO    t2o.cli:   detection-consistency   0.0595  (higher better)
2026-11-19 05:27:19,811 INFO    t2o.cli:     bicycle        false 0.5975  missed 0.8222
2026-11-19 05:27:19,811 INFO    t2o.cli:     car            false 0.1813  missed 0.8982
2026-11-19 05:27:19,811 INFO    t2o.cli:     dog            false 1.0000  missed 1.0000
2026-11-19 05:27:19,811 INFO    t2o.cli:     person         false 0.3061  missed 0.9834
2026-11-19 05:27:19,843 INFO    t2o.engine.loop: recorded faithfulness into D:\Atick\GitHub\Thermal-To-Optical-Translation\runs\e3f-cyclegan-loop-s1\metrics.json stage 0
2026-11-19 05:28:27,509 INFO    t2o.metrics.faithfulness: faithfulness val on 1013 pairs: false-object 0.2313  missed-object 0.6029  consistency 0.3440
2026-11-19 05:28:27,519 INFO    t2o.cli:   false-object rate       0.2313  (LOWER better)
2026-11-19 05:28:27,519 INFO    t2o.cli:   missed-object rate      0.6029  (LOWER better)
2026-11-19 05:28:27,519 INFO    t2o.cli:   detection-consistency   0.3440  (higher better)
2026-11-19 05:28:27,519 INFO    t2o.cli:     bicycle        false 0.6321  missed 0.6750
2026-11-19 05:28:27,519 INFO    t2o.cli:     car            false 0.1991  missed 0.4811
2026-11-19 05:28:27,519 INFO    t2o.cli:     dog            false 1.0000  missed 1.0000
2026-11-19 05:28:27,519 INFO    t2o.cli:     person         false 0.2022  missed 0.7176
2026-11-19 05:28:27,551 INFO    t2o.engine.loop: recorded faithfulness into D:\Atick\GitHub\Thermal-To-Optical-Translation\runs\e3f-cyclegan-loop-s1\metrics.json stage 1
=== FINISHED 2026-11-19 05:28:29 +03:00 ===
```

loop-s2:

```
2026-11-19 05:31:36,406 INFO    t2o.engine.trainer: epoch 0 took 144.6 s
2026-11-19 09:31:45,193 INFO    t2o.engine.trainer: epoch 99 took 144.0 s
2026-11-19 09:35:15,342 INFO    t2o.metrics.task: eval best.pt on data.yaml: P 0.3252  R 0.1213  mAP50 0.1304  mAP50-95 0.0574
2026-11-19 09:35:59,872 INFO    t2o.metrics.fidelity: fidelity val vs visible (1013 images): PSNR 12.73  SSIM 0.4822  LPIPS 0.4853  FID 96.52  KID 0.0540+-0.0091
2026-11-19 09:49:30,330 INFO    t2o.engine.detector_stage: detector stage0: P 0.4917  R 0.3733  mAP50 0.4173  mAP50-95 0.2191
2026-11-19 09:49:30,335 INFO    t2o.engine.loop: stage 0 done: task_weight=0.0 epochs=100
2026-11-19 09:52:44,451 INFO    t2o.engine.trainer: epoch 0 took 193.0 s
2026-11-19 15:03:23,949 INFO    t2o.engine.trainer: epoch 99 took 182.5 s
2026-11-19 15:06:54,635 INFO    t2o.metrics.task: eval best.pt on data.yaml: P 0.4738  R 0.2890  mAP50 0.3205  mAP50-95 0.1420
2026-11-19 15:07:34,072 INFO    t2o.metrics.fidelity: fidelity val vs visible (1013 images): PSNR 12.93  SSIM 0.5203  LPIPS 0.4589  FID 85.58  KID 0.0418+-0.0093
2026-11-19 15:19:20,074 INFO    t2o.engine.detector_stage: detector stage1: P 0.6161  R 0.4396  mAP50 0.4742  mAP50-95 0.2344
2026-11-19 15:19:20,090 INFO    t2o.engine.loop: stage 1 done: task_weight=1.0 epochs=100
2026-11-19 15:19:20,284 INFO    t2o.cli: stage 0 (task_weight=0.0): 100 epochs | zero-shot mAP50 0.1304 | LPIPS 0.4853 | fine-tuned mAP50 0.4173
2026-11-19 15:19:20,285 INFO    t2o.cli: stage 1 (task_weight=1.0): 100 epochs | zero-shot mAP50 0.3205 | LPIPS 0.4589 | fine-tuned mAP50 0.4742
2026-11-19 15:20:23,946 INFO    t2o.metrics.faithfulness: faithfulness val on 1013 pairs: false-object 0.2344  missed-object 0.8633  consistency 0.1273
2026-11-19 15:20:23,962 INFO    t2o.cli:   false-object rate       0.2344  (LOWER better)
2026-11-19 15:20:23,962 INFO    t2o.cli:   missed-object rate      0.8633  (LOWER better)
2026-11-19 15:20:23,962 INFO    t2o.cli:   detection-consistency   0.1273  (higher better)
2026-11-19 15:20:23,962 INFO    t2o.cli:     bicycle        false 0.5484  missed 0.8833
2026-11-19 15:20:23,962 INFO    t2o.cli:     car            false 0.1465  missed 0.7810
2026-11-19 15:20:23,962 INFO    t2o.cli:     dog            false 1.0000  missed 1.0000
2026-11-19 15:20:23,962 INFO    t2o.cli:     person         false 0.3889  missed 0.9438
2026-11-19 15:20:24,009 INFO    t2o.engine.loop: recorded faithfulness into D:\Atick\GitHub\Thermal-To-Optical-Translation\runs\e3f-cyclegan-loop-s2\metrics.json stage 0
2026-11-19 15:21:26,525 INFO    t2o.metrics.faithfulness: faithfulness val on 1013 pairs: false-object 0.2008  missed-object 0.6118  consistency 0.3394
2026-11-19 15:21:26,530 INFO    t2o.cli:   false-object rate       0.2008  (LOWER better)
2026-11-19 15:21:26,530 INFO    t2o.cli:   missed-object rate      0.6118  (LOWER better)
2026-11-19 15:21:26,530 INFO    t2o.cli:   detection-consistency   0.3394  (higher better)
2026-11-19 15:21:26,530 INFO    t2o.cli:     bicycle        false 0.5589  missed 0.6778
2026-11-19 15:21:26,530 INFO    t2o.cli:     car            false 0.1695  missed 0.4867
2026-11-19 15:21:26,530 INFO    t2o.cli:     dog            false 1.0000  missed 1.0000
2026-11-19 15:21:26,530 INFO    t2o.cli:     person         false 0.1878  missed 0.7305
2026-11-19 15:21:26,567 INFO    t2o.engine.loop: recorded faithfulness into D:\Atick\GitHub\Thermal-To-Optical-Translation\runs\e3f-cyclegan-loop-s2\metrics.json stage 1
=== FINISHED 2026-11-19 15:21:28 +03:00 ===
```

### Step 5 — the share the loop runs reached

Verbatim. The first table is over all 100 epochs per stage, the second over the first 25:

```
2026-11-22 08:51:46,174 INFO    __main__: stage runs  epochs     w lambda_eff     loss_l2  loss_lpips    loss_gan  loss_cycle    loss_idt    loss_det  loss_total     w*det   share
2026-11-22 08:51:46,174 INFO    __main__:     0    3     100   0.0     0.0000          --          --      0.8915      1.5962          --          --      2.4877    0.0000    0.0%
2026-11-22 08:51:46,174 INFO    __main__:     1    3     100   1.0     0.2500          --          --      1.0634      0.9923          --      0.7447      2.8005    0.7447   26.6%
2026-11-22 08:52:11,908 INFO    __main__: stage runs  epochs     w lambda_eff     loss_l2  loss_lpips    loss_gan  loss_cycle    loss_idt    loss_det  loss_total     w*det   share
2026-11-22 08:52:11,908 INFO    __main__:     0    3      25   0.0     0.0000          --          --      0.9522      2.3228          --          --      3.2750    0.0000    0.0%
2026-11-22 08:52:11,908 INFO    __main__:     1    3      25   1.0     0.2500          --          --      0.9539      1.1325          --      0.9502      3.0366    0.9502   31.3%
=== FINISHED 2026-11-22 08:52:13 +03:00 ===
```

### Against e3f pix2pix, seeds 0–2

Computed here, not by a report script: the CycleGAN side from the `t2o.cli`, `t2o.metrics` and
`detector_stage` lines above, the pix2pix side from `docs/results/e3f-tidy.csv`, paired by seed.
4-class `zero_shot.map50` throughout, because the logs carry only ultralytics' `all` row; FLIR's
3-class primary waits for CYCLEGAN-DIRECT-FLIR-03. Mean ± sd over seeds 0, 1, 2; the per-seed
column is CycleGAN − pix2pix.

| arm, stage | metric | CycleGAN | pix2pix | per seed (s0, s1, s2) |
| --- | --- | --- | --- | --- |
| control, 0 | zero-shot mAP50 | 0.1703 ± .0548 | 0.0773 ± .0200 | +0.0161, +0.1624, +0.1004 |
| control, 1 | zero-shot mAP50 | 0.1669 ± .0462 | 0.0642 ± .0507 | +0.0047, +0.1926, +0.1108 |
| loop, 0 | zero-shot mAP50 | 0.1095 ± .0194 | 0.0803 ± .0082 | +0.0236, +0.0048, +0.0591 |
| **loop, 1** | **zero-shot mAP50** | **0.3129 ± .0119** | **0.2981 ± .0295** | **−0.0283, +0.0505, +0.0221** |
| control, 0 | LPIPS | 0.5025 ± .0080 | 0.4443 ± .0393 | +0.0804, +0.0889, +0.0053 |
| control, 1 | LPIPS | 0.4792 ± .0095 | 0.5242 ± .1352 | +0.0253, −0.1933, +0.0330 |
| loop, 0 | LPIPS | 0.4790 ± .0098 | 0.4254 ± .0264 | +0.0477, +0.0819, +0.0311 |
| loop, 1 | LPIPS | 0.4581 ± .0010 | 0.4690 ± .0677 | +0.0208, +0.0345, −0.0880 |
| control, 0 | FID | 108.60 ± 5.55 | 148.69 ± 45.30 | −24.47, +0.81, −96.60 |
| control, 1 | FID | 87.37 ± 3.19 | 187.46 ± 113.06 | −24.03, −227.32, −48.91 |
| loop, 0 | FID | 98.56 ± 8.44 | 112.41 ± 11.95 | −16.70, +4.56, −29.41 |
| loop, 1 | FID | 84.28 ± 5.21 | 124.40 ± 18.28 | −28.64, −33.72, −58.00 |
| control, 0 | fine-tuned mAP50 | 0.4383 ± .0075 | 0.3654 ± .0067 | +0.0702, +0.0808, +0.0678 |
| control, 1 | fine-tuned mAP50 | 0.4428 ± .0093 | 0.3331 ± .0649 | +0.0797, +0.1935, +0.0558 |
| loop, 0 | fine-tuned mAP50 | 0.4243 ± .0086 | 0.3586 ± .0023 | +0.0606, +0.0775, +0.0590 |
| loop, 1 | fine-tuned mAP50 | 0.4631 ± .0194 | 0.4417 ± .0069 | −0.0020, +0.0400, +0.0262 |

Loop − control within each backbone, same seeds:

| | stage 0 (λ-inert in both arms) | stage 1 | stage 1 − stage 0, loop / control |
| --- | --- | --- | --- |
| CycleGAN | −0.0608 (−0.0043, −0.1255, −0.0526) | +0.1460 (+0.1846, +0.1167, +0.1366) | +0.2034 / −0.0033 |
| pix2pix, seeds 0–2 | +0.0030 (−0.0118, +0.0321, −0.0113) | +0.2339 (+0.2176, +0.2589, +0.2253) | +0.2178 / −0.0131 |
| pix2pix, six seeds (record 016) | +0.0199, p = .281 | +0.2342, p = .031 | — |

CycleGAN faithfulness, pooled rates from the faithfulness lines above (mean over seeds 0–2):

| rate | control, 0 | loop, 0 | control, 1 | loop, 1 | loop − control, 0 | loop − control, 1 |
| --- | --- | --- | --- | --- | --- | --- |
| false-object | 0.2466 | 0.2946 | 0.3221 | 0.2251 | +0.0480 | −0.0969 (−0.1496, −0.0436, −0.0976) |
| missed-object | 0.8008 | 0.9008 | 0.7971 | 0.6119 | +0.1000 | −0.1852 (−0.2685, −0.1451, −0.1420) |
| consistency | 0.1712 | 0.0930 | 0.1773 | 0.3384 | −0.0782 | +0.1611 (+0.2334, +0.1285, +0.1214) |

e3f measured faithfulness at stage 3 only (record 016: loop 0.1874 / 0.5671 / 0.3792), so there is
no pix2pix stage-1 rate to set beside these.

## Findings

### F251 — On the loop arm at stage 1, CycleGAN matches pix2pix: 4-class zero-shot mAP50 0.3129 ± .0119 against e3f's 0.2981 ± .0295 on the same seeds, paired +0.0148 (−0.0283, +0.0505, +0.0221)

Two of three seed pairs favour CycleGAN, and the mean difference is smaller than either arm's own
seed spread at this stage (pix2pix's six-seed loop sd at stage 1 is 0.0403). This is the plan's
endpoint shape (CycleGAN vs pix2pix, never vs T), read on the 4-class mean because the logs carry
no per-class AP. It is not a pre-registered test, and at n = 3 the sign-flip floor is p = .25. On
this evidence, unpaired learning neither helps nor hurts the detector-coupled arm. CycleGAN's seeds
are tighter, 0.2992–0.3205 against 0.2685–0.3275.

### F252 — Without the detector term, CycleGAN beats pix2pix and never collapses: control zero-shot 0.1703 / 0.1669 at stages 0 / 1 against 0.0773 / 0.0642, all six seed pairs positive, and none of CycleGAN's 12 stage rows collapsed

Paired differences +0.0930 (stage 0) and +0.1027 (stage 1), from +0.0047 to +0.1926. Part of the
stage-1 gap is a pix2pix collapse: `e3f-control-s1` stage 1 is one of F139's collapsed rows (0.0097,
FID 317.46, LPIPS 0.6803). Without seed 1 the pairs are +0.0161 / +0.1004 and +0.0047 / +0.1108.
Across all 12 CycleGAN stage rows, zero-shot stays at 0.0921–0.3205, FID 78.54–114.27 and LPIPS
0.4570–0.5110. Record 016 found 4 of e3f's 24 stage-0/1 rows collapsed over six seeds (F139, F140);
CycleGAN has three seeds, so this is 0 of 12 against 1 of 12 on the matched seeds, not a rate.

### F253 — The detector term lifts both backbones by about the same from stage 0: CycleGAN loop +0.2034 against control −0.0033, pix2pix +0.2178 against −0.0131 on the same seeds; CycleGAN's smaller stage-1 loop − control (+0.1460 vs +0.2339) comes from its higher control and a negative stage-0 draw

At stage 0 both CycleGAN arms run the same computation at weight 0, yet loop − control is −0.0608,
all three seeds negative (−0.0043, −0.1255, −0.0526); seed 0's arms agree to 0.004 and seeds 1
and 2 do not. That is F140's lesson on a second backbone: same seed, same config, a different
draw by arm. Read from its own stage 0, CycleGAN's loop gains +0.2034 (+0.1933, +0.2269, +0.1901),
pix2pix's +0.2178 (+0.2452, +0.1812, +0.2271). The stage-1 loop − control gap of +0.1460 is 3 of 3
positive, p = .25 at the n = 3 floor.

### F254 — CycleGAN lands farther from visible per pixel but closer in distribution: higher LPIPS on all six stage-0 pairs (+0.0053 to +0.0889), lower FID on 10 of 12 pairs (stage-1 loop 84.28 ± 5.21 vs 124.40 ± 18.28)

This is what dropping the paired target predicts. With no L2 or LPIPS term, CycleGAN does not
reproduce the registered visible frame (stage-0 LPIPS 0.5025 control / 0.4790 loop against
pix2pix's 0.4443 / 0.4254). It does produce frames whose statistics sit closer to visible. At
stage 1, LPIPS is higher on 4 of 6 pairs. The 2 lower are pix2pix rows that degraded:
`control-s1` (the collapse) and `loop-s2` (LPIPS 0.5469). CycleGAN's seed sd is smaller on all eight
arm-stage cells of both metrics, by 1.4× to 68×.

### F255 — The adapted arm favours CycleGAN on 11 of 12 seed pairs: fine-tuned `yolo11n` mAP50 +0.0558 to +0.1935 on every control and stage-0 pair, and +0.0214 on average on the loop at stage 1 (0.4631 vs 0.4417, −0.0020 / +0.0400 / +0.0262)

The recipe is the same on both sides: 50 epochs from `runs/inloop-flir-yolo11n` on 600 train
translations, scored on translated val. At stage 0, where neither arm has seen the detector, the
six pairs sit in a narrow band, +0.0590 to +0.0808. Whether this is the unpaired train
translations being better fine-tuning data, or only scored on easier val translations, is not
separable here: the adapted arm trains and scores on each translator's own output. It is the one
CycleGAN advantage that survives on the loop arm. The gap is already there at stage 0, so it
belongs to the backbone, not to λ.

### F256 — Faithfulness favours CycleGAN's loop over its control at stage 1 on all three rates and all three seeds (false-object −0.0969, missed −0.1852, consistency +0.1611), against a stage-0 null that leans the other way on all three (+0.0480, +0.1000, −0.0782)

The setting most likely to hallucinate (unpaired, no paired term, a detector gradient) does not
add false objects relative to its own control; it removes them. Loop stage-1 false-object
0.2008–0.2433. There is no pix2pix stage-1 rate to compare against: e3f's C2 was stage 3 only (loop
0.1874 / 0.5671 / 0.3792), two stages and 200 epochs further on. Plan Out of Scope fixes the rule:
this is reported as measured, with no retune. Dog's per-class false rate is 1.0000 on 10 of 12
rows and 0.0000 on the other two (13 val instances, F94).

### F257 — The dose landed in band over stage 1 (26.6%) but 1.3 points over it in stage 1's first 25 epochs (31.3%), against the probe's projected 25%; stage 1 inherits a cycle term under half the probe's

Probe at `grad_scale` 0.6, first 25 epochs: `loss_cycle` 2.5266, `loss_gan` 1.1487, `loss_det`
2.8949 (raw 4.82), share 44.1%. Stage 1 at 0.25, first 25 epochs: `loss_cycle` 1.1325, `loss_gan`
0.9539, `loss_det` 0.9502 (raw 3.80), share 31.3%; over all 100: cycle 0.9923, `loss_det` 0.7447
(raw 2.98), 26.6%. The straight-line projection assumed the probe's denominator. The probe trained
from epoch 0 with the detector on, while stage 1 here starts after 100 epochs at weight 0. The
config comment at `8086363` anticipated exactly that and had the runbook re-read the share. Raw
`loss_det` falls over the stage here (3.80 over the first 25 epochs, 2.98 over all 100), where the
cascade's rose (F238).

### F258 — The campaign cost 56.1 GPU-h in 30 h 03 min on two cards, about half the ~18 h per run the config projected: control runs 8.65–8.69 h, loop 9.88–10.11 h; two-up slowed batch-1 CycleGAN ×1.06, not e3f's ×1.6

The projection at `8086363` took the probe's 189 s epoch (detector on, solo) × 1.6 for two-up, plus
~0.7 h of evaluation per stage. Measured: a control epoch is 143.5 s in both stages (no detector
forward), a loop epoch 144 s in stage 0 and 185–195 s in stage 1. loop-s2's stage 1 ran 195.9 s
two-up and 184.5 s solo (×1.06). A stage boundary is 16–19 min, not 0.7 h. Peak 10.07–10.18 GiB
reserved of 39.70, about a quarter of a card, against 8.2–8.4 GiB during translator training.
Against record 039's batch-1 CycleGAN on the custom set (185.1 s control, 240.2 s loop, F239), a
FLIR epoch here is ×0.78 control and ×0.77–0.81 loop (stage 1).

## Provenance caveats

- **Paper-2 exploration at n = 3, no pre-registered test** (plan, Standing; Q4). Every comparison
  above is computed here by hand from the logs and `docs/results/e3f-tidy.csv`, not by a report
  script; CYCLEGAN-DIRECT-FLIR-03 is the report of record and may supersede these numbers.
- **4-class only.** The logs print ultralytics' `all` row and no per-class AP, so FLIR's 3-class
  primary (bicycle, car, person) is not in this record. Dog is 13 val instances and 25% of a 4-class
  mean (F94); a 3-class read could move F251–F253.
- **Seeds 0–2 against e3f's six.** The pix2pix side is cut to e3f's first three seeds to pair by
  seed. e3f's stage 1 sat inside a 4-stage run whose schedule is matched only up to stage 1 (plan
  Q1), and its seed 1 control collapsed at stage 1 (F252).
- **Each seed's pair is split across the two cards** (control on `cuda:0`, loop on `cuda:1`), against
  record 016's rule that a pair shares one card. Any GPU difference lands in every loop − control
  number here, including the stage-0 null of F253.
- **The logs are named `-filtered`**, and the guideline mandates unfiltered logs. The filter
  dropped progress-bar redraws only (the human's statement, 2026-11-22; the runbook that defined it
  was deleted). Every epoch line, every `t2o` line and ultralytics' final validation rows are
  present. Each campaign log is exactly 1,358 lines.
- **The FLIR tree is assumed unchanged since e3f.** Same `data.yaml` path and the same de-rolled
  labels are taken on trust; no label checksum is in any log.
- **The faithfulness flags are not logged.** The campaign blocks' `command` lines abbreviate the call;
  the judge and thresholds come from the configs, not the run.
- **Filenames drift from the run dates.** `…-loss-share.txt` is named 2026-11-17 but captured
  2026-11-18, and a byte-identical copy named 2026-11-18 already sat in `logs/`. control-s2, loop-s1
  and loop-s2 ran on 2026-11-19 but are named 2026-11-18. The achieved-share log is named 2026-11-18
  but ran on 2026-11-22. Contents are unaffected.
- **No config hash appears in any log**, so the arms' hashes are not recorded here.
- The train and val exports log `1 duplicate labels removed` on three FLIR val frames (09042, 09055,
  09653), in every run and both arms equally.

## Next

CYCLEGAN-DIRECT-FLIR-03, the comparison report, reads these runs' `metrics.json` and gives the
3-class primary. Prediction: on 3 classes the loop arm's CycleGAN − pix2pix difference stays inside
±0.05 at stage 1 (F251), and the control arm's stays positive on all three pairs (F252). If the
3-class loop difference comes out beyond +0.05 on all three seeds, unpaired learning helps the
coupled arm after all, and dog was masking it.
