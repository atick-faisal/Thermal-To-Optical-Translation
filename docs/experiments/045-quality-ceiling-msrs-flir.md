# 045 — Quality ceiling on MSRS-day's pix2pix arm and FLIR's ModTr arm, plus the custom photo format: e3md (CLIP-IQA R 0.75) and modtr-flir (R 0.33) both score below their targets, and the custom visible photos are PNG files

**Date:** 2026-12-03 · **Task:** QUALITY-CEILING-05 · **Machine:** VSIBMEOT05, 2× A100 (the three logged invocations; the scoring runs' machine was not recorded, see Provenance caveats) · **Wall clock:** the two scoring runs: not recorded. Logged invocations: custom photo format 7 s (12:40:11 → 12:40:18 +03:00); e3md 29 s (12:41:28 → 12:41:57) and modtr-flir 29 s (12:42:13 → 12:42:42). Both of those were refusals that scored nothing.
**git_sha:** logged invocations `pre-spec-migration-351-g8588b0d`, clean, on all three. The scoring runs: not recorded · **W&B:** none; no W&B group appears in any log (the script does not log to W&B) · **Log:** `logs/2026-12-03-QUALITY-CEILING-05-custom-photo-format.txt`, `logs/2026-12-03-QUALITY-CEILING-05-e3md-ceiling.txt`, `logs/2026-12-03-QUALITY-CEILING-05-modtr-flir-ceiling.txt`, with `logs/2026-12-03-QUALITY-CEILING-05-e3md-ceiling.csv`, `logs/2026-12-03-QUALITY-CEILING-05-modtr-flir-ceiling.csv`

This is record 044's Next, run from the 2026-12-03 remaining-arms runbook. Two of its three
remaining arms are here: MSRS-day's pix2pix loop (e3md) and FLIR's ModTr (modtr-flir). It also
holds the one-line format check on the custom visible photos that record 044 left open. FLIR's
pix2pix arm, e3f, is not in this bundle: there is no log and no CSV for it.

The rule is unchanged from record 044 and quality-ceiling ADR-01. R is the seed-averaged
translation pool mean ÷ the visible pool mean. The CI is a paired percentile bootstrap over
images, with 10,000 resamples, alpha 0.05 and seed 0. Only CLIP-IQA is directional, where R < 1
means below the targets. Sharpness, noise sigma and total variation are descriptive, where R = 1
is a match.

**The two scoring logs hold no scoring.** Both show the script refusing to run because its output
CSV "already holds a result". The runbook's `Copy-Item` then copied that existing server CSV into
`logs/`. So the two CSVs are real outputs of `scripts/quality_ceiling.py`, but from an earlier
invocation of each step whose log was not kept. See Provenance caveats.

## Command

From the provenance blocks, as logged, in start order:

```
# 1. custom-photo-format
list image extensions and magic bytes per folder under D:\Atick\data\dataset\Brazil-Aligned\yolo_rgbt_29_jul

# 2. e3md-ceiling (pix2pix, msrs-day, loop stage 3) — this invocation refused; see the header
uv run python scripts/quality_ceiling.py --cell e3md --seeds 0 1 2 3 4 5 --loop-template runs/e3md-loop-s{seed} --stage 3

# 3. modtr-flir-ceiling (ModTr, FLIR, stage 0) — this invocation refused; see the header
uv run python scripts/quality_ceiling.py --cell modtr-flir --seeds 0 1 3 --loop-template runs/modtr-flir-s{seed} --stage 0
```

The two CSVs carry the same cell, seeds, stage and loop template as these command lines (CSV
`cell`, `seeds`, `stage`, `loop_template`). The command that actually wrote them was not logged.

## Environment

This is the e3md log's block. The other two blocks differ from it only in their `captured` and
`command` lines (checked with `diff`). All three describe the logged invocations, not the runs
that wrote the CSVs.

```
=== PROVENANCE ===
captured: 2026-12-03 12:41:28 +03:00
hostname: VSIBMEOT05
os: Microsoft Windows Server 2022 Standard 10.0.20348 (build 20348)
cpu: AMD EPYC 7763 64-Core Processor
cpu_logical_cores: 64
ram_total: 128.0 GB
gpu: NVIDIA A100-SXM4-40GB, 40960 MiB, 582.16; NVIDIA A100-SXM4-40GB, 40960 MiB, 582.16
cuda_driver: 13.0
git_sha: pre-spec-migration-351-g8588b0d
working_dir: D:\Atick\GitHub\Thermal-To-Optical-Translation
command: uv run python scripts/quality_ceiling.py --cell e3md --seeds 0 1 2 3 4 5 --loop-template runs/e3md-loop-s{seed} --stage 3
python: 3.12.7
torch: 2.12.1+cu130
cuda_torch_build: 13.0
cudnn: 92000
cuda_available: True
gpu0_torch: NVIDIA A100-SXM4-40GB, 39.7 GiB, sm 8.0
=== END PROVENANCE ===
```

## Configuration

What the command lines do not already say, all taken from the CSVs:

- **Pools:** e3md scores 179 msrs-day val images. modtr-flir scores 1,013 FLIR val images (CSV
  `pool`).
- **Visible photos:** e3md uses
  `D:\Atick\GitHub\Thermal-To-Optical-Translation\dataset\processed\msrs-day\val\visible\images`.
  modtr-flir uses `...\dataset\processed\flir\val\visible\images` under the same repo (CSV
  `visible_dir`). Both are server paths, so both CSVs were written on the server.
- **Exports:** e3md at loop stage 3, the same backbone, stage and six seeds (0–5) as custom's e3b
  in record 044. modtr-flir at stage 0, seeds 0, 1 and 3, the same stage and seeds as custom's
  modtr.
- **Bootstrap:** 10,000 resamples, alpha 0.05, bootstrap seed 0 (CSV `resamples`, `alpha`,
  `bootstrap_seed`), the same as record 044.
- **Each dataset has its own denominator.** CLIP-IQA visible means: msrs-day 0.1643, FLIR 0.3007,
  custom 0.3678 (record 044). Under ADR-01 only the ratio within one dataset is read; absolute
  CLIP-IQA values are not compared across datasets.

## Results

The console blocks after each provenance block, verbatim.

**1. custom-photo-format**

```
   600  D:\Atick\data\dataset\Brazil-Aligned\yolo_rgbt_29_jul\train\infrared\images .png  magic 89-50-4E-47  e.g. FLIR0080.png
   600  D:\Atick\data\dataset\Brazil-Aligned\yolo_rgbt_29_jul\train\visible\images .png  magic 89-50-4E-47  e.g. FLIR0080.png
   153  D:\Atick\data\dataset\Brazil-Aligned\yolo_rgbt_29_jul\val\infrared\images .png  magic 89-50-4E-47  e.g. FLIR0246.png
   153  D:\Atick\data\dataset\Brazil-Aligned\yolo_rgbt_29_jul\val\visible\images .png  magic 89-50-4E-47  e.g. FLIR0246.png
=== FINISHED 2026-12-03 12:40:18 +03:00 ===
```

**2. e3md-ceiling**

```
D:\Atick\GitHub\Thermal-To-Optical-Translation\runs\quality-ceiling\e3md-quality-ceiling.csv already holds a result; pass another --out
=== FINISHED 2026-12-03 12:41:57 +03:00 ===
```

**3. modtr-flir-ceiling**

```
D:\Atick\GitHub\Thermal-To-Optical-Translation\runs\quality-ceiling\modtr-flir-quality-ceiling.csv already holds a result; pass another --out
=== FINISHED 2026-12-03 12:42:42 +03:00 ===
```

The two result CSVs, verbatim:

```
cell,metric,reading,ratio,ci_low,ci_high,seed_sd,translation_mean,visible_mean,pool,seeds,stage,resamples,alpha,bootstrap_seed,loop_template,visible_dir
e3md,clip_iqa,directional,0.7473999897170253,0.6992048819086569,0.8001580985709539,0.10499759376297005,0.12276609765029263,0.16425755865580544,179,0 1 2 3 4 5,3,10000,0.05,0,runs/e3md-loop-s{seed},D:\Atick\GitHub\Thermal-To-Optical-Translation\dataset\processed\msrs-day\val\visible\images
e3md,sharpness,descriptive,0.9738988999622428,0.9301917599235442,1.0195705523381087,0.05218411987878981,0.004049008243530382,0.004157524198546028,179,0 1 2 3 4 5,3,10000,0.05,0,runs/e3md-loop-s{seed},D:\Atick\GitHub\Thermal-To-Optical-Translation\dataset\processed\msrs-day\val\visible\images
e3md,noise_sigma,descriptive,2.148603649062065,2.072525955411287,2.2303641391262583,0.1724743800458503,0.005501843363677934,0.0025606599737832835,179,0 1 2 3 4 5,3,10000,0.05,0,runs/e3md-loop-s{seed},D:\Atick\GitHub\Thermal-To-Optical-Translation\dataset\processed\msrs-day\val\visible\images
e3md,total_variation,descriptive,1.0423823989305239,1.0151010871639612,1.0700265056338154,0.04626719493427499,35031.823865950886,33607.459126222064,179,0 1 2 3 4 5,3,10000,0.05,0,runs/e3md-loop-s{seed},D:\Atick\GitHub\Thermal-To-Optical-Translation\dataset\processed\msrs-day\val\visible\images
```

```
cell,metric,reading,ratio,ci_low,ci_high,seed_sd,translation_mean,visible_mean,pool,seeds,stage,resamples,alpha,bootstrap_seed,loop_template,visible_dir
modtr-flir,clip_iqa,directional,0.32789696160808673,0.31803052106435314,0.338186431251683,0.07227169731367603,0.09859182486477927,0.3006792877288673,1013,0 1 3,0,10000,0.05,0,runs/modtr-flir-s{seed},D:\Atick\GitHub\Thermal-To-Optical-Translation\dataset\processed\flir\val\visible\images
modtr-flir,sharpness,descriptive,1.407933555992704,1.3444517029547471,1.4755935829309794,0.4551414158256447,0.0060775889628929955,0.004316673139172265,1013,0 1 3,0,10000,0.05,0,runs/modtr-flir-s{seed},D:\Atick\GitHub\Thermal-To-Optical-Translation\dataset\processed\flir\val\visible\images
modtr-flir,noise_sigma,descriptive,2.1225795795479874,1.99479747176958,2.2582891227957202,0.39433502732753445,0.008659195726830543,0.004079562344924922,1013,0 1 3,0,10000,0.05,0,runs/modtr-flir-s{seed},D:\Atick\GitHub\Thermal-To-Optical-Translation\dataset\processed\flir\val\visible\images
modtr-flir,total_variation,descriptive,1.418923031648577,1.3874579949985546,1.4519404419544673,0.1716667657386106,43339.290269465695,30543.792230302937,1013,0 1 3,0,10000,0.05,0,runs/modtr-flir-s{seed},D:\Atick\GitHub\Thermal-To-Optical-Translation\dataset\processed\flir\val\visible\images
```

Re-render from the results files without re-running: `column -s, -t < logs/2026-12-03-QUALITY-CEILING-05-<cell>-ceiling.csv`

## Findings

### F269 — On MSRS-day, pix2pix's loop arm scores below its visible targets on CLIP-IQA, the opposite of the same arm on custom

The comparisons are R = 1 and custom's e3b from record 044 (F266). Both use the same backbone,
loop stage 3 and seeds 0–5. Only the dataset differs:

| Arm | Dataset | CLIP-IQA R | 95% CI | Seed sd | Pool |
| --- | --- | --- | --- | --- | --- |
| e3md (pix2pix, n = 6) | msrs-day | 0.7474 | [0.6992, 0.8002] | 0.1050 | 179 |
| e3b (pix2pix, n = 6) | custom | 1.2942 | [1.2210, 1.3762] | 0.0842 | 153 |

e3md's interval is wholly below 1. On MSRS-day the translations score at 75% of their own
targets. So F266's "above the targets" result does not carry over from custom to this dataset
for the same arm.

This is the outcome record 044's posted prediction allowed for: "if F266 comes from degraded
custom targets rather than from the translators, then on MSRS-day … e3md's CLIP-IQA R is at or
below 1". The falsifying outcome, R wholly above 1, did not happen, so the prediction survives.
Surviving is not proof. This run does not show which property of the custom targets is
responsible, and F270 rules out the file-format explanation for the files on disk.

### F270 — The custom set's visible photos are PNG files, not JPEG

The comparison is the explorer's reading in quality-ceiling ADR-01 that they are "JPEG-sourced",
and the plan's line "the visible photos come from JPEGs". Every image folder under the custom
root holds only `.png` files, and the first file in each starts with the PNG signature
`89-50-4E-47`, not JPEG's `FF-D8-FF`:

| Folder | Files | Extension | Magic |
| --- | --- | --- | --- |
| train/infrared | 600 | .png | 89-50-4E-47 |
| train/visible | 600 | .png | 89-50-4E-47 |
| val/infrared | 153 | .png | 89-50-4E-47 |
| val/visible | 153 | .png | 89-50-4E-47 |

The counts match the frozen 600/153 split. The PNG files on disk add no JPEG compression of their
own. That closes record 044's open caveat in that narrow sense. It does not show whether the
pixels went through lossy compression before they were saved as PNG: the check reads the
container, not the pixels' history. Also, only one file's magic bytes per folder were read, and
the other files' formats are inferred from their extension.

### F271 — On FLIR, ModTr scores a third of its targets on CLIP-IQA, far below its custom result

The comparisons are R = 1 and custom's ModTr from record 044 (F267). Both use stage 0 and seeds
0, 1 and 3:

| Arm | Dataset | CLIP-IQA R | 95% CI | Seed sd | Pool |
| --- | --- | --- | --- | --- | --- |
| modtr-flir (n = 3) | FLIR | 0.3279 | [0.3180, 0.3382] | 0.0723 | 1,013 |
| modtr (n = 3) | custom | 0.8372 | [0.7856, 0.8946] | 0.0511 | 153 |

Both intervals are wholly below 1. On FLIR the gap is much larger: translation mean 0.0986
against a visible mean of 0.3007.

### F272 — FLIR's ModTr outputs are sharper, noisier and busier than their targets, the reverse of custom's ModTr

Descriptive, against R = 1 and against custom's ModTr (F267):

| Metric | modtr-flir R | 95% CI | Seed sd | custom modtr R | 95% CI |
| --- | --- | --- | --- | --- | --- |
| sharpness | 1.4079 | [1.3445, 1.4756] | 0.4551 | 0.5039 | [0.4123, 0.6148] |
| noise sigma | 2.1226 | [1.9948, 2.2583] | 0.3943 | 1.0282 | [0.9158, 1.1525] |
| total variation | 1.4189 | [1.3875, 1.4519] | 0.1717 | 0.6452 | [0.5724, 0.7291] |

On custom, ModTr's outputs were smoother than their targets, with matching noise. On FLIR, all
three intervals sit wholly above 1. Under ADR-01 both are departures from the targets, not a
ranking. The sharpness seed sd, 0.4551, is about a third of the ratio itself, so the three seeds
disagree widely on how much sharper the outputs are. The image-bootstrap CI does not include that
spread.

### F273 — pix2pix carries excess high-pass noise on MSRS-day too, 2.15× the targets against 4.65× on custom

Descriptive, against R = 1 and against custom's e3b (F268):

| Metric | e3md R | 95% CI | Seed sd | custom e3b R | 95% CI |
| --- | --- | --- | --- | --- | --- |
| noise sigma | 2.1486 | [2.0725, 2.2304] | 0.1725 | 4.6511 | [4.1924, 5.2004] |
| sharpness | 0.9739 | [0.9302, 1.0196] | 0.0522 | 0.8387 | [0.6872, 1.0100] |
| total variation | 1.0424 | [1.0151, 1.0700] | 0.0463 | 1.1443 | [1.0232, 1.2823] |

pix2pix's excess noise appears on both datasets, so it does not come from the custom targets
alone. On MSRS-day it is about half the custom ratio. Sharpness matches on both (each CI spans
1). Total variation is slightly above 1 on both. On MSRS-day, then, an arm with twice its
targets' noise scores below them on CLIP-IQA (F269). On custom, an arm with 4.65× the noise
scored above them (F266).

## Provenance caveats

- **The runs that wrote both CSVs are unlogged.** The e3md and modtr-flir logs record only a
  later invocation that refused to overwrite an existing CSV. For the runs that actually scored
  the images, these were not recorded: start and finish time, wall clock, git SHA, machine
  provenance and console output, including the bootstrap lines that would have echoed the CSV
  values. Each CSV's arguments match the runbook's command, and its paths place it on the server.
  Neither CSV can be tied to a SHA. The script at the logged `8588b0d` is identical to record
  044's `45aeb40` (`git diff --stat` touches only docs), but the scoring runs may have used
  either commit, or a different one.
- **How the logs were lost is inferred, not observed.** A first paste of each step probably
  wrote the CSV, and a second paste's `Tee-Object` overwrote the same dated log with the refusal.
  Nothing in the bundle confirms that.
- **e3f did not reach this record.** The bundle has no e3f log and no e3f CSV, so plan Q3's FLIR
  pix2pix arm still has no ceiling. FLIR is covered by ModTr alone here.
- **F270 reads one file's magic bytes per folder.** The other files' formats are inferred from
  their `.png` extension. Compression before PNG conversion is not ruled out.
- **The MSRS-day targets were called "clean" in record 044's prediction, and that was not
  measured.** F269 tests the prediction's falsifying branch, not its premise.
- **n = 3 for modtr-flir.** The seed-sd column rests on three seeds, and the bootstrap CI covers
  only the image draw. This matters most for F272's sharpness, where seed sd is 0.4551.
- **Different stages across arms**, as in record 044: e3md is at loop stage 3 and modtr-flir at
  stage 0.
- **CLIP-IQA was built on natural photos** (ADR-01). Only ratios within one dataset are read.
  The per-dataset visible means in the Configuration are context, not a comparison.

## Next

Two runs remain, and they can share one window.

1. **e3f**, runbook step 2, which has no ceiling yet. A posted prediction it can falsify: if
   custom is the outlier, as F269 and F270 together suggest, then FLIR's pix2pix arm scores at or
   below 1 on CLIP-IQA, like e3md. An e3f R wholly above 1 would put FLIR with custom and weaken
   the reading that custom's targets are the outlier.
2. **A logged re-score of e3md and modtr-flir**, with `--out` pointed at a new file. The
   bootstrap seed is fixed and nothing is trained, so a faithful re-run should match both CSVs,
   at least to the four decimals reported here. Whether scoring is bit-for-bit deterministic has
   not been checked. A match would give F269, F271, F272 and F273 a SHA, a wall clock and a
   console block. A mismatch beyond rounding would itself be a finding about the unlogged runs.
