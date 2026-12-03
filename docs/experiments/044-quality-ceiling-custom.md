# 044 — Ground-truth quality ceiling on the custom set: on CLIP-IQA, pix2pix and turbo score above their own visible targets (R 1.29 and 1.26, both CIs above 1), only ModTr scores below (R 0.84), and pix2pix carries 4.65× the targets' high-pass noise

**Date:** 2026-12-02 · **Task:** QUALITY-CEILING-05 · **Machine:** VSIBMEOT05, 2× A100 · **Wall clock:** 18 h 13 min 05 s end to end (2026-12-02 15:39:14 → 2026-12-03 09:52:19 +03:00), mostly idle time between steps. Per step: CLIP-IQA setup 27 s (15:39:14 → 15:39:41), e3b 12 min 23 s (15:41:02 → 15:53:25), e3t 7 min 05 s (17:28:28 → 17:35:33), modtr 8 min 10 s (2026-12-03 09:44:09 → 09:52:19)
**git_sha:** `pre-spec-migration-350-g45aeb40` on all four, clean, no `-dirty` suffix. This is the commit that shipped the feature, and HEAD is still at it · **W&B:** none; no W&B group appears in any log (the script does not log to W&B) · **Log:** `logs/2026-12-02-QUALITY-CEILING-05-clip-iqa-setup.txt`, `logs/2026-12-02-QUALITY-CEILING-05-e3b-ceiling.txt`, `logs/2026-12-02-QUALITY-CEILING-05-e3t-ceiling.txt`, `logs/2026-12-02-QUALITY-CEILING-05-modtr-ceiling.txt`, with `logs/2026-12-02-QUALITY-CEILING-05-e3b-ceiling.csv`, `logs/2026-12-02-QUALITY-CEILING-05-e3t-ceiling.csv`, `logs/2026-12-02-QUALITY-CEILING-05-modtr-ceiling.csv`

This is the measured ground-truth quality ceiling that `docs/goal.md` Success Criteria asks for,
run on the custom set's three translator arms. Nothing was trained.
`scripts/quality_ceiling.py` scored every val translation from existing exports, and the visible
photo paired with it, using four no-reference scorers. It then wrote one CSV row per metric,
following the rule quality-ceiling ADR-01 pre-registered on 2026-11-24, before any score existed:

- **R** = mean over images of the seed-averaged translation score ÷ mean over images of the
  visible score. It is a ratio of pool means, not a mean of per-image ratios.
- **CI:** a paired percentile bootstrap over images, with 10,000 resamples, alpha = 0.05 and
  seed 0. It covers the image draw, not the training seed.
- **Seed spread:** the sample sd (ddof = 1) of the per-seed R values, reported in its own column.
- **Reading:** only CLIP-IQA is directional, and R < 1 means the translations score below their
  own visible targets. Sharpness, noise sigma and total variation are descriptive: R = 1 is a
  match, and a departure in either direction is a departure, never better or worse.

## Command

From the provenance blocks, as run, in start order:

```
# 1. clip-iqa-setup
uv sync --extra gpu; fetch https://github.com/photosynthesis-team/piq/releases/download/v0.7.1/RN50.pt to C:\Users\atick\.cache\clip\RN50.pt; cache CLIPProcessor openai/clip-vit-base-patch16

# 2. e3b-ceiling (pix2pix, loop stage 3)
uv run python scripts/quality_ceiling.py --cell e3b --seeds 0 1 2 3 4 5 --loop-template runs/e3b-loop-s{seed} --stage 3

# 3. e3t-ceiling (turbo, loop stage 3)
uv run python scripts/quality_ceiling.py --cell e3t --seeds 0 1 3 --loop-template runs/e3t-loop-s{seed} --stage 3

# 4. modtr-ceiling (ModTr, stage 0)
uv run python scripts/quality_ceiling.py --cell modtr --seeds 0 1 3 --loop-template runs/modtr-s{seed} --stage 0
```

## Environment

This is the e3b log's block. The other three blocks differ from it only in their `captured` and
`command` lines (checked with `diff` on all four).

```
=== PROVENANCE ===
captured: 2026-12-02 15:41:02 +03:00
hostname: VSIBMEOT05
os: Microsoft Windows Server 2022 Standard 10.0.20348 (build 20348)
cpu: AMD EPYC 7763 64-Core Processor
cpu_logical_cores: 64
ram_total: 128.0 GB
gpu: NVIDIA A100-SXM4-40GB, 40960 MiB, 582.16; NVIDIA A100-SXM4-40GB, 40960 MiB, 582.16
cuda_driver: 13.0
git_sha: pre-spec-migration-350-g45aeb40
working_dir: D:\Atick\GitHub\Thermal-To-Optical-Translation
command: uv run python scripts/quality_ceiling.py --cell e3b --seeds 0 1 2 3 4 5 --loop-template runs/e3b-loop-s{seed} --stage 3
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

- **Pool:** the 153 custom val images (CSV `pool`). Val is the reporting split, because the custom
  set has no test split.
- **Visible photos:** `D:\Atick\data\dataset\Brazil-Aligned\yolo_rgbt_29_jul\val\visible\images`
  (CSV `visible_dir`), resolved from each run's config snapshot. No `--visible-dir` override was
  passed.
- **One denominator for all three arms:** each metric's `visible_mean` is byte-identical across
  the three CSVs (CLIP-IQA 0.3678183543428876, sharpness 0.01212260835489039, noise sigma
  0.0022135530774541083, total variation 47198.96287147672). The arms therefore differ only in
  the numerator.
- **Exports:** `<run>/stage3/translated/val/images` for e3b and e3t (loop stage 3).
  `<run>/stage0/translated/val/images` for ModTr, which exports only stage 0 (record 030).
- **Seeds:** e3b 0–5 (n = 6); e3t and ModTr 0, 1 and 3 (n = 3), the seeds that exist for those
  arms (records 043 and 030).
- **Bootstrap:** 10,000 resamples, alpha 0.05, bootstrap seed 0 (CSV `resamples`, `alpha`,
  `bootstrap_seed`). These are constants in the script (`scripts/quality_ceiling.py:62-66`), not
  flags.
- **CLIP-IQA:** torchmetrics' `CLIPImageQualityAssessment` with `model_name_or_path="clip_iqa"`.
  That is piq v0.7.1's `RN50.pt`, 255,827,503 bytes as the setup log lists it. It is scored with
  the default `"quality"` prompt pair only ("Good photo." vs "Bad photo."). The CLIP processor is
  `openai/clip-vit-base-patch16`, which all three scoring logs resolve from the Hugging Face Hub
  at the same commit, `57c216476eefef5ab752ec549e440a49ae4ae5f3`.
- **Resolution:** native, from the files on disk, with nothing resized. A shape mismatch between a
  translation and its photo would have stopped the run, and none did.

## Results

The console blocks after each provenance block, verbatim.

**1. clip-iqa-setup**

```
Resolved 114 packages in 2ms
Audited 85 packages in 0.53ms

FullName                              Length
--------                              ------
C:\Users\atick\.cache\clip\RN50.pt 255827503
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
CLIP processor cached
=== FINISHED 2026-12-02 15:39:41 +03:00 ===
```

**2. e3b-ceiling**

```
2026-12-02 15:41:41,120 INFO    t2o.data.manifest: data.yaml: 5 classes ['Connector', 'Fuse', 'Pole', 'Switch', 'Transformer'], root D:\Atick\data\dataset\Brazil-Aligned\yolo_rgbt_29_jul
2026-12-02 15:41:41,157 INFO    __main__: e3b: scoring 153 val images, the visible photo and 6 seeds each
2026-12-02 15:41:46,795 INFO    httpx: HTTP Request: GET https://huggingface.co/api/models/openai/clip-vit-base-patch16/tree/main/additional_chat_templates?recursive=false&expand=false "HTTP/1.1 404 Not Found"
2026-12-02 15:41:47,031 INFO    httpx: HTTP Request: HEAD https://huggingface.co/openai/clip-vit-base-patch16/resolve/main/processor_config.json "HTTP/1.1 404 Not Found"
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
2026-12-02 15:41:47,031 WARNING huggingface_hub.utils._http: Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
2026-12-02 15:41:47,275 INFO    httpx: HTTP Request: HEAD https://huggingface.co/openai/clip-vit-base-patch16/resolve/main/chat_template.json "HTTP/1.1 404 Not Found"
2026-12-02 15:41:47,514 INFO    httpx: HTTP Request: HEAD https://huggingface.co/openai/clip-vit-base-patch16/resolve/main/chat_template.jinja "HTTP/1.1 404 Not Found"
2026-12-02 15:41:47,750 INFO    httpx: HTTP Request: HEAD https://huggingface.co/openai/clip-vit-base-patch16/resolve/main/audio_tokenizer_config.json "HTTP/1.1 404 Not Found"
2026-12-02 15:41:47,992 INFO    httpx: HTTP Request: HEAD https://huggingface.co/openai/clip-vit-base-patch16/resolve/main/processor_config.json "HTTP/1.1 404 Not Found"
2026-12-02 15:41:48,237 INFO    httpx: HTTP Request: HEAD https://huggingface.co/openai/clip-vit-base-patch16/resolve/main/preprocessor_config.json "HTTP/1.1 307 Temporary Redirect"
2026-12-02 15:41:48,353 INFO    httpx: HTTP Request: HEAD https://huggingface.co/api/resolve-cache/models/openai/clip-vit-base-patch16/57c216476eefef5ab752ec549e440a49ae4ae5f3/preprocessor_config.json "HTTP/1.1 200 OK"
2026-12-02 15:41:48,604 INFO    httpx: HTTP Request: HEAD https://huggingface.co/openai/clip-vit-base-patch16/resolve/main/processor_config.json "HTTP/1.1 404 Not Found"
2026-12-02 15:41:48,842 INFO    httpx: HTTP Request: HEAD https://huggingface.co/openai/clip-vit-base-patch16/resolve/main/preprocessor_config.json "HTTP/1.1 307 Temporary Redirect"
2026-12-02 15:41:48,961 INFO    httpx: HTTP Request: HEAD https://huggingface.co/api/resolve-cache/models/openai/clip-vit-base-patch16/57c216476eefef5ab752ec549e440a49ae4ae5f3/preprocessor_config.json "HTTP/1.1 200 OK"
2026-12-02 15:41:49,198 INFO    httpx: HTTP Request: HEAD https://huggingface.co/openai/clip-vit-base-patch16/resolve/main/config.json "HTTP/1.1 307 Temporary Redirect"
2026-12-02 15:41:49,323 INFO    httpx: HTTP Request: HEAD https://huggingface.co/api/resolve-cache/models/openai/clip-vit-base-patch16/57c216476eefef5ab752ec549e440a49ae4ae5f3/config.json "HTTP/1.1 200 OK"
2026-12-02 15:41:49,581 INFO    httpx: HTTP Request: HEAD https://huggingface.co/openai/clip-vit-base-patch16/resolve/main/tokenizer_config.json "HTTP/1.1 307 Temporary Redirect"
2026-12-02 15:41:49,706 INFO    httpx: HTTP Request: HEAD https://huggingface.co/api/resolve-cache/models/openai/clip-vit-base-patch16/57c216476eefef5ab752ec549e440a49ae4ae5f3/tokenizer_config.json "HTTP/1.1 200 OK"
2026-12-02 15:41:49,967 INFO    httpx: HTTP Request: GET https://huggingface.co/api/models/openai/clip-vit-base-patch16/tree/main/additional_chat_templates?recursive=false&expand=false "HTTP/1.1 404 Not Found"
2026-12-02 15:41:50,203 INFO    httpx: HTTP Request: GET https://huggingface.co/api/models/openai/clip-vit-base-patch16/tree/main?recursive=true&expand=false "HTTP/1.1 200 OK"
2026-12-02 15:53:23,268 INFO    t2o.analysis.resolvability: paired ratio bootstrap: 153 images x 10000 resamples, ratio 1.2942, CI [1.2210, 1.3762]
2026-12-02 15:53:23,291 INFO    t2o.analysis.resolvability: paired ratio bootstrap: 153 images x 10000 resamples, ratio 0.8387, CI [0.6872, 1.0100]
2026-12-02 15:53:23,328 INFO    t2o.analysis.resolvability: paired ratio bootstrap: 153 images x 10000 resamples, ratio 4.6511, CI [4.1924, 5.2004]
2026-12-02 15:53:23,364 INFO    t2o.analysis.resolvability: paired ratio bootstrap: 153 images x 10000 resamples, ratio 1.1443, CI [1.0232, 1.2823]
2026-12-02 15:53:23,368 INFO    __main__: wrote D:\Atick\GitHub\Thermal-To-Optical-Translation\runs\quality-ceiling\e3b-quality-ceiling.csv
2026-12-02 15:53:23,369 INFO    __main__: e3b clip_iqa (directional): R = 1.2942 [1.2210, 1.3762], seed sd 0.0842
2026-12-02 15:53:23,369 INFO    __main__: e3b sharpness (descriptive): R = 0.8387 [0.6872, 1.0100], seed sd 0.0684
2026-12-02 15:53:23,369 INFO    __main__: e3b noise_sigma (descriptive): R = 4.6511 [4.1924, 5.2004], seed sd 0.6483
2026-12-02 15:53:23,369 INFO    __main__: e3b total_variation (descriptive): R = 1.1443 [1.0232, 1.2823], seed sd 0.0553
=== FINISHED 2026-12-02 15:53:25 +03:00 ===
```

**3. e3t-ceiling**

```
2026-12-02 17:28:59,183 INFO    t2o.data.manifest: data.yaml: 5 classes ['Connector', 'Fuse', 'Pole', 'Switch', 'Transformer'], root D:\Atick\data\dataset\Brazil-Aligned\yolo_rgbt_29_jul
2026-12-02 17:28:59,215 INFO    __main__: e3t: scoring 153 val images, the visible photo and 3 seeds each
2026-12-02 17:29:04,616 INFO    httpx: HTTP Request: GET https://huggingface.co/api/models/openai/clip-vit-base-patch16/tree/main/additional_chat_templates?recursive=false&expand=false "HTTP/1.1 404 Not Found"
2026-12-02 17:29:04,874 INFO    httpx: HTTP Request: HEAD https://huggingface.co/openai/clip-vit-base-patch16/resolve/main/processor_config.json "HTTP/1.1 404 Not Found"
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
2026-12-02 17:29:04,874 WARNING huggingface_hub.utils._http: Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
2026-12-02 17:29:05,131 INFO    httpx: HTTP Request: HEAD https://huggingface.co/openai/clip-vit-base-patch16/resolve/main/chat_template.json "HTTP/1.1 404 Not Found"
2026-12-02 17:29:05,371 INFO    httpx: HTTP Request: HEAD https://huggingface.co/openai/clip-vit-base-patch16/resolve/main/chat_template.jinja "HTTP/1.1 404 Not Found"
2026-12-02 17:29:05,627 INFO    httpx: HTTP Request: HEAD https://huggingface.co/openai/clip-vit-base-patch16/resolve/main/audio_tokenizer_config.json "HTTP/1.1 404 Not Found"
2026-12-02 17:29:05,872 INFO    httpx: HTTP Request: HEAD https://huggingface.co/openai/clip-vit-base-patch16/resolve/main/processor_config.json "HTTP/1.1 404 Not Found"
2026-12-02 17:29:06,113 INFO    httpx: HTTP Request: HEAD https://huggingface.co/openai/clip-vit-base-patch16/resolve/main/preprocessor_config.json "HTTP/1.1 307 Temporary Redirect"
2026-12-02 17:29:06,236 INFO    httpx: HTTP Request: HEAD https://huggingface.co/api/resolve-cache/models/openai/clip-vit-base-patch16/57c216476eefef5ab752ec549e440a49ae4ae5f3/preprocessor_config.json "HTTP/1.1 200 OK"
2026-12-02 17:29:06,496 INFO    httpx: HTTP Request: HEAD https://huggingface.co/openai/clip-vit-base-patch16/resolve/main/processor_config.json "HTTP/1.1 404 Not Found"
2026-12-02 17:29:06,733 INFO    httpx: HTTP Request: HEAD https://huggingface.co/openai/clip-vit-base-patch16/resolve/main/preprocessor_config.json "HTTP/1.1 307 Temporary Redirect"
2026-12-02 17:29:06,859 INFO    httpx: HTTP Request: HEAD https://huggingface.co/api/resolve-cache/models/openai/clip-vit-base-patch16/57c216476eefef5ab752ec549e440a49ae4ae5f3/preprocessor_config.json "HTTP/1.1 200 OK"
2026-12-02 17:29:07,101 INFO    httpx: HTTP Request: HEAD https://huggingface.co/openai/clip-vit-base-patch16/resolve/main/config.json "HTTP/1.1 307 Temporary Redirect"
2026-12-02 17:29:07,221 INFO    httpx: HTTP Request: HEAD https://huggingface.co/api/resolve-cache/models/openai/clip-vit-base-patch16/57c216476eefef5ab752ec549e440a49ae4ae5f3/config.json "HTTP/1.1 200 OK"
2026-12-02 17:29:07,499 INFO    httpx: HTTP Request: HEAD https://huggingface.co/openai/clip-vit-base-patch16/resolve/main/tokenizer_config.json "HTTP/1.1 307 Temporary Redirect"
2026-12-02 17:29:07,621 INFO    httpx: HTTP Request: HEAD https://huggingface.co/api/resolve-cache/models/openai/clip-vit-base-patch16/57c216476eefef5ab752ec549e440a49ae4ae5f3/tokenizer_config.json "HTTP/1.1 200 OK"
2026-12-02 17:29:07,868 INFO    httpx: HTTP Request: GET https://huggingface.co/api/models/openai/clip-vit-base-patch16/tree/main/additional_chat_templates?recursive=false&expand=false "HTTP/1.1 404 Not Found"
2026-12-02 17:29:08,110 INFO    httpx: HTTP Request: GET https://huggingface.co/api/models/openai/clip-vit-base-patch16/tree/main?recursive=true&expand=false "HTTP/1.1 200 OK"
2026-12-02 17:35:32,389 INFO    t2o.analysis.resolvability: paired ratio bootstrap: 153 images x 10000 resamples, ratio 1.2598, CI [1.2048, 1.3203]
2026-12-02 17:35:32,411 INFO    t2o.analysis.resolvability: paired ratio bootstrap: 153 images x 10000 resamples, ratio 0.9184, CI [0.7649, 1.0892]
2026-12-02 17:35:32,439 INFO    t2o.analysis.resolvability: paired ratio bootstrap: 153 images x 10000 resamples, ratio 1.1981, CI [1.1055, 1.3041]
2026-12-02 17:35:32,460 INFO    t2o.analysis.resolvability: paired ratio bootstrap: 153 images x 10000 resamples, ratio 0.9664, CI [0.8778, 1.0651]
2026-12-02 17:35:32,471 INFO    __main__: wrote D:\Atick\GitHub\Thermal-To-Optical-Translation\runs\quality-ceiling\e3t-quality-ceiling.csv
2026-12-02 17:35:32,471 INFO    __main__: e3t clip_iqa (directional): R = 1.2598 [1.2048, 1.3203], seed sd 0.1145
2026-12-02 17:35:32,471 INFO    __main__: e3t sharpness (descriptive): R = 0.9184 [0.7649, 1.0892], seed sd 0.0432
2026-12-02 17:35:32,471 INFO    __main__: e3t noise_sigma (descriptive): R = 1.1981 [1.1055, 1.3041], seed sd 0.0581
2026-12-02 17:35:32,471 INFO    __main__: e3t total_variation (descriptive): R = 0.9664 [0.8778, 1.0651], seed sd 0.0428
=== FINISHED 2026-12-02 17:35:33 +03:00 ===
```

**4. modtr-ceiling**

```
2026-12-03 09:45:40,581 INFO    t2o.data.manifest: data.yaml: 5 classes ['Connector', 'Fuse', 'Pole', 'Switch', 'Transformer'], root D:\Atick\data\dataset\Brazil-Aligned\yolo_rgbt_29_jul
2026-12-03 09:45:40,608 INFO    __main__: modtr: scoring 153 val images, the visible photo and 3 seeds each
2026-12-03 09:45:47,094 INFO    httpx: HTTP Request: GET https://huggingface.co/api/models/openai/clip-vit-base-patch16/tree/main/additional_chat_templates?recursive=false&expand=false "HTTP/1.1 404 Not Found"
2026-12-03 09:45:47,356 INFO    httpx: HTTP Request: HEAD https://huggingface.co/openai/clip-vit-base-patch16/resolve/main/processor_config.json "HTTP/1.1 404 Not Found"
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
2026-12-03 09:45:47,356 WARNING huggingface_hub.utils._http: Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
2026-12-03 09:45:47,605 INFO    httpx: HTTP Request: HEAD https://huggingface.co/openai/clip-vit-base-patch16/resolve/main/chat_template.json "HTTP/1.1 404 Not Found"
2026-12-03 09:45:47,852 INFO    httpx: HTTP Request: HEAD https://huggingface.co/openai/clip-vit-base-patch16/resolve/main/chat_template.jinja "HTTP/1.1 404 Not Found"
2026-12-03 09:45:48,106 INFO    httpx: HTTP Request: HEAD https://huggingface.co/openai/clip-vit-base-patch16/resolve/main/audio_tokenizer_config.json "HTTP/1.1 404 Not Found"
2026-12-03 09:45:48,347 INFO    httpx: HTTP Request: HEAD https://huggingface.co/openai/clip-vit-base-patch16/resolve/main/processor_config.json "HTTP/1.1 404 Not Found"
2026-12-03 09:45:48,600 INFO    httpx: HTTP Request: HEAD https://huggingface.co/openai/clip-vit-base-patch16/resolve/main/preprocessor_config.json "HTTP/1.1 307 Temporary Redirect"
2026-12-03 09:45:48,727 INFO    httpx: HTTP Request: HEAD https://huggingface.co/api/resolve-cache/models/openai/clip-vit-base-patch16/57c216476eefef5ab752ec549e440a49ae4ae5f3/preprocessor_config.json "HTTP/1.1 200 OK"
2026-12-03 09:45:48,996 INFO    httpx: HTTP Request: HEAD https://huggingface.co/openai/clip-vit-base-patch16/resolve/main/processor_config.json "HTTP/1.1 404 Not Found"
2026-12-03 09:45:49,250 INFO    httpx: HTTP Request: HEAD https://huggingface.co/openai/clip-vit-base-patch16/resolve/main/preprocessor_config.json "HTTP/1.1 307 Temporary Redirect"
2026-12-03 09:45:49,370 INFO    httpx: HTTP Request: HEAD https://huggingface.co/api/resolve-cache/models/openai/clip-vit-base-patch16/57c216476eefef5ab752ec549e440a49ae4ae5f3/preprocessor_config.json "HTTP/1.1 200 OK"
2026-12-03 09:45:49,619 INFO    httpx: HTTP Request: HEAD https://huggingface.co/openai/clip-vit-base-patch16/resolve/main/config.json "HTTP/1.1 307 Temporary Redirect"
2026-12-03 09:45:49,750 INFO    httpx: HTTP Request: HEAD https://huggingface.co/api/resolve-cache/models/openai/clip-vit-base-patch16/57c216476eefef5ab752ec549e440a49ae4ae5f3/config.json "HTTP/1.1 200 OK"
2026-12-03 09:45:50,050 INFO    httpx: HTTP Request: HEAD https://huggingface.co/openai/clip-vit-base-patch16/resolve/main/tokenizer_config.json "HTTP/1.1 307 Temporary Redirect"
2026-12-03 09:45:50,182 INFO    httpx: HTTP Request: HEAD https://huggingface.co/api/resolve-cache/models/openai/clip-vit-base-patch16/57c216476eefef5ab752ec549e440a49ae4ae5f3/tokenizer_config.json "HTTP/1.1 200 OK"
2026-12-03 09:45:50,461 INFO    httpx: HTTP Request: GET https://huggingface.co/api/models/openai/clip-vit-base-patch16/tree/main/additional_chat_templates?recursive=false&expand=false "HTTP/1.1 404 Not Found"
2026-12-03 09:45:50,712 INFO    httpx: HTTP Request: GET https://huggingface.co/api/models/openai/clip-vit-base-patch16/tree/main?recursive=true&expand=false "HTTP/1.1 200 OK"
2026-12-03 09:52:16,895 INFO    t2o.analysis.resolvability: paired ratio bootstrap: 153 images x 10000 resamples, ratio 0.8372, CI [0.7856, 0.8946]
2026-12-03 09:52:16,916 INFO    t2o.analysis.resolvability: paired ratio bootstrap: 153 images x 10000 resamples, ratio 0.5039, CI [0.4123, 0.6148]
2026-12-03 09:52:16,942 INFO    t2o.analysis.resolvability: paired ratio bootstrap: 153 images x 10000 resamples, ratio 1.0282, CI [0.9158, 1.1525]
2026-12-03 09:52:16,965 INFO    t2o.analysis.resolvability: paired ratio bootstrap: 153 images x 10000 resamples, ratio 0.6452, CI [0.5724, 0.7291]
2026-12-03 09:52:16,968 INFO    __main__: wrote D:\Atick\GitHub\Thermal-To-Optical-Translation\runs\quality-ceiling\modtr-quality-ceiling.csv
2026-12-03 09:52:16,968 INFO    __main__: modtr clip_iqa (directional): R = 0.8372 [0.7856, 0.8946], seed sd 0.0511
2026-12-03 09:52:16,968 INFO    __main__: modtr sharpness (descriptive): R = 0.5039 [0.4123, 0.6148], seed sd 0.1373
2026-12-03 09:52:16,968 INFO    __main__: modtr noise_sigma (descriptive): R = 1.0282 [0.9158, 1.1525], seed sd 0.1632
2026-12-03 09:52:16,968 INFO    __main__: modtr total_variation (descriptive): R = 0.6452 [0.5724, 0.7291], seed sd 0.0765
=== FINISHED 2026-12-03 09:52:19 +03:00 ===
```

The three result CSVs, verbatim:

```
cell,metric,reading,ratio,ci_low,ci_high,seed_sd,translation_mean,visible_mean,pool,seeds,stage,resamples,alpha,bootstrap_seed,loop_template,visible_dir
e3b,clip_iqa,directional,1.294211932073909,1.2210444673703573,1.3762296897777253,0.08415999934037155,0.4760349030263544,0.3678183543428876,153,0 1 2 3 4 5,3,10000,0.05,0,runs/e3b-loop-s{seed},D:\Atick\data\dataset\Brazil-Aligned\yolo_rgbt_29_jul\val\visible\images
e3b,sharpness,descriptive,0.83868953950754,0.6871725609478858,1.0099598138806871,0.06842437647378782,0.010167104818793278,0.01212260835489039,153,0 1 2 3 4 5,3,10000,0.05,0,runs/e3b-loop-s{seed},D:\Atick\data\dataset\Brazil-Aligned\yolo_rgbt_29_jul\val\visible\images
e3b,noise_sigma,descriptive,4.651089412902544,4.192422487258936,5.20042220372286,0.6483402688996468,0.010295433283444648,0.0022135530774541083,153,0 1 2 3 4 5,3,10000,0.05,0,runs/e3b-loop-s{seed},D:\Atick\data\dataset\Brazil-Aligned\yolo_rgbt_29_jul\val\visible\images
e3b,total_variation,descriptive,1.14430110398632,1.0232350327327064,1.2823392393053215,0.05534000982284126,54009.825320840144,47198.96287147672,153,0 1 2 3 4 5,3,10000,0.05,0,runs/e3b-loop-s{seed},D:\Atick\data\dataset\Brazil-Aligned\yolo_rgbt_29_jul\val\visible\images
```

```
cell,metric,reading,ratio,ci_low,ci_high,seed_sd,translation_mean,visible_mean,pool,seeds,stage,resamples,alpha,bootstrap_seed,loop_template,visible_dir
e3t,clip_iqa,directional,1.2598351344063148,1.2048450282349656,1.3203336391141247,0.11451194570265032,0.4633904858806814,0.3678183543428876,153,0 1 3,3,10000,0.05,0,runs/e3t-loop-s{seed},D:\Atick\data\dataset\Brazil-Aligned\yolo_rgbt_29_jul\val\visible\images
e3t,sharpness,descriptive,0.9183559137111111,0.7648848301498733,1.0891636059975778,0.043189194480360474,0.011132869072317315,0.01212260835489039,153,0 1 3,3,10000,0.05,0,runs/e3t-loop-s{seed},D:\Atick\data\dataset\Brazil-Aligned\yolo_rgbt_29_jul\val\visible\images
e3t,noise_sigma,descriptive,1.1981453154662682,1.1055288680112794,1.3041172247146833,0.05811593197968049,0.002652158250287581,0.0022135530774541083,153,0 1 3,3,10000,0.05,0,runs/e3t-loop-s{seed},D:\Atick\data\dataset\Brazil-Aligned\yolo_rgbt_29_jul\val\visible\images
e3t,total_variation,descriptive,0.9664384710840614,0.8778425131689225,1.0651258523082399,0.042843443428509084,45614.89351426335,47198.96287147672,153,0 1 3,3,10000,0.05,0,runs/e3t-loop-s{seed},D:\Atick\data\dataset\Brazil-Aligned\yolo_rgbt_29_jul\val\visible\images
```

```
cell,metric,reading,ratio,ci_low,ci_high,seed_sd,translation_mean,visible_mean,pool,seeds,stage,resamples,alpha,bootstrap_seed,loop_template,visible_dir
modtr,clip_iqa,directional,0.837243044311024,0.7856244370570263,0.8946299327874201,0.051076681601311305,0.3079533587435102,0.3678183543428876,153,0 1 3,0,10000,0.05,0,runs/modtr-s{seed},D:\Atick\data\dataset\Brazil-Aligned\yolo_rgbt_29_jul\val\visible\images
modtr,sharpness,descriptive,0.5039408959579329,0.4123202689519861,0.6147796196925063,0.1372896912340488,0.0061090781157105865,0.01212260835489039,153,0 1 3,0,10000,0.05,0,runs/modtr-s{seed},D:\Atick\data\dataset\Brazil-Aligned\yolo_rgbt_29_jul\val\visible\images
modtr,noise_sigma,descriptive,1.028216625948174,0.9158036274131415,1.1524565731469611,0.16318643426087606,0.00227601207665706,0.0022135530774541083,153,0 1 3,0,10000,0.05,0,runs/modtr-s{seed},D:\Atick\data\dataset\Brazil-Aligned\yolo_rgbt_29_jul\val\visible\images
modtr,total_variation,descriptive,0.6452072581015671,0.5723703557523843,0.7290881394559381,0.07647008286687587,30453.113419543166,47198.96287147672,153,0 1 3,0,10000,0.05,0,runs/modtr-s{seed},D:\Atick\data\dataset\Brazil-Aligned\yolo_rgbt_29_jul\val\visible\images
```

Re-render from the results files without re-running: `column -s, -t < logs/2026-12-02-QUALITY-CEILING-05-<cell>-ceiling.csv`

## Findings

### F266 — On CLIP-IQA, the pix2pix and turbo loop arms score above their own visible targets, so ADR-01's directional ceiling does not hold for them

The pre-registered comparison is R = 1, where the translations score the same as the visible
photo they were trained to reproduce:

| Arm | CLIP-IQA R | 95% CI | Seed sd | Translation mean | Visible mean |
| --- | --- | --- | --- | --- | --- |
| e3b (pix2pix, n = 6) | 1.2942 | [1.2210, 1.3762] | 0.0842 | 0.4760 | 0.3678 |
| e3t (turbo, n = 3) | 1.2598 | [1.2048, 1.3203] | 0.1145 | 0.4634 | 0.3678 |

Both intervals sit wholly above 1, so on this scorer the loop translations rate as better photos
than their targets, by 26–29%. ADR-01's Consequences spelled out what that means before any score
existed: "If CLIP-IQA's R crosses 1, the paper has no directional ceiling result to fall back
on." For these two arms, the sentence "the outputs are only as good as the visible targets" is not
supported by a measured no-reference score.

The two arms' intervals overlap, so this record does not rank e3b against e3t.

### F267 — ModTr is the only custom arm below its targets on CLIP-IQA, and its outputs are smoother than the targets with matching noise

Against the same R = 1, and against the two loop arms of F266:

| Metric | Reading | ModTr R | 95% CI | Seed sd |
| --- | --- | --- | --- | --- |
| CLIP-IQA | directional | 0.8372 | [0.7856, 0.8946] | 0.0511 |
| sharpness | descriptive | 0.5039 | [0.4123, 0.6148] | 0.1373 |
| noise sigma | descriptive | 1.0282 | [0.9158, 1.1525] | 0.1632 |
| total variation | descriptive | 0.6452 | [0.5724, 0.7291] | 0.0765 |

ModTr's CLIP-IQA interval sits wholly below 1. That is the one directional "below the ceiling"
result on the custom set, at 84% of the target's score. Read descriptively, its outputs carry half
the targets' Laplacian variance and two-thirds of their total variation, while their high-pass
noise sigma matches (the CI spans 1). Neither loop arm departs from 1 on sharpness (e3b
[0.6872, 1.0100], e3t [0.7649, 1.0892]).

ModTr is scored at stage 0 and the loop arms at stage 3 (see Provenance caveats), so this is a
comparison of the exports each arm reports, not of matched training stages.

### F268 — pix2pix's outputs carry 4.65× the visible targets' high-pass noise; turbo's carry 1.20×, and ModTr's match

Descriptive, against R = 1 and across the three arms:

| Arm | Noise sigma R | 95% CI | Seed sd | Total variation R | 95% CI |
| --- | --- | --- | --- | --- | --- |
| e3b (pix2pix) | 4.6511 | [4.1924, 5.2004] | 0.6483 | 1.1443 | [1.0232, 1.2823] |
| e3t (turbo) | 1.1981 | [1.1055, 1.3041] | 0.0581 | 0.9664 | [0.8778, 1.0651] |
| modtr | 1.0282 | [0.9158, 1.1525] | 0.1632 | 0.6452 | [0.5724, 0.7291] |

pix2pix's median-absolute-deviation sigma of the high-pass residual is 0.01030 against the
targets' 0.00221. Its total variation is also above the targets', while its Laplacian-variance
sharpness does not depart from 1 (F267). Turbo departs on noise by a fifth and matches on total
variation. Under ADR-01 these are mismatches, not a ranking. The e3b excess sits beside the
CLIP-IQA ratio of 1.29 in F266: on this pool, an arm with 4.65× the targets' high-pass noise
still scores above its targets on the "quality" prompt pair.

## Provenance caveats

- **Three of plan Q3's six arms.** Only the custom arms ran: e3b, e3t and modtr. FLIR's e3f and
  modtr-flir, and MSRS-day's e3md, have no ceiling yet. That leaves C4's per-dataset bracket
  without a ceiling outside the custom set, and the roadmap row is not fully covered by this
  record.
- **Different stages across arms.** ModTr is scored at stage 0, its only export (record 030). The
  loop arms are scored at stage 3. F267's contrast with the loop arms carries that difference.
- **n = 3 for e3t and ModTr.** Their seed-sd column rests on three seeds (ADR-01 Consequences).
  The bootstrap CI covers the image draw only and does not include the seed term.
- **The visible photos' file format was not checked.** ADR-01 notes the explorer read them as
  JPEG-sourced, and nobody has confirmed that. Whatever compression or sensor noise they hold is
  part of the denominator: it enters both the visible noise-sigma estimate and the visible
  CLIP-IQA score. Until the format is known, F266 and F268 describe the translations against
  these particular files, not against an ideal target.
- **CLIP-IQA was built on natural photos**, not aerial power-line imagery (ADR-01). Only the ratio
  between two pools from the same domain is interpreted, never the absolute 0.37 or 0.48.
- **The CLIP processor was resolved live from the Hugging Face Hub** during each scoring run,
  through unauthenticated requests. The commit it resolved to is in the Configuration. The RN50 weights
  were fetched by URL with no checksum recorded, only their byte length.
- **`tasks.md` describes a different rule.** The QUALITY-CEILING-01 row gives sharpness a "higher
  is better" direction and says the visible photos are resized. ADR-01, which the script
  implements, superseded both before the run: only CLIP-IQA is directional, and nothing is
  resized. These numbers follow ADR-01.

## Next

Run the three remaining arms of plan Q3 (`--cell e3f`, `modtr-flir`, `e3md`) with the same script
at the same SHA. On the 153-image custom pool each arm took 7–12 min; FLIR's val pool is 1,013
images, so its two arms will take longer.

Posted prediction, falsifiable by that run: if F266 comes from degraded custom targets rather
than from the translators, then on MSRS-day, whose visible photos are clean, e3md's CLIP-IQA R
is at or below 1. An e3md R wholly above 1 would instead point to the translators (or to
CLIP-IQA's bias toward their output), not to the custom photos.

Before either run, checking the custom visible photos' file format closes the open JPEG caveat.
That is a one-line listing on the server, and it decides how F268's noise ratio should be
worded in the paper.
