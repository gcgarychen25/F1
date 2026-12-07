# F1 Run Log

## 2026-12-07 — Stage 0 (`W1-T1`) Baseline Bringup & 4-Stage Profiling Complete (`Job 62821294`)

- **Origin:** Executed during initial Stage 0 bring-up on NERSC Perlmutter (`Job 62821294`).
- **Provenance:**
  - Upstream repo: `SandAI-org/MAGI-2-preview` @ `f68a0f9bbccbea56e0177a9bd912abc3b18ffe61` (clean, `0` upstream edits)
  - Checkpoints: `sand-ai/MAGI-2-preview` (`89/89` files exact byte match, `306,721,986,476` bytes = `285.66 GiB / 306.72 GB`, Lustre 4-way striped `-c 4 -S 4M`) at `$PSCRATCH/f1/ckpt`
  - Container: `docker.io/sandai/magi-2-preview:latest` (`28.4 GB` SquashFS; Python `3.12.3`, PyTorch `2.9.0a0+145a3a7bda.nv25.10`, CUDA `13.0`, NCCL `2.27.7`, Transformers `5.5.0`, Triton `3.5.0`, FlashAttention `2.7.4.post1`, MagiCompiler `1.0.0`)
  - Hardware: NERSC Perlmutter `2 nodes × 4× NVIDIA A100-SXM4-80GB = 8 GPUs` (`nid008245`, `nid008572`, `qos=interactive` on `urgent_gpu_ss11`)
  - Prompt: `prompts/forbidden_city_snow_t2v.json` (`19,266` chars structured T2V JSON, `seed=42`, `10.0s`, `1920×1088 @ 25fps` + 44.1 kHz stereo AAC)
- **Engineering Fixes Verified Live:**
  1. `scripts/nersc/sm80_patch.py`: Replaced Hopper-only FA3 Preview calls with `fa2_varlen_func_with_sink` and replaced Refiner's $O(N \cdot B)$ Python fallback with compiled PyTorch `flex_attention` + O($M^2$) `BlockMask.from_kv_blocks` (**`0 / 2,528,100` mask mismatches**).
  2. `scripts/nersc/profile_wrapper.py`: Staggered checkpoint loading + deferred lazy Refiner load + `untyped_storage().resize_(0)` release (`MAGI2_LOW_HOST_RAM=1`) kept Node 0 host RAM HWM at **`88.01 GB`** (`>133 GB` free on `251 GiB` node vs ~376 GB stock OOM).
  3. `scripts/nersc/launch_magi2_node.sh`: Resolved cross-node Slingshot NCCL hang by locking `NCCL_SOCKET_IFNAME=hsn0`, `NCCL_NET_GDR_LEVEL=0`, `--nccl-cu13`, `/dev/cxi*`, and restoring container `LD_LIBRARY_PATH` (verified `0.348 s` 2-node `broadcast`+`all_reduce` in Job `62820216`).
- **Measured Results (`Job 62821294`, exit code `0`):**
  - `T_model_load`: `132.21 s` (Preview `94.52 s`, Evaluator `18.58 s`, Lazy Refiner `19.11 s`)
  - **Stage 1 (`Qwen3.5-27B` TextEnc):** `198.70 s` (`prompt = 102.15 s`, `null = 96.55 s`; GPU peak `52.50 GB`)
  - **Stage 2 (`114B/6B MoE` Base DiT, `100` steps × 2 CFG):** `742.67 s` cold (`step 1` JIT = `165.44 s`), **`582.9 s`** warm (`5.829 s/step`, median `5.824 s`; GPU peak `52.52 GB`)
  - **Stage 3 (`1080p Refiner`, `5` steps × 2 CFG, `514K` tok):** `223.42 s` cold (`step 1` Triton compile = `136.35 s`), **`105.3 s`** warm (`21.05 s/step` = `cond 10.7 s + uncond 10.3 s`; GPU peak `45.94 GB`)
  - **Stage 4 (`turbo_vae` + Audio VAE + ffmpeg):** `591.96 s` cold (`video_vae = 583.97 s`, `audio_vae = 0.11 s`, `resize = 1.92 s`, `save = 5.06 s`, `mux = 0.88 s`; GPU peak `35.10 GB`).
  - **1 Hz GPU Telemetry Forensic Finding (`gpu_telemetry_job62821294_node0.csv`):** Stage 4 `video_vae` spent **`~440 s` at `0.0%` GPU util** (`6695 MiB` flat VRAM, `115 W` — cold `@magi_compile` JIT on `TurboVAED._sliding_window_decode`) followed by **`~144 s` at `96–99%` GPU util** decoding all 9 independent temporal windows serially on GPU 0 while GPUs 1–7 idled → true warm steady-state Stage 4 is **`~152 s`**, and true warm E2E baseline is **`~1,039 s` (~17.3 min)** (vs `1,814.03 s` cold).
  - **Receipts:** `output/stage0-baseline/job-62821294/{profile_rank0.json, gpu_telemetry_job62821294_node0.csv, gpu_telemetry_job62821294_node1.csv, forbidden_city_snow_1080p.mp4}` (`30.7 MB`, verified via `ffprobe`: `1920×1088`, `25 fps`, H.264 `24.6 Mbps`, `10.000 s`, 44.1 kHz stereo AAC).

## 2026-12-07 — Project Migration to F1 & Stage 0.5 Kickoff

- Atomically moved Perlmutter workspace `$PSCRATCH/f1` → `$PSCRATCH/f1` with compatibility symlink `f1 -> f1`; updated all Slurm job names (`f1-*`) and paths (`0` stale references, Python 3.12 container compile & `bash -n` verified).
- Initialized local Git repository `F1` with `README.md`, `docs/F1_MASTER_PLAN.md`, `docs/F1_RUN_LOG.md`, `.gitignore`, `pyproject.toml`, synced Perlmutter scripts/prompts, and Stage 0 receipts.
- **Next (Stage 0.5):** Eliminate Stage 1 (`fla` Triton GatedDeltaNet + static `null_emb` cache) and Stage 4 (eager cuDNN `TurboVAED` + bit-exact multi-GPU chunk-parallel decode) Amdahl walls and verify exact numerical parity + speedup on Perlmutter.

## 2026-12-07 — Stage 0.5 Amdahl Bottleneck Fixes Verified Live (`Job 62823790`, `8× A100-80GB`)

- **Job:** `62823790` (`nid200364`, `nid200428`, `2 nodes × 4× A100-80GB`, `qos=interactive`, runtime `4m35s`, `~0.61` A100-hrs, exit code `0`, cleanly relinquished).
- **Overlay & Patch:** Installed `fla-core 0.6.1` + `flash-linear-attention 0.6.1` into `$PSCRATCH/f1/py_overlay_venv`; implemented [f1/patches/stage14_fast_patch.py](../f1/patches/stage14_fast_patch.py) (explicit `fla` binding into `transformers.models.qwen3_5.modeling_qwen3_5`, SHA-256 disk/RAM `null_emb` cache, eager cuDNN `TurboVAED`, and bit-exact 4/8-GPU chunk-parallel `TurboVAED` decode) and wired into [profile_wrapper.py](../scripts/nersc/profile_wrapper.py) and [launch_magi2_node.sh](../scripts/nersc/launch_magi2_node.sh).
- **Verified Stage 1 (`Qwen3.5-27B`) Results:**
  - Active kernel confirmed: `fla.ops.gated_delta_rule.chunk.chunk_gated_delta_rule`
  - Forbidden City First Snow (`1,349` tok): `53.86 s` cold Triton JIT → **`0.382 s` warm** (vs `102.15 s` in `Job 62821294`)
  - Static `NEGATIVE_PROMPT` (`429` tok): `0.154 s` compute → `0.0056 s` disk cache load (bit-exact `torch.equal`, eliminates `96.55 s` redundant null encode & `roundtrip` PCIe transfer). *(Post-bench audit caught `initialize_text_encoder` default `skip_layer=2` vs benchmark `skip_layer=0`; updated `_null_cache_path` to hash `skip_layer` into filename and purged the `skip_layer=0` test cache file so full pipeline runs populate `null_text_emb_skip2_*.pt` cleanly. Also confirmed that pre-encoding prompts in a single GPU-resident batch eliminates repeated 52 GB `roundtrip` transfers — `3,500` prompts take `~22 min` total on 1 GPU!)*
  - Direct A/B parity (`285` tok, same GPU weights): `torch_chunk_gated_delta_rule = 0.477 s` vs `fla = 0.118 s` (`4.05×`), **`cos_mean = 0.999252`**, `mean_abs_diff = 0.0233` (standard BF16 precision)
  - Warm Stage 1 total: **`0.388 s`** (**`512×`** vs `198.70 s` in `Job 62821294`).
- **Verified Stage 4 (`TurboVAED` 1080p, `[1, 48, 63, 68, 120]` → `(249, 1088, 1920, 3)`) Results:**
  - Baseline `Job 62821294` (`@magi_compile`, 1 GPU): `583.97 s` cold (`~440 s` 0%-util JIT + `~144 s` active)
  - **1-GPU Eager cuDNN:** `25.34 s` cold / **`22.15 s` warm** (`40.55 GB` peak) — proved `@magi_compile` generated **6.5× slower** kernels than eager cuDNN Conv3d on Ampere `sm_80`!
  - **4-GPU Single-Node Chunk-Parallel (Node 0 NVLink):** `7.48 s` cold / **`7.01 s` warm** (`40.70 GB` peak, **`20.5×`** vs baseline active) — **BIT-EXACT `max_uint8_diff = 0`** across all `1,560,622,080` RGB bytes!
  - **8-GPU 2-Node Chunk-Parallel:** `5.58 s` cold / **`4.57 s` warm** (`37.46 GB` peak, **`31.5×`** vs baseline active / **`127.8×`** vs cold) — **BIT-EXACT `max_uint8_diff = 0`**!
- **Receipts:** `output/stage05-amdahl-fixes/job-62823790/{bench_stage05_results.json, f1-bench05-62823790.log}`.
- **Next (Week 1):** Build the locked 100-prompt stratified benchmark suite & eval harness (`W1-T2`) + `TeaCache` baseline (`W1-T3`) + `W1-T4a` 50-vs-100 step `FlowUniPC` Teacher parity probe + latent-only Teacher ODE trajectory generator (`W1-T4`).

## 2026-12-07 — Empirical Recalibration of `F1_MASTER_PLAN.md` & GPU-Hour Ledger

- Audited `configs/magi2_preview.json` & `configs/magi2_refiner.json` alongside measured `Job 62821294` + `Job 62823790` timings and replaced all pre-profiling estimates (`~3 min` / `0.40 A100-hrs/clip` assumption) with measured Perlmutter unit costs:
  - **Fair System Baseline full 10s 1080p clip (`8× A100-80GB`):** **`~701 s` (`11.7 min`, `1.56 A100-hrs/clip`)** — `3.9×` heavier than the pre-profiling guess because `MAGI-2-preview` executes all `100` Base steps with `2×` CFG (`use_dynamic_cfg=false`, `5.829 s/step`).
  - **Refiner VRAM constraint caught:** `Job 62821294` peaked at `45.94 GB` alloc / `57.65 GB` reserved during Refiner inference at `cp=8` (`514K` tokens), invalidating single-GPU `DP=8` training for `W1-T7` (`W1-T7` recalibrated to `cp=8`, `~170–230 A100-hrs`).
  - **Added `W1-T4a` Gate (`~8–10` A100-hrs):** `FlowUniPC` `50`-step vs `100`-step parity probe to legitimately halve `W1-T4` trajectory cost before launching multi-node trace generation, and added 3 explicit compute tiers (`Tier 1 ~7,000`, `Tier 2 Recommended ~3,080–3,560`, `Tier 3 Lean ~1,650–1,950` A100-hrs) with a compute budget check.


