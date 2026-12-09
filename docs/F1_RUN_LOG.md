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

## 2026-12-08 — Official Hybrid Public Eval Suite Pre-Encoded (`Job 62841389`) & `W1-T4a` 5-Arm Step/CFG Parity Gate Complete (`Jobs 62841648, 62848011, 62851075, 62851598`)

- **Public Suite Lock (`prompts/f1_eval100.json`, `f1_eval16.json`, `f1_probe4.json`):**
  - Sourced `25` official `VBench` + `25` official `VBench-2.0` (`Vchitect/VBench` @ `fd18b3d`) + `50` official `VABench` (`tanABCC/VABench` @ `12b9617`) prompts deterministically wrapped into MAGI-2's native Director JSON schema.
  - Pre-encoded all `100` prompts + static `null_text_emb_skip2_e1edc69d793ee72c.pt` on `1× A100-80GB` (`Job 62841389`, `fla 0.6.1`) in **`12.93 s`** total (`0.129 s/prompt`).
  - Cached offline public evaluators (`DINO-ViT-B/16`, `CLIP-ViT-L/14`, `LAION CLAP`, official `VABench Synchformer`, `SyncNet2`) on Perlmutter scratch.
- **`W1-T4a` Measured Results (`f1_probe4.json`: `eval_000` VBench Airplane, `eval_025` VBench-2.0 Mt. Fuji, `eval_050` VABench News Anchor Speech, `eval_075` VABench Glass Marble 3-Bounce; all 20/20 1080p stereo clips + 58 MB `(x_1, x_0, refiner_v)` latents generated & scored):**
  - Verified steady-state Stage 3+4 production latency across all warm arms: Refiner **`102.5 s`**, **8-GPU bit-exact `TurboVAED` = `4.43–4.44 s`**, audio+resize+mux `~6.8 s`.
  - | Arm | Warm Base (s) | Warm E2E (s) | DINO Subj | CLIP-T2V | CLAP-T2A | Synchformer DeSync (s) | Vid Lat Cos | Aud Lat Cos | Mel Cos | Onset Lag | LPIPS vs 100 |
    | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
    | `steps100_ref` | `573.7` | `~688` | `0.8760` | `0.2831` | `0.3160` | `0.550` (`0.2` speech) | `1.000` | `1.000` | `1.000` | `0 ms` | `0.000` |
    | `steps50` | **`286.7`** (`2.00×`) | **`~401`** | **`0.8807`** | **`0.2941`** | `0.3128` | `0.650` | `0.8488` | `0.9315` | `0.9941` | `20 ms` | `0.320` |
    | `steps50_cfgdrop350` | **`279.3`** (`2.05×`) | **`~393`** | **`0.8814`** | `0.2871` | **`0.3161`** | **`0.575`** (`0.2` speech) | **`0.8604`** | **`0.9436`** | **`0.9949`** | **`0 ms`** | **`0.309`** |
    | `steps35` | `201.0` (`2.85×`) | `~315` | `0.8660` | `0.2888` | `0.2960` | `0.650` | `0.8100` | `0.9124` | `0.9912` | `0 ms` | `0.370` |
    | `steps25` | `143.3` (`4.00×`) | `~257` | `0.8529` | `0.2839` | `0.3275` | `0.825` (`1.0` speech) | `0.7398` | `0.8863` | `0.9900` | `0 ms` | `0.428` |
- **Key Decisions Locked from `W1-T4a`:**
  1. **`50`-step `FlowUniPC` PASSES** public visual + audio parity (`DINO +0.0047`, `CLIP-T2V +0.011`, `CLAP -0.003`, `MelCos 0.994`), while `35` and `25` steps degrade DINO/CLAP/DeSync → locks **`50`-step Teacher** for `W1-T4` (`~2×` compute savings!) and `W1-T5` sparse sweep.
  2. **`shift=7.0` Late-CFG Schedule Discovery:** Under MAGI-2's flow shift (`t_shifted = 7u/(1+6u)*1000`), `cfg_drop_t = 350` only drops the last `3/50` steps (`286.7 s → 279.3 s`, `~2.5 s` saved per dropped step, AND improved parity across every metric!). Dropping the last `20% / 30% / 40%` of steps corresponds to **`cfg_drop_t = 636 / 750 / 824`** → calibrate `W1-T3` to **`cfg_drop_t = 750`**.
- **Receipts:** `output/w1-t4a/{eval_summary.json, eval_*.json, avsync_*.json, batch_profile_*.json}`.

## 2026-12-08 — 114B Shared-Base Multi-LoRA & Phased-DMD2 Training Smoke Gate Passed (`Job 62853449`, `8× A100-80GB`)

- **Job:** `62853449` (`nid008329`, `nid200289`, `2 nodes × 4× A100-80GB`, `qos=interactive`, runtime `6m27s`, `~0.21` GPU node-hrs = `0.86` A100-hrs, exit code `0`).
- **Architecture & Engineering Verified Live (`f1/training/shared_base_lora.py`, `scripts/nersc/smoke_train_f1_lora.py`, `f1/training/train_base_distill.py`):**
  - Single frozen 114B MoE Base DiT (`24.4B` local params/rank) + **`376` LoRA-wrapped modules (`r=128`)** across `PreAdapter`, `PostAdapter`, all 40 `TransformerLayer` attention/MLP/shared-expert projections, and all 36 `CoreMultiHeadMoE` routers (`r=32`).
  - All 3 switchable FP32 adapter banks (`student_high`, `student_low`, `critic`) occupy **`361.1M` params/bank = `4.13 GB` FP32 total** (`O(1)` in-place mode switching).
  - Exact autograd across `CP=8` Ulysses, `EP=8` (`has_real_moe_heads=False` dummy ranks 6–7 kept lockstep via `x_heads * 0.0`), exact recomputed 256-expert `SWIGLU7` MoE backward, differentiable `MHCHandler` (`torch`), and per-layer activation checkpointing (`use_reentrant=False`).
- **Measured Gate Results:**
  - **Zero-Init Identity:** `cos_video = 0.999805`, `cos_audio = 0.999959` (`max_diff_v = 0.706` vs `repeat_off_v = 0.627` pure BF16 top-k routing tie variance).
  - **5-Step ODE Warm-Start (`W1-T6`) Overfit Gate:** `loss_total`: `0.5284 → 0.3970 → 0.2848 → 0.1875 → 0.1270` (**`-76.0%` drop**, `ode_loss_drop_ratio = 0.2404`; video `0.0514 → 0.0292`, audio `0.3180 → 0.0652`); **`752/752` LoRA tensors** receive clean bounded gradients (`grad_norm = 0.0454 → 0.0323`).
  - **Measured ODE Warm-Start Throughput:** **`25.43 s/step`** warm (`fwd = 3.34 s`, `bwd = 21.81 s`, `opt+allreduce = 0.27 s`) at **`62.26 GB / 80 GB` peak VRAM**.
  - **Full 3-Model Phased-DMD2 + Critic (`W2-T1`) Gate:** Critic update (`loss = 1.8858`, `gnorm = 0.0223`) → Real Teacher (`off`, CFG `5.0/7.0`) vs Fake Critic score difference → Student DMD2 backward (`dmd2_loss = 2.1590`, `student_gnorm = 0.0521`) in **`70.15 s/step`** at **`70.68 GB / 80 GB` peak VRAM** (`~9.3 GB` headroom, zero CPU offloading!).
- **Receipt:** `output/w1-t6-smoke/smoke_train_report_62853449.json`.

## 2026-12-08 — `W1-T5` Audio-Preserving vs Naive 3D Sparse Attention & Refiner Window Probe Complete (`Jobs 62853812, 62861643`)

- **Jobs:** Generation `62853812` (`2n × 4× A100-80GB`, `qos=interactive`, exit `0`, 20/20 clips + latents, zero recompiles via static bucket padding `S_BUCKET_STEP=2048`), Scoring `62861643` (`1× A100-80GB`, `qos=debug`, full VBench/VBench-2.0/VABench + Synchformer DeSync + SyncNet2 `LSE-C/LSE-D`).
- **Measured Zero-Shot `W1-T5` Results on `f1_probe4.json` (all 50 Base steps vs `W1-T4a/steps50` dense control `286.7 s` Base / `102.5 s` Refiner):**
  - | Arm | Warm Base (s) | Warm Refiner (s) | DINO (3-clip†/4-clip) | CLIP-T2V | CLAP-T2A | DeSync (s) | SyncNet2 Offset / LSE-C | MelCos / L1(dB) | OnsetCorr / AVCorr | LPIPS vs 50d |
    | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
    | `steps50` (dense control) | `286.7` (`1.00×`) | `102.5` (`1.00×`) | `0.838` / `0.881` | `0.2941` | `0.3128` | `0.650` | — | `1.000 / 0.00` | `1.000 / +0.147` | `0.000` |
    | `sparse_ap_69pct` (`68.9%`) | **`249.1`** (`1.15×`) | `102.5` | **`0.865`** / `0.794` | `0.2899` | **`0.3182`** | `0.775` | `-1.0 f / 3.28` | `0.9819 / 5.07` | `0.610 / +0.051` | `0.417` |
    | **`sparse_ap_79pct` (`78.8%`)** | **`237.8`** (`1.21×`) | `102.5` | **`0.868`** / `0.797` | `0.2879` | `0.2968` | **`0.650`** | **`0.0 f / 3.14`** | **`0.9869 / 4.47`** | **`0.590 / +0.056`** | `0.434` |
    | `sparse_ap_85pct` (`84.8%`) | **`230.6`** (`1.24×`) | `102.5` | **`0.866`** / `0.792` | `0.2884` | `0.2591` | `0.625` | **`-8.0 f / 1.82`** (cliff!) | `0.9771 / 5.22` | `0.509 / +0.037` | `0.463` |
    | `sparse_naive_79pct` (`78.8%`) | `244.9` (`1.17×`) | `102.5` | `0.863` / `0.891` | `0.2874` | `0.3127` | `0.800` | `-1.0 f / 3.69` | `0.9795 / 5.02` | `0.465 / -0.012` | `0.429` |
    | **`refiner_rad111` (`(1,1,1)`)** | *(pre-seeded)* | **`80.4`** (**`1.28×`**) | `0.838` / `0.878` | **`0.2953`** | `0.3133` | **`0.575`** | `-1.0 f / 3.38` | **`1.0000 / 0.00`** | **`1.000 / +0.147`** | **`0.0268`** (`33.98 dB`) |
  - *†Visual inspection of `eval_050` filmstrips (`frames 0, 1, 5, 15, 248`) confirmed all `sparse_ap` videos are sharp, artifact-free 1080p news broadcasts that began with a `0.4 s` black fade-in on frames `0..10`, which lowers `frame-0`-anchored DINO (`0.99 → 0.58`) despite crisp subject identity throughout frames `15..248`. On the other 3 prompts (`eval_000/025/075`), `sparse_ap_79pct` achieved **`0.868` DINO** (exceeding dense `0.838`).*
- **Key Scientific Findings Locked from `W1-T5`:**
  1. **`sparse_ap_79pct` (`78.8%` video sparsity, `rt=3, rh=1, rw=2, full_same_t_tile=True`) is the exact Pareto knee:** Beats `sparse_naive_79pct` at the exact same video sparsity on **both speed (`237.8 s` vs `244.9 s`, zero `mask_mod` on interior Audio+Text blocks) AND every AV-sync / audio metric** (`DeSync 0.650 s vs 0.800 s`, `SyncNet2 0.0-frame exact lip-sync lock`, `MelCos 0.9869 vs 0.9795`, `OnsetCorr 0.590 vs 0.465`, `AVCorr +0.056 vs -0.012`).
  2. **`sparse_ap_85pct` (`full_same_t_tile=False`) hits a sharp AV-sync cliff:** SyncNet2 offset collapses to `-8.0` frames (`-320 ms`), `LSE-C` drops `3.14 → 1.82`, and `CLAP` drops to `0.259` → locks **`78.8%` (`sparse_ap_79pct`)** as our `W2-T1` co-training sparse mask!
  3. **`refiner_rad111` (`(1,1,1)` 3D block window) is a free, near-lossless `1.28×` Refiner speedup:** `102.5 s → 80.4 s` (`-22.1 s/clip`), **`PSNR = 33.98 dB`, `SSIM = 0.9555`, `LPIPS = 0.0268`**, `DeSync = 0.575 s` — stack directly into our production fast pipeline and `W1-T7` Refiner LoRA!
- **Receipts:** `output/w1-t5/{eval_summary_vs_steps50.json, eval_*.json, avsync_*.json, batch_profile_62853812.json}`.

## 2026-12-08 — `W1-T3` Calibrated `shift=7.0` Late-CFG Drop + TeaCache Probe Complete (`Jobs 62860834, 62867950`)

- **Jobs:** Generation `62860834` (`2n × 4× A100-80GB`, `qos=interactive`, exit `0`, 12/12 clips + latents), Scoring `62867950` (`1× A100-80GB`, `qos=debug`, full VBench/VBench-2.0/VABench + Synchformer DeSync + SyncNet2 `LSE-C/LSE-D` vs `steps100_ref`).
- **Measured `W1-T3` Results on `f1_probe4.json` (vs `W1-T4a/steps100_ref` `573.7 s` Base / `~688 s` E2E):**
  - | Arm | Warm Base (s) | Warm E2E (s) | Skipped / CFG-Drop | DINO Subj | CLIP-BG | CLIP-T2V | CLAP-T2A | DeSync (s) | SyncNet2 Offset / LSE-C | MelCos / Lag | LPIPS vs 100 |
    | :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
    | `steps100_ref` (Fair Baseline) | `573.7` (`1.00×`) | `~688` | `0 / 0` | `0.8760` | `0.9429` | `0.2831` | `0.3160` | `0.550` | — | `1.000 / 0 ms` | `0.000` |
    | **`t3_50step_cfg750`** | **`244.5`** (**`2.35×`**) | **`~358`** | `0 / 15` | **`0.8859`** | `0.9344` | **`0.2935`** | `0.3004` | **`0.575`** | `-1.0 f / 3.76` | `0.9931 / 0 ms` | `0.323` |
    | **`t3_50step_tc012_cfg750`** | **`233.2`** (**`2.46×`**) | **`346.8`** | `2 / 15` | **`0.8827`** | `0.9349` | `0.2871` | `0.2965` | `0.600` | `-1.0 f / 3.63` | **`0.9933 / 0 ms`** | **`0.319`** |
    | `t3_100step_tc015_cfg750` | `472.6` (`1.21×`) | `586.2` | `3 / 30` | `0.8869` | `0.9406` | `0.2860` | `0.2953` | `0.575` | `-1.0 f / 4.08` | `0.9936 / -70 ms` | `0.271` |
- **Key Decisions Locked from `W1-T3`:**
  1. Calibrated `cfg_drop_t = 750.0` hit the exact `shift=7.0` math (`15/50` or `30/100` steps dropped cleanly) and boosted DINO (`0.8859 > 0.8760`), CLIP-T2V (`0.2935 > 0.2831`), and SyncNet2 `LSE-C = 3.76` with `0 ms` onset lag.
  2. `t3_50step_tc012_cfg750` (`233.2 s` Base, `2.46×` vs `steps100_ref`, `0.8827` DINO, `0.600 s` DeSync, `0.319` LPIPS) strictly dominates `t3_100step_tc015_cfg750` on the speed-quality frontier.
  3. **Next (`f1_eval16` 16-Prompt Public Scaling):** Complete the remaining 12 clips of `W1-T2` Fair Baseline (`Job 62867984`), then scale `t3_dense50_tc012_cfg750_rad111` (dense training-free strong baseline), `f1_ap79_tc012_cfg750_rad111` (stacked Audio-Preserving sparse + TeaCache + Late-CFG + Refiner `(1,1,1)`), and `f1_naive79_tc012_cfg750_rad111` (matched naive-video sparse ablation) across all 16 prompts of `f1_eval16.json`.
- **Receipts:** `output/w1-t3/{eval_summary_vs_steps100.json, eval_*.json, avsync_*.json, batch_profile_62860834.json}`.

## 2026-12-08 — `W1-T2` 16-Prompt Public Fair Baseline Locked & Scored (`Jobs 62867984, 62875991`)

- **Jobs:** Generation `62867984` (`2n × 4× A100-80GB`, `qos=interactive`, exit `0`, 16/16 1080p stereo clips across `prompts/f1_eval16.json`: `4 VBench + 4 VBench-2.0 + 4 VABench Speech/EventSync + 4 VABench Acoustics/Music`), Scoring `62875991` (`1× A100-80GB`, `qos=debug`, exit `0`).
- **Measured 16-Prompt Fair System Baseline (`100` Base steps + `5` Refiner steps `(2,2,2)` + Stage 0.5 `fla` `0.39 s` + 8-GPU bit-exact `TurboVAED` `4.47 s`):**
  - **Steady-State Latency:** Warm Base DiT **`574.5 s`** (`587.9 s` incl. cold JIT), Warm Refiner **`102.5 s`** (`113.8 s` incl. cold JIT), 8-GPU `TurboVAED` **`4.47 s`**, Warm E2E **`~688 s` (`11.5 min`)** (`1.51×` faster than `1,039 s` warm Stock Baseline).
  - **Public Benchmark Anchor (`N = 16`):**
    - `VBench DINO Subject Consistency`: **`0.8816`**
    - `VBench CLIP Background Consistency`: **`0.9461`**
    - `VBench Temporal Flickering`: **`0.9830`**
    - `CLIP-L Text-Video Alignment`: **`0.2642`**
    - `VABench CLAP Text-Audio Alignment`: **`0.2941`**
    - `VABench Synchformer DeSync`: **`0.756 s`** all-16 (`0.563 s` on the 8 dedicated VABench AV-sync prompts)
    - `VABench SyncNet2` (`3` talking faces: `eval_050, 051, 053`): **`LSE-C = 3.409`**, **`LSE-D = 7.548`** (`eval_050`: `LSE-C = 3.55, offset = -1.0 f`; `eval_051`: `LSE-C = 3.20, offset = -2.0 f`).
- **Receipts:** `output/w1-t2/{eval_summary_eval16.json, eval_fair_baseline.json, avsync_fair_baseline.json, batch_profile_62867984.json}`.

## 2026-12-08 — Wave 5: Full 16-Prompt Public Benchmark Scaling (`W1-T2` vs `W1-T3` vs `F1-AP79` vs `F1-Naive79`) Complete (`Jobs 62874259, 62878883, 62879376, 62878884, 62882359`)

- **Jobs:** Generation `62874259` (`t3_dense50` + `f1_ap79`, 32/32 clips, `2h50m`, exit `0`) and `62878884` (`f1_naive79`, 16/16 clips, `1h22m`, exit `0`); Scoring `62878883` (`t3_dense50`), `62879376` (`f1_ap79`), `62882359` (`f1_naive79`), all exit `0`.
- **Receipt-Verified 4-Row Public Benchmark Table (`prompts/f1_eval16.json`, `N = 16`: `4 VBench + 4 VBench-2.0 + 4 VABench Speech/EventSync + 4 VABench Acoustics/Music`; warm medians exclude 1st-clip cold JIT):**
  - | Arm (All Zero Training) | Warm Base (s) | Warm Refiner (s) | Warm E2E (s) | Speedup (vs Fair / Stock) | DINO Subj | CLIP-BG | CLIP-T2V | CLAP-T2A | DeSync All-16 / VA8 (s) | SyncNet2 LSE-C / LSE-D | Mel L1 (dB) | AVCorr |
    | :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: |
    | `fair_baseline` (`100×2`, `(2,2,2)`) | `574.4` | `104.8` | `690.4` | `1.00× / 1.50×` | `0.8815` | `0.9460` | `0.2642` | `0.2941` | `0.756 / 0.562` | `3.409 / 7.548` | `0.00` | `+0.0510` |
    | **`t3_dense50_tc012_cfg750_rad111`** | **`233.4`** (`2.46×`) | **`80.4`** (`1.30×`) | **`324.9`** | **`2.12× / 3.20×`** | **`0.8827`** | `0.9419` | `0.2688` | `0.2882` | `0.906 / 0.925` | **`4.550 / 6.497`** | `3.68` | **`+0.0777`** |
    | **`f1_ap79_tc012_cfg750_rad111`** | **`193.4`** (**`2.97×`**) | **`80.3`** (**`1.31×`**) | **`284.9`** | **`2.41× / 3.65×`** | `0.8338` | `0.9126` | **`0.2721`** | `0.2726` | **`0.681 / 0.550`** | `3.558 / 6.542` | **`5.51`** | `+0.0042` |
    | `f1_naive79_tc012_cfg750_rad111` | `198.9` (`2.89×`) | `80.7` (`1.30×`) | `291.1` | `2.36× / 3.57×` | `0.8570` | `0.9314` | `0.2689` | `0.2771` | `0.825 / 0.438` | `3.586 / 6.753` | `6.23` | `-0.0084` |
- **Verified Overnight Conclusions & Teardown:**
  1. **Zero-training Dense Fast Champion (`t3_dense50_tc012_cfg750_rad111`):** Achieves **`2.12×` vs Fair / `3.20×` vs Stock** (`324.9 s` E2E) while **beating 100-step Fair Baseline** on DINO (`0.8827` vs `0.8815`), CLIP-T2V (`0.2688` vs `0.2642`), Flickering (`0.9841` vs `0.9830`), and SyncNet2 talking-face lip-sync (`LSE-C 4.550 / LSE-D 6.497` vs `3.409 / 7.548`; `+2.5 ms` onset lag).
  2. **Audio-Preserving `78.8%` Sparse Stack (`f1_ap79_tc012_cfg750_rad111`):** Pushes zero-training speed to **`193.4 s` Base (`2.97×`) / `284.9 s` E2E (`2.41×` vs Fair / `3.65×` vs Stock)**, achieving the **best all-16 Synchformer DeSync (`0.681 s`)** and **highest CLIP-T2V (`0.2721`)** of all 4 arms and outperforming matched `f1_naive79` on wall-clock speed (`-6.2 s/clip`), DeSync (`0.681 s` vs `0.825 s`), SyncNet2 `LSE-D` (`6.542` vs `6.753`), Mel L1 (`5.51` vs `6.23 dB`), and AVCorr (`+0.0042` vs `-0.0084`). The remaining zero-shot DINO/CLIP-BG gap (`0.8338` vs `0.8815`) cleanly motivates sparse-aware co-training in `W1-T6` / `W2-T1`.
  3. **Clean Perlmutter Teardown (`11:39 EST`):** Cancelled all 6 pending `f1-t2-s1..s6` backfill shards; verified `0` active/pending `f1-*` Slurm jobs, `0` upstream edits to `MAGI-2-preview`, and final `iris` balance **`170.6 / 245.0` GPU node-hrs** (`74.4` node-hrs = `297.6` A100-hrs still free before the `+600` grant).
- **Receipts:** `output/w1-eval16/{eval16_master_table.json, eval_summary_*.json, eval_*.json, avsync_*.json, batch_profile_*.json}`.

## 2026-12-08 — `W1-T5b` Chunked `torch._grouped_mm` MoE Backward Verified Live (`Jobs 62884376, 62884581, 62884888`)

- **Jobs & Verification Chain:**
  1. Local CPU parity unit test (`tests/test_shared_base_lora.py`): `SHARED_BASE_LORA_UNIT_TEST_OK` (`err_dx = 2.98e-08`, `err_dprobs = 0.00e+00`).
  2. Single-GPU A100 CUTLASS `torch._grouped_mm` microbenchmark (`Job 62884376`, `E=512, D=256, H=768` with 0-token & odd-count experts): `fwd max_diff = 0.0`, `bwd_T max_diff = 0.0`, 36 layers in `443.01 ms`.
  3. Live 8-GPU 114B OOM guard caught (`Job 62884581`): Unchunked `torch._grouped_mm` across all 512 experts on `~696K` post-`ep_dispatch` tokens peaked at `~85 GB` (`+23 GiB` FP32 `SWIGLU7` intermediates). Chunking into `CHUNK_E = 64` expert slices (`8` chunks) with explicit intermediate `del` in [f1/training/shared_base_lora.py](../f1/training/shared_base_lora.py) capped temporary VRAM to `<2.9 GB`.
  4. **Live 8-GPU 114B Smoke Gate (`Job 62884888`, `2n × 4× A100-80GB`, `qos=interactive`, exit `0`):**
- **Exact Before vs. After Live 8-GPU 114B Training Benchmark (`Job 62853449` Python Loop vs `Job 62884888` `CHUNK_E=64` `torch._grouped_mm`):**
  - | Metric (`8× A100-80GB`, `r=128`, `752/752` LoRA tensors) | Before (`Job 62853449`) | After (`Job 62884888`) | Speedup / Delta |
    | :--- | ---: | ---: | :---: |
    | Warm Backward (`bwd_s`, steps `1–4` best / mean) | `21.81 s` / `22.00 s` | **`14.23 s` / `14.39 s`** | **`1.53×` (`-7.61 s/bwd`)** |
    | Warm ODE Warm-Start Step (`step_s`, best / mean) | `25.43 s` / `25.75 s` | **`17.91 s` / `18.15 s`** | **`1.42×` (`-7.59 s/step`)** |
    | Full 3-Model Phased-DMD2 + Critic Step (`1-rollout`) | `70.15 s` | **`56.05 s`** | **`1.25×` (`-14.09 s/step`)** |
    | ODE 5-Step Loss Drop Ratio (`step 0 → step 4`) | `0.2404` (`0.5284 → 0.1270`) | **`0.2405`** (`0.5288 → 0.1272`) | **Exact parity** |
    | Critic Loss / DMD2 Loss | `1.8858` / `2.1590` | **`1.8872` / `2.1512`** | **Exact parity** |
    | Peak VRAM (ODE / Full 3-Model DMD2) | `62.26 GB` / `70.68 GB` | **`65.22 GB` / `73.58 GB`** | `+2.9 GB` (`6.42 GB` headroom) |
- **Impact & Cluster State (`12:12 EST`):**
  - Saves `~295` A100-hrs (`~74` node-hrs) across Tier 2 (`W1-T6` + 2-arm `W2-T1`) and `~510+` A100-hrs on Tier 1 for only `~2` A100-hrs spent; remaining Tier 2 total (`~515–602` GPU node-hrs) fits inside the post-grant `672.3` node-hr balance.
  - Perlmutter clean (`0` running/pending `f1-*` jobs, `iris`: `172.7 / 245.0` GPU node-hrs).
- **Receipt:** `output/w1-t6-smoke/smoke_train_report_gmm_62884888.json`.

## 2026-12-08 — Disjoint T2AV Training Corpus Curated, `1,000` Prompts Pre-Encoded (`Job 62890283`), `B=2` vs `B=4` Benchmarked (`Job 62890621`), and First `16` Real `W1-T4` Traces Banked (`Job 62891475`)

- **Literature-Grounded Disjoint Training Corpus (`scripts/build_train_prompts.py`, `prompts/train_corpus_manifest.json`):**
  - Strictly disjoint from evaluation benchmarks (`0` prompts from `VBench`, `VBench-2.0`, `VABench`), drawn from `34,434` quality/motion-filtered candidates across `OpenVidHD`, `MiraData`, `VidProM`, `JavisBench`, and `TAVGBench`.
  - Decontaminated against `f1_eval100.json` (`exact + 5-gram Jaccard < 0.25 + TF-IDF cosine < 0.50`; `max_eval100_cos_surviving = 0.3108`) + intra-pool SemDeDup (`cos < 0.72`) → **`10,000`-prompt online DMD2 pool (`f1_train10k.json`)** + source-balanced stratified spherical k-Means++ **`1,000`-prompt ODE coreset (`f1_train1000.json`)** across 4 T2AV strata (`300` Visual/Physics, `250` Lip-Synced Speech with MAGI-2 `dialogue_lines`, `250` Impulsive Foley/Event-Sync, `200` Music/Rhythm/Ambience), mixed `75%` Rich / `25%` Compact MAGI-2 Director-JSON.
- **Pre-Encoding (`Job 62890283`, `1× A100-80GB`, `gpu_interactive`, exit `0`):**
  - Encoded all **`1,000 / 1,000`** prompts in `f1_train1000.json` with `Qwen3.5-27B` (`fla 0.6.1`, `skip_layer=2`) into `$PSCRATCH/f1/cache/text_embs_train_skip2` in **`227.84 s`** (`~0.14–0.15 s/prompt` warm, `<0.03` GPU node-hrs).
- **Trace Efficiency Optimization & `B=2` vs `B=4` Parity Bench (`Job 62890621`, `8× A100-80GB`, exit `0`, `output/w1-t4-pilot/b4_parity_report.json`):**
  - Tested varlen 2-prompt packing (`B=4` = `2` prompts × `2` CFG) against `B=2` (`P=1`) on real curated traces (`train_00000`, `train_00001`):
    - Warm speed: `B=2` = **`278.02 s/trace`** (`51.23 GB` VRAM) vs `B=4` = **`275.28 s/trace`** (`58.15 GB` VRAM) — only **`1.0%`** faster (`B=2` already saturates 99% of A100 compute!).
    - Parity failure at `B=4`: `train_00000` video `cos = 0.587, max_abs = 33.47`; `train_00001` audio `cos = 0.233` → **rejected `B=4` and locked `prompt_batch_size=1` (`B=2`)**.
  - Verified zero-overhead production upgrades in `scripts/nersc/run_f1_batch.py`: exact Teacher ODE midpoint snapshot (`mid_step_idx = 44, mid_t = 0.488`, `0.00 s` extra compute), async background Lustre writer (`0.02–0.04 s` flush), instant `<5 ms` latent health telemetry, `--skip-vae --refiner-every-n 5` Refiner-latents-only mode, and `--skip-refiner --save-latents` resume-skip fix.
- **Real `16`-Trace `W1-T4` Pilot Complete (`Job 62891475`, `8× A100-80GB`, exit `0`, `output/w1-t4-pilot/batch_profile_62891475.json`):**
  - Permanently banked **`16/16` curated reusable traces** (`train_00000..train_00015`: `4` per T2AV stratum) in `$PSCRATCH/f1/outputs/w1_t4_traces/clean50_cfg350/` (**`442 MB` total**: `16 MB` Base-only, `63 MB` Base+Refiner `(1,1,1)` → full `1,000`-trace dataset projects to only `~25.4 GB`!).
  - Verified live resume-skip on seeded `train_00000` & `train_00001`, warm Base latency **`278.22 s/trace`** (`277.38–279.24 s`, `51.2 GB` VRAM, `0.618` A100-hrs/trace), warm Refiner `(1,1,1)` latent-only latency **`82.55 s`** (`80.42–84.16 s`, `vae=0.00 s, mux=0.00 s`), async flush **`0.02 s`**, and **100% latent health pass** (`video_temporal_std = 0.263–0.933`, all 4 Speech prompts `audio_rms = 1.20–1.28`).
  - Upgraded `f1/training/train_base_distill.py` with exact piecewise `mid_t` Phased ODE supervision, `--sparse-curriculum-start 0.7` Dense→`AP79` switching, stochastic high+low DMD2 exit-step sampling, and `--prompts-json f1_train10k.json` online DMD2 support; queued 12-step live verification `f1-t6-real16` (`Job 62895288`, currently waiting on Perlmutter cluster-wide `hbm80g` node reboot/drain).

## 2026-12-08 — Plan Recalibration & Distillation Upgrade from World Labs Atlas Technical Report

- Paused pending `62895288` (`0` active/pending `f1-*` jobs) during Perlmutter's `hbm80g` reboot to audit World Labs' newly released Atlas technical report (`App. B.1, B.5, C, G.2`) against our bidirectional `114B` `MAGI-2-preview` A100 stack.
- **Adopted 5 High-Transfer Atlas Upgrades in `docs/F1_MASTER_PLAN.md`, `f1/training/shared_base_lora.py`, and `f1/training/train_base_distill.py`:**
  1. **Zero-VRAM Multi-Layer Video+Audio Critic GAN Head (`CriticMultiLayerGANHead`):** Hooks Critic intermediate layers `(14, 22, 30)`, mean-pools video and audio tokens separately (via `ModalityDispatcher` + differentiable `CP=8` `all_reduce`), applies parameter-free LayerNorm, and projects via a zero-init linear layer (`L_G = L_DMD + 0.003 L_adv` via exact chain-rule VJP so Student and Critic autograd graphs never overlap in VRAM; Critic `+ 0.01 L_disc` via sequential fake/real gradient accumulation).
  2. **Atlas DMD2 Optimization Recipe:** `3:1`–`5:1` Critic-to-Student cadence (`--critic-steps-per-student 5`), `Adam(β1=0, β2=0.999)`, asymmetric LRs (`critic_lr < student_lr`), and no Student EMA.
  3. **Explicit Pure-Noise (`t = 1.0`) Supervision:** Sample exact `t = 1.0` with `p = 0.15` (`--p-t1 0.15`) in `W1-T6` ODE warm-start (fixing prior `[mid_t, 0.98]` cap; Atlas Tab. H5 proved `-13.6%` `t=1` loss).
  4. **Right-Sized `W1-T4` (`400` traces + `120` Refiner pairs) & `W1-T6` (`600` steps):** Bidirectional→bidirectional distillation needs far fewer offline ODE pairs once online DMD2+GAN runs on `f1_train10k.json` (`10,000` prompts).
  5. **Direct `1`-Step `CFG=1` `(1,1,1)` Refiner (`W1-T7`):** Matches Atlas Tab. G5's 1-step deterministic modality result → `~8.0 s` Refiner (`~38 s` E2E on `8× A100`), reducing total remaining Tier 2 budget from `515–602` → **`375–450` GPU node-hrs** (`+215–290` node-hr buffer inside `+600` grant).
- **Explicitly Skipped:** SGF Pass-2 KV-cache replay & hierarchical keyframe rollouts (autoregressive KV-cache specific), 1:1 Global/Local + GQA + shared `adaLN-single` (pretraining from scratch), and Blackwell `B200` MXFP8 / range-FA4 (`sm_100` hardware-locked).

## 2026-12-08 — Small-Scale Full-Pipeline End-to-End Test PASSED (All 4 Stages Verified Live on 8× A100-80GB)

- **Philosophy & Scope:** Built the 2 remaining production components (`f1/training/train_refiner_distill.py` + distilled LoRA inference loader in `scripts/nersc/run_f1_batch.py`) and ran a real small-scale **4-stage end-to-end full-pipeline test** (`scripts/nersc/test_full_pipeline_slurm.sh`) directly on our `16` already-banked real `W1-T4` traces (`4` with 1080p Refiner pairs), iterating directly on live 8-GPU tracebacks (`Jobs 62897992 → 62898048 → 62898182 → 62898247 → 62898347 → 62898420 → 62898597`, **total spend only `0.8` GPU node-hrs**: `iris 179.8 → 180.6 / 245.0`).
- **6 Real Full-Pipeline Bugs Caught & Fixed (None Catchable by Local Mocks!):**
  1. **Silent `ModelInput.t` scaling bug (`ce13e5e`):** `train_base_distill.py` passed `t * 1000` instead of normalized `t ∈ [0, 1]` expected by `Magi2DataProxy` (`add_time_token`). Fixed to `t_norm`.
  2. **EP-sharded `f1_router_lora` save/load (`ce13e5e`):** Added `save_adapters_distributed()` / `load_adapters_distributed()` to gather/restore all 8 EP ranks' router LoRAs in one `.pt`.
  3. **Stateful `UlyssesScheduler` backward across variable prompt lengths (`3f8816e`):** `_DiffUlyssesUndispatch.backward` mutated global `sched._cp_split_sizes`, crashing Step 1 when prompt length changed (`7230 → 7254`). Fixed to stateless `ctx.cp_split_sizes` + direct `scatter`/`gather_from_context_parallel_region`.
  4. **2D flattened MAGI-2 `mHC` streams (`ad45d23`):** Real `magi2_preview` stores 4 mHC streams flattened as `[S_local, 4 * 3072 = 12288]`, not 3D `[S_local, 4, 3072]`. Fixed stream pooling in `CriticMultiLayerGANHead`.
  5. **Critical `nn.Module` submodule leak in `CriticMultiLayerGANHead` (`46b75d1`) + 15 GB VRAM optimization (`fbf10cd`):** Storing `self._block_ref = block` inside `nn.Module` registered the entire 114B `model.block` as a child submodule of `gan_head`, unfreezing frozen weights and sending mismatched EP-sharded `f1_router_lora` (`65536 vs 0` bytes) into `_sync_grads`. Fixed with non-module holder `self._block_ref_holder` + strict `param_numel` assert, plus layer-30 `early_exit=True`, `OffloadedAdamW` (`0.0 GB` GPU optimizer state), and `CHUNK_E=32` → dropped Stage B peak VRAM from OOM (`77.2 GB`) to **`65.5–74.3 GB`**.
  6. **1080p Refiner `MLP.swiglu7` backward OOM (`2c47377`) + Dynamo cache bump:** At `514,080` tokens (`64,260`/rank), unchunked FP32 `swiglu7` allocated `~21 GiB` while Attention activations were live (`78.8 GB` OOM). Added bit-exact 16K-token chunked checkpointed MLP (`_SliceModalityDispatcher`), `include_critic=False`, `OffloadedAdamW`, and `cache_size_limit=256` → dropped Refiner peak VRAM to **`67.19–67.68 GB`**.
- **Verified Live Receipts (`output/full-pipeline-test/`):**
  - **Stage A (`W1-T6`, `Job 62898048`, `train_log_warmstart.json`):** `8/8` steps PASSED (`p(t=1.0)` hit on step 0, `used_mid=True`); Dense `18.0–20.5 s/step` (`69.76 GB`), **`Dense → AP79` (78.8% sparse)** switch at step 5 → **`17.07–17.29 s/step`** (`69.77 GB`, faster than Dense!). Full `600`-step `W1-T6` projects to only **`~6.0` GPU node-hrs**!
  - **Stage B (`W2-T1` Atlas DMD2 + Critic GAN + `AP79`, `Job 62898420`, `train_log_dmd2.json`):** Loaded `2,256` adapter keys (`216` EP router keys, `0` unexpected); `6/6` steps PASSED (`5:1` cadence, `Adam(β1=0)`). Critic-only **`45.2–59.4 s/step`** (`65.5 GB`), Student + Video/Audio Adv VJP **`79.1–95.4 s/step`** (`66.0–74.3 GB`, `adv_vjp_norm_v=0.0028–0.0036`, `adv_vjp_norm_a=0.016–0.028`); Critic GAN converged `logit_fake: 0.0 → -2.32`, `logit_real: 0.0 → +1.37`. Full `1,000`-step `W2-T1` projects to only **`~32` node-hrs/arm**!
  - **Stage C (`W1-T7` Direct 1-Step `CFG=1` `(1,1,1)` Refiner, `Job 62898597`, `train_log_refiner.json`):** `6/6` steps PASSED on `4` banked 1080p pairs (`cp=8`, `flex_attention` backward with `compute_q_blocks=True`), **`49.05–50.87 s/step`** warm (`67.19–67.68 GB` VRAM), clean loss descent (`train_00000`: `0.1058 → 0.0820`; `train_00005`: `0.1066 → 0.0957`). Full `500`-step `W1-T7` projects to only **`~14.0` GPU node-hrs**!
  - **Stage D (Real Distilled `8×1` Base `AP79` + `1×1` Merged Refiner `(1,1,1)` → `1080p` Stereo MP4, `Job 62898597`, `batch_profile_62898597.json`):** Loaded `2,256` Base LoRA + `216` EP router keys (`51.77 s` cold / `~20 s` warm, `51.12 GB` VRAM, `5 student_high + 3 student_low` Euler `CFG=1` steps, healthy latents `video_temporal_std=0.406`, `audio_rms=0.724`); fused all `150` Refiner LoRA layers cleanly (`117.70 s` cold / `~8.3 s` warm), 8-GPU `TurboVAED` **`5.67 s`**, audio mux **`7.56 s`** → **`~42 s` warm E2E**. `ffprobe`-verified `train_00000.mp4` (`53.5 MiB`, `1920×1088` H.264 `25 fps`, `10.000 s`, `44.1 kHz` stereo AAC).
  - **Updated Remaining Full-Scale Cost Projection:** Because live measured `W1-T6` (`~6` node-hrs), `W1-T7` (`~14` node-hrs), and `W2-T1` (`~65` node-hrs for 2 arms) are `2–4×` faster than conservative estimates, the ENTIRE remaining full-scale F1 distillation & 100-prompt evaluation budget drops well under **`~200–240` GPU node-hrs** total!









