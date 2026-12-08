# F1 — Few-Step Sparse-Aware Distilled Audio-Video Flow Matching (`MAGI-2-preview`)

**F1** is the distilled, low-latency acceleration stack and model family built on **`sand-ai/MAGI-2-preview`** (`114B` total / `6B` active Multi-Head Latent MoE Base + `Qwen3.5-27B` Text Encoder + `1080p` Refiner + `turbo_vae` + Stable Audio VAE) on **NERSC Perlmutter (`A100-SXM4-80GB`, Ampere `sm_80`)**.

> **Single Source of Truth:** See [docs/F1_MASTER_PLAN.md](docs/F1_MASTER_PLAN.md) for the complete architecture-grounded roadmap, locked invariants, systems ledger, and compute tracker, and [docs/F1_RUN_LOG.md](docs/F1_RUN_LOG.md) for the chronological experiment & job log.

---

## Stage 0 Verified Baseline (`W1-T1`, Job `62821294`, `2×4 = 8× A100-80GB`)

Verified end-to-end `10s 1080p @ 25fps` synchronized stereo generation (`Forbidden City First Snow`, `seed=42`, `1920×1088`, H.264 `24.6 Mbps`, 44.1 kHz stereo AAC) with zero upstream edits to `SandAI-org/MAGI-2-preview` (`f68a0f9...`):

| Stage | Cold Wall (`Job 62821294`) | True Warm Steady-State | % Warm E2E | Peak VRAM (Rank 0) | Verified Forensic Bottleneck |
| :--- | :---: | :---: | :---: | :---: | :--- |
| *Startup (`T_model_load`)* | *`132.21 s`* | *one-time* | — | `51.53 GB` | Staggered load (`Low-Host-RAM` guard: `201.5 GB` host RAM free vs ~376 GB OOM) |
| **1. TextEnc (`Qwen3.5-27B`)** | `198.70 s` | **`198.7 s`** | **19.1%** | `52.50 GB` | Missing `fla` + `causal-conv1d` forced pure-PyTorch GatedDeltaNet fallback (`prompt 102.15 s` + static `null 96.55 s`) |
| **2. Base DiT (`114B/6B MoE`)** | `742.67 s` | **`582.9 s`** | **56.1%** | `52.52 GB` | `100 steps × 2 CFG = 200 passes` (`512×896 @ 12.5fps + 25Hz stereo`); step-1 JIT `165.44 s`, steady **`5.829 s/step`** |
| **3. 1080p Refiner (`514K` tok)** | `223.42 s` | **`105.3 s`** | **10.1%** | `45.94 GB` | `5 steps × 2 CFG = 10 passes` (`1088×1920 @ 25fps`, audio skips Refiner); step-1 Triton `136.35 s`, steady **`21.05 s/step`** |
| **4. `turbo_vae` + Audio + Mux** | `591.96 s` | **`~152 s`** | **14.6%** | `35.10 GB` | `~440 s` cold `@magi_compile` JIT (`0%` GPU util) + `~144 s` single-GPU rank-0 decode (GPUs 1–7 idle) + `8.0 s` audio/mux |
| **Total Sample E2E (`T_e2e`)** | **`1,814.03 s` (30.2m)** | **`~1,039 s` (17.3m)** | **100%** | **`52.52 GB` / `57.65 GB`** | Verified receipts in [output/stage0-baseline/job-62821294/](output/stage0-baseline/job-62821294/) |

---

## Stage 0.5 Verified Amdahl Fixes (`Job 62823790`, `8× A100-80GB`, Lossless Parity)

Before touching a single DiT weight, [stage14_fast_patch.py](f1/patches/stage14_fast_patch.py) + `fla 0.6.1` crushed both non-DiT Amdahl bottlenecks (receipts in [output/stage05-amdahl-fixes/job-62823790/bench_stage05_results.json](output/stage05-amdahl-fixes/job-62823790/bench_stage05_results.json)):

| Stage | Baseline (`Job 62821294`) | Stage 0.5 (`Job 62823790`) | Speedup | Verified Parity |
| :--- | :---: | :---: | :---: | :--- |
| **Stage 1: `Qwen3.5-27B` TextEnc** | `198.70 s` (`102.15 s` + `96.55 s`) | **`0.388 s`** warm (`0.382 s` `fla` prompt + `0.0056 s` cached `null_emb`) | **`512×`** *(pure compute: `4.05×` @ 285 tok; + eliminates `roundtrip` null reload)* | **`cos_mean = 0.999252`** vs pure-PyTorch (`mean_abs = 0.0233`, BF16); `null_emb` bit-exact roundtrip |
| **Stage 4: `TurboVAED` 1080p (1-GPU Eager)** | `583.97 s` cold / `~144 s` active | **`25.34 s` cold / `22.15 s` warm** | **`26.4×` cold / `6.5×` active** | Native cuDNN Conv3d (erases `440 s` `@magi_compile` JIT + `6.5×` slower compiled kernel) |
| **Stage 4: `TurboVAED` 1080p (4-GPU Node-0)** | `583.97 s` cold / `~144 s` active | **`7.48 s` cold / `7.01 s` warm** | **`83.3×` cold / `20.5×` active** | **BIT-EXACT `max_uint8_diff = 0`** across all `1.56B` RGB bytes (`249×1088×1920×3`) |
| **Stage 4: `TurboVAED` 1080p (8-GPU 2-Node)** | `583.97 s` cold / `~144 s` active | **`5.58 s` cold / `4.57 s` warm** | **`127.8×` cold / `31.5×` active** | **BIT-EXACT `max_uint8_diff = 0`** across all `1.56B` RGB bytes |

- **New Fair System Baseline (`8× A100-80GB`, Warm):** **`~690 s` (`11.5 min` = `1.53 A100-hrs/clip`)**, with **`98.4%`** now pure Stage 2 Base DiT (`574.4 s`) + Stage 3 Refiner (`104.8 s`) — Amdahl's Law completely unblocked for F1 distillation!

---

## Week-1 Verified Public Benchmark & Training Smoke Results (`2026-12-08`, `8× A100-80GB`)

Evaluated on our locked stratified 16-prompt public dev slice ([prompts/f1_eval16.json](prompts/f1_eval16.json): `4 VBench + 4 VBench-2.0 + 4 VABench Speech/EventSync + 4 VABench Acoustics/Music`) with official offline `VBench` (`DINO`, `CLIP-BG`, `Temporal Flickering`), `CLIP-L T2V`, `VABench CLAP`, `Synchformer DeSync`, and `SyncNet2 LSE-C/LSE-D` (receipts in [output/w1-eval16/eval16_master_table.json](output/w1-eval16/eval16_master_table.json)):

| Arm (All Zero Training) | Warm Base | Warm Refiner | Warm E2E | Speedup (Fair / Stock) | DINO Subj | CLIP-BG | CLIP-T2V | CLAP-T2A | DeSync All-16 / VA8 | SyncNet2 LSE-C / LSE-D |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `fair_baseline` (`100×2`, `(2,2,2)`) | `574.4 s` | `104.8 s` | `690.4 s` | `1.00× / 1.50×` | `0.8815` | `0.9460` | `0.2642` | `0.2941` | `0.756 s / 0.562 s` | `3.409 / 7.548` |
| **`t3_dense50_tc012_cfg750_rad111`** | **`233.4 s`** (`2.46×`) | **`80.4 s`** (`1.30×`) | **`324.9 s`** | **`2.12× / 3.20×`** | **`0.8827`** | `0.9419` | `0.2688` | `0.2882` | `0.906 s / 0.925 s` | **`4.550 / 6.497`** |
| **`f1_ap79_tc012_cfg750_rad111`** | **`193.4 s`** (**`2.97×`**) | **`80.3 s`** (`1.31×`) | **`284.9 s`** | **`2.41× / 3.65×`** | `0.8338` | `0.9126` | **`0.2721`** | `0.2726` | **`0.681 s / 0.550 s`** | `3.558 / 6.542` |
| `f1_naive79_tc012_cfg750_rad111` | `198.9 s` (`2.89×`) | `80.7 s` (`1.30×`) | `291.1 s` | `2.36× / 3.57×` | `0.8570` | `0.9314` | `0.2689` | `0.2771` | `0.825 s / 0.438 s` | `3.586 / 6.753` |

- **114B Shared-Base Multi-LoRA + Phased-DMD2 + `W1-T5b` Chunked `torch._grouped_mm` MoE Backward Verified Live (`Jobs 62853449, 62884888`, [smoke_train_report_gmm_62884888.json](output/w1-t6-smoke/smoke_train_report_gmm_62884888.json)):** `376` LoRA modules (`r=128`, all 3 banks `student_high` / `student_low` / `critic` = only `4.13 GB` FP32 on ONE frozen 114B base), `752/752` active grad tensors, **`-76.0%`** 5-step ODE warm-start loss drop (`0.2405` exact parity); chunked (`CHUNK_E=64`) CUTLASS `torch._grouped_mm` accelerated warm backward **`21.81 s → 14.27 s` (`1.53×`)**, ODE warm-start **`25.43 s → 17.91 s/step` (`1.42×`, `65.22 GB` VRAM)**, and full 3-model Phased-DMD2 + Critic **`70.15 s → 56.05 s/step` (`1.25×`, `73.58 GB / 80 GB` VRAM, zero offloading)**.
- **Refiner `(1,1,1)` Window Ablation (`Job 62853812`):** Near-lossless free **`1.30×`** Refiner speedup (`104.8 s → 80.3 s`, **`PSNR = 33.98 dB`**, `SSIM = 0.9555`, `LPIPS = 0.0268`). *(See [docs/F1_MASTER_PLAN.md](docs/F1_MASTER_PLAN.md) & [docs/F1_RUN_LOG.md](docs/F1_RUN_LOG.md) for all receipts.)*

---

## Acceleration Roadmap (Multiply Orthogonal Gains)

```mermaid
flowchart LR
    s0["Stage 0 (DONE)<br/>A100 sm_80 Bringup +<br/>4-Stage Forensic Profile"]
    s05["Stage 0.5 (DONE — Job 62823790)<br/>Stage 1: 0.39s (fla+null cache)<br/>Stage 4: 4.57s 8GPU / 7.01s 4GPU (diff=0)"]
    w1["Week 1 (NEXT): Eval & Warm-Start<br/>100-Prompt Ref + TeaCache +<br/>3.5K Teacher Traj + ODE LoRA"]
    w2["Week 2: F1 Model & Single-Node<br/>Sparse-Aware Phased-DMD2 +<br/>4x A100 Disagg + 6-Row Pareto"]

    s0 --> s05 --> w1 --> w2
```

- **Target F1 Model (`4× A100-80GB`, Single Perlmutter Node):**
  - **Stage 1 (`Qwen3.5-27B`):** **`0.39 s` verified** (`fla 0.6.1` Triton GatedDeltaNet + static disk-cached `null_emb`)
  - **Stage 2 (`Base DiT`):** `582.9 s → ~12–20 s` (`100×2 → 6–8×1` Shared-Base Dual-LoRA Phased ODE → Phased-DMD2 + Audio-Preserving 3D Sparse Attention)
  - **Stage 3 (`1080p Refiner`):** `105.3 s → ~10–20 s` (`5×2 → 1–2×1` Refiner LoRA + tighter co-trained 3D block sparsity)
  - **Stage 4 (`turbo_vae` + Mux):** **`7.01 s` VAE + `~8 s` audio/mux = `~15 s` verified** on `4× A100-80GB` (`max_uint8_diff = 0`)
  - **End-to-End Target:** **`~1,039 s` raw warm (`~705 s` Fair System Baseline) → `~40–55 s`** (`19×–26×` vs raw warm; `13×–18×` vs Fair System Baseline; **`8× → 4× A100-80GB`** = **`26×–36×` `clips/GPU-hr`**), passing strict 100-prompt quality & AV-sync parity gates.

---

## Repository Layout

```text
F1/
├── docs/
│   ├── F1_MASTER_PLAN.md           # Single source of truth (architecture, roadmap, invariants, budget)
│   └── F1_RUN_LOG.md               # Chronological Perlmutter job & systems engineering log
├── f1/
│   └── patches/                    # Zero-upstream-edit runtime patches (sm_80, Stage 1/4 fast paths, distillation hooks)
├── scripts/
│   └── nersc/                      # Perlmutter podman-hpc launchers, Slurm sbatch templates, profiler wrapper
├── prompts/                        # Locked director-grade T2V JSON prompts & manifests
├── output/
│   └── stage0-baseline/            # Verified profiling JSONs, 1 Hz GPU telemetry CSVs, and reference receipts
└── tests/                          # Parity & unit tests (pytest)
```

- **Perlmutter Scratch Root:** `$PSCRATCH/f1/` (holds `306.72 GB` verified `sand-ai/MAGI-2-preview` weights in `ckpt/` and clean upstream clone in `MAGI-2-preview/`).
