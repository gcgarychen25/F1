# F1 Master Plan — Few-Step Sparse-Aware Distillation & Single-Node Serving for 114B MoE Audio-Video Flow Matching

**Status:** ACTIVE SINGLE SOURCE OF TRUTH (`2026-12-07 EST` — **Stage 0 `W1-T1` Baseline COMPLETE (`Job 62821294`); Stage 0.5 Amdahl Fixes COMPLETE (`Job 62823790`); All GPU-Hours Empirically Recalibrated; Week 1 `W1-T2..T5` NEXT**)  
**Model Name:** **F1** (distilled fast version of **`sand-ai/MAGI-2-preview`**, `114B` total / `6B` active Multi-Head Latent MoE)  
**Target Hardware:** Pure **NERSC Perlmutter** (`4× NVIDIA A100-SXM4-80GB / node`, Ampere `sm_80`, intra-node NVLink + cross-node HPE Slingshot CXI, `251 GiB` host RAM/node)  

---

## 1. Verified Architecture & Pipeline Flow (`sand-ai/MAGI-2-preview`)

Every 10-second `1080p @ 25fps` synchronized stereo video passes through 4 heterogeneous stages (`306.72 GB` total weights at `$PSCRATCH/f1/ckpt`, upstream `SandAI-org/MAGI-2-preview` @ `f68a0f9bbccbea56e0177a9bd912abc3b18ffe61`):

1. **Stage 1 — Text Encoder (`Qwen3.5-27B`, `52 GB`, `skip_layer=2`):** Encodes structured director JSON (normalized to compact Markdown) + static `NEGATIVE_PROMPT` into `pos_emb [1, L_pos, 5120]` and `null_emb [1, L_neg, 5120]`, broadcast across all ranks.
2. **Stage 2 — Base DiT (`magi2_preview`, `114B` total / `6B` active Multi-Head Latent MoE, `213 GB`, `cp=8, ep=8`):**
   - **Exact Config (`configs/magi2_preview.json`):** `40` layers (`4` dense MM layers `[0, 1, 38, 39]` + `36` MoE layers `[2..37]`, `256` experts/layer, `top_k=6`, `12` MoE heads, `hidden_size=3072`, `head_dim=128`, `num_query_groups=24`, `attn_gating=true`, `attn_sinks=1`, `mhc=4 streams`).
   - **Default Schedule:** `FlowUniPCMultistepScheduler`, **`num_inference_steps=100`**, `shift=7.0`, `video_txt_guidance_scale=5.0`, `audio_txt_guidance_scale=7.0`, `use_dynamic_cfg=false` (**all `100` steps execute full `2×` CFG = `200` forward passes**) jointly over video latent `[1, 48, 32, 32, 56]` (`57,344` tokens, `512×896 @ 12.5fps`) and stereo audio latent `[1, 250, 64]` (`250` tokens @ `25 Hz`).
3. **Stage 3 — 1080p Refiner (`magi2_refiner`, `13 GB`, `cp=8`):**
   - **Exact Config (`configs/magi2_refiner.json`):** `30` dense layers, `hidden_size=4096`, `head_dim=128`, `num_query_groups=8` (4:1 GQA), **`5 steps × 2 CFG = 10 passes`**, `shift=5.0`, 3D local block-grid attention (`BlockGridLocalAttn` + global tail).
   - **Sequence & VRAM Reality:** Upsamples Base video latent (`[1, 48, 32, 32, 56]` → `[1, 48, 63, 68, 120]`, **`514,080` tokens**, `1088×1920 @ 25fps`). **Audio skips Refiner completely.** Even at `cp=8`, inference peaks at **`45.94 GB` alloc / `57.65 GB` reserved per GPU** due to `514K`-token activations — **Refiner training therefore requires `cp=4..8` (not single-GPU `DP=8`)**.
4. **Stage 4 — Decoders + Mux (`turbo_vae` `1.8 GB` + `stable-audio-open-1.0` `4.6 GB`):** `TurboVAED` (`first_chunk_size=7, step_size=7`, stride `4×16×16`) decodes `63` latent frames across **9 mathematically independent overlapping temporal windows** into `249` RGB frames (`1088×1920`), Stable Audio VAE decodes `[1, 250, 64]` into `44.1 kHz` stereo WAV (`0.11 s`), and `ffmpeg` muxes final `.mp4`.

---

## 2. Empirically Measured Unit Costs (`Job 62821294` + `Job 62823790`, `A100-SXM4-80GB`)

> **Critical Recalibration vs. Pre-Profiling Plan:** The initial pre-profiling plan assumed `MAGI-2-preview` ran `40–50` Base steps in `~3 min` (`~0.40 A100-hrs/clip`). Live profiling proved `MAGI-2-preview` defaults to **`100` Base steps × `2` CFG (`5.829 s/step` = `9.72 min`) + `5` Refiner steps × `2` CFG (`21.05 s/step` = `1.76 min`)**, making a full Fair-Baseline clip **`~11.7 min` (`1.56 A100-hrs/clip`, `3.9×` higher than initially estimated)** and revealing Refiner's `45.94 GB` inference VRAM peak at `cp=8`. Every GPU-hour estimate below is strictly derived from these measured numbers.

| Measured Component / Operation | Hardware | Measured Warm Wall | Measured Cost (`A100-hrs`) | Measured Peak VRAM | Source Job |
| :--- | :---: | :---: | :---: | :---: | :---: |
| *Per-job cold startup + Step-1 JIT* | `8× A100` (2n) | *`~410 s` (`6.8 min`)* | *`~0.91` / job launch* | `51.53 GB` | `62821294` |
| **Stage 1: `Qwen3.5-27B` (`fla` + cached `null`)** | `1× A100` | **`0.388 s`** *(was `198.70 s`)* | `~0.0001` / prompt (`~0.37` / 3.5K batch) | `52.50 GB` | `62823790` |
| **Stage 2: Base DiT (`100×2 = 200` passes)** | `8× A100` (2n) | **`582.9 s` (`9.72 min`)** (`2.91 s/pass`) | **`1.295 / clip`** | `52.52 GB` | `62821294` |
| **Stage 3: 1080p Refiner (`5×2 = 10` passes)** | `8× A100` (2n) | **`105.3 s` (`1.76 min`)** (`10.53 s/pass`) | **`0.234 / clip`** | `45.94 GB` | `62821294` |
| **Stage 4: `TurboVAED` + Audio + Mux** | `8× / 4× A100` | **`12.6 s` (8-GPU) / `15.0 s` (4-GPU)** *(was `592 s` cold / `152 s` warm)* | **`0.028 / clip`** (`8-GPU`) | `37.46 GB` | `62823790` |
| **Fair System Baseline (Post-Stage 0.5 Full Clip)** | `8× A100` (2n) | **`~701 s` (`11.7 min`)** *(raw warm was `1,039 s`)* | **`1.56 / clip`** | `52.52 GB` | `62821294` + `62823790` |
| **Base DiT Training Step (Est. w/ `grad_ckpt`)** | `8× A100` (2n) | `~9.5 s` (`ODE` `1` pass) / `~34–44 s` (`DMD2` `6–8` step rollout + Teacher + Critic) | `~0.021` (`ODE`) / `~0.08–0.10` (`DMD2`) / microbatch | `~65–72 GB` | Derived from `2.91 s/pass` |
| **Refiner Training Step (Est. w/ `grad_ckpt`, `cp=8`)** | `8× A100` (2n) | `~32 s` (`1` pass fwd+bwd on `514K` tok) | `~0.071` / microbatch | `~65–74 GB` | Derived from `10.53 s/pass` |
| **Target F1 Distilled Clip (`6–8×1` Base + `1–2×1` Refiner)** | `4× A100` (1n) | **`~40–55 s`** (`0.4s` + `12–18s` + `8–15s` + `15s`) | **`~0.045–0.061 / clip`** | `<60 GB` | Target (`26×–34×` cheaper!) |

---

## 3. Locked Invariants (NERSC Perlmutter `A100-80GB` Hard Rules)

1. **No Strawman Baselines:** Both Raw Vanilla (`Job 62821294`: `1,814 s` cold / `1,039 s` warm) and **Fair System Baseline** (Post-Stage 0.5: **`~701 s` warm** with `turbo_vae`, `fla` GatedDeltaNet, cached `null_emb`, and bit-exact 8-GPU `TurboVAED`) are reported side-by-side. Every benchmark times strict end-to-end wall clock: **`prompt string → 10s 1080p stereo .mp4`**.
2. **Ampere (`sm_80`) Lossless Mixed-Precision Red Line:** A100 lacks native Hopper FP8 Tensor Cores. **Audio Heads, MoE Routers, Dual Time-Embedders, and 3D Video/Audio VAEs stay permanently locked in `BF16`.** Visual MoE expert linear layers (`W8A8 INT8` / `W4A16 Marlin`) are ONLY enabled if they pass **`≤0.3%` VBench delta** and **`≥0.995` layer-wise cosine similarity**; otherwise stay pure `BF16`.
3. **Zero Upstream Code Mutations:** Upstream `$PSCRATCH/f1/MAGI-2-preview` (`f68a0f9...`) stays untouched (`git status` clean). All A100 kernels, Stage 1/4 accelerations, LoRA hooks, and sparse masks load via clean runtime patch modules under `f1/patches/`.
4. **Final Acceptance Gate (All 4 Must Pass on Locked 100-Prompt Suite):**
   - **End-to-End Latency:** **≥12×** speedup over Fair System Baseline (**≥18×** vs raw warm vanilla), targeting **`~40–55 s / 10s-1080p clip`** on **1 Perlmutter node (`4× A100-80GB`)**.
   - **Cluster Throughput:** **≥20×** `clips/GPU-hr` over Fair System Baseline (halving footprint from `8× → 4× A100-80GB`).
   - **Visual Quality Parity:** 16-dim **VBench delta ≤ 1.5%**, blind paired preference win-rate vs `100×2` Teacher **≥ 48%**.
   - **Audio-Video Parity:** **ImageBind AV-Sync / SyncNet Lip-Sync / FAD** statistically non-degraded vs vanilla Teacher.

---

## 4. Core F1 Algorithm & Systems Design Spec

- **Pillar 0 — Stage 0.5 Amdahl Elimination (`COMPLETE`, `Job 62823790`):**
  - Stage 1 (`Qwen3.5-27B`): `fla 0.6.1` Triton GatedDeltaNet + `skip_layer`-keyed disk-cached `null_emb` → **`198.70 s → 0.388 s`** (`cos_mean = 0.999252`). Pre-encoding all 3,500 prompts in one GPU-resident pass takes only `~22 min` on 1 GPU (`~0.37 A100-hrs`).
  - Stage 4 (`TurboVAED`): Bypassed `@magi_compile` (`440 s` cold JIT + `6.5×` slower kernel) + bit-exact 4/8-GPU temporal chunk decode across 9 independent windows → **`583.97 s cold / 144 s active → 4.57 s (8-GPU) / 7.01 s (4-GPU)`** (**`max_uint8_diff = 0`** across all `1.56B` RGB bytes).
- **Pillar 1 — Shared-Base Dual-LoRA Phased Flow & `CFG=1` Distillation (Base `582.9 s → ~12–18 s`; Refiner `105.3 s → ~8–15 s`):**
  - Hold **1 frozen 114B MoE Base** in VRAM (`3×` training memory savings): `adapter = OFF` (Real Teacher), `LoRA_high` ($t \in [0.5, 1.0]$) + `LoRA_low` ($t \in [0.0, 0.5]$) (`r = 128–256` on Attention + MoE FFN + Dual Time-Embedders + Router Gates), and `LoRA_critic` (`r = 128`).
  - **Stage A (`W1-T6`, Offline Warm-Start on `W1-T4` traces):**
    $$\mathcal{L}_{\text{warm}} = \mathbb{E}_{t, x_1, c}\Big[\|\hat{x}_0^{\text{student}}(x_t, t, c) - x_0^{\text{teacher, CFG}}\|_2^2 + \lambda_{\text{aud}}\|\hat{x}_{0,\text{aud}}^{\text{student}} - x_{0,\text{aud}}^{\text{teacher, CFG}}\|_2^2\Big]$$
  - **Stage B (`W2-T1`, Online Prompt-Only Sparse-Aware Phased-DMD2 + AV-Sync):**
    $$\nabla_\phi \mathcal{L}_{\text{DMD2}} = \mathbb{E}_{t, \hat{x}_0}\Big[\big(s_{\text{fake}}(\hat{x}_t, t, c) - s_{\text{real}}^{\text{CFG}}(\hat{x}_t, t, c)\big)\frac{\partial \hat{x}_0}{\partial \phi}\Big] + \lambda_{\text{cons}}\mathcal{L}_{\text{cons}} + \lambda_{\text{av}}\mathcal{L}_{\text{AV-sync}}$$
  - **1080p Refiner (`W1-T7`, video-only, `cp=8`):** Distill `5×2 → 1–2×1` passes using real 1080p VAE latents + `W1-T4` Base latents, co-trained with tighter 3D block-grid windows.
- **Pillar 2 — Co-Trained Modality-Aware 3D Sparse Attention (`sm_80` `flex_attention` `BlockMask`):**
  - **Base DiT:** `75%–80%` Radial/Sliding-Tile visual sparsity + **100% dense audio (`250` tok), Audio↔Video cross-attention, and Frame-0 sinks**, co-trained in `W2-T1`.
  - **1080p Refiner:** Tighter 3D block window radii on `514,080` video tokens, co-trained in `W1-T7`.
- **Pillar 3 — Single-Node `4× A100-80GB` Disaggregated Serving (`W2-T2..T4`):**
  - Pinned-CPU async stage offloading (`TextEnc → Base → Refiner → 4-GPU TurboVAE`), intra-node NVLink only (zero Slingshot All-to-All), fixed-shape CUDA Graphs, and parity-gated (`<0.3%` VBench) visual-MoE quantization.

---

## 5. Master Task DAG & Empirically Calibrated Perlmutter Compute Ledger

```mermaid
flowchart LR
    T0["Stage 0 (DONE)<br/>W1-T1: Bringup + Profile<br/>(~6 A100-hrs)"] --> T05["Stage 0.5 (DONE)<br/>Stage 1: 0.39s | Stage 4: 4.57s<br/>(~0.6 A100-hrs)"]
    T05 --> T2["W1-T2: 100-Prompt Fair Ref<br/>(~170 A100-hrs)"]
    T05 --> T3["W1-T3: TeaCache Baseline<br/>(~95 A100-hrs)"]
    T05 --> T4a["W1-T4a: UniPC 50 vs 100 Probe<br/>(~8 A100-hrs)"]
    T05 --> T5["W1-T5: 16-Prompt Sparse Sweep<br/>(~145 A100-hrs)"]
    T4a --> T4["W1-T4: Self-Gen Teacher Traj<br/>(1.5K @ 50-step ~1,000 hrs)"]
    T4 --> T6["W1-T6: Base ODE Warm-Start<br/>(~270 A100-hrs)"]
    T4 --> T7["W1-T7: Refiner 1-2 Step (cp=8)<br/>(~200 A100-hrs)"]
    T6 --> T8["W1-T8: Week-1 100-Prompt Gate<br/>(~20 A100-hrs)"]
    T7 --> T8
    T5 --> W2T1["W2-T1: Sparse-Aware Phased-DMD2<br/>(4-run sweep ~1,250 A100-hrs)"]
    T8 --> W2T1
    T8 --> W2T2["W2-T2: Single-Node 4xA100 + Graph<br/>(~20 A100-hrs)"]
    T8 --> W2T3["W2-T3: Visual-MoE Quant Audit<br/>(~30 A100-hrs)"]
    W2T1 --> W2T4["W2-T4: Single-Node F1 Integration<br/>(~20 A100-hrs)"]
    W2T2 --> W2T4
    W2T3 --> W2T4
    W2T4 --> W2T5["W2-T5: Final 6-Row 100-Prompt Eval<br/>(~90 A100-hrs)"]
```

### Recommended Calibrated Execution Table (Tier 2 — Zero-Compromise Smart Recipe)

| Stage / Task | Scope (Empirically Calibrated) | Parallelism | Target GPUs | Est. Wall | Calibrated `A100-hrs` | Status |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Stage 0 (`W1-T1`)** | Bringup, `sm_80` patch, NCCL fix, 4-stage baseline profile (`Job 62821294`) | Sequential | 8 (2n) | 0.5 hr | **`~6`** *(actual)* | **DONE** |
| **Stage 0.5** | Stage 1 (`fla` + `null_emb` cache) + Stage 4 (eager + 4/8-GPU `turbo_vae`) (`Job 62823790`) | Sequential | 8 (2n) | 0.08 hr | **`~0.6`** *(actual)* | **DONE** |
| **W1-T4a** | **NEW GATE:** `FlowUniPC` **50-step vs 100-step** Teacher parity probe (`8` prompts) to validate `2×` cheaper trajectory generation | Parallel w/ T2/T3/T5 | 8 (2n) | 1.0 hr | **`~8–10`** | Pending |
| **W1-T2** | Locked **100-prompt** Fair-Baseline reference (`1.56 hrs/clip` + `0.91` startup/shard) + automated eval harness (`VBench` / `LPIPS` / `ImageBind` / `SyncNet` / `FAD`) | Parallel (10 shards × 10 clips) | 80 (20n) | 2.1 hrs | **`~165–180`** | Pending |
| **W1-T3** | Training-free baseline (`TeaCache` + Late-CFG Drop, `100` prompts @ `~6.0 min/clip`) | Parallel w/ T2/T4/T5 | 80 (20n) | 1.1 hrs | **`~90–100`** | Pending |
| **W1-T5** | Zero-shot Audio-Preserving 3D Sparse Mask sweep (`8` configs × locked **`16`-prompt dev slice**; `128` clips) | Parallel w/ T2/T3/T4 | 64 (16n) | 2.1 hrs | **`~135–155`** | Pending |
| **W1-T4** | Self-generate **`1,500` Teacher CFG-guided Base latent trajectories** (pre-encoded prompts in `0.4` hrs, skip Refiner & VAE!) | Parallel (25–30 shards) | 200–240 | 4.5–5.5 hrs *(50-step)* | **`~1,000–1,100`** *(50-step)* / *`~1,980` if 100-step* | Pending |
| **W1-T6** | Base `ODE + CFG=1` High-Rank Phased LoRA Warm-Start (`1,500` steps, `DP=4 × cp=8`, `BS=8`, `~19 s/step`) | Seq (after T4) // T7 | 32 (8n) | 8.0 hrs | **`~255–290`** | Pending |
| **W1-T7** | 1080p Refiner `1–2` step `CFG=1` LoRA Distillation (**`cp=8` required for `514K`-tok VRAM**, `DP=2..4`, `600–800` steps) | Parallel w/ T6 | 16–32 (4–8n) | 6–12 hrs | **`~170–230`** | Pending |
| **W1-T8** | Week-1 `100`-prompt eval gate (Warm-Start Base `6–8×1` + Distilled Refiner `1–2×1`, `~55 s/clip`) | Sequential gate | 40 (10n) | 0.5 hr | **`~18–22`** | Pending |
| **W2-T1** | Joint Sparse-Aware Phased-DMD2 + AV-Sync Sweep (`4` parallel runs: `6` vs `8` steps × `Dense` vs `75–80% Sparse`, `800–1,000` steps, `DP=4 × cp=8`) | Seq (after T5/T8) // T2/T3 | 128 (32n) | 9–12 hrs | **`~1,100–1,380`** | Pending |
| **W2-T2** | 4-Stage async offload + fixed-shape CUDA Graphs on single-node `4× A100-80GB` | Parallel w/ T1/T3 | 4–8 (1–2n) | 2.5 hrs | **`~16–24`** | Pending |
| **W2-T3** | Visual-MoE `W8A8 INT8` / `W4A16 Marlin` parity audit (`4` configs × `16`-prompt dev slice, `<0.3%` VBench gate) | Parallel w/ T1/T2 | 16 (4n) | 1.5–2 hrs | **`~24–36`** | Pending |
| **W2-T4** | Single-node `4× A100-80GB` F1 full-stack integration + throughput bench | Sequential merge | 4–16 | 2 hrs | **`~16–24`** | Pending |
| **W2-T5** | Final 6-row `100`-prompt ablation (reusing `W1-T2`/`T3`; running `4` fast F1 rows + multi-seed + split-screen stereo demos) | Sequential final | 48 (12n) | 1.5–2 hrs | **`~75–100`** | Pending |

---

### Compute Budget Tiers & Compute Allocation & Budget Tiers

> [!IMPORTANT]
> **Shared NERSC Allocation Check (NERSC GPU allocation):** In `G1_MASTER_PLAN.md`, the tracked NERSC GPU allocation allocation had `~780` A100-hrs budgeted for gate-driven (`~395–463` projected across gate-driven Arc 1 + Arc 2, leaving `~315` A100-hrs inside that allocation). Even Tier 3 of F1 requires **`~1,860–2,400` A100-hrs** (`465–600` GPU node-hrs) because `MAGI-2-preview` is a **114B MoE running 100×2 steps** (`1.56` A100-hrs/clip). Confirm total remaining NERSC GPU allocation (or additional NERSC/external GPU allocation) before launching `W1-T4` or `W2-T1`!

| Budget Tier | `W1-T4` Trace Plan | `W2-T1` DMD2 Sweep | Week 1 (`A100-hrs`) | Week 2 (`A100-hrs`) | **Grand Total (`A100-hrs`)** | **Perlmutter Node-Hrs (`÷4`)** |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Tier 1 — Maximum** | `3,500` traces @ strict `100` steps (`~4,600` hrs) | `4` runs × `1,000` steps (`~1,380` hrs) | `~5,450` | `~1,560` | **`~7,000`** | **`~1,750` node-hrs** |
| **Tier 2 — Recommended Smart *(Table Above)*** | `1,500` traces @ verified `50`-step UniPC (`~1,050` hrs) | `4` runs × `800–1,000` steps (`~1,100–1,380` hrs) | `~1,850–2,000` | `~1,230–1,560` | **`~3,080–3,560`** *(+`~930` if 100-step needed)* | **`~770–890` node-hrs** |
| **Tier 3 — Lean Budget** | `500` micro warm-start traces @ `50`-step (`~350` hrs) + `50`-prompt eval (`W1-T2/T3` halved) | `2` runs (`8`-step Dense vs Sparse, `800` steps = `~550` hrs) | `~1,000–1,150` | `~650–800` | **`~1,650–1,950`** | **`~415–490` node-hrs** |

---

## 6. Verified Systems Engineering Ledger

| Problem | Root Cause | Solution | Verified Impact |
| :--- | :--- | :--- | :--- |
| **Hopper-only FA3 & MagiAttention on `sm_80`** | `magi2_preview` calls `flash_attn_3_cuda.fwd`; `magi2_refiner` falls back to $O(N \cdot B)$ Python loop | [sm80_patch.py](../scripts/nersc/sm80_patch.py): `fa2_varlen_func_with_sink` + O($M^2$) `flex_attention` `BlockMask` (`MAGI2_DISABLE_MAGI_COMPILE=1` on Refiner) | **0 / 2,528,100** mask mismatches; steady `5.829 s/step` Base, `21.05 s/step` Refiner |
| **Perlmutter 251 GiB Host-RAM OOM** | Stock simultaneous rank loading peaks ~376 GB on Node 0 | `MAGI2_LOW_HOST_RAM=1` staggered load + deferred lazy Refiner load + `untyped_storage().resize_(0)` free in [profile_wrapper.py](../scripts/nersc/profile_wrapper.py) | Peak host HWM **`88.0 GB`**, `>133 GB` free throughout full 4-stage run |
| **Cross-node Slingshot NCCL hang** | `NCCL_SOCKET_IFNAME=hsn` matched public `hsn0:chn` alias alongside `NCCL_NET_GDR_LEVEL=PHB` | Strict `NCCL_SOCKET_IFNAME=hsn0` + `NCCL_NET_GDR_LEVEL=0` + `--nccl-cu13` + `/dev/cxi*` + `LD_LIBRARY_PATH` restoration | 2-node 8-GPU `broadcast` + `all_reduce` passes in **`0.348 s`** |
| **Stage 1 `Qwen3.5-27B` `198.7 s` stall** | Container missing `fla` → pure-PyTorch GatedDeltaNet + redundant `roundtrip` static `null_emb` (`96.55 s`) | `fla 0.6.1` overlay venv + explicit binding + `skip_layer`-keyed disk-cached `null_emb` in [stage14_fast_patch.py](../f1/patches/stage14_fast_patch.py) (`Job 62823790`) | **`0.382 s`** warm prompt (`4.05×` pure compute) + **`0.0056 s`** cached `null_emb` (**`512×` vs `198.7 s`**), `cos_mean = 0.999252` |
| **Stage 4 `turbo_vae` `592 s` cold / `152 s` warm** | `@magi_compile` spent `~440 s` compiling AND ran `6.5×` slower than cuDNN (`144 s` vs `22.15 s`); rank 0 decoded all 9 independent windows serially | Eager cuDNN + bit-exact 4/8-GPU temporal chunk parallelism in [stage14_fast_patch.py](../f1/patches/stage14_fast_patch.py) (`Job 62823790`) | **1-GPU eager `22.15 s`**, **4-GPU `7.01 s` (`20.5×`)**, **8-GPU `4.57 s` (`31.5×` active / `127.8×` cold)**, **BIT-EXACT `max_uint8_diff = 0`** |
| **Refiner `514K`-token VRAM ceiling** | `1088×1920 × 63f` Refiner inference peaked at `45.94 GB` alloc / `57.65 GB` res even at `cp=8` | Updated `W1-T7` Refiner distillation spec from single-GPU `DP=8` to `cp=8` (`DP=2..4`) with `grad_ckpt` | Eliminates guaranteed Day-1 OOM and calibrates `W1-T7` compute accurately (`~170–230` A100-hrs) |

