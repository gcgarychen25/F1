# F1 Master Plan — Few-Step Sparse-Aware Distillation & Single-Node Serving for 114B MoE Audio-Video Flow Matching

**Status:** ACTIVE SINGLE SOURCE OF TRUTH (`2026-12-07 EST` — **Stage 0 `W1-T1` Baseline COMPLETE; Stage 0.5 Amdahl Fixes COMPLETE (`Job 62823790`); Week 1 `W1-T2..T5` NEXT**)  
**Model Name:** **F1** (distilled fast version of **`sand-ai/MAGI-2-preview`**, `114B` total / `6B` active Multi-Head Latent MoE)  
**Target Hardware:** Pure **NERSC Perlmutter** (`4× NVIDIA A100-SXM4-80GB / node`, Ampere `sm_80`, intra-node NVLink + cross-node HPE Slingshot CXI, `251 GiB` host RAM/node)  

---

## 1. Verified Architecture & Pipeline Flow (`sand-ai/MAGI-2-preview`)

Every 10-second `1080p @ 25fps` synchronized stereo video passes through 4 heterogeneous stages (`306.72 GB` total weights at `$PSCRATCH/f1/ckpt`):

1. **Stage 1 — Text Encoder (`Qwen3.5-27B`, `52 GB`):** Encodes structured director JSON (normalized to compact Markdown) + static `NEGATIVE_PROMPT` into `pos_emb [1, L_pos, 5120]` and `null_emb [1, L_neg, 5120]`, broadcast across all ranks.
2. **Stage 2 — Base DiT (`magi2_preview`, `114B` total / `6B` active Multi-Head Latent MoE, `213 GB`, `cp=8, ep=8`):** Runs **`100 steps × 2 CFG = 200 passes`** jointly over video latent `[1, 48, 32, 32, 56]` (`57,344` tokens, `512×896 @ 12.5fps`) and stereo audio latent `[1, 250, 64]` (`250` tokens @ `25 Hz`).
3. **Stage 3 — 1080p Refiner (`magi2_refiner`, 30 layers, hidden `4096`, `13 GB`, `cp=8`):** Upsamples Base video latent (`[1, 48, 32, 32, 56]` → `[1, 48, 63, 68, 120]`, **`514,080` tokens**, `1088×1920 @ 25fps`) and runs **`5 steps × 2 CFG = 10 passes`** with 3D local block-grid attention (`BlockGridLocalAttn` + global tail). **Audio skips Refiner completely.**
4. **Stage 4 — Decoders + Mux (`turbo_vae` `1.8 GB` + `stable-audio-open-1.0` `4.6 GB`):** `TurboVAED` (`first_chunk_size=7, step_size=7`, stride `4×16×16`) decodes `63` latent frames across **9 independent overlapping temporal windows** into `249` RGB frames (`1088×1920`), Stable Audio VAE decodes `[1, 250, 64]` into `44.1 kHz` stereo WAV (`0.11 s`), and `ffmpeg` muxes final `.mp4`.

---

## 2. Locked Invariants (NERSC Perlmutter `A100-80GB` Hard Rules)

1. **No Strawman Baselines:** Both raw vanilla (`Job 62821294`) and **Fair System Baseline** (`turbo_vae` ON + `fla` GatedDeltaNet + cached `null_emb` + eager/parallel `turbo_vae`) are reported side-by-side. Every benchmark times strict end-to-end wall clock: **`prompt string → 10s 1080p stereo .mp4`**.
2. **Ampere (`sm_80`) Lossless Mixed-Precision Red Line:** A100 lacks native Hopper FP8 Tensor Cores. **Audio Heads, MoE Routers, Dual Time-Embedders, and 3D Video/Audio VAEs stay permanently locked in `BF16`.** Visual MoE expert linear layers (`W8A8 INT8` / `W4A16 Marlin`) are ONLY enabled if they pass **`≤0.3%` VBench delta** and **`≥0.995` layer-wise cosine similarity**; otherwise stay pure `BF16`.
3. **Zero Upstream Code Mutations:** Upstream `$PSCRATCH/f1/MAGI-2-preview` (`f68a0f9bbccbea56e0177a9bd912abc3b18ffe61`) stays untouched (`git status` clean). All A100 kernels, Stage 1/4 accelerations, LoRA hooks, and sparse masks load via clean runtime patch modules under `f1/patches/`.
4. **Final Acceptance Gate (All 4 Must Pass on Locked 100-Prompt Suite):**
   - **End-to-End Latency:** **≥10×** speedup over Fair System Baseline (**≥15×** vs raw warm vanilla), targeting **`~45–70 s / 10s-1080p clip`** on **1 Perlmutter node (`4× A100-80GB`)**.
   - **Cluster Throughput:** **≥12×** `clips/GPU-hr` over Fair System Baseline (halving footprint from `8× → 4× A100-80GB`).
   - **Visual Quality Parity:** 16-dim **VBench delta ≤ 1.5%**, blind paired preference win-rate vs `100×2` Teacher **≥ 48%**.
   - **Audio-Video Parity:** **ImageBind AV-Sync / SyncNet Lip-Sync / FAD** statistically non-degraded vs vanilla Teacher.

---

## 3. Core F1 Algorithm & Systems Design Spec

### Pillar 0 (Stage 0.5 — Immediate Amdahl Wall Elimination, Lossless)
- **Stage 1 (`198.7 s → ~2–4 s`):** Inject pure-Triton `flash-linear-attention` (`fla`) into `Qwen3_5GatedDeltaNet` (`PY_OVERLAY`), plus disk-cache the static `NEGATIVE_PROMPT` embedding (`null_emb`) keyed by `(model_path, skip_layer, sha256(NEGATIVE_PROMPT))`, eliminating both the 96.5 s null forward pass and the redundant 52 GB CPU↔GPU roundtrip.
- **Stage 4 (`591.96 s cold / ~152 s warm → ~15–25 s`):** Bypass `@magi_compile` on `TurboVAED.decode` (erasing `~440 s` cold JIT where GPU 0 sat at `0%` util) and distribute the **9 mathematically independent temporal chunks** (`first_chunk_size=7, step_size=7`) across all ranks (`4` or `8` GPUs), gathering `uint8` RGB chunks onto rank 0 (**bit-exact parity**, `0` quality loss).

### Pillar 1 (Largest Leverage — Shared-Base Dual-LoRA Phased Flow & `CFG=1` Distillation)
- **Memory-Efficient Shared-Base Architecture:** Hold **1 frozen 114B MoE Base** in VRAM and mount lightweight LoRAs (`3×` training memory reduction):
  - `adapter = OFF`: Frozen Real Teacher (`100×2` CFG-guided).
  - `LoRA_high` ($t \in [0.5, 1.0]$) + `LoRA_low` ($t \in [0.0, 0.5]$): High-rank **`r = 128–256`** covering **Attention (QKV/O) + MoE FFN + Dual Time-Embedders + Router Gates** (following *HyperFlow* on 31B AV models so stereo audio quality & sync survive step collapse).
  - `LoRA_critic` (`r = 128`): Fake-score critic for Phased-DMD2.
- **Two-Stage Zero-Compromise Objective:**
  1. **ODE + `CFG=1` Warm-Start** (from `3,500–4,000` self-generated Teacher trajectories — zero teacher-data mismatch, locks physics diversity & AV alignment):
     $$\mathcal{L}_{\text{warm}} = \mathbb{E}_{t, x_1, c}\Big[\|\hat{x}_0^{\text{student}}(x_t, t, c) - x_0^{\text{teacher, CFG}}\|_2^2 + \lambda_{\text{aud}}\|\hat{x}_{0,\text{aud}}^{\text{student}} - x_{0,\text{aud}}^{\text{teacher, CFG}}\|_2^2\Big]$$
  2. **Sparse-Aware Phased-DMD2 + AV-Sync Refinement** (`100×2 → 6–8×1` NFEs on Base):
     $$\nabla_\phi \mathcal{L}_{\text{DMD2}} = \mathbb{E}_{t, \hat{x}_0}\Big[\big(s_{\text{fake}}(\hat{x}_t, t, c) - s_{\text{real}}^{\text{CFG}}(\hat{x}_t, t, c)\big)\frac{\partial \hat{x}_0}{\partial \phi}\Big] + \lambda_{\text{cons}}\mathcal{L}_{\text{cons}} + \lambda_{\text{av}}\mathcal{L}_{\text{AV-sync}}$$
- **1080p Refiner (`13 GB`, video-only):** Distill `5×2 → 1–2×1` passes using real 1080p VAE latents + Base output latents (`DP=8` across 2 nodes).

### Pillar 2 (Co-Trained Modality-Aware 3D Sparse Attention)
- **Base DiT (`57,344` video + `250` audio tokens):** Implement **Audio-Preserving 3D Sparse Attention** (Radial / Sliding-Tile `75%–80%` visual sparsity with **100% dense audio, cross-modal Audio↔Video, and Frame-0 sinks**) in `sm_80` `flex_attention` `BlockMask`, co-trained during Phased-DMD2 so sparse adaptation has ~0% quality/lip-sync loss.
- **1080p Refiner (`514,080` video tokens, no audio):** Co-train tighter block-grid window radii on our verified O($M^2$) `flex_attention` `BlockMask` (`sm80_patch.py`), cutting per-step Refiner latency another `1.8×–2.5×`.

### Pillar 3 (Single-Node `4× A100-80GB` Disaggregated Serving)
- With `CFG=1` + `6–8` Base steps + `1–2` Refiner steps, eliminate cross-node Slingshot All-to-All by fitting the full `F1` pipeline onto **1 Perlmutter node (`4× A100-80GB = 320 GB` HBM + `251 GB` Host RAM)** via pinned-CPU async stage offloading (`TextEnc → Base → Refiner → 4-GPU TurboVAE`), fixed-shape **CUDA Graphs**, and strictly gated visual-MoE precision (`W8A8/W4A16` only if `<0.3%` VBench delta).

---

## 4. Master Task DAG & Perlmutter Compute Ledger

```mermaid
flowchart LR
    T0["Stage 0 (DONE)<br/>W1-T1: Bringup + 4-Stage Profile"] --> T05["Stage 0.5 (DONE — 62823790)<br/>Stage 1: 0.39s | Stage 4: 4.57s (diff=0)"]
    T05 --> T2["W1-T2: 100-Prompt Ref + Eval"]
    T05 --> T3["W1-T3: TeaCache + Late-CFG Baseline"]
    T05 --> T4["W1-T4: Self-Gen 3.5K Teacher Traj"]
    T05 --> T5["W1-T5: Audio-Preserving Sparse Sweep"]
    T4 --> T6["W1-T6: Base ODE+CFG=1 Phased LoRA"]
    T4 --> T7["W1-T7: Refiner 1-2 Step LoRA"]
    T6 --> T8["W1-T8: Week-1 100-Prompt Gate"]
    T7 --> T8
    T5 --> W2T1["W2-T1: Sparse-Aware Phased-DMD2 Sweep"]
    T8 --> W2T1
    T8 --> W2T2["W2-T2: 4-Stage Async Disagg + CUDA Graph"]
    T8 --> W2T3["W2-T3: Visual-MoE INT8/W4A16 Parity Audit"]
    W2T1 --> W2T4["W2-T4: Single-Node 4xA100 Integration"]
    W2T2 --> W2T4
    W2T3 --> W2T4
    W2T4 --> W2T5["W2-T5: Final 6-Row 100-Prompt Ablation + Demos"]
```

| Stage / Task | Scope | Parallelism | Target GPUs | Est. Wall | Est. `A100-hrs` | Status |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Stage 0 (`W1-T1`)** | Bringup, `sm_80` patch, NCCL fix, 4-stage baseline profile (`Job 62821294`) | Sequential | 8 (2n) | 0.5 hr | **~6** *(actual)* | **DONE** |
| **Stage 0.5** | Stage 1 (`fla` + `null_emb` cache) + Stage 4 (eager + 4/8-GPU `turbo_vae`) + parity audit (`Job 62823790`) | Sequential | 8 (2n) | 0.08 hr | **~0.6** *(actual)* | **DONE** |
| **W1-T2** | 100-prompt stratified reference + eval harness (16-dim VBench, LPIPS, ImageBind, SyncNet, FAD) | Parallel (10 shards) | 80 (20n) | 0.4 hr | **~32** | Pending |
| **W1-T3** | Training-free baseline (`TeaCache` + Late-CFG Drop, 100 prompts) | Parallel w/ T2/T4/T5 | 80 (20n) | 0.2 hr | **~16** | Pending |
| **W1-T4** | Self-generate `3,500–4,000` Teacher CFG-guided latent trajectories (skip VAE decode!) | Parallel (25–30 shards) | 200–240 | 3.5–5 hrs | **~900–1,100** | Pending |
| **W1-T5** | Zero-shot Audio-Preserving 3D Sparse Mask sweep (Base + Refiner, 50%–85%) | Parallel w/ T2/T3/T4 | 64 (16n) | 0.75 hr | **~48** | Pending |
| **W1-T6** | Base `ODE + CFG=1` High-Rank Phased LoRA Warm-Start (`6–8` steps, ~2K steps) | Seq (after T4) // T7 | 32 (8n) | 4–5 hrs | **~140–160** | Pending |
| **W1-T7** | 1080p Refiner `1–2` step `CFG=1` LoRA Distillation (`DP=8`) | Parallel w/ T6 | 8 (2n) | 2–3 hrs | **~20–25** | Pending |
| **W1-T8** | Week-1 100-prompt eval gate (Warm-Start Base + Distilled Refiner) | Sequential gate | 40 (10n) | 0.4 hr | **~16** | Pending |
| **W2-T1** | Joint Sparse-Aware Phased-DMD2 + AV-Sync Sweep (4 parallel runs) | Seq (after T5/T8) // T2/T3 | 128 (32n) | 6–8 hrs | **~750–1,000** | Pending |
| **W2-T2** | 4-Stage async offload + fixed-shape CUDA Graphs (single-node `4× A100-80GB`) | Parallel w/ T1/T3 | 4–8 (1–2n) | 2 hrs | **~12–16** | Pending |
| **W2-T3** | Visual-MoE `W8A8 INT8` / `W4A16 Marlin` layer-wise parity audit (`<0.3%` gate) | Parallel w/ T1/T2 | 16 (4n) | 1.5–2 hrs | **~24–32** | Pending |
| **W2-T4** | Single-node `4× A100-80GB` F1 full-stack integration + throughput bench | Sequential merge | 4–16 | 2 hrs | **~16–24** | Pending |
| **W2-T5** | Final 6-row 100-prompt ablation matrix + blind preference + split-screen stereo demos | Sequential final | 48 (12n) | 1 hr | **~48–60** | Pending |

*(Notice: fixing Stage 1 + skipping Stage 4 VAE during `W1-T4` latent generation cuts `W1-T4` cost by ~35%, saving ~400–500 A100-hrs immediately!)*

---

## 5. Verified Systems Engineering Ledger

| Problem | Root Cause | Solution | Verified Impact |
| :--- | :--- | :--- | :--- |
| **Hopper-only FA3 & MagiAttention on `sm_80`** | `magi2_preview` calls `flash_attn_3_cuda.fwd`; `magi2_refiner` falls back to $O(N \cdot B)$ Python loop | [sm80_patch.py](../scripts/nersc/sm80_patch.py): `fa2_varlen_func_with_sink` + O($M^2$) `flex_attention` `BlockMask` (`MAGI2_DISABLE_MAGI_COMPILE=1` on Refiner) | **0 / 2,528,100** mask mismatches; steady `5.83 s/step` Base, `21.05 s/step` Refiner |
| **Perlmutter 251 GiB Host-RAM OOM** | Stock simultaneous rank loading peaks ~376 GB on Node 0 | `MAGI2_LOW_HOST_RAM=1` staggered load + deferred lazy Refiner load + `untyped_storage().resize_(0)` free in [profile_wrapper.py](../scripts/nersc/profile_wrapper.py) | Peak host HWM **`88.0 GB`**, `>133 GB` free throughout full 4-stage run |
| **Cross-node Slingshot NCCL hang** | `NCCL_SOCKET_IFNAME=hsn` matched public `hsn0:chn` alias alongside `NCCL_NET_GDR_LEVEL=PHB` | Strict `NCCL_SOCKET_IFNAME=hsn0` + `NCCL_NET_GDR_LEVEL=0` + `--nccl-cu13` + `/dev/cxi*` + `LD_LIBRARY_PATH` restoration | 2-node 8-GPU `broadcast` + `all_reduce` passes in **`0.348 s`** |
| **Stage 1 `Qwen3.5-27B` 198.7 s stall** | Container missing `fla` → pure-PyTorch GatedDeltaNet + redundant `roundtrip` static `null_emb` (`96.55 s`) | `fla 0.6.1` overlay venv + explicit binding + disk-cached `null_emb` in [stage14_fast_patch.py](../f1/patches/stage14_fast_patch.py) (`Job 62823790`) | **`0.382 s`** warm prompt (`4.05×` pure compute) + **`0.0056 s`** cached `null_emb` (**`512×` vs `198.7 s`**), `cos_mean = 0.999252` |
| **Stage 4 `turbo_vae` 592 s cold / 152 s warm** | `@magi_compile` spent `~440 s` compiling AND ran `6.5×` slower than cuDNN (`144 s` vs `22.15 s`); rank 0 decoded all 9 independent windows serially | Eager cuDNN + bit-exact 4/8-GPU temporal chunk parallelism in [stage14_fast_patch.py](../f1/patches/stage14_fast_patch.py) (`Job 62823790`) | **1-GPU eager `22.15 s`**, **4-GPU `7.01 s` (`20.5×`)**, **8-GPU `4.57 s` (`31.5×` active / `127.8×` cold)**, **BIT-EXACT `max_uint8_diff = 0`** |

