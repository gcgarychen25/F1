# F1 Master Plan — Few-Step Sparse-Aware Distillation & Single-Node Serving for 114B MoE Audio-Video Flow Matching

**Status:** **`696` GPU NODE-HRS AVAILABLE & READY TO SCALE** (`2026-12-10` — **Stage 0 (`62821294`), Stage 0.5 (`62823790`), `W1-T4a` 11-Clip 50-vs-100 Audit, `W1-T6` Smoke (`62853449`), `W1-T5b` Chunked `torch._grouped_mm` MoE Backward (`62884888`), `W1-T5` Sparse/Refiner Sweep (`62853812`), `W1-T3` TeaCache+Late-CFG (`62860834`), Full 4-Arm `f1_eval16` Scaling (`62867984, 62874259, 62878884`), `W1-T4` `16`-Trace Pilot (`62891475`), AND Full 4-Stage End-to-End Pipeline Gate (`Jobs 62898048, 62898420, 62898597`) COMPLETE; HPC safety armor + rich multi-knot community-grade `W1-T4` trajectory/velocity capture + `16`-shard launcher + post-distillation `W2-T6` Flow-GRPO RL stage locked; `243–359` remaining Tier 2 node-hrs → `337–453` node-hrs headroom**)  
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

## 2. Empirically Measured Unit Costs (`Jobs 62821294, 62823790, 62884888, 62898048, 62898420, 62898597`, `A100-SXM4-80GB`)

> **Critical Recalibration vs. Pre-Profiling Plan:** The initial pre-profiling plan assumed `MAGI-2-preview` ran `40–50` Base steps in `~3 min` (`~0.40 A100-hrs/clip`). Live profiling proved `MAGI-2-preview` defaults to **`100` Base steps × `2` CFG (`5.829 s/step` = `9.72 min`) + `5` Refiner steps × `2` CFG (`21.05 s/step` = `1.76 min`)**, making a full Fair-Baseline clip **`~11.5 min` (`1.53 A100-hrs/clip`, `3.8×` higher than initially estimated)** and revealing Refiner's `45.94 GB` inference VRAM peak at `cp=8`. All four F1 distillation & inference stages (`W1-T6`, `W2-T1`, `W1-T7`, and distilled `8×1 + 1×1` inference) have now been **verified live on 8× A100-80GB (`Jobs 62898048, 62898420, 62898597`)**; every GPU-hour estimate below is strictly derived from live-measured receipts.

| Measured Component / Operation | Hardware | Measured Warm Wall | Measured Cost (`A100-hrs`) | Measured Peak VRAM | Source Job |
| :--- | :---: | :---: | :---: | :---: | :---: |
| *Per-job cold startup + Step-1 JIT* | `8× A100` (2n) | *`~410 s` (`6.8 min`)* | *`~0.91` / job launch* | `51.53 GB` | `62821294` |
| **Stage 1: `Qwen3.5-27B` (`fla` + cached `null`)** | `1× A100` | **`0.15–0.39 s`** *(was `198.70 s`)* | `~0.0001` / prompt (`~0.42` / 10K batch) | `52.50 GB` | `62823790, 62890283` |
| **Stage 2: Base DiT (`100×2 = 200` passes)** | `8× A100` (2n) | **`582.9 s` (`9.72 min`)** (`2.91 s/pass`) | **`1.295 / clip`** | `52.52 GB` | `62821294` |
| **Stage 3: 1080p Refiner (`5×2 = 10` passes)** | `8× A100` (2n) | **`105.3 s` (`1.76 min`)** (`10.53 s/pass`) | **`0.234 / clip`** | `45.94 GB` | `62821294` |
| **Stage 4: `TurboVAED` + Audio + Mux** | `8× / 4× A100` | **`12.6 s` (8-GPU) / `15.0 s` (4-GPU)** *(was `592 s` cold / `152 s` warm)* | **`0.028 / clip`** (`8-GPU`) | `37.46 GB` | `62823790` |
| **Fair System Baseline (Post-Stage 0.5 Full Clip)** | `8× A100` (2n) | **`690.4 s` (`11.5 min`)** *(raw warm was `1,039 s`)* | **`1.53 / clip`** | `49.06 GB` | `62867984` (`N=16`) |
| **Zero-Training Dense Fast (`t3_dense50_tc012_cfg750_rad111`)** | `8× A100` (2n) | **`324.9 s` (`5.4 min`)** (`233.4s` Base + `80.4s` Refiner) | **`0.72 / clip`** (`2.12×`) | `49.08 GB` | `62874259` (`N=16`) |
| **Zero-Training Sparse Fast (`f1_ap79_tc012_cfg750_rad111`)** | `8× A100` (2n) | **`284.9 s` (`4.7 min`)** (`193.4s` Base + `80.3s` Refiner) | **`0.63 / clip`** (`2.41×`) | `49.09 GB` | `62874259` (`N=16`) |
| **`W1-T4` Trace Gen (`50`-step `cfg350` Base + `(1,1,1)` Refiner latent)** | `8× A100` (2n) | **`278.2 s`** Base + **`82.6 s`** Refiner (`0.02 s` async write) | **`0.618`** Base / **`+0.183`** Refiner | `51.20 GB` | **`62891475` (LIVE!)** |
| **`W1-T6` Base ODE Step (`r=128`, `CHUNK_E=32`, `OffloadedAdamW`)** | `8× A100` (2n) | **`18.00–20.49 s`** (Dense) / **`17.07–17.29 s`** (**`AP79`**, faster!) | **`~0.041` / microbatch** | **`69.77 GB`** | **`62898048` (LIVE!)** |
| **`W2-T1` Atlas DMD2 + Critic GAN (`5:1`, `AP79`, `early_exit=30`)** | `8× A100` (2n) | **`45.18–59.42 s`** Critic-only (`52.6 s` mean) / **`79.15–95.36 s`** Student+Adv VJP (`87.3 s` mean; **`59.5 s` weighted `5:1` avg**) | **`~0.132` / microbatch** (`5:1` avg) | **`65.50 GB` (Critic) / `66.04–69.76 GB` (Student)** | **`62898420` (LIVE!)** |
| **`W1-T7` Direct `1`-Step `CFG=1` `(1,1,1)` Refiner (`16K` chunked MLP)** | `8× A100` (2n) | **`49.05–50.87 s`** warm (`50.2 s` mean, `514K` tok, `cp=8`) | **`~0.112` / microbatch** | **`67.19–67.68 GB`** (`12 GB` free) | **`62898597` (LIVE!)** |
| **F1 Distilled Clip (`8×1` `AP79` Base + `1×1` Merged `(1,1,1)` Refiner)** | `8× / 4× A100` | **`~42 s` warm (`8-GPU`)** *(live `62898597`: `51.8s` cold/`~20s` warm Base + `117.7s` cold/`~8.3s` warm Refiner + `5.67s` VAE + `7.56s` mux)* / `~45–55 s` (`4-GPU` est.) | **`~0.093`** (`8-GPU`) / **`~0.050–0.061`** (`4-GPU` est.) | **`51.12 GB`** (Base) | **`62898597` (LIVE MP4!)** |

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
  - Stage 1 (`Qwen3.5-27B`): `fla 0.6.1` Triton GatedDeltaNet + `skip_layer`-keyed disk-cached `null_emb` → **`198.70 s → 0.15–0.39 s`** (`cos_mean = 0.999252`). Live batch pre-encoding (`Job 62890283`) encoded `1,000` prompts in `227.8 s` (`10,000` prompts take `~25 min` on 1 GPU = `0.42 A100-hrs`).
  - Stage 4 (`TurboVAED`): Bypassed `@magi_compile` (`440 s` cold JIT + `6.5×` slower kernel) + bit-exact 4/8-GPU temporal chunk decode across 9 independent windows → **`583.97 s cold / 144 s active → 4.57 s (8-GPU) / 7.01 s (4-GPU)`** (**`max_uint8_diff = 0`** across all `1.56B` RGB bytes).
- **Pillar 1 — Shared-Base Dual-LoRA Phased Flow & `CFG=1` Distillation (Base `582.9 s → ~12–18 s`; Refiner `105.3 s → ~8–15 s`):**
  - Hold **1 frozen 114B MoE Base** in VRAM (`3×` training memory savings): `adapter = OFF` (Real Teacher), `LoRA_high` ($t \in [0.5, 1.0]$) + `LoRA_low` ($t \in [0.0, 0.5]$) (`r = 128–256` on Attention + MoE FFN + Dual Time-Embedders + Router Gates), and `LoRA_critic` (`r = 128`).
  - **Stage A (`W1-T6`, Lean Offline Warm-Start on `400` `W1-T4` traces):**
    $$\mathcal{L}_{\text{warm}} = \mathbb{E}_{t, x_1, c}\Big[\|\hat{v}_{\text{student}}(x_t, t, c) - v_{\text{teacher, mid}}\|_2^2 + \lambda_{\text{aud}}\|\hat{v}_{\text{aud}}^{\text{student}} - v_{\text{aud}}^{\text{teacher, mid}}\|_2^2\Big]$$
    with exact Teacher ODE midpoint supervision (`mid_t ≈ 0.488`), **Atlas-style explicit pure-noise supervision (`p(t=1.0) = 0.15`)**, and a `70%` Dense → `30%` `sparse_ap_79pct` curriculum (`600` steps).
  - **Stage B (`W2-T1`, Atlas-Upgraded Online Sparse-Aware Phased-DMD2 + Zero-VRAM Critic GAN Head):**
    $$\mathcal{L}_G = \mathcal{L}_{\text{DMD2}} + \lambda_{\text{adv}}\mathcal{L}_{\text{adv}}, \quad \mathcal{L}_{\text{Critic}} = \mathcal{L}_{\text{denoise}} + 0.01\,\mathcal{L}_{\text{disc}} \quad (\lambda_{\text{adv}} = 0.003)$$
    Drawing prompts online from **`10,000` disjoint curated prompts (`f1_train10k.json`)**, using a **zero-backbone-overhead multi-layer Video+Audio GAN head** attached to Critic layers `(14, 22, 30)` (mean-pooled video & audio tokens + parameter-free LayerNorm + zero-init linear logit) comparing `400` real `W1-T4` Teacher latents against Student 8-step consistency-jump rollouts, trained with **`3:1`–`5:1` Critic:Student cadence, `Adam(β1=0, β2=0.999)`, asymmetric LRs (`critic_lr < student_lr`), and no Student EMA** (World Labs Atlas App. B.5).
  - **1080p Refiner (`W1-T7`, video-only, `cp=8`):** Direct **`1`-step `CFG=1`** distillation (`5×2 → 1×1`, `~8.3 s` Refiner, motivated by Atlas Table G5) on `≥120` `(base_x0, refiner_mid_x, refiner_x0)` tuples with locked `(1,1,1)` 3D block-grid window — with a quality-first **`2`-step Refiner ablation (`~16.6 s`)** enabled automatically via `refiner_mid_video_latent` if 1:1 1080p crops at `W1-T8` show any coarseness.
- **Pillar 2 — Co-Trained Modality-Aware 3D Sparse Attention (`sm_80` `flex_attention` `BlockMask`):**
  - **Base DiT:** `75%–80%` Radial/Sliding-Tile visual sparsity + **100% dense audio (`250` tok), Audio↔Video cross-attention, and Frame-0 sinks**, co-trained in `W2-T1` (supporting both `8`-step and `10`-step quality ablations on the same `W1-T4` traces).
  - **1080p Refiner:** Tighter 3D block window radii on `514,080` video tokens, co-trained in `W1-T7`.
- **Pillar 3 — Single-Node `4× A100-80GB` Disaggregated Serving (`W2-T2..T4`):**
  - Pinned-CPU async stage offloading (`TextEnc → Base → Refiner → 4-GPU TurboVAE`), intra-node NVLink only (zero Slingshot All-to-All), fixed-shape CUDA Graphs, and parity-gated (`<0.3%` VBench) visual-MoE quantization.
- **Pillar 4 — Post-Distillation Multi-Objective Flow-GRPO RL (`W2-T6`, General-Domain Quality & AV-Sync Polish):**
  - Once `W2-T1` compresses Base rollouts to `8×1` (`~20 s` + `<1.5 s` Base-res VAE decode), run `50–100` Flow-GRPO / DanceGRPO steps with SDE noise injection, optimizing a balanced multi-objective reward (**`CLIP-T2V` + `CLAP-T2A` + `Synchformer DeSync` + `SyncNet2 LSE-C` + motion/aesthetic anti-hack gate**, strictly KL-regularized to the `W2-T1` DMD2 reference LoRA so static-frame DINO hacking is impossible).

---

## 5. Master Task DAG & Empirically Calibrated Perlmutter Compute Ledger

```mermaid
flowchart LR
    T0["Stage 0 (DONE)<br/>W1-T1: Bringup + Profile<br/>(~6 A100-hrs)"] --> T05["Stage 0.5 (DONE)<br/>Stage 1: 0.39s | Stage 4: 4.57s<br/>(~0.6 A100-hrs)"]
    T05 --> T4a["W1-T4a (DONE)<br/>UniPC 50 vs 100 Gate<br/>(~16 A100-hrs)"]
    T05 --> T2["W1-T2 (DEV16 DONE)<br/>16-Prompt Fair Ref + Eval<br/>(+84 clips in W2-T5)"]
    T05 --> T3["W1-T3 (DEV16 DONE)<br/>TeaCache + cfg750 + rad111<br/>(324.9s = 2.12x Fair)"]
    T05 --> T5["W1-T5 (DONE)<br/>AP79 vs Naive79 + rad111<br/>(284.9s = 2.41x Fair)"]
    T05 --> T6s["W1-T6 Smoke (DONE)<br/>114B LoRA + DMD2 Verified<br/>(25.4s ODE / 70.1s DMD2)"]
    T6s --> T5b["W1-T5b (DONE — 62884888)<br/>Chunked grouped_mm MoE Bwd<br/>(17.9s ODE | 56.1s DMD2)"]
    T4a --> T4p["W1-T4 Pilot (DONE — 62891475)<br/>16 Traces + 4 Refiner Pairs<br/>(278s Base | 82.6s Refiner)"]
    T5b --> E2E["4-Stage E2E Gate (DONE — 62898048/420/597)<br/>T6 → W2T1 → T7 → 8x1+1x1 MP4<br/>(0.8 node-hrs | 6 real bugs fixed!)"]
    T4p --> E2E
    E2E --> T4["W1-T4 Scale (READY — 16 Shards, ~2.3h wall)<br/>+384 Rich Multi-Knot Base + >=120 Refiner + 10K Enc<br/>(~270 A100-hrs = 68 node-hrs | ~59 GB)"]
    T4 --> T6["W1-T6 Scale: Base ODE Warm-Start<br/>(600 steps, p(t=1)=0.15, multi-knot, AP79<br/>~25-50 A100-hrs = 6-12.5 node-hrs)"]
    T4 --> T7["W1-T7 Scale: 1-Step / 2-Step Refiner<br/>(cp=8, 16K MLP, 500 steps<br/>~56-112 A100-hrs = 14-28 node-hrs)"]
    T6 --> T8["W1-T8: Week-1 Eval Gate (1 vs 2 Ref, 8 vs 10 Base)<br/>(~15 A100-hrs)"]
    T7 --> T8
    T5 --> W2T1["W2-T1 Scale: 2-Arm Atlas DMD2 + GAN<br/>(8/10-step Dense vs AP79, 5:1, 10K prompts<br/>~265-530 A100-hrs = 66-133 node-hrs)"]
    T8 --> W2T1
    W2T1 --> W2T6["W2-T6: Post-Distill Flow-GRPO RL<br/>(AV-Sync + CLIP/CLAP + Motion + KL<br/>~100-160 A100-hrs = 25-40 node-hrs)"]
    T8 --> W2T2["W2-T2: Single-Node 4xA100 + Graph<br/>(~16-24 A100-hrs)"]
    T8 --> W2T3["W2-T3: Visual-MoE Quant Audit<br/>(~24-36 A100-hrs)"]
    W2T6 --> W2T4["W2-T4: Single-Node F1 Integration<br/>(~16-24 A100-hrs)"]
    W2T2 --> W2T4
    W2T3 --> W2T4
    W2T4 --> W2T5["W2-T5: Final 6-Row 100-Prompt Eval<br/>(+84 Fair Ref ~190-220 A100-hrs)"]
```

### Recommended Calibrated Execution Table (Live Full-Pipeline Verified — Fits `696` Available Node-Hrs with `337–453` Node-Hrs Headroom)

> [!IMPORTANT]
> **Full 4-Stage End-to-End Pipeline Gate PASSED (`Jobs 62898048, 62898420, 62898597`, Total Spend Only `0.8` GPU Node-Hrs) — `696` GPU Node-Hrs Available & Ready to Scale (HPC Safety + Rich Community Traces + Flow-GRPO RL):**
> 1. **All 4 Production Stages Verified Live on Real `W1-T4` Traces (`output/full-pipeline-test/`):**
>    - **Stage A (`W1-T6`, `62898048`):** `8/8` steps passed (`p(t=1.0)=0.15` hit on step 0, exact `mid_t`, Dense `18.0–20.5 s` → **`AP79` `17.07–17.29 s/step`**, `69.77 GB`); saved `4.1 GB` adapter w/ all 8 EP router slices.
>    - **Stage B (`W2-T1`, `62898420`):** `6/6` steps passed (`5:1` cadence, `Adam(β1=0)`, layer-30 `early_exit=True`, `OffloadedAdamW`). Critic-only **`45.2–59.4 s`** (`65.50 GB`), Student+decoupled Video/Audio Adv VJP **`79.1–95.4 s`** (`66.04–69.76 GB`), zero-init Critic GAN converged cleanly (`logit_fake: 0.0 → -2.32`, `logit_real: 0.0 → +1.37`).
>    - **Stage C (`W1-T7`, `62898597`):** `6/6` steps passed (`514K` tok, `cp=8`, bit-exact 16K-token chunked MLP checkpointing), **`49.05–50.87 s/step`** warm (`67.19–67.68 GB`, `12 GB` free), clean MSE descent (`0.0846 → 0.0636` on `train_00000`, `0.0859 → 0.0759` on `train_00005`).
>    - **Stage D (Distilled `8×1 + 1×1` Inference, `62898597`):** Loaded `2,256` Base LoRA + `216` EP router keys + merged `150` Refiner LoRA layers → **`~42 s` warm E2E** (`~20 s` Base `51.12 GB` + `~8.3 s` Refiner + `5.67 s` 8-GPU `TurboVAED` + `7.56 s` mux), `ffprobe`-verified `1920×1088` `25 fps` `10.000 s` `44.1 kHz` stereo `.mp4`.
> 2. **Community-Grade Rich `W1-T4` Trajectory Capture (`traj_schema_version = 2`, `0.00 s` Extra GPU Time):** Each saved `*_latents.pt` now captures **~12 Base ODE states `x(t_k)`** (init noise + 10 interior knots spanning both uniform-`t` and step milestones + clean `x_0`), **11 exact CFG Teacher velocities `v_cfg(t_k)`** (including `t = 1.0`), **Refiner `(mid, x_0)` pairs** (unlocking both `1`-step and `2`-step Refiner distillation), and full HuggingFace-ready prompt/config metadata — total **`~59 GB`** at `--refiner-every-n 3` (or `~84 GB` for all `400` Refiner pairs, `<0.5%` of Perlmutter's `17.77 TiB` free `$PSCRATCH`). Completely independent of downstream Student step count (`4/6/8/10` Base, `1/2` Refiner).
> 3. **HPC Safety Armor Wired Before Scale Spend (`f1/training/hpc_safety.py`):** Both `train_base_distill.py` and `train_refiner_distill.py` enforce atomic rolling checkpoints (`ckpt_step<NNNNNN>.tmp` → fsync + `COMPLETE.json` → `os.replace`, `max_checkpoints=2`, EP-aware `OffloadedAdamW` resume with `--auto-resume`), distributed lockstep `WallClockGuard` (`SLURM_JOB_END_TIME` + `#SBATCH --signal=B:USR1@600`), Step-10 ETA recalibration, and divergence abort.
> 4. **Live-Calibrated Remaining Tier 2 Budget incl. Flow-GRPO RL (`243–359` GPU Node-Hrs):** Remaining Tier 2 budget totals **`~970–1,435 A100-hrs` (`243–359` GPU node-hrs)** (`218–319` distillation/eval + `25–40` `W2-T6` Flow-GRPO RL) — leaving **`337–453` node-hrs of headroom** inside our **`696` GPU node-hr** allocation!
> 5. **Parallel Execution Schedule (Start `W1-T4` Immediately, Refine Distillation & RL in Parallel):**
>    - **Immediate GPU Parallel Launch (`~2.3 hrs` wall):** (a) `preencode_train_slurm.sh` for `f1_train10k.json` (`1× A100`, `qos=regular`, `01:00:00`, `~25–30 min`) **in parallel with** (b) `16` parallel `2`-node (`8× A100`) `W1-T4` shards via `scripts/nersc/launch_w1_t4_shards.sh` (`25` prompts/shard, `04:30:00` wall, `gpu_regular` has no `MaxJobsPU` cap → `~2.3 hrs` wall clock!).
>    - **Parallel CPU/Code Engineering While `W1-T4` Runs (Zero GPU Wait):** (a) Upgrade Stage A `W1-T6` to support multi-knot piecewise ODE + `v_cfg(t_k)` supervision; (b) add `2`-step Refiner mode to `train_refiner_distill.py` using `refiner_mid_video_latent`; (c) implement `W2-T6` Flow-GRPO SDE rollout + composite AV-Sync/Visual reward scorer; (d) build `W2-T2` single-node `4× A100` async stage offloader.
>    - **Next GPU Waves:** `W1-T6 // W1-T7` → `W1-T8` (quality-first `8` vs `10` Base and `1` vs `2` Refiner gate) → `W2-T1 // W2-T2 // W2-T3` → `W2-T6` (Flow-GRPO RL) → `W2-T4 → W2-T5`.

| Stage / Task | Scope (Empirically Calibrated) | Parallelism | Target GPUs | Est. Wall | Calibrated `A100-hrs` | Status |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Stage 0 (`W1-T1`)** | Bringup, `sm_80` patch, NCCL fix, 4-stage baseline profile (`Job 62821294`) | Sequential | 8 (2n) | 0.5 hr | **`~6`** *(actual)* | **DONE** |
| **Stage 0.5** | Stage 1 (`fla` + `null_emb` cache) + Stage 4 (eager + 4/8-GPU `turbo_vae`) (`Job 62823790`) | Sequential | 8 (2n) | 0.08 hr | **`~0.6`** *(actual)* | **DONE** |
| **W1-T4a** | **GATE PASSED (Re-Verified on 11 Clips):** `FlowUniPC` **50-step vs 100-step** + Late-CFG parity probe (`f1_probe4`, 20 clips, `Jobs 62841648/62848011/62851075/62851598`) + expanded 7-clip `f1_eval16` visual/pixel-crop/spectrogram audit — **locked `50`-step `clean50_cfg350` Teacher** (`2×` cheaper `W1-T4`) & `cfg_drop_t=750` | Parallel w/ T2/T3/T5 | 8 (2n) | 2.0 hr | **`~16`** *(actual)* | **DONE** |
| **W1-T2** | Locked **100-prompt** public suite (`25 VBench + 25 VBench-2.0 + 50 VABench`) pre-encoded (`Job 62841389`, `12.93 s`); **`f1_eval16` (16-prompt dev slice) COMPLETE & SCORED (`Jobs 62867984, 62875991`)**; remaining 84 clips scheduled in `W2-T5` | Parallel shards | 8 (2n) | 2.4 hrs *(dev16)* | **`~20`** *(dev16 actual)* | **DEV16 DONE** |
| **W1-T3** | Training-free baseline (`TeaCache` + calibrated `shift=7.0` `cfg_drop_t=750`): `probe4` (`62860834, 62867950`) + **full `f1_eval16` (`62874259, 62878883`, `324.9 s` E2E = `2.12×` vs Fair, beats Fair on DINO/T2V/SyncNet2!)** | Sequential | 8 (2n) | 1.5 hrs *(dev16)* | **`~15`** *(actual)* | **DEV16 DONE** |
| **W1-T5** | Audio-Preserving vs Naive 3D Sparse Attention (`69%/79%/85%`) + Refiner `(1,1,1)` sweep: `probe4` (`62853812, 62861643`) + **full `f1_eval16` AP79 vs Naive79 (`62874259, 62878884, 62879376, 62882359`, `284.9 s` E2E = `2.41×` vs Fair, best DeSync `0.681 s`!)** | Sequential | 8 (2n) | 3.0 hrs | **`~24`** *(actual)* | **DONE** |
| **W1-T6 Smoke** | **GATE PASSED:** Live 8-GPU 114B Shared-Base Multi-LoRA (`r=128`, `376` modules, `4.13 GB` all 3 banks) ODE Warm-Start (`-76.0%` loss in 5 steps, `25.43 s/step`, `62.26 GB`) + full 3-model Phased-DMD2 (`70.15 s/step`, `70.68 GB`) (`Job 62853449`) | Sequential | 8 (2n) | 0.11 hr | **`~0.9`** *(actual)* | **DONE** |
| **W1-T5b** | **GATE PASSED (`Job 62884888`):** Chunked CUTLASS `torch._grouped_mm` in `_DifferentiableMHMoEFwd.backward` — warm bwd `21.81 s → 14.27 s` (`1.53×`), ODE `25.43 s → 17.91 s` (`1.42×`, `65.22 GB`), DMD2 `70.15 s → 56.05 s` (`1.25×`, `73.58 GB`), exact loss parity (`0.2405` vs `0.2404`) | Sequential | 8 (2n) | 0.1 hr | **`~2`** *(actual)* | **DONE** |
| **Full-Pipeline E2E Gate** | **GATE PASSED (`Jobs 62898048, 62898420, 62898597`):** Real 4-stage end-to-end chain (`W1-T6` 8 steps → `W2-T1` 6 steps w/ Critic GAN + `AP79` → `W1-T7` 6 steps 1080p Refiner → Distilled `8×1 + 1×1` `1080p` stereo `.mp4`) on real `W1-T4` pilot traces; caught & fixed 6 production bugs (`~42 s` warm E2E verified!) | Sequential | 8 (2n) | 0.4 hr *(incl. iters)* | **`~3.2`** *(actual = `0.8` node-hrs)* | **DONE** |
| **W1-T4** | Pre-encode `f1_train10k.json` (`0.42` hrs) + self-generate remaining **`384` `50`-step `clean50_cfg350` Rich Multi-Knot Base traces (`12` `x(t)` + `11` `v_cfg(t)` knots + metadata) + `~130` Refiner `(mid, x_0)` pairs** (`--refiner-every-n 3`, `~59 GB` total; `16` pilot banked `Job 62891475`, `278.2 s` Base + `82.6 s` Refiner, `0.00 s` extra GPU cost for knots) | Parallel (**16 shards** via `launch_w1_t4_shards.sh`) | 128 (32n) | **~2.3 hrs** *(4.5h wall)* | **`~270`** *(remaining)* | **PILOT16 DONE — READY TO SCALE** |
| **W1-T6** | Lean Base `ODE + CFG=1` Phased LoRA Warm-Start (**`600` steps**, multi-knot + `mid_t`, **`p(t=1.0)=0.15`**, `70%` Dense → `30%` `AP79`, **live `18.4 s/step`** avg, `69.8 GB`, rolling ckpt + `WallClockGuard`) — `batch=1` (`8× A100`) or `batch=2` (`DP=2` / `grad_accum=2`) | Seq (after T4) // T7 | 8–16 (2–4n) | 3.1 hrs *(4.5h wall)* | **`~25–50`** *(`6–12.5` node-hrs)* | **VERIFIED — READY TO SCALE** |
| **W1-T7** | 1080p Refiner **Direct `1`-step (w/ `2`-step fallback)** `CFG=1` LoRA Distillation (**locked `(1,1,1)`**, `≥120` `(base, mid, x0)` tuples, `cp=8`, `16K` chunked MLP, `500` steps @ **live `50.2 s/step`**, `67.7 GB`, rolling ckpt + `WallClockGuard`) | Parallel w/ T6 | 8–16 (2–4n) | 7.0 hrs *(8.5h wall)* | **`~56–112`** *(`14–28` node-hrs)* | **VERIFIED — READY TO SCALE** |
| **W1-T8** | Week-1 eval gate (`f1_eval16`: quality-first `8` vs `10`-step Base and `1` vs `2`-step Refiner 1:1 crop gate, `~42 s/clip`) | Sequential gate | 16–32 | 0.5 hr | **`~15`** | Pending |
| **W2-T1** | Focused `2`-Arm **Atlas Phased-DMD2 + Zero-VRAM Critic Video+Audio GAN Head** (**`8`/`10`-step Dense vs `AP79`**, `5:1` Critic:Student @ **live `59.5 s/step` avg**, `Adam(β1=0)`, `10,000` online prompts `f1_train10k.json`, `65.5–69.8 GB`, auto-resume chaining) — `1,000–2,000` steps/arm | Seq (after T8) // T2/T3 | 16–32 (4–8n) | 16–33 hrs | **`~265–530`** *(`66–133` node-hrs)* | **VERIFIED — READY TO SCALE** |
| **W2-T6** | **Post-Distillation Multi-Objective Flow-GRPO / DanceGRPO RL:** Fast `8×1` SDE rollouts (`~20 s` Base + `<1.5 s` Base-res VAE decode), composite reward (`CLIP-T2V` + `CLAP-T2A` + `Synchformer DeSync` + `SyncNet2 LSE-C` + motion anti-hack gate + KL anchor to `W2-T1` LoRA, `50–100` GRPO steps) | Seq (after W2-T1) // T2/T3 | 16–32 (4–8n) | 3–6 hrs | **`~100–160`** *(`25–40` node-hrs)* | **NEW — DESIGN PARALLEL W/ T4** |
| **W2-T2** | 4-Stage async offload + fixed-shape CUDA Graphs on single-node `4× A100-80GB` | Parallel w/ T1/T6 | 4–8 (1–2n) | 2.5 hrs | **`~16–24`** | Pending |
| **W2-T3** | Visual-MoE `W8A8 INT8` / `W4A16 Marlin` parity audit (`4` configs × `f1_eval16`, `<0.3%` VBench gate) | Parallel w/ T1/T2 | 16 (4n) | 1.5–2 hrs | **`~24–36`** | Pending |
| **W2-T4** | Single-node `4× A100-80GB` F1 full-stack integration + throughput bench | Sequential merge | 4–16 | 2 hrs | **`~16–24`** | Pending |
| **W2-T5** | Final 6-row `100`-prompt ablation (complete remaining `84` `W1-T2` Fair Baseline clips `~130` hrs + distilled + RL F1 rows + `W1-T3` + split-screen stereo demos) | Sequential final | 48 (12n) | 2.5–3 hrs | **`~190–220`** | Pending |

---

### Compute Budget Tiers & Allocation Headroom

> [!IMPORTANT]
> **Compute Budget & Scale Readiness (`2026-12-10`):** **`696` GPU node-hrs are available & ready to scale**, with full HPC safety armor, rich multi-knot community-grade `W1-T4` trace capture (`16` parallel shards → `~2.3 hrs` wall, `~59 GB` on `17.77 TiB` free `$PSCRATCH`), and the new **`W2-T6` Flow-GRPO RL** stage. The **entire remaining Tier 2 F1 roadmap (including `W2-T6` RL + final 100-prompt evaluation) fits cleanly in `243–359` GPU node-hrs (`~970–1,435` A100-hrs)** — leaving **`337–453` node-hrs** of comfortable headroom inside `696` GPU node-hrs!

| Budget Tier | `W1-T4` Trace Plan (Remaining) | `W1-T6 / T7 / W2-T1 / W2-T6 RL` Live-Calibrated Plan | Remaining `A100-hrs` | **Remaining Node-Hrs (`÷4`)** | Fits `696` Avail Node-Hrs? |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Tier 1 — Maximum** | `984` rich traces + `330` Refiner (`~680` hrs) | `W1-T6` `DP=4` (`~98`) + `W1-T7` `DP=2` (`~112`) + `4` DMD2 runs (`~1,060`) + `W2-T6` RL (`~160`) | `~2,360–2,660` | `~590–665` node-hrs | Yes (`+31–106` buf) |
| **Tier 2 — Recommended *(Plan Above + RL)*** | `384` rich traces + `~130` Refiner + `10K` enc (`~270` hrs) | `W1-T6` (`25–50`) + `W1-T7` (`56–112`) + `2` DMD2 arms (`265–530`) + **`W2-T6` RL (`100–160`)** | **`~970–1,435`** | **`~243–359` node-hrs** | **YES (`+337–453` buf)** |
| **Tier 3 — Ultra-Lean *(Backup)*** | `184` rich traces + `60` Refiner + `50`-prompt final (`~130` hrs) | `W1-T6` `batch=1` (`~25`) + `W1-T7` `300` steps (`~34`) + `2` DMD2 arms × `750` steps (`~199`) + RL (`~80`) | **`~630–720`** | **`~158–180` node-hrs** | **YES (`+516–538` buf)** |

---

## 6. Verified Systems Engineering Ledger

| Problem | Root Cause | Solution | Verified Impact |
| :--- | :--- | :--- | :--- |
| **Hopper-only FA3 & MagiAttention on `sm_80`** | `magi2_preview` calls `flash_attn_3_cuda.fwd`; `magi2_refiner` falls back to $O(N \cdot B)$ Python loop | [sm80_patch.py](../scripts/nersc/sm80_patch.py): `fa2_varlen_func_with_sink` + O($M^2$) `flex_attention` `BlockMask` (`MAGI2_DISABLE_MAGI_COMPILE=1` on Refiner) | **0 / 2,528,100** mask mismatches; steady `5.829 s/step` Base, `21.05 s/step` Refiner |
| **Perlmutter 251 GiB Host-RAM OOM** | Stock simultaneous rank loading peaks ~376 GB on Node 0 | `MAGI2_LOW_HOST_RAM=1` staggered load + deferred lazy Refiner load + `untyped_storage().resize_(0)` free in [profile_wrapper.py](../scripts/nersc/profile_wrapper.py) | Peak host HWM **`88.0 GB`**, `>133 GB` free throughout full 4-stage run |
| **Cross-node Slingshot NCCL hang** | `NCCL_SOCKET_IFNAME=hsn` matched public `hsn0:chn` alias alongside `NCCL_NET_GDR_LEVEL=PHB` | Strict `NCCL_SOCKET_IFNAME=hsn0` + `NCCL_NET_GDR_LEVEL=0` + `--nccl-cu13` + `/dev/cxi*` + `LD_LIBRARY_PATH` restoration | 2-node 8-GPU `broadcast` + `all_reduce` passes in **`0.348 s`** |
| **Stage 1 `Qwen3.5-27B` `198.7 s` stall** | Container missing `fla` → pure-PyTorch GatedDeltaNet + redundant `roundtrip` static `null_emb` (`96.55 s`) | `fla 0.6.1` overlay venv + explicit binding + `skip_layer`-keyed disk-cached `null_emb` in [stage14_fast_patch.py](../f1/patches/stage14_fast_patch.py) (`Job 62823790`) | **`0.382 s`** warm prompt (`4.05×` pure compute) + **`0.0056 s`** cached `null_emb` (**`512×` vs `198.7 s`**), `cos_mean = 0.999252` |
| **Stage 4 `turbo_vae` `592 s` cold / `152 s` warm** | `@magi_compile` spent `~440 s` compiling AND ran `6.5×` slower than cuDNN (`144 s` vs `22.15 s`); rank 0 decoded all 9 independent windows serially | Eager cuDNN + bit-exact 4/8-GPU temporal chunk parallelism in [stage14_fast_patch.py](../f1/patches/stage14_fast_patch.py) (`Job 62823790`) | **1-GPU eager `22.15 s`**, **4-GPU `7.01 s` (`20.5×`)**, **8-GPU `4.57 s` (`31.5×` active / `127.8×` cold)**, **BIT-EXACT `max_uint8_diff = 0`** |
| **Refiner `514K`-token VRAM ceiling** | `1088×1920 × 63f` Refiner inference peaked at `45.94 GB` alloc / `57.65 GB` res even at `cp=8` | Updated `W1-T7` Refiner distillation spec from single-GPU `DP=8` to `cp=8` (`DP=2..4`) with `grad_ckpt`; also verified `(1,1,1)` Refiner radius cuts warm Refiner `104.8 s → 80.3 s` (`1.31×`) at `33.98 dB` PSNR (`0.0268` LPIPS) | Eliminates guaranteed Day-1 OOM and gives immediate free `1.31×` Refiner speedup |
| **114B MoE `EP=8` autograd deadlock, DMD2 VRAM spike & 512-expert Python bwd loop** | `CoreMultiHeadMoE` pads `12 → 16` heads so ranks `6,7` had `has_real_moe_heads=False` and skipped `ep_dispatch.backward()`; simultaneous Student+Critic graphs hit `74.4 GB`; 512-expert Python backward loop cost `21.81 s/bwd` while unchunked `grouped_mm` OOM'd at `~85 GB` across `~696K` EP tokens | [shared_base_lora.py](../f1/training/shared_base_lora.py): `out = x_heads * 0.0` autograd lockstep + sequential Critic-then-Student DMD2 ordering + **`W1-T5b` chunked (`CHUNK_E=64`) CUTLASS `torch._grouped_mm` MoE backward** (`Jobs 62853449, 62884888`) | `752/752` LoRA tensors active, exact loss parity (`0.2405` vs `0.2404`); warm bwd **`21.81 s → 14.27 s` (`1.53×`)**, ODE **`25.43 s → 17.91 s` (`1.42×`, `65.22 GB`)**, full 3-model DMD2 **`70.15 s → 56.05 s` (`1.25×`, `73.58 GB`)** |
| **`flex_attention` per-prompt Triton recompile storm** | Varying prompt text lengths & `cond`/`uncond` lengths changed `S_b` and `mask_mod` freevars, risking `60–90 s` recompiles and Dynamo cache limit crashes | [sparse_attn_patch.py](../f1/patches/sparse_attn_patch.py): static `2048`-token bucket padding + persistent 1-element GPU `_VALID_LEN_BUFS` tensor + `full_mat` on interior Audio+Text blocks | **Zero recompiles** across 16 prompts & 3 sparsity presets; `sparse_ap_79pct` runs **`193.4 s`** warm Base (`2.97×` vs Fair) — `5.5 s/clip` faster than `naive_video`! |
| **Offline VABench Synchformer + SyncNet2 on `transformers 5.5` / no `torchaudio`** | Container lacks `torchaudio`, `transformers 5.5` removed legacy AST pruning helpers, and SyncNet2 needed `sfd_face.pth` | [av_sync_public.py](../f1/eval/av_sync_public.py): librosa/soundfile `torchaudio` shim + `transformers` compat shim + isolated `eval_venv` + cached `sfd_face.pth` & `buffalo_l` | Full offline official `VBench`, `VBench-2.0`, `VABench CLAP`, `Synchformer DeSync`, and `SyncNet2 LSE-C/LSE-D` scoring running cleanly on Perlmutter `gpu_debug` |
| **Full-Pipeline Stage A: `ModelInput.t`, EP Router Checkpoints & Variable-Length `UlyssesScheduler` Backward** | `train_base_distill.py` passed `t * 1000` instead of `[0, 1]`; EP-sharded `f1_router_lora` wasn't gathered across ranks; `_DiffUlyssesUndispatch.backward` mutated global `sched._cp_split_sizes` on prompt-length shifts (`7230 → 7254`) | [shared_base_lora.py](../f1/training/shared_base_lora.py) + [train_base_distill.py](../f1/training/train_base_distill.py): normalized `t_norm`, `save/load_adapters_distributed()`, stateless `ctx.cp_split_sizes` `scatter/gather`, `TORCH_DISABLE_ADDR2LINE=1` (`ce13e5e, 3f8816e`) | `W1-T6` passed `8/8` steps cleanly (`18.0–20.5 s` Dense → **`17.07–17.29 s` `AP79`**, `69.77 GB`), `2,256 + 216` router keys reloaded with `0` unexpected |
| **Full-Pipeline Stage B: `CriticMultiLayerGANHead` 2D mHC, 114B `nn.Module` Child Leak & `15 GB` OOM** | Real MAGI-2 flattens 4 mHC streams into `[S, 12288]`; storing `self._block_ref = block` inside `nn.Module` registered 114B `model.block` as a submodule (unfreezing weights & breaking `_sync_grads` with `65536 vs 0` byte EP router grads); full Critic real pass OOM'd at `77.2 GB` | [shared_base_lora.py](../f1/training/shared_base_lora.py) + [train_base_distill.py](../f1/training/train_base_distill.py): 2D stream reshape, non-module `self._block_ref_holder` + `param_numel` assert, layer-30 `early_exit=True`, `OffloadedAdamW` (`0.0 GB` GPU opt state), `CHUNK_E=32` (`ad45d23, fbf10cd, 46b75d1`) | `W2-T1` passed `6/6` steps (`5:1`, `AP79`) at **`65.50 GB` (Critic) / `66.04–69.76 GB` (Student+Adv VJP)**, `logit_fake: 0 → -2.32`, `logit_real: 0 → +1.37` |
| **Full-Pipeline Stages C & D: 1080p Refiner `MLP.swiglu7` `21 GiB` Backward OOM & Merged `1×1` Serving** | At `514,080` tokens (`64,260`/rank), unchunked FP32 `swiglu7` recomputation peaked at `78.8 GB` OOM while Attention activations were live; `flex_attention` backward needed `compute_q_blocks=True` & Dynamo `cache_size_limit=256` | [refiner_lora.py](../f1/training/refiner_lora.py) + [train_refiner_distill.py](../f1/training/train_refiner_distill.py) + [sm80_patch.py](../scripts/nersc/sm80_patch.py) + [run_f1_batch.py](../scripts/nersc/run_f1_batch.py): bit-exact `16K`-token chunked MLP (`_SliceModalityDispatcher`), `include_critic=False`, `OffloadedAdamW`, zero-overhead `merge_refiner_lora_into_model()` (`ce13e5e, 2c47377, b9be7cf`) | `W1-T7` passed `6/6` steps at **`49.05–50.87 s/step`** (`67.19–67.68 GB`, `12 GB` free) + Stage D generated `ffprobe`-verified `1080p` stereo `.mp4` (`~42 s` warm E2E) |

