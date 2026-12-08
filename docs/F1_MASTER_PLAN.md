# F1 Master Plan — Few-Step Sparse-Aware Distillation & Single-Node Serving for 114B MoE Audio-Video Flow Matching

**Status:** ACTIVE SINGLE SOURCE OF TRUTH (`2026-12-08 EST` — **Stage 0 (`62821294`), Stage 0.5 (`62823790`), `W1-T4a` 5-Arm Parity Gate, 114B Shared-Base LoRA + Phased-DMD2 Live Smoke Gate (`62853449`), `W1-T5b` Chunked `torch._grouped_mm` MoE Backward (`62884888`), `W1-T5` Sparse/Refiner Sweep (`62853812`), `W1-T3` TeaCache+Late-CFG (`62860834`), and Full 4-Arm `f1_eval16` Public Benchmark Scaling (`62867984, 62874259, 62878884`) COMPLETE; `W1-T4` Scale Trace Gen & `W1-T6 / W1-T7 / W2-T1` Distillation NEXT**)  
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
| **Fair System Baseline (Post-Stage 0.5 Full Clip)** | `8× A100` (2n) | **`~690 s` (`11.5 min`)** *(raw warm was `1,039 s`)* | **`1.53 / clip`** | `49.06 GB` | `62867984` (`N=16`) |
| **Zero-Training Dense Fast (`t3_dense50_tc012_cfg750_rad111`)** | `8× A100` (2n) | **`324.9 s` (`5.4 min`)** (`233.4s` Base + `80.4s` Refiner) | **`0.72 / clip`** (`2.12×`) | `49.08 GB` | `62874259` (`N=16`) |
| **Zero-Training Sparse Fast (`f1_ap79_tc012_cfg750_rad111`)** | `8× A100` (2n) | **`284.9 s` (`4.7 min`)** (`193.4s` Base + `80.3s` Refiner) | **`0.63 / clip`** (`2.41×`) | `49.09 GB` | `62874259` (`N=16`) |
| **Base DiT Training Step (MEASURED LIVE post-`W1-T5b`, `r=128`, `CHUNK_E=64` `grouped_mm`)** | `8× A100` (2n) | **`17.91 s`** best / `18.15 s` mean (`ODE` `fwd 3.38s + bwd 14.27s + opt 0.26s`, **`1.42×`** vs `25.43s`) / **`56.05 s`** (`1-rollout DMD2`, **`1.25×`** vs `70.15s`; `~70–76s` @ 8-step rollout) | **`0.040`** (`ODE`) / **`0.125`** (`1-roll DMD2`) / step | **`65.22 GB` (`ODE`) / `73.58 GB` (`DMD2`)** | **`62884888` (LIVE!)** |
| **Refiner Training Step (Est. w/ `grad_ckpt`, `cp=8`, `(1,1,1)`)** | `8× A100` (2n) | `~25 s` (`1` pass fwd+bwd on `514K` tok @ `(1,1,1)`) | `~0.056` / microbatch | `~65–74 GB` | Derived from `8.03 s/pass` |
| **Target F1 Distilled Clip (`8×1` AP79 Base + `1×1` `(1,1,1)` Refiner)** | `8× / 4× A100` | **`~38 s` (`8-GPU`) / `~42–50 s` (`4-GPU`)** (`0.4s` + `19.0s` + `8.0s` + `11–15s`) | **`~0.045–0.084 / clip`** | `<60 GB` | Projected from measured `2.38 s/pass` + `8.03 s/pass` |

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
  - **Stage A (`W1-T6`, Lean Offline Warm-Start on `400` `W1-T4` traces):**
    $$\mathcal{L}_{\text{warm}} = \mathbb{E}_{t, x_1, c}\Big[\|\hat{v}_{\text{student}}(x_t, t, c) - v_{\text{teacher, mid}}\|_2^2 + \lambda_{\text{aud}}\|\hat{v}_{\text{aud}}^{\text{student}} - v_{\text{aud}}^{\text{teacher, mid}}\|_2^2\Big]$$
    with exact Teacher ODE midpoint supervision (`mid_t ≈ 0.488`), **Atlas-style explicit pure-noise supervision (`p(t=1.0) = 0.15`)**, and a `70%` Dense → `30%` `sparse_ap_79pct` curriculum (`600` steps).
  - **Stage B (`W2-T1`, Atlas-Upgraded Online Sparse-Aware Phased-DMD2 + Zero-VRAM Critic GAN Head):**
    $$\mathcal{L}_G = \mathcal{L}_{\text{DMD2}} + \lambda_{\text{adv}}\mathcal{L}_{\text{adv}}, \quad \mathcal{L}_{\text{Critic}} = \mathcal{L}_{\text{denoise}} + 0.01\,\mathcal{L}_{\text{disc}} \quad (\lambda_{\text{adv}} = 0.003)$$
    Drawing prompts online from **`10,000` disjoint curated prompts (`f1_train10k.json`)**, using a **zero-backbone-overhead multi-layer Video+Audio GAN head** attached to Critic layers `(14, 22, 30)` (mean-pooled video & audio tokens + parameter-free LayerNorm + zero-init linear logit) comparing `400` real `W1-T4` Teacher latents against Student 8-step consistency-jump rollouts, trained with **`3:1`–`5:1` Critic:Student cadence, `Adam(β1=0, β2=0.999)`, asymmetric LRs (`critic_lr < student_lr`), and no Student EMA** (World Labs Atlas App. B.5).
  - **1080p Refiner (`W1-T7`, video-only, `cp=8`):** Direct **`1`-step `CFG=1`** distillation (`5×2 → 1×1`, `~8.0 s` Refiner, motivated by Atlas Table G5's 1-step tightly-conditioned modality finding) on `120` `(base_x0, refiner_x0)` pairs with locked `(1,1,1)` 3D block-grid window.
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
    T05 --> T4a["W1-T4a (DONE)<br/>UniPC 50 vs 100 Gate<br/>(~16 A100-hrs)"]
    T05 --> T2["W1-T2 (DEV16 DONE)<br/>16-Prompt Fair Ref + Eval<br/>(+84 clips w/ grant)"]
    T05 --> T3["W1-T3 (DEV16 DONE)<br/>TeaCache + cfg750 + rad111<br/>(324.9s = 2.12x Fair)"]
    T05 --> T5["W1-T5 (DONE)<br/>AP79 vs Naive79 + rad111<br/>(284.9s = 2.41x Fair)"]
    T05 --> T6s["W1-T6 Smoke (DONE)<br/>114B LoRA + DMD2 Verified<br/>(25.4s ODE / 70.1s DMD2)"]
    T6s --> T5b["W1-T5b (DONE — Job 62884888)<br/>Chunked torch._grouped_mm MoE Bwd<br/>(17.9s ODE 1.42x | 56.1s DMD2 1.25x)"]
    T4a --> T4["W1-T4 (PILOT16 DONE): Clean 50-Step Traces<br/>(400 Base + 120 Refiner ~270 hrs)"]
    T5b --> T6["W1-T6: Lean Base ODE Warm-Start<br/>(600 steps, p(t=1)=0.15, AP79 curric ~97 hrs)"]
    T4 --> T6
    T4 --> T7["W1-T7: Direct 1-Step Refiner (cp=8)<br/>(Locked (1,1,1) ~110-140 hrs)"]
    T6 --> T8["W1-T8: Week-1 Eval Gate<br/>(~15 A100-hrs)"]
    T7 --> T8
    T5 --> W2T1["W2-T1: Atlas Phased-DMD2 + Critic GAN (2-Arm)<br/>(8-step Dense vs AP79, 5:1, 10K prompts ~760-960 hrs)"]
    T8 --> W2T1
    T8 --> W2T2["W2-T2: Single-Node 4xA100 + Graph<br/>(~20 A100-hrs)"]
    T8 --> W2T3["W2-T3: Visual-MoE Quant Audit<br/>(~30 A100-hrs)"]
    W2T1 --> W2T4["W2-T4: Single-Node F1 Integration<br/>(~20 A100-hrs)"]
    W2T2 --> W2T4
    W2T3 --> W2T4
    W2T4 --> W2T5["W2-T5: Final 6-Row 100-Prompt Eval<br/>(+84 Fair Ref ~210 A100-hrs)"]
```

### Recommended Calibrated Execution Table (Atlas-Upgraded Empirical Recalibration — Fits `+600` Node-Hr Grant with `215–290` Node-Hrs Headroom)

> [!IMPORTANT]
> **5 Atlas-Upgraded Plan Updates Locked (`2026-12-08`, incorporating Overnight Data + World Labs Atlas Report App. B.1/B.5/C/G.2):**
> 1. **`W1-T5b` (`torch._grouped_mm` MoE Backward) COMPLETE & LIVE-VERIFIED (`Job 62884888`):** Chunked (`CHUNK_E=64`, `<2.9 GB` temp VRAM) CUTLASS `torch._grouped_mm` cut warm backward **`21.81 s → 14.27 s` (`1.53×`)**, ODE step **`25.43 s → 17.91 s` (`1.42×`, `65.22 GB`)**, and full 3-model DMD2 **`70.15 s → 56.05 s` (`1.25×`, `73.58 GB`)** with exact loss parity (`0.2405` vs `0.2404`).
> 2. **Atlas-Guided Right-Sizing of `W1-T4` (`400` Traces + `120` Refiner Pairs) & `W1-T6` (`600` Steps + `p(t=1.0)=0.15`):** Because F1 distills **bidirectional → bidirectional** (zero causal-attention shock, unlike CausVid/Self-Forcing), Atlas App. B.5 shows massive offline ODE trace generation is unnecessary once online DMD2+GAN runs on diverse prompts. Shrinking `W1-T4` (`800–1,000 → 400` curated disjoint traces + `120` Refiner `(1,1,1)` pairs, `16/400` already banked in `Job 62891475`) and `W1-T6` (`1,200 → 600` steps with exact `mid_t=0.488`, **`p(t=1.0)=0.15`** pure-noise supervision from Atlas Tab. H5, and `70%→30%` `AP79` curriculum) **saves `~110` GPU node-hrs** while supplying clean real Teacher latents for our Critic GAN head and `W1-T7` Refiner.
> 3. **Atlas Zero-VRAM Multi-Layer Video+Audio Critic GAN Head + `5:1` / `Adam(β1=0)` Recipe in `W2-T1`:** Hook Critic layers `(14, 22, 30)`, mean-pool video & audio tokens separately with parameter-free LayerNorm + zero-init linear logit (`λ_adv=0.003` on Student via exact chain-rule VJP so Student & Critic graphs never overlap in VRAM; `+0.01 L_disc` on Critic via gradient accumulation over fake/real micro-passes). Pair with **`3:1`–`5:1` Critic:Student cadence, `Adam(β1=0, β2=0.999)`, asymmetric LRs (`critic_lr < student_lr`), no Student EMA**, uniform `1..8` consistency-jump exit sampling, and all **`10,000` online prompts (`f1_train10k.json`)**.
> 4. **Lock Direct `1`-Step `CFG=1` `(1,1,1)` Refiner in `W1-T7`:** Motivated by both `W1-T5` (`(1,1,1)` = `33.98 dB` PSNR zero-shot) and Atlas Tab. G5 (1-step beats 4/10 steps on tightly conditioned modalities), target `1`-step Refiner directly (`~8.0 s` Refiner → `~38 s` E2E on `8× A100`).
> 5. **Lean `375–450` Node-Hr Remaining Budget (`~1,500–1,800` A100-hrs):** Cuts `~140–150` node-hrs from our pre-Atlas estimate, leaving **`~215–290` node-hrs** of comfortable buffer inside the post-grant `665.2` node-hr balance!

| Stage / Task | Scope (Empirically Calibrated) | Parallelism | Target GPUs | Est. Wall | Calibrated `A100-hrs` | Status |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Stage 0 (`W1-T1`)** | Bringup, `sm_80` patch, NCCL fix, 4-stage baseline profile (`Job 62821294`) | Sequential | 8 (2n) | 0.5 hr | **`~6`** *(actual)* | **DONE** |
| **Stage 0.5** | Stage 1 (`fla` + `null_emb` cache) + Stage 4 (eager + 4/8-GPU `turbo_vae`) (`Job 62823790`) | Sequential | 8 (2n) | 0.08 hr | **`~0.6`** *(actual)* | **DONE** |
| **W1-T4a** | **GATE PASSED:** `FlowUniPC` **50-step vs 100-step** + Late-CFG parity probe (`f1_probe4`, 20 clips, `Jobs 62841648/62848011/62851075/62851598`) — locked `50`-step Teacher (`2×` cheaper `W1-T4`) & `cfg_drop_t=750` | Parallel w/ T2/T3/T5 | 8 (2n) | 2.0 hr | **`~16`** *(actual)* | **DONE** |
| **W1-T2** | Locked **100-prompt** public suite (`25 VBench + 25 VBench-2.0 + 50 VABench`) pre-encoded (`Job 62841389`, `12.93 s`); **`f1_eval16` (16-prompt dev slice) COMPLETE & SCORED (`Jobs 62867984, 62875991`)**; remaining 84 clips deferred to `W2-T5` once `+600` grant lands | Parallel shards | 8 (2n) | 2.4 hrs *(dev16)* | **`~20`** *(dev16 actual)* | **DEV16 DONE** |
| **W1-T3** | Training-free baseline (`TeaCache` + calibrated `shift=7.0` `cfg_drop_t=750`): `probe4` (`62860834, 62867950`) + **full `f1_eval16` (`62874259, 62878883`, `324.9 s` E2E = `2.12×` vs Fair, beats Fair on DINO/T2V/SyncNet2!)** | Sequential | 8 (2n) | 1.5 hrs *(dev16)* | **`~15`** *(actual)* | **DEV16 DONE** |
| **W1-T5** | Audio-Preserving vs Naive 3D Sparse Attention (`69%/79%/85%`) + Refiner `(1,1,1)` sweep: `probe4` (`62853812, 62861643`) + **full `f1_eval16` AP79 vs Naive79 (`62874259, 62878884, 62879376, 62882359`, `284.9 s` E2E = `2.41×` vs Fair, best DeSync `0.681 s`!)** | Sequential | 8 (2n) | 3.0 hrs | **`~24`** *(actual)* | **DONE** |
| **W1-T6 Smoke** | **GATE PASSED:** Live 8-GPU 114B Shared-Base Multi-LoRA (`r=128`, `376` modules, `4.13 GB` all 3 banks) ODE Warm-Start (`-76.0%` loss in 5 steps, `25.43 s/step`, `62.26 GB`) + full 3-model Phased-DMD2 (`70.15 s/step`, `70.68 GB`) (`Job 62853449`) | Sequential | 8 (2n) | 0.11 hr | **`~0.9`** *(actual)* | **DONE** |
| **W1-T5b** | **GATE PASSED (`Job 62884888`):** Chunked (`CHUNK_E=64`) CUTLASS `torch._grouped_mm` in `_DifferentiableMHMoEFwd.backward` — warm bwd `21.81 s → 14.27 s` (`1.53×`), ODE `25.43 s → 17.91 s` (`1.42×`, `65.22 GB`), DMD2 `70.15 s → 56.05 s` (`1.25×`, `73.58 GB`), exact loss parity (`0.2405` vs `0.2404`) | Sequential | 8 (2n) | 0.1 hr | **`~2`** *(actual)* | **DONE** |
| **W1-T4** | Self-generate **`400` clean `50`-step `FlowUniPC` (`cfg_drop_t=350`, `B=2`) Teacher traces + `120` Refiner `(1,1,1)` latent pairs** from curated disjoint `f1_train1000.json` (`1,000` pre-encoded `Job 62890283`; **`16/400` pilot + `4` Refiner pairs BANKED `Job 62891475`**, `278.2 s/trace` Base + `82.6 s` Refiner, exact `mid_t=0.488`, async Lustre `0.02 s`) | Parallel (8–16 shards) | 64–128 | 2.5–4.0 hrs | **`~260–275`** *(400 Base + 120 Refiner)* | **PILOT16 DONE** *(scale w/ `+600` grant)* |
| **W1-T6** | Lean Base `ODE + CFG=1` Phased LoRA Warm-Start (**`600` steps**, exact `mid_t`, **`p(t=1.0)=0.15` pure-noise supervision**, `70%` Dense → `30%` `sparse_ap_79pct`, `DP=4 × cp=8`, `18.15 s/step`) | Seq (after T4) // T7 | 32 (8n) | 3.0 hrs | **`~95–105`** | Pending |
| **W1-T7** | 1080p Refiner **Direct `1`-step `CFG=1`** LoRA Distillation (**locked `(1,1,1)` window**, `120` pairs, `cp=8`, `DP=2..4`, `500` steps @ `~25 s/step`) | Parallel w/ T6 | 16–32 (4–8n) | 3.5–7 hrs | **`~110–140`** | Pending |
| **W1-T8** | Week-1 eval gate (`f1_eval16` + `100`-prompt checkpoint: Warm-Start Base `8×1` + Distilled `1`-step Refiner, `~38 s/clip`) | Sequential gate | 16–32 | 0.5 hr | **`~15`** | Pending |
| **W2-T1** | Focused `2`-Arm **Atlas Phased-DMD2 + Zero-VRAM Critic Video+Audio GAN Head** (**`8`-step Dense vs `8`-step `sparse_ap_79pct`**, `400–500` Student updates @ `3:1`–`5:1` Critic:Student, `Adam(β1=0)`, `10,000` online prompts `f1_train10k.json`, `DP=4 × cp=8`) | Seq (after T8) // T2/T3 | 64 (16n) | 12–15 hrs | **`~760–960`** | Pending |
| **W2-T2** | 4-Stage async offload + fixed-shape CUDA Graphs on single-node `4× A100-80GB` | Parallel w/ T1 | 4–8 (1–2n) | 2.5 hrs | **`~16–24`** | Pending |
| **W2-T3** | Visual-MoE `W8A8 INT8` / `W4A16 Marlin` parity audit (`4` configs × `f1_eval16`, `<0.3%` VBench gate) | Parallel w/ T1/T2 | 16 (4n) | 1.5–2 hrs | **`~24–36`** | Pending |
| **W2-T4** | Single-node `4× A100-80GB` F1 full-stack integration + throughput bench | Sequential merge | 4–16 | 2 hrs | **`~16–24`** | Pending |
| **W2-T5** | Final 6-row `100`-prompt ablation (complete remaining `84` `W1-T2` Fair Baseline clips `~130` hrs + `4` fast F1 rows + `W1-T3` + split-screen stereo demos) | Sequential final | 48 (12n) | 2.5–3 hrs | **`~190–220`** | Pending |

---

### Compute Budget Tiers & Compute Allocation & Budget Tiers

> [!IMPORTANT]
> **Compute Budget & Scale Readiness (`2026-12-08 16:18 EST`):** Current user usage is **`179.8 / 245.0` GPU node-hrs** (`65.2` node-hrs free before the requested **`+600` node-hr grant** → **`665.2` GPU node-hrs** post-grant). With our Atlas-upgraded recipe (`400` traces + `600`-step `W1-T6` w/ `p(t=1)=0.15` + direct `1`-step `W1-T7` + 2-arm `W2-T1` w/ Critic GAN head & `3:1`–`5:1` cadence across `10K` prompts), the **entire remaining F1 roadmap through final 100-prompt evaluation fits cleanly in `375–450` GPU node-hrs (`~1,500–1,800` A100-hrs)** — leaving **`~215–290` node-hrs** of comfortable buffer once the `+600` grant lands!

| Budget Tier | `W1-T4` Trace Plan | `W2-T1` DMD2 + Critic GAN Sweep | Remaining `A100-hrs` | **Remaining Node-Hrs (`÷4`)** | Fits `+600` Grant? |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Tier 1 — Maximum** | `1,000` traces + `200` Refiner (`~655` hrs) | `4` runs (`6` vs `8` × Dense/AP79, `~1,600` hrs) | `~2,750–3,100` | `~690–775` node-hrs | Slight stretch |
| **Tier 2 — Recommended *(Atlas-Upgraded Plan Above)*** | `400` traces + `120` Refiner (`~270` hrs) | `2` runs (`8`-step Dense vs `AP79`, `400–500` Student updates, `~760–960` hrs) | **`~1,500–1,800`** | **`~375–450` node-hrs** | **YES (+215–290 buf)** |
| **Tier 3 — Ultra-Lean *(Backup)*** | `200` traces + `60` Refiner (`~135` hrs) + `50`-prompt final | `2` runs × `300` Student updates (`~550` hrs) | **`~1,000–1,180`** | **`~250–295` node-hrs** | **YES (+370 buf)** |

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

