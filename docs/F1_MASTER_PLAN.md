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
    T05 --> T4a["W1-T4a (DONE)<br/>UniPC 50 vs 100 Gate<br/>(~16 A100-hrs)"]
    T05 --> T2["W1-T2 (DEV16 DONE)<br/>16-Prompt Fair Ref + Eval<br/>(+84 clips w/ grant)"]
    T05 --> T3["W1-T3 (DEV16 DONE)<br/>TeaCache + cfg750 + rad111<br/>(324.9s = 2.12x Fair)"]
    T05 --> T5["W1-T5 (DONE)<br/>AP79 vs Naive79 + rad111<br/>(284.9s = 2.41x Fair)"]
    T05 --> T6s["W1-T6 Smoke (DONE)<br/>114B LoRA + DMD2 Verified<br/>(25.4s ODE / 70.1s DMD2)"]
    T6s --> T5b["W1-T5b (DONE — Job 62884888)<br/>Chunked torch._grouped_mm MoE Bwd<br/>(17.9s ODE 1.42x | 56.1s DMD2 1.25x)"]
    T4a --> T4["W1-T4: Clean 50-Step Traces<br/>(800-1,000 traces ~500-620 hrs)"]
    T5b --> T6["W1-T6: Base ODE Warm-Start<br/>(70% Dense -> 30% AP79 ~190-210 hrs)"]
    T4 --> T6
    T4 --> T7["W1-T7: Refiner 1-2 Step (cp=8)<br/>(Locked (1,1,1) ~130-170 hrs)"]
    T6 --> T8["W1-T8: Week-1 Eval Gate<br/>(~15 A100-hrs)"]
    T7 --> T8
    T5 --> W2T1["W2-T1: Phased-DMD2 (2-Arm)<br/>(8-step Dense vs AP79 ~980-1,090 hrs)"]
    T8 --> W2T1
    T8 --> W2T2["W2-T2: Single-Node 4xA100 + Graph<br/>(~20 A100-hrs)"]
    T8 --> W2T3["W2-T3: Visual-MoE Quant Audit<br/>(~30 A100-hrs)"]
    W2T1 --> W2T4["W2-T4: Single-Node F1 Integration<br/>(~20 A100-hrs)"]
    W2T2 --> W2T4
    W2T3 --> W2T4
    W2T4 --> W2T5["W2-T5: Final 6-Row 100-Prompt Eval<br/>(+84 Fair Ref ~210 A100-hrs)"]
```

### Recommended Calibrated Execution Table (Post-Week-1 Empirical Recalibration — Fits `+600` Node-Hr Grant)

> [!IMPORTANT]
> **5 Plan Updates Locked from Overnight Empirical Data (`2026-12-08`):**
> 1. **`W1-T5b` (`torch._grouped_mm` MoE Backward) COMPLETE & LIVE-VERIFIED (`Job 62884888`):** Replaced the 512-expert Python loop in `_DifferentiableMHMoEFwd.backward` with chunked (`CHUNK_E=64`, `<2.9 GB` temp VRAM) CUTLASS `torch._grouped_mm`. Live 8-GPU 114B training cut warm backward **`21.81 s → 14.23–14.31 s` (`1.53×`)**, warm ODE step **`25.43 s → 17.91 s` (`1.42×`, `65.22 GB` VRAM)**, and full 3-model Phased-DMD2 step **`70.15 s → 56.05 s` (`1.25×`, `73.58 GB` VRAM)** with exact loss parity (`ode_loss_drop_ratio = 0.2405` vs `0.2404`), saving **`~295` A100-hrs (`~74` node-hrs)** on Tier 2 (`~510+` A100-hrs on Tier 1) for only `~2` A100-hrs spent! Remaining backward (`~14.3 s`) is now cleanly balanced across activation-checkpointed Attention+mHC recompute, 36×2 EP/CP collectives, and 8-chunk `grouped_mm`+FP32 `SWIGLU7`.
> 2. **Lock `W1-T4` to Clean `50`-Step `FlowUniPC` (`cfg_drop_t=350`, `teacache=0.0`, `--skip-refiner --save-latents`):** `W1-T4a` verified `50`-step parity (`0.62` A100-hrs/trace, `2×` cheaper than `100`-step), while `N=16` `W1-T3` showed `cfg_drop_t=750` + TeaCache raised VABench-8 DeSync (`0.562 s → 0.925 s`) on sound-effect prompts — never use TeaCache or `cfg_drop_t=750` on Teacher training targets.
> 3. **Move `sparse_ap_79pct` Co-Training Curriculum into `W1-T6` & Drop `85%` Sparsity:** Zero-shot `f1_ap79` won on speed (`193.4 s` Base = `2.97×`), all-16 DeSync (`0.681 s`), SyncNet2 `LSE-D` (`6.542`), and CLIP-T2V (`0.2721`), but dropped `-0.048` DINO zero-shot (while `84.8%` hit an `-8.0`-frame lip-sync cliff). Lock `78.8%` (`rt=3, rh=1, rw=2, full_same_t_tile=True`) and run a **`70%` Dense → `30%` `sparse_ap_79pct`** curriculum inside cheap `W1-T6` ODE warm-start so DINO recovers before expensive `W2-T1` Phased-DMD2.
> 4. **Lock Refiner `(1,1,1)` Window Directly into `W1-T7`:** `W1-T5` proved `(1,1,1)` is already near-lossless zero-shot (`33.98 dB` PSNR, `0.0268` LPIPS, `104.8 s → 80.3 s`). Locking `(1,1,1)` from step 0 cuts `W1-T7` training time by `1.30×` (`~25 s/step`) and projects **`~8.0 s`** 1-step Refiner inference (`~38 s` E2E on `8× A100`).
> 5. **Focus `W2-T1` to 2 Decisive Arms First (`8`-Step Dense vs `8`-Step `sparse_ap_79pct`):** Gate `6`-step DMD2 only if `8`-step passes strict parity with spare budget, bringing total empirically calibrated remaining cost to **`~2,060–2,410` A100-hrs (`515–602` GPU node-hrs)** — fitting cleanly inside the **`72.3 + 600 = 672.3` node-hr** post-grant balance with `70–157` node-hrs buffer.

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
| **W1-T4** | Self-generate **`800–1,000` clean `50`-step `FlowUniPC` (`cfg_drop_t=350`, `teacache=0.0`) Teacher traces** from curated disjoint `f1_train1000.json` (`1,000` pre-encoded `Job 62890283`; **`16/16` pilot + `4` Refiner `(1,1,1)` pairs BANKED `Job 62891475`**, `278.2 s/trace` Base + `82.6 s` Refiner latent-only, `16 MB` / `63 MB` per trace, exact `mid_t=0.488`, async Lustre `0.02 s`) | Parallel (16–20 shards) | 128–160 | 3.5–4.5 hrs | **`~500–620`** *(+`~37` for 200 Refiner pairs)* | **PILOT16 DONE** *(scale w/ `+600` grant)* |
| **W1-T6** | Base `ODE + CFG=1` Phased LoRA Warm-Start (**`70%` Dense → `30%` `sparse_ap_79pct` curriculum**, `1,200` steps, `DP=4 × cp=8`, `BS=4`, measured `18.15 s/step` post-`W1-T5b`) | Seq (after T4) // T7 | 32 (8n) | 6.0 hrs | **`~190–210`** | Pending |
| **W1-T7** | 1080p Refiner `1–2` step `CFG=1` LoRA Distillation (**locked `(1,1,1)` window**, `cp=8`, `DP=2..4`, `600` steps @ `~25 s/step`) | Parallel w/ T6 | 16–32 (4–8n) | 4.5–9 hrs | **`~130–170`** | Pending |
| **W1-T8** | Week-1 eval gate (`f1_eval16` + `100`-prompt checkpoint: Warm-Start Base `8×1` + Distilled Refiner `1–2×1`, `~40 s/clip`) | Sequential gate | 16–32 | 0.5 hr | **`~15`** | Pending |
| **W2-T1** | Focused `2`-Arm Sparse-Aware Phased-DMD2 + AV-Sync (**`8`-step Dense vs `8`-step `sparse_ap_79pct`**, `800` steps/arm, `DP=4 × cp=8`, `BS=4`, `~70–76 s/step` w/ 8-step rollout post-`W1-T5b`; `600` steps/arm = `~740–820` hrs) | Seq (after T8) // T2/T3 | 64 (16n) | 15–17 hrs | **`~980–1,090`** | Pending |
| **W2-T2** | 4-Stage async offload + fixed-shape CUDA Graphs on single-node `4× A100-80GB` | Parallel w/ T1 | 4–8 (1–2n) | 2.5 hrs | **`~16–24`** | Pending |
| **W2-T3** | Visual-MoE `W8A8 INT8` / `W4A16 Marlin` parity audit (`4` configs × `f1_eval16`, `<0.3%` VBench gate) | Parallel w/ T1/T2 | 16 (4n) | 1.5–2 hrs | **`~24–36`** | Pending |
| **W2-T4** | Single-node `4× A100-80GB` F1 full-stack integration + throughput bench | Sequential merge | 4–16 | 2 hrs | **`~16–24`** | Pending |
| **W2-T5** | Final 6-row `100`-prompt ablation (complete remaining `84` `W1-T2` Fair Baseline clips `~130` hrs + `4` fast F1 rows + `W1-T3` + split-screen stereo demos) | Sequential final | 48 (12n) | 2.5–3 hrs | **`~190–220`** | Pending |

---

### Compute Budget Tiers & Compute Allocation & Budget Tiers

> [!IMPORTANT]
> **Compute Budget & Scale Readiness (`2026-12-08 16:04 EST`):** Current user usage is **`179.8 / 245.0` GPU node-hrs** (`65.2` node-hrs free before the requested **`+600` node-hr grant** → **`665.2` GPU node-hrs** post-grant). Using live-measured post-`W1-T5b` throughput (`18.15 s/step` ODE, `56.05 s/step` 1-rollout / `~70–76 s/step` 8-rollout DMD2) + `50`-step `W1-T4` (`278.2 s/trace` verified in `Job 62891475`) + focused `2`-arm `W2-T1`, the **entire remaining F1 roadmap through final 100-prompt evaluation fits cleanly in `515–602` GPU node-hrs (`~2,060–2,410` A100-hrs)** — leaving **`~63–150` node-hrs** of headroom (or `~125–210` node-hrs if `W2-T1` converges by `600` steps/arm) once the `+600` grant lands!

| Budget Tier | `W1-T4` Trace Plan | `W2-T1` DMD2 Sweep | Remaining `A100-hrs` | **Remaining Node-Hrs (`÷4`)** | Fits `+600` Grant? |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Tier 1 — Maximum** | `1,500` traces @ `50`-step (`~930` hrs) | `4` runs (`6` vs `8` × Dense/AP79, `~2,000` hrs) | `~3,500–3,800` | `~875–950` node-hrs | Needs `+900` |
| **Tier 2 — Recommended *(Post-`W1-T5b` Live Calibrated)*** | `800–1,000` traces @ `50`-step (`~500–620` hrs) | `2` runs (`8`-step Dense vs `sparse_ap_79pct`, `~980–1,090` hrs) | **`~2,060–2,410`** | **`~515–602` node-hrs** | **YES (+70–157 buf)** |
| **Tier 3 — Ultra-Lean *(Backup / Fast Convergence)*** | `400–500` traces @ `50`-step (`~250–310` hrs) + `50`-prompt final | `2` runs × `500` steps (`~620` hrs) | **`~1,300–1,500`** | **`~325–375` node-hrs** | **YES (+300 buf)** |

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

