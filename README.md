# F1 — Fast Sparse-Aware Distilled 114B MoE Audio-Video Generation

<p align="center">
  <img src="https://img.shields.io/badge/Model-MAGI--2--preview%20(114B%20MoE)-2563EB?style=flat-square" alt="Model" />
  <img src="https://img.shields.io/badge/Hardware-NERSC%20Perlmutter%20A100--80GB%20(sm__80)-0D9488?style=flat-square" alt="Hardware" />
  <img src="https://img.shields.io/badge/Upstream%20Edits-Zero%20(Runtime%20Patches)-7C3AED?style=flat-square" alt="Zero Upstream Edits" />
  <img src="https://img.shields.io/badge/Pipeline-4--Stage%20E2E%20Verified-059669?style=flat-square" alt="4-Stage E2E Verified" />
</p>

**F1** is an end-to-end ML systems and few-step distillation stack that accelerates **10-second 1080p synchronized stereo audio-video generation** on **`sand-ai/MAGI-2-preview`** (`114B` total / `6B` active Multi-Head Latent MoE) on **NVIDIA A100-80GB (`sm_80`)** — cutting warm wall-clock latency from **`1,039 s` (`17.3 min`) → `285 s` (`3.6×` zero-training) → `~42 s` (`24.7×` distilled E2E pipeline)** with **zero edits to the upstream model repository**.

<p align="center">
  <table>
    <tr>
      <td align="center" width="44%">
        <img src="assets/f1_hero_forbidden_city.gif" alt="1080p MAGI-2-preview on A100 sm_80" width="100%" /><br/>
        <sub><b>Ampere (<code>sm_80</code>) 1080p Stereo Bringup:</b> Native FA2-with-sink + <code>flex_attention</code> BlockMask + bit-exact 8-GPU <code>TurboVAED</code>.</sub>
      </td>
      <td align="center" width="56%">
        <img src="assets/f1_side_by_side_100_vs_50.gif" alt="100-step Fair Baseline vs 50-step Accelerated" width="100%" /><br/>
        <sub><b>2.0× Step-Parity Gate (VBench-2.0):</b> 100-step Fair Baseline (<code>574 s</code>) vs. 50-step FlowUniPC (<code>287 s</code>) with identical motion & audio sync.</sub>
      </td>
    </tr>
  </table>
</p>

---

## Why F1?

Frontier joint audio-video diffusion models are extraordinarily expensive to serve: out of the box, generating a single 10-second 1080p clip on `MAGI-2-preview` (`307 GB` across 4 stages) requires **Hopper-only FlashAttention-3 kernels**, spends **`~351 s`** in non-DiT text encoding and video VAE decoding, and executes **`200` Base DiT passes + `10` 514K-token Refiner passes** (`1,039 s` warm / `1,814 s` cold on `8× A100-80GB`).

**F1** tackles the entire stack systematically — profiling every stage at 1 Hz, eliminating hidden Amdahl bottlenecks first, introducing **Audio-Preserving 3D Sparse Attention**, and building a memory-efficient **114B Shared-Base Multi-LoRA Phased-DMD2 + 1-Step Refiner** distillation engine that runs completely inside 80 GB A100 HBM.

<p align="center">
  <img src="assets/f1_latency_waterfall.png" alt="F1 End-to-End Acceleration Waterfall" width="96%" />
</p>

---

## Highlights & Verified Engineering Wins

- **Ampere (`sm_80`) Bringup & Amdahl Elimination (`Zero Upstream Edits`):**
  - Replaced Hopper-only FA3 and $O(N \cdot B)$ Refiner fallbacks with `fa2_varlen_func_with_sink` and compiled `flex_attention` `BlockMask` (**`0 / 2,528,100`** mask mismatches).
  - Enabled `fla 0.6.1` Triton GatedDeltaNet + disk-cached static `null_emb` on `Qwen3.5-27B`: **`198.70 s → 0.388 s` (`512×`, `cos = 0.9993`)**.
  - Replaced slow compiled single-GPU `TurboVAED` with eager cuDNN + bit-exact 4/8-GPU temporal-window parallelism: **`584 s cold / 144 s active → 4.57 s (8-GPU) / 7.01 s (4-GPU)`** with **`max_uint8_diff = 0`** across all `1.56B` RGB bytes.
- **Audio-Preserving 3D Tile Sparse Attention (`AP79`, `78.8%` Visual Sparsity):**
  - Sparsifies video-to-video self-attention via radial 3D tiles while keeping **100% dense audio tokens, cross-modal Audio↔Video attention, and Frame-0 sinks** inside static-bucketed `flex_attention` (**zero Triton recompiles**).
  - Beats matched naive-video sparsity (`78.8%`) on **both speed (`-6.2 s/clip`) and AV-sync** (`0.681 s` vs. `0.825 s` Synchformer DeSync; `0.0`-frame SyncNet2 lip-sync lock).
- **114B Shared-Base Multi-LoRA Phased-DMD2 + Zero-VRAM Critic GAN Trainer:**
  - Shares **one frozen 114B MoE base** across 3 switchable FP32 adapter banks (`student_high`, `student_low`, `critic` = `4.13 GB` total — **`3×` VRAM savings**).
  - Replaced a 512-expert Python MoE backward loop with chunked CUTLASS `torch._grouped_mm` (**`1.53×` faster backward**, exact loss parity `0.2405` vs. `0.2404`).
  - Added a multi-layer Video+Audio Critic GAN head with layer-30 early exit, exact chain-rule VJP decoupling, and CPU `OffloadedAdamW` (`0.0 GB` GPU optimizer state) — running full `5:1` Critic:Student DMD2 + `AP79` in **`65.5–69.8 GB` peak VRAM**.
- **Direct `1`-Step `514K`-Token 1080p Refiner Distillation:**
  - Solved `21 GiB` FP32 `SWIGLU7` backward OOM on `514,080` video tokens via bit-exact `16K`-token chunked checkpointed MLP (**`-23 GB` VRAM → `67.7 GB` peak at `cp=8`**) and zero-overhead inference weight fusion (`150` merged Refiner LoRA layers).

<p align="center">
  <img src="assets/f1_systems_perf.png" alt="F1 Verified Amdahl Speedups and Live 4-Stage VRAM Envelope" width="96%" />
</p>

---

## Verified Benchmark Results (`8× A100-80GB`)

Evaluated offline on our locked 16-prompt stratified public dev slice ([prompts/f1_eval16.json](prompts/f1_eval16.json): `VBench` + `VBench-2.0` + `VABench` Speech/EventSync/Acoustics) using official `DINO`, `CLIP-BG`, `CLIP-L T2V`, `LAION CLAP`, `Synchformer DeSync`, and `SyncNet2 LSE-C/LSE-D` (full receipts in [output/w1-eval16/](output/w1-eval16/) and [output/full-pipeline-test/](output/full-pipeline-test/)):

| Configuration | Warm E2E | Speedup (Stock / Fair) | DINO Subj ↑ | CLIP-T2V ↑ | CLAP-T2A ↑ | DeSync ↓ | SyncNet2 LSE-C ↑ | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Stock `MAGI-2-preview` (`100×2`, `5×2`) | `1,039 s` | `1.0× / —` | — | — | — | — | — | Verified |
| **Fair System Baseline** *(+ Stage 0.5)* | `690.4 s` | `1.5× / 1.0×` | `0.8815` | `0.2642` | `0.2941` | `0.756 s` | `3.409` | Verified (`N=16`) |
| **Zero-Train Dense** (`50`-step + TeaCache + Late-CFG + `Rad111`) | **`324.9 s`** | **`3.2× / 2.1×`** | **`0.8827`** | `0.2688` | `0.2882` | `0.906 s` | **`4.550`** | Verified (`N=16`) |
| **Zero-Train `AP79`** (`78.8%` Audio-Preserving Sparse + `Rad111`) | **`284.9 s`** | **`3.6× / 2.4×`** | `0.8338` | **`0.2721`** | `0.2726` | **`0.681 s`** | `3.558` | Verified (`N=16`) |
| **F1 Distilled Pipeline** (`8×1` `AP79` Base + `1×1` Merged Refiner) | **`~42 s`** | **`24.7× / 16.4×`** | *Full-scale run next* | *Full-scale run next* | *Full-scale run next* | *Full-scale run next* | *Full-scale run next* | **4-Stage E2E Gate Passed** |

<p align="center">
  <img src="assets/f1_eval_gallery.jpg" alt="Multi-Benchmark 1080p Audio-Video Evaluation Gallery" width="96%" /><br/>
  <sub><b>Stratified Public Benchmark Suite:</b> Real 1080p audio-video generations across <code>VBench</code>, <code>VBench-2.0</code> (camera motion & mechanics), and <code>VABench</code> (lip-synced speech & acoustics).</sub>
</p>

---

## Distillation Architecture & Project Status

```mermaid
flowchart LR
    T["50-Step Teacher<br/>(400 Curated Traces +<br/>120 Refiner Pairs)"] --> A["Stage A: Base ODE Warm-Start<br/>(Dense → AP79, p(t=1)=0.15)<br/>17.1 s/step • 69.8 GB"]
    T --> C["Stage C: Direct 1-Step Refiner<br/>(514K tok, cp=8, 16K MLP)<br/>50.2 s/step • 67.7 GB"]
    A --> B["Stage B: Phased-DMD2 + Critic GAN<br/>(5:1 Cadence, 10K Online Prompts)<br/>59.5 s/step • 69.8 GB"]
    B --> D["Stage D: F1 Distilled Serving<br/>(8×1 AP79 Base + 1×1 Merged Refiner)<br/>~42 s Warm E2E • 51.1 GB"]
    C --> D
```

- **Completed & Verified Live:** Stage 0 bringup, Stage 0.5 lossless Amdahl fixes (`512×` TextEnc / `128×` cold `TurboVAED`), 4-arm `f1_eval16` public benchmark scaling, `W1-T5b` chunked `torch._grouped_mm` MoE backward, disjoint `10K`/`1K` T2AV prompt curation & `16`-trace pilot, and the **full 4-stage end-to-end distillation & serving gate (`Stage A → B → C → D` → `ffprobe`-verified 1080p stereo `.mp4`)**.
- **Next:** Full-scale trace generation (`400` Base + `120` Refiner pairs), full-scale `W1-T6 / W1-T7 / W2-T1` distillation runs, single-node `4× A100-80GB` serving integration (`W2-T2..T4`), and final `100`-prompt benchmark evaluation (`W2-T5`).

---

## Repository Layout & Quickstart

```text
F1/
├── f1/
│   ├── patches/        # Zero-upstream-edit runtime patches (sm_80, fla/TurboVAED, TeaCache, AP79 sparse flex_attention)
│   ├── training/       # 114B Shared-Base Multi-LoRA, chunked grouped_mm MoE bwd, Phased-DMD2 + Critic GAN, 1-step Refiner
│   └── eval/           # Offline VBench / VBench-2.0 / VABench CLAP / Synchformer / SyncNet2 evaluators
├── scripts/nersc/      # Perlmutter podman-hpc launchers, Slurm sbatch templates, batch inference & 4-stage E2E test
├── prompts/            # Locked public eval manifests (f1_eval100 / f1_eval16) & disjoint T2AV training coreset
├── output/             # Verified JSON profiling, benchmark, and 4-stage E2E training receipts
├── assets/             # Visual showcases and benchmark charts
├── docs/               # F1_MASTER_PLAN.md (architecture & roadmap) and F1_RUN_LOG.md (chronological engineering log)
└── tests/              # Fast CPU unit & numerical parity tests (pytest)
```

```bash
# Run local unit & parity tests (MoE grouped_mm autograd, sparse masks, TurboVAED windows)
pytest -q

# On NERSC Perlmutter (set $PSCRATCH/f1 and your Slurm account):
export BASE_DIR="$PSCRATCH/f1"
export SBATCH_ACCOUNT="<your_nersc_account>"
sbatch -A "$SBATCH_ACCOUNT" scripts/nersc/test_full_pipeline_slurm.sh
```

> **Deep Dive:** See [docs/F1_MASTER_PLAN.md](docs/F1_MASTER_PLAN.md) for the full architecture specification, empirical compute ledger, and systems engineering table, and [docs/F1_RUN_LOG.md](docs/F1_RUN_LOG.md) for the chronological experiment log.
