#!/usr/bin/env python3
"""Pre-encode F1 prompt suite (f1_eval100.json) + static null_emb once with Qwen3.5-27B (fla, skip_layer=2).

Runs on 1 GPU in ~2.5 min total (~0.2 A100-hrs). Every downstream F1 job
(W1-T4a, W1-T2, W1-T3, W1-T5, W1-T6, W1-T8, W2-T1, W2-T5) then loads exact
skip_layer=2 BF16 embeddings in ~5 ms without loading the 52 GB text encoder.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import torch

BASE_DIR = Path(os.environ.get("BASE_DIR", os.path.join(os.environ.get("PSCRATCH", "."), "f1")))
REPO_DIR = Path(os.environ.get("MAGI2_REPO_DIR", str(BASE_DIR / "MAGI-2-preview")))
CKPT_ROOT = Path(os.environ.get("MAGI2_CKPT_ROOT", str(BASE_DIR / "ckpt")))

if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))
if str(BASE_DIR / "scripts") not in sys.path:
    sys.path.insert(0, str(BASE_DIR / "scripts"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts-json", type=Path, default=BASE_DIR / "prompts/f1_eval100.json")
    parser.add_argument("--out-dir", type=Path, default=BASE_DIR / "cache/text_embs_skip2")
    parser.add_argument("--skip-layer", type=int, default=2)
    args = parser.parse_args()

    import stage14_fast_patch as s14

    fla_info = s14._ensure_qwen35_fla_fast_path()
    print(f"[preencode] fla={fla_info}", flush=True)

    from inference.model.qwen35 import Qwen35TextEncoder
    from inference.pipeline.inference_engine import NEGATIVE_PROMPT

    entries = json.loads(args.prompts_json.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = BASE_DIR / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    null_path = s14._null_cache_path(
        cache_dir, str(CKPT_ROOT / "text_encoder"), NEGATIVE_PROMPT, torch.bfloat16, skip_layer=args.skip_layer
    )
    missing = [e for e in entries if not (args.out_dir / f"{e['sample_id']}.pt").is_file()]
    if not missing and null_path.is_file():
        print(f"[preencode] ALL {len(entries)} prompts + null_emb already cached in {args.out_dir}", flush=True)
        return

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    t0 = time.perf_counter()
    enc = Qwen35TextEncoder(
        str(CKPT_ROOT / "text_encoder"),
        device=device,
        precision=torch.bfloat16,
        max_length=7000,
        skip_layer=args.skip_layer,
    )
    torch.cuda.synchronize()
    t_load = time.perf_counter() - t0
    print(f"[preencode] Loaded Qwen3.5-27B (skip_layer={args.skip_layer}) in {t_load:.2f}s", flush=True)

    if not null_path.is_file():
        t1 = time.perf_counter()
        null_emb = enc.encode(NEGATIVE_PROMPT).to(dtype=torch.bfloat16).detach().cpu()
        torch.cuda.synchronize()
        tmp = null_path.with_suffix(".tmp")
        torch.save(null_emb, tmp)
        os.replace(tmp, null_path)
        print(
            f"[preencode] Cached null_emb -> {null_path} shape={tuple(null_emb.shape)} "
            f"in {time.perf_counter() - t1:.2f}s",
            flush=True,
        )

    t_enc_all = time.perf_counter()
    manifest = []
    for i, e in enumerate(entries):
        sid = e["sample_id"]
        out_pt = args.out_dir / f"{sid}.pt"
        prompt_str = json.dumps(e["prompt_json"], ensure_ascii=False)
        if not out_pt.is_file():
            ts = time.perf_counter()
            emb = enc.encode(prompt_str).to(dtype=torch.bfloat16).detach().cpu()
            torch.cuda.synchronize()
            dt = time.perf_counter() - ts
            tmp = out_pt.with_suffix(".tmp")
            torch.save(emb, tmp)
            os.replace(tmp, out_pt)
            if i < 5 or (i + 1) % 20 == 0 or i == len(entries) - 1:
                print(f"[preencode] {i + 1:3d}/{len(entries)} {sid}: shape={tuple(emb.shape)} ({dt:.3f}s)", flush=True)
            shape = list(emb.shape)
        else:
            shape = list(torch.load(out_pt, map_location="cpu", weights_only=True).shape)
        manifest.append(
            {
                "sample_id": sid,
                "category": e["category"],
                "seed": e["seed"],
                "shape": shape,
                "sha256_prompt": hashlib.sha256(prompt_str.encode("utf-8")).hexdigest()[:16],
            }
        )

    total_enc = time.perf_counter() - t_enc_all
    meta = {
        "prompts_json": str(args.prompts_json),
        "skip_layer": args.skip_layer,
        "null_cache_file": str(null_path),
        "num_prompts": len(entries),
        "model_load_s": round(t_load, 3),
        "encode_all_s": round(total_enc, 3),
        "entries": manifest,
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[preencode] DONE: {len(entries)} prompts cached in {total_enc:.2f}s -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
