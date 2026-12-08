#!/usr/bin/env python3
"""Build F1's locked 100-prompt Hybrid Public Benchmark Suite from official sources.

Pulls verbatim official prompts & taxonomy metadata directly from:
  1. VBench (Vchitect/VBench): 25 stratified prompts covering all 16 official dimensions
     (paired with official VBench GPT-enhanced longer descriptions).
  2. VBench-2.0 (Vchitect/VBench/VBench-2.0): 25 stratified prompts covering physics,
     camera motion, mechanics, thermotics, material, human anatomy, and multi-view consistency
     (paired with official VBench2_full_text_aug.txt descriptions).
  3. VABench Speech & Event Sync (tanABCC/VABench): 25 official T2AV prompts
     (15 human_language easy+hard for SyncNet lip-sync + 10 Immediate/Exact Event Sync for Synchformer/DeSync).
  4. VABench Acoustics, Music & Rhythmic Sync (tanABCC/VABench): 25 official T2AV prompts
     (Physical Interaction & Acoustics, Strong Rhythmic Sync, Music, Complex Acoustic & Natural Scenes).

Every prompt is deterministically wrapped into MAGI-2-preview's native Director JSON schema
(matching ``inference/model/qwen35.py:json_to_compact_markdown``) while preserving exact
upstream ``source_benchmark``, ``source_file``, ``source_index``, ``dimensions``,
``raw_prompt_en``, ``raw_prompt_vision``, and ``raw_prompt_audio`` for direct evaluation with
VBench, VBench-2.0, VABench, Synchformer/DeSync, SyncNet, ImageBind, and CLAP.

Outputs:
  - prompts/f1_eval100.json  (100 public benchmark entries, seeds 1000..1099)
  - prompts/f1_eval16.json   (16-prompt balanced dev slice: 4 per group)
  - prompts/f1_probe4.json   (4-prompt W1-T4a probe: 1 per group)
  - prompts/public_benchmark_manifest.json (upstream URLs + commit SHAs + counts)
"""

from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PROMPTS_DIR = ROOT / "prompts"
UA = {"User-Agent": "F1-Public-Benchmark-Builder/1.0"}


def _fetch_text(url: str) -> str:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read().decode("utf-8")


def _fetch_json(url: str) -> Any:
    return json.loads(_fetch_text(url))


def _get_latest_commit(repo: str, branch: str) -> str:
    try:
        info = _fetch_json(f"https://api.github.com/repos/{repo}/commits/{branch}")
        return str(info.get("sha", "unknown"))
    except Exception:
        return "unknown"


def _extract_quoted_speech(text: str) -> list[str]:
    quotes = re.findall(r'"([^"]{6,})"', text)
    if not quotes:
        quotes = re.findall(r"“([^”]{6,})”", text)
    return [q.strip() for q in quotes if len(q.strip().split()) >= 2]


def _wrap_director_json(
    *,
    context: str,
    description: str,
    visual_detail: str,
    audio_ambience: str,
    language: str = "",
    speakers: list[str] | None = None,
    dialogue_lines: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Deterministic wrapper matching MAGI-2-preview's json_to_compact_markdown schema."""
    speakers = speakers or []
    dialogue_lines = dialogue_lines or []

    # Split long visual detail smoothly across two 5-second timeline segments without inventing facts
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", visual_detail.strip()) if s.strip()]
    if len(sentences) >= 2:
        mid = max(1, len(sentences) // 2)
        seg1_desc = " ".join(sentences[:mid])
        seg2_desc = " ".join(sentences[mid:])
    else:
        seg1_desc = visual_detail.strip()
        seg2_desc = f"Continuous progression of the scene: {visual_detail.strip()}"

    d1 = dialogue_lines[: max(1, len(dialogue_lines) // 2)] if len(dialogue_lines) > 1 else dialogue_lines
    d2 = dialogue_lines[max(1, len(dialogue_lines) // 2) :] if len(dialogue_lines) > 1 else []

    return {
        "global_layer": {
            "context": context,
            "description": description.strip(),
            "aesthetics": {
                "style": "naturalistic high-definition cinematic cinematography",
                "mood_atmosphere": "faithful to scene description",
            },
            "audio_baseline": {
                "ambience": audio_ambience.strip(),
                "dialogue": {
                    "language": language,
                    "speaker_tags": speakers,
                },
            },
            "video_metadata": {"duration": 10.0, "aspect_ratio": "16:9"},
        },
        "dynamic_layer": {
            "timeline_segments": [
                {
                    "segment_basic_info": {
                        "timestamp_range": "00:00.0-00:05.0",
                        "segment_description": seg1_desc,
                    },
                    "audio": {"dialogue_lines": d1},
                },
                {
                    "segment_basic_info": {
                        "timestamp_range": "00:05.0-00:10.0",
                        "segment_description": seg2_desc,
                    },
                    "audio": {"dialogue_lines": d2},
                },
            ]
        },
        "reference_layer": [],
    }


def _select_vbench_25() -> tuple[list[dict[str, Any]], str]:
    """Select 25 stratified prompts covering all 16 official VBench dimensions."""
    sha = _get_latest_commit("Vchitect/VBench", "master")
    full_info = _fetch_json("https://raw.githubusercontent.com/Vchitect/VBench/master/vbench/VBench_full_info.json")
    raw_lines = _fetch_text("https://raw.githubusercontent.com/Vchitect/VBench/master/prompts/all_dimension.txt").splitlines()
    aug_lines = _fetch_text(
        "https://raw.githubusercontent.com/Vchitect/VBench/master/prompts/augmented_prompts/gpt_enhanced_prompts/all_dimension_longer.txt"
    ).splitlines()
    assert len(raw_lines) == len(aug_lines) == len(full_info), "VBench prompt alignment mismatch"

    raw_to_aug = {r.strip(): a.strip() for r, a in zip(raw_lines, aug_lines)}

    # 16 official VBench dimensions — pick 2 for the 9 highest-signal dynamic/visual dims and 1 for remaining 7 = 25
    dim_quotas = [
        ("subject_consistency", 2),
        ("background_consistency", 2),
        ("temporal_flickering", 2),
        ("motion_smoothness", 2),
        ("dynamic_degree", 2),
        ("aesthetic_quality", 2),
        ("imaging_quality", 2),
        ("human_action", 2),
        ("spatial_relationship", 2),
        ("object_class", 1),
        ("multiple_objects", 1),
        ("color", 1),
        ("scene", 1),
        ("appearance_style", 1),
        ("temporal_style", 1),
        ("overall_consistency", 1),
    ]
    assert sum(q for _, q in dim_quotas) == 25

    chosen: list[dict[str, Any]] = []
    used_prompts: set[str] = set()
    for dim, quota in dim_quotas:
        candidates = [
            (idx, item)
            for idx, item in enumerate(full_info)
            if dim in item.get("dimension", []) and item["prompt_en"].strip() not in used_prompts
        ]
        # Deterministic evenly spaced sampling inside each dimension bucket (avoiding edge index 0 duplicates)
        picked = 0
        step = max(1, len(candidates) // (quota + 1))
        for k in range(len(candidates)):
            pos = (step * (k + 1) - 1) % len(candidates)
            idx, item = candidates[pos]
            raw_p = item["prompt_en"].strip()
            if raw_p in used_prompts:
                continue
            used_prompts.add(raw_p)
            aug_p = raw_to_aug.get(raw_p, raw_p)
            chosen.append(
                {
                    "group": "vbench_16dim",
                    "source_benchmark": "VBench",
                    "source_repo": "Vchitect/VBench",
                    "source_file": "vbench/VBench_full_info.json",
                    "source_index": idx,
                    "primary_dimension": dim,
                    "dimensions": item.get("dimension", [dim]),
                    "raw_prompt_en": raw_p,
                    "augmented_prompt_en": aug_p,
                    "raw_prompt_vision": aug_p,
                    "raw_prompt_audio": f"Natural realistic environmental ambient sound matching: {raw_p}",
                    "prompt_json": _wrap_director_json(
                        context=f"VBench ({dim})",
                        description=aug_p,
                        visual_detail=aug_p,
                        audio_ambience=f"Natural realistic environmental ambient sound matching the scene: {raw_p}",
                    ),
                }
            )
            picked += 1
            if picked >= quota:
                break
    assert len(chosen) == 25, f"Expected 25 VBench items, got {len(chosen)}"
    return chosen, sha


def _select_vbench2_25() -> list[dict[str, Any]]:
    """Select 25 stratified prompts from official VBench-2.0 covering physics, camera & fidelity."""
    info = _fetch_json("https://raw.githubusercontent.com/Vchitect/VBench/master/VBench-2.0/prompts/VBench2_full_text_info.json")
    raw_lines = _fetch_text("https://raw.githubusercontent.com/Vchitect/VBench/master/VBench-2.0/prompts/VBench2_full_text.txt").splitlines()
    aug_lines = _fetch_text(
        "https://raw.githubusercontent.com/Vchitect/VBench/master/VBench-2.0/prompts/prompt_aug/VBench2_full_text_aug.txt"
    ).splitlines()
    assert len(raw_lines) == len(aug_lines), "VBench-2.0 prompt alignment mismatch"
    raw_to_idx_aug = {r.strip(): (i, a.strip()) for i, (r, a) in enumerate(zip(raw_lines, aug_lines))}

    # 25 prompts spanning 14 high-signal physics, camera, human & scene fidelity dimensions
    dim_quotas = [
        ("Camera_Motion", 3),
        ("Mechanics", 3),
        ("Thermotics", 2),
        ("Material", 2),
        ("Motion_Rationality", 2),
        ("Dynamic_Spatial_Relationship", 2),
        ("Multi-View_Consistency", 2),
        ("Complex_Landscape", 2),
        ("Human_Anatomy", 2),
        ("Human_Interaction", 1),
        ("Motion_Order_Understanding", 1),
        ("Dynamic_Attribute", 1),
        ("Instance_Preservation", 1),
        ("Composition", 1),
    ]
    assert sum(q for _, q in dim_quotas) == 25

    chosen: list[dict[str, Any]] = []
    used: set[str] = set()
    all_keys = list(info.keys())
    key_to_pos = {k: i for i, k in enumerate(all_keys)}
    for dim, quota in dim_quotas:
        candidates = [
            (k, v)
            for k, v in info.items()
            if dim in v.get("dimension", []) and k.strip() not in used
        ]
        picked = 0
        step = max(1, len(candidates) // (quota + 1))
        for j in range(len(candidates)):
            pos = (step * (j + 1) - 1) % len(candidates)
            raw_k, meta = candidates[pos]
            raw_p = raw_k.strip()
            if raw_p in used:
                continue
            used.add(raw_p)
            if raw_p in raw_to_idx_aug:
                idx, aug_p = raw_to_idx_aug[raw_p]
            else:
                idx = key_to_pos[raw_k]
                aug_p = str(meta.get("caption", raw_p)).strip()
            chosen.append(
                {
                    "group": "vbench2_physics_camera",
                    "source_benchmark": "VBench-2.0",
                    "source_repo": "Vchitect/VBench",
                    "source_file": "VBench-2.0/prompts/VBench2_full_text_info.json",
                    "source_index": idx,
                    "primary_dimension": dim,
                    "dimensions": meta.get("dimension", [dim]),
                    "raw_prompt_en": raw_p,
                    "augmented_prompt_en": aug_p,
                    "raw_prompt_vision": aug_p,
                    "raw_prompt_audio": f"Physically accurate ambient and contact foley sound matching: {raw_p}",
                    "prompt_json": _wrap_director_json(
                        context=f"VBench-2.0 ({dim})",
                        description=aug_p,
                        visual_detail=aug_p,
                        audio_ambience=f"Physically accurate environmental sound and foley matching: {raw_p}",
                    ),
                }
            )
            picked += 1
            if picked >= quota:
                break
    assert len(chosen) == 25, f"Expected 25 VBench-2.0 items, got {len(chosen)}"
    return chosen


def _load_vabench_bucket(filename: str, quota: int, group: str, is_speech: bool = False) -> list[dict[str, Any]]:
    url = f"https://raw.githubusercontent.com/tanABCC/VABench/main/json_files/json_text/{filename}"
    data = _fetch_json(url)
    assert isinstance(data, list) and len(data) >= quota, f"Insufficient entries in {filename}: {len(data)} < {quota}"

    # Deterministic evenly spaced indices; for speech, prioritize items containing explicit quoted dialogue
    indices = list(range(len(data)))
    if is_speech:
        quoted = [i for i in indices if _extract_quoted_speech(str(data[i].get("prompt_en", "")))]
        rest = [i for i in indices if i not in set(quoted)]
        ordered = quoted + rest
    else:
        ordered = indices

    step = max(1, len(ordered) // quota)
    selected_indices: list[int] = []
    for k in range(quota):
        idx = ordered[(k * step) % len(ordered)]
        while idx in selected_indices:
            idx = (idx + 1) % len(data)
        selected_indices.append(idx)

    out: list[dict[str, Any]] = []
    subcat = filename.replace(".json", "")
    for idx in selected_indices:
        item = data[idx]
        p_en = str(item.get("prompt_en", "")).strip()
        p_vis = str(item.get("prompt_vision", p_en)).strip()
        p_aud = str(item.get("prompt_audio", "")).strip()

        dialogue_lines: list[dict[str, str]] = []
        language = ""
        speakers: list[str] = []
        if is_speech:
            language = "English"
            speakers = ["Speaker"]
            quotes = _extract_quoted_speech(p_en)
            if quotes:
                for q_idx, q in enumerate(quotes[:2]):
                    ts = "00:00.5-00:04.8" if q_idx == 0 else "00:05.2-00:09.5"
                    dialogue_lines.append({"speaker": "Speaker", "text": q, "timestamp": ts})

        out.append(
            {
                "group": group,
                "source_benchmark": "VABench",
                "source_repo": "tanABCC/VABench",
                "source_file": f"json_files/json_text/{filename}",
                "source_index": idx,
                "primary_dimension": subcat,
                "dimensions": [subcat],
                "raw_prompt_en": p_en,
                "augmented_prompt_en": p_en,
                "raw_prompt_vision": p_vis,
                "raw_prompt_audio": p_aud,
                "prompt_json": _wrap_director_json(
                    context=f"VABench ({subcat})",
                    description=p_en,
                    visual_detail=p_vis if len(p_vis) >= 40 else p_en,
                    audio_ambience=p_aud if p_aud else p_en,
                    language=language,
                    speakers=speakers,
                    dialogue_lines=dialogue_lines,
                ),
            }
        )
    return out


def _select_vabench_speech_sync_25() -> tuple[list[dict[str, Any]], str]:
    sha = _get_latest_commit("tanABCC/VABench", "main")
    items: list[dict[str, Any]] = []
    items.extend(_load_vabench_bucket("easy_human_language.json", 10, "vabench_speech_eventsync", is_speech=True))
    items.extend(_load_vabench_bucket("hard_human_language.json", 5, "vabench_speech_eventsync", is_speech=True))
    items.extend(_load_vabench_bucket("easy_Immediate_Event_Synchronization.json", 5, "vabench_speech_eventsync"))
    items.extend(_load_vabench_bucket("hard_Exact_Time_Synchronization.json", 5, "vabench_speech_eventsync"))
    assert len(items) == 25
    return items, sha


def _select_vabench_acoustics_music_25() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    items.extend(_load_vabench_bucket("easy_Physical_Interaction_and_Acoustic_Phenomena.json", 4, "vabench_acoustics_music"))
    items.extend(_load_vabench_bucket("hard_Physical_Interaction_and_Acoustic_Phenomena.json", 3, "vabench_acoustics_music"))
    items.extend(_load_vabench_bucket("easy_strong_synchronization_and_rhythmic_movements.json", 3, "vabench_acoustics_music"))
    items.extend(_load_vabench_bucket("hard_strong_synchronization_and_rhythmic_movements.json", 3, "vabench_acoustics_music"))
    items.extend(_load_vabench_bucket("easy_music.json", 3, "vabench_acoustics_music"))
    items.extend(_load_vabench_bucket("hard_music.json", 3, "vabench_acoustics_music"))
    items.extend(_load_vabench_bucket("hard_complex_acoustic_scene.json", 3, "vabench_acoustics_music"))
    items.extend(_load_vabench_bucket("easy_natural_environment.json", 3, "vabench_acoustics_music"))
    assert len(items) == 25
    return items


def build() -> None:
    PROMPTS_DIR.mkdir(parents=True, exist_ok=True)
    vb_25, vb_sha = _select_vbench_25()
    vb2_25 = _select_vbench2_25()
    va_speech_25, va_sha = _select_vabench_speech_sync_25()
    va_acoust_25 = _select_vabench_acoustics_music_25()

    all_raw = vb_25 + vb2_25 + va_speech_25 + va_acoust_25
    assert len(all_raw) == 100

    entries: list[dict[str, Any]] = []
    for idx, item in enumerate(all_raw):
        entries.append(
            {
                "sample_id": f"eval_{idx:03d}",
                "index": idx,
                "category": item["group"],
                "seed": 1000 + idx,
                "source_benchmark": item["source_benchmark"],
                "source_repo": item["source_repo"],
                "source_file": item["source_file"],
                "source_index": item["source_index"],
                "primary_dimension": item["primary_dimension"],
                "dimensions": item["dimensions"],
                "raw_prompt_en": item["raw_prompt_en"],
                "augmented_prompt_en": item["augmented_prompt_en"],
                "raw_prompt_vision": item["raw_prompt_vision"],
                "raw_prompt_audio": item["raw_prompt_audio"],
                "prompt_json": item["prompt_json"],
            }
        )

    # Balanced 16-prompt dev slice (4 per group) & 4-prompt probe (1 per group)
    eval16 = [entries[g * 25 + i] for g in range(4) for i in range(4)]
    probe4 = [entries[g * 25] for g in range(4)]

    (PROMPTS_DIR / "f1_eval100.json").write_text(json.dumps(entries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (PROMPTS_DIR / "f1_eval16.json").write_text(json.dumps(eval16, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (PROMPTS_DIR / "f1_probe4.json").write_text(json.dumps(probe4, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    manifest = {
        "suite_name": "F1-Hybrid-Public-100",
        "total_prompts": len(entries),
        "dev_slice_prompts": len(eval16),
        "probe_slice_prompts": len(probe4),
        "sources": {
            "VBench": {
                "repo": "https://github.com/Vchitect/VBench",
                "commit_sha": vb_sha,
                "count": 25,
                "indices": "eval_000..eval_024",
            },
            "VBench-2.0": {
                "repo": "https://github.com/Vchitect/VBench",
                "commit_sha": vb_sha,
                "count": 25,
                "indices": "eval_025..eval_049",
            },
            "VABench": {
                "repo": "https://github.com/tanABCC/VABench",
                "paper": "https://arxiv.org/abs/2512.09299",
                "commit_sha": va_sha,
                "count": 50,
                "indices": "eval_050..eval_099",
            },
        },
        "probe4_summary": [
            {
                "sample_id": e["sample_id"],
                "source_benchmark": e["source_benchmark"],
                "primary_dimension": e["primary_dimension"],
                "raw_prompt_en": e["raw_prompt_en"][:140],
            }
            for e in probe4
        ],
    }
    (PROMPTS_DIR / "public_benchmark_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print("BUILT_PUBLIC_BENCHMARK_OK:")
    for s in manifest["probe4_summary"]:
        print(" ", s)


if __name__ == "__main__":
    build()
