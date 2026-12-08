#!/usr/bin/env python3
"""Curate F1's strictly disjoint, decontaminated Joint T2AV training prompt pools.

Follows 2025-2026 video & audio-video distillation best practices (CausVid, Self-Forcing,
AccVideo, FastVideo, LTX-2, Ovi, JavisDiT, MAGI-2):
  1. Zero benchmark contamination: Draws strictly from disjoint public corpora
     (OpenVidHD, MiraData, VidProM, JavisBench, TAVGBench) -- ZERO prompts from
     VBench, VBench-2.0, or VABench.
  2. Strict Eval Decontamination: Drops any candidate with exact match, 5-gram
     Jaccard >= 0.25, or TF-IDF cosine >= 0.72 against any prompt in f1_eval100.json.
  3. Quality & Motion Filtering: Rejects static/blank/dark/watermark/slideshow/low-aes
     captions, strips dataset boilerplate, and balances camera motion & motion scores.
  4. Two-Tier Prompt Strategy:
     - f1_train10k.json   (10,000 semantically deduplicated prompts for W2-T1 online DMD2)
     - f1_train1000.json  (1,000 stratified spherical k-means coreset prompts for W1-T4 ODE traces)
     - f1_train_pilot16.json (first 16 interleaved prompts: 4 per T2AV stratum)
  5. Balanced 4-Pillar Joint T2AV Stratification:
     - visual_dynamics_physics (30%: 300 ODE / 3,000 DMD2)
     - speech_lipsync_dialogue (25%: 250 ODE / 2,500 DMD2, with explicit MAGI-2 dialogue_lines)
     - foley_event_sync        (25%: 250 ODE / 2,500 DMD2)
     - music_rhythm_ambience   (20%: 200 ODE / 2,000 DMD2)
  6. Native MAGI-2 Director-JSON Alignment (qwen35.py:json_to_compact_markdown):
     75% Rich Director-JSON (with aesthetics, subjects/objects, action/motion timeline,
     audio_baseline, dialogue_lines) + 25% Compact Director-JSON so F1 generalizes across
     both dense director scripts and concise user prompts.

Ordering invariant: Both f1_train1000.json and f1_train10k.json are interleaved in
round-robin 20-item macro-blocks (6 Visual + 5 Speech + 5 Foley + 4 Music), with the
first 16 items strictly balanced 4+4+4+4, so any prefix slice [0:N] is stratified.
"""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import html
import json
import math
import os
import re
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROMPTS_DIR = ROOT / "prompts"
DEFAULT_RAW_DIR = Path(
    os.environ.get("F1_RAW_PROMPT_SOURCES_DIR", str(ROOT / ".cache/raw_prompt_sources"))
)

# Reject noisy, blank, low-visual, or prompt-artifact captions
BAD_SUBSTR_RE = re.compile(
    r"(completely dark|blank screen|black screen|no visual content|dvd cover|album cover|"
    r"thumbnail|watermark|subscribe|like and subscribe|screen recording|screenshot|powerpoint|"
    r"slideshow|static image|still image|text on screen|white background with text|qr code|"
    r"http://|https://|www\.|@|#[a-z0-9_]+|\bpromt\b|screen size|9:16|aspect ratio|"
    r"prompt:|negative prompt|--ar\b|--v\b|midjourney|stable diffusion|nsfw|nude|gore|bloody|"
    r"audio clip only|no sound|silent video|muted video|completely silent|"
    r"\bcreate\s+an?\b|\bgenerate\s+an?\b|\bdesign\s+an?\b|\bmake\s+an?\s+image\b|"
    r"\beye-catching\s+image\b|\blogo\b|\bposter\b|\bbanner\b|\binfographic\b|\bfont\b)",
    re.IGNORECASE,
)

# Clean caption-dataset boilerplate prefixes so MAGI-2 sees native scene descriptions
BOILERPLATE_PREFIX_RE = re.compile(
    r"^(?:in\s+(?:this|the)\s+(?:video|clip|scene|footage|image|frame|picture)[,\s]+|"
    r"(?:this|the)\s+(?:video|clip|footage|audio\s+clip|audio|scene)\s+"
    r"(?:shows|showcases|features|captures|depicts|presents|displays|begins\s+with)\s+|"
    r"there\s+is\s+(?:a\s+sound\s+of|the\s+sound\s+of)\s+)",
    re.IGNORECASE,
)

MIRADATA_WRAP_RE = re.compile(r"^\[\|\|\|[^|]*\|\|\|[^|]*\|\|\|\s*(.*?)\s*\|\|\|,?\]$", re.DOTALL)

SPEECH_KW_RE = re.compile(
    r"\b(speaking|speaks|talking|talks|speech|interview|news anchor|presenter|lecturer|"
    r"host|reporter|explaining|explains|conversation|discussing|chatting|narrating|"
    r"introducing|podcast|vlogger|commentator|addressing|monologue|dialogue)\b",
    re.IGNORECASE,
)
VISIBLE_HUMAN_RE = re.compile(
    r"\b(man|woman|person|boy|girl|child|speaker|presenter|host|reporter|chef|teacher|"
    r"doctor|scientist|musician|singer|actor|actress|people|couple|friends|lady|gentleman|"
    r"young man|young woman|elderly|hostess|interviewer|student|instructor)\b",
    re.IGNORECASE,
)
FOLEY_KW_RE = re.compile(
    r"\b(footsteps|clapping|applause|knocking|barking|hammer|hammering|sawing|drilling|"
    r"engine|motorcycle|car|truck|train|airplane|helicopter|splash|splashing|pouring|rain|"
    r"thunder|fire|crackling|glass|shatter|door|slam|bell|whistle|typing|keyboard|chopping|"
    r"cutting|sizzling|frying|boiling|crash|explosion|roar|chirping|meow|rooster|galloping|"
    r"bouncing|skateboard|basketball|tennis|bowling|hitting|striking|gunshot|fireworks|"
    r"vacuum|blender|chainsaw|clock ticking|camera shutter|zipper|tearing|crunching)\b",
    re.IGNORECASE,
)
MUSIC_KW_RE = re.compile(
    r"\b(guitar|piano|violin|cello|drums|drum|drumming|orchestra|concert|band|melody|"
    r"instrumental|saxophone|flute|trumpet|accordion|harp|ukulele|banjo|bass|synthesizer|"
    r"singing|choir|opera|dancing|dance|ballet|waltz|hip-hop|jazz|rock music|classical music|"
    r"folk music|rhythm|beat|percussion|cymbal|tambourine|harmonica)\b",
    re.IGNORECASE,
)
ACTION_VERB_RE = re.compile(
    r"\b(walk|run|jump|fly|drive|ride|swim|dance|play|cook|pour|cut|chop|build|paint|write|"
    r"climb|ski|surf|skate|spin|turn|open|close|fall|drop|throw|catch|kick|hit|swing|glide|"
    r"flow|crash|splash|burn|glow|sway|drift|zoom|pan|tilt|track|follow|move|rise|soar|"
    r"roll|bounce|shake|clap|wave|smile|laugh|talk|speak|sing|stride|stroll|race|leap)\w*\b",
    re.IGNORECASE,
)

# Diverse, realistic, natural spoken dialogue pairs (first half / second half of 10s clip)
# matched to visual scene domain so lip-sync Teacher rollouts articulate crisp natural English.
DOMAIN_DIALOGUES: dict[str, list[tuple[str, str]]] = {
    "kitchen_food": [
        ("First, let the pan heat up gently until the butter begins to shimmer around the edges.",
         "Now fold in the fresh herbs and garlic so the aroma opens up right away."),
        ("The secret to a crisp crust is keeping the dough hydrated and the oven piping hot.",
         "Listen closely when you tap the bottom—that hollow sound means it is ready."),
        ("We slice the vegetables thin and even so every single piece cooks at the same pace.",
         "A squeeze of bright lemon at the very end brings the whole dish together."),
        ("I always toast the whole spices dry for thirty seconds before grinding them down.",
         "You can immediately smell the difference once the warm oils start to release."),
        ("Watch how the sauce thickens and coats the back of the wooden spoon smoothly.",
         "Turn off the burner now so it stays silky instead of breaking apart."),
        ("Start with cold water when simmering stock so the flavors extract slowly and cleanly.",
         "Skim the surface every few minutes and you will get a crystal clear broth."),
    ],
    "broadcast_news": [
        ("Good evening, and thank you for joining us for tonight's special live report.",
         "Our correspondents are tracking fast-developing updates across the region right now."),
        ("Breaking developments from the summit this morning as delegates finalize the new agreement.",
         "We will bring you live reactions from analysts as soon as the press briefing concludes."),
        ("Welcome back to the studio, where we are taking a closer look at this week's forecast.",
         "Expect clearing skies by midday tomorrow with cooler breezes moving in from the coast."),
        ("Here is what commuters need to know before heading out across the downtown corridor today.",
         "Transit officials say extra express trains are running every six minutes through the rush."),
        ("Tonight we examine how local engineers are redesigning neighborhood power grids for resilience.",
         "Earlier today I visited their testing facility to see the new battery arrays in action."),
        ("Thank you for staying with us—coming up next, our deep dive into the science behind the launch.",
         "Mission controllers confirm all telemetry checks remain green ahead of tomorrow's window."),
    ],
    "tech_science": [
        ("Let me walk you through what happens on this circuit board the moment power comes online.",
         "Notice how the signal stabilizes within milliseconds once the feedback loop locks in."),
        ("If you look closely at the microscope feed, you can see the crystal lattice forming in real time.",
         "Changing the temperature by just two degrees completely alters how these layers align."),
        ("Here is a quick side-by-side test comparing the prototype frame against the production version.",
         "The updated hinge cuts the total weight in half while feeling noticeably stiffer."),
        ("Today we are measuring airflow across the wing profile inside the small wind tunnel.",
         "Watch the smoke streamlines stay attached right past the trailing edge at higher speed."),
        ("Once we calibrate the optical sensor, the robotic arm tracks the target smoothly without jitter.",
         "That lets us repeat the exact same assembly motion thousands of times with sub-millimeter precision."),
        ("Look at the waveform on the monitor as we sweep the frequency upward step by step.",
         "Right at the resonance peak, the vibration amplitude jumps cleanly across every channel."),
    ],
    "outdoor_travel": [
        ("We reached the ridge just before sunrise, and the mist is finally lifting off the valley.",
         "Down below you can trace the winding river all the way toward the distant harbor."),
        ("Walking through this old market square, every corner has a different scent and rhythm.",
         "Let's head down the narrow stone alley ahead—that is where the traditional workshops are."),
        ("The trail gets steeper right after the wooden bridge, so take your time on the loose gravel.",
         "Once you clear the pine trees, the entire coastline opens up right in front of you."),
        ("You can hear the harbor bells echoing across the water as the morning ferries pull away.",
         "Even in late autumn, the sunlight off these brick facades feels remarkably warm."),
        ("Here at the botanical garden, the glass conservatory keeps rare mountain ferns thriving year-round.",
         "Step inside with me and notice how quickly the air turns cool and fragrant."),
        ("We stopped along the scenic overlook just as the storm clouds started breaking on the horizon.",
         "That shaft of golden light moving across the canyon floor only lasts a couple of minutes."),
    ],
    "music_stage": [
        ("Thank you all so much for coming out tonight—it feels incredible to share this stage with you.",
         "This next piece is something we wrote during a rainy week on the road last winter."),
        ("Listen to how the acoustic body resonates differently when you move your picking hand closer to the bridge.",
         "That brighter harmonic edge cuts cleanly right through the rest of the ensemble."),
        ("Before we start the second movement, let's check the tempo together so the entrance lands squarely.",
         "Keep the phrasing light through the opening bars and let the melody breathe."),
        ("What I love about playing live in a small room is how closely you feel the audience react.",
         "Every quiet pause carries twice as much energy when everyone is listening together."),
    ],
    "workshop_craft": [
        ("Always follow the grain direction with the hand plane so the wood surface comes off glass-smooth.",
         "A thin curl like this tells you the blade edge is sharp and set to the right depth."),
        ("Center the clay firmly with steady palm pressure before you start lifting the walls upward.",
         "Keep your elbows anchored so the rim stays completely balanced as the wheel spins."),
        ("We lay down a soft wash of cobalt blue first while the heavy cotton paper is still damp.",
         "As the pigment drifts naturally into the fibers, the sky gradient forms on its own."),
        ("Tighten each bolt in a crisscross pattern so the aluminum plate seats flat against the frame.",
         "Give the wheel a quick spin afterward to make sure nothing rubs along the caliper."),
    ],
    "sports_fitness": [
        ("Keep your shoulders relaxed and your gaze focused straight ahead as you settle into your stride.",
         "Smooth, steady breathing lets you hold this pace cleanly through the final stretch."),
        ("Notice how the power starts from the ground up through the hips before the arms ever swing.",
         "Reset your stance between each repetition and focus on crisp, controlled balance."),
        ("Today we are drilling quick footwork transitions so changing direction feels completely effortless.",
         "Stay light on the balls of your feet and accelerate out of every single turn."),
    ],
    "general_conversation": [
        ("Honestly, I did not expect the project to come together this smoothly on the first try.",
         "Once everyone saw the working model, the whole room immediately started pitching new ideas."),
        ("Wait until you hear what happened when we finally opened the old wooden chest in the attic.",
         "Inside were handwritten maps and photographs going back nearly seventy years."),
        ("The most helpful habit I learned this year is writing down three clear priorities every morning.",
         "It keeps the whole afternoon calm even when unexpected requests start rolling in."),
        ("If you pay attention to small details right at the beginning, everything later clicks into place.",
         "That is why taking five extra minutes to plan always pays off in the end."),
        ("I remember sitting right by this window last spring wondering how the year would unfold.",
         "Looking back now, taking that leap turned out to be the best decision we could have made."),
        ("Let me show you the exact step that usually trips people up the first time they try this.",
         "Once you see how the two pieces line up, it makes complete sense immediately."),
        ("Thanks for stopping by today—grab a seat and tell me how the new neighborhood has been treating you.",
         "We have been meaning to catch up properly ever since you got back from the trip."),
        ("That is a great question, and the short answer is actually much simpler than people think.",
         "It really comes down to timing, consistency, and listening carefully to what is happening around you."),
    ],
}


def _clean_text(s: str) -> str:
    if not s:
        return ""
    s = html.unescape(s).strip()
    m = MIRADATA_WRAP_RE.match(s)
    if m:
        s = m.group(1).strip()
    s = re.sub(r"\s+", " ", s).strip()
    s = BOILERPLATE_PREFIX_RE.sub("", s).strip()
    if s and s[0].islower():
        s = s[0].upper() + s[1:]
    return s


def _norm_key(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def _fivegrams(s: str) -> set[str]:
    toks = _norm_key(s).split()
    if len(toks) < 5:
        return {" ".join(toks)} if toks else set()
    return {" ".join(toks[i : i + 5]) for i in range(len(toks) - 4)}


def _extract_quotes(s: str) -> list[str]:
    q = re.findall(r'"([^"]{8,180})"', s)
    if not q:
        q = re.findall(r"“([^”]{8,180})”", s)
    return [x.strip() for x in q if len(x.strip().split()) >= 3]


def _pick_domain_dialogue(text: str, seed_idx: int) -> tuple[str, str]:
    low = text.lower()
    if any(k in low for k in ("kitchen", "cook", "chef", "bake", "food", "recipe", "pan", "dish", "bread")):
        dom = "kitchen_food"
    elif any(k in low for k in ("news", "anchor", "studio", "broadcast", "reporter", "desk", "weather", "microphone")):
        dom = "broadcast_news"
    elif any(k in low for k in ("lab", "science", "computer", "robot", "circuit", "tech", "engineer", "screen", "board", "whiteboard")):
        dom = "tech_science"
    elif any(k in low for k in ("mountain", "beach", "park", "street", "city", "forest", "river", "trail", "market", "garden", "outdoor", "lake")):
        dom = "outdoor_travel"
    elif any(k in low for k in ("stage", "concert", "guitar", "piano", "sing", "band", "music", "audience")):
        dom = "music_stage"
    elif any(k in low for k in ("wood", "clay", "pottery", "paint", "workshop", "carpent", "tool", "craft", "canvas", "garage")):
        dom = "workshop_craft"
    elif any(k in low for k in ("gym", "run", "workout", "sport", "coach", "fitness", "yoga", "track", "field")):
        dom = "sports_fitness"
    else:
        dom = "general_conversation"
    pool = DOMAIN_DIALOGUES[dom]
    return pool[seed_idx % len(pool)]


def _infer_speaker_attrs(text: str) -> tuple[str, dict[str, str]]:
    low = text.lower()
    gender = "unspecified"
    if re.search(r"\b(woman|girl|lady|female|she|her|actress|hostess|mother)\b", low):
        gender = "female"
    elif re.search(r"\b(man|boy|gentleman|male|he|his|actor|father)\b", low):
        gender = "male"
    age = "adult"
    if re.search(r"\b(child|kid|boy|girl|toddler)\b", low):
        age = "child"
    elif re.search(r"\b(young|teen|student)\b", low):
        age = "young adult"
    elif re.search(r"\b(elderly|older|senior|grandfather|grandmother)\b", low):
        age = "older adult"
    tag = "Speaker_1"
    return tag, {"gender": gender, "age_group": age}


def _split_two_segments(text: str) -> tuple[str, str]:
    sents = [x.strip() for x in re.split(r"(?<=[.!?])\s+", text.strip()) if x.strip()]
    if len(sents) >= 2:
        mid = max(1, len(sents) // 2)
        return " ".join(sents[:mid]), " ".join(sents[mid:])
    return text.strip(), f"Continuous dynamic progression of the scene: {text.strip()}"


def _build_director_json(
    *,
    stratum: str,
    context: str,
    visual_desc: str,
    audio_ambience: str,
    rich_mode: bool,
    style_hint: str = "",
    camera_hint: str = "",
    subject_hint: str = "",
    background_hint: str = "",
    is_speech: bool = False,
    seed_idx: int = 0,
) -> dict[str, Any]:
    """Construct MAGI-2 native Director-JSON matching qwen35.py:json_to_compact_markdown."""
    full_visual = visual_desc.strip()
    if camera_hint and camera_hint.lower() not in full_visual.lower():
        full_visual = f"{full_visual.rstrip('.')} Camera motion: {camera_hint.strip()}."
    if background_hint and len(full_visual) < 320 and background_hint.lower()[:40] not in full_visual.lower():
        full_visual = f"{full_visual.rstrip('.')} Setting: {background_hint.strip()}"

    seg1_desc, seg2_desc = _split_two_segments(full_visual)

    speakers: list[str] = []
    language = ""
    d1: list[dict[str, str]] = []
    d2: list[dict[str, str]] = []
    speaker_tag, sp_attrs = _infer_speaker_attrs(full_visual)

    if is_speech:
        language = "English"
        speakers = [speaker_tag]
        quotes = _extract_quotes(full_visual)
        if len(quotes) >= 2:
            line1, line2 = quotes[0], quotes[1]
        elif len(quotes) == 1:
            line1 = quotes[0]
            _, line2 = _pick_domain_dialogue(full_visual, seed_idx)
        else:
            line1, line2 = _pick_domain_dialogue(full_visual, seed_idx)
        d1 = [{"speaker": speaker_tag, "text": line1, "timestamp": "00:00.5-00:04.8"}]
        d2 = [{"speaker": speaker_tag, "text": line2, "timestamp": "00:05.2-00:09.5"}]

    style_val = style_hint.strip() if style_hint else "naturalistic 1080p live-action cinematography, crisp lighting and realistic textures"
    mood_val = "expressive, grounded, physically coherent atmosphere"
    color_val = "balanced natural color palette with realistic contrast"

    global_layer: dict[str, Any] = {
        "context": context,
        "description": full_visual,
        "aesthetics": {
            "style": style_val,
            "mood_atmosphere": mood_val,
        },
        "audio_baseline": {
            "ambience": audio_ambience.strip(),
            "dialogue": {
                "language": language,
                "speaker_tags": speakers,
            },
        },
        "video_metadata": {"duration": 10.0, "aspect_ratio": "16:9"},
    }

    seg1: dict[str, Any] = {
        "segment_basic_info": {
            "timestamp_range": "00:00.0-00:05.0",
            "segment_description": seg1_desc,
        },
        "audio": {"dialogue_lines": d1},
    }
    seg2: dict[str, Any] = {
        "segment_basic_info": {
            "timestamp_range": "00:05.0-00:10.0",
            "segment_description": seg2_desc,
        },
        "audio": {"dialogue_lines": d2},
    }

    if rich_mode:
        global_layer["aesthetics"]["color_scheme"] = color_val
        if is_speech or VISIBLE_HUMAN_RE.search(full_visual):
            subj_desc = subject_hint.strip() if subject_hint else seg1_desc[:180]
            global_layer["alive_subjects_static"] = [
                {
                    "subject_id": speaker_tag if is_speech else "Subject_1",
                    "description": subj_desc,
                    "position": "foreground center-frame",
                    "orientation": "facing camera" if is_speech else "natural dynamic framing",
                    "visual_attributes": sp_attrs,
                }
            ]
            seg1["alive_subjects"] = [
                {
                    "subject_id": speaker_tag if is_speech else "Subject_1",
                    "action": {
                        "primary_action": "speaking clearly on camera with natural gestures" if is_speech else seg1_desc[:140],
                        "interaction": "direct synchronized audio-visual movement",
                        "facial_expression": "engaged, expressive, natural lip movement" if is_speech else "natural expressive reaction",
                    },
                }
            ]
            seg2["alive_subjects"] = [
                {
                    "subject_id": speaker_tag if is_speech else "Subject_1",
                    "action": {
                        "primary_action": "continuing natural speech and subtle head motion" if is_speech else seg2_desc[:140],
                        "interaction": "continuous physical interaction with environment",
                        "facial_expression": "consistent natural expression and clear articulation" if is_speech else "steady natural expression",
                    },
                }
            ]
        else:
            obj_desc = subject_hint.strip() if subject_hint else seg1_desc[:160]
            global_layer["objects_static"] = [
                {
                    "object_id": "Primary_Element_1",
                    "description": obj_desc,
                    "shape_and_color": "natural physical form and realistic material detail",
                    "position": "central visual focus",
                }
            ]
            seg1["objects"] = [
                {
                    "object_id": "Primary_Element_1",
                    "dynamic_state": {
                        "state_change": seg1_desc[:140],
                        "motion_detail": camera_hint.strip() if camera_hint else "smooth continuous physical motion",
                    },
                }
            ]
            seg2["objects"] = [
                {
                    "object_id": "Primary_Element_1",
                    "dynamic_state": {
                        "state_change": seg2_desc[:140],
                        "motion_detail": "sustained coherent motion and realistic acoustic-physical response",
                    },
                }
            ]

    return {
        "global_layer": global_layer,
        "dynamic_layer": {"timeline_segments": [seg1, seg2]},
        "reference_layer": [],
    }


def _build_tfidf_embeddings(texts: list[str], dim: int = 512, vocab_buckets: int = 65536) -> np.ndarray:
    """Fast deterministic IDF-weighted word+bigram signed feature-hashed embeddings (pure numpy)."""
    n = len(texts)
    token_feats: list[dict[int, float]] = []
    df = np.zeros(vocab_buckets, dtype=np.int32)

    for t in texts:
        toks = _norm_key(t).split()
        feats: dict[int, float] = {}
        for w in toks:
            if len(w) >= 2:
                h = int(hashlib.blake2b(w.encode("utf-8"), digest_size=4).hexdigest(), 16) % vocab_buckets
                feats[h] = feats.get(h, 0.0) + 1.0
        for a, b in zip(toks, toks[1:]):
            bg = f"{a}_{b}"
            h = int(hashlib.blake2b(bg.encode("utf-8"), digest_size=4).hexdigest(), 16) % vocab_buckets
            feats[h] = feats.get(h, 0.0) + 1.2
        for col in feats:
            df[col] += 1
        token_feats.append(feats)

    idf = np.log((n + 1.0) / (df.astype(np.float32) + 1.0)) + 1.0
    # Signed random projection via deterministic hash -> (dim,) per vocab bucket (2 projections/token)
    rng = np.random.default_rng(12345)
    bucket_col1 = rng.integers(0, dim, size=vocab_buckets, dtype=np.int32)
    bucket_sgn1 = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=vocab_buckets)
    bucket_col2 = rng.integers(0, dim, size=vocab_buckets, dtype=np.int32)
    bucket_sgn2 = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=vocab_buckets)

    Z = np.zeros((n, dim), dtype=np.float32)
    for i, feats in enumerate(token_feats):
        if not feats:
            continue
        cols = np.fromiter(feats.keys(), dtype=np.int32, count=len(feats))
        cnts = np.fromiter(feats.values(), dtype=np.float32, count=len(feats))
        w = (1.0 + np.log(cnts)) * idf[cols]
        np.add.at(Z[i], bucket_col1[cols], w * bucket_sgn1[cols])
        np.add.at(Z[i], bucket_col2[cols], w * bucket_sgn2[cols])

    norms = np.linalg.norm(Z, axis=1, keepdims=True)
    Z /= np.maximum(norms, 1e-8)
    return Z


def _dedup_against_eval_and_self(
    candidates: list[dict[str, Any]],
    eval_texts: list[str],
    eval_cos_thresh: float = 0.72,
    self_cos_thresh: float = 0.88,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Decontaminate candidates against eval100 AND remove intra-pool near-duplicates."""
    eval_norms = {_norm_key(t) for t in eval_texts}
    eval_5g = [_fivegrams(t) for t in eval_texts]

    stage1: list[dict[str, Any]] = []
    seen_norm: set[str] = set()
    dropped_exact = 0
    dropped_5g = 0
    for c in candidates:
        nk = _norm_key(c["dedup_text"])
        if not nk or nk in seen_norm or nk in eval_norms:
            dropped_exact += 1
            continue
        fg = _fivegrams(c["dedup_text"])
        if fg:
            leak = False
            for efg in eval_5g:
                if efg and len(fg & efg) / max(1, min(len(fg), len(efg))) >= 0.25:
                    leak = True
                    break
            if leak:
                dropped_5g += 1
                continue
        seen_norm.add(nk)
        stage1.append(c)

    all_texts = eval_texts + [c["dedup_text"] for c in stage1]
    Z = _build_tfidf_embeddings(all_texts, dim=512)
    Z_eval = Z[: len(eval_texts)]
    Z_cand = Z[len(eval_texts) :]

    # Max cosine to eval100
    max_eval_cos = (Z_cand @ Z_eval.T).max(axis=1)
    keep_eval_idx = np.where(max_eval_cos < eval_cos_thresh)[0]
    dropped_eval_cos = int(len(stage1) - len(keep_eval_idx))

    # Intra-pool greedy SemDeDup within each stratum
    kept_global_idx: list[int] = []
    dropped_self_cos = 0
    by_stratum: dict[str, list[int]] = collections.defaultdict(list)
    for idx in keep_eval_idx.tolist():
        by_stratum[stage1[idx]["stratum"]].append(idx)

    for strat, idxs in by_stratum.items():
        idxs.sort(key=lambda i: stage1[i]["quality_score"], reverse=True)
        accepted_rows: list[int] = []
        chunk = 1024
        for s in range(0, len(idxs), chunk):
            sub = idxs[s : s + chunk]
            Z_sub = Z_cand[sub]
            if accepted_rows:
                Z_acc = Z_cand[accepted_rows]
                sim_acc = (Z_sub @ Z_acc.T).max(axis=1)
            else:
                sim_acc = np.zeros(len(sub), dtype=np.float32)
            sim_in = Z_sub @ Z_sub.T
            local_kept: list[int] = []
            for j, gidx in enumerate(sub):
                if sim_acc[j] >= self_cos_thresh:
                    dropped_self_cos += 1
                    continue
                if local_kept and sim_in[j, local_kept].max() >= self_cos_thresh:
                    dropped_self_cos += 1
                    continue
                local_kept.append(j)
                accepted_rows.append(gidx)
        kept_global_idx.extend(accepted_rows)

    kept_cands = []
    for gidx in kept_global_idx:
        c = dict(stage1[gidx])
        c["max_cos_to_eval100"] = round(float(max_eval_cos[gidx]), 4)
        c["_emb"] = Z_cand[gidx]
        kept_cands.append(c)

    stats = {
        "raw_candidates": len(candidates),
        "dropped_exact_or_dup": dropped_exact,
        "dropped_5gram_eval_leak": dropped_5g,
        "dropped_cos_eval_leak": dropped_eval_cos,
        "dropped_intra_pool_semdedup": dropped_self_cos,
        "surviving_clean": len(kept_cands),
        "max_eval100_cos_surviving": round(float(max((c["max_cos_to_eval100"] for c in kept_cands), default=0.0)), 4),
    }
    return kept_cands, stats


def _spherical_kmeans_coreset(
    items: list[dict[str, Any]],
    k: int,
    seed: int = 42,
    iters: int = 12,
) -> list[dict[str, Any]]:
    """Select K maximally diverse, high-quality medoids via spherical k-means++."""
    if len(items) <= k:
        return list(items)
    rng = np.random.default_rng(seed)
    Z = np.stack([it["_emb"] for it in items], axis=0).astype(np.float32)
    n, dim = Z.shape

    # Seeded farthest-point initialization
    centers = np.empty((k, dim), dtype=np.float32)
    first = int(rng.integers(0, n))
    centers[0] = Z[first]
    max_sim = Z @ centers[0]
    for c_idx in range(1, k):
        dists = np.maximum(1.0 - max_sim, 1e-6)
        pick = int(np.argmax(dists))
        centers[c_idx] = Z[pick]
        max_sim = np.maximum(max_sim, Z @ centers[c_idx])

    labels = np.zeros(n, dtype=np.int32)
    for _ in range(iters):
        sims = Z @ centers.T
        labels = np.argmax(sims, axis=1).astype(np.int32)
        for c_idx in range(k):
            mask = np.where(labels == c_idx)[0]
            if mask.size > 0:
                mean_v = Z[mask].mean(axis=0)
                nrm = float(np.linalg.norm(mean_v))
                if nrm > 1e-8:
                    centers[c_idx] = mean_v / nrm

    chosen_indices: list[int] = []
    chosen_set: set[int] = set()
    sims_final = Z @ centers.T
    for c_idx in range(k):
        members = np.where(labels == c_idx)[0]
        if members.size == 0:
            continue
        best_i = max(
            members.tolist(),
            key=lambda i: float(sims_final[i, c_idx]) + 0.12 * float(items[i]["quality_score"]),
        )
        if best_i not in chosen_set:
            chosen_set.add(best_i)
            chosen_indices.append(best_i)

    if len(chosen_indices) < k:
        rem = [i for i in range(n) if i not in chosen_set]
        rem.sort(key=lambda i: float(items[i]["quality_score"]), reverse=True)
        for i in rem:
            chosen_indices.append(i)
            if len(chosen_indices) >= k:
                break

    return [items[i] for i in chosen_indices[:k]]


def _load_candidates(raw_dir: Path, seed: int = 42) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    cands: list[dict[str, Any]] = []

    def _valid(txt: str, min_len: int = 55, max_len: int = 900) -> bool:
        if not txt or len(txt) < min_len or len(txt) > max_len:
            return False
        if BAD_SUBSTR_RE.search(txt):
            return False
        # Require mostly ASCII English characters
        ascii_ratio = sum(1 for ch in txt if ord(ch) < 128) / max(1, len(txt))
        return ascii_ratio >= 0.94

    # -------------------------------------------------------------------------
    # 1. OpenVidHD -> Visual Dynamics (balanced across camera motion + motion score)
    #    + Talking-person clips for Speech stratum
    # -------------------------------------------------------------------------
    ov_path = raw_dir / "OpenVidHD_head40m.csv"
    ov_by_cam: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    ov_speech: list[dict[str, Any]] = []
    with open(ov_path, newline="", encoding="utf-8", errors="ignore") as f:
        for idx, r in enumerate(csv.DictReader(f)):
            cap = _clean_text(r.get("caption", ""))
            if not _valid(cap, min_len=85, max_len=750):
                continue
            try:
                aes = float(r.get("aesthetic score") or 0)
                mot = float(r.get("motion score") or 0)
                tc = float(r.get("temporal consistency score") or 0)
            except ValueError:
                continue
            if aes < 5.5 or mot < 2.2 or tc < 0.96:
                continue
            cam = (r.get("camera motion") or "static").strip()
            qscore = min(1.0, (aes - 5.0) / 2.5) * 0.5 + min(1.0, math.log1p(mot) / 3.5) * 0.5
            if SPEECH_KW_RE.search(cap) and VISIBLE_HUMAN_RE.search(cap):
                ov_speech.append(
                    {
                        "stratum": "speech_lipsync_dialogue",
                        "source_dataset": "OpenVidHD",
                        "source_id": r.get("video", f"ov_{idx}"),
                        "sub_tag": f"speech_cam_{cam}",
                        "visual_text": cap,
                        "audio_text": "Clear natural human speech synchronized with subtle room or environmental ambience.",
                        "camera_hint": "" if cam in ("static", "Undetermined") else cam.replace("_", " "),
                        "style_hint": "",
                        "subject_hint": "",
                        "background_hint": "",
                        "dedup_text": cap,
                        "quality_score": qscore + 0.1,
                        "is_speech": True,
                    }
                )
            elif ACTION_VERB_RE.search(cap):
                bucket = "static" if cam in ("static", "Undetermined") else cam
                ov_by_cam[bucket].append(
                    {
                        "stratum": "visual_dynamics_physics",
                        "source_dataset": "OpenVidHD",
                        "source_id": r.get("video", f"ov_{idx}"),
                        "sub_tag": f"cam_{bucket}",
                        "visual_text": cap,
                        "audio_text": f"Natural realistic environmental ambient sound and subtle foley matching the scene: {cap[:180]}",
                        "camera_hint": "" if bucket == "static" else bucket.replace("_", " "),
                        "style_hint": "",
                        "subject_hint": "",
                        "background_hint": "",
                        "dedup_text": cap,
                        "quality_score": qscore,
                        "is_speech": False,
                    }
                )

    # Cap static camera to 35% of OpenVidHD visual candidates so dynamic camera motion is rich!
    ov_vis_sel: list[dict[str, Any]] = []
    for bucket, rows in ov_by_cam.items():
        rows.sort(key=lambda x: x["quality_score"], reverse=True)
        cap_n = 1200 if bucket == "static" else 600
        ov_vis_sel.extend(rows[:cap_n])
    cands.extend(ov_vis_sel)
    ov_speech.sort(key=lambda x: x["quality_score"], reverse=True)
    cands.extend(ov_speech[:2200])

    # -------------------------------------------------------------------------
    # 2. MiraData_9k -> Rich structured visual/camera/physics captions
    # -------------------------------------------------------------------------
    md_path = raw_dir / "miradata_v1_9k.csv"
    md_by_src: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    with open(md_path, newline="", encoding="utf-8", errors="ignore") as f:
        for idx, r in enumerate(csv.DictReader(f)):
            dense = _clean_text(r.get("dense_caption", ""))
            cam = _clean_text(r.get("camera_caption", ""))
            style = _clean_text(r.get("style_caption", ""))
            obj = _clean_text(r.get("main_object_caption", ""))
            bg = _clean_text(r.get("background_caption", ""))
            if not _valid(dense, min_len=90, max_len=850):
                continue
            src = (r.get("source") or "other").strip()
            # Filter out overly game-y captions beyond a modest share
            is_3d = "3D engine" in src
            md_by_src[src].append(
                {
                    "stratum": "visual_dynamics_physics",
                    "source_dataset": "MiraData",
                    "source_id": r.get("clip_id", f"md_{idx}"),
                    "sub_tag": src[:32],
                    "visual_text": dense,
                    "audio_text": f"Immersive realistic stereo environmental ambience and physical foley matching: {dense[:180]}",
                    "camera_hint": cam[:180],
                    "style_hint": style[:160],
                    "subject_hint": obj[:180],
                    "background_hint": bg[:180],
                    "dedup_text": dense,
                    "quality_score": 0.72 if is_3d else 0.90,
                    "is_speech": False,
                }
            )
    for src, rows in md_by_src.items():
        idx_perm = rng.permutation(len(rows)).tolist()
        cap_n = 550 if "3D engine" in src else 1800
        cands.extend([rows[i] for i in idx_perm[:cap_n]])

    # -------------------------------------------------------------------------
    # 3. VidProM_head30m -> Clean real-world user T2V prompts (diverse imagination/motion)
    # -------------------------------------------------------------------------
    vp_path = raw_dir / "VidProM_head30m.csv"
    vp_rows: list[dict[str, Any]] = []
    with open(vp_path, newline="", encoding="utf-8", errors="ignore") as f:
        for idx, r in enumerate(csv.DictReader(f)):
            p = _clean_text(r.get("prompt", ""))
            if not _valid(p, min_len=55, max_len=360) or not ACTION_VERB_RE.search(p):
                continue
            try:
                max_tox = max(
                    float(r.get(k) or 1.0)
                    for k in ("toxicity", "obscene", "identity_attack", "insult", "threat", "sexual_explicit")
                )
            except ValueError:
                continue
            if max_tox >= 0.025:
                continue
            vp_rows.append(
                {
                    "stratum": "visual_dynamics_physics",
                    "source_dataset": "VidProM",
                    "source_id": r.get("uuid", f"vp_{idx}"),
                    "sub_tag": "user_dynamic_t2v",
                    "visual_text": p,
                    "audio_text": f"Natural cinematic stereo ambience and subtle motion sound effects matching: {p[:180]}",
                    "camera_hint": "",
                    "style_hint": "",
                    "subject_hint": "",
                    "background_hint": "",
                    "dedup_text": p,
                    "quality_score": 0.75 + min(0.2, len(p) / 1000.0),
                    "is_speech": False,
                }
            )
            if len(vp_rows) >= 6000:
                break
    vp_perm = rng.permutation(len(vp_rows)).tolist()
    cands.extend([vp_rows[i] for i in vp_perm[:2600]])

    # -------------------------------------------------------------------------
    # 4. JavisBench -> High-quality separate video_text + audio_text across
    #    Speech, Foley/Mechanical/Biological, and Music/Ambient
    # -------------------------------------------------------------------------
    jb_path = raw_dir / "JavisBench.csv"
    with open(jb_path, newline="", encoding="utf-8", errors="ignore") as f:
        for idx, r in enumerate(csv.DictReader(f)):
            vt = _clean_text(r.get("video_text", ""))
            at = _clean_text(r.get("audio_text", ""))
            if not _valid(vt, min_len=65, max_len=700) or not _valid(at, min_len=25, max_len=450):
                continue
            try:
                aes = float(r.get("aes") or 0)
                flow = float(r.get("flow") or 0)
            except ValueError:
                continue
            if aes < 4.75 or flow < 1.5:
                continue
            c1 = (r.get("cat1_title") or "").strip()
            c2 = (r.get("cat2_title") or "").strip()
            qscore = min(1.0, (aes - 4.3) / 1.8) * 0.55 + min(1.0, math.log1p(flow) / 3.2) * 0.45 + 0.15

            if "Speech" in c2 and VISIBLE_HUMAN_RE.search(vt):
                stratum, is_sp = "speech_lipsync_dialogue", True
            elif ("Mechanical" in c2 or "Biological" in c2 or FOLEY_KW_RE.search(at)) and "Musical" not in c2:
                stratum, is_sp = "foley_event_sync", False
            elif "Musical" in c2 or "Ambient" in c2 or MUSIC_KW_RE.search(at):
                stratum, is_sp = "music_rhythm_ambience", False
            else:
                stratum, is_sp = "foley_event_sync", False

            cands.append(
                {
                    "stratum": stratum,
                    "source_dataset": "JavisBench",
                    "source_id": r.get("id", f"jb_{idx}"),
                    "sub_tag": f"{c1}|{c2}"[:48],
                    "visual_text": vt,
                    "audio_text": at,
                    "camera_hint": "",
                    "style_hint": "2D animation" if "2D" in c1 else ("3D animation" if "3D" in c1 else ""),
                    "subject_hint": "",
                    "background_hint": "",
                    "dedup_text": f"{vt} {at}",
                    "quality_score": qscore,
                    "is_speech": is_sp,
                }
            )

    # -------------------------------------------------------------------------
    # 5. TAVGBench -> 10-second joint audio-video captions for Speech, Foley & Music
    # -------------------------------------------------------------------------
    tavg_path = raw_dir / "TAVGBench_head40m.txt"
    tavg_buckets: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    with open(tavg_path, encoding="utf-8", errors="ignore") as f:
        for idx, raw_line in enumerate(f):
            parts = raw_line.strip().split(None, 1)
            if len(parts) != 2:
                continue
            vid_id, cap_raw = parts
            cap = _clean_text(cap_raw)
            if not _valid(cap, min_len=95, max_len=750):
                continue
            has_sp = bool(SPEECH_KW_RE.search(cap) and VISIBLE_HUMAN_RE.search(cap))
            has_foley = bool(FOLEY_KW_RE.search(cap))
            has_music = bool(MUSIC_KW_RE.search(cap))

            if has_foley and not has_music and len(tavg_buckets["foley_event_sync"]) < 6000:
                tavg_buckets["foley_event_sync"].append(
                    {
                        "stratum": "foley_event_sync",
                        "source_dataset": "TAVGBench",
                        "source_id": vid_id,
                        "sub_tag": "tavg_foley_10s",
                        "visual_text": cap,
                        "audio_text": cap,
                        "camera_hint": "",
                        "style_hint": "",
                        "subject_hint": "",
                        "background_hint": "",
                        "dedup_text": cap,
                        "quality_score": 0.78 + min(0.18, len(cap) / 1500.0),
                        "is_speech": False,
                    }
                )
            elif has_music and len(tavg_buckets["music_rhythm_ambience"]) < 5000:
                tavg_buckets["music_rhythm_ambience"].append(
                    {
                        "stratum": "music_rhythm_ambience",
                        "source_dataset": "TAVGBench",
                        "source_id": vid_id,
                        "sub_tag": "tavg_music_10s",
                        "visual_text": cap,
                        "audio_text": cap,
                        "camera_hint": "",
                        "style_hint": "",
                        "subject_hint": "",
                        "background_hint": "",
                        "dedup_text": cap,
                        "quality_score": 0.78 + min(0.18, len(cap) / 1500.0),
                        "is_speech": False,
                    }
                )
            elif has_sp and len(tavg_buckets["speech_lipsync_dialogue"]) < 6000:
                tavg_buckets["speech_lipsync_dialogue"].append(
                    {
                        "stratum": "speech_lipsync_dialogue",
                        "source_dataset": "TAVGBench",
                        "source_id": vid_id,
                        "sub_tag": "tavg_speech_10s",
                        "visual_text": cap,
                        "audio_text": cap,
                        "camera_hint": "",
                        "style_hint": "",
                        "subject_hint": "",
                        "background_hint": "",
                        "dedup_text": cap,
                        "quality_score": 0.76 + min(0.18, len(cap) / 1500.0),
                        "is_speech": True,
                    }
                )
            if (
                len(tavg_buckets["foley_event_sync"]) >= 6000
                and len(tavg_buckets["music_rhythm_ambience"]) >= 5000
                and len(tavg_buckets["speech_lipsync_dialogue"]) >= 6000
            ):
                break
    for rows in tavg_buckets.values():
        cands.extend(rows)

    return cands


def _interleave_stratified(
    by_stratum: dict[str, list[dict[str, Any]]],
    quotas_per_20: list[tuple[str, int]],
    total: int,
    prefix16_equal: bool = True,
) -> list[dict[str, Any]]:
    """Interleave items cleanly: first 16 are 4+4+4+4 balanced, rest follow exact 6:5:5:4 ratio."""
    queues = {k: list(v) for k, v in by_stratum.items()}
    out: list[dict[str, Any]] = []
    order = [k for k, _ in quotas_per_20]

    if prefix16_equal and total >= 16:
        for _ in range(4):
            for k in order:
                if queues[k]:
                    out.append(queues[k].pop(0))

    while len(out) < total:
        progressed = False
        for k, q in quotas_per_20:
            for _ in range(q):
                if len(out) >= total:
                    break
                if queues[k]:
                    out.append(queues[k].pop(0))
                    progressed = True
        if not progressed:
            break
    return out[:total]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build F1's disjoint curated training prompt pools")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--eval-json", type=Path, default=PROMPTS_DIR / "f1_eval100.json")
    parser.add_argument("--out-dir", type=Path, default=PROMPTS_DIR)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    eval_entries = json.loads(args.eval_json.read_text(encoding="utf-8"))
    eval_texts = [
        f"{e.get('raw_prompt_en', '')} {e.get('augmented_prompt_en', '')} {e.get('raw_prompt_audio', '')}".strip()
        for e in eval_entries
    ]

    print(f"[build_train_prompts] Loading disjoint source pools from {args.raw_dir}...", flush=True)
    raw_cands = _load_candidates(args.raw_dir, seed=args.seed)
    raw_counts = collections.Counter((c["stratum"], c["source_dataset"]) for c in raw_cands)
    print("[build_train_prompts] Raw filtered candidates by (stratum, source):")
    for k, v in sorted(raw_counts.items()):
        print(f"  {k[0]:26s} | {k[1]:12s} : {v}")

    print("[build_train_prompts] Running eval100 decontamination (cos<0.50, 5g<0.25) + SemDeDup (cos<0.72)...", flush=True)
    clean_cands, dedup_stats = _dedup_against_eval_and_self(
        raw_cands, eval_texts, eval_cos_thresh=0.50, self_cos_thresh=0.72
    )
    print("[build_train_prompts] Decontamination & SemDeDup stats:", json.dumps(dedup_stats, indent=2), flush=True)

    # Group surviving clean candidates by stratum
    by_stratum_clean: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for c in clean_cands:
        by_stratum_clean[c["stratum"]].append(c)

    # Targets: 10,000 DMD2 pool (30/25/25/20) and 1,000 ODE coreset (300/250/250/200)
    quotas_10k = [
        ("visual_dynamics_physics", 3000),
        ("speech_lipsync_dialogue", 2500),
        ("foley_event_sync", 2500),
        ("music_rhythm_ambience", 2000),
    ]
    quotas_1k = [
        ("visual_dynamics_physics", 300),
        ("speech_lipsync_dialogue", 250),
        ("foley_event_sync", 250),
        ("music_rhythm_ambience", 200),
    ]
    ratio_20 = [
        ("visual_dynamics_physics", 6),
        ("speech_lipsync_dialogue", 5),
        ("foley_event_sync", 5),
        ("music_rhythm_ambience", 4),
    ]

    # Step A: Select 10,000 balanced diverse DMD2 pool (balancing sources within each stratum)
    pool10k_by_s: dict[str, list[dict[str, Any]]] = {}
    for strat, q10k in quotas_10k:
        avail = by_stratum_clean[strat]
        assert len(avail) >= q10k, f"Stratum {strat} only has {len(avail)} surviving clean prompts (< {q10k})"
        # Balance sub-sources inside each stratum so no single source monopolizes
        by_src: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for item in avail:
            by_src[item["source_dataset"]].append(item)
        for rows in by_src.values():
            rows.sort(key=lambda x: x["quality_score"], reverse=True)
        # Round-robin across sources up to q10k (prioritizing higher quality)
        sel: list[dict[str, Any]] = []
        src_keys = sorted(by_src.keys())
        ptrs = {sk: 0 for sk in src_keys}
        while len(sel) < q10k:
            added = False
            for sk in src_keys:
                if ptrs[sk] < len(by_src[sk]) and len(sel) < q10k:
                    sel.append(by_src[sk][ptrs[sk]])
                    ptrs[sk] += 1
                    added = True
            if not added:
                break
        pool10k_by_s[strat] = sel

    # Step B: Select 1,000 ODE coreset via Source-Balanced Stratified Spherical k-Means++
    # (prevents shorter user prompts from hogging clusters over dense multi-sentence captions)
    print("[build_train_prompts] Running source-balanced stratified spherical k-Means++ (K=1,000)...", flush=True)
    sub_quotas_1k: dict[str, dict[str, int]] = {
        "visual_dynamics_physics": {"OpenVidHD": 120, "MiraData": 100, "VidProM": 80},
        "speech_lipsync_dialogue": {"TAVGBench": 115, "OpenVidHD": 95, "JavisBench": 40},
        "foley_event_sync": {"TAVGBench": 140, "JavisBench": 110},
        "music_rhythm_ambience": {"TAVGBench": 100, "JavisBench": 100},
    }
    coreset1k_by_s: dict[str, list[dict[str, Any]]] = {}
    for strat, q1k in quotas_1k:
        by_src_pool: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for item in pool10k_by_s[strat]:
            by_src_pool[item["source_dataset"]].append(item)
        picked_strat: list[dict[str, Any]] = []
        for src_name, sq in sub_quotas_1k[strat].items():
            sub_items = by_src_pool[src_name]
            k_take = min(sq, len(sub_items))
            picked_strat.extend(_spherical_kmeans_coreset(sub_items, k=k_take, seed=args.seed + q1k + sq))
        # Interleave sub-sources within the stratum so any prefix slice gets all sources
        by_src_picked: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for item in picked_strat:
            by_src_picked[item["source_dataset"]].append(item)
        interleaved_strat: list[dict[str, Any]] = []
        skeys = sorted(by_src_picked.keys())
        while len(interleaved_strat) < len(picked_strat):
            for sk in skeys:
                if by_src_picked[sk]:
                    interleaved_strat.append(by_src_picked[sk].pop(0))
        assert len(interleaved_strat) == q1k, f"{strat}: expected {q1k}, got {len(interleaved_strat)}"
        coreset1k_by_s[strat] = interleaved_strat
        print(f"  coreset {strat:26s}: selected {len(interleaved_strat)} (sources={dict(collections.Counter(x['source_dataset'] for x in interleaved_strat))})", flush=True)

    # Interleave coreset1k first, then append remaining 9,000 from pool10k so train1000 is the exact prefix of train10k!
    coreset_interleaved = _interleave_stratified(coreset1k_by_s, ratio_20, total=1000, prefix16_equal=True)
    coreset_obj_ids = {id(c) for c in coreset_interleaved}

    rem9k_by_s = {
        strat: [c for c in rows if id(c) not in coreset_obj_ids]
        for strat, rows in pool10k_by_s.items()
    }
    rem9k_interleaved = _interleave_stratified(rem9k_by_s, ratio_20, total=9000, prefix16_equal=False)

    all_10k_raw = coreset_interleaved + rem9k_interleaved
    assert len(all_10k_raw) == 10000, f"Expected 10000 items, got {len(all_10k_raw)}"

    # Format into MAGI-2 native Director-JSON (75% Rich / 25% Compact for format generalization)
    entries_10k: list[dict[str, Any]] = []
    for idx, c in enumerate(all_10k_raw):
        rich_mode = (idx % 4) != 3  # 75% rich, 25% compact across every 4-item block
        pjson = _build_director_json(
            stratum=c["stratum"],
            context=f"F1-Train ({c['stratum']} | {c['source_dataset']})",
            visual_desc=c["visual_text"],
            audio_ambience=c["audio_text"],
            rich_mode=rich_mode,
            style_hint=c.get("style_hint", ""),
            camera_hint=c.get("camera_hint", ""),
            subject_hint=c.get("subject_hint", ""),
            background_hint=c.get("background_hint", ""),
            is_speech=bool(c.get("is_speech", False)),
            seed_idx=idx,
        )
        entries_10k.append(
            {
                "sample_id": f"train_{idx:05d}",
                "index": idx,
                "category": c["stratum"],
                "seed": 50000 + idx,
                "source_dataset": c["source_dataset"],
                "source_id": c["source_id"],
                "sub_tag": c["sub_tag"],
                "director_format": "rich" if rich_mode else "compact",
                "quality_score": round(float(c["quality_score"]), 4),
                "max_cos_to_eval100": c["max_cos_to_eval100"],
                "raw_prompt_vision": c["visual_text"],
                "raw_prompt_audio": c["audio_text"],
                "prompt_json": pjson,
            }
        )

    entries_1k = entries_10k[:1000]
    entries_pilot16 = entries_1k[:16]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    # Write train1000 & pilot16 to repo prompts/, and train10k as compact JSONL/JSON (keep git repo lean!)
    (args.out_dir / "f1_train1000.json").write_text(
        json.dumps(entries_1k, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (args.out_dir / "f1_train_pilot16.json").write_text(
        json.dumps(entries_pilot16, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    # Write 10k pool in scratch/out-dir (minified JSON so it's fast to sync to Perlmutter; ignored by git if large)
    train10k_path = args.out_dir / "f1_train10k.json"
    train10k_path.write_text(
        json.dumps(entries_10k, separators=(",", ":"), ensure_ascii=False) + "\n", encoding="utf-8"
    )

    manifest = {
        "corpus_name": "F1-Curated-Joint-T2AV-Train",
        "dmd2_pool_count": len(entries_10k),
        "ode_coreset_count": len(entries_1k),
        "pilot_slice_count": len(entries_pilot16),
        "disjoint_from_eval_benchmarks": ["VBench", "VBench-2.0", "VABench"],
        "eval_decontamination": {
            "reference_eval_file": str(args.eval_json.name),
            "cos_threshold": 0.50,
            "fivegram_jaccard_threshold": 0.25,
            "self_semdedup_cos_threshold": 0.72,
            **dedup_stats,
        },
        "train1000_strata": dict(collections.Counter(e["category"] for e in entries_1k)),
        "train1000_sources": dict(collections.Counter(e["source_dataset"] for e in entries_1k)),
        "train1000_formats": dict(collections.Counter(e["director_format"] for e in entries_1k)),
        "train10k_strata": dict(collections.Counter(e["category"] for e in entries_10k)),
        "train10k_sources": dict(collections.Counter(e["source_dataset"] for e in entries_10k)),
        "pilot16_preview": [
            {
                "sample_id": e["sample_id"],
                "category": e["category"],
                "source_dataset": e["source_dataset"],
                "director_format": e["director_format"],
                "max_cos_to_eval100": e["max_cos_to_eval100"],
                "vision": e["raw_prompt_vision"][:110],
                "audio": e["raw_prompt_audio"][:90],
            }
            for e in entries_pilot16
        ],
    }
    (args.out_dir / "train_corpus_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("\nBUILT_F1_TRAIN_CORPUS_OK!")
    print(json.dumps({k: v for k, v in manifest.items() if k != "pilot16_preview"}, indent=2))
    print("\nPilot-16 stratified slice:")
    for p in manifest["pilot16_preview"]:
        print(f"  {p['sample_id']} [{p['category']:23s} | {p['source_dataset']:10s} | {p['director_format']:7s} | cos={p['max_cos_to_eval100']:.3f}] {p['vision'][:72]}")


if __name__ == "__main__":
    main()
