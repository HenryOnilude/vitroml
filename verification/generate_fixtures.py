"""
Generates JSON verification fixtures from the independent NumPy Llama-2
reference implementation in `reference_llama2.py`:
  0. Baseline logits (5 prompts x 3 positions = 15 cases)
  1. Zero ablation (5 prompts x 4 heads x 3 positions = 60 cases)
  2. Mean ablation (5 prompts x 4 heads x 3 positions = 60 cases)
  3. Activation patching (5 target/source prompt pairs x 4 layers x 3 positions = 60 cases)
  4. Steering vector (5 prompts x 4 layers x 3 positions = 60 cases)

Usage:
  python3 verification/generate_fixtures.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np

from reference_llama2 import (
    SentencePieceBPE,
    forward_sequence,
    load_checkpoint,
    make_mean_ablate_head,
    make_patch_activation_at_pos,
    make_steering_vector,
    make_zero_ablate_head,
)

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = (
    ROOT / "public/models/stories15M.bin"
    if (ROOT / "public/models/stories15M.bin").exists()
    else ROOT / ".cache/stories15M.bin"
)
TOK_PATH = (
    ROOT / "public/models/tokenizer.bin"
    if (ROOT / "public/models/tokenizer.bin").exists()
    else ROOT / ".cache/tokenizer.bin"
)
OUT_PATH = ROOT / "verification/fixtures/interventions_reference.json"

PROMPTS: List[str] = [
    "Once upon a time",
    "The little girl saw a bird",
    "A cat sat on the mat",
    "One day a dragon flew over the hill",
    "Mia and her dog went to the park",
]

HEADS = [
    (0, 0),  # L0:H0 (high BOS attention, mid-rank impact)
    (2, 2),  # L2:H2 (flips bird preset)
    (3, 1),  # L3:H1 (mid-stack consistent contributor)
    (5, 4),  # L5:H4 (highest mean L2 impact in sweep)
]

LAYERS = [0, 2, 3, 5]

STEER_POS_PROMPT = "The little girl was very happy"
STEER_NEG_PROMPT = "The little girl was very sad"

SAMPLE_STRIDE = 500  # 64 evenly spaced vocab indices across 0..31999


def summarize_logits(logits_1d: np.ndarray) -> Dict[str, object]:
    top_idx = np.argsort(-logits_1d, kind="stable")[:10]
    sample_idx = list(range(0, logits_1d.shape[0], SAMPLE_STRIDE))
    return {
        "argmax": int(top_idx[0]),
        "top10": [
            {"id": int(i), "logit": float(logits_1d[i])} for i in top_idx
        ],
        "sampled": [
            {"id": int(i), "logit": float(logits_1d[i])} for i in sample_idx
        ],
    }


def main() -> None:
    cfg, w = load_checkpoint(MODEL_PATH)
    bpe = SentencePieceBPE(TOK_PATH, cfg.vocab_size)

    encoded_prompts: List[Dict[str, object]] = []
    clean_captures: List[Dict[str, np.ndarray]] = []
    clean_logits_all: List[np.ndarray] = []

    for p in PROMPTS:
        ids = [1] + bpe.encode(p)
        cap: Dict[str, np.ndarray] = {}
        logits = forward_sequence(ids, cfg, w, capture=cap)
        encoded_prompts.append(
            {
                "prompt": p,
                "tokens": ids,
                "positions": [0, 2, len(ids) - 1],
            }
        )
        clean_captures.append(cap)
        clean_logits_all.append(logits)

    # 0. Baseline cases
    baseline_cases = []
    for idx, ep in enumerate(encoded_prompts):
        for pos in ep["positions"]:  # type: ignore[attr-defined]
            baseline_cases.append(
                {
                    "prompt_idx": idx,
                    "pos": pos,
                    **summarize_logits(clean_logits_all[idx][pos]),
                }
            )

    # 1. Zero ablation cases (4 heads x 5 prompts x 3 positions = 60)
    zero_cases = []
    for l, h in HEADS:
        hook_name = f"layer.{l}.attn.head_out"
        hook_fn = make_zero_ablate_head(h, cfg.head_dim)
        for idx, ep in enumerate(encoded_prompts):
            logits = forward_sequence(ep["tokens"], cfg, w, hooks={hook_name: hook_fn})  # type: ignore[arg-type]
            for pos in ep["positions"]:  # type: ignore[attr-defined]
                zero_cases.append(
                    {
                        "prompt_idx": idx,
                        "layer": l,
                        "head": h,
                        "pos": pos,
                        **summarize_logits(logits[pos]),
                    }
                )

    # 2. Mean ablation: compute empirical mean 48-d head_out slice over all
    # token positions across all 5 reference prompts (36 total token positions).
    head_means: Dict[str, List[float]] = {}
    mean_cases = []
    for l, h in HEADS:
        hook_name = f"layer.{l}.attn.head_out"
        s, e = h * cfg.head_dim, (h + 1) * cfg.head_dim
        stacked = np.concatenate(
            [cap[hook_name][:, s:e] for cap in clean_captures], axis=0
        )
        mean_vec = np.mean(stacked, axis=0, dtype=np.float32)
        head_means[f"L{l}:H{h}"] = [float(v) for v in mean_vec]
        hook_fn = make_mean_ablate_head(h, mean_vec, cfg.head_dim)
        for idx, ep in enumerate(encoded_prompts):
            logits = forward_sequence(ep["tokens"], cfg, w, hooks={hook_name: hook_fn})  # type: ignore[arg-type]
            for pos in ep["positions"]:  # type: ignore[attr-defined]
                mean_cases.append(
                    {
                        "prompt_idx": idx,
                        "layer": l,
                        "head": h,
                        "pos": pos,
                        **summarize_logits(logits[pos]),
                    }
                )

    # 3. Activation patching: patch `layer.L.attn.resid` at position `patch_pos`
    # on target prompt `idx` from source prompt `(idx + 1) % 5` at the same
    # `patch_pos`, evaluating logits at `eval_pos = patch_pos`.
    # Uses positions [0, 2, 4] (every prompt has length >= 5, so pos 0, 2, 4
    # exist in both source and target).
    patch_positions = [0, 2, 4]
    patch_cases = []
    for l in LAYERS:
        hook_name = f"layer.{l}.attn.resid"
        for idx, ep in enumerate(encoded_prompts):
            src_idx = (idx + 1) % len(encoded_prompts)
            for pos in patch_positions:
                src_vec = clean_captures[src_idx][hook_name][pos]
                hook_fn = make_patch_activation_at_pos(pos, src_vec)
                logits = forward_sequence(
                    ep["tokens"], cfg, w, hooks={hook_name: hook_fn}  # type: ignore[arg-type]
                )
                patch_cases.append(
                    {
                        "target_prompt_idx": idx,
                        "source_prompt_idx": src_idx,
                        "layer": l,
                        "hook": "attn.resid",
                        "pos": pos,
                        "source_vec": [float(v) for v in src_vec],
                        **summarize_logits(logits[pos]),
                    }
                )

    # 4. Steering vector: contrastive activation difference (happy - sad) at
    # final token of STEER_POS_PROMPT vs STEER_NEG_PROMPT, applied across all
    # positions with alternating scales (+1.5 on attn.resid for layers 0, 3 and
    # -1.25 on ffn.resid for layers 2, 5).
    pos_cap: Dict[str, np.ndarray] = {}
    neg_cap: Dict[str, np.ndarray] = {}
    pos_ids = [1] + bpe.encode(STEER_POS_PROMPT)
    neg_ids = [1] + bpe.encode(STEER_NEG_PROMPT)
    forward_sequence(pos_ids, cfg, w, capture=pos_cap)
    forward_sequence(neg_ids, cfg, w, capture=neg_cap)

    steer_specs = [
        (0, "attn.resid", 1.5),
        (2, "ffn.resid", -1.25),
        (3, "attn.resid", 1.5),
        (5, "ffn.resid", -1.25),
    ]
    steering_vectors: Dict[str, Dict[str, object]] = {}
    steering_cases = []
    for l, point, alpha in steer_specs:
        full_hook = f"layer.{l}.{point}"
        vec = (pos_cap[full_hook][-1] - neg_cap[full_hook][-1]).astype(np.float32)
        key = f"{full_hook}@{alpha}"
        steering_vectors[key] = {
            "layer": l,
            "point": point,
            "alpha": alpha,
            "vector": [float(v) for v in vec],
        }
        hook_fn = make_steering_vector(vec, alpha)
        for idx, ep in enumerate(encoded_prompts):
            logits = forward_sequence(ep["tokens"], cfg, w, hooks={full_hook: hook_fn})  # type: ignore[arg-type]
            for pos in ep["positions"]:  # type: ignore[attr-defined]
                steering_cases.append(
                    {
                        "prompt_idx": idx,
                        "spec_key": key,
                        "layer": l,
                        "point": point,
                        "alpha": alpha,
                        "pos": pos,
                        **summarize_logits(logits[pos]),
                    }
                )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generator": "verification/generate_fixtures.py",
        "model": "stories15M.bin",
        "sample_stride": SAMPLE_STRIDE,
        "prompts": encoded_prompts,
        "steer_contrast": {
            "positive_prompt": STEER_POS_PROMPT,
            "positive_tokens": pos_ids,
            "negative_prompt": STEER_NEG_PROMPT,
            "negative_tokens": neg_ids,
        },
        "head_means": head_means,
        "steering_vectors": steering_vectors,
        "baseline": baseline_cases,
        "zero_ablation": zero_cases,
        "mean_ablation": mean_cases,
        "activation_patching": patch_cases,
        "steering": steering_cases,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2))
    size_kb = OUT_PATH.stat().st_size / 1024
    print(
        f"Wrote {OUT_PATH} ({size_kb:.1f} KB): "
        f"baseline={len(baseline_cases)}, zero={len(zero_cases)}, "
        f"mean={len(mean_cases)}, patch={len(patch_cases)}, steer={len(steering_cases)}"
    )


if __name__ == "__main__":
    main()
