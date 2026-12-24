"""Generates a small fixture for the mean-ablation sweep check.

Picks 72 spread-out cases from the 30-sample, 36-head mean-ablation sweep and
records the NumPy reference's argmax, top-10 logits, and 64 sampled logits
(every 500th index) at each position — the same layout as
tests/fixtures/interventions_reference.json — plus the reference delta-L2 over
all 32,000 logits. Consumed by scripts/verify_mean_ablation_check.ts.

Run from the repository root:

    /opt/homebrew/bin/python3 verification/generate_mean_ablation_check.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from reference_llama2 import (  # noqa: E402
    forward_sequence,
    load_checkpoint,
    make_mean_ablate_head,
)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "verification" / "fixtures" / "mean_ablation_check.json"
TOKENS = ROOT / "verification" / "fixtures" / "sweep_tokens.json"
RESULTS = ROOT / "scripts" / "mean_ablation_sweep_results.json"
CHECKPOINT = ROOT / "public" / "models" / "stories15M.bin"

# 72 cases: all 12 heads x 2 prompts x 3 positions from the sweep sample grid.
HEADS = [(l, h) for l in range(6) for h in range(6)][::3]  # 12 heads, stride 3
PROMPTS = ["Once upon a time", "A cat sat on the mat"]


def summarize(logits: np.ndarray) -> dict:
    am = int(np.argmax(logits))
    top_idx = np.argsort(-logits)[:10]
    sampled = [{"id": int(i), "logit": float(logits[i])} for i in range(0, 32000, 500)]
    return {
        "argmax": am,
        "top10": [{"id": int(i), "logit": float(logits[i])} for i in top_idx],
        "sampled": sampled,
    }


def main() -> None:
    results = json.loads(RESULTS.read_text())
    means = results["meansWithBos"]
    tokens_doc = json.loads(TOKENS.read_text())
    prompts = {p["prompt"]: p["tokens"] for p in tokens_doc["prompts"]}
    cfg, weights = load_checkpoint(CHECKPOINT)

    cases = []
    for prompt in PROMPTS:
        seq = prompts[prompt]
        positions = sorted(set([0, len(seq) // 2, len(seq) - 1]))
        base = forward_sequence(seq, cfg, weights)
        for pos in positions:
            for layer, head in HEADS:
                name = f"L{layer}:H{head}"
                hook = f"layer.{layer}.attn.head_out"
                fn = make_mean_ablate_head(
                    head,
                    np.array(means[name], dtype=np.float32),
                    cfg.head_dim,
                )
                abl = forward_sequence(seq, cfg, weights, hooks={hook: fn})[pos]
                delta_l2 = float(np.linalg.norm((abl - base[pos]).astype(np.float64)))
                cases.append(
                    {
                        "prompt": prompt,
                        "tokens": seq,
                        "pos": pos,
                        "layer": layer,
                        "head": head,
                        "delta_l2": delta_l2,
                        **summarize(abl),
                    }
                )

    OUT.write_text(
        json.dumps(
            {
                "generator": "verification/generate_mean_ablation_check.py",
                "means_source": "scripts/mean_ablation_sweep_results.json meansWithBos",
                "cases": cases,
            },
            indent=1,
        )
    )
    print(f"wrote {OUT} ({len(cases)} cases)")


if __name__ == "__main__":
    main()
