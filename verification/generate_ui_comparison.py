"""Generates fixtures for the UI-path comparison test.

`compareHeadAblationAsync` (src/engine/analysis.ts) is the function the page
calls when a part is switched off: it runs a clean pass and a zero-ablated
pass, then summarizes both into top-5 logits, softmax probabilities, and
L2/max-abs differences.

The intervention fixtures store only top-10 + sampled logits, which cannot
reproduce those summary scalars, so this script stores the scalars directly:
for a spread of zero_ablation cases it runs the NumPy reference twice (clean
and ablated) and records exactly the fields the engine function returns.

Run from the repository root:

    /opt/homebrew/bin/python3 verification/generate_ui_comparison.py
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
    make_zero_ablate_head,
)

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "verification" / "fixtures" / "interventions_reference.json"
OUT = ROOT / "verification" / "fixtures" / "ui_comparison_reference.json"
CHECKPOINT = ROOT / "public" / "models" / "stories15M.bin"

# Every 5th of the 60 zero_ablation cases -> 12 cases covering all 4 fixture
# heads, all 5 prompts, and all 3 positions.
CASE_STRIDE = 5


def top5(logits: np.ndarray) -> list[dict]:
    order = np.argsort(-logits)[:5]
    return [{"id": int(i), "logit": float(logits[i])} for i in order]


def prob_of(logits: np.ndarray, token_id: int) -> float:
    m = float(logits.max())
    e = np.exp(logits - m)
    return float(np.exp(float(logits[token_id]) - m) / e.sum())


def main() -> None:
    fixture = json.loads(FIXTURE.read_text())
    cfg, weights = load_checkpoint(CHECKPOINT)

    cases = []
    selected = fixture["zero_ablation"][::CASE_STRIDE]
    for case in selected:
        prompt = fixture["prompts"][case["prompt_idx"]]
        pos = case["pos"]
        tokens = prompt["tokens"][: pos + 1]
        hooks = {
            f"layer.{case['layer']}.attn.head_out": make_zero_ablate_head(
                case["head"]
            )
        }
        base = forward_sequence(tokens, cfg, weights)[pos]
        abl = forward_sequence(tokens, cfg, weights, hooks=hooks)[pos]

        diff = abl - base
        base_top5 = top5(base)
        base_top_id = base_top5[0]["id"]
        cases.append(
            {
                "prompt_idx": case["prompt_idx"],
                "layer": case["layer"],
                "head": case["head"],
                "pos": pos,
                "baseline_top5": base_top5,
                "ablated_top5": top5(abl),
                "baseline_top_prob": prob_of(base, base_top_id),
                "ablated_top_prob": prob_of(abl, base_top_id),
                "top3_pairs": [
                    {
                        "id": t["id"],
                        "baseline_prob": prob_of(base, t["id"]),
                        "ablated_prob": prob_of(abl, t["id"]),
                    }
                    for t in base_top5[:3]
                ],
                "l2_diff": float(np.linalg.norm(diff)),
                "max_abs_diff": float(np.abs(diff).max()),
                "prediction_flipped": int(np.argmax(abl)) != base_top_id,
            }
        )

    OUT.write_text(
        json.dumps(
            {
                "generator": "verification/generate_ui_comparison.py",
                "model": "stories15M.bin",
                "target": "compareHeadAblationAsync (src/engine/analysis.ts)",
                "case_stride": CASE_STRIDE,
                "cases": cases,
            },
            indent=1,
        )
    )
    print(f"wrote {OUT} ({len(cases)} cases)")


if __name__ == "__main__":
    main()
