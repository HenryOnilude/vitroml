"""Cross-checks all 2,160 mean-ablation sweep delta-L2 values against the
NumPy reference: 30 samples x 36 heads x 2 mean sets (with/without pos 0),
from scripts/mean_ablation_sweep_results.json.

For the exact-logit check at the standard 5e-5 tolerance see
verification/generate_mean_ablation_check.py + scripts/verify_mean_ablation_check.ts
(72 cases).

Run from the repository root:

    /opt/homebrew/bin/python3 verification/cross_check_mean_ablation.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from reference_llama2 import (  # noqa: E402
    forward_sequence,
    load_checkpoint,
    make_mean_ablate_head,
)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "verification" / "mean_ablation_cross_check.json"
TOKENS = ROOT / "verification" / "fixtures" / "sweep_tokens.json"
RESULTS = ROOT / "scripts" / "mean_ablation_sweep_results.json"
CHECKPOINT = ROOT / "public" / "models" / "stories15M.bin"


def main() -> None:
    t0 = time.time()
    results = json.loads(RESULTS.read_text())
    means_with = results["meansWithBos"]
    means_no = results["meansNoBos"]
    samples = results["samples"]
    head_order = results["headOrder"]
    l2_with = np.array(results["meanAblationWithBos"]["l2Matrix"], dtype=np.float64)
    l2_no = np.array(results["meanAblationNoBos"]["l2Matrix"], dtype=np.float64)

    tokens_doc = json.loads(TOKENS.read_text())
    prompts = {p["prompt"]: p["tokens"] for p in tokens_doc["prompts"]}
    cfg, weights = load_checkpoint(CHECKPOINT)

    by_prompt: dict[str, list[int]] = {}
    for i, s in enumerate(samples):
        by_prompt.setdefault(s["prompt"], []).append(i)

    ref_with = np.zeros_like(l2_with)
    ref_no = np.zeros_like(l2_no)
    for prompt, sample_idx in by_prompt.items():
        seq = prompts[prompt]
        positions = [samples[i]["pos"] for i in sample_idx]
        base = forward_sequence(seq, cfg, weights)[positions]
        for h_idx, name in enumerate(head_order):
            layer, head = divmod(h_idx, 6)
            hook = f"layer.{layer}.attn.head_out"
            fn_w = make_mean_ablate_head(head, np.array(means_with[name], dtype=np.float32), cfg.head_dim)
            ref_with[sample_idx, h_idx] = np.linalg.norm(
                forward_sequence(seq, cfg, weights, hooks={hook: fn_w})[positions] - base, axis=1
            )
            fn_n = make_mean_ablate_head(head, np.array(means_no[name], dtype=np.float32), cfg.head_dim)
            ref_no[sample_idx, h_idx] = np.linalg.norm(
                forward_sequence(seq, cfg, weights, hooks={hook: fn_n})[positions] - base, axis=1
            )

    def stats(ref: np.ndarray, eng: np.ndarray) -> dict:
        d = np.abs(ref - eng)
        rel = d / np.maximum(eng, 1e-12)
        i = np.unravel_index(int(np.argmax(d)), d.shape)
        return {
            "values": int(eng.size),
            "max_abs_diff": float(d.max()),
            "max_rel_diff": float(rel.max()),
            "worst_abs_at": {
                "sample": samples[i[0]],
                "head": head_order[i[1]],
                "ref": float(ref[i]),
                "engine": float(eng[i]),
            },
        }

    report = {
        "generator": "verification/cross_check_mean_ablation.py",
        "runtime_seconds": round(time.time() - t0, 1),
        "with_bos": stats(ref_with, l2_with),
        "no_bos": stats(ref_no, l2_no),
    }
    OUT.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
