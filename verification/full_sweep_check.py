"""Cross-checks the full ablation sweep against the NumPy reference.

scripts/per_sample_impacts.json holds the engine's per-sample delta-L2 matrix
(30 samples x 36 heads, all 32,000 logits) produced by the zero-ablation sweep
in scripts/ablation_sweep.ts: 10 prompts x positions {0, floor(len/2), len-1},
each head zeroed at layer.L.attn.head_out for the whole pass.

This script recomputes all 1,080 values with reference_llama2.py — one forward
pass per (prompt, head) over the full sequence, which yields every sampled
position at once because the causal model's logits at position p depend only
on tokens 0..p — and compares them with the stored matrix. It also recomputes
each head's non-BOS mean and the 36-head rank order, and compares both with
scripts/ablation_sweep_results.json.

Run from the repository root:

    /opt/homebrew/bin/python3 verification/full_sweep_check.py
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
    make_zero_ablate_head,
)

ROOT = Path(__file__).resolve().parent.parent
TOKENS = ROOT / "verification" / "fixtures" / "sweep_tokens.json"
PER_SAMPLE = ROOT / "scripts" / "per_sample_impacts.json"
SWEEP = ROOT / "scripts" / "ablation_sweep_results.json"
OUT = ROOT / "verification" / "full_sweep_check.json"
CHECKPOINT = ROOT / "public" / "models" / "stories15M.bin"
HEADS_PER_LAYER = 6


def main() -> None:
    t0 = time.time()
    tokens_doc = json.loads(TOKENS.read_text())
    per_sample = json.loads(PER_SAMPLE.read_text())
    sweep = json.loads(SWEEP.read_text())
    cfg, weights = load_checkpoint(CHECKPOINT)
    n_heads = cfg.n_layers * HEADS_PER_LAYER

    prompts = {p["prompt"]: p["tokens"] for p in tokens_doc["prompts"]}
    samples = per_sample["samples"]
    stored = np.array(per_sample["l2"], dtype=np.float64)  # (30, 36)
    head_order = per_sample["headOrder"]  # 'L0:H0' .. 'L5:H5' in index order

    # Reference L2 matrix, recomputed in sample order.
    ref = np.zeros_like(stored)
    by_prompt: dict[str, list[int]] = {}
    for i, s in enumerate(samples):
        by_prompt.setdefault(s["prompt"], []).append(i)

    run_count = 0
    for prompt, sample_idx in by_prompt.items():
        seq = prompts[prompt]
        positions = [samples[i]["pos"] for i in sample_idx]
        base = forward_sequence(seq, cfg, weights)[positions]
        run_count += 1
        for head_idx in range(n_heads):
            layer, head = divmod(head_idx, HEADS_PER_LAYER)
            hooks = {
                f"layer.{layer}.attn.head_out": make_zero_ablate_head(head)
            }
            abl = forward_sequence(seq, cfg, weights, hooks=hooks)[positions]
            ref[sample_idx, head_idx] = np.linalg.norm(abl - base, axis=1)
            run_count += 1
        print(f"  {prompt}: {n_heads} heads done ({run_count} passes)")

    rel = np.abs(ref - stored) / np.maximum(stored, 1e-12)
    flat = np.unravel_index(int(np.argmax(rel)), rel.shape)

    # Non-BOS means per head (pos > 0 samples), and the 36-head rank order.
    non_bos = np.array([samples[i]["pos"] > 0 for i in range(len(samples))])
    ref_mean = ref[non_bos].mean(axis=0)
    stored_mean = stored[non_bos].mean(axis=0)
    stored_non_bos_mean = {
        h["head"]: h["meanL2NonBos"] for h in sweep["heads"]
    }
    mean_diffs = {
        head_order[i]: {
            "ref": float(ref_mean[i]),
            "recomputed_stored": float(stored_mean[i]),
            "stored_sweep": float(stored_non_bos_mean[head_order[i]]),
            "abs_diff_vs_sweep": abs(
                float(ref_mean[i]) - stored_non_bos_mean[head_order[i]]
            ),
        }
        for i in range(n_heads)
    }
    worst_head = max(mean_diffs, key=lambda h: mean_diffs[h]["abs_diff_vs_sweep"])

    ref_rank = [head_order[i] for i in np.argsort(-ref_mean)]
    stored_rank = [head_order[i] for i in np.argsort(-stored_mean)]
    sweep_rank = [h["head"] for h in sorted(
        sweep["heads"], key=lambda h: -h["meanL2NonBos"]
    )]

    elapsed = time.time() - t0
    report = {
        "generator": "verification/full_sweep_check.py",
        "run_count": run_count,
        "runtime_seconds": round(elapsed, 1),
        "values_compared": int(ref.size),
        "max_rel_diff": float(rel[flat]),
        "max_rel_diff_at": {
            "sample": samples[flat[0]],
            "head": head_order[flat[1]],
            "ref": float(ref[flat]),
            "stored": float(stored[flat]),
        },
        "non_bos_means": mean_diffs,
        "largest_non_bos_mean_diff": {
            "head": worst_head,
            **mean_diffs[worst_head],
        },
        "rank_order_identical_vs_matrix": ref_rank == stored_rank,
        "rank_order_identical_vs_sweep": ref_rank == sweep_rank,
        "ref_rank": ref_rank,
        "sweep_rank": sweep_rank,
    }
    OUT.write_text(json.dumps(report, indent=1))

    print(f"\n{run_count} forward passes in {elapsed:.1f}s")
    print(f"values compared: {ref.size}")
    print(
        f"max relative diff: {rel[flat]:.3e} at {head_order[flat[1]]}, "
        f"{samples[flat[0]]}"
    )
    print(
        f"largest non-BOS mean diff: {worst_head} "
        f"(|{mean_diffs[worst_head]['ref']:.4f} - "
        f"{mean_diffs[worst_head]['stored_sweep']:.4f}| = "
        f"{mean_diffs[worst_head]['abs_diff_vs_sweep']:.4f})"
    )
    print(f"rank order identical vs matrix: {ref_rank == stored_rank}")
    print(f"rank order identical vs sweep:  {ref_rank == sweep_rank}")


if __name__ == "__main__":
    main()
