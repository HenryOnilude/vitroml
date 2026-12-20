"""
Cross-checks the ablation sweep's headline numbers against the independent
NumPy reference: the full-vocabulary ||Delta logits||_2 from zero-ablating
L5:H4, L0:H5 and L4:H2 on the same 30 samples as scripts/ablation_sweep.ts
(10 prompts x positions {0, floor(len/2), len-1}).

Each value is compared with the engine's per-sample matrix in
scripts/per_sample_impacts.json (produced by scripts/per_sample_impacts.ts).
Writes verification/full_vocab_impact.json and prints a summary.

Usage: /opt/homebrew/bin/python3 verification/full_vocab_impact.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from reference_llama2 import (
    SentencePieceBPE,
    forward_sequence,
    load_checkpoint,
    make_zero_ablate_head,
)

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "public/models/stories15M.bin"
TOK = ROOT / "public/models/tokenizer.bin"
ENGINE_MATRIX = ROOT / "scripts/per_sample_impacts.json"
SWEEP = ROOT / "scripts/ablation_sweep_results.json"
OUT = ROOT / "verification/full_vocab_impact.json"

PROMPTS = [
    "Once upon a time",
    "The little girl saw a bird",
    "A cat sat on the mat",
    "Ben found a shiny red ball",
    "Mia and her dog went to the park",
    "The sun was very hot today",
    "Tommy lost his toy car",
    "One day a dragon flew over the hill",
    "Anna liked to draw pictures",
    "The boy ate all of his lunch",
]

HEADS = [(5, 4), (0, 5), (4, 2)]  # L5:H4, L0:H5, L4:H2


def l2(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a.astype(np.float64) - b.astype(np.float64)))


def main() -> None:
    cfg, w = load_checkpoint(MODEL)
    bpe = SentencePieceBPE(TOK, cfg.vocab_size)
    engine = json.load(open(ENGINE_MATRIX))
    sweep = json.load(open(SWEEP))

    engine_head_idx = {name: i for i, name in enumerate(engine["headOrder"])}

    rows = []
    for prompt in PROMPTS:
        seq = [1] + bpe.encode(prompt)
        positions = sorted(set([0, len(seq) // 2, len(seq) - 1]))
        for pos in positions:
            prefix = seq[: pos + 1]
            baseline = forward_sequence(prefix, cfg, w)[pos]
            # matching engine sample row
            si = next(
                i
                for i, s in enumerate(engine["samples"])
                if s["prompt"] == prompt and s["pos"] == pos
            )
            for l, h in HEADS:
                hook = f"layer.{l}.attn.head_out"
                fn = make_zero_ablate_head(h, cfg.head_dim)
                ablated = forward_sequence(prefix, cfg, w, hooks={hook: fn})[pos]
                ref_d = l2(baseline, ablated)
                eng_d = engine["l2"][si][engine_head_idx[f"L{l}:H{h}"]]
                rows.append(
                    {
                        "prompt": prompt,
                        "pos": pos,
                        "head": f"L{l}:H{h}",
                        "reference_l2": ref_d,
                        "engine_l2": eng_d,
                        "abs_diff": abs(ref_d - eng_d),
                        "rel_diff": abs(ref_d - eng_d) / eng_d,
                    }
                )
            print(f'"{prompt}" pos={pos} done')

    non_bos = [r for r in rows if r["pos"] > 0]
    summary = {}
    for l, h in HEADS:
        name = f"L{l}:H{h}"
        mine = [r["reference_l2"] for r in non_bos if r["head"] == name]
        stored = next(x for x in sweep["heads"] if x["head"] == name)
        summary[name] = {
            "reference_nonBos_mean": float(np.mean(mine)),
            "sweep_meanL2NonBos": stored["meanL2NonBos"],
        }

    max_rel = max(r["rel_diff"] for r in rows)
    max_abs = max(r["abs_diff"] for r in rows)
    OUT.write_text(
        json.dumps(
            {
                "generator": "verification/full_vocab_impact.py",
                "metric": "L2 norm over all 32000 logits, zero ablation at all positions 0..pos",
                "rows": rows,
                "summary": summary,
                "max_rel_diff": max_rel,
                "max_abs_diff": max_abs,
            },
            indent=2,
        )
    )
    print("\nsummary (mean over 20 non-BOS samples):")
    for name, s in summary.items():
        print(
            f"  {name}: reference={s['reference_nonBos_mean']:.1f} "
            f"sweep={s['sweep_meanL2NonBos']:.1f}"
        )
    print(f"max relative diff across 90 values: {max_rel:.3e}")
    print(f"max absolute diff: {max_abs:.3e}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
