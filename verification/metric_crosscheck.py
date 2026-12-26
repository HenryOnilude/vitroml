"""Cross-checks the metric-robustness study's impact metrics against the
NumPy reference implementation.

verification/fixtures/metric_crosscheck_cases.json holds 60 cases
(12 heads x 5 prompts, final position) with the TypeScript engine's values
for every metric under zero ablation and mean ablation (pos-0-included means):
l2, kl, topWordSigned/Abs, marginSigned/Abs, tailShare.

This script recomputes each case with reference_llama2.py in float64 and
compares. Metrics are computed from float32-precision logits in the TS engine,
so tolerances are wider than the exact-logit 5e-5 checks; the tolerance used
per metric is stated in the output and in the summary below.

Run from the repository root:

    /opt/homebrew/bin/python3 verification/metric_crosscheck.py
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
    make_zero_ablate_head,
)

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "verification" / "fixtures" / "metric_crosscheck_cases.json"
RESULTS = ROOT / "scripts" / "mean_ablation_sweep_results.json"
OUT = ROOT / "verification" / "metric_crosscheck.json"
CHECKPOINT = ROOT / "public" / "models" / "stories15M.bin"

# Stated tolerances. All metrics derive from float32 logits whose exact-logit
# agreement is ~2e-5; log-prob/margin-type metrics inherit that scale directly
# and use an absolute 1e-3 tolerance. L2 is a norm over 32,000 logit changes
# with typical magnitude 1-300, so its float32 rounding noise scales with the
# value itself: it uses a RELATIVE tolerance of 1e-3 (observed max ~1e-4).
TOLERANCES = {
    "l2": 1e-3,  # relative
    "kl": 1e-3,  # absolute
    "topWordSigned": 1e-3,  # absolute
    "topWordAbs": 1e-3,  # absolute
    "marginSigned": 1e-3,  # absolute
    "marginAbs": 1e-3,  # absolute
    "tailShare": 1e-3,  # absolute
}
RELATIVE = {"l2"}


def log_softmax(x: np.ndarray) -> np.ndarray:
    m = np.max(x)
    z = x - m
    return z - np.log(np.sum(np.exp(z)))


def kl_divergence(clean_logits: np.ndarray, ablated_logits: np.ndarray) -> float:
    pc = log_softmax(clean_logits)
    pa = log_softmax(ablated_logits)
    p = np.exp(pc)
    return float(np.sum(p * (pc - pa)))


def top_word_logprob_change(clean_logits: np.ndarray, ablated_logits: np.ndarray) -> float:
    idx = int(np.argmax(clean_logits))
    return float(log_softmax(ablated_logits)[idx] - log_softmax(clean_logits)[idx])


def margin_change(clean_logits: np.ndarray, ablated_logits: np.ndarray) -> float:
    def margin(x: np.ndarray) -> float:
        top2 = np.partition(x, -2)[-2:]
        return float(top2.max() - top2.min())

    return margin(clean_logits) - margin(ablated_logits)


def top_k_indices(x: np.ndarray, k: int) -> np.ndarray:
    return np.argsort(x)[::-1][:k]


def metrics(clean: np.ndarray, ablated: np.ndarray, top100: np.ndarray) -> dict:
    d = ablated - clean
    l2 = float(np.linalg.norm(d))
    ss_all = float(np.sum(d * d))
    tail = float(np.sum(d[top100] ** 2)) / ss_all if ss_all > 0 else 0.0
    t = top_word_logprob_change(clean, ablated)
    m = margin_change(clean, ablated)
    return {
        "l2": l2,
        "kl": kl_divergence(clean, ablated),
        "topWordSigned": t,
        "topWordAbs": abs(t),
        "marginSigned": m,
        "marginAbs": abs(m),
        "tailShare": tail,
    }


def main() -> None:
    t0 = time.time()
    doc = json.loads(FIXTURE.read_text())
    results = json.loads(RESULTS.read_text())
    means_with = results["meansWithBos"]
    cfg, weights = load_checkpoint(CHECKPOINT)
    cases = doc["cases"]
    print(f"{len(cases)} cases x 2 interventions")

    # group cases by prompt to reuse passes
    by_prompt: dict[int, list[dict]] = {}
    for c in cases:
        by_prompt.setdefault(c["promptIdx"], []).append(c)

    max_diff: dict[str, float] = {k: 0.0 for k in TOLERANCES}
    max_diff_intervention: dict[str, str] = {}
    n_compare = 0
    worst_case = None

    for pidx, group in sorted(by_prompt.items()):
        seq = group[0]["tokens"]
        pos = group[0]["pos"]
        clean_all = forward_sequence(seq, cfg, weights)
        clean = clean_all[pos].astype(np.float64)
        top100 = top_k_indices(clean, 100)
        for c in group:
            layer, head = c["layer"], c["headIdx"]
            for label, hook in (
                ("zero", make_zero_ablate_head(head)),
                ("meanWithBos", make_mean_ablate_head(head, np.array(means_with[c["head"]], dtype=np.float32))),
            ):
                hooks = {f"layer.{layer}.attn.head_out": hook}
                abl = forward_sequence(seq, cfg, weights, hooks=hooks)[pos].astype(np.float64)
                ref = metrics(clean, abl, top100)
                ts = c[label]
                for key in TOLERANCES:
                    diff = abs(ref[key] - ts[key])
                    if key in RELATIVE:
                        diff = diff / max(abs(ref[key]), 1e-12)
                    if diff > max_diff[key]:
                        max_diff[key] = diff
                        max_diff_intervention[key] = f"{label} {c['head']} prompt{pidx}"
                        worst_case = (key, label, c["head"], pidx, ref[key], ts[key])
                    n_compare += 1
        print(f"  prompt {pidx}: {len(group)} heads x 2 interventions done ({time.time() - t0:.0f}s)")

    print(f"\n{n_compare // len(TOLERANCES)} comparisons per metric across {len(cases)} cases x 2 interventions ({n_compare} total)")
    all_ok = True
    lines = []
    for key, tol in TOLERANCES.items():
        ok = max_diff[key] <= tol
        all_ok = all_ok and ok
        kind = "rel" if key in RELATIVE else "abs"
        line = f"  {key:16s} max {kind} diff {max_diff[key]:.3e}  tol {tol:.0e}  {'PASS' if ok else 'FAIL'}  (worst: {max_diff_intervention.get(key, '-')})"
        print(line)
        lines.append(line)

    OUT.write_text(
        json.dumps(
            {
                "cases": len(cases),
                "comparisonsPerMetric": n_compare // len(TOLERANCES),
                "tolerances": TOLERANCES,
                "relativeToleranceFor": sorted(RELATIVE),
                "maxDiff": max_diff,
                "worstAt": max_diff_intervention,
                "pass": all_ok,
                "seconds": round(time.time() - t0, 1),
            },
            indent=1,
        )
    )
    print(f"\n{'PASS' if all_ok else 'FAIL'} — wrote {OUT}")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
