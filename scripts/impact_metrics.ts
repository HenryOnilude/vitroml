/**
 * Impact metrics for ablation/intervention comparisons, as pure functions
 * over raw logit arrays. Used by scripts/metric_robustness_study.ts and
 * unit-tested in tests/impact_metrics.test.ts.
 *
 * All computations use float64 accumulation for numerical stability.
 */

/** log-softmax over the full vocabulary, in float64. */
export function logSoftmax(logits: ArrayLike<number>): Float64Array {
  const n = logits.length;
  let max = -Infinity;
  for (let i = 0; i < n; i++) if (logits[i] > max) max = logits[i];
  let sumExp = 0;
  for (let i = 0; i < n; i++) sumExp += Math.exp(logits[i] - max);
  const logZ = max + Math.log(sumExp);
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) out[i] = logits[i] - logZ;
  return out;
}

/**
 * KL(clean || ablated) over the full vocabulary, computed from log-softmax.
 * KL = sum_v p_clean(v) * (logp_clean(v) - logp_ablated(v)).
 * Always >= 0 up to float error; identical distributions give exactly 0 here
 * because the terms cancel pairwise before exponentiation.
 */
export function klDivergence(cleanLogits: ArrayLike<number>, ablatedLogits: ArrayLike<number>): number {
  const lpC = logSoftmax(cleanLogits);
  const lpA = logSoftmax(ablatedLogits);
  let kl = 0;
  for (let i = 0; i < lpC.length; i++) {
    kl += Math.exp(lpC[i]) * (lpC[i] - lpA[i]);
  }
  // Tiny negative values are float noise on identical/near-identical inputs.
  return kl;
}

/** Index of the maximum logit (first index on ties). */
export function argmax(logits: ArrayLike<number>): number {
  let best = 0;
  for (let i = 1; i < logits.length; i++) if (logits[i] > logits[best]) best = i;
  return best;
}

/**
 * Change in the log-probability of the clean run's top word:
 * logp_ablated(topClean) - logp_clean(topClean). Signed: negative means the
 * ablation made the clean top word less likely.
 */
export function topWordLogprobChange(cleanLogits: ArrayLike<number>, ablatedLogits: ArrayLike<number>): number {
  const top = argmax(cleanLogits);
  const lpC = logSoftmax(cleanLogits);
  const lpA = logSoftmax(ablatedLogits);
  return lpA[top] - lpC[top];
}

/** top1 - top2 logit margin of a single distribution. */
export function topMargin(logits: ArrayLike<number>): number {
  let top1 = -Infinity;
  let top2 = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    const v = logits[i];
    if (v > top1) {
      top2 = top1;
      top1 = v;
    } else if (v > top2) {
      top2 = v;
    }
  }
  return top1 - top2;
}

/**
 * Change in the top-1 minus top-2 logit margin: clean margin - ablated margin.
 * Signed: positive means the ablation shrank the leader's advantage (the same
 * sign convention as the page's head grid). Each side uses its own top-1/top-2.
 */
export function marginChange(cleanLogits: ArrayLike<number>, ablatedLogits: ArrayLike<number>): number {
  return topMargin(cleanLogits) - topMargin(ablatedLogits);
}

/** L2 norm of (b - a) over the full vocabulary. */
export function l2Diff(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let ss = 0;
  for (let i = 0; i < a.length; i++) {
    const d = b[i] - a[i];
    ss += d * d;
  }
  return Math.sqrt(ss);
}

/** Indices of the top-k logits, descending. */
export function topKIndices(logits: ArrayLike<number>, k: number): number[] {
  return Array.from({ length: logits.length }, (_, i) => i)
    .sort((a, b) => logits[b] - logits[a])
    .slice(0, k);
}

/**
 * Share of the squared L2 change concentrated in a set of vocab indices:
 * sum_{i in indices} (b-a)^2 / sum_all (b-a)^2. Returns 0 when there is no change.
 */
export function squaredShareInIndices(a: ArrayLike<number>, b: ArrayLike<number>, indices: ArrayLike<number>): number {
  let ssAll = 0;
  for (let i = 0; i < a.length; i++) {
    const d = b[i] - a[i];
    ssAll += d * d;
  }
  if (ssAll === 0) return 0;
  let ssTop = 0;
  for (let k = 0; k < indices.length; k++) {
    const d = b[indices[k]] - a[indices[k]];
    ssTop += d * d;
  }
  return ssTop / ssAll;
}
