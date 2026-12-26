/**
 * Unit tests for scripts/impact_metrics.ts using hand-computed examples.
 *
 * The expected values below are worked out analytically:
 *   logsumexp([2,0]) = 2 + ln(1+e^-2) = 2.1269280110429725
 *   logsumexp([1,0]) = 1 + ln(1+e^-1) = 1.3132616875182228
 *   softmax([2,0])   = [e^2/(e^2+1), 1/(e^2+1)] = [0.8807970779778823, 0.11920292202211755]
 */
import { describe, it, expect } from 'vitest';
import {
  logSoftmax,
  klDivergence,
  argmax,
  topWordLogprobChange,
  topMargin,
  marginChange,
  l2Diff,
  topKIndices,
  squaredShareInIndices,
} from '../scripts/impact_metrics';

describe('logSoftmax', () => {
  it('uniform logits give log(1/n) everywhere', () => {
    const lp = logSoftmax([0, 0]);
    expect(lp[0]).toBeCloseTo(-Math.log(2), 12);
    expect(lp[1]).toBeCloseTo(-Math.log(2), 12);
  });

  it('probabilities sum to 1', () => {
    const lp = logSoftmax([3.2, -1.7, 0.4, 2.2]);
    let sum = 0;
    for (const v of lp) sum += Math.exp(v);
    expect(sum).toBeCloseTo(1, 12);
  });

  it('matches logsumexp([2,0]) = 2 + ln(1+e^-2) by hand', () => {
    const lp = logSoftmax([2, 0]);
    expect(lp[0]).toBeCloseTo(-0.1269280110429725, 12);
    expect(lp[1]).toBeCloseTo(-2.1269280110429725, 12);
  });
});

describe('klDivergence', () => {
  it('is exactly 0 for identical distributions', () => {
    expect(klDivergence([2, 0], [2, 0])).toBe(0);
    expect(klDivergence([1, 2, 3], [1, 2, 3])).toBe(0);
  });

  it('matches the hand-computed swap case: KL = 2*(p-q) = 1.5231883119115294', () => {
    // clean [2,0], ablated [0,2]: every term of the sum is +-2 times a prob.
    // KL = 0.8807970779778823*2 - 0.11920292202211755*2
    expect(klDivergence([2, 0], [0, 2])).toBeCloseTo(1.5231883119115294, 10);
  });

  it('is asymmetric: KL(clean||ablated) != KL(ablated||clean) in general', () => {
    const fwd = klDivergence([2, 0], [1, 0]);
    const bwd = klDivergence([1, 0], [2, 0]);
    expect(fwd).not.toBeCloseTo(bwd, 8);
  });

  it('a constant shift of all logits changes nothing', () => {
    expect(klDivergence([2, 0], [102, 100])).toBeCloseTo(0, 10);
  });
});

describe('argmax', () => {
  it('returns the first index on ties', () => {
    expect(argmax([1, 2, 2, 0])).toBe(1);
  });
});

describe('topWordLogprobChange', () => {
  it('is 0 when the distribution is unchanged', () => {
    expect(topWordLogprobChange([2, 0], [2, 0])).toBe(0);
  });

  it('matches the hand-computed scale-down case: -0.1863336764752504', () => {
    // clean [2,0]: logp_c(top=idx0) = 2 - 2.1269280110429725 = -0.1269280110429725
    // ablated [1,0]: logp_a(idx0)      = 1 - 1.3132616875182228 = -0.3132616875182228
    // change = -0.3132616875182228 - (-0.1269280110429725) = -0.18633367647525036
    expect(topWordLogprobChange([2, 0], [1, 0])).toBeCloseTo(-0.18633367647525036, 12);
  });

  it('is positive when the ablation strengthens the clean top word', () => {
    // ablated [3,0] sharpens the same winner
    expect(topWordLogprobChange([2, 0], [3, 0])).toBeGreaterThan(0);
  });

  it('tracks the clean top word even when the ablated argmax flips', () => {
    // clean top is idx0; ablated [0,3] flips the winner to idx1, and idx0's
    // log-prob falls a lot — the metric must stay negative.
    const v = topWordLogprobChange([2, 0], [0, 3]);
    expect(v).toBeLessThan(-1);
  });
});

describe('marginChange', () => {
  it('topMargin picks the two largest even when unordered', () => {
    expect(topMargin([1, 5, 3])).toBeCloseTo(2, 12);
  });

  it('positive when the margin shrinks: clean [2,0] vs ablated [1,0] = 1', () => {
    expect(marginChange([2, 0], [1, 0])).toBeCloseTo(1, 12);
  });

  it('uses the ablated run own top-2 after a flip: clean [2,0] vs ablated [0.5,1] = 1.5', () => {
    // ablated margin = 1 - 0.5 = 0.5; change = 2 - 0.5
    expect(marginChange([2, 0], [0.5, 1])).toBeCloseTo(1.5, 12);
  });

  it('negative when the margin grows: clean [2,0] vs ablated [3,0] = -1', () => {
    expect(marginChange([2, 0], [3, 0])).toBeCloseTo(-1, 12);
  });
});

describe('l2Diff', () => {
  it('3-4-5 triangle', () => {
    expect(l2Diff([0, 0], [3, 4])).toBeCloseTo(5, 12);
  });
});

describe('topKIndices', () => {
  it('returns indices sorted by descending logit', () => {
    expect(topKIndices([5, 1, 4, 2, 3], 2)).toEqual([0, 2]);
  });
});

describe('squaredShareInIndices', () => {
  it('hand-computed share: b=[1,2,3] vs a=0, index 2 holds 9/14', () => {
    expect(squaredShareInIndices([0, 0, 0], [1, 2, 3], [2])).toBeCloseTo(9 / 14, 12);
    expect(squaredShareInIndices([0, 0, 0], [1, 2, 3], [0, 1])).toBeCloseTo(5 / 14, 12);
  });

  it('returns 0 when there is no change at all', () => {
    expect(squaredShareInIndices([1, 1], [1, 1], [0])).toBe(0);
  });
});
