// @vitest-environment jsdom
import { describe, it, expect, beforeAll, afterEach, vi } from 'vitest';
import { render, fireEvent, cleanup } from '@testing-library/svelte';
import { tick } from 'svelte';
import { Tensor } from '../src/engine/tensor';
import type { StepState } from '../src/engine/forward';
import type { ModelConfig, ModelWeights } from '../src/engine/model';
import type { Tokenizer } from '../src/engine/tokenizer';
import ResidualStreamView from '../src/ui/components/ResidualStreamView.svelte';

afterEach(() => cleanup());

beforeAll(() => {
  if (typeof globalThis.requestAnimationFrame !== 'function') {
    vi.stubGlobal('requestAnimationFrame', (cb: FrameRequestCallback) =>
      setTimeout(() => cb(performance.now()), 0)
    );
  }
});

// Tiny fake model: dim 2, vocab 4. The unembedding rows make token 1 the top
// candidate and token 2 the runner-up for the residual x = [1, 0], so the
// attribution gap direction is g = wcls[1] - wcls[2] = [1, 0].
const dim = 2;
const vocabSize = 4;
const config = { dim, vocabSize } as unknown as ModelConfig;
const weights = {
  rmsFinalWeight: new Tensor(new Float32Array([1, 1]), [dim]),
  wcls: new Tensor(
    new Float32Array([
      0, 0, // token 0
      5, 0, // token 1 — top
      4, 0, // token 2 — runner-up
      -1, 0, // token 3
    ]),
    [vocabSize, dim]
  ),
} as unknown as ModelWeights;
const tokenizer = { decode: (_prev: number, cur: number) => `T${cur}` } as unknown as Tokenizer;

// Per-head writes chosen so head 2 dominates the attribution of the
// top-vs-runner-up gap (vec·g: head0 = -2, head1 = 0.5, head2 = +3, while the
// rescale term is only ~0.29) and x_post = r_before + sum(vecs) stays exact.
function attnStep(): StepState {
  return {
    layer: 0,
    phase: 'post-attention',
    position: 1,
    residual: new Tensor(new Float32Array([1, 0]), [dim]),
    writes: {
      kind: 'heads',
      layer: 0,
      vecs: [
        new Float32Array([-2, 0]), // head 0
        new Float32Array([0.5, 0.5]), // head 1
        new Float32Array([3, 0]), // head 2 — the biggest push
      ],
    },
  };
}

function ffnStep(): StepState {
  return {
    layer: 0,
    phase: 'post-ffn',
    position: 1,
    residual: new Tensor(new Float32Array([1.2, 0.1]), [dim]),
    writes: {
      kind: 'ffn',
      layer: 0,
      vecs: [new Float32Array([0.2, 0.1])],
    },
  };
}

function props(stepState: StepState) {
  return { stepState, config, weights, tokenizer, currentToken: 1 };
}

describe('Best-guess-after-each-layer strip', () => {
  it('labels the attention and memory snapshots honestly instead of duplicating the layer name', async () => {
    const { component, getByText } = render(ResidualStreamView, { props: props(attnStep()) });
    await tick();
    await component.$set(props(ffnStep()));
    await tick();
    // One snapshot after attention, one after memory — labelled as what they are.
    getByText('L0 looks back');
    getByText('L0 memory');
  });

  it('clicking a pill jumps to the part that contributed most at that step, not a hard-coded one', async () => {
    const { component, getByText } = render(ResidualStreamView, { props: props(attnStep()) });
    await tick();
    const events: { layer: number; head: number }[] = [];
    component.$on('selectHead', (e: CustomEvent) => events.push(e.detail));
    // The attention-step pill must offer head 2 (the actual attribution leader).
    // The old hard-coded map would have sent head 1 for layer 0.
    await fireEvent.click(getByText('L0 looks back').closest('[role="button"]') as HTMLElement);
    expect(events).toEqual([{ layer: 0, head: 2 }]);
  });

  it('makes the pill non-clickable when no head led the step', async () => {
    const { component, getByText } = render(ResidualStreamView, { props: props(attnStep()) });
    await tick();
    await component.$set(props(ffnStep()));
    await tick();
    const events: { layer: number; head: number }[] = [];
    component.$on('selectHead', (e: CustomEvent) => events.push(e.detail));
    // The memory step's write is the FFN's — there is no head to jump to.
    await fireEvent.click(getByText('L0 memory').closest('[role="button"]') as HTMLElement);
    expect(events).toEqual([]);
  });
});
