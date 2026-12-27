// @vitest-environment jsdom
import { describe, it, expect, beforeAll, vi } from 'vitest';
import { render } from '@testing-library/svelte';
import { Tensor } from '../src/engine/tensor';
import type { StepState } from '../src/engine/forward';
import type { ExecutionState } from '../src/bridge/controller';
import AttentionMap from '../src/ui/components/AttentionMap.svelte';
import NarrativeBar from '../src/ui/components/NarrativeBar.svelte';

// Svelte transitions (fly) require requestAnimationFrame; jsdom may not provide it
beforeAll(() => {
  if (typeof globalThis.requestAnimationFrame !== 'function') {
    vi.stubGlobal('requestAnimationFrame', (cb: FrameRequestCallback) =>
      setTimeout(() => cb(performance.now()), 0)
    );
  }
});

function makeStepState(overrides: Partial<StepState> = {}): StepState {
  // 2 heads × seqLen 4 attention field, position 1 (2 visible columns)
  const attentionScores = new Tensor(
    new Float32Array([
      0.8, 0.2, 0, 0, // head 0 focuses pos 0
      0.1, 0.9, 0, 0, // head 1 focuses pos 1
    ]),
    [2, 4]
  );
  return {
    layer: 0,
    phase: 'post-attention',
    position: 1,
    residual: Tensor.zeros([8]),
    attentionScores,
    ...overrides,
  };
}

function makeExecState(overrides: Partial<ExecutionState> = {}): ExecutionState {
  return {
    status: 'running',
    currentStep: makeStepState(),
    result: null,
    error: null,
    ...overrides,
  };
}

describe('AttentionMap component', () => {
  it('shows a self-explanatory empty state before any attention pass', () => {
    const { getByText } = render(AttentionMap, { props: { stepState: null } });
    getByText(/Each row fills in when the model looks back/);
    getByText(/waiting for the first look back/);
  });

  it('renders one row per head with correct focus annotations', () => {
    const { getByText, getAllByText, container } = render(AttentionMap, {
      props: {
        stepState: makeStepState(),
        positionLabels: [
          { text: '<s>', id: 1 },
          { text: ' Once', id: 42 },
        ],
      },
    });
    getByText('H0');
    getByText('H1');
    getByText(/looking back over 2 words/);
    // Head 0's favorite is position 0 ("<s>" trims to empty → falls back to #1);
    // head 1's favorite is position 1 → "Once"
    const rows = container.querySelectorAll('.space-y-1 > div');
    expect(rows.length).toBe(3); // 2 head rows + label row
    // "Once" is head 1's top focus AND the position-1 axis label
    expect(getAllByText('"Once"').length).toBeGreaterThanOrEqual(2);
  });

  it('dims non-highlighted rows when a head in the displayed layer is highlighted', () => {
    const { container } = render(AttentionMap, {
      props: { stepState: makeStepState(), highlightedHead: { layer: 0, head: 1 } },
    });
    const headRows = container.querySelectorAll('.space-y-1 > div');
    expect(headRows[0].className).toContain('opacity-30');
    expect(headRows[1].className).not.toContain('opacity-30');
  });

  it('shows no highlight or switched-off marker when the part is in another layer', () => {
    // The step state displays layer 0. L5:H4 being switched off or hovered in
    // Act 2 must not mark any row here: layer 1..5 parts are not in this view.
    const { container, queryByText } = render(AttentionMap, {
      props: {
        stepState: makeStepState(),
        highlightedHead: { layer: 5, head: 1 },
        severedHead: { layer: 5, head: 1 },
      },
    });
    const headRows = container.querySelectorAll('.space-y-1 > div');
    expect(headRows[0].className).not.toContain('opacity-30');
    expect(headRows[1].className).not.toContain('opacity-30');
    expect(queryByText(/✕/)).toBeNull();
  });

  it('marks the row only when both the displayed layer and the head match', () => {
    const { getByText, container } = render(AttentionMap, {
      props: { stepState: makeStepState(), severedHead: { layer: 0, head: 1 } },
    });
    getByText(/H1\s*✕/);
    const other = container.querySelector('.space-y-1 > div span');
    expect(other?.textContent ?? '').not.toContain('✕');
  });
});

describe('NarrativeBar component', () => {
  it('explains the idle state in plain language', () => {
    const { getByText, getAllByText } = render(NarrativeBar, { props: { state: null } });
    getByText('A word waits at the start');
    expect(getAllByText(/Press Step or Play/).length).toBeGreaterThan(0);
  });

  it('narrates the layer-0 attention phase', () => {
    const { getByText, getAllByText } = render(NarrativeBar, {
      props: { state: makeExecState() },
    });
    getByText('Six parts look at the earlier words');
    expect(getAllByText(/Layer 0, looking back/).length).toBeGreaterThan(0);
  });

  it('names the sampled token on completion', () => {
    const { getByText } = render(NarrativeBar, {
      props: {
        state: makeExecState({ status: 'completed', currentStep: null }),
        sampledPiece: ' upon',
        currentPos: 1,
      },
    });
    getByText(/It picked " upon"/);
  });

  it('treats a running state without a step as queued', () => {
    const { getByText } = render(NarrativeBar, {
      props: { state: makeExecState({ currentStep: null }), currentToken: 7, currentPos: 3 },
    });
    getByText('The next word waits at the start');
  });
});
