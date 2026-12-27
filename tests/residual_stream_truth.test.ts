// @vitest-environment jsdom
import { describe, it, expect, beforeAll, vi } from 'vitest';
import { render } from '@testing-library/svelte';
import ResidualStreamView from '../src/ui/components/ResidualStreamView.svelte';

// Svelte transitions require requestAnimationFrame; jsdom may not provide it
beforeAll(() => {
  if (typeof globalThis.requestAnimationFrame !== 'function') {
    vi.stubGlobal('requestAnimationFrame', (cb: FrameRequestCallback) =>
      setTimeout(() => cb(performance.now()), 0)
    );
  }
});

describe('ResidualStreamView: the residual stream is shared, not per-part', () => {
  it('does not label any group of channels as belonging to a part', () => {
    const { container } = render(ResidualStreamView, { props: { stepState: null } });
    const text = container.textContent ?? '';
    // The residual stream is one shared vector: no H0..H5 bands, labels or captions.
    expect(text).not.toContain('one group per part');
    expect(text).not.toContain('H0');
    expect(text).not.toContain('H5');
    expect(text).not.toContain('48 numbers');
  });

  it('says the 288 numbers are shared by the whole model', () => {
    const { container } = render(ResidualStreamView, { props: { stepState: null } });
    const text = container.textContent ?? '';
    expect(text).toContain('288 shared numbers');
    expect(text).toContain('nothing is reserved for one part');
    expect(text).toContain('no group of numbers belongs to any one part');
  });


});
