<script lang="ts">
  // The story in one picture: the sentence so far, arcs showing which earlier
  // words one part (attention head) looks back at, the AI's next-word guess,
  // and what that guess becomes when the part is switched off.
  // Read-only over the engine: it replays the sequence with a capture hook and
  // calls the existing comparison helper. No model or scoring code lives here.
  import { createEventDispatcher, onDestroy, onMount, tick } from 'svelte';
  import { fade, fly } from 'svelte/transition';
  import type { ModelConfig, ModelWeights } from '../../engine/model';
  import type { Tokenizer } from '../../engine/tokenizer';
  import { HookRegistry } from '../../engine/hooks';
  import { forward, createRunBuffers } from '../../engine/forward';
  import {
    compareHeadAblationAsync,
    comparisonCacheKey,
    type AblationComparisonResult,
  } from '../../engine/analysis';

  export let config: ModelConfig | null = null;
  export let weights: ModelWeights | null = null;
  export let tokenizer: Tokenizer | null = null;
  /** input ids by position, BOS first */
  export let tokens: number[] = [1];
  /** position whose next word is being guessed */
  export let pos: number = 0;
  /** the part to show and switch off; null while it is still being found */
  export let head: { layer: number; head: number } | null = null;
  /** example = finished run shown before the visitor presses anything */
  export let mode: 'example' | 'live' | 'empty' = 'live';
  /** true while the model is writing; heavy work waits until it stops */
  export let busy: boolean = false;

  // Height hold: the picture may grow at once, but only shrinks after its
  // content has stayed smaller for a moment with nothing being measured.
  // Otherwise every prompt or part change empties it for ~1s and the whole
  // page below jumps up and back.
  let innerH = 0;
  let lockH = 0;
  let shrinkTimer: ReturnType<typeof setTimeout> | null = null;
  export let scanProgress: { done: number; total: number } | null = null;
  export let baseline: { key: string; logits: Float32Array } | null = null;
  /** contrasting experiments the visitor can pick (flips / less sure / nothing) */
  export let experiments: { id: string; label: string }[] = [];
  /** the selected experiment while an example is showing; null during a live run */
  export let activeExperiment: string | null = null;
  /** any change turns the part back on so each experiment starts the same way */
  export let resetToken: string = '';

  const dispatch = createEventDispatcher<{ play: void; explore: void; experiment: string }>();

  let switchedOff = false;
  $: resetToken, (switchedOff = false);

  // Staged switch-off, about 0.8 s in all (Heer & Robertson: transitions near
  // 1 s; take things away before adding): the part's lines fade first
  // (CSS, 0–220 ms), the candidate bars reweight together (CSS, 200–560 ms),
  // then the new word lands (480–760 ms) and the explanation follows.
  // Reduced-motion users get the end state at once.
  const reduceMotion =
    typeof window !== 'undefined' && !!window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
  const WORD_IN = reduceMotion ? { duration: 0 } : { y: 10, duration: 280, delay: 480 };
  const NOTE_IN = reduceMotion ? { duration: 0 } : { duration: 220, delay: 620 };

  // ── words on the page ────────────────────────────────────────────────
  // Sub-word pieces ("L" + "ily", "play" + ".") are merged into one chip for
  // reading; a chip's attention is the sum over its pieces. The current
  // token always keeps its own chip — it is the one doing the looking.
  $: words = (() => {
    const out: { text: string; idx: number[] }[] = [];
    const last = Math.min(pos, tokens.length - 1);
    for (let i = 0; i <= last; i++) {
      if (i === 0) {
        out.push({ text: 'start', idx: [0] });
        continue;
      }
      const piece = tokenizer ? tokenizer.decode(tokens[i - 1], tokens[i]) : '';
      const joins = i > 1 && i !== last && !/^\s/.test(piece) && out.length > 1
        && !out[out.length - 1].idx.includes(last);
      if (joins) {
        const prev = out[out.length - 1];
        prev.text += piece;
        prev.idx.push(i);
      } else {
        out.push({ text: piece.trim() || '·', idx: [i] });
      }
    }
    return out;
  })();
  // Size the sentence to the space it has: a short story gets big words.
  $: scale = words.length <= 12 ? 'xl' : words.length <= 22 ? 'lg' : 'md';
  $: chipAttn = attn ? words.map((w) => w.idx.reduce((sum, i) => sum + (attn![i] ?? 0), 0)) : null;

  // ── attention of the chosen part at this position (read-only replay) ─
  const attnCache = new Map<string, number[]>();
  const compCache = new Map<string, AblationComparisonResult>();
  let attn: number[] | null = null;
  let comp: AblationComparisonResult | null = null;
  let loading = false;
  let ticket = 0;

  async function captureAttention(
    seq: number[],
    p: number,
    layer: number,
    h: number,
    isCancelled: () => boolean
  ): Promise<number[] | null> {
    if (!config || !weights) return null;
    const hooks = new HookRegistry();
    let row: number[] | null = null;
    hooks.register(`layer.${layer}.attn.scores`, (t, ctx) => {
      if (ctx.position !== p) return;
      const seqLen = t.shape[1];
      const off = t.offset + h * seqLen;
      row = Array.from(t.data.subarray(off, off + p + 1));
    });
    const bufs = createRunBuffers(config);
    let budget = performance.now();
    for (let i = 0; i <= p; i++) {
      forward(seq[i], i, config, weights, bufs, hooks);
      if (isCancelled()) return null;
      if (performance.now() - budget > 24) {
        await new Promise((r) => setTimeout(r, 0));
        budget = performance.now();
      }
    }
    return row;
  }

  async function measure(seq: number[], p: number, hd: { layer: number; head: number }) {
    if (!config || !weights || !tokenizer) return;
    const my = ++ticket;
    const cancelled = () => ticket !== my;
    const key = `${comparisonCacheKey(seq, p)}|${hd.layer}:${hd.head}`;
    const a = attnCache.get(key);
    const c = compCache.get(key);
    if (a && c) {
      attn = a;
      comp = c;
      loading = false;
      return;
    }
    // Never show the previous part's result under the new part's name
    attn = a ?? null;
    comp = null;
    loading = true;
    const nextAttn = a ?? (await captureAttention(seq, p, hd.layer, hd.head, cancelled));
    if (cancelled() || !nextAttn) return;
    attnCache.set(key, nextAttn);
    attn = nextAttn;
    const baseKey = comparisonCacheKey(seq, p);
    const nextComp =
      c ??
      (await compareHeadAblationAsync(seq, p, hd.layer, hd.head, config, weights, tokenizer, {
        baselineLogits: baseline && baseline.key === baseKey ? baseline.logits : undefined,
        isCancelled: cancelled,
      }));
    if (cancelled() || !nextComp) return;
    compCache.set(key, nextComp);
    comp = nextComp;
    loading = false;
  }

  $: measureKey = head && !busy && mode !== 'empty' && pos > 0
    ? `${comparisonCacheKey(tokens, pos)}|${head.layer}:${head.head}`
    : '';
  let lastKey = '';
  $: if (measureKey !== lastKey) {
    lastKey = measureKey;
    if (measureKey && head) {
      measure(tokens, pos, head);
    } else {
      ticket++;
      attn = null;
      comp = null;
      loading = false;
    }
  }

  // ── arcs: measured from the rendered word chips ──────────────────────
  let wrap: HTMLDivElement;
  let chipEls: HTMLElement[] = [];
  let arcs: { d: string; w: number; key: string }[] = [];
  let box = { w: 0, h: 0 };
  let strokeScale = 1;

  $: tint = (i: number) => {
    if (!chipAttn || i === words.length - 1) return 0;
    return chipAttn[i] ?? 0;
  };

  async function layoutArcs() {
    await tick();
    if (!wrap || !chipAttn) {
      arcs = [];
      return;
    }
    const base = wrap.getBoundingClientRect();
    box = { w: base.width, h: base.height };
    const last = chipEls[words.length - 1];
    if (!last) return;
    const lr = last.getBoundingClientRect();
    const x1 = lr.left - base.left + lr.width / 2;
    const y1 = lr.top - base.top;
    // Arcs only where they stay readable: to words on the current row (drawn
    // above it) and on the row just above (an S-curve through the gap).
    // Words further up keep their tint and % label instead of a line
    // that would cut through the rows between.
    const rowH = lr.height;
    const rowGap = wrap.querySelector('ol') ? parseFloat(getComputedStyle(wrap.querySelector('ol')!).rowGap) || 28 : 28;
    strokeScale = Math.max(1, rowH / 30);
    const out: { d: string; w: number; key: string }[] = [];
    for (const i of topChips) {
      const w = chipAttn[i];
      const r = chipEls[i]?.getBoundingClientRect();
      if (!r) continue;
      const x2 = r.left - base.left + r.width / 2;
      const y2 = r.top - base.top;
      const rowsUp = Math.round((y1 - y2) / (rowH + rowGap));
      let d = '';
      if (rowsUp === 0) {
        const top = y1 - (rowH * 0.45 + Math.min(rowH * 1.4, Math.abs(x1 - x2) * 0.16));
        d = `M ${x1} ${y1 - 2} C ${x1} ${top}, ${x2} ${top}, ${x2} ${y2 - 2}`;
      } else if (rowsUp === 1) {
        const yb = r.bottom - base.top + 2;
        const mid = (yb + y1) / 2;
        d = `M ${x1} ${y1 - 2} C ${x1} ${mid}, ${x2} ${mid}, ${x2} ${yb}`;
      }
      if (d) out.push({ d, w, key: `${i}-${w.toFixed(3)}` });
    }
    arcs = out;
  }

  // The four words this part attends to most, as chip indices
  $: topChips = chipAttn
    ? chipAttn
        .slice(0, words.length - 1)
        .map((w, i) => ({ w, i }))
        .filter((t) => t.w >= 0.04)
        .sort((a, b) => b.w - a.w)
        .slice(0, 4)
        .map((t) => t.i)
    : [];

  $: if (chipAttn || words) layoutArcs();

  let ro: ResizeObserver | null = null;
  onMount(() => {
    ro = new ResizeObserver(() => layoutArcs());
    // border-box: the space above the words animates (padding), and the
    // lines must follow the words while it does
    if (wrap) ro.observe(wrap, { box: 'border-box' });
  });
  onDestroy(() => {
    ticket++;
    ro?.disconnect();
  });

  // ── the guess, before and after ──────────────────────────────────────
  const pct = (p: number) => {
    const v = p * 100;
    if (v >= 99.5) return `${v.toFixed(1)}%`;
    if (v < 1) return v < 0.1 ? '<0.1%' : `${v.toFixed(1)}%`;
    return `${Math.round(v)}%`;
  };
  const quote = (s: string) => `“${s.trim() || s}”`;
  // Candidate list: one decimal, so a close call (23.7% vs 24.2%) is visible
  const pct1 = (p: number) => {
    const v = p * 100;
    if (v >= 99.95) return '100%';
    if (v < 0.1) return '<0.1%';
    return `${v.toFixed(1)}%`;
  };

  $: before = comp ? comp.baselineTop.tokenPiece : null;
  $: beforeP = comp ? comp.baselineTopProb : 0;
  $: runnerUp = comp && comp.top3Pairs[1] ? comp.top3Pairs[1] : null;
  $: after = comp ? comp.ablatedTop.tokenPiece : null;
  $: flipped = comp ? comp.predictionFlipped : false;
  $: afterP = comp
    ? flipped
      ? comp.top3Pairs.find((t) => t.tokenId === comp!.ablatedTop.tokenId)?.ablatedProb ?? null
      : comp.ablatedTopProb
    : null;
  $: closeCall = !!(runnerUp && runnerUp.baselineProb >= beforeP * 0.5);
  $: barelyMoved = comp && !flipped ? Math.abs(beforeP - comp.ablatedTopProb) < 0.02 : false;
  $: partName = head ? `L${head.layer}·H${head.head}` : '';

  // ── the top candidate words, before and after ────────────────────────
  // Within one run, p(word) = p(top) · exp(logit(word) − logit(top)), so the
  // top-5 logits the comparison already returns give every probability
  // exactly — no extra model pass and no change to the scoring code. A word
  // that drops out of the switched-off run's top 5 only has an upper bound.
  type Candidate = {
    id: number;
    piece: string;
    before: number;
    after: number | null;
    afterBound: number | null;
  };
  $: candidates = (() => {
    if (!comp) return [] as Candidate[];
    const c = comp;
    const baseRef = c.baselineTop5[0].logit;
    const baseP = (logit: number) => c.baselineTopProb * Math.exp(logit - baseRef);
    const ablP = (logit: number) => c.ablatedTopProb * Math.exp(logit - c.ablatedTopTokenLogit);
    const ablLogit = new Map(c.ablatedTop5.map((t) => [t.tokenId, t.logit]));
    const floor = ablP(Math.min(...c.ablatedTop5.map((t) => t.logit)));
    const rows: Candidate[] = c.baselineTop5.map((t) => {
      const al = ablLogit.get(t.tokenId);
      return {
        id: t.tokenId,
        piece: t.tokenPiece,
        before: baseP(t.logit),
        after: al !== undefined ? ablP(al) : null,
        afterBound: al !== undefined ? null : floor,
      };
    });
    const newTop = c.ablatedTop5[0];
    if (!rows.some((r) => r.id === newTop.tokenId)) {
      rows[rows.length - 1] = {
        id: newTop.tokenId,
        piece: newTop.tokenPiece,
        before: baseP(newTop.logit - (newTop.delta ?? 0)),
        after: ablP(newTop.logit),
        afterBound: null,
      };
    }
    return rows;
  })();
  $: maxP = Math.max(0.01, ...candidates.map((r) => Math.max(r.before, r.after ?? 0)));
  $: topAfterId = comp ? comp.ablatedTop.tokenId : -1;
  $: topBeforeId = comp ? comp.baselineTop.tokenId : -1;
  // Only the ~1s re-measure after a prompt/experiment change is held; while
  // the AI writes, the picture fits its content (no blank band).
  $: holding = loading;
  $: {
    if (shrinkTimer) clearTimeout(shrinkTimer);
    if (innerH > lockH) lockH = innerH;
    else if (innerH && innerH < lockH && !holding) {
      shrinkTimer = setTimeout(() => (lockH = innerH), 300);
    }
  }
</script>

<!-- overflow-anchor:none: the browser must not anchor scrolling to words in
     here; when they re-render it scrolled the whole page by hundreds of px. -->
<div class="story-stage" data-testid="story-stage" style={`overflow-anchor:none;${lockH ? `min-height:${lockH}px` : ''}`}>
<div bind:clientHeight={innerH}>
  {#if experiments.length}
    <div class="mb-4 flex flex-col sm:flex-row sm:items-center gap-2 sm:gap-3">
      <span class="text-[13px] font-sans font-semibold text-ink shrink-0">Try three experiments:</span>
      <div class="stage-exps" role="group" aria-label="Experiments">
        {#each experiments as x}
          <button
            type="button"
            class={`stage-exp ${activeExperiment === x.id ? 'is-active' : ''}`}
            aria-pressed={activeExperiment === x.id}
            on:click={() => dispatch('experiment', x.id)}
          >
            {x.label}
          </button>
        {/each}
      </div>
    </div>
  {/if}
  <div class="grid grid-cols-1 lg:grid-cols-[minmax(0,1fr)_17rem] gap-4 lg:gap-6 items-stretch">
    <!-- The sentence, with the chosen part's look-back arcs drawn on it -->
    <figure class="min-w-0">
      <figcaption class="flex flex-wrap items-baseline gap-x-2 gap-y-1 text-[13px] font-sans text-ink-secondary">
                <span class="font-semibold text-ink">
          {mode === 'example' ? 'The AI wrote this story' : mode === 'empty' ? 'Your story start' : 'The story so far'}
        </span>
        {#if mode === 'example'}
          <span class="text-ink-muted">from the start “{words.slice(1, 7).map((w) => w.text).join(' ')}…”</span>
        {/if}
      </figcaption>

      <div bind:this={wrap} class={`stage-sentence scale-${scale} ${topChips.length ? 'has-arcs' : ''} relative mt-1 pb-1`}>
        <svg
          class="absolute inset-0 w-full h-full pointer-events-none overflow-visible"
          viewBox={`0 0 ${box.w || 1} ${box.h || 1}`}
          preserveAspectRatio="none"
          aria-hidden="true"
        >
          {#each arcs as a (a.key)}
            <path
              d={a.d}
              pathLength={switchedOff ? undefined : 100}
              fill="none"
              class={`stage-arc ${switchedOff ? 'is-off' : ''}`}
              stroke-width={(1.25 + a.w * 5) * strokeScale}
              stroke-linecap="round"
              opacity={switchedOff ? 0.45 : 0.35 + a.w * 0.65}
            />
          {/each}
        </svg>

        <ol class="stage-words relative flex flex-wrap items-end list-none" aria-label="Story words">
          {#each words as w, i}
            {@const isLast = i === words.length - 1 && mode !== 'empty'}
            {@const t = tint(i)}
            <li
              bind:this={chipEls[i]}
              class={`stage-word ${i === 0 ? 'is-start' : ''} ${isLast ? 'is-current' : ''} ${isLast && switchedOff ? 'is-current-off' : ''}`}
              style={!isLast && t > 0.04 ? `--look:${Math.min(1, 0.15 + t)}` : ''}
              title={!isLast && chipAttn ? `${Math.round((chipAttn[i] ?? 0) * 100)}% of this part's attention` : undefined}
            >
              {w.text}
              {#if chipAttn && !switchedOff && topChips.includes(i)}
                <span class="stage-pct">{Math.round((chipAttn[i] ?? 0) * 100)}%</span>
              {/if}
            </li>
          {/each}
          {#if mode !== 'empty'}
            <li class="stage-word is-next" aria-label="next word">
              {#if busy}…{:else if comp}{#key switchedOff}<span in:fade={NOTE_IN.duration ? { duration: 200, delay: 480 } : { duration: 0 }}>{switchedOff && after ? after.trim() : before?.trim()}</span>{/key}{:else}?{/if}
            </li>
          {/if}
        </ol>
      </div>

      <p class="mt-3 flex flex-wrap items-center gap-x-2 gap-y-1 text-[13px] font-sans text-ink-secondary min-h-[1.25rem]">
        {#if mode === 'empty'}
          Press Play and the AI continues this story one word at a time.
        {:else if busy}
          <span class="w-2 h-2 rounded-full bg-ink animate-pulse shrink-0"></span>
          The AI is writing. When it stops, you can switch one of its parts off.
        {:else if !head}
          <span class="w-2 h-2 rounded-full bg-slate-400 animate-pulse shrink-0"></span>
          Finding the part that matters most for this word{scanProgress ? ` (${scanProgress.done} of ${scanProgress.total} checked)` : ''}…
        {:else if attn}
          <span class={`stage-swatch ${switchedOff ? 'is-off' : ''}`}></span>
          <span>
            {#if switchedOff}
              Part <strong class="font-mono text-ink">{partName}</strong> is switched off, so it no longer looks back.
            {:else}
              Lines show where part <strong class="font-mono text-ink">{partName}</strong> looks back before the AI picks its next word.
            {/if}
          </span>
        {:else}
          <span class="w-2 h-2 rounded-full bg-slate-400 animate-pulse shrink-0"></span>
          Measuring part {partName}…
        {/if}
      </p>
    </figure>

    <!-- The guess, then the experiment: switch the part off, watch the word -->
    <div class="min-w-0 flex flex-col gap-3 lg:border-l lg:border-hairline lg:pl-6">
      <div class="flex items-baseline gap-2 text-[13px] font-sans">
                <span class="font-semibold text-ink">Its next word</span>
      </div>

      <div class={`stage-guess ${switchedOff && flipped ? 'is-flipped' : ''}`} aria-live="polite">
        {#if mode === 'empty'}
          <span class="text-ink-muted text-sm font-sans">Not written yet</span>
        {:else if busy}
          <span class="text-ink-muted text-sm font-sans">Writing…</span>
        {:else if comp && before}
          <!-- The original word never leaves: it is struck through once the bars
               have moved, then the new word lands beside it -->
          <span class="stage-word-row">
            <span class={`stage-word-big ${switchedOff && flipped ? 'is-struck' : ''}`}>{before.trim()}</span>
            {#if switchedOff && flipped && after}
              <span class="text-ink-muted text-lg" aria-hidden="true" in:fade={NOTE_IN.duration ? { duration: 200, delay: 420 } : { duration: 0 }}>→</span>
              <span class="stage-word-big is-new" in:fly={WORD_IN}>{after.trim()}</span>
            {/if}
          </span>
          <ol class="stage-cands" aria-label="Top candidate words">
            {#each candidates as r (r.id)}
              {@const isTop = switchedOff ? r.id === topAfterId : r.id === topBeforeId}
              {@const shown = switchedOff ? r.after : r.before}
              <li class={`stage-cand ${isTop ? 'is-top' : ''}`}>
                <span class="stage-cand-word">{r.piece.trim() || '·'}</span>
                <span class="stage-cand-track">
                  {#if switchedOff}
                    <span class="stage-cand-ghost" style={`width:${(r.before / maxP) * 100}%`} aria-hidden="true"></span>
                  {/if}
                  <span
                    class={`stage-cand-bar ${switchedOff ? 'is-off' : ''}`}
                    style={`width:${shown !== null ? Math.max(1.5, (shown / maxP) * 100) : 0}%`}
                  ></span>
                </span>
                <span class="stage-cand-pct">
                  {#if shown !== null}{pct1(shown)}{:else if r.afterBound !== null}&lt;{pct1(r.afterBound)}{/if}
                </span>
              </li>
            {/each}
          </ol>
          <div class="w-full mt-1 space-y-1">
            <div class="text-[13px] font-sans text-ink-secondary">
              {#if switchedOff && flipped}
                Now {quote(after ?? '')}{afterP !== null ? ` at ${pct(afterP)}` : ''}. Before: {quote(before)} at {pct(beforeP)}.
              {:else if switchedOff}
                Still {quote(before)}, now {pct(comp.ablatedTopProb)} sure (was {pct(beforeP)}).
              {:else}
                Its top {candidates.length} candidates, out of 32,000 words.
              {/if}
            </div>
          </div>
        {:else}
          <span class="text-ink-muted text-sm font-sans">…</span>
        {/if}
      </div>

      <div class="flex items-baseline gap-2 text-[13px] font-sans">
                <span class="font-semibold text-ink">Switch one part off</span>
      </div>

      {#if mode === 'empty'}
        <button type="button" class="stage-cta" on:click={() => dispatch('play')}>▶ Play</button>
      {:else}
        <button
          type="button"
          class={`stage-toggle ${switchedOff ? 'is-on' : ''}`}
          aria-pressed={switchedOff}
          disabled={!comp || busy}
          on:click={() => (switchedOff = !switchedOff)}
        >
          <span class="stage-toggle-dot" aria-hidden="true"></span>
          <span class="min-w-0">
            {#if switchedOff}
              Part {partName} is off · <span class="underline underline-offset-2">turn it back on</span>
            {:else}
              Switch off part {partName || '…'}
            {/if}
          </span>
        </button>
      {/if}
      <p class="mt-2 text-[11px] font-sans text-ink-secondary leading-snug max-w-md">
        Switching a part off re-runs the story from the first word with that part off. The step-by-step chapters below always show the normal model.
      </p>
    </div>
  </div>

  <!-- What it means, then the obvious next step -->
  {#if comp && !busy && mode !== 'empty'}
    <div class="mt-4 pt-3 border-t border-hairline flex flex-col sm:flex-row sm:items-center justify-between gap-3">
      {#key switchedOff}
      <p class="text-sm font-sans text-ink leading-snug max-w-2xl" in:fade={NOTE_IN}>
        {#if !switchedOff}
          Switch the part off to see if the AI's next word depends on it.
        {:else if flipped}
          Without part {partName} the AI picks {quote(after ?? '')} instead of {quote(before ?? '')}, so this part was helping choose the word.
          {#if closeCall}<span class="text-ink-secondary"> It was a close call: the AI was already torn between the two.</span>{/if}
        {:else if barelyMoved}
          Switching part {partName} off barely changes anything here. Many parts don't matter for any one word.
        {:else}
          The word stays {quote(before ?? '')}, but the AI is less sure of it, so this part was backing that choice.
        {/if}
      </p>
      {/key}
      {#if mode === 'example'}
        <button type="button" class="stage-cta shrink-0" on:click={() => dispatch('play')}>▶ Watch it write this live</button>
      {:else}
        <button type="button" class="stage-cta is-secondary shrink-0" on:click={() => dispatch('explore')}>Try another part →</button>
      {/if}
    </div>
  {/if}
</div>
</div>

<style>
  /* Sentence scale: everything is in em, so one font-size sizes the picture */
  /* Room above the words for the attention lines, only when lines are drawn */
  .stage-sentence { font-size: clamp(15px, 1.4vw, 19px); padding-top: 0.5em; transition: padding-top 300ms cubic-bezier(0.22, 1, 0.36, 1); }
  .stage-sentence.has-arcs { padding-top: 2.6em; }
  .stage-sentence.scale-lg { font-size: clamp(16px, 1.9vw, 25px); }
  .stage-sentence.scale-xl { font-size: clamp(18px, 2.6vw, 34px); }
  .stage-sentence.scale-xl.has-arcs { padding-top: 3em; }
  @media (prefers-reduced-motion: reduce) { .stage-sentence { transition: none; } }
  .stage-words { column-gap: 0.3em; row-gap: 2em; }
  .stage-pct {
    position: absolute;
    right: -2px;
    top: calc(100% + 0.25em);
    font: 700 max(11px, 0.5em)/1 'JetBrains Mono', ui-monospace, monospace;
    color: #005b8e;
    pointer-events: none;
  }
  .stage-word {
    position: relative;
    padding: 0.18em 0.42em;
    border-radius: 4px;
    font: 500 1em/1.35 'General Sans', system-ui, sans-serif;
    color: #111215;
    background: color-mix(in srgb, #0072B2 calc(var(--look, 0) * 30%), #ffffff);
    border: 1px solid color-mix(in srgb, #0072B2 calc(var(--look, 0) * 70%), #e4e4e0);
    transition: background-color 300ms, border-color 300ms, color 300ms;
  }
  .stage-word.is-start {
    font: 600 0.62em/2.2 'JetBrains Mono', ui-monospace, monospace;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #5f6370;
  }
  .stage-word.is-current {
    background: #111215;
    color: #fff;
    border-color: #111215;
  }
  .stage-word.is-current-off {
    background: #fff;
    color: #aa4b00;
    border-color: #D55E00;
  }
  .stage-word.is-next {
    background: #fdf3dc;
    border: 1.5px dashed #ac7700;
    color: #8a5f00;
    font-weight: 700;
  }
  .stage-arc {
    stroke: #0072B2;
    stroke-dasharray: 100;
    stroke-dashoffset: 100;
    animation: stage-draw 700ms ease-out forwards;
  }
  .stage-arc {
    transition: stroke 220ms cubic-bezier(0.4, 0, 0.2, 1), opacity 220ms cubic-bezier(0.4, 0, 0.2, 1);
  }
  .stage-arc.is-off {
    stroke: #D55E00;
    stroke-dasharray: 4 5;
    stroke-dashoffset: 0;
    animation: none;
  }
  @keyframes stage-draw {
    to { stroke-dashoffset: 0; }
  }
  .stage-swatch {
    display: inline-block;
    width: 1.6rem;
    height: 0;
    border-top: 3px solid #0072B2;
    border-radius: 2px;
    flex-shrink: 0;
  }
  .stage-swatch.is-off {
    border-top: 3px dashed #D55E00;
  }
  .stage-guess {
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    gap: 0.5rem;
    padding: 0.75rem 0.9rem;
    border-radius: 6px;
    background: #fdf3dc;
    border: 1px solid #ecc977;
    min-height: 6.5rem;
    transition: background-color 280ms ease 480ms, border-color 280ms ease 480ms;
  }
  .stage-guess.is-flipped {
    background: #fbeee6;
    border-color: #eba477;
  }
  .stage-word-big {
    font: 800 3.1rem/1 'Fraunces', Georgia, serif;
    letter-spacing: -0.02em;
    color: #111215;
  }
  .stage-word-big {
    transition: font-size 240ms ease 300ms, color 240ms ease 300ms;
  }
  .stage-word-big.is-struck {
    font-size: 1.9rem;
    color: #5f6370;
    text-decoration: line-through;
    text-decoration-thickness: 2px;
  }
  .stage-word-big.is-new {
    color: #aa4b00;
  }
  .stage-cands {
    width: 100%;
    margin-top: 0.6rem;
    display: grid;
    gap: 0.3rem;
    list-style: none;
  }
  .stage-cand {
    display: grid;
    grid-template-columns: minmax(3.2rem, auto) 1fr 3.8rem;
    align-items: center;
    gap: 0.5rem;
    font: 500 13px/1.2 'General Sans', system-ui, sans-serif;
    color: #4b4e56;
  }
  .stage-cand.is-top {
    color: #111215;
    font-weight: 700;
  }
  .stage-cand-word {
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .stage-cand-track {
    position: relative;
    height: 8px;
    border-radius: 999px;
    background: rgba(17, 18, 21, 0.07);
  }
  .stage-cand-bar,
  .stage-cand-ghost {
    position: absolute;
    left: 0;
    top: 0;
    bottom: 0;
    border-radius: 999px;
  }
  .stage-cand-bar {
    background: #ac7700;
    transition: width 360ms cubic-bezier(0.22, 1, 0.36, 1) 200ms, background-color 200ms ease 200ms;
  }
  .stage-cand-bar.is-off {
    background: #D55E00;
  }
  .stage-cand-ghost {
    border: 1.5px dashed #767a85;
    background: transparent;
  }
  .stage-cand-pct {
    text-align: right;
    font: 600 12px/1 'JetBrains Mono', ui-monospace, monospace;
    font-variant-numeric: tabular-nums;
  }
  .stage-bar {
    height: 6px;
    border-radius: 999px;
    background: rgba(17, 18, 21, 0.08);
    overflow: hidden;
  }
  .stage-bar > span {
    display: block;
    height: 100%;
    border-radius: 999px;
    background: #ac7700;
    transition: width 400ms ease;
  }
  .stage-bar > span.is-new {
    background: #D55E00;
  }
  .stage-toggle {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    min-height: 48px;
    padding: 0.6rem 0.9rem;
    border-radius: 6px;
    border: 1.5px solid #111215;
    background: #fff;
    color: #111215;
    font: 600 13px/1.25 'General Sans', system-ui, sans-serif;
    text-align: left;
    box-shadow: 0 2px 0 #111215;
    transition: transform 80ms, box-shadow 80ms, background-color 200ms, color 200ms, border-color 200ms;
    cursor: pointer;
  }
  .stage-toggle:hover:not(:disabled):not(.is-on) {
    background: #fbeee6;
  }
  .stage-toggle.is-on:hover:not(:disabled) {
    background: #954100;
  }
  .stage-toggle:focus-visible,
  .stage-cta:focus-visible {
    outline: 2px solid #111215;
    outline-offset: 2px;
  }
  .stage-toggle:active:not(:disabled) {
    transform: translateY(2px);
    box-shadow: 0 0 0 #111215;
  }
  .stage-toggle:disabled {
    opacity: 0.45;
    cursor: wait;
  }
  .stage-toggle.is-on {
    background: #aa4b00;
    border-color: #7f3800;
    color: #fff;
    box-shadow: inset 0 2px 0 rgba(0, 0, 0, 0.25);
    transform: translateY(2px);
  }
  .stage-toggle-dot {
    width: 0.85rem;
    height: 0.85rem;
    border-radius: 999px;
    border: 2px solid currentColor;
    flex-shrink: 0;
    position: relative;
  }
  .stage-toggle.is-on .stage-toggle-dot::after {
    content: '';
    position: absolute;
    inset: 2px;
    border-radius: 999px;
    background: currentColor;
  }
  .stage-exps {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
  }
  .stage-exp {
    min-height: 44px;
    padding: 0.5rem 0.85rem;
    border-radius: 999px;
    border: 1.5px solid #bfc0ba;
    background: #fff;
    color: #111215;
    font: 600 13px/1.2 'General Sans', system-ui, sans-serif;
    transition: background-color 150ms, border-color 150ms, color 150ms, transform 80ms;
    cursor: pointer;
  }
  .stage-exp:hover:not(.is-active) {
    border-color: #111215;
    background: #f5f5f3;
  }
  .stage-exp:active {
    transform: translateY(1px);
  }
  .stage-exp.is-active {
    background: #111215;
    border-color: #111215;
    color: #fff;
  }
  .stage-exp:focus-visible {
    outline: 2px solid #111215;
    outline-offset: 2px;
  }
  .stage-cta {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 0.4rem;
    min-height: 44px;
    padding: 0.55rem 1rem;
    border-radius: 6px;
    background: #111215;
    color: #fff;
    font: 700 13px/1 'General Sans', system-ui, sans-serif;
    box-shadow: 0 2px 0 #000;
    transition: transform 80ms, box-shadow 80ms, background-color 150ms;
  }
  .stage-cta:hover {
    background: #000;
  }
  .stage-cta:active {
    transform: translateY(2px);
    box-shadow: 0 0 0 #000;
  }
  .stage-cta.is-secondary {
    background: #fff;
    color: #111215;
    border: 1.5px solid #111215;
    box-shadow: 0 2px 0 #111215;
  }
  .stage-cta.is-secondary:hover {
    background: #f5f5f3;
  }
  .stage-word-row {
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    gap: 0.5rem;
  }
  @media (prefers-reduced-motion: reduce) {
    .stage-arc { animation: none; stroke-dashoffset: 0; }
    .stage-arc,
    .stage-guess,
    .stage-cand-bar,
    .stage-word-big,
    .stage-word {
      transition-duration: 0ms !important;
      transition-delay: 0ms !important;
    }
  }
</style>
