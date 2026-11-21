<script lang="ts">
  import { onMount, tick } from 'svelte';
  import type { ExecutionState } from '../../bridge/controller';

  export let state: ExecutionState | null = null;
  export let currentToken: number = 1;
  export let inputPiece: string = '';

  const LAYERS = [0, 1, 2, 3, 4, 5];

  $: currentLayer = state?.currentStep?.layer ?? -1;
  $: currentPhase = state?.currentStep?.phase ?? null;
  $: isCompleted = state?.status === 'completed';
  $: isIdle = state?.status === 'idle' || !state;

  // Where-you-are marker: measured from the active box/pill so it sits
  // exactly above it, in a gap above the boxes (it never covers a label).
  let bus: HTMLDivElement | null = null;
  let markerX: number | null = null;
  async function placeMarker() {
    await tick();
    if (!bus) return;
    const key = isCompleted
      ? 'scores'
      : !state?.currentStep
      ? 'input'
      : `L${currentLayer}-${currentPhase === 'post-ffn' ? 'ffn' : 'attn'}`;
    const el = bus.querySelector(`[data-node="${key}"]`);
    if (!el) return;
    const b = bus.getBoundingClientRect();
    const r = el.getBoundingClientRect();
    markerX = r.left - b.left + bus.scrollLeft + r.width / 2;
    // On narrow screens the strip scrolls sideways: keep the active stop in
    // view (scrolls the strip only, never the page).
    const left = r.left - b.left;
    if (left < 0 || left + r.width > b.width) {
      bus.scrollTo({ left: markerX - bus.clientWidth / 2, behavior: 'smooth' });
    }
  }
  $: state, placeMarker();
  onMount(() => {
    const ro = new ResizeObserver(() => placeMarker());
    if (bus) ro.observe(bus);
    return () => ro.disconnect();
  });
  $: isRunning = state?.status === 'running';
  $: attnOn = currentPhase === 'post-attention' && !isCompleted;
  $: ffnOn = currentPhase === 'post-ffn' && !isCompleted;
</script>

<div class="bg-white border border-hairline rounded p-3 shadow-subtle flex flex-col gap-2.5">
  <div class="flex flex-wrap items-baseline gap-x-2 gap-y-0.5 min-w-0">
    <span class="text-ink font-serif font-bold text-[15px] tracking-tight">The journey of one word</span>
    <span class="text-ink-secondary font-sans text-xs">6 layers · each looks back, then recalls</span>
  </div>

  <!-- Live caption (NarrativeBar) sits right above the strip it describes -->
  <slot name="caption" />

  <details class="text-xs">
    <summary class="inline-flex items-center gap-1.5 cursor-pointer text-xs font-sans font-semibold text-slate-700 hover:text-ink hover:bg-slate-100 active:bg-slate-200 px-2 py-1 rounded transition select-none">
      <span class="w-3.5 h-3.5 rounded-full bg-slate-200 text-slate-700 text-[10px] flex items-center justify-center font-bold">?</span>
      <span>What's this?</span>
    </summary>
    <p class="font-sans font-medium text-slate-900 leading-relaxed mt-1.5 pl-1">
      This strip maps the journey one word takes to guess the next word. The dark dot is that word travelling through the model. <strong>Embed</strong> gives it a starting meaning. Each layer <strong>L0 to L5</strong> looks back at earlier words (<strong>Attn</strong>, blue), then recalls learned patterns (<strong>Memory</strong>, green). <strong>Rescale</strong> tidies the numbers, and <strong>Scores</strong> turns it into a guess. Press Step or Play and watch the dot travel.
    </p>
  </details>

  <!-- Sleek Continuous Architectural Bus -->
  <div bind:this={bus} class="relative flex items-center justify-between bg-canvas-elevated border border-hairline rounded p-2 pt-5 overflow-x-auto scrollbar-none gap-2">
    <!-- Continuous horizontal guide line through all nodes -->
    <div class="absolute left-6 right-6 top-1/2 -translate-y-1/2 h-[1px] bg-slate-300 z-0" style="margin-top: 6px"></div>

    <!-- Traveling data packet: the token embedding moving through the network -->
    <div
      class="absolute top-[10px] z-20 -translate-y-1/2 -translate-x-1/2 pointer-events-none transition-[left] duration-500 ease-out"
      style={`left: ${markerX ?? 24}px`}
      aria-hidden="true"
    >
      <span class={`relative block w-2.5 h-2.5 rounded-full transition-colors duration-300 ${
        isCompleted ? 'bg-ink' : isIdle ? 'bg-ink animate-packet-idle' : 'bg-ink'
      } shadow-[0_0_8px_2px_rgba(17,18,21,0.3)]`}>
        {#if isRunning}
          <span class="absolute inset-0 rounded-full bg-ink/40 animate-ping"></span>
        {/if}
      </span>
    </div>

    <!-- 1. Input Token Node -->
    <div
      data-node="input"
      class="relative z-10 flex flex-col items-center gap-1 bg-white border border-slate-300 px-3 py-1 rounded shadow-subtle shrink-0"
      title={`Token ID ${currentToken}`}
    >
      <span class="text-[10px] font-mono font-bold uppercase tracking-wider text-ink-tertiary">Input</span>
      <span class="text-xs font-mono font-bold text-ink max-w-[72px] truncate">
        {inputPiece ? `"${inputPiece}"` : `Tok ${currentToken}`}
      </span>
      <span class="text-[9px] font-mono text-ink-muted">id {currentToken}</span>
    </div>

    <!-- 2. Embedding Node -->
    <div
      title="Embedding: looks up the token's starting vector (288 numbers)"
      class={`relative z-10 flex flex-col items-center gap-1 px-3 py-1 rounded border text-xs font-mono transition-all duration-150 shrink-0 ${
      !isIdle
        ? 'bg-ink text-white font-bold border-ink shadow-sm'
        : 'bg-white border-slate-300 text-ink shadow-subtle font-semibold'
    }`}>
      <span class={`text-[10px] font-bold uppercase tracking-wider ${!isIdle ? 'text-zinc-300' : 'text-ink-tertiary'}`}>Embed</span>
      <span class="text-xs">288 numbers</span>
    </div>

    <!-- 3. The 6 Transformer Layers (Discrete High-Tech Nodes) -->
    {#each LAYERS as layer}
      {@const isLayerActive = currentLayer === layer && !isCompleted}
      <!-- Inline on purpose: Svelte only re-runs {@const} when a variable named
           in it changes, so calling a helper that reads state never updated. -->
      {@const isPast = isCompleted || (!!state?.currentStep && layer < currentLayer)}
      {@const attnActive = !!state?.currentStep && currentLayer === layer && currentPhase === 'post-attention'}
      {@const ffnActive = !!state?.currentStep && currentLayer === layer && currentPhase === 'post-ffn'}

      <div
        title={`Layer ${layer}: attention (which tokens to look at) then FFN (memory lookup)`}
        class={`relative z-10 flex items-center gap-1 p-1 rounded border transition-all duration-150 shrink-0 ${
        isLayerActive
          ? 'bg-white border-ink ring-2 ring-ink/15 shadow-sm'
          : isPast
          ? 'bg-white border-slate-400 text-ink shadow-subtle'
          : 'bg-white border-slate-300 text-ink-secondary'
      }`}>
        <span class="text-[11px] font-mono font-bold px-1 text-ink">L{layer}</span>

        <!-- Attention sub-phase pill -->
        <span
          data-node={`L${layer}-attn`}
          title="Attention: heads decide which earlier tokens to look at"
          class={`px-1.5 py-0.5 rounded text-[10px] font-mono font-bold transition-all duration-150 ${
          attnActive
            ? 'bg-look text-white shadow-sm'
            : isPast
            ? 'bg-slate-200 text-slate-900 font-bold'
            : 'bg-canvas-elevated text-ink-secondary'
        }`}>
          Attn
        </span>

        <!-- Memory sub-phase pill -->
        <span
          data-node={`L${layer}-ffn`}
          title="Memory (FFN): the model's memory lookup. It mixes in learned story patterns"
          class={`px-1.5 py-0.5 rounded text-[10px] font-mono font-bold transition-all duration-150 ${
          ffnActive
            ? 'bg-memory-text text-white shadow-sm'
            : isPast
            ? 'bg-slate-200 text-slate-900 font-bold'
            : 'bg-canvas-elevated text-ink-secondary'
        }`}>
          Memory
        </span>
      </div>
    {/each}

    <!-- 4. Final RMSNorm Node -->
    <div
      title="Final normalization: rescales the vector before scoring"
      class={`relative z-10 flex flex-col items-center gap-1 px-3 py-1 rounded border text-xs font-mono transition-all duration-150 shrink-0 ${
      isCompleted
        ? 'bg-ink text-white font-bold border-ink shadow-sm'
        : 'bg-white border-slate-300 text-ink shadow-subtle font-semibold'
    }`}>
      <span class={`text-[10px] font-bold uppercase tracking-wider ${isCompleted ? 'text-zinc-300' : 'text-ink-tertiary'}`}>Rescale</span>
      <span class="text-xs">evens out</span>
    </div>

    <!-- 5. Logits Output Projection Node -->
    <div
      data-node="scores"
      title="Scores: every vocabulary token gets a score. The highest is the model's guess for the next word"
      class={`relative z-10 flex flex-col items-center gap-1 px-3 py-1 rounded border text-xs font-mono transition-all duration-150 shrink-0 ${
      isCompleted
        ? 'bg-guess text-ink font-bold border-guess-line shadow-sm'
        : 'bg-white border-slate-300 text-ink shadow-subtle font-semibold'
    }`}>
      <span class={`text-[10px] font-bold uppercase tracking-wider ${isCompleted ? 'text-ink' : 'text-ink-tertiary'}`}>Scores</span>
      <span class="text-xs">32k words</span>
    </div>
  </div>

  <!-- Layer anatomy diagram: how each layer reads the stream and writes back into it -->
  <div class="relative bg-canvas-elevated border border-hairline rounded px-3 py-2 flex items-center gap-3 overflow-x-auto scrollbar-none">
    <span class="text-[10px] font-mono font-bold uppercase tracking-wider text-ink-secondary shrink-0 w-[84px] leading-snug">
      Inside every layer
    </span>
    <svg
      viewBox="0 0 380 68"
      class="flex-1 min-w-[320px] h-14"
      role="img"
      aria-label="Diagram: working memory flows through; attention reads it, adds its answer back; memory does the same"
    >
      <!-- the residual stream highway -->
      <rect x="4" y="14" width="372" height="18" rx="9" fill="#cbd5e1" />
      <rect x="4" y="14" width="372" height="18" rx="9" fill="none" stroke="#94a3b8" stroke-width="1" />
      {#if attnOn || ffnOn}
        <circle cy="23" r="3" fill="#111215" class="stream-pulse" />
      {/if}
      <text x="18" y="26.5" font-size="9" font-family="monospace" font-weight="700" fill="#1e293b">WORKING MEMORY →</text>

      <!-- attention read/write loop: reads down out of the stream, writes back in -->
      <path
        d="M110 32 L110 44 Q110 49 115 49 L151 49 Q156 49 156 44 L156 32"
        fill="none"
        stroke={attnOn ? '#0072B2' : '#94a3b8'}
        stroke-width={attnOn ? 2.6 : 1.6}
      />
      <!-- read arrow (down) -->
      <polygon points="106,39 114,39 110,46" fill={attnOn ? '#0072B2' : '#94a3b8'} />
      <!-- write-back arrow (up, into the stream) -->
      <polygon points="152,40 160,40 156,31" fill={attnOn ? '#0072B2' : '#94a3b8'} />
      <text x="133" y="62" text-anchor="middle" font-size="9" font-family="sans-serif" font-weight="700" fill={attnOn ? '#005b8e' : '#475569'}>
        looks back, adds its answer
      </text>
      {#if attnOn}
        <circle cx="133" cy="49" r="2.6" fill="#0072B2" />
      {/if}

      <!-- memory read/write loop -->
      <path
        d="M246 32 L246 44 Q246 49 251 49 L287 49 Q292 49 292 44 L292 32"
        fill="none"
        stroke={ffnOn ? '#009E73' : '#94a3b8'}
        stroke-width={ffnOn ? 2.6 : 1.6}
      />
      <polygon points="242,39 250,39 246,46" fill={ffnOn ? '#009E73' : '#94a3b8'} />
      <polygon points="288,40 296,40 292,31" fill={ffnOn ? '#009E73' : '#94a3b8'} />
      <text x="269" y="62" text-anchor="middle" font-size="9" font-family="sans-serif" font-weight="700" fill={ffnOn ? '#007656' : '#475569'}>
        recalls patterns, adds them
      </text>
      {#if ffnOn}
        <circle cx="269" cy="49" r="2.6" fill="#009E73" />
      {/if}
    </svg>
  </div>
</div>
