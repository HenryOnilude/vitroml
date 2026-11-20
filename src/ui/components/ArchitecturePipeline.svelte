<script lang="ts">
  import type { ExecutionState } from '../../bridge/controller';

  export let state: ExecutionState | null = null;
  export let currentToken: number = 1;
  export let inputPiece: string = '';

  const LAYERS = [0, 1, 2, 3, 4, 5];

  $: currentLayer = state?.currentStep?.layer ?? -1;
  $: currentPhase = state?.currentStep?.phase ?? null;
  $: isCompleted = state?.status === 'completed';
  $: isIdle = state?.status === 'idle' || !state;

  function isStepActive(layer: number, phase: 'post-attention' | 'post-ffn'): boolean {
    if (!state?.currentStep) return false;
    return currentLayer === layer && currentPhase === phase;
  }

  function isLayerPast(layer: number): boolean {
    if (isCompleted) return true;
    if (!state?.currentStep) return false;
    return layer < currentLayer;
  }

  // Token-centric flow: the data packet's fractional position along the bus.
  // Node indices: Input=0, Embed=1, L0..L5=2..7, Norm=8, Logits=9
  $: packetFrac = isCompleted
    ? 1
    : isIdle
    ? 0
    : (2 + currentLayer) / 9;
  $: isRunning = state?.status === 'running';
  $: attnOn = currentPhase === 'post-attention' && !isCompleted;
  $: ffnOn = currentPhase === 'post-ffn' && !isCompleted;
</script>

<div class="bg-white border border-hairline rounded p-3 shadow-subtle flex flex-col gap-2.5">
  <!-- Top Telemetry Row with High-Contrast Text -->
  <div class="flex flex-wrap items-center justify-between gap-y-1.5 gap-x-2 text-xs font-mono min-w-0">
    <div class="flex flex-wrap items-center gap-x-2 gap-y-0.5 min-w-0">
      <span class="text-ink font-serif font-bold text-[15px] tracking-tight">Execution Pipeline</span>
      <span class="text-slate-300 font-bold">•</span>
      <span class="text-ink-secondary font-sans font-medium text-xs">6 stops · look back, then refine, at each one</span>
    </div>

    <!-- Active State & Tensor Shape Badge -->
    <div class="flex flex-wrap items-center gap-2 min-w-0">
      {#if state?.currentStep}
        <span class={`font-bold border px-2.5 py-0.5 rounded text-[11px] shadow-sm flex items-center gap-1.5 ${state.currentStep.phase === 'post-attention' ? 'bg-look-tint border-look text-look-text' : 'bg-memory-tint border-memory text-memory-text'}`}>
          <span class="w-1.5 h-1.5 rounded-full bg-current animate-pulse"></span>
          <span>Layer {state.currentStep.layer}</span>
          <span>/</span>
          <span class="uppercase tracking-wider">{state.currentStep.phase === 'post-attention' ? 'Attention · 6 heads' : 'Memory · pattern recall'}</span>
        </span>
      {:else if isCompleted}
        <span class="text-guess-text font-bold bg-guess-tint border border-guess-line px-2.5 py-0.5 rounded text-[11px] flex items-center gap-1.5">
          <span class="w-1.5 h-1.5 rounded-full bg-guess"></span>
          <span>Done · next-word scores ready</span>
        </span>
      {:else}
        <span class="text-ink-secondary font-semibold text-[11px] font-mono bg-canvas-elevated px-2 py-0.5 rounded border border-hairline">
          Ready · waiting at the start
        </span>
      {/if}
    </div>
  </div>

  <p class="text-xs font-sans font-medium text-slate-900 mb-1">
    The journey one word takes to guess the next.
  </p>
  <details class="text-xs">
    <summary class="inline-flex items-center gap-1.5 cursor-pointer text-xs font-sans font-semibold text-slate-700 hover:text-ink hover:bg-slate-100 active:bg-slate-200 px-2 py-1 rounded transition select-none">
      <span class="w-3.5 h-3.5 rounded-full bg-slate-200 text-slate-700 text-[10px] flex items-center justify-center font-bold">?</span>
      <span>What's this?</span>
    </summary>
    <p class="font-sans font-medium text-slate-900 leading-relaxed mt-1.5 pl-1">
      This strip maps the journey one word takes to guess the next word. The amber dot is that word travelling through the model. <strong>Embed</strong> gives it a starting meaning. Each layer <strong>L0 to L5</strong> looks back at earlier words (<strong>Attn</strong>), then refines what it knows (<strong>FFN</strong>). <strong>Rescale</strong> tidies the numbers, and <strong>Scores</strong> turns it into a guess. Press Step or Play and watch the dot travel.
    </p>
  </details>

  <!-- Sleek Continuous Architectural Bus -->
  <div class="relative flex items-center justify-between bg-canvas-elevated border border-hairline rounded p-2 overflow-x-auto scrollbar-none gap-2">
    <!-- Continuous horizontal guide line through all nodes -->
    <div class="absolute left-6 right-6 top-1/2 -translate-y-1/2 h-[1px] bg-slate-300 z-0"></div>

    <!-- Traveling data packet: the token embedding moving through the network -->
    <div
      class="absolute top-1/2 z-20 -translate-y-1/2 -translate-x-1/2 pointer-events-none transition-[left] duration-500 ease-out"
      style={`left: calc(1.5rem + (100% - 3rem) * ${packetFrac})`}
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
      {@const isPast = isLayerPast(layer)}
      {@const attnActive = isStepActive(layer, 'post-attention')}
      {@const ffnActive = isStepActive(layer, 'post-ffn')}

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
