<script lang="ts">
  import { fly } from 'svelte/transition';
  import type { ExecutionState } from '../../bridge/controller';

  export let state: ExecutionState | null = null;
  export let currentToken: number = 1;
  export let currentPos: number = 0;
  export let sampledPiece: string | null = null;
  /** Set while Play fast-forwards through the prompt: position done of total words */
  export let reading: { done: number; total: number } | null = null;

  // Dynamic narrative generation based on exact transformer forward-pass state
  interface NarrativeStep {
    phaseTag: string;
    headline: string;
    explanation: string;
  }

  // Plain words to match the story picture: "part" for a head, "word" for a
  // token, "working memory" for the residual stream (the diagram's own label).
  function getNarrative(state: ExecutionState | null): NarrativeStep {
    if (!state || state.status === 'idle') {
      return {
        phaseTag: 'Ready',
        headline: 'A word waits at the start',
        explanation: `Press Step or Play to send it through the 6 layers below.`,
      };
    }

    if (state.status === 'completed') {
      return {
        phaseTag: 'Guess',
        headline: sampledPiece ? `It picked "${sampledPiece}"` : 'Scoring every possible next word',
        explanation: sampledPiece
          ? `"${sampledPiece}" scored highest, so it becomes the next word in. Press Next token or Continue to run it. The model still remembers every word before.`
          : 'The working memory is scored against all 32,000 words it knows. The highest score wins.',
      };
    }

    if (!state.currentStep) {
      return {
        phaseTag: 'Ready',
        headline: 'The next word waits at the start',
        explanation: 'The model remembers every earlier word, so each part can look back over all of them.',
      };
    }

    const { layer, phase } = state.currentStep;

    if (phase === 'post-attention') {
      const tag = `Layer ${layer} · looking back`;
      if (layer === 0) {
        return {
          phaseTag: tag,
          headline: 'Six parts look at the earlier words',
          explanation: `Each of the 6 parts asks "which earlier words matter here?" and adds what it finds to the word's working memory.`,
        };
      } else if (layer < 4) {
        return {
          phaseTag: tag,
          headline: 'Parts combine earlier words',
          explanation: `Each part compares this word with every word before it and adds meaning and grammar clues to the working memory.`,
        };
      }
      return {
        phaseTag: tag,
        headline: 'Parts steer toward an answer',
        explanation: `A late look back. What the parts add here pushes the working memory toward real next words.`,
      };
    }

    const tag = `Layer ${layer} · memory`;
    if (layer === 0) {
      return {
        phaseTag: tag,
        headline: 'First memory lookup',
        explanation: `The word's 288 numbers are widened to 768, filtered, and squeezed back, mixing in patterns learned in training.`,
      };
    } else if (layer < 4) {
      return {
        phaseTag: tag,
        headline: 'Memory lookup',
        explanation: `This step recalls patterns from the children's stories the model was trained on and adds them to the working memory.`,
      };
    }
    return {
      phaseTag: tag,
      headline: 'Final refinements',
      explanation: `By the end of these last layers the working memory holds the model's settled guess for the next word.`,
    };
  }

  // Progressive disclosure: plain explanation first, exact math on demand
  const MATH_NOTES: Record<string, string> = {
    'post-attention': 'softmax(Q·Kᵀ / √d) mixes values from earlier positions → each head writes a 48-d output → summed into the stream: x ← x + Attn(x)',
    'post-ffn': 'SwiGLU(x) = (xW₁ ⊙ SiLU(xW₃))W₂. The vector expands 288 → 768 → 288, then x ← x + FFN(x)',
  };

  let showMath = false;
  $: mathNote = !reading && state?.currentStep ? MATH_NOTES[state.currentStep.phase] : null;

  $: narrative = reading
    ? {
        phaseTag: 'Sped up',
        headline: 'Reading your prompt',
        explanation: `The AI first reads the ${reading.total} pieces of your prompt. The slow step-by-step journey starts with the first word it writes.`,
      }
    : getNarrative(state);

  const TOTAL_YIELDS = 12;

  $: yieldIndex = state?.currentStep
    ? state.currentStep.layer * 2 + (state.currentStep.phase === 'post-ffn' ? 2 : 1)
    : state?.status === 'completed'
    ? TOTAL_YIELDS
    : 0;
  $: progressPct = Math.min(100, (yieldIndex / TOTAL_YIELDS) * 100);

  // The phase tag wears its concept's colour: looking back, recalling, guessing
  $: phaseColor = reading
    ? { text: 'text-ink-secondary', dot: 'bg-ink' }
    : state?.currentStep?.phase === 'post-attention'
      ? { text: 'text-look-text', dot: 'bg-look' }
      : state?.currentStep?.phase === 'post-ffn'
      ? { text: 'text-memory-text', dot: 'bg-memory' }
      : state?.status === 'completed'
      ? { text: 'text-guess-text', dot: 'bg-guess' }
      : { text: 'text-ink-secondary', dot: 'bg-ink' };
</script>

<!-- Caption for the pipeline diagram it sits inside: one coloured phase tag
     (blue = looking back, green = memory, amber = guess) and one step counter. -->
<div class="flex flex-col sm:flex-row items-start justify-between gap-2 sm:gap-6">
  <div class="flex items-start gap-2.5 min-w-0">
    <div class={`w-2.5 h-2.5 rounded-full mt-1 shrink-0 ${phaseColor.dot}`}></div>

    <div class="min-w-0" aria-live="polite">
      {#key narrative.headline}
        <div class="space-y-0.5" in:fly={{ y: 5, duration: 220 }}>
          <div class="flex flex-wrap items-baseline gap-x-2 gap-y-0.5 min-w-0">
            <span class={`text-xs font-sans font-semibold ${phaseColor.text}`}>
              {narrative.phaseTag}
            </span>
            <span class="text-[15px] font-bold text-ink tracking-tight font-serif">
              {narrative.headline}
            </span>
          </div>

          <p class="text-[13px] text-ink leading-relaxed font-sans max-w-3xl">
            {narrative.explanation}
            {#if mathNote}
              <button
                on:click={() => (showMath = !showMath)}
                class="ml-1.5 text-[10px] font-mono font-bold uppercase tracking-wider text-ink-secondary hover:text-ink border border-hairline-bright hover:border-ink rounded px-1 py-px align-middle transition-colors"
              >
                {showMath ? 'hide math' : 'math ▸'}
              </button>
            {/if}
          </p>

          {#if showMath && mathNote}
            <p class="text-[11px] font-mono text-ink-secondary leading-relaxed max-w-3xl pt-0.5 border-t border-dashed border-hairline mt-0.5">
              {mathNote}
            </p>
          {/if}
        </div>
      {/key}
    </div>
  </div>

  <!-- One progress indicator: 12 stops = 6 layers × (look back, memory) -->
  <div class="shrink-0 w-full sm:w-40 pt-1">
    <div class="flex items-center justify-between text-[11px] font-sans text-ink-secondary mb-1">
      <span>{reading ? 'Prompt' : 'Step'}</span>
      <span class="font-mono text-ink">{reading ? `${reading.done} of ${reading.total}` : `${yieldIndex} of ${TOTAL_YIELDS}`}</span>
    </div>
    <div class="h-1 w-full bg-canvas-elevated rounded-full overflow-hidden">
      <div class={`h-full transition-all duration-300 ease-out ${phaseColor.dot}`} style={`width: ${reading ? (reading.done / reading.total) * 100 : progressPct}%`}></div>
    </div>
  </div>
</div>
