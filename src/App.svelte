<script lang="ts">
  import { onMount, tick } from 'svelte';
  import { parseCheckpoint } from './engine/loader';
  import { parseTokenizer, type Tokenizer } from './engine/tokenizer';
  import type { ModelConfig, ModelWeights } from './engine/model';
  import { HookRegistry } from './engine/hooks';
  import { ForwardController } from './bridge/controller';
  import {
    argmaxToken,
    scanHeadImpacts,
    comparisonCacheKey,
    type HeadImpact,
  } from './engine/analysis';
  import precomputedScans from './data/precomputed-scans.json';

  import WorkbenchToolbar from './ui/components/WorkbenchToolbar.svelte';
  import HeroSection from './ui/components/HeroSection.svelte';
  import NarrativeBar from './ui/components/NarrativeBar.svelte';
  import ArchitecturePipeline from './ui/components/ArchitecturePipeline.svelte';
  import ResidualStreamView from './ui/components/ResidualStreamView.svelte';
  import InterventionPanel from './ui/components/InterventionPanel.svelte';
  import AttentionMap from './ui/components/AttentionMap.svelte';
  import GuidedTour from './ui/components/GuidedTour.svelte';
  import MiniTransport from './ui/components/MiniTransport.svelte';
  import StoryStage from './ui/components/StoryStage.svelte';
  import { transportPlay, transportReset } from './ui/transport';

  let isLoading: boolean = true;
  let loadingProgress: string = 'Initializing engine...';
  let loadError: string | null = null;

  let config: ModelConfig | null = null;
  let weights: ModelWeights | null = null;
  let tokenizer: Tokenizer | null = null;
  let controller: ForwardController | null = null;

  let currentTokens: number[] = [];
  let currentToken: number = 1;   // input token at the active position (pos 0 = BOS)
  let currentPos: number = 0;

  // Autoregressive state: input ids by position = [BOS, ...prompt, ...generated]
  let inputSequence: number[] = [1];
  let generatedTokens: { id: number; piece: string }[] = [];
  let autoGen: boolean = false;
  let lastSampledPiece: string | null = null;
  const MAX_GENERATED = 16;
  const EOS_ID = 2;

  // Cross-view brushing state: hovered part as a { layer, head } pair — the
  // head index alone means nothing without its layer.
  let brushedHead: { layer: number; head: number } | null = null;

  // Active attention scores preserved across steps for Attention Rays
  let lastAttnScores: import('./engine/tensor').Tensor | null = null;
  let lastAttnLayer: number = 0;
  $: if ($stateStore?.currentStep?.phase === 'post-attention' && $stateStore.currentStep.attentionScores) {
    lastAttnScores = $stateStore.currentStep.attentionScores;
    lastAttnLayer = $stateStore.currentStep.layer;
  }

  $: activeHeadRays = (() => {
    if (!lastAttnScores || currentPos <= 0) return null;
    const h = (brushedHead ?? activeLensHead ?? activeSeveredHead)?.head ?? 0;
    const seqLen = lastAttnScores.shape[1];
    const weights: number[] = [];
    const off = lastAttnScores.offset + h * seqLen;
    for (let t = 0; t <= currentPos; t++) {
      weights.push(lastAttnScores.data[off + t]);
    }
    return { layer: lastAttnLayer, head: h, weights };
  })();

  function handleLensHeadFocus(event: CustomEvent<{ layer: number; head: number } | null>) {
    if (!event.detail) {
      activeLensHead = null;
      return;
    }
    activeLensHead = event.detail;
    brushedHead = event.detail;
  }

  // Phase Focus: guide user attention to the active computation stage
  $: focusMode = (() => {
    const phase = $stateStore?.currentStep?.phase;
    if (phase === 'post-attention') return 'attention' as const;
    if (phase === 'post-ffn') return 'memory' as const;
    if ($stateStore?.status === 'completed') return 'prediction' as const;
    return null;
  })();

  // Mobile act switcher: on <lg only one column is visible at a time
  let mobileAct: 1 | 2 = 1;

  // Act 2 reveal: collapsed teaser until clicked or the first playthrough ends
  let act2Open = false;
  let act2Hint = false;
  let seenFirstComplete = false;
  let showTryAnother = false;
  $: if ($stateStore?.status === 'completed' && !seenFirstComplete) {
    seenFirstComplete = true;
    if (!act2Open) {
      act2Hint = true;
      // No auto-scroll: jumping the page mid-run took readers away from what
      // they were watching. The highlighted teaser is the cue instead.
    }
  }
  function openAct2() {
    act2Open = true;
    act2Hint = false;
  }

  let currentPrompt = 'The little girl saw a bird';
  // Bound to the toolbar's prompt box so the story picture's experiments can
  // switch stories; typing in the box still works as before.
  let promptText = 'The little girl saw a bird';
  let highlightedTarget: 'controls' | 'circuit' | 'result' | null = null;
  let highlightTimer: ReturnType<typeof setTimeout> | null = null;
  let interventionRef: InterventionPanel | null = null;

  let activeSeveredHead: { layer: number; head: number } | null = null;
  let activeLensHead: { layer: number; head: number } | null = null;

  function handleWhySelectHead(event: CustomEvent<{ layer: number; head: number }>) {
    const { layer, head } = event.detail;
    mobileAct = 2;
    activeSeveredHead = { layer, head };
    userPickedHead = true;
    userPick = { layer, head };
    openAct2();
    interventionRef?.selectHead(layer, head);
  }

  let tourOpen = false;

  async function handleGuideStep(event: CustomEvent<1 | 2 | 3>) {
    const step = event.detail;
    if (step === 2 || step === 3) {
      mobileAct = 2;
      openAct2();
      await tick();
    }
    const pick = userPick ?? topImpact;
    if (step === 2 && pick) {
      activeSeveredHead = { layer: pick.layer, head: pick.head };
      userPickedHead = true;
      interventionRef?.selectHead(pick.layer, pick.head);
      showTryAnother = true;
    }
    const targetMap = {
      1: { key: 'controls' as const, id: 'panel-controls' },
      2: { key: 'circuit' as const, id: 'panel-circuit-map' },
      3: { key: 'result' as const, id: 'panel-experiment-result' },
    }[step];

    highlightedTarget = targetMap.key;
    if (highlightTimer) clearTimeout(highlightTimer);
    highlightTimer = setTimeout(() => {
      highlightedTarget = null;
    }, 2000);

    await tick();
    const el = document.getElementById(targetMap.id);
    el?.scrollIntoView({ behavior: 'smooth', block: 'center' });
  }

  let stateStore: ForwardController['state'] | null = null;
  $: stateStore = controller ? controller.state : null;
  $: currentActiveLayer = $stateStore?.currentStep?.layer ?? -1;

  // Keep App's token/pos mirror in sync with whatever the controller is processing
  $: if ($stateStore?.currentStep) {
    currentPos = $stateStore.currentStep.position;
    currentToken = inputSequence[currentPos] ?? currentToken;
  }

  // Token labels per position, for attention-map columns and the input node
  $: positionLabels = [
    { text: '<s>', id: 1 },
    ...currentTokens.map((id, i) => ({
      text: tokenizer ? tokenizer.decode(i === 0 ? 1 : currentTokens[i - 1], id) : '',
      id,
    })),
    ...generatedTokens.map((g) => ({ text: g.piece, id: g.id })),
  ];

  // A function used in the markup, not a reactive statement: currentPos can
  // change inside the autoGen statement further down, after a `$:` here has
  // already run, which left the Input box one word behind.
  function inputLabel(pos: number, labels: { text: string; id: number }[], tok: number) {
    const p = labels[pos];
    if (!p) return `#${tok}`;
    const t = p.text.trim();
    return t.length > 0 ? t : `#${p.id}`;
  }

  // Head-impact scan: drop in the clean top-1 token's logit per head, measured
  // at the position the experiment runs on. Runs asynchronously while playback
  // is paused/complete, fills the grid progressively, and is cached per
  // (prompt, position) so revisiting a position is free.
  let headImpacts: (HeadImpact | null)[][] | null = null;
  let scanProgress: { done: number; total: number } | null = null;
  const impactCache = new Map<string, (HeadImpact | null)[][]>();
  const baselineCache = new Map<string, Float32Array>();
  // Seed the caches from build-time measurements (scripts/precompute_scans.ts
  // runs the same scanHeadImpacts — no hand-typed values). Covers position 0
  // and each built-in prompt's final position, so the guided head and the
  // Act 2 default are instant on a fresh load; other positions scan live.
  for (const e of precomputedScans.entries as {
    key: string;
    impacts: (HeadImpact | null)[][];
  }[]) {
    impactCache.set(e.key, e.impacts);
  }
  let scanTicket = 0;
  let scanTimer: ReturnType<typeof setTimeout> | null = null;

  // The map shades by margin reduction: how much the top word's lead over
  // the runner-up shrinks when the head is off. A big logit drop on the top
  // word can still leave its lead intact (the runner-up falls too), so the
  // margin is the honest "did the decision move" signal.
  $: headImportance = headImpacts
    ? headImpacts.map((row) => row.map((c) => (c ? c.marginReduction : null)))
    : null;

  // Top-ranked head: a word flip beats everything, then the largest margin
  // reduction. Same ranking drives the map's "Biggest lever" ring, the guide's
  // Step 2 label and Act 2's opening pick. Null while a scan is in progress —
  // a partially filled grid can still reshuffle.
  function rankTop(impacts: (HeadImpact | null)[][] | null): HeadImpact | null {
    if (!impacts) return null;
    let best: HeadImpact | null = null;
    for (const row of impacts) {
      for (const c of row) {
        if (!c) continue;
        if (
          !best ||
          (c.predictionFlipped && !best.predictionFlipped) ||
          (c.predictionFlipped === best.predictionFlipped &&
            c.marginReduction > best.marginReduction)
        ) {
          best = c;
        }
      }
    }
    return best;
  }
  $: topImpact = scanProgress ? null : rankTop(headImpacts);

  // Act 2's opening pick — same ranking the map shades and Step 2 names.
  $: autoPick = topImpact;

  // ── Story stage: one live picture at the top of the page ──────────────
  // Before the visitor presses anything it shows the finished run for the
  // current preset (the build-time scan already measured it); once a run
  // starts it follows the live position. Head choice: the visitor's last
  // pick in Act 2, else the same top-ranked head the map rings.
  let userPick: { layer: number; head: number } | null = null;
  const scanEntries = precomputedScans.entries as { key: string; impacts: (HeadImpact | null)[][] }[];
  $: exampleEntry = (() => {
    if (currentTokens.length === 0) return null;
    const prefix = [1, ...currentTokens].join(',');
    return (
      scanEntries.find((e) => {
        const ids = e.key.split('|')[1] ?? '';
        return ids.startsWith(prefix + ',');
      }) ?? null
    );
  })();
  // ── Three contrasting experiments for the story picture ────────────────
  // A part that flips the word, one that only lowers confidence, one that
  // changes nothing. Comparing contrasting cases is what lets a newcomer see
  // what "this part matters" means. Each part is chosen from the build-time
  // scan of that story, never typed in by hand.
  type ExperimentId = 'flip' | 'shift' | 'none';
  const EXPERIMENTS: { id: ExperimentId; label: string; prompt: string }[] = [
    { id: 'flip', label: 'Changes the word', prompt: 'The little girl saw a bird' },
    { id: 'shift', label: 'Only makes it less sure', prompt: 'Once upon a time' },
    { id: 'none', label: 'Changes nothing', prompt: 'Once upon a time' },
  ];
  let experimentId: ExperimentId = 'flip';

  function pickHead(impacts: (HeadImpact | null)[][], kind: ExperimentId): HeadImpact | null {
    const all = impacts.flat().filter((c): c is HeadImpact => !!c);
    const kept = all.filter((c) => !c.predictionFlipped);
    if (kind === 'shift') {
      return [...kept].sort((a, b) => b.marginReduction - a.marginReduction)[0] ?? null;
    }
    if (kind === 'none') {
      const size = (c: HeadImpact) => Math.abs(c.marginReduction) + Math.abs(c.top1LogitDrop);
      return [...kept].sort((a, b) => size(a) - size(b))[0] ?? null;
    }
    return rankTop(impacts);
  }

  $: activeExperiment =
    EXPERIMENTS.find((x) => x.id === experimentId && x.prompt === currentPrompt) ??
    EXPERIMENTS.find((x) => x.prompt === currentPrompt) ??
    null;

  function handleStageExperiment(event: CustomEvent<ExperimentId>) {
    const x = EXPERIMENTS.find((e) => e.id === event.detail);
    if (!x) return;
    experimentId = x.id;
    if (promptText !== x.prompt || currentPrompt !== x.prompt) {
      promptText = x.prompt; // toolbar re-encodes and resets the run
    } else if (!freshPage) {
      transportReset(controller, (e) => {
        if (e === 'userReset') resetGenerationState();
      });
    }
  }

  function handleStagePlay() {
    if (!controller) return;
    // Keep the experiment's part when the example turns into a live run
    if (stage.mode === 'example' && stage.head) userPick = stage.head;
    transportPlay(controller, $stateStore?.status, (event, detail) => {
      if (event === 'userPlay') autoGen = true;
      if (event === 'advance') {
        autoGen = true;
        advanceGeneration((detail as { resume: 'play' }).resume);
      }
    });
  }

  function handleStageExplore() {
    if (stage.head) {
      userPick = stage.head;
    }
    handleGuideStep(new CustomEvent('guideStep', { detail: 2 }));
  }

  // Once the user clicks a head on the grid, their choice wins until the run
  // resets — auto-pick only applies while they haven't chosen one themselves.
  let userPickedHead = false;
  let lastAutoPickKey = '';
  $: if (act2Open && autoPick && !userPickedHead && interventionRef) {
    const k = `${autoPick.layer}:${autoPick.head}@${comparisonCacheKey(inputSequence, currentPos)}`;
    if (k !== lastAutoPickKey) {
      lastAutoPickKey = k;
      activeSeveredHead = { layer: autoPick.layer, head: autoPick.head };
      interventionRef.selectHead(autoPick.layer, autoPick.head);
    }
  }

  // The scan's clean-run logits for the active position — lets the result
  // panel skip its own baseline pass (halves its latency).
  $: baselineForActivePos = (() => {
    const logits = baselineCache.get(comparisonCacheKey(inputSequence, currentPos));
    return logits ? { key: comparisonCacheKey(inputSequence, currentPos), logits } : null;
  })();

  async function runImpactScan(pos: number, tokens: number[]) {
    if (!config || !weights || !tokenizer) return;
    const maxPos = Math.min(pos, tokens.length - 1);
    const key = comparisonCacheKey(tokens, maxPos);
    const ticket = ++scanTicket;

    const cached = impactCache.get(key);
    if (cached) {
      headImpacts = cached;
      scanProgress = null;
      return;
    }

    // Fresh null grid for the new position — cells mean "measuring", never stale.
    const grid: (HeadImpact | null)[][] = Array.from({ length: config.nLayers }, () =>
      Array(config.nHeads).fill(null)
    );
    headImpacts = grid;
    let done = 0;
    const total = config.nLayers * config.nHeads;
    scanProgress = { done, total };

    const result = await scanHeadImpacts(tokens, maxPos, config, weights, tokenizer, {
      isCancelled: () => scanTicket !== ticket,
      onBaseline: (logits) => {
        baselineCache.set(key, logits);
      },
      onCell: (impact) => {
        if (scanTicket !== ticket) return;
        grid[impact.layer][impact.head] = impact;
        headImpacts = grid;
        scanProgress = { done: ++done, total };
      },
    });
    if (result && result.completed && scanTicket === ticket) {
      impactCache.set(key, result.impacts);
      scanProgress = null;
    }
  }

  function scheduleImpactScan() {
    if (scanTimer) clearTimeout(scanTimer);
    scanTimer = setTimeout(() => {
      const s = $stateStore?.status;
      // Re-check inside the timer: during autoplay 'paused'/'completed' are
      // transient and resolve to 'running' before the debounce fires.
      if (s === 'paused' || s === 'completed') {
        runImpactScan(currentPos, inputSequence);
      }
    }, 150);
  }

  // Scan whenever the run is paused or finished at a position. Position and
  // sequence are reactive deps so stepping to a new token rescans; the
  // debounce + scanTicket discard stale scans.
  $: if (
    config &&
    weights &&
    tokenizer &&
    inputSequence.length > 0 &&
    currentPos >= 0 &&
    ($stateStore?.status === 'paused' || $stateStore?.status === 'completed')
  ) {
    scheduleImpactScan();
  }

  // Autoregressive continuation: on completion, prefill prompt tokens first,
  // then feed back argmax predictions. autoGen keeps the loop running.
  // Prevents a second advanceGeneration loop while one is already running —
  // during the prefill beat, the 'completed' state it sets would otherwise
  // fire the reactive again and double-feed tokens.
  let advanceInFlight = false;
  $: if (autoGen && !advanceInFlight && $stateStore?.status === 'completed' && $stateStore.result) {
    advanceGeneration('auto');
  }

  // Story stage inputs. These must stay below the autoGen statement above:
  // it calls advanceGeneration inside Svelte's update pass, so inputSequence
  // and currentPos change mid-pass and only statements after it see that.
  $: freshPage = generatedTokens.length === 0 && inputSequence.length <= 1 && !autoGen;
  $: stage = (() => {
    if (freshPage) {
      if (exampleEntry) {
        const ids = exampleEntry.key.split('|')[1].split(',').map(Number);
        const top = pickHead(exampleEntry.impacts, activeExperiment?.id ?? 'flip');
        return {
          mode: 'example' as const,
          tokens: ids,
          pos: ids.length - 1,
          head: top ? { layer: top.layer, head: top.head } : null,
        };
      }
      return { mode: 'empty' as const, tokens: [1, ...currentTokens], pos: currentTokens.length, head: null };
    }
    const top = userPick ?? (topImpact ? { layer: topImpact.layer, head: topImpact.head } : null);
    return { mode: 'live' as const, tokens: inputSequence, pos: currentPos, head: top };
  })();
  // Busy only while the model is actually computing. A finished Play run can
  // end with autoGen still set, and the gaps between words briefly read as
  // 'completed', so the picture waits for a short quiet period before it
  // starts measuring.
  // Play fast-forwards through the prompt (known context). Racing the
  // diagram through those steps read as "too fast", so during that stretch
  // the pipeline rests on Input and the caption says it is reading, sped up.
  // Step still walks every phase of the prompt. Below the autoGen statement
  // on purpose (see above).
  $: reading = autoGen && currentTokens.length > 0 && currentPos <= currentTokens.length
    ? { done: currentPos, total: currentTokens.length }
    : null;
  $: computingNow = $stateStore?.status === 'running' || advanceInFlight;
  let stageBusy = false;
  let stageSettle: ReturnType<typeof setTimeout> | null = null;
  $: {
    if (stageSettle) clearTimeout(stageSettle);
    if (computingNow) {
      stageBusy = true;
    } else {
      stageSettle = setTimeout(() => (stageBusy = false), 500);
    }
  }


  // One beat between prompt words during Play — fast enough to reach the
  // story quickly, slow enough to watch each word land on the tape instead
  // of the position counter jumping several steps at once.
  const PREFILL_WORD_MS = 700;

  async function advanceGeneration(resume: 'step' | 'play' | 'auto') {
    if (!controller || !tokenizer) return;
    if (resume !== 'step') {
      if (advanceInFlight) return;
      advanceInFlight = true;
    }
    try {
      while (true) {
      const result = controller.state.get().result;
      if (!result) return;

      const nextPos = inputSequence.length;
      const prefillEnd = 1 + currentTokens.length; // BOS + all prompt tokens
      const isPrefill = nextPos < prefillEnd;
      const nextId = isPrefill ? currentTokens[nextPos - 1] : argmaxToken(result.logits);

      if (isPrefill) {
        lastSampledPiece = null;
      } else {
        const prevId = inputSequence[inputSequence.length - 1];
        const piece = tokenizer.decode(prevId, nextId);
        generatedTokens = [...generatedTokens, { id: nextId, piece }];
        lastSampledPiece = piece;
      }

      inputSequence = [...inputSequence, nextId];
      // Prompt tokens are known context — during Play they run through one
      // synchronous pass each instead of stepping every phase. Step clicks
      // keep the animated generator path.
      const ok = isPrefill && resume !== 'step'
        ? controller.advanceFast(nextId)
        : controller.advance(nextId);
      if (!ok) {
        autoGen = false;
        return;
      }
      currentToken = nextId;
      currentPos = controller.getPosition();

      if (resume === 'step') {
        controller.step();
        return;
      }

      const keepGoing = autoGen && generatedTokens.length < MAX_GENERATED && nextId !== EOS_ID;
      autoGen = keepGoing;
      if (!keepGoing) return;
      if (isPrefill) {
        // Next prompt word — loop back after a beat. Can't rely on the
        // 'completed' state to chain this: a state.set issued inside a
        // reactive statement is coalesced away by Svelte.
        await new Promise((r) => setTimeout(r, PREFILL_WORD_MS));
        if (!autoGen) return; // paused during the beat
        continue;
      }
      controller.play();
      return;
      }
    } finally {
      if (resume !== 'step') advanceInFlight = false;
    }
  }

  function handleAdvance(event: CustomEvent<{ resume: 'step' | 'play' }>) {
    if (event.detail.resume === 'play') autoGen = true;
    advanceGeneration(event.detail.resume);
  }

  function resetGenerationState() {
    autoGen = false;
    generatedTokens = [];
    // A new run context clears the manual-pick flag so Act 2 auto-picks again.
    userPickedHead = false;
    userPick = null;
    lastAutoPickKey = '';
    // Start from BOS only: advanceGeneration's prefill branch feeds each
    // prompt token through controller.advance() so the KV cache actually
    // contains the prompt. Pre-seeding it here would skip that entirely.
    inputSequence = [1];
    lastSampledPiece = null;
    currentToken = 1;
    currentPos = 0;
  }

  const MODEL_CACHE = 'vitroml-models-v1';

  // Streams a binary with live download percentage, then persists it in the
  // Cache API so repeat visits skip the 58 MB download entirely.
  async function fetchBinary(url: string, expectedBytes: number, label: string, hint: string): Promise<ArrayBuffer> {
    if ('caches' in window) {
      try {
        const cache = await caches.open(MODEL_CACHE);
        const hit = await cache.match(url);
        if (hit) {
          const cached = await hit.arrayBuffer();
          if (cached.byteLength < expectedBytes) {
            await cache.delete(url);
          } else {
            loadingProgress = `${label} loaded from local cache`;
            return cached;
          }
        }
      } catch { /* Cache API unavailable; fall through to network */ }
    }

    const res = await fetch(url);
    if (!res.ok) throw new Error(`Failed to load ${label}: ${res.status} ${res.statusText}`);
    if (!res.body) return await res.arrayBuffer();

    const total = Number(res.headers.get('content-length')) || expectedBytes;
    const reader = res.body.getReader();
    const parts: Uint8Array[] = [];
    let received = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      parts.push(value);
      received += value.byteLength;
      const pct = Math.min(100, Math.floor((received / total) * 100));
      loadingProgress = `Downloading ${label} ${pct}%${hint}`;
    }
    const buf = new Uint8Array(received);
    let offset = 0;
    for (const part of parts) {
      buf.set(part, offset);
      offset += part.byteLength;
    }

    // res.body chunks are already content-decoded, so `received` counts real
    // file bytes even when the response is gzip-encoded.
    if (received < expectedBytes) {
      throw new Error('Download incomplete, reload to retry');
    }

    if ('caches' in window) {
      try {
        const cache = await caches.open(MODEL_CACHE);
        await cache.put(url, new Response(buf.slice().buffer, { headers: { 'Content-Type': 'application/octet-stream' } }));
      } catch { /* storage full or blocked; page still works */ }
    }
    return buf.buffer;
  }

  onMount(async () => {
    try {
      const baseUrl = import.meta.env.BASE_URL || '/';
      loadingProgress = 'Loading tokenizer...';
      const tokBuf = await fetchBinary(`${baseUrl}models/tokenizer.bin`, 433_869, 'tokenizer', '');
      tokenizer = parseTokenizer(tokBuf, 32000);

      const modelBuf = await fetchBinary(`${baseUrl}models/stories15M.bin`, 60_816_028, 'stories15M.bin', ' · 58 MB, first visit only');

      loadingProgress = 'Mapping zero-copy tensors...';
      const parsed = parseCheckpoint(modelBuf);
      config = parsed.config;
      weights = parsed.weights;

      controller = new ForwardController(config, weights, new HookRegistry());
      controller.start(currentToken, currentPos);

      isLoading = false;
      // No explicit scan kickoff needed: controller.start() above sets status
      // to 'paused', which schedules the impact scan reactively.
    } catch (err: unknown) {
      console.error('Model initialization error:', err);
      loadError = err instanceof Error ? err.message : String(err);
      isLoading = false;
    }
  });

  // Chapter compass: the active chapter is the last marker above 40% of the viewport
  let activeChapter = 1;
  let toolbarEl: HTMLDivElement | null = null;
  let controlsPassed = false;
  onMount(() => {
    const updateChapter = () => {
      const markers = document.querySelectorAll('[data-chapter]');
      let current = 1;
      for (const m of markers) {
        if (m.getBoundingClientRect().top <= window.innerHeight * 0.4) {
          current = Number((m as HTMLElement).dataset.chapter);
        }
      }
      activeChapter = current;
      controlsPassed = toolbarEl ? toolbarEl.getBoundingClientRect().bottom < 0 : false;
    };
    window.addEventListener('scroll', updateChapter, { passive: true });
    updateChapter();
    return () => window.removeEventListener('scroll', updateChapter);
  });

  function handleTokensChange(event: CustomEvent<{ prompt: string; tokens: number[] }>) {
    currentTokens = event.detail.tokens;
    currentPrompt = event.detail.prompt;
    resetGenerationState();
    if (controller && !isLoading) {
      controller.start(1, 0); // BOS at position 0, llama2.c generate() convention
    }
  }

  function handleHeadHover(event: CustomEvent<{ layer: number; head: number | null }>) {
    brushedHead = event.detail.head !== null ? { layer: event.detail.layer, head: event.detail.head } : null;
  }
</script>

<div class="min-h-screen bg-canvas text-ink flex flex-col font-sans">
  <!-- Minimalist High-End Masthead -->
  <header class="border-b border-hairline bg-white/80 backdrop-blur sticky top-0 z-50 shadow-subtle">
    <div class="max-w-7xl mx-auto px-4 sm:px-6 min-h-[3rem] py-1.5 flex flex-wrap items-center justify-between gap-2 min-w-0">
      <!-- Left: Brand / Wordmark -->
      <div class="flex flex-wrap items-center gap-x-2.5 gap-y-0.5 min-w-0">
        <span class="font-serif font-black text-lg tracking-tight text-ink">
          Vitro
        </span>
        <span class="text-hairline-bright font-mono text-xs">/</span>
        <span class="text-xs text-ink-secondary font-semibold truncate">
          How a small story AI picks its next word
        </span>
      </div>

      <!-- Right: Technical Status -->
      <div class="flex items-center gap-3 text-xs font-mono">
        <button
          type="button"
          on:click={() => (tourOpen = true)}
          class="inline-flex items-center min-h-[44px] sm:min-h-0 px-1 text-ink-secondary hover:text-ink font-semibold underline-offset-4 hover:underline transition-colors"
        >Tour</button>
        <a href="#about" class="inline-flex items-center min-h-[44px] sm:min-h-0 px-1 text-ink-secondary hover:text-ink font-semibold underline-offset-4 hover:underline transition-colors">About</a>
        {#if config}
          <div class="flex items-center gap-1.5 text-[11px] bg-slate-100 px-2.5 py-0.5 rounded border border-slate-300">
            <span class="w-1.5 h-1.5 rounded-full bg-slate-400"></span>
            <span class="text-ink-secondary font-bold">Engine Live</span>
          </div>
        {/if}
      </div>
    </div>
  </header>

  <!-- Main Viewport -->
  <main class="flex-1 max-w-7xl mx-auto w-full px-4 sm:px-6 py-4">
    {#if isLoading}
      <!-- Loading State -->
      <div class="flex flex-col items-center justify-center min-h-[60vh] space-y-4">
        <div class="w-6 h-6 border-2 border-hairline-bright border-t-ink rounded-full animate-spin"></div>
        <div class="text-xs font-mono text-ink-secondary font-bold tracking-widest uppercase">{loadingProgress}</div>
      </div>
    {:else if loadError}
      <!-- Error State -->
      <div class="p-8 bg-white border border-rose-200 rounded max-w-md mx-auto text-center mt-12 shadow-sm">
        <div class="text-rose-700 text-xs font-bold uppercase tracking-wider mb-2 font-mono">Initialization Error</div>
        <div class="text-xs font-mono text-ink-secondary bg-canvas-elevated p-3 rounded border border-hairline mb-4 break-words text-left">
          {loadError}
        </div>
        <button
          on:click={() => window.location.reload()}
          class="px-4 py-1.5 bg-ink hover:bg-black text-white font-bold rounded text-xs transition"
        >
          Reload Session
        </button>
      </div>
    {:else}
      <!-- Unified Architectural Layout (Zero Fluff) -->
      <div class="space-y-3">
        <!-- 0. Hero: what this is and what you can do with it -->
        <HeroSection>
          <StoryStage
            {config}
            {weights}
            {tokenizer}
            tokens={stage.tokens}
            pos={stage.pos}
            head={stage.head}
            mode={stage.mode}
            experiments={EXPERIMENTS.map(({ id, label }) => ({ id, label }))}
            activeExperiment={stage.mode === 'example' ? activeExperiment?.id ?? null : null}
            resetToken={`${experimentId}|${currentPrompt}|${stage.mode}`}
            busy={stage.mode === 'live' && stageBusy}
            scanProgress={stage.mode === 'live' ? scanProgress : null}
            baseline={stage.mode === 'live' ? baselineForActivePos : null}
            on:play={handleStagePlay}
            on:experiment={handleStageExperiment}
            on:explore={handleStageExplore}
          />
        </HeroSection>

        <!-- Chapters: numbered markers, one idea at a time -->
        <div class="relative space-y-3">

        <!-- Chapter 1: give the model a story start -->
        <div id="chapter-1" class="flex flex-wrap items-center gap-2.5 px-1 min-w-0" data-chapter="1">
          <span class="w-7 h-7 rounded bg-ink text-white text-xs font-mono font-bold flex items-center justify-center shrink-0 relative z-10">1</span>
          <span class="font-serif font-bold text-lg text-ink tracking-tight">Give it a story start</span>
          <span class="flex-1 h-px bg-hairline min-w-[1rem]"></span>
          <span class="text-[10px] font-sans text-ink-muted">type a beginning, then press play</span>
        </div>
        <div bind:this={toolbarEl}>
          <WorkbenchToolbar
            {tokenizer}
            {controller}
            bind:promptText
            {currentPos}
            {generatedTokens}
            highlighted={highlightedTarget === 'controls'}
            attentionRays={activeHeadRays}
            {focusMode}
            maxPromptTokens={config ? config.seqLen - 1 - MAX_GENERATED : 239}
            on:tokensChange={handleTokensChange}
            on:advance={handleAdvance}
            on:userPlay={() => (autoGen = true)}
            on:userPause={() => (autoGen = false)}
            on:userStep={() => (autoGen = false)}
            on:userReset={resetGenerationState}
          />
        </div>

        <!-- Chapter 2: watch one word travel through the model, narrated live -->
        <div id="chapter-2" class="flex flex-wrap items-center gap-2.5 px-1 min-w-0" data-chapter="2">
          <span class="w-7 h-7 rounded bg-ink text-white text-xs font-mono font-bold flex items-center justify-center shrink-0 relative z-10">2</span>
          <span class="font-serif font-bold text-lg text-ink tracking-tight">Watch it think</span>
          <span class="flex-1 h-px bg-hairline min-w-[1rem]"></span>
                  </div>
        <!-- 3. Hardware Model Backbone Track, captioned live by the narrative -->
        <ArchitecturePipeline
          state={reading ? null : $stateStore ?? null}
          {currentToken}
          inputPiece={inputLabel(currentPos, positionLabels, currentToken)}
        >
          <NarrativeBar
            slot="caption"
            state={$stateStore ?? null}
            {reading}
            {currentToken}
            {currentPos}
            sampledPiece={lastSampledPiece}
          />
        </ArchitecturePipeline>

        <!-- Mobile act switcher: pick one act at a time on narrow screens -->
        <div class="lg:hidden flex rounded border border-hairline overflow-hidden text-xs font-mono font-bold bg-white shadow-subtle min-h-[44px]">
          <button
            type="button"
            on:click={() => (mobileAct = 1)}
            class={`flex-1 min-h-[44px] px-3 py-2.5 transition-colors flex items-center justify-center active:scale-[0.99] ${mobileAct === 1 ? 'bg-ink text-white font-extrabold' : 'text-ink-secondary hover:text-ink hover:bg-slate-50'}`}
          >
            Act 1: Inside
          </button>
          <button
            type="button"
            on:click={() => (mobileAct = 2)}
            class={`flex-1 min-h-[44px] px-3 py-2.5 transition-colors border-l border-hairline flex items-center justify-center active:scale-[0.99] ${mobileAct === 2 ? 'bg-ink text-white font-extrabold' : 'text-ink-secondary hover:text-ink hover:bg-slate-50'}`}
          >
            Act 2: Experiment
          </button>
        </div>

        <!-- 4. Act 1: watch the computation with both instruments side by side -->
        <div class={`space-y-3 min-w-0 ${mobileAct === 1 ? '' : 'hidden'} lg:block`}>
          <div id="chapter-3" class="flex flex-wrap items-center gap-2.5 px-1 min-w-0" data-chapter="3">
            <span class="w-7 h-7 rounded bg-ink text-white text-xs font-mono font-bold flex items-center justify-center shrink-0 relative z-10">3</span>
            <span class="font-serif font-bold text-lg text-ink tracking-tight">Act 1: Look inside</span>
            <span class="flex-1 h-px bg-hairline min-w-[1rem]"></span>
                      </div>
          <div class="grid grid-cols-1 lg:grid-cols-2 gap-3 items-stretch">
            <ResidualStreamView
              stepState={$stateStore?.currentStep ?? null}
              {focusMode}
              {config}
              {weights}
              {tokenizer}
              {currentToken}
              on:selectHead={handleWhySelectHead}
              on:headFocus={handleLensHeadFocus}
            />

            <AttentionMap
              stepState={$stateStore?.currentStep ?? null}
              {positionLabels}
              highlightedHead={brushedHead}
              severedHead={act2Open ? activeSeveredHead : null}
              {focusMode}
            />
          </div>
        </div>

        <!-- 5. Act 2: the experiment, a full-width section below -->
        <div class={`space-y-3 min-w-0 ${mobileAct === 2 ? '' : 'hidden'} lg:block`}>
          <div id="chapter-4" class="flex flex-wrap items-center gap-2.5 px-1 min-w-0" data-chapter="4">
            <span class="w-7 h-7 rounded bg-ink text-white text-xs font-mono font-bold flex items-center justify-center shrink-0 relative z-10">4</span>
            <span class="font-serif font-bold text-lg text-ink tracking-tight">Act 2: Break it</span>
            <span class="flex-1 h-px bg-hairline min-w-[1rem]"></span>
                      </div>
          {#if !act2Open}
            <button
              type="button"
              id="panel-act2-teaser"
              on:click={openAct2}
              class={`w-full flex items-center justify-between gap-4 text-left bg-white border rounded px-4 py-3.5 shadow-subtle transition-all duration-300 hover:border-ink hover:shadow-md group ${
                act2Hint ? 'ring-4 ring-ink/20 border-ink' : 'border-hairline'
              }`}
            >
              <span class="min-w-0">
                <span class="text-[10px] font-mono font-bold uppercase tracking-[0.18em] text-ink-secondary">Act 2</span>
                <span class="block text-sm font-bold text-ink font-serif mt-0.5">Now try breaking it</span>
                <span class="block text-[11px] text-ink-secondary font-sans mt-0.5">
                  {#if act2Hint}
                    Now switch one part off and see what changes.
                  {:else}
                    Switch one part off and see what changes.
                  {/if}
                </span>
              </span>
              <span class="shrink-0 inline-flex items-center gap-1.5 text-xs font-bold font-mono text-ink border border-ink group-hover:bg-ink group-hover:text-white rounded px-3 py-2 transition-colors">
                Open →
              </span>
            </button>
          {:else}
            {#if showTryAnother}
              <div class="flex items-center justify-between gap-2 bg-white border border-ink rounded px-2 py-1">
                <span class="text-[10px] font-sans font-medium text-ink">Now try another square.</span>
                <button
                  type="button"
                  on:click={() => (showTryAnother = false)}
                  class="text-ink-secondary hover:text-ink text-[10px] font-mono font-bold px-1"
                  aria-label="Dismiss hint"
                >✕</button>
              </div>
            {/if}
            <InterventionPanel
              bind:this={interventionRef}
              {config}
              {weights}
              {tokenizer}
              {currentActiveLayer}
              importance={headImportance}
              {scanProgress}
              suggestedLayer={topImpact?.layer ?? null}
              suggestedHead={topImpact?.head ?? null}
              baseline={baselineForActivePos}
              tokens={inputSequence}
              activePos={currentPos}
              {highlightedTarget}
              on:headHover={handleHeadHover}
              on:headSelect={(e) => {
                activeSeveredHead = { layer: e.detail.layer, head: e.detail.head };
                userPickedHead = true;
                userPick = e.detail;
                showTryAnother = false;
              }}
            />
          {/if}
        </div>
        </div>
      </div>

      <!-- About this project -->
      <section id="about" class="mt-6 bg-white border border-hairline rounded p-4 sm:p-5 shadow-subtle">
        <h2 class="font-serif font-bold text-lg text-ink tracking-tight mb-3">About this project</h2>
        <div class="grid grid-cols-1 sm:grid-cols-2 gap-x-6 gap-y-4 text-xs font-sans text-slate-800 leading-relaxed">
          <div class="space-y-3">
            <div>
              <h3 class="font-bold text-ink mb-0.5">What question this explores</h3>
              <p>
                Does switching off one part of a small language model and seeing whether the
                next word changes help newcomers understand what that part does?
              </p>
            </div>
            <div>
              <h3 class="font-bold text-ink mb-0.5">What it is</h3>
              <p>
                Vitro runs a tiny language model on this page. Press Play and it writes a story
                one word at a time. Then you can switch off one of its parts and see whether the
                next word changes.
              </p>
            </div>
            <div>
              <h3 class="font-bold text-ink mb-0.5">How it works</h3>
              <p>
                The model is <strong>stories15M</strong>, with roughly 15.2 million parameters, 6 layers
                with 6 attention heads (the "parts") each, 288 numbers of working memory per word,
                and a 32,000-word vocabulary. A TypeScript port of its forward pass runs entirely in your browser on
                typed arrays; after the one-time ~58&nbsp;MB download, no computation touches a server.
              </p>
              <p class="mt-1.5">
                "Switching off" a head is <strong>zero ablation</strong>: the head's 48-dimensional
                output slice is set to zero at the attention block's output, before the output
                projection, at every position of the story so far. Then the whole forward pass is
                re-run. The difference between the two runs is what that head added on this prompt.
              </p>
            </div>
          </div>
          <div class="space-y-3">
            <div>
              <h3 class="font-bold text-ink mb-0.5">Why switch parts off</h3>
              <p>
                Most explainers walk you through how a model works. Here you can also try it:
                switch off one part and see what happens to the next word.
              </p>
            </div>
            <div>
              <h3 class="font-bold text-ink mb-0.5">Limitations</h3>
              <p>
                Each result measures one part, on one prompt, at one position. It does not show
                how parts work together. Zero ablation can push activations outside what the model
                saw in training, and later layers can partly make up for a removed part, so
                measured importance can be understated.
              </p>
              <p class="mt-1.5">
                A word flip at a close call, where the top word's lead was small to begin with,
                is weaker evidence than a flip at a position where the model was confident.
              </p>
              <p class="mt-1.5">
                This is one small model. Nothing here should be read as a claim about larger models.
              </p>
            </div>
            <div>
              <h3 class="font-bold text-ink mb-0.5">Credits</h3>
              <p>
                Built by Henry Onilude. Code: <a href="https://github.com/HenryOnilude/vitroml" class="text-ink hover:text-black underline underline-offset-2" target="_blank" rel="noopener">https://github.com/HenryOnilude/vitroml</a>
              </p>
            </div>
          </div>
        </div>

        <!-- Glossary: the plain words used on the page and their technical names -->
        <div class="mt-4 pt-3 border-t border-hairline">
          <h3 class="font-bold text-ink text-xs mb-2">If you know the technical terms</h3>
          <dl class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-x-6 gap-y-2.5 text-xs font-sans">
            <div>
              <dt class="font-semibold text-slate-900">Part <span class="font-normal text-ink-muted">(attention head)</span></dt>
              <dd class="text-slate-700">One of 36 small units, 6 per layer, that decide which earlier words to look at.</dd>
            </div>
            <div>
              <dt class="font-semibold text-slate-900">Working memory <span class="font-normal text-ink-muted">(residual stream)</span></dt>
              <dd class="text-slate-700">The 288 numbers every layer reads from and writes back into.</dd>
            </div>
            <div>
              <dt class="font-semibold text-slate-900">Where each part looks <span class="font-normal text-ink-muted">(attention weights)</span></dt>
              <dd class="text-slate-700">How much each part looks at each earlier word at this step.</dd>
            </div>
            <div>
              <dt class="font-semibold text-slate-900">Memory <span class="font-normal text-ink-muted">(MLP or feed-forward layer)</span></dt>
              <dd class="text-slate-700">The per-layer block that mixes in learned story patterns after attention runs.</dd>
            </div>
            <div>
              <dt class="font-semibold text-slate-900">Watch it think <span class="font-normal text-ink-muted">(forward pass)</span></dt>
              <dd class="text-slate-700">One full run of the model over the current word to produce a next-word guess.</dd>
            </div>
            <div>
              <dt class="font-semibold text-slate-900">Switch off <span class="font-normal text-ink-muted">(zero ablation)</span></dt>
              <dd class="text-slate-700">Setting a part's 48 output numbers to zero and running the model again.</dd>
            </div>
            <div>
              <dt class="font-semibold text-slate-900">Score and percentage <span class="font-normal text-ink-muted">(logits and probabilities)</span></dt>
              <dd class="text-slate-700">Logits are the raw scores for all 32,000 words. Probabilities turn them into percentages that add up to 100.</dd>
            </div>
          </dl>
        </div>
      </section>
    {/if}
  </main>

  <!-- Chapter compass: persistent 'you are here' rail on wide screens -->
  {#if !isLoading && !loadError}
    <nav
      class="hidden min-[1440px]:flex fixed left-4 top-1/2 -translate-y-1/2 flex-col items-center gap-1 z-40"
      aria-label="Page chapters"
    >
      {#each [
        { n: 1, label: 'Give it a story start' },
        { n: 2, label: 'Watch it think' },
        { n: 3, label: 'Act 1: Look inside' },
        { n: 4, label: 'Act 2: Break it' },
      ] as ch}
        <a
          href={`#chapter-${ch.n}`}
          title={ch.label}
          class={`w-6 h-6 rounded-full flex items-center justify-center text-[10px] font-mono font-bold transition-all duration-300 ${
            activeChapter === ch.n
              ? 'bg-ink text-white scale-110 shadow-sm'
              : 'bg-white text-ink-muted border border-hairline hover:border-ink hover:text-ink'
          }`}
        >
          {ch.n}
        </a>
        {#if ch.n < 4}<span class="w-px h-5 bg-hairline"></span>{/if}
      {/each}
    </nav>
  {/if}

  <!-- Floating transport: Step/Play stays reachable after the controls scroll away -->
  {#if controlsPassed && !isLoading && !loadError && !tourOpen}
    <MiniTransport
      {controller}
      on:advance={handleAdvance}
      on:userPlay={() => (autoGen = true)}
      on:userPause={() => (autoGen = false)}
      on:userStep={() => (autoGen = false)}
      on:userReset={resetGenerationState}
    />
  {/if}

  <!-- 5-slide guided tour: one concept at a time, with simple diagrams -->
  <GuidedTour open={tourOpen} on:close={() => (tourOpen = false)} on:done={() => (tourOpen = false)} />

  <!-- High-Contrast Technical Telemetry Footer -->
  <footer class="border-t border-hairline py-3 px-4 sm:px-6 bg-white text-xs font-mono">
    <div class="max-w-7xl mx-auto flex flex-wrap items-center justify-between gap-2 min-w-0">
      <span class="text-slate-800 font-bold">stories15M: 15.2M parameters, 6 layers, 6 parts per layer</span>
      <span class="flex items-center gap-3 min-w-0">
        <a href="#about" class="text-ink-secondary hover:text-ink font-semibold transition-colors">About this project</a>
        <span class="text-slate-900 font-extrabold">Position {currentPos}, token {currentToken}</span>
      </span>
    </div>
  </footer>
</div>
