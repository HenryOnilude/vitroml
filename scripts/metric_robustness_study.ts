/**
 * Metric robustness study: do the head rankings, and the zero-vs-mean ablation
 * ranking difference (Spearman ~0.65 under L2), depend on the impact metric?
 *
 * Same set-up as scripts/mean_ablation_sweep.ts: 36 heads x 10 prompts x
 * 3 positions, 20 non-start samples, same reference means. For every run
 * computes four metrics per sample:
 *   (a) l2          L2 norm of the change over all 32,000 logits
 *   (b) kl          KL(clean || ablated) over the full vocabulary
 *   (c) topWord     change in log-prob of the clean run's top word (signed + abs)
 *   (d) margin      change in top1-top2 logit margin, clean minus ablated (signed + abs)
 * plus the share of the squared L2 change inside the clean run's top-100 tokens.
 *
 * One ablated run per (head, prompt) covers all three positions at once:
 * the hook fires at every position either way, and causality makes the logits
 * at each position identical to a prefix-only run (verified for zero/mean
 * ablation in verification/full_sweep_check.py).
 *
 * Usage: npx tsx scripts/metric_robustness_study.ts
 * Output: scripts/metric_robustness_results.json
 *         verification/fixtures/metric_crosscheck_cases.json
 */

import fs from 'node:fs';
import path from 'node:path';
import { parseCheckpoint } from '../src/engine/loader';
import { parseTokenizer } from '../src/engine/tokenizer';
import { forward, createRunBuffers } from '../src/engine/forward';
import { HookRegistry } from '../src/engine/hooks';
import { zeroAblateHead, meanAblateHead } from '../src/engine/interventions';
import { Tensor } from '../src/engine/tensor';
import {
  klDivergence,
  topWordLogprobChange,
  marginChange,
  l2Diff,
  topKIndices,
  squaredShareInIndices,
} from './impact_metrics';

const SWEEP_PROMPTS = [
  'Once upon a time',
  'The little girl saw a bird',
  'A cat sat on the mat',
  'Ben found a shiny red ball',
  'Mia and her dog went to the park',
  'The sun was very hot today',
  'Tommy lost his toy car',
  'One day a dragon flew over the hill',
  'Anna liked to draw pictures',
  'The boy ate all of his lunch',
];

// mulberry32 PRNG: small, deterministic, seedable
function mulberry32(seed: number) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

interface Metrics {
  l2: number;
  kl: number;
  topWordSigned: number;
  topWordAbs: number;
  marginSigned: number;
  marginAbs: number;
  tailShare: number;
}

function computeMetrics(clean: ArrayLike<number>, ablated: ArrayLike<number>, top100: number[]): Metrics {
  const t = topWordLogprobChange(clean, ablated);
  const m = marginChange(clean, ablated);
  return {
    l2: l2Diff(clean, ablated),
    kl: klDivergence(clean, ablated),
    topWordSigned: t,
    topWordAbs: Math.abs(t),
    marginSigned: m,
    marginAbs: Math.abs(m),
    tailShare: squaredShareInIndices(clean, ablated, top100),
  };
}

// average-rank Spearman (handles ties correctly)
function ranksOf(values: number[]): number[] {
  const order = values.map((v, i) => ({ v, i })).sort((a, b) => b.v - a.v);
  const ranks = new Array<number>(values.length);
  let i = 0;
  while (i < order.length) {
    let j = i;
    while (j + 1 < order.length && order[j + 1].v === order[i].v) j++;
    const avg = (i + j) / 2 + 1;
    for (let k = i; k <= j; k++) ranks[order[k].i] = avg;
    i = j + 1;
  }
  return ranks;
}

function pearson(a: number[], b: number[]): number {
  const n = a.length;
  const ma = a.reduce((x, y) => x + y, 0) / n;
  const mb = b.reduce((x, y) => x + y, 0) / n;
  let cov = 0;
  let va = 0;
  let vb = 0;
  for (let i = 0; i < n; i++) {
    cov += (a[i] - ma) * (b[i] - mb);
    va += (a[i] - ma) ** 2;
    vb += (b[i] - mb) ** 2;
  }
  return cov / (Math.sqrt(va) * Math.sqrt(vb));
}

function spearman(a: number[], b: number[]): number {
  return pearson(ranksOf(a), ranksOf(b));
}

async function main() {
  const cacheDir = path.join(process.cwd(), '.cache');
  const pick = (name: string) =>
    fs.existsSync(path.join(cacheDir, name))
      ? path.join(cacheDir, name)
      : path.join(process.cwd(), 'public/models', name);
  const read = (p: string) => {
    const b = fs.readFileSync(p);
    return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer;
  };

  const { config, weights } = parseCheckpoint(read(pick('stories15M.bin')));
  const tokenizer = parseTokenizer(read(pick('tokenizer.bin')), config.vocabSize);
  const vocab = config.vocabSize;
  const headDim = Math.floor(config.dim / config.nHeads);
  const totalHeads = config.nLayers * config.nHeads;
  const headNames: string[] = [];
  for (let l = 0; l < config.nLayers; l++) {
    for (let h = 0; h < config.nHeads; h++) headNames.push(`L${l}:H${h}`);
  }
  console.log(`Model loaded: d=${config.dim} L=${config.nLayers} H=${config.nHeads}`);

  // Load the exact reference means from the mean-ablation study
  const meanStudy = JSON.parse(fs.readFileSync(path.join(process.cwd(), 'scripts/mean_ablation_sweep_results.json'), 'utf8'));
  const meansWithBos: Record<string, number[]> = meanStudy.meansWithBos;
  const meansNoBos: Record<string, number[]> = meanStudy.meansNoBos;

  // ── 1. Prompt setup: sequences, sample positions ──────────────────────
  interface PromptInfo {
    prompt: string;
    seq: number[];
    positions: number[]; // sampled positions, deduped, same rule as ablation_sweep.ts
  }
  const prompts: PromptInfo[] = SWEEP_PROMPTS.map((prompt) => {
    const seq = [1, ...tokenizer.encode(prompt)];
    const positions = [...new Set([0, Math.floor(seq.length / 2), seq.length - 1])];
    return { prompt, seq, positions };
  });

  // flat sample list in the same order as the original sweep
  interface Sample {
    promptIdx: number;
    pos: number;
    isNonBos: boolean;
    posGroup: 'bos' | 'mid' | 'final';
  }
  const samples: Sample[] = [];
  for (let p = 0; p < prompts.length; p++) {
    const { positions, seq } = prompts[p];
    for (const pos of positions) {
      samples.push({
        promptIdx: p,
        pos,
        isNonBos: pos > 0,
        posGroup: pos === 0 ? 'bos' : pos === seq.length - 1 ? 'final' : 'mid',
      });
    }
  }
  const nonBosIdx = samples.map((s, i) => (s.isNonBos ? i : -1)).filter((i) => i >= 0);
  console.log(`Samples: ${samples.length} (${nonBosIdx.length} non-BOS)`);

  // ── 2. Clean runs: logits at sampled positions + head_out at every position ──
  console.log('Running clean baselines...');
  const cleanLogits: Float32Array[] = []; // per sample
  const cleanTop100: number[][] = [];
  // cleanNorms[promptIdx][headIdx][pos] = L2 norm of the clean head_out slice
  const cleanNorms: number[][][] = [];
  // second-moment accumulators for the constant-part check come later (reference corpus)

  for (let p = 0; p < prompts.length; p++) {
    const { seq } = prompts[p];
    const bufs = createRunBuffers(config);
    const hooks = new HookRegistry();
    const norms: number[][] = Array.from({ length: totalHeads }, () => new Array(seq.length).fill(0));
    for (let l = 0; l < config.nLayers; l++) {
      hooks.register(`layer.${l}.attn.head_out`, (t, ctx) => {
        for (let h = 0; h < config.nHeads; h++) {
          const off = t.offset + h * headDim;
          let ss = 0;
          for (let i = 0; i < headDim; i++) ss += t.data[off + i] ** 2;
          norms[l * config.nHeads + h][ctx.position] = Math.sqrt(ss);
        }
      });
    }
    const logitsAtPos = new Map<number, Float32Array>();
    for (let pos = 0; pos < seq.length; pos++) {
      const logits = forward(seq[pos], pos, config, weights, bufs, hooks);
      if (prompts[p].positions.includes(pos)) {
        logitsAtPos.set(pos, Float32Array.from(logits.data.subarray(logits.offset, logits.offset + vocab)));
      }
    }
    cleanNorms.push(norms);
    for (const pos of prompts[p].positions) {
      cleanLogits.push(logitsAtPos.get(pos)!);
      cleanTop100.push(topKIndices(logitsAtPos.get(pos)!, 100));
    }
  }

  // ── 3. Generic sweep: one run per (head, prompt), metrics at all positions ──
  // metricTensor[sampleIdx][headIdx] = Metrics
  type MetricGrid = Metrics[][];

  function runInterventionSweep(label: string, attach: (hooks: HookRegistry, l: number, h: number) => void): MetricGrid {
    console.log(`Sweep: ${label}...`);
    const t0 = performance.now();
    const grid: MetricGrid = Array.from({ length: samples.length }, () => new Array(totalHeads));
    let si = 0;
    for (let p = 0; p < prompts.length; p++) {
      const { seq, positions } = prompts[p];
      const sampleBase = si;
      si += positions.length;
      for (let l = 0; l < config.nLayers; l++) {
        for (let h = 0; h < config.nHeads; h++) {
          const hIdx = l * config.nHeads + h;
          const bufs = createRunBuffers(config);
          const hooks = new HookRegistry();
          attach(hooks, l, h);
          const atPos = new Map<number, Float32Array>();
          for (let pos = 0; pos < seq.length; pos++) {
            const logits = forward(seq[pos], pos, config, weights, bufs, hooks);
            if (positions.includes(pos)) {
              atPos.set(pos, Float32Array.from(logits.data.subarray(logits.offset, logits.offset + vocab)));
            }
          }
          positions.forEach((pos, k) => {
            const sIdx = sampleBase + k;
            grid[sIdx][hIdx] = computeMetrics(cleanLogits[sIdx], atPos.get(pos)!, cleanTop100[sIdx]);
          });
        }
      }
    }
    console.log(`  done in ${((performance.now() - t0) / 1000).toFixed(1)}s`);
    return grid;
  }

  const zeroGrid = runInterventionSweep('zero ablation', (hooks, l, h) => {
    zeroAblateHead(hooks, l, h, config.nHeads, config.dim);
  });

  const meanTensorsWith = new Map<string, Tensor>();
  const meanTensorsNo = new Map<string, Tensor>();
  for (const name of headNames) {
    meanTensorsWith.set(name, Tensor.fromArray(meansWithBos[name]));
    meanTensorsNo.set(name, Tensor.fromArray(meansNoBos[name]));
  }
  const meanWithGrid = runInterventionSweep('mean ablation (pos 0 included)', (hooks, l, h) => {
    meanAblateHead(hooks, l, h, meanTensorsWith.get(`L${l}:H${h}`)!, config.nHeads, config.dim);
  });
  const meanNoGrid = runInterventionSweep('mean ablation (pos 0 excluded)', (hooks, l, h) => {
    meanAblateHead(hooks, l, h, meanTensorsNo.get(`L${l}:H${h}`)!, config.nHeads, config.dim);
  });

  // ── 4. Control: random direction, scaled per position to the clean norm ──
  // Direction fixed per (head, draw) across all prompts/positions; magnitude at
  // each position equals the clean output norm there. seed per (head, draw).
  console.log('Control sweep: random vectors matched to clean output norms (5 draws)...');
  const t0c = performance.now();
  const NDRAWS = 5;
  // controlGrid[draw][sampleIdx][headIdx] = { l2, kl } (full metrics anyway)
  const controlGrids: MetricGrid[] = [];
  for (let draw = 0; draw < NDRAWS; draw++) {
    const grid: MetricGrid = Array.from({ length: samples.length }, () => new Array(totalHeads));
    let si = 0;
    for (let p = 0; p < prompts.length; p++) {
      const { seq, positions } = prompts[p];
      const sampleBase = si;
      si += positions.length;
      for (let l = 0; l < config.nLayers; l++) {
        for (let h = 0; h < config.nHeads; h++) {
          const hIdx = l * config.nHeads + h;
          // random unit direction in R^48 (Box-Muller gaussians, normalized)
          const rng = mulberry32(1234567 + draw * 7919 + hIdx * 104729);
          const u = new Array<number>(headDim);
          let uu = 0;
          for (let i = 0; i < headDim; i++) {
            const r1 = Math.max(rng(), 1e-12);
            const r2 = rng();
            u[i] = Math.sqrt(-2 * Math.log(r1)) * Math.cos(2 * Math.PI * r2);
            uu += u[i] * u[i];
          }
          const un = Math.sqrt(uu);
          for (let i = 0; i < headDim; i++) u[i] /= un;

          const bufs = createRunBuffers(config);
          const hooks = new HookRegistry();
          const norms = cleanNorms[p][hIdx];
          hooks.register(`layer.${l}.attn.head_out`, (t, ctx) => {
            const scale = norms[ctx.position] ?? 0;
            const off = t.offset + h * headDim;
            for (let i = 0; i < headDim; i++) t.data[off + i] = u[i] * scale;
          });
          const atPos = new Map<number, Float32Array>();
          for (let pos = 0; pos < seq.length; pos++) {
            const logits = forward(seq[pos], pos, config, weights, bufs, hooks);
            if (positions.includes(pos)) {
              atPos.set(pos, Float32Array.from(logits.data.subarray(logits.offset, logits.offset + vocab)));
            }
          }
          positions.forEach((pos, k) => {
            const sIdx = sampleBase + k;
            grid[sIdx][hIdx] = computeMetrics(cleanLogits[sIdx], atPos.get(pos)!, cleanTop100[sIdx]);
          });
        }
      }
    }
    controlGrids.push(grid);
    console.log(`  draw ${draw + 1}/${NDRAWS} done (${((performance.now() - t0c) / 1000).toFixed(1)}s elapsed)`);
  }

  // ── 5. Constant-part share over the reference corpus ──────────────────
  // share = ||mean(out)||^2 / mean(||out||^2), over reference-corpus positions.
  console.log('Computing constant-part shares over the reference corpus...');
  const refPrompts: string[] = JSON.parse(fs.readFileSync(path.join(process.cwd(), 'scripts/reference_prompts.json'), 'utf8'));
  const sumVec = new Float64Array(totalHeads * headDim);
  const sumSqNorm = new Float64Array(totalHeads);
  const sumSqNormNoBos = new Float64Array(totalHeads);
  const sumVecNoBos = new Float64Array(totalHeads * headDim);
  let countAll = 0;
  let countNoBos = 0;
  for (const prompt of refPrompts) {
    const seq = [1, ...tokenizer.encode(prompt)];
    const bufs = createRunBuffers(config);
    const hooks = new HookRegistry();
    for (let l = 0; l < config.nLayers; l++) {
      hooks.register(`layer.${l}.attn.head_out`, (t, ctx) => {
        for (let h = 0; h < config.nHeads; h++) {
          const hIdx = l * config.nHeads + h;
          const off = t.offset + h * headDim;
          let ss = 0;
          for (let i = 0; i < headDim; i++) {
            const v = t.data[off + i];
            sumVec[hIdx * headDim + i] += v;
            if (ctx.position > 0) sumVecNoBos[hIdx * headDim + i] += v;
            ss += v * v;
          }
          sumSqNorm[hIdx] += ss;
          if (ctx.position > 0) sumSqNormNoBos[hIdx] += ss;
        }
      });
    }
    for (let pos = 0; pos < seq.length; pos++) forward(seq[pos], pos, config, weights, bufs, hooks);
    countAll += seq.length;
    countNoBos += seq.length - 1;
  }
  const constShare = headNames.map((_, hIdx) => {
    let ms = 0;
    for (let i = 0; i < headDim; i++) {
      const m = sumVec[hIdx * headDim + i] / countAll;
      ms += m * m;
    }
    return ms / (sumSqNorm[hIdx] / countAll);
  });
  const constShareNoBos = headNames.map((_, hIdx) => {
    let ms = 0;
    for (let i = 0; i < headDim; i++) {
      const m = sumVecNoBos[hIdx * headDim + i] / countNoBos;
      ms += m * m;
    }
    return ms / (sumSqNormNoBos[hIdx] / countNoBos);
  });

  // ── 6. Analysis ────────────────────────────────────────────────────────
  console.log('Analysing...');
  type MetricKey = 'l2' | 'kl' | 'topWordAbs' | 'topWordSignedImpact' | 'marginAbs' | 'marginSignedImpact';
  const METRIC_KEYS: MetricKey[] = ['l2', 'kl', 'topWordAbs', 'topWordSignedImpact', 'marginAbs', 'marginSignedImpact'];

  // impact score per metric key: larger = more impact.
  // topWord signed is negative when the ablation weakens the top word, so its
  // impact score is the negated signed mean; margin signed is positive when
  // the margin shrinks, so it is used as-is.
  function impactValue(mm: Metrics, key: MetricKey): number {
    if (key === 'topWordSignedImpact') return -mm.topWordSigned;
    if (key === 'marginSignedImpact') return mm.marginSigned;
    return mm[key];
  }

  // per-head means over a given subset of samples
  function headMeans(grid: MetricGrid, key: MetricKey, sampleIdxs: number[]): number[] {
    return headNames.map((_, hIdx) => {
      let s = 0;
      for (const si of sampleIdxs) s += impactValue(grid[si][hIdx], key);
      return s / sampleIdxs.length;
    });
  }

  function rankingOf(values: number[]): number[] {
    const order = values.map((v, i) => ({ v, i })).sort((a, b) => b.v - a.v);
    return order.map((o) => o.i); // head indices in rank order (rank 1 first)
  }

  const grids: Record<string, MetricGrid> = { zero: zeroGrid, meanWithBos: meanWithGrid, meanNoBos: meanNoGrid };

  // per-intervention per-metric non-BOS means, ranks
  interface MetricRanking {
    means: number[];
    rankOrder: number[]; // head indices sorted by impact desc
    rankOfHead: number[]; // rankOfHead[hIdx] = rank (1-based)
    top5: string[];
    bottom3: string[];
  }
  function buildRanking(grid: MetricGrid, key: MetricKey, sampleIdxs: number[]): MetricRanking {
    const means = headMeans(grid, key, sampleIdxs);
    const rankOrder = rankingOf(means);
    const rankOfHead = new Array<number>(totalHeads);
    rankOrder.forEach((hIdx, r) => (rankOfHead[hIdx] = r + 1));
    return {
      means,
      rankOrder,
      rankOfHead,
      top5: rankOrder.slice(0, 5).map((i) => headNames[i]),
      bottom3: rankOrder.slice(-3).map((i) => headNames[i]),
    };
  }

  const rankings: Record<string, Record<string, MetricRanking>> = {};
  for (const [label, grid] of Object.entries(grids)) {
    rankings[label] = {};
    for (const key of METRIC_KEYS) {
      rankings[label][key] = buildRanking(grid, key, nonBosIdx);
    }
  }

  // Section 2: agreement between metrics within each intervention
  const metricAgreement: Record<string, Record<string, number>> = {};
  for (const [label] of Object.entries(grids)) {
    metricAgreement[label] = {};
    const l2Ranks = rankings[label]['l2'].rankOfHead;
    for (const key of METRIC_KEYS) {
      if (key === 'l2') continue;
      metricAgreement[label][key] = spearman(l2Ranks, rankings[label][key].rankOfHead);
    }
  }

  const keyHeadNames = ['L5:H4', 'L0:H5', 'L0:H0'];
  const keyHeadRanks: Record<string, Record<string, Record<string, number>>> = {};
  for (const name of keyHeadNames) {
    const hIdx = headNames.indexOf(name);
    keyHeadRanks[name] = {};
    for (const [label] of Object.entries(grids)) {
      keyHeadRanks[name][label] = {};
      for (const key of METRIC_KEYS) {
        keyHeadRanks[name][label][key] = rankings[label][key].rankOfHead[hIdx];
      }
    }
  }

  // Section 3: zero-vs-mean Spearman per metric + bootstrap CI
  function zeroMeanSpearmanRanks(meanLabel: string, key: MetricKey, sampleIdxs: number[]): number {
    const zm = headMeans(zeroGrid, key, sampleIdxs);
    const mm = headMeans(grids[meanLabel], key, sampleIdxs);
    const zr = new Array<number>(totalHeads);
    rankingOf(zm).forEach((h, r) => (zr[h] = r + 1));
    const mr = new Array<number>(totalHeads);
    rankingOf(mm).forEach((h, r) => (mr[h] = r + 1));
    return spearman(zr, mr);
  }

  const NBOOT = 2000;
  const bootRng = mulberry32(20260415);
  function bootstrapCI(meanLabel: string, key: MetricKey): { rho: number; lo: number; hi: number } {
    const rho = zeroMeanSpearmanRanks(meanLabel, key, nonBosIdx);
    const reps: number[] = [];
    for (let b = 0; b < NBOOT; b++) {
      const resample = Array.from({ length: nonBosIdx.length }, () => nonBosIdx[Math.floor(bootRng() * nonBosIdx.length)]);
      reps.push(zeroMeanSpearmanRanks(meanLabel, key, resample));
    }
    reps.sort((x, y) => x - y);
    return { rho, lo: reps[Math.floor(0.025 * NBOOT)], hi: reps[Math.floor(0.975 * NBOOT)] };
  }

  const zeroVsMean: Record<string, Record<string, { rho: number; lo: number; hi: number }>> = {};
  for (const meanLabel of ['meanWithBos', 'meanNoBos']) {
    zeroVsMean[meanLabel] = {};
    for (const key of METRIC_KEYS) {
      zeroVsMean[meanLabel][key] = bootstrapCI(meanLabel, key);
    }
  }

  // per-prompt and per-position zero-vs-mean Spearman (meanWithBos primary; also noBos)
  const perPrompt: Record<string, Record<string, number>> = {};
  for (let p = 0; p < prompts.length; p++) {
    const idxs = samples.map((s, i) => (s.promptIdx === p && s.isNonBos ? i : -1)).filter((i) => i >= 0);
    const entry: Record<string, number> = {};
    for (const key of METRIC_KEYS) {
      entry[key] = zeroMeanSpearmanRanks('meanWithBos', key, idxs);
      entry[key + '_noBos'] = zeroMeanSpearmanRanks('meanNoBos', key, idxs);
    }
    perPrompt[prompts[p].prompt] = entry;
  }
  const perPosition: Record<string, Record<string, number>> = {};
  for (const group of ['bos', 'mid', 'final'] as const) {
    const idxs = samples.map((s, i) => (s.posGroup === group ? i : -1)).filter((i) => i >= 0);
    const entry: Record<string, number> = {};
    for (const key of METRIC_KEYS) {
      entry[key] = zeroMeanSpearmanRanks('meanWithBos', key, idxs);
      entry[key + '_noBos'] = zeroMeanSpearmanRanks('meanNoBos', key, idxs);
    }
    perPosition[group] = entry;
  }

  // biggest rank movers under KL (zero vs meanWithBos)
  const klMovers = headNames.map((name, hIdx) => {
    const zr = rankings.zero['kl'].rankOfHead[hIdx];
    const mr = rankings.meanWithBos['kl'].rankOfHead[hIdx];
    return { head: name, zeroRank: zr, meanRank: mr, drop: mr - zr };
  }).sort((a, b) => Math.abs(b.drop) - Math.abs(a.drop));

  // split-half yardstick within zero ablation
  const NSPLITS = 500;
  const splitRng = mulberry32(777);
  const splitHalf: Record<string, { median: number; p5: number; p95: number }> = {};
  for (const key of METRIC_KEYS) {
    const rhos: number[] = [];
    for (let s = 0; s < NSPLITS; s++) {
      const shuffled = [...nonBosIdx];
      for (let i = shuffled.length - 1; i > 0; i--) {
        const j = Math.floor(splitRng() * (i + 1));
        [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]];
      }
      const halfA = shuffled.slice(0, 10);
      const halfB = shuffled.slice(10);
      const ma = headMeans(zeroGrid, key, halfA);
      const mb = headMeans(zeroGrid, key, halfB);
      const ra = new Array<number>(totalHeads);
      rankingOf(ma).forEach((h, r) => (ra[h] = r + 1));
      const rb = new Array<number>(totalHeads);
      rankingOf(mb).forEach((h, r) => (rb[h] = r + 1));
      rhos.push(spearman(ra, rb));
    }
    rhos.sort((x, y) => x - y);
    splitHalf[key] = {
      median: rhos[Math.floor(NSPLITS / 2)],
      p5: rhos[Math.floor(0.05 * NSPLITS)],
      p95: rhos[Math.floor(0.95 * NSPLITS)],
    };
  }

  // Section 4: tail check — mean tailShare per head (non-BOS), per intervention
  const tailByHead: Record<string, { head: string; meanShare: number }[]> = {};
  for (const [label, grid] of Object.entries(grids)) {
    tailByHead[label] = headNames.map((name, hIdx) => ({
      head: name,
      meanShare: nonBosIdx.reduce((s, si) => s + grid[si][hIdx].tailShare, 0) / nonBosIdx.length,
    })).sort((a, b) => b.meanShare - a.meanShare);
  }

  // Section 5: control analysis — mean over draws and non-BOS samples
  const controlMeans = headNames.map((name, hIdx) => {
    let sl2 = 0;
    let skl = 0;
    let n = 0;
    for (const grid of controlGrids) {
      for (const si of nonBosIdx) {
        sl2 += grid[si][hIdx].l2;
        skl += grid[si][hIdx].kl;
        n++;
      }
    }
    return { head: name, l2: sl2 / n, kl: skl / n };
  });
  const ctrlL2Order = rankingOf(controlMeans.map((c) => c.l2));
  const ctrlKLOrder = rankingOf(controlMeans.map((c) => c.kl));
  const ctrlL2Rank = new Array<number>(totalHeads);
  ctrlL2Order.forEach((h, r) => (ctrlL2Rank[h] = r + 1));
  const ctrlKLRank = new Array<number>(totalHeads);
  ctrlKLOrder.forEach((h, r) => (ctrlKLRank[h] = r + 1));
  const controlComparison = {
    l2: {
      spearmanVsZeroL2: spearman(ctrlL2Rank, rankings.zero['l2'].rankOfHead),
      spearmanVsMeanL2: spearman(ctrlL2Rank, rankings.meanWithBos['l2'].rankOfHead),
      spearmanVsZeroKL: spearman(ctrlL2Rank, rankings.zero['kl'].rankOfHead),
      spearmanVsMeanKL: spearman(ctrlL2Rank, rankings.meanWithBos['kl'].rankOfHead),
    },
    kl: {
      spearmanVsZeroL2: spearman(ctrlKLRank, rankings.zero['l2'].rankOfHead),
      spearmanVsMeanL2: spearman(ctrlKLRank, rankings.meanWithBos['l2'].rankOfHead),
      spearmanVsZeroKL: spearman(ctrlKLRank, rankings.zero['kl'].rankOfHead),
      spearmanVsMeanKL: spearman(ctrlKLRank, rankings.meanWithBos['kl'].rankOfHead),
    },
    keyHeads: keyHeadNames.map((name) => ({
      head: name,
      l2Rank: ctrlL2Rank[headNames.indexOf(name)],
      klRank: ctrlKLRank[headNames.indexOf(name)],
      meanL2: controlMeans[headNames.indexOf(name)].l2,
      meanKL: controlMeans[headNames.indexOf(name)].kl,
    })),
  };

  // Section 6: constant-part share vs rank change and L2 ratio
  const zeroL2Means = rankings.zero['l2'].means;
  const meanL2Means = rankings.meanWithBos['l2'].means;
  const rankChange = headNames.map((_, hIdx) => rankings.zero['l2'].rankOfHead[hIdx] - rankings.meanWithBos['l2'].rankOfHead[hIdx]);
  const l2Ratio = headNames.map((_, hIdx) => zeroL2Means[hIdx] / meanL2Means[hIdx]);
  const constantPart = {
    shares: headNames.map((name, hIdx) => ({ head: name, shareWithBos: constShare[hIdx], shareNoBos: constShareNoBos[hIdx] })),
    spearmanShareVsRankChange: spearman(constShare, rankChange),
    spearmanShareVsL2Ratio: spearman(constShare, l2Ratio),
    spearmanShareNoBosVsRankChange: spearman(constShareNoBos, rankChange),
    spearmanShareNoBosVsL2Ratio: spearman(constShareNoBos, l2Ratio),
    note: 'rankChange = zeroRank - meanRank under L2 non-BOS (positive = head fell under mean ablation); l2Ratio = zero meanL2 / mean meanL2 per head',
  };

  // ── 7. Crosscheck fixture: deterministic case spread ──────────────────
  // 12 heads (stride 3) x 5 prompts (stride 2) x final position, zero + meanWithBos
  const ccHeads = headNames.map((_, i) => i).filter((i) => i % 3 === 0); // 12 heads
  const ccPrompts = prompts.map((_, i) => i).filter((i) => i % 2 === 0); // 5 prompts
  const ccCases: unknown[] = [];
  for (const p of ccPrompts) {
    const { seq, positions } = prompts[p];
    const pos = positions[positions.length - 1];
    const sIdx = samples.findIndex((s) => s.promptIdx === p && s.pos === pos);
    for (const hIdx of ccHeads) {
      const l = Math.floor(hIdx / config.nHeads);
      const h = hIdx % config.nHeads;
      ccCases.push({
        promptIdx: p,
        prompt: prompts[p].prompt,
        tokens: seq,
        pos,
        head: headNames[hIdx],
        layer: l,
        headIdx: h,
        zero: zeroGrid[sIdx][hIdx],
        meanWithBos: meanWithGrid[sIdx][hIdx],
      });
    }
  }
  const ccPath = path.join(process.cwd(), 'verification/fixtures/metric_crosscheck_cases.json');
  fs.writeFileSync(
    ccPath,
    JSON.stringify(
      {
        generator: 'scripts/metric_robustness_study.ts',
        note: 'TS metric values per case; verification/metric_crosscheck.py recomputes them with the NumPy reference.',
        cases: ccCases,
      },
      null,
      1
    )
  );

  // ── 8. Save everything ────────────────────────────────────────────────
  const out = {
    generator: 'scripts/metric_robustness_study.ts',
    setup: {
      prompts: SWEEP_PROMPTS,
      positionsPerPrompt: prompts.map((p) => p.positions),
      nSamples: samples.length,
      nNonBos: nonBosIdx.length,
      samples: samples.map((s) => ({ ...s, prompt: prompts[s.promptIdx].prompt })),
      meansSource: 'scripts/mean_ablation_sweep_results.json (32 reference prompts)',
      controlSpec: 'random unit direction in R^48 fixed per (head, draw), scaled at each position to the clean output norm there; seeds mulberry32(1234567 + draw*7919 + headIdx*104729); 5 draws',
    },
    // raw per-sample metric grids
    raw: {
      zero: zeroGrid,
      meanWithBos: meanWithGrid,
      meanNoBos: meanNoGrid,
      controlDraws: controlGrids,
    },
    headOrder: headNames,
    rankings: Object.fromEntries(
      Object.entries(rankings).map(([label, per]) => [
        label,
        Object.fromEntries(
          Object.entries(per).map(([key, r]) => [
            key,
            {
              means: r.means,
              rankOfHead: r.rankOfHead,
              top5: r.top5,
              bottom3: r.bottom3,
            },
          ])
        ),
      ])
    ),
    metricAgreementVsL2: metricAgreement,
    keyHeadRanks,
    zeroVsMean,
    zeroVsMeanPerPrompt: perPrompt,
    zeroVsMeanPerPosition: perPosition,
    klMovers: klMovers.slice(0, 10),
    klMoversAll: klMovers,
    splitHalfYardstick: splitHalf,
    tailShareByHead: Object.fromEntries(
      Object.entries(tailByHead).map(([label, arr]) => [label, arr])
    ),
    control: {
      means: controlMeans,
      l2RankOfHead: ctrlL2Rank,
      klRankOfHead: ctrlKLRank,
      comparison: controlComparison,
    },
    constantPart,
  };
  const outPath = path.join(process.cwd(), 'scripts/metric_robustness_results.json');
  fs.writeFileSync(outPath, JSON.stringify(out));
  console.log(`\nSaved ${outPath} (${(fs.statSync(outPath).size / 1024 / 1024).toFixed(1)} MB)`);
  console.log(`Saved crosscheck fixture ${ccPath}`);

  // brief console digest
  console.log('\n--- Zero-vs-Mean Spearman per metric (meanWithBos) ---');
  for (const key of METRIC_KEYS) {
    const r = zeroVsMean.meanWithBos[key];
    console.log(`  ${key.padEnd(20)} rho=${r.rho.toFixed(4)}  95% CI [${r.lo.toFixed(3)}, ${r.hi.toFixed(3)}]`);
  }
  console.log('\n--- Split-half yardstick (zero ablation) ---');
  for (const key of METRIC_KEYS) {
    const s = splitHalf[key];
    console.log(`  ${key.padEnd(20)} median=${s.median.toFixed(3)}  [${s.p5.toFixed(3)}, ${s.p95.toFixed(3)}]`);
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
