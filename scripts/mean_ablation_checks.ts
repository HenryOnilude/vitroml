/**
 * Follow-up checks on the mean-ablation study (scripts/mean_ablation_sweep.ts):
 *
 * 1. Mechanism: does each head's mean-vector norm predict its rank drop from
 *    zero ablation to mean ablation? Reports Spearman(meanNorm, zeroRank - meanRank).
 * 2. Corpus sensitivity: splits the 32 reference prompts into two halves with a
 *    fixed-seed shuffle (mulberry32, seed 42), computes means per half, re-runs
 *    the sweep with each, and reports rank correlations.
 * 3. Writes the full zero-vs-mean rank table for all 36 heads.
 *
 * All results are written back into scripts/mean_ablation_sweep_results.json.
 *
 * Usage: npx tsx scripts/mean_ablation_checks.ts
 */
import fs from 'node:fs';
import path from 'node:path';
import { parseCheckpoint } from '../src/engine/loader';
import { parseTokenizer } from '../src/engine/tokenizer';
import { forward, createRunBuffers } from '../src/engine/forward';
import { HookRegistry } from '../src/engine/hooks';
import { meanAblateHead } from '../src/engine/interventions';
import { Tensor } from '../src/engine/tensor';

const mean = (a: number[]) => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : 0);
const std = (a: number[]) => {
  const m = mean(a);
  return Math.sqrt(mean(a.map((x) => (x - m) ** 2)));
};

function slice(t: { data: Float32Array; offset: number }, vocab: number) {
  return t.data.subarray(t.offset, t.offset + vocab);
}

function l2Diff(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let ss = 0;
  for (let i = 0; i < a.length; i++) {
    const d = b[i] - a[i];
    ss += d * d;
  }
  return Math.sqrt(ss);
}

// Pearson correlation of the rank transforms (average ranks for ties).
function spearman(xs: number[], ys: number[]): number {
  const toRanks = (arr: number[]): number[] => {
    const order = arr.map((v, i) => ({ v, i })).sort((a, b) => a.v - b.v);
    const ranks = new Array(arr.length).fill(0);
    let i = 0;
    while (i < order.length) {
      let j = i;
      while (j + 1 < order.length && order[j + 1].v === order[i].v) j++;
      const r = (i + j) / 2 + 1;
      for (let k = i; k <= j; k++) ranks[order[k].i] = r;
      i = j + 1;
    }
    return ranks;
  };
  const rx = toRanks(xs);
  const ry = toRanks(ys);
  const mx = mean(rx);
  const my = mean(ry);
  let cov = 0;
  let vx = 0;
  let vy = 0;
  for (let i = 0; i < rx.length; i++) {
    cov += (rx[i] - mx) * (ry[i] - my);
    vx += (rx[i] - mx) ** 2;
    vy += (ry[i] - my) ** 2;
  }
  return cov / (Math.sqrt(vx) * Math.sqrt(vy));
}

// mulberry32 PRNG — small, deterministic, seedable.
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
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
  const headDim = Math.floor(config.dim / config.nHeads);
  const totalHeads = config.nLayers * config.nHeads;
  const headNames: string[] = [];
  for (let l = 0; l < config.nLayers; l++) {
    for (let h = 0; h < config.nHeads; h++) headNames.push(`L${l}:H${h}`);
  }

  const resultsPath = path.join(process.cwd(), 'scripts/mean_ablation_sweep_results.json');
  const results = JSON.parse(fs.readFileSync(resultsPath, 'utf8'));
  const refPrompts: string[] = JSON.parse(
    fs.readFileSync(path.join(process.cwd(), 'scripts/reference_prompts.json'), 'utf8')
  );

  // Mean computation over a given prompt list (position-0-included variant,
  // matching meansWithBos, the canonical set used in the verified fixture).
  function computeMeans(prompts: string[]): { means: Record<string, number[]>; positions: number } {
    const sums = new Float64Array(totalHeads * headDim);
    let count = 0;
    for (const prompt of prompts) {
      const seq = [1, ...tokenizer.encode(prompt)];
      const bufs = createRunBuffers(config);
      const hooks = new HookRegistry();
      for (let l = 0; l < config.nLayers; l++) {
        hooks.register(`layer.${l}.attn.head_out`, (t, ctx) => {
          const pos = ctx.position;
          void pos;
          for (let h = 0; h < config.nHeads; h++) {
            const tOff = t.offset + h * headDim;
            const sOff = (l * config.nHeads + h) * headDim;
            for (let i = 0; i < headDim; i++) {
              sums[sOff + i] += t.data[tOff + i];
            }
          }
        });
      }
      for (let p = 0; p < seq.length; p++) forward(seq[p], p, config, weights, bufs, hooks);
      count += seq.length;
    }
    const means: Record<string, number[]> = {};
    for (let idx = 0; idx < totalHeads; idx++) {
      const vec: number[] = [];
      for (let i = 0; i < headDim; i++) vec.push(sums[idx * headDim + i] / count);
      means[headNames[idx]] = vec;
    }
    return { means, positions: count };
  }

  // Sweep over the same 30 samples as mean_ablation_sweep.ts.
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

  const prefixes: number[][] = [];
  const posList: number[] = [];
  const baselines: Float32Array[] = [];
  for (const prompt of SWEEP_PROMPTS) {
    const seq = [1, ...tokenizer.encode(prompt)];
    const positions = [...new Set([0, Math.floor(seq.length / 2), seq.length - 1])];
    for (const pos of positions) {
      const prefix = seq.slice(0, pos + 1);
      prefixes.push(prefix);
      posList.push(pos);
      const bufs = createRunBuffers(config);
      let logits = forward(prefix[0], 0, config, weights, bufs, new HookRegistry());
      for (let p = 1; p <= pos; p++) logits = forward(prefix[p], p, config, weights, bufs, new HookRegistry());
      baselines.push(Float32Array.from(slice(logits, config.vocabSize)));
    }
  }

  function runSweep(meansDict: Record<string, number[]>, label: string) {
    const t0 = performance.now();
    const meanTensors = new Map<string, Tensor>();
    for (const [k, v] of Object.entries(meansDict)) meanTensors.set(k, Tensor.fromArray(v));
    const l2Matrix: number[][] = [];
    const headL2sNonBos: number[][] = Array.from({ length: totalHeads }, () => []);
    const headL2s: number[][] = Array.from({ length: totalHeads }, () => []);

    for (let s = 0; s < prefixes.length; s++) {
      const prefix = prefixes[s];
      const pos = posList[s];
      const baseline = baselines[s];
      const row: number[] = [];
      for (let l = 0; l < config.nLayers; l++) {
        for (let h = 0; h < config.nHeads; h++) {
          const hIdx = l * config.nHeads + h;
          const abuf = createRunBuffers(config);
          const ahooks = new HookRegistry();
          meanAblateHead(ahooks, l, h, meanTensors.get(`L${l}:H${h}`)!, config.nHeads, config.dim);
          let lg = forward(prefix[0], 0, config, weights, abuf, ahooks);
          for (let p = 1; p <= pos; p++) lg = forward(prefix[p], p, config, weights, abuf, ahooks);
          const d = l2Diff(baseline, slice(lg, config.vocabSize));
          row.push(d);
          headL2s[hIdx].push(d);
          if (pos > 0) headL2sNonBos[hIdx].push(d);
        }
      }
      l2Matrix.push(row);
    }
    const meansNonBos = headL2sNonBos.map(mean);
    // Rank order (1 = highest impact)
    const order = meansNonBos.map((v, i) => ({ v, i })).sort((a, b) => b.v - a.v);
    const ranks = new Array(totalHeads).fill(0);
    order.forEach((o, r) => {
      ranks[o.i] = r + 1;
    });
    console.log(`  sweep "${label}": ${((performance.now() - t0) / 1000).toFixed(0)}s`);
    return { l2Matrix, meansNonBos, ranks, headL2s, headL2sNonBos };
  }

  // ---- Check 1: mean-norm vs rank drop ------------------------------------
  const fullMeans: Record<string, number[]> = results.meansWithBos;
  const meanNorms: Record<string, number> = {};
  for (const name of headNames) {
    const v = fullMeans[name];
    meanNorms[name] = Math.sqrt(v.reduce((s, x) => s + x * x, 0));
  }

  const zeroSummaries: any[] = results.zeroAblation.heads; // sorted by non-BOS impact
  const meanSummaries: any[] = results.meanAblationWithBos.heads;
  const zeroRank = new Map<string, number>(zeroSummaries.map((h: any) => [h.head, h.rankNonBos]));
  const meanRank = new Map<string, number>(meanSummaries.map((h: any) => [h.head, h.rankNonBos]));

  const normsArr = headNames.map((n) => meanNorms[n]);
  const dropsArr = headNames.map((n) => zeroRank.get(n)! - meanRank.get(n)!);
  const rhoMechanism = spearman(normsArr, dropsArr);

  // ---- Check 2: corpus sensitivity -----------------------------------------
  const rng = mulberry32(42);
  const idxs = refPrompts.map((_, i) => i);
  for (let i = idxs.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [idxs[i], idxs[j]] = [idxs[j], idxs[i]];
  }
  const halfAIdx = idxs.slice(0, 16).sort((a, b) => a - b);
  const halfBIdx = idxs.slice(16).sort((a, b) => a - b);
  const halfA = halfAIdx.map((i) => refPrompts[i]);
  const halfB = halfBIdx.map((i) => refPrompts[i]);

  console.log('Computing half-corpus means and re-running sweep...');
  const meansA = computeMeans(halfA);
  const meansB = computeMeans(halfB);
  const sweepA = runSweep(meansA.means, 'half A');
  const sweepB = runSweep(meansB.means, 'half B');

  const rhoAB = spearman(sweepA.ranks, sweepB.ranks);
  const rhoAFull = spearman(sweepA.ranks, meanSummariesSortedRanks(meanSummaries, headNames));
  const rhoBFull = spearman(sweepB.ranks, meanSummariesSortedRanks(meanSummaries, headNames));

  function meanSummariesSortedRanks(summaries: any[], names: string[]): number[] {
    const m = new Map<string, number>(summaries.map((h: any) => [h.head, h.rankNonBos]));
    return names.map((n) => m.get(n)!);
  }

  // ---- Check 3: full rank table ---------------------------------------------
  const rankTable = headNames.map((name, i) => ({
    head: name,
    zeroRankNonBos: zeroRank.get(name)!,
    meanRankWithBosNonBos: meanRank.get(name)!,
    rankDrop: zeroRank.get(name)! - meanRank.get(name)!,
    meanNorm: meanNorms[name],
    meanRankHalfANonBos: sweepA.ranks[i],
    meanRankHalfBNonBos: sweepB.ranks[i],
  }));

  // ---- Report ----------------------------------------------------------------
  console.log('\n=== Check 1: mechanism — mean-norm vs rank drop ===');
  console.log(`Spearman(mean-norm, zero-rank minus mean-rank) over 36 heads: rho = ${rhoMechanism.toFixed(4)}`);
  console.log(`L0:H5 mean-vector norm: ${meanNorms['L0:H5'].toFixed(4)}`);
  const topNorms = [...Object.entries(meanNorms)].sort((a, b) => b[1] - a[1]).slice(0, 5);
  console.log('Largest norms: ' + topNorms.map(([n, v]) => `${n}=${v.toFixed(2)}`).join(', '));

  console.log('\n=== Check 2: corpus sensitivity ===');
  console.log(`Split: mulberry32(seed=42) Fisher-Yates shuffle of 32 prompts; half A = first 16, half B = last 16`);
  console.log(`  A positions: ${meansA.positions}, B positions: ${meansB.positions}`);
  console.log(`Spearman(half A ranks, half B ranks):  rho = ${rhoAB.toFixed(4)}`);
  console.log(`Spearman(half A ranks, full-corpus):   rho = ${rhoAFull.toFixed(4)}`);
  console.log(`Spearman(half B ranks, full-corpus):   rho = ${rhoBFull.toFixed(4)}`);

  console.log('\n=== Check 3: rank table (sorted by rank drop) ===');
  const sortedTable = [...rankTable].sort((a, b) => b.rankDrop - a.rankDrop);
  console.log('Head   | zero rank | mean rank | drop | mean-norm | halfA rank | halfB rank');
  for (const r of sortedTable) {
    console.log(
      `${r.head.padEnd(6)} | ${String(r.zeroRankNonBos).padStart(9)} | ${String(r.meanRankWithBosNonBos).padStart(9)} | ` +
        `${String(r.rankDrop).padStart(4)} | ${r.meanNorm.toFixed(2).padStart(9)} | ${String(r.meanRankHalfANonBos).padStart(10)} | ${String(r.meanRankHalfBNonBos).padStart(10)}`
    );
  }

  // ---- Persist back into the results JSON ------------------------------------
  results.meanNorms = meanNorms;
  results.mechanismCheck = {
    description:
      'Spearman correlation between each head\u2019s mean-vector L2 norm and its rank drop (zeroRankNonBos minus meanRankNonBos) across all 36 heads. Positive rankDrop = head climbed (ranked more impactful) under mean ablation; negative = fell.',
    spearmanRho: rhoMechanism,
    l0h5MeanNorm: meanNorms['L0:H5'],
  };
  results.corpusSensitivity = {
    splitMethod:
      'mulberry32(seed=42) Fisher-Yates shuffle of the 32 reference prompts; half A = first 16 of shuffled order, half B = last 16. Means computed with position 0 included (same variant as meansWithBos).',
    seed: 42,
    halfA: { indices: halfAIdx, prompts: halfA, positions: meansA.positions },
    halfB: { indices: halfBIdx, prompts: halfB, positions: meansB.positions },
    spearmanHalfAvsHalfB: rhoAB,
    spearmanHalfAvsFull: rhoAFull,
    spearmanHalfBvsFull: rhoBFull,
    meansHalfA: meansA.means,
    meansHalfB: meansB.means,
    l2MatrixHalfA: sweepA.l2Matrix,
    l2MatrixHalfB: sweepB.l2Matrix,
    meansNonBosHalfA: sweepA.meansNonBos,
    meansNonBosHalfB: sweepB.meansNonBos,
    ranksHalfA: sweepA.ranks,
    ranksHalfB: sweepB.ranks,
  };
  results.rankTable = rankTable;

  fs.writeFileSync(resultsPath, JSON.stringify(results, null, 2));
  console.log(`\nUpdated ${resultsPath} (${(fs.statSync(resultsPath).size / 1024).toFixed(0)} KB)`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
