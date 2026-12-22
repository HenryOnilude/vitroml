/**
 * Mean ablation sweep: measures impact of mean-ablating every attention head
 * across the same 10 prompts x 3 positions (30 samples) as scripts/ablation_sweep.ts,
 * using reference means computed over 32 independent story prompts (scripts/reference_prompts.json).
 *
 * Means are computed two ways:
 *   1. With position 0 included (all tokens)
 *   2. With position 0 excluded (tokens at pos > 0)
 *
 * Compares rankings against zero-ablation (scripts/ablation_sweep_results.json).
 *
 * Usage: npx tsx scripts/mean_ablation_sweep.ts
 * Output: scripts/mean_ablation_sweep_results.json + console summary
 */

import fs from 'node:fs';
import path from 'node:path';
import { parseCheckpoint } from '../src/engine/loader';
import { parseTokenizer } from '../src/engine/tokenizer';
import { forward, createRunBuffers } from '../src/engine/forward';
import { HookRegistry } from '../src/engine/hooks';
import { meanAblateHead } from '../src/engine/interventions';
import { Tensor } from '../src/engine/tensor';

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

interface SamplePoint {
  prompt: string;
  pos: number;
  tokenPiece: string;
  isNonBos: boolean;
}

interface HeadSummary {
  head: string;
  layer: number;
  headIdx: number;
  meanL2: number;
  stdL2: number;
  meanL2NonBos: number;
  stdL2NonBos: number;
  rankNonBos: number;
  rankAll: number;
}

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

function spearmanRankCorrelation(ranksA: number[], ranksB: number[]): number {
  const n = ranksA.length;
  const meanA = mean(ranksA);
  const meanB = mean(ranksB);
  let cov = 0;
  let varA = 0;
  let varB = 0;
  for (let i = 0; i < n; i++) {
    const da = ranksA[i] - meanA;
    const db = ranksB[i] - meanB;
    cov += da * db;
    varA += da * da;
    varB += db * db;
  }
  return cov / (Math.sqrt(varA) * Math.sqrt(varB));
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
  console.log(`Model: d=${config.dim} L=${config.nLayers} H=${config.nHeads} vocab=${config.vocabSize}`);

  const headDim = Math.floor(config.dim / config.nHeads);
  const totalHeads = config.nLayers * config.nHeads;
  const headNames: string[] = [];
  for (let l = 0; l < config.nLayers; l++) {
    for (let h = 0; h < config.nHeads; h++) {
      headNames.push(`L${l}:H${h}`);
    }
  }

  // 1. Reference prompts: compute clean head output means
  const refPromptsPath = path.join(process.cwd(), 'scripts/reference_prompts.json');
  const refPrompts: string[] = JSON.parse(fs.readFileSync(refPromptsPath, 'utf8'));
  console.log(`Computing reference means over ${refPrompts.length} reference prompts...`);

  const sumWithBos = new Float64Array(totalHeads * headDim);
  const sumNoBos = new Float64Array(totalHeads * headDim);
  let countWithBos = 0;
  let countNoBos = 0;

  for (const prompt of refPrompts) {
    const seq = [1, ...tokenizer.encode(prompt)];
    const bufs = createRunBuffers(config);
    const hooks = new HookRegistry();
    for (let l = 0; l < config.nLayers; l++) {
      hooks.register(`layer.${l}.attn.head_out`, (t, ctx) => {
        const pos = ctx.position;
        for (let h = 0; h < config.nHeads; h++) {
          const tOff = t.offset + h * headDim;
          const sOff = (l * config.nHeads + h) * headDim;
          for (let i = 0; i < headDim; i++) {
            const val = t.data[tOff + i];
            sumWithBos[sOff + i] += val;
            if (pos > 0) {
              sumNoBos[sOff + i] += val;
            }
          }
        }
      });
    }
    for (let p = 0; p < seq.length; p++) {
      forward(seq[p], p, config, weights, bufs, hooks);
    }
    countWithBos += seq.length;
    countNoBos += seq.length - 1;
  }

  console.log(`Reference token positions: ${countWithBos} total (including pos 0), ${countNoBos} non-start (pos > 0)`);

  const meansWithBos: Record<string, number[]> = {};
  const meansNoBos: Record<string, number[]> = {};

  for (let l = 0; l < config.nLayers; l++) {
    for (let h = 0; h < config.nHeads; h++) {
      const idx = l * config.nHeads + h;
      const sOff = idx * headDim;
      const vecWith: number[] = [];
      const vecNo: number[] = [];
      for (let i = 0; i < headDim; i++) {
        vecWith.push(sumWithBos[sOff + i] / countWithBos);
        vecNo.push(sumNoBos[sOff + i] / countNoBos);
      }
      meansWithBos[`L${l}:H${h}`] = vecWith;
      meansNoBos[`L${l}:H${h}`] = vecNo;
    }
  }

  // 2. Prepare the 30 sweep sample points and clean baselines
  const samples: SamplePoint[] = [];
  const baselines: Float32Array[] = [];
  const prefixes: number[][] = [];

  for (const prompt of SWEEP_PROMPTS) {
    const seq = [1, ...tokenizer.encode(prompt)];
    const positions = [...new Set([0, Math.floor(seq.length / 2), seq.length - 1])];
    for (const pos of positions) {
      const prefix = seq.slice(0, pos + 1);
      prefixes.push(prefix);
      samples.push({
        prompt,
        pos,
        tokenPiece: tokenizer.decode(prefix[pos - 1] ?? 1, prefix[pos]),
        isNonBos: pos > 0,
      });

      const bufs = createRunBuffers(config);
      let logits = forward(prefix[0], 0, config, weights, bufs, new HookRegistry());
      for (let p = 1; p <= pos; p++) {
        logits = forward(prefix[p], p, config, weights, bufs, new HookRegistry());
      }
      baselines.push(Float32Array.from(slice(logits, config.vocabSize)));
    }
  }

  console.log(`Prepared ${samples.length} sweep samples (${samples.filter((s) => s.isNonBos).length} non-BOS)`);

  // Helper to run sweep with a given mean dictionary
  function runSweep(meansDict: Record<string, number[]>, label: string) {
    console.log(`Running sweep: ${label}...`);
    const t0 = performance.now();
    // l2Matrix: (30 samples, 36 heads)
    const l2Matrix: number[][] = [];
    // Per-head collections
    const headL2s: number[][] = Array.from({ length: totalHeads }, () => []);
    const headL2sNonBos: number[][] = Array.from({ length: totalHeads }, () => []);

    // Pre-create Tensors for each mean vector
    const meanTensors = new Map<string, Tensor>();
    for (const [k, v] of Object.entries(meansDict)) {
      meanTensors.set(k, Tensor.fromArray(v));
    }

    for (let s = 0; s < samples.length; s++) {
      const prefix = prefixes[s];
      const pos = samples[s].pos;
      const isNonBos = samples[s].isNonBos;
      const baseline = baselines[s];
      const row: number[] = [];

      for (let l = 0; l < config.nLayers; l++) {
        for (let h = 0; h < config.nHeads; h++) {
          const hIdx = l * config.nHeads + h;
          const abuf = createRunBuffers(config);
          const ahooks = new HookRegistry();
          const mTensor = meanTensors.get(`L${l}:H${h}`)!;
          meanAblateHead(ahooks, l, h, mTensor, config.nHeads, config.dim);

          let l2logits = forward(prefix[0], 0, config, weights, abuf, ahooks);
          for (let p = 1; p <= pos; p++) {
            l2logits = forward(prefix[p], p, config, weights, abuf, ahooks);
          }
          const d = l2Diff(baseline, slice(l2logits, config.vocabSize));
          row.push(d);
          headL2s[hIdx].push(d);
          if (isNonBos) {
            headL2sNonBos[hIdx].push(d);
          }
        }
      }
      l2Matrix.push(row);
    }

    const elapsed = ((performance.now() - t0) / 1000).toFixed(1);
    console.log(`Sweep ${label} finished in ${elapsed}s`);

    // Summarize heads
    const summaries: HeadSummary[] = headNames.map((name, idx) => {
      const l = Math.floor(idx / config.nHeads);
      const h = idx % config.nHeads;
      return {
        head: name,
        layer: l,
        headIdx: h,
        meanL2: mean(headL2s[idx]),
        stdL2: std(headL2s[idx]),
        meanL2NonBos: mean(headL2sNonBos[idx]),
        stdL2NonBos: std(headL2sNonBos[idx]),
        rankNonBos: 0,
        rankAll: 0,
      };
    });

    // Assign ranks (1 = highest impact)
    const sortedByNonBos = [...summaries].sort((a, b) => b.meanL2NonBos - a.meanL2NonBos);
    sortedByNonBos.forEach((item, r) => {
      item.rankNonBos = r + 1;
    });

    const sortedByAll = [...summaries].sort((a, b) => b.meanL2 - a.meanL2);
    sortedByAll.forEach((item, r) => {
      item.rankAll = r + 1;
    });

    return { l2Matrix, summaries };
  }

  // 3. Run sweep for both mean methods
  const resWithBos = runSweep(meansWithBos, 'mean ablation (with pos 0 included)');
  const resNoBos = runSweep(meansNoBos, 'mean ablation (with pos 0 excluded)');

  // 4. Load zero-ablation results
  const zeroResultsPath = path.join(process.cwd(), 'scripts/ablation_sweep_results.json');
  const zeroResults = JSON.parse(fs.readFileSync(zeroResultsPath, 'utf8'));

  const zeroSummaries: HeadSummary[] = zeroResults.heads.map((zh: any) => ({
    head: zh.head,
    layer: zh.layer,
    headIdx: zh.idx % config.nHeads,
    meanL2: zh.meanL2,
    stdL2: zh.stdL2,
    meanL2NonBos: zh.meanL2NonBos,
    stdL2NonBos: zh.stdL2NonBos,
    rankNonBos: 0,
    rankAll: 0,
  }));

  const zeroSortedByNonBos = [...zeroSummaries].sort((a, b) => b.meanL2NonBos - a.meanL2NonBos);
  zeroSortedByNonBos.forEach((item, r) => {
    item.rankNonBos = r + 1;
  });
  const zeroSortedByAll = [...zeroSummaries].sort((a, b) => b.meanL2 - a.meanL2);
  zeroSortedByAll.forEach((item, r) => {
    item.rankAll = r + 1;
  });

  // Create lookup maps by head name
  const zeroMap = new Map<string, HeadSummary>(zeroSummaries.map((h) => [h.head, h]));
  const withBosMap = new Map<string, HeadSummary>(resWithBos.summaries.map((h) => [h.head, h]));
  const noBosMap = new Map<string, HeadSummary>(resNoBos.summaries.map((h) => [h.head, h]));

  // 5. Compare rankings
  const zeroRanksNonBos = headNames.map((name) => zeroMap.get(name)!.rankNonBos);
  const withBosRanksNonBos = headNames.map((name) => withBosMap.get(name)!.rankNonBos);
  const noBosRanksNonBos = headNames.map((name) => noBosMap.get(name)!.rankNonBos);

  const rhoZeroVsWithBos = spearmanRankCorrelation(zeroRanksNonBos, withBosRanksNonBos);
  const rhoZeroVsNoBos = spearmanRankCorrelation(zeroRanksNonBos, noBosRanksNonBos);
  const rhoWithBosVsNoBos = spearmanRankCorrelation(withBosRanksNonBos, noBosRanksNonBos);

  const top5Zero = zeroSortedByNonBos.slice(0, 5).map((h) => h.head);
  const top5WithBos = [...resWithBos.summaries].sort((a, b) => a.rankNonBos - b.rankNonBos).slice(0, 5).map((h) => h.head);
  const top5NoBos = [...resNoBos.summaries].sort((a, b) => a.rankNonBos - b.rankNonBos).slice(0, 5).map((h) => h.head);

  const overlapZeroVsWithBos = top5Zero.filter((h) => top5WithBos.includes(h));
  const overlapZeroVsNoBos = top5Zero.filter((h) => top5NoBos.includes(h));

  const bottom3Zero = zeroSortedByNonBos.slice(-3).map((h) => h.head);
  const bottom3WithBos = [...resWithBos.summaries].sort((a, b) => a.rankNonBos - b.rankNonBos).slice(-3).map((h) => h.head);
  const bottom3NoBos = [...resNoBos.summaries].sort((a, b) => a.rankNonBos - b.rankNonBos).slice(-3).map((h) => h.head);

  const keyHeads = ['L5:H4', 'L0:H5', 'L0:H0'];
  const keyHeadStats = keyHeads.map((name) => ({
    head: name,
    zero: {
      meanL2NonBos: zeroMap.get(name)!.meanL2NonBos,
      rankNonBos: zeroMap.get(name)!.rankNonBos,
    },
    meanWithBos: {
      meanL2NonBos: withBosMap.get(name)!.meanL2NonBos,
      rankNonBos: withBosMap.get(name)!.rankNonBos,
    },
    meanNoBos: {
      meanL2NonBos: noBosMap.get(name)!.meanL2NonBos,
      rankNonBos: noBosMap.get(name)!.rankNonBos,
    },
  }));

  // Identify biggest movers (|rank change|)
  const moversWithBos = headNames.map((name) => {
    const zr = zeroMap.get(name)!.rankNonBos;
    const mr = withBosMap.get(name)!.rankNonBos;
    return { head: name, zeroRank: zr, meanRank: mr, diff: mr - zr, absDiff: Math.abs(mr - zr) };
  }).sort((a, b) => b.absDiff - a.absDiff);

  const moversNoBos = headNames.map((name) => {
    const zr = zeroMap.get(name)!.rankNonBos;
    const mr = noBosMap.get(name)!.rankNonBos;
    return { head: name, zeroRank: zr, meanRank: mr, diff: mr - zr, absDiff: Math.abs(mr - zr) };
  }).sort((a, b) => b.absDiff - a.absDiff);

  // Print Report
  console.log('\n========================================================================');
  console.log('       MEAN ABLATION vs ZERO ABLATION HEAD IMPORTANCE COMPARISON        ');
  console.log('========================================================================\n');

  console.log('--- Summary Metrics ---');
  console.log(`Spearman rank correlation (non-BOS):`);
  console.log(`  Zero vs Mean (with BOS):    rho = ${rhoZeroVsWithBos.toFixed(4)}`);
  console.log(`  Zero vs Mean (no BOS):      rho = ${rhoZeroVsNoBos.toFixed(4)}`);
  console.log(`  Mean (with BOS) vs (no BOS): rho = ${rhoWithBosVsNoBos.toFixed(4)}`);
  console.log('');
  console.log(`Top-5 Heads:`);
  console.log(`  Zero ablation:         [${top5Zero.join(', ')}]`);
  console.log(`  Mean (with BOS):       [${top5WithBos.join(', ')}] -> overlap: ${overlapZeroVsWithBos.length}/5 (${overlapZeroVsWithBos.join(', ')})`);
  console.log(`  Mean (no BOS):         [${top5NoBos.join(', ')}] -> overlap: ${overlapZeroVsNoBos.length}/5 (${overlapZeroVsNoBos.join(', ')})`);
  console.log('');
  console.log(`Bottom-3 Heads:`);
  console.log(`  Zero ablation:         [${bottom3Zero.join(', ')}]`);
  console.log(`  Mean (with BOS):       [${bottom3WithBos.join(', ')}]`);
  console.log(`  Mean (no BOS):         [${bottom3NoBos.join(', ')}]`);
  console.log('');
  console.log('Key Heads:');
  for (const kh of keyHeadStats) {
    console.log(
      `  ${kh.head.padEnd(6)} | Zero: rank ${String(kh.zero.rankNonBos).padStart(2)} (L2=${kh.zero.meanL2NonBos.toFixed(1)}) | ` +
      `Mean+BOS: rank ${String(kh.meanWithBos.rankNonBos).padStart(2)} (L2=${kh.meanWithBos.meanL2NonBos.toFixed(1)}) | ` +
      `Mean-BOS: rank ${String(kh.meanNoBos.rankNonBos).padStart(2)} (L2=${kh.meanNoBos.meanL2NonBos.toFixed(1)})`
    );
  }
  console.log('');
  console.log('Top 5 biggest rank movers (Zero vs Mean with BOS):');
  for (const m of moversWithBos.slice(0, 5)) {
    const dir = m.diff < 0 ? `climbed ${-m.diff} spots` : `dropped ${m.diff} spots`;
    console.log(`  ${m.head}: rank ${m.zeroRank} -> rank ${m.meanRank} (${dir})`);
  }
  console.log('');
  console.log('Top 5 biggest rank movers (Zero vs Mean no BOS):');
  for (const m of moversNoBos.slice(0, 5)) {
    const dir = m.diff < 0 ? `climbed ${-m.diff} spots` : `dropped ${m.diff} spots`;
    console.log(`  ${m.head}: rank ${m.zeroRank} -> rank ${m.meanRank} (${dir})`);
  }

  // Side-by-side Table of all 36 heads
  console.log('\n--- Complete Table: All 36 Heads (ranked by Zero Ablation non-BOS mean) ---');
  console.log('Head   | Zero Rank | Zero NonBOS | Mean+BOS Rank | Mean+BOS NonBOS | Mean-BOS Rank | Mean-BOS NonBOS');
  console.log('-------+-----------+-------------+---------------+-----------------+---------------+----------------');
  for (const zh of zeroSortedByNonBos) {
    const name = zh.head;
    const wb = withBosMap.get(name)!;
    const nb = noBosMap.get(name)!;
    console.log(
      `${name.padEnd(6)} | ` +
      `${String(zh.rankNonBos).padStart(9)} | ` +
      `${zh.meanL2NonBos.toFixed(1).padStart(11)} | ` +
      `${String(wb.rankNonBos).padStart(13)} | ` +
      `${wb.meanL2NonBos.toFixed(1).padStart(15)} | ` +
      `${String(nb.rankNonBos).padStart(13)} | ` +
      `${nb.meanL2NonBos.toFixed(1).padStart(14)}`
    );
  }

  // 6. Save results JSON
  const outPath = path.join(process.cwd(), 'scripts/mean_ablation_sweep_results.json');
  const fullOutput = {
    generator: 'scripts/mean_ablation_sweep.ts',
    referencePromptsCount: refPrompts.length,
    referenceTokensCountWithBos: countWithBos,
    referenceTokensCountNoBos: countNoBos,
    meansWithBos,
    meansNoBos,
    samples,
    headOrder: headNames,
    zeroAblation: {
      heads: zeroSortedByNonBos,
    },
    meanAblationWithBos: {
      heads: [...resWithBos.summaries].sort((a, b) => a.rankNonBos - b.rankNonBos),
      l2Matrix: resWithBos.l2Matrix,
    },
    meanAblationNoBos: {
      heads: [...resNoBos.summaries].sort((a, b) => a.rankNonBos - b.rankNonBos),
      l2Matrix: resNoBos.l2Matrix,
    },
    comparison: {
      spearmanRhoNonBos: {
        zeroVsMeanWithBos: rhoZeroVsWithBos,
        zeroVsMeanNoBos: rhoZeroVsNoBos,
        meanWithBosVsMeanNoBos: rhoWithBosVsNoBos,
      },
      top5: {
        zero: top5Zero,
        meanWithBos: top5WithBos,
        meanNoBos: top5NoBos,
        overlapZeroVsWithBos,
        overlapZeroVsNoBos,
      },
      bottom3: {
        zero: bottom3Zero,
        meanWithBos: bottom3WithBos,
        meanNoBos: bottom3NoBos,
      },
      keyHeads: keyHeadStats,
      moversWithBos: moversWithBos,
      moversNoBos: moversNoBos,
    },
  };

  fs.writeFileSync(outPath, JSON.stringify(fullOutput, null, 2));
  console.log(`\nSaved raw results to ${outPath} (${(fs.statSync(outPath).size / 1024).toFixed(1)} KB)`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
