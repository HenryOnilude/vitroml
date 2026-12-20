/**
 * Per-sample ablation impact matrix: zero-ablates every attention head at the
 * same 30 samples as ablation_sweep.ts (10 prompts x {0, mid, last}) and stores
 * each sample's full 36-head delta-L2 row, instead of only the aggregates.
 *
 * Also injects `nonBosSampleWinners` into scripts/ablation_sweep_results.json:
 * for each pos>0 sample, the head with the largest delta-L2.
 *
 * Usage: npx tsx scripts/per_sample_impacts.ts
 * Output: scripts/per_sample_impacts.json + updated ablation_sweep_results.json
 */
import fs from 'node:fs';
import path from 'node:path';
import { parseCheckpoint } from '../src/engine/loader';
import { parseTokenizer } from '../src/engine/tokenizer';
import { forward, createRunBuffers } from '../src/engine/forward';
import { HookRegistry } from '../src/engine/hooks';
import { zeroAblateHead } from '../src/engine/interventions';

const PROMPTS = [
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

const headIdx = (l: number, h: number, nHeads: number) => l * nHeads + h;
const headName = (i: number, nHeads: number) => `L${Math.floor(i / nHeads)}:H${i % nHeads}`;

function l2Diff(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let ss = 0;
  for (let i = 0; i < a.length; i++) {
    const d = b[i] - a[i];
    ss += d * d;
  }
  return Math.sqrt(ss);
}

function seqLogits(
  prefix: number[],
  pos: number,
  config: any,
  weights: any,
  hooks: HookRegistry
): Float32Array {
  const bufs = createRunBuffers(config);
  let logits = forward(prefix[0], 0, config, weights, bufs, hooks);
  for (let p = 1; p <= pos; p++) logits = forward(prefix[p], p, config, weights, bufs, hooks);
  return logits.data.slice(logits.offset, logits.offset + config.vocabSize);
}

function main() {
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
  const nHeads = config.nLayers * config.nHeads;

  const samples: { prompt: string; pos: number }[] = [];
  const l2: number[][] = [];

  for (const prompt of PROMPTS) {
    const seq = [1, ...tokenizer.encode(prompt)];
    const positions = [...new Set([0, Math.floor(seq.length / 2), seq.length - 1])];
    for (const pos of positions) {
      const prefix = seq.slice(0, pos + 1);
      const baseline = seqLogits(prefix, pos, config, weights, new HookRegistry());
      const row: number[] = [];
      for (let l = 0; l < config.nLayers; l++) {
        for (let h = 0; h < config.nHeads; h++) {
          const ahooks = new HookRegistry();
          zeroAblateHead(ahooks, l, h, config.nHeads, config.dim);
          const ablated = seqLogits(prefix, pos, config, weights, ahooks);
          row.push(l2Diff(baseline, ablated));
        }
      }
      samples.push({ prompt, pos });
      l2.push(row);
      const best = row.indexOf(Math.max(...row));
      console.log(
        `[${samples.length}/30] "${prompt}" pos=${pos} -> top ${headName(best, config.nHeads)} ${row[best].toFixed(1)}`
      );
    }
  }

  const outPath = path.join(process.cwd(), 'scripts/per_sample_impacts.json');
  fs.writeFileSync(
    outPath,
    JSON.stringify(
      {
        generator: 'scripts/per_sample_impacts.ts',
        samples,
        headOrder: Array.from({ length: nHeads }, (_, i) => headName(i, config.nHeads)),
        l2,
      },
      null,
      2
    )
  );

  const sweepPath = path.join(process.cwd(), 'scripts/ablation_sweep_results.json');
  const sweep = JSON.parse(fs.readFileSync(sweepPath, 'utf8'));
  sweep.nonBosSampleWinners = samples
    .map((s, i) => ({ ...s, i }))
    .filter((s) => s.pos > 0)
    .map((s) => {
      const row = l2[s.i];
      const best = row.indexOf(Math.max(...row));
      return {
        prompt: s.prompt,
        pos: s.pos,
        winner: headName(best, config.nHeads),
        winnerL2: row[best],
      };
    });
  fs.writeFileSync(sweepPath, JSON.stringify(sweep, null, 2));
  console.log(`wrote ${outPath} and updated ${sweepPath}`);
}

main();
