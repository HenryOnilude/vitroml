/**
 * Verifies the engine's mean-ablated logits against the NumPy reference
 * fixture (verification/fixtures/mean_ablation_check.json) using the exact
 * mean vectors from scripts/mean_ablation_sweep_results.json.
 *
 * Same tolerance as tests/interventions_reference.test.ts: 5e-5 absolute on
 * logits, exact argmax match, plus a looser aggregate bound on delta-L2.
 *
 * Usage: npx tsx scripts/verify_mean_ablation_check.ts
 */
import fs from 'node:fs';
import path from 'node:path';
import { parseCheckpoint } from '../src/engine/loader';
import { forward, createRunBuffers } from '../src/engine/forward';
import { HookRegistry } from '../src/engine/hooks';
import { meanAblateHead } from '../src/engine/interventions';
import { Tensor } from '../src/engine/tensor';

const LOGIT_TOL = 5e-5;
const L2_TOL = 5e-3;

interface CheckCase {
  prompt: string;
  tokens: number[];
  pos: number;
  layer: number;
  head: number;
  delta_l2: number;
  argmax: number;
  top10: { id: number; logit: number }[];
  sampled: { id: number; logit: number }[];
}

const fixture: { cases: CheckCase[] } = JSON.parse(
  fs.readFileSync('verification/fixtures/mean_ablation_check.json', 'utf8')
);
const results = JSON.parse(fs.readFileSync('scripts/mean_ablation_sweep_results.json', 'utf8'));

const pick = (name: string) => {
  const cached = path.join(process.cwd(), '.cache', name);
  return fs.existsSync(cached) ? cached : path.join(process.cwd(), 'public/models', name);
};
const read = (p: string) => {
  const b = fs.readFileSync(p);
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer;
};
const { config, weights } = parseCheckpoint(read(pick('stories15M.bin')));

function runToPos(tokens: number[], pos: number, hooks: HookRegistry) {
  const bufs = createRunBuffers(config);
  let logits = forward(tokens[0], 0, config, weights, bufs, hooks);
  for (let p = 1; p <= pos; p++) logits = forward(tokens[p], p, config, weights, bufs, hooks);
  return logits;
}

function l2Diff(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let ss = 0;
  for (let i = 0; i < a.length; i++) {
    const d = b[i] - a[i];
    ss += d * d;
  }
  return Math.sqrt(ss);
}

let maxLogitDiff = 0;
let maxL2Diff = 0;
let argmaxMismatches = 0;
let failures = 0;

for (const c of fixture.cases) {
  const meanVec = Tensor.fromArray(results.meansWithBos[`L${c.layer}:H${c.head}`]);
  const hooks = new HookRegistry();
  meanAblateHead(hooks, c.layer, c.head, meanVec, config.nHeads, config.dim);
  const ablated = runToPos(c.tokens, c.pos, hooks);

  // baseline (clean)
  const baseline = runToPos(c.tokens, c.pos, new HookRegistry());

  const data = ablated.data;
  const off = ablated.offset;
  let am = 0;
  for (let j = 1; j < config.vocabSize; j++) {
    if (data[off + j] > data[off + am]) am = j;
  }
  if (am !== c.argmax) {
    argmaxMismatches++;
    failures++;
    console.error(`ARGMAX MISMATCH ${c.prompt} pos=${c.pos} L${c.layer}:H${c.head}: engine=${am} ref=${c.argmax}`);
  }

  for (const r of [...c.top10, ...c.sampled]) {
    const d = Math.abs(data[off + r.id] - r.logit);
    if (d > maxLogitDiff) maxLogitDiff = d;
    if (d >= LOGIT_TOL) {
      failures++;
      console.error(`LOGIT DIFF ${c.prompt} pos=${c.pos} L${c.layer}:H${c.head} id=${r.id}: ${d.toExponential(3)}`);
    }
  }

  const engL2 = l2Diff(
    Array.from(baseline.data.subarray(baseline.offset, baseline.offset + config.vocabSize)),
    Array.from(ablated.data.subarray(ablated.offset, ablated.offset + config.vocabSize))
  );
  const l2d = Math.abs(engL2 - c.delta_l2);
  if (l2d > maxL2Diff) maxL2Diff = l2d;
  if (l2d >= L2_TOL) {
    failures++;
    console.error(`L2 DIFF ${c.prompt} pos=${c.pos} L${c.layer}:H${c.head}: ${l2d.toExponential(3)}`);
  }
}

console.log(
  `\n${fixture.cases.length} cases | argmax mismatches: ${argmaxMismatches} | ` +
  `max logit diff: ${maxLogitDiff.toExponential(3)} (tol ${LOGIT_TOL}) | ` +
  `max delta-L2 diff: ${maxL2Diff.toExponential(3)} (tol ${L2_TOL}) | ` +
  `${failures === 0 ? 'ALL PASS' : failures + ' FAILURES'}`
);
process.exit(failures === 0 ? 0 : 1);
