import { describe, it, expect, afterAll } from 'vitest';
import fs from 'node:fs';
import path from 'node:path';
import { parseCheckpoint } from '../src/engine/loader';
import { forward, createRunBuffers } from '../src/engine/forward';
import { HookRegistry } from '../src/engine/hooks';
import { Tensor } from '../src/engine/tensor';
import {
  zeroAblateHead,
  meanAblateHead,
  patchActivation,
  addSteeringVector,
} from '../src/engine/interventions';

// Checks the engine against verification/fixtures/interventions_reference.json,
// produced by verification/generate_fixtures.py: an independent NumPy
// reimplementation of the llama2.c forward pass (not ported from this engine).
// See verification/README.md for the hook conventions tested here.
//
// Mean ablation and steering are exercised "given a supplied mean/vector":
// the fixture carries the exact mean vector / steering vector the Python
// reference injected, and the test verifies the engine applies it identically.
// Where the mean or vector comes from is not what is being tested.

const TOLERANCE = 5e-5; // same bound as the run.c golden fixture

interface RefEntry {
  id: number;
  logit: number;
}
interface RefSummary {
  argmax: number;
  top10: RefEntry[];
  sampled: RefEntry[];
}
interface BaselineCase extends RefSummary {
  prompt_idx: number;
  pos: number;
}
interface HeadCase extends RefSummary {
  prompt_idx: number;
  layer: number;
  head: number;
  pos: number;
}
interface PatchCase extends RefSummary {
  target_prompt_idx: number;
  source_prompt_idx: number;
  layer: number;
  hook: string;
  pos: number;
  source_vec: number[];
}
interface SteerCase extends RefSummary {
  prompt_idx: number;
  spec_key: string;
  layer: number;
  point: string;
  alpha: number;
  pos: number;
}
interface Fixture {
  prompts: { prompt: string; tokens: number[]; positions: number[] }[];
  head_means: Record<string, number[]>;
  steering_vectors: Record<string, { layer: number; point: string; alpha: number; vector: number[] }>;
  baseline: BaselineCase[];
  zero_ablation: HeadCase[];
  mean_ablation: HeadCase[];
  activation_patching: PatchCase[];
  steering: SteerCase[];
}

const fixture: Fixture = JSON.parse(
  fs.readFileSync(
    path.join(process.cwd(), 'verification/fixtures/interventions_reference.json'),
    'utf8'
  )
);

const pick = (name: string) => {
  const cached = path.join(process.cwd(), '.cache', name);
  return fs.existsSync(cached) ? cached : path.join(process.cwd(), 'public/models', name);
};
const ckptBuf = fs.readFileSync(pick('stories15M.bin'));
const { config, weights } = parseCheckpoint(
  ckptBuf.buffer.slice(ckptBuf.byteOffset, ckptBuf.byteOffset + ckptBuf.byteLength)
);

// Runs the sequence 0..pos under the given hook registry and returns the
// logits tensor at pos. Fresh buffers per run: the KV cache is stateful.
function runToPos(tokens: number[], pos: number, hooks: HookRegistry): Tensor {
  const bufs = createRunBuffers(config);
  let logits: Tensor = forward(tokens[0], 0, config, weights, bufs, hooks);
  for (let p = 1; p <= pos; p++) {
    logits = forward(tokens[p], p, config, weights, bufs, hooks);
  }
  return logits;
}

// Single-position patching: run clean to pos-1, attach the patch hook for the
// step at pos only.
function runPatchedAtPos(
  tokens: number[],
  pos: number,
  layer: number,
  hookPoint: string,
  source: number[]
): Tensor {
  const bufs = createRunBuffers(config);
  const clean = new HookRegistry();
  for (let p = 0; p < pos; p++) forward(tokens[p], p, config, weights, bufs, clean);
  const hooks = new HookRegistry();
  patchActivation(hooks, layer, hookPoint, Tensor.fromArray(source));
  return forward(tokens[pos], pos, config, weights, bufs, hooks);
}

interface CheckResult {
  maxDelta: number;
  argmax: number;
}
function checkLogits(logits: Tensor, ref: RefSummary): CheckResult {
  const data = logits.data;
  let argmax = 0;
  for (let j = 1; j < config.vocabSize; j++) {
    if (data[logits.offset + j] > data[logits.offset + argmax]) argmax = j;
  }
  let maxDelta = 0;
  for (const r of [...ref.top10, ...ref.sampled]) {
    const d = Math.abs(data[logits.offset + r.id] - r.logit);
    if (d > maxDelta) maxDelta = d;
  }
  return { maxDelta, argmax };
}

const measured: Record<string, number> = {};
const track = (suite: string, d: number) => {
  if (!(d <= (measured[suite] ?? 0))) measured[suite] = d;
};

afterAll(() => {
  console.log('measured max |delta logit| vs NumPy reference:', measured);
});

describe('independent NumPy reference: baseline logits', () => {
  it.each(fixture.baseline)(
    'prompt #$prompt_idx pos $pos',
    (c) => {
      const logits = runToPos(fixture.prompts[c.prompt_idx].tokens, c.pos, new HookRegistry());
      const r = checkLogits(logits, c);
      track('baseline', r.maxDelta);
      expect(r.argmax).toBe(c.argmax);
      expect(r.maxDelta).toBeLessThan(TOLERANCE);
    }
  );
});

describe('independent NumPy reference: zero ablation', () => {
  it.each(fixture.zero_ablation)(
    'L$layer:H$head prompt #$prompt_idx pos $pos',
    (c) => {
      const hooks = new HookRegistry();
      zeroAblateHead(hooks, c.layer, c.head, config.nHeads, config.dim);
      const logits = runToPos(fixture.prompts[c.prompt_idx].tokens, c.pos, hooks);
      const r = checkLogits(logits, c);
      track('zero_ablation', r.maxDelta);
      expect(r.argmax).toBe(c.argmax);
      expect(r.maxDelta).toBeLessThan(TOLERANCE);
    }
  );
});

describe('independent NumPy reference: mean ablation (given a supplied mean vector)', () => {
  it.each(fixture.mean_ablation)(
    'L$layer:H$head prompt #$prompt_idx pos $pos',
    (c) => {
      const meanVec = Tensor.fromArray(fixture.head_means[`L${c.layer}:H${c.head}`]);
      const hooks = new HookRegistry();
      meanAblateHead(hooks, c.layer, c.head, meanVec, config.nHeads, config.dim);
      const logits = runToPos(fixture.prompts[c.prompt_idx].tokens, c.pos, hooks);
      const r = checkLogits(logits, c);
      track('mean_ablation', r.maxDelta);
      expect(r.argmax).toBe(c.argmax);
      expect(r.maxDelta).toBeLessThan(TOLERANCE);
    }
  );
});

describe('independent NumPy reference: steering (given a supplied vector)', () => {
  it.each(fixture.steering)(
    'layer $layer $point alpha=$alpha prompt #$prompt_idx pos $pos',
    (c) => {
      const spec = fixture.steering_vectors[c.spec_key];
      const hooks = new HookRegistry();
      addSteeringVector(hooks, c.layer, c.point, Tensor.fromArray(spec.vector), c.alpha);
      const logits = runToPos(fixture.prompts[c.prompt_idx].tokens, c.pos, hooks);
      const r = checkLogits(logits, c);
      track('steering', r.maxDelta);
      expect(r.argmax).toBe(c.argmax);
      expect(r.maxDelta).toBeLessThan(TOLERANCE);
    }
  );
});

describe('independent NumPy reference: activation patching', () => {
  it.each(fixture.activation_patching)(
    'layer $layer $hook target #$target_prompt_idx <- source #$source_prompt_idx at pos $pos',
    (c) => {
      const logits = runPatchedAtPos(
        fixture.prompts[c.target_prompt_idx].tokens,
        c.pos,
        c.layer,
        c.hook,
        c.source_vec
      );
      const r = checkLogits(logits, c);
      track('patching_single_step', r.maxDelta);
      expect(r.argmax).toBe(c.argmax);
      expect(r.maxDelta).toBeLessThan(TOLERANCE);
    }
  );

  // Documents a semantic limitation, not a passing invariant:
  // patchActivation fires at every position the forward pass runs over, so
  // attaching it before a sequence run patches positions 0..pos, not pos only.
  // The reference implements single-position patching; the two agree only when
  // the hook is attached mid-run for that step. At least one sequence-wide
  // case is expected to diverge beyond tolerance.
  it('documents: sequence-wide patchActivation differs from single-position patching', () => {
    let diverged = 0;
    let worst = 0;
    for (const c of fixture.activation_patching) {
      const hooks = new HookRegistry();
      patchActivation(hooks, c.layer, c.hook, Tensor.fromArray(c.source_vec));
      const logits = runToPos(fixture.prompts[c.target_prompt_idx].tokens, c.pos, hooks);
      const r = checkLogits(logits, c);
      if (r.argmax !== c.argmax || r.maxDelta >= TOLERANCE) diverged++;
      if (r.maxDelta > worst) worst = r.maxDelta;
    }
    console.log(`sequence-wide patching: ${diverged}/${fixture.activation_patching.length} cases diverge (max ${worst.toExponential(2)})`);
    expect(diverged).toBeGreaterThan(0);
  });
});

describe('positional patchActivation: attached before a whole-sequence run', () => {
  // Same 60 cases, but the hook is attached up front with the position option,
  // so it patches only at c.pos and passes through everywhere else. Unlike the
  // no-position form documented above, this must match the reference in every
  // case — including the ones that diverge under sequence-wide attachment.
  it.each(fixture.activation_patching)(
    'layer $layer $hook target #$target_prompt_idx <- source #$source_prompt_idx at pos $pos',
    (c) => {
      const hooks = new HookRegistry();
      patchActivation(hooks, c.layer, c.hook, Tensor.fromArray(c.source_vec), c.pos);
      const logits = runToPos(fixture.prompts[c.target_prompt_idx].tokens, c.pos, hooks);
      const r = checkLogits(logits, c);
      track('patching_positional', r.maxDelta);
      expect(r.argmax).toBe(c.argmax);
      expect(r.maxDelta).toBeLessThan(TOLERANCE);
    }
  );

  it('a position that is never reached changes nothing', () => {
    const c = fixture.activation_patching[0];
    const tokens = fixture.prompts[c.target_prompt_idx].tokens;
    const patchedHooks = new HookRegistry();
    // pos beyond the end of the run: the hook never fires.
    patchActivation(patchedHooks, c.layer, c.hook, Tensor.fromArray(c.source_vec), 999);
    const patched = runToPos(tokens, c.pos, patchedHooks);
    const clean = runToPos(tokens, c.pos, new HookRegistry());
    const vocab = config.vocabSize;
    for (let i = 0; i < vocab; i++) {
      expect(patched.data[patched.offset + i]).toBe(clean.data[clean.offset + i]);
    }
  });
});
