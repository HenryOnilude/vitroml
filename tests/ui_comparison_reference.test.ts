import { describe, it, expect } from 'vitest';
import fs from 'node:fs';
import path from 'node:path';
import { parseCheckpoint } from '../src/engine/loader';
import { parseTokenizer } from '../src/engine/tokenizer';
import { compareHeadAblationAsync } from '../src/engine/analysis';

// Drives the function the page calls when a part is switched off —
// compareHeadAblationAsync in src/engine/analysis.ts, used by
// StoryStage.svelte and InterventionPanel.svelte — and compares its returned
// top-5 logits, softmax probabilities, and L2/max-abs summaries against the
// independent NumPy reference (verification/generate_ui_comparison.py).
// Cases are a spread across the fixture's heads, prompts, and positions.

const LOGIT_TOL = 5e-5; // same bound as the run.c golden fixture
const PROB_TOL = 5e-5;
// l2Diff sums 32,000 squared logit diffs; per-logit diffs near LOGIT_TOL
// accumulate in quadrature (sqrt(32000)·5e-5 ≈ 9e-3 worst case), so it gets a
// looser bound. maxAbsDiff is a single element and stays tight.
const L2_TOL = 5e-3;
const MAXABS_TOL = 5e-4;

interface Top5Entry {
  id: number;
  logit: number;
}
interface UICase {
  prompt_idx: number;
  layer: number;
  head: number;
  pos: number;
  baseline_top5: Top5Entry[];
  ablated_top5: Top5Entry[];
  baseline_top_prob: number;
  ablated_top_prob: number;
  top3_pairs: { id: number; baseline_prob: number; ablated_prob: number }[];
  l2_diff: number;
  max_abs_diff: number;
  prediction_flipped: boolean;
}
interface UIFixture {
  prompts: { prompt: string; tokens: number[]; positions: number[] }[];
}

const refFixture = JSON.parse(
  fs.readFileSync(
    path.join(process.cwd(), 'verification/fixtures/interventions_reference.json'),
    'utf8'
  )
) as UIFixture;
const uiFixture: { cases: UICase[] } = JSON.parse(
  fs.readFileSync(
    path.join(process.cwd(), 'verification/fixtures/ui_comparison_reference.json'),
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
const tokBuf = fs.readFileSync(pick('tokenizer.bin'));
const tokenizer = parseTokenizer(
  tokBuf.buffer.slice(tokBuf.byteOffset, tokBuf.byteOffset + tokBuf.byteLength),
  32000
);

describe('UI path: compareHeadAblationAsync vs NumPy reference', () => {
  for (const c of uiFixture.cases) {
    const label = `prompt ${c.prompt_idx} L${c.layer}:H${c.head} pos ${c.pos}`;
    it(label, async () => {
      const tokens = refFixture.prompts[c.prompt_idx].tokens;
      const r = await compareHeadAblationAsync(
        tokens,
        c.pos,
        c.layer,
        c.head,
        config,
        weights,
        tokenizer
      );
      expect(r).not.toBeNull();
      expect(r!.testedPos).toBe(c.pos);

      // Top-5 token ids and logits under each run.
      for (let i = 0; i < 5; i++) {
        expect(r!.baselineTop5[i].tokenId).toBe(c.baseline_top5[i].id);
        expect(
          Math.abs(r!.baselineTop5[i].logit - c.baseline_top5[i].logit)
        ).toBeLessThan(LOGIT_TOL);
        expect(r!.ablatedTop5[i].tokenId).toBe(c.ablated_top5[i].id);
        expect(
          Math.abs(r!.ablatedTop5[i].logit - c.ablated_top5[i].logit)
        ).toBeLessThan(LOGIT_TOL);
      }

      // Softmax probabilities of the baseline top-1 and top-3 pair bars.
      expect(Math.abs(r!.baselineTopProb - c.baseline_top_prob)).toBeLessThan(
        PROB_TOL
      );
      expect(Math.abs(r!.ablatedTopProb - c.ablated_top_prob)).toBeLessThan(
        PROB_TOL
      );
      for (let i = 0; i < 3; i++) {
        expect(r!.top3Pairs[i].tokenId).toBe(c.top3_pairs[i].id);
        expect(
          Math.abs(r!.top3Pairs[i].baselineProb - c.top3_pairs[i].baseline_prob)
        ).toBeLessThan(PROB_TOL);
        expect(
          Math.abs(r!.top3Pairs[i].ablatedProb - c.top3_pairs[i].ablated_prob)
        ).toBeLessThan(PROB_TOL);
      }

      // Whole-vocabulary summary scalars.
      expect(Math.abs(r!.l2Diff - c.l2_diff)).toBeLessThan(L2_TOL);
      expect(Math.abs(r!.maxAbsDiff - c.max_abs_diff)).toBeLessThan(MAXABS_TOL);
      expect(r!.predictionFlipped).toBe(c.prediction_flipped);
    });
  }
});
