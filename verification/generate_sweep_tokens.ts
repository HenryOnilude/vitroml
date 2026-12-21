/**
 * Dumps the token id sequences for the 10 ablation-sweep prompts, produced by
 * the repo's own tokenizer (same encode path as scripts/ablation_sweep.ts:
 * seq = [1, ...tokenizer.encode(prompt)]). Consumed by
 * verification/full_sweep_check.py, which cannot run the TS tokenizer itself.
 *
 * Usage: npx tsx verification/generate_sweep_tokens.ts
 * Output: verification/fixtures/sweep_tokens.json
 */
import fs from 'node:fs';
import path from 'node:path';
import { parseTokenizer } from '../src/engine/tokenizer';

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

const pick = (name: string) => {
  const cached = path.join(process.cwd(), '.cache', name);
  return fs.existsSync(cached) ? cached : path.join(process.cwd(), 'public/models', name);
};
const buf = fs.readFileSync(pick('tokenizer.bin'));
const tokenizer = parseTokenizer(
  buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength),
  32000
);

const out = PROMPTS.map((prompt) => ({
  prompt,
  tokens: [1, ...tokenizer.encode(prompt)],
}));

fs.writeFileSync(
  path.join(process.cwd(), 'verification/fixtures/sweep_tokens.json'),
  JSON.stringify({ generator: 'verification/generate_sweep_tokens.ts', prompts: out }, null, 1)
);
for (const p of out) console.log(`${p.prompt} -> [${p.tokens}]`);
