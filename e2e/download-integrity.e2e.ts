import { test, expect } from '@playwright/test';
import { execSync } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import zlib from 'node:zlib';

// Download-integrity tests for the model checkpoint path in src/App.svelte.
// Serves the built app (dist/) from a local server that can gzip or truncate
// /models/stories15M.bin per test — no external network. See
// verification/truncated-download-test.md for the manual version.

const MODEL_PATH = path.join(process.cwd(), 'public/models/stories15M.bin');
const TOKENIZER_PATH = path.join(process.cwd(), 'public/models/tokenizer.bin');
const DIST = path.join(process.cwd(), 'dist');
const EXPECTED_BYTES = 60_816_028;
const PARTIAL_BYTES = 40 * 1024 * 1024;
const CACHE_NAME = 'vitroml-models-v1';
const MODEL_URL = '/models/stories15M.bin';
const ERROR_TEXT = 'Download incomplete, reload to retry';

const MIME: Record<string, string> = {
  '.html': 'text/html',
  '.js': 'text/javascript',
  '.css': 'text/css',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.json': 'application/json',
  '.woff': 'font/woff',
  '.woff2': 'font/woff2',
  '.ico': 'image/x-icon',
};

type Mode = 'full-gzip' | 'partial-gzip' | 'partial-raw' | 'full-raw';

let tmpDir: string;
const bodies: Record<Mode, Buffer> = {} as Record<Mode, Buffer>;

test.beforeAll(() => {
  if (!fs.existsSync(MODEL_PATH)) return;
  execSync('npm run build', { cwd: process.cwd(), stdio: 'inherit' });
  tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'vitro-dl-'));
  const full = fs.readFileSync(MODEL_PATH);
  const partial = full.subarray(0, PARTIAL_BYTES);
  bodies['full-raw'] = full;
  bodies['partial-raw'] = partial;
  bodies['full-gzip'] = zlib.gzipSync(full);
  bodies['partial-gzip'] = zlib.gzipSync(partial);
  for (const [name, buf] of Object.entries(bodies)) {
    fs.writeFileSync(path.join(tmpDir, `${name}.bin`), buf);
  }
});

test.afterAll(() => {
  if (tmpDir) fs.rmSync(tmpDir, { recursive: true, force: true });
});

test.beforeEach(() => {
  test.skip(
    !fs.existsSync(MODEL_PATH),
    'public/models/stories15M.bin is missing — download the checkpoint to run download-integrity tests'
  );
});

function startServer(mode: Mode): Promise<{ url: string; close: () => void }> {
  const gzip = mode.endsWith('gzip');
  const body = bodies[mode];
  const tokenizer = fs.readFileSync(TOKENIZER_PATH);
  const server = http.createServer((req, res) => {
    const url = (req.url ?? '/').split('?')[0];
    if (url === MODEL_URL) {
      res.writeHead(200, {
        'Content-Type': 'application/octet-stream',
        'Content-Length': body.byteLength,
        ...(gzip ? { 'Content-Encoding': 'gzip' } : {}),
      });
      res.end(body);
      return;
    }
    if (url === '/models/tokenizer.bin') {
      res.writeHead(200, {
        'Content-Type': 'application/octet-stream',
        'Content-Length': tokenizer.byteLength,
      });
      res.end(tokenizer);
      return;
    }
    const file = path.join(DIST, url === '/' ? 'index.html' : url);
    if (!file.startsWith(DIST) || !fs.existsSync(file) || !fs.statSync(file).isFile()) {
      res.writeHead(404).end('not found');
      return;
    }
    res.writeHead(200, { 'Content-Type': MIME[path.extname(file)] ?? 'application/octet-stream' });
    fs.createReadStream(file).pipe(res);
  });
  return new Promise((resolve) => {
    server.listen(0, '127.0.0.1', () => {
      const { port } = server.address() as { port: number };
      resolve({ url: `http://127.0.0.1:${port}`, close: () => server.close() });
    });
  });
}

async function cachedModelBytes(page: import('@playwright/test').Page) {
  return page.evaluate(
    async ([cache, url]) => {
      const c = await caches.open(cache);
      const hit = await c.match(url);
      return hit ? (await hit.arrayBuffer()).byteLength : null;
    },
    [CACHE_NAME, MODEL_URL] as const
  );
}

test.describe('model download integrity', () => {
  test('full file gzipped loads, reaches Engine Live, caches 60,816,028 bytes', async ({ page }) => {
    const srv = await startServer('full-gzip');
    try {
      await page.goto(srv.url);
      await expect(page.getByText('Engine Live')).toBeVisible();
      expect(await cachedModelBytes(page)).toBe(EXPECTED_BYTES);
    } finally {
      srv.close();
    }
  });

  test('partial file gzipped errors and writes no cache entry', async ({ page }) => {
    const srv = await startServer('partial-gzip');
    try {
      await page.goto(srv.url);
      await expect(page.getByText(ERROR_TEXT)).toBeVisible();
      expect(await cachedModelBytes(page)).toBeNull();
    } finally {
      srv.close();
    }
  });

  test('partial raw file errors and writes no cache entry', async ({ page }) => {
    const srv = await startServer('partial-raw');
    try {
      await page.goto(srv.url);
      await expect(page.getByText(ERROR_TEXT)).toBeVisible();
      expect(await cachedModelBytes(page)).toBeNull();
    } finally {
      srv.close();
    }
  });

  test('poisoned 1,000-byte cache entry is evicted and re-downloaded', async ({ page }) => {
    const srv = await startServer('full-raw');
    try {
      await page.goto(srv.url);
      await expect(page.getByText('Engine Live')).toBeVisible();
      expect(await cachedModelBytes(page)).toBe(EXPECTED_BYTES);

      await page.evaluate(
        async ([cache, url]) => {
          const c = await caches.open(cache);
          await c.put(url, new Response(new Uint8Array(1000)));
        },
        [CACHE_NAME, MODEL_URL] as const
      );
      expect(await cachedModelBytes(page)).toBe(1000);

      await page.reload();
      await expect(page.getByText('Engine Live')).toBeVisible();
      expect(await cachedModelBytes(page)).toBe(EXPECTED_BYTES);
    } finally {
      srv.close();
    }
  });
});
