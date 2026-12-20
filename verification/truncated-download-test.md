# Manual test: truncated model download

`fetchBinary` in `src/App.svelte` has no unit test because it lives inside the
Svelte component and depends on `fetch` + the Cache API. These manual steps
exercise both failure paths. Expected sizes: `stories15M.bin` = 60,816,028
bytes, `tokenizer.bin` = 433,869 bytes.

## A. Truncated network download

1. Build and serve the app with a truncated checkpoint:
   ```
   npm run build
   mkdir -p /tmp/vitro-serve/models
   cp dist/index.html dist/assets -r /tmp/vitro-serve/ 2>/dev/null || cp -r dist/* /tmp/vitro-serve/
   head -c 40000000 public/models/stories15M.bin > /tmp/vitro-serve/models/stories15M.bin
   cp public/models/tokenizer.bin /tmp/vitro-serve/models/
   python3 -m http.server 8080 -d /tmp/vitro-serve
   ```
2. Open `http://localhost:8080` in a **fresh profile / cleared Cache Storage**
   (DevTools → Application → Cache Storage → delete `vitroml-models-v1`).
3. Expected: the progress text stops and the error
   `Download incomplete, reload to retry` is thrown from `fetchBinary`
   (visible in the console and/or error UI). The truncated response must NOT
   be written into `vitroml-models-v1` (check Cache Storage — no
   `models/stories15M.bin` entry, or a full-size one after retry).
4. Negative control: serve the full 60,816,028-byte file the same way; the
   app loads normally and caches it.

## B. Truncated Cache API entry

1. Load the app normally once so `vitroml-models-v1` contains both files.
2. In DevTools console, poison the entry:
   ```
   const c = await caches.open('vitroml-models-v1');
   await c.put('models/stories15M.bin', new Response(new Uint8Array(1000)));
   ```
   (adjust the URL path to match `import.meta.env.BASE_URL`, e.g. `/models/stories15M.bin`)
3. Reload. Expected: the 1,000-byte entry is detected
   (`cached.byteLength < expectedBytes`), deleted, and the file is
   re-downloaded — the app loads normally instead of crashing on a corrupt
   checkpoint.

## C. Content-encoded response (skip-path)

When the server sends a `Content-Encoding` header (e.g. gzip via a CDN),
`Content-Length` is the compressed size, so the completeness check is skipped
by design. Verify by temporarily commenting out the `content-encoding`
condition and observing a false "Download incomplete" failure against a
compressing server; restore afterwards.
