import { cp } from 'node:fs/promises';

// LiteRT selects a WASM variant using browser capabilities at load time.
await cp(new URL('../node_modules/@litertjs/core/wasm/', import.meta.url),
  new URL('../public/litert/', import.meta.url), { recursive: true });
