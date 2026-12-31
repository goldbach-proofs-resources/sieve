# `@sieve-lean/wasm` (WebAssembly JS/TS Bindings)

Zero-dependency JavaScript/TypeScript bindings for the pure-safe (`#![forbid(unsafe_code)]`) `flk_wasm.wasm` WebAssembly module.

## Build the `.wasm` Module

```bash
cargo build --release --target wasm32-unknown-unknown -p flk-wasm
```

This produces `target/wasm32-unknown-unknown/release/flk_wasm.wasm`.

## Usage (Node.js / Deno / Browser)

```js
import { readFile } from "node:fs/promises";
import { loadSieveWasm, VerifyStatus } from "./sieve-wasm.mjs";

const sieve = await loadSieveWasm(
  await readFile("target/wasm32-unknown-unknown/release/flk_wasm.wasm"),
);

const res = sieve.verifyNdjson(ndjsonText, { strictArena: true, verifyBuiltins: true });
console.log(res.status === VerifyStatus.Accepted, res.used_axioms);

const session = sieve.createSessionFromSnapshot(snapshotBytes, { allowLazyV2: true });
const overlay = session.checkKproof(kproofBytes, { verifyBuiltins: true });
session.close();
```

## Smoke Test

```bash
node bindings/js/test_smoke.mjs
```
