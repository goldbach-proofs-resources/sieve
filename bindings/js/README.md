# `@sieve-lean/wasm` (WebAssembly JS/TS Bindings)

Zero-dependency JavaScript/TypeScript bindings for the `flk_wasm.wasm` (`cdylib`) WebAssembly module (core verification crates retain `#![forbid(unsafe_code)]`; `flk-wasm` enforces `#![deny(unsafe_code)]` with zero `unsafe` blocks and `#[allow(unsafe_code)]` strictly scoped to each `#[no_mangle]` export symbol).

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

## Security & Snapshot Trust Boundary

`.flksnap` snapshots (`FLKSNAP\x01` / `FLKSNAP\x02`) are unsigned and protected only by a keyless striped SHA-256 integrity root—they are **not** cryptographically authenticated and base declarations are **not** re-typechecked on load. Pass **only trusted, externally authenticated** `.flksnap` bytes produced by a trusted verifier to `createSessionFromSnapshot(...)` (especially with `{ allowLazyV2: true }`), and never feed untrusted user-supplied snapshots.

## Smoke Test

```bash
node bindings/js/test_smoke.mjs
```
