import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { resolve } from "node:path";
import { loadSieveWasm, VerifyStatus } from "./sieve-wasm.mjs";

const wasmPath =
  process.env.SIEVE_WASM_PATH ||
  resolve(process.cwd(), "target/wasm32-unknown-unknown/release/flk_wasm.wasm");

const wasmBytes = await readFile(wasmPath);
const sieve = await loadSieveWasm(wasmBytes);

const version = sieve.version();
assert.match(version, /^\d+\.\d+\.\d+/);

const validNdjson = [
  '{"meta":{"format":{"version":"3.1.0"}}}',
  '{"in":1,"str":{"pre":0,"str":"P"}}',
  '{"in":2,"str":{"pre":0,"str":"axP"}}',
  '{"ie":0,"sort":0}',
  '{"ie":1,"const":{"name":1,"us":[]}}',
  '{"axiom":{"name":1,"levelParams":[],"type":0,"isUnsafe":false}}',
  '{"axiom":{"name":2,"levelParams":[],"type":1,"isUnsafe":false}}',
].join("\n");

const ok = sieve.verifyNdjson(validNdjson, { strictArena: true, verifyBuiltins: true });
assert.equal(ok.status, VerifyStatus.Accepted, JSON.stringify(ok));
assert.equal(ok.total_decls, 2);
assert.deepEqual(ok.used_axioms, ["P", "axP"]);

const badNdjson = [
  '{"meta":{"format":{"version":"3.1.0"}}}',
  '{"in":1,"str":{"pre":0,"str":"Bad"}}',
  '{"ie":0,"sort":0}',
  '{"def":{"name":1,"levelParams":[],"type":0,"value":0,"hints":"opaque","safety":"safe","all":[1]}}',
].join("\n");

const rej = sieve.verifyNdjson(badNdjson, { strictArena: true });
assert.equal(rej.status, VerifyStatus.Rejected, JSON.stringify(rej));
assert.ok(rej.message.length > 0);

const session = sieve.createSessionFromNdjson(validNdjson, {
  strictArena: true,
  verifyBuiltins: true,
});
assert.equal(session.baseDecls, 2);

const badKp = session.checkKproof(new Uint8Array([1, 2, 3]), { verifyBuiltins: true });
assert.equal(badKp.status, VerifyStatus.Rejected);
assert.equal(session.baseDecls, 2);
session.close();

console.log(`PASS sieve-wasm smoke test (version=${version}, bytes=${wasmBytes.byteLength})`);
