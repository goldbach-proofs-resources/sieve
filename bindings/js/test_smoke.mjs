import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { resolve } from "node:path";
import { loadSieveWasm, SieveWasm, SieveWasmSession, VerifyStatus } from "./sieve-wasm.mjs";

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
assert.deepEqual(badKp.used_axioms, []);
assert.equal(session.baseDecls, 2);
session.close();
session.close(); // double-close must be a safe no-op

// Verify rejected standalone .kproof with an axiom does not leak used_axioms in WASM JSON.
const rejKproof = new Uint8Array([
  0x4b, 0x50, 0x52, 0x46, 0x01, // KPRF\x01
  4, // anon + 3 names
  1, 0, 1, 0x4d, // "M"
  1, 0, 2, 0x41, 0x78, // "Ax"
  1, 0, 3, 0x42, 0x61, 0x64, // "Bad"
  1, // level zero
  2, // 2 exprs
  1, 0, // 0: Sort(0)
  2, 2, 0, // 1: Const("Ax", [])
  1, // module = "M"
  0, // extras
  2, // 2 constants
  3, 2, 0, 0, 0, // Axiom Ax : Prop
  0, 3, 0, 1, 0, 1, 3, // Theorem Bad : Ax := Prop (ill-typed)
]);
const rejKpRes = sieve.verifyKproof(rejKproof);
assert.equal(rejKpRes.status, VerifyStatus.Rejected, JSON.stringify(rejKpRes));
assert.deepEqual(rejKpRes.used_axioms, []);

// Verify WASM32 signed i32 -> unsigned u32 (>>> 0) handling and >0xffffffff length guard.
const mockExports = {
  memory: { buffer: new ArrayBuffer(16) },
  flk_wasm_buf_alloc: () => 1,
  flk_wasm_buf_ptr: () => 0,
  flk_wasm_buf_len: () => 0,
  flk_wasm_buf_free: () => {},
  flk_wasm_session_base_decls: () => -1, // 0xffffffff as signed i32
  flk_wasm_session_free: () => {},
};
const mockSess = new SieveWasmSession(mockExports, 1);
assert.equal(mockSess.baseDecls, 0xffffffff);
mockSess.close();

const mockSieve = new SieveWasm({ exports: mockExports });
const oversized = new Uint8Array(0);
Object.defineProperty(oversized, "byteLength", { value: 0x1_0000_0000 });
assert.throws(() => mockSieve.verifyNdjson(oversized), RangeError);

// Verify negative i32 pointer from flk_wasm_buf_ptr is converted via >>> 0 (becomes 0x80000000,
// not -2147483648, before Uint8Array construction).
let observedPtr = null;
const mockHighPtrExports = {
  memory: { buffer: new ArrayBuffer(16) },
  flk_wasm_buf_alloc: () => 1,
  flk_wasm_buf_ptr: () => -0x80000000, // 0x80000000 as signed i32
  flk_wasm_buf_len: () => 4,
  flk_wasm_buf_free: () => {},
  flk_wasm_version_alloc: () => 1,
};
const origUint8Array = globalThis.Uint8Array;
try {
  globalThis.Uint8Array = class extends origUint8Array {
    constructor(buf, byteOffset, length) {
      if (buf === mockHighPtrExports.memory.buffer) {
        observedPtr = byteOffset;
        super(new ArrayBuffer(4));
        this.set([0x31, 0x2e, 0x30, 0x30]);
        return;
      }
      super(buf, byteOffset, length);
    }
  };
  const highPtrSieve = new SieveWasm({ exports: mockHighPtrExports });
  assert.equal(highPtrSieve.version(), "1.00");
  assert.equal(observedPtr, 0x80000000);
} finally {
  globalThis.Uint8Array = origUint8Array;
}

console.log(`PASS sieve-wasm smoke test (version=${version}, bytes=${wasmBytes.byteLength})`);
