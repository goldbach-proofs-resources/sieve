/**
 * Zero-dependency ESM wrapper for the `flk_wasm.wasm` (`cdylib`) WebAssembly module.
 *
 * Works in Node.js (>=18), Deno, and modern browsers using standard `WebAssembly.instantiate`.
 */

const textEncoder = new TextEncoder();
const textDecoder = new TextDecoder("utf-8");

export const VerifyStatus = Object.freeze({
  Accepted: 0,
  Rejected: 1,
  Declined: 2,
});

function toBytes(input) {
  if (input instanceof Uint8Array) return input;
  if (typeof input === "string") return textEncoder.encode(input);
  if (input instanceof ArrayBuffer) return new Uint8Array(input);
  if (ArrayBuffer.isView(input)) {
    return new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
  }
  throw new TypeError("expected Uint8Array, ArrayBuffer, typed array view, or UTF-8 string");
}

function readAndFreeBuffer(exports, handle) {
  const h = handle >>> 0;
  if (!h) {
    throw new Error("flk_wasm returned null buffer handle");
  }
  try {
    const ptr = exports.flk_wasm_buf_ptr(h) >>> 0;
    const len = exports.flk_wasm_buf_len(h) >>> 0;
    const view = new Uint8Array(exports.memory.buffer, ptr, len);
    return textDecoder.decode(view);
  } finally {
    exports.flk_wasm_buf_free(h);
  }
}

function withInputBuffer(exports, input, fn) {
  const bytes = toBytes(input);
  if (bytes.byteLength > 0xffffffff) {
    throw new RangeError(
      `input byteLength (${bytes.byteLength}) exceeds WASM32 32-bit length limit (0xffffffff)`,
    );
  }
  const handle = exports.flk_wasm_buf_alloc(bytes.byteLength) >>> 0;
  if (!handle) {
    throw new Error(`flk_wasm_buf_alloc(${bytes.byteLength}) failed (size cap or OOM)`);
  }
  try {
    if (bytes.byteLength > 0) {
      const ptr = exports.flk_wasm_buf_ptr(handle) >>> 0;
      new Uint8Array(exports.memory.buffer, ptr, bytes.byteLength).set(bytes);
    }
    return fn(handle);
  } finally {
    exports.flk_wasm_buf_free(handle);
  }
}

export class SieveWasmSession {
  #exports;
  #handle;

  constructor(exports, handle) {
    this.#exports = exports;
    this.#handle = handle >>> 0;
  }

  get baseDecls() {
    if (!this.#handle) return 0;
    return this.#exports.flk_wasm_session_base_decls(this.#handle) >>> 0;
  }

  checkKproof(kproofBytes, options = {}) {
    if (!this.#handle) {
      throw new Error("SieveWasmSession has already been closed");
    }
    const checkBuiltins = options.verifyBuiltins ? 1 : 0;
    return withInputBuffer(this.#exports, kproofBytes, (inHandle) => {
      const outHandle =
        this.#exports.flk_wasm_session_check_kproof(
          this.#handle,
          inHandle,
          checkBuiltins,
        ) >>> 0;
      return JSON.parse(readAndFreeBuffer(this.#exports, outHandle));
    });
  }

  close() {
    const handle = this.#handle;
    if (handle) {
      this.#handle = 0;
      this.#exports.flk_wasm_session_free(handle);
    }
  }
}

export class SieveWasm {
  #exports;

  constructor(instance) {
    const exports = instance.exports;
    if (!exports || !exports.memory || typeof exports.flk_wasm_buf_alloc !== "function") {
      throw new Error("invalid flk_wasm.wasm module exports");
    }
    this.#exports = exports;
  }

  version() {
    const handle = this.#exports.flk_wasm_version_alloc() >>> 0;
    return readAndFreeBuffer(this.#exports, handle);
  }

  verifyNdjson(ndjsonInput, options = {}) {
    const strictArena = options.strictArena === false ? 0 : 1;
    const checkBuiltins = options.verifyBuiltins ? 1 : 0;
    return withInputBuffer(this.#exports, ndjsonInput, (inHandle) => {
      const outHandle =
        this.#exports.flk_wasm_verify_ndjson(inHandle, strictArena, checkBuiltins) >>> 0;
      return JSON.parse(readAndFreeBuffer(this.#exports, outHandle));
    });
  }

  verifyKproof(kproofBytes, options = {}) {
    const checkBuiltins = options.verifyBuiltins ? 1 : 0;
    return withInputBuffer(this.#exports, kproofBytes, (inHandle) => {
      const outHandle = this.#exports.flk_wasm_verify_kproof(inHandle, checkBuiltins) >>> 0;
      return JSON.parse(readAndFreeBuffer(this.#exports, outHandle));
    });
  }

  verifyOlean(oleanBytes, options = {}) {
    const strictArena = options.strictArena === false ? 0 : 1;
    const checkBuiltins = options.verifyBuiltins ? 1 : 0;
    return withInputBuffer(this.#exports, oleanBytes, (inHandle) => {
      const outHandle =
        this.#exports.flk_wasm_verify_olean(inHandle, strictArena, checkBuiltins) >>> 0;
      return JSON.parse(readAndFreeBuffer(this.#exports, outHandle));
    });
  }

  verifySnapshot(snapshotBytes) {
    return withInputBuffer(this.#exports, snapshotBytes, (inHandle) => {
      const outHandle = this.#exports.flk_wasm_verify_snapshot(inHandle) >>> 0;
      return JSON.parse(readAndFreeBuffer(this.#exports, outHandle));
    });
  }

  createEmptySession(options = {}) {
    const strictArena = options.strictArena === false ? 0 : 1;
    const handle = this.#exports.flk_wasm_session_new_empty(strictArena) >>> 0;
    if (!handle) {
      throw this.#takeLastError();
    }
    return new SieveWasmSession(this.#exports, handle);
  }

  createSessionFromNdjson(ndjsonInput, options = {}) {
    const strictArena = options.strictArena === false ? 0 : 1;
    const checkBuiltins = options.verifyBuiltins ? 1 : 0;
    const handle =
      withInputBuffer(this.#exports, ndjsonInput, (inHandle) =>
        this.#exports.flk_wasm_session_from_ndjson(inHandle, strictArena, checkBuiltins),
      ) >>> 0;
    if (!handle) {
      throw this.#takeLastError();
    }
    return new SieveWasmSession(this.#exports, handle);
  }

  createSessionFromOlean(oleanBytes, options = {}) {
    const strictArena = options.strictArena === false ? 0 : 1;
    const checkBuiltins = options.verifyBuiltins ? 1 : 0;
    const handle =
      withInputBuffer(this.#exports, oleanBytes, (inHandle) =>
        this.#exports.flk_wasm_session_from_olean(inHandle, strictArena, checkBuiltins),
      ) >>> 0;
    if (!handle) {
      throw this.#takeLastError();
    }
    return new SieveWasmSession(this.#exports, handle);
  }

  createSessionFromSnapshot(snapshotBytes, options = {}) {
    const allowLazyV2 = options.allowLazyV2 ? 1 : 0;
    const handle =
      withInputBuffer(this.#exports, snapshotBytes, (inHandle) =>
        this.#exports.flk_wasm_session_from_snapshot(inHandle, allowLazyV2),
      ) >>> 0;
    if (!handle) {
      throw this.#takeLastError();
    }
    return new SieveWasmSession(this.#exports, handle);
  }

  #takeLastError() {
    const errHandle = this.#exports.flk_wasm_take_last_error() >>> 0;
    const detail = JSON.parse(readAndFreeBuffer(this.#exports, errHandle));
    const err = new Error(detail.message || `session initialization failed (status=${detail.status})`);
    err.result = detail;
    return err;
  }
}

/**
 * Instantiate `flk_wasm.wasm` from bytes (`Uint8Array` / `ArrayBuffer`) or a `WebAssembly.Module`.
 */
export async function loadSieveWasm(wasmSource) {
  if (wasmSource instanceof WebAssembly.Module) {
    const instance = await WebAssembly.instantiate(wasmSource, {});
    return new SieveWasm(instance);
  }
  const bytes = toBytes(wasmSource);
  const { instance } = await WebAssembly.instantiate(bytes, {});
  return new SieveWasm(instance);
}
