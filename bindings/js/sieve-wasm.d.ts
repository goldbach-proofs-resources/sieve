export const VerifyStatus: Readonly<{
  readonly Accepted: 0;
  readonly Rejected: 1;
  readonly Declined: 2;
}>;

export type VerifyStatusCode = 0 | 1 | 2;
export type ByteInput = Uint8Array | ArrayBuffer | ArrayBufferView | string;

export interface VerifyResult {
  status: VerifyStatusCode;
  status_name: "accepted" | "rejected" | "declined";
  message: string;
  total_decls: number;
  safe_checked: number;
  used_axioms?: string[];
}

export interface VerifyOptions {
  strictArena?: boolean;
  verifyBuiltins?: boolean;
}

export interface KproofOptions {
  verifyBuiltins?: boolean;
}

export interface SnapshotSessionOptions {
  /**
   * Opt in to verified `FLKSNAP\x02` `--lazy-proofs` snapshots carrying `SEC_LAZY_META`.
   *
   * Security: `.flksnap` files are unsigned (keyless SHA-256 integrity only) and base
   * declarations are NOT re-typechecked on load. Only pass trusted, externally authenticated
   * snapshot bytes produced by a trusted verifier.
   */
  allowLazyV2?: boolean;
}

export class SieveWasmSession {
  readonly baseDecls: number;
  checkKproof(kproofBytes: ByteInput, options?: KproofOptions): VerifyResult;
  close(): void;
}

export class SieveWasm {
  version(): string;
  verifyNdjson(ndjsonInput: ByteInput, options?: VerifyOptions): VerifyResult;
  verifyKproof(kproofBytes: ByteInput, options?: KproofOptions): VerifyResult;
  verifyOlean(oleanBytes: ByteInput, options?: VerifyOptions): VerifyResult;
  verifySnapshot(snapshotBytes: ByteInput): VerifyResult;
  createEmptySession(options?: { strictArena?: boolean }): SieveWasmSession;
  createSessionFromNdjson(ndjsonInput: ByteInput, options?: VerifyOptions): SieveWasmSession;
  createSessionFromOlean(oleanBytes: ByteInput, options?: VerifyOptions): SieveWasmSession;
  /**
   * Restore a stateful session from a trusted, pre-verified `FLKSNAP\x01`/`FLKSNAP\x02` snapshot
   * without re-typechecking base declarations.
   *
   * Trust boundary: `.flksnap` payloads are unsigned (keyless SHA-256 integrity only); pass ONLY
   * trusted, externally authenticated snapshots (never untrusted user input, especially when
   * `allowLazyV2: true`).
   */
  createSessionFromSnapshot(
    snapshotBytes: ByteInput,
    options?: SnapshotSessionOptions,
  ): SieveWasmSession;
}

export function loadSieveWasm(
  wasmSource: Uint8Array | ArrayBuffer | WebAssembly.Module,
): Promise<SieveWasm>;
