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
  createSessionFromSnapshot(
    snapshotBytes: ByteInput,
    options?: SnapshotSessionOptions,
  ): SieveWasmSession;
}

export function loadSieveWasm(
  wasmSource: Uint8Array | ArrayBuffer | WebAssembly.Module,
): Promise<SieveWasm>;
