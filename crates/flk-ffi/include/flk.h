#ifndef FLK_FFI_H
#define FLK_FFI_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Experimental C ABI bindings for embedding fast-lean-kernel.
 *
 * Common preconditions across all verification entrypoints:
 * - data / len: when output buffer lengths are valid and len > 0, if data == NULL or
 *   len > PTRDIFF_MAX (isize::MAX), the call returns FLK_STATUS_INVALID_ARG and
 *   writes a diagnostic into the error buffer (output buffer lengths > PTRDIFF_MAX
 *   are checked first and leave output buffers untouched). Otherwise, when len > 0,
 *   data must point to len initialized readable bytes within a single allocated object
 *   and not be concurrently mutated during the call. When len == 0, data may be NULL.
 * - Optional output buffers (err_buf, err_code_buf, err_detail_buf, axioms_buf):
 *   may be uninitialized, NULL, or length 0. When non-NULL and len > PTRDIFF_MAX, the
 *   call returns FLK_STATUS_INVALID_ARG without touching output buffers. Otherwise,
 *   when non-NULL and len > 0, each buffer must point to len writable bytes within a
 *   single allocated object, must not alias input or other output buffers, and receives
 *   a NUL-terminated valid UTF-8 string (truncated on a UTF-8 scalar boundary if needed).
 * - Opaque handles (FlkSession*, FlkNdjsonStream*): single-threaded ownership per handle;
 *   do not share a handle across threads without external synchronization. Passing NULL
 *   to flk_*_free() is a safe no-op.
 * - Panic policy: any panic unwinding across an extern "C" entrypoint aborts the host
 *   process (Rust 1.81+ C ABI semantics, in addition to release `panic = "abort"`).
 */

/* Return codes shared by all verification entrypoints. */
#define FLK_STATUS_ACCEPTED     0
#define FLK_STATUS_REJECTED     1
#define FLK_STATUS_DECLINED     2
#define FLK_STATUS_INVALID_ARG -1

/* Structured verification summary populated by report/session/stream entrypoints. */
typedef struct FlkVerifyReport {
    int32_t  status;
    uint64_t total_decls;
    uint64_t safe_checked;
    uint64_t used_axioms_count;
    size_t   err_code_len;
    size_t   err_detail_len;
    size_t   used_axioms_len;
} FlkVerifyReport;

/* Opaque stateful verification session holding a pre-verified base environment. */
typedef struct FlkSession FlkSession;

/* Opaque incremental push-based NDJSON stream parser. */
typedef struct FlkNdjsonStream FlkNdjsonStream;

/* Return a NUL-terminated static UTF-8 version string (do not free). */
const char *flk_version(void);

/*
 * Verify a lean4export v3.1.0 NDJSON buffer in memory.
 * - strict_arena: true for strict Arena semantics, false for OleanLibrary policy.
 * - threads: worker thread count (0 = auto-detect cores, 1 = single-threaded).
 */
int32_t flk_verify_ndjson(
    const uint8_t *data,
    size_t len,
    bool strict_arena,
    uint32_t threads,
    uint8_t *err_buf,
    size_t err_buf_len
);

/*
 * Verify a lean4export v3.1.0 NDJSON buffer and populate a structured FlkVerifyReport
 * plus optional err_code, err_detail, and newline-separated sorted axioms buffers.
 */
int32_t flk_verify_ndjson_report(
    const uint8_t *data,
    size_t len,
    bool strict_arena,
    bool verify_builtins,
    uint32_t threads,
    FlkVerifyReport *report_out,
    uint8_t *err_code_buf,
    size_t err_code_buf_len,
    uint8_t *err_detail_buf,
    size_t err_detail_buf_len,
    uint8_t *axioms_buf,
    size_t axioms_buf_len
);

/*
 * Verify a standalone KPRF\x01 binary proof bundle in memory.
 * - verify_builtins: when true, runs canonical Lean 4 primitive pinning after kernel verification.
 * - threads: worker thread count (0 = auto-detect cores, 1 = single-threaded).
 */
int32_t flk_verify_kproof(
    const uint8_t *data,
    size_t len,
    bool verify_builtins,
    uint32_t threads,
    uint8_t *err_buf,
    size_t err_buf_len
);

/*
 * Verify a standalone KPRF\x01 binary proof bundle and populate a structured FlkVerifyReport
 * plus optional err_code, err_detail, and newline-separated sorted axioms buffers.
 */
int32_t flk_verify_kproof_report(
    const uint8_t *data,
    size_t len,
    bool verify_builtins,
    uint32_t threads,
    FlkVerifyReport *report_out,
    uint8_t *err_code_buf,
    size_t err_code_buf_len,
    uint8_t *err_detail_buf,
    size_t err_detail_buf_len,
    uint8_t *axioms_buf,
    size_t axioms_buf_len
);

/*
 * Verify keyless striped SHA-256 integrity root and structural arena bounds of an
 * in-memory FLKSNAP\x01 / FLKSNAP\x02 snapshot buffer (does NOT re-typecheck declarations
 * and does NOT provide cryptographic authentication).
 * - threads: worker thread count (0 = auto-detect cores, 1 = single-threaded).
 */
int32_t flk_verify_snapshot(
    const uint8_t *data,
    size_t len,
    uint32_t threads,
    uint8_t *err_buf,
    size_t err_buf_len
);

/* Create an empty stateful session (release with flk_session_free). */
FlkSession *flk_session_new_empty(bool strict_arena);

/*
 * Restore a stateful session from a trusted, pre-verified FLKSNAP\x01 / FLKSNAP\x02 snapshot
 * buffer without re-typechecking base declarations. Returns NULL on error and writes err_buf.
 *
 * Trust boundary: `.flksnap` payloads are unsigned (keyless SHA-256 integrity only); callers
 * MUST only pass trusted, externally authenticated snapshot bytes produced by a trusted verifier.
 * Rejects `--lazy-proofs` snapshots; use flk_session_from_snapshot_ex() with allow_lazy_v2=true
 * to opt in to verified FLKSNAP\x02 lazy bases.
 */
FlkSession *flk_session_from_snapshot(
    const uint8_t *data,
    size_t len,
    uint32_t threads,
    uint8_t *err_buf,
    size_t err_buf_len
);

/*
 * Restore a stateful session from a trusted, pre-verified FLKSNAP\x01 / FLKSNAP\x02 snapshot
 * buffer, optionally allowing verified FLKSNAP\x02 --lazy-proofs bases carrying
 * SEC_LAZY_META (allow_lazy_v2 = true). Legacy v1 lazy snapshots are always rejected.
 *
 * Trust boundary: `.flksnap` payloads are unsigned (keyless SHA-256 integrity only) and base
 * declarations are NOT re-typechecked on load; callers MUST only supply trusted, externally
 * authenticated snapshot bytes (especially when allow_lazy_v2 = true).
 */
FlkSession *flk_session_from_snapshot_ex(
    const uint8_t *data,
    size_t len,
    bool allow_lazy_v2,
    uint32_t threads,
    uint8_t *err_buf,
    size_t err_buf_len
);

/*
 * Build and type-check a stateful session from a lean4export v3.1.0 NDJSON base buffer.
 * Returns NULL on error and writes err_buf.
 */
FlkSession *flk_session_from_ndjson_base(
    const uint8_t *data,
    size_t len,
    bool strict_arena,
    bool verify_builtins,
    uint32_t threads,
    uint8_t *err_buf,
    size_t err_buf_len
);

/* Return the number of base declarations in session (0 if session == NULL). */
uint64_t flk_session_base_decls(const FlkSession *session);

/*
 * Verify a KPRF\x01 proof overlay against a stateful FlkSession with unconditional
 * O(delta) rollback afterwards, populating FlkVerifyReport and optional buffers.
 */
int32_t flk_session_check_kproof(
    FlkSession *session,
    const uint8_t *data,
    size_t len,
    bool verify_builtins,
    uint32_t threads,
    FlkVerifyReport *report_out,
    uint8_t *err_code_buf,
    size_t err_code_buf_len,
    uint8_t *err_detail_buf,
    size_t err_detail_buf_len,
    uint8_t *axioms_buf,
    size_t axioms_buf_len
);

/* Free a FlkSession (NULL is a safe no-op). */
void flk_session_free(FlkSession *session);

/*
 * Create an incremental NDJSON verification stream (max_bytes == 0 uses default limit).
 * Release with flk_ndjson_stream_free.
 */
FlkNdjsonStream *flk_ndjson_stream_new(
    bool strict_arena,
    bool verify_builtins,
    uint32_t threads,
    uint64_t max_bytes
);

/* Push a chunk of NDJSON bytes into the stream (returns FLK_STATUS_ACCEPTED on ingest). */
int32_t flk_ndjson_stream_push(
    FlkNdjsonStream *stream,
    const uint8_t *data,
    size_t len,
    uint8_t *err_buf,
    size_t err_buf_len
);

/*
 * Finalize and verify the stream, populating FlkVerifyReport and optional buffers.
 * Calling finish twice returns FLK_STATUS_INVALID_ARG; caller must still call
 * flk_ndjson_stream_free().
 */
int32_t flk_ndjson_stream_finish(
    FlkNdjsonStream *stream,
    FlkVerifyReport *report_out,
    uint8_t *err_code_buf,
    size_t err_code_buf_len,
    uint8_t *err_detail_buf,
    size_t err_detail_buf_len,
    uint8_t *axioms_buf,
    size_t axioms_buf_len
);

/* Free a FlkNdjsonStream (NULL is a safe no-op). */
void flk_ndjson_stream_free(FlkNdjsonStream *stream);

#ifdef __cplusplus
}
#endif

#endif /* FLK_FFI_H */
