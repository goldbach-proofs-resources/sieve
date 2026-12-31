//! Experimental C ABI bindings for embedding `fast-lean-kernel`.
//!
//! All kernel verification logic remains 100% safe Rust in `flk-ir`, `flk-kernel`,
//! `flk-builtins-audit`, and `flk-frontend`; `unsafe` in this crate is strictly confined
//! to validating C pointer/length pairs and opaque handle ownership at the FFI boundary.
//!
//! **Panic policy**: `extern "C"` entrypoints abort the host process on unwind (and workspace
//! release builds additionally configure `panic = "abort"` with no `catch_unwind` across FFI).

#![deny(unsafe_op_in_unsafe_fn)]
#![cfg_attr(not(test), deny(clippy::wildcard_enum_match_arm))]

use core::ffi::c_char;
use core::mem::{align_of, MaybeUninit};

use flk_frontend::parse::ndjson::{check_ndjson_bytes_with_config, DirectNdjsonStream};
use flk_frontend::parse::olean_loader::DEFAULT_MAX_NDJSON_FILE_BYTES;
use flk_frontend::snapshot::decode_snapshot_bytes;
use flk_frontend::verify::{
    check_config, check_direct_and_collect_axioms, ndjson_error_to_outcome, policy_from_strict,
    verify_kproof_outcome, verify_ndjson_direct_outcome, VerifySession,
};
use flk_ir::types::KernelOutcome;
use flk_kernel::decl::CheckStats;

pub const FLK_STATUS_ACCEPTED: i32 = 0;
pub const FLK_STATUS_REJECTED: i32 = 1;
pub const FLK_STATUS_DECLINED: i32 = 2;
pub const FLK_STATUS_INVALID_ARG: i32 = -1;

const VERSION_CSTR: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();

/// Structured verification report returned by `flk_*_report`, `flk_session_check_kproof`, and
/// `flk_ndjson_stream_finish`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct FlkVerifyReport {
    /// Status code (`FLK_STATUS_ACCEPTED`, `FLK_STATUS_REJECTED`, `FLK_STATUS_DECLINED`, or
    /// `FLK_STATUS_INVALID_ARG`).
    pub status: i32,
    /// Total declarations observed in the verified input or `.kproof` delta.
    pub total_decls: u64,
    /// Safe declarations verified by the kernel.
    pub safe_checked: u64,
    /// Number of distinct axioms in the transitive axiom list (`0` when not accepted).
    pub used_axioms_count: u64,
    /// Untruncated UTF-8 byte length (excluding NUL) of the error code (`0` when accepted).
    pub err_code_len: usize,
    /// Untruncated UTF-8 byte length (excluding NUL) of the error detail (`0` when accepted).
    pub err_detail_len: usize,
    /// Untruncated UTF-8 byte length (excluding NUL) of the `\n`-separated `used_axioms` payload.
    pub used_axioms_len: usize,
}

/// Opaque stateful verification session holding a pre-verified base environment (`GlobalArena` +
/// `V2Session`) so repeated `.kproof` overlays check in O(delta) time with atomic rollback.
pub struct FlkSession(VerifySession);

/// Opaque incremental NDJSON stream parser lowering chunks directly into `DirectProgram`.
pub struct FlkNdjsonStream {
    inner: Option<DirectNdjsonStream>,
    strict_arena: bool,
    verify_builtins: bool,
    threads: u32,
}

fn write_err(err_buf: Option<&mut [MaybeUninit<u8>]>, msg: &str) {
    let Some(buf) = err_buf else {
        return;
    };
    if buf.is_empty() {
        return;
    }
    let max_copy = buf.len() - 1;
    let mut n = msg.len().min(max_copy);
    while n > 0 && !msg.is_char_boundary(n) {
        n -= 1;
    }
    let src = &msg.as_bytes()[..n];
    for (dst, &byte) in buf[..n].iter_mut().zip(src.iter()) {
        dst.write(byte);
    }
    buf[n].write(0);
}

fn map_outcome(outcome: KernelOutcome, err_buf: Option<&mut [MaybeUninit<u8>]>) -> i32 {
    match outcome {
        KernelOutcome::Accepted => {
            write_err(err_buf, "");
            FLK_STATUS_ACCEPTED
        }
        KernelOutcome::Rejected(err) => {
            write_err(err_buf, &format!("{}: {}", err.code, err.detail));
            FLK_STATUS_REJECTED
        }
        KernelOutcome::Declined(reason) => {
            write_err(err_buf, &reason);
            FLK_STATUS_DECLINED
        }
    }
}

fn resolve_snapshot_threads(threads: u32) -> usize {
    if threads == 0 {
        std::thread::available_parallelism().map_or(1, usize::from)
    } else {
        threads as usize
    }
}

#[allow(clippy::too_many_arguments)]
fn finalize_report(
    outcome: KernelOutcome,
    stats: CheckStats,
    axioms: &[String],
    report_slot: Option<&mut MaybeUninit<FlkVerifyReport>>,
    err_code_buf: Option<&mut [MaybeUninit<u8>]>,
    err_detail_buf: Option<&mut [MaybeUninit<u8>]>,
    axioms_buf: Option<&mut [MaybeUninit<u8>]>,
) -> i32 {
    let (status, code, detail, axioms_joined, axioms_count) = match outcome {
        KernelOutcome::Accepted => {
            let joined = axioms.join("\n");
            (
                FLK_STATUS_ACCEPTED,
                String::new(),
                String::new(),
                joined,
                axioms.len() as u64,
            )
        }
        KernelOutcome::Rejected(err) => (
            FLK_STATUS_REJECTED,
            err.code.to_owned(),
            err.detail,
            String::new(),
            0,
        ),
        KernelOutcome::Declined(reason) => (
            FLK_STATUS_DECLINED,
            "DECLINED".to_string(),
            reason,
            String::new(),
            0,
        ),
    };
    write_err(err_code_buf, &code);
    write_err(err_detail_buf, &detail);
    write_err(axioms_buf, &axioms_joined);
    if let Some(slot) = report_slot {
        slot.write(FlkVerifyReport {
            status,
            total_decls: stats.total_decls as u64,
            safe_checked: stats.safe_checked as u64,
            used_axioms_count: axioms_count,
            err_code_len: code.len(),
            err_detail_len: detail.len(),
            used_axioms_len: axioms_joined.len(),
        });
    }
    status
}

fn finalize_invalid_arg_report(
    detail: &str,
    report_slot: Option<&mut MaybeUninit<FlkVerifyReport>>,
    err_code_buf: Option<&mut [MaybeUninit<u8>]>,
    err_detail_buf: Option<&mut [MaybeUninit<u8>]>,
    axioms_buf: Option<&mut [MaybeUninit<u8>]>,
) -> i32 {
    const CODE: &str = "INVALID_ARG";
    write_err(err_code_buf, CODE);
    write_err(err_detail_buf, detail);
    write_err(axioms_buf, "");
    if let Some(slot) = report_slot {
        slot.write(FlkVerifyReport {
            status: FLK_STATUS_INVALID_ARG,
            total_decls: 0,
            safe_checked: 0,
            used_axioms_count: 0,
            err_code_len: CODE.len(),
            err_detail_len: detail.len(),
            used_axioms_len: 0,
        });
    }
    FLK_STATUS_INVALID_ARG
}

/// Validate a C error buffer `(err_buf, err_buf_len)` and convert it into an optional writable
/// slice, returning `$on_invalid` early if `err_buf` is non-null with `len > isize::MAX`.
macro_rules! ffi_err_slice {
    ($err_buf:expr, $err_buf_len:expr, $on_invalid:expr) => {{
        let buf = $err_buf;
        let len = $err_buf_len;
        if buf.is_null() || len == 0 {
            None
        } else if len > isize::MAX as usize {
            return $on_invalid;
        } else {
            // SAFETY: Caller guarantees `err_buf` is valid for `err_buf_len` writable (possibly
            // uninitialized) bytes and does not alias input buffers.
            Some(unsafe { std::slice::from_raw_parts_mut(buf.cast::<MaybeUninit<u8>>(), len) })
        }
    }};
}

/// Validate a C input byte buffer `(data, len)` for entrypoints that report errors via `err_slice`.
macro_rules! ffi_input_bytes {
    ($data:expr, $len:expr, $err_slice:expr, $on_invalid:expr) => {{
        let data = $data;
        let len = $len;
        if len == 0 {
            &[][..]
        } else if data.is_null() {
            write_err(
                $err_slice,
                "INVALID_ARG: null data pointer with non-zero length",
            );
            return $on_invalid;
        } else if len > isize::MAX as usize {
            write_err($err_slice, "INVALID_ARG: data length exceeds isize::MAX");
            return $on_invalid;
        } else {
            // SAFETY: Caller guarantees `data` is valid for `len` readable, immutable bytes.
            unsafe { std::slice::from_raw_parts(data, len) }
        }
    }};
}

/// Validate structured report output pointers (`report_out`, `err_code_buf`, `err_detail_buf`,
/// `axioms_buf`) and yield `(report_slot, code_slice, detail_slice, axioms_slice)`.
macro_rules! ffi_report_outputs {
    (
        $report_out:expr,
        $err_code_buf:expr,
        $err_code_buf_len:expr,
        $err_detail_buf:expr,
        $err_detail_buf_len:expr,
        $axioms_buf:expr,
        $axioms_buf_len:expr
    ) => {{
        let report_out = $report_out;
        let err_code_buf = $err_code_buf;
        let err_code_buf_len = $err_code_buf_len;
        let err_detail_buf = $err_detail_buf;
        let err_detail_buf_len = $err_detail_buf_len;
        let axioms_buf = $axioms_buf;
        let axioms_buf_len = $axioms_buf_len;
        if (!err_code_buf.is_null() && err_code_buf_len > isize::MAX as usize)
            || (!err_detail_buf.is_null() && err_detail_buf_len > isize::MAX as usize)
            || (!axioms_buf.is_null() && axioms_buf_len > isize::MAX as usize)
            || (!report_out.is_null()
                && !(report_out as usize).is_multiple_of(align_of::<FlkVerifyReport>()))
        {
            return FLK_STATUS_INVALID_ARG;
        }
        let code_slice = if err_code_buf.is_null() || err_code_buf_len == 0 {
            None
        } else {
            // SAFETY: Caller guarantees valid writable output buffer not aliasing other buffers.
            Some(unsafe {
                std::slice::from_raw_parts_mut(
                    err_code_buf.cast::<MaybeUninit<u8>>(),
                    err_code_buf_len,
                )
            })
        };
        let detail_slice = if err_detail_buf.is_null() || err_detail_buf_len == 0 {
            None
        } else {
            // SAFETY: Caller guarantees valid writable output buffer not aliasing other buffers.
            Some(unsafe {
                std::slice::from_raw_parts_mut(
                    err_detail_buf.cast::<MaybeUninit<u8>>(),
                    err_detail_buf_len,
                )
            })
        };
        let axioms_slice = if axioms_buf.is_null() || axioms_buf_len == 0 {
            None
        } else {
            // SAFETY: Caller guarantees valid writable output buffer not aliasing other buffers.
            Some(unsafe {
                std::slice::from_raw_parts_mut(
                    axioms_buf.cast::<MaybeUninit<u8>>(),
                    axioms_buf_len,
                )
            })
        };
        let report_slot = if report_out.is_null() {
            None
        } else {
            // SAFETY: `report_out` is non-null, properly aligned, and caller guarantees writable slot.
            Some(
                &mut unsafe {
                    std::slice::from_raw_parts_mut(
                        report_out.cast::<MaybeUninit<FlkVerifyReport>>(),
                        1,
                    )
                }[0],
            )
        };
        (report_slot, code_slice, detail_slice, axioms_slice)
    }};
}

/// Validate a C input byte buffer `(data, len)` for structured report entrypoints.
macro_rules! ffi_report_input_bytes {
    ($data:expr, $len:expr, $report_slot:expr, $code_slice:expr, $detail_slice:expr, $axioms_slice:expr) => {{
        let data = $data;
        let len = $len;
        if len == 0 {
            &[][..]
        } else if data.is_null() {
            return finalize_invalid_arg_report(
                "null data pointer with non-zero length",
                $report_slot,
                $code_slice,
                $detail_slice,
                $axioms_slice,
            );
        } else if len > isize::MAX as usize {
            return finalize_invalid_arg_report(
                "data length exceeds isize::MAX",
                $report_slot,
                $code_slice,
                $detail_slice,
                $axioms_slice,
            );
        } else {
            // SAFETY: Caller guarantees `data` is valid for `len` readable, immutable bytes.
            unsafe { std::slice::from_raw_parts(data, len) }
        }
    }};
}

/// Return a NUL-terminated static UTF-8 version string (`CARGO_PKG_VERSION`).
#[no_mangle]
pub extern "C" fn flk_version() -> *const c_char {
    VERSION_CSTR.as_ptr().cast::<c_char>()
}

/// Verify a `lean4export` v3.1.0 NDJSON buffer in memory.
///
/// Any panic across the `extern "C"` ABI boundary aborts the host process (Rust 1.81+ `extern "C"`
/// ABI semantics, in addition to release `panic = "abort"`).
///
/// # Safety
/// - `err_buf` / `err_buf_len` is checked first: when `err_buf` is non-null and
///   `err_buf_len > isize::MAX as usize`, the function returns `FLK_STATUS_INVALID_ARG` without
///   touching `err_buf`. Otherwise, when `err_buf` is non-null and `err_buf_len > 0`, `err_buf`
///   must point to `err_buf_len` writable (possibly uninitialized) bytes within a single
///   allocated object, valid and not concurrently read or written by other threads for the
///   duration of the call, and must not overlap `data`.
/// - When `len == 0`, `data` may be null. When `len > 0`: if `data` is null or
///   `len > isize::MAX as usize`, the function returns `FLK_STATUS_INVALID_ARG` (and writes a
///   diagnostic into `err_buf` when valid); otherwise `data` must point to `len` initialized,
///   readable bytes within a single allocated object, valid and not concurrently mutated for the
///   duration of the call.
#[no_mangle]
pub unsafe extern "C" fn flk_verify_ndjson(
    data: *const u8,
    len: usize,
    strict_arena: bool,
    threads: u32,
    err_buf: *mut u8,
    err_buf_len: usize,
) -> i32 {
    let err_slice = ffi_err_slice!(err_buf, err_buf_len, FLK_STATUS_INVALID_ARG);
    let bytes = ffi_input_bytes!(data, len, err_slice, FLK_STATUS_INVALID_ARG);
    let (outcome, _) =
        check_ndjson_bytes_with_config(bytes, check_config(strict_arena, threads as usize));
    map_outcome(outcome, err_slice)
}

/// Verify a `lean4export` v3.1.0 NDJSON buffer and populate a structured [`FlkVerifyReport`] plus
/// optional UTF-8 error code, error detail, and newline-separated axiom buffers.
///
/// # Safety
/// - Output buffers (`err_code_buf`, `err_detail_buf`, `axioms_buf`) and `report_out` are
///   validated first; any non-null buffer with `len > isize::MAX`, or any non-null misaligned
///   `report_out`, returns `FLK_STATUS_INVALID_ARG` without writing to outputs.
/// - Non-null output buffers with non-zero lengths must point to distinct, writable (possibly
///   uninitialized) regions not overlapping each other or `data`.
/// - `data` / `len` obeys the same precondition as [`flk_verify_ndjson`].
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn flk_verify_ndjson_report(
    data: *const u8,
    len: usize,
    strict_arena: bool,
    verify_builtins: bool,
    threads: u32,
    report_out: *mut FlkVerifyReport,
    err_code_buf: *mut u8,
    err_code_buf_len: usize,
    err_detail_buf: *mut u8,
    err_detail_buf_len: usize,
    axioms_buf: *mut u8,
    axioms_buf_len: usize,
) -> i32 {
    let (report_slot, code_slice, detail_slice, axioms_slice) = ffi_report_outputs!(
        report_out,
        err_code_buf,
        err_code_buf_len,
        err_detail_buf,
        err_detail_buf_len,
        axioms_buf,
        axioms_buf_len
    );
    let bytes = ffi_report_input_bytes!(
        data,
        len,
        report_slot,
        code_slice,
        detail_slice,
        axioms_slice
    );
    let (outcome, stats, axioms) =
        verify_ndjson_direct_outcome(bytes, strict_arena, verify_builtins, threads as usize);
    finalize_report(
        outcome,
        stats,
        &axioms,
        report_slot,
        code_slice,
        detail_slice,
        axioms_slice,
    )
}

/// Verify a standalone `KPRF\x01` binary proof bundle in memory.
///
/// Any panic across the `extern "C"` ABI boundary aborts the host process (Rust 1.81+ `extern "C"`
/// ABI semantics, in addition to release `panic = "abort"`).
///
/// # Safety
/// - `err_buf` / `err_buf_len` is checked first: when `err_buf` is non-null and
///   `err_buf_len > isize::MAX as usize`, the function returns `FLK_STATUS_INVALID_ARG` without
///   touching `err_buf`. Otherwise, when `err_buf` is non-null and `err_buf_len > 0`, `err_buf`
///   must point to `err_buf_len` writable (possibly uninitialized) bytes within a single
///   allocated object, valid and not concurrently read or written by other threads for the
///   duration of the call, and must not overlap `data`.
/// - When `len == 0`, `data` may be null. When `len > 0`: if `data` is null or
///   `len > isize::MAX as usize`, the function returns `FLK_STATUS_INVALID_ARG` (and writes a
///   diagnostic into `err_buf` when valid); otherwise `data` must point to `len` initialized,
///   readable bytes within a single allocated object, valid and not concurrently mutated for the
///   duration of the call.
#[no_mangle]
pub unsafe extern "C" fn flk_verify_kproof(
    data: *const u8,
    len: usize,
    verify_builtins: bool,
    threads: u32,
    err_buf: *mut u8,
    err_buf_len: usize,
) -> i32 {
    let err_slice = ffi_err_slice!(err_buf, err_buf_len, FLK_STATUS_INVALID_ARG);
    let bytes = ffi_input_bytes!(data, len, err_slice, FLK_STATUS_INVALID_ARG);
    let (outcome, _, _) = verify_kproof_outcome(bytes, verify_builtins, threads as usize, false);
    map_outcome(outcome, err_slice)
}

/// Verify a standalone `KPRF\x01` binary proof bundle in memory and populate a structured
/// [`FlkVerifyReport`] plus optional error and axiom buffers.
///
/// # Safety
/// Same preconditions as [`flk_verify_ndjson_report`].
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn flk_verify_kproof_report(
    data: *const u8,
    len: usize,
    verify_builtins: bool,
    threads: u32,
    report_out: *mut FlkVerifyReport,
    err_code_buf: *mut u8,
    err_code_buf_len: usize,
    err_detail_buf: *mut u8,
    err_detail_buf_len: usize,
    axioms_buf: *mut u8,
    axioms_buf_len: usize,
) -> i32 {
    let (report_slot, code_slice, detail_slice, axioms_slice) = ffi_report_outputs!(
        report_out,
        err_code_buf,
        err_code_buf_len,
        err_detail_buf,
        err_detail_buf_len,
        axioms_buf,
        axioms_buf_len
    );
    let bytes = ffi_report_input_bytes!(
        data,
        len,
        report_slot,
        code_slice,
        detail_slice,
        axioms_slice
    );
    let (outcome, stats, axioms) =
        verify_kproof_outcome(bytes, verify_builtins, threads as usize, true);
    finalize_report(
        outcome,
        stats,
        &axioms,
        report_slot,
        code_slice,
        detail_slice,
        axioms_slice,
    )
}

/// Verify keyless SHA-256 integrity and structural arena bounds of an in-memory
/// `FLKSNAP\x01`/`FLKSNAP\x02` snapshot payload (does NOT re-typecheck declarations and does NOT
/// cryptographically authenticate the payload).
///
/// Any panic across the `extern "C"` ABI boundary aborts the host process (Rust 1.81+ `extern "C"`
/// ABI semantics, in addition to release `panic = "abort"`).
///
/// # Safety
/// - `err_buf` / `err_buf_len` is checked first: when `err_buf` is non-null and
///   `err_buf_len > isize::MAX as usize`, the function returns `FLK_STATUS_INVALID_ARG` without
///   touching `err_buf`. Otherwise, when `err_buf` is non-null and `err_buf_len > 0`, `err_buf`
///   must point to `err_buf_len` writable (possibly uninitialized) bytes within a single
///   allocated object, valid and not concurrently read or written by other threads for the
///   duration of the call, and must not overlap `data`.
/// - When `len == 0`, `data` may be null. When `len > 0`: if `data` is null or
///   `len > isize::MAX as usize`, the function returns `FLK_STATUS_INVALID_ARG` (and writes a
///   diagnostic into `err_buf` when valid); otherwise `data` must point to `len` initialized,
///   readable bytes within a single allocated object, valid and not concurrently mutated for the
///   duration of the call.
#[no_mangle]
pub unsafe extern "C" fn flk_verify_snapshot(
    data: *const u8,
    len: usize,
    threads: u32,
    err_buf: *mut u8,
    err_buf_len: usize,
) -> i32 {
    let err_slice = ffi_err_slice!(err_buf, err_buf_len, FLK_STATUS_INVALID_ARG);
    let bytes = ffi_input_bytes!(data, len, err_slice, FLK_STATUS_INVALID_ARG);
    match decode_snapshot_bytes(bytes, resolve_snapshot_threads(threads)) {
        Ok(_) => {
            write_err(err_slice, "");
            FLK_STATUS_ACCEPTED
        }
        Err(err) => map_outcome(KernelOutcome::Rejected(err), err_slice),
    }
}

/// Create an empty stateful [`FlkSession`]. Must be released with [`flk_session_free`].
#[no_mangle]
pub extern "C" fn flk_session_new_empty(strict_arena: bool) -> *mut FlkSession {
    Box::into_raw(Box::new(FlkSession(VerifySession::new_empty(strict_arena))))
}

/// Restore a stateful [`FlkSession`] from a trusted, pre-verified `FLKSNAP\x01`/`FLKSNAP\x02`
/// snapshot payload without re-typechecking base declarations. Returns `NULL` on failure (writing
/// a diagnostic into `err_buf` when valid). Non-null handles must be released with
/// [`flk_session_free`].
///
/// Trust boundary: `.flksnap` files are unsigned (keyless SHA-256 integrity only); only pass
/// trusted, authenticated snapshots produced by a trusted verifier.
///
/// # Safety
/// Same pointer/length preconditions for `data`/`len` and `err_buf`/`err_buf_len` as
/// [`flk_verify_snapshot`].
#[no_mangle]
pub unsafe extern "C" fn flk_session_from_snapshot(
    data: *const u8,
    len: usize,
    threads: u32,
    err_buf: *mut u8,
    err_buf_len: usize,
) -> *mut FlkSession {
    unsafe { flk_session_from_snapshot_ex(data, len, false, threads, err_buf, err_buf_len) }
}

/// Restore a stateful [`FlkSession`] from a trusted, pre-verified `FLKSNAP\x01`/`FLKSNAP\x02`
/// snapshot payload, optionally enabling verified `FLKSNAP\x02` `--lazy-proofs` bases carrying
/// `SEC_LAZY_META` (`allow_lazy_v2 = true`). Legacy v1 lazy snapshots without `SEC_LAZY_META`
/// remain unconditionally rejected.
///
/// Trust boundary: `.flksnap` files are unsigned (keyless SHA-256 integrity only) and base
/// declarations are not re-typechecked on load; only pass trusted, authenticated snapshots
/// (especially when `allow_lazy_v2 = true`).
///
/// # Safety
/// Same pointer/length preconditions for `data`/`len` and `err_buf`/`err_buf_len` as
/// [`flk_verify_snapshot`].
#[no_mangle]
pub unsafe extern "C" fn flk_session_from_snapshot_ex(
    data: *const u8,
    len: usize,
    allow_lazy_v2: bool,
    threads: u32,
    err_buf: *mut u8,
    err_buf_len: usize,
) -> *mut FlkSession {
    let err_slice = ffi_err_slice!(err_buf, err_buf_len, std::ptr::null_mut());
    let bytes = ffi_input_bytes!(data, len, err_slice, std::ptr::null_mut());
    match VerifySession::from_snapshot_bytes_with_options(
        bytes,
        resolve_snapshot_threads(threads),
        threads as usize,
        allow_lazy_v2,
    ) {
        Ok(session) => {
            write_err(err_slice, "");
            Box::into_raw(Box::new(FlkSession(session)))
        }
        Err(err) => {
            let (outcome, _) = *err;
            let _ = map_outcome(outcome, err_slice);
            std::ptr::null_mut()
        }
    }
}

/// Build and type-check a stateful [`FlkSession`] from a `lean4export` v3.1.0 NDJSON base payload.
/// Returns `NULL` on failure (writing a diagnostic into `err_buf` when valid). Non-null handles
/// must be released with [`flk_session_free`].
///
/// # Safety
/// Same pointer/length preconditions for `data`/`len` and `err_buf`/`err_buf_len` as
/// [`flk_verify_ndjson`].
#[no_mangle]
pub unsafe extern "C" fn flk_session_from_ndjson_base(
    data: *const u8,
    len: usize,
    strict_arena: bool,
    verify_builtins: bool,
    threads: u32,
    err_buf: *mut u8,
    err_buf_len: usize,
) -> *mut FlkSession {
    let err_slice = ffi_err_slice!(err_buf, err_buf_len, std::ptr::null_mut());
    let bytes = ffi_input_bytes!(data, len, err_slice, std::ptr::null_mut());
    match VerifySession::from_ndjson_bytes(bytes, strict_arena, verify_builtins, threads as usize) {
        Ok(session) => {
            write_err(err_slice, "");
            Box::into_raw(Box::new(FlkSession(session)))
        }
        Err(err) => {
            let (outcome, _) = *err;
            let _ = map_outcome(outcome, err_slice);
            std::ptr::null_mut()
        }
    }
}

/// Return the number of permanently committed base declarations in `session` (`0` if `session`
/// is null or misaligned).
///
/// # Safety
/// If non-null and aligned, `session` must point to a live [`FlkSession`] created by this library
/// and not concurrently mutated on another thread.
#[no_mangle]
pub unsafe extern "C" fn flk_session_base_decls(session: *const FlkSession) -> u64 {
    if session.is_null() || !(session as usize).is_multiple_of(align_of::<FlkSession>()) {
        return 0;
    }
    // SAFETY: Caller guarantees `session` points to a valid live `FlkSession`.
    let sess = &unsafe { std::slice::from_raw_parts(session, 1) }[0];
    sess.0.base_decls() as u64
}

/// Verify a `KPRF\x01` proof bundle against a stateful [`FlkSession`] and unconditionally roll
/// back all delta state afterwards.
///
/// # Safety
/// - `session` must be a non-null, aligned pointer to a live [`FlkSession`] not concurrently
///   accessed from another thread.
/// - All output buffers and `data`/`len` obey the preconditions of [`flk_verify_ndjson_report`].
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn flk_session_check_kproof(
    session: *mut FlkSession,
    data: *const u8,
    len: usize,
    verify_builtins: bool,
    threads: u32,
    report_out: *mut FlkVerifyReport,
    err_code_buf: *mut u8,
    err_code_buf_len: usize,
    err_detail_buf: *mut u8,
    err_detail_buf_len: usize,
    axioms_buf: *mut u8,
    axioms_buf_len: usize,
) -> i32 {
    let (report_slot, code_slice, detail_slice, axioms_slice) = ffi_report_outputs!(
        report_out,
        err_code_buf,
        err_code_buf_len,
        err_detail_buf,
        err_detail_buf_len,
        axioms_buf,
        axioms_buf_len
    );
    if session.is_null() || !(session as usize).is_multiple_of(align_of::<FlkSession>()) {
        return finalize_invalid_arg_report(
            "null or misaligned FlkSession handle",
            report_slot,
            code_slice,
            detail_slice,
            axioms_slice,
        );
    }
    let bytes = ffi_report_input_bytes!(
        data,
        len,
        report_slot,
        code_slice,
        detail_slice,
        axioms_slice
    );
    // SAFETY: `session` is non-null, properly aligned, and exclusively borrowed for this call.
    let sess = &mut unsafe { std::slice::from_raw_parts_mut(session, 1) }[0];
    let (outcome, stats, axioms) =
        sess.0
            .check_kproof_bytes_with_axioms(bytes, verify_builtins, threads as usize);
    finalize_report(
        outcome,
        stats,
        &axioms,
        report_slot,
        code_slice,
        detail_slice,
        axioms_slice,
    )
}

/// Destroy a [`FlkSession`] returned by `flk_session_*`. Passing `NULL` is a safe no-op.
///
/// # Safety
/// If non-null, `session` must be an owned handle previously returned by `flk_session_*` and must
/// not have already been freed or be accessed concurrently.
#[no_mangle]
pub unsafe extern "C" fn flk_session_free(session: *mut FlkSession) {
    if session.is_null() || !(session as usize).is_multiple_of(align_of::<FlkSession>()) {
        return;
    }
    // SAFETY: Caller transfers unique ownership of a Box-allocated `FlkSession`.
    drop(unsafe { Box::from_raw(session) });
}

/// Create an incremental NDJSON verification stream (`max_bytes == 0` uses the default limit).
/// Must be released with [`flk_ndjson_stream_free`].
#[no_mangle]
pub extern "C" fn flk_ndjson_stream_new(
    strict_arena: bool,
    verify_builtins: bool,
    threads: u32,
    max_bytes: u64,
) -> *mut FlkNdjsonStream {
    let limit = if max_bytes == 0 {
        DEFAULT_MAX_NDJSON_FILE_BYTES
    } else {
        max_bytes
    };
    Box::into_raw(Box::new(FlkNdjsonStream {
        inner: Some(DirectNdjsonStream::new(
            policy_from_strict(strict_arena),
            limit,
        )),
        strict_arena,
        verify_builtins,
        threads,
    }))
}

/// Push a chunk of NDJSON bytes into an incremental [`FlkNdjsonStream`].
///
/// Returns `FLK_STATUS_ACCEPTED` on successful ingest, `FLK_STATUS_INVALID_ARG` on invalid
/// pointer/length or already-finished stream, or `FLK_STATUS_REJECTED` / `FLK_STATUS_DECLINED`
/// on parse or limit failure.
///
/// # Safety
/// - `stream` must be a non-null, aligned pointer to a live [`FlkNdjsonStream`] not concurrently
///   accessed from another thread.
/// - `data`/`len` and `err_buf`/`err_buf_len` obey the preconditions of [`flk_verify_ndjson`].
#[no_mangle]
pub unsafe extern "C" fn flk_ndjson_stream_push(
    stream: *mut FlkNdjsonStream,
    data: *const u8,
    len: usize,
    err_buf: *mut u8,
    err_buf_len: usize,
) -> i32 {
    let err_slice = ffi_err_slice!(err_buf, err_buf_len, FLK_STATUS_INVALID_ARG);
    if stream.is_null() || !(stream as usize).is_multiple_of(align_of::<FlkNdjsonStream>()) {
        write_err(err_slice, "INVALID_ARG: null or misaligned FlkNdjsonStream");
        return FLK_STATUS_INVALID_ARG;
    }
    let bytes = ffi_input_bytes!(data, len, err_slice, FLK_STATUS_INVALID_ARG);
    // SAFETY: `stream` is non-null, properly aligned, and exclusively borrowed for this call.
    let st = &mut unsafe { std::slice::from_raw_parts_mut(stream, 1) }[0];
    let Some(inner) = st.inner.as_mut() else {
        write_err(err_slice, "INVALID_ARG: FlkNdjsonStream already finished");
        return FLK_STATUS_INVALID_ARG;
    };
    match inner.push(bytes) {
        Ok(()) => {
            write_err(err_slice, "");
            FLK_STATUS_ACCEPTED
        }
        Err(err) => map_outcome(ndjson_error_to_outcome(err), err_slice),
    }
}

/// Finalize and type-check an incremental [`FlkNdjsonStream`], populating [`FlkVerifyReport`] and
/// optional output buffers. Calling finish a second time returns `FLK_STATUS_INVALID_ARG`; callers
/// must still release the handle via [`flk_ndjson_stream_free`].
///
/// # Safety
/// - `stream` must be a non-null, aligned pointer to a live [`FlkNdjsonStream`] not concurrently
///   accessed from another thread.
/// - Output buffers obey the preconditions of [`flk_verify_ndjson_report`].
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn flk_ndjson_stream_finish(
    stream: *mut FlkNdjsonStream,
    report_out: *mut FlkVerifyReport,
    err_code_buf: *mut u8,
    err_code_buf_len: usize,
    err_detail_buf: *mut u8,
    err_detail_buf_len: usize,
    axioms_buf: *mut u8,
    axioms_buf_len: usize,
) -> i32 {
    let (report_slot, code_slice, detail_slice, axioms_slice) = ffi_report_outputs!(
        report_out,
        err_code_buf,
        err_code_buf_len,
        err_detail_buf,
        err_detail_buf_len,
        axioms_buf,
        axioms_buf_len
    );
    if stream.is_null() || !(stream as usize).is_multiple_of(align_of::<FlkNdjsonStream>()) {
        return finalize_invalid_arg_report(
            "null or misaligned FlkNdjsonStream handle",
            report_slot,
            code_slice,
            detail_slice,
            axioms_slice,
        );
    }
    // SAFETY: `stream` is non-null, properly aligned, and exclusively borrowed for this call.
    let st = &mut unsafe { std::slice::from_raw_parts_mut(stream, 1) }[0];
    let Some(inner) = st.inner.take() else {
        return finalize_invalid_arg_report(
            "FlkNdjsonStream already finished",
            report_slot,
            code_slice,
            detail_slice,
            axioms_slice,
        );
    };
    let (outcome, stats, axioms) = match inner.finish() {
        Ok(program) => check_direct_and_collect_axioms(
            &program,
            st.strict_arena,
            st.verify_builtins,
            st.threads as usize,
        ),
        Err(err) => (
            ndjson_error_to_outcome(err),
            CheckStats::default(),
            Vec::new(),
        ),
    };
    finalize_report(
        outcome,
        stats,
        &axioms,
        report_slot,
        code_slice,
        detail_slice,
        axioms_slice,
    )
}

/// Destroy a [`FlkNdjsonStream`] returned by [`flk_ndjson_stream_new`]. Passing `NULL` is a safe
/// no-op.
///
/// # Safety
/// If non-null, `stream` must be an owned handle previously returned by [`flk_ndjson_stream_new`]
/// and must not have already been freed or be accessed concurrently.
#[no_mangle]
pub unsafe extern "C" fn flk_ndjson_stream_free(stream: *mut FlkNdjsonStream) {
    if stream.is_null() || !(stream as usize).is_multiple_of(align_of::<FlkNdjsonStream>()) {
        return;
    }
    // SAFETY: Caller transfers unique ownership of a Box-allocated `FlkNdjsonStream`.
    drop(unsafe { Box::from_raw(stream) });
}

#[cfg(test)]
mod tests {
    use super::*;
    use flk_frontend::snapshot::SNAPSHOT_FLAG_LAZY_ELIDED_PROOFS;
    use flk_ir::arena::intern::GlobalArena;
    use flk_ir::types::NameId;
    use flk_kernel::CheckPolicy;
    use std::ffi::CStr;

    fn put_var_u64(out: &mut Vec<u8>, mut v: u64) {
        loop {
            let mut b = (v & 0x7f) as u8;
            v >>= 7;
            if v != 0 {
                b |= 0x80;
            }
            out.push(b);
            if v == 0 {
                break;
            }
        }
    }

    fn build_kproof_theorem(
        mod_name: &str,
        base_prop: &str,
        base_ax: &str,
        thm_name: &str,
        ill_typed: bool,
    ) -> Vec<u8> {
        let mut names = Vec::new();
        let push_str = |buf: &mut Vec<u8>, parent: u64, s: &str| {
            buf.push(1);
            put_var_u64(buf, parent);
            put_var_u64(buf, s.len() as u64);
            buf.extend_from_slice(s.as_bytes());
        };
        push_str(&mut names, 0, mod_name); // 1
        push_str(&mut names, 0, base_prop); // 2
        push_str(&mut names, 0, base_ax); // 3
        push_str(&mut names, 0, thm_name); // 4

        let mut exprs = Vec::new();
        // 0: Const(base_prop, [])
        exprs.push(2);
        put_var_u64(&mut exprs, 2);
        put_var_u64(&mut exprs, 0);
        // 1: Const(base_ax, [])
        exprs.push(2);
        put_var_u64(&mut exprs, 3);
        put_var_u64(&mut exprs, 0);
        // 2: Sort(0)
        exprs.push(1);
        put_var_u64(&mut exprs, 0);

        let mut consts = Vec::new();
        // Theorem tag = 0
        consts.push(0);
        put_var_u64(&mut consts, 4);
        put_var_u64(&mut consts, 0);
        put_var_u64(&mut consts, 0);
        put_var_u64(&mut consts, if ill_typed { 2 } else { 1 });
        put_var_u64(&mut consts, 1);
        put_var_u64(&mut consts, 4);

        let mut out = Vec::from(*b"KPRF\x01");
        put_var_u64(&mut out, 5);
        out.extend_from_slice(&names);
        put_var_u64(&mut out, 1);
        put_var_u64(&mut out, 3);
        out.extend_from_slice(&exprs);
        put_var_u64(&mut out, 1);
        put_var_u64(&mut out, 0);
        put_var_u64(&mut out, 1);
        out.extend_from_slice(&consts);
        out
    }

    fn build_standalone_kproof_with_axiom() -> Vec<u8> {
        let mut names = Vec::new();
        let push_str = |buf: &mut Vec<u8>, parent: u64, s: &str| {
            buf.push(1);
            put_var_u64(buf, parent);
            put_var_u64(buf, s.len() as u64);
            buf.extend_from_slice(s.as_bytes());
        };
        push_str(&mut names, 0, "M"); // 1
        push_str(&mut names, 0, "P"); // 2
        push_str(&mut names, 0, "ax"); // 3
        push_str(&mut names, 0, "t"); // 4

        let mut exprs = Vec::new();
        // 0: Sort(0)
        exprs.push(1);
        put_var_u64(&mut exprs, 0);
        // 1: Const(P, [])
        exprs.push(2);
        put_var_u64(&mut exprs, 2);
        put_var_u64(&mut exprs, 0);
        // 2: Const(ax, [])
        exprs.push(2);
        put_var_u64(&mut exprs, 3);
        put_var_u64(&mut exprs, 0);

        let mut consts = Vec::new();
        // Axiom P : Prop (tag 3)
        consts.push(3);
        put_var_u64(&mut consts, 2);
        put_var_u64(&mut consts, 0);
        put_var_u64(&mut consts, 0);
        consts.push(0);
        // Axiom ax : P (tag 3)
        consts.push(3);
        put_var_u64(&mut consts, 3);
        put_var_u64(&mut consts, 0);
        put_var_u64(&mut consts, 1);
        consts.push(0);
        // Theorem t : P := ax (tag 0)
        consts.push(0);
        put_var_u64(&mut consts, 4);
        put_var_u64(&mut consts, 0);
        put_var_u64(&mut consts, 1);
        put_var_u64(&mut consts, 2);
        put_var_u64(&mut consts, 1);
        put_var_u64(&mut consts, 4);

        let mut out = Vec::from(*b"KPRF\x01");
        put_var_u64(&mut out, 5);
        out.extend_from_slice(&names);
        put_var_u64(&mut out, 1);
        put_var_u64(&mut out, 3);
        out.extend_from_slice(&exprs);
        put_var_u64(&mut out, 1);
        put_var_u64(&mut out, 0);
        put_var_u64(&mut out, 3);
        out.extend_from_slice(&consts);
        out
    }

    #[test]
    fn ffi_version_and_ndjson_kproof_snapshot_contracts() {
        // SAFETY: `flk_version` returns a static NUL-terminated UTF-8 string.
        let ver = unsafe { CStr::from_ptr(flk_version()) }
            .to_str()
            .expect("valid UTF-8 version");
        assert!(!ver.is_empty());

        const ERR_CAP: usize = 256;
        let mut uninit_buf = [MaybeUninit::<u8>::uninit(); ERR_CAP];
        let err_ptr = uninit_buf.as_mut_ptr().cast::<u8>();
        let null_rc = unsafe { flk_verify_ndjson(std::ptr::null(), 10, true, 1, err_ptr, ERR_CAP) };
        assert_eq!(null_rc, FLK_STATUS_INVALID_ARG);
        let err_cstr = unsafe { CStr::from_ptr(err_ptr.cast::<c_char>()) }
            .to_str()
            .expect("valid UTF-8 error");
        assert!(err_cstr.starts_with("INVALID_ARG"));

        let valid = b"{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n\
                      {\"in\":1,\"str\":{\"pre\":0,\"str\":\"P\"}}\n\
                      {\"ie\":0,\"sort\":0}\n\
                      {\"axiom\":{\"name\":1,\"levelParams\":[],\"type\":0,\"isUnsafe\":false}}\n";
        let ok_rc =
            unsafe { flk_verify_ndjson(valid.as_ptr(), valid.len(), true, 1, err_ptr, ERR_CAP) };
        assert_eq!(ok_rc, FLK_STATUS_ACCEPTED);
        assert!(unsafe { CStr::from_ptr(err_ptr.cast::<c_char>()) }
            .to_bytes()
            .is_empty());

        let bad_kp = b"GARBAGE";
        let kp_rc =
            unsafe { flk_verify_kproof(bad_kp.as_ptr(), bad_kp.len(), true, 1, err_ptr, ERR_CAP) };
        assert_eq!(kp_rc, FLK_STATUS_REJECTED);
        assert!(!unsafe { CStr::from_ptr(err_ptr.cast::<c_char>()) }
            .to_bytes()
            .is_empty());

        let snap_rc =
            unsafe { flk_verify_snapshot(bad_kp.as_ptr(), bad_kp.len(), 0, err_ptr, ERR_CAP) };
        assert_eq!(snap_rc, FLK_STATUS_REJECTED);
    }

    #[test]
    fn ffi_null_empty_zero_err_buf_and_isize_overflow_boundaries() {
        let bad_bytes = b"GARBAGE";
        let over_isize = (isize::MAX as usize) + 1;

        // 1. Non-null `err_buf` with `err_buf_len == 0` must remain completely untouched.
        let mut sentinel = [0xA5u8; 8];
        let s_ptr = sentinel.as_mut_ptr();
        assert_eq!(
            unsafe { flk_verify_ndjson(bad_bytes.as_ptr(), bad_bytes.len(), true, 1, s_ptr, 0) },
            FLK_STATUS_REJECTED
        );
        assert_eq!(
            unsafe { flk_verify_kproof(bad_bytes.as_ptr(), bad_bytes.len(), true, 1, s_ptr, 0) },
            FLK_STATUS_REJECTED
        );
        assert_eq!(
            unsafe { flk_verify_snapshot(bad_bytes.as_ptr(), bad_bytes.len(), 1, s_ptr, 0) },
            FLK_STATUS_REJECTED
        );
        assert_eq!(sentinel, [0xA5u8; 8], "err_buf_len == 0 must not write");

        // 2. Null `err_buf` with `err_buf_len == 0` and `err_buf_len > 0` must not dereference.
        for err_len in [0usize, 64] {
            assert_eq!(
                unsafe {
                    flk_verify_ndjson(
                        bad_bytes.as_ptr(),
                        bad_bytes.len(),
                        true,
                        1,
                        std::ptr::null_mut(),
                        err_len,
                    )
                },
                FLK_STATUS_REJECTED
            );
            assert_eq!(
                unsafe {
                    flk_verify_kproof(
                        bad_bytes.as_ptr(),
                        bad_bytes.len(),
                        true,
                        1,
                        std::ptr::null_mut(),
                        err_len,
                    )
                },
                FLK_STATUS_REJECTED
            );
            assert_eq!(
                unsafe {
                    flk_verify_snapshot(
                        bad_bytes.as_ptr(),
                        bad_bytes.len(),
                        1,
                        std::ptr::null_mut(),
                        err_len,
                    )
                },
                FLK_STATUS_REJECTED
            );
        }

        // 3. `data == null` with `len == 0` is treated as empty slice `&[]` and rejected cleanly.
        const ERR_CAP: usize = 128;
        let mut err = [MaybeUninit::<u8>::uninit(); ERR_CAP];
        let err_ptr = err.as_mut_ptr().cast::<u8>();
        let read_non_empty_utf8 = |ptr: *const u8| -> String {
            let s = unsafe { CStr::from_ptr(ptr.cast::<c_char>()) }
                .to_str()
                .expect("diagnostic must be valid UTF-8");
            assert!(!s.is_empty(), "diagnostic must be non-empty");
            s.to_string()
        };
        assert_eq!(
            unsafe { flk_verify_ndjson(std::ptr::null(), 0, true, 1, err_ptr, ERR_CAP) },
            FLK_STATUS_REJECTED
        );
        let _ = read_non_empty_utf8(err_ptr);
        assert_eq!(
            unsafe { flk_verify_kproof(std::ptr::null(), 0, true, 1, err_ptr, ERR_CAP) },
            FLK_STATUS_REJECTED
        );
        let _ = read_non_empty_utf8(err_ptr);
        assert_eq!(
            unsafe { flk_verify_snapshot(std::ptr::null(), 0, 1, err_ptr, ERR_CAP) },
            FLK_STATUS_REJECTED
        );
        let _ = read_non_empty_utf8(err_ptr);

        // 3b. `data == null` with `len > 0` returns `FLK_STATUS_INVALID_ARG` across all 3 entrypoints.
        assert_eq!(
            unsafe { flk_verify_ndjson(std::ptr::null(), 10, true, 1, err_ptr, ERR_CAP) },
            FLK_STATUS_INVALID_ARG
        );
        assert!(read_non_empty_utf8(err_ptr).starts_with("INVALID_ARG"));
        assert_eq!(
            unsafe { flk_verify_kproof(std::ptr::null(), 10, true, 1, err_ptr, ERR_CAP) },
            FLK_STATUS_INVALID_ARG
        );
        assert!(read_non_empty_utf8(err_ptr).starts_with("INVALID_ARG"));
        assert_eq!(
            unsafe { flk_verify_snapshot(std::ptr::null(), 10, 1, err_ptr, ERR_CAP) },
            FLK_STATUS_INVALID_ARG
        );
        assert!(read_non_empty_utf8(err_ptr).starts_with("INVALID_ARG"));

        // 4. `len > isize::MAX` returns `FLK_STATUS_INVALID_ARG` across all 3 entrypoints.
        assert_eq!(
            unsafe { flk_verify_ndjson(bad_bytes.as_ptr(), over_isize, true, 1, err_ptr, ERR_CAP) },
            FLK_STATUS_INVALID_ARG
        );
        assert!(read_non_empty_utf8(err_ptr).contains("isize::MAX"));
        assert_eq!(
            unsafe { flk_verify_kproof(bad_bytes.as_ptr(), over_isize, true, 1, err_ptr, ERR_CAP) },
            FLK_STATUS_INVALID_ARG
        );
        assert!(read_non_empty_utf8(err_ptr).contains("isize::MAX"));
        assert_eq!(
            unsafe { flk_verify_snapshot(bad_bytes.as_ptr(), over_isize, 1, err_ptr, ERR_CAP) },
            FLK_STATUS_INVALID_ARG
        );
        assert!(read_non_empty_utf8(err_ptr).contains("isize::MAX"));

        // 5. `err_buf_len > isize::MAX` returns `FLK_STATUS_INVALID_ARG` and leaves `err_buf` untouched.
        let mut untouched = [0x5Au8; 8];
        let u_ptr = untouched.as_mut_ptr();
        assert_eq!(
            unsafe {
                flk_verify_ndjson(
                    bad_bytes.as_ptr(),
                    bad_bytes.len(),
                    true,
                    1,
                    u_ptr,
                    over_isize,
                )
            },
            FLK_STATUS_INVALID_ARG
        );
        assert_eq!(
            unsafe {
                flk_verify_kproof(
                    bad_bytes.as_ptr(),
                    bad_bytes.len(),
                    true,
                    1,
                    u_ptr,
                    over_isize,
                )
            },
            FLK_STATUS_INVALID_ARG
        );
        assert_eq!(
            unsafe {
                flk_verify_snapshot(bad_bytes.as_ptr(), bad_bytes.len(), 1, u_ptr, over_isize)
            },
            FLK_STATUS_INVALID_ARG
        );
        assert_eq!(
            untouched, [0x5Au8; 8],
            "err_buf_len > isize::MAX must leave err_buf untouched"
        );
    }

    #[test]
    fn write_err_truncates_on_utf8_scalar_boundaries() {
        let msg = "α→ℕ😀!";
        let expected_by_cap: &[(usize, &str)] = &[
            (1, ""),
            (2, ""),
            (3, "α"),
            (4, "α"),
            (5, "α"),
            (6, "α→"),
            (7, "α→"),
            (8, "α→"),
            (9, "α→ℕ"),
            (10, "α→ℕ"),
            (11, "α→ℕ"),
            (12, "α→ℕ"),
            (13, "α→ℕ😀"),
            (14, "α→ℕ😀!"),
            (16, "α→ℕ😀!"),
        ];
        for &(cap, expected) in expected_by_cap {
            let mut raw = vec![MaybeUninit::<u8>::uninit(); cap];
            write_err(Some(&mut raw), msg);
            let cstr = unsafe { CStr::from_ptr(raw.as_ptr().cast::<c_char>()) };
            let text = cstr
                .to_str()
                .expect("truncated diagnostic must be valid UTF-8");
            assert_eq!(text, expected, "cap={cap}");
            assert!(text.len() < cap);
        }
    }

    #[test]
    fn ffi_verify_ndjson_e2e_err_buf_len_one_and_utf8_truncation() {
        let bad_utf8_ndjson = concat!(
            "{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n",
            "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"α→ℕ😀\"}}\n",
            "{\"ie\":0,\"sort\":0}\n",
            "{\"def\":{\"name\":1,\"levelParams\":[],\"type\":0,\"value\":0,\"hints\":\"opaque\",\"safety\":\"safe\",\"all\":[1]}}\n"
        )
        .as_bytes();

        let mut full_buf = [MaybeUninit::<u8>::uninit(); 512];
        let full_ptr = full_buf.as_mut_ptr().cast::<u8>();
        let rc = unsafe {
            flk_verify_ndjson(
                bad_utf8_ndjson.as_ptr(),
                bad_utf8_ndjson.len(),
                true,
                1,
                full_ptr,
                512,
            )
        };
        assert_eq!(rc, FLK_STATUS_REJECTED);
        let full_msg = unsafe { CStr::from_ptr(full_ptr.cast::<c_char>()) }
            .to_str()
            .expect("full diagnostic must be valid UTF-8")
            .to_string();
        let needle = "α→ℕ😀";
        let needle_start = full_msg
            .find(needle)
            .unwrap_or_else(|| panic!("expected {needle:?} in diagnostic, got {full_msg:?}"));

        let mut one_plus_guard = [0xA5u8; 2];
        let one_rc = unsafe {
            flk_verify_ndjson(
                bad_utf8_ndjson.as_ptr(),
                bad_utf8_ndjson.len(),
                true,
                1,
                one_plus_guard.as_mut_ptr(),
                1,
            )
        };
        assert_eq!(one_rc, FLK_STATUS_REJECTED);
        assert_eq!(one_plus_guard[0], 0, "err_buf_len == 1 must write NUL");
        assert_eq!(
            one_plus_guard[1], 0xA5,
            "err_buf_len == 1 must not overwrite past capacity"
        );

        let sweep_start = needle_start.saturating_add(1);
        let sweep_end = needle_start + needle.len() + 2;
        for cap in sweep_start..=sweep_end {
            let mut raw = vec![MaybeUninit::<u8>::uninit(); cap];
            let ptr = raw.as_mut_ptr().cast::<u8>();
            let tr_rc = unsafe {
                flk_verify_ndjson(
                    bad_utf8_ndjson.as_ptr(),
                    bad_utf8_ndjson.len(),
                    true,
                    1,
                    ptr,
                    cap,
                )
            };
            assert_eq!(tr_rc, FLK_STATUS_REJECTED);
            let text = unsafe { CStr::from_ptr(ptr.cast::<c_char>()) }
                .to_str()
                .expect("truncated diagnostic across FFI must be valid UTF-8");
            assert!(
                full_msg.starts_with(text),
                "cap={cap}: {text:?} is not a prefix of {full_msg:?}"
            );
            assert!(text.len() < cap, "cap={cap}: missing NUL slack");
            if let Some(next_ch) = full_msg[text.len()..].chars().next() {
                assert!(
                    text.len() + next_ch.len_utf8() > cap - 1,
                    "cap={cap}: truncated too early before {next_ch:?}"
                );
            }
        }
    }

    #[test]
    fn ffi_report_entrypoints_populate_structured_counts_axioms_and_errors() {
        let valid_ndjson = concat!(
            "{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n",
            "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"P\"}}\n",
            "{\"in\":2,\"str\":{\"pre\":0,\"str\":\"axP\"}}\n",
            "{\"ie\":0,\"sort\":0}\n",
            "{\"ie\":1,\"const\":{\"name\":1,\"us\":[]}}\n",
            "{\"axiom\":{\"name\":1,\"levelParams\":[],\"type\":0,\"isUnsafe\":false}}\n",
            "{\"axiom\":{\"name\":2,\"levelParams\":[],\"type\":1,\"isUnsafe\":false}}\n",
        )
        .as_bytes();

        let mut report = FlkVerifyReport::default();
        let mut code = [MaybeUninit::<u8>::uninit(); 64];
        let mut detail = [MaybeUninit::<u8>::uninit(); 256];
        let mut axioms = [MaybeUninit::<u8>::uninit(); 256];

        let rc = unsafe {
            flk_verify_ndjson_report(
                valid_ndjson.as_ptr(),
                valid_ndjson.len(),
                true,
                true,
                1,
                &mut report,
                code.as_mut_ptr().cast::<u8>(),
                code.len(),
                detail.as_mut_ptr().cast::<u8>(),
                detail.len(),
                axioms.as_mut_ptr().cast::<u8>(),
                axioms.len(),
            )
        };
        assert_eq!(rc, FLK_STATUS_ACCEPTED);
        assert_eq!(report.status, FLK_STATUS_ACCEPTED);
        assert_eq!(report.total_decls, 2);
        assert_eq!(report.used_axioms_count, 2);
        assert_eq!(report.err_code_len, 0);
        assert_eq!(report.err_detail_len, 0);
        let axioms_str = unsafe { CStr::from_ptr(axioms.as_ptr().cast::<c_char>()) }
            .to_str()
            .unwrap();
        assert_eq!(axioms_str, "P\naxP");
        assert_eq!(report.used_axioms_len, axioms_str.len());

        // Standalone kproof report
        let kp = build_standalone_kproof_with_axiom();
        let rc_kp = unsafe {
            flk_verify_kproof_report(
                kp.as_ptr(),
                kp.len(),
                true,
                1,
                &mut report,
                code.as_mut_ptr().cast::<u8>(),
                code.len(),
                detail.as_mut_ptr().cast::<u8>(),
                detail.len(),
                axioms.as_mut_ptr().cast::<u8>(),
                axioms.len(),
            )
        };
        assert_eq!(rc_kp, FLK_STATUS_ACCEPTED);
        assert_eq!(report.total_decls, 3);
        assert_eq!(report.used_axioms_count, 2);
        let kp_ax = unsafe { CStr::from_ptr(axioms.as_ptr().cast::<c_char>()) }
            .to_str()
            .unwrap();
        assert_eq!(kp_ax, "P\nax");
    }

    #[test]
    fn ffi_session_lifecycle_ndjson_snapshot_kproof_rollback_and_null_safety() {
        use flk_frontend::snapshot::{encode_snapshot_bytes, SnapshotSaveOptions};
        use flk_ir::types::{Decl, LevelId, NameId};

        // Null free & null base_decls are safe no-ops.
        unsafe { flk_session_free(std::ptr::null_mut()) };
        assert_eq!(unsafe { flk_session_base_decls(std::ptr::null()) }, 0);

        let empty = flk_session_new_empty(true);
        assert!(!empty.is_null());
        assert_eq!(unsafe { flk_session_base_decls(empty) }, 0);
        unsafe { flk_session_free(empty) };

        let base_ndjson = concat!(
            "{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n",
            "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"P\"}}\n",
            "{\"in\":2,\"str\":{\"pre\":0,\"str\":\"axP\"}}\n",
            "{\"ie\":0,\"sort\":0}\n",
            "{\"ie\":1,\"const\":{\"name\":1,\"us\":[]}}\n",
            "{\"axiom\":{\"name\":1,\"levelParams\":[],\"type\":0,\"isUnsafe\":false}}\n",
            "{\"axiom\":{\"name\":2,\"levelParams\":[],\"type\":1,\"isUnsafe\":false}}\n",
        )
        .as_bytes();
        let mut err = [MaybeUninit::<u8>::uninit(); 256];
        let sess = unsafe {
            flk_session_from_ndjson_base(
                base_ndjson.as_ptr(),
                base_ndjson.len(),
                true,
                true,
                1,
                err.as_mut_ptr().cast::<u8>(),
                err.len(),
            )
        };
        assert!(!sess.is_null());
        assert_eq!(unsafe { flk_session_base_decls(sess) }, 2);

        let good_kp = build_kproof_theorem("M1", "P", "axP", "thm1", false);
        let bad_kp = build_kproof_theorem("M2", "P", "axP", "thm1", true);

        let mut report = FlkVerifyReport::default();
        let mut code = [MaybeUninit::<u8>::uninit(); 64];
        let mut detail = [MaybeUninit::<u8>::uninit(); 256];
        let mut axioms = [MaybeUninit::<u8>::uninit(); 256];

        // Null session handle rejected cleanly.
        assert_eq!(
            unsafe {
                flk_session_check_kproof(
                    std::ptr::null_mut(),
                    good_kp.as_ptr(),
                    good_kp.len(),
                    true,
                    1,
                    &mut report,
                    code.as_mut_ptr().cast::<u8>(),
                    code.len(),
                    detail.as_mut_ptr().cast::<u8>(),
                    detail.len(),
                    axioms.as_mut_ptr().cast::<u8>(),
                    axioms.len(),
                )
            },
            FLK_STATUS_INVALID_ARG
        );

        // Valid overlay accepted with transitive axioms, then rolled back.
        let rc_ok = unsafe {
            flk_session_check_kproof(
                sess,
                good_kp.as_ptr(),
                good_kp.len(),
                true,
                1,
                &mut report,
                code.as_mut_ptr().cast::<u8>(),
                code.len(),
                detail.as_mut_ptr().cast::<u8>(),
                detail.len(),
                axioms.as_mut_ptr().cast::<u8>(),
                axioms.len(),
            )
        };
        assert_eq!(rc_ok, FLK_STATUS_ACCEPTED);
        assert_eq!(report.used_axioms_count, 2);
        assert_eq!(
            unsafe { CStr::from_ptr(axioms.as_ptr().cast::<c_char>()) }
                .to_str()
                .unwrap(),
            "P\naxP"
        );
        assert_eq!(unsafe { flk_session_base_decls(sess) }, 2);

        // Ill-typed overlay rejected without poisoning base.
        let rc_bad = unsafe {
            flk_session_check_kproof(
                sess,
                bad_kp.as_ptr(),
                bad_kp.len(),
                true,
                1,
                &mut report,
                code.as_mut_ptr().cast::<u8>(),
                code.len(),
                detail.as_mut_ptr().cast::<u8>(),
                detail.len(),
                axioms.as_mut_ptr().cast::<u8>(),
                axioms.len(),
            )
        };
        assert_eq!(rc_bad, FLK_STATUS_REJECTED);
        assert!(report.err_code_len > 0);
        assert_eq!(unsafe { flk_session_base_decls(sess) }, 2);

        // Valid overlay still accepted after rejection.
        let rc_ok2 = unsafe {
            flk_session_check_kproof(
                sess,
                good_kp.as_ptr(),
                good_kp.len(),
                true,
                1,
                &mut report,
                code.as_mut_ptr().cast::<u8>(),
                code.len(),
                detail.as_mut_ptr().cast::<u8>(),
                detail.len(),
                axioms.as_mut_ptr().cast::<u8>(),
                axioms.len(),
            )
        };
        assert_eq!(rc_ok2, FLK_STATUS_ACCEPTED);
        unsafe { flk_session_free(sess) };

        // Snapshot-backed session
        let mut arena = GlobalArena::new_uninterned();
        let prop = arena.intern_sort(LevelId::ZERO);
        let n_p = arena.intern_name_str(NameId::ANONYMOUS, "P");
        let n_ax = arena.intern_name_str(NameId::ANONYMOUS, "axP");
        let e_p = arena.intern_const(n_p, &[]);
        arena.push_decl(Decl::Axiom {
            name: n_p,
            level_params: Box::default(),
            ty: prop,
            is_unsafe: false,
        });
        arena.push_decl(Decl::Axiom {
            name: n_ax,
            level_params: Box::default(),
            ty: e_p,
            is_unsafe: false,
        });
        let opts = SnapshotSaveOptions {
            policy: CheckPolicy::StrictArena,
            flags: 0,
            modules: &["Ffi.Snap".to_string()],
            provenance: &[],
            threads: 1,
        };
        let (snap_bytes, _) = encode_snapshot_bytes(&arena, &opts).expect("encode snapshot");
        let snap_sess = unsafe {
            flk_session_from_snapshot(
                snap_bytes.as_ptr(),
                snap_bytes.len(),
                1,
                err.as_mut_ptr().cast::<u8>(),
                err.len(),
            )
        };
        assert!(!snap_sess.is_null());
        assert_eq!(unsafe { flk_session_base_decls(snap_sess) }, 2);
        let rc_snap = unsafe {
            flk_session_check_kproof(
                snap_sess,
                good_kp.as_ptr(),
                good_kp.len(),
                true,
                1,
                &mut report,
                code.as_mut_ptr().cast::<u8>(),
                code.len(),
                detail.as_mut_ptr().cast::<u8>(),
                detail.len(),
                axioms.as_mut_ptr().cast::<u8>(),
                axioms.len(),
            )
        };
        assert_eq!(rc_snap, FLK_STATUS_ACCEPTED);
        unsafe { flk_session_free(snap_sess) };
    }

    #[test]
    fn ffi_ndjson_stream_chunked_push_finish_and_double_finish_guards() {
        unsafe { flk_ndjson_stream_free(std::ptr::null_mut()) };

        let payload = concat!(
            "{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n",
            "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"P\"}}\n",
            "{\"ie\":0,\"sort\":0}\n",
            "{\"axiom\":{\"name\":1,\"levelParams\":[],\"type\":0,\"isUnsafe\":false}}\n",
        )
        .as_bytes();

        let stream = flk_ndjson_stream_new(true, true, 1, 0);
        assert!(!stream.is_null());

        let mut err = [MaybeUninit::<u8>::uninit(); 128];
        // Feed byte-slices splitting mid-JSON line to exercise carryover + fast path.
        for chunk in payload.chunks(17) {
            let rc = unsafe {
                flk_ndjson_stream_push(
                    stream,
                    chunk.as_ptr(),
                    chunk.len(),
                    err.as_mut_ptr().cast::<u8>(),
                    err.len(),
                )
            };
            assert_eq!(rc, FLK_STATUS_ACCEPTED);
        }

        let mut report = FlkVerifyReport::default();
        let mut code = [MaybeUninit::<u8>::uninit(); 64];
        let mut detail = [MaybeUninit::<u8>::uninit(); 256];
        let mut axioms = [MaybeUninit::<u8>::uninit(); 128];
        let rc = unsafe {
            flk_ndjson_stream_finish(
                stream,
                &mut report,
                code.as_mut_ptr().cast::<u8>(),
                code.len(),
                detail.as_mut_ptr().cast::<u8>(),
                detail.len(),
                axioms.as_mut_ptr().cast::<u8>(),
                axioms.len(),
            )
        };
        assert_eq!(rc, FLK_STATUS_ACCEPTED);
        assert_eq!(report.total_decls, 1);
        assert_eq!(report.used_axioms_count, 1);
        assert_eq!(
            unsafe { CStr::from_ptr(axioms.as_ptr().cast::<c_char>()) }
                .to_str()
                .unwrap(),
            "P"
        );

        // Second push/finish on an already-finished stream must return FLK_STATUS_INVALID_ARG.
        assert_eq!(
            unsafe {
                flk_ndjson_stream_push(
                    stream,
                    payload.as_ptr(),
                    1,
                    err.as_mut_ptr().cast::<u8>(),
                    err.len(),
                )
            },
            FLK_STATUS_INVALID_ARG
        );
        assert_eq!(
            unsafe {
                flk_ndjson_stream_finish(
                    stream,
                    &mut report,
                    code.as_mut_ptr().cast::<u8>(),
                    code.len(),
                    detail.as_mut_ptr().cast::<u8>(),
                    detail.len(),
                    axioms.as_mut_ptr().cast::<u8>(),
                    axioms.len(),
                )
            },
            FLK_STATUS_INVALID_ARG
        );
        unsafe { flk_ndjson_stream_free(stream) };

        // Stream exceeding max_bytes rejects cleanly on push.
        let capped = flk_ndjson_stream_new(true, false, 1, 16);
        let rc_lim = unsafe {
            flk_ndjson_stream_push(
                capped,
                payload.as_ptr(),
                payload.len(),
                err.as_mut_ptr().cast::<u8>(),
                err.len(),
            )
        };
        assert_eq!(rc_lim, FLK_STATUS_REJECTED);
        unsafe { flk_ndjson_stream_free(capped) };
    }

    #[test]
    fn issue391_p0_ffi_session_rejects_lazy_snapshot_and_declines_smuggled_compiler_axiom() {
        use flk_frontend::snapshot::{encode_snapshot_bytes, SnapshotSaveOptions};
        use flk_ir::types::{Decl, LevelId};

        // 1. Lazy snapshot (`SNAPSHOT_FLAG_LAZY_ELIDED_PROOFS`) MUST be rejected fail-closed.
        let mut arena = GlobalArena::new_uninterned();
        let prop = arena.intern_sort(LevelId::ZERO);
        let n_p = arena.intern_name_str(NameId::ANONYMOUS, "P");
        arena.push_decl(Decl::Axiom {
            name: n_p,
            level_params: Box::default(),
            ty: prop,
            is_unsafe: false,
        });
        let opts = SnapshotSaveOptions {
            policy: CheckPolicy::OleanLibrary,
            flags: SNAPSHOT_FLAG_LAZY_ELIDED_PROOFS,
            modules: &["LazyBase".to_string()],
            provenance: &[],
            threads: 1,
        };
        let (lazy_snap, _) = encode_snapshot_bytes(&arena, &opts).expect("encode lazy snap");
        let mut err = [MaybeUninit::<u8>::uninit(); 256];
        let sess_null = unsafe {
            flk_session_from_snapshot(
                lazy_snap.as_ptr(),
                lazy_snap.len(),
                1,
                err.as_mut_ptr().cast::<u8>(),
                err.len(),
            )
        };
        assert!(sess_null.is_null(), "lazy snapshot must be rejected by FFI");
        let err_msg = unsafe { CStr::from_ptr(err.as_ptr().cast::<c_char>()) }
            .to_str()
            .unwrap();
        assert!(
            err_msg.contains("SNAPSHOT_LAZY_UNSUPPORTED_IN_DAEMON"),
            "unexpected lazy snapshot error: {err_msg}"
        );

        // 2. OleanLibrary base containing `Lean.ofReduceBool`: `.kproof` theorem referencing
        //    `Lean.ofReduceBool` MUST be Declined (status 2) with 0 returned axioms!
        let base_ndjson = concat!(
            "{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n",
            "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"Lean\"}}\n",
            "{\"in\":2,\"str\":{\"pre\":1,\"str\":\"ofReduceBool\"}}\n",
            "{\"in\":3,\"str\":{\"pre\":0,\"str\":\"P\"}}\n",
            "{\"ie\":0,\"sort\":0}\n",
            "{\"ie\":1,\"const\":{\"name\":3,\"us\":[]}}\n",
            "{\"axiom\":{\"name\":3,\"levelParams\":[],\"type\":0,\"isUnsafe\":false}}\n",
            "{\"axiom\":{\"name\":2,\"levelParams\":[],\"type\":1,\"isUnsafe\":false}}\n",
        )
        .as_bytes();
        let sess = unsafe {
            flk_session_from_ndjson_base(
                base_ndjson.as_ptr(),
                base_ndjson.len(),
                false,
                false,
                1,
                err.as_mut_ptr().cast::<u8>(),
                err.len(),
            )
        };
        assert!(
            !sess.is_null(),
            "OleanLibrary base with ofReduceBool must load"
        );

        let mut names = Vec::new();
        let push_str = |buf: &mut Vec<u8>, parent: u64, s: &str| {
            buf.push(1);
            put_var_u64(buf, parent);
            put_var_u64(buf, s.len() as u64);
            buf.extend_from_slice(s.as_bytes());
        };
        push_str(&mut names, 0, "Mod"); // 1
        push_str(&mut names, 0, "Lean"); // 2
        push_str(&mut names, 2, "ofReduceBool"); // 3
        push_str(&mut names, 0, "P"); // 4
        push_str(&mut names, 0, "SmuggleThm"); // 5

        let mut exprs = Vec::new();
        exprs.push(2);
        put_var_u64(&mut exprs, 4); // Const(P, [])
        put_var_u64(&mut exprs, 0);
        exprs.push(2);
        put_var_u64(&mut exprs, 3); // Const(Lean.ofReduceBool, [])
        put_var_u64(&mut exprs, 0);

        let mut consts = Vec::new();
        consts.push(0); // Theorem
        put_var_u64(&mut consts, 5);
        put_var_u64(&mut consts, 0);
        put_var_u64(&mut consts, 0);
        put_var_u64(&mut consts, 1);
        put_var_u64(&mut consts, 1);
        put_var_u64(&mut consts, 5);

        let mut kp = Vec::from(*b"KPRF\x01");
        put_var_u64(&mut kp, 6); // anon + 5 names
        kp.extend_from_slice(&names);
        put_var_u64(&mut kp, 1); // level zero
        put_var_u64(&mut kp, 2); // 2 exprs
        kp.extend_from_slice(&exprs);
        put_var_u64(&mut kp, 1); // module name = Mod
        put_var_u64(&mut kp, 0); // extras len
        put_var_u64(&mut kp, 1); // 1 constant
        kp.extend_from_slice(&consts);

        let mut report = FlkVerifyReport::default();
        let mut code = [MaybeUninit::<u8>::uninit(); 64];
        let mut detail = [MaybeUninit::<u8>::uninit(); 256];
        let mut axioms = [MaybeUninit::<u8>::uninit(); 256];
        let rc = unsafe {
            flk_session_check_kproof(
                sess,
                kp.as_ptr(),
                kp.len(),
                false,
                1,
                &mut report,
                code.as_mut_ptr().cast::<u8>(),
                code.len(),
                detail.as_mut_ptr().cast::<u8>(),
                detail.len(),
                axioms.as_mut_ptr().cast::<u8>(),
                axioms.len(),
            )
        };
        assert_eq!(
            rc, FLK_STATUS_DECLINED,
            "smuggled Lean.ofReduceBool must be Declined"
        );
        assert_eq!(report.used_axioms_count, 0);
        let det_str = unsafe { CStr::from_ptr(detail.as_ptr().cast::<c_char>()) }
            .to_str()
            .unwrap();
        assert!(
            det_str.contains("Lean.ofReduceBool"),
            "declined detail must mention Lean.ofReduceBool, got {det_str:?}"
        );
        unsafe { flk_session_free(sess) };
    }

    #[test]
    fn issue423_ffi_default_mode_rejects_forged_nat_add_false_and_accepts_benign_fallback() {
        let benign_prefix = concat!(
            "{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n",
            "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"False\"}}\n",
            "{\"in\":2,\"str\":{\"pre\":1,\"str\":\"rec\"}}\n",
            "{\"in\":3,\"str\":{\"pre\":0,\"str\":\"True\"}}\n",
            "{\"in\":4,\"str\":{\"pre\":3,\"str\":\"intro\"}}\n",
            "{\"in\":5,\"str\":{\"pre\":3,\"str\":\"rec\"}}\n",
            "{\"in\":6,\"str\":{\"pre\":0,\"str\":\"Eq\"}}\n",
            "{\"in\":7,\"str\":{\"pre\":6,\"str\":\"refl\"}}\n",
            "{\"in\":8,\"str\":{\"pre\":6,\"str\":\"rec\"}}\n",
            "{\"in\":9,\"str\":{\"pre\":0,\"str\":\"Nat\"}}\n",
            "{\"in\":10,\"str\":{\"pre\":9,\"str\":\"zero\"}}\n",
            "{\"in\":11,\"str\":{\"pre\":9,\"str\":\"succ\"}}\n",
            "{\"in\":12,\"str\":{\"pre\":9,\"str\":\"rec\"}}\n",
            "{\"in\":13,\"str\":{\"pre\":9,\"str\":\"add\"}}\n",
            "{\"in\":14,\"str\":{\"pre\":0,\"str\":\"isZero\"}}\n",
            "{\"in\":15,\"str\":{\"pre\":0,\"str\":\"zero_eq_add_one\"}}\n",
            "{\"in\":16,\"str\":{\"pre\":0,\"str\":\"evil\"}}\n",
            "{\"in\":17,\"str\":{\"pre\":0,\"str\":\"u\"}}\n",
            "{\"in\":18,\"str\":{\"pre\":0,\"str\":\"u_1\"}}\n",
            "{\"il\":1,\"succ\":0}\n",
            "{\"il\":2,\"param\":17}\n",
            "{\"il\":3,\"param\":18}\n",
            "{\"ie\":0,\"sort\":0}\n",
            "{\"ie\":1,\"sort\":1}\n",
            "{\"ie\":2,\"sort\":2}\n",
            "{\"ie\":3,\"sort\":3}\n",
            "{\"ie\":4,\"bvar\":0}\n",
            "{\"ie\":5,\"bvar\":1}\n",
            "{\"ie\":6,\"bvar\":2}\n",
            "{\"ie\":7,\"bvar\":3}\n",
            "{\"ie\":8,\"bvar\":4}\n",
            "{\"ie\":9,\"const\":{\"name\":1,\"us\":[]}}\n",
            "{\"ie\":10,\"forallE\":{\"name\":0,\"type\":9,\"body\":2,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":11,\"app\":{\"fn\":5,\"arg\":4}}\n",
            "{\"ie\":12,\"forallE\":{\"name\":0,\"type\":9,\"body\":11,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":13,\"forallE\":{\"name\":0,\"type\":10,\"body\":12,\"binderInfo\":\"default\"}}\n",
            "{\"inductive\":{\"types\":[{\"name\":1,\"levelParams\":[],\"type\":0,\"numParams\":0,\"numIndices\":0,\"all\":[1],\"ctors\":[],\"numNested\":0,\"isRec\":false,\"isUnsafe\":false,\"isReflexive\":false}],\"ctors\":[],\"recs\":[{\"name\":2,\"levelParams\":[17],\"type\":13,\"all\":[1],\"numParams\":0,\"numIndices\":0,\"numMotives\":1,\"numMinors\":0,\"rules\":[],\"k\":false,\"isUnsafe\":false}]}}\n",
            "{\"ie\":14,\"const\":{\"name\":3,\"us\":[]}}\n",
            "{\"ie\":15,\"const\":{\"name\":4,\"us\":[]}}\n",
            "{\"ie\":16,\"forallE\":{\"name\":0,\"type\":14,\"body\":2,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":17,\"app\":{\"fn\":4,\"arg\":15}}\n",
            "{\"ie\":18,\"app\":{\"fn\":6,\"arg\":4}}\n",
            "{\"ie\":19,\"forallE\":{\"name\":0,\"type\":14,\"body\":18,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":20,\"forallE\":{\"name\":0,\"type\":17,\"body\":19,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":21,\"forallE\":{\"name\":0,\"type\":16,\"body\":20,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":22,\"lam\":{\"name\":0,\"type\":17,\"body\":4,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":23,\"lam\":{\"name\":0,\"type\":16,\"body\":22,\"binderInfo\":\"default\"}}\n",
            "{\"inductive\":{\"types\":[{\"name\":3,\"levelParams\":[],\"type\":0,\"numParams\":0,\"numIndices\":0,\"all\":[3],\"ctors\":[4],\"numNested\":0,\"isRec\":false,\"isUnsafe\":false,\"isReflexive\":false}],\"ctors\":[{\"name\":4,\"levelParams\":[],\"type\":14,\"induct\":3,\"cidx\":0,\"numParams\":0,\"numFields\":0,\"isUnsafe\":false}],\"recs\":[{\"name\":5,\"levelParams\":[17],\"type\":21,\"all\":[3],\"numParams\":0,\"numIndices\":0,\"numMotives\":1,\"numMinors\":1,\"rules\":[{\"ctor\":4,\"nfields\":0,\"rhs\":23}],\"k\":true,\"isUnsafe\":false}]}}\n",
            "{\"ie\":24,\"const\":{\"name\":6,\"us\":[2]}}\n",
            "{\"ie\":25,\"const\":{\"name\":7,\"us\":[2]}}\n",
            "{\"ie\":26,\"forallE\":{\"name\":0,\"type\":5,\"body\":0,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":27,\"forallE\":{\"name\":0,\"type\":4,\"body\":26,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":28,\"forallE\":{\"name\":0,\"type\":2,\"body\":27,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":29,\"app\":{\"fn\":24,\"arg\":5}}\n",
            "{\"ie\":30,\"app\":{\"fn\":29,\"arg\":4}}\n",
            "{\"ie\":31,\"app\":{\"fn\":30,\"arg\":4}}\n",
            "{\"ie\":32,\"forallE\":{\"name\":0,\"type\":4,\"body\":31,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":33,\"forallE\":{\"name\":0,\"type\":2,\"body\":32,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":34,\"app\":{\"fn\":24,\"arg\":6}}\n",
            "{\"ie\":35,\"app\":{\"fn\":34,\"arg\":5}}\n",
            "{\"ie\":36,\"app\":{\"fn\":35,\"arg\":4}}\n",
            "{\"ie\":37,\"forallE\":{\"name\":0,\"type\":36,\"body\":3,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":38,\"forallE\":{\"name\":0,\"type\":5,\"body\":37,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":39,\"app\":{\"fn\":25,\"arg\":6}}\n",
            "{\"ie\":40,\"app\":{\"fn\":39,\"arg\":5}}\n",
            "{\"ie\":41,\"app\":{\"fn\":4,\"arg\":5}}\n",
            "{\"ie\":42,\"app\":{\"fn\":41,\"arg\":40}}\n",
            "{\"ie\":43,\"app\":{\"fn\":24,\"arg\":8}}\n",
            "{\"ie\":44,\"app\":{\"fn\":43,\"arg\":7}}\n",
            "{\"ie\":45,\"app\":{\"fn\":44,\"arg\":4}}\n",
            "{\"ie\":46,\"app\":{\"fn\":7,\"arg\":5}}\n",
            "{\"ie\":47,\"app\":{\"fn\":46,\"arg\":4}}\n",
            "{\"ie\":48,\"forallE\":{\"name\":0,\"type\":45,\"body\":47,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":49,\"forallE\":{\"name\":0,\"type\":7,\"body\":48,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":50,\"forallE\":{\"name\":0,\"type\":42,\"body\":49,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":51,\"forallE\":{\"name\":0,\"type\":38,\"body\":50,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":52,\"forallE\":{\"name\":0,\"type\":4,\"body\":51,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":53,\"forallE\":{\"name\":0,\"type\":2,\"body\":52,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":54,\"lam\":{\"name\":0,\"type\":42,\"body\":4,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":55,\"lam\":{\"name\":0,\"type\":38,\"body\":54,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":56,\"lam\":{\"name\":0,\"type\":4,\"body\":55,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":57,\"lam\":{\"name\":0,\"type\":2,\"body\":56,\"binderInfo\":\"default\"}}\n",
            "{\"inductive\":{\"types\":[{\"name\":6,\"levelParams\":[17],\"type\":28,\"numParams\":2,\"numIndices\":1,\"all\":[6],\"ctors\":[7],\"numNested\":0,\"isRec\":false,\"isUnsafe\":false,\"isReflexive\":false}],\"ctors\":[{\"name\":7,\"levelParams\":[17],\"type\":33,\"induct\":6,\"cidx\":0,\"numParams\":2,\"numFields\":0,\"isUnsafe\":false}],\"recs\":[{\"name\":8,\"levelParams\":[18,17],\"type\":53,\"all\":[6],\"numParams\":2,\"numIndices\":1,\"numMotives\":1,\"numMinors\":1,\"rules\":[{\"ctor\":7,\"nfields\":0,\"rhs\":57}],\"k\":true,\"isUnsafe\":false}]}}\n",
            "{\"ie\":58,\"const\":{\"name\":9,\"us\":[]}}\n",
            "{\"ie\":59,\"const\":{\"name\":10,\"us\":[]}}\n",
            "{\"ie\":60,\"const\":{\"name\":11,\"us\":[]}}\n",
            "{\"ie\":61,\"const\":{\"name\":12,\"us\":[2]}}\n",
            "{\"ie\":62,\"forallE\":{\"name\":0,\"type\":58,\"body\":58,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":63,\"forallE\":{\"name\":0,\"type\":58,\"body\":2,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":64,\"app\":{\"fn\":4,\"arg\":59}}\n",
            "{\"ie\":65,\"app\":{\"fn\":6,\"arg\":4}}\n",
            "{\"ie\":66,\"app\":{\"fn\":60,\"arg\":5}}\n",
            "{\"ie\":67,\"app\":{\"fn\":7,\"arg\":66}}\n",
            "{\"ie\":68,\"forallE\":{\"name\":0,\"type\":65,\"body\":67,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":69,\"forallE\":{\"name\":0,\"type\":58,\"body\":68,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":70,\"app\":{\"fn\":7,\"arg\":4}}\n",
            "{\"ie\":71,\"forallE\":{\"name\":0,\"type\":58,\"body\":70,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":72,\"forallE\":{\"name\":0,\"type\":69,\"body\":71,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":73,\"forallE\":{\"name\":0,\"type\":64,\"body\":72,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":74,\"forallE\":{\"name\":0,\"type\":63,\"body\":73,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":75,\"lam\":{\"name\":0,\"type\":69,\"body\":5,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":76,\"lam\":{\"name\":0,\"type\":64,\"body\":75,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":77,\"lam\":{\"name\":0,\"type\":63,\"body\":76,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":78,\"app\":{\"fn\":61,\"arg\":7}}\n",
            "{\"ie\":79,\"app\":{\"fn\":78,\"arg\":6}}\n",
            "{\"ie\":80,\"app\":{\"fn\":79,\"arg\":5}}\n",
            "{\"ie\":81,\"app\":{\"fn\":80,\"arg\":4}}\n",
            "{\"ie\":82,\"app\":{\"fn\":5,\"arg\":4}}\n",
            "{\"ie\":83,\"app\":{\"fn\":82,\"arg\":81}}\n",
            "{\"ie\":84,\"lam\":{\"name\":0,\"type\":58,\"body\":83,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":85,\"lam\":{\"name\":0,\"type\":69,\"body\":84,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":86,\"lam\":{\"name\":0,\"type\":64,\"body\":85,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":87,\"lam\":{\"name\":0,\"type\":63,\"body\":86,\"binderInfo\":\"default\"}}\n",
            "{\"inductive\":{\"types\":[{\"name\":9,\"levelParams\":[],\"type\":1,\"numParams\":0,\"numIndices\":0,\"all\":[9],\"ctors\":[10,11],\"numNested\":0,\"isRec\":true,\"isUnsafe\":false,\"isReflexive\":false}],\"ctors\":[{\"name\":10,\"levelParams\":[],\"type\":58,\"induct\":9,\"cidx\":0,\"numParams\":0,\"numFields\":0,\"isUnsafe\":false},{\"name\":11,\"levelParams\":[],\"type\":62,\"induct\":9,\"cidx\":1,\"numParams\":0,\"numFields\":1,\"isUnsafe\":false}],\"recs\":[{\"name\":12,\"levelParams\":[17],\"type\":74,\"all\":[9],\"numParams\":0,\"numIndices\":0,\"numMotives\":1,\"numMinors\":2,\"rules\":[{\"ctor\":10,\"nfields\":0,\"rhs\":77},{\"ctor\":11,\"nfields\":1,\"rhs\":87}],\"k\":false,\"isUnsafe\":false}]}}\n",
            "{\"ie\":88,\"forallE\":{\"name\":0,\"type\":58,\"body\":62,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":89,\"lam\":{\"name\":0,\"type\":58,\"body\":59,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":90,\"lam\":{\"name\":0,\"type\":58,\"body\":89,\"binderInfo\":\"default\"}}\n",
            "{\"def\":{\"name\":13,\"levelParams\":[],\"type\":88,\"value\":90,\"hints\":{\"regular\":1},\"safety\":\"safe\",\"all\":[13]}}\n",
            "{\"ie\":91,\"const\":{\"name\":12,\"us\":[1]}}\n",
            "{\"ie\":92,\"forallE\":{\"name\":0,\"type\":58,\"body\":0,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":93,\"lam\":{\"name\":0,\"type\":58,\"body\":0,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":94,\"lam\":{\"name\":0,\"type\":0,\"body\":9,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":95,\"lam\":{\"name\":0,\"type\":58,\"body\":94,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":96,\"app\":{\"fn\":91,\"arg\":93}}\n",
            "{\"ie\":97,\"app\":{\"fn\":96,\"arg\":14}}\n",
            "{\"ie\":98,\"app\":{\"fn\":97,\"arg\":95}}\n",
            "{\"ie\":99,\"app\":{\"fn\":98,\"arg\":4}}\n",
            "{\"ie\":100,\"lam\":{\"name\":0,\"type\":58,\"body\":99,\"binderInfo\":\"default\"}}\n",
            "{\"def\":{\"name\":14,\"levelParams\":[],\"type\":92,\"value\":100,\"hints\":{\"regular\":2},\"safety\":\"safe\",\"all\":[14]}}\n",
            "{\"ie\":101,\"const\":{\"name\":6,\"us\":[1]}}\n",
            "{\"ie\":102,\"const\":{\"name\":7,\"us\":[1]}}\n",
            "{\"ie\":103,\"const\":{\"name\":13,\"us\":[]}}\n",
            "{\"ie\":104,\"natVal\":\"0\"}\n",
            "{\"ie\":105,\"natVal\":\"1\"}\n",
            "{\"ie\":106,\"natVal\":\"2\"}\n",
            "{\"ie\":107,\"app\":{\"fn\":103,\"arg\":4}}\n",
            "{\"ie\":108,\"app\":{\"fn\":107,\"arg\":105}}\n",
            "{\"ie\":109,\"app\":{\"fn\":101,\"arg\":58}}\n",
            "{\"ie\":110,\"app\":{\"fn\":109,\"arg\":104}}\n",
            "{\"ie\":111,\"app\":{\"fn\":110,\"arg\":108}}\n",
            "{\"ie\":112,\"forallE\":{\"name\":0,\"type\":58,\"body\":111,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":113,\"app\":{\"fn\":102,\"arg\":58}}\n",
            "{\"ie\":114,\"app\":{\"fn\":113,\"arg\":104}}\n",
            "{\"ie\":115,\"lam\":{\"name\":0,\"type\":58,\"body\":114,\"binderInfo\":\"default\"}}\n",
            "{\"thm\":{\"name\":15,\"levelParams\":[],\"type\":112,\"value\":115,\"all\":[15]}}\n",
        );
        let evil_suffix = concat!(
            "{\"ie\":116,\"const\":{\"name\":8,\"us\":[0,1]}}\n",
            "{\"ie\":117,\"const\":{\"name\":14,\"us\":[]}}\n",
            "{\"ie\":118,\"const\":{\"name\":15,\"us\":[]}}\n",
            "{\"ie\":119,\"app\":{\"fn\":110,\"arg\":4}}\n",
            "{\"ie\":120,\"app\":{\"fn\":117,\"arg\":5}}\n",
            "{\"ie\":121,\"lam\":{\"name\":0,\"type\":119,\"body\":120,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":122,\"lam\":{\"name\":0,\"type\":58,\"body\":121,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":123,\"app\":{\"fn\":118,\"arg\":105}}\n",
            "{\"ie\":124,\"app\":{\"fn\":116,\"arg\":58}}\n",
            "{\"ie\":125,\"app\":{\"fn\":124,\"arg\":104}}\n",
            "{\"ie\":126,\"app\":{\"fn\":125,\"arg\":122}}\n",
            "{\"ie\":127,\"app\":{\"fn\":126,\"arg\":15}}\n",
            "{\"ie\":128,\"app\":{\"fn\":127,\"arg\":106}}\n",
            "{\"ie\":129,\"app\":{\"fn\":128,\"arg\":123}}\n",
            "{\"thm\":{\"name\":16,\"levelParams\":[],\"type\":9,\"value\":129,\"all\":[16]}}\n",
        );
        let evil_ndjson = format!("{benign_prefix}{evil_suffix}");

        let mut err = [MaybeUninit::<u8>::uninit(); 256];
        let err_ptr = err.as_mut_ptr().cast::<u8>();

        // 1. Default FFI (`flk_verify_ndjson`, no `--verify-builtins`) MUST reject `evil : False`.
        let rc_evil = unsafe {
            flk_verify_ndjson(
                evil_ndjson.as_ptr(),
                evil_ndjson.len(),
                true,
                1,
                err_ptr,
                256,
            )
        };
        assert_eq!(
            rc_evil, FLK_STATUS_REJECTED,
            "FFI default mode must reject forged Nat.add -> False"
        );

        // 2. Default FFI MUST accept benign theorem over custom `Nat.add` (0 false reject).
        let rc_benign = unsafe {
            flk_verify_ndjson(
                benign_prefix.as_ptr(),
                benign_prefix.len(),
                true,
                1,
                err_ptr,
                256,
            )
        };
        assert_eq!(
            rc_benign, FLK_STATUS_ACCEPTED,
            "FFI default mode must accept benign theorem over custom Nat.add"
        );

        // 3. Stateful FFI session (`flk_session_from_ndjson_base`) with `verify_builtins=false`
        //    rejects `evil : False` and accepts benign fallback, while `verify_builtins=true`
        //    rejects the benign custom `Nat.add` with `BUILTIN_PIN_VIOLATION`.
        let sess_evil = unsafe {
            flk_session_from_ndjson_base(
                evil_ndjson.as_ptr(),
                evil_ndjson.len(),
                true,
                false,
                1,
                err_ptr,
                256,
            )
        };
        assert!(sess_evil.is_null());

        let sess_ok = unsafe {
            flk_session_from_ndjson_base(
                benign_prefix.as_ptr(),
                benign_prefix.len(),
                true,
                false,
                1,
                err_ptr,
                256,
            )
        };
        assert!(!sess_ok.is_null());
        unsafe { flk_session_free(sess_ok) };

        let sess_pin = unsafe {
            flk_session_from_ndjson_base(
                benign_prefix.as_ptr(),
                benign_prefix.len(),
                true,
                true,
                1,
                err_ptr,
                256,
            )
        };
        assert!(sess_pin.is_null());
        let msg = unsafe { CStr::from_ptr(err_ptr.cast::<c_char>()) }
            .to_str()
            .unwrap();
        assert!(
            msg.contains("BUILTIN_PIN_VIOLATION"),
            "expected BUILTIN_PIN_VIOLATION, got {msg:?}"
        );
    }

    #[test]
    fn issue574_ffi_session_from_snapshot_ex_supports_verified_lazy_v2_and_rejects_v1() {
        use flk_frontend::snapshot::{
            encode_snapshot_bytes, encode_snapshot_v2_bytes, SnapshotLazyMeta, SnapshotSaveOptions,
            SNAPSHOT_FLAG_LAZY_ELIDED_PROOFS,
        };
        use flk_ir::arena::intern::GlobalArena;
        use flk_ir::types::{Decl, LevelId, NameId};
        use flk_kernel::CheckPolicy;

        let mut arena = GlobalArena::new_uninterned();
        let prop = arena.intern_sort(LevelId::ZERO);
        let n_p = arena.intern_name_str(NameId::ANONYMOUS, "P");
        let n_sorry = arena.intern_name_str(NameId::ANONYMOUS, "sorryAx");
        let n_base_thm = arena.intern_name_str(NameId::ANONYMOUS, "BaseThm");
        let e_p = arena.intern_const(n_p, &[]);
        arena.push_decl(Decl::Axiom {
            name: n_p,
            level_params: Box::default(),
            ty: prop,
            is_unsafe: false,
        });
        arena.push_decl(Decl::Axiom {
            name: n_sorry,
            level_params: Box::default(),
            ty: e_p,
            is_unsafe: false,
        });
        arena.push_decl(Decl::Axiom {
            name: n_base_thm,
            level_params: Box::default(),
            ty: e_p,
            is_unsafe: false,
        });

        let opts = SnapshotSaveOptions {
            policy: CheckPolicy::OleanLibrary,
            flags: SNAPSHOT_FLAG_LAZY_ELIDED_PROOFS,
            modules: &["FfiLazyV2".to_string()],
            provenance: &[],
            threads: 1,
        };
        let lazy_meta = SnapshotLazyMeta {
            demoted_theorem_slots: vec![2],
            elided_proof_deps: vec![(2, vec![1])],
            stripped_val_deps: vec![(2, vec![1])],
        };
        let (v2_lazy, _) =
            encode_snapshot_v2_bytes(&arena, &opts, Some(&lazy_meta)).expect("encode v2 lazy");
        let (v1_lazy, _) = encode_snapshot_bytes(&arena, &opts).expect("encode v1 lazy");

        let mut err_buf = [0u8; 256];
        let v1_sess = unsafe {
            flk_session_from_snapshot_ex(
                v1_lazy.as_ptr(),
                v1_lazy.len(),
                true,
                1,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        assert!(v1_sess.is_null());
        let v1_msg = unsafe { CStr::from_ptr(err_buf.as_ptr().cast::<c_char>()) }
            .to_str()
            .unwrap();
        assert!(
            v1_msg.contains("SNAPSHOT_LAZY_V1_UNSUPPORTED"),
            "unexpected v1 msg: {v1_msg}"
        );

        let v2_sess = unsafe {
            flk_session_from_snapshot_ex(
                v2_lazy.as_ptr(),
                v2_lazy.len(),
                true,
                1,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        assert!(!v2_sess.is_null(), "v2 lazy session must succeed");
        assert_eq!(unsafe { flk_session_base_decls(v2_sess) }, 3);

        let kp = build_kproof_theorem("M", "P", "BaseThm", "UserThm", false);
        let mut rep = FlkVerifyReport::default();
        let mut code_buf = [0u8; 64];
        let mut detail_buf = [0u8; 256];
        let mut ax_buf = [0u8; 256];
        let rc = unsafe {
            flk_session_check_kproof(
                v2_sess,
                kp.as_ptr(),
                kp.len(),
                false,
                1,
                &mut rep,
                code_buf.as_mut_ptr(),
                code_buf.len(),
                detail_buf.as_mut_ptr(),
                detail_buf.len(),
                ax_buf.as_mut_ptr(),
                ax_buf.len(),
            )
        };
        assert_eq!(rc, FLK_STATUS_ACCEPTED);
        let axioms = unsafe { CStr::from_ptr(ax_buf.as_ptr().cast::<c_char>()) }
            .to_str()
            .unwrap();
        assert!(axioms.contains("sorryAx"), "axioms={axioms:?}");
        assert!(!axioms.contains("BaseThm"), "axioms={axioms:?}");
        unsafe { flk_session_free(v2_sess) };
    }
}
