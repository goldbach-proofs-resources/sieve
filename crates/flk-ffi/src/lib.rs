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

use flk_builtins_audit::{
    verify_builtins as audit_builtins, verify_builtins_direct as audit_builtins_direct,
    BuiltinsPinWatchlist,
};
use flk_frontend::parse::kproof::{load_kproof_bytes, load_kproof_overlay_daemon_bytes};
use flk_frontend::parse::ndjson::{
    check_ndjson_bytes_with_config, parse_ndjson, parse_ndjson_direct, DirectNdjsonStream,
};
use flk_frontend::parse::olean_loader::DEFAULT_MAX_NDJSON_FILE_BYTES;
use flk_frontend::parse::reexport::{collect_arena_axioms, collect_transitive_axioms_for_roots};
use flk_frontend::receipt::is_compiler_trust_axiom;
use flk_frontend::snapshot::{decode_snapshot_bytes, SNAPSHOT_FLAG_LAZY_ELIDED_PROOFS};
use flk_ir::arena::intern::GlobalArena;
use flk_ir::types::{KernelError, KernelOutcome, NameId};
use flk_kernel::decl::{
    topo_sort_arena_range_with_upgrades, topo_sort_olean_arena, CheckConfig, CheckStats,
};
use flk_kernel::{
    check_arena_v2, check_arena_v2_consuming, check_direct_program, CheckPolicy, DirectProgram,
    V2Session,
};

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
pub struct FlkSession {
    arena: GlobalArena,
    session: V2Session,
    base_builtins_verified: bool,
    watchlist: Option<BuiltinsPinWatchlist>,
}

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

fn policy_from_strict(strict_arena: bool) -> CheckPolicy {
    if strict_arena {
        CheckPolicy::StrictArena
    } else {
        CheckPolicy::OleanLibrary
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

fn check_direct_and_collect_axioms(
    program: &DirectProgram,
    strict_arena: bool,
    verify_builtins: bool,
    threads: u32,
) -> (KernelOutcome, CheckStats, Vec<String>) {
    let config = CheckConfig {
        num_threads: threads as usize,
        policy: policy_from_strict(strict_arena),
        ..CheckConfig::default()
    };
    let (mut outcome, stats) = check_direct_program(program, config);
    if verify_builtins && matches!(outcome, KernelOutcome::Accepted) {
        if let Err(err) = audit_builtins_direct(program) {
            outcome = KernelOutcome::Rejected(err);
        }
    }
    let axioms = if matches!(outcome, KernelOutcome::Accepted) {
        program.collect_axioms()
    } else {
        Vec::new()
    };
    (outcome, stats, axioms)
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
    let err_slice = if err_buf.is_null() || err_buf_len == 0 {
        None
    } else if err_buf_len > isize::MAX as usize {
        return FLK_STATUS_INVALID_ARG;
    } else {
        // SAFETY: Caller guarantees `err_buf` is valid for `err_buf_len` writable (possibly
        // uninitialized) bytes and does not alias `data`.
        Some(unsafe {
            std::slice::from_raw_parts_mut(err_buf.cast::<MaybeUninit<u8>>(), err_buf_len)
        })
    };
    let bytes = if len == 0 {
        &[][..]
    } else if data.is_null() {
        write_err(
            err_slice,
            "INVALID_ARG: null data pointer with non-zero length",
        );
        return FLK_STATUS_INVALID_ARG;
    } else if len > isize::MAX as usize {
        write_err(err_slice, "INVALID_ARG: data length exceeds isize::MAX");
        return FLK_STATUS_INVALID_ARG;
    } else {
        // SAFETY: Caller guarantees `data` is valid for `len` readable, immutable bytes.
        unsafe { std::slice::from_raw_parts(data, len) }
    };
    let config = CheckConfig {
        num_threads: threads as usize,
        policy: policy_from_strict(strict_arena),
        ..CheckConfig::default()
    };
    let (outcome, _) = check_ndjson_bytes_with_config(bytes, config);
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
            std::slice::from_raw_parts_mut(err_code_buf.cast::<MaybeUninit<u8>>(), err_code_buf_len)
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
            std::slice::from_raw_parts_mut(axioms_buf.cast::<MaybeUninit<u8>>(), axioms_buf_len)
        })
    };
    let report_slot = if report_out.is_null() {
        None
    } else {
        // SAFETY: `report_out` is non-null, properly aligned, and caller guarantees writable slot.
        Some(
            &mut unsafe {
                std::slice::from_raw_parts_mut(report_out.cast::<MaybeUninit<FlkVerifyReport>>(), 1)
            }[0],
        )
    };

    let bytes = if len == 0 {
        &[][..]
    } else if data.is_null() {
        return finalize_invalid_arg_report(
            "null data pointer with non-zero length",
            report_slot,
            code_slice,
            detail_slice,
            axioms_slice,
        );
    } else if len > isize::MAX as usize {
        return finalize_invalid_arg_report(
            "data length exceeds isize::MAX",
            report_slot,
            code_slice,
            detail_slice,
            axioms_slice,
        );
    } else {
        // SAFETY: Caller guarantees `data` is valid for `len` readable, immutable bytes.
        unsafe { std::slice::from_raw_parts(data, len) }
    };

    if bytes
        .iter()
        .all(|&b| matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
    {
        return finalize_report(
            KernelOutcome::Rejected(KernelError::new("EMPTY_INPUT", "empty ndjson input")),
            CheckStats::default(),
            &[],
            report_slot,
            code_slice,
            detail_slice,
            axioms_slice,
        );
    }

    let policy = policy_from_strict(strict_arena);
    match parse_ndjson_direct(bytes, policy) {
        Ok(program) => {
            let (outcome, stats, axioms) =
                check_direct_and_collect_axioms(&program, strict_arena, verify_builtins, threads);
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
        Err(err)
            if err.code == "UNIMPLEMENTED"
                || err.code == "DECLINED_LIMIT"
                || err.code == "UNSUPPORTED_FORMAT" =>
        {
            finalize_report(
                KernelOutcome::Declined(err.detail),
                CheckStats::default(),
                &[],
                report_slot,
                code_slice,
                detail_slice,
                axioms_slice,
            )
        }
        Err(err) => finalize_report(
            KernelOutcome::Rejected(err),
            CheckStats::default(),
            &[],
            report_slot,
            code_slice,
            detail_slice,
            axioms_slice,
        ),
    }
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
    let err_slice = if err_buf.is_null() || err_buf_len == 0 {
        None
    } else if err_buf_len > isize::MAX as usize {
        return FLK_STATUS_INVALID_ARG;
    } else {
        // SAFETY: Caller guarantees `err_buf` is valid for `err_buf_len` writable (possibly
        // uninitialized) bytes and does not alias `data`.
        Some(unsafe {
            std::slice::from_raw_parts_mut(err_buf.cast::<MaybeUninit<u8>>(), err_buf_len)
        })
    };
    let bytes = if len == 0 {
        &[][..]
    } else if data.is_null() {
        write_err(
            err_slice,
            "INVALID_ARG: null data pointer with non-zero length",
        );
        return FLK_STATUS_INVALID_ARG;
    } else if len > isize::MAX as usize {
        write_err(err_slice, "INVALID_ARG: data length exceeds isize::MAX");
        return FLK_STATUS_INVALID_ARG;
    } else {
        // SAFETY: Caller guarantees `data` is valid for `len` readable, immutable bytes.
        unsafe { std::slice::from_raw_parts(data, len) }
    };
    let mut arena = GlobalArena::new_uninterned();
    if let Err(err) = load_kproof_bytes(bytes, &mut arena) {
        return map_outcome(KernelOutcome::Rejected(err), err_slice);
    }
    if let Err(err) = topo_sort_olean_arena(&mut arena) {
        return map_outcome(KernelOutcome::Rejected(err), err_slice);
    }
    let config = CheckConfig {
        num_threads: threads as usize,
        policy: CheckPolicy::StrictArena,
        ..CheckConfig::default()
    };
    let (mut outcome, _) = if verify_builtins {
        check_arena_v2(&arena, config)
    } else {
        check_arena_v2_consuming(&mut arena, config)
    };
    if verify_builtins && matches!(outcome, KernelOutcome::Accepted) {
        if let Err(err) = audit_builtins(&arena) {
            outcome = KernelOutcome::Rejected(err);
        }
    }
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
            std::slice::from_raw_parts_mut(err_code_buf.cast::<MaybeUninit<u8>>(), err_code_buf_len)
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
            std::slice::from_raw_parts_mut(axioms_buf.cast::<MaybeUninit<u8>>(), axioms_buf_len)
        })
    };
    let report_slot = if report_out.is_null() {
        None
    } else {
        // SAFETY: `report_out` is non-null, properly aligned, and caller guarantees writable slot.
        Some(
            &mut unsafe {
                std::slice::from_raw_parts_mut(report_out.cast::<MaybeUninit<FlkVerifyReport>>(), 1)
            }[0],
        )
    };

    let bytes = if len == 0 {
        &[][..]
    } else if data.is_null() {
        return finalize_invalid_arg_report(
            "null data pointer with non-zero length",
            report_slot,
            code_slice,
            detail_slice,
            axioms_slice,
        );
    } else if len > isize::MAX as usize {
        return finalize_invalid_arg_report(
            "data length exceeds isize::MAX",
            report_slot,
            code_slice,
            detail_slice,
            axioms_slice,
        );
    } else {
        // SAFETY: Caller guarantees `data` is valid for `len` readable, immutable bytes.
        unsafe { std::slice::from_raw_parts(data, len) }
    };

    let mut arena = GlobalArena::new_uninterned();
    if let Err(err) = load_kproof_bytes(bytes, &mut arena) {
        return finalize_report(
            KernelOutcome::Rejected(err),
            CheckStats::default(),
            &[],
            report_slot,
            code_slice,
            detail_slice,
            axioms_slice,
        );
    }
    if let Err(err) = topo_sort_olean_arena(&mut arena) {
        return finalize_report(
            KernelOutcome::Rejected(err),
            CheckStats::default(),
            &[],
            report_slot,
            code_slice,
            detail_slice,
            axioms_slice,
        );
    }
    let axioms = collect_arena_axioms(&arena);
    let config = CheckConfig {
        num_threads: threads as usize,
        policy: CheckPolicy::StrictArena,
        ..CheckConfig::default()
    };
    let (mut outcome, stats) = if verify_builtins {
        check_arena_v2(&arena, config)
    } else {
        check_arena_v2_consuming(&mut arena, config)
    };
    if verify_builtins && matches!(outcome, KernelOutcome::Accepted) {
        if let Err(err) = audit_builtins(&arena) {
            outcome = KernelOutcome::Rejected(err);
        }
    }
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
/// `FLKSNAP\x01` snapshot payload (does NOT re-typecheck declarations).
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
    let err_slice = if err_buf.is_null() || err_buf_len == 0 {
        None
    } else if err_buf_len > isize::MAX as usize {
        return FLK_STATUS_INVALID_ARG;
    } else {
        // SAFETY: Caller guarantees `err_buf` is valid for `err_buf_len` writable (possibly
        // uninitialized) bytes and does not alias `data`.
        Some(unsafe {
            std::slice::from_raw_parts_mut(err_buf.cast::<MaybeUninit<u8>>(), err_buf_len)
        })
    };
    let bytes = if len == 0 {
        &[][..]
    } else if data.is_null() {
        write_err(
            err_slice,
            "INVALID_ARG: null data pointer with non-zero length",
        );
        return FLK_STATUS_INVALID_ARG;
    } else if len > isize::MAX as usize {
        write_err(err_slice, "INVALID_ARG: data length exceeds isize::MAX");
        return FLK_STATUS_INVALID_ARG;
    } else {
        // SAFETY: Caller guarantees `data` is valid for `len` readable, immutable bytes.
        unsafe { std::slice::from_raw_parts(data, len) }
    };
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
    let arena = GlobalArena::new_uninterned();
    let config = CheckConfig {
        num_threads: 1,
        policy: policy_from_strict(strict_arena),
        ..CheckConfig::default()
    };
    let (res, _) = V2Session::from_arena(&arena, config);
    let session = res.expect("empty GlobalArena must initialize V2Session");
    let watchlist = BuiltinsPinWatchlist::from_arena(&arena);
    Box::into_raw(Box::new(FlkSession {
        arena,
        session,
        base_builtins_verified: true,
        watchlist: Some(watchlist),
    }))
}

/// Restore a stateful [`FlkSession`] from a pre-verified `FLKSNAP\x01` snapshot payload without
/// re-typechecking base declarations. Returns `NULL` on failure (writing a diagnostic into
/// `err_buf` when valid). Non-null handles must be released with [`flk_session_free`].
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
    let err_slice = if err_buf.is_null() || err_buf_len == 0 {
        None
    } else if err_buf_len > isize::MAX as usize {
        return std::ptr::null_mut();
    } else {
        // SAFETY: Caller guarantees valid writable `err_buf` not overlapping `data`.
        Some(unsafe {
            std::slice::from_raw_parts_mut(err_buf.cast::<MaybeUninit<u8>>(), err_buf_len)
        })
    };
    let bytes = if len == 0 {
        &[][..]
    } else if data.is_null() {
        write_err(
            err_slice,
            "INVALID_ARG: null data pointer with non-zero length",
        );
        return std::ptr::null_mut();
    } else if len > isize::MAX as usize {
        write_err(err_slice, "INVALID_ARG: data length exceeds isize::MAX");
        return std::ptr::null_mut();
    } else {
        // SAFETY: Caller guarantees `data` is valid for `len` readable, immutable bytes.
        unsafe { std::slice::from_raw_parts(data, len) }
    };
    let loaded = match decode_snapshot_bytes(bytes, resolve_snapshot_threads(threads)) {
        Ok(loaded) => loaded,
        Err(err) => {
            let _ = map_outcome(KernelOutcome::Rejected(err), err_slice);
            return std::ptr::null_mut();
        }
    };
    if (loaded.meta.flags & SNAPSHOT_FLAG_LAZY_ELIDED_PROOFS) != 0 {
        let _ = map_outcome(
            KernelOutcome::Rejected(KernelError::new(
                "SNAPSHOT_LAZY_UNSUPPORTED_IN_DAEMON",
                "cannot create stateful session from a --lazy-proofs snapshot (elided proofs omit axiom dependencies)",
            )),
            err_slice,
        );
        return std::ptr::null_mut();
    }
    let config = CheckConfig {
        num_threads: threads as usize,
        policy: loaded.meta.policy,
        ..CheckConfig::default()
    };
    let (res, _) = V2Session::from_verified_snapshot(&loaded.arena, config);
    match res {
        Ok(session) => {
            write_err(err_slice, "");
            Box::into_raw(Box::new(FlkSession {
                arena: loaded.arena,
                session,
                base_builtins_verified: false,
                watchlist: None,
            }))
        }
        Err(outcome) => {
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
    let err_slice = if err_buf.is_null() || err_buf_len == 0 {
        None
    } else if err_buf_len > isize::MAX as usize {
        return std::ptr::null_mut();
    } else {
        // SAFETY: Caller guarantees valid writable `err_buf` not overlapping `data`.
        Some(unsafe {
            std::slice::from_raw_parts_mut(err_buf.cast::<MaybeUninit<u8>>(), err_buf_len)
        })
    };
    let bytes = if len == 0 {
        &[][..]
    } else if data.is_null() {
        write_err(
            err_slice,
            "INVALID_ARG: null data pointer with non-zero length",
        );
        return std::ptr::null_mut();
    } else if len > isize::MAX as usize {
        write_err(err_slice, "INVALID_ARG: data length exceeds isize::MAX");
        return std::ptr::null_mut();
    } else {
        // SAFETY: Caller guarantees `data` is valid for `len` readable, immutable bytes.
        unsafe { std::slice::from_raw_parts(data, len) }
    };
    if bytes
        .iter()
        .all(|&b| matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
    {
        let _ = map_outcome(
            KernelOutcome::Rejected(KernelError::new("EMPTY_INPUT", "empty ndjson input")),
            err_slice,
        );
        return std::ptr::null_mut();
    }
    let arena = match parse_ndjson(bytes) {
        Ok(arena) => arena,
        Err(err)
            if err.code == "UNIMPLEMENTED"
                || err.code == "DECLINED_LIMIT"
                || err.code == "UNSUPPORTED_FORMAT" =>
        {
            let _ = map_outcome(KernelOutcome::Declined(err.detail), err_slice);
            return std::ptr::null_mut();
        }
        Err(err) => {
            let _ = map_outcome(KernelOutcome::Rejected(err), err_slice);
            return std::ptr::null_mut();
        }
    };
    let config = CheckConfig {
        num_threads: threads as usize,
        policy: policy_from_strict(strict_arena),
        ..CheckConfig::default()
    };
    let (res, _) = V2Session::from_arena(&arena, config);
    match res {
        Ok(session) => {
            if verify_builtins {
                if let Err(err) = audit_builtins(&arena) {
                    let _ = map_outcome(KernelOutcome::Rejected(err), err_slice);
                    return std::ptr::null_mut();
                }
            }
            write_err(err_slice, "");
            let watchlist = verify_builtins.then(|| BuiltinsPinWatchlist::from_arena(&arena));
            Box::into_raw(Box::new(FlkSession {
                arena,
                session,
                base_builtins_verified: verify_builtins,
                watchlist,
            }))
        }
        Err(outcome) => {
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
    sess.arena.decls.len() as u64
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
            std::slice::from_raw_parts_mut(err_code_buf.cast::<MaybeUninit<u8>>(), err_code_buf_len)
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
            std::slice::from_raw_parts_mut(axioms_buf.cast::<MaybeUninit<u8>>(), axioms_buf_len)
        })
    };
    let report_slot = if report_out.is_null() {
        None
    } else {
        // SAFETY: `report_out` is non-null, properly aligned, and caller guarantees writable slot.
        Some(
            &mut unsafe {
                std::slice::from_raw_parts_mut(report_out.cast::<MaybeUninit<FlkVerifyReport>>(), 1)
            }[0],
        )
    };

    if session.is_null() || !(session as usize).is_multiple_of(align_of::<FlkSession>()) {
        return finalize_invalid_arg_report(
            "null or misaligned FlkSession handle",
            report_slot,
            code_slice,
            detail_slice,
            axioms_slice,
        );
    }
    let bytes = if len == 0 {
        &[][..]
    } else if data.is_null() {
        return finalize_invalid_arg_report(
            "null data pointer with non-zero length",
            report_slot,
            code_slice,
            detail_slice,
            axioms_slice,
        );
    } else if len > isize::MAX as usize {
        return finalize_invalid_arg_report(
            "data length exceeds isize::MAX",
            report_slot,
            code_slice,
            detail_slice,
            axioms_slice,
        );
    } else {
        // SAFETY: Caller guarantees `data` is valid for `len` readable, immutable bytes.
        unsafe { std::slice::from_raw_parts(data, len) }
    };

    // SAFETY: `session` is non-null, properly aligned, and exclusively borrowed for this call.
    let sess = &mut unsafe { std::slice::from_raw_parts_mut(session, 1) }[0];

    if verify_builtins && !sess.base_builtins_verified {
        if let Err(err) = audit_builtins(&sess.arena) {
            return finalize_report(
                KernelOutcome::Rejected(err),
                CheckStats::default(),
                &[],
                report_slot,
                code_slice,
                detail_slice,
                axioms_slice,
            );
        }
        sess.base_builtins_verified = true;
        sess.watchlist = Some(BuiltinsPinWatchlist::from_arena(&sess.arena));
    }

    let base_ckpt = sess.arena.checkpoint();
    let base_decl_len = sess.arena.num_decls();
    let mut root_names: Vec<NameId> = Vec::new();
    let mut merge_delta =
        match load_kproof_overlay_daemon_bytes(bytes, &mut sess.arena, &mut root_names) {
            Ok((_, delta)) => delta,
            Err(err) => {
                sess.arena.rollback(base_ckpt);
                return finalize_report(
                    KernelOutcome::Rejected(err),
                    CheckStats::default(),
                    &[],
                    report_slot,
                    code_slice,
                    detail_slice,
                    axioms_slice,
                );
            }
        };

    let upgraded_indices: Vec<usize> = merge_delta
        .upgraded_base_undo
        .iter()
        .map(|(idx, _, _)| *idx)
        .collect();

    if let Err(err) =
        topo_sort_arena_range_with_upgrades(&mut sess.arena, base_decl_len, &upgraded_indices)
    {
        merge_delta.restore_base(&mut sess.arena);
        sess.arena.rollback(base_ckpt);
        return finalize_report(
            KernelOutcome::Rejected(err),
            CheckStats::default(),
            &[],
            report_slot,
            code_slice,
            detail_slice,
            axioms_slice,
        );
    }

    let (mut outcome, stats) = sess.session.check_delta_with_policy(
        &sess.arena,
        threads as usize,
        &merge_delta.extra_theorems,
        &upgraded_indices,
        CheckPolicy::StrictArena,
    );

    if verify_builtins && matches!(outcome, KernelOutcome::Accepted) {
        let needs_check = sess.watchlist.as_ref().is_none_or(|wl| {
            wl.delta_touches_builtins(
                &sess.arena,
                base_decl_len,
                &upgraded_indices,
                &merge_delta.extra_theorems,
            )
        });
        if needs_check {
            if let Err(err) = audit_builtins(&sess.arena) {
                outcome = KernelOutcome::Rejected(err);
            }
        }
    }

    let mut axioms = if matches!(outcome, KernelOutcome::Accepted) {
        collect_transitive_axioms_for_roots(&sess.arena, &root_names, &merge_delta.extra_theorems)
    } else {
        Vec::new()
    };
    if matches!(outcome, KernelOutcome::Accepted) {
        if let Some(compiler_ax) = axioms.iter().find(|a| is_compiler_trust_axiom(a)).cloned() {
            outcome = KernelOutcome::Declined(format!("unsupported compiler axiom: {compiler_ax}"));
            axioms.clear();
        }
    }

    sess.session.rollback_delta();
    merge_delta.restore_base(&mut sess.arena);
    sess.arena.rollback(base_ckpt);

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
    let err_slice = if err_buf.is_null() || err_buf_len == 0 {
        None
    } else if err_buf_len > isize::MAX as usize {
        return FLK_STATUS_INVALID_ARG;
    } else {
        // SAFETY: Caller guarantees valid writable `err_buf` not overlapping `data`.
        Some(unsafe {
            std::slice::from_raw_parts_mut(err_buf.cast::<MaybeUninit<u8>>(), err_buf_len)
        })
    };
    if stream.is_null() || !(stream as usize).is_multiple_of(align_of::<FlkNdjsonStream>()) {
        write_err(err_slice, "INVALID_ARG: null or misaligned FlkNdjsonStream");
        return FLK_STATUS_INVALID_ARG;
    }
    let bytes = if len == 0 {
        &[][..]
    } else if data.is_null() {
        write_err(
            err_slice,
            "INVALID_ARG: null data pointer with non-zero length",
        );
        return FLK_STATUS_INVALID_ARG;
    } else if len > isize::MAX as usize {
        write_err(err_slice, "INVALID_ARG: data length exceeds isize::MAX");
        return FLK_STATUS_INVALID_ARG;
    } else {
        // SAFETY: Caller guarantees `data` is valid for `len` readable, immutable bytes.
        unsafe { std::slice::from_raw_parts(data, len) }
    };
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
        Err(err)
            if err.code == "UNIMPLEMENTED"
                || err.code == "DECLINED_LIMIT"
                || err.code == "UNSUPPORTED_FORMAT" =>
        {
            map_outcome(KernelOutcome::Declined(err.detail), err_slice)
        }
        Err(err) => map_outcome(KernelOutcome::Rejected(err), err_slice),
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
            std::slice::from_raw_parts_mut(err_code_buf.cast::<MaybeUninit<u8>>(), err_code_buf_len)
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
            std::slice::from_raw_parts_mut(axioms_buf.cast::<MaybeUninit<u8>>(), axioms_buf_len)
        })
    };
    let report_slot = if report_out.is_null() {
        None
    } else {
        // SAFETY: `report_out` is non-null, properly aligned, and caller guarantees writable slot.
        Some(
            &mut unsafe {
                std::slice::from_raw_parts_mut(report_out.cast::<MaybeUninit<FlkVerifyReport>>(), 1)
            }[0],
        )
    };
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
    match inner.finish() {
        Ok(program) => {
            let (outcome, stats, axioms) = check_direct_and_collect_axioms(
                &program,
                st.strict_arena,
                st.verify_builtins,
                st.threads,
            );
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
        Err(err)
            if err.code == "UNIMPLEMENTED"
                || err.code == "DECLINED_LIMIT"
                || err.code == "UNSUPPORTED_FORMAT" =>
        {
            finalize_report(
                KernelOutcome::Declined(err.detail),
                CheckStats::default(),
                &[],
                report_slot,
                code_slice,
                detail_slice,
                axioms_slice,
            )
        }
        Err(err) => finalize_report(
            KernelOutcome::Rejected(err),
            CheckStats::default(),
            &[],
            report_slot,
            code_slice,
            detail_slice,
            axioms_slice,
        ),
    }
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
}
