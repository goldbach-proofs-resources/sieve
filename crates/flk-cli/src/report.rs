//! Reporting, deterministic Receipt v1 emission, timing sidecars, and axiom auditing helpers.

use std::collections::HashSet;
use std::env;
use std::fs;
use std::path::{Component, Path};
use std::process;
use std::time::{Duration, Instant};

use crate::builtins_audit::verify_builtins;
use flk_frontend::axiom_audit::{
    arena_mentions_sorry_ax, collect_all_arena_axioms, collect_sorry_declarations_view,
    collect_sorry_declarations_with_lazy_and_seeds, collect_transitive_axioms_view,
    collect_transitive_axioms_with_lazy, view_mentions_sorry_ax, LazyAxiomTracker,
};
use flk_frontend::fs_safe::write_atomic;
use flk_frontend::json::json_escape;
use flk_frontend::parse::olean_loader::{LoadedInputDigest, ModuleClosureSummary};
use flk_frontend::receipt::{
    diff_receipts, is_compiler_trust_axiom, is_standard_lean_axiom, is_valid_sha256_hex,
    CanonicalExprHasher, FailureKind, ReceiptInput, ReceiptTarget, ReceiptV1, TaintSet,
    TimingSidecarV1, Verdict, VerificationTaint, VerifierInfo,
};
use flk_frontend::sha256::sha256_hex;
use flk_frontend::snapshot::SnapshotInputProvenance;
use flk_ir::arena::intern::GlobalArena;
use flk_ir::types::{Decl, KernelError, KernelOutcome, NameId};
use flk_kernel::decl::CheckStats;
use flk_kernel::CheckPolicy;
use rustc_hash::FxHashMap;

use crate::args::{CliArgs, RunMode};
use crate::base_env::loader_error_outcome;
use crate::daemon::{name_needs_formatted_fallback, names_need_formatted_fallback};
use crate::exit_for_outcome;
#[cfg(target_os = "linux")]
use crate::sandbox_linux;

pub(crate) fn json_non_neg_f64(v: f64) -> f64 {
    if v.is_finite() && v >= 0.0 {
        v
    } else {
        0.0
    }
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn ru_maxrss_to_mib(ru_maxrss: i64, unit_is_bytes: bool) -> f64 {
    if ru_maxrss <= 0 {
        return 0.0;
    }
    let divisor = if unit_is_bytes {
        1024.0 * 1024.0
    } else {
        1024.0
    };
    json_non_neg_f64((ru_maxrss as f64) / divisor)
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn working_set_bytes_to_mib(bytes: usize) -> f64 {
    json_non_neg_f64((bytes as f64) / (1024.0 * 1024.0))
}

pub(crate) fn peak_rss_mib() -> f64 {
    #[cfg(target_os = "linux")]
    {
        // Primary source: `getrusage(RUSAGE_SELF)` (`ru_maxrss` in KiB) — works even inside
        // `--sandbox-dir` and `--sandbox-strict` where `/proc/self/status` is blocked.
        if let Some(kib) = sandbox_linux::peak_rss_kib_getrusage() {
            if kib > 0 {
                return json_non_neg_f64((kib as f64) / 1024.0);
            }
        }
        if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
            for line in status.lines() {
                if let Some(rest) = line.strip_prefix("VmHWM:") {
                    if let Some(tok) = rest.split_whitespace().next() {
                        if let Ok(kib) = tok.parse::<f64>() {
                            return json_non_neg_f64(kib / 1024.0);
                        }
                    }
                }
            }
        }
        0.0
    }
    #[cfg(any(
        target_vendor = "apple",
        all(
            target_pointer_width = "64",
            any(
                target_os = "freebsd",
                target_os = "dragonfly",
                target_os = "openbsd",
                target_os = "netbsd"
            )
        )
    ))]
    {
        #[cfg(target_vendor = "apple")]
        #[allow(dead_code)]
        #[repr(C)]
        struct TimeVal {
            tv_sec: std::ffi::c_long,
            tv_usec: i32,
        }
        #[cfg(target_os = "netbsd")]
        #[allow(dead_code)]
        #[repr(C)]
        struct TimeVal {
            tv_sec: i64,
            tv_usec: i32,
        }
        #[cfg(any(target_os = "freebsd", target_os = "dragonfly", target_os = "openbsd"))]
        #[allow(dead_code)]
        #[repr(C)]
        struct TimeVal {
            tv_sec: i64,
            tv_usec: std::ffi::c_long,
        }
        #[allow(dead_code)]
        #[repr(C)]
        struct RUsage {
            ru_utime: TimeVal,
            ru_stime: TimeVal,
            ru_maxrss: std::ffi::c_long,
            _rest: [std::ffi::c_long; 13],
        }
        const RUSAGE_SELF: std::ffi::c_int = 0;
        extern "C" {
            fn getrusage(who: std::ffi::c_int, usage: *mut RUsage) -> std::ffi::c_int;
        }
        let mut usage = RUsage {
            ru_utime: TimeVal {
                tv_sec: 0,
                tv_usec: 0,
            },
            ru_stime: TimeVal {
                tv_sec: 0,
                tv_usec: 0,
            },
            ru_maxrss: 0,
            _rest: [0; 13],
        };
        // SAFETY: `usage` is a stack-allocated, initialized `#[repr(C)] struct rusage` matching
        // the target OS ABI and valid for the duration of `getrusage(RUSAGE_SELF, &mut usage)`.
        #[allow(unsafe_code)]
        let rc = unsafe { getrusage(RUSAGE_SELF, &mut usage) };
        if rc == 0 {
            #[allow(clippy::unnecessary_cast)]
            let maxrss = usage.ru_maxrss as i64;
            ru_maxrss_to_mib(maxrss, cfg!(target_vendor = "apple"))
        } else {
            0.0
        }
    }
    #[cfg(windows)]
    {
        #[allow(dead_code)]
        #[repr(C)]
        struct ProcessMemoryCounters {
            cb: u32,
            page_fault_count: u32,
            peak_working_set_size: usize,
            working_set_size: usize,
            quota_peak_paged_pool_usage: usize,
            quota_paged_pool_usage: usize,
            quota_peak_non_paged_pool_usage: usize,
            quota_non_paged_pool_usage: usize,
            pagefile_usage: usize,
            peak_pagefile_usage: usize,
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn GetCurrentProcess() -> *mut std::ffi::c_void;
            fn K32GetProcessMemoryInfo(
                process: *mut std::ffi::c_void,
                ppsmem_counters: *mut ProcessMemoryCounters,
                cb: u32,
            ) -> i32;
        }
        let cb = std::mem::size_of::<ProcessMemoryCounters>() as u32;
        let mut counters = ProcessMemoryCounters {
            cb,
            page_fault_count: 0,
            peak_working_set_size: 0,
            working_set_size: 0,
            quota_peak_paged_pool_usage: 0,
            quota_paged_pool_usage: 0,
            quota_peak_non_paged_pool_usage: 0,
            quota_non_paged_pool_usage: 0,
            pagefile_usage: 0,
            peak_pagefile_usage: 0,
        };
        // SAFETY: `GetCurrentProcess` returns a pseudo-handle requiring no cleanup; `counters` is
        // stack-allocated with exact `cb = size_of::<ProcessMemoryCounters>()` for the call.
        #[allow(unsafe_code)]
        let process = unsafe { GetCurrentProcess() };
        // SAFETY: `process` is the current process pseudo-handle and `counters` is a valid,
        // initialized `PROCESS_MEMORY_COUNTERS` buffer of `cb` bytes.
        #[allow(unsafe_code)]
        let ok = unsafe { K32GetProcessMemoryInfo(process, &mut counters, cb) };
        if ok != 0 {
            working_set_bytes_to_mib(counters.peak_working_set_size)
        } else {
            0.0
        }
    }
    #[cfg(not(any(
        target_os = "linux",
        target_vendor = "apple",
        all(
            target_pointer_width = "64",
            any(
                target_os = "freebsd",
                target_os = "dragonfly",
                target_os = "openbsd",
                target_os = "netbsd"
            )
        ),
        windows
    )))]
    {
        0.0
    }
}

pub(crate) fn json_str_array(items: &[String]) -> String {
    let escaped: Vec<String> = items.iter().map(|s| json_escape(s)).collect();
    format!("[{}]", escaped.join(", "))
}

pub(crate) fn append_json_str_array_field(out: &mut String, key: &str, items: &[String]) {
    out.push_str(", \"");
    out.push_str(key);
    out.push_str("\": ");
    out.push_str(&json_str_array(items));
}

pub(crate) struct LazyRunStats {
    pub(crate) modules: usize,
    pub(crate) waves: usize,
    pub(crate) wave_budget_mib: u64,
    pub(crate) total_bytes: u64,
    pub(crate) theorems_verified_and_stripped: usize,
    pub(crate) reclaimed_exprs: usize,
    pub(crate) retained_exprs: usize,
    pub(crate) peak_exprs: usize,
    pub(crate) discovery_time: Duration,
    pub(crate) loading_time: Duration,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct OleanCacheRunStats {
    pub(crate) hits: usize,
    pub(crate) misses: usize,
}

pub(crate) struct RunReport<'a> {
    pub(crate) mode: RunMode,
    pub(crate) label: &'a str,
    pub(crate) modules: &'a [String],
    pub(crate) kproof_files: &'a [String],
    pub(crate) kproof_modules: &'a [String],
    pub(crate) kproof_parse_ms: f64,
    pub(crate) threads: usize,
    pub(crate) policy: CheckPolicy,
    pub(crate) public_only: bool,
    pub(crate) lazy_proofs: bool,
    pub(crate) snapshot_loaded: bool,
    pub(crate) verifier_flags: &'a [String],
    pub(crate) load_summary: Option<&'a ModuleClosureSummary>,
    pub(crate) lazy_stats: Option<&'a LazyRunStats>,
    pub(crate) olean_cache_stats: Option<OleanCacheRunStats>,
    pub(crate) stats: &'a CheckStats,
    pub(crate) total_wall: Duration,
    pub(crate) rss_mib: f64,
    pub(crate) outcome: &'a KernelOutcome,
    pub(crate) allowed_axioms: Option<&'a [String]>,
    pub(crate) used_axioms: Option<&'a [String]>,
    pub(crate) disallowed_axioms: Option<&'a [String]>,
    pub(crate) checked_axiom_roots: Option<usize>,
    pub(crate) receipt_inputs: &'a [ReceiptInput],
    pub(crate) receipt_targets: &'a [ReceiptTarget],
    pub(crate) receipt_axioms: &'a [String],
    pub(crate) receipt_sorry_declarations: &'a [String],
}

pub(crate) fn policy_name(policy: CheckPolicy) -> &'static str {
    match policy {
        CheckPolicy::OleanLibrary => "olean_library",
        CheckPolicy::StrictArena => "strict_arena",
    }
}

pub(crate) fn outcome_exit_code(outcome: &KernelOutcome) -> i32 {
    match outcome {
        KernelOutcome::Accepted => 0,
        KernelOutcome::Rejected(_) => 1,
        KernelOutcome::Declined(_) => 2,
    }
}

pub(crate) fn verifier_git_rev() -> &'static str {
    option_env!("FLK_GIT_REV")
        .or(option_env!("GIT_REV"))
        .unwrap_or("unknown")
}

pub(crate) fn build_verifier_flags(cli: &CliArgs, mode: RunMode) -> Vec<String> {
    let mut flags = vec![format!("mode={}", mode.as_str())];
    match cli.policy {
        Some(CheckPolicy::StrictArena) => flags.push("--strict-arena".to_string()),
        Some(CheckPolicy::OleanLibrary) => flags.push("--allow-unsafe".to_string()),
        None => {}
    }
    if cli.public_only {
        flags.push("--public-only".to_string());
    }
    if cli.lazy_proofs {
        flags.push("--lazy-proofs".to_string());
    }
    if cli.olean_cache.is_some() {
        flags.push("--olean-cache".to_string());
    }
    if cli.snapshot_in.is_some() {
        flags.push("--snapshot-in".to_string());
    }
    if cli.verify_snapshot_inputs {
        flags.push("--verify-snapshot-inputs".to_string());
    }
    if cli.verify_builtins {
        flags.push("--verify-builtins".to_string());
    }
    if cli.verify_cache_rate == 1 {
        flags.push("--verify-caches".to_string());
    } else if cli.verify_cache_rate > 1 {
        flags.push(format!("--verify-sample={}", cli.verify_cache_rate));
    }
    if cli.sandbox_strict {
        flags.push("--sandbox-strict".to_string());
    }
    if let Some(allowed) = cli.allowed_axioms.as_deref() {
        let mut sorted = allowed.to_vec();
        sorted.sort();
        sorted.dedup();
        flags.push(format!("--allowed-axioms={}", sorted.join(",")));
    }
    if !cli.check_axioms_of.is_empty() {
        let mut sorted = cli.check_axioms_of.clone();
        sorted.sort();
        sorted.dedup();
        flags.push(format!("--check-axioms-of={}", sorted.join(",")));
    }
    flags.sort();
    flags.dedup();
    flags
}

pub(crate) fn classify_outcome_for_receipt(
    outcome: &KernelOutcome,
    taint: &TaintSet,
) -> (Verdict, Option<FailureKind>, Option<String>) {
    match outcome {
        KernelOutcome::Accepted => (taint.verdict_for_accepted(), None, None),
        KernelOutcome::Declined(reason) => {
            let is_io = reason.starts_with("[kproof_io]")
                || reason.starts_with("[olean_io]")
                || reason.starts_with("[NDJSON_IO]")
                || reason.starts_with("cannot open ")
                || reason.starts_with("metadata error ")
                || reason.starts_with("read error ")
                || reason.starts_with("mmap error ")
                || reason.starts_with("I/O error");
            if is_io {
                (
                    Verdict::ToolError,
                    Some(FailureKind::IoError),
                    Some(reason.clone()),
                )
            } else {
                (
                    Verdict::Declined,
                    Some(FailureKind::UnsupportedFeature),
                    Some(reason.clone()),
                )
            }
        }
        KernelOutcome::Rejected(err) => {
            if err.code == "kproof_io" || err.code == "olean_io" {
                (
                    Verdict::ToolError,
                    Some(FailureKind::IoError),
                    Some(err.to_string()),
                )
            } else if matches!(
                err.code,
                "DISALLOWED_AXIOM" | "UNKNOWN_DECL" | "INVALID_AXIOM_ROOTS"
            ) {
                (
                    Verdict::Rejected,
                    Some(FailureKind::AxiomPolicyViolation),
                    Some(err.to_string()),
                )
            } else if err.code == "PARSE_ERROR"
                || err.code == "EMPTY_INPUT"
                || err.code.starts_with("kproof_")
                || err.code.starts_with("olean_")
            {
                (
                    Verdict::Rejected,
                    Some(FailureKind::ParseError),
                    Some(err.to_string()),
                )
            } else {
                (
                    Verdict::Rejected,
                    Some(FailureKind::TypeError),
                    Some(err.to_string()),
                )
            }
        }
    }
}

pub(crate) fn build_receipt_and_sidecar(r: &RunReport<'_>) -> (ReceiptV1, TimingSidecarV1) {
    let mut taint = TaintSet::empty();
    if r.policy == CheckPolicy::OleanLibrary || r.stats.unsafe_skipped > 0 {
        taint.insert(VerificationTaint::OleanLibraryUnsafeSkipped);
    }
    if r.public_only {
        taint.insert(VerificationTaint::PublicOnlySkippedPrivate);
    }
    if r.lazy_proofs {
        taint.insert(VerificationTaint::LazyProofsPartial);
    }
    if r.snapshot_loaded {
        taint.insert(VerificationTaint::SnapshotLoadedBase);
    }
    if r.stats.trust_axioms > 0 || r.receipt_axioms.iter().any(|a| is_compiler_trust_axiom(a)) {
        taint.insert(VerificationTaint::TrustCompilerAxiomsPresent);
    }
    if !r.receipt_sorry_declarations.is_empty() || r.receipt_axioms.iter().any(|a| a == "sorryAx") {
        taint.insert(VerificationTaint::SorryAxiomsPresent);
    }
    let allowed_permits_extra = r.allowed_axioms.is_some_and(|list| {
        list.iter().any(|ax| {
            !is_standard_lean_axiom(ax) && !is_compiler_trust_axiom(ax) && ax != "sorryAx"
        })
    });
    let used_has_extra = r
        .receipt_axioms
        .iter()
        .any(|ax| !is_standard_lean_axiom(ax) && !is_compiler_trust_axiom(ax) && ax != "sorryAx");
    if allowed_permits_extra || used_has_extra {
        taint.insert(VerificationTaint::PermittedExtraAxioms);
    }

    let (verdict, failure_kind, failure_reason) = classify_outcome_for_receipt(r.outcome, &taint);

    let mut inputs = r.receipt_inputs.to_vec();
    inputs.sort();
    inputs.dedup();
    let mut targets = r.receipt_targets.to_vec();
    targets.sort();
    targets.dedup();
    let mut axioms = r.receipt_axioms.to_vec();
    axioms.sort();
    axioms.dedup();
    let mut sorry_declarations = r.receipt_sorry_declarations.to_vec();
    sorry_declarations.sort();
    sorry_declarations.dedup();

    let mut flags = r.verifier_flags.to_vec();
    flags.sort();
    flags.dedup();

    let receipt = ReceiptV1 {
        schema_version: 1,
        verifier: VerifierInfo {
            git_rev: verifier_git_rev().to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
            policy: r.policy,
            flags,
        },
        inputs,
        targets,
        verdict,
        axioms,
        sorry_declarations,
        unsafe_skipped: r.stats.unsafe_skipped,
        trust_axioms: r.stats.trust_axioms,
        failure_kind,
        failure_reason,
        taint_reasons: taint.to_vec(),
    };
    debug_assert_eq!(receipt.validate_invariants(), Ok(()));

    let kproof_parse_ms = json_non_neg_f64(r.kproof_parse_ms);
    let load_s = json_non_neg_f64(
        r.load_summary.map_or(0.0, |l| l.elapsed.as_secs_f64())
            + r.lazy_stats.map_or(0.0, |l| l.loading_time.as_secs_f64())
            + kproof_parse_ms / 1000.0,
    );
    let sidecar = TimingSidecarV1 {
        threads: r.threads,
        wall_s: json_non_neg_f64(r.total_wall.as_secs_f64()).max(1e-9),
        elapsed_ms: json_non_neg_f64(r.total_wall.as_secs_f64() * 1000.0),
        peak_rss_mib: json_non_neg_f64(r.rss_mib),
        load_s,
        dag_s: json_non_neg_f64(r.stats.dag_time.as_secs_f64()),
        check_s: json_non_neg_f64(r.stats.check_time.as_secs_f64()),
        kproof_parse_ms,
        dag_nodes: r.stats.dag_nodes,
        dag_edges: r.stats.dag_edges,
        ideal_weighted_speedup: json_non_neg_f64(r.stats.ideal_weighted_speedup),
        cache_hits: r.stats.cache_stats.hits,
        cache_misses: r.stats.cache_stats.misses,
    };

    (receipt, sidecar)
}

pub(crate) fn print_stats_stderr(r: &RunReport<'_>) {
    let status = match r.outcome {
        KernelOutcome::Accepted => "ACCEPTED",
        KernelOutcome::Rejected(_) => "REJECTED",
        KernelOutcome::Declined(_) => "DECLINED",
    };
    eprintln!(
        "[sieve] {} | mode={} status={status} policy={:?} threads={} wall={:.3}s rss={:.1}MiB",
        r.label,
        r.mode.as_str(),
        r.policy,
        r.threads,
        r.total_wall.as_secs_f64(),
        r.rss_mib,
    );
    if let Some(load) = r.load_summary {
        eprintln!(
            "  load: modules={} bytes={} constants={} unique={} exprs={} elapsed={:.3}s (discover={:.3}s decode={:.3}s)",
            load.modules,
            load.total_bytes,
            load.constants,
            load.unique_constants,
            load.expr_nodes,
            load.elapsed.as_secs_f64(),
            load.discovery_time.as_secs_f64(),
            load.loading_time.as_secs_f64(),
        );
    }
    if let Some(lazy) = r.lazy_stats {
        let total_exprs = lazy.retained_exprs + lazy.reclaimed_exprs;
        let reclaim_pct = if total_exprs == 0 {
            0.0
        } else {
            (lazy.reclaimed_exprs as f64 / total_exprs as f64) * 100.0
        };
        eprintln!(
            "  lazy: waves={} wave_budget_mib={} modules={} bytes={} thms_stripped={} peak_exprs={} retained_exprs={} reclaimed_exprs={} ({:.1}%) load_elapsed={:.3}s (discover={:.3}s) peak_rss_mib={:.1}",
            lazy.waves,
            lazy.wave_budget_mib,
            lazy.modules,
            lazy.total_bytes,
            lazy.theorems_verified_and_stripped,
            lazy.peak_exprs,
            lazy.retained_exprs,
            lazy.reclaimed_exprs,
            reclaim_pct,
            lazy.loading_time.as_secs_f64(),
            lazy.discovery_time.as_secs_f64(),
            r.rss_mib,
        );
    }
    if let Some(cache) = r.olean_cache_stats {
        eprintln!("  olean_cache: hits={} misses={}", cache.hits, cache.misses,);
    }
    if !r.kproof_files.is_empty() {
        eprintln!(
            "  kproof: files={} modules=[{}] parse_ms={:.3}",
            r.kproof_files.len(),
            r.kproof_modules.join(","),
            json_non_neg_f64(r.kproof_parse_ms),
        );
    }
    eprintln!(
        "  check: total={} safe_checked={} ind_blocks={} unsafe_skipped={} trust_axioms={} dag_time={:.3}s check_time={:.3}s",
        r.stats.total_decls,
        r.stats.safe_checked,
        r.stats.inductive_blocks,
        r.stats.unsafe_skipped,
        r.stats.trust_axioms,
        r.stats.dag_time.as_secs_f64(),
        r.stats.check_time.as_secs_f64(),
    );
    if r.stats.dag_nodes > 0 {
        eprintln!(
            "  dag: nodes={} edges={} ideal_weighted_speedup={:.2}x | cache: hits={} misses={} inserts={} evictions={}",
            r.stats.dag_nodes,
            r.stats.dag_edges,
            r.stats.ideal_weighted_speedup,
            r.stats.cache_stats.hits,
            r.stats.cache_stats.misses,
            r.stats.cache_stats.inserts,
            r.stats.cache_stats.evictions,
        );
    }
    if let Some(allowed) = r.allowed_axioms {
        eprintln!(
            "  axioms: roots={} used=[{}] allowed=[{}] disallowed=[{}]",
            r.checked_axiom_roots.unwrap_or(0),
            r.used_axioms.unwrap_or(&[]).join(","),
            allowed.join(","),
            r.disallowed_axioms.unwrap_or(&[]).join(","),
        );
    } else if let Some(used) = r.used_axioms {
        eprintln!(
            "  axioms: roots={} used=[{}]",
            r.checked_axiom_roots.unwrap_or(0),
            used.join(","),
        );
    }
}

pub(crate) fn format_json_report_with_receipt(r: &RunReport<'_>, receipt: &ReceiptV1) -> String {
    let ok = matches!(r.outcome, KernelOutcome::Accepted);
    let exit_code = outcome_exit_code(r.outcome);
    let wall_s = json_non_neg_f64(r.total_wall.as_secs_f64()).max(1e-9);
    let elapsed_ms = json_non_neg_f64(r.total_wall.as_secs_f64() * 1000.0);
    let rss_mib = json_non_neg_f64(r.rss_mib);
    let kproof_parse_ms = json_non_neg_f64(r.kproof_parse_ms);
    let load_s = json_non_neg_f64(
        r.load_summary.map_or(0.0, |l| l.elapsed.as_secs_f64())
            + r.lazy_stats.map_or(0.0, |l| l.loading_time.as_secs_f64())
            + kproof_parse_ms / 1000.0,
    );
    let dag_s = json_non_neg_f64(r.stats.dag_time.as_secs_f64());
    let check_s = json_non_neg_f64(r.stats.check_time.as_secs_f64());
    let ideal_speedup = json_non_neg_f64(r.stats.ideal_weighted_speedup);
    let base_modules = r
        .load_summary
        .map(|l| l.modules)
        .or_else(|| r.lazy_stats.map(|l| l.modules));
    let modules_loaded = if r.kproof_files.is_empty() {
        base_modules.unwrap_or(1)
    } else {
        base_modules.unwrap_or(0) + r.kproof_modules.len()
    };
    let policy_str = policy_name(r.policy);
    let mut extra_fields = String::new();
    if !r.modules.is_empty() {
        append_json_str_array_field(&mut extra_fields, "modules", r.modules);
    }
    if let Some(lazy) = r.lazy_stats {
        extra_fields.push_str(&format!(
            ", \"lazy_proofs\": true, \"wave_budget_mib\": {}, \"waves\": {}, \"theorems_stripped\": {}, \"peak_exprs\": {}, \"retained_exprs\": {}, \"reclaimed_exprs\": {}",
            lazy.wave_budget_mib,
            lazy.waves,
            lazy.theorems_verified_and_stripped,
            lazy.peak_exprs,
            lazy.retained_exprs,
            lazy.reclaimed_exprs,
        ));
    }
    if let Some(cache) = r.olean_cache_stats {
        extra_fields.push_str(&format!(
            ", \"olean_cache_hits\": {}, \"olean_cache_misses\": {}",
            cache.hits, cache.misses,
        ));
    }
    if !r.kproof_files.is_empty() {
        append_json_str_array_field(&mut extra_fields, "kproof_files", r.kproof_files);
        append_json_str_array_field(&mut extra_fields, "kproof_modules", r.kproof_modules);
        extra_fields.push_str(&format!(", \"kproof_parse_ms\": {kproof_parse_ms:.3}"));
    }
    if let Some(allowed) = r.allowed_axioms {
        append_json_str_array_field(&mut extra_fields, "allowed_axioms", allowed);
        append_json_str_array_field(
            &mut extra_fields,
            "disallowed_axioms",
            r.disallowed_axioms.unwrap_or(&[]),
        );
    }
    if let Some(used) = r.used_axioms {
        append_json_str_array_field(&mut extra_fields, "used_axioms", used);
        extra_fields.push_str(&format!(
            ", \"checked_axiom_roots\": {}",
            r.checked_axiom_roots.unwrap_or(0)
        ));
    }
    let taint_strs: Vec<String> = receipt
        .taint_reasons
        .iter()
        .map(|t| t.as_str().to_string())
        .collect();
    extra_fields.push_str(&format!(
        ", \"verdict\": {}, \"tainted\": {}",
        json_escape(receipt.verdict.as_str()),
        receipt.is_tainted()
    ));
    append_json_str_array_field(&mut extra_fields, "taint_reasons", &taint_strs);
    append_json_str_array_field(&mut extra_fields, "axioms", &receipt.axioms);
    append_json_str_array_field(
        &mut extra_fields,
        "sorry_declarations",
        &receipt.sorry_declarations,
    );
    let fk_json = receipt
        .failure_kind
        .map_or_else(|| "null".to_string(), |k| json_escape(k.as_str()));
    let fr_json = receipt
        .failure_reason
        .as_deref()
        .map_or_else(|| "null".to_string(), json_escape);
    extra_fields.push_str(&format!(
        ", \"failure_kind\": {fk_json}, \"failure_reason\": {fr_json}"
    ));

    let (outcome_str, err_field) = match r.outcome {
        KernelOutcome::Accepted => ("accepted", String::new()),
        KernelOutcome::Rejected(e) => (
            "rejected",
            format!(", \"error\": {}", json_escape(&e.to_string())),
        ),
        KernelOutcome::Declined(reason) => {
            ("declined", format!(", \"error\": {}", json_escape(reason)))
        }
    };
    format!(
        "{{\"kernel\": \"sieve\", \"schema_version\": 1, \"runs\": [{{\"module\": {}, \"mode\": {}, \"constants\": {}, \"decls\": {}, \"wall_s\": {:.6}, \"elapsed_ms\": {:.3}, \"peak_rss_mib\": {:.3}, \"ok\": {}, \"outcome\": {}, \"exit_code\": {}, \"policy\": {}, \"threads\": {}, \"modules_loaded\": {}, \"load_s\": {:.6}, \"dag_s\": {:.6}, \"check_s\": {:.6}, \"safe_checked\": {}, \"inductive_blocks\": {}, \"unsafe_skipped\": {}, \"trust_axioms\": {}, \"dag_nodes\": {}, \"dag_edges\": {}, \"ideal_weighted_speedup\": {:.3}, \"cache_hits\": {}, \"cache_misses\": {}{}{}}}], \"receipt\": {}}}",
        json_escape(r.label),
        json_escape(r.mode.as_str()),
        r.stats.total_decls,
        r.stats.total_decls,
        wall_s,
        elapsed_ms,
        rss_mib,
        ok,
        json_escape(outcome_str),
        exit_code,
        json_escape(policy_str),
        r.threads,
        modules_loaded,
        load_s,
        dag_s,
        check_s,
        r.stats.safe_checked,
        r.stats.inductive_blocks,
        r.stats.unsafe_skipped,
        r.stats.trust_axioms,
        r.stats.dag_nodes,
        r.stats.dag_edges,
        ideal_speedup,
        r.stats.cache_stats.hits,
        r.stats.cache_stats.misses,
        extra_fields,
        err_field,
        receipt.to_json_compact(),
    )
}

#[cfg(test)]
pub(crate) fn format_json_report(r: &RunReport<'_>) -> String {
    let (receipt, _) = build_receipt_and_sidecar(r);
    format_json_report_with_receipt(r, &receipt)
}

pub(crate) fn finish_run(cli: &CliArgs, report: &RunReport<'_>) -> ! {
    let need_artifacts = cli.json || cli.receipt_out.is_some() || cli.timing_sidecar_out.is_some();
    let artifacts = need_artifacts.then(|| build_receipt_and_sidecar(report));

    if let (Some(path), Some((receipt, _))) = (cli.receipt_out.as_deref(), artifacts.as_ref()) {
        if let Err(err) = write_atomic(Path::new(path), receipt.to_json_pretty().as_bytes()) {
            eprintln!("error: {err}");
            process::exit(2);
        }
    }
    if let (Some(path), Some((_, sidecar))) =
        (cli.timing_sidecar_out.as_deref(), artifacts.as_ref())
    {
        if let Err(err) = write_atomic(Path::new(path), sidecar.to_json_pretty().as_bytes()) {
            eprintln!("error: {err}");
            process::exit(2);
        }
    }

    if cli.stats {
        print_stats_stderr(report);
    }
    if cli.json {
        if let Some((receipt, _)) = artifacts.as_ref() {
            println!("{}", format_json_report_with_receipt(report, receipt));
        }
    }
    exit_for_outcome(report.outcome);
}

pub(crate) fn run_diff_receipt_mode(base_path: &str, head_path: &str, cli: &CliArgs) -> ! {
    let base = match ReceiptV1::from_file(Path::new(base_path)) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("error loading base receipt {base_path}: {err}");
            process::exit(2);
        }
    };
    let head = match ReceiptV1::from_file(Path::new(head_path)) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("error loading head receipt {head_path}: {err}");
            process::exit(2);
        }
    };
    let diff = diff_receipts(&base, &head);
    if cli.json {
        println!("{}", diff.to_json());
    } else {
        print!("{}", diff.format_text());
    }
    if cli.no_regressions && diff.has_regressions() {
        process::exit(1);
    }
    process::exit(0);
}

pub(crate) struct AxiomAuditReport {
    pub(crate) used_axioms: Vec<String>,
    pub(crate) disallowed_axioms: Option<Vec<String>>,
    pub(crate) checked_axiom_roots: usize,
}

pub(crate) fn build_name_to_decls(arena: &GlobalArena) -> FxHashMap<NameId, Vec<usize>> {
    let mut map: FxHashMap<NameId, Vec<usize>> =
        FxHashMap::with_capacity_and_hasher(arena.decls.len(), Default::default());
    for (idx, decl) in arena.decls.iter().enumerate() {
        map.entry(decl.name()).or_default().push(idx);
    }
    map
}

pub(crate) fn resolve_explicit_roots(
    arena: &GlobalArena,
    name_to_decls: &FxHashMap<NameId, Vec<usize>>,
    targets: &[String],
) -> (Vec<usize>, Vec<String>) {
    let mut roots = Vec::new();
    let mut missing = Vec::new();
    let mut special_by_formatted: FxHashMap<String, Vec<usize>> = FxHashMap::default();
    if !targets.is_empty() {
        let target_set: HashSet<&str> = targets.iter().map(String::as_str).collect();
        for (idx, decl) in arena.decls.iter().enumerate() {
            if name_needs_formatted_fallback(arena, decl.name()) {
                let formatted = arena.format_name(decl.name());
                if target_set.contains(formatted.as_str()) {
                    special_by_formatted.entry(formatted).or_default().push(idx);
                }
            }
        }
    }

    for target in targets {
        let before = roots.len();
        if !target.is_empty() && target != "[anonymous]" {
            let parts: Vec<&str> = target.split('.').collect();
            if let Some(nid) = arena.lookup_name_path(&parts) {
                if arena.format_name(nid) == *target {
                    if let Some(indices) = name_to_decls.get(&nid) {
                        roots.extend_from_slice(indices);
                    }
                }
            }
        }
        if let Some(indices) = special_by_formatted.get(target.as_str()) {
            roots.extend_from_slice(indices);
        }
        if roots.len() == before {
            missing.push(target.clone());
        }
    }

    (roots, missing)
}

pub(crate) fn is_compiler_trust_axiom_name(name: &str) -> bool {
    is_compiler_trust_axiom(name)
}

#[derive(Default)]
pub(crate) struct ReceiptData {
    pub(crate) targets: Vec<ReceiptTarget>,
    pub(crate) axioms: Vec<String>,
    pub(crate) sorry_declarations: Vec<String>,
}

#[derive(Copy, Clone, Default)]
pub(crate) struct ReceiptCollectOpts {
    pub(crate) include_targets: bool,
    pub(crate) skip_sorry_scan: bool,
}

pub(crate) fn resolve_scope_roots(
    arena: &GlobalArena,
    mode: RunMode,
    name_to_decls: &FxHashMap<NameId, Vec<usize>>,
    kproof_root_names: &[NameId],
    delta_decl_start: Option<usize>,
    upgraded_indices: &[usize],
    check_axioms_of: &[String],
) -> (Vec<usize>, Vec<String>) {
    let (mut roots, missing_roots) = if !check_axioms_of.is_empty() {
        resolve_explicit_roots(arena, name_to_decls, check_axioms_of)
    } else if mode == RunMode::OleanAndKProof {
        let mut r = Vec::new();
        for &name in kproof_root_names {
            if let Some(indices) = name_to_decls.get(&name) {
                r.extend_from_slice(indices);
            }
        }
        if let Some(start) = delta_decl_start {
            r.extend(start..arena.decls.len());
        }
        r.extend_from_slice(upgraded_indices);
        (r, Vec::new())
    } else {
        ((0..arena.decls.len()).collect(), Vec::new())
    };
    roots.sort_unstable();
    roots.dedup();
    (roots, missing_roots)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn collect_receipt_data(
    arena: &GlobalArena,
    mode: RunMode,
    kproof_root_names: &[NameId],
    delta_decl_start: Option<usize>,
    upgraded_indices: &[usize],
    check_axioms_of: &[String],
    lazy_axioms: Option<&LazyAxiomTracker>,
    extra_theorems: &[Decl],
    audit: Option<&AxiomAuditReport>,
    opts: ReceiptCollectOpts,
) -> ReceiptData {
    collect_receipt_data_with_sorry_seeds(
        arena,
        mode,
        kproof_root_names,
        delta_decl_start,
        upgraded_indices,
        check_axioms_of,
        lazy_axioms,
        extra_theorems,
        audit,
        opts,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn collect_receipt_data_with_sorry_seeds(
    arena: &GlobalArena,
    mode: RunMode,
    kproof_root_names: &[NameId],
    delta_decl_start: Option<usize>,
    upgraded_indices: &[usize],
    check_axioms_of: &[String],
    lazy_axioms: Option<&LazyAxiomTracker>,
    extra_theorems: &[Decl],
    audit: Option<&AxiomAuditReport>,
    opts: ReceiptCollectOpts,
    extra_sorry_seeds: Option<&HashSet<String>>,
) -> ReceiptData {
    if arena.decls.is_empty() {
        return ReceiptData::default();
    }

    // Fast path for plain `--json` without `--receipt-out` or `--check-axioms-of`:
    // skip target hashing (`CanonicalExprHasher`) and skip building `name_to_decls`
    // unless `sorryAx` actually exists in non-lazy / tracked scope.
    if !opts.include_targets && check_axioms_of.is_empty() && mode != RunMode::OleanAndKProof {
        let axioms = if let Some(a) = audit {
            a.used_axioms.clone()
        } else {
            collect_all_arena_axioms(arena, lazy_axioms)
        };
        let has_seeds = extra_sorry_seeds.is_some_and(|s| !s.is_empty());
        let sorry_declarations = if opts.skip_sorry_scan
            || (!has_seeds && !arena_mentions_sorry_ax(arena, lazy_axioms))
        {
            Vec::new()
        } else {
            let name_to_decls = build_name_to_decls(arena);
            let scope_roots: Vec<usize> = (0..arena.decls.len()).collect();
            collect_sorry_declarations_with_lazy_and_seeds(
                arena,
                &name_to_decls,
                &scope_roots,
                lazy_axioms,
                extra_theorems,
                extra_sorry_seeds,
            )
        };
        return ReceiptData {
            targets: Vec::new(),
            axioms,
            sorry_declarations,
        };
    }

    let name_to_decls = build_name_to_decls(arena);
    let (axiom_roots, _) = resolve_scope_roots(
        arena,
        mode,
        &name_to_decls,
        kproof_root_names,
        delta_decl_start,
        upgraded_indices,
        check_axioms_of,
    );

    let axioms = if let Some(a) = audit
        .filter(|a| mode != RunMode::OleanAndKProof && a.checked_axiom_roots == axiom_roots.len())
    {
        a.used_axioms.clone()
    } else {
        collect_transitive_axioms_with_lazy(
            arena,
            &name_to_decls,
            &axiom_roots,
            lazy_axioms,
            extra_theorems,
        )
    };
    let sorry_declarations = if opts.skip_sorry_scan {
        Vec::new()
    } else {
        collect_sorry_declarations_with_lazy_and_seeds(
            arena,
            &name_to_decls,
            &axiom_roots,
            lazy_axioms,
            extra_theorems,
            extra_sorry_seeds,
        )
    };

    let targets = if opts.include_targets {
        // Soundness invariant: `target_roots ⊆ axiom_roots` in every mode so no
        // target can be attested in `receipt.targets` without full axiom/sorry auditing.
        let target_roots = &axiom_roots;
        let mut hasher = CanonicalExprHasher::new();
        let mut out = Vec::with_capacity(target_roots.len());
        for &idx in target_roots {
            if let Some(decl) = arena.decls.get(idx) {
                out.push(ReceiptTarget {
                    name: format_receipt_target_name(arena, decl.name()),
                    type_sha256: hasher.decl_type_sha256(arena, decl),
                });
            }
        }
        out.sort();
        out.dedup();
        out
    } else {
        Vec::new()
    };

    ReceiptData {
        targets,
        axioms,
        sorry_declarations,
    }
}

fn resolve_explicit_roots_view(
    view: &flk_kernel::audit_support::AuditProgramView<'_>,
    targets: &[String],
) -> (Vec<usize>, Vec<String>) {
    let mut roots = Vec::new();
    let mut missing = Vec::new();
    if targets.is_empty() {
        return (roots, missing);
    }

    // `DirectProgram::finish()` prunes `CompactNames`'s lookup index to `SPECIAL_PATHS`, so
    // resolve every explicit target in one pass over declarations without relying on full
    // name-table hash indices: fast zero-alloc `matches_str_path` for normal names and
    // `format_name` fallback for numeric/empty/dotted segments.
    let target_parts: Vec<Option<Vec<&str>>> = targets
        .iter()
        .map(|t| {
            if !t.is_empty() && t != "[anonymous]" {
                Some(t.split('.').collect())
            } else {
                None
            }
        })
        .collect();
    let mut matched_by_target: Vec<Vec<usize>> = vec![Vec::new(); targets.len()];
    let names = view.names();
    for idx in 0..view.decl_count() {
        let Some(decl) = view.decl_at(idx) else {
            continue;
        };
        if names_need_formatted_fallback(names, decl.name) {
            let formatted = view.format_name(decl.name);
            for (ti, target) in targets.iter().enumerate() {
                if *target == formatted {
                    matched_by_target[ti].push(idx);
                }
            }
        } else {
            for (ti, parts_opt) in target_parts.iter().enumerate() {
                if let Some(parts) = parts_opt.as_deref() {
                    if view.name_matches_str_path(decl.name, parts) {
                        matched_by_target[ti].push(idx);
                    }
                }
            }
        }
    }

    for (ti, target) in targets.iter().enumerate() {
        if matched_by_target[ti].is_empty() {
            missing.push(target.clone());
        } else {
            roots.extend_from_slice(&matched_by_target[ti]);
        }
    }

    roots.sort_unstable();
    roots.dedup();
    (roots, missing)
}

/// Zero-copy `DirectProgram` axiom audit matching `audit_axioms` semantics without `GlobalArena`.
pub(crate) fn audit_axioms_direct(
    program: &flk_kernel::DirectProgram,
    allowed: Option<&[String]>,
    check_axioms_of: &[String],
    outcome: &mut KernelOutcome,
) -> Option<AxiomAuditReport> {
    if allowed.is_none() && check_axioms_of.is_empty() {
        return None;
    }

    let (used_axioms, checked_axiom_roots, missing_roots) = if check_axioms_of.is_empty() {
        (program.collect_axioms(), program.total_decls(), Vec::new())
    } else {
        program.with_raw_audit_view(|view| {
            let (roots, missing) = resolve_explicit_roots_view(view, check_axioms_of);
            let checked = roots.len();
            let used =
                collect_transitive_axioms_view(view, &roots, program.skipped_unsafe_axioms());
            (used, checked, missing)
        })
    };

    Some(finalize_axiom_audit_report(
        used_axioms,
        checked_axiom_roots,
        missing_roots,
        allowed,
        outcome,
    ))
}

/// Zero-copy `DirectProgram` receipt data collection matching `collect_receipt_data` without `GlobalArena`.
pub(crate) fn collect_receipt_data_direct(
    program: &flk_kernel::DirectProgram,
    check_axioms_of: &[String],
    audit: Option<&AxiomAuditReport>,
    opts: ReceiptCollectOpts,
) -> ReceiptData {
    if program.total_decls() == 0 {
        return ReceiptData::default();
    }

    program.with_raw_audit_view(|view| {
        if !opts.include_targets && check_axioms_of.is_empty() {
            let axioms = if let Some(a) = audit {
                a.used_axioms.clone()
            } else {
                program.collect_axioms()
            };
            let skipped = program.skipped_unsafe_axioms();
            let sorry_declarations =
                if opts.skip_sorry_scan || !view_mentions_sorry_ax(view, skipped) {
                    Vec::new()
                } else {
                    let scope_roots: Vec<usize> = (0..view.decl_count()).collect();
                    collect_sorry_declarations_view(view, &scope_roots, skipped)
                };
            return ReceiptData {
                targets: Vec::new(),
                axioms,
                sorry_declarations,
            };
        }

        let axiom_roots: Vec<usize> = if !check_axioms_of.is_empty() {
            resolve_explicit_roots_view(view, check_axioms_of).0
        } else {
            (0..view.decl_count()).collect()
        };

        let axioms = if let Some(a) = audit.filter(|a| {
            if check_axioms_of.is_empty() {
                a.checked_axiom_roots == program.total_decls()
            } else {
                a.checked_axiom_roots == axiom_roots.len()
            }
        }) {
            a.used_axioms.clone()
        } else if check_axioms_of.is_empty() {
            program.collect_axioms()
        } else {
            collect_transitive_axioms_view(view, &axiom_roots, program.skipped_unsafe_axioms())
        };

        let sorry_declarations = if opts.skip_sorry_scan {
            Vec::new()
        } else {
            collect_sorry_declarations_view(view, &axiom_roots, program.skipped_unsafe_axioms())
        };

        let targets = if opts.include_targets {
            let level_has_param = view.compute_level_has_param();
            let mut hasher = CanonicalExprHasher::new();
            let mut out = Vec::with_capacity(axiom_roots.len());
            for &idx in &axiom_roots {
                if let Some(decl) = view.decl_at(idx) {
                    let raw_name = view.format_name(decl.name);
                    let name = if raw_name.is_empty() {
                        "[empty]".to_string()
                    } else {
                        raw_name
                    };
                    out.push(ReceiptTarget {
                        name,
                        type_sha256: hasher.decl_type_sha256_view(view, &level_has_param, &decl),
                    });
                }
            }
            out.sort();
            out.dedup();
            out
        } else {
            Vec::new()
        };

        ReceiptData {
            targets,
            axioms,
            sorry_declarations,
        }
    })
}

pub(crate) fn format_receipt_target_name(arena: &GlobalArena, id: NameId) -> String {
    let name = arena.format_name(id);
    if name.is_empty() {
        "[empty]".to_string()
    } else {
        name
    }
}

pub(crate) fn canonical_olean_input_path(mod_name: &str, ext: &str) -> String {
    format!("{}.{ext}", mod_name.replace('.', "/"))
}

pub(crate) fn normalize_slash_path(path: &Path) -> String {
    let mut parts: Vec<String> = Vec::new();
    let mut is_abs = false;
    for comp in path.components() {
        match comp {
            Component::Prefix(p) => {
                let s = p.as_os_str().to_string_lossy();
                let stripped = s
                    .strip_prefix(r"\\?\UNC\")
                    .map(|rest| format!("//{rest}"))
                    .or_else(|| s.strip_prefix(r"\\?\").map(str::to_string))
                    .unwrap_or_else(|| s.into_owned());
                parts.push(stripped.replace('\\', "/"));
            }
            Component::RootDir => is_abs = true,
            Component::CurDir => {}
            Component::ParentDir => {
                if parts.last().is_some_and(|p| p != "..") {
                    parts.pop();
                } else if !is_abs {
                    parts.push("..".to_string());
                }
            }
            Component::Normal(seg) => {
                parts.push(seg.to_string_lossy().into_owned());
            }
        }
    }
    let mut out = if is_abs {
        if parts.first().is_some_and(|p| p.ends_with(':')) {
            format!("{}/{}", parts[0], parts[1..].join("/"))
        } else {
            format!("/{}", parts.join("/"))
        }
    } else {
        parts.join("/")
    };
    if out.is_empty() {
        out.push('.');
    }
    out
}

pub(crate) fn canonical_input_file_path(raw: &str) -> String {
    let p = Path::new(raw);
    if let (Ok(cwd), Ok(canon)) = (
        env::current_dir().and_then(fs::canonicalize),
        fs::canonicalize(p),
    ) {
        if let Ok(rel) = canon.strip_prefix(&cwd) {
            let norm = normalize_slash_path(rel);
            if !norm.is_empty() && norm != "." {
                return norm;
            }
        }
    }
    normalize_slash_path(p)
}

pub(crate) fn append_olean_digests_to_receipt(
    digests: Vec<LoadedInputDigest>,
    out: &mut Vec<ReceiptInput>,
) {
    for d in digests {
        out.push(ReceiptInput {
            kind: d.kind.to_string(),
            path: canonical_olean_input_path(&d.module, d.ext),
            bytes: d.bytes,
            sha256: d.sha256,
        });
    }
}

pub(crate) fn snapshot_kproof_provenance_path(raw: &str) -> String {
    fs::canonicalize(raw)
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|_| raw.to_string())
}

pub(crate) fn record_kproof_bytes_input(path: &str, bytes: &[u8], out: &mut Vec<ReceiptInput>) {
    out.push(ReceiptInput {
        kind: "kproof".to_string(),
        path: canonical_input_file_path(path),
        bytes: bytes.len() as u64,
        sha256: sha256_hex(bytes),
    });
}

pub(crate) fn record_snapshot_inputs_to_receipt(
    snap_path: &str,
    snap_bytes: u64,
    snap_sha256: String,
    provenance: &[SnapshotInputProvenance],
    out: &mut Vec<ReceiptInput>,
) {
    out.push(ReceiptInput {
        kind: "flksnap".to_string(),
        path: canonical_input_file_path(snap_path),
        bytes: snap_bytes,
        sha256: snap_sha256,
    });
    for p in provenance {
        if !p.kind.is_empty() && !p.module.is_empty() && is_valid_sha256_hex(&p.sha256) {
            let path = if p.ext == "kproof" {
                // Never call `fs::canonicalize` on untrusted provenance strings from a `.flksnap`.
                normalize_slash_path(Path::new(&p.module))
            } else {
                canonical_olean_input_path(&p.module, &p.ext)
            };
            out.push(ReceiptInput {
                kind: p.kind.clone(),
                path,
                bytes: p.bytes,
                sha256: p.sha256.clone(),
            });
        }
    }
}

pub(crate) fn paths_refer_to_same_file(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    if let (Ok(ca), Ok(cb)) = (fs::canonicalize(a), fs::canonicalize(b)) {
        if ca == cb {
            return true;
        }
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if let (Ok(ma), Ok(mb)) = (fs::metadata(a), fs::metadata(b)) {
            if ma.dev() == mb.dev() && ma.ino() == mb.ino() {
                return true;
            }
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn enforce_kproof_compiler_axiom_gate(
    arena: &GlobalArena,
    name_to_decls: &FxHashMap<NameId, Vec<usize>>,
    kproof_root_names: &[NameId],
    delta_decl_start: Option<usize>,
    upgraded_indices: &[usize],
    lazy_axioms: Option<&LazyAxiomTracker>,
    extra_theorems: &[Decl],
    outcome: &mut KernelOutcome,
) {
    if !matches!(outcome, KernelOutcome::Accepted)
        || (kproof_root_names.is_empty()
            && delta_decl_start.is_none_or(|start| start >= arena.decls.len())
            && upgraded_indices.is_empty())
    {
        return;
    }
    let mut roots = Vec::new();
    for &name in kproof_root_names {
        if let Some(indices) = name_to_decls.get(&name) {
            roots.extend_from_slice(indices);
        }
    }
    if let Some(start) = delta_decl_start {
        roots.extend(start..arena.decls.len());
    }
    roots.extend_from_slice(upgraded_indices);
    roots.sort_unstable();
    roots.dedup();
    if roots.is_empty() {
        return;
    }
    let used = collect_transitive_axioms_with_lazy(
        arena,
        name_to_decls,
        &roots,
        lazy_axioms,
        extra_theorems,
    );
    if let Some(ax) = used.iter().find(|a| is_compiler_trust_axiom_name(a)) {
        *outcome = KernelOutcome::Declined(format!("unsupported compiler axiom: {ax}"));
    }
}

pub(crate) fn enforce_builtins_pin(arena: &GlobalArena, verify: bool, outcome: &mut KernelOutcome) {
    if verify && matches!(outcome, KernelOutcome::Accepted) {
        if let Err(err) = verify_builtins(arena) {
            *outcome = KernelOutcome::Rejected(err);
        }
    }
}

pub(crate) fn finalize_axiom_audit_report(
    used_axioms: Vec<String>,
    checked_axiom_roots: usize,
    missing_roots: Vec<String>,
    allowed: Option<&[String]>,
    outcome: &mut KernelOutcome,
) -> AxiomAuditReport {
    let disallowed_axioms = allowed.map(|allowed_list| {
        let allowed_set: HashSet<&str> = allowed_list.iter().map(String::as_str).collect();
        used_axioms
            .iter()
            .filter(|ax| !allowed_set.contains(ax.as_str()))
            .cloned()
            .collect::<Vec<_>>()
    });

    if matches!(outcome, KernelOutcome::Accepted) {
        if !missing_roots.is_empty() {
            *outcome = unknown_decl_roots_error(&missing_roots);
        } else if let Some(disallowed) = disallowed_axioms.as_deref() {
            if !disallowed.is_empty() {
                *outcome = disallowed_axioms_error(disallowed);
            }
        }
    }

    AxiomAuditReport {
        used_axioms,
        disallowed_axioms,
        checked_axiom_roots,
    }
}

pub(crate) fn disallowed_axioms_error(disallowed: &[String]) -> KernelOutcome {
    KernelOutcome::Rejected(KernelError::new(
        "DISALLOWED_AXIOM",
        format!("disallowed axiom(s): {}", disallowed.join(", ")),
    ))
}

pub(crate) fn unknown_decl_roots_error(missing: &[String]) -> KernelOutcome {
    KernelOutcome::Rejected(KernelError::new(
        "UNKNOWN_DECL",
        format!(
            "declaration(s) not found for --check-axioms-of: {}",
            missing.join(", ")
        ),
    ))
}

#[cfg(test)]
pub(crate) fn audit_axioms(
    arena: &GlobalArena,
    mode: RunMode,
    kproof_root_names: &[NameId],
    allowed: Option<&[String]>,
    check_axioms_of: &[String],
    outcome: &mut KernelOutcome,
) -> Option<AxiomAuditReport> {
    audit_axioms_with_lazy(
        arena,
        mode,
        kproof_root_names,
        None,
        &[],
        allowed,
        check_axioms_of,
        None,
        &[],
        None,
        outcome,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn audit_axioms_with_lazy(
    arena: &GlobalArena,
    mode: RunMode,
    kproof_root_names: &[NameId],
    delta_decl_start: Option<usize>,
    upgraded_indices: &[usize],
    allowed: Option<&[String]>,
    check_axioms_of: &[String],
    lazy_axioms: Option<&LazyAxiomTracker>,
    extra_theorems: &[Decl],
    precomputed_name_to_decls: Option<&FxHashMap<NameId, Vec<usize>>>,
    outcome: &mut KernelOutcome,
) -> Option<AxiomAuditReport> {
    if allowed.is_none() && check_axioms_of.is_empty() {
        return None;
    }

    // Fast path for full-arena `--allowed-axioms` without `--check-axioms-of` or `.kproof`
    // overlays: every `Decl::Axiom` in `arena.decls` is already a root, so transitive
    // reachability equals `collect_all_arena_axioms()` in O(N_decls) without walking exprs.
    let (used_axioms, checked_axiom_roots, missing_roots) = if check_axioms_of.is_empty()
        && mode != RunMode::OleanAndKProof
        && delta_decl_start.is_none()
        && upgraded_indices.is_empty()
    {
        (
            collect_all_arena_axioms(arena, lazy_axioms),
            arena.decls.len(),
            Vec::new(),
        )
    } else {
        let owned_map;
        let name_to_decls = match precomputed_name_to_decls {
            Some(map) => map,
            None => {
                owned_map = build_name_to_decls(arena);
                &owned_map
            }
        };
        let (roots, missing_roots) = resolve_scope_roots(
            arena,
            mode,
            name_to_decls,
            kproof_root_names,
            delta_decl_start,
            upgraded_indices,
            check_axioms_of,
        );
        let checked_axiom_roots = roots.len();
        let used_axioms = collect_transitive_axioms_with_lazy(
            arena,
            name_to_decls,
            &roots,
            lazy_axioms,
            extra_theorems,
        );
        (used_axioms, checked_axiom_roots, missing_roots)
    };
    Some(finalize_axiom_audit_report(
        used_axioms,
        checked_axiom_roots,
        missing_roots,
        allowed,
        outcome,
    ))
}

pub(crate) fn empty_audit_report(
    allowed: Option<&[String]>,
    check_axioms_of: &[String],
) -> Option<AxiomAuditReport> {
    if allowed.is_none() && check_axioms_of.is_empty() {
        return None;
    }
    Some(AxiomAuditReport {
        used_axioms: Vec::new(),
        disallowed_axioms: allowed.map(|_| Vec::new()),
        checked_axiom_roots: 0,
    })
}

pub(crate) fn build_run_label(
    mode: RunMode,
    olean_modules: &[String],
    kproof_files: &[String],
    kproof_modules: &[String],
) -> String {
    match mode {
        RunMode::Olean => olean_modules.join(","),
        RunMode::KProof => {
            if kproof_modules.len() == kproof_files.len() && !kproof_modules.is_empty() {
                kproof_modules.join(",")
            } else {
                kproof_files.join(",")
            }
        }
        RunMode::OleanAndKProof => {
            let mut parts = olean_modules.to_vec();
            if kproof_modules.len() == kproof_files.len() && !kproof_modules.is_empty() {
                parts.extend(kproof_modules.iter().cloned());
            } else {
                parts.extend(kproof_files.iter().cloned());
            }
            parts.join(",")
        }
        RunMode::Ndjson => String::new(),
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn fail_loaded_arena(
    arena: &GlobalArena,
    mode: RunMode,
    kproof_root_names: &[NameId],
    delta_decl_start: Option<usize>,
    upgraded_indices: &[usize],
    allowed: Option<&[String]>,
    check_axioms_of: &[String],
    lazy_axioms: Option<&LazyAxiomTracker>,
    extra_theorems: &[Decl],
    receipt_summary_needed: bool,
    receipt_opts: ReceiptCollectOpts,
    err: KernelError,
) -> (
    KernelOutcome,
    CheckStats,
    Option<AxiomAuditReport>,
    ReceiptData,
) {
    let stats = CheckStats {
        total_decls: arena.num_decls(),
        ..CheckStats::default()
    };
    let mut outcome = loader_error_outcome(err);
    let audit = audit_axioms_with_lazy(
        arena,
        mode,
        kproof_root_names,
        delta_decl_start,
        upgraded_indices,
        allowed,
        check_axioms_of,
        lazy_axioms,
        extra_theorems,
        None,
        &mut outcome,
    );
    let receipt_data = if receipt_summary_needed {
        collect_receipt_data(
            arena,
            mode,
            kproof_root_names,
            delta_decl_start,
            upgraded_indices,
            check_axioms_of,
            lazy_axioms,
            extra_theorems,
            audit.as_ref(),
            receipt_opts,
        )
    } else {
        ReceiptData::default()
    };
    (outcome, stats, audit, receipt_data)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn finalize_audit_and_receipt(
    arena: &GlobalArena,
    mode: RunMode,
    kproof_root_names: &[NameId],
    delta_decl_start: Option<usize>,
    upgraded_indices: &[usize],
    allowed_axioms: Option<&[String]>,
    check_axioms_of: &[String],
    lazy_axioms: Option<&LazyAxiomTracker>,
    extra_theorems: &[Decl],
    precomputed_name_map: Option<&FxHashMap<NameId, Vec<usize>>>,
    receipt_summary_needed: bool,
    receipt_opts: ReceiptCollectOpts,
    wall_start: Instant,
    outcome: &mut KernelOutcome,
) -> (Option<AxiomAuditReport>, ReceiptData, Duration) {
    let audit = audit_axioms_with_lazy(
        arena,
        mode,
        kproof_root_names,
        delta_decl_start,
        upgraded_indices,
        allowed_axioms,
        check_axioms_of,
        lazy_axioms,
        extra_theorems,
        precomputed_name_map,
        outcome,
    );
    let total_wall = wall_start.elapsed();
    let receipt_data = if receipt_summary_needed {
        collect_receipt_data(
            arena,
            mode,
            kproof_root_names,
            delta_decl_start,
            upgraded_indices,
            check_axioms_of,
            lazy_axioms,
            extra_theorems,
            audit.as_ref(),
            receipt_opts,
        )
    } else {
        ReceiptData::default()
    };
    (audit, receipt_data, total_wall)
}
