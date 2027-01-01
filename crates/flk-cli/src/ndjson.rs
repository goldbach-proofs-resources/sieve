//! NDJSON / Lean4Lean export verification mode (file, `$IN`, and stdin streaming).
//!
//! All NDJSON modes — plain, `--allowed-axioms`, `--check-axioms-of`, `--json`,
//! `--receipt-out`, `--verify-builtins`, and `--sandbox-strict` — stream directly into
//! `DirectProgram` (eliminating `GlobalArena` dual residency and `NdjsonParser<GlobalArena>`
//! binary monomorphization).

use std::env;
use std::io::{self, Read};
use std::path::Path;
use std::time::{Duration, Instant};

use crate::builtins_audit::verify_builtins_direct;
use flk_frontend::axiom_audit::ndjson_error_to_outcome;
use flk_frontend::io::check_file_v2_oneshot_with_parse_threads;
use flk_frontend::parse::ndjson::{
    parse_ndjson_file_direct_bounded_with_threads, parse_ndjson_reader_direct_with_summary,
    NdjsonStreamSummary,
};
use flk_frontend::parse::olean_loader::DEFAULT_MAX_NDJSON_FILE_BYTES;
use flk_frontend::receipt::ReceiptInput;
use flk_ir::types::{KernelError, KernelOutcome};
use flk_kernel::decl::{CheckConfig, CheckStats};
use flk_kernel::{check_direct_program, CheckPolicy, DirectProgram};

use crate::args::{effective_parse_thread_count, effective_thread_count, CliArgs, RunMode};
use crate::report::{
    audit_axioms_direct, build_verifier_flags, canonical_input_file_path,
    collect_receipt_data_direct, empty_audit_report, finish_run, peak_rss_mib, AxiomAuditReport,
    ReceiptCollectOpts, ReceiptData, RunReport,
};
use crate::sandbox_linux;

pub(crate) struct NdjsonReadOutcome {
    pub(crate) outcome: KernelOutcome,
    pub(crate) stats: CheckStats,
    pub(crate) audit: Option<AxiomAuditReport>,
    pub(crate) inputs: Vec<ReceiptInput>,
    pub(crate) receipt_data: ReceiptData,
    pub(crate) total_wall: Duration,
}

fn stream_error_outcome(e: KernelError) -> KernelOutcome {
    if e.code == "NDJSON_LIMIT" {
        KernelOutcome::Rejected(e)
    } else {
        KernelOutcome::Declined(format!("[{}] {}", e.code, e.detail))
    }
}

#[cfg(test)]
pub(crate) fn read_bounded_stdin<R: Read>(
    reader: &mut R,
    max_bytes: u64,
) -> Result<Vec<u8>, KernelOutcome> {
    let mut buf = Vec::new();
    if let Err(e) = reader
        .take(max_bytes.saturating_add(1))
        .read_to_end(&mut buf)
    {
        return Err(KernelOutcome::Declined(format!(
            "I/O error reading stdin: {e}"
        )));
    }
    if (buf.len() as u64) > max_bytes {
        return Err(KernelOutcome::Rejected(KernelError::new(
            "NDJSON_LIMIT",
            format!("<stdin>: stream exceeds limit {max_bytes} bytes"),
        )));
    }
    Ok(buf)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn check_ndjson_direct_for_audit(
    parse_result: Result<DirectProgram, KernelError>,
    summary: &NdjsonStreamSummary,
    empty_file_msg: &'static str,
    config: CheckConfig,
    verify_builtins_flag: bool,
    sandbox_strict: bool,
    allowed: Option<&[String]>,
    check_axioms_of: &[String],
    receipt_summary_needed: bool,
    receipt_opts: ReceiptCollectOpts,
    wall_start: Option<Instant>,
    leak_on_exit: bool,
) -> (
    KernelOutcome,
    CheckStats,
    Option<AxiomAuditReport>,
    ReceiptData,
    Duration,
) {
    match parse_result {
        Ok(_) if !summary.has_records => {
            let msg = if summary.bytes_read == 0 {
                empty_file_msg
            } else {
                "empty ndjson input"
            };
            (
                KernelOutcome::Rejected(KernelError::new("EMPTY_INPUT", msg)),
                CheckStats::default(),
                empty_audit_report(allowed, check_axioms_of),
                ReceiptData::default(),
                wall_start.map_or(Duration::ZERO, |t| t.elapsed()),
            )
        }
        Ok(program) => {
            if sandbox_strict {
                if let Err(msg) = sandbox_linux::apply_strict_sandbox() {
                    return (
                        KernelOutcome::Declined(format!("sandbox error: {msg}")),
                        CheckStats::default(),
                        empty_audit_report(allowed, check_axioms_of),
                        ReceiptData::default(),
                        wall_start.map_or(Duration::ZERO, |t| t.elapsed()),
                    );
                }
            }
            let mut pre_audit_outcome = KernelOutcome::Accepted;
            let audit =
                audit_axioms_direct(&program, allowed, check_axioms_of, &mut pre_audit_outcome);
            let receipt_data = if receipt_summary_needed {
                collect_receipt_data_direct(&program, check_axioms_of, audit.as_ref(), receipt_opts)
            } else {
                ReceiptData::default()
            };
            let (mut outcome, stats) = check_direct_program(&program, config);
            if verify_builtins_flag && matches!(outcome, KernelOutcome::Accepted) {
                if let Err(err) = verify_builtins_direct(&program) {
                    outcome = KernelOutcome::Rejected(err);
                }
            }
            if matches!(outcome, KernelOutcome::Accepted) {
                outcome = pre_audit_outcome;
            }
            let total_wall = wall_start.map_or(Duration::ZERO, |t| t.elapsed());
            if leak_on_exit {
                std::mem::forget(program);
            }
            (outcome, stats, audit, receipt_data, total_wall)
        }
        Err(e) => (
            ndjson_error_to_outcome(e),
            CheckStats::default(),
            empty_audit_report(allowed, check_axioms_of),
            ReceiptData::default(),
            wall_start.map_or(Duration::ZERO, |t| t.elapsed()),
        ),
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn check_ndjson_file_for_audit(
    path: &str,
    config: CheckConfig,
    parse_threads: usize,
    verify_builtins_flag: bool,
    sandbox_strict: bool,
    allowed: Option<&[String]>,
    check_axioms_of: &[String],
    receipt_summary_needed: bool,
    include_inputs: bool,
    receipt_opts: ReceiptCollectOpts,
    wall_start: Instant,
    leak_on_exit: bool,
) -> (
    KernelOutcome,
    CheckStats,
    Option<AxiomAuditReport>,
    Vec<ReceiptInput>,
    ReceiptData,
    Duration,
) {
    let make_inputs = |summary: &NdjsonStreamSummary| {
        if include_inputs {
            vec![ReceiptInput {
                kind: "ndjson".to_string(),
                path: canonical_input_file_path(path),
                bytes: summary.bytes_read,
                sha256: summary.sha256.clone().unwrap_or_default(),
            }]
        } else {
            Vec::new()
        }
    };

    let (parse_result, summary) = match parse_ndjson_file_direct_bounded_with_threads(
        Path::new(path),
        DEFAULT_MAX_NDJSON_FILE_BYTES,
        include_inputs,
        config.policy,
        parse_threads,
    ) {
        Ok(res) => res,
        Err(e) => {
            return (
                stream_error_outcome(e),
                CheckStats::default(),
                empty_audit_report(allowed, check_axioms_of),
                Vec::new(),
                ReceiptData::default(),
                wall_start.elapsed(),
            );
        }
    };
    let (outcome, stats, audit, receipt_data, total_wall) = check_ndjson_direct_for_audit(
        parse_result,
        &summary,
        "empty file",
        config,
        verify_builtins_flag,
        sandbox_strict,
        allowed,
        check_axioms_of,
        receipt_summary_needed,
        receipt_opts,
        Some(wall_start),
        leak_on_exit,
    );
    (
        outcome,
        stats,
        audit,
        make_inputs(&summary),
        receipt_data,
        total_wall,
    )
}

#[cfg(test)]
pub(crate) fn read_ndjson_from_reader<R: Read>(
    reader: &mut R,
    config: CheckConfig,
    audit_needed: bool,
    verify_builtins_flag: bool,
    allowed: Option<&[String]>,
    check_axioms_of: &[String],
) -> (KernelOutcome, CheckStats, Option<AxiomAuditReport>) {
    let res = read_ndjson_from_reader_for_receipt_inner(
        reader,
        config,
        audit_needed,
        verify_builtins_flag,
        false,
        allowed,
        check_axioms_of,
        false,
        false,
        ReceiptCollectOpts::default(),
        Instant::now(),
        false,
    );
    (res.outcome, res.stats, res.audit)
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn read_ndjson_from_reader_for_receipt<R: Read>(
    reader: &mut R,
    config: CheckConfig,
    audit_needed: bool,
    verify_builtins_flag: bool,
    allowed: Option<&[String]>,
    check_axioms_of: &[String],
    receipt_summary_needed: bool,
    include_inputs: bool,
    receipt_opts: ReceiptCollectOpts,
    wall_start: Instant,
) -> NdjsonReadOutcome {
    read_ndjson_from_reader_for_receipt_inner(
        reader,
        config,
        audit_needed,
        verify_builtins_flag,
        false,
        allowed,
        check_axioms_of,
        receipt_summary_needed,
        include_inputs,
        receipt_opts,
        wall_start,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn read_ndjson_from_reader_for_receipt_inner<R: Read>(
    reader: &mut R,
    config: CheckConfig,
    audit_needed: bool,
    verify_builtins_flag: bool,
    sandbox_strict: bool,
    allowed: Option<&[String]>,
    check_axioms_of: &[String],
    receipt_summary_needed: bool,
    include_inputs: bool,
    receipt_opts: ReceiptCollectOpts,
    wall_start: Instant,
    leak_on_exit: bool,
) -> NdjsonReadOutcome {
    let (parse_result, summary) = match parse_ndjson_reader_direct_with_summary(
        reader,
        0,
        DEFAULT_MAX_NDJSON_FILE_BYTES,
        "<stdin>",
        include_inputs,
        config.policy,
    ) {
        Ok(res) => res,
        Err(e) => {
            return NdjsonReadOutcome {
                outcome: stream_error_outcome(e),
                stats: CheckStats::default(),
                audit: empty_audit_report(allowed, check_axioms_of),
                inputs: Vec::new(),
                receipt_data: ReceiptData::default(),
                total_wall: wall_start.elapsed(),
            };
        }
    };
    let (outcome, stats, audit, receipt_data, total_wall) = check_ndjson_direct_for_audit(
        parse_result,
        &summary,
        "empty ndjson input",
        config,
        verify_builtins_flag,
        sandbox_strict,
        allowed,
        check_axioms_of,
        receipt_summary_needed,
        receipt_opts,
        Some(wall_start),
        leak_on_exit,
    );
    let mut inputs = Vec::new();
    if include_inputs {
        let kind = if audit_needed || receipt_summary_needed {
            "ndjson_stdin"
        } else {
            "ndjson"
        };
        inputs.push(ReceiptInput {
            kind: kind.to_string(),
            path: "<stdin>".to_string(),
            bytes: summary.bytes_read,
            sha256: summary.sha256.unwrap_or_default(),
        });
    }
    NdjsonReadOutcome {
        outcome,
        stats,
        audit,
        inputs,
        receipt_data,
        total_wall,
    }
}

pub(crate) fn run_ndjson_mode(cli: &CliArgs) -> ! {
    let req_threads = cli.threads.unwrap_or(1);
    let eff_threads = effective_thread_count(req_threads);
    let eff_parse_threads = effective_parse_thread_count(cli.parse_threads, eff_threads);
    let policy = cli.policy.unwrap_or(CheckPolicy::StrictArena);
    let config = CheckConfig {
        num_threads: eff_threads,
        policy,
        verify_cache_rate: cli.verify_cache_rate,
        session_budget_mib: cli.session_budget_mib.unwrap_or(0),
        ..CheckConfig::default()
    };

    let audit_needed = cli.allowed_axioms.is_some() || !cli.check_axioms_of.is_empty();
    let full_receipt = cli.receipt_out.is_some();
    let receipt_summary_needed = cli.json || full_receipt;
    let target_hashing_needed = full_receipt || !cli.check_axioms_of.is_empty();
    let receipt_opts = ReceiptCollectOpts {
        include_targets: target_hashing_needed,
        skip_sorry_scan: !receipt_summary_needed,
    };
    let verifier_flags = build_verifier_flags(cli, RunMode::Ndjson);
    let wall_start = Instant::now();

    let file_path = cli.input_file.clone().or_else(|| env::var("IN").ok());
    let (label, outcome, stats, audit, receipt_inputs, receipt_data, total_wall) =
        if let Some(path) = file_path {
            if audit_needed || receipt_summary_needed || cli.verify_builtins || cli.sandbox_strict {
                let (outcome, stats, audit, receipt_inputs, receipt_data, total_wall) =
                    check_ndjson_file_for_audit(
                        &path,
                        config,
                        eff_parse_threads,
                        cli.verify_builtins,
                        cli.sandbox_strict,
                        cli.allowed_axioms.as_deref(),
                        &cli.check_axioms_of,
                        receipt_summary_needed,
                        full_receipt,
                        receipt_opts,
                        wall_start,
                        true,
                    );
                (
                    path,
                    outcome,
                    stats,
                    audit,
                    receipt_inputs,
                    receipt_data,
                    total_wall,
                )
            } else {
                let (outcome, stats) =
                    check_file_v2_oneshot_with_parse_threads(&path, config, eff_parse_threads);
                (
                    path,
                    outcome,
                    stats,
                    None,
                    Vec::new(),
                    ReceiptData::default(),
                    wall_start.elapsed(),
                )
            }
        } else {
            let mut stdin = io::stdin();
            let res = read_ndjson_from_reader_for_receipt_inner(
                &mut stdin,
                config,
                audit_needed,
                cli.verify_builtins,
                cli.sandbox_strict,
                cli.allowed_axioms.as_deref(),
                &cli.check_axioms_of,
                receipt_summary_needed,
                full_receipt,
                receipt_opts,
                wall_start,
                true,
            );
            (
                "<stdin>".to_string(),
                res.outcome,
                res.stats,
                res.audit,
                res.inputs,
                res.receipt_data,
                res.total_wall,
            )
        };

    let report = RunReport {
        mode: RunMode::Ndjson,
        label: &label,
        modules: &[],
        kproof_files: &[],
        kproof_modules: &[],
        kproof_parse_ms: 0.0,
        threads: eff_threads,
        policy,
        public_only: cli.public_only,
        lazy_proofs: cli.lazy_proofs,
        snapshot_loaded: false,
        verifier_flags: &verifier_flags,
        load_summary: None,
        lazy_stats: None,
        olean_cache_stats: None,
        stats: &stats,
        total_wall,
        rss_mib: peak_rss_mib(),
        outcome: &outcome,
        allowed_axioms: cli.allowed_axioms.as_deref(),
        used_axioms: audit.as_ref().map(|a| a.used_axioms.as_slice()),
        disallowed_axioms: audit.as_ref().and_then(|a| a.disallowed_axioms.as_deref()),
        checked_axiom_roots: audit.as_ref().map(|a| a.checked_axiom_roots),
        receipt_inputs: &receipt_inputs,
        receipt_targets: &receipt_data.targets,
        receipt_axioms: &receipt_data.axioms,
        receipt_sorry_declarations: &receipt_data.sorry_declarations,
    };

    finish_run(cli, &report);
}
