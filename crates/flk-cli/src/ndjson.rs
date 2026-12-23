//! NDJSON / Lean4Lean export verification mode (file, `$IN`, and stdin streaming).

use std::env;
use std::io::{self, Read};
use std::path::Path;
use std::time::{Duration, Instant};

use flk_builtins_audit::{extract_builtins_audit_subset, verify_builtins_direct};
use flk_frontend::axiom_audit::ndjson_error_to_outcome;
use flk_frontend::io::check_file_v2;
use flk_frontend::parse::ndjson::{
    parse_ndjson_file_bounded, parse_ndjson_file_direct_bounded,
    parse_ndjson_reader_direct_with_summary, parse_ndjson_reader_with_summary, NdjsonStreamSummary,
};
use flk_frontend::parse::olean_loader::DEFAULT_MAX_NDJSON_FILE_BYTES;
use flk_frontend::receipt::ReceiptInput;
use flk_ir::arena::intern::GlobalArena;
use flk_ir::types::{KernelError, KernelOutcome};
use flk_kernel::decl::{CheckConfig, CheckStats};
use flk_kernel::{
    check_arena_v2, check_arena_v2_consuming, check_direct_program, CheckPolicy, DirectProgram,
};

use crate::args::{effective_thread_count, CliArgs, RunMode};
use crate::report::{
    audit_axioms, build_verifier_flags, canonical_input_file_path, collect_receipt_data,
    empty_audit_report, enforce_builtins_pin, finish_run, peak_rss_mib, AxiomAuditReport,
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
pub(crate) fn check_ndjson_parse_result_for_audit(
    parse_result: Result<GlobalArena, KernelError>,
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
        Ok(mut arena) => {
            arena.finalize_readonly();
            arena.drop_expr_intern_tables();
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
            let builtins_mini = if verify_builtins_flag {
                extract_builtins_audit_subset(&arena)
            } else {
                None
            };
            let mut pre_audit_outcome = KernelOutcome::Accepted;
            let audit = audit_axioms(
                &arena,
                RunMode::Ndjson,
                &[],
                allowed,
                check_axioms_of,
                &mut pre_audit_outcome,
            );
            let receipt_data = if receipt_summary_needed {
                collect_receipt_data(
                    &arena,
                    RunMode::Ndjson,
                    &[],
                    None,
                    &[],
                    check_axioms_of,
                    None,
                    &[],
                    audit.as_ref(),
                    receipt_opts,
                )
            } else {
                ReceiptData::default()
            };
            let (mut outcome, stats) = if !verify_builtins_flag || builtins_mini.is_some() {
                let (mut o, s) = check_arena_v2_consuming(&mut arena, config);
                if let Some(mini_arena) = builtins_mini.as_ref() {
                    enforce_builtins_pin(mini_arena, verify_builtins_flag, &mut o);
                }
                (o, s)
            } else {
                let (mut o, s) = check_arena_v2(&arena, config);
                enforce_builtins_pin(&arena, verify_builtins_flag, &mut o);
                (o, s)
            };
            if matches!(outcome, KernelOutcome::Accepted) {
                outcome = pre_audit_outcome;
            }
            let total_wall = wall_start.map_or(Duration::ZERO, |t| t.elapsed());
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

pub(crate) fn check_ndjson_direct_parse_result(
    parse_result: Result<DirectProgram, KernelError>,
    summary: &NdjsonStreamSummary,
    empty_file_msg: &'static str,
    config: CheckConfig,
    verify_builtins_flag: bool,
    sandbox_strict: bool,
) -> (KernelOutcome, CheckStats) {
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
            )
        }
        Ok(program) => {
            if sandbox_strict {
                if let Err(msg) = sandbox_linux::apply_strict_sandbox() {
                    return (
                        KernelOutcome::Declined(format!("sandbox error: {msg}")),
                        CheckStats::default(),
                    );
                }
            }
            let (mut outcome, stats) = check_direct_program(&program, config);
            if verify_builtins_flag && matches!(outcome, KernelOutcome::Accepted) {
                if let Err(err) = verify_builtins_direct(&program) {
                    outcome = KernelOutcome::Rejected(err);
                }
            }
            (outcome, stats)
        }
        Err(e) => (ndjson_error_to_outcome(e), CheckStats::default()),
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn check_ndjson_file_for_audit(
    path: &str,
    config: CheckConfig,
    verify_builtins_flag: bool,
    sandbox_strict: bool,
    allowed: Option<&[String]>,
    check_axioms_of: &[String],
    receipt_summary_needed: bool,
    include_inputs: bool,
    receipt_opts: ReceiptCollectOpts,
    wall_start: Instant,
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

    if allowed.is_none() && check_axioms_of.is_empty() && !receipt_summary_needed {
        let (parse_result, summary) = match parse_ndjson_file_direct_bounded(
            Path::new(path),
            DEFAULT_MAX_NDJSON_FILE_BYTES,
            include_inputs,
            config.policy,
        ) {
            Ok(res) => res,
            Err(e) => {
                return (
                    stream_error_outcome(e),
                    CheckStats::default(),
                    None,
                    Vec::new(),
                    ReceiptData::default(),
                    wall_start.elapsed(),
                );
            }
        };
        let (outcome, stats) = check_ndjson_direct_parse_result(
            parse_result,
            &summary,
            "empty file",
            config,
            verify_builtins_flag,
            sandbox_strict,
        );
        return (
            outcome,
            stats,
            None,
            make_inputs(&summary),
            ReceiptData::default(),
            wall_start.elapsed(),
        );
    }

    let (parse_result, summary) = match parse_ndjson_file_bounded(
        Path::new(path),
        DEFAULT_MAX_NDJSON_FILE_BYTES,
        include_inputs,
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
    let (outcome, stats, audit, receipt_data, total_wall) = check_ndjson_parse_result_for_audit(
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
) -> NdjsonReadOutcome {
    if !audit_needed && !receipt_summary_needed {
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
                    audit: None,
                    inputs: Vec::new(),
                    receipt_data: ReceiptData::default(),
                    total_wall: wall_start.elapsed(),
                };
            }
        };
        let (outcome, stats) = check_ndjson_direct_parse_result(
            parse_result,
            &summary,
            "empty ndjson input",
            config,
            verify_builtins_flag,
            sandbox_strict,
        );
        let total_wall = wall_start.elapsed();
        let inputs = if include_inputs {
            vec![ReceiptInput {
                kind: "ndjson".to_string(),
                path: "<stdin>".to_string(),
                bytes: summary.bytes_read,
                sha256: summary.sha256.unwrap_or_default(),
            }]
        } else {
            Vec::new()
        };
        return NdjsonReadOutcome {
            outcome,
            stats,
            audit: None,
            inputs,
            receipt_data: ReceiptData::default(),
            total_wall,
        };
    }

    let (parse_result, summary) = match parse_ndjson_reader_with_summary(
        reader,
        0,
        DEFAULT_MAX_NDJSON_FILE_BYTES,
        "<stdin>",
        include_inputs,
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
    let (outcome, stats, audit, receipt_data, total_wall) = check_ndjson_parse_result_for_audit(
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
    );
    let mut inputs = Vec::new();
    if include_inputs {
        inputs.push(ReceiptInput {
            kind: "ndjson_stdin".to_string(),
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
    let policy = cli.policy.unwrap_or(CheckPolicy::StrictArena);
    let config = CheckConfig {
        num_threads: eff_threads,
        policy,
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
                        cli.verify_builtins,
                        cli.sandbox_strict,
                        cli.allowed_axioms.as_deref(),
                        &cli.check_axioms_of,
                        receipt_summary_needed,
                        full_receipt,
                        receipt_opts,
                        wall_start,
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
                let (outcome, stats) = check_file_v2(&path, config);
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
