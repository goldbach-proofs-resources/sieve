#![deny(unsafe_code)]
#![cfg_attr(not(test), deny(clippy::wildcard_enum_match_arm))]

#[cfg(feature = "builtins-audit")]
pub(crate) mod builtins_audit {
    pub(crate) use flk_builtins_audit::{
        verify_builtins, verify_builtins_direct, verify_builtins_view, BuiltinsPinWatchlist,
    };
}

#[cfg(not(feature = "builtins-audit"))]
pub(crate) mod builtins_audit {
    use flk_ir::arena::intern::GlobalArena;
    use flk_ir::types::{Decl, KernelError};
    use flk_kernel::audit_support::AuditProgramView;
    use flk_kernel::DirectProgram;

    const UNAVAILABLE_MSG: &str =
        "--verify-builtins requires rebuilding with `--features builtins-audit` (excluded in `minimal-tcb` builds)";

    pub(crate) fn verify_builtins(_arena: &GlobalArena) -> Result<(), KernelError> {
        Err(KernelError::new(
            "BUILTINS_AUDIT_UNAVAILABLE",
            UNAVAILABLE_MSG,
        ))
    }

    pub(crate) fn verify_builtins_direct(_program: &DirectProgram) -> Result<(), KernelError> {
        Err(KernelError::new(
            "BUILTINS_AUDIT_UNAVAILABLE",
            UNAVAILABLE_MSG,
        ))
    }

    pub(crate) fn verify_builtins_view(_view: &AuditProgramView<'_>) -> Result<(), KernelError> {
        Err(KernelError::new(
            "BUILTINS_AUDIT_UNAVAILABLE",
            UNAVAILABLE_MSG,
        ))
    }

    pub(crate) struct BuiltinsPinWatchlist;

    impl BuiltinsPinWatchlist {
        pub(crate) fn from_arena(_arena: &GlobalArena) -> Self {
            Self
        }

        pub(crate) fn delta_touches_builtins(
            &self,
            _arena: &GlobalArena,
            _base_decls_len: usize,
            _upgraded_indices: &[usize],
            _extra_theorems: &[Decl],
        ) -> bool {
            true
        }
    }
}

mod args;
mod base_env;
mod daemon;
mod lake;
mod ndjson;
mod report;
mod runner;
mod sandbox_linux;
#[cfg(test)]
mod tests;

use std::path::Path;
use std::process;

use flk_frontend::receipt::pre_clean_output_path;
use flk_ir::types::KernelOutcome;

use crate::args::{parse_args, print_usage, print_version};
use crate::daemon::run_serve_kproof_mode;
use crate::ndjson::run_ndjson_mode;
use crate::report::{paths_refer_to_same_file, run_diff_receipt_mode};
use crate::runner::run_module_or_kproof_mode;

pub fn run_cli() {
    let mut cli = match parse_args() {
        Ok(c) => c,
        Err(msg) => {
            eprintln!("error: {msg}");
            eprintln!("Run with --help for usage.");
            process::exit(2);
        }
    };

    if cli.help {
        print_usage();
        process::exit(0);
    }

    if cli.version {
        print_version();
        process::exit(0);
    }

    if cli.lake_mode {
        match lake::resolve_lake_project(
            cli.project_dir.as_deref(),
            &cli.olean_modules,
            &cli.lean_paths,
        ) {
            Ok(resolved) => {
                cli.olean_modules = resolved.modules;
                cli.lean_paths = resolved.search_paths;
            }
            Err(msg) => {
                eprintln!("error: {msg}");
                process::exit(2);
            }
        }
    }

    if let Some((base, head)) = cli.diff_receipt.as_ref() {
        run_diff_receipt_mode(base, head, &cli);
    }

    if cli.verify_cache_rate != 0 && !flk_kernel::VERIFY_CACHES_COMPILED {
        eprintln!(
            "error: --verify-caches / --verify-sample requires rebuilding with `--features verify-caches`"
        );
        process::exit(2);
    }

    #[cfg(not(feature = "builtins-audit"))]
    if cli.verify_builtins {
        eprintln!(
            "error: --verify-builtins requires rebuilding with `--features builtins-audit` (excluded in `minimal-tcb` builds)"
        );
        process::exit(2);
    }

    // Reject output paths that collide with input paths BEFORE pre-cleaning, so
    // `--snapshot-in X --snapshot-out X` (or any output matching an input) never deletes inputs.
    for (out_flag, out_opt) in [
        ("--receipt-out", cli.receipt_out.as_deref()),
        ("--timing-sidecar-out", cli.timing_sidecar_out.as_deref()),
        ("--snapshot-out", cli.snapshot_out.as_deref()),
    ] {
        if let Some(out_str) = out_opt {
            let out_p = Path::new(out_str);
            if let Some(snap_in) = cli.snapshot_in.as_deref() {
                if paths_refer_to_same_file(out_p, Path::new(snap_in)) {
                    eprintln!(
                        "error: {out_flag} `{out_str}` cannot refer to the same file as --snapshot-in `{snap_in}`"
                    );
                    process::exit(2);
                }
            }
            for kp in &cli.kproof_files {
                if paths_refer_to_same_file(out_p, Path::new(kp)) {
                    eprintln!(
                        "error: {out_flag} `{out_str}` cannot refer to the same file as --kproof `{kp}`"
                    );
                    process::exit(2);
                }
            }
            if let Some(nd) = cli.input_file.as_deref() {
                if paths_refer_to_same_file(out_p, Path::new(nd)) {
                    eprintln!(
                        "error: {out_flag} `{out_str}` cannot refer to the same file as input `{nd}`"
                    );
                    process::exit(2);
                }
            }
        }
    }

    for (out_flag, out_opt) in [
        ("--receipt-out", cli.receipt_out.as_deref()),
        ("--timing-sidecar-out", cli.timing_sidecar_out.as_deref()),
        ("--snapshot-out", cli.snapshot_out.as_deref()),
    ] {
        if let Some(path) = out_opt {
            if let Err(e) = pre_clean_output_path(Path::new(path)) {
                eprintln!("error: cannot prepare {out_flag} `{path}`: {e}");
                process::exit(2);
            }
        }
    }

    if cli.serve_kproof {
        run_serve_kproof_mode(&cli);
    }

    if !cli.olean_modules.is_empty() || !cli.kproof_files.is_empty() || cli.snapshot_in.is_some() {
        run_module_or_kproof_mode(&cli);
    }

    run_ndjson_mode(&cli);
}

pub(crate) fn exit_for_outcome(outcome: &KernelOutcome) -> ! {
    match outcome {
        KernelOutcome::Accepted => process::exit(0),
        KernelOutcome::Rejected(err) => {
            eprintln!("REJECTED: {err}");
            process::exit(1);
        }
        KernelOutcome::Declined(reason) => {
            eprintln!("DECLINED: {reason}");
            process::exit(2);
        }
    }
}
