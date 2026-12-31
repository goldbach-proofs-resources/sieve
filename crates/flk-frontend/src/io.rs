//! Thin native-host file I/O adapter for NDJSON checking (`feature = "native-io"`).
//!
//! Keeps all filesystem paths and `std::fs` reads strictly outside `src/kernel/`,
//! while delegating bounded streaming regular-file parsing to `parse::ndjson`.

use crate::kernel::check_direct_program;
use crate::kernel::decl::{CheckConfig, CheckStats};
use crate::types::{KernelError, KernelOutcome};
use std::path::Path;

pub fn check_file(path: &str) -> KernelOutcome {
    check_file_with_config(path, CheckConfig::default()).0
}

/// Convenience wrapper for verifying an NDJSON file directly with the unified kernel.
pub fn check_file_v2(path: &str, config: CheckConfig) -> (KernelOutcome, CheckStats) {
    check_file_with_config_inner(path, config, config.num_threads, false)
}

/// One-shot CLI variant of [`check_file_v2`] for processes about to call `std::process::exit`:
/// skips sequential `DirectProgram` teardown via safe `std::mem::forget` once checking completes
/// so the OS reclaims multi-GiB proof arenas in O(1) at process exit.
#[doc(hidden)]
pub fn check_file_v2_oneshot(path: &str, config: CheckConfig) -> (KernelOutcome, CheckStats) {
    check_file_with_config_inner(path, config, config.num_threads, true)
}

/// One-shot CLI variant of [`check_file_v2`] with an explicit NDJSON parser thread count
/// (`parse_threads = 1` selects the zero-copy serial parser while kernel checking still runs
/// with `config.num_threads` workers).
#[doc(hidden)]
pub fn check_file_v2_oneshot_with_parse_threads(
    path: &str,
    config: CheckConfig,
    parse_threads: usize,
) -> (KernelOutcome, CheckStats) {
    check_file_with_config_inner(path, config, parse_threads, true)
}

pub fn check_file_with_config(path: &str, config: CheckConfig) -> (KernelOutcome, CheckStats) {
    check_file_with_config_inner(path, config, config.num_threads, false)
}

fn check_file_with_config_inner(
    path: &str,
    config: CheckConfig,
    parse_threads: usize,
    leak_on_exit: bool,
) -> (KernelOutcome, CheckStats) {
    let (parse_result, summary) =
        match crate::parse::ndjson::parse_ndjson_file_direct_bounded_with_threads(
            Path::new(path),
            crate::parse::olean_loader::DEFAULT_MAX_NDJSON_FILE_BYTES,
            false,
            config.policy,
            parse_threads,
        ) {
            Ok(res) => res,
            Err(e) if e.code == "NDJSON_LIMIT" => {
                return (KernelOutcome::Rejected(e), CheckStats::default());
            }
            Err(e) => {
                return (
                    KernelOutcome::Declined(format!("[{}] {}", e.code, e.detail)),
                    CheckStats::default(),
                );
            }
        };
    match parse_result {
        Ok(_) if !summary.has_records => {
            let msg = if summary.bytes_read == 0 {
                "empty file"
            } else {
                "empty ndjson input"
            };
            (
                KernelOutcome::Rejected(KernelError::new("EMPTY_INPUT", msg)),
                CheckStats::default(),
            )
        }
        Ok(program) => {
            let res = check_direct_program(&program, config);
            if leak_on_exit {
                std::mem::forget(program);
            }
            res
        }
        Err(e) => (
            crate::axiom_audit::ndjson_error_to_outcome(e),
            CheckStats::default(),
        ),
    }
}
