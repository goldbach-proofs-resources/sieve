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
    check_file_with_config(path, config)
}

pub fn check_file_with_config(path: &str, config: CheckConfig) -> (KernelOutcome, CheckStats) {
    let (parse_result, summary) = match crate::parse::ndjson::parse_ndjson_file_direct_bounded(
        Path::new(path),
        crate::parse::olean_loader::DEFAULT_MAX_NDJSON_FILE_BYTES,
        false,
        config.policy,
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
        Ok(program) => check_direct_program(&program, config),
        Err(e)
            if e.code == "UNIMPLEMENTED"
                || e.code == "DECLINED_LIMIT"
                || e.code == "UNSUPPORTED_FORMAT" =>
        {
            (KernelOutcome::Declined(e.detail), CheckStats::default())
        }
        Err(e) => (KernelOutcome::Rejected(e), CheckStats::default()),
    }
}
