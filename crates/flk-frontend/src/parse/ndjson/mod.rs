//! Zero-copy streaming `lean4export` NDJSON parser (`parse/ndjson/`).
//!
//! FORBIDDEN: `serde` / `serde_json`!
//! Organized into:
//! - `framer`: unified newline-aligned `LineFramer` backing both `Read` streaming and `DirectNdjsonStream`
//! - `schema`: authoritative RFC 8259 cursor, `ExportVersion`, and generic `lean4export` record parser
//! - `compact`: zero-allocation fast-path decoders (`Compact`, `AsciiIe`, `fast_expr_run`, `compact_line`)
//! - `sink`: external ID tables (`IdMap`, `ExprIdMap`) and target sinks (`GlobalArena`, `DirectProgramBuilder`)

mod compact;
mod framer;
#[cfg(feature = "native-io")]
mod parallel;
mod schema;
mod sink;
#[cfg(test)]
mod tests;

pub use framer::{DirectNdjsonStream, NdjsonStreamSummary};
pub use schema::ExportVersion;

use framer::{parse_complete_slice, parse_ndjson_reader_inner_sink};
use schema::NdjsonParser;

use crate::arena::intern::GlobalArena;
use crate::kernel::{check_direct_program, CheckPolicy, DirectProgram};
use crate::types::KernelError;

const UNSET_ID: u32 = u32::MAX;
const DENSE_ID_LIMIT: usize = 1 << 27; // 134M dense entries max (~512 MB)
const MAX_DENSE_GAP: usize = 65_536;
const MAX_SKIP_DEPTH: usize = 1024;
const DEFAULT_STREAM_CHUNK_BYTES: usize = 4 * 1024 * 1024; // 4 MiB
/// Maximum single NDJSON line length allowed by the streaming parser (64 MiB).
pub const DEFAULT_MAX_NDJSON_LINE_BYTES: usize = 64 * 1024 * 1024;

fn parse_ndjson_reader_inner<R: std::io::Read>(
    reader: &mut R,
    size_hint: usize,
    max_bytes: u64,
    source_label: &str,
    compute_sha256: bool,
    chunk_size: usize,
) -> Result<(Result<GlobalArena, KernelError>, NdjsonStreamSummary), KernelError> {
    let clamped_hint = size_hint.min(usize::try_from(max_bytes).unwrap_or(usize::MAX));
    let parser = NdjsonParser::with_input_len(clamped_hint);
    parse_ndjson_reader_inner_sink(
        reader,
        parser,
        clamped_hint,
        max_bytes,
        source_label,
        compute_sha256,
        chunk_size,
        |mut arena, prealloc_failed| {
            // Only shrink when preallocation partially failed or actual parsed tables are
            // vastly smaller than the upfront heuristic hint (e.g., whitespace/comment-heavy
            // or inflated-size inputs). Shrinking a close-fit large corpus (like `std`/`mathlib`)
            // triggers a duplicate `realloc` copy that spikes peak RSS right before
            // `OwnedProgram::from_arena`.
            if prealloc_failed
                || arena.exprs.nodes.capacity()
                    > arena.exprs.nodes.len().saturating_mul(4).max(4096)
                || arena.names.has_excess_capacity()
            {
                arena.shrink_excess_capacity();
            }
            arena
        },
    )
}

/// Stream-parse `lean4export` v3.1.0 NDJSON directly into a `DirectProgram` (`OwnedProgram`
/// + `DirectCold`), bypassing intermediate `GlobalArena` allocation and lowering.
pub fn parse_ndjson_reader_direct_with_summary<R: std::io::Read>(
    reader: &mut R,
    size_hint: usize,
    max_bytes: u64,
    source_label: &str,
    compute_sha256: bool,
    policy: CheckPolicy,
) -> Result<(Result<DirectProgram, KernelError>, NdjsonStreamSummary), KernelError> {
    let clamped_hint = size_hint.min(usize::try_from(max_bytes).unwrap_or(usize::MAX));
    let parser = NdjsonParser::with_input_len_direct(clamped_hint, policy);
    parse_ndjson_reader_inner_sink(
        reader,
        parser,
        clamped_hint,
        max_bytes,
        source_label,
        compute_sha256,
        DEFAULT_STREAM_CHUNK_BYTES,
        |builder, _| builder.finish(),
    )
}

/// Stream-parse a regular NDJSON file (following symlinks to regular files) directly into a
/// `DirectProgram` within `max_bytes`, without ever materializing `GlobalArena`.
#[cfg(feature = "native-io")]
pub fn parse_ndjson_file_direct_bounded(
    path: &std::path::Path,
    max_bytes: u64,
    compute_sha256: bool,
    policy: CheckPolicy,
) -> Result<(Result<DirectProgram, KernelError>, NdjsonStreamSummary), KernelError> {
    parse_ndjson_file_direct_bounded_with_threads(path, max_bytes, compute_sha256, policy, 1)
}

/// Stream-parse a regular NDJSON file (following symlinks to regular files) directly into a
/// `DirectProgram` within `max_bytes`, using a bounded sliding-window parallel parser when
/// `num_threads > 1` and the file exceeds `PARALLEL_MIN_FILE_BYTES`, or the zero-overhead
/// direct-to-sink path for single-threaded / small files.
#[cfg(feature = "native-io")]
pub fn parse_ndjson_file_direct_bounded_with_threads(
    path: &std::path::Path,
    max_bytes: u64,
    compute_sha256: bool,
    policy: CheckPolicy,
    num_threads: usize,
) -> Result<(Result<DirectProgram, KernelError>, NdjsonStreamSummary), KernelError> {
    let (mut file, meta) =
        crate::parse::olean_loader::open_regular_file_follow_symlinks(path, "NDJSON_IO")?;
    if meta.len() > max_bytes {
        return Err(KernelError::new(
            "NDJSON_LIMIT",
            format!(
                "{}: file size {} exceeds limit {} bytes",
                path.display(),
                meta.len(),
                max_bytes
            ),
        ));
    }
    let size_hint = usize::try_from(meta.len().min(max_bytes)).unwrap_or(usize::MAX);
    let label = path.display().to_string();
    if num_threads > 1 && meta.len() >= parallel::PARALLEL_MIN_FILE_BYTES {
        return parallel::parse_ndjson_reader_direct_parallel(
            &mut file,
            size_hint,
            max_bytes,
            &label,
            compute_sha256,
            policy,
            num_threads,
        );
    }
    parse_ndjson_reader_direct_with_summary(
        &mut file,
        size_hint,
        max_bytes,
        &label,
        compute_sha256,
        policy,
    )
}

/// Parse raw `lean4export` v3.1.0 NDJSON bytes directly into a `DirectProgram`.
pub fn parse_ndjson_direct(
    bytes: &[u8],
    policy: CheckPolicy,
) -> Result<DirectProgram, KernelError> {
    let mut parser = NdjsonParser::with_input_len_direct(bytes.len(), policy);
    let mut line_no = 0usize;
    let mut saw_non_ws = false;
    parse_complete_slice(&mut parser, bytes, &mut line_no, &mut saw_non_ws)?;
    if parser.awaiting_meta {
        return Err(KernelError::new("EMPTY_INPUT", "empty ndjson input"));
    }
    let (sink, _) = parser.into_sink();
    Ok(sink.finish())
}

/// Stream-parse `lean4export` v3.1.0 NDJSON from any `Read` source in fixed-size chunks,
/// enforcing `max_bytes` and optionally computing the incremental SHA-256 of the full stream.
///
/// Returns `Err` for transport/limit failures (`NDJSON_IO` / `NDJSON_LIMIT`), or `Ok((parse_result, summary))`
/// so callers emitting verifiable receipts retain full-stream `bytes_read` and `sha256` even when
/// `parse_result` is `Err(PARSE_ERROR)` or `summary.has_records` is `false`.
pub fn parse_ndjson_reader_with_summary<R: std::io::Read>(
    reader: &mut R,
    size_hint: usize,
    max_bytes: u64,
    source_label: &str,
    compute_sha256: bool,
) -> Result<(Result<GlobalArena, KernelError>, NdjsonStreamSummary), KernelError> {
    parse_ndjson_reader_inner(
        reader,
        size_hint,
        max_bytes,
        source_label,
        compute_sha256,
        DEFAULT_STREAM_CHUNK_BYTES,
    )
}

/// Stream-parse `lean4export` v3.1.0 NDJSON from a `Read` source within `max_bytes`.
pub fn parse_ndjson_reader<R: std::io::Read>(
    reader: &mut R,
    max_bytes: u64,
) -> Result<GlobalArena, KernelError> {
    let (res, _) = parse_ndjson_reader_with_summary(reader, 0, max_bytes, "<stream>", false)?;
    res
}

/// Read an NDJSON regular file (following symlinks to regular files) safely into memory without
/// blocking on FIFOs, without `Mmap` concurrent-truncation `SIGBUS`, and strictly enforcing `max_bytes`.
#[cfg(feature = "native-io")]
pub fn read_ndjson_file_bounded(
    path: &std::path::Path,
    max_bytes: u64,
) -> Result<Vec<u8>, KernelError> {
    crate::parse::olean_loader::read_regular_file_bounded_follow_symlinks(
        path,
        max_bytes,
        "NDJSON_IO",
        "NDJSON_LIMIT",
    )
}

/// Stream-parse a regular NDJSON file (following symlinks to regular files) within `max_bytes`,
/// without ever holding the entire raw file in memory.
#[cfg(feature = "native-io")]
pub fn parse_ndjson_file_bounded(
    path: &std::path::Path,
    max_bytes: u64,
    compute_sha256: bool,
) -> Result<(Result<GlobalArena, KernelError>, NdjsonStreamSummary), KernelError> {
    let (mut file, meta) =
        crate::parse::olean_loader::open_regular_file_follow_symlinks(path, "NDJSON_IO")?;
    if meta.len() > max_bytes {
        return Err(KernelError::new(
            "NDJSON_LIMIT",
            format!(
                "{}: file size {} exceeds limit {} bytes",
                path.display(),
                meta.len(),
                max_bytes
            ),
        ));
    }
    let size_hint = usize::try_from(meta.len().min(max_bytes)).unwrap_or(usize::MAX);
    let label = path.display().to_string();
    parse_ndjson_reader_with_summary(&mut file, size_hint, max_bytes, &label, compute_sha256)
}

/// Stream-parse a regular NDJSON file (following symlinks to regular files) within
/// `DEFAULT_MAX_NDJSON_FILE_BYTES`.
#[cfg(feature = "native-io")]
pub fn parse_ndjson_file(path: &std::path::Path) -> Result<GlobalArena, KernelError> {
    let (res, _) = parse_ndjson_file_bounded(
        path,
        crate::parse::olean_loader::DEFAULT_MAX_NDJSON_FILE_BYTES,
        false,
    )?;
    res
}

/// Parse raw `lean4export` v3.1.0 NDJSON bytes into a `GlobalArena`.
///
/// Names and universe levels are globally interned, while expression nodes are appended
/// uninterned (`NdjsonParser::with_input_len` skips expr hash-consing caches for throughput).
pub fn parse_ndjson(bytes: &[u8]) -> Result<GlobalArena, KernelError> {
    parse_ndjson_with_policy(bytes, CheckPolicy::OleanLibrary)
}

/// Parse raw `lean4export` NDJSON bytes into a `GlobalArena` under an explicit [`CheckPolicy`].
///
/// Under [`CheckPolicy::StrictArena`], enforces the mandatory leading `meta` header (rejecting
/// missing, late, or duplicate `meta` records with `PARSE_ERROR`, and empty inputs with `EMPTY_INPUT`).
pub fn parse_ndjson_with_policy(
    bytes: &[u8],
    policy: CheckPolicy,
) -> Result<GlobalArena, KernelError> {
    let mut parser = NdjsonParser::with_input_len_and_policy(bytes.len(), policy);
    let mut line_no = 0usize;
    let mut saw_non_ws = false;
    parse_complete_slice(&mut parser, bytes, &mut line_no, &mut saw_non_ws)?;
    if parser.awaiting_meta {
        return Err(KernelError::new("EMPTY_INPUT", "empty ndjson input"));
    }
    let (mut sink, _) = parser.into_sink();
    sink.shrink_excess_capacity();
    Ok(sink)
}

/// Parse and type-check raw NDJSON bytes with default `CheckConfig`.
pub fn check_ndjson_bytes(bytes: &[u8]) -> crate::types::KernelOutcome {
    check_ndjson_bytes_with_config(bytes, crate::kernel::decl::CheckConfig::default()).0
}

/// Parse and type-check raw NDJSON bytes with explicit `CheckConfig`.
pub fn check_ndjson_bytes_with_config(
    bytes: &[u8],
    config: crate::kernel::decl::CheckConfig,
) -> (crate::types::KernelOutcome, crate::kernel::decl::CheckStats) {
    if bytes
        .iter()
        .all(|&b| matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
    {
        return (
            crate::types::KernelOutcome::Rejected(KernelError::new(
                "EMPTY_INPUT",
                "empty ndjson input",
            )),
            crate::kernel::decl::CheckStats::default(),
        );
    }
    match parse_ndjson_direct(bytes, config.policy) {
        Ok(program) => check_direct_program(&program, config),
        Err(e) => (
            crate::axiom_audit::ndjson_error_to_outcome(e),
            crate::kernel::decl::CheckStats::default(),
        ),
    }
}
