//! Unified newline-aligned NDJSON stream framer (`LineFramer`) backing both
//! `std::io::Read` streaming (`parse_ndjson_reader*`) and push-based `DirectNdjsonStream`.
use super::schema::NdjsonParser;
use super::sink::NdjsonSink;
use super::DEFAULT_MAX_NDJSON_LINE_BYTES;
use crate::kernel::{CheckPolicy, DirectProgram, DirectProgramBuilder};
use crate::types::KernelError;
use memchr::{memchr, memrchr};

/// Summary metadata collected while streaming an NDJSON input.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NdjsonStreamSummary {
    pub bytes_read: u64,
    pub has_records: bool,
    pub sha256: Option<String>,
}

pub(super) fn parse_complete_slice<S: NdjsonSink>(
    parser: &mut NdjsonParser<S>,
    slice: &[u8],
    line_no: &mut usize,
    saw_non_ws: &mut bool,
) -> Result<(), KernelError> {
    let mut offset = 0usize;
    // Cold path: executes at most once per file until the mandatory leading `meta` header is
    // parsed (when `StrictArena` requires it), keeping the hot loop below branch-free.
    while parser.awaiting_meta && offset < slice.len() {
        let rest = &slice[offset..];
        *line_no += 1;
        let (raw_line, next_offset) = match memchr(b'\n', rest) {
            Some(nl) => (&rest[..nl], offset + nl + 1),
            None => (rest, slice.len()),
        };
        offset = next_offset;

        let line = raw_line.strip_suffix(b"\r").unwrap_or(raw_line);
        if line
            .iter()
            .all(|&b| matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
        {
            continue;
        }
        *saw_non_ws = true;
        parser.parse_line(line, *line_no)?;
    }
    while offset < slice.len() {
        let rest = &slice[offset..];
        let (after, ran) = parser.fast_expr_run(rest);
        if ran > 0 {
            *line_no += ran;
            *saw_non_ws = true;
            offset = slice.len() - after.len();
            if offset >= slice.len() {
                break;
            }
        }
        let rest = &slice[offset..];
        *line_no += 1;
        if let Some(result) = parser.compact_line(rest, *line_no) {
            *saw_non_ws = true;
            offset = slice.len() - result?.len();
            continue;
        }
        let (raw_line, next_offset) = match memchr(b'\n', rest) {
            Some(nl) => (&rest[..nl], offset + nl + 1),
            None => (rest, slice.len()),
        };
        offset = next_offset;

        let line = raw_line.strip_suffix(b"\r").unwrap_or(raw_line);
        if line
            .iter()
            .all(|&b| matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
        {
            continue;
        }
        *saw_non_ws = true;
        parser.parse_line(line, *line_no)?;
    }
    Ok(())
}

/// Bounded, newline-aligned NDJSON chunk framer with carry-line reassembly, per-line
/// length enforcement, total-byte ceiling enforcement, and optional streaming SHA-256.
pub(crate) struct LineFramer<'a> {
    source_label: &'a str,
    carry: Vec<u8>,
    total_bytes: u64,
    max_bytes: u64,
    max_line_bytes: usize,
    hasher: Option<crate::receipt::Sha256>,
    parse_err: Option<KernelError>,
}

impl<'a> LineFramer<'a> {
    pub(crate) fn new(
        source_label: &'a str,
        max_bytes: u64,
        max_line_bytes: usize,
        compute_sha256: bool,
    ) -> Self {
        Self {
            source_label,
            carry: Vec::new(),
            total_bytes: 0,
            max_bytes,
            max_line_bytes,
            hasher: compute_sha256.then(crate::receipt::Sha256::new),
            parse_err: None,
        }
    }

    fn line_limit_err(&self) -> KernelError {
        KernelError::new(
            "NDJSON_LIMIT",
            format!(
                "{}: single NDJSON line exceeds limit {} bytes",
                self.source_label, self.max_line_bytes
            ),
        )
    }

    fn line_oom_err(&self) -> KernelError {
        KernelError::new(
            "NDJSON_LIMIT",
            format!(
                "{}: single NDJSON line exceeds available memory",
                self.source_label
            ),
        )
    }

    fn stream_limit_err(&self) -> KernelError {
        KernelError::new(
            "NDJSON_LIMIT",
            format!(
                "{}: stream exceeds limit {} bytes",
                self.source_label, self.max_bytes
            ),
        )
    }

    fn validate_line_lengths(&self, complete: &[u8]) -> Result<(), KernelError> {
        if complete.len() <= self.max_line_bytes {
            return Ok(());
        }
        let mut pos = 0usize;
        while pos < complete.len() {
            let end = match memchr(b'\n', &complete[pos..]) {
                Some(rel) => pos + rel,
                None => complete.len(),
            };
            if end - pos > self.max_line_bytes {
                return Err(self.line_limit_err());
            }
            pos = end + 1;
        }
        Ok(())
    }

    fn append_carry(&mut self, slice: &[u8]) -> Result<(), KernelError> {
        if self.carry.len().saturating_add(slice.len()) > self.max_line_bytes {
            return Err(self.line_limit_err());
        }
        if self.carry.try_reserve(slice.len()).is_err() {
            return Err(self.line_oom_err());
        }
        self.carry.extend_from_slice(slice);
        Ok(())
    }

    fn record_parse_err(&mut self, err: KernelError) -> bool {
        self.parse_err = Some(err);
        self.carry.clear();
        if self.carry.capacity() > 64 * 1024 {
            self.carry.shrink_to(4096);
        }
        // Keep draining when hashing so receipt summaries still report full-stream digest.
        self.hasher.is_some()
    }

    /// Feed the next raw input chunk. Returns `Ok(true)` to continue reading, `Ok(false)` to
    /// stop early after a parse error when SHA-256 draining is not requested, or `Err` on
    /// hard `NDJSON_LIMIT` / OOM failures.
    pub(crate) fn push_chunk(
        &mut self,
        mut chunk: &[u8],
        on_complete: &mut impl FnMut(&[u8]) -> Result<(), KernelError>,
    ) -> Result<bool, KernelError> {
        if chunk.is_empty() {
            return Ok(true);
        }
        let next_total = self.total_bytes.saturating_add(chunk.len() as u64);
        if next_total > self.max_bytes {
            return Err(self.stream_limit_err());
        }
        self.total_bytes = next_total;

        if let Some(h) = self.hasher.as_mut() {
            h.update(chunk);
        }
        if self.parse_err.is_some() {
            return Ok(self.hasher.is_some());
        }

        if !self.carry.is_empty() {
            if let Some(first_nl) = memchr(b'\n', chunk) {
                let line_tail = &chunk[..=first_nl];
                if self.carry.len().saturating_add(first_nl) > self.max_line_bytes {
                    return Err(self.line_limit_err());
                }
                if self.carry.try_reserve(line_tail.len()).is_err() {
                    return Err(self.line_oom_err());
                }
                self.carry.extend_from_slice(line_tail);
                if let Err(err) = on_complete(&self.carry) {
                    return Ok(self.record_parse_err(err));
                }
                self.carry.clear();
                if self.carry.capacity() > 64 * 1024 {
                    self.carry.shrink_to(4096);
                }
                chunk = &chunk[first_nl + 1..];
            } else {
                self.append_carry(chunk)?;
                return Ok(true);
            }
        }

        if chunk.is_empty() {
            return Ok(true);
        }
        if let Some(last_nl) = memrchr(b'\n', chunk) {
            let split = last_nl + 1;
            self.validate_line_lengths(&chunk[..split])?;
            if let Err(err) = on_complete(&chunk[..split]) {
                return Ok(self.record_parse_err(err));
            }
            let rem = &chunk[split..];
            if !rem.is_empty() {
                self.append_carry(rem)?;
            }
            Ok(true)
        } else {
            self.append_carry(chunk)?;
            Ok(true)
        }
    }

    /// Flush any final unterminated line and return `(parse_err, total_bytes, sha256_hex)`.
    pub(crate) fn finish(
        mut self,
        on_complete: &mut impl FnMut(&[u8]) -> Result<(), KernelError>,
    ) -> Result<(Option<KernelError>, u64, Option<String>), KernelError> {
        if self.parse_err.is_none() && !self.carry.is_empty() {
            if self.carry.len() > self.max_line_bytes {
                return Err(self.line_limit_err());
            }
            if let Err(err) = on_complete(&self.carry) {
                self.parse_err = Some(err);
            }
            self.carry.clear();
        }
        let sha256 = self
            .hasher
            .map(|h| crate::receipt::bytes_to_hex(&h.finalize()));
        Ok((self.parse_err, self.total_bytes, sha256))
    }

    /// Read from any `std::io::Read` in bounded `chunk_size` slices until EOF or early stop.
    pub(crate) fn read_all<R: std::io::Read>(
        mut self,
        reader: &mut R,
        size_hint: usize,
        chunk_size: usize,
        on_complete: &mut impl FnMut(&[u8]) -> Result<(), KernelError>,
    ) -> Result<(Option<KernelError>, u64, Option<String>), KernelError> {
        let chunk_size = chunk_size.max(1);
        let clamped_hint = size_hint.min(usize::try_from(self.max_bytes).unwrap_or(usize::MAX));
        let initial_buf = if clamped_hint > 0 {
            clamped_hint.saturating_add(1).min(chunk_size)
        } else {
            chunk_size.min(64 * 1024)
        }
        .max(1);
        let mut buf = vec![0u8; initial_buf];

        loop {
            if buf.len() < chunk_size && self.total_bytes >= buf.len() as u64 {
                let next_len = buf.len().saturating_mul(2).min(chunk_size);
                let grow = next_len - buf.len();
                if buf.try_reserve_exact(grow).is_ok() {
                    buf.resize(next_len, 0);
                }
            }
            let remaining_plus_one = self
                .max_bytes
                .saturating_sub(self.total_bytes)
                .saturating_add(1);
            let max_read = buf
                .len()
                .min(usize::try_from(remaining_plus_one).unwrap_or(usize::MAX));
            let n = match reader.read(&mut buf[..max_read]) {
                Ok(0) => break,
                Ok(n) => n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => {
                    return Err(KernelError::new(
                        "NDJSON_IO",
                        format!("{}: {e}", self.source_label),
                    ));
                }
            };
            if !self.push_chunk(&buf[..n], on_complete)? {
                break;
            }
        }
        self.finish(on_complete)
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn parse_ndjson_reader_inner_sink<R, S, Out, FFinish>(
    reader: &mut R,
    mut parser: NdjsonParser<S>,
    size_hint: usize,
    max_bytes: u64,
    source_label: &str,
    compute_sha256: bool,
    chunk_size: usize,
    finish: FFinish,
) -> Result<(Result<Out, KernelError>, NdjsonStreamSummary), KernelError>
where
    R: std::io::Read,
    S: NdjsonSink,
    FFinish: FnOnce(S, bool) -> Out,
{
    let framer = LineFramer::new(
        source_label,
        max_bytes,
        DEFAULT_MAX_NDJSON_LINE_BYTES,
        compute_sha256,
    );
    let mut line_no = 0usize;
    let mut saw_non_ws = false;
    let (parse_err, bytes_read, sha256) =
        framer.read_all(reader, size_hint, chunk_size, &mut |slice| {
            parse_complete_slice(&mut parser, slice, &mut line_no, &mut saw_non_ws)
        })?;
    let summary = NdjsonStreamSummary {
        bytes_read,
        has_records: saw_non_ws,
        sha256,
    };
    let awaiting_meta = parser.awaiting_meta;
    let (sink, prealloc_failed) = parser.into_sink();
    let result = match parse_err {
        Some(err) => Err(err),
        None if awaiting_meta => Err(KernelError::new("EMPTY_INPUT", "empty ndjson input")),
        None => Ok(finish(sink, prealloc_failed)),
    };
    Ok((result, summary))
}

/// Incremental, zero-I/O push-based NDJSON stream parser lowering directly into `DirectProgram`.
///
/// Each [`Self::push`] parses complete newline-terminated lines immediately without buffering the
/// full payload in memory, strictly enforcing `max_bytes` and `DEFAULT_MAX_NDJSON_LINE_BYTES`.
pub struct DirectNdjsonStream {
    parser: NdjsonParser<DirectProgramBuilder>,
    framer: LineFramer<'static>,
    line_no: usize,
    saw_non_ws: bool,
    failed: Option<KernelError>,
}

impl DirectNdjsonStream {
    /// Create a new incremental NDJSON stream targeting `DirectProgram`.
    pub fn new(policy: CheckPolicy, max_bytes: u64) -> Self {
        Self {
            parser: NdjsonParser::with_input_len_direct(0, policy),
            framer: LineFramer::new("<stream>", max_bytes, DEFAULT_MAX_NDJSON_LINE_BYTES, false),
            line_no: 0,
            saw_non_ws: false,
            failed: None,
        }
    }

    fn record_err(&mut self, err: KernelError) -> KernelError {
        self.failed = Some(err.clone());
        err
    }

    /// Push the next chunk of NDJSON bytes, parsing all complete lines immediately.
    pub fn push(&mut self, chunk: &[u8]) -> Result<(), KernelError> {
        if let Some(err) = &self.failed {
            return Err(err.clone());
        }
        let parser = &mut self.parser;
        let line_no = &mut self.line_no;
        let saw_non_ws = &mut self.saw_non_ws;
        match self.framer.push_chunk(chunk, &mut |slice| {
            parse_complete_slice(parser, slice, line_no, saw_non_ws)
        }) {
            Ok(true) => Ok(()),
            Ok(false) => {
                let err = self
                    .framer
                    .parse_err
                    .clone()
                    .unwrap_or_else(|| KernelError::new("PARSE_ERROR", "ndjson parse error"));
                Err(self.record_err(err))
            }
            Err(err) => Err(self.record_err(err)),
        }
    }

    /// Finalize the stream, parsing any trailing unterminated line and returning `DirectProgram`.
    pub fn finish(mut self) -> Result<DirectProgram, KernelError> {
        if let Some(err) = self.failed.take() {
            return Err(err);
        }
        let mut saw_non_ws = self.saw_non_ws;
        let (parse_err, _, _) = {
            let parser = &mut self.parser;
            let line_no = &mut self.line_no;
            self.framer.finish(&mut |slice| {
                parse_complete_slice(parser, slice, line_no, &mut saw_non_ws)
            })?
        };
        let awaiting_meta = self.parser.awaiting_meta;
        let (sink, _) = self.parser.into_sink();
        if let Some(err) = parse_err {
            return Err(err);
        }
        if !saw_non_ws || awaiting_meta {
            return Err(KernelError::new("EMPTY_INPUT", "empty ndjson input"));
        }
        Ok(sink.finish())
    }
}
