#![forbid(unsafe_code)]

//! Bounded JSONL transport independent of the kernel and its checkpoint API.
//! Counters include every nonblank request, including protocol errors and stats.
//! Backend implementations own proof checking and rollback; backend panics are not
//! recovered (the release profile aborts on panic).

use std::io::{self, BufRead, Write};
use std::time::Instant;

pub const MAX_REQUEST_LINE_BYTES: usize = 1024 * 1024;
/// Maximum number of non-newline bytes drained for an oversized line before
/// aborting the stream with `io::ErrorKind::InvalidData` (prevents infinite-loop
/// CPU DoS on unbounded no-newline streams while still draining multi-MiB frames).
pub const MAX_OVERSIZED_LINE_DISCARD_BYTES: usize = 8 * MAX_REQUEST_LINE_BYTES;

/// Maximum number of sub-requests allowed in a single `check_batch` JSONL frame.
pub const MAX_BATCH_REQUESTS: usize = 4096;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckRequest {
    pub id: Option<String>,
    pub kproof: String,
    /// Optional inline raw `"KPRF\x01"` bytes decoded from v2 `"kproof_b64"`.
    pub kproof_bytes: Option<Vec<u8>>,
    pub allowed_axioms: Option<Vec<String>>,
    pub roots: Option<Vec<String>>,
    pub threads: Option<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckOutcome {
    Accepted,
    Rejected,
    Declined,
    Error,
}

impl CheckOutcome {
    fn label(self) -> &'static str {
        match self {
            Self::Accepted => "accepted",
            Self::Rejected => "rejected",
            Self::Declined => "declined",
            Self::Error => "error",
        }
    }

    fn exit_code(self) -> u8 {
        match self {
            Self::Accepted => 0,
            Self::Rejected => 1,
            Self::Declined | Self::Error => 2,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckResponse {
    pub outcome: CheckOutcome,
    pub decls: u64,
    pub elapsed_ms: u64,
    pub parse_ms: u64,
    pub used_axioms: Vec<String>,
    pub disallowed_axioms: Vec<String>,
    pub taint_reasons: Vec<String>,
    pub error: Option<String>,
}

impl CheckResponse {
    pub fn error(message: impl Into<String>) -> Self {
        Self {
            outcome: CheckOutcome::Error,
            decls: 0,
            elapsed_ms: 0,
            parse_ms: 0,
            used_axioms: Vec::new(),
            disallowed_axioms: Vec::new(),
            taint_reasons: Vec::new(),
            error: Some(message.into()),
        }
    }

    fn write_json(&self, id: Option<&str>, output: &mut String) {
        output.clear();
        self.append_json(id, output);
    }

    fn append_json(&self, id: Option<&str>, output: &mut String) {
        use std::fmt::Write as _;
        let _ = write!(
            output,
            "{{\"ok\":{},\"outcome\":\"{}\",\"exit_code\":{},\"decls\":{},\"elapsed_ms\":{},\"parse_ms\":{},\"used_axioms\":",
            self.outcome == CheckOutcome::Accepted,
            self.outcome.label(),
            self.outcome.exit_code(),
            self.decls,
            self.elapsed_ms,
            self.parse_ms,
        );
        write_json_strings(output, &self.used_axioms);
        output.push_str(",\"disallowed_axioms\":");
        write_json_strings(output, &self.disallowed_axioms);
        if !self.taint_reasons.is_empty() {
            output.push_str(",\"tainted\":true,\"taint_reasons\":");
            write_json_strings(output, &self.taint_reasons);
        }
        output.push_str(",\"error\":");
        match self.error.as_deref() {
            Some(err) => write_json_string(output, err),
            None => output.push_str("null"),
        }
        append_id(output, id);
        output.push('}');
    }
}

pub trait DaemonBackend {
    fn check_kproof(&mut self, req: &CheckRequest) -> CheckResponse;
    fn rollback_after_check(&mut self);

    /// Verify a batch of check requests in request order. Implementations may
    /// verify independent requests in parallel against an immutable base while
    /// preserving strict per-request error isolation and rolling back before returning.
    fn check_kproof_batch(
        &mut self,
        reqs: &[CheckRequest],
        _batch_threads: Option<usize>,
    ) -> Vec<CheckResponse> {
        let mut results = Vec::with_capacity(reqs.len());
        for req in reqs {
            let response = self.check_kproof(req);
            self.rollback_after_check();
            results.push(response);
        }
        results
    }
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct DaemonSummary {
    pub requests: u64,
    pub accepted: u64,
    pub rejected: u64,
    pub declined: u64,
    pub errors: u64,
    pub uptime_ms: u64,
}

enum Request {
    Invalid(Option<String>, &'static str),
    Ping(Option<String>),
    Stats(Option<String>),
    Shutdown(Option<String>),
    Check(CheckRequest),
    CheckBatch {
        id: Option<String>,
        requests: Vec<CheckRequest>,
        threads: Option<usize>,
    },
}

/// Strict RFC 4648 standard base64 decoder (zero unsafe, rejects non-canonical padding bits).
pub fn decode_base64_strict(input: &str) -> Result<Vec<u8>, &'static str> {
    let bytes = input.as_bytes();
    if bytes.is_empty() || !bytes.len().is_multiple_of(4) {
        return Err("invalid base64 length");
    }
    #[inline]
    fn decode_char(b: u8) -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }
    let pad = if bytes.ends_with(b"==") {
        2
    } else if bytes.ends_with(b"=") {
        1
    } else {
        0
    };
    let out_len = (bytes.len() / 4) * 3 - pad;
    let mut out = Vec::with_capacity(out_len);
    let last_chunk = bytes.len() - 4;
    let mut i = 0usize;
    while i < bytes.len() {
        let b0 = bytes[i];
        let b1 = bytes[i + 1];
        let b2 = bytes[i + 2];
        let b3 = bytes[i + 3];
        let v0 = decode_char(b0).ok_or("invalid base64 character")?;
        let v1 = decode_char(b1).ok_or("invalid base64 character")?;
        if i == last_chunk && pad > 0 {
            if pad == 2 {
                if (v1 & 0x0f) != 0 {
                    return Err("non-canonical base64 padding");
                }
                out.push((v0 << 2) | (v1 >> 4));
            } else {
                let v2 = decode_char(b2).ok_or("invalid base64 character")?;
                if (v2 & 0x03) != 0 {
                    return Err("non-canonical base64 padding");
                }
                out.push((v0 << 2) | (v1 >> 4));
                out.push((v1 << 4) | (v2 >> 2));
            }
        } else {
            let v2 = decode_char(b2).ok_or("invalid base64 character")?;
            let v3 = decode_char(b3).ok_or("invalid base64 character")?;
            out.push((v0 << 2) | (v1 >> 4));
            out.push((v1 << 4) | (v2 >> 2));
            out.push((v2 << 6) | v3);
        }
        i += 4;
    }
    Ok(out)
}

fn append_id(output: &mut String, id: Option<&str>) {
    if let Some(id) = id {
        output.push_str(",\"id\":");
        write_json_string(output, id);
    }
}

fn write_json_string(output: &mut String, value: &str) {
    crate::json::push_json_escaped(output, value);
}

fn write_json_strings(output: &mut String, values: &[String]) {
    crate::json::push_json_str_array(output, values, ",");
}

struct Parser<'a> {
    input: &'a str,
    offset: usize,
}

type ParseResult<T> = Result<T, &'static str>;

impl<'a> Parser<'a> {
    fn whitespace(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\r' | b'\n')) {
            self.offset += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.input.as_bytes().get(self.offset).copied()
    }

    fn consume(&mut self, byte: u8) -> bool {
        self.whitespace();
        if self.peek() == Some(byte) {
            self.offset += 1;
            true
        } else {
            false
        }
    }

    fn expect(&mut self, byte: u8) -> ParseResult<()> {
        if self.consume(byte) {
            Ok(())
        } else {
            Err("unexpected JSON token")
        }
    }

    fn consume_null(&mut self) -> bool {
        self.whitespace();
        if self.input[self.offset..].starts_with("null") {
            self.offset += 4;
            true
        } else {
            false
        }
    }

    fn string(&mut self) -> ParseResult<String> {
        self.expect(b'"')?;
        crate::json::parse_json_string_after_open_quote(self.input.as_bytes(), &mut self.offset)
    }

    fn strings(&mut self) -> ParseResult<Vec<String>> {
        self.expect(b'[')?;
        let mut values = Vec::new();
        if self.consume(b']') {
            return Ok(values);
        }
        loop {
            values.push(self.string()?);
            if self.consume(b']') {
                return Ok(values);
            }
            self.expect(b',')?;
        }
    }

    fn threads(&mut self) -> ParseResult<usize> {
        self.whitespace();
        if !matches!(self.peek(), Some(b'1'..=b'9')) {
            return Err("threads must be a positive integer");
        }
        let mut value = 0usize;
        while let Some(digit @ b'0'..=b'9') = self.peek() {
            value = value
                .checked_mul(10)
                .and_then(|value| value.checked_add((digit - b'0') as usize))
                .ok_or("threads out of range")?;
            self.offset += 1;
        }
        Ok(value)
    }

    fn check_item_object(&mut self) -> ParseResult<CheckRequest> {
        self.expect(b'{')?;
        let mut cmd: Option<String> = None;
        let mut request = CheckRequest {
            id: None,
            kproof: String::new(),
            kproof_bytes: None,
            allowed_axioms: None,
            roots: None,
            threads: None,
        };
        let mut kproof_b64: Option<String> = None;
        let mut seen = 0u8;
        if !self.consume(b'}') {
            loop {
                let key = self.string()?;
                self.expect(b':')?;
                let bit = match key.as_str() {
                    "cmd" => 1,
                    "id" => 2,
                    "kproof" => 4,
                    "allowed_axioms" => 8,
                    "roots" => 16,
                    "threads" => 32,
                    "kproof_b64" => 64,
                    _ => return Err("unknown batch item field"),
                };
                if seen & bit != 0 {
                    return Err("duplicate batch item field");
                }
                seen |= bit;
                match key.as_str() {
                    "cmd" => cmd = Some(self.string()?),
                    "id" => request.id = Some(self.string()?),
                    "kproof" => request.kproof = self.string()?,
                    "kproof_b64" => {
                        if !self.consume_null() {
                            kproof_b64 = Some(self.string()?);
                        }
                    }
                    "allowed_axioms" => {
                        if !self.consume_null() {
                            request.allowed_axioms = Some(self.strings()?);
                        }
                    }
                    "roots" => {
                        if !self.consume_null() {
                            request.roots = Some(self.strings()?);
                        }
                    }
                    "threads" => {
                        if !self.consume_null() {
                            request.threads = Some(self.threads()?);
                        }
                    }
                    _ => unreachable!(),
                }
                if self.consume(b'}') {
                    break;
                }
                self.expect(b',')?;
            }
        }
        if !matches!(cmd.as_deref(), None | Some("check")) {
            return Err("batch item cmd must be check");
        }
        Self::finalize_check_payload(&mut request, (seen & 4) != 0, kproof_b64)?;
        Ok(request)
    }

    fn batch_requests(&mut self) -> ParseResult<Vec<CheckRequest>> {
        self.expect(b'[')?;
        let mut items = Vec::new();
        if self.consume(b']') {
            return Ok(items);
        }
        loop {
            if items.len() >= MAX_BATCH_REQUESTS {
                return Err("check_batch exceeds maximum request count");
            }
            items.push(self.check_item_object()?);
            if self.consume(b']') {
                return Ok(items);
            }
            self.expect(b',')?;
        }
    }

    fn finalize_check_payload(
        request: &mut CheckRequest,
        has_kproof_field: bool,
        kproof_b64: Option<String>,
    ) -> ParseResult<()> {
        match (has_kproof_field, kproof_b64) {
            (true, Some(_)) => Err("check cannot specify both kproof and kproof_b64"),
            (true, None) => {
                if request.kproof.is_empty() {
                    Err("check requires nonempty kproof")
                } else {
                    Ok(())
                }
            }
            (false, None) => Err("check requires nonempty kproof"),
            (false, Some(b64)) => {
                if b64.is_empty() {
                    return Err("check requires nonempty kproof");
                }
                let decoded = decode_base64_strict(&b64)?;
                request.kproof_bytes = Some(decoded);
                Ok(())
            }
        }
    }

    fn request(mut self) -> ParseResult<Request> {
        self.expect(b'{')?;
        let mut cmd = None;
        let mut request = CheckRequest {
            id: None,
            kproof: String::new(),
            kproof_bytes: None,
            allowed_axioms: None,
            roots: None,
            threads: None,
        };
        let mut kproof_b64: Option<String> = None;
        let mut batch_reqs: Option<Vec<CheckRequest>> = None;
        let mut seen = 0u16;
        if !self.consume(b'}') {
            loop {
                let key = self.string()?;
                self.expect(b':')?;
                let bit = match key.as_str() {
                    "cmd" => 1u16,
                    "id" => 2,
                    "kproof" => 4,
                    "allowed_axioms" => 8,
                    "roots" => 16,
                    "threads" => 32,
                    "kproof_b64" => 64,
                    "requests" => 128,
                    _ => return Err("unknown request field"),
                };
                if seen & bit != 0 {
                    return Err("duplicate request field");
                }
                seen |= bit;
                match key.as_str() {
                    "cmd" => cmd = Some(self.string()?),
                    "id" => request.id = Some(self.string()?),
                    "kproof" => request.kproof = self.string()?,
                    "kproof_b64" => {
                        if !self.consume_null() {
                            kproof_b64 = Some(self.string()?);
                        }
                    }
                    "requests" => {
                        batch_reqs = Some(self.batch_requests()?);
                    }
                    "allowed_axioms" => {
                        if !self.consume_null() {
                            request.allowed_axioms = Some(self.strings()?);
                        }
                    }
                    "roots" => {
                        if !self.consume_null() {
                            request.roots = Some(self.strings()?);
                        }
                    }
                    "threads" => {
                        if !self.consume_null() {
                            request.threads = Some(self.threads()?);
                        }
                    }
                    _ => unreachable!(),
                }
                if self.consume(b'}') {
                    break;
                }
                self.expect(b',')?;
            }
        }
        self.whitespace();
        if self.offset != self.input.len() {
            return Err("trailing JSON data");
        }
        const CONTROL_ALLOWED_FIELDS: u16 = 1 | 2; // "cmd" | "id"
        const CHECK_ALLOWED_FIELDS: u16 = 1 | 2 | 4 | 8 | 16 | 32 | 64;
        const BATCH_ALLOWED_FIELDS: u16 = 1 | 2 | 32 | 128; // "cmd" | "id" | "threads" | "requests"
        match cmd.as_deref() {
            Some("ping") => {
                if seen & !CONTROL_ALLOWED_FIELDS != 0 {
                    return Ok(Request::Invalid(
                        request.id,
                        "unexpected field for ping command",
                    ));
                }
                Ok(Request::Ping(request.id))
            }
            Some("stats") => {
                if seen & !CONTROL_ALLOWED_FIELDS != 0 {
                    return Ok(Request::Invalid(
                        request.id,
                        "unexpected field for stats command",
                    ));
                }
                Ok(Request::Stats(request.id))
            }
            Some("shutdown") => {
                if seen & !CONTROL_ALLOWED_FIELDS != 0 {
                    return Ok(Request::Invalid(
                        request.id,
                        "unexpected field for shutdown command",
                    ));
                }
                Ok(Request::Shutdown(request.id))
            }
            Some("check_batch") => {
                if seen & !BATCH_ALLOWED_FIELDS != 0 {
                    return Ok(Request::Invalid(
                        request.id,
                        "unexpected field for check_batch command",
                    ));
                }
                let Some(requests) = batch_reqs else {
                    return Ok(Request::Invalid(
                        request.id,
                        "check_batch requires requests array",
                    ));
                };
                Ok(Request::CheckBatch {
                    id: request.id,
                    requests,
                    threads: request.threads,
                })
            }
            Some("check") | None => {
                if seen & !CHECK_ALLOWED_FIELDS != 0 {
                    return Ok(Request::Invalid(
                        request.id,
                        "unexpected field for check command",
                    ));
                }
                if let Err(err) =
                    Self::finalize_check_payload(&mut request, (seen & 4) != 0, kproof_b64)
                {
                    return Ok(Request::Invalid(request.id, err));
                }
                Ok(Request::Check(request))
            }
            _ => Ok(Request::Invalid(request.id, "unknown command")),
        }
    }
}

fn read_line<R: BufRead>(reader: &mut R, line: &mut Vec<u8>) -> io::Result<bool> {
    line.clear();
    let mut total_read = 0usize;
    loop {
        let buffer = match reader.fill_buf() {
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            result => result?,
        };
        if buffer.is_empty() {
            return Ok(!line.is_empty());
        }
        let remaining = MAX_OVERSIZED_LINE_DISCARD_BYTES.saturating_sub(total_read);
        let scan_len = buffer.len().min(remaining.saturating_add(1));
        let window = &buffer[..scan_len];
        let newline = memchr::memchr(b'\n', window);
        let length = newline.unwrap_or(window.len());
        let keep = length.min((MAX_REQUEST_LINE_BYTES + 1).saturating_sub(line.len()));
        line.extend_from_slice(&window[..keep]);
        reader.consume(length + usize::from(newline.is_some()));
        total_read = total_read.saturating_add(length);
        if newline.is_some() {
            return Ok(true);
        }
        if total_read > MAX_OVERSIZED_LINE_DISCARD_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "request line without newline exceeds maximum discard limit",
            ));
        }
    }
}

/// Serve until shutdown, EOF, or an I/O failure. Every returned backend result
/// is rolled back before output, including when writing or flushing fails.
/// The byte limit excludes LF; an optional CR counts towards the limit.
/// Optional check fields (`allowed_axioms`, `roots`, `threads`) accept explicit
/// JSON `null` as omitted; `id` must be a JSON string when present.
/// IDs are echoed after successful field parsing, including command validation
/// errors. Malformed JSON or invalid field schemas do not have a trusted ID.
pub fn serve_stdio<R: BufRead, W: Write, B: DaemonBackend>(
    mut reader: R,
    writer: &mut W,
    backend: &mut B,
) -> io::Result<DaemonSummary> {
    let started = Instant::now();
    let mut summary = DaemonSummary::default();
    let mut line = Vec::new();
    let mut out_buf = String::with_capacity(256);
    while read_line(&mut reader, &mut line)? {
        if line.len() <= MAX_REQUEST_LINE_BYTES
            && line.iter().all(|byte| matches!(byte, b' ' | b'\t' | b'\r'))
        {
            continue;
        }
        summary.requests += 1;
        summary.uptime_ms = started.elapsed().as_millis().min(u64::MAX as u128) as u64;
        let request = if line.len() > MAX_REQUEST_LINE_BYTES {
            Err("request line exceeds 1 MiB")
        } else {
            std::str::from_utf8(&line)
                .map_err(|_| "invalid UTF-8")
                .and_then(|input| Parser { input, offset: 0 }.request())
        };
        let mut shutdown = false;
        match request {
            Ok(Request::Invalid(id, error)) => {
                summary.errors += 1;
                CheckResponse::error(error).write_json(id.as_deref(), &mut out_buf);
            }
            Ok(Request::Check(request)) => {
                let response = backend.check_kproof(&request);
                backend.rollback_after_check();
                match response.outcome {
                    CheckOutcome::Accepted => summary.accepted += 1,
                    CheckOutcome::Rejected => summary.rejected += 1,
                    CheckOutcome::Declined => summary.declined += 1,
                    CheckOutcome::Error => summary.errors += 1,
                }
                response.write_json(request.id.as_deref(), &mut out_buf);
            }
            Ok(Request::CheckBatch {
                id,
                requests,
                threads,
            }) => {
                let responses = backend.check_kproof_batch(&requests, threads);
                out_buf.clear();
                out_buf.push_str("{\"ok\":true,\"cmd\":\"check_batch\",\"results\":[");
                for (idx, req) in requests.iter().enumerate() {
                    if idx > 0 {
                        out_buf.push(',');
                    }
                    let fallback;
                    let response = match responses.get(idx) {
                        Some(r) => r,
                        None => {
                            fallback = CheckResponse::error("backend omitted batch response");
                            &fallback
                        }
                    };
                    match response.outcome {
                        CheckOutcome::Accepted => summary.accepted += 1,
                        CheckOutcome::Rejected => summary.rejected += 1,
                        CheckOutcome::Declined => summary.declined += 1,
                        CheckOutcome::Error => summary.errors += 1,
                    }
                    response.append_json(req.id.as_deref(), &mut out_buf);
                }
                out_buf.push(']');
                append_id(&mut out_buf, id.as_deref());
                out_buf.push('}');
            }
            Ok(Request::Ping(id)) => {
                out_buf.clear();
                out_buf.push_str("{\"ok\":true,\"cmd\":\"ping\",\"version\":\"kproof-daemon-v1\"");
                append_id(&mut out_buf, id.as_deref());
                out_buf.push('}');
            }
            Ok(Request::Stats(id)) => {
                use std::fmt::Write as _;
                out_buf.clear();
                let _ = write!(
                    out_buf,
                    "{{\"ok\":true,\"cmd\":\"stats\",\"requests\":{},\"accepted\":{},\"rejected\":{},\"declined\":{},\"errors\":{},\"uptime_ms\":{}",
                    summary.requests, summary.accepted, summary.rejected, summary.declined, summary.errors, summary.uptime_ms,
                );
                append_id(&mut out_buf, id.as_deref());
                out_buf.push('}');
            }
            Ok(Request::Shutdown(id)) => {
                shutdown = true;
                out_buf.clear();
                out_buf.push_str("{\"ok\":true,\"cmd\":\"shutdown\"");
                append_id(&mut out_buf, id.as_deref());
                out_buf.push('}');
            }
            Err(error) => {
                summary.errors += 1;
                CheckResponse::error(error).write_json(None, &mut out_buf);
            }
        }
        out_buf.push('\n');
        writer.write_all(out_buf.as_bytes())?;
        writer.flush()?;
        if shutdown {
            break;
        }
    }
    summary.uptime_ms = started.elapsed().as_millis().min(u64::MAX as u128) as u64;
    Ok(summary)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufReader, Cursor};

    #[derive(Default)]
    struct DummyBackend {
        seen: Vec<CheckRequest>,
    }

    impl DaemonBackend for DummyBackend {
        fn check_kproof(&mut self, req: &CheckRequest) -> CheckResponse {
            self.seen.push(req.clone());
            CheckResponse {
                outcome: CheckOutcome::Accepted,
                decls: 1,
                elapsed_ms: 0,
                parse_ms: 0,
                used_axioms: Vec::new(),
                disallowed_axioms: Vec::new(),
                taint_reasons: Vec::new(),
                error: None,
            }
        }
        fn rollback_after_check(&mut self) {}
    }

    #[test]
    fn control_commands_reject_extraneous_fields_and_preserve_id() {
        for (cmd, field) in [
            ("ping", "\"kproof\":\"a.kproof\""),
            ("ping", "\"roots\":null"),
            ("stats", "\"threads\":1"),
            ("stats", "\"allowed_axioms\":[]"),
            ("shutdown", "\"kproof\":\"a.kproof\""),
            ("shutdown", "\"roots\":[\"True\"]"),
        ] {
            let input =
                format!("{{\"cmd\":\"{cmd}\",\"id\":\"req1\",{field}}}\n{{\"cmd\":\"ping\"}}\n");
            let mut out = Vec::new();
            let mut backend = DummyBackend::default();
            let summary = serve_stdio(Cursor::new(input.as_bytes()), &mut out, &mut backend)
                .expect("serve_stdio");
            assert_eq!(summary.requests, 2, "cmd={cmd} field={field}");
            assert_eq!(summary.errors, 1, "cmd={cmd} field={field}");
            assert!(backend.seen.is_empty());
            let text = String::from_utf8(out).unwrap();
            let lines: Vec<&str> = text.lines().collect();
            assert_eq!(lines.len(), 2, "cmd={cmd} field={field} out={text}");
            assert!(lines[0].contains("\"outcome\":\"error\""));
            assert!(lines[0].contains("\"id\":\"req1\""));
            assert!(lines[1].contains("\"cmd\":\"ping\""));
        }
    }

    #[test]
    fn explicit_null_accepted_for_optional_check_fields() {
        let input = br#"{"id":"n1","kproof":"ok.kproof","allowed_axioms":null,"roots":null,"threads":null}"#;
        let mut out = Vec::new();
        let mut backend = DummyBackend::default();
        let summary = serve_stdio(Cursor::new(&input[..]), &mut out, &mut backend).unwrap();
        assert_eq!(summary.accepted, 1);
        assert_eq!(backend.seen.len(), 1);
        assert_eq!(
            backend.seen[0],
            CheckRequest {
                id: Some("n1".into()),
                kproof: "ok.kproof".into(),
                kproof_bytes: None,
                allowed_axioms: None,
                roots: None,
                threads: None,
            }
        );
        // Trailing characters after `null` must still be rejected.
        let mut out2 = Vec::new();
        let mut backend2 = DummyBackend::default();
        let bad = serve_stdio(
            Cursor::new(br#"{"kproof":"ok.kproof","roots":nullx}"#.as_slice()),
            &mut out2,
            &mut backend2,
        )
        .unwrap();
        assert_eq!(bad.errors, 1);
        assert!(backend2.seen.is_empty());
    }

    #[test]
    fn unbounded_no_newline_stream_stops_at_discard_cap() {
        // Truly infinite stream of 'x' with zero newlines must terminate promptly!
        let mut out = Vec::new();
        let mut backend = DummyBackend::default();
        let reader = BufReader::with_capacity(4096, io::repeat(b'x'));
        let err = serve_stdio(reader, &mut out, &mut backend)
            .expect_err("unbounded stream must return InvalidData");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(backend.seen.is_empty());
        assert!(out.is_empty());

        // Exact boundary: `MAX_OVERSIZED_LINE_DISCARD_BYTES` non-newline bytes followed by LF
        // still drains cleanly and recovers for the next valid request.
        let mut exact = vec![b'x'; MAX_OVERSIZED_LINE_DISCARD_BYTES];
        exact.extend_from_slice(b"\n{\"cmd\":\"ping\"}\n");
        let mut out_ok = Vec::new();
        let summary = serve_stdio(
            BufReader::with_capacity(8192, Cursor::new(exact)),
            &mut out_ok,
            &mut backend,
        )
        .expect("exact discard boundary should recover");
        assert_eq!((summary.requests, summary.errors), (2, 1));
    }

    #[test]
    fn issue322_memchr_string_parsing_and_response_escaping() {
        // UTF-8 + escapes + surrogate pair in `id` and `kproof`, plus escaped response fields.
        let input =
            "{\"id\":\"req\\n\\\"1\\u0007\\uD83D\\uDE00\",\"kproof\":\"dir/测试\\\\a.kproof\"}\n";
        let mut out = Vec::new();
        struct EscBackend;
        impl DaemonBackend for EscBackend {
            fn check_kproof(&mut self, req: &CheckRequest) -> CheckResponse {
                assert_eq!(req.id.as_deref(), Some("req\n\"1\u{07}\u{1F600}"));
                assert_eq!(req.kproof, "dir/测试\\a.kproof");
                CheckResponse {
                    outcome: CheckOutcome::Rejected,
                    decls: 2,
                    elapsed_ms: 1,
                    parse_ms: 0,
                    used_axioms: vec!["propext".into(), "bad\"ax\\n".into()],
                    disallowed_axioms: vec!["ax\u{08}\u{0c}\u{01}".into()],
                    taint_reasons: Vec::new(),
                    error: Some("line1\n\"quoted\"\t\\end".into()),
                }
            }
            fn rollback_after_check(&mut self) {}
        }
        let mut backend = EscBackend;
        let summary =
            serve_stdio(Cursor::new(input.as_bytes()), &mut out, &mut backend).expect("serve");
        assert_eq!(
            (summary.requests, summary.rejected, summary.errors),
            (1, 1, 0)
        );
        let text = String::from_utf8(out).unwrap();
        assert!(text.ends_with('\n'));
        assert!(
            text.contains("\"used_axioms\":[\"propext\",\"bad\\\"ax\\\\n\"]"),
            "{text}"
        );
        assert!(
            text.contains("\"disallowed_axioms\":[\"ax\\b\\f\\u0001\"]"),
            "{text}"
        );
        assert!(
            text.contains("\"error\":\"line1\\n\\\"quoted\\\"\\t\\\\end\""),
            "{text}"
        );
        assert!(
            text.contains("\"id\":\"req\\n\\\"1\\u0007\u{1F600}\""),
            "{text}"
        );

        // Unescaped control character inside string must still be rejected.
        let mut out_bad = Vec::new();
        let mut dummy = DummyBackend::default();
        let bad = serve_stdio(
            Cursor::new("{\"kproof\":\"a\x01b\"}\n".as_bytes()),
            &mut out_bad,
            &mut dummy,
        )
        .expect("serve bad");
        assert_eq!(bad.errors, 1);
        assert!(dummy.seen.is_empty());
    }

    #[test]
    fn v2_inline_kproof_b64_and_check_batch_protocol() {
        // 1. Valid inline base64 ("KPRF\x01" -> "S1BSRgE=").
        let input = concat!(
            "{\"id\":\"b1\",\"kproof_b64\":\"S1BSRgE=\"}\n",
            "{\"cmd\":\"check_batch\",\"id\":\"batch1\",\"threads\":2,\"requests\":[",
            "{\"id\":\"i1\",\"kproof\":\"a.kproof\"},",
            "{\"id\":\"i2\",\"kproof_b64\":\"S1BSRgE=\",\"allowed_axioms\":[\"propext\"]}",
            "]}\n",
            "{\"cmd\":\"ping\"}\n"
        );
        let mut out = Vec::new();
        let mut backend = DummyBackend::default();
        let summary = serve_stdio(Cursor::new(input.as_bytes()), &mut out, &mut backend).unwrap();
        assert_eq!(
            (summary.requests, summary.accepted, summary.errors),
            (3, 3, 0)
        );
        assert_eq!(backend.seen.len(), 3);
        assert_eq!(
            backend.seen[0].kproof_bytes.as_deref(),
            Some(&b"KPRF\x01"[..])
        );
        assert_eq!(backend.seen[1].kproof, "a.kproof");
        assert_eq!(backend.seen[1].kproof_bytes, None);
        assert_eq!(
            backend.seen[2].kproof_bytes.as_deref(),
            Some(&b"KPRF\x01"[..])
        );
        assert_eq!(
            backend.seen[2].allowed_axioms.as_deref(),
            Some(&["propext".to_string()][..])
        );
        let text = String::from_utf8(out).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 3);
        assert!(lines[1].starts_with("{\"ok\":true,\"cmd\":\"check_batch\",\"results\":["));
        assert!(lines[1].contains("\"id\":\"i1\""));
        assert!(lines[1].contains("\"id\":\"i2\""));
        assert!(lines[1].ends_with(",\"id\":\"batch1\"}"));
        assert_eq!(
            lines[2],
            "{\"ok\":true,\"cmd\":\"ping\",\"version\":\"kproof-daemon-v1\"}"
        );

        // 2. Mutual exclusion, invalid/non-canonical base64, and control-command rejection.
        for bad in [
            "{\"id\":\"e1\",\"kproof\":\"a.kproof\",\"kproof_b64\":\"S1BSRgE=\"}",
            "{\"id\":\"e2\",\"kproof\":\"\",\"kproof_b64\":\"S1BSRgE=\"}",
            "{\"id\":\"e3\",\"kproof_b64\":\"not-base64!\"}",
            "{\"id\":\"e4\",\"kproof_b64\":\"AB==\"}", // non-zero padding bits (B = 1)
            "{\"id\":\"e5\",\"kproof_b64\":\"\"}",
            "{\"cmd\":\"ping\",\"kproof_b64\":\"S1BSRgE=\"}",
            "{\"cmd\":\"stats\",\"requests\":[]}",
            "{\"cmd\":\"check_batch\",\"id\":\"e6\"}",
            "{\"cmd\":\"check_batch\",\"requests\":[],\"kproof\":\"a.kproof\"}",
            "{\"cmd\":\"check\",\"kproof\":\"a.kproof\",\"requests\":[]}",
        ] {
            let mut out_bad = Vec::new();
            let mut dummy = DummyBackend::default();
            let s = serve_stdio(Cursor::new(bad.as_bytes()), &mut out_bad, &mut dummy).unwrap();
            assert_eq!(s.errors, 1, "expected error for {bad}");
            assert!(
                dummy.seen.is_empty(),
                "backend must not be called for {bad}"
            );
        }
    }
}
