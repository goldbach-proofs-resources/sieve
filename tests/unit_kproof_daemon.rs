#![forbid(unsafe_code)]

use sieve::daemon::{
    serve_stdio, CheckOutcome, CheckRequest, CheckResponse, DaemonBackend, DaemonSummary,
    MAX_REQUEST_LINE_BYTES,
};
use std::io::{self, BufReader, Cursor, Write};

#[derive(Default)]
struct Backend {
    requests: Vec<CheckRequest>,
    rollbacks: usize,
    dirty: bool,
}

impl DaemonBackend for Backend {
    fn check_kproof(&mut self, request: &CheckRequest) -> CheckResponse {
        assert!(!self.dirty, "previous check leaked state");
        self.dirty = true;
        self.requests.push(request.clone());
        let outcome = match request.kproof.as_str() {
            "rejected" => CheckOutcome::Rejected,
            "declined" => CheckOutcome::Declined,
            "error" => CheckOutcome::Error,
            _ => CheckOutcome::Accepted,
        };
        CheckResponse {
            outcome,
            decls: 17,
            elapsed_ms: 9,
            parse_ms: 2,
            used_axioms: vec!["propext".into()],
            disallowed_axioms: if outcome == CheckOutcome::Rejected {
                vec!["Classical.choice".into()]
            } else {
                Vec::new()
            },
            taint_reasons: Vec::new(),
            error: (outcome == CheckOutcome::Error).then(|| request.id.clone().unwrap_or_default()),
        }
    }

    fn rollback_after_check(&mut self) {
        assert!(self.dirty);
        self.dirty = false;
        self.rollbacks += 1;
    }
}

#[derive(Default)]
struct Output {
    bytes: Vec<u8>,
    flushes: usize,
}

impl Write for Output {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.bytes.extend_from_slice(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        assert_eq!(self.bytes.last(), Some(&b'\n'));
        self.flushes += 1;
        Ok(())
    }
}

fn run(input: &[u8]) -> (DaemonSummary, Backend, String, usize) {
    let mut backend = Backend::default();
    let mut output = Output::default();
    let summary = serve_stdio(Cursor::new(input), &mut output, &mut backend).unwrap();
    (
        summary,
        backend,
        String::from_utf8(output.bytes).unwrap(),
        output.flushes,
    )
}

#[test]
fn ping_has_frozen_protocol_version() {
    let (summary, backend, output, flushes) = run(b"{\"cmd\":\"ping\"}\n");
    assert_eq!(
        output,
        "{\"ok\":true,\"cmd\":\"ping\",\"version\":\"kproof-daemon-v1\"}\n"
    );
    assert_eq!(summary.requests, 1);
    assert_eq!(backend.rollbacks, 0);
    assert_eq!(flushes, 1);
}

#[test]
fn stats_include_current_request_and_all_outcomes() {
    let (summary, backend, output, flushes) = run(
        b"{\"kproof\":\"ok\"}\n{\"kproof\":\"rejected\"}\n{\"kproof\":\"declined\"}\n{\"kproof\":\"error\"}\n!\n{\"cmd\":\"stats\"}\n",
    );
    assert!(output.lines().last().unwrap().starts_with("{\"ok\":true,\"cmd\":\"stats\",\"requests\":6,\"accepted\":1,\"rejected\":1,\"declined\":1,\"errors\":2,\"uptime_ms\":"));
    assert_eq!(
        (
            summary.requests,
            summary.accepted,
            summary.rejected,
            summary.declined,
            summary.errors
        ),
        (6, 1, 1, 1, 2)
    );
    assert_eq!(backend.rollbacks, 4);
    assert_eq!(flushes, 6);
}

#[test]
fn shutdown_does_not_dispatch_following_requests() {
    let (summary, backend, output, flushes) =
        run(b"{\"cmd\":\"shutdown\"}\n{\"kproof\":\"unused\"}\n");
    assert_eq!(output, "{\"ok\":true,\"cmd\":\"shutdown\"}\n");
    assert_eq!(summary.requests, 1);
    assert!(backend.requests.is_empty());
    assert_eq!(flushes, 1);
}

#[test]
fn check_parses_arbitrary_order_and_all_options() {
    let (summary, backend, output, _) = run(br#"{"threads":4,"roots":["Thm.name"],"allowed_axioms":["propext","Classical.choice","Quot.sound"],"kproof":"/tmp/Task.kproof","id":"job","cmd":"check"}"#);
    assert_eq!(summary.accepted, 1);
    assert_eq!(
        backend.requests[0],
        CheckRequest {
            id: Some("job".into()),
            kproof: "/tmp/Task.kproof".into(),
            kproof_bytes: None,
            allowed_axioms: Some(vec![
                "propext".into(),
                "Classical.choice".into(),
                "Quot.sound".into()
            ]),
            roots: Some(vec!["Thm.name".into()]),
            threads: Some(4),
        }
    );
    assert_eq!(output, "{\"ok\":true,\"outcome\":\"accepted\",\"exit_code\":0,\"decls\":17,\"elapsed_ms\":9,\"parse_ms\":2,\"used_axioms\":[\"propext\"],\"disallowed_axioms\":[],\"error\":null,\"id\":\"job\"}\n");
    assert_eq!(backend.rollbacks, 1);
}

#[test]
fn omitted_policy_is_distinct_from_explicit_empty_policy() {
    let (_, backend, _, _) =
        run(b"{\"kproof\":\"ok\"}\n{\"kproof\":\"ok\",\"allowed_axioms\":[],\"roots\":[]}\n");
    assert_eq!(backend.requests[0].allowed_axioms, None);
    assert_eq!(backend.requests[1].allowed_axioms, Some(vec![]));
    assert_eq!(backend.requests[0].roots, None);
    assert_eq!(backend.requests[1].roots, Some(vec![]));
    assert_eq!(backend.requests[0].threads, None);
}

#[test]
fn rejection_preserves_disallowed_axioms_and_exit_code() {
    let (summary, backend, output, _) = run(br#"{"kproof":"rejected"}"#);
    assert!(output.contains("\"ok\":false,\"outcome\":\"rejected\",\"exit_code\":1"));
    assert!(output.contains("\"disallowed_axioms\":[\"Classical.choice\"]"));
    assert_eq!(summary.rejected, 1);
    assert_eq!(backend.rollbacks, 1);
}

#[test]
fn malformed_json_recovers_without_calling_backend() {
    for bad in [
        "{",
        "[]",
        "null",
        "{}x",
        "{\"cmd\":\"ping\",}",
        "{\"cmd\":\"ping\"}{}",
        "{\"cmd\":\"ping\",\"cmd\":\"check\"}",
        "{\"unknown\":{}}",
    ] {
        let input = format!("{bad}\n{{\"cmd\":\"ping\"}}\n");
        let (summary, backend, output, flushes) = run(input.as_bytes());
        assert_eq!((summary.requests, summary.errors), (2, 1), "{bad}");
        assert!(output
            .lines()
            .next()
            .unwrap()
            .contains("\"outcome\":\"error\",\"exit_code\":2"));
        assert!(output.lines().last().unwrap().contains("\"cmd\":\"ping\""));
        assert!(backend.requests.is_empty());
        assert_eq!(flushes, 2);
    }
}

#[test]
fn missing_path_and_unknown_command_are_errors() {
    for bad in [
        "{}",
        "{\"cmd\":\"check\"}",
        "{\"kproof\":\"\"}",
        "{\"cmd\":\"execute\"}",
    ] {
        let (summary, backend, _, _) = run(bad.as_bytes());
        assert_eq!(summary.errors, 1);
        assert!(backend.requests.is_empty());
    }
}

#[test]
fn invalid_field_types_and_numeric_forms_are_rejected() {
    for field in [
        "\"cmd\":1",
        "\"id\":null",
        "\"roots\":true",
        "\"roots\":[1]",
        "\"roots\":[\"x\",]",
        "\"allowed_axioms\":{}",
        "\"threads\":0",
        "\"threads\":-1",
        "\"threads\":1.0",
        "\"threads\":1e2",
        "\"threads\":01",
        "\"threads\":184467440737095516160",
    ] {
        let input = format!("{{\"kproof\":\"ok\",{field}}}\n{{\"kproof\":\"ok\"}}\n");
        let (summary, backend, _, _) = run(input.as_bytes());
        assert_eq!((summary.errors, summary.accepted), (1, 1), "{field}");
        assert_eq!(backend.rollbacks, 1);
    }
    assert_eq!(run(br#"{"kproof":42}"#).0.errors, 1);
}

#[test]
fn unicode_and_standard_escapes_round_trip_through_response() {
    let wire = r#""引理\"\\\/\b\f\n\r\t\u0000\u001f\u03bb\ud83d\ude80""#;
    let input = format!("{{\"id\":{wire},\"kproof\":\"error\"}}");
    let (_, backend, output, _) = run(input.as_bytes());
    let decoded = "引理\"\\/\u{08}\u{0c}\n\r\t\0\u{1f}λ🚀";
    assert_eq!(backend.requests[0].id.as_deref(), Some(decoded));
    let encoded_id = output
        .trim_end()
        .split("\"id\":")
        .nth(1)
        .unwrap()
        .strip_suffix('}')
        .unwrap();
    let roundtrip = format!("{{\"id\":{encoded_id},\"kproof\":\"ok\"}}");
    assert_eq!(
        run(roundtrip.as_bytes()).1.requests[0].id.as_deref(),
        Some(decoded)
    );
    assert_eq!(output.lines().count(), 1);
    assert!(output.contains(&format!("\"error\":{encoded_id}")));
}

#[test]
fn invalid_unicode_and_controls_recover() {
    for wire in [
        r#""\ud800""#,
        r#""\udc00""#,
        r#""\ud800\u0041""#,
        r#""\uXXXX""#,
        r#""\q""#,
        r#""\u12""#,
        "\"a\tb\"",
    ] {
        let input = format!("{{\"kproof\":{wire}}}\n{{\"cmd\":\"ping\"}}\n");
        assert_eq!(run(input.as_bytes()).0.errors, 1, "{wire}");
    }
    let (summary, backend, _, flushes) = run(b"{\"kproof\":\"\xff\"}\n{\"cmd\":\"ping\"}\n");
    assert_eq!((summary.requests, summary.errors, flushes), (2, 1, 2));
    assert!(backend.requests.is_empty());
}

#[test]
fn oversized_line_is_drained_once_then_service_recovers() {
    let mut input = vec![b'x'; MAX_REQUEST_LINE_BYTES * 3];
    input.extend_from_slice(b"\n{\"kproof\":\"ok\"}\n");
    let mut output = Output::default();
    let mut backend = Backend::default();
    let reader = BufReader::with_capacity(7, Cursor::new(input));
    let summary = serve_stdio(reader, &mut output, &mut backend).unwrap();
    assert_eq!(
        (summary.requests, summary.errors, summary.accepted),
        (2, 1, 1)
    );
    assert_eq!(backend.rollbacks, 1);
    assert_eq!(output.flushes, 2);
}

#[test]
fn exact_line_limit_is_accepted_and_one_extra_byte_is_rejected() {
    let mut input = b"{\"cmd\":\"ping\"}".to_vec();
    input.resize(MAX_REQUEST_LINE_BYTES, b' ');
    assert_eq!(run(&input).0.errors, 0);
    input.push(b' ');
    assert_eq!(run(&input).0.errors, 1);
    let blank = vec![b' '; MAX_REQUEST_LINE_BYTES + 1];
    assert_eq!(run(&blank).0.errors, 1);
}

#[test]
fn hundred_checks_rollback_each_outcome_and_count_exactly() {
    let input: String = (0..100)
        .map(|index| {
            let path = ["ok", "rejected", "declined", "error"][index % 4];
            format!("{{\"kproof\":\"{path}\"}}\n")
        })
        .collect();
    let (summary, backend, output, flushes) = run(input.as_bytes());
    assert_eq!(
        (
            summary.requests,
            summary.accepted,
            summary.rejected,
            summary.declined,
            summary.errors
        ),
        (100, 25, 25, 25, 25)
    );
    assert_eq!(backend.rollbacks, 100);
    assert!(!backend.dirty);
    assert_eq!(flushes, 100);
    assert_eq!(output.lines().count(), 100);
    assert!(output.contains("\"outcome\":\"declined\",\"exit_code\":2"));
}

#[test]
fn eof_and_blank_lines_are_normal() {
    let (summary, backend, output, flushes) = run(b"\n \r\n\t");
    assert_eq!(summary.requests, 0);
    assert!(backend.requests.is_empty());
    assert!(output.is_empty());
    assert_eq!(flushes, 0);
    assert_eq!(run(b"").0.requests, 0);
    assert_eq!(run(b"{\"cmd\":\"ping\"}\r\n").0.requests, 1);
}

struct FailingOutput {
    fail_flush: bool,
}

impl Write for FailingOutput {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if self.fail_flush {
            Ok(bytes.len())
        } else {
            Err(io::Error::new(io::ErrorKind::BrokenPipe, "closed"))
        }
    }
    fn flush(&mut self) -> io::Result<()> {
        Err(io::Error::new(io::ErrorKind::BrokenPipe, "closed"))
    }
}

#[test]
fn write_and_flush_failures_still_rollback_check() {
    for fail_flush in [false, true] {
        let mut backend = Backend::default();
        let result = serve_stdio(
            Cursor::new(b"{\"kproof\":\"ok\"}\n"),
            &mut FailingOutput { fail_flush },
            &mut backend,
        );
        assert_eq!(result.unwrap_err().kind(), io::ErrorKind::BrokenPipe);
        assert_eq!(backend.rollbacks, 1);
        assert!(!backend.dirty);
    }
}

#[test]
fn control_commands_preserve_optional_id() {
    for command in ["ping", "stats", "shutdown"] {
        let input = format!("{{\"cmd\":\"{command}\",\"id\":\"job\"}}");
        assert!(run(input.as_bytes()).2.contains("\"id\":\"job\""));
    }
}

#[test]
fn semantic_errors_preserve_id_in_either_field_order() {
    for fields in [
        r#""id":"job","cmd":"check""#,
        r#""cmd":"check","id":"job""#,
        r#""id":"job","cmd":"unknown""#,
        r#""cmd":"unknown","id":"job""#,
    ] {
        let input = format!("{{{fields}}}");
        let (summary, backend, output, _) = run(input.as_bytes());
        assert_eq!(summary.errors, 1);
        assert!(backend.requests.is_empty());
        assert!(output.contains(r#""id":"job""#));
    }
    for input in [
        r#"{"id":"job","cmd":1}"#,
        r#"{"id":"job","id":"other","cmd":"check"}"#,
        r#"{"id":"job","cmd":"check""#,
    ] {
        let (summary, _, output, _) = run(input.as_bytes());
        assert_eq!(summary.errors, 1);
        assert!(!output.contains(r#""id":"#));
    }
}
