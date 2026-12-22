use std::io::Write;
use std::process::{Command, Output, Stdio};

use super::json::{JsonParser, JsonVal};

pub fn run_bin(bin: &str, args: &[&str], stdin_bytes: Option<&[u8]>) -> Output {
    let mut cmd = Command::new(bin);
    cmd.args(args)
        .env_remove("IN")
        .env_remove("LEAN_PATH")
        .env_remove("LEAN_INIT_LIB");
    if stdin_bytes.is_some() {
        cmd.stdin(Stdio::piped());
    } else {
        cmd.stdin(Stdio::null());
    }
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = cmd.spawn().expect("spawn fast-lean-kernel");
    if let Some(bytes) = stdin_bytes {
        let mut stdin = child.stdin.take().expect("piped stdin");
        stdin.write_all(bytes).expect("write stdin");
    }
    child.wait_with_output().expect("wait fast-lean-kernel")
}

pub fn parse_first_run(out: &Output) -> (JsonVal, JsonVal) {
    let stdout = std::str::from_utf8(&out.stdout).expect("utf8 stdout");
    let root = JsonParser::parse(stdout).expect("valid json stdout");
    assert_eq!(
        root.get("kernel").and_then(JsonVal::as_str),
        Some("fast-lean-kernel")
    );
    let runs = root.get("runs").and_then(JsonVal::as_array).expect("runs");
    assert_eq!(runs.len(), 1);
    let run_stdout = JsonParser::parse(stdout).unwrap();
    let run = match run_stdout {
        JsonVal::Obj(entries) => entries
            .into_iter()
            .find(|(k, _)| k == "runs")
            .and_then(|(_, v)| match v {
                JsonVal::Arr(mut xs) => Some(xs.remove(0)),
                _ => None,
            })
            .unwrap(),
        _ => unreachable!(),
    };
    (root, run)
}
