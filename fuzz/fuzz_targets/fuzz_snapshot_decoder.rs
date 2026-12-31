#![no_main]
// Note: `libfuzzer_sys::fuzz_target!` expands `#[export_name = "rust_fuzzer_test_input"]`,
// which triggers the `unsafe_code` lint; all tested workspace library crates (`flk-ir`,
// `flk-kernel`, `flk-builtins-audit`, `flk-frontend`) retain `#![forbid(unsafe_code)]`.

use flk_frontend::snapshot::decode_snapshot_bytes;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if data.len() > 1024 * 1024 {
        return;
    }
    let _ = decode_snapshot_bytes(data, 1);
});
