#![no_main]
// Note: `libfuzzer_sys::fuzz_target!` expands `#[export_name = "rust_fuzzer_test_input"]`,
// which triggers the `unsafe_code` lint; the shared engine in `tests/common/builtin_fuzzer.rs`
// and all workspace library crates (`flk-ir`, `flk-kernel`, `flk-builtins-audit`, `flk-frontend`)
// remain 100% `#![forbid(unsafe_code)]`.

#[path = "../../tests/common/builtin_fuzzer.rs"]
mod builtin_fuzzer;

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    builtin_fuzzer::fuzz_one_input(data);
});
