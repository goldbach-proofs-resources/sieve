#![no_main]
// Note: `libfuzzer_sys::fuzz_target!` expands `#[export_name = "rust_fuzzer_test_input"]`,
// which triggers the `unsafe_code` lint; all tested workspace library crates (`flk-ir`,
// `flk-kernel`, `flk-builtins-audit`, `flk-frontend`) retain `#![forbid(unsafe_code)]`.

use flk_frontend::parse::kproof::{load_kproof_bytes, load_kproof_overlay_daemon_bytes};
use flk_ir::arena::intern::GlobalArena;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if data.len() > 256 * 1024 {
        return;
    }
    let mut standalone = GlobalArena::new_uninterned();
    let _ = load_kproof_bytes(data, &mut standalone);

    let mut overlay = GlobalArena::new_uninterned();
    let mut roots = Vec::new();
    let _ = load_kproof_overlay_daemon_bytes(data, &mut overlay, &mut roots);
});
