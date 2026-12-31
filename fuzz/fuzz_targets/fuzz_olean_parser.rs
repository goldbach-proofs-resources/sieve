#![no_main]
// Note: `libfuzzer_sys::fuzz_target!` expands `#[export_name = "rust_fuzzer_test_input"]`,
// which triggers the `unsafe_code` lint; all tested workspace library crates (`flk-ir`,
// `flk-kernel`, `flk-builtins-audit`, `flk-frontend`) retain `#![forbid(unsafe_code)]`.

use flk_frontend::parse::olean::load_olean_into_arena;
use flk_ir::arena::intern::GlobalArena;
use flk_kernel::decl::topo_sort_olean_arena;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if data.len() > 512 * 1024 {
        return;
    }
    let mut arena = GlobalArena::new_uninterned();
    if load_olean_into_arena(data, &mut arena).is_ok() {
        let _ = topo_sort_olean_arena(&mut arena);
    }
});
