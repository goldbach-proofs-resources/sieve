#![no_main]
#![forbid(unsafe_code)]

use flk_frontend::parse::ndjson::{parse_ndjson_direct, DirectNdjsonStream};
use flk_kernel::{check_direct_program, decl::CheckConfig, CheckPolicy};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    // Cap input size per iteration to keep libFuzzer exec/s high and bound RSS.
    if data.len() > 256 * 1024 {
        return;
    }
    if let Ok(program) = parse_ndjson_direct(data, CheckPolicy::StrictArena) {
        let cfg = CheckConfig {
            num_threads: 1,
            policy: CheckPolicy::StrictArena,
            ..CheckConfig::default()
        };
        let _ = check_direct_program(&program, cfg);
    }

    // Also exercise chunked incremental streaming on the same bytes.
    let mut stream = DirectNdjsonStream::new(CheckPolicy::StrictArena, 256 * 1024);
    let mid = data.len() / 2;
    if stream.push(&data[..mid]).is_ok() && stream.push(&data[mid..]).is_ok() {
        let _ = stream.finish();
    }
});
