#![no_main]
#![forbid(unsafe_code)]

use flk_frontend::snapshot::decode_snapshot_bytes;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if data.len() > 1024 * 1024 {
        return;
    }
    let _ = decode_snapshot_bytes(data, 1);
});
