# `cargo-fuzz` Targets for Sieve

Standalone coverage-guided libFuzzer harnesses (kept in their own Cargo workspace so the root `Cargo.lock` stays minimal and free of fuzzer dependencies).

## Available Targets

| Target | Entrypoints Exercised |
|---|---|
| `fuzz_ndjson_direct` | `parse_ndjson_direct`, `DirectNdjsonStream`, `check_direct_program` |
| `fuzz_olean_parser` | `load_olean_into_arena`, `topo_sort_olean_arena` |
| `fuzz_kproof_parser` | `load_kproof_bytes`, `load_kproof_overlay_daemon_bytes` |
| `fuzz_snapshot_decoder` | `decode_snapshot_bytes` (`FLKSNAP\x01` & `FLKSNAP\x02` integrity + bounds) |

## Running Locally

```bash
cargo +nightly fuzz run fuzz_ndjson_direct -- -max_len=262144
cargo +nightly fuzz run fuzz_olean_parser -- -max_len=524288
cargo +nightly fuzz run fuzz_kproof_parser -- -max_len=262144
cargo +nightly fuzz run fuzz_snapshot_decoder -- -max_len=1048576
```
