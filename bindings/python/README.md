# `sieve-lean` (Zero-Dependency Python `ctypes` Bindings)

Python bindings for `libflk_ffi` (`crates/flk-ffi`) using only the Python standard library (`ctypes`).

## Build the Native Library

```bash
cargo build --release -p flk-ffi
```

This produces `target/release/libflk_ffi.so` (Linux), `libflk_ffi.dylib` (macOS), or `flk_ffi.dll` (Windows).

## Usage

```python
from sieve_lean import SieveVerifier, VerifyStatus

v = SieveVerifier()  # or set SIEVE_FFI_LIB=/path/to/libflk_ffi.so
rep = v.verify_ndjson(ndjson_bytes, strict_arena=True, verify_builtins=True)
assert rep.status == VerifyStatus.ACCEPTED

with v.session_from_snapshot(snapshot_bytes, allow_lazy_v2=True, threads=4) as sess:
    overlay = sess.check_kproof(kproof_bytes, verify_builtins=True)
    print(overlay.status, overlay.used_axioms)
```

## Run Unit Tests

```bash
PYTHONPATH=bindings/python python3 -m unittest discover -s bindings/python/tests -v
```
