"""Low-level and ergonomic ``ctypes`` bindings for ``crates/flk-ffi`` (``libflk_ffi``)."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from enum import IntEnum
import os
from pathlib import Path
import sys
from typing import Iterable, Optional, Union

BytesLike = Union[bytes, bytearray, memoryview, str]

_DEFAULT_CODE_CAP = 128
_DEFAULT_DETAIL_CAP = 4096
_DEFAULT_AXIOMS_CAP = 16384
_DEFAULT_STREAM_AXIOMS_CAP = 65536
_MAX_CODE_CAP = 64 * 1024
_MAX_DETAIL_CAP = 1 * 1024 * 1024
_MAX_AXIOMS_CAP = 16 * 1024 * 1024


def _validate_u32(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0 or value > 0xFFFFFFFF:
        raise ValueError(f"{name} must be in [0, 2^32 - 1], got {value}")
    return value


def _validate_u64(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0 or value > 0xFFFFFFFFFFFFFFFF:
        raise ValueError(f"{name} must be in [0, 2^64 - 1], got {value}")
    return value


def _validate_cap(name: str, value: int, max_value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}")
    if value > max_value:
        raise ValueError(f"{name} exceeds maximum cap ({max_value}), got {value}")
    return value


class VerifyStatus(IntEnum):
    ACCEPTED = 0
    REJECTED = 1
    DECLINED = 2
    INVALID_ARG = -1


class SieveError(RuntimeError):
    """Raised when session initialization or FFI invocation fails."""

    def __init__(self, message: str, status: VerifyStatus = VerifyStatus.REJECTED) -> None:
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class VerifyReport:
    status: VerifyStatus
    total_decls: int
    safe_checked: int
    used_axioms: tuple[str, ...]
    err_code: str
    err_detail: str

    @property
    def accepted(self) -> bool:
        return self.status == VerifyStatus.ACCEPTED


class _FlkVerifyReport(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_int32),
        ("total_decls", ctypes.c_uint64),
        ("safe_checked", ctypes.c_uint64),
        ("used_axioms_count", ctypes.c_uint64),
        ("err_code_len", ctypes.c_size_t),
        ("err_detail_len", ctypes.c_size_t),
        ("used_axioms_len", ctypes.c_size_t),
    ]


def _default_lib_names() -> tuple[str, ...]:
    if sys.platform == "darwin":
        return ("libflk_ffi.dylib",)
    if os.name == "nt":
        return ("flk_ffi.dll", "libflk_ffi.dll")
    return ("libflk_ffi.so",)


def find_library_path(explicit: Optional[Union[str, os.PathLike[str]]] = None) -> Path:
    """Locate the compiled ``libflk_ffi`` shared library."""
    if explicit is not None:
        p = Path(explicit)
        if p.is_file():
            return p
        raise FileNotFoundError(f"libflk_ffi not found at {p}")

    env_path = os.environ.get("SIEVE_FFI_LIB") or os.environ.get("FLK_FFI_LIB")
    if env_path:
        p = Path(env_path)
        if p.is_file():
            return p
        raise FileNotFoundError(f"SIEVE_FFI_LIB points to missing file: {p}")

    names = _default_lib_names()
    here = Path(__file__).resolve()
    pkg_dir = here.parent
    repo_root = here.parents[3] if len(here.parents) > 3 else pkg_dir

    # Search trusted locations (package dir, CARGO_TARGET_DIR, repo root) BEFORE Path.cwd()
    # to mitigate working-directory library hijacking.
    candidates: list[Path] = []
    for name in names:
        candidates.append(pkg_dir / name)

    cargo_target_dir = os.environ.get("CARGO_TARGET_DIR")
    if cargo_target_dir:
        target_base = Path(cargo_target_dir)
        for profile in ("release", "release-fast", "debug"):
            for name in names:
                candidates.append(target_base / profile / name)

    for root in (repo_root, Path.cwd()):
        for profile in ("release", "release-fast", "debug"):
            for name in names:
                candidates.append(root / "target" / profile / name)

    seen: set[Path] = set()
    for cand in candidates:
        if cand in seen:
            continue
        seen.add(cand)
        if cand.is_file():
            return cand

    raise FileNotFoundError(
        "could not locate compiled libflk_ffi shared library; build with "
        "`cargo build --release -p flk-ffi` or set SIEVE_FFI_LIB=/path/to/libflk_ffi.so"
    )


def _as_bytes(data: BytesLike) -> bytes:
    if isinstance(data, bytes):
        return data
    if isinstance(data, str):
        return data.encode("utf-8")
    return bytes(data)


def _buf_ptr(buf: bytes) -> ctypes.POINTER(ctypes.c_uint8):
    if not buf:
        return ctypes.POINTER(ctypes.c_uint8)()
    return ctypes.cast(ctypes.c_char_p(buf), ctypes.POINTER(ctypes.c_uint8))


def _decode_cstr(buf: ctypes.Array[ctypes.c_char]) -> str:
    raw = buf.value
    return raw.decode("utf-8", errors="replace")


def _decode_exact_bytes(buf: ctypes.Array[ctypes.c_char], length: int) -> str:
    if length <= 0:
        return ""
    return buf.raw[:length].decode("utf-8", errors="replace")


class _FfiLib:
    def __init__(self, path: Path) -> None:
        self.path = path
        lib = ctypes.CDLL(str(path))
        self.lib = lib

        u8_ptr = ctypes.POINTER(ctypes.c_uint8)
        rep_ptr = ctypes.POINTER(_FlkVerifyReport)
        void_p = ctypes.c_void_p

        lib.flk_version.argtypes = []
        lib.flk_version.restype = ctypes.c_char_p

        lib.flk_verify_ndjson_report.argtypes = [
            u8_ptr, ctypes.c_size_t, ctypes.c_bool, ctypes.c_bool, ctypes.c_uint32,
            rep_ptr, u8_ptr, ctypes.c_size_t, u8_ptr, ctypes.c_size_t, u8_ptr, ctypes.c_size_t,
        ]
        lib.flk_verify_ndjson_report.restype = ctypes.c_int32

        lib.flk_verify_kproof_report.argtypes = [
            u8_ptr, ctypes.c_size_t, ctypes.c_bool, ctypes.c_uint32,
            rep_ptr, u8_ptr, ctypes.c_size_t, u8_ptr, ctypes.c_size_t, u8_ptr, ctypes.c_size_t,
        ]
        lib.flk_verify_kproof_report.restype = ctypes.c_int32

        lib.flk_verify_snapshot.argtypes = [
            u8_ptr, ctypes.c_size_t, ctypes.c_uint32, u8_ptr, ctypes.c_size_t,
        ]
        lib.flk_verify_snapshot.restype = ctypes.c_int32

        lib.flk_session_new_empty.argtypes = [ctypes.c_bool]
        lib.flk_session_new_empty.restype = void_p

        lib.flk_session_from_snapshot_ex.argtypes = [
            u8_ptr, ctypes.c_size_t, ctypes.c_bool, ctypes.c_uint32, u8_ptr, ctypes.c_size_t,
        ]
        lib.flk_session_from_snapshot_ex.restype = void_p

        lib.flk_session_from_ndjson_base.argtypes = [
            u8_ptr, ctypes.c_size_t, ctypes.c_bool, ctypes.c_bool, ctypes.c_uint32,
            u8_ptr, ctypes.c_size_t,
        ]
        lib.flk_session_from_ndjson_base.restype = void_p

        lib.flk_session_base_decls.argtypes = [void_p]
        lib.flk_session_base_decls.restype = ctypes.c_uint64

        lib.flk_session_check_kproof.argtypes = [
            void_p, u8_ptr, ctypes.c_size_t, ctypes.c_bool, ctypes.c_uint32,
            rep_ptr, u8_ptr, ctypes.c_size_t, u8_ptr, ctypes.c_size_t, u8_ptr, ctypes.c_size_t,
        ]
        lib.flk_session_check_kproof.restype = ctypes.c_int32

        lib.flk_session_free.argtypes = [void_p]
        lib.flk_session_free.restype = None

        lib.flk_ndjson_stream_new.argtypes = [
            ctypes.c_bool, ctypes.c_bool, ctypes.c_uint32, ctypes.c_uint64,
        ]
        lib.flk_ndjson_stream_new.restype = void_p

        lib.flk_ndjson_stream_push.argtypes = [
            void_p, u8_ptr, ctypes.c_size_t, u8_ptr, ctypes.c_size_t,
        ]
        lib.flk_ndjson_stream_push.restype = ctypes.c_int32

        lib.flk_ndjson_stream_finish.argtypes = [
            void_p, rep_ptr, u8_ptr, ctypes.c_size_t, u8_ptr, ctypes.c_size_t,
            u8_ptr, ctypes.c_size_t,
        ]
        lib.flk_ndjson_stream_finish.restype = ctypes.c_int32

        lib.flk_ndjson_stream_free.argtypes = [void_p]
        lib.flk_ndjson_stream_free.restype = None


def _truncated_buffers(
    rep: _FlkVerifyReport, code_cap: int, detail_cap: int, axioms_cap: int
) -> list[tuple[str, int, int]]:
    truncated: list[tuple[str, int, int]] = []
    if int(rep.err_code_len) >= code_cap:
        truncated.append(("err_code", int(rep.err_code_len), code_cap))
    if int(rep.err_detail_len) >= detail_cap:
        truncated.append(("err_detail", int(rep.err_detail_len), detail_cap))
    if int(rep.used_axioms_len) >= axioms_cap:
        truncated.append(("used_axioms", int(rep.used_axioms_len), axioms_cap))
    return truncated


def _call_report_fn(
    invoke,
    *,
    code_cap: int = _DEFAULT_CODE_CAP,
    detail_cap: int = _DEFAULT_DETAIL_CAP,
    axioms_cap: int = _DEFAULT_AXIOMS_CAP,
    allow_retry: bool = True,
) -> VerifyReport:
    code_cap = _validate_cap("err_code_cap", code_cap, _MAX_CODE_CAP)
    detail_cap = _validate_cap("err_detail_cap", detail_cap, _MAX_DETAIL_CAP)
    axioms_cap = _validate_cap("axioms_cap", axioms_cap, _MAX_AXIOMS_CAP)

    def _run(c_cap: int, d_cap: int, a_cap: int):
        rep = _FlkVerifyReport()
        code_buf = ctypes.create_string_buffer(c_cap)
        detail_buf = ctypes.create_string_buffer(d_cap)
        axioms_buf = ctypes.create_string_buffer(a_cap)
        rc = invoke(
            ctypes.byref(rep),
            ctypes.cast(code_buf, ctypes.POINTER(ctypes.c_uint8)),
            c_cap,
            ctypes.cast(detail_buf, ctypes.POINTER(ctypes.c_uint8)),
            d_cap,
            ctypes.cast(axioms_buf, ctypes.POINTER(ctypes.c_uint8)),
            a_cap,
        )
        return rc, rep, code_buf, detail_buf, axioms_buf

    rc, rep, code_buf, detail_buf, axioms_buf = _run(code_cap, detail_cap, axioms_cap)
    truncated = _truncated_buffers(rep, code_cap, detail_cap, axioms_cap)
    if truncated:
        if not allow_retry:
            summary = ", ".join(
                f"{name} (reported={reported} >= cap={cap})"
                for name, reported, cap in truncated
            )
            raise SieveError(
                f"FFI report output truncated (fail-closed): {summary}; "
                "pass a larger axioms_cap / err_code_cap / err_detail_cap to finish()",
                VerifyStatus.REJECTED,
            )
        next_code_cap = max(code_cap, int(rep.err_code_len) + 1)
        next_detail_cap = max(detail_cap, int(rep.err_detail_len) + 1)
        next_axioms_cap = max(axioms_cap, int(rep.used_axioms_len) + 1)
        if (
            next_code_cap > _MAX_CODE_CAP
            or next_detail_cap > _MAX_DETAIL_CAP
            or next_axioms_cap > _MAX_AXIOMS_CAP
        ):
            summary = ", ".join(
                f"{name} (reported={reported} >= cap={cap})"
                for name, reported, cap in truncated
            )
            raise SieveError(
                f"FFI report output exceeds maximum retry ceiling (fail-closed): {summary}",
                VerifyStatus.REJECTED,
            )
        rc, rep, code_buf, detail_buf, axioms_buf = _run(
            next_code_cap, next_detail_cap, next_axioms_cap
        )
        still_truncated = _truncated_buffers(
            rep, next_code_cap, next_detail_cap, next_axioms_cap
        )
        if still_truncated:
            summary = ", ".join(
                f"{name} (reported={reported} >= cap={cap})"
                for name, reported, cap in still_truncated
            )
            raise SieveError(
                f"FFI report output still truncated after retry (fail-closed): {summary}",
                VerifyStatus.REJECTED,
            )

    axioms_len = int(rep.used_axioms_len)
    axioms_count = int(rep.used_axioms_count)
    axioms_raw = _decode_exact_bytes(axioms_buf, axioms_len)
    if axioms_count == 0:
        if axioms_len != 0:
            raise SieveError(
                f"FFI report axiom framing mismatch (fail-closed): "
                f"used_axioms_count=0 but used_axioms_len={axioms_len}",
                VerifyStatus.REJECTED,
            )
        axioms: tuple[str, ...] = ()
    else:
        axioms = tuple(axioms_raw.split("\n"))
        if len(axioms) != axioms_count:
            raise SieveError(
                f"FFI report axiom framing mismatch (fail-closed): "
                f"decoded {len(axioms)} entries != used_axioms_count={axioms_count}",
                VerifyStatus.REJECTED,
            )
    return VerifyReport(
        status=VerifyStatus(rc),
        total_decls=int(rep.total_decls),
        safe_checked=int(rep.safe_checked),
        used_axioms=axioms,
        err_code=_decode_exact_bytes(code_buf, int(rep.err_code_len)),
        err_detail=_decode_exact_bytes(detail_buf, int(rep.err_detail_len)),
    )


class SieveSession:
    """Stateful pre-verified base environment with O(delta) `.kproof` checking and rollback."""

    def __init__(self, ffi: _FfiLib, handle: int) -> None:
        self._ffi = ffi
        self._handle: Optional[int] = handle

    @property
    def base_decls(self) -> int:
        if not self._handle:
            return 0
        return int(self._ffi.lib.flk_session_base_decls(self._handle))

    def check_kproof(
        self,
        kproof_bytes: BytesLike,
        *,
        verify_builtins: bool = False,
        threads: int = 1,
    ) -> VerifyReport:
        if not self._handle:
            raise SieveError("SieveSession is closed", VerifyStatus.INVALID_ARG)
        threads = _validate_u32("threads", threads)
        raw = _as_bytes(kproof_bytes)
        return _call_report_fn(
            lambda rep, cb, cl, db, dl, ab, al: self._ffi.lib.flk_session_check_kproof(
                self._handle,
                _buf_ptr(raw),
                len(raw),
                verify_builtins,
                threads,
                rep,
                cb,
                cl,
                db,
                dl,
                ab,
                al,
            )
        )

    def close(self) -> None:
        handle = getattr(self, "_handle", None)
        if handle:
            self._handle = None
            self._ffi.lib.flk_session_free(handle)

    def __enter__(self) -> SieveSession:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


class SieveNdjsonStream:
    """Incremental push-based NDJSON stream lowering chunks directly into DirectProgram."""

    def __init__(self, ffi: _FfiLib, handle: int) -> None:
        self._ffi = ffi
        self._handle: Optional[int] = handle

    def push(self, chunk: BytesLike) -> VerifyStatus:
        if not self._handle:
            raise SieveError("SieveNdjsonStream is closed", VerifyStatus.INVALID_ARG)
        raw = _as_bytes(chunk)
        err_buf = ctypes.create_string_buffer(2048)
        rc = self._ffi.lib.flk_ndjson_stream_push(
            self._handle,
            _buf_ptr(raw),
            len(raw),
            ctypes.cast(err_buf, ctypes.POINTER(ctypes.c_uint8)),
            len(err_buf),
        )
        status = VerifyStatus(rc)
        if status != VerifyStatus.ACCEPTED:
            raise SieveError(_decode_cstr(err_buf) or f"stream push failed ({status.name})", status)
        return status

    def finish(
        self,
        *,
        axioms_cap: int = _DEFAULT_STREAM_AXIOMS_CAP,
        err_code_cap: int = _DEFAULT_CODE_CAP,
        err_detail_cap: int = _DEFAULT_DETAIL_CAP,
    ) -> VerifyReport:
        """Finalize and verify the stream (one-shot).

        Raises ``SieveError`` (fail-closed) if the reported ``used_axioms`` or error buffers
        would be truncated by ``axioms_cap`` / ``err_code_cap`` / ``err_detail_cap``.
        """
        if not self._handle:
            raise SieveError("SieveNdjsonStream is closed", VerifyStatus.INVALID_ARG)
        return _call_report_fn(
            lambda rep, cb, cl, db, dl, ab, al: self._ffi.lib.flk_ndjson_stream_finish(
                self._handle, rep, cb, cl, db, dl, ab, al
            ),
            code_cap=err_code_cap,
            detail_cap=err_detail_cap,
            axioms_cap=axioms_cap,
            allow_retry=False,
        )

    def close(self) -> None:
        handle = getattr(self, "_handle", None)
        if handle:
            self._handle = None
            self._ffi.lib.flk_ndjson_stream_free(handle)

    def __enter__(self) -> SieveNdjsonStream:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


class SieveVerifier:
    """High-level Python entrypoint wrapping `libflk_ffi`."""

    def __init__(self, library_path: Optional[Union[str, os.PathLike[str]]] = None) -> None:
        self._ffi = _FfiLib(find_library_path(library_path))

    @property
    def library_path(self) -> Path:
        return self._ffi.path

    def version(self) -> str:
        raw = self._ffi.lib.flk_version()
        return raw.decode("utf-8") if raw else ""

    def verify_ndjson(
        self,
        data: BytesLike,
        *,
        strict_arena: bool = True,
        verify_builtins: bool = False,
        threads: int = 1,
    ) -> VerifyReport:
        threads = _validate_u32("threads", threads)
        raw = _as_bytes(data)
        return _call_report_fn(
            lambda rep, cb, cl, db, dl, ab, al: self._ffi.lib.flk_verify_ndjson_report(
                _buf_ptr(raw),
                len(raw),
                strict_arena,
                verify_builtins,
                threads,
                rep,
                cb,
                cl,
                db,
                dl,
                ab,
                al,
            )
        )

    def verify_kproof(
        self,
        data: BytesLike,
        *,
        verify_builtins: bool = False,
        threads: int = 1,
    ) -> VerifyReport:
        threads = _validate_u32("threads", threads)
        raw = _as_bytes(data)
        return _call_report_fn(
            lambda rep, cb, cl, db, dl, ab, al: self._ffi.lib.flk_verify_kproof_report(
                _buf_ptr(raw),
                len(raw),
                verify_builtins,
                threads,
                rep,
                cb,
                cl,
                db,
                dl,
                ab,
                al,
            )
        )

    def verify_snapshot(self, data: BytesLike, *, threads: int = 1) -> tuple[VerifyStatus, str]:
        """Verify keyless SHA-256 integrity and structural bounds of an ``FLKSNAP`` v1/v2 buffer.

        Note: this checks structural integrity only; it does NOT re-typecheck declarations and
        does NOT provide cryptographic authentication of snapshot origin.
        """
        threads = _validate_u32("threads", threads)
        raw = _as_bytes(data)
        err_buf = ctypes.create_string_buffer(2048)
        rc = self._ffi.lib.flk_verify_snapshot(
            _buf_ptr(raw),
            len(raw),
            threads,
            ctypes.cast(err_buf, ctypes.POINTER(ctypes.c_uint8)),
            len(err_buf),
        )
        return VerifyStatus(rc), _decode_cstr(err_buf)

    def session_empty(self, *, strict_arena: bool = True) -> SieveSession:
        handle = self._ffi.lib.flk_session_new_empty(strict_arena)
        if not handle:
            raise SieveError("flk_session_new_empty returned NULL")
        return SieveSession(self._ffi, handle)

    def session_from_ndjson(
        self,
        data: BytesLike,
        *,
        strict_arena: bool = True,
        verify_builtins: bool = False,
        threads: int = 1,
    ) -> SieveSession:
        threads = _validate_u32("threads", threads)
        raw = _as_bytes(data)
        err_buf = ctypes.create_string_buffer(2048)
        handle = self._ffi.lib.flk_session_from_ndjson_base(
            _buf_ptr(raw),
            len(raw),
            strict_arena,
            verify_builtins,
            threads,
            ctypes.cast(err_buf, ctypes.POINTER(ctypes.c_uint8)),
            len(err_buf),
        )
        if not handle:
            raise SieveError(_decode_cstr(err_buf) or "session_from_ndjson failed")
        return SieveSession(self._ffi, handle)

    def session_from_snapshot(
        self,
        data: BytesLike,
        *,
        allow_lazy_v2: bool = False,
        threads: int = 1,
    ) -> SieveSession:
        """Restore a stateful session from a trusted, pre-verified ``FLKSNAP`` v1/v2 payload.

        Trust boundary: ``.flksnap`` snapshots are unsigned (keyless SHA-256 integrity only) and
        base declarations are NOT re-typechecked on load. Pass ONLY trusted, externally
        authenticated snapshots produced by a trusted verifier—never untrusted user input
        (especially when ``allow_lazy_v2=True``).
        """
        threads = _validate_u32("threads", threads)
        raw = _as_bytes(data)
        err_buf = ctypes.create_string_buffer(2048)
        handle = self._ffi.lib.flk_session_from_snapshot_ex(
            _buf_ptr(raw),
            len(raw),
            allow_lazy_v2,
            threads,
            ctypes.cast(err_buf, ctypes.POINTER(ctypes.c_uint8)),
            len(err_buf),
        )
        if not handle:
            raise SieveError(_decode_cstr(err_buf) or "session_from_snapshot failed")
        return SieveSession(self._ffi, handle)

    def ndjson_stream(
        self,
        *,
        strict_arena: bool = True,
        verify_builtins: bool = False,
        threads: int = 1,
        max_bytes: int = 0,
    ) -> SieveNdjsonStream:
        threads = _validate_u32("threads", threads)
        max_bytes = _validate_u64("max_bytes", max_bytes)
        handle = self._ffi.lib.flk_ndjson_stream_new(
            strict_arena, verify_builtins, threads, max_bytes
        )
        if not handle:
            raise SieveError("flk_ndjson_stream_new returned NULL")
        return SieveNdjsonStream(self._ffi, handle)

    def verify_ndjson_chunks(
        self,
        chunks: Iterable[BytesLike],
        *,
        strict_arena: bool = True,
        verify_builtins: bool = False,
        threads: int = 1,
        max_bytes: int = 0,
        axioms_cap: int = _DEFAULT_STREAM_AXIOMS_CAP,
        err_code_cap: int = _DEFAULT_CODE_CAP,
        err_detail_cap: int = _DEFAULT_DETAIL_CAP,
    ) -> VerifyReport:
        with self.ndjson_stream(
            strict_arena=strict_arena,
            verify_builtins=verify_builtins,
            threads=threads,
            max_bytes=max_bytes,
        ) as stream:
            for chunk in chunks:
                stream.push(chunk)
            return stream.finish(
                axioms_cap=axioms_cap,
                err_code_cap=err_code_cap,
                err_detail_cap=err_detail_cap,
            )
