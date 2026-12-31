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
    search_roots = [
        Path.cwd(),
        here.parents[3] if len(here.parents) > 3 else here.parent,
    ]
    for root in search_roots:
        for profile in ("release", "release-fast", "debug"):
            for name in names:
                cand = root / "target" / profile / name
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


def _call_report_fn(
    invoke,
    *,
    code_cap: int = 128,
    detail_cap: int = 4096,
    axioms_cap: int = 16384,
) -> VerifyReport:
    rep = _FlkVerifyReport()
    code_buf = ctypes.create_string_buffer(code_cap)
    detail_buf = ctypes.create_string_buffer(detail_cap)
    axioms_buf = ctypes.create_string_buffer(axioms_cap)
    rc = invoke(
        ctypes.byref(rep),
        ctypes.cast(code_buf, ctypes.POINTER(ctypes.c_uint8)),
        code_cap,
        ctypes.cast(detail_buf, ctypes.POINTER(ctypes.c_uint8)),
        detail_cap,
        ctypes.cast(axioms_buf, ctypes.POINTER(ctypes.c_uint8)),
        axioms_cap,
    )
    axioms_raw = _decode_cstr(axioms_buf)
    axioms = tuple(line for line in axioms_raw.splitlines() if line) if axioms_raw else ()
    return VerifyReport(
        status=VerifyStatus(rc),
        total_decls=int(rep.total_decls),
        safe_checked=int(rep.safe_checked),
        used_axioms=axioms,
        err_code=_decode_cstr(code_buf),
        err_detail=_decode_cstr(detail_buf),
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
        if self._handle:
            self._ffi.lib.flk_session_free(self._handle)
            self._handle = None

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

    def finish(self) -> VerifyReport:
        if not self._handle:
            raise SieveError("SieveNdjsonStream is closed", VerifyStatus.INVALID_ARG)
        return _call_report_fn(
            lambda rep, cb, cl, db, dl, ab, al: self._ffi.lib.flk_ndjson_stream_finish(
                self._handle, rep, cb, cl, db, dl, ab, al
            )
        )

    def close(self) -> None:
        if self._handle:
            self._ffi.lib.flk_ndjson_stream_free(self._handle)
            self._handle = None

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
    ) -> VerifyReport:
        with self.ndjson_stream(
            strict_arena=strict_arena,
            verify_builtins=verify_builtins,
            threads=threads,
            max_bytes=max_bytes,
        ) as stream:
            for chunk in chunks:
                stream.push(chunk)
            return stream.finish()
