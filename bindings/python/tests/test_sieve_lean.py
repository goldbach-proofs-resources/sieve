"""End-to-end unittest suite exercising `sieve_lean` against compiled `libflk_ffi`."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

from sieve_lean import SieveError, SieveVerifier, VerifyStatus, find_library_path
from sieve_lean import _ffi as ffi_mod


VALID_NDJSON = (
    '{"meta":{"format":{"version":"3.1.0"}}}\n'
    '{"in":1,"str":{"pre":0,"str":"P"}}\n'
    '{"in":2,"str":{"pre":0,"str":"axP"}}\n'
    '{"ie":0,"sort":0}\n'
    '{"ie":1,"const":{"name":1,"us":[]}}\n'
    '{"axiom":{"name":1,"levelParams":[],"type":0,"isUnsafe":false}}\n'
    '{"axiom":{"name":2,"levelParams":[],"type":1,"isUnsafe":false}}\n'
)

BAD_NDJSON = (
    '{"meta":{"format":{"version":"3.1.0"}}}\n'
    '{"in":1,"str":{"pre":0,"str":"Bad"}}\n'
    '{"ie":0,"sort":0}\n'
    '{"def":{"name":1,"levelParams":[],"type":0,"value":0,"hints":"opaque","safety":"safe","all":[1]}}\n'
)


def _put_var(buf: bytearray, v: int) -> None:
    while v >= 0x80:
        buf.append((v & 0x7F) | 0x80)
        v >>= 7
    buf.append(v)


def _build_kproof_theorem(base_prop: str, base_ax: str, thm_name: str, ill_typed: bool) -> bytes:
    names = bytearray()
    for seg in ("PyMod", base_prop, base_ax, thm_name):
        names.append(1)
        _put_var(names, 0)
        raw = seg.encode("utf-8")
        _put_var(names, len(raw))
        names.extend(raw)

    exprs = bytearray()
    exprs.append(2)
    _put_var(exprs, 2)
    _put_var(exprs, 0)
    exprs.append(2)
    _put_var(exprs, 3)
    _put_var(exprs, 0)
    exprs.append(1)
    _put_var(exprs, 0)

    consts = bytearray()
    consts.append(0)
    _put_var(consts, 4)
    _put_var(consts, 0)
    _put_var(consts, 0)
    _put_var(consts, 2 if ill_typed else 1)
    _put_var(consts, 1)
    _put_var(consts, 4)

    out = bytearray(b"KPRF\x01")
    _put_var(out, 5)
    out.extend(names)
    _put_var(out, 1)
    _put_var(out, 3)
    out.extend(exprs)
    _put_var(out, 1)
    _put_var(out, 0)
    _put_var(out, 1)
    out.extend(consts)
    return bytes(out)


class SieveLeanFfiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.verifier = SieveVerifier()

    def test_version_and_ndjson_verify(self) -> None:
        self.assertRegex(self.verifier.version(), r"^\d+\.\d+\.\d+")

        ok = self.verifier.verify_ndjson(VALID_NDJSON, strict_arena=True, verify_builtins=True)
        self.assertEqual(ok.status, VerifyStatus.ACCEPTED)
        self.assertTrue(ok.accepted)
        self.assertEqual(ok.total_decls, 2)
        self.assertEqual(ok.used_axioms, ("P", "axP"))

        bad = self.verifier.verify_ndjson(BAD_NDJSON, strict_arena=True)
        self.assertEqual(bad.status, VerifyStatus.REJECTED)
        self.assertFalse(bad.accepted)
        self.assertTrue(bad.err_code)

    def test_ndjson_streaming_chunks(self) -> None:
        chunks = [VALID_NDJSON[:37], VALID_NDJSON[37:120], VALID_NDJSON[120:]]
        rep = self.verifier.verify_ndjson_chunks(chunks, strict_arena=True, verify_builtins=True)
        self.assertEqual(rep.status, VerifyStatus.ACCEPTED)
        self.assertEqual(rep.used_axioms, ("P", "axP"))

    def test_stateful_session_kproof_overlay_and_rollback(self) -> None:
        good_kp = _build_kproof_theorem("P", "axP", "thm_py_ok", ill_typed=False)
        bad_kp = _build_kproof_theorem("P", "axP", "thm_py_ok", ill_typed=True)

        with self.verifier.session_from_ndjson(
            VALID_NDJSON, strict_arena=True, verify_builtins=True
        ) as sess:
            self.assertEqual(sess.base_decls, 2)

            r_ok = sess.check_kproof(good_kp, verify_builtins=True)
            self.assertEqual(r_ok.status, VerifyStatus.ACCEPTED, r_ok)
            self.assertEqual(r_ok.used_axioms, ("P", "axP"))
            self.assertEqual(sess.base_decls, 2)

            r_bad = sess.check_kproof(bad_kp, verify_builtins=True)
            self.assertEqual(r_bad.status, VerifyStatus.REJECTED)
            self.assertEqual(sess.base_decls, 2)

            r_ok2 = sess.check_kproof(good_kp, verify_builtins=True)
            self.assertEqual(r_ok2.status, VerifyStatus.ACCEPTED)

    def test_corrupt_snapshot_rejected(self) -> None:
        status, err = self.verifier.verify_snapshot(b"NOT_A_SNAPSHOT")
        self.assertEqual(status, VerifyStatus.REJECTED)
        self.assertTrue(err)
        with self.assertRaises(SieveError):
            self.verifier.session_from_snapshot(b"NOT_A_SNAPSHOT", allow_lazy_v2=True)

    def test_large_used_axioms_retries_and_never_truncates_sorry_ax(self) -> None:
        # Build >20 KiB of axiom names sorting BEFORE `sorryAx` so the default 16 KiB buffer
        # truncates on the first call, forcing automatic retry to recover `sorryAx`.
        lines = [
            '{"meta":{"format":{"version":"3.1.0"}}}',
            '{"ie":0,"sort":0}',
        ]
        n_benign = 600
        expected_names: list[str] = []
        for idx in range(1, n_benign + 1):
            name = f"BenignAxiomPaddingName_{idx:04d}_AABBCC"
            expected_names.append(name)
            lines.append(f'{{"in":{idx},"str":{{"pre":0,"str":"{name}"}}}}')
            lines.append(
                f'{{"axiom":{{"name":{idx},"levelParams":[],"type":0,"isUnsafe":false}}}}'
            )
        sorry_id = n_benign + 1
        lines.append(f'{{"in":{sorry_id},"str":{{"pre":0,"str":"sorryAx"}}}}')
        lines.append(
            f'{{"axiom":{{"name":{sorry_id},"levelParams":[],"type":0,"isUnsafe":false}}}}'
        )
        expected_names.append("sorryAx")
        expected_names.sort()
        big_ndjson = "\n".join(lines) + "\n"
        self.assertGreater(len("\n".join(expected_names)), 16384)

        # Re-entrant verify_ndjson must retry automatically and return every axiom incl. sorryAx.
        rep = self.verifier.verify_ndjson(big_ndjson, strict_arena=True)
        self.assertEqual(rep.status, VerifyStatus.ACCEPTED)
        self.assertEqual(rep.used_axioms, tuple(expected_names))
        self.assertIn("sorryAx", rep.used_axioms)

        # One-shot streaming finish() MUST fail-closed when axioms_cap is too small...
        with self.assertRaises(SieveError) as ctx:
            self.verifier.verify_ndjson_chunks(
                [big_ndjson], strict_arena=True, axioms_cap=16384
            )
        self.assertIn("truncated", str(ctx.exception))

        # ...and succeed cleanly when given an adequate axioms_cap.
        rep_stream = self.verifier.verify_ndjson_chunks(
            [big_ndjson], strict_arena=True, axioms_cap=65536
        )
        self.assertEqual(rep_stream.status, VerifyStatus.ACCEPTED)
        self.assertEqual(rep_stream.used_axioms, tuple(expected_names))

    def test_call_report_fn_retry_and_fail_closed_truncation_paths(self) -> None:
        # 1. Retry succeeds when second call receives larger buffer.
        calls: list[tuple[int, int, int]] = []
        payload = b"AxA\nAxB\nsorryAx"

        def invoke_once_truncated(rep_p, cb, cl, db, dl, ab, al):
            calls.append((cl, dl, al))
            rep = rep_p._obj
            rep.status = int(VerifyStatus.ACCEPTED)
            rep.total_decls = 3
            rep.safe_checked = 3
            rep.used_axioms_count = 3
            rep.err_code_len = 0
            rep.err_detail_len = 0
            rep.used_axioms_len = len(payload)
            n = min(len(payload), al - 1)
            ctypes.memmove(ab, payload, n)
            ab[n] = 0
            return int(VerifyStatus.ACCEPTED)

        rep = ffi_mod._call_report_fn(invoke_once_truncated, axioms_cap=8, allow_retry=True)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][2], 8)
        self.assertEqual(calls[1][2], len(payload) + 1)
        self.assertEqual(rep.used_axioms, ("AxA", "AxB", "sorryAx"))

        # 2. Exceeding maximum retry ceiling (16 MiB) fails closed without retrying.
        over_calls = 0

        def invoke_huge(rep_p, cb, cl, db, dl, ab, al):
            nonlocal over_calls
            over_calls += 1
            rep = rep_p._obj
            rep.status = int(VerifyStatus.ACCEPTED)
            rep.used_axioms_len = ffi_mod._MAX_AXIOMS_CAP + 10
            return int(VerifyStatus.ACCEPTED)

        with self.assertRaises(SieveError):
            ffi_mod._call_report_fn(invoke_huge, axioms_cap=64, allow_retry=True)
        self.assertEqual(over_calls, 1)

        # 3. Still truncated after retry fails closed.
        def invoke_always_growing(rep_p, cb, cl, db, dl, ab, al):
            rep = rep_p._obj
            rep.status = int(VerifyStatus.REJECTED)
            rep.err_detail_len = dl + 16
            return int(VerifyStatus.REJECTED)

        with self.assertRaises(SieveError):
            ffi_mod._call_report_fn(invoke_always_growing, detail_cap=32, allow_retry=True)

        # 4. Non-retryable error buffer truncation fails closed.
        with self.assertRaises(SieveError):
            ffi_mod._call_report_fn(invoke_always_growing, detail_cap=32, allow_retry=False)

    def test_negative_int_validation_and_double_close(self) -> None:
        with self.assertRaises(ValueError):
            self.verifier.verify_ndjson(VALID_NDJSON, threads=-1)
        with self.assertRaises(ValueError):
            self.verifier.verify_kproof(b"KPRF\x01", threads=-2)
        with self.assertRaises(ValueError):
            self.verifier.verify_snapshot(b"BAD", threads=-1)
        with self.assertRaises(ValueError):
            self.verifier.session_from_ndjson(VALID_NDJSON, threads=-1)
        with self.assertRaises(ValueError):
            self.verifier.session_from_snapshot(b"BAD", threads=-1)
        with self.assertRaises(ValueError):
            self.verifier.ndjson_stream(threads=-1)
        with self.assertRaises(ValueError):
            self.verifier.ndjson_stream(max_bytes=-1)
        with self.assertRaises(TypeError):
            self.verifier.verify_ndjson(VALID_NDJSON, threads=True)  # type: ignore[arg-type]

        sess = self.verifier.session_empty()
        with self.assertRaises(ValueError):
            sess.check_kproof(b"", threads=-1)
        sess.close()
        sess.close()  # double-close must be a safe no-op
        with self.assertRaises(SieveError):
            sess.check_kproof(b"")

        stream = self.verifier.ndjson_stream()
        with self.assertRaises(ValueError):
            stream.finish(axioms_cap=0)
        stream.close()
        stream.close()  # double-close must be a safe no-op
        with self.assertRaises(SieveError):
            stream.finish()

    def test_find_library_path_prefers_pkg_cargo_target_and_repo_over_cwd(self) -> None:
        lib_name = ffi_mod._default_lib_names()[0]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cwd_dir = root / "untrusted_cwd"
            repo_dir = root / "repo"
            pkg_dir = repo_dir / "bindings" / "python" / "sieve_lean"
            cargo_dir = root / "custom_cargo_target"

            cwd_lib = cwd_dir / "target" / "release" / lib_name
            repo_lib = repo_dir / "target" / "release" / lib_name
            cargo_lib = cargo_dir / "release" / lib_name
            pkg_lib = pkg_dir / lib_name

            for p in (cwd_lib, repo_lib, cargo_lib, pkg_lib):
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"stub")

            fake_file = str(pkg_dir / "_ffi.py")
            clean_env = {
                k: v
                for k, v in os.environ.items()
                if k not in ("SIEVE_FFI_LIB", "FLK_FFI_LIB", "CARGO_TARGET_DIR")
            }

            with mock.patch.object(ffi_mod, "__file__", fake_file), mock.patch.object(
                Path, "cwd", return_value=cwd_dir
            ):
                # 1. Package directory wins over CARGO_TARGET_DIR, repo root, and cwd.
                with mock.patch.dict(
                    os.environ, {**clean_env, "CARGO_TARGET_DIR": str(cargo_dir)}, clear=True
                ):
                    self.assertEqual(find_library_path(), pkg_lib)

                # 2. Without package lib, CARGO_TARGET_DIR wins over repo root and cwd.
                pkg_lib.unlink()
                with mock.patch.dict(
                    os.environ, {**clean_env, "CARGO_TARGET_DIR": str(cargo_dir)}, clear=True
                ):
                    self.assertEqual(find_library_path(), cargo_lib)

                # 3. Without CARGO_TARGET_DIR, repo root wins over untrusted cwd.
                with mock.patch.dict(os.environ, clean_env, clear=True):
                    self.assertEqual(find_library_path(), repo_lib)

                # 4. Only when all trusted locations lack the library does it fall back to cwd.
                repo_lib.unlink()
                with mock.patch.dict(os.environ, clean_env, clear=True):
                    self.assertEqual(find_library_path(), cwd_lib)

    def test_embedded_nul_and_newline_in_used_axioms_cannot_hide_sorryax(self) -> None:
        # Real end-to-end NDJSON with an embedded NUL axiom name sorting before "sorryAx":
        # decoding by exact byte length (not C-string NUL stop) must still surface "sorryAx".
        nul_ndjson = "\n".join([
            '{"meta":{"format":{"version":"3.1.0"}}}',
            '{"in":1,"str":{"pre":0,"str":"A\\u0000x"}}',
            '{"in":2,"str":{"pre":0,"str":"sorryAx"}}',
            '{"ie":0,"sort":0}',
            '{"axiom":{"name":1,"levelParams":[],"type":0,"isUnsafe":false}}',
            '{"axiom":{"name":2,"levelParams":[],"type":0,"isUnsafe":false}}',
        ]) + "\n"
        rep = self.verifier.verify_ndjson(nul_ndjson)
        self.assertEqual(rep.status, VerifyStatus.ACCEPTED)
        self.assertEqual(len(rep.used_axioms), 2)
        self.assertIn("sorryAx", rep.used_axioms)
        self.assertIn("A\x00x", rep.used_axioms)

        # An embedded newline inside an axiom name breaks '\n'-delimited framing and must fail closed.
        nl_ndjson = "\n".join([
            '{"meta":{"format":{"version":"3.1.0"}}}',
            '{"in":1,"str":{"pre":0,"str":"A\\nx"}}',
            '{"in":2,"str":{"pre":0,"str":"sorryAx"}}',
            '{"ie":0,"sort":0}',
            '{"axiom":{"name":1,"levelParams":[],"type":0,"isUnsafe":false}}',
            '{"axiom":{"name":2,"levelParams":[],"type":0,"isUnsafe":false}}',
        ]) + "\n"
        with self.assertRaises(SieveError):
            self.verifier.verify_ndjson(nl_ndjson)

        # Defensive framing check: count == 0 with non-zero length fails closed.
        def invoke_bad_count(rep_p, cb, cl, db, dl, ab, al):
            r = rep_p._obj
            r.status = int(VerifyStatus.ACCEPTED)
            r.used_axioms_count = 0
            r.used_axioms_len = 7
            ctypes.memmove(ab, b"sorryAx", 7)
            ab[7] = 0
            return int(VerifyStatus.ACCEPTED)

        with self.assertRaises(SieveError):
            ffi_mod._call_report_fn(invoke_bad_count)



if __name__ == "__main__":
    unittest.main()
