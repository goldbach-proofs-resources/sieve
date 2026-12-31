"""End-to-end unittest suite exercising `sieve_lean` against compiled `libflk_ffi`."""

from __future__ import annotations

import unittest

from sieve_lean import SieveError, SieveVerifier, VerifyStatus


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


if __name__ == "__main__":
    unittest.main()
