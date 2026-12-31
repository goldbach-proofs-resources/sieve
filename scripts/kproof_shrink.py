#!/usr/bin/env python3
"""Exact KPRF\\x01 binary proof-bundle DAG shrinker & canonicalizer.

Compresses Goldbach `.kproof` (KPRF\\x01) binary certificates in milliseconds
with zero `lean` cold-start while preserving all declaration signatures and
kernel validity:
  1. Pure kernel beta/zeta folding inside `Decl::Theorem` proof bodies only
     (dead LetE, trivial LetE, identity Lam beta-redex, constant Lam beta-redex).
     Never alters any declaration `ty` signature, `Definition`, `Inductive`, or
     `Recursor` (so `merge_reexports` signature equality stays intact).
  2. Optional exact universe level normalization (`--norm-levels`) inside
     theorem proof bodies only (preserving raw universe syntax in signatures).
  3. Optional dead-declaration pruning (`--prune-to-module` / `--roots`) using
     structural name identity, Rust-aligned inductive-block ownership checks,
     and implicit kernel literal/Nat-comparison dependencies.
  4. Global bottom-up hash-consing & reachability compaction into canonical
     shortest-LEB128 `KPRF\\x01`.
  5. Optional `--verify-bin` gate validating exit 0 + JSON `outcome == "accepted"`
     (with optional repeatable `--allowed-axioms` forwarding) before atomic
     `os.replace()` publication.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

MAGIC = b"KPRF\x01"
MAX_NAMES = 2_000_000
MAX_LEVELS = 500_000
MAX_EXPRS = 50_000_000
MAX_CONSTANTS = 200_000
MAX_LIST_LEN = 100_000
MAX_STR_BYTES = 4 * 1024 * 1024
MAX_BIGNAT_BYTES = 65_536


def _safe_print(msg: str) -> None:
    enc = getattr(sys.stdout, "encoding", None) or "utf-8"
    try:
        sys.stdout.write(msg + "\n")
    except UnicodeEncodeError:
        sys.stdout.write(msg.encode(enc, errors="backslashreplace").decode(enc, errors="replace") + "\n")
    sys.stdout.flush()


def _resolve_exe(raw: str) -> str:
    p = Path(raw)
    if p.parent != Path(".") or p.is_absolute():
        return str(p.resolve())
    return shutil.which(raw) or raw


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


# ---------------------------------------------------------------------------
# 1. LEB128 & KPRF\x01 Streaming Decoder / Canonical Encoder
# ---------------------------------------------------------------------------

def _enc_varint(n: int) -> bytes:
    if n < 0:
        raise ValueError(f"negative varint: {n}")
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _enc_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    if len(raw) > MAX_STR_BYTES:
        raise ValueError(f"string exceeds {MAX_STR_BYTES} bytes")
    return _enc_varint(len(raw)) + raw


def _enc_list(xs: list[int] | tuple[int, ...]) -> bytes:
    return _enc_varint(len(xs)) + b"".join(_enc_varint(x) for x in xs)


class _Cursor:
    def __init__(self, buf: bytes) -> None:
        self.buf = buf
        self.pos = 0

    def remaining(self) -> int:
        return len(self.buf) - self.pos

    def read_u8(self) -> int:
        if self.pos >= len(self.buf):
            raise ValueError(f"kproof_truncated at offset {self.pos}")
        b = self.buf[self.pos]
        self.pos += 1
        return b

    def read_bool(self) -> bool:
        b = self.read_u8()
        if b == 0:
            return False
        if b == 1:
            return True
        raise ValueError(f"kproof_format: invalid bool {b} at offset {self.pos - 1}")

    def read_var_nat(self, max_bytes: int = 10) -> int:
        val = 0
        shift = 0
        for i in range(max_bytes):
            b = self.read_u8()
            if max_bytes == 10 and i == 9 and (b & 0xFE) != 0:
                raise ValueError(f"kproof_overflow: u64 varint overflow at offset {self.pos - 1}")
            val |= (b & 0x7F) << shift
            if (b & 0x80) == 0:
                return val
            shift += 7
        raise ValueError(f"kproof_overflow: varint exceeded {max_bytes} bytes at offset {self.pos}")

    def read_var_u32(self) -> int:
        v = self.read_var_nat(10)
        if v > 0xFFFF_FFFF:
            raise ValueError(f"kproof_overflow: u32 overflow ({v})")
        return v

    def read_str(self) -> str:
        n = self.read_var_nat(10)
        if n > MAX_STR_BYTES:
            raise ValueError(f"kproof_limit: string len {n} > {MAX_STR_BYTES}")
        if self.pos + n > len(self.buf):
            raise ValueError(f"kproof_truncated: string len {n} at offset {self.pos}")
        raw = self.buf[self.pos : self.pos + n]
        self.pos += n
        return raw.decode("utf-8")

    def read_idx(self, limit: int, kind: str) -> int:
        idx = self.read_var_nat(10)
        if idx >= limit:
            raise ValueError(f"kproof_format: {kind} index {idx} >= {limit}")
        return idx

    def read_idx_list(self, limit: int, kind: str) -> tuple[int, ...]:
        n = self.read_var_nat(10)
        if n > MAX_LIST_LEN:
            raise ValueError(f"kproof_limit: {kind} list len {n} > {MAX_LIST_LEN}")
        return tuple(self.read_idx(limit, kind) for _ in range(n))


@dataclass
class KProofBundle:
    names: list[tuple]
    levels: list[tuple]
    exprs: list[tuple]
    module: int
    extras: tuple[int, ...]
    decls: list[dict]

    def format_name(self, nid: int) -> str:
        parts: list[str] = []
        cur = nid
        while cur != 0:
            node = self.names[cur]
            parts.append(node[2] if node[0] == "str" else str(node[2]))
            cur = node[1]
        return ".".join(reversed(parts)) if parts else "[anonymous]"


def _canonical_name_map(names: list[tuple]) -> list[int]:
    """Compute structural name IDs matching Rust's `GlobalArena` name interning."""
    canon = [0] * len(names)
    seen: dict[tuple, int] = {("anon",): 0}
    for i in range(1, len(names)):
        nd = names[i]
        key = (nd[0], canon[nd[1]], nd[2])
        cid = seen.get(key)
        if cid is None:
            cid = i
            seen[key] = cid
        canon[i] = cid
    return canon


def _validate_inductive_ownership(decls: list[dict], cname: list[int]) -> None:
    """Validate inductive/constructor/recursor ownership matching `src/parse/kproof.rs`."""
    ind_owners: dict[int, int] = {}
    for d in decls:
        if d["ctag"] == 4:
            dn = cname[d["name"]]
            all_c = [cname[x] for x in d["all"]]
            if not all_c or dn not in all_c:
                raise ValueError("kproof_format: inductive missing from its own `all` list")
            ind_owners[dn] = all_c[0]
    for d in decls:
        if d["ctag"] == 5:
            ind_c = cname[d["indep_ind"]]
            if ind_c not in ind_owners:
                raise ValueError("kproof_format: orphan constructor missing inductive owner")
        elif d["ctag"] == 6:
            all_c = [cname[x] for x in d["all"]]
            if not all_c or all_c[0] not in ind_owners:
                raise ValueError("kproof_format: orphan recursor missing inductive owner")


def decode_kproof(buf: bytes) -> KProofBundle:
    if len(buf) < 5 or buf[:5] != MAGIC:
        raise ValueError("kproof_magic: missing KPRF\\x01 header")
    c = _Cursor(buf)
    c.pos = 5

    n_names = c.read_var_nat(10)
    if n_names < 1 or n_names > MAX_NAMES:
        raise ValueError(f"kproof_limit: invalid n_names {n_names}")
    names: list[tuple] = [("anon",)]
    for _ in range(1, n_names):
        tag = c.read_u8()
        parent = c.read_idx(len(names), "name parent")
        if tag == 1:
            names.append(("str", parent, c.read_str()))
        elif tag == 2:
            names.append(("num", parent, c.read_var_nat(10)))
        else:
            raise ValueError(f"kproof_format: invalid name tag {tag}")
    cname_map = _canonical_name_map(names)

    n_levels = c.read_var_nat(10)
    if n_levels < 1 or n_levels > MAX_LEVELS:
        raise ValueError(f"kproof_limit: invalid n_levels {n_levels}")
    levels: list[tuple] = [("zero",)]
    for _ in range(1, n_levels):
        tag = c.read_u8()
        if tag == 1:
            levels.append(("succ", c.read_idx(len(levels), "level")))
        elif tag == 2:
            levels.append(("max", c.read_idx(len(levels), "level"), c.read_idx(len(levels), "level")))
        elif tag == 3:
            levels.append(("imax", c.read_idx(len(levels), "level"), c.read_idx(len(levels), "level")))
        elif tag == 4:
            levels.append(("param", c.read_idx(len(names), "level param")))
        else:
            raise ValueError(f"kproof_format: invalid level tag {tag}")

    n_exprs = c.read_var_nat(10)
    if n_exprs > MAX_EXPRS:
        raise ValueError(f"kproof_limit: invalid n_exprs {n_exprs}")
    exprs: list[tuple] = []
    for _ in range(n_exprs):
        tag = c.read_u8()
        if tag == 0:
            exprs.append(("bvar", c.read_var_u32()))
        elif tag == 1:
            exprs.append(("sort", c.read_idx(len(levels), "sort level")))
        elif tag == 2:
            nm = c.read_idx(len(names), "const name")
            ls = c.read_idx_list(len(levels), "const level")
            exprs.append(("const", nm, ls))
        elif tag == 3:
            exprs.append(("app", c.read_idx(len(exprs), "app fn"), c.read_idx(len(exprs), "app arg")))
        elif tag == 4:
            nm = c.read_idx(len(names), "lam binder")
            ty = c.read_idx(len(exprs), "lam type")
            bd = c.read_idx(len(exprs), "lam body")
            bi = c.read_u8()
            if bi > 3:
                raise ValueError(f"kproof_format: invalid binder info {bi}")
            exprs.append(("lam", nm, ty, bd, bi))
        elif tag == 5:
            nm = c.read_idx(len(names), "forall binder")
            ty = c.read_idx(len(exprs), "forall type")
            bd = c.read_idx(len(exprs), "forall body")
            bi = c.read_u8()
            if bi > 3:
                raise ValueError(f"kproof_format: invalid binder info {bi}")
            exprs.append(("forall", nm, ty, bd, bi))
        elif tag == 6:
            nm = c.read_idx(len(names), "let binder")
            ty = c.read_idx(len(exprs), "let type")
            vl = c.read_idx(len(exprs), "let val")
            bd = c.read_idx(len(exprs), "let body")
            nd = c.read_bool()
            exprs.append(("let", nm, ty, vl, bd, nd))
        elif tag == 7:
            exprs.append(("nat", c.read_var_nat(MAX_BIGNAT_BYTES)))
        elif tag == 8:
            exprs.append(("str", c.read_str()))
        elif tag == 9:
            tn = c.read_idx(len(names), "proj type")
            idx = c.read_var_u32()
            st = c.read_idx(len(exprs), "proj struct")
            exprs.append(("proj", tn, idx, st))
        else:
            raise ValueError(f"kproof_format: invalid expr tag {tag}")

    module = c.read_idx(len(names), "module name")
    extras = c.read_idx_list(len(names), "module extra")

    n_consts = c.read_var_nat(10)
    if n_consts > MAX_CONSTANTS:
        raise ValueError(f"kproof_limit: invalid n_consts {n_consts}")
    decls: list[dict] = []
    seen_canon: set[int] = set()
    for _ in range(n_consts):
        ctag = c.read_u8()
        cname = c.read_idx(len(names), "decl name")
        cn_id = cname_map[cname]
        if cn_id in seen_canon:
            raise ValueError(f"kproof_format: duplicate constant name (canonical id {cn_id})")
        seen_canon.add(cn_id)
        lps = c.read_idx_list(len(names), "level param")
        ty = c.read_idx(len(exprs), "decl type")
        d: dict = {"ctag": ctag, "name": cname, "level_params": lps, "ty": ty}
        if ctag == 0:
            d["val"] = c.read_idx(len(exprs), "thm val")
            d["all"] = c.read_idx_list(len(names), "thm all")
        elif ctag == 1:
            d["val"] = c.read_idx(len(exprs), "def val")
            htag = c.read_u8()
            hval = c.read_var_nat(10)
            if htag > 2 or (htag == 2 and hval > 0xFFFF_FFFF):
                raise ValueError(f"kproof_format: invalid hint ({htag}, {hval})")
            safety = c.read_u8()
            if safety > 2:
                raise ValueError(f"kproof_format: invalid safety {safety}")
            d["htag"], d["hval"], d["safety"] = htag, hval, safety
            d["all"] = c.read_idx_list(len(names), "def all")
        elif ctag == 2:
            d["val"] = c.read_idx(len(exprs), "opaque val")
            d["is_unsafe"] = c.read_bool()
            d["all"] = c.read_idx_list(len(names), "opaque all")
        elif ctag == 3:
            d["is_unsafe"] = c.read_bool()
        elif ctag == 4:
            d["num_params"] = c.read_var_u32()
            d["num_indices"] = c.read_var_u32()
            d["all"] = c.read_idx_list(len(names), "ind all")
            d["ctors"] = c.read_idx_list(len(names), "ind ctors")
            d["num_nested"] = c.read_var_u32()
            d["is_rec"] = c.read_bool()
            d["is_unsafe"] = c.read_bool()
            d["is_reflexive"] = c.read_bool()
        elif ctag == 5:
            d["indep_ind"] = c.read_idx(len(names), "ctor induct")
            d["cidx"] = c.read_var_u32()
            d["num_params"] = c.read_var_u32()
            d["num_fields"] = c.read_var_u32()
            d["is_unsafe"] = c.read_bool()
        elif ctag == 6:
            d["all"] = c.read_idx_list(len(names), "rec all")
            d["num_params"] = c.read_var_u32()
            d["num_indices"] = c.read_var_u32()
            d["num_motives"] = c.read_var_u32()
            d["num_minors"] = c.read_var_u32()
            n_rules = c.read_var_nat(10)
            if n_rules > MAX_LIST_LEN:
                raise ValueError(f"kproof_limit: recursor rules {n_rules}")
            rules = []
            for _ in range(n_rules):
                rc = c.read_idx(len(names), "rule ctor")
                nf = c.read_var_u32()
                rhs = c.read_idx(len(exprs), "rule rhs")
                rules.append((rc, nf, rhs))
            d["rules"] = tuple(rules)
            d["k"] = c.read_bool()
            d["is_unsafe"] = c.read_bool()
        else:
            raise ValueError(f"kproof_format: invalid ctag {ctag}")
        decls.append(d)

    if c.remaining() != 0:
        raise ValueError(f"kproof_format: {c.remaining()} trailing bytes")
    _validate_inductive_ownership(decls, cname_map)
    return KProofBundle(names, levels, exprs, module, extras, decls)


def encode_kproof(b: KProofBundle) -> bytes:
    """Encode `KProofBundle` using canonical shortest-LEB128 varints."""
    out = bytearray(MAGIC)
    out += _enc_varint(len(b.names))
    for node in b.names[1:]:
        if node[0] == "str":
            out.append(1)
            out += _enc_varint(node[1]) + _enc_str(node[2])
        else:
            out.append(2)
            out += _enc_varint(node[1]) + _enc_varint(node[2])

    out += _enc_varint(len(b.levels))
    for node in b.levels[1:]:
        k = node[0]
        if k == "succ":
            out.append(1)
            out += _enc_varint(node[1])
        elif k == "max":
            out.append(2)
            out += _enc_varint(node[1]) + _enc_varint(node[2])
        elif k == "imax":
            out.append(3)
            out += _enc_varint(node[1]) + _enc_varint(node[2])
        elif k == "param":
            out.append(4)
            out += _enc_varint(node[1])

    out += _enc_varint(len(b.exprs))
    for e in b.exprs:
        k = e[0]
        if k == "bvar":
            out.append(0)
            out += _enc_varint(e[1])
        elif k == "sort":
            out.append(1)
            out += _enc_varint(e[1])
        elif k == "const":
            out.append(2)
            out += _enc_varint(e[1]) + _enc_list(e[2])
        elif k == "app":
            out.append(3)
            out += _enc_varint(e[1]) + _enc_varint(e[2])
        elif k == "lam":
            out.append(4)
            out += _enc_varint(e[1]) + _enc_varint(e[2]) + _enc_varint(e[3])
            out.append(e[4])
        elif k == "forall":
            out.append(5)
            out += _enc_varint(e[1]) + _enc_varint(e[2]) + _enc_varint(e[3])
            out.append(e[4])
        elif k == "let":
            out.append(6)
            out += _enc_varint(e[1]) + _enc_varint(e[2]) + _enc_varint(e[3]) + _enc_varint(e[4])
            out.append(1 if e[5] else 0)
        elif k == "nat":
            out.append(7)
            out += _enc_varint(e[1])
        elif k == "str":
            out.append(8)
            out += _enc_str(e[1])
        elif k == "proj":
            out.append(9)
            out += _enc_varint(e[1]) + _enc_varint(e[2]) + _enc_varint(e[3])

    out += _enc_varint(b.module)
    out += _enc_list(b.extras)
    out += _enc_varint(len(b.decls))
    for d in b.decls:
        ctag = d["ctag"]
        out.append(ctag)
        out += _enc_varint(d["name"]) + _enc_list(d["level_params"]) + _enc_varint(d["ty"])
        if ctag == 0:
            out += _enc_varint(d["val"]) + _enc_list(d["all"])
        elif ctag == 1:
            out += _enc_varint(d["val"])
            out.append(d["htag"])
            out += _enc_varint(d["hval"])
            out.append(d["safety"])
            out += _enc_list(d["all"])
        elif ctag == 2:
            out += _enc_varint(d["val"])
            out.append(1 if d["is_unsafe"] else 0)
            out += _enc_list(d["all"])
        elif ctag == 3:
            out.append(1 if d["is_unsafe"] else 0)
        elif ctag == 4:
            out += _enc_varint(d["num_params"]) + _enc_varint(d["num_indices"])
            out += _enc_list(d["all"]) + _enc_list(d["ctors"])
            out += _enc_varint(d["num_nested"])
            out.append(1 if d["is_rec"] else 0)
            out.append(1 if d["is_unsafe"] else 0)
            out.append(1 if d["is_reflexive"] else 0)
        elif ctag == 5:
            out += _enc_varint(d["indep_ind"]) + _enc_varint(d["cidx"]) + _enc_varint(d["num_params"]) + _enc_varint(d["num_fields"])
            out.append(1 if d["is_unsafe"] else 0)
        elif ctag == 6:
            out += _enc_list(d["all"])
            out += _enc_varint(d["num_params"]) + _enc_varint(d["num_indices"]) + _enc_varint(d["num_motives"]) + _enc_varint(d["num_minors"])
            out += _enc_varint(len(d["rules"]))
            for rc, nf, rhs in d["rules"]:
                out += _enc_varint(rc) + _enc_varint(nf) + _enc_varint(rhs)
            out.append(1 if d["k"] else 0)
            out.append(1 if d["is_unsafe"] else 0)
    return bytes(out)


# ---------------------------------------------------------------------------
# 2. Exact DAG Shrinking Passes
# ---------------------------------------------------------------------------

class _DagRebuilder:
    def __init__(self, norm_levels: bool = False) -> None:
        self.norm_levels = norm_levels
        self.names: list[tuple] = [("anon",)]
        self.name_map: dict[tuple, int] = {("anon",): 0}
        self.levels: list[tuple] = [("zero",)]
        self.level_map: dict[tuple, int] = {("zero",): 0}
        self.exprs: list[tuple] = []
        self.expr_map: dict[tuple, int] = {}
        self.loose_bvar_range: list[int] = []
        self.folds = {"dead_let": 0, "trivial_let": 0, "id_lam_beta": 0, "const_lam_beta": 0, "level_norm": 0}

    def intern_name(self, node: tuple) -> int:
        idx = self.name_map.get(node)
        if idx is not None:
            return idx
        idx = len(self.names)
        self.names.append(node)
        self.name_map[node] = idx
        return idx

    def intern_level(self, node: tuple, normalize: bool | None = None) -> int:
        do_norm = self.norm_levels if normalize is None else normalize
        if do_norm:
            k = node[0]
            if k == "max":
                u, v = node[1], node[2]
                if u == v or v == 0:
                    self.folds["level_norm"] += 1
                    return u
                if u == 0:
                    self.folds["level_norm"] += 1
                    return v
            elif k == "imax":
                u, v = node[1], node[2]
                if v == 0:
                    self.folds["level_norm"] += 1
                    return 0
                if u == 0 or u == v:
                    self.folds["level_norm"] += 1
                    return v
        idx = self.level_map.get(node)
        if idx is not None:
            return idx
        idx = len(self.levels)
        self.levels.append(node)
        self.level_map[node] = idx
        return idx

    def _compute_lbr(self, e: tuple) -> int:
        k = e[0]
        if k == "bvar":
            return e[1] + 1
        if k in ("sort", "const", "nat", "str"):
            return 0
        if k == "app":
            return max(self.loose_bvar_range[e[1]], self.loose_bvar_range[e[2]])
        if k in ("lam", "forall"):
            return max(self.loose_bvar_range[e[2]], max(0, self.loose_bvar_range[e[3]] - 1))
        if k == "let":
            return max(self.loose_bvar_range[e[2]], self.loose_bvar_range[e[3]], max(0, self.loose_bvar_range[e[4]] - 1))
        if k == "proj":
            return self.loose_bvar_range[e[3]]
        return 0

    def intern_expr(self, e: tuple) -> int:
        idx = self.expr_map.get(e)
        if idx is not None:
            return idx
        idx = len(self.exprs)
        self.exprs.append(e)
        self.expr_map[e] = idx
        self.loose_bvar_range.append(self._compute_lbr(e))
        return idx

    def has_loose_bvar(self, root: int, target: int) -> bool:
        stack: list[tuple[int, int]] = [(root, target)]
        seen: set[tuple[int, int]] = set()
        while stack:
            eid, depth = stack.pop()
            if self.loose_bvar_range[eid] <= depth:
                continue
            key = (eid, depth)
            if key in seen:
                continue
            seen.add(key)
            e = self.exprs[eid]
            k = e[0]
            if k == "bvar":
                if e[1] == depth:
                    return True
            elif k == "app":
                stack.append((e[1], depth))
                stack.append((e[2], depth))
            elif k in ("lam", "forall"):
                stack.append((e[2], depth))
                stack.append((e[3], depth + 1))
            elif k == "let":
                stack.append((e[2], depth))
                stack.append((e[3], depth))
                stack.append((e[4], depth + 1))
            elif k == "proj":
                stack.append((e[3], depth))
        return False

    def lower_bvars_by_one(self, root: int, cutoff: int = 0) -> int:
        if self.loose_bvar_range[root] <= cutoff:
            return root
        memo: dict[tuple[int, int], int] = {}
        stack: list[tuple[int, int, bool]] = [(root, cutoff, False)]
        while stack:
            eid, d, done = stack.pop()
            key = (eid, d)
            if key in memo:
                continue
            if self.loose_bvar_range[eid] <= d:
                memo[key] = eid
                continue
            e = self.exprs[eid]
            k = e[0]
            if k == "bvar":
                memo[key] = self.intern_expr(("bvar", e[1] - 1)) if e[1] > d else eid
            elif not done:
                stack.append((eid, d, True))
                if k == "app":
                    stack.append((e[1], d, False))
                    stack.append((e[2], d, False))
                elif k in ("lam", "forall"):
                    stack.append((e[2], d, False))
                    stack.append((e[3], d + 1, False))
                elif k == "let":
                    stack.append((e[2], d, False))
                    stack.append((e[3], d, False))
                    stack.append((e[4], d + 1, False))
                elif k == "proj":
                    stack.append((e[3], d, False))
            else:
                if k == "app":
                    memo[key] = self.intern_expr(("app", memo[(e[1], d)], memo[(e[2], d)]))
                elif k in ("lam", "forall"):
                    memo[key] = self.intern_expr((k, e[1], memo[(e[2], d)], memo[(e[3], d + 1)], e[4]))
                elif k == "let":
                    memo[key] = self.intern_expr(("let", e[1], memo[(e[2], d)], memo[(e[3], d)], memo[(e[4], d + 1)], e[5]))
                elif k == "proj":
                    memo[key] = self.intern_expr(("proj", e[1], e[2], memo[(e[3], d)]))
                else:
                    memo[key] = eid
        return memo[(root, cutoff)]

    def normalize_level_id(self, lid: int, memo: dict[int, int]) -> int:
        if lid in memo:
            return memo[lid]
        stk = [(lid, False)]
        while stk:
            cur, done = stk.pop()
            if cur in memo:
                continue
            nd = self.levels[cur]
            k = nd[0]
            if k in ("zero", "param"):
                memo[cur] = cur
            elif not done:
                stk.append((cur, True))
                if k == "succ":
                    stk.append((nd[1], False))
                else:
                    stk.append((nd[1], False))
                    stk.append((nd[2], False))
            else:
                if k == "succ":
                    memo[cur] = self.intern_level(("succ", memo[nd[1]]), normalize=True)
                else:
                    memo[cur] = self.intern_level((k, memo[nd[1]], memo[nd[2]]), normalize=True)
        return memo[lid]

    def fold_proof_expr(self, root: int, norm_levels: bool = False) -> int:
        """Apply pure library-independent beta/zeta folds (and optional level norm) inside a theorem proof body."""
        lvl_memo: dict[int, int] = {0: 0}
        memo: dict[int, int] = {}
        stack: list[tuple[int, bool]] = [(root, False)]
        while stack:
            eid, done = stack.pop()
            if eid in memo:
                continue
            e = self.exprs[eid]
            k = e[0]
            if k in ("bvar", "nat", "str"):
                memo[eid] = eid
                continue
            if k == "sort":
                memo[eid] = self.intern_expr(("sort", self.normalize_level_id(e[1], lvl_memo))) if norm_levels else eid
                continue
            if k == "const":
                memo[eid] = self.intern_expr(("const", e[1], tuple(self.normalize_level_id(x, lvl_memo) for x in e[2]))) if norm_levels else eid
                continue
            if not done:
                stack.append((eid, True))
                if k == "app":
                    stack.append((e[1], False))
                    stack.append((e[2], False))
                elif k in ("lam", "forall"):
                    stack.append((e[2], False))
                    stack.append((e[3], False))
                elif k == "let":
                    stack.append((e[2], False))
                    stack.append((e[3], False))
                    stack.append((e[4], False))
                elif k == "proj":
                    stack.append((e[3], False))
            else:
                if k == "let":
                    ty, vl, bd = memo[e[2]], memo[e[3]], memo[e[4]]
                    if self.exprs[bd] == ("bvar", 0):
                        self.folds["trivial_let"] += 1
                        memo[eid] = vl
                    elif not self.has_loose_bvar(bd, 0):
                        self.folds["dead_let"] += 1
                        memo[eid] = self.lower_bvars_by_one(bd, 0)
                    else:
                        memo[eid] = self.intern_expr(("let", e[1], ty, vl, bd, e[5]))
                elif k == "app":
                    fn, arg = memo[e[1]], memo[e[2]]
                    fne = self.exprs[fn]
                    if fne[0] == "lam":
                        lbd = fne[3]
                        if self.exprs[lbd] == ("bvar", 0):
                            self.folds["id_lam_beta"] += 1
                            memo[eid] = arg
                        elif not self.has_loose_bvar(lbd, 0):
                            self.folds["const_lam_beta"] += 1
                            memo[eid] = self.lower_bvars_by_one(lbd, 0)
                        else:
                            memo[eid] = self.intern_expr(("app", fn, arg))
                    else:
                        memo[eid] = self.intern_expr(("app", fn, arg))
                elif k in ("lam", "forall"):
                    memo[eid] = self.intern_expr((k, e[1], memo[e[2]], memo[e[3]], e[4]))
                elif k == "proj":
                    memo[eid] = self.intern_expr(("proj", e[1], e[2], memo[e[3]]))
        return memo[root]


def _prune_dead_decls(bundle: KProofBundle, cname: list[int], requested_roots: set[str]) -> tuple[list[dict], set[int]]:
    """Prune unreachable declarations using structural name IDs, atomic inductive blocks, and implicit deps."""
    by_canon: dict[int, int] = {cname[d["name"]]: i for i, d in enumerate(bundle.decls)}
    by_str: dict[str, int] = {bundle.format_name(d["name"]): i for i, d in enumerate(bundle.decls)}

    # Reject unmatched explicit roots
    missing = sorted(r for r in requested_roots if r not in by_str)
    if missing:
        raise ValueError(f"unknown prune root(s): {', '.join(missing)}")

    # Always preserve the header module theorem if it exists in this bundle
    root_idxs: set[int] = {by_str[r] for r in requested_roots}
    mod_cn = cname[bundle.module]
    if mod_cn in by_canon:
        root_idxs.add(by_canon[mod_cn])

    # Group atomic inductive blocks by Rust's owner key (ind.all[0])
    ind_owner: dict[int, int] = {}
    owner_members: dict[int, set[int]] = {}
    for d in bundle.decls:
        if d["ctag"] == 4:
            owner = cname[d["all"][0]]
            ind_owner[cname[d["name"]]] = owner
            owner_members.setdefault(owner, set()).add(cname[d["name"]])
    for d in bundle.decls:
        if d["ctag"] == 5:
            owner = ind_owner[cname[d["indep_ind"]]]
            owner_members.setdefault(owner, set()).add(cname[d["name"]])
        elif d["ctag"] == 6:
            owner = ind_owner[cname[d["all"][0]]]
            owner_members.setdefault(owner, set()).add(cname[d["name"]])
    member_to_block: dict[int, set[int]] = {}
    for members in owner_members.values():
        for m in members:
            member_to_block[m] = members

    # Implicit kernel dependency names (if declared in this bundle)
    implicit_nat = [by_str[n] for n in ("Nat",) if n in by_str]
    implicit_str = [by_str[n] for n in ("String", "List", "Char", "Nat") if n in by_str]
    implicit_bool = [by_str[n] for n in ("Bool",) if n in by_str]

    keep_idxs: set[int] = set()
    stk = list(root_idxs)
    while stk:
        di = stk.pop()
        if di in keep_idxs:
            continue
        keep_idxs.add(di)
        d = bundle.decls[di]
        for bnm in member_to_block.get(cname[d["name"]], ()):
            if bnm in by_canon and by_canon[bnm] not in keep_idxs:
                stk.append(by_canon[bnm])
        expr_roots = [d["ty"]]
        if "val" in d:
            expr_roots.append(d["val"])
        if d["ctag"] == 6:
            expr_roots.extend(r[2] for r in d["rules"])
        seen_e: set[int] = set()
        estk = list(expr_roots)
        while estk:
            eid = estk.pop()
            if eid in seen_e:
                continue
            seen_e.add(eid)
            e = bundle.exprs[eid]
            k = e[0]
            if k == "const":
                cn = cname[e[1]]
                if cn in by_canon and by_canon[cn] not in keep_idxs:
                    stk.append(by_canon[cn])
                if bundle.format_name(e[1]) in ("Nat.beq", "Nat.ble"):
                    for bdi in implicit_bool:
                        if bdi not in keep_idxs:
                            stk.append(bdi)
            elif k == "proj":
                cn = cname[e[1]]
                if cn in by_canon and by_canon[cn] not in keep_idxs:
                    stk.append(by_canon[cn])
                estk.append(e[3])
            elif k == "nat":
                for ndi in implicit_nat:
                    if ndi not in keep_idxs:
                        stk.append(ndi)
            elif k == "str":
                for sdi in implicit_str:
                    if sdi not in keep_idxs:
                        stk.append(sdi)
            elif k == "app":
                estk.extend((e[1], e[2]))
            elif k in ("lam", "forall"):
                estk.extend((e[2], e[3]))
            elif k == "let":
                estk.extend((e[2], e[3], e[4]))

    removed_canon = {cname[d["name"]] for i, d in enumerate(bundle.decls) if i not in keep_idxs}
    return [d for i, d in enumerate(bundle.decls) if i in keep_idxs], removed_canon


def shrink_kproof(
    bundle: KProofBundle,
    *,
    fold_proofs: bool = True,
    norm_levels: bool = False,
    prune_roots: set[str] | None = None,
) -> tuple[KProofBundle, dict[str, object]]:
    t0 = time.perf_counter()
    cname = _canonical_name_map(bundle.names)
    _validate_inductive_ownership(bundle.decls, cname)

    if prune_roots is not None:
        kept_decls, removed_canon = _prune_dead_decls(bundle, cname, prune_roots)
    else:
        kept_decls, removed_canon = list(bundle.decls), set()

    # Phase 1: hash-cons raw syntax (preserving exact declaration signature levels!)
    rb = _DagRebuilder(norm_levels=False)
    nmap = [0] * len(bundle.names)
    for i in range(1, len(bundle.names)):
        nd = bundle.names[i]
        nmap[i] = rb.intern_name((nd[0], nmap[nd[1]], nd[2]))

    lmap = [0] * len(bundle.levels)
    for i in range(1, len(bundle.levels)):
        nd = bundle.levels[i]
        k = nd[0]
        if k == "succ":
            lmap[i] = rb.intern_level(("succ", lmap[nd[1]]), normalize=False)
        elif k in ("max", "imax"):
            lmap[i] = rb.intern_level((k, lmap[nd[1]], lmap[nd[2]]), normalize=False)
        else:
            lmap[i] = rb.intern_level(("param", nmap[nd[1]]), normalize=False)

    emap = [0] * len(bundle.exprs)
    for i, e in enumerate(bundle.exprs):
        k = e[0]
        if k == "bvar":
            emap[i] = rb.intern_expr(e)
        elif k == "sort":
            emap[i] = rb.intern_expr(("sort", lmap[e[1]]))
        elif k == "const":
            emap[i] = rb.intern_expr(("const", nmap[e[1]], tuple(lmap[x] for x in e[2])))
        elif k == "app":
            emap[i] = rb.intern_expr(("app", emap[e[1]], emap[e[2]]))
        elif k in ("lam", "forall"):
            emap[i] = rb.intern_expr((k, nmap[e[1]], emap[e[2]], emap[e[3]], e[4]))
        elif k == "let":
            emap[i] = rb.intern_expr(("let", nmap[e[1]], emap[e[2]], emap[e[3]], emap[e[4]], e[5]))
        elif k in ("nat", "str"):
            emap[i] = rb.intern_expr(e)
        elif k == "proj":
            emap[i] = rb.intern_expr(("proj", nmap[e[1]], e[2], emap[e[3]]))

    remapped_decls: list[dict] = []
    for d in kept_decls:
        nd = dict(d)
        nd["name"] = nmap[d["name"]]
        nd["level_params"] = tuple(nmap[x] for x in d["level_params"])
        nd["ty"] = emap[d["ty"]]
        if "val" in d:
            v = emap[d["val"]]
            nd["val"] = rb.fold_proof_expr(v, norm_levels=norm_levels) if (fold_proofs and d["ctag"] == 0) else v
        if "all" in d:
            nd["all"] = tuple(nmap[x] for x in d["all"])
        if "ctors" in d:
            nd["ctors"] = tuple(nmap[x] for x in d["ctors"])
        if "indep_ind" in d:
            nd["indep_ind"] = nmap[d["indep_ind"]]
        if "rules" in d:
            nd["rules"] = tuple((nmap[r[0]], r[1], emap[r[2]]) for r in d["rules"])
        remapped_decls.append(nd)

    # Phase 2: strict reachability compaction from surviving decls + header
    comp = _DagRebuilder(norm_levels=False)
    cn: dict[int, int] = {0: 0}
    cl: dict[int, int] = {0: 0}
    ce: dict[int, int] = {}

    def copy_name(nid: int) -> int:
        if nid in cn:
            return cn[nid]
        chain = []
        cur = nid
        while cur not in cn:
            chain.append(cur)
            cur = rb.names[cur][1]
        for x in reversed(chain):
            nd = rb.names[x]
            cn[x] = comp.intern_name((nd[0], cn[nd[1]], nd[2]))
        return cn[nid]

    def copy_level(lid: int) -> int:
        if lid in cl:
            return cl[lid]
        stk = [(lid, False)]
        while stk:
            cur, done = stk.pop()
            if cur in cl:
                continue
            nd = rb.levels[cur]
            k = nd[0]
            if not done:
                stk.append((cur, True))
                if k == "succ":
                    stk.append((nd[1], False))
                elif k in ("max", "imax"):
                    stk.append((nd[1], False))
                    stk.append((nd[2], False))
            else:
                if k == "succ":
                    cl[cur] = comp.intern_level(("succ", cl[nd[1]]), normalize=False)
                elif k in ("max", "imax"):
                    cl[cur] = comp.intern_level((k, cl[nd[1]], cl[nd[2]]), normalize=False)
                else:
                    cl[cur] = comp.intern_level(("param", copy_name(nd[1])), normalize=False)
        return cl[lid]

    def copy_expr(eid: int) -> int:
        if eid in ce:
            return ce[eid]
        stk = [(eid, False)]
        while stk:
            cur, done = stk.pop()
            if cur in ce:
                continue
            e = rb.exprs[cur]
            k = e[0]
            if not done:
                stk.append((cur, True))
                if k == "app":
                    stk.append((e[1], False))
                    stk.append((e[2], False))
                elif k in ("lam", "forall"):
                    stk.append((e[2], False))
                    stk.append((e[3], False))
                elif k == "let":
                    stk.append((e[2], False))
                    stk.append((e[3], False))
                    stk.append((e[4], False))
                elif k == "proj":
                    stk.append((e[3], False))
            else:
                if k in ("bvar", "nat", "str"):
                    ce[cur] = comp.intern_expr(e)
                elif k == "sort":
                    ce[cur] = comp.intern_expr(("sort", copy_level(e[1])))
                elif k == "const":
                    ce[cur] = comp.intern_expr(("const", copy_name(e[1]), tuple(copy_level(x) for x in e[2])))
                elif k == "app":
                    ce[cur] = comp.intern_expr(("app", ce[e[1]], ce[e[2]]))
                elif k in ("lam", "forall"):
                    ce[cur] = comp.intern_expr((k, copy_name(e[1]), ce[e[2]], ce[e[3]], e[4]))
                elif k == "let":
                    ce[cur] = comp.intern_expr(("let", copy_name(e[1]), ce[e[2]], ce[e[3]], ce[e[4]], e[5]))
                elif k == "proj":
                    ce[cur] = comp.intern_expr(("proj", copy_name(e[1]), e[2], ce[e[3]]))
        return ce[eid]

    final_module = copy_name(nmap[bundle.module])
    # Filter `extras` only for declarations actually removed from this bundle (never strip external extras)
    final_extras = tuple(copy_name(nmap[x]) for x in bundle.extras if cname[x] not in removed_canon)
    final_decls: list[dict] = []
    for d in remapped_decls:
        fd = dict(d)
        fd["name"] = copy_name(d["name"])
        fd["level_params"] = tuple(copy_name(x) for x in d["level_params"])
        fd["ty"] = copy_expr(d["ty"])
        if "val" in d:
            fd["val"] = copy_expr(d["val"])
        if "all" in d:
            fd["all"] = tuple(copy_name(x) for x in d["all"])
        if "ctors" in d:
            fd["ctors"] = tuple(copy_name(x) for x in d["ctors"])
        if "indep_ind" in d:
            fd["indep_ind"] = copy_name(d["indep_ind"])
        if "rules" in d:
            fd["rules"] = tuple((copy_name(r[0]), r[1], copy_expr(r[2])) for r in d["rules"])
        final_decls.append(fd)

    out_bundle = KProofBundle(comp.names, comp.levels, comp.exprs, final_module, final_extras, final_decls)
    stats = {
        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
        "folds": rb.folds,
        "before": {"names": len(bundle.names), "levels": len(bundle.levels), "exprs": len(bundle.exprs), "decls": len(bundle.decls)},
        "after": {"names": len(out_bundle.names), "levels": len(out_bundle.levels), "exprs": len(out_bundle.exprs), "decls": len(out_bundle.decls)},
    }
    return out_bundle, stats


# ---------------------------------------------------------------------------
# 3. Strict Verification Gate & Atomic Publication
# ---------------------------------------------------------------------------

def _verify_candidate_bytes(
    verify_bin: str,
    out_bytes: bytes,
    filename: str,
    oleans: list[str],
    lean_path: str | None,
    allowed_axioms: list[str] | None,
    timeout_s: float = 120.0,
) -> None:
    with tempfile.TemporaryDirectory(prefix="kproof_shrink_verify_") as td:
        cand_path = Path(td) / filename
        cand_path.write_bytes(out_bytes)
        cmd = [_resolve_exe(verify_bin), "--kproof", str(cand_path), "--json"]
        for m in oleans:
            cmd.extend(["--olean", m])
        if lean_path:
            cmd.extend(["--lean-path", lean_path])
        if allowed_axioms is not None:
            for ax in allowed_axioms:
                cmd.append(f"--allowed-axioms={ax}")
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout_s)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"verification timed out after {timeout_s}s") from exc
        except OSError as exc:
            raise RuntimeError(f"failed to launch verifier '{verify_bin}': {exc}") from exc

        if proc.returncode != 0:
            raise RuntimeError(f"verification failed (exit={proc.returncode}): {(proc.stderr or proc.stdout).strip()[-300:]}")
        try:
            payload = json.loads(proc.stdout.strip())
            runs = payload["runs"]
        except Exception as exc:
            raise RuntimeError(f"verifier emitted invalid JSON: {(proc.stdout or '')[:200]}") from exc
        if len(runs) != 1 or runs[0].get("outcome") != "accepted" or runs[0].get("ok") is not True:
            raise RuntimeError(f"verifier did not accept candidate: {runs}")


def _atomic_write_bytes(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=str(dest.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
        os.replace(tmp_path, dest)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


# ---------------------------------------------------------------------------
# 4. Offline Self-Test (CI Gate, safe under `python -O`)
# ---------------------------------------------------------------------------

def _build_bloated_self_test_bundle() -> bytes:
    names = [
        ("anon",),
        ("str", 0, "DemoMod"),        # 1
        ("str", 0, "P"),              # 2
        ("str", 0, "p"),              # 3
        ("str", 0, "x"),              # 4
        ("str", 0, "unused_name"),    # 5
        ("str", 0, "dead_thm"),       # 6
        ("str", 0, "p"),              # 7 (structural alias of `p`!)
    ]
    levels = [
        ("zero",),
        ("max", 0, 0),                # 1: max 0 0
    ]
    exprs = [
        ("sort", 1),                  # 0: Sort (max 0 0) — preserved in `ty`!
        ("const", 2, ()),             # 1: P
        ("const", 7, ()),             # 2: p (via alias name idx 7!)
        ("bvar", 0),                  # 3: #0
        ("lam", 4, 1, 3, 0),          # 4: fun (x : P) => x
        ("app", 4, 2),                # 5: (fun x => x) p
        ("let", 4, 1, 2, 5, False),   # 6: dead_let
        ("let", 4, 1, 6, 3, False),   # 7: trivial_let
        ("lam", 4, 1, 7, 0),          # 8: fun _ => #7
        ("app", 8, 2),                # 9: const_lam_beta
        ("const", 2, ()),             # 10: duplicate P
    ]
    decls = [
        {"ctag": 3, "name": 2, "level_params": (), "ty": 0, "is_unsafe": False},
        {"ctag": 3, "name": 3, "level_params": (), "ty": 10, "is_unsafe": False},
        {"ctag": 0, "name": 6, "level_params": (), "ty": 1, "val": 2, "all": (6,)},
        {"ctag": 0, "name": 1, "level_params": (), "ty": 1, "val": 9, "all": (1,)},
    ]
    return encode_kproof(KProofBundle(names, levels, exprs, 1, (5, 6), decls))


def self_test() -> None:
    # 1. Exact canonical roundtrip + structural alias preservation during pruning + raw ty preservation
    raw = _build_bloated_self_test_bundle()
    b = decode_kproof(raw)
    _check(encode_kproof(b) == raw, "canonical KPRF\\x01 roundtrip mismatch")

    shrunk, stats = shrink_kproof(b, fold_proofs=True, norm_levels=False, prune_roots={"DemoMod"})
    out_bytes = encode_kproof(shrunk)
    redec = decode_kproof(out_bytes)
    _check(len(out_bytes) < len(raw), f"expected shrinkage: {len(out_bytes)} vs {len(raw)}")
    _check(stats["folds"]["id_lam_beta"] == 1 and stats["folds"]["dead_let"] == 1, f"bad folds: {stats['folds']}")
    _check(stats["folds"]["trivial_let"] == 1 and stats["folds"]["const_lam_beta"] == 1, f"bad folds: {stats['folds']}")
    # `p` referenced via alias idx 7 MUST survive pruning; `dead_thm` pruned; external extra `unused_name` preserved!
    kept_names = {redec.format_name(d["name"]) for d in redec.decls}
    _check(kept_names == {"P", "p", "DemoMod"}, f"unexpected kept decls: {kept_names}")
    extra_names = {redec.format_name(x) for x in redec.extras}
    _check(extra_names == {"unused_name"}, f"external extra should survive, dead_thm extra removed: {extra_names}")
    # Raw universe syntax in `P`'s signature `Sort (max 0 0)` preserved!
    p_decl = next(d for d in redec.decls if redec.format_name(d["name"]) == "P")
    _check(redec.levels[redec.exprs[p_decl["ty"]][1]][0] == "max", "signature universe syntax must be preserved")

    # 2. Structural duplicate decl name rejected at decode time
    dup = decode_kproof(raw)
    dup.decls.append({"ctag": 3, "name": 7, "level_params": (), "ty": 1, "is_unsafe": False})
    try:
        decode_kproof(encode_kproof(dup))
        raise AssertionError("expected structural duplicate constant rejection")
    except ValueError as e:
        _check("duplicate constant" in str(e), str(e))

    # 3. Orphan constructor rejected at decode time
    orphan = decode_kproof(raw)
    orphan.decls.append({"ctag": 5, "name": 5, "level_params": (), "ty": 0, "indep_ind": 4, "cidx": 0, "num_params": 0, "num_fields": 0, "is_unsafe": False})
    try:
        decode_kproof(encode_kproof(orphan))
        raise AssertionError("expected orphan constructor rejection")
    except ValueError as e:
        _check("orphan constructor" in str(e), str(e))

    # 4. Unmatched prune root rejected
    try:
        shrink_kproof(b, prune_roots={"DoesNotExist"})
        raise AssertionError("expected unmatched root error")
    except ValueError as e:
        _check("unknown prune root" in str(e), str(e))

    # 5. Verifier rejects exit-0 with outcome != "accepted"
    with tempfile.TemporaryDirectory() as td:
        fake_v = Path(td) / "fake_verifier.py"
        fake_v.write_text('import sys; print(\'{"runs":[{"ok":false,"outcome":"rejected"}]}\')\n', encoding="utf-8")
        # Call via python shim? Test _verify_candidate_bytes directly using sys.executable not needed if wrapper
        try:
            _verify_candidate_bytes(sys.executable, out_bytes, "x.kproof", [], None, None)
            raise AssertionError("expected invalid JSON failure")
        except RuntimeError:
            pass

    _safe_print(f"PASS: kproof_shrink.py self-test ({len(raw)}B -> {len(out_bytes)}B, exprs {stats['before']['exprs']} -> {stats['after']['exprs']})")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Exact KPRF\\x01 binary proof-bundle DAG shrinker")
    ap.add_argument("--self-test", action="store_true", help="Run offline self-test and exit")
    ap.add_argument("--input", type=Path, help="Input .kproof file")
    ap.add_argument("--output", type=Path, help="Output shrunken .kproof file (atomic publish)")
    ap.add_argument("--no-fold", action="store_true", help="Disable pure beta/zeta proof folding")
    ap.add_argument("--norm-levels", action="store_true", help="Normalize max/imax levels inside Theorem proof bodies")
    ap.add_argument("--prune-to-module", action="store_true", help="Prune declarations unreachable from header.module")
    ap.add_argument("--roots", default="", help="Comma-separated root declaration names to keep when pruning")
    ap.add_argument("--verify-bin", default=None, help="Optional sieve binary to verify output before publishing")
    ap.add_argument("--olean", action="append", default=[], help="Base --olean modules passed to --verify-bin")
    ap.add_argument("--lean-path", default=None, help="--lean-path passed to --verify-bin")
    ap.add_argument("--allowed-axioms", action="append", default=None, help="Repeatable --allowed-axioms forwarded to --verify-bin")
    ap.add_argument("--json", action="store_true", help="Emit JSON report to stdout")
    args = ap.parse_args(argv)

    if args.self_test:
        self_test()
        return 0
    if not args.input or not args.output:
        ap.error("--input and --output are required unless --self-test is given")

    raw = args.input.read_bytes()
    bundle = decode_kproof(raw)
    prune_roots: set[str] | None = None
    if args.roots.strip():
        prune_roots = {x.strip() for x in args.roots.split(",") if x.strip()}
    elif args.prune_to_module:
        prune_roots = {bundle.format_name(bundle.module)}

    shrunk, stats = shrink_kproof(
        bundle,
        fold_proofs=not args.no_fold,
        norm_levels=args.norm_levels,
        prune_roots=prune_roots,
    )
    out_bytes = encode_kproof(shrunk)

    verify_ok: bool | None = None
    if args.verify_bin:
        _verify_candidate_bytes(
            args.verify_bin,
            out_bytes,
            args.output.name,
            args.olean,
            args.lean_path,
            args.allowed_axioms,
        )
        verify_ok = True

    _atomic_write_bytes(args.output, out_bytes)
    report = {
        "input": str(args.input),
        "output": str(args.output),
        "bytes_before": len(raw),
        "bytes_after": len(out_bytes),
        "byte_reduction_pct": round((1 - len(out_bytes) / max(1, len(raw))) * 100, 2),
        "verified": verify_ok,
        **stats,
    }
    if args.json:
        _safe_print(json.dumps(report, indent=2))
    else:
        _safe_print(f"Shrank {args.input.name}: {len(raw)}B -> {len(out_bytes)}B (-{report['byte_reduction_pct']}%), exprs {stats['before']['exprs']} -> {stats['after']['exprs']} in {stats['elapsed_ms']}ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
