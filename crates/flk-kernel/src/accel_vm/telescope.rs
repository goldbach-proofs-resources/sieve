//! Compiled Constant Telescopes (`V7-E2c`) for zero-`Env`, zero-`eval` application checking
//! and return-type synthesis in `infer_app_v`.
//!
//! Pure-safe (`#![forbid(unsafe_code)]`), `wasm32`-clean, non-recursive design:
//! - Compiled once per called constant declaration (`ProgramView`-immutable; persists across
//!   `Heap::clear()` alongside `Levels`, cleared on `clear_for_new_program` / `clear_for_reuse`).
//! - `VERIFY == false` (`known_type_v`) uses compiled return-type synthesis on ALL `TAG_PI`
//!   constants, skipping `d.ty` `TAG_PI` walks and `bodies[16]` setup.
//! - `VERIFY == true` (`infer_app_v`) routes every `all_binders_fast` constant (zero compound
//!   fallback binders) through a zero-`Env` fast verifier (`BVar`, `Sort`, `MonoConst`, `Arrow`,
//!   and flat `TeleApp` with zero-allocation congruence fallback), while constants with compound
//!   domains stay on `infer_app_v`'s tight canonical `extend_with_uses` loop (eliminating
//!   `catch_up_env` overhead completely).

use crate::accel_vm::{
    FastPrefixSlot, SlowPrefixSlot, WorkerAccelCache, FAST_PREFIX_BITS, HEAD_RET_BITS,
    SLOW_PREFIX_BITS,
};
use crate::level::{LevelView, U};
use crate::source::{
    is_def_body_binder_free, DeclEntry, DeclKind, DefFast, List, Name, ProgramView,
    SrcNodeExt as _, BVAR_MASK, E, HIGH_USE, OPEN_LEVELS, PARTIAL_BIT, TAG_APP, TAG_BVAR,
    TAG_CONST, TAG_FVAR, TAG_PI, TAG_PROJ, TAG_SORT,
};
use crate::types::LevelNode;
#[cfg(any(test, feature = "verify-caches"))]
use crate::R;
use crate::{Check, Env, TransparencyMode, V2Error, Val, ABS, NATIVE_DEPTH_LIMIT, V};

/// Maximum leading `TAG_PI` binders compiled per constant telescope.
pub(crate) const MAX_TELE_ARITY: usize = 32;

// Operand tag layout in `TeleBinder::operand`:
//   0 .. APP_BASE                : `BVar(operand)` referencing `args[start + k - 1 - operand]`
//   APP_BASE .. OP_PAT_BASE      : `TeleApp` index (`operand - APP_BASE`)
//   OP_PAT_BASE .. OP_FALLBACK   : `TelePatNode` root index (`operand - OP_PAT_BASE`)
//   OP_FALLBACK                  : compound domain (marks telescope `!all_binders_fast`)
//   ARROW_BVAR_BASE .. +1024     : `BVar(a) -> BVar(b)` (`a in 0..32`, outer `b in 0..32`)
//   ARROW_PROP_BASE .. +32       : `BVar(a) -> Prop` (`a in 0..32`)
//   SORT_PROP                    : `Sort(0)` (`Prop`, matches `actual == 1`)
//   SORT_ONE                     : `Sort(1)` (`Type 0`, matches `Val::Sort(1)`)
//   SORT_PARAM_BASE .. +65536    : `Sort(Param(p_idx))`
//   SORT_SUCC_PARAM_BASE..+65536 : `Sort(Succ(Param(p_idx)))` (`Type u`)
//   SORT_GENERAL_BASE .. MONO    : `Sort(src_lvl)` (`src_lvl = operand - SORT_GENERAL_BASE`)
//   MONO_BASE .. u32::MAX        : `Const(name, [])` (`name = operand - MONO_BASE`)
const APP_BASE: u32 = 1 << 27;
const OP_PAT_BASE: u32 = 0x3000_0000;
const OP_FALLBACK: u32 = 0x5FFF_FFFF;
const ARROW_BVAR_BASE: u32 = 0x6000_0000;
const ARROW_PROP_BASE: u32 = ARROW_BVAR_BASE + 1024;
const SORT_PROP: u32 = 0x7000_0000;
const SORT_ONE: u32 = 0x7000_0001;
const SORT_PARAM_BASE: u32 = 0x7001_0000;
const SORT_SUCC_PARAM_BASE: u32 = 0x7002_0000;
const SORT_GENERAL_BASE: u32 = 0x7003_0000;
const MONO_BASE: u32 = 0x8000_0000;
const MAX_SORT_GENERAL_ID: u32 = MONO_BASE - SORT_GENERAL_BASE;
const MAX_MONO_NAME: u32 = u32::MAX - MONO_BASE;

const HOT_PROMOTE_CALLS: u8 = 8;
const MAX_PAT_NODES: u8 = 24;

// `TelePatNode::kind` opcodes:
const PAT_BVAR: u8 = 0;
const PAT_MONO_CONST: u8 = 1;
const PAT_POLY_CONST: u8 = 2;
const PAT_SORT: u8 = 3;
const PAT_CLOSED: u8 = 4;
const PAT_FLAT_APP: u8 = 5;
const PAT_APP_CONST: u8 = 6;
const PAT_APP_BVAR: u8 = 7;
const PAT_PROJ: u8 = 8;
const PAT_ARROW: u8 = 9;

// Specialized level-list encodings for `TeleApp` and `PlanVm`:
pub(crate) const LVL_MONO: u8 = 0;
pub(crate) const LVL_ZERO1: u8 = 1;
pub(crate) const LVL_ONE1: u8 = 2;
pub(crate) const LVL_PARAM1: u8 = 3;
pub(crate) const LVL_SUCC_PARAM1: u8 = 4;
pub(crate) const LVL_PARAM2: u8 = 5;
pub(crate) const LVL_GENERAL: u8 = 6;

// Return type classifications in `TeleHeader::ret_kind`:
const RET_BVAR: u8 = 0;
const RET_SORT_PROP: u8 = 1;
const RET_SORT_ONE: u8 = 2;
const RET_SORT_PARAM: u8 = 3;
const RET_SORT_SUCC_PARAM: u8 = 4;
const RET_SORT_GENERAL: u8 = 5;
const RET_MONO_CONST: u8 = 6;
const RET_POLY_CONST: u8 = 7;
const RET_APP_CONST: u8 = 8;
const RET_EXPR: u8 = 9;
const RET_BINDER_FREE: u8 = 10;

/// 8-byte compiled telescope binder (8 binders per 64B cache line; only allocated for
/// `all_binders_fast` telescopes).
#[derive(Clone, Copy, Debug)]
pub(crate) struct TeleBinder {
    pub(crate) operand: u32,
    pub(crate) dom_e: E,
}

const _: () = assert!(std::mem::size_of::<TeleBinder>() == 8);

/// 24-byte compiled flat `App(Const(head, lvls), BVar(j0)..BVar(jm))` descriptor (1..=8 args).
#[derive(Clone, Copy, Debug)]
pub(crate) struct TeleApp {
    pub(crate) head_name: Name,
    pub(crate) src_lvl_list: List,
    /// Packed 1-byte BVar indices (`arg j` is `(bvars >> (8 * j)) & 0xFF`).
    pub(crate) bvars: u64,
    pub(crate) lvl_p0: u16,
    pub(crate) lvl_p1: u16,
    pub(crate) arity: u8,
    pub(crate) lvl_kind: u8,
    pub(crate) _pad: u16,
}

const _: () = assert!(std::mem::size_of::<TeleApp>() == 24);

/// 24-byte compiled constant telescope header.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TeleHeader {
    pub(crate) binder_start: u32,
    pub(crate) ret_a: u32,
    pub(crate) ret_b: u32,
    pub(crate) ret_e: E,
    pub(crate) root_pi: E,
    pub(crate) arity: u16,
    pub(crate) ret_kind: u8,
    /// `1` iff every leading binder `0..arity` compiled to an O(1) zero-`Env` operand.
    pub(crate) all_binders_fast: u8,
}

const _: () = assert!(std::mem::size_of::<TeleHeader>() == 24);

/// 16-byte compiled nested domain pattern node (4 nodes per 64B cache line; lazily compiled
/// on hot `>= HOT_PROMOTE_CALLS` slow telescopes).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct TelePatNode {
    pub(crate) a: u32,
    pub(crate) b: u32,
    pub(crate) c: u32,
    pub(crate) p0: u16,
    pub(crate) kind: u8,
    pub(crate) aux: u8,
}

const _: () = assert!(std::mem::size_of::<TelePatNode>() == 16);

pub(crate) const TELE_NOT_PI: u32 = u32::MAX;

/// Worker-local compiled telescope cache (persists across `Heap::clear()`).
pub(crate) struct TelescopeTable {
    pub(crate) by_decl: Vec<u32>,
    pub(crate) headers: Vec<TeleHeader>,
    pub(crate) binders: Vec<TeleBinder>,
    pub(crate) apps: Vec<TeleApp>,
    pub(crate) pats: Vec<TelePatNode>,
    pub(crate) slow_hits: Vec<u8>,
    pub(crate) decl_ixs: Vec<u32>,
    /// Reusable worklist for non-reentrant `match_tele_pat_exactly`, eliminating 256B
    /// AVX-512 `%zmm0` stack zero-init and `vzeroupper` on every call.
    pub(crate) pat_waiting: [(V, u32); 32],
}

impl Default for TelescopeTable {
    fn default() -> Self {
        Self::new()
    }
}

impl TelescopeTable {
    pub(crate) fn new() -> Self {
        Self {
            by_decl: Vec::new(),
            headers: vec![TeleHeader {
                binder_start: 0,
                ret_a: 0,
                ret_b: 0,
                ret_e: 0,
                root_pi: 0,
                arity: 0,
                ret_kind: RET_EXPR,
                all_binders_fast: 0,
            }],
            binders: Vec::new(),
            apps: Vec::new(),
            pats: Vec::new(),
            slow_hits: vec![0],
            decl_ixs: vec![u32::MAX],
            pat_waiting: [(0, 0); 32],
        }
    }

    pub(crate) fn clear(&mut self) {
        self.by_decl = Vec::new();
        self.headers.truncate(1);
        if self.headers.capacity() > 4_096 {
            self.headers.shrink_to(256);
        }
        self.binders.clear();
        if self.binders.capacity() > 16_384 {
            self.binders.shrink_to(1_024);
        }
        self.apps.clear();
        if self.apps.capacity() > 8_192 {
            self.apps.shrink_to(512);
        }
        self.pats.clear();
        if self.pats.capacity() > 16_384 {
            self.pats.shrink_to(512);
        }
        self.slow_hits.truncate(1);
        if self.slow_hits.capacity() > 4_096 {
            self.slow_hits.shrink_to(256);
        }
        self.decl_ixs.truncate(1);
        if self.decl_ixs.capacity() > 4_096 {
            self.decl_ixs.shrink_to(256);
        }
    }

    #[inline(always)]
    pub(crate) fn lookup(&self, decl_ix: usize) -> u32 {
        self.by_decl.get(decl_ix).copied().unwrap_or(0)
    }
}

#[inline]
fn param_index_of(params: &[u32], name: u32) -> Option<u16> {
    params
        .iter()
        .position(|&p| p == name)
        .and_then(|i| u16::try_from(i).ok())
}

#[inline]
pub(crate) fn classify_level_node(levels: &[LevelNode], lvl_id: u32, params: &[u32]) -> (u8, u16) {
    if lvl_id == 0 {
        return (LVL_ZERO1, 0);
    }
    let Some(&node) = levels.get(lvl_id as usize) else {
        return (LVL_GENERAL, 0);
    };
    match node {
        LevelNode::Zero => (LVL_ZERO1, 0),
        LevelNode::Param(n) => match param_index_of(params, n.0) {
            Some(idx) => (LVL_PARAM1, idx),
            None => (LVL_GENERAL, 0),
        },
        LevelNode::Succ(inner) => match levels.get(inner.0 as usize).copied() {
            Some(LevelNode::Zero) => (LVL_ONE1, 0),
            Some(LevelNode::Param(n)) => match param_index_of(params, n.0) {
                Some(idx) => (LVL_SUCC_PARAM1, idx),
                None => (LVL_GENERAL, 0),
            },
            None | Some(LevelNode::Succ(_) | LevelNode::Max(_, _) | LevelNode::IMax(_, _)) => {
                (LVL_GENERAL, 0)
            }
        },
        LevelNode::Max(_, _) | LevelNode::IMax(_, _) => (LVL_GENERAL, 0),
    }
}

#[inline]
pub(crate) fn classify_level_list(
    p: &ProgramView<'_>,
    src_list: List,
    params: &[u32],
) -> (u8, u16, u16) {
    if src_list == 0 {
        return (LVL_MONO, 0, 0);
    }
    let slice = p.lists.get(src_list);
    match slice {
        [] => (LVL_MONO, 0, 0),
        &[l0] => {
            let (k, p0) = classify_level_node(p.levels, l0, params);
            (k, p0, 0)
        }
        &[l0, l1] => {
            let (k0, p0) = classify_level_node(p.levels, l0, params);
            let (k1, p1) = classify_level_node(p.levels, l1, params);
            if k0 == LVL_PARAM1 && k1 == LVL_PARAM1 {
                (LVL_PARAM2, p0, p1)
            } else {
                (LVL_GENERAL, 0, 0)
            }
        }
        _ => (LVL_GENERAL, 0, 0),
    }
}

/// Verify once at telescope-compile time that `Const(name, src_lvl_list)` inside `decl_ix`'s
/// declared type refers strictly to an earlier safe declaration with matching universe arity.
/// Malformed or forward-referencing constants safely decline compilation (`OP_FALLBACK` /
/// `RET_EXPR`) so the canonical `eval` path surfaces the exact error even under out-of-order
/// `AnyPlace` or parallel execution.
#[inline]
pub(crate) fn valid_const_in_decl_type(
    p: &ProgramView<'_>,
    decl_ix: usize,
    name: Name,
    src_lvl_list: List,
) -> bool {
    let Some(&target_ix) = p.by_name.get(name as usize) else {
        return false;
    };
    if target_ix >= PARTIAL_BIT || (target_ix as usize) >= p.decls.len() {
        return false;
    }
    if (target_ix as usize) >= decl_ix {
        return false;
    }
    let expected_arity = p.decl_lists.get(p.decls[target_ix as usize].params).len();
    let actual_arity = p.lists.get(src_lvl_list).len();
    expected_arity == actual_arity
}

/// Try to compile `expr` as a flat `App(Const(head, lvls), BVar(j0)..BVar(jm))` (`1..=max_arity` BVar args).
fn try_compile_flat_app(
    p: &ProgramView<'_>,
    decl_ix: usize,
    expr: E,
    params: &[u32],
    max_allowed_bvar: usize,
    max_arity: usize,
) -> Option<TeleApp> {
    let mut rev_bvars = [0u8; 8];
    let mut arity = 0usize;
    let mut cur = expr;
    loop {
        let node = p.node(cur).expr();
        if node.tag() != TAG_APP {
            if node.tag() != TAG_CONST || arity == 0 {
                return None;
            }
            let src_lvl_list = node.b();
            if !valid_const_in_decl_type(p, decl_ix, node.a(), src_lvl_list) {
                return None;
            }
            let (lvl_kind, lvl_p0, lvl_p1) = classify_level_list(p, src_lvl_list, params);
            let mut bvars = 0u64;
            for j in 0..arity {
                let bv = rev_bvars[arity - 1 - j];
                bvars |= u64::from(bv) << (8 * j);
            }
            return Some(TeleApp {
                head_name: node.a(),
                src_lvl_list,
                bvars,
                lvl_p0,
                lvl_p1,
                arity: arity as u8,
                lvl_kind,
                _pad: 0,
            });
        }
        if arity >= max_arity {
            return None;
        }
        let arg_node = p.node(node.b()).expr();
        if arg_node.tag() != TAG_BVAR {
            return None;
        }
        let bv = arg_node.b() as usize;
        if bv >= max_allowed_bvar || bv > 255 {
            return None;
        }
        rev_bvars[arity] = bv as u8;
        arity += 1;
        cur = node.a();
    }
}

fn compile_binder_operand(
    apps: &mut Vec<TeleApp>,
    p: &ProgramView<'_>,
    decl_ix: usize,
    dom_e: E,
    params: &[u32],
    depth: usize,
) -> u32 {
    let node = p.node(dom_e).expr();
    match node.tag() {
        TAG_BVAR => {
            let bv = node.b();
            if (bv as usize) < depth && bv < APP_BASE {
                bv
            } else {
                OP_FALLBACK
            }
        }
        TAG_CONST => {
            if node.b() == 0
                && node.a() < MAX_MONO_NAME
                && valid_const_in_decl_type(p, decl_ix, node.a(), 0)
            {
                MONO_BASE + node.a()
            } else {
                OP_FALLBACK
            }
        }
        TAG_SORT => {
            let lvl = node.b();
            let (kind, pidx) = classify_level_node(p.levels, lvl, params);
            match kind {
                LVL_ZERO1 => SORT_PROP,
                LVL_ONE1 => SORT_ONE,
                LVL_PARAM1 => SORT_PARAM_BASE + u32::from(pidx),
                LVL_SUCC_PARAM1 => SORT_SUCC_PARAM_BASE + u32::from(pidx),
                _ if lvl < MAX_SORT_GENERAL_ID => SORT_GENERAL_BASE + lvl,
                _ => OP_FALLBACK,
            }
        }
        TAG_APP => {
            if (apps.len() as u32) < (OP_PAT_BASE - APP_BASE) {
                if let Some(tapp) = try_compile_flat_app(p, decl_ix, dom_e, params, depth, 8) {
                    let idx = apps.len() as u32;
                    apps.push(tapp);
                    return APP_BASE + idx;
                }
            }
            OP_FALLBACK
        }
        TAG_PI => {
            let dn = p.node(node.a()).expr();
            if dn.tag() == TAG_BVAR && dn.b() < 32 && (dn.b() as usize) < depth {
                let bn = p.node(node.b()).expr();
                if bn.tag() == TAG_SORT && bn.b() == 0 {
                    return ARROW_PROP_BASE + dn.b();
                }
                if bn.tag() == TAG_BVAR
                    && bn.b() >= 1
                    && bn.b() <= 32
                    && ((bn.b() - 1) as usize) < depth
                {
                    return ARROW_BVAR_BASE + ((dn.b() << 5) | (bn.b() - 1));
                }
            }
            OP_FALLBACK
        }
        _ => OP_FALLBACK,
    }
}

impl Check<'_> {
    #[inline(always)]
    pub(crate) fn get_or_compile_telescope(
        &mut self,
        decl_ix: usize,
        root_pi: E,
        params: List,
    ) -> u32 {
        let cached = self.h.telescopes.lookup(decl_ix);
        if cached != 0 {
            return if cached == TELE_NOT_PI { 0 } else { cached };
        }
        self.compile_telescope_slow(decl_ix, root_pi, params)
    }

    #[inline(never)]
    fn compile_telescope_slow(&mut self, decl_ix: usize, root_pi: E, params: List) -> u32 {
        if let Some(imported_id) = self.try_import_shared_telescope(decl_ix) {
            return imported_id;
        }
        let first = self.p.node(root_pi).expr();
        if decl_ix >= self.h.telescopes.by_decl.len() {
            let need = (decl_ix + 1).max(self.p.decls.len().min(decl_ix + 4096));
            self.h.telescopes.by_decl.resize(need, 0);
        }
        if first.tag() != TAG_PI {
            self.h.telescopes.by_decl[decl_ix] = TELE_NOT_PI;
            self.publish_shared_telescope_not_pi(decl_ix);
            return 0;
        }
        let param_slice = self.p.decl_lists.get(params);
        let binder_start = self.h.telescopes.binders.len();
        let apps_start = self.h.telescopes.apps.len();
        let mut cur = root_pi;
        let mut arity = 0usize;
        let mut all_fast = true;
        while arity < MAX_TELE_ARITY {
            let node = self.p.node(cur).expr();
            if node.tag() != TAG_PI {
                break;
            }
            let dom_e = node.a();
            if all_fast {
                let operand = compile_binder_operand(
                    &mut self.h.telescopes.apps,
                    self.p,
                    decl_ix,
                    dom_e,
                    param_slice,
                    arity,
                );
                if operand == OP_FALLBACK {
                    all_fast = false;
                    self.h.telescopes.binders.truncate(binder_start);
                    self.h.telescopes.apps.truncate(apps_start);
                } else {
                    self.h
                        .telescopes
                        .binders
                        .push(TeleBinder { operand, dom_e });
                }
            }
            cur = node.b();
            arity += 1;
        }

        let ret_slot = self.p.node(cur);
        let ret_node = ret_slot.expr();
        let ret_uses = ret_slot.uses;
        let (mut ret_kind, ret_a, ret_b) = match ret_node.tag() {
            TAG_BVAR if (ret_node.b() as usize) < arity => (RET_BVAR, ret_node.b(), 0),
            TAG_SORT => {
                let lvl = ret_node.b();
                let (k, pidx) = classify_level_node(self.p.levels, lvl, param_slice);
                match k {
                    LVL_ZERO1 => (RET_SORT_PROP, 0, 0),
                    LVL_ONE1 => (RET_SORT_ONE, 0, 0),
                    LVL_PARAM1 => (RET_SORT_PARAM, u32::from(pidx), 0),
                    LVL_SUCC_PARAM1 => (RET_SORT_SUCC_PARAM, u32::from(pidx), 0),
                    _ => (RET_SORT_GENERAL, lvl, 0),
                }
            }
            TAG_CONST
                if ret_node.b() == 0
                    && valid_const_in_decl_type(self.p, decl_ix, ret_node.a(), 0) =>
            {
                (RET_MONO_CONST, ret_node.a(), 0)
            }
            TAG_CONST
                if ret_node.b() != 0
                    && valid_const_in_decl_type(self.p, decl_ix, ret_node.a(), ret_node.b())
                    && level_list_declared_in(self.p, ret_node.b(), param_slice) =>
            {
                (RET_POLY_CONST, ret_node.a(), ret_node.b())
            }
            TAG_APP => {
                if let Some(tapp) =
                    try_compile_flat_app(self.p, decl_ix, cur, param_slice, arity, 8)
                {
                    if tapp.lvl_kind != LVL_GENERAL {
                        let app_idx = self.h.telescopes.apps.len() as u32;
                        self.h.telescopes.apps.push(tapp);
                        (RET_APP_CONST, app_idx, 0)
                    } else {
                        (RET_EXPR, cur, ret_uses)
                    }
                } else {
                    (RET_EXPR, cur, ret_uses)
                }
            }
            _ => (RET_EXPR, cur, ret_uses),
        };
        if ret_kind == RET_EXPR && (ret_uses & BVAR_MASK) != 0 && bf_ret_enabled() {
            let mut fuel = 32u8;
            if is_def_body_binder_free(self.p.nodes, cur, arity, 16, &mut fuel) {
                ret_kind = RET_BINDER_FREE;
            }
        }

        let id = self.h.telescopes.headers.len() as u32;
        let hdr = TeleHeader {
            binder_start: binder_start as u32,
            ret_a,
            ret_b,
            ret_e: cur,
            root_pi,
            arity: arity as u16,
            ret_kind,
            all_binders_fast: u8::from(all_fast),
        };
        self.h.telescopes.headers.push(hdr);
        self.h.telescopes.slow_hits.push(0);
        self.h.telescopes.decl_ixs.push(decl_ix as u32);
        debug_assert_eq!(
            self.h.telescopes.headers.len(),
            self.h.telescopes.slow_hits.len()
        );
        self.h.telescopes.by_decl[decl_ix] = id;
        self.publish_shared_telescope(decl_ix, hdr, binder_start, apps_start);
        id
    }

    #[inline(always)]
    fn slot_non_failing(&self, mut env: Env, mut i: u32) -> Option<V> {
        if i < 8 {
            let v = self.h.env[env as usize].slots[i as usize];
            return (v != 0).then_some(v);
        }
        if i >= env {
            return None;
        }
        while i >= 8 {
            env = self.h.env[env as usize].out8;
            i -= 8;
        }
        let v = self.h.env[env as usize].slots[i as usize];
        (v != 0).then_some(v)
    }

    #[inline(always)]
    fn tele_sub(&mut self, params: List, us: List, sub: &mut u32) -> u32 {
        if *sub == u32::MAX {
            *sub = self.h.levels.bind(params, us);
        }
        *sub
    }

    #[inline(always)]
    fn match_tele_level_list(
        &mut self,
        act_us: List,
        tapp: &TeleApp,
        params: List,
        us: List,
        sub: &mut u32,
    ) -> Option<bool> {
        match tapp.lvl_kind {
            LVL_MONO => Some(act_us == 0),
            LVL_ZERO1 => Some(act_us == crate::level::Levels::LIST_ZERO1),
            LVL_ONE1 => Some(act_us == crate::level::Levels::LIST_ONE1),
            LVL_PARAM1 => {
                if (us & flk_ir::src_ir::SINGLETON_BIT) != 0 {
                    Some(act_us == us)
                } else {
                    let us_slice = self.h.levels.lists.get(us);
                    if us_slice.len() == 1 {
                        Some(act_us == us)
                    } else {
                        let u0 = us_slice[tapp.lvl_p0 as usize];
                        Some(self.h.levels.is_singleton_list(act_us, u0))
                    }
                }
            }
            LVL_SUCC_PARAM1 => {
                let u0 = self.h.levels.list_elem(us, tapp.lvl_p0 as usize);
                let act_u = if (act_us & flk_ir::src_ir::SINGLETON_BIT) != 0 {
                    act_us & !flk_ir::src_ir::SINGLETON_BIT
                } else {
                    let s = self.h.levels.lists.get(act_us);
                    if s.len() != 1 {
                        return Some(false);
                    }
                    s[0]
                };
                Some(matches!(self.h.levels.view_node(act_u), LevelView::Succ(x) if x == u0))
            }
            LVL_PARAM2 => {
                let us_slice = self.h.levels.lists.get(us);
                if us_slice.len() == 2 && tapp.lvl_p0 == 0 && tapp.lvl_p1 == 1 {
                    Some(act_us == us)
                } else {
                    let u0 = us_slice[tapp.lvl_p0 as usize];
                    let u1 = us_slice[tapp.lvl_p1 as usize];
                    let s = self.h.levels.lists.get(act_us);
                    Some(s.len() == 2 && s[0] == u0 && s[1] == u1)
                }
            }
            _ => {
                let s = self.tele_sub(params, us, sub);
                let exp = match self.h.levels.apply(self.p, tapp.src_lvl_list, s) {
                    Ok(l) => l,
                    Err(err) => {
                        self.fail_v(err);
                        return None;
                    }
                };
                Some(act_us == exp)
            }
        }
    }

    #[inline(always)]
    fn eval_tele_level_list(
        &mut self,
        tapp: &TeleApp,
        params: List,
        us: List,
        sub: &mut u32,
    ) -> Option<List> {
        match tapp.lvl_kind {
            LVL_MONO => Some(0),
            LVL_ZERO1 => Some(crate::level::Levels::LIST_ZERO1),
            LVL_ONE1 => Some(crate::level::Levels::LIST_ONE1),
            LVL_PARAM1 => {
                if (us & flk_ir::src_ir::SINGLETON_BIT) != 0 {
                    Some(us)
                } else {
                    let us_slice = self.h.levels.lists.get(us);
                    if us_slice.len() == 1 {
                        Some(us)
                    } else {
                        let u0 = us_slice[tapp.lvl_p0 as usize];
                        Some(self.h.levels.intern_singleton(u0))
                    }
                }
            }
            LVL_SUCC_PARAM1 => {
                let u0 = self.h.levels.list_elem(us, tapp.lvl_p0 as usize);
                let su0 = self.h.levels.succ(u0);
                Some(self.h.levels.intern_singleton(su0))
            }
            LVL_PARAM2 => {
                let us_slice = self.h.levels.lists.get(us);
                if us_slice.len() == 2 && tapp.lvl_p0 == 0 && tapp.lvl_p1 == 1 {
                    Some(us)
                } else {
                    let u0 = us_slice[tapp.lvl_p0 as usize];
                    let u1 = us_slice[tapp.lvl_p1 as usize];
                    Some(self.h.levels.intern_pair(u0, u1))
                }
            }
            _ => {
                let s = self.tele_sub(params, us, sub);
                match self.h.levels.apply(self.p, tapp.src_lvl_list, s) {
                    Ok(l) => Some(l),
                    Err(err) => {
                        self.fail_v(err);
                        None
                    }
                }
            }
        }
    }

    #[inline(always)]
    fn unwrap_tele_pi(&self, actual: V) -> Option<(V, crate::Scope)> {
        if let Val::Pi(act_d, act_s) = self.node(actual) {
            return Some((act_d, act_s));
        }
        if self.transparency == TransparencyMode::All && !self.verify_active() {
            let wh = self.h.slots[actual as usize].memo.wh;
            if wh != 0 && (wh & ABS) == 0 {
                if let Val::Pi(act_d, act_s) = self.node(wh) {
                    return Some((act_d, act_s));
                }
            }
        }
        None
    }

    #[inline(always)]
    fn abs_scope_non_dep(&self, act_s: crate::Scope) -> bool {
        let local_v = act_s.0 & !ABS;
        let body = act_s.1;
        body < local_v
            || matches!(
                self.node(local_v),
                Val::Local(i, _) if crate::locals::absent(self.top(body), i)
            )
    }

    #[inline(always)]
    fn match_tele_arrow_prop(&self, actual: V, exp_dom: V) -> bool {
        let Some((act_d, act_s)) = self.unwrap_tele_pi(actual) else {
            return false;
        };
        if act_d != exp_dom {
            return false;
        }
        if (act_s.0 & ABS) == 0 {
            let bn = self.p.node(act_s.0).expr();
            bn.tag() == TAG_SORT && bn.b() == 0
        } else {
            act_s.1 == 1
        }
    }

    #[inline(always)]
    fn match_tele_arrow_bvar(&self, actual: V, exp_dom: V, exp_cod: V) -> bool {
        let Some((act_d, act_s)) = self.unwrap_tele_pi(actual) else {
            return false;
        };
        if act_d != exp_dom {
            return false;
        }
        if (act_s.0 & ABS) == 0 {
            let bn = self.p.node(act_s.0).expr();
            if bn.tag() == TAG_BVAR && bn.b() >= 1 {
                return self.slot_non_failing(act_s.1, bn.b() - 1) == Some(exp_cod);
            }
            false
        } else {
            act_s.1 == exp_cod && self.abs_scope_non_dep(act_s)
        }
    }

    /// Out-of-line rescue for `ARROW_PROP` / `ARROW_BVAR` misses involving `uf_same` on domain or
    /// codomain, `ABS` scopes with `uf_same`, or non-`BVar` non-dependent codomains
    /// (`(bslot.uses & 1) == 0`) evaluated via `inst_v(act_s, 1)`.
    fn rescue_tele_arrow_miss(
        &mut self,
        op: u32,
        actual: V,
        start: usize,
        k: usize,
    ) -> Option<bool> {
        let Some((act_d, act_s)) = self.unwrap_tele_pi(actual) else {
            return Some(false);
        };
        let pure_uf = self.transparency == TransparencyMode::All && !self.verify_bypass_eq();
        let (exp_dom, exp_cod) = if op >= ARROW_PROP_BASE {
            (
                self.h.args[start + k - 1 - (op - ARROW_PROP_BASE) as usize],
                1,
            )
        } else {
            let code = op - ARROW_BVAR_BASE;
            (
                self.h.args[start + k - 1 - (code >> 5) as usize],
                self.h.args[start + k - 1 - (code & 31) as usize],
            )
        };
        if act_d != exp_dom && !(pure_uf && self.h.uf_same(act_d, exp_dom)) {
            return Some(false);
        }
        if (act_s.0 & ABS) == 0 {
            let bslot = self.p.node(act_s.0);
            let bn = bslot.expr();
            if op >= ARROW_PROP_BASE && bn.tag() == TAG_SORT && bn.b() == 0 {
                return Some(true);
            }
            if bn.tag() == TAG_BVAR && bn.b() >= 1 {
                return Some(
                    self.slot_non_failing(act_s.1, bn.b() - 1)
                        .is_some_and(|act_cod| {
                            act_cod == exp_cod || (pure_uf && self.h.uf_same(act_cod, exp_cod))
                        }),
                );
            }
            if (bslot.uses & 1) == 0 {
                let cod = self.inst_v(act_s, 1);
                if cod == 0 {
                    return None;
                }
                return Some(cod == exp_cod || (pure_uf && self.h.uf_same(cod, exp_cod)));
            }
            Some(false)
        } else {
            let body = act_s.1;
            if body == exp_cod || (pure_uf && self.h.uf_same(body, exp_cod)) {
                return Some(self.abs_scope_non_dep(act_s));
            }
            Some(false)
        }
    }

    /// Check `actual` against flat `TeleApp`: fast exact/E-graph match first, then zero-allocation
    /// same-head argument congruence before ever materializing `dom` via `gather_tele_app`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn check_tele_app(
        &mut self,
        tapp: TeleApp,
        x: V,
        actual: V,
        start: usize,
        k: usize,
        params: List,
        us: List,
        sub: &mut u32,
    ) -> bool {
        if let Val::App(act_h, act_s, act_len) = self.node(actual) {
            if act_len == u32::from(tapp.arity) {
                if let Val::Const(an, a_us) = self.node(act_h) {
                    if an == tapp.head_name {
                        let Some(lvl_ok) = self.match_tele_level_list(a_us, &tapp, params, us, sub)
                        else {
                            return false;
                        };
                        if lvl_ok {
                            let act_base = act_s as usize;
                            let reg_top = (start + k).wrapping_sub(1);
                            let mut ops = tapp.bvars;
                            let pure_uf = self.transparency == TransparencyMode::All;
                            let mut first_diff = tapp.arity as usize;
                            for j in 0..tapp.arity as usize {
                                let bv = (ops & 0xFF) as usize;
                                ops >>= 8;
                                let a = self.h.args[act_base + j];
                                let b = self.h.args[reg_top - bv];
                                if a != b && !(pure_uf && self.h.uf_same(a, b)) {
                                    first_diff = j;
                                    break;
                                }
                            }
                            if first_diff == tapp.arity as usize {
                                return true;
                            }
                            // Same head, arity, and exact levels: verify remaining mismatching
                            // arguments directly by congruence without allocating `dom`!
                            if self.check_tele_app_congruence(tapp, act_base, reg_top, first_diff) {
                                return true;
                            }
                            if self.last_err.is_some() {
                                return false;
                            }
                        }
                    }
                }
            }
        }
        let dom = self.gather_tele_app(tapp, start, k, params, us, sub);
        if dom == 0 {
            return false;
        }
        self.verify_eq_or_mismatch(x, actual, dom)
    }

    #[inline(never)]
    fn check_tele_app_congruence(
        &mut self,
        tapp: TeleApp,
        act_base: usize,
        reg_top: usize,
        first_diff: usize,
    ) -> bool {
        let mut ops = tapp.bvars >> (8 * first_diff);
        for j in first_diff..tapp.arity as usize {
            let bv = (ops & 0xFF) as usize;
            ops >>= 8;
            let a = self.h.args[act_base + j];
            let b = self.h.args[reg_top - bv];
            if a != b {
                let Some(eq) = self.eq_opt(a, b) else {
                    return false;
                };
                if !eq {
                    return false;
                }
            }
        }
        true
    }

    #[inline(never)]
    fn gather_tele_app(
        &mut self,
        tapp: TeleApp,
        start: usize,
        k: usize,
        params: List,
        us: List,
        sub: &mut u32,
    ) -> V {
        let Some(exp_us) = self.eval_tele_level_list(&tapp, params, us, sub) else {
            return 0;
        };
        let head = self.v_const(tapp.head_name, exp_us);
        let reg_top = (start + k).wrapping_sub(1);
        let ops = tapp.bvars;
        match tapp.arity {
            1 => {
                let a0 = self.h.args[reg_top - (ops & 0xFF) as usize];
                self.reg1(head, a0)
            }
            2 => {
                let a0 = self.h.args[reg_top - (ops & 0xFF) as usize];
                let a1 = self.h.args[reg_top - ((ops >> 8) & 0xFF) as usize];
                self.reg2(head, a0, a1)
            }
            3 => {
                let a = [
                    self.h.args[reg_top - (ops & 0xFF) as usize],
                    self.h.args[reg_top - ((ops >> 8) & 0xFF) as usize],
                    self.h.args[reg_top - ((ops >> 16) & 0xFF) as usize],
                ];
                self.reg_fixed(head, &a)
            }
            4 => {
                let a = [
                    self.h.args[reg_top - (ops & 0xFF) as usize],
                    self.h.args[reg_top - ((ops >> 8) & 0xFF) as usize],
                    self.h.args[reg_top - ((ops >> 16) & 0xFF) as usize],
                    self.h.args[reg_top - ((ops >> 24) & 0xFF) as usize],
                ];
                self.reg_fixed(head, &a)
            }
            n => {
                let mut buf = [0u32; 8];
                let mut o = ops;
                for slot in buf.iter_mut().take(n as usize) {
                    *slot = self.h.args[reg_top - (o & 0xFF) as usize];
                    o >>= 8;
                }
                self.apps_non_app_5plus(head, &buf[..n as usize])
            }
        }
    }

    #[inline]
    pub(crate) fn build_sparse_ret_env(
        &mut self,
        uses: u32,
        start: usize,
        k: usize,
        params: List,
        us: List,
    ) -> Env {
        let root_env = if (uses & OPEN_LEVELS) != 0 {
            self.root(params, us)
        } else {
            0
        };
        if (uses & BVAR_MASK) == 0 || k == 0 {
            return root_env;
        }
        let mut env = root_env;
        if (uses & HIGH_USE) == 0 {
            let need = uses & BVAR_MASK;
            let max_bvar = (u32::BITS - 1 - need.leading_zeros()) as usize;
            if max_bvar < k {
                let reg_top = (start + k).wrapping_sub(1);
                for bv in (0..=max_bvar).rev() {
                    if (need & (1u32 << bv)) != 0 {
                        let slot = self.h.args[reg_top - bv];
                        env = self.push(env, slot);
                    } else {
                        let p = self.h.env[env as usize].pad;
                        env = if p != 0 { p } else { self.push_pad_miss(env) };
                    }
                }
                return env;
            }
        }
        for j in 0..k {
            let x = self.h.args[start + j];
            env = self.push(env, x);
        }
        env
    }

    #[inline(never)]
    fn fail_type_mismatch(&mut self, x: V, actual: V, expected: V) -> bool {
        let x_s = self.pretty_val_diagnostic(x, 5);
        let actual_s = self.pretty_val_diagnostic(actual, 6);
        let expected_s = self.pretty_val_diagnostic(expected, 6);
        self.fail_v(V2Error::invalid(
            "TYPE_MISMATCH",
            format!("type mismatch: {x_s} has type {actual_s} but expected {expected_s}"),
        ));
        false
    }

    #[inline(always)]
    fn verify_eq_or_mismatch(&mut self, x: V, actual: V, expected: V) -> bool {
        if actual == expected {
            return true;
        }
        let Some(eq) = self.eq_opt(actual, expected) else {
            return false;
        };
        if !eq {
            return self.fail_type_mismatch(x, actual, expected);
        }
        true
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn check_binder_leaf_miss(
        &mut self,
        binder: TeleBinder,
        x: V,
        actual: V,
        start: usize,
        k: usize,
        params: List,
        us: List,
        sub: &mut u32,
    ) -> bool {
        let op = binder.operand;
        let dom = if op >= MONO_BASE {
            self.v_const(op - MONO_BASE, 0)
        } else if op >= SORT_PROP {
            let exp_u: U = if op == SORT_PROP {
                0
            } else if op == SORT_ONE {
                1
            } else if op < SORT_SUCC_PARAM_BASE {
                self.h.levels.list_elem(us, (op - SORT_PARAM_BASE) as usize)
            } else if op < SORT_GENERAL_BASE {
                let u0 = self
                    .h
                    .levels
                    .list_elem(us, (op - SORT_SUCC_PARAM_BASE) as usize);
                self.h.levels.succ(u0)
            } else {
                let s = self.tele_sub(params, us, sub);
                match self.h.levels.instantiate(self.p, op - SORT_GENERAL_BASE, s) {
                    Ok(u) => u,
                    Err(err) => {
                        self.fail_v(err);
                        return false;
                    }
                }
            };
            let act_sort_u = if let Val::Sort(act_u) = self.node(actual) {
                Some(act_u)
            } else if self.transparency == TransparencyMode::All && !self.verify_active() {
                let wh = self.h.slots[actual as usize].memo.wh;
                if wh != 0 && (wh & ABS) == 0 {
                    if let Val::Sort(act_u) = self.node(wh) {
                        Some(act_u)
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };
            if let Some(act_u) = act_sort_u {
                let eq = if act_u == exp_u {
                    true
                } else {
                    match self.h.levels.eq(act_u, exp_u) {
                        Ok(b) => b,
                        Err(err) => {
                            self.fail_v(err);
                            return false;
                        }
                    }
                };
                if eq {
                    if self.verify_active() {
                        if let Err(err) =
                            self.verify_tele_pat_hit(binder.dom_e, actual, start, k, params, us)
                        {
                            self.fail_v(err);
                            return false;
                        }
                    }
                    return true;
                }
                let dom = self.v(Val::Sort(exp_u));
                return self.fail_type_mismatch(x, actual, dom);
            }
            self.v(Val::Sort(exp_u))
        } else {
            if op >= ARROW_BVAR_BASE {
                match self.rescue_tele_arrow_miss(op, actual, start, k) {
                    Some(true) => {
                        if self.verify_active() {
                            if let Err(err) =
                                self.verify_tele_pat_hit(binder.dom_e, actual, start, k, params, us)
                            {
                                self.fail_v(err);
                                return false;
                            }
                        }
                        return true;
                    }
                    None => return false,
                    Some(false) => {}
                }
            }
            let slot = self.p.node(binder.dom_e);
            let env = self.build_sparse_ret_env(slot.uses, start, k, params, us);
            self.eval_loaded_non_bvar_v(binder.dom_e, slot.expr(), slot.uses, env)
        };
        if dom == 0 {
            return false;
        }
        self.verify_eq_or_mismatch(x, actual, dom)
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn check_binder_lam_or_let(
        &mut self,
        binder: TeleBinder,
        x: V,
        start: usize,
        k: usize,
        params: List,
        us: List,
        sub: &mut u32,
    ) -> bool {
        let op = binder.operand;
        let dom = if op < APP_BASE {
            self.h.args[start + k - 1 - op as usize]
        } else if op < OP_PAT_BASE {
            let tapp = self.h.telescopes.apps[(op - APP_BASE) as usize];
            self.gather_tele_app(tapp, start, k, params, us, sub)
        } else if op >= MONO_BASE {
            self.v_const(op - MONO_BASE, 0)
        } else {
            let slot = self.p.node(binder.dom_e);
            let env = self.build_sparse_ret_env(slot.uses, start, k, params, us);
            self.eval_loaded_non_bvar_v(binder.dom_e, slot.expr(), slot.uses, env)
        };
        if dom == 0 {
            return false;
        }
        self.check_ok(x, dom)
    }

    #[inline(always)]
    pub(crate) fn compute_tele_return_head_uncached(
        &mut self,
        hdr: TeleHeader,
        params: List,
        us: List,
        sub: &mut u32,
    ) -> V {
        match hdr.ret_kind {
            RET_SORT_PARAM => {
                let u0 = self.h.levels.list_elem(us, hdr.ret_a as usize);
                self.v(Val::Sort(u0))
            }
            RET_SORT_SUCC_PARAM => {
                let u0 = self.h.levels.list_elem(us, hdr.ret_a as usize);
                let su0 = self.h.levels.succ(u0);
                self.v(Val::Sort(su0))
            }
            RET_SORT_GENERAL => {
                let s = self.tele_sub(params, us, sub);
                match self.h.levels.instantiate(self.p, hdr.ret_a, s) {
                    Ok(u) => self.v(Val::Sort(u)),
                    Err(err) => self.fail_v(err),
                }
            }
            RET_POLY_CONST => {
                let s = self.tele_sub(params, us, sub);
                match self.h.levels.apply(self.p, hdr.ret_b, s) {
                    Ok(exp_us) => self.v_const(hdr.ret_a, exp_us),
                    Err(err) => self.fail_v(err),
                }
            }
            _ => 0,
        }
    }

    #[inline(never)]
    fn eval_tele_return_head_miss(
        &mut self,
        f: V,
        hdr: TeleHeader,
        params: List,
        us: List,
        sub: &mut u32,
        slot_idx: usize,
    ) -> V {
        let ty = self.compute_tele_return_head_uncached(hdr, params, us, sub);
        if ty != 0 && !self.verify_bypass_v9_caches() {
            let cache = self
                .h
                .accel_l1
                .head_ret_cache
                .get_or_insert_with(WorkerAccelCache::alloc_head_ret_cache);
            cache[slot_idx] = (f, ty);
        }
        ty
    }

    #[inline(always)]
    fn eval_tele_return_head_cached(
        &mut self,
        f: V,
        hdr: TeleHeader,
        params: List,
        us: List,
        sub: &mut u32,
    ) -> V {
        let slot_idx = (f.wrapping_mul(0x9e37_79b9) >> (32 - HEAD_RET_BITS)) as usize;
        if !self.verify_bypass_v9_caches() {
            if let Some(cache) = self.h.accel_l1.head_ret_cache.as_deref() {
                let entry = cache[slot_idx];
                if entry.0 == f {
                    if self.verify_active() {
                        if let Err(err) = self.verify_head_ret_hit(f, hdr, params, us, entry.1) {
                            return self.fail_v(err);
                        }
                    }
                    return entry.1;
                }
            }
        }
        self.eval_tele_return_head_miss(f, hdr, params, us, sub, slot_idx)
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn eval_tele_return(
        &mut self,
        f: V,
        decl_ix: usize,
        hdr: TeleHeader,
        steps: usize,
        start: usize,
        params: List,
        us: List,
        sub: &mut u32,
    ) -> V {
        if steps == hdr.arity as usize {
            match hdr.ret_kind {
                RET_BVAR => self.h.args[start + steps - 1 - hdr.ret_a as usize],
                RET_SORT_PROP => 1,
                RET_SORT_ONE => 2,
                RET_SORT_PARAM => {
                    let u0 = self.h.levels.list_elem(us, hdr.ret_a as usize);
                    if u0 <= 1 {
                        u0 + 1
                    } else {
                        self.eval_tele_return_head_cached(f, hdr, params, us, sub)
                    }
                }
                RET_SORT_SUCC_PARAM => {
                    let u0 = self.h.levels.list_elem(us, hdr.ret_a as usize);
                    if u0 == 0 {
                        2
                    } else {
                        self.eval_tele_return_head_cached(f, hdr, params, us, sub)
                    }
                }
                RET_SORT_GENERAL | RET_POLY_CONST => {
                    self.eval_tele_return_head_cached(f, hdr, params, us, sub)
                }
                RET_MONO_CONST => self.v_const(hdr.ret_a, 0),
                RET_APP_CONST => {
                    let tapp = self.h.telescopes.apps[hdr.ret_a as usize];
                    self.gather_tele_app(tapp, start, steps, params, us, sub)
                }
                RET_BINDER_FREE if self.depth < NATIVE_DEPTH_LIMIT => {
                    if let Some(v) = self
                        .try_eval_ret_plan_args_v(decl_ix, hdr.ret_e, steps, start, params, us, sub)
                    {
                        return v;
                    }
                    let root = if (hdr.ret_b & OPEN_LEVELS) != 0 {
                        self.root(params, us)
                    } else {
                        0
                    };
                    let expr = self.p.node(hdr.ret_e).expr();
                    self.eval_binder_free_loaded_v(hdr.ret_e, expr, hdr.ret_b, root, start, steps)
                }
                _ => {
                    if let Some(v) = self
                        .try_eval_ret_plan_args_v(decl_ix, hdr.ret_e, steps, start, params, us, sub)
                    {
                        return v;
                    }
                    let env = self.build_sparse_ret_env(hdr.ret_b, start, steps, params, us);
                    let node = self.p.node(hdr.ret_e).expr();
                    if node.tag() == TAG_BVAR {
                        self.slot_v(env, node.b())
                    } else {
                        self.eval_loaded_non_bvar_v(hdr.ret_e, node, hdr.ret_b, env)
                    }
                }
            }
        } else {
            let mut rem_e = hdr.root_pi;
            for _ in 0..steps {
                rem_e = self.p.node(rem_e).expr().b();
            }
            let slot = self.p.node(rem_e);
            let env = self.build_sparse_ret_env(slot.uses, start, steps, params, us);
            self.eval_loaded_non_bvar_v(rem_e, slot.expr(), slot.uses, env)
        }
    }

    /// Zero-`Env` argument verifier for `all_binders_fast` telescopes in `infer_app_v::<true>`.
    /// Returns `(next_arg_idx, ty)` (`ty == 0` on error).
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn infer_app_tele_fast_verify(
        &mut self,
        f: V,
        decl_ix: usize,
        hdr: TeleHeader,
        params: List,
        us: List,
        start: usize,
        n: usize,
    ) -> (usize, V) {
        let steps = n.min(hdr.arity as usize);
        let binder_base = hdr.binder_start as usize;
        let mut sub = u32::MAX;

        // Checked leading-prefix cache (`GroupFact`) for `steps >= 3`:
        // skips re-verifying identical leading `(f, args[0..start_k])` tuples within one session.
        let use_prefix = steps >= 3
            && self.transparency == TransparencyMode::All
            && !self.allow_partials
            && !self.verify_bypass_v9_caches();
        let mut start_k = 0usize;
        let mut pfx_idx = 0usize;
        let mut pfx_arg0 = 0u32;
        if use_prefix {
            pfx_arg0 = self.h.args[start];
            let arg1 = self.h.args[start + 1];
            let h = ((u64::from(f) | (u64::from(pfx_arg0) << 32))
                .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                ^ u64::from(arg1))
            .wrapping_mul(0x9e37_79b9_7f4a_7c15);
            pfx_idx = (h >> (64 - FAST_PREFIX_BITS)) as usize;
            if let Some(cache) = self.h.accel_l1.fast_prefix_cache.as_deref() {
                let slot = cache[pfx_idx];
                if slot.gen == self.h.accel_l1.prefix_gen && slot.f == f && slot.arg0 == pfx_arg0 {
                    let ps = slot.prev_start as usize;
                    if self.h.args[ps + 1] == arg1 {
                        let lim = steps.min(slot.prev_steps as usize);
                        let cur_args = &self.h.args[start..start + lim];
                        let prev_args = &self.h.args[ps..ps + lim];
                        let mut k = 2usize;
                        while k < lim && cur_args[k] == prev_args[k] {
                            k += 1;
                        }
                        start_k = k;
                    }
                }
            }
            if start_k > 0 && self.verify_active() {
                if let Err(err) =
                    self.verify_fast_prefix_hit(f, decl_ix, hdr, params, us, start, start_k)
                {
                    return (start, self.fail_v(err));
                }
            }
        }

        for k in start_k..steps {
            let x = self.h.args[start + k];
            let binder = self.h.telescopes.binders[binder_base + k];
            let known = self.h.slots[x as usize].memo.ty;
            let actual = if known != 0 && (known & ABS) == 0 {
                if self.verify_active() {
                    if let Err(err) = self.verify_infer_hit(x, known) {
                        return (start + k, self.fail_v(err));
                    }
                }
                known
            } else if matches!(self.node(x), Val::Lam(..) | Val::Let(..)) {
                if !self.check_binder_lam_or_let(binder, x, start, k, params, us, &mut sub) {
                    return (start + k, 0);
                }
                continue;
            } else {
                let a = self.infer_v(x);
                if a == 0 {
                    return (start + k, 0);
                }
                a
            };

            let op = binder.operand;
            if op < APP_BASE {
                let expected = self.h.args[start + k - 1 - op as usize];
                if actual != expected && !self.verify_eq_or_mismatch(x, actual, expected) {
                    return (start + k, 0);
                }
            } else if op < OP_PAT_BASE {
                let tapp = self.h.telescopes.apps[(op - APP_BASE) as usize];
                if !self.check_tele_app(tapp, x, actual, start, k, params, us, &mut sub) {
                    return (start + k, 0);
                }
            } else if op < OP_FALLBACK {
                if !self.check_tele_pat(
                    op - OP_PAT_BASE,
                    binder,
                    x,
                    actual,
                    start,
                    k,
                    params,
                    us,
                    &mut sub,
                ) {
                    return (start + k, 0);
                }
            } else if op >= MONO_BASE {
                if !matches!(self.node(actual), Val::Const(an, 0) if an == op - MONO_BASE)
                    && !self
                        .check_binder_leaf_miss(binder, x, actual, start, k, params, us, &mut sub)
                {
                    return (start + k, 0);
                }
            } else if op >= SORT_PROP {
                let matched = if op == SORT_PROP {
                    actual == 1
                } else if op == SORT_ONE {
                    actual == 2
                } else if op < SORT_SUCC_PARAM_BASE {
                    matches!(self.node(actual), Val::Sort(act_u) if act_u == self.h.levels.list_elem(us, (op - SORT_PARAM_BASE) as usize))
                } else if op < SORT_GENERAL_BASE {
                    if let Val::Sort(act_u) = self.node(actual) {
                        let u0 = self
                            .h
                            .levels
                            .list_elem(us, (op - SORT_SUCC_PARAM_BASE) as usize);
                        matches!(self.h.levels.view_node(act_u), LevelView::Succ(inner) if inner == u0)
                    } else {
                        false
                    }
                } else {
                    false
                };
                if matched {
                    if self.verify_active() {
                        if let Err(err) =
                            self.verify_tele_pat_hit(binder.dom_e, actual, start, k, params, us)
                        {
                            self.fail_v(err);
                            return (start + k, 0);
                        }
                    }
                } else if !self
                    .check_binder_leaf_miss(binder, x, actual, start, k, params, us, &mut sub)
                {
                    return (start + k, 0);
                }
            } else {
                let matched = if op >= ARROW_PROP_BASE {
                    let exp_dom = self.h.args[start + k - 1 - (op - ARROW_PROP_BASE) as usize];
                    self.match_tele_arrow_prop(actual, exp_dom)
                } else {
                    let code = op - ARROW_BVAR_BASE;
                    let exp_dom = self.h.args[start + k - 1 - (code >> 5) as usize];
                    let exp_cod = self.h.args[start + k - 1 - (code & 31) as usize];
                    self.match_tele_arrow_bvar(actual, exp_dom, exp_cod)
                };
                if matched {
                    if self.verify_active() {
                        if let Err(err) =
                            self.verify_tele_pat_hit(binder.dom_e, actual, start, k, params, us)
                        {
                            self.fail_v(err);
                            return (start + k, 0);
                        }
                    }
                } else if !self
                    .check_binder_leaf_miss(binder, x, actual, start, k, params, us, &mut sub)
                {
                    return (start + k, 0);
                }
            }
        }

        if use_prefix && start_k < steps {
            let gen = self.h.accel_l1.prefix_gen;
            let cache = self
                .h
                .accel_l1
                .fast_prefix_cache
                .get_or_insert_with(WorkerAccelCache::alloc_fast_prefix_cache);
            cache[pfx_idx] = FastPrefixSlot {
                f,
                prev_start: start as u32,
                arg0: pfx_arg0,
                prev_steps: steps as u16,
                gen,
            };
        }

        let ty = self.eval_tele_return(f, decl_ix, hdr, steps, start, params, us, &mut sub);
        (start + steps, ty)
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn infer_app_slow_verify(
        &mut self,
        f: V,
        d: &DeclEntry,
        us: List,
        arity: u16,
        start: usize,
        end: usize,
    ) -> (usize, V) {
        // `if k < steps_cap && k < 12` relies on `MAX_TELE_ARITY >= 12` so `k == steps_cap < 12`
        // implies either `i == end` or `cur_expr.tag() != TAG_PI` (never re-entering the loop).
        const _: () = assert!(MAX_TELE_ARITY >= 12);
        let n = end - start;
        let steps_cap = n.min(arity as usize);
        let use_prefix = steps_cap >= 3
            && self.transparency == TransparencyMode::All
            && !self.allow_partials
            && !self.verify_bypass_v9_caches();
        let mut pfx_idx = 0usize;
        let mut pfx_arg0 = 0u32;
        let mut start_k = 0usize;
        let mut local_envs = [0u32; 12];
        let mut e = d.ty;
        let mut env: Env = 0;

        if use_prefix {
            pfx_arg0 = self.h.args[start];
            let arg1 = self.h.args[start + 1];
            let h = ((u64::from(f) | (u64::from(pfx_arg0) << 32))
                .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                ^ u64::from(arg1))
            .wrapping_mul(0x9e37_79b9_7f4a_7c15);
            pfx_idx = (h >> (64 - SLOW_PREFIX_BITS)) as usize;
            if let Some(cache) = self.h.accel_l1.slow_prefix_cache.as_deref() {
                let slot = &cache[pfx_idx];
                if slot.gen == self.h.accel_l1.prefix_gen && slot.f == f && slot.arg0 == pfx_arg0 {
                    let ps = slot.prev_start as usize;
                    if self.h.args[ps + 1] == arg1 {
                        let lim = steps_cap.min(slot.saved_len as usize);
                        let cur_args = &self.h.args[start..start + lim];
                        let prev_args = &self.h.args[ps..ps + lim];
                        let mut k = 2usize;
                        while k < lim && cur_args[k] == prev_args[k] {
                            k += 1;
                        }
                        start_k = k;
                        if k < steps_cap && k < 12 {
                            local_envs = slot.envs;
                        }
                        env = slot.envs[k - 1];
                        for _ in 0..k {
                            e = self.p.node(e).expr().b();
                        }
                    }
                }
            }
            if start_k > 0 && self.verify_active() {
                if let Err(err) = self.verify_slow_prefix_hit(d, us, start, start_k, pfx_idx, env) {
                    return (start, self.fail_v(err));
                }
            }
        }

        let first_node = self.p.node(e);
        let mut cur_expr = first_node.expr();
        let mut cur_uses = first_node.uses;
        if start_k == 0 {
            env = if (cur_uses & OPEN_LEVELS) != 0 {
                self.root(d.params, us)
            } else {
                0
            };
        }
        let mut peeled = start_k;
        let mut i = start + start_k;
        while i < end && cur_expr.tag() == TAG_PI {
            let x = self.h.args[i];
            let dom_e = cur_expr.a();
            let dn = self.p.node(dom_e);
            let dexpr = dn.expr();
            let dom = if dexpr.tag() == TAG_BVAR {
                let idx = dexpr.b() as usize;
                if idx < peeled {
                    self.h.args[start + peeled - 1 - idx]
                } else {
                    self.slot_v(env, dexpr.b())
                }
            } else {
                self.eval_loaded_non_bvar_v(dom_e, dexpr, dn.uses, env)
            };
            if dom == 0 || !self.check_ok(x, dom) {
                return (i, 0);
            }
            e = cur_expr.b();
            peeled += 1;
            i += 1;
            let en = self.p.node(e);
            cur_expr = en.expr();
            cur_uses = en.uses;
            if (cur_uses & (BVAR_MASK | OPEN_LEVELS)) == 0 {
                env = 0;
            } else {
                if peeled == 1 && (cur_uses & OPEN_LEVELS) == 0 {
                    env = 0;
                }
                env = self.extend_with_uses(env, x, cur_uses);
            }
            if use_prefix && peeled <= 12 {
                local_envs[peeled - 1] = env;
            }
        }
        if use_prefix && peeled >= 2 && peeled > start_k && start_k < 12 {
            let gen = self.h.accel_l1.prefix_gen;
            let saved = peeled.min(12) as u8;
            let cache = self
                .h
                .accel_l1
                .slow_prefix_cache
                .get_or_insert_with(WorkerAccelCache::alloc_slow_prefix_cache);
            cache[pfx_idx] = SlowPrefixSlot {
                f,
                prev_start: start as u32,
                arg0: pfx_arg0,
                gen,
                saved_len: saved,
                _pad: 0,
                envs: local_envs,
            };
        }
        let ty = if cur_expr.tag() == TAG_BVAR {
            let idx = cur_expr.b() as usize;
            if idx < peeled {
                self.h.args[start + peeled - 1 - idx]
            } else {
                self.slot_v(env, cur_expr.b())
            }
        } else {
            self.eval_loaded_non_bvar_v(e, cur_expr, cur_uses, env)
        };
        (i, ty)
    }

    /// Cold replay helper for `--features verify-caches` auditing of `slow_prefix_cache` hits:
    /// re-verifies `args[start..start + count]` from scratch and returns all `count` per-step
    /// `Env`s (`envs[0..count]`).
    #[cfg(any(test, feature = "verify-caches"))]
    #[cold]
    #[inline(never)]
    pub(crate) fn replay_slow_prefix_envs(
        &mut self,
        d: &DeclEntry,
        us: List,
        start: usize,
        count: usize,
    ) -> R<[Env; 12]> {
        if count == 0 || count > 12 {
            return Err(V2Error::invalid(
                "CACHE_VERIFY_MISMATCH",
                format!("slow_prefix_cache hit has invalid prefix length {count}"),
            ));
        }
        let mut envs = [0u32; 12];
        let mut e = d.ty;
        let first_node = self.p.node(e);
        let mut cur_expr = first_node.expr();
        let mut cur_uses = first_node.uses;
        let mut env = if (cur_uses & OPEN_LEVELS) != 0 {
            self.root(d.params, us)
        } else {
            0
        };
        for peeled in 0..count {
            if cur_expr.tag() != TAG_PI {
                return Err(V2Error::invalid(
                    "CACHE_VERIFY_MISMATCH",
                    "slow_prefix_cache hit exceeded Pi arity during replay",
                ));
            }
            let x = self.h.args[start + peeled];
            let dom_e = cur_expr.a();
            let dn = self.p.node(dom_e);
            let dexpr = dn.expr();
            let dom = if dexpr.tag() == TAG_BVAR {
                let idx = dexpr.b() as usize;
                if idx < peeled {
                    self.h.args[start + peeled - 1 - idx]
                } else {
                    self.slot_v(env, dexpr.b())
                }
            } else {
                self.eval_loaded_non_bvar_v(dom_e, dexpr, dn.uses, env)
            };
            if dom == 0 || !self.check_ok(x, dom) {
                return Err(self.take_err());
            }
            e = cur_expr.b();
            let en = self.p.node(e);
            cur_expr = en.expr();
            cur_uses = en.uses;
            if (cur_uses & (BVAR_MASK | OPEN_LEVELS)) == 0 {
                env = 0;
            } else {
                if peeled == 0 && (cur_uses & OPEN_LEVELS) == 0 {
                    env = 0;
                }
                env = self.extend_with_uses(env, x, cur_uses);
            }
            envs[peeled] = env;
        }
        Ok(envs)
    }

    /// Compiled-telescope return-type synthesis for `infer_app_v::<false>` (`known_type_v`).
    #[inline(always)]
    pub(crate) fn infer_app_tele_known(
        &mut self,
        f: V,
        tele_id: u32,
        params: List,
        us: List,
        start: usize,
        n: usize,
    ) -> (usize, V) {
        let hdr = self.h.telescopes.headers[tele_id as usize];
        let decl_ix = self.h.telescopes.decl_ixs[tele_id as usize] as usize;
        let steps = n.min(hdr.arity as usize);
        let mut sub = u32::MAX;
        let ty = self.eval_tele_return(f, decl_ix, hdr, steps, start, params, us, &mut sub);
        (start + steps, ty)
    }

    #[inline(always)]
    pub(crate) fn maybe_promote_slow_telescope(
        &mut self,
        tele_id: u32,
        decl_ix: usize,
        hdr: TeleHeader,
        params: List,
    ) -> TeleHeader {
        let tid = tele_id as usize;
        let hits = self.h.telescopes.slow_hits[tid];
        if hits == u8::MAX {
            return hdr;
        }
        let next = hits + 1;
        self.h.telescopes.slow_hits[tid] = next;
        if next < HOT_PROMOTE_CALLS {
            return hdr;
        }
        self.promote_slow_telescope_cold(tele_id, decl_ix, params)
    }

    #[cold]
    #[inline(never)]
    fn promote_slow_telescope_cold(
        &mut self,
        tele_id: u32,
        decl_ix: usize,
        params: List,
    ) -> TeleHeader {
        let tid = tele_id as usize;
        if !pat_enabled()
            || (!promote_ret_expr_enabled() && self.h.telescopes.headers[tid].ret_kind == RET_EXPR)
        {
            self.h.telescopes.slow_hits[tid] = u8::MAX;
            return self.h.telescopes.headers[tid];
        }
        let hdr = self.h.telescopes.headers[tid];
        if let Ok(opt_hdr) =
            self.try_import_or_bump_shared_tele_promo(tele_id, decl_ix, hdr, HOT_PROMOTE_CALLS)
        {
            return match opt_hdr {
                Some(new_hdr) => new_hdr,
                None => {
                    // Reset local counter so contested workers re-poll L2 every
                    // `HOT_PROMOTE_CALLS` calls instead of saturating to `u8::MAX`.
                    self.h.telescopes.slow_hits[tid] = 0;
                    hdr
                }
            };
        }
        let arity = hdr.arity as usize;
        let param_slice = self.p.decl_lists.get(params);
        let binder_mark = self.h.telescopes.binders.len();
        let apps_mark = self.h.telescopes.apps.len();
        let pats_mark = self.h.telescopes.pats.len();

        let mut cur = hdr.root_pi;
        let mut ok = true;
        for depth in 0..arity {
            let node = self.p.node(cur).expr();
            if node.tag() != TAG_PI {
                ok = false;
                break;
            }
            let dom_e = node.a();
            let mut operand = compile_binder_operand(
                &mut self.h.telescopes.apps,
                self.p,
                decl_ix,
                dom_e,
                param_slice,
                depth,
            );
            if operand == OP_FALLBACK
                && (self.h.telescopes.pats.len() as u32) < (OP_FALLBACK - OP_PAT_BASE - 64)
            {
                let pat_root = self.h.telescopes.pats.len();
                self.h.telescopes.pats.push(TelePatNode::default());
                let mut fuel = MAX_PAT_NODES;
                if compile_pat_into_slot(
                    &mut self.h.telescopes.pats,
                    &mut self.h.telescopes.apps,
                    self.p,
                    decl_ix,
                    dom_e,
                    param_slice,
                    depth,
                    0,
                    &mut fuel,
                    pat_root,
                ) {
                    operand = OP_PAT_BASE + pat_root as u32;
                } else {
                    self.h.telescopes.pats.truncate(pat_root);
                }
            }
            if operand == OP_FALLBACK {
                ok = false;
                break;
            }
            self.h
                .telescopes
                .binders
                .push(TeleBinder { operand, dom_e });
            cur = node.b();
        }

        if !ok {
            self.h.telescopes.binders.truncate(binder_mark);
            self.h.telescopes.apps.truncate(apps_mark);
            self.h.telescopes.pats.truncate(pats_mark);
            self.h.telescopes.slow_hits[tid] = u8::MAX;
            self.publish_shared_tele_promo(decl_ix, None);
            return hdr;
        }

        let mut promoted = hdr;
        promoted.binder_start = binder_mark as u32;
        promoted.all_binders_fast = 1;
        self.h.telescopes.headers[tid] = promoted;
        self.h.telescopes.slow_hits[tid] = u8::MAX;
        self.publish_shared_tele_promo(
            decl_ix,
            Some((promoted, binder_mark, apps_mark, pats_mark)),
        );
        promoted
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn match_pat_levels(
        &mut self,
        act_us: List,
        lvl_kind: u8,
        packed_p: u16,
        src_lvl_list: List,
        params: List,
        us: List,
        sub: &mut u32,
    ) -> Option<bool> {
        match lvl_kind {
            LVL_MONO => Some(act_us == 0),
            LVL_ZERO1 => Some(act_us == crate::level::Levels::LIST_ZERO1),
            LVL_ONE1 => Some(act_us == crate::level::Levels::LIST_ONE1),
            LVL_PARAM1 => {
                if (us & flk_ir::src_ir::SINGLETON_BIT) != 0 {
                    Some(act_us == us)
                } else {
                    let us_slice = self.h.levels.lists.get(us);
                    if us_slice.len() == 1 {
                        Some(act_us == us)
                    } else {
                        let u0 = us_slice[packed_p as usize];
                        Some(self.h.levels.is_singleton_list(act_us, u0))
                    }
                }
            }
            LVL_SUCC_PARAM1 => {
                let u0 = self.h.levels.list_elem(us, packed_p as usize);
                let act_u = if (act_us & flk_ir::src_ir::SINGLETON_BIT) != 0 {
                    act_us & !flk_ir::src_ir::SINGLETON_BIT
                } else {
                    let s = self.h.levels.lists.get(act_us);
                    if s.len() != 1 {
                        return Some(false);
                    }
                    s[0]
                };
                Some(matches!(self.h.levels.view_node(act_u), LevelView::Succ(x) if x == u0))
            }
            LVL_PARAM2 => {
                let us_slice = self.h.levels.lists.get(us);
                if us_slice.len() == 2 && packed_p == 0x0100 {
                    Some(act_us == us)
                } else {
                    let u0 = us_slice[(packed_p & 0xFF) as usize];
                    let u1 = us_slice[(packed_p >> 8) as usize];
                    let s = self.h.levels.lists.get(act_us);
                    Some(s.len() == 2 && s[0] == u0 && s[1] == u1)
                }
            }
            _ => {
                let s = self.tele_sub(params, us, sub);
                match self.h.levels.apply(self.p, src_lvl_list, s) {
                    Ok(exp) => Some(act_us == exp),
                    Err(err) => {
                        self.fail_v(err);
                        None
                    }
                }
            }
        }
    }

    /// Frameless iterative `TelePatNode` matcher against `actual` (`Val`).
    /// Never rejects: returns `true` only when `actual` is guaranteed definitionally equal to
    /// `eval(binder.dom_e)`, and `false` on any mismatch or error (`self.last_err`).
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn match_tele_pat_exactly(
        &mut self,
        pat_root: u32,
        mut cur_val: V,
        start: usize,
        k: usize,
        params: List,
        us: List,
        sub: &mut u32,
    ) -> bool {
        let reg_top = (start + k).wrapping_sub(1);
        let pure_uf = self.transparency == TransparencyMode::All;
        let mut wlen = 0usize;
        let mut cur_pat = pat_root;

        loop {
            let pat = self.h.telescopes.pats[cur_pat as usize];
            let matched = match pat.kind {
                PAT_BVAR => {
                    let exp = self.h.args[reg_top - pat.a as usize];
                    cur_val == exp || (pure_uf && self.h.uf_same(cur_val, exp))
                }
                PAT_MONO_CONST => {
                    matches!(self.node(cur_val), Val::Const(an, 0) if an == pat.a)
                }
                PAT_POLY_CONST => {
                    if let Val::Const(an, a_us) = self.node(cur_val) {
                        if an == pat.a {
                            let Some(ok) = self
                                .match_pat_levels(a_us, pat.aux, pat.p0, pat.b, params, us, sub)
                            else {
                                return false;
                            };
                            ok
                        } else {
                            false
                        }
                    } else {
                        false
                    }
                }
                PAT_SORT => match pat.aux {
                    LVL_ZERO1 => cur_val == 1,
                    LVL_ONE1 => cur_val == 2,
                    LVL_PARAM1 => {
                        let u0 = self.h.levels.list_elem(us, pat.p0 as usize);
                        matches!(self.node(cur_val), Val::Sort(au) if au == u0)
                    }
                    LVL_SUCC_PARAM1 => {
                        if let Val::Sort(au) = self.node(cur_val) {
                            let u0 = self.h.levels.list_elem(us, pat.p0 as usize);
                            matches!(self.h.levels.view_node(au), LevelView::Succ(x) if x == u0)
                        } else {
                            false
                        }
                    }
                    _ => {
                        let s = self.tele_sub(params, us, sub);
                        let Ok(exp_u) = self.h.levels.instantiate(self.p, pat.a, s) else {
                            return false;
                        };
                        matches!(self.node(cur_val), Val::Sort(au) if au == exp_u)
                    }
                },
                PAT_CLOSED => {
                    let env0 = if (pat.b & OPEN_LEVELS) != 0 {
                        self.root(params, us)
                    } else {
                        0
                    };
                    let cexpr = self.p.node(pat.a).expr();
                    let exp = self.eval_loaded_non_bvar_v(pat.a, cexpr, pat.b, env0);
                    if exp == 0 {
                        return false;
                    }
                    cur_val == exp || (pure_uf && self.h.uf_same(cur_val, exp))
                }
                PAT_FLAT_APP => {
                    let tapp = self.h.telescopes.apps[pat.a as usize];
                    if let Val::App(act_h, act_s, act_len) = self.node(cur_val) {
                        if act_len == u32::from(tapp.arity) {
                            if let Val::Const(an, a_us) = self.node(act_h) {
                                if an == tapp.head_name {
                                    let Some(lvl_ok) =
                                        self.match_tele_level_list(a_us, &tapp, params, us, sub)
                                    else {
                                        return false;
                                    };
                                    if lvl_ok {
                                        let act_base = act_s as usize;
                                        let mut ops = tapp.bvars;
                                        let mut all_eq = true;
                                        for j in 0..tapp.arity as usize {
                                            let bv = (ops & 0xFF) as usize;
                                            ops >>= 8;
                                            let a = self.h.args[act_base + j];
                                            let b = self.h.args[reg_top - bv];
                                            if a != b && !(pure_uf && self.h.uf_same(a, b)) {
                                                all_eq = false;
                                                break;
                                            }
                                        }
                                        all_eq
                                    } else {
                                        false
                                    }
                                } else {
                                    false
                                }
                            } else {
                                false
                            }
                        } else {
                            false
                        }
                    } else {
                        false
                    }
                }
                PAT_APP_CONST => {
                    let arity = (pat.aux >> 3) as usize;
                    let lk = pat.aux & 0x7;
                    if let Val::App(act_h, act_s, act_len) = self.node(cur_val) {
                        if act_len as usize == arity {
                            if let Val::Const(an, a_us) = self.node(act_h) {
                                if an == pat.a {
                                    let Some(lvl_ok) = self
                                        .match_pat_levels(a_us, lk, pat.p0, pat.b, params, us, sub)
                                    else {
                                        return false;
                                    };
                                    if lvl_ok {
                                        if wlen + (arity - 1) > self.h.telescopes.pat_waiting.len()
                                        {
                                            return false;
                                        }
                                        let act_base = act_s as usize;
                                        let args = &self.h.args[act_base..act_base + arity];
                                        let dst = &mut self.h.telescopes.pat_waiting
                                            [wlen..wlen + (arity - 1)];
                                        for (slot, j) in dst.iter_mut().zip((1..arity).rev()) {
                                            *slot = (args[j], pat.c + j as u32);
                                        }
                                        wlen += arity - 1;
                                        cur_val = args[0];
                                        cur_pat = pat.c;
                                        continue;
                                    }
                                }
                            }
                        }
                    }
                    false
                }
                PAT_APP_BVAR => {
                    let arity = pat.aux as usize;
                    let head_v = self.h.args[reg_top - pat.a as usize];
                    if let Val::App(act_h, act_s, act_len) = self.node(cur_val) {
                        let act_base = act_s as usize;
                        match self.node(head_v) {
                            Val::App(hg, hs, hlen) => {
                                let hl = hlen as usize;
                                if act_len as usize == hl + arity
                                    && (act_h == hg || (pure_uf && self.h.uf_same(act_h, hg)))
                                    && wlen + (arity - 1) <= self.h.telescopes.pat_waiting.len()
                                {
                                    let h_base = hs as usize;
                                    let mut pfx_ok = true;
                                    for j in 0..hl {
                                        let a = self.h.args[act_base + j];
                                        let b = self.h.args[h_base + j];
                                        if a != b && !(pure_uf && self.h.uf_same(a, b)) {
                                            pfx_ok = false;
                                            break;
                                        }
                                    }
                                    if pfx_ok {
                                        let args =
                                            &self.h.args[act_base + hl..act_base + hl + arity];
                                        let dst = &mut self.h.telescopes.pat_waiting
                                            [wlen..wlen + (arity - 1)];
                                        for (slot, j) in dst.iter_mut().zip((1..arity).rev()) {
                                            *slot = (args[j], pat.c + j as u32);
                                        }
                                        wlen += arity - 1;
                                        cur_val = args[0];
                                        cur_pat = pat.c;
                                        continue;
                                    }
                                }
                            }
                            Val::Sort(_)
                            | Val::Local(..)
                            | Val::Const(..)
                            | Val::Pi(..)
                            | Val::Lam(..)
                            | Val::Let(..)
                            | Val::Proj(..)
                            | Val::Small(_)
                            | Val::Big(_)
                            | Val::Str(_)
                            | Val::Bytes(_) => {
                                if act_len as usize == arity
                                    && (act_h == head_v
                                        || (pure_uf && self.h.uf_same(act_h, head_v)))
                                    && wlen + (arity - 1) <= self.h.telescopes.pat_waiting.len()
                                {
                                    let args = &self.h.args[act_base..act_base + arity];
                                    let dst = &mut self.h.telescopes.pat_waiting
                                        [wlen..wlen + (arity - 1)];
                                    for (slot, j) in dst.iter_mut().zip((1..arity).rev()) {
                                        *slot = (args[j], pat.c + j as u32);
                                    }
                                    wlen += arity - 1;
                                    cur_val = args[0];
                                    cur_pat = pat.c;
                                    continue;
                                }
                            }
                        }
                    }
                    false
                }
                PAT_PROJ => {
                    if let Val::Proj(sn, fi, inner_v) = self.node(cur_val) {
                        if sn == pat.a && fi == pat.b {
                            cur_val = inner_v;
                            cur_pat = pat.c;
                            continue;
                        }
                    }
                    false
                }
                PAT_ARROW => {
                    if let Val::Pi(act_d, act_s) = self.node(cur_val) {
                        if (act_s.0 & ABS) == 0 && wlen < self.h.telescopes.pat_waiting.len() {
                            let bslot = self.p.node(act_s.0);
                            if (bslot.uses & 1) == 0 {
                                let act_cod = self.inst_v(act_s, 1);
                                if act_cod != 0 {
                                    self.h.telescopes.pat_waiting[wlen] = (act_cod, pat.b);
                                    wlen += 1;
                                    cur_val = act_d;
                                    cur_pat = pat.a;
                                    continue;
                                } else if self.last_err.is_some() {
                                    return false;
                                }
                            }
                        }
                    }
                    false
                }
                _ => false,
            };
            if !matched {
                return false;
            }
            if wlen == 0 {
                return true;
            }
            wlen -= 1;
            let next_pair = self.h.telescopes.pat_waiting[wlen];
            cur_val = next_pair.0;
            cur_pat = next_pair.1;
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn check_tele_pat(
        &mut self,
        pat_root: u32,
        binder: TeleBinder,
        x: V,
        actual: V,
        start: usize,
        k: usize,
        params: List,
        us: List,
        sub: &mut u32,
    ) -> bool {
        if !self.verify_bypass_v9_caches()
            && self.match_tele_pat_exactly(pat_root, actual, start, k, params, us, sub)
        {
            if self.verify_active() {
                if let Err(err) =
                    self.verify_tele_pat_hit(binder.dom_e, actual, start, k, params, us)
                {
                    self.fail_v(err);
                    return false;
                }
            }
            return true;
        }
        if self.last_err.is_some() {
            return false;
        }
        self.check_binder_leaf_miss(binder, x, actual, start, k, params, us, sub)
    }
}

#[cfg(feature = "accel-vm")]
pub(crate) fn unbase_tele_for_share(
    t: &TelescopeTable,
    mut hdr: TeleHeader,
    binder_start: usize,
    apps_start: usize,
) -> (TeleHeader, Box<[TeleBinder]>, Box<[TeleApp]>) {
    let apps: Box<[TeleApp]> = t.apps[apps_start..].into();
    let app_base_off = apps_start as u32;
    let mut binders: Vec<TeleBinder> = Vec::new();
    if hdr.all_binders_fast != 0 {
        binders.extend_from_slice(&t.binders[binder_start..binder_start + hdr.arity as usize]);
        for b in &mut binders {
            if (APP_BASE..OP_PAT_BASE).contains(&b.operand) {
                b.operand -= app_base_off;
            }
        }
    }
    hdr.binder_start = 0;
    if hdr.ret_kind == RET_APP_CONST {
        hdr.ret_a -= app_base_off;
    }
    (hdr, binders.into_boxed_slice(), apps)
}

#[cfg(feature = "accel-vm")]
pub(crate) fn unbase_tele_promo_for_share(
    t: &TelescopeTable,
    hdr: TeleHeader,
    binder_start: usize,
    apps_start: usize,
    pats_start: usize,
) -> crate::accel_vm::code_store::SharedTelePromo {
    let app_base_off = apps_start as u32;
    let pat_base_off = pats_start as u32;
    let apps: Box<[TeleApp]> = t.apps[apps_start..].into();
    let mut pats: Vec<TelePatNode> = t.pats[pats_start..].to_vec();
    for p in &mut pats {
        match p.kind {
            PAT_FLAT_APP => p.a -= app_base_off,
            PAT_PROJ => p.c -= pat_base_off,
            PAT_ARROW => {
                p.a -= pat_base_off;
                p.b -= pat_base_off;
            }
            PAT_APP_CONST | PAT_APP_BVAR => p.c -= pat_base_off,
            _ => {}
        }
    }
    let mut binders: Vec<TeleBinder> =
        t.binders[binder_start..binder_start + hdr.arity as usize].to_vec();
    for b in &mut binders {
        if (APP_BASE..OP_PAT_BASE).contains(&b.operand) {
            b.operand -= app_base_off;
        } else if (OP_PAT_BASE..OP_FALLBACK).contains(&b.operand) {
            b.operand -= pat_base_off;
        }
    }
    crate::accel_vm::code_store::SharedTelePromo {
        binders: binders.into_boxed_slice(),
        apps,
        pats: pats.into_boxed_slice(),
    }
}

#[cfg(feature = "accel-vm")]
pub(crate) fn relocate_imported_tele_promo(
    t: &mut TelescopeTable,
    tele_id: u32,
    mut hdr: TeleHeader,
    promo: &crate::accel_vm::code_store::SharedTelePromo,
) -> TeleHeader {
    let app_off = t.apps.len() as u32;
    let pat_off = t.pats.len() as u32;
    let binder_off = t.binders.len() as u32;
    if (pat_off as usize).saturating_add(promo.pats.len()) >= (OP_FALLBACK - OP_PAT_BASE) as usize
        || (app_off as usize).saturating_add(promo.apps.len()) >= (OP_PAT_BASE - APP_BASE) as usize
    {
        return hdr;
    }
    t.apps.extend_from_slice(&promo.apps);
    for &p in &promo.pats {
        let mut lp = p;
        match lp.kind {
            PAT_FLAT_APP => lp.a += app_off,
            PAT_PROJ => lp.c += pat_off,
            PAT_ARROW => {
                lp.a += pat_off;
                lp.b += pat_off;
            }
            PAT_APP_CONST | PAT_APP_BVAR => lp.c += pat_off,
            _ => {}
        }
        t.pats.push(lp);
    }
    for &b in &promo.binders {
        let mut lb = b;
        if (APP_BASE..OP_PAT_BASE).contains(&lb.operand) {
            lb.operand += app_off;
        } else if (OP_PAT_BASE..OP_FALLBACK).contains(&lb.operand) {
            lb.operand += pat_off;
        }
        t.binders.push(lb);
    }
    hdr.binder_start = binder_off;
    hdr.all_binders_fast = 1;
    t.headers[tele_id as usize] = hdr;
    t.slow_hits[tele_id as usize] = u8::MAX;
    hdr
}

#[cfg(feature = "accel-vm")]
pub(crate) fn relocate_imported_tele(
    t: &mut TelescopeTable,
    decl_ix: usize,
    mut hdr: TeleHeader,
    binders: &[TeleBinder],
    apps: &[TeleApp],
    promo: Option<&crate::accel_vm::code_store::SharedTelePromo>,
) -> u32 {
    let app_off = t.apps.len() as u32;
    let binder_off = t.binders.len() as u32;
    t.apps.extend_from_slice(apps);
    if hdr.all_binders_fast != 0 {
        for &b in binders {
            let mut lb = b;
            if (APP_BASE..OP_PAT_BASE).contains(&lb.operand) {
                lb.operand += app_off;
            }
            t.binders.push(lb);
        }
        hdr.binder_start = binder_off;
    }
    if hdr.ret_kind == RET_APP_CONST {
        hdr.ret_a += app_off;
    }
    let id = t.headers.len() as u32;
    t.headers.push(hdr);
    t.slow_hits.push(0);
    t.decl_ixs.push(decl_ix as u32);
    t.by_decl[decl_ix] = id;
    if hdr.all_binders_fast == 0 {
        if let Some(pr) = promo {
            let _ = relocate_imported_tele_promo(t, id, hdr, pr);
        }
    }
    id
}

#[inline(always)]
fn pat_enabled() -> bool {
    true
}

#[inline(always)]
fn bf_ret_enabled() -> bool {
    true
}

#[inline(always)]
fn promote_ret_expr_enabled() -> bool {
    true
}

pub(crate) fn level_node_declared_in(
    levels: &[LevelNode],
    lvl_id: u32,
    params: &[u32],
    fuel: &mut u8,
) -> bool {
    if lvl_id == 0 {
        return true;
    }
    if *fuel == 0 {
        return false;
    }
    *fuel -= 1;
    let Some(&node) = levels.get(lvl_id as usize) else {
        return false;
    };
    match node {
        LevelNode::Zero => true,
        LevelNode::Param(n) => params.contains(&n.0),
        LevelNode::Succ(inner) => level_node_declared_in(levels, inner.0, params, fuel),
        LevelNode::Max(a, b) | LevelNode::IMax(a, b) => {
            level_node_declared_in(levels, a.0, params, fuel)
                && level_node_declared_in(levels, b.0, params, fuel)
        }
    }
}

#[inline]
pub(crate) fn level_list_declared_in(p: &ProgramView<'_>, src_list: List, params: &[u32]) -> bool {
    if src_list == 0 {
        return true;
    }
    let mut fuel = 32u8;
    for &lvl in p.lists.get(src_list) {
        if !level_node_declared_in(p.levels, lvl, params, &mut fuel) {
            return false;
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn compile_pat_into_slot(
    pats: &mut Vec<TelePatNode>,
    apps: &mut Vec<TeleApp>,
    p: &ProgramView<'_>,
    decl_ix: usize,
    mut expr_e: E,
    params: &[u32],
    depth: usize,
    pi_shift: usize,
    fuel: &mut u8,
    dst_slot: usize,
) -> bool {
    // Unwrap certified 1-arg (`outParam`/`semiOutParam`) and 2-arg (`optParam`/`autoParam`)
    // reducible identity wrappers.
    for _ in 0..2 {
        let n = p.node(expr_e).expr();
        if n.tag() != TAG_APP {
            break;
        }
        let fn_n = p.node(n.a()).expr();
        if fn_n.tag() == TAG_CONST && valid_const_in_decl_type(p, decl_ix, fn_n.a(), fn_n.b()) {
            let target_ix = p.by_name[fn_n.a() as usize] as usize;
            if let DeclKind::Def {
                height: u32::MAX,
                fast,
                ..
            } = p.decls[target_ix].kind
            {
                if fast.kind() == DefFast::KIND_RET_ARG
                    && fast.arity() == 1
                    && fast.arg_idx() == 0
                    && level_list_declared_in(p, fn_n.b(), params)
                {
                    expr_e = n.b();
                    continue;
                }
            }
            break;
        }
        if fn_n.tag() == TAG_APP {
            let head_n = p.node(fn_n.a()).expr();
            if head_n.tag() == TAG_CONST
                && valid_const_in_decl_type(p, decl_ix, head_n.a(), head_n.b())
            {
                let target_ix = p.by_name[head_n.a() as usize] as usize;
                if let DeclKind::Def {
                    height: u32::MAX,
                    fast,
                    ..
                } = p.decls[target_ix].kind
                {
                    if fast.kind() == DefFast::KIND_RET_ARG
                        && fast.arity() == 2
                        && fast.arg_idx() == 0
                        && level_list_declared_in(p, head_n.b(), params)
                    {
                        expr_e = fn_n.b();
                        continue;
                    }
                }
            }
        }
        break;
    }

    if *fuel == 0 {
        return false;
    }
    *fuel -= 1;

    let slot = p.node(expr_e);
    let expr = slot.expr();
    let uses = slot.uses;
    match expr.tag() {
        TAG_FVAR => false,
        TAG_BVAR => {
            let bv = expr.b() as usize;
            if bv < pi_shift || (bv - pi_shift) >= depth {
                return false;
            }
            pats[dst_slot] = TelePatNode {
                a: (bv - pi_shift) as u32,
                kind: PAT_BVAR,
                ..Default::default()
            };
            true
        }
        TAG_SORT => {
            let lvl = expr.b();
            let (k, pidx) = classify_level_node(p.levels, lvl, params);
            if k == LVL_GENERAL && !level_node_declared_in(p.levels, lvl, params, &mut 32u8) {
                return false;
            }
            pats[dst_slot] = TelePatNode {
                a: lvl,
                p0: pidx,
                kind: PAT_SORT,
                aux: k,
                ..Default::default()
            };
            true
        }
        TAG_CONST => {
            if !valid_const_in_decl_type(p, decl_ix, expr.a(), expr.b()) {
                return false;
            }
            if expr.b() == 0 {
                pats[dst_slot] = TelePatNode {
                    a: expr.a(),
                    kind: PAT_MONO_CONST,
                    ..Default::default()
                };
                return true;
            }
            let (lk, lp0, lp1) = classify_level_list(p, expr.b(), params);
            let (aux, packed_p) = if lk == LVL_PARAM2 {
                if lp0 < 256 && lp1 < 256 {
                    (lk, lp0 | (lp1 << 8))
                } else {
                    (LVL_GENERAL, 0)
                }
            } else {
                (lk, lp0)
            };
            pats[dst_slot] = TelePatNode {
                a: expr.a(),
                b: expr.b(),
                c: 0,
                p0: packed_p,
                kind: PAT_POLY_CONST,
                aux,
            };
            true
        }
        _ if (uses & BVAR_MASK) == 0 => {
            if expr.tag() >= crate::source::TAG_INVALID {
                return false;
            }
            pats[dst_slot] = TelePatNode {
                a: expr_e,
                b: uses,
                kind: PAT_CLOSED,
                ..Default::default()
            };
            true
        }
        TAG_PROJ => {
            let Some(&(sname, fidx)) = p.projs.get(expr.a() as usize) else {
                return false;
            };
            let child = pats.len();
            pats.push(TelePatNode::default());
            if !compile_pat_into_slot(
                pats,
                apps,
                p,
                decl_ix,
                expr.b(),
                params,
                depth,
                pi_shift,
                fuel,
                child,
            ) {
                return false;
            }
            pats[dst_slot] = TelePatNode {
                a: sname,
                b: fidx,
                c: child as u32,
                kind: PAT_PROJ,
                ..Default::default()
            };
            true
        }
        TAG_PI => {
            if (p.uses(expr.b()) & 1) != 0 || pi_shift >= 30 {
                return false;
            }
            let c_start = pats.len();
            pats.push(TelePatNode::default());
            pats.push(TelePatNode::default());
            if !compile_pat_into_slot(
                pats,
                apps,
                p,
                decl_ix,
                expr.a(),
                params,
                depth,
                pi_shift,
                fuel,
                c_start,
            ) {
                return false;
            }
            if !compile_pat_into_slot(
                pats,
                apps,
                p,
                decl_ix,
                expr.b(),
                params,
                depth,
                pi_shift + 1,
                fuel,
                c_start + 1,
            ) {
                return false;
            }
            pats[dst_slot] = TelePatNode {
                a: c_start as u32,
                b: (c_start + 1) as u32,
                kind: PAT_ARROW,
                ..Default::default()
            };
            true
        }
        TAG_APP => {
            if pi_shift == 0 && (apps.len() as u32) < (OP_PAT_BASE - APP_BASE) {
                if let Some(tapp) = try_compile_flat_app(p, decl_ix, expr_e, params, depth, 8) {
                    let aidx = apps.len() as u32;
                    apps.push(tapp);
                    pats[dst_slot] = TelePatNode {
                        a: aidx,
                        kind: PAT_FLAT_APP,
                        ..Default::default()
                    };
                    return true;
                }
            }
            let mut rev_args = [0u32; 16];
            let mut arity = 0usize;
            let mut cur = expr_e;
            loop {
                let cn = p.node(cur).expr();
                if cn.tag() != TAG_APP {
                    if arity == 0 {
                        return false;
                    }
                    if cn.tag() == TAG_CONST {
                        if !valid_const_in_decl_type(p, decl_ix, cn.a(), cn.b()) {
                            return false;
                        }
                        let (lk, lp0, lp1) = classify_level_list(p, cn.b(), params);
                        let (lk_eff, packed_p) = if lk == LVL_PARAM2 {
                            if lp0 < 256 && lp1 < 256 {
                                (lk, lp0 | (lp1 << 8))
                            } else {
                                (LVL_GENERAL, 0)
                            }
                        } else {
                            (lk, lp0)
                        };
                        let c_start = pats.len();
                        pats.resize(c_start + arity, TelePatNode::default());
                        for j in 0..arity {
                            let arg_e = rev_args[arity - 1 - j];
                            if !compile_pat_into_slot(
                                pats,
                                apps,
                                p,
                                decl_ix,
                                arg_e,
                                params,
                                depth,
                                pi_shift,
                                fuel,
                                c_start + j,
                            ) {
                                return false;
                            }
                        }
                        pats[dst_slot] = TelePatNode {
                            a: cn.a(),
                            b: cn.b(),
                            c: c_start as u32,
                            p0: packed_p,
                            kind: PAT_APP_CONST,
                            aux: ((arity as u8) << 3) | lk_eff,
                        };
                        return true;
                    } else if cn.tag() == TAG_BVAR {
                        let hbv = cn.b() as usize;
                        if hbv < pi_shift || (hbv - pi_shift) >= depth {
                            return false;
                        }
                        let c_start = pats.len();
                        pats.resize(c_start + arity, TelePatNode::default());
                        for j in 0..arity {
                            let arg_e = rev_args[arity - 1 - j];
                            if !compile_pat_into_slot(
                                pats,
                                apps,
                                p,
                                decl_ix,
                                arg_e,
                                params,
                                depth,
                                pi_shift,
                                fuel,
                                c_start + j,
                            ) {
                                return false;
                            }
                        }
                        pats[dst_slot] = TelePatNode {
                            a: (hbv - pi_shift) as u32,
                            c: c_start as u32,
                            kind: PAT_APP_BVAR,
                            aux: arity as u8,
                            ..Default::default()
                        };
                        return true;
                    }
                    return false;
                }
                if arity >= 16 {
                    return false;
                }
                rev_args[arity] = cn.b();
                arity += 1;
                cur = cn.a();
            }
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arena::intern::{ExprInput, GlobalArena};
    use crate::decl::CheckConfig;
    use crate::types::{
        BinderInfo, Decl, DefinitionSafety, KernelOutcome, LevelId, NameId, ReducibilityHints,
    };
    use crate::{check_arena_v2, CheckPolicy};

    fn mk_pi(
        a: &mut GlobalArena,
        name: NameId,
        dom: crate::types::ExprId,
        body: crate::types::ExprId,
    ) -> crate::types::ExprId {
        a.intern_expr(ExprInput::ForallE {
            binder_name: name,
            domain_ty: dom,
            body,
            binder_info: BinderInfo::Default,
        })
    }

    fn mk_lam(
        a: &mut GlobalArena,
        name: NameId,
        dom: crate::types::ExprId,
        body: crate::types::ExprId,
    ) -> crate::types::ExprId {
        a.intern_expr(ExprInput::Lam {
            binder_name: name,
            domain_ty: dom,
            body,
            binder_info: BinderInfo::Default,
        })
    }

    fn mk_app(
        a: &mut GlobalArena,
        f: crate::types::ExprId,
        x: crate::types::ExprId,
    ) -> crate::types::ExprId {
        a.intern_expr(ExprInput::App {
            fn_id: f,
            arg_id: x,
        })
    }

    #[test]
    fn v7_compiled_telescope_operands_congruence_and_partial_over_app() {
        let mut a = GlobalArena::new_uninterned();
        let u_name = a.intern_name_str(NameId::ANONYMOUS, "u");
        let l_zero = LevelId::ZERO;
        let l_one = a.intern_level(LevelNode::Succ(l_zero));
        let l_u = a.intern_level(LevelNode::Param(u_name));
        let l_su = a.intern_level(LevelNode::Succ(l_u));
        let prop = a.intern_expr(ExprInput::Sort(l_zero));
        let type0 = a.intern_expr(ExprInput::Sort(l_one));
        let sort_u = a.intern_expr(ExprInput::Sort(l_u));
        let sort_su = a.intern_expr(ExprInput::Sort(l_su));
        let bv0 = a.intern_expr(ExprInput::BVar(0));
        let bv1 = a.intern_expr(ExprInput::BVar(1));
        let bv2 = a.intern_expr(ExprInput::BVar(2));
        let bv3 = a.intern_expr(ExprInput::BVar(3));
        let x_nm = a.intern_name_str(NameId::ANONYMOUS, "x");

        // Monomorphic base type `Base : Type 0` + inhabitant `base0 : Base` + alias `base1 := base0`.
        let n_base = a.intern_name_str(NameId::ANONYMOUS, "Base");
        let c_base = a.intern_expr(ExprInput::Const {
            name: n_base,
            levels: &[],
        });
        a.push_decl(Decl::Axiom {
            name: n_base,
            level_params: Box::default(),
            ty: type0,
            is_unsafe: false,
        });

        let n_b0 = a.intern_name_str(NameId::ANONYMOUS, "base0");
        let c_b0 = a.intern_expr(ExprInput::Const {
            name: n_b0,
            levels: &[],
        });
        a.push_decl(Decl::Axiom {
            name: n_b0,
            level_params: Box::default(),
            ty: c_base,
            is_unsafe: false,
        });

        let n_b1 = a.intern_name_str(NameId::ANONYMOUS, "base1");
        let c_b1 = a.intern_expr(ExprInput::Const {
            name: n_b1,
            levels: &[],
        });
        a.push_decl(Decl::Definition {
            name: n_b1,
            level_params: Box::default(),
            ty: c_base,
            val: c_b0,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_b1]),
        });

        // Polymorphic unary family `Box.{u} : Sort u -> Sort u` + `mkBox.{u} : (α : Sort u) -> α -> Box.{u} α`.
        let n_box = a.intern_name_str(NameId::ANONYMOUS, "Box");
        let ty_box = mk_pi(&mut a, x_nm, sort_u, sort_u);
        a.push_decl(Decl::Axiom {
            name: n_box,
            level_params: Box::new([u_name]),
            ty: ty_box,
            is_unsafe: false,
        });

        let c_box_u = a.intern_expr(ExprInput::Const {
            name: n_box,
            levels: &[l_u],
        });
        let box_bv1 = mk_app(&mut a, c_box_u, bv1);
        let n_mkbox = a.intern_name_str(NameId::ANONYMOUS, "mkBox");
        let ty_mkbox_inner = mk_pi(&mut a, x_nm, bv0, box_bv1);
        let ty_mkbox = mk_pi(&mut a, x_nm, sort_u, ty_mkbox_inner);
        a.push_decl(Decl::Axiom {
            name: n_mkbox,
            level_params: Box::new([u_name]),
            ty: ty_mkbox,
            is_unsafe: false,
        });

        // Unary dependent predicate `Wrap : Base -> Prop` + `wrap0 : Wrap base0`.
        let n_wrap = a.intern_name_str(NameId::ANONYMOUS, "Wrap");
        let c_wrap = a.intern_expr(ExprInput::Const {
            name: n_wrap,
            levels: &[],
        });
        let ty_wrap = mk_pi(&mut a, x_nm, c_base, prop);
        a.push_decl(Decl::Axiom {
            name: n_wrap,
            level_params: Box::default(),
            ty: ty_wrap,
            is_unsafe: false,
        });

        let n_w0 = a.intern_name_str(NameId::ANONYMOUS, "wrap0");
        let c_w0 = a.intern_expr(ExprInput::Const {
            name: n_w0,
            levels: &[],
        });
        let wrap_b0 = mk_app(&mut a, c_wrap, c_b0);
        a.push_decl(Decl::Axiom {
            name: n_w0,
            level_params: Box::default(),
            ty: wrap_b0,
            is_unsafe: false,
        });

        // Multi-operand `all_binders_fast` constant:
        // `Big.{u} (α : Type u) (b : Base) (w : Wrap b) (p : α -> Prop) (f : α -> α) (bx : Box.{u+1} α) : Box.{u+1} α`
        // Exercises: SORT_SUCC_PARAM, MONO_CONST, TeleApp(Wrap b), ARROW_PROP, ARROW_BVAR, TeleApp(LVL_SUCC_PARAM1), RET_APP_CONST.
        let bv4 = a.intern_expr(ExprInput::BVar(4));
        let bv5 = a.intern_expr(ExprInput::BVar(5));
        let c_box_su = a.intern_expr(ExprInput::Const {
            name: n_box,
            levels: &[l_su],
        });
        let wrap_bv0 = mk_app(&mut a, c_wrap, bv0);
        let arrow_prop = mk_pi(&mut a, x_nm, bv2, prop);
        let arrow_bvar = mk_pi(&mut a, x_nm, bv3, bv4);
        let box_su_bv4 = mk_app(&mut a, c_box_su, bv4);
        let box_su_bv5 = mk_app(&mut a, c_box_su, bv5);
        let p5 = mk_pi(&mut a, x_nm, box_su_bv4, box_su_bv5);
        let p4 = mk_pi(&mut a, x_nm, arrow_bvar, p5);
        let p3 = mk_pi(&mut a, x_nm, arrow_prop, p4);
        let p2 = mk_pi(&mut a, x_nm, wrap_bv0, p3);
        let p1 = mk_pi(&mut a, x_nm, c_base, p2);
        let ty_big = mk_pi(&mut a, x_nm, sort_su, p1);
        let n_big = a.intern_name_str(NameId::ANONYMOUS, "Big");
        a.push_decl(Decl::Axiom {
            name: n_big,
            level_params: Box::new([u_name]),
            ty: ty_big,
            is_unsafe: false,
        });

        // Apply `Big.{0}` with `b = base1` (delta-equal to `base0` -> triggers `check_tele_app_congruence` on `Wrap base0 ≡ Wrap base1`!),
        // `p = fun (_ : Base) => Prop` (lam binder path), `f = fun (y : Base) => y`, `bx = mkBox.{1} Base base0`.
        let c_big0 = a.intern_expr(ExprInput::Const {
            name: n_big,
            levels: &[l_zero],
        });
        let c_mkbox1 = a.intern_expr(ExprInput::Const {
            name: n_mkbox,
            levels: &[l_one],
        });
        let bx_head = mk_app(&mut a, c_mkbox1, c_base);
        let bx_val = mk_app(&mut a, bx_head, c_b0);
        // `Wrap base0 : Prop`, so `fun (_ : Base) => Wrap base0` has type `Base -> Prop`.
        let p_lam = mk_lam(&mut a, x_nm, c_base, wrap_b0);
        let f_lam = mk_lam(&mut a, x_nm, c_base, bv0);
        let call = mk_app(&mut a, c_big0, c_base);
        let call = mk_app(&mut a, call, c_b1);
        let call = mk_app(&mut a, call, c_w0);
        let call = mk_app(&mut a, call, p_lam);
        let call = mk_app(&mut a, call, f_lam);
        let call = mk_app(&mut a, call, bx_val);
        let c_box1 = a.intern_expr(ExprInput::Const {
            name: n_box,
            levels: &[l_one],
        });
        let ret_ty = mk_app(&mut a, c_box1, c_base);
        let n_use = a.intern_name_str(NameId::ANONYMOUS, "useBig");
        a.push_decl(Decl::Definition {
            name: n_use,
            level_params: Box::default(),
            ty: ret_ty,
            val: call,
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Safe,
            all: Box::new([n_use]),
        });

        // Partial application of `mkBox.{1} Base` (n < arity).
        let partial_ty = mk_pi(&mut a, x_nm, c_base, ret_ty);
        let partial_val = mk_app(&mut a, c_mkbox1, c_base);
        let n_partial = a.intern_name_str(NameId::ANONYMOUS, "usePartial");
        a.push_decl(Decl::Definition {
            name: n_partial,
            level_params: Box::default(),
            ty: partial_ty,
            val: partial_val,
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Safe,
            all: Box::new([n_partial]),
        });

        a.finalize_readonly();

        let (outcome, _) = check_arena_v2(
            &a,
            CheckConfig {
                num_threads: 1,
                ..CheckConfig::default()
            },
        );
        assert!(
            matches!(outcome, KernelOutcome::Accepted),
            "expected Accepted, got {outcome:?}"
        );

        // Verify `Big` compiled as `all_binders_fast == 1` with `RET_APP_CONST`.
        let owned =
            crate::source::OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let ns = crate::compute::SharedNaturals::default();
        let mut checker = Check::new(&view, crate::nat::Primitives::new(&view), &ns);
        let big_ix = view.by_name[n_big.0 as usize] as usize;
        let big_d = view.decls[big_ix];
        let tid = checker.get_or_compile_telescope(big_ix, big_d.ty, big_d.params);
        assert_ne!(tid, 0);
        let hdr = checker.h.telescopes.headers[tid as usize];
        assert_eq!(hdr.all_binders_fast, 1);
        assert_eq!(hdr.arity, 6);
        assert_eq!(hdr.ret_kind, RET_APP_CONST);
    }

    #[test]
    fn v7_compiled_telescope_rejects_type_mismatch_and_malformed_const_decl() {
        // 1. Type mismatch on a `TeleApp` binder must still reject with `TYPE_MISMATCH`.
        let mut a = GlobalArena::new_uninterned();
        let l_one = a.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = a.intern_expr(ExprInput::Sort(l_one));
        let prop = a.intern_expr(ExprInput::Sort(LevelId::ZERO));
        let x_nm = a.intern_name_str(NameId::ANONYMOUS, "x");
        let n_t = a.intern_name_str(NameId::ANONYMOUS, "T");
        let c_t = a.intern_expr(ExprInput::Const {
            name: n_t,
            levels: &[],
        });
        a.push_decl(Decl::Axiom {
            name: n_t,
            level_params: Box::default(),
            ty: type0,
            is_unsafe: false,
        });
        let n_a = a.intern_name_str(NameId::ANONYMOUS, "a");
        let c_a = a.intern_expr(ExprInput::Const {
            name: n_a,
            levels: &[],
        });
        a.push_decl(Decl::Axiom {
            name: n_a,
            level_params: Box::default(),
            ty: c_t,
            is_unsafe: false,
        });
        let n_b = a.intern_name_str(NameId::ANONYMOUS, "b");
        let c_b = a.intern_expr(ExprInput::Const {
            name: n_b,
            levels: &[],
        });
        a.push_decl(Decl::Axiom {
            name: n_b,
            level_params: Box::default(),
            ty: c_t,
            is_unsafe: false,
        });
        let n_p = a.intern_name_str(NameId::ANONYMOUS, "P");
        let c_p = a.intern_expr(ExprInput::Const {
            name: n_p,
            levels: &[],
        });
        let ty_p = mk_pi(&mut a, x_nm, c_t, prop);
        a.push_decl(Decl::Axiom {
            name: n_p,
            level_params: Box::default(),
            ty: ty_p,
            is_unsafe: false,
        });
        let n_pa = a.intern_name_str(NameId::ANONYMOUS, "pa");
        let c_pa = a.intern_expr(ExprInput::Const {
            name: n_pa,
            levels: &[],
        });
        let p_a = mk_app(&mut a, c_p, c_a);
        a.push_decl(Decl::Axiom {
            name: n_pa,
            level_params: Box::default(),
            ty: p_a,
            is_unsafe: false,
        });
        let bv0 = a.intern_expr(ExprInput::BVar(0));
        let p_bv0 = mk_app(&mut a, c_p, bv0);
        let n_use_p = a.intern_name_str(NameId::ANONYMOUS, "useP");
        let c_use_p = a.intern_expr(ExprInput::Const {
            name: n_use_p,
            levels: &[],
        });
        let ty_use_p_inner = mk_pi(&mut a, x_nm, p_bv0, prop);
        let ty_use_p = mk_pi(&mut a, x_nm, c_t, ty_use_p_inner);
        a.push_decl(Decl::Axiom {
            name: n_use_p,
            level_params: Box::default(),
            ty: ty_use_p,
            is_unsafe: false,
        });
        // Pass `pa : P a` where `P b` is expected -> must reject!
        let bad_head = mk_app(&mut a, c_use_p, c_b);
        let bad_val = mk_app(&mut a, bad_head, c_pa);
        let n_bad = a.intern_name_str(NameId::ANONYMOUS, "badCall");
        a.push_decl(Decl::Definition {
            name: n_bad,
            level_params: Box::default(),
            ty: prop,
            val: bad_val,
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Safe,
            all: Box::new([n_bad]),
        });
        a.finalize_readonly();
        let (outcome, _) = check_arena_v2(
            &a,
            CheckConfig {
                num_threads: 1,
                ..CheckConfig::default()
            },
        );
        assert!(
            matches!(outcome, KernelOutcome::Rejected(ref d) if d.code == "TYPE_MISMATCH"),
            "expected TYPE_MISMATCH, got {outcome:?}"
        );

        // 2. Malformed declaration referencing a future constant in its type must NOT compile
        //    to `all_binders_fast == 1` or `RET_MONO_CONST`.
        let mut m = GlobalArena::new_uninterned();
        let prop_m = m.intern_expr(ExprInput::Sort(LevelId::ZERO));
        let xm = m.intern_name_str(NameId::ANONYMOUS, "x");
        let n_future = m.intern_name_str(NameId::ANONYMOUS, "Future");
        let c_future = m.intern_expr(ExprInput::Const {
            name: n_future,
            levels: &[],
        });
        let n_early = m.intern_name_str(NameId::ANONYMOUS, "Early");
        let ty_early = mk_pi(&mut m, xm, c_future, c_future);
        m.push_decl(Decl::Axiom {
            name: n_early,
            level_params: Box::default(),
            ty: ty_early,
            is_unsafe: false,
        });
        m.push_decl(Decl::Axiom {
            name: n_future,
            level_params: Box::default(),
            ty: prop_m,
            is_unsafe: false,
        });
        m.finalize_readonly();

        let owned =
            crate::source::OwnedProgram::from_arena(&m, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&m);
        let ns = crate::compute::SharedNaturals::default();
        let mut checker = Check::new(&view, crate::nat::Primitives::new(&view), &ns);
        let early_ix = view.by_name[n_early.0 as usize] as usize;
        let early_d = view.decls[early_ix];
        let tid = checker.get_or_compile_telescope(early_ix, early_d.ty, early_d.params);
        let hdr = checker.h.telescopes.headers[tid as usize];
        assert_eq!(
            hdr.all_binders_fast, 0,
            "forward-ref binder must decline fast compile"
        );
        assert_eq!(
            hdr.ret_kind, RET_EXPR,
            "forward-ref return must decline RET_MONO_CONST"
        );
    }

    #[test]
    fn v9_group_fact_prefix_cache_skips_shared_prefix_and_rejects_tail_mismatch() {
        let run_case = |bad_mode: u8| -> KernelOutcome {
            let mut a = GlobalArena::new_uninterned();
            let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
            let type0 = a.intern_expr(ExprInput::Sort(l1));
            let x_nm = a.intern_name_str(NameId::ANONYMOUS, "x");
            let bv1 = a.intern_expr(ExprInput::BVar(1));
            let bv2 = a.intern_expr(ExprInput::BVar(2));

            let n_t1 = a.intern_name_str(NameId::ANONYMOUS, "T1");
            let c_t1 = a.intern_expr(ExprInput::Const {
                name: n_t1,
                levels: &[],
            });
            let n_t2 = a.intern_name_str(NameId::ANONYMOUS, "T2");
            let c_t2 = a.intern_expr(ExprInput::Const {
                name: n_t2,
                levels: &[],
            });
            let n_v1 = a.intern_name_str(NameId::ANONYMOUS, "v1");
            let c_v1 = a.intern_expr(ExprInput::Const {
                name: n_v1,
                levels: &[],
            });
            let n_v2a = a.intern_name_str(NameId::ANONYMOUS, "v2a");
            let c_v2a = a.intern_expr(ExprInput::Const {
                name: n_v2a,
                levels: &[],
            });
            let n_v2b = a.intern_name_str(NameId::ANONYMOUS, "v2b");
            let c_v2b = a.intern_expr(ExprInput::Const {
                name: n_v2b,
                levels: &[],
            });
            for (nm, ty) in [
                (n_t1, type0),
                (n_t2, type0),
                (n_v1, c_t1),
                (n_v2a, c_t2),
                (n_v2b, c_t2),
            ] {
                a.push_decl(Decl::Axiom {
                    name: nm,
                    level_params: Box::default(),
                    ty,
                    is_unsafe: false,
                });
            }

            let n_quad = a.intern_name_str(NameId::ANONYMOUS, "Quad");
            let c_quad = a.intern_expr(ExprInput::Const {
                name: n_quad,
                levels: &[],
            });
            let q3 = mk_pi(&mut a, x_nm, bv1, bv2);
            let q2 = mk_pi(&mut a, x_nm, bv1, q3);
            let q1 = mk_pi(&mut a, x_nm, type0, q2);
            let ty_quad = mk_pi(&mut a, x_nm, type0, q1);
            a.push_decl(Decl::Axiom {
                name: n_quad,
                level_params: Box::default(),
                ty: ty_quad,
                is_unsafe: false,
            });

            // Compound higher-order domain `(A -> B) -> B` forces `!all_binders_fast`.
            let n_qs = a.intern_name_str(NameId::ANONYMOUS, "QuadSlow");
            let c_qs = a.intern_expr(ExprInput::Const {
                name: n_qs,
                levels: &[],
            });
            let a_to_b = mk_pi(&mut a, x_nm, bv1, bv1);
            let ho_dom = mk_pi(&mut a, x_nm, a_to_b, bv1);
            let qs3 = mk_pi(&mut a, x_nm, bv1, bv2);
            let qs2 = mk_pi(&mut a, x_nm, ho_dom, qs3);
            let qs1 = mk_pi(&mut a, x_nm, type0, qs2);
            let ty_qs = mk_pi(&mut a, x_nm, type0, qs1);
            a.push_decl(Decl::Axiom {
                name: n_qs,
                level_params: Box::default(),
                ty: ty_qs,
                is_unsafe: false,
            });

            let n_ho = a.intern_name_str(NameId::ANONYMOUS, "ho");
            let c_ho = a.intern_expr(ExprInput::Const {
                name: n_ho,
                levels: &[],
            });
            let t1_to_t2 = mk_pi(&mut a, x_nm, c_t1, c_t2);
            let ty_ho = mk_pi(&mut a, x_nm, t1_to_t2, c_t2);
            a.push_decl(Decl::Axiom {
                name: n_ho,
                level_params: Box::default(),
                ty: ty_ho,
                is_unsafe: false,
            });

            let q1a = mk_app(&mut a, c_quad, c_t1);
            let q2a = mk_app(&mut a, q1a, c_t2);
            let q_pfx = mk_app(&mut a, q2a, c_v1);
            let q_call1 = mk_app(&mut a, q_pfx, c_v2a);
            let q_call2 = mk_app(&mut a, q_pfx, c_v2b);

            let qs1a = mk_app(&mut a, c_qs, c_t1);
            let qs2a = mk_app(&mut a, qs1a, c_t2);
            let qs_pfx = mk_app(&mut a, qs2a, c_ho);
            let qs_call1 = mk_app(&mut a, qs_pfx, c_v2a);
            let qs_call2 = mk_app(&mut a, qs_pfx, c_v2b);

            for (nm, val) in [
                ("ok1", q_call1),
                ("ok2", q_call2),
                ("ok3", qs_call1),
                ("ok4", qs_call2),
            ] {
                let id = a.intern_name_str(NameId::ANONYMOUS, nm);
                a.push_decl(Decl::Definition {
                    name: id,
                    level_params: Box::default(),
                    ty: c_t2,
                    val,
                    hints: ReducibilityHints::Opaque,
                    safety: DefinitionSafety::Safe,
                    all: Box::new([id]),
                });
            }
            if bad_mode == 1 {
                let bad_call = mk_app(&mut a, q_pfx, c_v1);
                let id = a.intern_name_str(NameId::ANONYMOUS, "badFast");
                a.push_decl(Decl::Definition {
                    name: id,
                    level_params: Box::default(),
                    ty: c_t2,
                    val: bad_call,
                    hints: ReducibilityHints::Opaque,
                    safety: DefinitionSafety::Safe,
                    all: Box::new([id]),
                });
            } else if bad_mode == 2 {
                let bad_call = mk_app(&mut a, qs_pfx, c_v1);
                let id = a.intern_name_str(NameId::ANONYMOUS, "badSlow");
                a.push_decl(Decl::Definition {
                    name: id,
                    level_params: Box::default(),
                    ty: c_t2,
                    val: bad_call,
                    hints: ReducibilityHints::Opaque,
                    safety: DefinitionSafety::Safe,
                    all: Box::new([id]),
                });
            }
            a.finalize_readonly();
            check_arena_v2(
                &a,
                CheckConfig {
                    num_threads: 1,
                    ..CheckConfig::default()
                },
            )
            .0
        };

        assert!(matches!(run_case(0), KernelOutcome::Accepted));
        assert!(matches!(run_case(1), KernelOutcome::Rejected(ref d) if d.code == "TYPE_MISMATCH"));
        assert!(matches!(run_case(2), KernelOutcome::Rejected(ref d) if d.code == "TYPE_MISMATCH"));
    }

    #[test]
    fn tele_arrow_abs_scope_non_bvar_cached_whnf_and_sort_general_soundness() {
        let mut a = GlobalArena::new_uninterned();
        let u = a.intern_name_str(NameId::ANONYMOUS, "u");
        let v = a.intern_name_str(NameId::ANONYMOUS, "v");
        let lu = a.intern_level(LevelNode::Param(u));
        let lv = a.intern_level(LevelNode::Param(v));
        let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
        let l_max_uv = a.intern_level(LevelNode::Max(lu, lv));
        let prop = a.intern_expr(ExprInput::Sort(LevelId::ZERO));
        let type0 = a.intern_expr(ExprInput::Sort(l1));
        let sort_max_uv = a.intern_expr(ExprInput::Sort(l_max_uv));
        let x_nm = a.intern_name_str(NameId::ANONYMOUS, "x");
        let bv0 = a.intern_expr(ExprInput::BVar(0));
        let bv1 = a.intern_expr(ExprInput::BVar(1));

        // Base types `A`, `B` and alias `Set α := α → Prop`, `PropAlias := Prop`, `BAlias := B`.
        let n_a = a.intern_name_str(NameId::ANONYMOUS, "A");
        let c_a = a.intern_expr(ExprInput::Const {
            name: n_a,
            levels: &[],
        });
        let n_b = a.intern_name_str(NameId::ANONYMOUS, "B");
        let c_b = a.intern_expr(ExprInput::Const {
            name: n_b,
            levels: &[],
        });
        let n_set = a.intern_name_str(NameId::ANONYMOUS, "Set");
        let c_set = a.intern_expr(ExprInput::Const {
            name: n_set,
            levels: &[],
        });
        let n_balias = a.intern_name_str(NameId::ANONYMOUS, "BAlias");
        let c_balias = a.intern_expr(ExprInput::Const {
            name: n_balias,
            levels: &[],
        });
        let n_aalias = a.intern_name_str(NameId::ANONYMOUS, "AAlias");
        let c_aalias = a.intern_expr(ExprInput::Const {
            name: n_aalias,
            levels: &[],
        });
        let n_take_arrow_prop = a.intern_name_str(NameId::ANONYMOUS, "TakeArrowProp");
        let n_take_arrow_bvar = a.intern_name_str(NameId::ANONYMOUS, "TakeArrowBVar");
        let n_take_sort_gen = a.intern_name_str(NameId::ANONYMOUS, "TakeSortGen");

        a.push_decl(Decl::Axiom {
            name: n_a,
            level_params: Box::default(),
            ty: type0,
            is_unsafe: false,
        });
        a.push_decl(Decl::Axiom {
            name: n_b,
            level_params: Box::default(),
            ty: type0,
            is_unsafe: false,
        });
        let set_ty = mk_pi(&mut a, x_nm, type0, type0);
        let set_body = mk_pi(&mut a, x_nm, bv0, prop);
        let set_val = a.intern_expr(ExprInput::Lam {
            binder_name: x_nm,
            binder_info: crate::types::BinderInfo::Default,
            domain_ty: type0,
            body: set_body,
        });
        a.push_decl(Decl::Definition {
            name: n_set,
            level_params: Box::default(),
            ty: set_ty,
            val: set_val,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([n_set]),
        });
        a.push_decl(Decl::Definition {
            name: n_balias,
            level_params: Box::default(),
            ty: type0,
            val: c_b,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([n_balias]),
        });
        a.push_decl(Decl::Definition {
            name: n_aalias,
            level_params: Box::default(),
            ty: type0,
            val: c_a,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([n_aalias]),
        });

        // `TakeArrowProp : (α : Type) -> (α -> Prop) -> Prop`
        let ap_inner = mk_pi(&mut a, x_nm, bv0, prop);
        let ap_t1 = mk_pi(&mut a, x_nm, ap_inner, prop);
        let ap_ty = mk_pi(&mut a, x_nm, type0, ap_t1);
        a.push_decl(Decl::Axiom {
            name: n_take_arrow_prop,
            level_params: Box::default(),
            ty: ap_ty,
            is_unsafe: false,
        });

        // `TakeArrowBVar : (α β : Type) -> (α -> β) -> Prop`
        let ab_inner = mk_pi(&mut a, x_nm, bv1, bv1);
        let ab_t2 = mk_pi(&mut a, x_nm, ab_inner, prop);
        let ab_t1 = mk_pi(&mut a, x_nm, type0, ab_t2);
        let ab_ty = mk_pi(&mut a, x_nm, type0, ab_t1);
        a.push_decl(Decl::Axiom {
            name: n_take_arrow_bvar,
            level_params: Box::default(),
            ty: ab_ty,
            is_unsafe: false,
        });

        // `TakeSortGen.{u, v} : Sort (max u v) -> Prop`
        let sg_ty = mk_pi(&mut a, x_nm, sort_max_uv, prop);
        a.push_decl(Decl::Axiom {
            name: n_take_sort_gen,
            level_params: Box::new([u, v]),
            ty: sg_ty,
            is_unsafe: false,
        });

        // Helper source expressions for non-BVar codomain `A -> BAlias` and `Set A`.
        let e_a_to_balias = mk_pi(&mut a, x_nm, c_a, c_balias);
        let e_set_a = mk_app(&mut a, c_set, c_a);
        let e_aalias_to_b = mk_pi(&mut a, x_nm, c_aalias, c_b);

        a.finalize_readonly();
        let owned =
            crate::source::OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let ns = crate::compute::SharedNaturals::default();
        let mut c = Check::new(&view, crate::nat::Primitives::new(&view), &ns);
        c.limit = view.decls.len() as u32;

        let va = c.eval_v(c_a.0, 0);
        let vb = c.eval_v(c_b.0, 0);
        let va_alias = c.eval_v(c_aalias.0, 0);
        let vb_alias = c.eval_v(c_balias.0, 0);
        let v_a_to_balias = c.eval_v(e_a_to_balias.0, 0);
        let v_aalias_to_b = c.eval_v(e_aalias_to_b.0, 0);
        let v_set_a = c.eval_v(e_set_a.0, 0);

        // Populate pure E-graph / cached WHNF via normal `whnf_v`.
        assert_eq!(c.whnf_v(va_alias), va);
        assert_eq!(c.whnf_v(vb_alias), vb);
        let v_set_a_wh = c.whnf_v(v_set_a);
        assert!(matches!(c.node(v_set_a_wh), Val::Pi(..)));

        // 1. Cached-WHNF arrow alias (`Set A` -> `A -> Prop`): matches under `All`, declined under `Reducible`.
        assert!(c.match_tele_arrow_prop(v_set_a, va));
        c.transparency = TransparencyMode::Reducible;
        assert!(!c.match_tele_arrow_prop(v_set_a, va));
        c.transparency = TransparencyMode::All;

        // 2. `ABS`-scope non-dependent arrows (`abstract_pi(x : A, Prop)` and `abstract_pi(x : A, B)`).
        let x_loc = c.local(va);
        let abs_a_to_prop = c.abstract_pi(x_loc, 1);
        let abs_a_to_b = c.abstract_pi(x_loc, vb);
        assert!(c.match_tele_arrow_prop(abs_a_to_prop, va));
        assert!(c.match_tele_arrow_bvar(abs_a_to_b, va, vb));

        // Soundness: dependent `ABS`-scope `Π (x : A), x` must NEVER match `A -> x`!
        let abs_dep = c.abstract_pi(x_loc, x_loc);
        assert!(!c.match_tele_arrow_bvar(abs_dep, va, x_loc));
        let start = c.h.args.len();
        c.h.args.push(va);
        c.h.args.push(x_loc);
        let op_ab = ARROW_BVAR_BASE | (1 << 5); // exp_dom = BVar(1) = va, exp_cod = BVar(0) = x_loc
        assert_eq!(
            c.rescue_tele_arrow_miss(op_ab, abs_dep, start, 2),
            Some(false)
        );
        c.h.args.truncate(start);

        // 3. Rescue non-`BVar` non-dependent codomain (`A -> BAlias`) and `uf_same` domain (`AAlias -> B`).
        let start2 = c.h.args.len();
        c.h.args.push(va);
        c.h.args.push(vb);
        assert_eq!(
            c.rescue_tele_arrow_miss(op_ab, v_a_to_balias, start2, 2),
            Some(true)
        );
        assert_eq!(
            c.rescue_tele_arrow_miss(op_ab, v_aalias_to_b, start2, 2),
            Some(true)
        );
        // Mismatched codomain (`A -> B` vs expected `A -> A`) must NOT match.
        let op_aa = ARROW_BVAR_BASE | (1 << 5) | 1;
        assert_eq!(
            c.rescue_tele_arrow_miss(op_aa, v_a_to_balias, start2, 2),
            Some(false)
        );
        c.h.args.truncate(start2);

        // 4. `SORT_GENERAL_BASE` leaf-miss rescue in `check_binder_leaf_miss`:
        //    `TakeSortGen.{v, u}` expects `Sort (max v u)` which equals `Sort (max u v)` via `Levels::eq`,
        //    and rejects `Sort u` with `TYPE_MISMATCH`.
        let sg_ix = view.by_name[n_take_sort_gen.0 as usize] as usize;
        let sg_d = view.decls[sg_ix];
        let sg_tid = c.get_or_compile_telescope(sg_ix, sg_d.ty, sg_d.params);
        let sg_hdr = c.h.telescopes.headers[sg_tid as usize];
        let sg_binder = c.h.telescopes.binders[sg_hdr.binder_start as usize];
        assert!(sg_binder.operand >= SORT_GENERAL_BASE && sg_binder.operand < MONO_BASE);
        let ku = c.h.levels.param(50);
        let kv = c.h.levels.param(51);
        let us_vu = c.h.levels.intern_pair(kv, ku);
        let l_max = c.h.levels.max(ku, kv);
        let v_sort_max = c.v(Val::Sort(l_max));
        let v_sort_u = c.v(Val::Sort(ku));
        let mut sub = u32::MAX;
        assert!(c.check_binder_leaf_miss(
            sg_binder,
            v_sort_max,
            v_sort_max,
            0,
            0,
            sg_d.params,
            us_vu,
            &mut sub,
        ));
        assert!(!c.check_binder_leaf_miss(
            sg_binder,
            v_sort_u,
            v_sort_u,
            0,
            0,
            sg_d.params,
            us_vu,
            &mut sub,
        ));
        assert_eq!(c.take_err().into_kernel_error().code, "TYPE_MISMATCH");

        // 5. Under `verify_active() == true` (live `--verify-caches` sampling), direct `memo.wh`
        //    shortcuts in `unwrap_tele_pi` and `check_binder_leaf_miss` are bypassed so poisoned
        //    `memo.wh` fails closed with `CACHE_VERIFY_MISMATCH` on BOTH accept and reject paths.
        {
            let _verify_guard = crate::verify_cache::VerifyRateScope::enter(1);
            let mut cv = Check::new(&view, crate::nat::Primitives::new(&view), &ns);
            cv.limit = view.decls.len() as u32;
            assert!(cv.verify_active());

            let cva = cv.eval_v(c_a.0, 0);
            let cv_set_a = cv.eval_v(e_set_a.0, 0);
            let cv_set_a_wh = cv.whnf_v(cv_set_a);
            assert!(matches!(cv.node(cv_set_a_wh), Val::Pi(..)));

            // `unwrap_tele_pi` must bypass direct `memo.wh` reads while `verify_active` is set.
            assert!(!cv.match_tele_arrow_prop(cv_set_a, cva));
            let start3 = cv.h.args.len();
            cv.h.args.push(cva);
            assert_eq!(
                cv.rescue_tele_arrow_miss(ARROW_PROP_BASE, cv_set_a, start3, 1),
                Some(false)
            );
            cv.h.args.truncate(start3);

            // Prepare `TakeSortGen.{v, u}` binder (`Sort (max v u)`).
            let c_tid = cv.get_or_compile_telescope(sg_ix, sg_d.ty, sg_d.params);
            let c_hdr = cv.h.telescopes.headers[c_tid as usize];
            let c_binder = cv.h.telescopes.binders[c_hdr.binder_start as usize];
            let c_ku = cv.h.levels.param(50);
            let c_kv = cv.h.levels.param(51);
            let c_us_vu = cv.h.levels.intern_pair(c_kv, c_ku);
            let c_l_max = cv.h.levels.max(c_ku, c_kv);
            let cv_sort_max = cv.v(Val::Sort(c_l_max));
            let cv_sort_u = cv.v(Val::Sort(c_ku));

            // Poison reducible definition `AAlias`'s `memo.wh` to a WRONG Sort (`Sort u`): without
            // `!self.verify_active()`, `check_binder_leaf_miss` would reject directly with
            // `TYPE_MISMATCH` without auditing `memo.wh`. With `!self.verify_active()`, it falls
            // through to `eq_opt`/`whnf` and fails closed with `CACHE_VERIFY_MISMATCH`.
            let cv_aalias = cv.eval_v(c_aalias.0, 0);
            let saved_wh = cv.h.slots[cv_aalias as usize].memo.wh;
            cv.h.slots[cv_aalias as usize].memo.wh = cv_sort_u;
            let mut sub_rej = u32::MAX;
            assert!(!cv.check_binder_leaf_miss(
                c_binder,
                cv_aalias,
                cv_aalias,
                0,
                0,
                sg_d.params,
                c_us_vu,
                &mut sub_rej,
            ));
            assert_eq!(
                cv.take_err().into_kernel_error().code,
                "CACHE_VERIFY_MISMATCH"
            );

            // Poison `AAlias`'s `memo.wh` to a matching Sort (`Sort (max u v)`): must also fail
            // closed with `CACHE_VERIFY_MISMATCH`.
            cv.h.slots[cv_aalias as usize].memo.wh = cv_sort_max;
            let mut sub_acc = u32::MAX;
            assert!(!cv.check_binder_leaf_miss(
                c_binder,
                cv_aalias,
                cv_aalias,
                0,
                0,
                sg_d.params,
                c_us_vu,
                &mut sub_acc,
            ));
            assert_eq!(
                cv.take_err().into_kernel_error().code,
                "CACHE_VERIFY_MISMATCH"
            );
            cv.h.slots[cv_aalias as usize].memo.wh = saved_wh;
        }
    }
}
