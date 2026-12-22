#![forbid(unsafe_code)]
#![deny(clippy::wildcard_enum_match_arm)]

//! Deterministic verifiable execution receipts (`Receipt v1`), closed Taint Monoid,
//! canonical expression hashing, strict RFC 8259 receipt parser, and 3-tier receipt diffing.

use crate::arena::intern::GlobalArena;
use crate::kernel::CheckPolicy;
use crate::types::{Decl, ExprId, ExprTag, LevelId, LevelNode, NameId, NameNode};
use rustc_hash::FxHashMap;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::{self, Write as _};
#[cfg(feature = "native-io")]
use std::fs;
#[cfg(any(feature = "native-io", test))]
use std::io::{self, Read};
#[cfg(feature = "native-io")]
use std::path::Path;

#[cfg(feature = "native-io")]
pub use crate::fs_safe::write_atomic;
pub use crate::json::json_escape;
pub use crate::sha256::{
    bytes_to_hex, hash_reader_streaming, is_valid_sha256_hex, sha256_bytes, sha256_hex, Sha256,
};
#[cfg(feature = "native-io")]
pub use crate::sha256::{hash_file_handle, hash_file_streaming};

pub const RECEIPT_SCHEMA_VERSION: u32 = 1;
pub const MAX_RECEIPT_FILE_BYTES: u64 = 64 * 1024 * 1024;
const STANDARD_LEAN_AXIOMS: [&str; 3] = ["propext", "Classical.choice", "Quot.sound"];

// =============================================================================
// Closed Taint Monoid & Receipt Enums
// =============================================================================

#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Debug)]
pub enum VerificationTaint {
    OleanLibraryUnsafeSkipped,
    PublicOnlySkippedPrivate,
    TrustCompilerAxiomsPresent,
    SorryAxiomsPresent,
    PermittedExtraAxioms,
    LazyProofsPartial,
    SnapshotLoadedBase,
}

impl VerificationTaint {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::OleanLibraryUnsafeSkipped => "olean_library_unsafe_skipped",
            Self::PublicOnlySkippedPrivate => "public_only_skipped_private",
            Self::TrustCompilerAxiomsPresent => "trust_compiler_axioms_present",
            Self::SorryAxiomsPresent => "sorry_axioms_present",
            Self::PermittedExtraAxioms => "permitted_extra_axioms",
            Self::LazyProofsPartial => "lazy_proofs_partial",
            Self::SnapshotLoadedBase => "snapshot_loaded_base",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "olean_library_unsafe_skipped" => Some(Self::OleanLibraryUnsafeSkipped),
            "public_only_skipped_private" => Some(Self::PublicOnlySkippedPrivate),
            "trust_compiler_axioms_present" => Some(Self::TrustCompilerAxiomsPresent),
            "sorry_axioms_present" => Some(Self::SorryAxiomsPresent),
            "permitted_extra_axioms" => Some(Self::PermittedExtraAxioms),
            "lazy_proofs_partial" => Some(Self::LazyProofsPartial),
            "snapshot_loaded_base" => Some(Self::SnapshotLoadedBase),
            _ => None,
        }
    }
}

/// Closed Taint Monoid: identity `empty()`, associative/commutative/idempotent `join()`.
#[derive(Clone, Eq, PartialEq, Default, Debug)]
pub struct TaintSet {
    reasons: BTreeSet<VerificationTaint>,
}

impl TaintSet {
    pub fn empty() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, taint: VerificationTaint) {
        self.reasons.insert(taint);
    }

    pub fn join(&self, other: &Self) -> Self {
        let mut out = self.clone();
        for &t in &other.reasons {
            out.reasons.insert(t);
        }
        out
    }

    pub fn is_empty(&self) -> bool {
        self.reasons.is_empty()
    }

    pub fn is_tainted(&self) -> bool {
        !self.reasons.is_empty()
    }

    pub fn to_vec(&self) -> Vec<VerificationTaint> {
        self.reasons.iter().copied().collect()
    }

    pub fn as_strs(&self) -> Vec<&'static str> {
        self.reasons.iter().map(|t| t.as_str()).collect()
    }

    pub fn verdict_for_accepted(&self) -> Verdict {
        if self.reasons.is_empty() {
            Verdict::Verified
        } else {
            Verdict::TaintedVerified
        }
    }
}

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub enum Verdict {
    Verified,
    TaintedVerified,
    Rejected,
    Declined,
    ToolError,
}

impl Verdict {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Verified => "verified",
            Self::TaintedVerified => "tainted_verified",
            Self::Rejected => "rejected",
            Self::Declined => "declined",
            Self::ToolError => "tool_error",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "verified" => Some(Self::Verified),
            "tainted_verified" => Some(Self::TaintedVerified),
            "rejected" => Some(Self::Rejected),
            "declined" => Some(Self::Declined),
            "tool_error" => Some(Self::ToolError),
            _ => None,
        }
    }

    fn trust_rank(self) -> u8 {
        match self {
            Self::Verified => 3,
            Self::TaintedVerified => 2,
            Self::Rejected | Self::Declined | Self::ToolError => 1,
        }
    }
}

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub enum FailureKind {
    TypeError,
    AxiomPolicyViolation,
    ParseError,
    UnsupportedFeature,
    IoError,
}

impl FailureKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::TypeError => "type_error",
            Self::AxiomPolicyViolation => "axiom_policy_violation",
            Self::ParseError => "parse_error",
            Self::UnsupportedFeature => "unsupported_feature",
            Self::IoError => "io_error",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "type_error" => Some(Self::TypeError),
            "axiom_policy_violation" => Some(Self::AxiomPolicyViolation),
            "parse_error" => Some(Self::ParseError),
            "unsupported_feature" => Some(Self::UnsupportedFeature),
            "io_error" => Some(Self::IoError),
            _ => None,
        }
    }
}

pub fn is_standard_lean_axiom(name: &str) -> bool {
    STANDARD_LEAN_AXIOMS.contains(&name)
}

pub fn is_compiler_trust_axiom(name: &str) -> bool {
    matches!(
        name,
        "Lean.trustCompiler" | "Lean.ofReduceBool" | "Lean.ofReduceNat"
    )
}

pub fn policy_as_str(policy: CheckPolicy) -> &'static str {
    match policy {
        CheckPolicy::OleanLibrary => "olean_library",
        CheckPolicy::StrictArena => "strict_arena",
    }
}

pub fn parse_policy(s: &str) -> Option<CheckPolicy> {
    match s {
        "olean_library" => Some(CheckPolicy::OleanLibrary),
        "strict_arena" => Some(CheckPolicy::StrictArena),
        _ => None,
    }
}

// =============================================================================
// Canonical Expression & Declaration Type Hashing (iterative, MData/binder-invariant)
// =============================================================================

pub struct CanonicalExprHasher {
    name_cache: Vec<Option<[u8; 32]>>,
    global_level_cache: FxHashMap<LevelId, [u8; 32]>,
    local_level_cache: FxHashMap<LevelId, [u8; 32]>,
    global_expr_cache: FxHashMap<ExprId, [u8; 32]>,
    local_expr_cache: FxHashMap<ExprId, [u8; 32]>,
}

impl Default for CanonicalExprHasher {
    fn default() -> Self {
        Self::new()
    }
}

impl CanonicalExprHasher {
    pub fn new() -> Self {
        Self {
            name_cache: Vec::new(),
            global_level_cache: FxHashMap::default(),
            local_level_cache: FxHashMap::default(),
            global_expr_cache: FxHashMap::default(),
            local_expr_cache: FxHashMap::default(),
        }
    }

    pub fn decl_type_sha256(&mut self, arena: &GlobalArena, decl: &Decl) -> String {
        let (level_params, ty): (&[NameId], ExprId) = match decl {
            Decl::Axiom {
                level_params, ty, ..
            }
            | Decl::Definition {
                level_params, ty, ..
            }
            | Decl::Theorem {
                level_params, ty, ..
            }
            | Decl::Opaque {
                level_params, ty, ..
            }
            | Decl::Quot {
                level_params, ty, ..
            } => (level_params.as_ref(), *ty),
            Decl::Inductive(info) => (info.level_params.as_ref(), info.ty),
            Decl::Constructor(info) => (info.level_params.as_ref(), info.ty),
            Decl::Recursor(info) => (info.level_params.as_ref(), info.ty),
        };
        self.local_level_cache.clear();
        self.local_expr_cache.clear();
        let ty_digest = self.hash_expr(arena, ty, level_params);
        let mut h = Sha256::new();
        h.update(b"FLK_DECL_TYPE_V1");
        h.update(&(level_params.len() as u64).to_le_bytes());
        h.update(&ty_digest);
        bytes_to_hex(&h.finalize())
    }

    fn hash_name(&mut self, arena: &GlobalArena, nid: NameId) -> [u8; 32] {
        if self.name_cache.len() < arena.names.len() {
            self.name_cache.resize(arena.names.len(), None);
        }
        if let Some(Some(hit)) = self.name_cache.get(nid.0 as usize) {
            return *hit;
        }
        enum NameFrame {
            Visit(NameId),
            Finish(NameId),
        }
        let mut stack = vec![NameFrame::Visit(nid)];
        let max_steps = arena.names.len().saturating_mul(4).saturating_add(16);
        let mut steps = 0usize;
        while let Some(frame) = stack.pop() {
            steps += 1;
            if steps > max_steps {
                break;
            }
            match frame {
                NameFrame::Visit(cur) => {
                    let idx = cur.0 as usize;
                    if idx >= arena.names.len() {
                        continue;
                    }
                    if self.name_cache[idx].is_some() {
                        continue;
                    }
                    match &arena.names[idx] {
                        NameNode::Anonymous => {
                            self.name_cache[idx] = Some(sha256_bytes(b"FLK_NAME_ANON"));
                        }
                        NameNode::Str { parent, .. } | NameNode::Num { parent, .. } => {
                            stack.push(NameFrame::Finish(cur));
                            stack.push(NameFrame::Visit(*parent));
                        }
                    }
                }
                NameFrame::Finish(cur) => {
                    let idx = cur.0 as usize;
                    if idx >= arena.names.len() || self.name_cache[idx].is_some() {
                        continue;
                    }
                    let digest = match &arena.names[idx] {
                        NameNode::Anonymous => sha256_bytes(b"FLK_NAME_ANON"),
                        NameNode::Str { parent, s } => {
                            let p_dig = self
                                .name_cache
                                .get(parent.0 as usize)
                                .and_then(|x| *x)
                                .unwrap_or_else(|| sha256_bytes(b"FLK_NAME_INVALID"));
                            let mut h = Sha256::new();
                            h.update(b"FLK_NAME_STR");
                            h.update(&p_dig);
                            h.update(&(s.len() as u64).to_le_bytes());
                            h.update(s.as_bytes());
                            h.finalize()
                        }
                        NameNode::Num { parent, n } => {
                            let p_dig = self
                                .name_cache
                                .get(parent.0 as usize)
                                .and_then(|x| *x)
                                .unwrap_or_else(|| sha256_bytes(b"FLK_NAME_INVALID"));
                            let mut h = Sha256::new();
                            h.update(b"FLK_NAME_NUM");
                            h.update(&p_dig);
                            h.update(&n.to_le_bytes());
                            h.finalize()
                        }
                    };
                    self.name_cache[idx] = Some(digest);
                }
            }
        }
        self.name_cache
            .get(nid.0 as usize)
            .and_then(|x| *x)
            .unwrap_or_else(|| sha256_bytes(b"FLK_NAME_INVALID"))
    }

    fn level_lookup(&self, arena: &GlobalArena, lid: LevelId) -> Option<[u8; 32]> {
        let idx = lid.0 as usize;
        if idx >= arena.levels.len() {
            return Some(sha256_bytes(b"FLK_LVL_INVALID"));
        }
        if arena.level_has_param(lid) {
            self.local_level_cache.get(&lid).copied()
        } else {
            self.global_level_cache.get(&lid).copied()
        }
    }

    fn level_store(&mut self, arena: &GlobalArena, lid: LevelId, digest: [u8; 32]) {
        if (lid.0 as usize) >= arena.levels.len() {
            return;
        }
        if arena.level_has_param(lid) {
            self.local_level_cache.insert(lid, digest);
        } else {
            self.global_level_cache.insert(lid, digest);
        }
    }

    fn hash_level(
        &mut self,
        arena: &GlobalArena,
        lid: LevelId,
        level_params: &[NameId],
    ) -> [u8; 32] {
        if let Some(hit) = self.level_lookup(arena, lid) {
            return hit;
        }
        enum LvlFrame {
            Visit(LevelId),
            Finish(LevelId),
        }
        let mut stack = vec![LvlFrame::Visit(lid)];
        let max_steps = arena.levels.len().saturating_mul(4).saturating_add(16);
        let mut steps = 0usize;
        while let Some(frame) = stack.pop() {
            steps += 1;
            if steps > max_steps {
                break;
            }
            match frame {
                LvlFrame::Visit(cur) => {
                    if self.level_lookup(arena, cur).is_some() {
                        continue;
                    }
                    match arena.get_level(cur) {
                        LevelNode::Zero => {
                            self.level_store(arena, cur, sha256_bytes(b"FLK_LVL_ZERO"));
                        }
                        LevelNode::Param(p) => {
                            let mut h = Sha256::new();
                            if let Some(pos) = level_params.iter().position(|&lp| lp == p) {
                                h.update(b"FLK_LVL_PARAM_IDX");
                                h.update(&(pos as u64).to_le_bytes());
                            } else {
                                let p_dig = self.hash_name(arena, p);
                                h.update(b"FLK_LVL_PARAM_NAME");
                                h.update(&p_dig);
                            }
                            self.level_store(arena, cur, h.finalize());
                        }
                        LevelNode::Succ(inner) => {
                            stack.push(LvlFrame::Finish(cur));
                            stack.push(LvlFrame::Visit(inner));
                        }
                        LevelNode::Max(a, b) | LevelNode::IMax(a, b) => {
                            stack.push(LvlFrame::Finish(cur));
                            stack.push(LvlFrame::Visit(b));
                            stack.push(LvlFrame::Visit(a));
                        }
                    }
                }
                LvlFrame::Finish(cur) => {
                    if self.level_lookup(arena, cur).is_some() {
                        continue;
                    }
                    let digest = match arena.get_level(cur) {
                        LevelNode::Succ(inner) => {
                            let d = self
                                .level_lookup(arena, inner)
                                .unwrap_or_else(|| sha256_bytes(b"FLK_LVL_INVALID"));
                            let mut h = Sha256::new();
                            h.update(b"FLK_LVL_SUCC");
                            h.update(&d);
                            h.finalize()
                        }
                        LevelNode::Max(a, b) => {
                            let da = self
                                .level_lookup(arena, a)
                                .unwrap_or_else(|| sha256_bytes(b"FLK_LVL_INVALID"));
                            let db = self
                                .level_lookup(arena, b)
                                .unwrap_or_else(|| sha256_bytes(b"FLK_LVL_INVALID"));
                            let mut h = Sha256::new();
                            h.update(b"FLK_LVL_MAX");
                            h.update(&da);
                            h.update(&db);
                            h.finalize()
                        }
                        LevelNode::IMax(a, b) => {
                            let da = self
                                .level_lookup(arena, a)
                                .unwrap_or_else(|| sha256_bytes(b"FLK_LVL_INVALID"));
                            let db = self
                                .level_lookup(arena, b)
                                .unwrap_or_else(|| sha256_bytes(b"FLK_LVL_INVALID"));
                            let mut h = Sha256::new();
                            h.update(b"FLK_LVL_IMAX");
                            h.update(&da);
                            h.update(&db);
                            h.finalize()
                        }
                        LevelNode::Zero | LevelNode::Param(_) => unreachable!(),
                    };
                    self.level_store(arena, cur, digest);
                }
            }
        }
        self.level_lookup(arena, lid)
            .unwrap_or_else(|| sha256_bytes(b"FLK_LVL_INVALID"))
    }

    fn strip_mdata_bounded(arena: &GlobalArena, mut eid: ExprId) -> Option<ExprId> {
        let limit = arena.expr_hot.len().min(4096) + 1;
        for _ in 0..limit {
            let idx = eid.0 as usize;
            if idx >= arena.expr_hot.len() {
                return None;
            }
            let hot = arena.get_expr(eid);
            if hot.tag == ExprTag::MData {
                eid = ExprId(hot.a);
            } else {
                return Some(eid);
            }
        }
        None
    }

    fn expr_lookup(&self, arena: &GlobalArena, eid: ExprId) -> Option<[u8; 32]> {
        if (eid.0 as usize) >= arena.expr_hot.len() {
            return Some(sha256_bytes(b"FLK_EXPR_INVALID"));
        }
        if arena.expr_has_level_param(eid) {
            self.local_expr_cache.get(&eid).copied()
        } else {
            self.global_expr_cache.get(&eid).copied()
        }
    }

    fn expr_store(&mut self, arena: &GlobalArena, eid: ExprId, digest: [u8; 32]) {
        if (eid.0 as usize) >= arena.expr_hot.len() {
            return;
        }
        if arena.expr_has_level_param(eid) {
            self.local_expr_cache.insert(eid, digest);
        } else {
            self.global_expr_cache.insert(eid, digest);
        }
    }

    fn hash_expr(&mut self, arena: &GlobalArena, eid: ExprId, level_params: &[NameId]) -> [u8; 32] {
        let Some(root) = Self::strip_mdata_bounded(arena, eid) else {
            return sha256_bytes(b"FLK_EXPR_INVALID");
        };
        if let Some(hit) = self.expr_lookup(arena, root) {
            return hit;
        }
        enum ExprFrame {
            Visit(ExprId),
            Finish(ExprId),
        }
        let mut stack = vec![ExprFrame::Visit(root)];
        let max_steps = arena.expr_hot.len().saturating_mul(6).saturating_add(64);
        let mut steps = 0usize;
        while let Some(frame) = stack.pop() {
            steps += 1;
            if steps > max_steps {
                break;
            }
            match frame {
                ExprFrame::Visit(raw) => {
                    let Some(cur) = Self::strip_mdata_bounded(arena, raw) else {
                        continue;
                    };
                    if self.expr_lookup(arena, cur).is_some() {
                        continue;
                    }
                    let hot = arena.get_expr(cur);
                    match hot.tag {
                        ExprTag::BVar => {
                            let mut h = Sha256::new();
                            h.update(b"FLK_EXPR_BVAR");
                            h.update(&hot.a.to_le_bytes());
                            self.expr_store(arena, cur, h.finalize());
                        }
                        ExprTag::Sort => {
                            let ldig = self.hash_level(arena, LevelId(hot.a), level_params);
                            let mut h = Sha256::new();
                            h.update(b"FLK_EXPR_SORT");
                            h.update(&ldig);
                            self.expr_store(arena, cur, h.finalize());
                        }
                        ExprTag::Const => {
                            let ndig = self.hash_name(arena, NameId(hot.a));
                            let levels = arena.get_const_levels_from_hot(hot);
                            let mut h = Sha256::new();
                            h.update(b"FLK_EXPR_CONST");
                            h.update(&ndig);
                            h.update(&(levels.len() as u64).to_le_bytes());
                            for &lvl in levels {
                                let ldig = self.hash_level(arena, lvl, level_params);
                                h.update(&ldig);
                            }
                            self.expr_store(arena, cur, h.finalize());
                        }
                        ExprTag::LitNat => {
                            let mut h = Sha256::new();
                            h.update(b"FLK_EXPR_LIT_NAT");
                            if let Some(u) = arena.get_lit_nat_u64(cur) {
                                h.update(&[0u8]);
                                h.update(&u.to_le_bytes());
                            } else if let Some(big) = arena.get_lit_bignat(cur) {
                                let le = big.to_bytes_le();
                                h.update(&[1u8]);
                                h.update(&(le.len() as u64).to_le_bytes());
                                h.update(&le);
                            } else {
                                h.update(&[2u8]);
                            }
                            self.expr_store(arena, cur, h.finalize());
                        }
                        ExprTag::LitStr => {
                            let s = arena.get_lit_str(cur);
                            let mut h = Sha256::new();
                            h.update(b"FLK_EXPR_LIT_STR");
                            h.update(&(s.len() as u64).to_le_bytes());
                            h.update(s.as_bytes());
                            self.expr_store(arena, cur, h.finalize());
                        }
                        ExprTag::FVar => {
                            let mut h = Sha256::new();
                            h.update(b"FLK_EXPR_FVAR");
                            h.update(&hot.a.to_le_bytes());
                            self.expr_store(arena, cur, h.finalize());
                        }
                        ExprTag::App | ExprTag::Lam | ExprTag::ForallE => {
                            stack.push(ExprFrame::Finish(cur));
                            stack.push(ExprFrame::Visit(ExprId(hot.b)));
                            stack.push(ExprFrame::Visit(ExprId(hot.a)));
                        }
                        ExprTag::LetE => {
                            stack.push(ExprFrame::Finish(cur));
                            stack.push(ExprFrame::Visit(ExprId(hot.c)));
                            stack.push(ExprFrame::Visit(ExprId(hot.b)));
                            stack.push(ExprFrame::Visit(ExprId(hot.a)));
                        }
                        ExprTag::Proj => {
                            stack.push(ExprFrame::Finish(cur));
                            stack.push(ExprFrame::Visit(ExprId(hot.c)));
                        }
                        ExprTag::MData => {
                            unreachable!("strip_mdata_bounded already stripped MData");
                        }
                    }
                }
                ExprFrame::Finish(cur) => {
                    if self.expr_lookup(arena, cur).is_some() {
                        continue;
                    }
                    let hot = arena.get_expr(cur);
                    let lookup_child = |this: &Self, child: ExprId| -> [u8; 32] {
                        Self::strip_mdata_bounded(arena, child)
                            .and_then(|c| this.expr_lookup(arena, c))
                            .unwrap_or_else(|| sha256_bytes(b"FLK_EXPR_INVALID"))
                    };
                    let digest = match hot.tag {
                        ExprTag::App => {
                            let df = lookup_child(self, ExprId(hot.a));
                            let da = lookup_child(self, ExprId(hot.b));
                            let mut h = Sha256::new();
                            h.update(b"FLK_EXPR_APP");
                            h.update(&df);
                            h.update(&da);
                            h.finalize()
                        }
                        ExprTag::Lam => {
                            let dd = lookup_child(self, ExprId(hot.a));
                            let db = lookup_child(self, ExprId(hot.b));
                            let mut h = Sha256::new();
                            h.update(b"FLK_EXPR_LAM");
                            h.update(&dd);
                            h.update(&db);
                            h.finalize()
                        }
                        ExprTag::ForallE => {
                            let dd = lookup_child(self, ExprId(hot.a));
                            let db = lookup_child(self, ExprId(hot.b));
                            let mut h = Sha256::new();
                            h.update(b"FLK_EXPR_FORALL");
                            h.update(&dd);
                            h.update(&db);
                            h.finalize()
                        }
                        ExprTag::LetE => {
                            let dt = lookup_child(self, ExprId(hot.a));
                            let dv = lookup_child(self, ExprId(hot.b));
                            let db = lookup_child(self, ExprId(hot.c));
                            let mut h = Sha256::new();
                            h.update(b"FLK_EXPR_LET");
                            h.update(&dt);
                            h.update(&dv);
                            h.update(&db);
                            h.finalize()
                        }
                        ExprTag::Proj => {
                            let ndig = self.hash_name(arena, NameId(hot.a));
                            let ds = lookup_child(self, ExprId(hot.c));
                            let mut h = Sha256::new();
                            h.update(b"FLK_EXPR_PROJ");
                            h.update(&ndig);
                            h.update(&hot.b.to_le_bytes());
                            h.update(&ds);
                            h.finalize()
                        }
                        ExprTag::BVar
                        | ExprTag::Sort
                        | ExprTag::Const
                        | ExprTag::LitNat
                        | ExprTag::LitStr
                        | ExprTag::FVar
                        | ExprTag::MData => unreachable!(),
                    };
                    self.expr_store(arena, cur, digest);
                }
            }
        }
        self.expr_lookup(arena, root)
            .unwrap_or_else(|| sha256_bytes(b"FLK_EXPR_INVALID"))
    }
}

// =============================================================================
// Receipt v1 & Timing Sidecar Models
// =============================================================================

#[derive(Clone, Eq, PartialEq, Debug)]
pub struct VerifierInfo {
    pub git_rev: String,
    pub version: String,
    pub policy: CheckPolicy,
    pub flags: Vec<String>,
}

#[derive(Clone, Eq, PartialEq, Ord, PartialOrd, Debug)]
pub struct ReceiptInput {
    pub kind: String,
    pub path: String,
    pub bytes: u64,
    pub sha256: String,
}

#[derive(Clone, Eq, PartialEq, Ord, PartialOrd, Debug)]
pub struct ReceiptTarget {
    pub name: String,
    pub type_sha256: String,
}

#[derive(Clone, Eq, PartialEq, Debug)]
pub struct ReceiptV1 {
    pub schema_version: u32,
    pub verifier: VerifierInfo,
    pub inputs: Vec<ReceiptInput>,
    pub targets: Vec<ReceiptTarget>,
    pub verdict: Verdict,
    pub axioms: Vec<String>,
    pub sorry_declarations: Vec<String>,
    pub unsafe_skipped: usize,
    pub trust_axioms: usize,
    pub failure_kind: Option<FailureKind>,
    pub failure_reason: Option<String>,
    pub taint_reasons: Vec<VerificationTaint>,
}

impl ReceiptV1 {
    pub fn is_tainted(&self) -> bool {
        !self.taint_reasons.is_empty()
    }

    pub fn validate_invariants(&self) -> Result<(), String> {
        if self.schema_version != RECEIPT_SCHEMA_VERSION {
            return Err(format!(
                "unsupported schema_version {} (expected {})",
                self.schema_version, RECEIPT_SCHEMA_VERSION
            ));
        }
        if self.verifier.version.is_empty() {
            return Err("verifier.version must be non-empty".to_string());
        }
        if self.verifier.git_rev.is_empty() {
            return Err("verifier.git_rev must be non-empty".to_string());
        }
        for inp in &self.inputs {
            if inp.kind.is_empty() || inp.path.is_empty() {
                return Err("receipt input kind and path must be non-empty".to_string());
            }
            if !is_valid_sha256_hex(&inp.sha256) {
                return Err(format!("invalid input sha256 for {}", inp.path));
            }
        }
        for tgt in &self.targets {
            if tgt.name.is_empty() {
                return Err("receipt target name must be non-empty".to_string());
            }
            if !is_valid_sha256_hex(&tgt.type_sha256) {
                return Err(format!("invalid target type_sha256 for {}", tgt.name));
            }
        }
        let is_extra_axiom = |ax: &str| {
            !is_standard_lean_axiom(ax) && !is_compiler_trust_axiom(ax) && ax != "sorryAx"
        };
        let flag_permits_extra_axiom = |flag: &str| {
            flag.strip_prefix("--allowed-axioms=").is_some_and(|list| {
                list.split(',')
                    .map(str::trim)
                    .any(|ax| !ax.is_empty() && is_extra_axiom(ax))
            })
        };
        let is_tainting_flag = |flag: &str| {
            matches!(
                flag,
                "--allow-unsafe" | "--public-only" | "--lazy-proofs" | "--snapshot-in"
            ) || flag_permits_extra_axiom(flag)
        };
        match self.verdict {
            Verdict::Verified => {
                if !self.taint_reasons.is_empty() {
                    return Err("verdict=verified cannot have non-empty taint_reasons".to_string());
                }
                if self.unsafe_skipped > 0 || self.trust_axioms > 0 {
                    return Err(
                        "verdict=verified cannot have unsafe_skipped > 0 or trust_axioms > 0"
                            .to_string(),
                    );
                }
                if !self.sorry_declarations.is_empty() || self.axioms.iter().any(|a| a == "sorryAx")
                {
                    return Err("verdict=verified cannot contain sorryAx".to_string());
                }
                if let Some(ax) = self.axioms.iter().find(|a| is_compiler_trust_axiom(a)) {
                    return Err(format!(
                        "verdict=verified cannot contain compiler-trust axiom {ax:?}"
                    ));
                }
                if let Some(ax) = self.axioms.iter().find(|a| !is_standard_lean_axiom(a)) {
                    return Err(format!(
                        "verdict=verified cannot contain non-standard axiom {ax:?}"
                    ));
                }
                if self.verifier.policy == CheckPolicy::OleanLibrary {
                    return Err("verdict=verified cannot use policy=olean_library".to_string());
                }
                if let Some(flag) = self.verifier.flags.iter().find(|f| is_tainting_flag(f)) {
                    return Err(format!(
                        "verdict=verified cannot carry tainting flag {flag:?}"
                    ));
                }
                if self.failure_kind.is_some() || self.failure_reason.is_some() {
                    return Err("verdict=verified cannot carry failure metadata".to_string());
                }
            }
            Verdict::TaintedVerified => {
                if self.taint_reasons.is_empty() {
                    return Err(
                        "verdict=tainted_verified must have non-empty taint_reasons".to_string()
                    );
                }
                if self.failure_kind.is_some() || self.failure_reason.is_some() {
                    return Err(
                        "verdict=tainted_verified cannot carry failure metadata".to_string()
                    );
                }
                if (self.verifier.policy == CheckPolicy::OleanLibrary
                    || self.unsafe_skipped > 0
                    || self.verifier.flags.iter().any(|f| f == "--allow-unsafe"))
                    && !self
                        .taint_reasons
                        .contains(&VerificationTaint::OleanLibraryUnsafeSkipped)
                {
                    return Err(
                        "verdict=tainted_verified missing olean_library_unsafe_skipped taint"
                            .to_string(),
                    );
                }
                if self.verifier.flags.iter().any(|f| f == "--public-only")
                    && !self
                        .taint_reasons
                        .contains(&VerificationTaint::PublicOnlySkippedPrivate)
                {
                    return Err(
                        "verdict=tainted_verified missing public_only_skipped_private taint"
                            .to_string(),
                    );
                }
                if self.verifier.flags.iter().any(|f| f == "--lazy-proofs")
                    && !self
                        .taint_reasons
                        .contains(&VerificationTaint::LazyProofsPartial)
                {
                    return Err(
                        "verdict=tainted_verified missing lazy_proofs_partial taint".to_string()
                    );
                }
                if self.verifier.flags.iter().any(|f| f == "--snapshot-in")
                    && !self
                        .taint_reasons
                        .contains(&VerificationTaint::SnapshotLoadedBase)
                {
                    return Err(
                        "verdict=tainted_verified missing snapshot_loaded_base taint".to_string(),
                    );
                }
                if (self.trust_axioms > 0 || self.axioms.iter().any(|a| is_compiler_trust_axiom(a)))
                    && !self
                        .taint_reasons
                        .contains(&VerificationTaint::TrustCompilerAxiomsPresent)
                {
                    return Err(
                        "verdict=tainted_verified missing trust_compiler_axioms_present taint"
                            .to_string(),
                    );
                }
                if (!self.sorry_declarations.is_empty()
                    || self.axioms.iter().any(|a| a == "sorryAx"))
                    && !self
                        .taint_reasons
                        .contains(&VerificationTaint::SorryAxiomsPresent)
                {
                    return Err(
                        "verdict=tainted_verified missing sorry_axioms_present taint".to_string(),
                    );
                }
                if (self.axioms.iter().any(|a| is_extra_axiom(a))
                    || self
                        .verifier
                        .flags
                        .iter()
                        .any(|f| flag_permits_extra_axiom(f)))
                    && !self
                        .taint_reasons
                        .contains(&VerificationTaint::PermittedExtraAxioms)
                {
                    return Err(
                        "verdict=tainted_verified missing permitted_extra_axioms taint".to_string(),
                    );
                }
            }
            Verdict::Rejected | Verdict::Declined | Verdict::ToolError => {
                if self.failure_kind.is_none() {
                    return Err(format!(
                        "verdict={} must include non-null failure_kind",
                        self.verdict.as_str()
                    ));
                }
                if self.failure_reason.as_deref().is_none_or(str::is_empty) {
                    return Err(format!(
                        "verdict={} must include non-empty failure_reason",
                        self.verdict.as_str()
                    ));
                }
            }
        }
        Ok(())
    }

    pub fn to_json_compact(&self) -> String {
        let mut out = String::new();
        self.write_json(&mut out, false);
        out
    }

    pub fn to_json_pretty(&self) -> String {
        let mut out = String::new();
        self.write_json(&mut out, true);
        out.push('\n');
        out
    }

    fn write_json(&self, out: &mut String, pretty: bool) {
        let nl = if pretty { "\n" } else { "" };
        let i1 = if pretty { "  " } else { "" };
        let i2 = if pretty { "    " } else { "" };
        let sp = if pretty { " " } else { "" };

        out.push('{');
        out.push_str(nl);
        let _ = write!(
            out,
            "{i1}\"schema_version\":{sp}{},{nl}",
            self.schema_version
        );

        // verifier
        let _ = write!(out, "{i1}\"verifier\":{sp}{{{nl}");
        let _ = write!(
            out,
            "{i2}\"git_rev\":{sp}{},{nl}",
            json_escape(&self.verifier.git_rev)
        );
        let _ = write!(
            out,
            "{i2}\"version\":{sp}{},{nl}",
            json_escape(&self.verifier.version)
        );
        let _ = write!(
            out,
            "{i2}\"policy\":{sp}{},{nl}",
            json_escape(policy_as_str(self.verifier.policy))
        );
        let _ = write!(
            out,
            "{i2}\"flags\":{sp}{}{nl}",
            json_str_array(&self.verifier.flags, pretty)
        );
        let _ = write!(out, "{i1}}},{nl}");

        // inputs
        let _ = write!(out, "{i1}\"inputs\":{sp}[");
        for (idx, inp) in self.inputs.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            if pretty {
                out.push('\n');
                out.push_str(i2);
            }
            let _ = write!(
                out,
                "{{\"kind\":{sp}{},{sp}\"path\":{sp}{},{sp}\"bytes\":{sp}{},{sp}\"sha256\":{sp}{}}}",
                json_escape(&inp.kind),
                json_escape(&inp.path),
                inp.bytes,
                json_escape(&inp.sha256)
            );
        }
        if pretty && !self.inputs.is_empty() {
            out.push('\n');
            out.push_str(i1);
        }
        let _ = write!(out, "],{nl}");

        // targets
        let _ = write!(out, "{i1}\"targets\":{sp}[");
        for (idx, tgt) in self.targets.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            if pretty {
                out.push('\n');
                out.push_str(i2);
            }
            let _ = write!(
                out,
                "{{\"name\":{sp}{},{sp}\"type_sha256\":{sp}{}}}",
                json_escape(&tgt.name),
                json_escape(&tgt.type_sha256)
            );
        }
        if pretty && !self.targets.is_empty() {
            out.push('\n');
            out.push_str(i1);
        }
        let _ = write!(out, "],{nl}");

        let _ = write!(
            out,
            "{i1}\"verdict\":{sp}{},{nl}",
            json_escape(self.verdict.as_str())
        );
        let _ = write!(
            out,
            "{i1}\"axioms\":{sp}{},{nl}",
            json_str_array(&self.axioms, pretty)
        );
        let _ = write!(
            out,
            "{i1}\"sorry_declarations\":{sp}{},{nl}",
            json_str_array(&self.sorry_declarations, pretty)
        );
        let _ = write!(
            out,
            "{i1}\"unsafe_skipped\":{sp}{},{nl}",
            self.unsafe_skipped
        );
        let _ = write!(out, "{i1}\"trust_axioms\":{sp}{},{nl}", self.trust_axioms);
        let fk_json = self
            .failure_kind
            .map_or_else(|| "null".to_string(), |k| json_escape(k.as_str()));
        let _ = write!(out, "{i1}\"failure_kind\":{sp}{fk_json},{nl}");
        let fr_json = self
            .failure_reason
            .as_deref()
            .map_or_else(|| "null".to_string(), json_escape);
        let _ = write!(out, "{i1}\"failure_reason\":{sp}{fr_json},{nl}");
        let taint_strs: Vec<String> = self
            .taint_reasons
            .iter()
            .map(|t| t.as_str().to_string())
            .collect();
        let _ = write!(
            out,
            "{i1}\"taint_reasons\":{sp}{}{nl}",
            json_str_array(&taint_strs, pretty)
        );
        out.push('}');
    }

    pub fn from_json_str(input: &str) -> Result<Self, String> {
        let mut p = JsonReceiptParser {
            src: input.as_bytes(),
            pos: 0,
        };
        let receipt = p.parse_receipt_root()?;
        p.skip_ws();
        if p.pos != p.src.len() {
            return Err(format!("trailing JSON bytes at offset {}", p.pos));
        }
        receipt.validate_invariants()?;
        Ok(receipt)
    }

    #[cfg(feature = "native-io")]
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let (file, meta) = crate::fs_safe::open_regular_file_nofollow(path, "receipt_io")
            .map_err(|e| format!("cannot open receipt {}: {}", path.display(), e.detail))?;
        if meta.len() > MAX_RECEIPT_FILE_BYTES {
            return Err(format!(
                "receipt {} exceeds maximum size {} bytes",
                path.display(),
                MAX_RECEIPT_FILE_BYTES
            ));
        }
        let pre = usize::try_from(meta.len().min(MAX_RECEIPT_FILE_BYTES)).unwrap_or(0);
        let mut bytes = Vec::with_capacity(pre);
        file.take(MAX_RECEIPT_FILE_BYTES.saturating_add(1))
            .read_to_end(&mut bytes)
            .map_err(|e| format!("cannot read receipt {}: {e}", path.display()))?;
        if (bytes.len() as u64) > MAX_RECEIPT_FILE_BYTES {
            return Err(format!(
                "receipt {} exceeds maximum size {} bytes",
                path.display(),
                MAX_RECEIPT_FILE_BYTES
            ));
        }
        let text = std::str::from_utf8(&bytes)
            .map_err(|e| format!("receipt {} is not valid UTF-8: {e}", path.display()))?;
        Self::from_json_str(text)
    }
}

pub struct TimingSidecarV1 {
    pub threads: usize,
    pub wall_s: f64,
    pub elapsed_ms: f64,
    pub peak_rss_mib: f64,
    pub load_s: f64,
    pub dag_s: f64,
    pub check_s: f64,
    pub kproof_parse_ms: f64,
    pub dag_nodes: usize,
    pub dag_edges: usize,
    pub ideal_weighted_speedup: f64,
    pub cache_hits: u64,
    pub cache_misses: u64,
}

impl TimingSidecarV1 {
    pub fn to_json_pretty(&self) -> String {
        format!(
            "{{\n  \"schema_version\": 1,\n  \"threads\": {},\n  \"wall_s\": {:.6},\n  \"elapsed_ms\": {:.3},\n  \"peak_rss_mib\": {:.3},\n  \"load_s\": {:.6},\n  \"dag_s\": {:.6},\n  \"check_s\": {:.6},\n  \"kproof_parse_ms\": {:.3},\n  \"dag_nodes\": {},\n  \"dag_edges\": {},\n  \"ideal_weighted_speedup\": {:.3},\n  \"cache_hits\": {},\n  \"cache_misses\": {}\n}}\n",
            self.threads,
            safe_non_neg_f64(self.wall_s),
            safe_non_neg_f64(self.elapsed_ms),
            safe_non_neg_f64(self.peak_rss_mib),
            safe_non_neg_f64(self.load_s),
            safe_non_neg_f64(self.dag_s),
            safe_non_neg_f64(self.check_s),
            safe_non_neg_f64(self.kproof_parse_ms),
            self.dag_nodes,
            self.dag_edges,
            safe_non_neg_f64(self.ideal_weighted_speedup),
            self.cache_hits,
            self.cache_misses,
        )
    }
}

#[inline]
fn safe_non_neg_f64(v: f64) -> f64 {
    if v.is_finite() && v >= 0.0 {
        v
    } else {
        0.0
    }
}

fn json_str_array(items: &[String], pretty: bool) -> String {
    let mut out = String::new();
    crate::json::push_json_str_array(&mut out, items, if pretty { ", " } else { "," });
    out
}

// =============================================================================
// Strict RFC 8259 Receipt Parser (rejects unknown fields & duplicate keys)
// =============================================================================

struct JsonReceiptParser<'a> {
    src: &'a [u8],
    pos: usize,
}

impl<'a> JsonReceiptParser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.src.len()
            && matches!(self.src[self.pos], b' ' | b'\t' | b'\r' | b'\n')
        {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.src.get(self.pos).copied()
    }

    fn expect(&mut self, b: u8) -> Result<(), String> {
        self.skip_ws();
        match self.peek() {
            Some(c) if c == b => {
                self.pos += 1;
                Ok(())
            }
            other => Err(format!(
                "expected {:?}, got {other:?} at offset {}",
                b as char, self.pos
            )),
        }
    }

    fn consume(&mut self, b: u8) -> bool {
        self.skip_ws();
        if self.peek() == Some(b) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.expect(b'"')?;
        crate::json::parse_json_string_after_open_quote(self.src, &mut self.pos)
            .map_err(str::to_owned)
    }

    fn parse_u64(&mut self) -> Result<u64, String> {
        self.skip_ws();
        let start = self.pos;
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err("leading zero in JSON integer".to_string());
                }
            }
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            other => {
                return Err(format!(
                    "expected unsigned JSON integer, got {other:?} at offset {}",
                    self.pos
                ))
            }
        }
        if matches!(self.peek(), Some(b'.' | b'e' | b'E')) {
            return Err("expected integer, got floating-point JSON number".to_string());
        }
        let s = std::str::from_utf8(&self.src[start..self.pos]).map_err(|e| e.to_string())?;
        s.parse::<u64>()
            .map_err(|e| format!("invalid integer {s:?}: {e}"))
    }

    fn parse_opt_string(&mut self) -> Result<Option<String>, String> {
        self.skip_ws();
        if self.src[self.pos..].starts_with(b"null") {
            self.pos += 4;
            Ok(None)
        } else {
            self.parse_string().map(Some)
        }
    }

    fn parse_string_array(&mut self) -> Result<Vec<String>, String> {
        self.expect(b'[')?;
        let mut out = Vec::new();
        if self.consume(b']') {
            return Ok(out);
        }
        loop {
            out.push(self.parse_string()?);
            if self.consume(b']') {
                return Ok(out);
            }
            self.expect(b',')?;
        }
    }

    fn parse_verifier(&mut self) -> Result<VerifierInfo, String> {
        self.expect(b'{')?;
        let mut git_rev = None;
        let mut version = None;
        let mut policy = None;
        let mut flags = None;
        let mut seen = 0u8;
        if !self.consume(b'}') {
            loop {
                let key = self.parse_string()?;
                self.expect(b':')?;
                let bit = match key.as_str() {
                    "git_rev" => 1 << 0,
                    "version" => 1 << 1,
                    "policy" => 1 << 2,
                    "flags" => 1 << 3,
                    other => return Err(format!("unknown verifier field: {other:?}")),
                };
                if (seen & bit) != 0 {
                    return Err(format!("duplicate verifier field: {key:?}"));
                }
                seen |= bit;
                match key.as_str() {
                    "git_rev" => git_rev = Some(self.parse_string()?),
                    "version" => version = Some(self.parse_string()?),
                    "policy" => {
                        let raw = self.parse_string()?;
                        policy = Some(
                            parse_policy(&raw)
                                .ok_or_else(|| format!("unknown verifier.policy: {raw:?}"))?,
                        );
                    }
                    "flags" => flags = Some(self.parse_string_array()?),
                    _ => unreachable!(),
                }
                if self.consume(b'}') {
                    break;
                }
                self.expect(b',')?;
            }
        }
        if seen != 0b1111 {
            return Err("missing required field(s) in verifier object".to_string());
        }
        Ok(VerifierInfo {
            git_rev: git_rev.ok_or("missing verifier.git_rev")?,
            version: version.ok_or("missing verifier.version")?,
            policy: policy.ok_or("missing verifier.policy")?,
            flags: flags.ok_or("missing verifier.flags")?,
        })
    }

    fn parse_input(&mut self) -> Result<ReceiptInput, String> {
        self.expect(b'{')?;
        let mut kind = None;
        let mut path = None;
        let mut bytes = None;
        let mut sha256 = None;
        let mut seen = 0u8;
        if !self.consume(b'}') {
            loop {
                let key = self.parse_string()?;
                self.expect(b':')?;
                let bit = match key.as_str() {
                    "kind" => 1 << 0,
                    "path" => 1 << 1,
                    "bytes" => 1 << 2,
                    "sha256" => 1 << 3,
                    other => return Err(format!("unknown input field: {other:?}")),
                };
                if (seen & bit) != 0 {
                    return Err(format!("duplicate input field: {key:?}"));
                }
                seen |= bit;
                match key.as_str() {
                    "kind" => kind = Some(self.parse_string()?),
                    "path" => path = Some(self.parse_string()?),
                    "bytes" => bytes = Some(self.parse_u64()?),
                    "sha256" => sha256 = Some(self.parse_string()?),
                    _ => unreachable!(),
                }
                if self.consume(b'}') {
                    break;
                }
                self.expect(b',')?;
            }
        }
        if seen != 0b1111 {
            return Err("missing required field(s) in inputs[] item".to_string());
        }
        Ok(ReceiptInput {
            kind: kind.ok_or("missing input.kind")?,
            path: path.ok_or("missing input.path")?,
            bytes: bytes.ok_or("missing input.bytes")?,
            sha256: sha256.ok_or("missing input.sha256")?,
        })
    }

    fn parse_inputs(&mut self) -> Result<Vec<ReceiptInput>, String> {
        self.expect(b'[')?;
        let mut out = Vec::new();
        if self.consume(b']') {
            return Ok(out);
        }
        loop {
            out.push(self.parse_input()?);
            if self.consume(b']') {
                return Ok(out);
            }
            self.expect(b',')?;
        }
    }

    fn parse_target(&mut self) -> Result<ReceiptTarget, String> {
        self.expect(b'{')?;
        let mut name = None;
        let mut type_sha256 = None;
        let mut seen = 0u8;
        if !self.consume(b'}') {
            loop {
                let key = self.parse_string()?;
                self.expect(b':')?;
                let bit = match key.as_str() {
                    "name" => 1 << 0,
                    "type_sha256" => 1 << 1,
                    other => return Err(format!("unknown target field: {other:?}")),
                };
                if (seen & bit) != 0 {
                    return Err(format!("duplicate target field: {key:?}"));
                }
                seen |= bit;
                match key.as_str() {
                    "name" => name = Some(self.parse_string()?),
                    "type_sha256" => type_sha256 = Some(self.parse_string()?),
                    _ => unreachable!(),
                }
                if self.consume(b'}') {
                    break;
                }
                self.expect(b',')?;
            }
        }
        if seen != 0b11 {
            return Err("missing required field(s) in targets[] item".to_string());
        }
        Ok(ReceiptTarget {
            name: name.ok_or("missing target.name")?,
            type_sha256: type_sha256.ok_or("missing target.type_sha256")?,
        })
    }

    fn parse_targets(&mut self) -> Result<Vec<ReceiptTarget>, String> {
        self.expect(b'[')?;
        let mut out = Vec::new();
        if self.consume(b']') {
            return Ok(out);
        }
        loop {
            out.push(self.parse_target()?);
            if self.consume(b']') {
                return Ok(out);
            }
            self.expect(b',')?;
        }
    }

    fn parse_receipt_root(&mut self) -> Result<ReceiptV1, String> {
        self.expect(b'{')?;
        let mut schema_version = None;
        let mut verifier = None;
        let mut inputs = None;
        let mut targets = None;
        let mut verdict = None;
        let mut axioms = None;
        let mut sorry_declarations = None;
        let mut unsafe_skipped = None;
        let mut trust_axioms = None;
        let mut failure_kind = None;
        let mut failure_reason = None;
        let mut taint_reasons = None;
        let mut seen = 0u32;

        if !self.consume(b'}') {
            loop {
                let key = self.parse_string()?;
                self.expect(b':')?;
                let bit = match key.as_str() {
                    "schema_version" => 1 << 0,
                    "verifier" => 1 << 1,
                    "inputs" => 1 << 2,
                    "targets" => 1 << 3,
                    "verdict" => 1 << 4,
                    "axioms" => 1 << 5,
                    "sorry_declarations" => 1 << 6,
                    "unsafe_skipped" => 1 << 7,
                    "trust_axioms" => 1 << 8,
                    "failure_kind" => 1 << 9,
                    "failure_reason" => 1 << 10,
                    "taint_reasons" => 1 << 11,
                    other => return Err(format!("unknown receipt field: {other:?}")),
                };
                if (seen & bit) != 0 {
                    return Err(format!("duplicate receipt field: {key:?}"));
                }
                seen |= bit;
                match key.as_str() {
                    "schema_version" => {
                        let v = self.parse_u64()?;
                        schema_version =
                            Some(u32::try_from(v).map_err(|_| "schema_version out of range")?);
                    }
                    "verifier" => verifier = Some(self.parse_verifier()?),
                    "inputs" => inputs = Some(self.parse_inputs()?),
                    "targets" => targets = Some(self.parse_targets()?),
                    "verdict" => {
                        let raw = self.parse_string()?;
                        verdict = Some(
                            Verdict::parse(&raw)
                                .ok_or_else(|| format!("unknown verdict: {raw:?}"))?,
                        );
                    }
                    "axioms" => axioms = Some(self.parse_string_array()?),
                    "sorry_declarations" => sorry_declarations = Some(self.parse_string_array()?),
                    "unsafe_skipped" => {
                        let v = self.parse_u64()?;
                        unsafe_skipped =
                            Some(usize::try_from(v).map_err(|_| "unsafe_skipped out of range")?);
                    }
                    "trust_axioms" => {
                        let v = self.parse_u64()?;
                        trust_axioms =
                            Some(usize::try_from(v).map_err(|_| "trust_axioms out of range")?);
                    }
                    "failure_kind" => {
                        failure_kind = match self.parse_opt_string()? {
                            None => None,
                            Some(raw) => Some(
                                FailureKind::parse(&raw)
                                    .ok_or_else(|| format!("unknown failure_kind: {raw:?}"))?,
                            ),
                        };
                    }
                    "failure_reason" => failure_reason = self.parse_opt_string()?,
                    "taint_reasons" => {
                        let raw_list = self.parse_string_array()?;
                        let mut parsed = Vec::with_capacity(raw_list.len());
                        for raw in raw_list {
                            let t = VerificationTaint::parse(&raw)
                                .ok_or_else(|| format!("unknown taint_reason: {raw:?}"))?;
                            if !parsed.contains(&t) {
                                parsed.push(t);
                            }
                        }
                        taint_reasons = Some(parsed);
                    }
                    _ => unreachable!(),
                }
                if self.consume(b'}') {
                    break;
                }
                self.expect(b',')?;
            }
        }

        const ALL_FIELDS: u32 = (1 << 12) - 1;
        if seen != ALL_FIELDS {
            return Err("missing required field(s) in receipt object".to_string());
        }

        Ok(ReceiptV1 {
            schema_version: schema_version.ok_or("missing schema_version")?,
            verifier: verifier.ok_or("missing verifier")?,
            inputs: inputs.ok_or("missing inputs")?,
            targets: targets.ok_or("missing targets")?,
            verdict: verdict.ok_or("missing verdict")?,
            axioms: axioms.ok_or("missing axioms")?,
            sorry_declarations: sorry_declarations.ok_or("missing sorry_declarations")?,
            unsafe_skipped: unsafe_skipped.ok_or("missing unsafe_skipped")?,
            trust_axioms: trust_axioms.ok_or("missing trust_axioms")?,
            failure_kind,
            failure_reason,
            taint_reasons: taint_reasons.ok_or("missing taint_reasons")?,
        })
    }
}

// =============================================================================
// Three-Tier Receipt Diff Engine
// =============================================================================

#[derive(Clone, Eq, PartialEq, Debug, Default)]
pub struct ReceiptDiff {
    pub tier_a: Vec<String>,
    pub tier_b: Vec<String>,
    pub tier_c: Vec<String>,
}

impl ReceiptDiff {
    pub fn has_regressions(&self) -> bool {
        !self.tier_a.is_empty()
    }

    pub fn format_text(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "Receipt Diff: tier_a={} tier_b={} tier_c={}",
            self.tier_a.len(),
            self.tier_b.len(),
            self.tier_c.len()
        );
        for (label, items) in [
            ("TierA (Trust Regression)", &self.tier_a),
            ("TierB (Identity Change)", &self.tier_b),
            ("TierC (Informational)", &self.tier_c),
        ] {
            if !items.is_empty() {
                let _ = writeln!(out, "{label}:");
                for item in items {
                    let _ = writeln!(out, "  - {item}");
                }
            }
        }
        out
    }

    pub fn to_json(&self) -> String {
        format!(
            "{{\"ok\": {}, \"has_regressions\": {}, \"tier_a\": {}, \"tier_b\": {}, \"tier_c\": {}}}",
            !self.has_regressions(),
            self.has_regressions(),
            json_str_array(&self.tier_a, false),
            json_str_array(&self.tier_b, false),
            json_str_array(&self.tier_c, false),
        )
    }
}

fn group_targets(targets: &[ReceiptTarget]) -> BTreeMap<&str, BTreeSet<&str>> {
    let mut map: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for t in targets {
        map.entry(t.name.as_str())
            .or_default()
            .insert(t.type_sha256.as_str());
    }
    map
}

pub fn diff_receipts(base: &ReceiptV1, head: &ReceiptV1) -> ReceiptDiff {
    let mut diff = ReceiptDiff::default();

    // Verdict progression / regression
    if head.verdict.trust_rank() < base.verdict.trust_rank() {
        diff.tier_a.push(format!(
            "verdict_downgraded: {} -> {}",
            base.verdict.as_str(),
            head.verdict.as_str()
        ));
    } else if head.verdict.trust_rank() > base.verdict.trust_rank() {
        diff.tier_c.push(format!(
            "verdict_upgraded: {} -> {}",
            base.verdict.as_str(),
            head.verdict.as_str()
        ));
    }

    // Policy check
    match (base.verifier.policy, head.verifier.policy) {
        (CheckPolicy::StrictArena, CheckPolicy::OleanLibrary) => {
            diff.tier_a
                .push("policy_weakened: strict_arena -> olean_library".to_string());
        }
        (CheckPolicy::OleanLibrary, CheckPolicy::StrictArena) => {
            diff.tier_c
                .push("policy_tightened: olean_library -> strict_arena".to_string());
        }
        (CheckPolicy::StrictArena, CheckPolicy::StrictArena)
        | (CheckPolicy::OleanLibrary, CheckPolicy::OleanLibrary) => {}
    }

    // Taint reasons
    let base_taints: BTreeSet<VerificationTaint> = base.taint_reasons.iter().copied().collect();
    let head_taints: BTreeSet<VerificationTaint> = head.taint_reasons.iter().copied().collect();
    for &t in head_taints.difference(&base_taints) {
        diff.tier_a
            .push(format!("added_taint_reason: {}", t.as_str()));
    }
    for &t in base_taints.difference(&head_taints) {
        diff.tier_c
            .push(format!("removed_taint_reason: {}", t.as_str()));
    }

    // Axioms
    let base_axioms: BTreeSet<&str> = base.axioms.iter().map(String::as_str).collect();
    let head_axioms: BTreeSet<&str> = head.axioms.iter().map(String::as_str).collect();
    for &ax in head_axioms.difference(&base_axioms) {
        diff.tier_a.push(format!("added_axiom: {ax}"));
    }
    for &ax in base_axioms.difference(&head_axioms) {
        diff.tier_c.push(format!("removed_axiom: {ax}"));
    }

    // Sorry declarations
    let base_sorries: BTreeSet<&str> = base.sorry_declarations.iter().map(String::as_str).collect();
    let head_sorries: BTreeSet<&str> = head.sorry_declarations.iter().map(String::as_str).collect();
    for &s in head_sorries.difference(&base_sorries) {
        diff.tier_a.push(format!("added_sorry_declaration: {s}"));
    }
    for &s in base_sorries.difference(&head_sorries) {
        diff.tier_c.push(format!("removed_sorry_declaration: {s}"));
    }

    // Counters
    if head.unsafe_skipped > base.unsafe_skipped {
        diff.tier_a.push(format!(
            "unsafe_skipped_increased: {} -> {}",
            base.unsafe_skipped, head.unsafe_skipped
        ));
    } else if head.unsafe_skipped < base.unsafe_skipped {
        diff.tier_c.push(format!(
            "unsafe_skipped_decreased: {} -> {}",
            base.unsafe_skipped, head.unsafe_skipped
        ));
    }
    if head.trust_axioms > base.trust_axioms {
        diff.tier_a.push(format!(
            "trust_axioms_increased: {} -> {}",
            base.trust_axioms, head.trust_axioms
        ));
    } else if head.trust_axioms < base.trust_axioms {
        diff.tier_c.push(format!(
            "trust_axioms_decreased: {} -> {}",
            base.trust_axioms, head.trust_axioms
        ));
    }

    // Targets: removal or type hash change => TierA; addition => TierC
    let base_targets = group_targets(&base.targets);
    let head_targets = group_targets(&head.targets);
    for (&name, base_hashes) in &base_targets {
        match head_targets.get(name) {
            None => {
                diff.tier_a.push(format!("removed_target: {name}"));
            }
            Some(head_hashes) if head_hashes != base_hashes => {
                let bh: Vec<&str> = base_hashes.iter().copied().collect();
                let hh: Vec<&str> = head_hashes.iter().copied().collect();
                diff.tier_a.push(format!(
                    "changed_target_type: {name} ({} -> {})",
                    bh.join(","),
                    hh.join(",")
                ));
            }
            Some(_) => {}
        }
    }
    for &name in head_targets.keys() {
        if !base_targets.contains_key(name) {
            diff.tier_c.push(format!("added_target: {name}"));
        }
    }

    // TierB: Identity changes (verifier version / git_rev / inputs)
    if base.verifier.version != head.verifier.version {
        diff.tier_b.push(format!(
            "verifier_version_changed: {} -> {}",
            base.verifier.version, head.verifier.version
        ));
    }
    if base.verifier.git_rev != head.verifier.git_rev {
        diff.tier_b.push(format!(
            "verifier_git_rev_changed: {} -> {}",
            base.verifier.git_rev, head.verifier.git_rev
        ));
    }

    let base_inputs: BTreeSet<&ReceiptInput> = base.inputs.iter().collect();
    let head_inputs: BTreeSet<&ReceiptInput> = head.inputs.iter().collect();
    if base_inputs != head_inputs {
        let mut base_by_key: BTreeMap<(&str, &str), (&str, u64)> = BTreeMap::new();
        for inp in &base.inputs {
            base_by_key.insert(
                (inp.kind.as_str(), inp.path.as_str()),
                (inp.sha256.as_str(), inp.bytes),
            );
        }
        let mut head_by_key: BTreeMap<(&str, &str), (&str, u64)> = BTreeMap::new();
        for inp in &head.inputs {
            head_by_key.insert(
                (inp.kind.as_str(), inp.path.as_str()),
                (inp.sha256.as_str(), inp.bytes),
            );
        }
        for (&(kind, path), &(sha, bytes)) in &base_by_key {
            match head_by_key.get(&(kind, path)) {
                None => diff.tier_b.push(format!("removed_input: {kind}:{path}")),
                Some(&(hsha, hbytes)) if hsha != sha || hbytes != bytes => {
                    diff.tier_b
                        .push(format!("changed_input: {kind}:{path} ({sha} -> {hsha})"));
                }
                Some(_) => {}
            }
        }
        for &(kind, path) in head_by_key.keys() {
            if !base_by_key.contains_key(&(kind, path)) {
                diff.tier_b.push(format!("added_input: {kind}:{path}"));
            }
        }
    }

    // TierC: non-regressing flag changes & failure reason info
    if base.verifier.flags != head.verifier.flags {
        let base_flags: BTreeSet<&str> = base.verifier.flags.iter().map(String::as_str).collect();
        let head_flags: BTreeSet<&str> = head.verifier.flags.iter().map(String::as_str).collect();
        for &f in head_flags.difference(&base_flags) {
            diff.tier_c.push(format!("added_flag: {f}"));
        }
        for &f in base_flags.difference(&head_flags) {
            if f == "--verify-builtins" {
                diff.tier_a.push(format!("removed_flag: {f}"));
            } else {
                diff.tier_c.push(format!("removed_flag: {f}"));
            }
        }
    }

    diff
}

// =============================================================================
// Pre-clean & Atomic File Output (never leave stale green receipt on crash/fail)
// =============================================================================

#[cfg(feature = "native-io")]
pub fn pre_clean_output_path(path: &Path) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() && !parent.is_dir() {
            return Err(format!(
                "output parent directory does not exist: {}",
                parent.display()
            ));
        }
    }
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(format!(
            "failed to pre-clean output file {}: {e}",
            path.display()
        )),
    }
}

impl fmt::Display for VerificationTaint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arena::intern::ExprInput;
    use crate::types::BinderInfo;

    #[test]
    fn sha256_matches_nist_vectors_and_streaming() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );

        let million_a = vec![b'a'; 1_000_000];
        let mut h = Sha256::new();
        for chunk in million_a.chunks(131) {
            h.update(chunk);
        }
        assert_eq!(
            bytes_to_hex(&h.finalize()),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
    }

    #[test]
    fn taint_monoid_laws_and_verdict_downgrade() {
        let empty = TaintSet::empty();
        assert!(!empty.is_tainted());
        assert_eq!(empty.verdict_for_accepted(), Verdict::Verified);

        let mut a = TaintSet::empty();
        a.insert(VerificationTaint::OleanLibraryUnsafeSkipped);
        let mut b = TaintSet::empty();
        b.insert(VerificationTaint::PublicOnlySkippedPrivate);
        let mut c = TaintSet::empty();
        c.insert(VerificationTaint::PermittedExtraAxioms);

        // Identity & idempotency
        assert_eq!(a.join(&empty), a);
        assert_eq!(empty.join(&a), a);
        assert_eq!(a.join(&a), a);

        // Commutativity & associativity
        assert_eq!(a.join(&b), b.join(&a));
        assert_eq!(a.join(&b).join(&c), a.join(&b.join(&c)));

        let joined = a.join(&b).join(&c);
        assert_eq!(joined.verdict_for_accepted(), Verdict::TaintedVerified);
    }

    #[test]
    fn canonical_expr_hasher_ignores_mdata_binder_info_and_alpha_renaming() {
        let mut arena = GlobalArena::new();
        let n_u = arena.intern_name_str(NameId::ANONYMOUS, "u");
        let n_v = arena.intern_name_str(NameId::ANONYMOUS, "v");
        let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
        let n_y = arena.intern_name_str(NameId::ANONYMOUS, "y");
        let n_t1 = arena.intern_name_str(NameId::ANONYMOUS, "t1");
        let n_t2 = arena.intern_name_str(NameId::ANONYMOUS, "t2");
        let n_t3 = arena.intern_name_str(NameId::ANONYMOUS, "t3");

        let lu = arena.intern_level(LevelNode::Param(n_u));
        let lv = arena.intern_level(LevelNode::Param(n_v));
        let su = arena.intern_sort(lu);
        let sv = arena.intern_sort(lv);
        let b0 = arena.intern_bvar(0);

        let ty1 = arena.intern_forall(n_x, su, b0, BinderInfo::Default);
        let ty2_inner = arena.intern_mdata(b0);
        let ty2_dom = arena.intern_mdata(sv);
        let ty2 = arena.intern_forall(n_y, ty2_dom, ty2_inner, BinderInfo::Implicit);

        let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let s1 = arena.intern_sort(l1);
        let ty3 = arena.intern_forall(n_x, s1, b0, BinderInfo::Default);

        let d1 = Decl::Axiom {
            name: n_t1,
            level_params: Box::new([n_u]),
            ty: ty1,
            is_unsafe: false,
        };
        let d2 = Decl::Axiom {
            name: n_t2,
            level_params: Box::new([n_v]),
            ty: ty2,
            is_unsafe: false,
        };
        let d3 = Decl::Axiom {
            name: n_t3,
            level_params: Box::new([]),
            ty: ty3,
            is_unsafe: false,
        };

        let mut hasher = CanonicalExprHasher::new();
        let h1 = hasher.decl_type_sha256(&arena, &d1);
        let h2 = hasher.decl_type_sha256(&arena, &d2);
        let h3 = hasher.decl_type_sha256(&arena, &d3);
        assert_eq!(
            h1, h2,
            "alpha-renamed level param, binder name, BinderInfo, and MData must hash identically"
        );
        assert_ne!(h1, h3, "distinct type must produce distinct hash");
    }

    #[test]
    fn canonical_expr_hasher_handles_deep_nesting_without_stack_overflow() {
        let mut arena = GlobalArena::new();
        let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
        let n_deep = arena.intern_name_str(NameId::ANONYMOUS, "deep");
        let prop = arena.intern_sort(LevelId::ZERO);
        let mut cur = prop;
        for _ in 0..20_000 {
            cur = arena.intern_forall(n_x, prop, cur, BinderInfo::Default);
        }
        let d = Decl::Axiom {
            name: n_deep,
            level_params: Box::new([]),
            ty: cur,
            is_unsafe: false,
        };
        let mut hasher = CanonicalExprHasher::new();
        let digest = hasher.decl_type_sha256(&arena, &d);
        assert!(is_valid_sha256_hex(&digest));
    }

    fn sample_clean_receipt() -> ReceiptV1 {
        ReceiptV1 {
            schema_version: 1,
            verifier: VerifierInfo {
                git_rev: "abc1234".to_string(),
                version: "0.1.0".to_string(),
                policy: CheckPolicy::StrictArena,
                flags: vec!["--strict-arena".to_string()],
            },
            inputs: vec![ReceiptInput {
                kind: "kproof".to_string(),
                path: "thm.kproof".to_string(),
                bytes: 128,
                sha256: "a".repeat(64),
            }],
            targets: vec![ReceiptTarget {
                name: "Goldbach.Main".to_string(),
                type_sha256: "b".repeat(64),
            }],
            verdict: Verdict::Verified,
            axioms: vec!["propext".to_string()],
            sorry_declarations: Vec::new(),
            unsafe_skipped: 0,
            trust_axioms: 0,
            failure_kind: None,
            failure_reason: None,
            taint_reasons: Vec::new(),
        }
    }

    #[test]
    fn strict_receipt_parser_roundtrips_and_rejects_duplicates_unknown_fields_and_forgeries() {
        let r = sample_clean_receipt();
        let json = r.to_json_pretty();
        let parsed = ReceiptV1::from_json_str(&json).expect("valid receipt roundtrips");
        assert_eq!(parsed, r);

        // Duplicate root key
        let dup_root = json.replace(
            "\"schema_version\": 1,",
            "\"schema_version\": 1, \"schema_version\": 1,",
        );
        assert!(ReceiptV1::from_json_str(&dup_root).is_err());

        // Unknown root key
        let unk_root = json.replace(
            "\"schema_version\": 1,",
            "\"schema_version\": 1, \"extra\": true,",
        );
        assert!(ReceiptV1::from_json_str(&unk_root).is_err());

        // Unknown nested verifier key
        let unk_ver = json.replace("\"git_rev\":", "\"bogus\": 1, \"git_rev\":");
        assert!(ReceiptV1::from_json_str(&unk_ver).is_err());

        // Duplicate nested input key
        let dup_inp = json.replace(
            "\"kind\": \"kproof\"",
            "\"kind\": \"kproof\", \"kind\": \"kproof\"",
        );
        assert!(ReceiptV1::from_json_str(&dup_inp).is_err());

        // Bad schema_version
        let bad_ver = json.replace("\"schema_version\": 1", "\"schema_version\": 2");
        assert!(ReceiptV1::from_json_str(&bad_ver).is_err());

        // Contradictory forgery: verified + non-empty taint_reasons
        let forged = json.replace(
            "\"taint_reasons\": []",
            "\"taint_reasons\": [\"public_only_skipped_private\"]",
        );
        assert!(ReceiptV1::from_json_str(&forged).is_err());

        // Trailing garbage
        let trailing = format!("{json} null");
        assert!(ReceiptV1::from_json_str(&trailing).is_err());
    }

    #[test]
    fn diff_receipts_classifies_tier_a_b_c_correctly() {
        let base = sample_clean_receipt();

        // TierA: new taint + verdict downgrade
        let mut head_taint = base.clone();
        head_taint.verdict = Verdict::TaintedVerified;
        head_taint
            .taint_reasons
            .push(VerificationTaint::PublicOnlySkippedPrivate);
        let d_taint = diff_receipts(&base, &head_taint);
        assert!(d_taint.has_regressions());
        assert!(d_taint
            .tier_a
            .iter()
            .any(|s| s.contains("added_taint_reason: public_only_skipped_private")));

        // TierA: added axiom
        let mut head_ax = base.clone();
        head_ax.axioms.push("Classical.choice".to_string());
        let d_ax = diff_receipts(&base, &head_ax);
        assert!(d_ax.has_regressions());
        assert!(d_ax
            .tier_a
            .iter()
            .any(|s| s.contains("added_axiom: Classical.choice")));

        // TierA: tampered target type hash
        let mut head_type = base.clone();
        head_type.targets[0].type_sha256 = "c".repeat(64);
        let d_type = diff_receipts(&base, &head_type);
        assert!(d_type.has_regressions());
        assert!(d_type
            .tier_a
            .iter()
            .any(|s| s.contains("changed_target_type: Goldbach.Main")));

        // TierA: removed target
        let mut head_rem = base.clone();
        head_rem.targets.clear();
        let d_rem = diff_receipts(&base, &head_rem);
        assert!(d_rem.has_regressions());
        assert!(d_rem
            .tier_a
            .iter()
            .any(|s| s.contains("removed_target: Goldbach.Main")));

        // TierB + TierC only: input sha256 changed, verifier version changed, new target added -> no regression!
        let mut head_ok = base.clone();
        head_ok.verifier.version = "0.2.0".to_string();
        head_ok.inputs[0].sha256 = "d".repeat(64);
        head_ok.targets.push(ReceiptTarget {
            name: "Goldbach.Aux".to_string(),
            type_sha256: "e".repeat(64),
        });
        let d_ok = diff_receipts(&base, &head_ok);
        assert!(!d_ok.has_regressions());
        assert_eq!(d_ok.tier_b.len(), 2);
        assert_eq!(d_ok.tier_c.len(), 1);
    }

    #[test]
    fn canonical_hasher_handles_all_expr_tags() {
        let mut arena = GlobalArena::new();
        let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
        let n_s = arena.intern_name_num(n_x, 42);
        let prop = arena.intern_sort(LevelId::ZERO);
        let nat = arena.intern_nat_u64(123);
        let big = arena.intern_nat_big(&(num_bigint::BigUint::from(1u64) << 80));
        let txt = arena.intern_str("hello");
        let b0 = arena.intern_bvar(0);
        let c = arena.intern_const(n_s, &[LevelId::ZERO]);
        let app = arena.intern_app(c, nat);
        let proj = arena.intern_proj(n_x, 0, b0);
        let let_e = arena.intern_let(n_x, prop, big, proj, true);
        let lam = arena.intern_lam(n_x, prop, app, BinderInfo::Default);
        let all = arena.intern_forall(n_x, prop, let_e, BinderInfo::Default);
        let final_e = arena.intern_expr(ExprInput::App {
            fn_id: lam,
            arg_id: txt,
        });
        let d = Decl::Axiom {
            name: n_s,
            level_params: Box::new([]),
            ty: arena.intern_app(all, final_e),
            is_unsafe: false,
        };
        let mut hasher = CanonicalExprHasher::new();
        let digest = hasher.decl_type_sha256(&arena, &d);
        assert!(is_valid_sha256_hex(&digest));
    }

    #[test]
    fn validate_invariants_rejects_forged_verified_tainted_and_failure_receipts() {
        // 1. Verdict::Verified must reject compiler-trust and non-standard axioms.
        for bad_ax in [
            "Lean.trustCompiler",
            "Lean.ofReduceBool",
            "Custom.Axiom",
            "sorryAx",
        ] {
            let mut r = sample_clean_receipt();
            r.axioms.push(bad_ax.to_string());
            let json = r.to_json_pretty();
            assert!(
                ReceiptV1::from_json_str(&json).is_err(),
                "expected Verified with axiom {bad_ax} to fail invariant validation"
            );
        }

        // 2. Verdict::Verified must reject tainting flags.
        for bad_flag in [
            "--allow-unsafe",
            "--public-only",
            "--lazy-proofs",
            "--snapshot-in",
            "--allowed-axioms=propext,Evil.ax",
        ] {
            let mut r = sample_clean_receipt();
            r.verifier.flags.push(bad_flag.to_string());
            let json = r.to_json_pretty();
            assert!(
                ReceiptV1::from_json_str(&json).is_err(),
                "expected Verified with flag {bad_flag} to fail invariant validation"
            );
        }

        // Non-tainting flags like --allowed-axioms=propext and empty --allowed-axioms= are fine.
        let mut r_ok = sample_clean_receipt();
        r_ok.verifier
            .flags
            .push("--allowed-axioms=propext".to_string());
        assert!(r_ok.validate_invariants().is_ok());

        // 3. Verdict::TaintedVerified must include implied taint reasons.
        let mut r_missing_sorry_taint = sample_clean_receipt();
        r_missing_sorry_taint.verdict = Verdict::TaintedVerified;
        r_missing_sorry_taint
            .taint_reasons
            .push(VerificationTaint::PublicOnlySkippedPrivate);
        r_missing_sorry_taint.axioms.push("sorryAx".to_string());
        assert!(r_missing_sorry_taint.validate_invariants().is_err());

        let mut r_missing_flag_taint = sample_clean_receipt();
        r_missing_flag_taint.verdict = Verdict::TaintedVerified;
        r_missing_flag_taint
            .taint_reasons
            .push(VerificationTaint::PublicOnlySkippedPrivate);
        r_missing_flag_taint
            .verifier
            .flags
            .push("--lazy-proofs".to_string());
        assert!(r_missing_flag_taint.validate_invariants().is_err());

        let mut r_missing_snap_taint = sample_clean_receipt();
        r_missing_snap_taint.verdict = Verdict::TaintedVerified;
        r_missing_snap_taint
            .taint_reasons
            .push(VerificationTaint::PublicOnlySkippedPrivate);
        r_missing_snap_taint
            .verifier
            .flags
            .push("--snapshot-in".to_string());
        assert!(r_missing_snap_taint.validate_invariants().is_err());

        r_missing_snap_taint
            .taint_reasons
            .push(VerificationTaint::SnapshotLoadedBase);
        assert!(r_missing_snap_taint.validate_invariants().is_ok());
        let snap_roundtrip =
            ReceiptV1::from_json_str(&r_missing_snap_taint.to_json_pretty()).unwrap();
        assert_eq!(snap_roundtrip, r_missing_snap_taint);
        let snap_diff = diff_receipts(&sample_clean_receipt(), &snap_roundtrip);
        assert!(snap_diff.has_regressions());
        assert!(snap_diff
            .tier_a
            .iter()
            .any(|s| s == "added_taint_reason: snapshot_loaded_base"));

        // 4. Failure verdicts must carry non-null failure_kind and non-empty failure_reason.
        for v in [Verdict::Rejected, Verdict::Declined, Verdict::ToolError] {
            let mut r_null_kind = sample_clean_receipt();
            r_null_kind.verdict = v;
            r_null_kind.failure_kind = None;
            r_null_kind.failure_reason = Some("boom".to_string());
            assert!(
                ReceiptV1::from_json_str(&r_null_kind.to_json_pretty()).is_err(),
                "expected {v:?} with failure_kind=null to fail validation"
            );
        }
    }

    #[test]
    fn parser_handles_multimegabyte_strings_in_linear_time_and_from_file_validates() {
        // Construct a >2 MiB receipt with long UTF-8 + escaped strings to guard against O(N^2) regression.
        let mut r = sample_clean_receipt();
        let big_name = format!("{}\\哈基米\"end", "a".repeat(2 * 1024 * 1024));
        r.targets.push(ReceiptTarget {
            name: big_name.clone(),
            type_sha256: "f".repeat(64),
        });
        let json = r.to_json_compact();
        assert!(json.len() > 2 * 1024 * 1024);

        let parsed = ReceiptV1::from_json_str(&json).expect("2+ MiB receipt must parse cleanly");
        assert_eq!(parsed.targets[1].name, big_name);

        let dir =
            std::env::temp_dir().join(format!("flk-receipt-file-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        // Directory path must be rejected by from_file as non-regular file.
        assert!(ReceiptV1::from_file(&dir).is_err());

        let file_path = dir.join("ok.json");
        write_atomic(&file_path, r.to_json_pretty().as_bytes()).unwrap();
        let loaded = ReceiptV1::from_file(&file_path).expect("from_file loads written receipt");
        assert_eq!(loaded, r);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn diff_classifies_removed_verify_builtins_as_tier_a_regression() {
        let mut base = sample_clean_receipt();
        base.verifier.flags.push("--verify-builtins".to_string());
        let head = sample_clean_receipt();

        let diff_removed = diff_receipts(&base, &head);
        assert!(
            diff_removed.has_regressions(),
            "removing --verify-builtins must be a TierA trust regression: {diff_removed:?}"
        );
        assert!(
            diff_removed
                .tier_a
                .iter()
                .any(|s| s == "removed_flag: --verify-builtins"),
            "expected removed_flag: --verify-builtins in TierA, got {:?}",
            diff_removed.tier_a
        );

        let diff_added = diff_receipts(&head, &base);
        assert!(!diff_added.has_regressions());
        assert!(
            diff_added
                .tier_c
                .iter()
                .any(|s| s == "added_flag: --verify-builtins"),
            "expected added_flag: --verify-builtins in TierC, got {:?}",
            diff_added.tier_c
        );
    }

    #[test]
    fn hash_reader_streaming_retries_eintr() {
        struct FlakyReader<'a> {
            chunks: &'a [&'a [u8]],
            idx: usize,
            interrupt_next: bool,
        }
        impl Read for FlakyReader<'_> {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                if self.interrupt_next {
                    self.interrupt_next = false;
                    return Err(io::Error::new(
                        io::ErrorKind::Interrupted,
                        "simulated EINTR",
                    ));
                }
                if self.idx >= self.chunks.len() {
                    return Ok(0);
                }
                let chunk = self.chunks[self.idx];
                self.idx += 1;
                self.interrupt_next = true;
                let n = chunk.len().min(buf.len());
                buf[..n].copy_from_slice(&chunk[..n]);
                Ok(n)
            }
        }
        let reader = FlakyReader {
            chunks: &[b"hello ", b"sieve", b" receipt"],
            idx: 0,
            interrupt_next: true,
        };
        let (len, hex) = hash_reader_streaming(reader).expect("EINTR must be retried");
        assert_eq!(len, 19);
        assert_eq!(hex, sha256_hex(b"hello sieve receipt"));
    }

    #[cfg(all(feature = "native-io", unix))]
    #[test]
    fn from_file_rejects_symlink() {
        let dir =
            std::env::temp_dir().join(format!("flk-receipt-symlink-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let target = dir.join("real.json");
        let link = dir.join("link.json");
        let r = sample_clean_receipt();
        fs::write(&target, r.to_json_compact()).unwrap();
        std::os::unix::fs::symlink(&target, &link).unwrap();

        let err = ReceiptV1::from_file(&link).expect_err("symlink receipt must be rejected");
        assert!(
            err.contains("cannot open receipt"),
            "unexpected error message: {err}"
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
