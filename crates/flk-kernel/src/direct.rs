//! Direct streaming `OwnedProgram` + compact `DirectCold` representation for NDJSON.
//!
//! Eliminates intermediate `GlobalArena` dual residency (`expr_hot`, `cold_binders`,
//! `cold_levels`, `decls`/`decl_meta`/`decl_by_name`, per-name `Box<str>` allocations,
//! and the `OwnedProgram::from_arena` lowering pass) while preserving exact kernel
//! verification semantics, name deduplication, `MData` canonical stripping, and error codes.

use std::borrow::Cow;

use num_bigint::BigUint;
use num_traits::ToPrimitive;
use rustc_hash::{FxHashMap, FxHashSet};

use super::compute::SharedNaturals;
use super::decl::{CheckConfig, CheckStats};
use super::index::{fold, mix, Index};
use super::nat::Primitives;
use super::source::{
    classify_def_fast, classify_ind_sort, detect_rec_rule_shape, ColdNames, CtorEntry, DeclEntry,
    DeclKind, Group, IndEntry, List, Lists, Name, OwnedProgram, ProgramView, RecEntry,
    RecRuleEntry, SrcExpr, BVAR_MASK, E, HIGH_USE, MAX_28BIT, NAT_COLD_BIG, NAT_INLINE_U32,
    NAT_TABLE_U64, OPEN_LEVELS, PARTIAL_BIT, SKIPPED_UNSAFE, TAG_APP, TAG_BVAR, TAG_CONST,
    TAG_FVAR, TAG_LAM, TAG_LET, TAG_NAT, TAG_PI, TAG_PROJ, TAG_SORT, TAG_STR,
};
use super::{resolve_threads, run_program_phases, CheckPolicy, Timer, V2Error, R};
use crate::arena::intern::{expr_uses, GlobalArena, WellKnownNames};
use crate::types::{
    BinderInfo, ConstructorInfo, Decl, DefinitionSafety, ExprId, FVarId, InductiveInfo,
    KernelError, KernelOutcome, LevelId, LevelNode, NameId, QuotKind, RecursorInfo, RecursorRule,
    ReducibilityHints,
};

const NAME_NUM_BIT: u32 = 1 << 31;
const NAME_PARENT_MASK: u32 = !NAME_NUM_BIT;

/// 12-byte packed hierarchical Lean name node backed by a single flat UTF-8 buffer.
///
/// - Slot `0` is always `NameId::ANONYMOUS`.
/// - Bit 31 of `parent_and_tag` == `0`: `Str` segment `&bytes[a..a+b]`.
/// - Bit 31 of `parent_and_tag` == `1`: `Num` segment `u64::from(a) | (u64::from(b) << 32)`.
#[derive(Clone, Copy, Debug)]
struct CompactName {
    parent_and_tag: u32,
    a: u32,
    b: u32,
}

const _: () = assert!(std::mem::size_of::<CompactName>() == 12);

#[inline]
fn hash_name_str(parent: u32, bytes: &[u8]) -> u32 {
    let mut h = parent.wrapping_mul(0x9e37_79b1) ^ (bytes.len() as u32);
    let (chunks, remainder) = bytes.as_chunks::<4>();
    for &chunk in chunks {
        h = fold(h, u32::from_le_bytes(chunk));
    }
    let mut tail = 0u32;
    for (i, &b) in remainder.iter().enumerate() {
        tail |= u32::from(b) << (i * 8);
    }
    mix(h ^ 0x517c_c1b7, tail)
}

#[inline]
fn hash_name_num(parent: u32, n: u64) -> u32 {
    let h = fold(parent | NAME_NUM_BIT, n as u32);
    mix(h ^ 0x7feb_352d, (n >> 32) as u32)
}

#[inline]
fn hash_level_node(node: LevelNode) -> u32 {
    match node {
        LevelNode::Zero => 1,
        LevelNode::Succ(u) => mix(0x1f12_3bb5, u.0),
        LevelNode::Max(u, v) => mix(fold(0x3a92_6f13, u.0), v.0),
        LevelNode::IMax(u, v) => mix(fold(0x5c4b_7e29, u.0), v.0),
        LevelNode::Param(n) => mix(0x7a8d_9c3b, n.0),
    }
}

/// All hierarchical name paths queried via `ProgramView::lookup_path` during verification.
const SPECIAL_PATHS: &[&[&str]] = &[
    &["Eq"],
    &["Eq", "refl"],
    &["Quot"],
    &["Quot", "mk"],
    &["Quot", "lift"],
    &["Quot", "ind"],
    &["String", "ofByteArray"],
    &["ByteArray"],
    &["ByteArray", "IsValidUTF8"],
    &["of_decide_eq_true"],
    &["Decidable", "decide"],
    &["Std", "Tactic", "BVDecide", "Reflect", "Bool", "verifyCert"],
    &["outParam"],
    &["semiOutParam"],
    &["optParam"],
    &["autoParam"],
    &["ite"],
    &["dite"],
    &["Nat", "rec"],
    &["Nat", "log2"],
    &["List", "rec"],
    &["List", "brecOn"],
    &["List", "length"],
    &["List", "get"],
    &["List", "get!"],
    &["List", "get!Internal"],
    &["List", "get?"],
    &["List", "get?Internal"],
    &["List", "getLast"],
    &["Decidable"],
    &["Decidable", "intro"],
    &["Decidable", "isFalse"],
    &["Decidable", "isTrue"],
    &["Decidable", "rec"],
    &["Option"],
    &["Option", "none"],
    &["Option", "some"],
    &["Fin"],
    &["Fin", "mk"],
    &["PProd"],
    &["PProd", "mk"],
    &["PUnit", "unit"],
];

/// Compact flat-buffer name table with exact parse-time `(parent, seg)` deduplication.
///
/// After `finalize()`, the parse-time full dedup index (~64 MiB on Mathlib) is dropped
/// and replaced by a tiny index (~128 KiB) containing only inductive recursor children
/// (`rec` / `rec_*`) and the fixed kernel `SPECIAL_PATHS`.
pub(crate) struct CompactNames {
    nodes: Vec<CompactName>,
    bytes: Vec<u8>,
    index: Index,
    lean_root: Option<u32>,
    lean_of_reduce_bool: Option<u32>,
    lean_of_reduce_nat: Option<u32>,
    lean_trust_compiler: Option<u32>,
}

impl CompactNames {
    fn with_capacity(est_names: usize, preallocate_index: bool) -> (Self, bool) {
        let mut prealloc_failed = false;
        let mut nodes = Vec::new();
        if est_names > 0 && nodes.try_reserve(est_names).is_err() {
            prealloc_failed = true;
        }
        nodes.push(CompactName {
            parent_and_tag: 0,
            a: 0,
            b: 0,
        });
        let mut bytes = Vec::new();
        if !prealloc_failed
            && est_names > 0
            && bytes.try_reserve(est_names.saturating_mul(6)).is_err()
        {
            prealloc_failed = true;
        }
        let index = if !prealloc_failed && preallocate_index {
            let idx = Index::with_capacity(est_names);
            if est_names > 0 && idx.is_empty_storage() {
                prealloc_failed = true;
            }
            idx
        } else {
            Index::default()
        };
        (
            Self {
                nodes,
                bytes,
                index,
                lean_root: None,
                lean_of_reduce_bool: None,
                lean_of_reduce_nat: None,
                lean_trust_compiler: None,
            },
            prealloc_failed,
        )
    }

    #[inline]
    fn has_excess_capacity(&self) -> bool {
        self.nodes.capacity() > self.nodes.len().saturating_mul(4).max(4_096)
            || self.bytes.capacity() > self.bytes.len().saturating_mul(4).max(16_384)
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.nodes.len()
    }

    #[inline]
    fn is_decline_axiom(&self, name: NameId) -> bool {
        let id = Some(name.0);
        id == self.lean_of_reduce_bool
            || id == self.lean_of_reduce_nat
            || id == self.lean_trust_compiler
    }

    #[inline]
    fn is_reserved_quot_name(&self, name: NameId) -> bool {
        let Some((parent, seg)) = self.str_seg_bytes(name.0) else {
            return false;
        };
        if parent == 0 {
            return seg == b"Quot";
        }
        if !matches!(seg, b"mk" | b"lift" | b"ind") {
            return false;
        }
        matches!(self.str_seg_bytes(parent), Some((0, b"Quot")))
    }

    #[inline]
    fn is_last_seg_str(&self, name: NameId, expected: &str) -> bool {
        let Some(&node) = self.nodes.get(name.0 as usize) else {
            return false;
        };
        if name.0 == 0 || (node.parent_and_tag & NAME_NUM_BIT) != 0 {
            return false;
        }
        let eb = expected.as_bytes();
        node.b as usize == eb.len()
            && &self.bytes[node.a as usize..node.a as usize + node.b as usize] == eb
    }

    #[inline]
    fn str_seg_bytes(&self, id: u32) -> Option<(u32, &[u8])> {
        let &node = self.nodes.get(id as usize)?;
        if id == 0 || (node.parent_and_tag & NAME_NUM_BIT) != 0 {
            return None;
        }
        let start = node.a as usize;
        let len = node.b as usize;
        Some((node.parent_and_tag, &self.bytes[start..start + len]))
    }

    #[inline]
    fn lookup_str_in(&self, idx: &Index, parent: u32, s: &str, hash: u32) -> Option<u32> {
        let sb = s.as_bytes();
        let nodes = &self.nodes;
        let bytes = &self.bytes;
        idx.lookup(hash, |id| {
            let n = nodes[id];
            n.parent_and_tag == parent
                && n.b as usize == sb.len()
                && &bytes[n.a as usize..n.a as usize + n.b as usize] == sb
        })
    }

    #[inline]
    fn lookup_str(&self, parent: u32, s: &str) -> Option<u32> {
        let hash = hash_name_str(parent, s.as_bytes());
        self.lookup_str_in(&self.index, parent, s, hash)
    }

    #[inline]
    fn lookup_path(&self, path: &[&str]) -> Option<u32> {
        let mut cur = 0u32;
        for &seg in path {
            cur = self.lookup_str(cur, seg)?;
        }
        Some(cur)
    }

    #[inline]
    fn intern_str(&mut self, parent: NameId, s: &str) -> Result<NameId, KernelError> {
        if (parent.0 as usize) >= self.nodes.len() {
            return Err(KernelError::new(
                "INVALID_NAME",
                format!("parent NameId({}) out of bounds", parent.0),
            ));
        }
        let sb = s.as_bytes();
        let hash = hash_name_str(parent.0, sb);
        let next_id = self.nodes.len();
        let can_append_bytes = self
            .bytes
            .len()
            .checked_add(sb.len())
            .is_some_and(|end| end <= u32::MAX as usize)
            && u32::try_from(sb.len()).is_ok();
        if next_id >= MAX_28BIT || !can_append_bytes {
            if let Some(existing) = self.lookup_str_in(&self.index, parent.0, s, hash) {
                return Ok(NameId(existing));
            }
            return Err(KernelError::new(
                "DECLINED_LIMIT",
                if next_id >= MAX_28BIT {
                    format!("name count {next_id} exceeds 28-bit index limit")
                } else {
                    "name string buffer exceeds 32-bit byte offset limit".to_string()
                },
            ));
        }

        let nodes = &self.nodes;
        let bytes = &self.bytes;
        if let Some(existing) = self.index.register_small(next_id, hash, |id| {
            let n = nodes[id];
            n.parent_and_tag == parent.0
                && n.b as usize == sb.len()
                && &bytes[n.a as usize..n.a as usize + n.b as usize] == sb
        }) {
            return Ok(NameId(existing));
        }

        let start = self.bytes.len() as u32;
        let len = sb.len() as u32;
        self.bytes.extend_from_slice(sb);
        self.nodes.push(CompactName {
            parent_and_tag: parent.0,
            a: start,
            b: len,
        });
        let id = next_id as u32;
        if parent.0 == 0 && s == "Lean" {
            self.lean_root = Some(id);
        } else if self.lean_root == Some(parent.0) {
            if s == "ofReduceBool" {
                self.lean_of_reduce_bool = Some(id);
            } else if s == "ofReduceNat" {
                self.lean_of_reduce_nat = Some(id);
            } else if s == "trustCompiler" {
                self.lean_trust_compiler = Some(id);
            }
        }
        Ok(NameId(id))
    }

    #[inline]
    fn intern_num(&mut self, parent: NameId, n: u64) -> Result<NameId, KernelError> {
        if (parent.0 as usize) >= self.nodes.len() {
            return Err(KernelError::new(
                "INVALID_NAME",
                format!("parent NameId({}) out of bounds", parent.0),
            ));
        }
        let tagged_parent = parent.0 | NAME_NUM_BIT;
        let lo = n as u32;
        let hi = (n >> 32) as u32;
        let hash = hash_name_num(parent.0, n);
        let next_id = self.nodes.len();
        if next_id >= MAX_28BIT {
            let nodes = &self.nodes;
            if let Some(existing) = self.index.lookup(hash, |id| {
                let node = nodes[id];
                node.parent_and_tag == tagged_parent && node.a == lo && node.b == hi
            }) {
                return Ok(NameId(existing));
            }
            return Err(KernelError::new(
                "DECLINED_LIMIT",
                format!("name count {next_id} exceeds 28-bit index limit"),
            ));
        }

        let nodes = &self.nodes;
        if let Some(existing) = self.index.register_small(next_id, hash, |id| {
            let node = nodes[id];
            node.parent_and_tag == tagged_parent && node.a == lo && node.b == hi
        }) {
            return Ok(NameId(existing));
        }

        self.nodes.push(CompactName {
            parent_and_tag: tagged_parent,
            a: lo,
            b: hi,
        });
        Ok(NameId(next_id as u32))
    }

    fn finalize(
        &mut self,
        decls: &[DeclEntry],
        shrink_excess: bool,
    ) -> (WellKnownNames, [Option<Name>; 4]) {
        let well_known = WellKnownNames::from_lookup(|path| self.lookup_path(path).map(NameId));
        let type_anns = [
            self.lookup_path(&["outParam"]),
            self.lookup_path(&["semiOutParam"]),
            self.lookup_path(&["optParam"]),
            self.lookup_path(&["autoParam"]),
        ];

        // Collect all inductive-block declaration names whose leaf segment is `"rec"` or `"rec_*"`
        // plus every prefix along `SPECIAL_PATHS`.
        let mut keep_ids: Vec<u32> = Vec::with_capacity(64);
        for &path in SPECIAL_PATHS {
            let mut cur = 0u32;
            for &seg in path {
                let Some(next) = self.lookup_str(cur, seg) else {
                    break;
                };
                keep_ids.push(next);
                cur = next;
            }
        }
        for d in decls {
            if matches!(
                d.kind,
                DeclKind::Ind(_) | DeclKind::Ctor(_) | DeclKind::Rec(_)
            ) {
                if let Some((_, seg)) = self.str_seg_bytes(d.name) {
                    if seg == b"rec" || seg.starts_with(b"rec_") {
                        keep_ids.push(d.name);
                    }
                }
            }
        }

        let mut special_index = if keep_ids.is_empty() {
            Index::default()
        } else {
            Index::with_capacity(keep_ids.len())
        };
        for id in keep_ids {
            if let Some((parent, seg)) = self.str_seg_bytes(id) {
                let hash = hash_name_str(parent, seg);
                let _ = special_index
                    .register_small(id as usize, hash, |existing| existing == id as usize);
            }
        }
        // Release the full parse-time name deduplication index before verification starts.
        self.index = special_index;

        if shrink_excess {
            self.nodes.shrink_to_fit();
            self.bytes.shrink_to_fit();
        }
        (well_known, type_anns)
    }

    #[inline]
    fn matches_str_path(&self, id: u32, path: &[&str]) -> bool {
        let mut cur = id;
        for &seg in path.iter().rev() {
            let Some((parent, bytes)) = self.str_seg_bytes(cur) else {
                return false;
            };
            if bytes != seg.as_bytes() {
                return false;
            }
            cur = parent;
        }
        cur == 0
    }

    /// Single-pass leaf-prefiltered lookup of all `paths` against `self.nodes` without requiring
    /// the dropped parse-time full name index.
    fn find_str_paths(&self, paths: &[&[&str]]) -> Vec<u32> {
        let mut leaf_buckets: FxHashMap<&[u8], Vec<usize>> = FxHashMap::default();
        let mut len_mask = 0u64;
        for (pi, &path) in paths.iter().enumerate() {
            if let Some(&leaf) = path.last() {
                let lb = leaf.as_bytes();
                len_mask |= 1u64 << lb.len().min(63);
                leaf_buckets.entry(lb).or_default().push(pi);
            }
        }
        let mut matched = Vec::with_capacity(paths.len());
        for id in 1..self.nodes.len() {
            let node = self.nodes[id];
            if (node.parent_and_tag & NAME_NUM_BIT) != 0 {
                continue;
            }
            let len = node.b as usize;
            if (len_mask & (1u64 << len.min(63))) == 0 {
                continue;
            }
            let start = node.a as usize;
            let seg = &self.bytes[start..start + len];
            if let Some(candidates) = leaf_buckets.get(seg) {
                for &pi in candidates {
                    if self.matches_str_path(id as u32, paths[pi]) {
                        matched.push(id as u32);
                        break;
                    }
                }
            }
        }
        matched
    }

    #[cold]
    pub(crate) fn format_name(&self, id: u32) -> String {
        let mut parts: Vec<String> = Vec::new();
        let mut cur = id;
        let mut guard = 0usize;
        while cur != 0 && guard < 1024 {
            guard += 1;
            let Some(&node) = self.nodes.get(cur as usize) else {
                break;
            };
            let parent = node.parent_and_tag & NAME_PARENT_MASK;
            if (node.parent_and_tag & NAME_NUM_BIT) != 0 {
                let val = u64::from(node.a) | (u64::from(node.b) << 32);
                parts.push(val.to_string());
            } else {
                let start = node.a as usize;
                let end = start + (node.b as usize);
                if let Some(slice) = self.bytes.get(start..end) {
                    if let Ok(s) = std::str::from_utf8(slice) {
                        parts.push(s.to_string());
                    }
                }
            }
            cur = parent;
        }
        if parts.is_empty() {
            return "[anonymous]".to_string();
        }
        parts.reverse();
        parts.join(".")
    }
}

/// Compact cold tables paired with `OwnedProgram` for direct NDJSON verification.
pub(crate) struct DirectCold {
    pub(crate) names: CompactNames,
    pub(crate) levels: Vec<LevelNode>,
    pub(crate) bignats: Vec<BigUint>,
    pub(crate) strings: Vec<Box<str>>,
    pub(crate) well_known: WellKnownNames,
    pub(crate) type_anns: [Option<Name>; 4],
}

impl DirectCold {
    #[inline]
    pub(crate) fn lookup_child_str(&self, parent: Name, s: &str) -> Option<Name> {
        self.names.lookup_str(parent, s)
    }

    #[inline]
    pub(crate) fn lookup_path(&self, path: &[&str]) -> Option<Name> {
        self.names.lookup_path(path)
    }

    #[cold]
    pub(crate) fn format_name(&self, id: Name) -> String {
        self.names.format_name(id)
    }
}

/// Self-contained verification program streamed directly from NDJSON into `OwnedProgram`
/// + `DirectCold`, avoiding `GlobalArena` dual residency and `OwnedProgram::from_arena`.
pub struct DirectProgram {
    pub(crate) owned: OwnedProgram,
    pub(crate) uses: Vec<u16>,
    pub(crate) cold: DirectCold,
    pub(crate) policy: CheckPolicy,
    pub(crate) total_decls: usize,
    pub(crate) invalid_ind_block_err: Option<V2Error>,
    pub(crate) first_validation_err: Option<(usize, V2Error)>,
    pub(crate) pending_high_roots: Vec<(usize, NameId, E)>,
    pub(crate) skipped_unsafe_axioms: Vec<Name>,
    pub(crate) format_version: Option<Box<str>>,
}

impl std::fmt::Debug for DirectProgram {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DirectProgram")
            .field("total_decls", &self.total_decls)
            .field("exprs", &self.owned.exprs.len())
            .field("names", &self.cold.names.len())
            .field("policy", &self.policy)
            .finish()
    }
}

impl DirectProgram {
    #[inline]
    pub fn total_decls(&self) -> usize {
        self.total_decls
    }

    #[inline]
    pub fn expr_count(&self) -> usize {
        self.owned.exprs.len()
    }

    #[inline]
    pub fn name_count(&self) -> usize {
        self.cold.names.len()
    }

    #[inline]
    pub fn format_version(&self) -> Option<&str> {
        self.format_version.as_deref()
    }

    pub(crate) fn view(&self) -> ProgramView<'_> {
        ProgramView {
            owned: &self.owned,
            cold: ColdNames::Direct(&self.cold),
            exprs: &self.owned.exprs,
            decls: &self.owned.decls,
            by_name: &self.owned.by_name,
            name_flags: &self.owned.name_flags,
            uses: Cow::Borrowed(&self.uses),
            big: &self.cold.bignats,
            strings: &self.cold.strings,
            levels: &self.cold.levels,
            well_known: self.cold.well_known,
            type_anns: self.cold.type_anns,
        }
    }

    /// Materialize the minimal transitive declaration subgraph reachable from `watched_paths`
    /// into a self-contained `GlobalArena` suitable for `flk_builtins_audit::verify_builtins`.
    ///
    /// - Rejects any watched built-in marked `SKIPPED_UNSAFE`, `PARTIAL_BIT`, or declared
    ///   multiple times in `DirectProgram` with `BUILTIN_PIN_VIOLATION` so `--verify-builtins`
    ///   on `DirectProgram` enforces identical safety invariants to `GlobalArena`.
    /// - Touches only the ~150–300 built-in declarations (not all 250k+ declarations in Mathlib),
    ///   so NDJSON `--verify-builtins` stays on the fast `DirectProgram` path.
    pub fn extract_builtins_audit_arena(
        &self,
        watched_paths: &[&[&str]],
    ) -> Result<GlobalArena, KernelError> {
        if let Some(err) = &self.invalid_ind_block_err {
            return Err(err.clone().into_kernel_error());
        }
        if let Some((_, err)) = &self.first_validation_err {
            return Err(err.clone().into_kernel_error());
        }
        if let Some(decline_name) = self.owned.first_decline {
            return Err(KernelError::new(
                "DECLINED",
                format!(
                    "unsupported compiler axiom: {}",
                    self.cold.names.format_name(decline_name.0)
                ),
            ));
        }
        let matched_names = self.cold.names.find_str_paths(watched_paths);
        if matched_names.is_empty() {
            return Ok(GlobalArena::new());
        }

        let mut seen_groups: FxHashSet<usize> = FxHashSet::default();
        let mut group_queue: Vec<usize> = Vec::new();

        let check_and_enqueue_name = |nid: u32,
                                      strict_safe_msg: bool,
                                      seen: &mut FxHashSet<usize>,
                                      queue: &mut Vec<usize>|
         -> Result<(), KernelError> {
            let Some(&slot) = self.owned.by_name.get(nid as usize) else {
                return Ok(());
            };
            if slot == u32::MAX {
                return Ok(());
            }
            if slot == SKIPPED_UNSAFE {
                if strict_safe_msg {
                    return Err(KernelError::new(
                        "BUILTIN_PIN_VIOLATION",
                        format!(
                            "pinned built-in `{}` must be safe (found unsafe declaration)",
                            self.cold.names.format_name(nid)
                        ),
                    ));
                }
                return Ok(());
            }
            if (slot & PARTIAL_BIT) != 0 {
                if strict_safe_msg {
                    return Err(KernelError::new(
                        "BUILTIN_PIN_VIOLATION",
                        format!(
                            "pinned built-in `{}` must be safe (found partial declaration)",
                            self.cold.names.format_name(nid)
                        ),
                    ));
                }
                return Ok(());
            }
            if let Some(decl) = self.owned.decls.get(slot as usize) {
                let gidx = decl.group as usize;
                if gidx < self.owned.groups.len() && seen.insert(gidx) {
                    queue.push(gidx);
                }
            }
            Ok(())
        };

        for &nid in &matched_names {
            check_and_enqueue_name(nid, true, &mut seen_groups, &mut group_queue)?;
        }
        if group_queue.is_empty() {
            return Ok(GlobalArena::new());
        }

        // BFS transitive dependency closure over `self.owned.groups` / `self.owned.exprs`.
        let mut visited_exprs: FxHashSet<E> = FxHashSet::default();
        let mut expr_stack: Vec<E> = Vec::new();
        let mut collected_groups: Vec<usize> = Vec::new();

        while let Some(gidx) = group_queue.pop() {
            collected_groups.push(gidx);
            let grp = self.owned.groups[gidx];
            for decl in &self.owned.decls[grp.first as usize..grp.end as usize] {
                if visited_exprs.insert(decl.ty) {
                    expr_stack.push(decl.ty);
                }
                match decl.kind {
                    DeclKind::Axiom | DeclKind::Quot(_) => {}
                    DeclKind::Def { rhs, .. } | DeclKind::Thm(rhs) | DeclKind::Opaque(rhs) => {
                        if visited_exprs.insert(rhs) {
                            expr_stack.push(rhs);
                        }
                    }
                    DeclKind::Ind(ind_idx) => {
                        let ind = &self.owned.inds[ind_idx as usize];
                        for &nm in ind.all.iter().chain(ind.ctors.iter()) {
                            check_and_enqueue_name(nm, false, &mut seen_groups, &mut group_queue)?;
                        }
                    }
                    DeclKind::Ctor(ctor_idx) => {
                        let ctor = self.owned.ctors[ctor_idx as usize];
                        check_and_enqueue_name(
                            ctor.induct,
                            false,
                            &mut seen_groups,
                            &mut group_queue,
                        )?;
                    }
                    DeclKind::Rec(rec_idx) => {
                        let rec = &self.owned.recs[rec_idx as usize];
                        for &nm in rec.all.iter() {
                            check_and_enqueue_name(nm, false, &mut seen_groups, &mut group_queue)?;
                        }
                        for rule in rec.rules.iter() {
                            check_and_enqueue_name(
                                rule.ctor,
                                false,
                                &mut seen_groups,
                                &mut group_queue,
                            )?;
                            if visited_exprs.insert(rule.rhs) {
                                expr_stack.push(rule.rhs);
                            }
                        }
                    }
                }
            }
            while let Some(e) = expr_stack.pop() {
                let Some(&raw) = self.owned.exprs.get(e as usize) else {
                    continue;
                };
                let node = SrcExpr::from_raw(raw);
                match node.tag() {
                    TAG_CONST => {
                        check_and_enqueue_name(
                            node.a(),
                            false,
                            &mut seen_groups,
                            &mut group_queue,
                        )?;
                    }
                    TAG_PROJ => {
                        if let Some(&(sname, _)) = self.owned.projs.get(node.a() as usize) {
                            check_and_enqueue_name(
                                sname,
                                false,
                                &mut seen_groups,
                                &mut group_queue,
                            )?;
                        }
                        let st = node.b();
                        if visited_exprs.insert(st) {
                            expr_stack.push(st);
                        }
                    }
                    TAG_APP | TAG_LAM | TAG_PI => {
                        let a = node.a();
                        let b = node.b();
                        if visited_exprs.insert(a) {
                            expr_stack.push(a);
                        }
                        if visited_exprs.insert(b) {
                            expr_stack.push(b);
                        }
                    }
                    TAG_LET => {
                        if let Some(&(ty, val)) = self.owned.lets.get(node.a() as usize) {
                            if visited_exprs.insert(ty) {
                                expr_stack.push(ty);
                            }
                            if visited_exprs.insert(val) {
                                expr_stack.push(val);
                            }
                        }
                        let body = node.b();
                        if visited_exprs.insert(body) {
                            expr_stack.push(body);
                        }
                    }
                    TAG_BVAR | TAG_SORT | TAG_NAT | TAG_STR | TAG_FVAR => {}
                    _ => {}
                }
            }
        }

        collected_groups.sort_unstable_by_key(|&gidx| self.owned.groups[gidx].first);

        let mut arena = GlobalArena::new();
        let mut name_map: FxHashMap<u32, NameId> = FxHashMap::default();
        name_map.insert(0, NameId::ANONYMOUS);
        let mut level_map: FxHashMap<u32, LevelId> = FxHashMap::default();
        level_map.insert(0, LevelId::ZERO);
        let mut expr_map: FxHashMap<E, ExprId> = FxHashMap::default();

        let intern_name =
            |src_id: u32, map: &mut FxHashMap<u32, NameId>, dst: &mut GlobalArena| -> NameId {
                if let Some(&id) = map.get(&src_id) {
                    return id;
                }
                let mut chain: Vec<u32> = Vec::new();
                let mut cur = src_id;
                while !map.contains_key(&cur) {
                    if (cur as usize) >= self.cold.names.nodes.len() {
                        break;
                    }
                    chain.push(cur);
                    cur = self.cold.names.nodes[cur as usize].parent_and_tag & NAME_PARENT_MASK;
                }
                for nid in chain.into_iter().rev() {
                    let node = self.cold.names.nodes[nid as usize];
                    let parent_src = node.parent_and_tag & NAME_PARENT_MASK;
                    let parent = map.get(&parent_src).copied().unwrap_or(NameId::ANONYMOUS);
                    let out = if (node.parent_and_tag & NAME_NUM_BIT) != 0 {
                        let v = u64::from(node.a) | (u64::from(node.b) << 32);
                        dst.intern_name_num(parent, v)
                    } else {
                        let start = node.a as usize;
                        let end = start + (node.b as usize);
                        let s = self
                            .cold
                            .names
                            .bytes
                            .get(start..end)
                            .and_then(|b| std::str::from_utf8(b).ok())
                            .unwrap_or("");
                        dst.intern_name_str(parent, s)
                    };
                    map.insert(nid, out);
                }
                map.get(&src_id).copied().unwrap_or(NameId::ANONYMOUS)
            };

        let intern_level = |src_lv: u32,
                            lmap: &mut FxHashMap<u32, LevelId>,
                            nmap: &mut FxHashMap<u32, NameId>,
                            dst: &mut GlobalArena|
         -> LevelId {
            if let Some(&id) = lmap.get(&src_lv) {
                return id;
            }
            let mut stack: Vec<(u32, bool)> = vec![(src_lv, false)];
            while let Some((cur, done)) = stack.pop() {
                if lmap.contains_key(&cur) {
                    continue;
                }
                let Some(&node) = self.cold.levels.get(cur as usize) else {
                    lmap.insert(cur, LevelId::ZERO);
                    continue;
                };
                if !done {
                    match node {
                        LevelNode::Zero => {
                            lmap.insert(cur, LevelId::ZERO);
                        }
                        LevelNode::Param(p) => {
                            let pn = intern_name(p.0, nmap, dst);
                            let id = dst.intern_level(LevelNode::Param(pn));
                            lmap.insert(cur, id);
                        }
                        LevelNode::Succ(a) => {
                            stack.push((cur, true));
                            if !lmap.contains_key(&a.0) {
                                stack.push((a.0, false));
                            }
                        }
                        LevelNode::Max(a, b) | LevelNode::IMax(a, b) => {
                            stack.push((cur, true));
                            if !lmap.contains_key(&b.0) {
                                stack.push((b.0, false));
                            }
                            if !lmap.contains_key(&a.0) {
                                stack.push((a.0, false));
                            }
                        }
                    }
                } else {
                    let mapped = match node {
                        LevelNode::Succ(a) => LevelNode::Succ(lmap[&a.0]),
                        LevelNode::Max(a, b) => LevelNode::Max(lmap[&a.0], lmap[&b.0]),
                        LevelNode::IMax(a, b) => LevelNode::IMax(lmap[&a.0], lmap[&b.0]),
                        LevelNode::Zero | LevelNode::Param(_) => unreachable!(),
                    };
                    let id = dst.intern_level(mapped);
                    lmap.insert(cur, id);
                }
            }
            lmap.get(&src_lv).copied().unwrap_or(LevelId::ZERO)
        };

        let mut lv_buf: Vec<LevelId> = Vec::new();
        let mut copy_expr = |root: E,
                             emap: &mut FxHashMap<E, ExprId>,
                             lmap: &mut FxHashMap<u32, LevelId>,
                             nmap: &mut FxHashMap<u32, NameId>,
                             dst: &mut GlobalArena|
         -> ExprId {
            if let Some(&id) = emap.get(&root) {
                return id;
            }
            let mut stack: Vec<(E, bool)> = vec![(root, false)];
            while let Some((cur, done)) = stack.pop() {
                if emap.contains_key(&cur) {
                    continue;
                }
                let Some(&raw) = self.owned.exprs.get(cur as usize) else {
                    let id = dst.intern_bvar(0);
                    emap.insert(cur, id);
                    continue;
                };
                let node = SrcExpr::from_raw(raw);
                if !done {
                    match node.tag() {
                        TAG_BVAR => {
                            let id = dst.intern_bvar(node.b());
                            emap.insert(cur, id);
                        }
                        TAG_SORT => {
                            let lv = intern_level(node.b(), lmap, nmap, dst);
                            let id = dst.intern_sort(lv);
                            emap.insert(cur, id);
                        }
                        TAG_CONST => {
                            let nm = intern_name(node.a(), nmap, dst);
                            lv_buf.clear();
                            for &lv_raw in self.owned.lists.get(node.b()) {
                                lv_buf.push(intern_level(lv_raw, lmap, nmap, dst));
                            }
                            let id = dst.intern_const(nm, &lv_buf);
                            emap.insert(cur, id);
                        }
                        TAG_NAT => {
                            let id = match node.a() {
                                NAT_INLINE_U32 => dst.intern_nat_u64(u64::from(node.b())),
                                NAT_TABLE_U64 => {
                                    let v = self
                                        .owned
                                        .nat64s
                                        .get(node.b() as usize)
                                        .copied()
                                        .unwrap_or(0);
                                    dst.intern_nat_u64(v)
                                }
                                NAT_COLD_BIG => {
                                    if let Some(big) = self.cold.bignats.get(node.b() as usize) {
                                        dst.intern_nat_big(big)
                                    } else {
                                        dst.intern_nat_u64(0)
                                    }
                                }
                                _ => dst.intern_nat_u64(0),
                            };
                            emap.insert(cur, id);
                        }
                        TAG_STR => {
                            let s = self
                                .cold
                                .strings
                                .get(node.b() as usize)
                                .map(Box::as_ref)
                                .unwrap_or("");
                            let id = dst.intern_str(s);
                            emap.insert(cur, id);
                        }
                        TAG_FVAR => {
                            let id = dst.intern_fvar(FVarId(node.b()));
                            emap.insert(cur, id);
                        }
                        TAG_APP | TAG_LAM | TAG_PI => {
                            stack.push((cur, true));
                            if !emap.contains_key(&node.b()) {
                                stack.push((node.b(), false));
                            }
                            if !emap.contains_key(&node.a()) {
                                stack.push((node.a(), false));
                            }
                        }
                        TAG_LET => {
                            stack.push((cur, true));
                            if !emap.contains_key(&node.b()) {
                                stack.push((node.b(), false));
                            }
                            if let Some(&(ty, val)) = self.owned.lets.get(node.a() as usize) {
                                if !emap.contains_key(&val) {
                                    stack.push((val, false));
                                }
                                if !emap.contains_key(&ty) {
                                    stack.push((ty, false));
                                }
                            }
                        }
                        TAG_PROJ => {
                            stack.push((cur, true));
                            if !emap.contains_key(&node.b()) {
                                stack.push((node.b(), false));
                            }
                        }
                        _ => {
                            let id = dst.intern_bvar(0);
                            emap.insert(cur, id);
                        }
                    }
                } else {
                    let id = match node.tag() {
                        TAG_APP => dst.intern_app(emap[&node.a()], emap[&node.b()]),
                        TAG_LAM => dst.intern_lam(
                            NameId::ANONYMOUS,
                            emap[&node.a()],
                            emap[&node.b()],
                            BinderInfo::Default,
                        ),
                        TAG_PI => dst.intern_forall(
                            NameId::ANONYMOUS,
                            emap[&node.a()],
                            emap[&node.b()],
                            BinderInfo::Default,
                        ),
                        TAG_LET => {
                            let (ty, val) = self.owned.lets[node.a() as usize];
                            dst.intern_let(
                                NameId::ANONYMOUS,
                                emap[&ty],
                                emap[&val],
                                emap[&node.b()],
                                false,
                            )
                        }
                        TAG_PROJ => {
                            let (sname, fidx) = self.owned.projs[node.a() as usize];
                            let sn = intern_name(sname, nmap, dst);
                            dst.intern_proj(sn, fidx, emap[&node.b()])
                        }
                        _ => unreachable!(),
                    };
                    emap.insert(cur, id);
                }
            }
            emap[&root]
        };

        for gidx in collected_groups {
            let grp = self.owned.groups[gidx];
            let slice = &self.owned.decls[grp.first as usize..grp.end as usize];
            if slice.is_empty() {
                continue;
            }
            if matches!(
                slice[0].kind,
                DeclKind::Ind(_) | DeclKind::Ctor(_) | DeclKind::Rec(_)
            ) {
                let mut types: Vec<InductiveInfo> = Vec::new();
                let mut ctors: Vec<ConstructorInfo> = Vec::new();
                let mut recs: Vec<RecursorInfo> = Vec::new();
                for d in slice {
                    let name = intern_name(d.name, &mut name_map, &mut arena);
                    let level_params: Box<[NameId]> = self
                        .owned
                        .lists
                        .get(d.params)
                        .iter()
                        .map(|&p| intern_name(p, &mut name_map, &mut arena))
                        .collect();
                    let ty = copy_expr(
                        d.ty,
                        &mut expr_map,
                        &mut level_map,
                        &mut name_map,
                        &mut arena,
                    );
                    match d.kind {
                        DeclKind::Ind(ind_idx) => {
                            let ind = &self.owned.inds[ind_idx as usize];
                            let all: Box<[NameId]> = ind
                                .all
                                .iter()
                                .map(|&n| intern_name(n, &mut name_map, &mut arena))
                                .collect();
                            let ind_ctors: Box<[NameId]> = ind
                                .ctors
                                .iter()
                                .map(|&n| intern_name(n, &mut name_map, &mut arena))
                                .collect();
                            types.push(InductiveInfo {
                                name,
                                level_params,
                                ty,
                                num_params: ind.params,
                                num_indices: ind.indices,
                                all,
                                ctors: ind_ctors,
                                num_nested: ind.nested,
                                is_rec: ind.rec,
                                is_unsafe: false,
                                is_reflexive: ind.reflexive,
                            });
                        }
                        DeclKind::Ctor(ctor_idx) => {
                            let c = self.owned.ctors[ctor_idx as usize];
                            let indep_ind = intern_name(c.induct, &mut name_map, &mut arena);
                            ctors.push(ConstructorInfo {
                                name,
                                level_params,
                                ty,
                                indep_ind,
                                cidx: c.idx,
                                num_params: c.params,
                                num_fields: c.fields,
                                is_unsafe: false,
                            });
                        }
                        DeclKind::Rec(rec_idx) => {
                            let r = &self.owned.recs[rec_idx as usize];
                            let all: Box<[NameId]> = r
                                .all
                                .iter()
                                .map(|&n| intern_name(n, &mut name_map, &mut arena))
                                .collect();
                            let mut rules = Vec::with_capacity(r.rules.len());
                            for rule in r.rules.iter() {
                                let ctor = intern_name(rule.ctor, &mut name_map, &mut arena);
                                let rhs = copy_expr(
                                    rule.rhs,
                                    &mut expr_map,
                                    &mut level_map,
                                    &mut name_map,
                                    &mut arena,
                                );
                                rules.push(RecursorRule {
                                    ctor,
                                    nfields: rule.fields,
                                    rhs,
                                });
                            }
                            recs.push(RecursorInfo {
                                name,
                                level_params,
                                ty,
                                all,
                                num_params: r.params,
                                num_indices: r.indices,
                                num_motives: r.motives,
                                num_minors: r.minors,
                                rules: rules.into_boxed_slice(),
                                k: r.k,
                                is_unsafe: false,
                            });
                        }
                        DeclKind::Axiom
                        | DeclKind::Def { .. }
                        | DeclKind::Thm(_)
                        | DeclKind::Opaque(_)
                        | DeclKind::Quot(_) => {}
                    }
                }
                arena.push_inductive_block(types, ctors, recs);
            } else {
                let d = slice[0];
                let name = intern_name(d.name, &mut name_map, &mut arena);
                let level_params: Box<[NameId]> = self
                    .owned
                    .lists
                    .get(d.params)
                    .iter()
                    .map(|&p| intern_name(p, &mut name_map, &mut arena))
                    .collect();
                let ty = copy_expr(
                    d.ty,
                    &mut expr_map,
                    &mut level_map,
                    &mut name_map,
                    &mut arena,
                );
                let decl = match d.kind {
                    DeclKind::Axiom => Decl::Axiom {
                        name,
                        level_params,
                        ty,
                        is_unsafe: false,
                    },
                    DeclKind::Def { rhs, height, .. } => {
                        let val = copy_expr(
                            rhs,
                            &mut expr_map,
                            &mut level_map,
                            &mut name_map,
                            &mut arena,
                        );
                        let hints = match height {
                            0 => ReducibilityHints::Opaque,
                            u32::MAX => ReducibilityHints::Abbrev,
                            h => ReducibilityHints::Regular(h),
                        };
                        Decl::Definition {
                            name,
                            level_params,
                            ty,
                            val,
                            hints,
                            safety: DefinitionSafety::Safe,
                            all: Box::new([name]),
                        }
                    }
                    DeclKind::Thm(rhs) => {
                        let val = copy_expr(
                            rhs,
                            &mut expr_map,
                            &mut level_map,
                            &mut name_map,
                            &mut arena,
                        );
                        Decl::Theorem {
                            name,
                            level_params,
                            ty,
                            val,
                            all: Box::new([name]),
                        }
                    }
                    DeclKind::Opaque(rhs) => {
                        let val = copy_expr(
                            rhs,
                            &mut expr_map,
                            &mut level_map,
                            &mut name_map,
                            &mut arena,
                        );
                        Decl::Opaque {
                            name,
                            level_params,
                            ty,
                            val,
                            is_unsafe: false,
                            all: Box::new([name]),
                        }
                    }
                    DeclKind::Quot(kind) => Decl::Quot {
                        name,
                        level_params,
                        ty,
                        kind,
                    },
                    DeclKind::Ind(_) | DeclKind::Ctor(_) | DeclKind::Rec(_) => unreachable!(),
                };
                arena.push_decl(decl);
            }
        }

        Ok(arena)
    }

    /// Return sorted, deduplicated display names of all `DeclKind::Axiom` declarations
    /// (including `unsafe axiom`s skipped under `OleanLibrary`) registered in this `DirectProgram`.
    pub fn collect_axioms(&self) -> Vec<String> {
        let mut axioms: Vec<String> = self
            .owned
            .decls
            .iter()
            .filter(|d| matches!(d.kind, DeclKind::Axiom))
            .map(|d| self.cold.names.format_name(d.name))
            .chain(
                self.skipped_unsafe_axioms
                    .iter()
                    .map(|&n| self.cold.names.format_name(n)),
            )
            .collect();
        axioms.sort_unstable();
        axioms.dedup();
        axioms
    }
}

/// Exact iterative loose-BVar reachability check over `SrcExpr` + `uses` when `HIGH_USE` is set.
///
/// Fast path uses a compact L2-resident direct-mapped cache (`[u64; 16384]` = 128 KiB per worker)
/// storing `(e << 32) | depth` across proven-closed declaration roots. If a single root exceeds
/// `FAST_STEP_LIMIT` (e.g., an adversarial diamond DAG with cache collisions), it seamlessly
/// upgrades to an exact per-root `FxHashMap` ensuring strict O(V) worst-case complexity.
fn src_expr_has_loose_bvar_exact_with_scratch(
    exprs: &[u64],
    lets: &[(E, E)],
    uses: &[u16],
    root: E,
    stack: &mut Vec<(E, u32)>,
    dm_cache: &mut [u64; 1 << 14],
    fallback_memo: &mut FxHashMap<E, u32>,
) -> bool {
    const DM_MASK: usize = (1 << 14) - 1;
    const FAST_STEP_LIMIT: u32 = 4_096;

    stack.clear();
    stack.push((root, 0));
    let mut steps = 0u32;
    let mut use_exact_memo = false;

    while let Some((mut e, mut depth)) = stack.pop() {
        loop {
            let u = uses[e as usize];
            if (u & BVAR_MASK) == 0 {
                break;
            }
            if (u & HIGH_USE) == 0 {
                let exact = u32::from(expr_uses::exact_loose_range(u));
                if exact <= depth {
                    break;
                }
                dm_cache.fill(u64::MAX);
                return true;
            }
            let node = SrcExpr::from_raw(exprs[e as usize]);
            if node.tag() == TAG_BVAR {
                if node.b() >= depth {
                    dm_cache.fill(u64::MAX);
                    return true;
                }
                break;
            }
            let slot_idx = ((e.wrapping_mul(0x9e37_79b1)) >> 18) as usize & DM_MASK;
            let entry = dm_cache[slot_idx];
            if (entry >> 32) as u32 == e && (entry as u32) <= depth {
                break;
            }
            if !use_exact_memo {
                steps += 1;
                if steps >= FAST_STEP_LIMIT {
                    fallback_memo.clear();
                    use_exact_memo = true;
                }
            }
            if use_exact_memo {
                if let Some(&d_prev) = fallback_memo.get(&e) {
                    if d_prev <= depth {
                        break;
                    }
                }
                fallback_memo.insert(e, depth);
            }
            dm_cache[slot_idx] = ((e as u64) << 32) | u64::from(depth);
            match node.tag() {
                TAG_APP => {
                    let a = node.a();
                    let b = node.b();
                    if (uses[b as usize] & BVAR_MASK) != 0 {
                        stack.push((b, depth));
                    }
                    e = a;
                }
                TAG_LAM | TAG_PI => {
                    let dom = node.a();
                    let body = node.b();
                    if (uses[dom as usize] & BVAR_MASK) != 0 {
                        stack.push((dom, depth));
                    }
                    e = body;
                    depth = depth.saturating_add(1);
                }
                TAG_LET => {
                    let (ty, val) = lets[node.a() as usize];
                    if (uses[ty as usize] & BVAR_MASK) != 0 {
                        stack.push((ty, depth));
                    }
                    if (uses[val as usize] & BVAR_MASK) != 0 {
                        stack.push((val, depth));
                    }
                    e = node.b();
                    depth = depth.saturating_add(1);
                }
                TAG_PROJ => {
                    e = node.b();
                }
                _ => break,
            }
        }
    }
    false
}

/// Join all parallel `verify_pending_high_roots` worker threads and propagate the first
/// worker panic (if any) via `resume_unwind`, so a panicking soundness shard can never
/// be silently treated as `None` (no loose BVar).
#[cfg(feature = "native-io")]
fn join_high_root_workers(
    handles: Vec<std::thread::ScopedJoinHandle<'_, Option<(usize, NameId)>>>,
) -> Option<(usize, NameId)> {
    let mut best: Option<(usize, NameId)> = None;
    let mut first_panic: Option<Box<dyn std::any::Any + Send>> = None;
    for h in handles {
        match h.join() {
            Ok(Some(hit)) => {
                if best.is_none_or(|b| hit.0 < b.0) {
                    best = Some(hit);
                }
            }
            Ok(None) => {}
            Err(payload) => {
                if first_panic.is_none() {
                    first_panic = Some(payload);
                }
            }
        }
    }
    if let Some(payload) = first_panic {
        std::panic::resume_unwind(payload);
    }
    best
}

/// Validate all deferred `HIGH_USE` declaration roots (those with `seq <= max_seq`),
/// returning the earliest `(seq, V2Error)` in declaration order if any root has a loose BVar.
fn verify_pending_high_roots(
    program: &DirectProgram,
    max_seq: usize,
    workers: usize,
) -> Option<(usize, V2Error)> {
    let slice_end = program
        .pending_high_roots
        .partition_point(|&(seq, _, _)| seq <= max_seq);
    let pending = &program.pending_high_roots[..slice_end];
    if pending.is_empty() {
        return None;
    }

    let exprs = &program.owned.exprs;
    let lets = &program.owned.lets;
    let uses = &program.uses;

    let check_slice = |items: &[(usize, NameId, E)]| -> Option<(usize, NameId)> {
        let mut stack: Vec<(E, u32)> = Vec::with_capacity(128);
        let mut dm_cache: Box<[u64; 1 << 14]> = vec![u64::MAX; 1 << 14]
            .into_boxed_slice()
            .try_into()
            .expect("fixed dm_cache size");
        let mut fallback_memo: FxHashMap<E, u32> = FxHashMap::default();
        for &(seq, decl_name, root) in items {
            if src_expr_has_loose_bvar_exact_with_scratch(
                exprs,
                lets,
                uses,
                root,
                &mut stack,
                &mut dm_cache,
                &mut fallback_memo,
            ) {
                return Some((seq, decl_name));
            }
        }
        None
    };

    let earliest: Option<(usize, NameId)> = {
        #[cfg(feature = "native-io")]
        {
            if workers > 1 && pending.len() >= 1_024 {
                let eff = workers.min(16).min(pending.len() / 256).max(1);
                let chunk_len = pending.len().div_ceil(eff);
                std::thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(eff);
                    for chunk in pending.chunks(chunk_len) {
                        handles.push(scope.spawn(move || check_slice(chunk)));
                    }
                    join_high_root_workers(handles)
                })
            } else {
                check_slice(pending)
            }
        }
        #[cfg(not(feature = "native-io"))]
        {
            let _ = workers;
            check_slice(pending)
        }
    };

    earliest.map(|(seq, decl_name)| {
        (
            seq,
            V2Error::invalid(
                "LOOSE_BVAR",
                format!(
                    "expression in {} contains loose BVar",
                    program.cold.format_name(decl_name.0)
                ),
            ),
        )
    })
}

/// Iterative DAG reachability check for `OleanLibrary` compiler-partial detection.
fn src_expr_mentions_const(exprs: &[u64], lets: &[(E, E)], root: E, target: Name) -> bool {
    let mut stack = vec![root];
    let mut seen: FxHashSet<E> = FxHashSet::default();
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        let Some(&raw) = exprs.get(id as usize) else {
            continue;
        };
        let node = SrcExpr::from_raw(raw);
        match node.tag() {
            TAG_CONST => {
                if node.a() == target {
                    return true;
                }
            }
            TAG_PROJ => stack.push(node.b()),
            TAG_APP | TAG_LAM | TAG_PI => {
                stack.push(node.a());
                stack.push(node.b());
            }
            TAG_LET => {
                let (ty, val) = lets[node.a() as usize];
                stack.push(ty);
                stack.push(val);
                stack.push(node.b());
            }
            _ => {}
        }
    }
    false
}

/// Streaming builder populated directly by `flk-frontend::parse::ndjson` without
/// materializing `GlobalArena`.
pub struct DirectProgramBuilder {
    owned: OwnedProgram,
    uses: Vec<u16>,
    names: CompactNames,
    levels: Vec<LevelNode>,
    level_has_param: Vec<bool>,
    level_index: Index,
    bignats: Vec<BigUint>,
    strings: Vec<Box<str>>,
    mdata_alias: FxHashMap<u32, u32>,
    has_mdata: bool,
    lvl_buf: Vec<u32>,
    policy: CheckPolicy,
    total_decls: usize,
    invalid_ind_block_err: Option<V2Error>,
    first_validation_err: Option<(usize, V2Error)>,
    pending_high_roots: Vec<(usize, NameId, E)>,
    skipped_unsafe_axioms: Vec<Name>,
    /// Exact maximum loose `BVar` binder depth (`0..=254`, sticky `255` = `>= 255`).
    /// Dropped at `finish()` before kernel checking begins (zero Peak RSS overhead).
    max_loose: Vec<u8>,
    prealloc_failed: bool,
    format_version: Option<Box<str>>,
}

impl DirectProgramBuilder {
    pub fn with_input_len(byte_len: usize, policy: CheckPolicy) -> Self {
        // Heuristic pre-sizing: lean4export NDJSON averages 56.2–61.4 B/expr across
        // init/std/cedar/con-leche/navier-stokes-euler/cslib/mathlib. Using `/ 55`
        // prevents 2x Vec realloc doubling near EOF while keeping virtual slack <= 7%.
        // All large reservations use `try_reserve` and short-circuit on the first failure
        // so adversarial sparse/whitespace inputs never OOM upfront or leave partially
        // over-reserved sibling tables behind.
        let est_exprs = (byte_len / 55).min(1 << 27);
        let est_names = (est_exprs / 24).clamp(16, 1 << 23);
        let est_levels = (est_exprs / 64).clamp(16, 1 << 16);
        let est_decls = (est_exprs / 140).clamp(16, 1 << 20);

        let mut owned = OwnedProgram::new();
        owned.lists = Lists::with_singletons(est_levels.min(4_096));
        let mut uses = Vec::new();
        let mut max_loose = Vec::new();
        let mut levels = Vec::new();
        let mut level_has_param = Vec::new();

        let mut prealloc_failed = false;
        let mut try_res = |res: Result<(), std::collections::TryReserveError>| {
            if res.is_err() {
                prealloc_failed = true;
                false
            } else {
                true
            }
        };
        let _ = try_res(owned.exprs.try_reserve(est_exprs))
            && try_res(uses.try_reserve(est_exprs))
            && try_res(max_loose.try_reserve(est_exprs))
            && try_res(owned.decls.try_reserve(est_decls))
            && try_res(owned.groups.try_reserve(est_decls))
            && try_res(owned.by_name.try_reserve(est_names))
            && try_res(levels.try_reserve(est_levels.max(1)))
            && try_res(level_has_param.try_reserve(est_levels.max(1)));

        levels.push(LevelNode::Zero);
        level_has_param.push(false);

        let names = if prealloc_failed {
            CompactNames::with_capacity(0, false).0
        } else {
            let (names, names_failed) = CompactNames::with_capacity(est_names, byte_len >= 65_536);
            if names_failed {
                prealloc_failed = true;
            }
            names
        };

        let level_index = if !prealloc_failed && byte_len >= 65_536 {
            let idx = Index::with_capacity(est_levels);
            if est_levels > 0 && idx.is_empty_storage() {
                prealloc_failed = true;
            }
            idx
        } else {
            Index::default()
        };

        Self {
            owned,
            uses,
            names,
            levels,
            level_has_param,
            level_index,
            bignats: Vec::new(),
            strings: Vec::new(),
            mdata_alias: FxHashMap::default(),
            has_mdata: false,
            lvl_buf: Vec::with_capacity(16),
            policy,
            total_decls: 0,
            invalid_ind_block_err: None,
            first_validation_err: None,
            pending_high_roots: Vec::new(),
            skipped_unsafe_axioms: Vec::new(),
            max_loose,
            prealloc_failed,
            format_version: None,
        }
    }

    #[inline]
    pub fn prealloc_failed(&self) -> bool {
        self.prealloc_failed
    }

    #[inline]
    pub fn set_format_version(&mut self, ver: Box<str>) {
        self.format_version = Some(ver);
    }

    #[inline(always)]
    pub fn has_mdata(&self) -> bool {
        self.has_mdata
    }

    #[inline(always)]
    fn resolve_mdata(&self, id: u32) -> u32 {
        if !self.has_mdata {
            return id;
        }
        self.mdata_alias.get(&id).copied().unwrap_or(id)
    }

    #[inline]
    pub fn intern_name_str(&mut self, parent: NameId, s: &str) -> Result<NameId, KernelError> {
        self.names.intern_str(parent, s)
    }

    #[inline]
    pub fn intern_name_num(&mut self, parent: NameId, n: u64) -> Result<NameId, KernelError> {
        self.names.intern_num(parent, n)
    }

    #[inline]
    pub fn intern_level(&mut self, node: LevelNode) -> Result<LevelId, KernelError> {
        let has_param = match node {
            LevelNode::Zero => return Ok(LevelId::ZERO),
            LevelNode::Succ(u) => *self.level_has_param.get(u.0 as usize).ok_or_else(|| {
                KernelError::new(
                    "INVALID_LEVEL",
                    format!("LevelId({}) out of bounds in Level::Succ", u.0),
                )
            })?,
            LevelNode::Max(u, v) | LevelNode::IMax(u, v) => {
                let hu = *self.level_has_param.get(u.0 as usize).ok_or_else(|| {
                    KernelError::new(
                        "INVALID_LEVEL",
                        format!("LevelId({}) out of bounds in Level::Max/IMax", u.0),
                    )
                })?;
                let hv = *self.level_has_param.get(v.0 as usize).ok_or_else(|| {
                    KernelError::new(
                        "INVALID_LEVEL",
                        format!("LevelId({}) out of bounds in Level::Max/IMax", v.0),
                    )
                })?;
                hu || hv
            }
            LevelNode::Param(n) => {
                if (n.0 as usize) >= self.names.len() {
                    return Err(KernelError::new(
                        "INVALID_NAME",
                        format!("NameId({}) out of bounds in Level::Param", n.0),
                    ));
                }
                true
            }
        };
        let hash = hash_level_node(node);
        let next_id = self.levels.len();
        if next_id >= u32::MAX as usize {
            let levels = &self.levels;
            if let Some(existing) = self.level_index.lookup(hash, |id| levels[id] == node) {
                return Ok(LevelId(existing));
            }
            return Err(KernelError::new(
                "DECLINED_LIMIT",
                "universe level table exceeds 32-bit capacity",
            ));
        }
        let levels = &self.levels;
        if let Some(existing) = self
            .level_index
            .register_small(next_id, hash, |id| levels[id] == node)
        {
            return Ok(LevelId(existing));
        }
        self.levels.push(node);
        self.level_has_param.push(has_param);
        Ok(LevelId(next_id as u32))
    }

    #[inline(always)]
    fn push_expr_raw(
        &mut self,
        src: SrcExpr,
        uses: u16,
        max_loose: u8,
    ) -> Result<ExprId, KernelError> {
        let id = self.owned.exprs.len();
        if id >= MAX_28BIT {
            return Err(KernelError::new(
                "DECLINED_LIMIT",
                format!("expression count {id} exceeds 28-bit index limit"),
            ));
        }
        self.owned.exprs.push(src.raw());
        self.uses.push(uses);
        self.max_loose.push(max_loose);
        Ok(ExprId(id as u32))
    }

    #[inline(always)]
    fn max_loose_under_binder(lb: u8) -> u8 {
        if lb == u8::MAX {
            u8::MAX
        } else {
            lb.saturating_sub(1)
        }
    }

    #[inline]
    pub fn push_bvar(&mut self, idx: u32) -> Result<ExprId, KernelError> {
        let ml = idx.saturating_add(1).min(u32::from(u8::MAX)) as u8;
        self.push_expr_raw(SrcExpr::new(TAG_BVAR, 0, idx), expr_uses::bvar(idx), ml)
    }

    #[inline]
    pub fn push_sort(&mut self, level: LevelId) -> Result<ExprId, KernelError> {
        let Some(&has_param) = self.level_has_param.get(level.0 as usize) else {
            return Err(KernelError::new(
                "INVALID_LEVEL",
                format!("LevelId({}) out of bounds in Sort expr", level.0),
            ));
        };
        let uses = if has_param { OPEN_LEVELS } else { 0 };
        self.push_expr_raw(SrcExpr::new(TAG_SORT, 0, level.0), uses, 0)
    }

    #[inline]
    pub fn push_const(&mut self, name: NameId, levels: &[LevelId]) -> Result<ExprId, KernelError> {
        if (name.0 as usize) >= self.names.len() {
            return Err(KernelError::new(
                "INVALID_NAME",
                format!("NameId({}) out of bounds in Const expr", name.0),
            ));
        }
        let mut has_param = false;
        for &l in levels {
            let Some(&hp) = self.level_has_param.get(l.0 as usize) else {
                return Err(KernelError::new(
                    "INVALID_LEVEL",
                    format!("LevelId({}) out of bounds in Const expr", l.0),
                ));
            };
            has_param |= hp;
        }
        let list_id = if levels.is_empty() {
            0
        } else if levels.len() == 1 {
            self.owned.lists.intern(&[levels[0].0])
        } else {
            self.lvl_buf.clear();
            for &l in levels {
                self.lvl_buf.push(l.0);
            }
            self.owned.lists.intern(&self.lvl_buf)
        };
        let uses = if has_param { OPEN_LEVELS } else { 0 };
        self.push_expr_raw(SrcExpr::new(TAG_CONST, name.0, list_id), uses, 0)
    }

    #[inline(always)]
    pub fn push_const_0_fast(&mut self, name: u32) -> Option<u32> {
        let id = self.owned.exprs.len();
        if id >= MAX_28BIT || (name as usize) >= self.names.len() {
            return None;
        }
        self.owned
            .exprs
            .push(SrcExpr::new(TAG_CONST, name, 0).raw());
        self.uses.push(0);
        self.max_loose.push(0);
        Some(id as u32)
    }

    #[inline(always)]
    pub fn push_const_1_fast(&mut self, name: u32, l0: u32) -> Option<u32> {
        let id = self.owned.exprs.len();
        if id >= MAX_28BIT
            || (name as usize) >= self.names.len()
            || (l0 as usize) >= self.level_has_param.len()
        {
            return None;
        }
        let has_param = self.level_has_param[l0 as usize];
        let list_id = self.owned.lists.intern(&[l0]);
        let uses = if has_param { OPEN_LEVELS } else { 0 };
        self.owned
            .exprs
            .push(SrcExpr::new(TAG_CONST, name, list_id).raw());
        self.uses.push(uses);
        self.max_loose.push(0);
        Some(id as u32)
    }

    #[inline(always)]
    pub fn push_const_2_fast(&mut self, name: u32, l0: u32, l1: u32) -> Option<u32> {
        let id = self.owned.exprs.len();
        if id >= MAX_28BIT
            || (name as usize) >= self.names.len()
            || (l0 as usize) >= self.level_has_param.len()
            || (l1 as usize) >= self.level_has_param.len()
        {
            return None;
        }
        let has_param = self.level_has_param[l0 as usize] || self.level_has_param[l1 as usize];
        let list_id = self.owned.lists.intern(&[l0, l1]);
        let uses = if has_param { OPEN_LEVELS } else { 0 };
        self.owned
            .exprs
            .push(SrcExpr::new(TAG_CONST, name, list_id).raw());
        self.uses.push(uses);
        self.max_loose.push(0);
        Some(id as u32)
    }

    #[inline(always)]
    pub fn push_app_fast(&mut self, fn_id: u32, arg_id: u32) -> Option<u32> {
        let id = self.owned.exprs.len();
        if self.has_mdata || id >= MAX_28BIT || (fn_id as usize) >= id || (arg_id as usize) >= id {
            return None;
        }
        let uses = self.uses[fn_id as usize] | self.uses[arg_id as usize];
        let ml = if (uses & HIGH_USE) == 0 {
            expr_uses::exact_loose_range(uses) as u8
        } else {
            self.max_loose[fn_id as usize].max(self.max_loose[arg_id as usize])
        };
        self.owned
            .exprs
            .push(SrcExpr::new(TAG_APP, fn_id, arg_id).raw());
        self.uses.push(uses);
        self.max_loose.push(ml);
        Some(id as u32)
    }

    #[inline(always)]
    pub fn push_lam_fast(&mut self, domain_ty: u32, body: u32) -> Option<u32> {
        let id = self.owned.exprs.len();
        if self.has_mdata || id >= MAX_28BIT || (domain_ty as usize) >= id || (body as usize) >= id
        {
            return None;
        }
        let uses =
            self.uses[domain_ty as usize] | expr_uses::under_binder(self.uses[body as usize]);
        let ml = if (uses & HIGH_USE) == 0 {
            expr_uses::exact_loose_range(uses) as u8
        } else {
            self.max_loose[domain_ty as usize]
                .max(Self::max_loose_under_binder(self.max_loose[body as usize]))
        };
        self.owned
            .exprs
            .push(SrcExpr::new(TAG_LAM, domain_ty, body).raw());
        self.uses.push(uses);
        self.max_loose.push(ml);
        Some(id as u32)
    }

    #[inline(always)]
    pub fn push_forall_fast(&mut self, domain_ty: u32, body: u32) -> Option<u32> {
        let id = self.owned.exprs.len();
        if self.has_mdata || id >= MAX_28BIT || (domain_ty as usize) >= id || (body as usize) >= id
        {
            return None;
        }
        let uses =
            self.uses[domain_ty as usize] | expr_uses::under_binder(self.uses[body as usize]);
        let ml = if (uses & HIGH_USE) == 0 {
            expr_uses::exact_loose_range(uses) as u8
        } else {
            self.max_loose[domain_ty as usize]
                .max(Self::max_loose_under_binder(self.max_loose[body as usize]))
        };
        self.owned
            .exprs
            .push(SrcExpr::new(TAG_PI, domain_ty, body).raw());
        self.uses.push(uses);
        self.max_loose.push(ml);
        Some(id as u32)
    }

    #[inline]
    pub fn push_app(&mut self, fn_id: ExprId, arg_id: ExprId) -> Result<ExprId, KernelError> {
        let f = self.resolve_mdata(fn_id.0);
        let a = self.resolve_mdata(arg_id.0);
        let n = self.uses.len();
        if (f as usize) >= n || (a as usize) >= n {
            return Err(KernelError::new(
                "INVALID_EXPR",
                format!(
                    "ExprId({}, {}) out of bounds in App expr",
                    fn_id.0, arg_id.0
                ),
            ));
        }
        let uses = self.uses[f as usize] | self.uses[a as usize];
        let ml = if (uses & HIGH_USE) == 0 {
            expr_uses::exact_loose_range(uses) as u8
        } else {
            self.max_loose[f as usize].max(self.max_loose[a as usize])
        };
        self.push_expr_raw(SrcExpr::new(TAG_APP, f, a), uses, ml)
    }

    #[inline]
    pub fn push_lam(&mut self, domain_ty: ExprId, body: ExprId) -> Result<ExprId, KernelError> {
        let d = self.resolve_mdata(domain_ty.0);
        let b = self.resolve_mdata(body.0);
        let n = self.uses.len();
        if (d as usize) >= n || (b as usize) >= n {
            return Err(KernelError::new(
                "INVALID_EXPR",
                format!(
                    "ExprId({}, {}) out of bounds in Lam expr",
                    domain_ty.0, body.0
                ),
            ));
        }
        let uses = self.uses[d as usize] | expr_uses::under_binder(self.uses[b as usize]);
        let ml = if (uses & HIGH_USE) == 0 {
            expr_uses::exact_loose_range(uses) as u8
        } else {
            self.max_loose[d as usize].max(Self::max_loose_under_binder(self.max_loose[b as usize]))
        };
        self.push_expr_raw(SrcExpr::new(TAG_LAM, d, b), uses, ml)
    }

    #[inline]
    pub fn push_forall(&mut self, domain_ty: ExprId, body: ExprId) -> Result<ExprId, KernelError> {
        let d = self.resolve_mdata(domain_ty.0);
        let b = self.resolve_mdata(body.0);
        let n = self.uses.len();
        if (d as usize) >= n || (b as usize) >= n {
            return Err(KernelError::new(
                "INVALID_EXPR",
                format!(
                    "ExprId({}, {}) out of bounds in Forall expr",
                    domain_ty.0, body.0
                ),
            ));
        }
        let uses = self.uses[d as usize] | expr_uses::under_binder(self.uses[b as usize]);
        let ml = if (uses & HIGH_USE) == 0 {
            expr_uses::exact_loose_range(uses) as u8
        } else {
            self.max_loose[d as usize].max(Self::max_loose_under_binder(self.max_loose[b as usize]))
        };
        self.push_expr_raw(SrcExpr::new(TAG_PI, d, b), uses, ml)
    }

    #[inline]
    pub fn push_let(
        &mut self,
        ty: ExprId,
        val: ExprId,
        body: ExprId,
    ) -> Result<ExprId, KernelError> {
        let t = self.resolve_mdata(ty.0);
        let v = self.resolve_mdata(val.0);
        let b = self.resolve_mdata(body.0);
        let n = self.uses.len();
        if (t as usize) >= n || (v as usize) >= n || (b as usize) >= n {
            return Err(KernelError::new(
                "INVALID_EXPR",
                format!(
                    "ExprId({}, {}, {}) out of bounds in Let expr",
                    ty.0, val.0, body.0
                ),
            ));
        }
        let let_idx = self.owned.lets.len();
        if let_idx >= MAX_28BIT {
            return Err(KernelError::new(
                "DECLINED_LIMIT",
                "Let node count exceeds 28-bit limit",
            ));
        }
        let uses = self.uses[t as usize]
            | self.uses[v as usize]
            | expr_uses::under_binder(self.uses[b as usize]);
        let ml = if (uses & HIGH_USE) == 0 {
            expr_uses::exact_loose_range(uses) as u8
        } else {
            self.max_loose[t as usize]
                .max(self.max_loose[v as usize])
                .max(Self::max_loose_under_binder(self.max_loose[b as usize]))
        };
        let id = self.push_expr_raw(SrcExpr::new(TAG_LET, let_idx as u32, b), uses, ml)?;
        self.owned.lets.push((t, v));
        Ok(id)
    }

    #[inline]
    pub fn push_nat_u64(&mut self, v: u64) -> Result<ExprId, KernelError> {
        if v <= u64::from(u32::MAX) {
            self.push_expr_raw(SrcExpr::new(TAG_NAT, NAT_INLINE_U32, v as u32), 0, 0)
        } else {
            let idx64 = u32::try_from(self.owned.nat64s.len())
                .map_err(|_| KernelError::new("DECLINED_LIMIT", "nat64 literal table overflow"))?;
            let id = self.push_expr_raw(SrcExpr::new(TAG_NAT, NAT_TABLE_U64, idx64), 0, 0)?;
            self.owned.nat64s.push(v);
            Ok(id)
        }
    }

    #[inline]
    pub fn push_nat_big(&mut self, v: &BigUint) -> Result<ExprId, KernelError> {
        if let Some(small) = v.to_u64() {
            return self.push_nat_u64(small);
        }
        let big_idx = u32::try_from(self.bignats.len())
            .map_err(|_| KernelError::new("DECLINED_LIMIT", "bignat literal table overflow"))?;
        let id = self.push_expr_raw(SrcExpr::new(TAG_NAT, NAT_COLD_BIG, big_idx), 0, 0)?;
        self.bignats.push(v.clone());
        Ok(id)
    }

    #[inline]
    pub fn push_str(&mut self, s: &str) -> Result<ExprId, KernelError> {
        let str_idx = u32::try_from(self.strings.len())
            .map_err(|_| KernelError::new("DECLINED_LIMIT", "string literal table overflow"))?;
        let id = self.push_expr_raw(SrcExpr::new(TAG_STR, 0, str_idx), 0, 0)?;
        self.strings.push(s.into());
        Ok(id)
    }

    #[inline]
    pub fn push_proj(
        &mut self,
        struct_name: NameId,
        field_idx: u32,
        struct_expr: ExprId,
    ) -> Result<ExprId, KernelError> {
        if (struct_name.0 as usize) >= self.names.len() {
            return Err(KernelError::new(
                "INVALID_NAME",
                format!("NameId({}) out of bounds in Proj expr", struct_name.0),
            ));
        }
        let se = self.resolve_mdata(struct_expr.0);
        if (se as usize) >= self.uses.len() {
            return Err(KernelError::new(
                "INVALID_EXPR",
                format!("ExprId({}) out of bounds in Proj expr", struct_expr.0),
            ));
        }
        let proj_idx = self.owned.projs.len();
        if proj_idx >= MAX_28BIT {
            return Err(KernelError::new(
                "DECLINED_LIMIT",
                "Proj node count exceeds 28-bit limit",
            ));
        }
        let uses = self.uses[se as usize];
        let ml = self.max_loose[se as usize];
        let id = self.push_expr_raw(SrcExpr::new(TAG_PROJ, proj_idx as u32, se), uses, ml)?;
        self.owned.projs.push((struct_name.0, field_idx));
        Ok(id)
    }

    #[inline]
    pub fn push_mdata(&mut self, inner: ExprId) -> Result<ExprId, KernelError> {
        let canon = self.resolve_mdata(inner.0);
        if (canon as usize) >= self.owned.exprs.len() {
            return Err(KernelError::new(
                "INVALID_EXPR",
                format!("ExprId({}) out of bounds in MData expr", inner.0),
            ));
        }
        let raw = self.owned.exprs[canon as usize];
        let uses = self.uses[canon as usize];
        let ml = self.max_loose[canon as usize];
        let id = self.push_expr_raw(SrcExpr::from_raw(raw), uses, ml)?;
        self.mdata_alias.insert(id.0, canon);
        self.has_mdata = true;
        self.owned.has_any_mdata = true;
        Ok(id)
    }

    #[inline]
    fn record_validation_err(&mut self, err: V2Error) {
        if self.first_validation_err.is_none() {
            self.first_validation_err = Some((self.total_decls, err));
        }
    }

    #[inline]
    fn check_decl_capacity(&mut self) -> bool {
        if self.total_decls >= PARTIAL_BIT as usize {
            self.record_validation_err(V2Error::invalid(
                "TOO_MANY_DECLS",
                format!(
                    "declaration count {} exceeds 31-bit capacity",
                    self.total_decls
                ),
            ));
            return false;
        }
        true
    }

    #[inline]
    fn register_name(&mut self, name: NameId, encoded_id: u32, is_quot: bool) -> R<()> {
        let ni = name.0 as usize;
        if ni >= self.names.len() {
            return Err(V2Error::invalid(
                "INVALID_NAME",
                format!("NameId({}) out of bounds in declaration", name.0),
            ));
        }
        if !is_quot && self.names.is_reserved_quot_name(name) {
            return Err(V2Error::invalid(
                "RESERVED_QUOT_NAME",
                format!(
                    "quotient name {} is reserved for Decl::Quot",
                    self.names.format_name(name.0)
                ),
            ));
        }
        if ni >= self.owned.by_name.len() {
            let target = self.names.len().max(ni + 1);
            self.owned.by_name.resize(target, u32::MAX);
        }
        if self.owned.by_name[ni] != u32::MAX {
            return Err(V2Error::invalid(
                "DUP_DECL",
                format!("duplicate declaration: {}", self.names.format_name(name.0)),
            ));
        }
        self.owned.by_name[ni] = encoded_id;
        Ok(())
    }

    fn check_decl_all(&self, decl_name: NameId, all: &[NameId]) -> R<()> {
        if all.is_empty() {
            return Err(V2Error::invalid(
                "INVALID_DECL_ALL",
                format!(
                    "declaration group 'all' must not be empty in {}",
                    self.names.format_name(decl_name.0)
                ),
            ));
        }
        let mut contains_self = false;
        if all.len() <= 16 {
            for (i, &member) in all.iter().enumerate() {
                if (member.0 as usize) >= self.names.len() {
                    return Err(V2Error::invalid(
                        "INVALID_NAME",
                        format!(
                            "group member NameId({}) out of bounds in {}",
                            member.0,
                            self.names.format_name(decl_name.0)
                        ),
                    ));
                }
                if member == decl_name {
                    contains_self = true;
                }
                if all[..i].contains(&member) {
                    return Err(V2Error::invalid(
                        "INVALID_DECL_ALL",
                        format!(
                            "duplicate member {} in declaration group 'all' of {}",
                            self.names.format_name(member.0),
                            self.names.format_name(decl_name.0)
                        ),
                    ));
                }
            }
        } else {
            let mut seen = FxHashSet::default();
            for &member in all {
                if (member.0 as usize) >= self.names.len() {
                    return Err(V2Error::invalid(
                        "INVALID_NAME",
                        format!(
                            "group member NameId({}) out of bounds in {}",
                            member.0,
                            self.names.format_name(decl_name.0)
                        ),
                    ));
                }
                if member == decl_name {
                    contains_self = true;
                }
                if !seen.insert(member) {
                    return Err(V2Error::invalid(
                        "INVALID_DECL_ALL",
                        format!(
                            "duplicate member {} in declaration group 'all' of {}",
                            self.names.format_name(member.0),
                            self.names.format_name(decl_name.0)
                        ),
                    ));
                }
            }
        }
        if !contains_self {
            return Err(V2Error::invalid(
                "INVALID_DECL_ALL",
                format!(
                    "declaration group 'all' must contain {} itself",
                    self.names.format_name(decl_name.0)
                ),
            ));
        }
        Ok(())
    }

    fn check_dup_level_params(&self, decl_name: NameId, params: &[NameId]) -> R<()> {
        for &lp in params {
            if (lp.0 as usize) >= self.names.len() {
                return Err(V2Error::invalid(
                    "INVALID_NAME",
                    format!(
                        "level parameter NameId({}) out of bounds in {}",
                        lp.0,
                        self.names.format_name(decl_name.0)
                    ),
                ));
            }
        }
        if params.len() <= 1 {
            return Ok(());
        }
        if params.len() <= 16 {
            for (i, &lp) in params.iter().enumerate() {
                if params[..i].contains(&lp) {
                    return Err(V2Error::invalid(
                        "DUP_LEVEL_PARAM",
                        format!(
                            "duplicate level parameter {} in {}",
                            self.names.format_name(lp.0),
                            self.names.format_name(decl_name.0)
                        ),
                    ));
                }
            }
        } else {
            let mut seen = FxHashSet::with_capacity_and_hasher(params.len(), Default::default());
            for &lp in params {
                if !seen.insert(lp) {
                    return Err(V2Error::invalid(
                        "DUP_LEVEL_PARAM",
                        format!(
                            "duplicate level parameter {} in {}",
                            self.names.format_name(lp.0),
                            self.names.format_name(decl_name.0)
                        ),
                    ));
                }
            }
        }
        Ok(())
    }

    #[inline]
    fn check_decl_root_expr(
        &mut self,
        decl_name: NameId,
        level_params: &[NameId],
        expr: ExprId,
    ) -> R<E> {
        let e = self.resolve_mdata(expr.0);
        let Some(&u) = self.uses.get(e as usize) else {
            return Err(V2Error::invalid(
                "INVALID_EXPR",
                format!(
                    "ExprId({}) out of bounds in {}",
                    expr.0,
                    self.names.format_name(decl_name.0)
                ),
            ));
        };
        let ml = self.max_loose[e as usize];
        if ml != 0 {
            if ml < u8::MAX {
                return Err(V2Error::invalid(
                    "LOOSE_BVAR",
                    format!(
                        "expression in {} contains loose BVar",
                        self.names.format_name(decl_name.0)
                    ),
                ));
            }
            // Saturated `max_loose == 255` (binder depth >= 255): defer exact check to
            // parallel `verify_pending_high_roots` (preserving declaration-order precedence).
            self.pending_high_roots
                .push((self.total_decls, decl_name, e));
        }
        if level_params.is_empty() && (u & OPEN_LEVELS) != 0 {
            return Err(V2Error::invalid(
                "UNDECLARED_LEVEL_PARAM",
                format!(
                    "expression in {} references undeclared universe parameter",
                    self.names.format_name(decl_name.0)
                ),
            ));
        }
        Ok(e)
    }

    #[inline]
    fn intern_name_list(&mut self, ns: &[NameId]) -> List {
        if ns.is_empty() {
            return 0;
        }
        if ns.len() == 1 {
            return self.owned.lists.intern(&[ns[0].0]);
        }
        self.lvl_buf.clear();
        for &n in ns {
            self.lvl_buf.push(n.0);
        }
        self.owned.lists.intern(&self.lvl_buf)
    }

    pub fn push_axiom(
        &mut self,
        name: NameId,
        level_params: &[NameId],
        ty: ExprId,
        is_unsafe: bool,
    ) {
        self.total_decls += 1;
        if self.first_validation_err.is_some()
            || self.owned.first_decline.is_some()
            || !self.check_decl_capacity()
        {
            return;
        }
        if self.names.is_decline_axiom(name) {
            match self.policy {
                CheckPolicy::StrictArena => {
                    self.owned.first_decline = Some(name);
                    return;
                }
                CheckPolicy::OleanLibrary => {
                    self.owned.trust_axioms += 1;
                }
            }
        }
        if is_unsafe {
            match self.policy {
                CheckPolicy::StrictArena => {
                    self.record_validation_err(V2Error::invalid(
                        "UNSAFE_AXIOM",
                        format!("unsafe axiom: {}", self.names.format_name(name.0)),
                    ));
                    return;
                }
                CheckPolicy::OleanLibrary => {
                    if let Err(err) = self.register_name(name, SKIPPED_UNSAFE, false) {
                        self.record_validation_err(err);
                    } else {
                        self.owned.unsafe_skipped += 1;
                        self.skipped_unsafe_axioms.push(name.0);
                    }
                    return;
                }
            }
        }
        let new_id = self.owned.decls.len() as u32;
        if let Err(err) = self.register_name(name, new_id, false) {
            self.record_validation_err(err);
            return;
        }
        if let Err(err) = self.check_dup_level_params(name, level_params) {
            self.record_validation_err(err);
            return;
        }
        let ty_src = match self.check_decl_root_expr(name, level_params, ty) {
            Ok(e) => e,
            Err(err) => {
                self.record_validation_err(err);
                return;
            }
        };
        let params = self.intern_name_list(level_params);
        let group_id = self.owned.groups.len() as u32;
        self.owned.decls.push(DeclEntry {
            name: name.0,
            params,
            ty: ty_src,
            kind: DeclKind::Axiom,
            group: group_id,
        });
        self.owned.groups.push(Group {
            first: new_id,
            end: new_id + 1,
        });
    }

    pub fn push_def(
        &mut self,
        name: NameId,
        level_params: &[NameId],
        ty: ExprId,
        val: ExprId,
        hints: ReducibilityHints,
        safety: DefinitionSafety,
    ) {
        self.push_def_with_all(name, level_params, ty, val, hints, safety, &[name]);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn push_def_with_all(
        &mut self,
        name: NameId,
        level_params: &[NameId],
        ty: ExprId,
        val: ExprId,
        hints: ReducibilityHints,
        safety: DefinitionSafety,
        all: &[NameId],
    ) {
        self.total_decls += 1;
        if self.first_validation_err.is_some()
            || self.owned.first_decline.is_some()
            || !self.check_decl_capacity()
        {
            return;
        }
        match (self.policy, safety) {
            (CheckPolicy::StrictArena, DefinitionSafety::Safe) => {}
            (CheckPolicy::StrictArena, DefinitionSafety::Unsafe | DefinitionSafety::Partial) => {
                self.record_validation_err(V2Error::invalid(
                    "UNSAFE_DEF",
                    format!(
                        "non-safe definition {} ({safety:?})",
                        self.names.format_name(name.0)
                    ),
                ));
                return;
            }
            (CheckPolicy::OleanLibrary, DefinitionSafety::Unsafe) => {
                if let Err(err) = self.register_name(name, SKIPPED_UNSAFE, false) {
                    self.record_validation_err(err);
                } else {
                    self.owned.unsafe_skipped += 1;
                }
                return;
            }
            (CheckPolicy::OleanLibrary, DefinitionSafety::Partial) => {
                let val_resolved = self.resolve_mdata(val.0);
                let is_compiler = self.names.is_last_seg_str(name, "_unsafe_rec")
                    || src_expr_mentions_const(
                        &self.owned.exprs,
                        &self.owned.lets,
                        val_resolved,
                        name.0,
                    );
                if is_compiler {
                    let pidx = self.owned.compiler_partials.len() as u32;
                    if pidx >= PARTIAL_BIT {
                        self.record_validation_err(V2Error::invalid(
                            "TOO_MANY_DECLS",
                            "compiler partial count exceeds 31-bit capacity",
                        ));
                        return;
                    }
                    if let Err(err) = self.register_name(name, PARTIAL_BIT | pidx, false) {
                        self.record_validation_err(err);
                        return;
                    }
                    if let Err(err) = self.check_dup_level_params(name, level_params) {
                        self.record_validation_err(err);
                        return;
                    }
                    let ty_src = match self.check_decl_root_expr(name, level_params, ty) {
                        Ok(e) => e,
                        Err(err) => {
                            self.record_validation_err(err);
                            return;
                        }
                    };
                    let val_src = match self.check_decl_root_expr(name, level_params, val) {
                        Ok(e) => e,
                        Err(err) => {
                            self.record_validation_err(err);
                            return;
                        }
                    };
                    let params = self.intern_name_list(level_params);
                    self.owned.compiler_partials.push(DeclEntry {
                        name: name.0,
                        params,
                        ty: ty_src,
                        kind: DeclKind::Opaque(val_src),
                        group: u32::MAX,
                    });
                    return;
                }
            }
            (CheckPolicy::OleanLibrary, DefinitionSafety::Safe) => {}
        }

        let new_id = self.owned.decls.len() as u32;
        if let Err(err) = self.register_name(name, new_id, false) {
            self.record_validation_err(err);
            return;
        }
        if let Err(err) = self.check_dup_level_params(name, level_params) {
            self.record_validation_err(err);
            return;
        }
        if let Err(err) = self.check_decl_all(name, all) {
            self.record_validation_err(err);
            return;
        }
        let ty_src = match self.check_decl_root_expr(name, level_params, ty) {
            Ok(e) => e,
            Err(err) => {
                self.record_validation_err(err);
                return;
            }
        };
        let val_src = match self.check_decl_root_expr(name, level_params, val) {
            Ok(e) => e,
            Err(err) => {
                self.record_validation_err(err);
                return;
            }
        };
        let params = self.intern_name_list(level_params);
        let kind = if safety == DefinitionSafety::Partial {
            DeclKind::Opaque(val_src)
        } else {
            let height = match hints {
                ReducibilityHints::Opaque => 0,
                ReducibilityHints::Abbrev => u32::MAX,
                ReducibilityHints::Regular(h) => h,
            };
            let fast = classify_def_fast(&self.owned.exprs, &self.uses, val_src);
            DeclKind::Def {
                rhs: val_src,
                height,
                fast,
            }
        };
        let group_id = self.owned.groups.len() as u32;
        self.owned.decls.push(DeclEntry {
            name: name.0,
            params,
            ty: ty_src,
            kind,
            group: group_id,
        });
        self.owned.groups.push(Group {
            first: new_id,
            end: new_id + 1,
        });
    }

    pub fn push_thm(&mut self, name: NameId, level_params: &[NameId], ty: ExprId, val: ExprId) {
        self.push_thm_with_all(name, level_params, ty, val, &[name]);
    }

    pub fn push_thm_with_all(
        &mut self,
        name: NameId,
        level_params: &[NameId],
        ty: ExprId,
        val: ExprId,
        all: &[NameId],
    ) {
        self.total_decls += 1;
        if self.first_validation_err.is_some()
            || self.owned.first_decline.is_some()
            || !self.check_decl_capacity()
        {
            return;
        }
        let new_id = self.owned.decls.len() as u32;
        if let Err(err) = self.register_name(name, new_id, false) {
            self.record_validation_err(err);
            return;
        }
        if let Err(err) = self.check_dup_level_params(name, level_params) {
            self.record_validation_err(err);
            return;
        }
        if let Err(err) = self.check_decl_all(name, all) {
            self.record_validation_err(err);
            return;
        }
        let ty_src = match self.check_decl_root_expr(name, level_params, ty) {
            Ok(e) => e,
            Err(err) => {
                self.record_validation_err(err);
                return;
            }
        };
        let val_src = match self.check_decl_root_expr(name, level_params, val) {
            Ok(e) => e,
            Err(err) => {
                self.record_validation_err(err);
                return;
            }
        };
        let params = self.intern_name_list(level_params);
        let group_id = self.owned.groups.len() as u32;
        self.owned.decls.push(DeclEntry {
            name: name.0,
            params,
            ty: ty_src,
            kind: DeclKind::Thm(val_src),
            group: group_id,
        });
        self.owned.groups.push(Group {
            first: new_id,
            end: new_id + 1,
        });
    }

    pub fn push_opaque(
        &mut self,
        name: NameId,
        level_params: &[NameId],
        ty: ExprId,
        val: ExprId,
        is_unsafe: bool,
    ) {
        self.push_opaque_with_all(name, level_params, ty, val, is_unsafe, &[name]);
    }

    pub fn push_opaque_with_all(
        &mut self,
        name: NameId,
        level_params: &[NameId],
        ty: ExprId,
        val: ExprId,
        is_unsafe: bool,
        all: &[NameId],
    ) {
        self.total_decls += 1;
        if self.first_validation_err.is_some()
            || self.owned.first_decline.is_some()
            || !self.check_decl_capacity()
        {
            return;
        }
        if is_unsafe {
            match self.policy {
                CheckPolicy::StrictArena => {
                    self.record_validation_err(V2Error::invalid(
                        "UNSAFE_OPAQUE",
                        format!("unsafe opaque: {}", self.names.format_name(name.0)),
                    ));
                    return;
                }
                CheckPolicy::OleanLibrary => {
                    if let Err(err) = self.register_name(name, SKIPPED_UNSAFE, false) {
                        self.record_validation_err(err);
                    } else {
                        self.owned.unsafe_skipped += 1;
                    }
                    return;
                }
            }
        }
        let new_id = self.owned.decls.len() as u32;
        if let Err(err) = self.register_name(name, new_id, false) {
            self.record_validation_err(err);
            return;
        }
        if let Err(err) = self.check_dup_level_params(name, level_params) {
            self.record_validation_err(err);
            return;
        }
        if let Err(err) = self.check_decl_all(name, all) {
            self.record_validation_err(err);
            return;
        }
        let ty_src = match self.check_decl_root_expr(name, level_params, ty) {
            Ok(e) => e,
            Err(err) => {
                self.record_validation_err(err);
                return;
            }
        };
        let val_src = match self.check_decl_root_expr(name, level_params, val) {
            Ok(e) => e,
            Err(err) => {
                self.record_validation_err(err);
                return;
            }
        };
        let params = self.intern_name_list(level_params);
        let group_id = self.owned.groups.len() as u32;
        self.owned.decls.push(DeclEntry {
            name: name.0,
            params,
            ty: ty_src,
            kind: DeclKind::Opaque(val_src),
            group: group_id,
        });
        self.owned.groups.push(Group {
            first: new_id,
            end: new_id + 1,
        });
    }

    pub fn push_quot(&mut self, name: NameId, level_params: &[NameId], ty: ExprId, kind: QuotKind) {
        self.total_decls += 1;
        if self.first_validation_err.is_some()
            || self.owned.first_decline.is_some()
            || !self.check_decl_capacity()
        {
            return;
        }
        let new_id = self.owned.decls.len() as u32;
        if let Err(err) = self.register_name(name, new_id, true) {
            self.record_validation_err(err);
            return;
        }
        if let Err(err) = self.check_dup_level_params(name, level_params) {
            self.record_validation_err(err);
            return;
        }
        let ty_src = match self.check_decl_root_expr(name, level_params, ty) {
            Ok(e) => e,
            Err(err) => {
                self.record_validation_err(err);
                return;
            }
        };
        let params = self.intern_name_list(level_params);
        let group_id = self.owned.groups.len() as u32;
        self.owned.decls.push(DeclEntry {
            name: name.0,
            params,
            ty: ty_src,
            kind: DeclKind::Quot(kind),
            group: group_id,
        });
        self.owned.groups.push(Group {
            first: new_id,
            end: new_id + 1,
        });
    }

    pub fn push_inductive_block(
        &mut self,
        types: Vec<InductiveInfo>,
        ctors: Vec<ConstructorInfo>,
        recs: Vec<RecursorInfo>,
    ) {
        let block_len = types.len() + ctors.len() + recs.len();
        self.total_decls = self.total_decls.saturating_add(block_len);
        if types.is_empty() {
            if self.invalid_ind_block_err.is_none() {
                self.invalid_ind_block_err = Some(V2Error::invalid(
                    "INVALID_IND_BLOCK_SPAN",
                    "malformed, overlapping, or unsorted inductive block span",
                ));
            }
            return;
        }
        if self.first_validation_err.is_some()
            || self.owned.first_decline.is_some()
            || !self.check_decl_capacity()
        {
            return;
        }

        let first_unsafe = types
            .iter()
            .find(|t| t.is_unsafe)
            .map(|t| t.name)
            .or_else(|| ctors.iter().find(|c| c.is_unsafe).map(|c| c.name))
            .or_else(|| recs.iter().find(|r| r.is_unsafe).map(|r| r.name));
        if let Some(uname) = first_unsafe {
            match self.policy {
                CheckPolicy::StrictArena => {
                    self.record_validation_err(V2Error::invalid(
                        "UNSAFE_IND",
                        format!(
                            "unsafe inductive declaration: {}",
                            self.names.format_name(uname.0)
                        ),
                    ));
                    return;
                }
                CheckPolicy::OleanLibrary => {
                    for t in &types {
                        if let Err(err) = self.register_name(t.name, SKIPPED_UNSAFE, false) {
                            self.record_validation_err(err);
                            return;
                        }
                    }
                    for c in &ctors {
                        if let Err(err) = self.register_name(c.name, SKIPPED_UNSAFE, false) {
                            self.record_validation_err(err);
                            return;
                        }
                    }
                    for r in &recs {
                        if let Err(err) = self.register_name(r.name, SKIPPED_UNSAFE, false) {
                            self.record_validation_err(err);
                            return;
                        }
                    }
                    self.owned.unsafe_skipped += block_len;
                    return;
                }
            }
        }

        let group_id = self.owned.groups.len() as u32;
        let group_first = self.owned.decls.len() as u32;

        for info in types {
            let new_id = self.owned.decls.len() as u32;
            if let Err(err) = self.register_name(info.name, new_id, false) {
                self.record_validation_err(err);
                return;
            }
            if let Err(err) = self.check_dup_level_params(info.name, &info.level_params) {
                self.record_validation_err(err);
                return;
            }
            let ty = match self.check_decl_root_expr(info.name, &info.level_params, info.ty) {
                Ok(e) => e,
                Err(err) => {
                    self.record_validation_err(err);
                    return;
                }
            };
            let params = self.intern_name_list(&info.level_params);
            let ind_id = self.owned.inds.len() as u32;
            let (returns_prop, returns_type) = info
                .num_params
                .checked_add(info.num_indices)
                .map_or((false, false), |n| {
                    classify_ind_sort(&self.owned.exprs, &self.levels, ty, n)
                });
            self.owned.inds.push(IndEntry {
                params: info.num_params,
                indices: info.num_indices,
                nested: info.num_nested,
                rec: info.is_rec,
                reflexive: info.is_reflexive,
                returns_prop,
                returns_type,
                ctors: info.ctors.iter().map(|c| c.0).collect(),
                all: info.all.iter().map(|a| a.0).collect(),
            });
            self.owned.decls.push(DeclEntry {
                name: info.name.0,
                params,
                ty,
                kind: DeclKind::Ind(ind_id),
                group: group_id,
            });
        }

        for info in ctors {
            let new_id = self.owned.decls.len() as u32;
            if let Err(err) = self.register_name(info.name, new_id, false) {
                self.record_validation_err(err);
                return;
            }
            if let Err(err) = self.check_dup_level_params(info.name, &info.level_params) {
                self.record_validation_err(err);
                return;
            }
            let ty = match self.check_decl_root_expr(info.name, &info.level_params, info.ty) {
                Ok(e) => e,
                Err(err) => {
                    self.record_validation_err(err);
                    return;
                }
            };
            let params = self.intern_name_list(&info.level_params);
            let ctor_id = self.owned.ctors.len() as u32;
            self.owned.ctors.push(CtorEntry {
                induct: info.indep_ind.0,
                idx: info.cidx,
                params: info.num_params,
                fields: info.num_fields,
            });
            self.owned.decls.push(DeclEntry {
                name: info.name.0,
                params,
                ty,
                kind: DeclKind::Ctor(ctor_id),
                group: group_id,
            });
        }

        for info in recs {
            let new_id = self.owned.decls.len() as u32;
            if let Err(err) = self.register_name(info.name, new_id, false) {
                self.record_validation_err(err);
                return;
            }
            if let Err(err) = self.check_dup_level_params(info.name, &info.level_params) {
                self.record_validation_err(err);
                return;
            }
            let ty = match self.check_decl_root_expr(info.name, &info.level_params, info.ty) {
                Ok(e) => e,
                Err(err) => {
                    self.record_validation_err(err);
                    return;
                }
            };
            let params = self.intern_name_list(&info.level_params);
            let n_prefix = info
                .num_params
                .saturating_add(info.num_motives)
                .saturating_add(info.num_minors);
            let mut rules = Vec::with_capacity(info.rules.len());
            for rule in info.rules.iter() {
                let rhs = match self.check_decl_root_expr(info.name, &info.level_params, rule.rhs) {
                    Ok(e) => e,
                    Err(err) => {
                        self.record_validation_err(err);
                        return;
                    }
                };
                let (simple_minor, rec_field) = detect_rec_rule_shape(
                    &self.owned.exprs,
                    &self.owned.lists,
                    &self.levels,
                    info.name.0,
                    &info.level_params,
                    info.num_indices,
                    rhs,
                    n_prefix,
                    rule.nfields,
                );
                rules.push(RecRuleEntry {
                    ctor: rule.ctor.0,
                    fields: rule.nfields,
                    rhs,
                    simple_minor,
                    rec_field,
                });
            }
            let rec_id = self.owned.recs.len() as u32;
            self.owned.recs.push(RecEntry {
                name: info.name.0,
                params: info.num_params,
                indices: info.num_indices,
                motives: info.num_motives,
                minors: info.num_minors,
                k: info.k,
                rules: rules.into_boxed_slice(),
                all: info.all.iter().map(|a| a.0).collect(),
            });
            self.owned.decls.push(DeclEntry {
                name: info.name.0,
                params,
                ty,
                kind: DeclKind::Rec(rec_id),
                group: group_id,
            });
        }

        let group_end = self.owned.decls.len() as u32;
        self.owned.groups.push(Group {
            first: group_first,
            end: group_end,
        });
        self.owned.inductive_block_count += 1;
    }

    pub fn finish(mut self) -> DirectProgram {
        // Drop parse-only intern tables & scratch before freezing / checking.
        self.level_index.drop_storage();
        self.level_has_param = Vec::new();
        self.max_loose = Vec::new();
        self.mdata_alias = FxHashMap::default();
        self.lvl_buf = Vec::new();

        // Only shrink tables when preallocation partially failed or actual parsed length is
        // vastly smaller than reserved capacity (e.g. adversarial whitespace-heavy or inflated
        // size_hint inputs). Checking each buffer independently avoids duplicate 2x realloc
        // copies on close-fit large corpora while still reclaiming every over-reserved table
        // (including `groups`, `uses`, `names`, `decls`, `by_name`, and `levels`).
        let shrink_exprs = self.prealloc_failed
            || self.owned.exprs.capacity() > self.owned.exprs.len().saturating_mul(4).max(4_096);
        let shrink_uses = self.prealloc_failed
            || self.uses.capacity() > self.uses.len().saturating_mul(4).max(4_096);
        let shrink_names = self.prealloc_failed || self.names.has_excess_capacity();
        let shrink_decls = self.prealloc_failed
            || self.owned.decls.capacity() > self.owned.decls.len().saturating_mul(4).max(4_096);
        let shrink_groups = self.prealloc_failed
            || self.owned.groups.capacity() > self.owned.groups.len().saturating_mul(4).max(4_096);
        let shrink_levels = self.prealloc_failed
            || self.levels.capacity() > self.levels.len().saturating_mul(4).max(4_096);

        let (well_known, type_anns) = self.names.finalize(&self.owned.decls, shrink_names);

        // Ensure `by_name` covers every interned name ID so `ProgramView::get` stays dense.
        let target_names = self.names.len().max(1);
        if self.owned.by_name.len() < target_names {
            self.owned.by_name.resize(target_names, u32::MAX);
        }
        self.owned.rebuild_name_flags();
        let shrink_by_name = self.prealloc_failed
            || self.owned.by_name.capacity()
                > self.owned.by_name.len().saturating_mul(4).max(4_096);

        self.owned.synced_exprs = self.owned.exprs.len();
        self.owned.synced_decls = self.total_decls;
        self.owned.synced_blocks = self.owned.inductive_block_count;
        self.owned.cached_well_known = well_known;
        self.owned.cached_type_anns = type_anns;
        self.owned.cached_wk_names_len = self.names.len();
        self.owned.freeze();

        if shrink_exprs {
            self.owned.exprs.shrink_to_fit();
        }
        if shrink_uses {
            self.uses.shrink_to_fit();
        }
        if shrink_decls {
            self.owned.decls.shrink_to_fit();
        }
        if shrink_groups {
            self.owned.groups.shrink_to_fit();
        }
        if shrink_by_name {
            self.owned.by_name.shrink_to_fit();
        }
        if shrink_levels {
            self.levels.shrink_to_fit();
        }

        let cold = DirectCold {
            names: self.names,
            levels: self.levels,
            bignats: self.bignats,
            strings: self.strings,
            well_known,
            type_anns,
        };
        DirectProgram {
            owned: self.owned,
            uses: self.uses,
            cold,
            policy: self.policy,
            total_decls: self.total_decls,
            invalid_ind_block_err: self.invalid_ind_block_err,
            first_validation_err: self.first_validation_err,
            pending_high_roots: self.pending_high_roots,
            skipped_unsafe_axioms: self.skipped_unsafe_axioms,
            format_version: self.format_version,
        }
    }
}

/// Verify a `DirectProgram` decoded straight from NDJSON without `GlobalArena`.
pub fn check_direct_program(
    program: &DirectProgram,
    config: CheckConfig,
) -> (KernelOutcome, CheckStats) {
    let mut stats = CheckStats {
        total_decls: program.total_decls,
        ..CheckStats::default()
    };
    if program.policy != config.policy {
        return (
            KernelOutcome::Declined(format!(
                "DirectProgram policy mismatch: built with {:?}, checked with {:?}",
                program.policy, config.policy
            )),
            stats,
        );
    }
    let setup_start = Timer::now();
    if let Some(err) = &program.invalid_ind_block_err {
        stats.dag_time = setup_start.elapsed();
        return (err.clone().into_outcome(), stats);
    }

    let workers = resolve_threads(config.num_threads);
    let max_seq = program
        .first_validation_err
        .as_ref()
        .map_or(usize::MAX, |(seq, _)| *seq);
    if let Some((_, err)) = verify_pending_high_roots(program, max_seq, workers) {
        stats.dag_time = setup_start.elapsed();
        return (err.into_outcome(), stats);
    }
    if let Some((_, err)) = &program.first_validation_err {
        stats.dag_time = setup_start.elapsed();
        return (err.clone().into_outcome(), stats);
    }

    let view = program.view();
    stats.unsafe_skipped = view.unsafe_skipped;
    stats.trust_axioms = view.trust_axioms;
    stats.inductive_blocks = view.inductive_block_count;
    stats.dag_time = setup_start.elapsed();

    let check_start = Timer::now();
    let prim = Primitives::new(&view);
    let naturals = SharedNaturals::default();

    let checked_res: R<usize> = run_program_phases(&view, &prim, &naturals, workers);

    stats.check_time = check_start.elapsed();
    match checked_res {
        Ok(checked) => {
            stats.safe_checked = checked;
            if let Some(decline_name) = view.first_decline {
                return (
                    KernelOutcome::Declined(format!(
                        "unsupported compiler axiom: {}",
                        view.display_name(decline_name.0)
                    )),
                    stats,
                );
            }
            (KernelOutcome::Accepted, stats)
        }
        Err(e) => (e.into_outcome(), stats),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(all(feature = "native-io", panic = "unwind"))]
    #[test]
    fn direct_high_root_worker_panic_propagates_via_resume_unwind() {
        let res = std::panic::catch_unwind(|| {
            std::thread::scope(|scope| {
                let h1 = scope.spawn(|| Some((42usize, NameId::ANONYMOUS)));
                let h2 = scope.spawn(|| -> Option<(usize, NameId)> {
                    panic!("simulated high-root soundness shard panic");
                });
                let h3 = scope.spawn(|| None);
                join_high_root_workers(vec![h1, h2, h3])
            })
        });
        assert!(
            res.is_err(),
            "join_high_root_workers MUST propagate worker panics instead of swallowing them as None"
        );
    }

    #[test]
    fn direct_builder_inflated_hint_and_partial_prealloc_shrink_all_tables() {
        // 1. Inflated input hint (64 MiB) for a tiny 1-expr program must shrink ALL tables,
        // including `groups`, `uses`, `names`, `decls`, `by_name`, and `levels`.
        let mut b =
            DirectProgramBuilder::with_input_len(64 * 1024 * 1024, CheckPolicy::StrictArena);
        let n = b.intern_name_str(NameId::ANONYMOUS, "A").unwrap();
        let prop = b.push_sort(LevelId::ZERO).unwrap();
        b.push_axiom(n, &[], prop, false);
        let prog = b.finish();
        assert!(
            prog.owned.exprs.capacity() <= 1024,
            "exprs capacity not shrunk: {}",
            prog.owned.exprs.capacity()
        );
        assert!(
            prog.uses.capacity() <= 1024,
            "uses capacity not shrunk: {}",
            prog.uses.capacity()
        );
        assert!(
            prog.cold.names.nodes.capacity() <= 1024,
            "names.nodes capacity not shrunk: {}",
            prog.cold.names.nodes.capacity()
        );
        assert!(
            prog.cold.names.bytes.capacity() <= 1024,
            "names.bytes capacity not shrunk: {}",
            prog.cold.names.bytes.capacity()
        );
        assert!(
            prog.owned.decls.capacity() <= 1024,
            "decls capacity not shrunk: {}",
            prog.owned.decls.capacity()
        );
        assert!(
            prog.owned.groups.capacity() <= 1024,
            "groups capacity not shrunk: {}",
            prog.owned.groups.capacity()
        );
        assert!(
            prog.owned.by_name.capacity() <= 1024,
            "by_name capacity not shrunk: {}",
            prog.owned.by_name.capacity()
        );
        assert!(
            prog.cold.levels.capacity() <= 1024,
            "levels capacity not shrunk: {}",
            prog.cold.levels.capacity()
        );

        // 2. Even if `exprs` is small/not over-reserved while `groups` / `uses` / `names`
        // were over-reserved (simulating partial preallocation failure), `finish()` must
        // still shrink every over-reserved table.
        let mut b2 = DirectProgramBuilder::with_input_len(0, CheckPolicy::StrictArena);
        b2.uses.reserve(16_384);
        b2.owned.groups.reserve(16_384);
        b2.owned.decls.reserve(16_384);
        b2.owned.by_name.reserve(16_384);
        b2.names.nodes.reserve(16_384);
        b2.names.bytes.reserve(65_536);
        let n2 = b2.intern_name_str(NameId::ANONYMOUS, "B").unwrap();
        let prop2 = b2.push_sort(LevelId::ZERO).unwrap();
        b2.push_axiom(n2, &[], prop2, false);
        let prog2 = b2.finish();
        assert!(prog2.uses.capacity() <= 1024);
        assert!(prog2.owned.groups.capacity() <= 1024);
        assert!(prog2.owned.decls.capacity() <= 1024);
        assert!(prog2.owned.by_name.capacity() <= 1024);
        assert!(prog2.cold.names.nodes.capacity() <= 1024);
        assert!(prog2.cold.names.bytes.capacity() <= 1024);
    }

    #[test]
    fn direct_builder_public_api_rejects_forged_and_oob_ids_without_panic() {
        let mut b = DirectProgramBuilder::with_input_len(0, CheckPolicy::StrictArena);
        let valid_name = b.intern_name_str(NameId::ANONYMOUS, "A").unwrap();
        let valid_expr = b.push_sort(LevelId::ZERO).unwrap();

        // 1. Forged 28-bit aliasing NameId (`1 << 28` masks to 0 = ANONYMOUS in SrcExpr!)
        let alias_name = NameId(1 << 28);
        let err_const = b
            .push_const(alias_name, &[])
            .expect_err("28-bit aliasing NameId must be rejected by push_const");
        assert_eq!(err_const.code, "INVALID_NAME");

        // 2. OOB NameId in intern_name_str / intern_name_num / intern_level(Param) / push_proj
        assert_eq!(
            b.intern_name_str(NameId(99), "x").unwrap_err().code,
            "INVALID_NAME"
        );
        assert_eq!(
            b.intern_name_num(NameId(99), 1).unwrap_err().code,
            "INVALID_NAME"
        );
        assert_eq!(
            b.intern_level(LevelNode::Param(NameId(99)))
                .unwrap_err()
                .code,
            "INVALID_NAME"
        );
        assert_eq!(
            b.push_proj(NameId(99), 0, valid_expr).unwrap_err().code,
            "INVALID_NAME"
        );

        // 3. OOB LevelId in intern_level / push_sort / push_const (even after a Param level)
        let u_param = b.intern_level(LevelNode::Param(valid_name)).unwrap();
        assert_eq!(
            b.intern_level(LevelNode::Succ(LevelId(99)))
                .unwrap_err()
                .code,
            "INVALID_LEVEL"
        );
        assert_eq!(
            b.intern_level(LevelNode::Max(LevelId::ZERO, LevelId(99)))
                .unwrap_err()
                .code,
            "INVALID_LEVEL"
        );
        assert_eq!(b.push_sort(LevelId(99)).unwrap_err().code, "INVALID_LEVEL");
        assert_eq!(
            b.push_const(valid_name, &[u_param, LevelId(99)])
                .unwrap_err()
                .code,
            "INVALID_LEVEL"
        );

        // 4. OOB ExprId in push_app_fast / push_app / push_lam / push_forall / push_let / push_proj / push_mdata
        assert_eq!(b.push_app_fast(0, 99), None);
        assert_eq!(b.push_app_fast(99, 0), None);
        assert_eq!(
            b.push_app(valid_expr, ExprId(99)).unwrap_err().code,
            "INVALID_EXPR"
        );
        assert_eq!(
            b.push_lam(valid_expr, ExprId(99)).unwrap_err().code,
            "INVALID_EXPR"
        );
        assert_eq!(
            b.push_forall(ExprId(99), valid_expr).unwrap_err().code,
            "INVALID_EXPR"
        );
        assert_eq!(
            b.push_let(valid_expr, valid_expr, ExprId(99))
                .unwrap_err()
                .code,
            "INVALID_EXPR"
        );
        assert_eq!(
            b.push_proj(valid_name, 0, ExprId(99)).unwrap_err().code,
            "INVALID_EXPR"
        );
        assert_eq!(b.push_mdata(ExprId(99)).unwrap_err().code, "INVALID_EXPR");

        // 5. Huge forged NameId in push_axiom must NOT allocate 16 GiB in by_name; must reject cleanly.
        b.push_axiom(NameId(u32::MAX - 1), &[], valid_expr, false);
        let prog = b.finish();
        let (outcome, _) = check_direct_program(&prog, CheckConfig::default());
        assert!(
            matches!(outcome, KernelOutcome::Rejected(ref e) if e.code == "INVALID_NAME"),
            "expected INVALID_NAME for forged decl NameId, got {outcome:?}"
        );
    }

    #[test]
    fn direct_fast_push_and_max_loose_parity_low_and_high_use() {
        let mut fast = DirectProgramBuilder::with_input_len(0, CheckPolicy::StrictArena);
        let mut slow = DirectProgramBuilder::with_input_len(0, CheckPolicy::StrictArena);
        for b in [&mut fast, &mut slow] {
            let n_u = b.intern_name_str(NameId::ANONYMOUS, "u").unwrap();
            let n_f = b.intern_name_str(NameId::ANONYMOUS, "f").unwrap();
            let l_u = b.intern_level(LevelNode::Param(n_u)).unwrap();
            let l_1 = b.intern_level(LevelNode::Succ(LevelId::ZERO)).unwrap();
            assert_eq!(n_f.0, 2);
            assert_eq!(l_u.0, 1);
            assert_eq!(l_1.0, 2);
        }

        // Push identical leaf expressions on both builders.
        let mut ids_fast = Vec::new();
        let mut ids_slow = Vec::new();
        for idx in [0u32, 1, 7, 13, 14, 25, 260] {
            ids_fast.push(fast.push_bvar(idx).unwrap().0);
            ids_slow.push(slow.push_bvar(idx).unwrap().0);
        }
        // Zero-level & 1-level constants (closed and open-level).
        let c0_f = fast.push_const_0_fast(2).unwrap();
        let c0_s = slow.push_const(NameId(2), &[]).unwrap().0;
        assert_eq!(c0_f, c0_s);
        let c1_open_f = fast.push_const_1_fast(2, 1).unwrap();
        let c1_open_s = slow.push_const(NameId(2), &[LevelId(1)]).unwrap().0;
        assert_eq!(c1_open_f, c1_open_s);
        let c1_closed_f = fast.push_const_1_fast(2, 2).unwrap();
        let c1_closed_s = slow.push_const(NameId(2), &[LevelId(2)]).unwrap().0;
        assert_eq!(c1_closed_f, c1_closed_s);

        // App / Lam / Forall combining low-use (<14) and high-use (>=14, saturated 255) children.
        for &(a, b) in &[
            (ids_fast[0], ids_fast[3]), // BVar(0), BVar(13) -> !HIGH_USE
            (ids_fast[3], ids_fast[4]), // BVar(13), BVar(14) -> HIGH_USE
            (ids_fast[1], ids_fast[5]), // BVar(1), BVar(25) -> HIGH_USE
            (ids_fast[2], ids_fast[6]), // BVar(7), BVar(260) -> saturated 255
            (c0_f, c1_open_f),          // closed + open levels
        ] {
            let af = fast.push_app_fast(a, b).unwrap();
            let as_ = slow.push_app(ExprId(a), ExprId(b)).unwrap().0;
            assert_eq!(af, as_);
            let lf = fast.push_lam_fast(a, af).unwrap();
            let ls = slow.push_lam(ExprId(a), ExprId(as_)).unwrap().0;
            assert_eq!(lf, ls);
            let pf = fast.push_forall_fast(b, lf).unwrap();
            let ps = slow.push_forall(ExprId(b), ExprId(ls)).unwrap().0;
            assert_eq!(pf, ps);
        }

        // OOB name/level on fast paths must cleanly return None without mutating state.
        assert_eq!(fast.push_const_0_fast(999), None);
        assert_eq!(fast.push_const_1_fast(2, 999), None);
        assert_eq!(fast.push_lam_fast(999, 0), None);
        assert_eq!(fast.push_forall_fast(0, 999), None);

        assert_eq!(fast.owned.exprs, slow.owned.exprs);
        assert_eq!(fast.uses, slow.uses);
        assert_eq!(fast.max_loose, slow.max_loose);
    }

    #[test]
    fn issue391_p1_p2_direct_collect_axioms_includes_unsafe_and_audit_extract_fails_closed() {
        // 1. OleanLibrary mode must still report skipped `unsafe axiom`s in `collect_axioms()`,
        //    and MUST NOT misreport `unsafe opaque` or `unsafe def` as axioms.
        let mut b = DirectProgramBuilder::with_input_len(0, CheckPolicy::OleanLibrary);
        let n_sorry = b.intern_name_str(NameId::ANONYMOUS, "sorryAx").unwrap();
        let n_p = b.intern_name_str(NameId::ANONYMOUS, "P").unwrap();
        let n_uop = b.intern_name_str(NameId::ANONYMOUS, "UnsafeOp").unwrap();
        let n_udef = b.intern_name_str(NameId::ANONYMOUS, "UnsafeDef").unwrap();
        let prop = b.push_sort(LevelId::ZERO).unwrap();
        b.push_axiom(n_p, &[], prop, false);
        b.push_axiom(n_sorry, &[], prop, true);
        b.push_opaque(n_uop, &[], prop, prop, true);
        b.push_def(
            n_udef,
            &[],
            prop,
            prop,
            crate::types::ReducibilityHints::Opaque,
            crate::types::DefinitionSafety::Unsafe,
        );
        let prog = b.finish();
        assert_eq!(
            prog.collect_axioms(),
            vec!["P".to_string(), "sorryAx".to_string()]
        );

        // 2. Deferred validation error must cause `extract_builtins_audit_arena` to fail closed.
        let mut bad = DirectProgramBuilder::with_input_len(0, CheckPolicy::StrictArena);
        let n_bad = bad.intern_name_str(NameId::ANONYMOUS, "BadUnsafe").unwrap();
        let prop2 = bad.push_sort(LevelId::ZERO).unwrap();
        bad.push_axiom(n_bad, &[], prop2, true); // records UNSAFE_AXIOM deferred error
        let bad_prog = bad.finish();
        let err = bad_prog
            .extract_builtins_audit_arena(&[&["Nat"]])
            .expect_err(
                "deferred validation error must fail closed in extract_builtins_audit_arena",
            );
        assert_eq!(err.code, "UNSAFE_AXIOM");

        // 3. Deferred decline axiom must also fail closed in `extract_builtins_audit_arena`.
        let mut dec = DirectProgramBuilder::with_input_len(0, CheckPolicy::StrictArena);
        let n_lean = dec.intern_name_str(NameId::ANONYMOUS, "Lean").unwrap();
        let n_tc = dec.intern_name_str(n_lean, "trustCompiler").unwrap();
        let prop3 = dec.push_sort(LevelId::ZERO).unwrap();
        dec.push_axiom(n_tc, &[], prop3, false);
        let dec_prog = dec.finish();
        let err_dec = dec_prog
            .extract_builtins_audit_arena(&[&["Nat"]])
            .expect_err("deferred decline axiom must fail closed in extract_builtins_audit_arena");
        assert_eq!(err_dec.code, "DECLINED");
    }
}
