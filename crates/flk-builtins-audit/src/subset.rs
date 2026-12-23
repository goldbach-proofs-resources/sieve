//! Watched primitive tables, zero-copy `AuditDeclIndex`, `LevelPool`, incremental
//! `BuiltinsPinWatchlist`, and arena subset helpers.

use rustc_hash::{FxHashMap, FxHashSet};

use flk_ir::arena::intern::GlobalArena;
use flk_ir::types::{
    Decl, DeclId, ExprId, ExprTag, KernelError, LevelId, LevelNode, NameId, NameNode,
};
use flk_kernel::audit_support::{format_name, AuditDecl, AuditProgramView, AuditSlot, Levels, U};

use crate::pin_err;

pub(crate) fn name_to_string(arena: &GlobalArena, name: NameId) -> String {
    format_name(arena, name)
}

pub(crate) fn name_matches_str_path(arena: &GlobalArena, name: NameId, path: &[&str]) -> bool {
    let mut cur = name;
    for seg in path.iter().rev() {
        let Some(node) = arena.names.get(cur.0 as usize) else {
            return false;
        };
        match node {
            NameNode::Str { parent, s } if s.as_ref() == *seg => cur = *parent,
            NameNode::Anonymous | NameNode::Str { .. } | NameNode::Num { .. } => return false,
        }
    }
    matches!(arena.names.get(cur.0 as usize), Some(NameNode::Anonymous))
}

/// Lightweight level evaluator backed directly by `flk_kernel::level::Levels` over a slice.
pub(crate) struct LevelPool<'a> {
    level_nodes: &'a [LevelNode],
    pub(crate) levels: Levels,
}

impl<'a> LevelPool<'a> {
    pub(crate) fn new(level_nodes: &'a [LevelNode]) -> Self {
        Self {
            level_nodes,
            levels: Levels::new(),
        }
    }

    pub(crate) fn eval_level(&mut self, l: LevelId) -> Option<U> {
        let mut stack: Vec<(LevelId, bool)> = vec![(l, false)];
        let mut vals: FxHashMap<LevelId, U> = FxHashMap::default();
        while let Some((cur, done)) = stack.pop() {
            if vals.contains_key(&cur) {
                continue;
            }
            let node = *self.level_nodes.get(cur.0 as usize)?;
            if !done {
                match node {
                    LevelNode::Zero => {
                        vals.insert(cur, 0);
                    }
                    LevelNode::Param(n) => {
                        let u = self.levels.param(n.0);
                        vals.insert(cur, u);
                    }
                    LevelNode::Succ(a) => {
                        stack.push((cur, true));
                        stack.push((a, false));
                    }
                    LevelNode::Max(a, b) | LevelNode::IMax(a, b) => {
                        stack.push((cur, true));
                        stack.push((b, false));
                        stack.push((a, false));
                    }
                }
            } else {
                let u = match node {
                    LevelNode::Succ(a) => self.levels.succ(vals[&a]),
                    LevelNode::Max(a, b) => self.levels.max(vals[&a], vals[&b]),
                    LevelNode::IMax(a, b) => self.levels.imax(vals[&a], vals[&b]),
                    LevelNode::Zero | LevelNode::Param(_) => unreachable!(),
                };
                vals.insert(cur, u);
            }
        }
        vals.get(&l).copied()
    }
}

/// Full static set of canonical built-in and structural-companion paths indexed in a single pass
/// and monitored by `BuiltinsPinWatchlist`.
pub(crate) const WATCHED_STATIC_PATHS: &[&[&str]] = &[
    &["Nat"],
    &["Nat", "zero"],
    &["Nat", "succ"],
    &["Nat", "rec"],
    &["Nat", "pred"],
    &["Nat", "add"],
    &["Nat", "sub"],
    &["Nat", "mul"],
    &["Nat", "pow"],
    &["Nat", "gcd"],
    &["Nat", "mod"],
    &["Nat", "modCore"],
    &["Nat", "modCore", "go"],
    &["Nat", "div"],
    &["Nat", "div", "go"],
    &["Nat", "beq"],
    &["Nat", "ble"],
    &["Nat", "bitwise"],
    &["Nat", "land"],
    &["Nat", "lor"],
    &["Nat", "xor"],
    &["Nat", "shiftLeft"],
    &["Nat", "shiftRight"],
    &["Nat", "le"],
    &["Nat", "le", "refl"],
    &["Nat", "le", "step"],
    &["Nat", "lt"],
    &["Nat", "decEq"],
    &["Nat", "decLe"],
    &["Nat", "decLt"],
    &["Bool"],
    &["Bool", "false"],
    &["Bool", "true"],
    &["Bool", "rec"],
    &["Bool", "and"],
    &["Bool", "or"],
    &["Bool", "bne"],
    &["Or"],
    &["Or", "inl"],
    &["Or", "inr"],
    &["And"],
    &["And", "intro"],
    &["PSigma"],
    &["PSigma", "mk"],
    &["Acc"],
    &["Acc", "intro"],
    &["Acc", "rec"],
    &["WellFounded"],
    &["WellFounded", "intro"],
    &["WellFounded", "rec"],
    &["WellFounded", "fix"],
    &["WellFounded", "fixF"],
    &["WellFounded", "Nat", "fix"],
    &["WellFounded", "Nat", "fix", "go"],
    &["Decidable"],
    &["dite"],
    &["ite"],
    &["Fin"],
    &["Fin", "mk"],
    &["BitVec"],
    &["BitVec", "ofFin"],
    &["UInt8"],
    &["UInt8", "ofBitVec"],
    &["UInt8", "ofNat"],
    &["UInt32"],
    &["UInt32", "ofBitVec"],
    &["UInt32", "mk"],
    &["Char"],
    &["Char", "mk"],
    &["Char", "ofNat"],
    &["Char", "ofNatAux"],
    &["List"],
    &["List", "nil"],
    &["List", "cons"],
    &["List", "append"],
    &["List", "concat"],
    &["List", "flatMap"],
    &["List", "toByteArray"],
    &["List", "toByteArray", "loop"],
    &["List", "utf8Encode"],
    &["Array"],
    &["Array", "mk"],
    &["ByteArray"],
    &["ByteArray", "mk"],
    &["ByteArray", "size"],
    &["ByteArray", "getAsNat!"],
    &["ByteArray", "IsValidUTF8"],
    &["ByteArray", "IsValidUTF8", "intro"],
    &["String"],
    &["String", "ofByteArray"],
    &["String", "ofList"],
    &["String", "mk"],
    &["String", "utf8EncodeChar"],
    &["Eq"],
    &["Eq", "refl"],
    &["Eq", "rec"],
    &["Quot"],
    &["Quot", "mk"],
    &["Quot", "lift"],
    &["Quot", "ind"],
    &["outParam"],
    &["semiOutParam"],
    &["optParam"],
    &["autoParam"],
];

/// O(1) leaf-segment pre-filter covering every final segment appearing in `WATCHED_STATIC_PATHS`.
#[inline]
pub(crate) fn is_watched_leaf_segment(leaf: &str) -> bool {
    matches!(
        leaf,
        "Nat"
            | "zero"
            | "succ"
            | "rec"
            | "pred"
            | "add"
            | "sub"
            | "mul"
            | "pow"
            | "gcd"
            | "mod"
            | "modCore"
            | "go"
            | "div"
            | "beq"
            | "ble"
            | "bitwise"
            | "land"
            | "lor"
            | "xor"
            | "shiftLeft"
            | "shiftRight"
            | "le"
            | "refl"
            | "step"
            | "lt"
            | "decEq"
            | "decLe"
            | "decLt"
            | "Bool"
            | "false"
            | "true"
            | "and"
            | "or"
            | "bne"
            | "Or"
            | "inl"
            | "inr"
            | "And"
            | "intro"
            | "PSigma"
            | "mk"
            | "Acc"
            | "WellFounded"
            | "fix"
            | "fixF"
            | "Decidable"
            | "dite"
            | "ite"
            | "Fin"
            | "BitVec"
            | "ofFin"
            | "UInt8"
            | "ofBitVec"
            | "ofNat"
            | "UInt32"
            | "Char"
            | "ofNatAux"
            | "List"
            | "nil"
            | "cons"
            | "append"
            | "concat"
            | "flatMap"
            | "toByteArray"
            | "loop"
            | "utf8Encode"
            | "Array"
            | "ByteArray"
            | "size"
            | "getAsNat!"
            | "IsValidUTF8"
            | "String"
            | "ofByteArray"
            | "ofList"
            | "utf8EncodeChar"
            | "Eq"
            | "Quot"
            | "lift"
            | "ind"
            | "outParam"
            | "semiOutParam"
            | "optParam"
            | "autoParam"
    )
}

/// Return `true` iff `nid` matches any canonical built-in or structural companion name path.
pub fn is_pinned_or_companion_name(arena: &GlobalArena, nid: NameId) -> bool {
    let Some(NameNode::Str { s, .. }) = arena.names.get(nid.0 as usize) else {
        return false;
    };
    is_watched_leaf_segment(s.as_ref())
        && WATCHED_STATIC_PATHS
            .iter()
            .any(|path| name_matches_str_path(arena, nid, path))
}

struct ClosureResult {
    ordered_decls: Vec<DeclId>,
    watched_names: FxHashSet<NameId>,
}

/// Shared transitive closure traversal rooted at `WATCHED_STATIC_PATHS`.
/// Serves `BuiltinsPinWatchlist::from_arena` and `collect_checked_arena_subset` from a single
/// expression/declaration walker.
fn collect_watched_closure(arena: &GlobalArena) -> ClosureResult {
    let mut watched_names: FxHashSet<NameId> = FxHashSet::default();
    let mut decl_stack: Vec<DeclId> = Vec::new();
    for &path in WATCHED_STATIC_PATHS {
        if let Some(nid) = arena.lookup_name_path(path) {
            watched_names.insert(nid);
            if let Some(did) = arena.get_decl_id(nid) {
                decl_stack.push(did);
            }
        }
    }

    let mut seen_decls: FxHashSet<DeclId> = FxHashSet::default();
    let mut ordered_decls: Vec<DeclId> = Vec::new();
    let mut seen_exprs: FxHashSet<ExprId> = FxHashSet::default();
    let mut expr_stack: Vec<ExprId> = Vec::new();

    while let Some(did) = decl_stack.pop() {
        let Some(decl) = arena.decls.get(did.0 as usize) else {
            continue;
        };
        if !seen_decls.insert(did) {
            continue;
        }
        ordered_decls.push(did);
        watched_names.insert(decl.name());

        push_decl_exprs_and_names(
            decl,
            &mut expr_stack,
            &mut watched_names,
            arena,
            &mut decl_stack,
        );

        while let Some(eid) = expr_stack.pop() {
            let Some(hot) = arena.expr_hot.get(eid.0 as usize) else {
                continue;
            };
            if !seen_exprs.insert(eid) {
                continue;
            }
            match hot.tag {
                ExprTag::Const => {
                    let cname = NameId(hot.a);
                    watched_names.insert(cname);
                    if let Some(cdid) = arena.get_decl_id(cname) {
                        if !seen_decls.contains(&cdid) {
                            decl_stack.push(cdid);
                        }
                    }
                }
                ExprTag::Proj => {
                    let sname = NameId(hot.a);
                    watched_names.insert(sname);
                    if let Some(sdid) = arena.get_decl_id(sname) {
                        if !seen_decls.contains(&sdid) {
                            decl_stack.push(sdid);
                        }
                    }
                    expr_stack.push(ExprId(hot.c));
                }
                ExprTag::App | ExprTag::Lam | ExprTag::ForallE => {
                    expr_stack.push(ExprId(hot.a));
                    expr_stack.push(ExprId(hot.b));
                }
                ExprTag::LetE => {
                    expr_stack.push(ExprId(hot.a));
                    expr_stack.push(ExprId(hot.b));
                    expr_stack.push(ExprId(hot.c));
                }
                ExprTag::MData => expr_stack.push(ExprId(hot.a)),
                ExprTag::BVar
                | ExprTag::Sort
                | ExprTag::LitNat
                | ExprTag::LitStr
                | ExprTag::LitBytes
                | ExprTag::FVar => {}
            }
        }
    }

    ordered_decls.sort_unstable_by_key(|d| d.0);
    ClosureResult {
        ordered_decls,
        watched_names,
    }
}

fn push_decl_exprs_and_names(
    decl: &Decl,
    expr_stack: &mut Vec<ExprId>,
    watched_names: &mut FxHashSet<NameId>,
    arena: &GlobalArena,
    decl_stack: &mut Vec<DeclId>,
) {
    let mut enqueue_name = |n: NameId| {
        watched_names.insert(n);
        if let Some(did) = arena.get_decl_id(n) {
            decl_stack.push(did);
        }
    };
    match decl {
        Decl::Axiom { ty, .. } | Decl::Quot { ty, .. } => expr_stack.push(*ty),
        Decl::Definition { ty, val, all, .. }
        | Decl::Theorem { ty, val, all, .. }
        | Decl::Opaque { ty, val, all, .. } => {
            expr_stack.push(*ty);
            expr_stack.push(*val);
            for &n in all.iter() {
                enqueue_name(n);
            }
        }
        Decl::Inductive(ind) => {
            expr_stack.push(ind.ty);
            for &n in ind.all.iter().chain(ind.ctors.iter()) {
                enqueue_name(n);
            }
            for &n in ind.all.iter() {
                if let Some(rec_n) = arena.lookup_name_str(n, "rec") {
                    enqueue_name(rec_n);
                }
            }
        }
        Decl::Constructor(c) => {
            expr_stack.push(c.ty);
            enqueue_name(c.indep_ind);
        }
        Decl::Recursor(r) => {
            expr_stack.push(r.ty);
            for &n in r.all.iter() {
                enqueue_name(n);
            }
            for rule in r.rules.iter() {
                enqueue_name(rule.ctor);
                expr_stack.push(rule.rhs);
            }
        }
    }
}

/// Incremental watchlist built once after verifying a daemon's base arena so `--serve-kproof`
/// requests whose delta/upgrades touch zero pinned primitives or transitive dependencies can skip
/// redundant full `verify_builtins` re-verification with zero soundness loss.
#[derive(Clone, Debug, Default)]
pub struct BuiltinsPinWatchlist {
    watched_names: FxHashSet<NameId>,
}

impl BuiltinsPinWatchlist {
    pub fn from_arena(arena: &GlobalArena) -> Self {
        let closure = collect_watched_closure(arena);
        Self {
            watched_names: closure.watched_names,
        }
    }

    pub fn delta_touches_builtins(
        &self,
        arena: &GlobalArena,
        base_decls_len: usize,
        upgraded_indices: &[usize],
        extra_theorems: &[Decl],
    ) -> bool {
        let touches = |nid: NameId| {
            self.watched_names.contains(&nid) || is_pinned_or_companion_name(arena, nid)
        };
        arena
            .decls
            .get(base_decls_len..)
            .unwrap_or(&[])
            .iter()
            .any(|d| touches(d.name()))
            || upgraded_indices
                .iter()
                .filter_map(|&idx| arena.decls.get(idx))
                .any(|d| touches(d.name()))
            || extra_theorems.iter().any(|d| touches(d.name()))
    }
}

/// Validate uniqueness of all watched built-in and transitive helper declarations in `arena`
/// and return the minimal ordered `DeclId` subset required for [`crate::verify_builtins`], or
/// `Ok(None)` when no watched built-ins are declared.
pub(crate) fn collect_checked_arena_subset(
    arena: &GlobalArena,
) -> Result<Option<Vec<DeclId>>, KernelError> {
    if !WATCHED_STATIC_PATHS
        .iter()
        .any(|p| arena.lookup_name_path(p).is_some())
    {
        return Ok(None);
    }
    let closure = collect_watched_closure(arena);
    if closure.ordered_decls.is_empty() {
        return Ok(None);
    }

    let mut bloom = [0u64; 4];
    let mut min_id = u32::MAX;
    let mut max_id = 0u32;
    for &nid in &closure.watched_names {
        min_id = min_id.min(nid.0);
        max_id = max_id.max(nid.0);
        let h = nid.0.wrapping_mul(0x9e37_79b9) >> 24;
        bloom[(h >> 6) as usize & 3] |= 1u64 << (h & 63);
    }
    let mut seen: FxHashSet<NameId> = FxHashSet::default();
    seen.reserve(closure.watched_names.len());
    for decl in &arena.decls {
        let nid = decl.name();
        if nid.0 < min_id || nid.0 > max_id {
            continue;
        }
        let h = nid.0.wrapping_mul(0x9e37_79b9) >> 24;
        if (bloom[(h >> 6) as usize & 3] & (1u64 << (h & 63))) == 0 {
            continue;
        }
        if closure.watched_names.contains(&nid) && !seen.insert(nid) {
            return Err(pin_err(format!(
                "duplicate declaration for pinned built-in `{}`",
                name_to_string(arena, nid)
            )));
        }
    }
    Ok(Some(closure.ordered_decls))
}

/// Zero-copy lookup index for all watched built-in / companion declarations in an
/// [`AuditProgramView`].
pub(crate) struct AuditDeclIndex {
    by_path: FxHashMap<&'static [&'static str], NameId>,
}

impl AuditDeclIndex {
    pub(crate) fn build(view: &AuditProgramView<'_>) -> Result<Self, KernelError> {
        let matched = view.find_str_paths(WATCHED_STATIC_PATHS);
        let mut by_path: FxHashMap<&'static [&'static str], NameId> = FxHashMap::default();
        if matched.is_empty() {
            return Ok(Self { by_path });
        }
        by_path.reserve(matched.len());
        for (pi, nid) in matched {
            match view.get_slot(nid) {
                AuditSlot::Missing => {}
                AuditSlot::Unsafe => {
                    return Err(pin_err(format!(
                        "pinned built-in `{}` must be safe (found unsafe declaration)",
                        view.format_name(nid)
                    )));
                }
                AuditSlot::Partial => {
                    return Err(pin_err(format!(
                        "pinned built-in `{}` must be safe (found partial declaration)",
                        view.format_name(nid)
                    )));
                }
                AuditSlot::Decl(_) => {
                    by_path.insert(WATCHED_STATIC_PATHS[pi], nid);
                }
            }
        }
        Ok(Self { by_path })
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.by_path.is_empty()
    }

    pub(crate) fn get_path<'a>(
        &self,
        view: &'a AuditProgramView<'a>,
        path: &[&str],
    ) -> Option<(NameId, AuditDecl<'a>)> {
        let &nid = self.by_path.get(path)?;
        match view.get_slot(nid) {
            AuditSlot::Decl(d) => Some((nid, d)),
            AuditSlot::Missing | AuditSlot::Unsafe | AuditSlot::Partial => None,
        }
    }

    pub(crate) fn require_path<'a>(
        &self,
        view: &'a AuditProgramView<'a>,
        path: &[&str],
        requester: &str,
    ) -> Result<(NameId, AuditDecl<'a>), KernelError> {
        self.get_path(view, path).ok_or_else(|| {
            pin_err(format!(
                "`{requester}` requires pinned built-in `{}` to be declared",
                path.join(".")
            ))
        })
    }

    pub(crate) fn get_unique_decl<'a>(
        &self,
        view: &'a AuditProgramView<'a>,
        nid: NameId,
    ) -> Result<Option<AuditDecl<'a>>, KernelError> {
        match view.get_slot(nid) {
            AuditSlot::Missing => Ok(None),
            AuditSlot::Unsafe => Err(pin_err(format!(
                "pinned built-in `{}` must be safe (found unsafe declaration)",
                view.format_name(nid)
            ))),
            AuditSlot::Partial => Err(pin_err(format!(
                "pinned built-in `{}` must be safe (found partial declaration)",
                view.format_name(nid)
            ))),
            AuditSlot::Decl(d) => Ok(Some(d)),
        }
    }
}
