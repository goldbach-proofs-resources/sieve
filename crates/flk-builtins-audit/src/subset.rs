//! Watched primitive tables, zero-copy `AuditDeclIndex`, `LevelPool`, incremental
//! `BuiltinsPinWatchlist`, and arena subset helpers.

use rustc_hash::{FxHashMap, FxHashSet};

use flk_ir::arena::intern::GlobalArena;
use flk_ir::types::{
    ConstructorInfo, Decl, DeclId, ExprId, ExprTag, FVarId, InductiveInfo, KernelError, LevelId,
    LevelNode, NameId, NameNode, RecursorInfo, RecursorRule,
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
/// Serves `BuiltinsPinWatchlist::from_arena`, `PinProgram::from_arena`, and
/// `extract_builtins_audit_subset` from a single expression/declaration walker.
fn collect_watched_closure(
    arena: &GlobalArena,
    block_of_decl: Option<&FxHashMap<u32, usize>>,
    caps: Option<(usize, usize)>,
) -> Option<ClosureResult> {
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
            if caps.is_some() {
                return None;
            }
            continue;
        };
        if !seen_decls.insert(did) {
            continue;
        }
        if let Some((max_decls, _)) = caps {
            if seen_decls.len() > max_decls {
                return None;
            }
        }
        ordered_decls.push(did);
        watched_names.insert(decl.name());

        if let Some(bmap) = block_of_decl {
            if let Some(&bidx) = bmap.get(&did.0) {
                let span = arena.inductive_blocks[bidx];
                for member in span.types_start..span.recs_end {
                    let mdid = DeclId(member);
                    if !seen_decls.contains(&mdid) {
                        decl_stack.push(mdid);
                    }
                }
            }
        }

        push_decl_exprs_and_names(
            decl,
            &mut expr_stack,
            &mut watched_names,
            arena,
            &mut decl_stack,
        );

        while let Some(eid) = expr_stack.pop() {
            let Some(hot) = arena.expr_hot.get(eid.0 as usize) else {
                if caps.is_some() {
                    return None;
                }
                continue;
            };
            if !seen_exprs.insert(eid) {
                continue;
            }
            if let Some((_, max_exprs)) = caps {
                if seen_exprs.len() > max_exprs {
                    return None;
                }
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
                | ExprTag::FVar => {}
            }
        }
    }

    ordered_decls.sort_unstable_by_key(|d| d.0);
    Some(ClosureResult {
        ordered_decls,
        watched_names,
    })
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
        let closure = collect_watched_closure(arena, None, None)
            .expect("uncapped closure collection cannot fail");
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
    let closure = collect_watched_closure(arena, None, None)
        .expect("uncapped closure collection cannot fail");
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

const MAX_AUDIT_SUBSET_DECLS: usize = 16_384;
const MAX_AUDIT_SUBSET_EXPRS: usize = 524_288;

struct SubsetCopier<'a> {
    src: &'a GlobalArena,
    dst: GlobalArena,
    names: FxHashMap<NameId, NameId>,
    levels: FxHashMap<LevelId, LevelId>,
    exprs: FxHashMap<ExprId, ExprId>,
}

impl<'a> SubsetCopier<'a> {
    fn new(src: &'a GlobalArena) -> Self {
        let mut names = FxHashMap::default();
        names.insert(NameId::ANONYMOUS, NameId::ANONYMOUS);
        let mut levels = FxHashMap::default();
        levels.insert(LevelId::ZERO, LevelId::ZERO);
        Self {
            src,
            dst: GlobalArena::new(),
            names,
            levels,
            exprs: FxHashMap::default(),
        }
    }

    fn copy_name(&mut self, src_id: NameId) -> Option<NameId> {
        if let Some(&mapped) = self.names.get(&src_id) {
            return Some(mapped);
        }
        let mut chain = Vec::new();
        let mut visiting = FxHashSet::default();
        let mut cur = src_id;
        while !self.names.contains_key(&cur) {
            if !visiting.insert(cur) || (cur.0 as usize) >= self.src.names.len() {
                return None;
            }
            chain.push(cur);
            cur = match &self.src.names[cur.0 as usize] {
                NameNode::Anonymous => NameId::ANONYMOUS,
                NameNode::Str { parent, .. } | NameNode::Num { parent, .. } => *parent,
            };
        }
        for nid in chain.into_iter().rev() {
            let out = match &self.src.names[nid.0 as usize] {
                NameNode::Anonymous => NameId::ANONYMOUS,
                NameNode::Str { parent, s } => {
                    self.dst.intern_name_str(*self.names.get(parent)?, s)
                }
                NameNode::Num { parent, n } => {
                    self.dst.intern_name_num(*self.names.get(parent)?, *n)
                }
            };
            self.names.insert(nid, out);
        }
        self.names.get(&src_id).copied()
    }

    fn copy_names(&mut self, src_ns: &[NameId]) -> Option<Box<[NameId]>> {
        src_ns
            .iter()
            .map(|&n| self.copy_name(n))
            .collect::<Option<Vec<_>>>()
            .map(Vec::into_boxed_slice)
    }

    fn copy_level(&mut self, src_lv: LevelId) -> Option<LevelId> {
        if let Some(&mapped) = self.levels.get(&src_lv) {
            return Some(mapped);
        }
        let mut stack = vec![(src_lv, false)];
        let mut visiting = FxHashSet::default();
        while let Some((cur, done)) = stack.pop() {
            if self.levels.contains_key(&cur) {
                continue;
            }
            let &node = self.src.levels.get(cur.0 as usize)?;
            if !done {
                if !visiting.insert(cur) {
                    return None;
                }
                match node {
                    LevelNode::Zero => {
                        visiting.remove(&cur);
                        self.levels.insert(cur, LevelId::ZERO);
                    }
                    LevelNode::Param(p) => {
                        visiting.remove(&cur);
                        let pn = self.copy_name(p)?;
                        let id = self.dst.intern_level(LevelNode::Param(pn));
                        self.levels.insert(cur, id);
                    }
                    LevelNode::Succ(a) => {
                        stack.push((cur, true));
                        if !self.levels.contains_key(&a) {
                            stack.push((a, false));
                        }
                    }
                    LevelNode::Max(a, b) | LevelNode::IMax(a, b) => {
                        stack.push((cur, true));
                        for child in [b, a] {
                            if !self.levels.contains_key(&child) {
                                stack.push((child, false));
                            }
                        }
                    }
                }
            } else {
                visiting.remove(&cur);
                let out = match node {
                    LevelNode::Zero => LevelId::ZERO,
                    LevelNode::Param(p) => {
                        let pn = self.copy_name(p)?;
                        self.dst.intern_level(LevelNode::Param(pn))
                    }
                    LevelNode::Succ(a) => self
                        .dst
                        .intern_level(LevelNode::Succ(*self.levels.get(&a)?)),
                    LevelNode::Max(a, b) => self
                        .dst
                        .intern_level(LevelNode::Max(*self.levels.get(&a)?, *self.levels.get(&b)?)),
                    LevelNode::IMax(a, b) => self.dst.intern_level(LevelNode::IMax(
                        *self.levels.get(&a)?,
                        *self.levels.get(&b)?,
                    )),
                };
                self.levels.insert(cur, out);
            }
        }
        self.levels.get(&src_lv).copied()
    }

    fn copy_expr(&mut self, src_e: ExprId) -> Option<ExprId> {
        if let Some(&mapped) = self.exprs.get(&src_e) {
            return Some(mapped);
        }
        let mut stack = vec![(src_e, false)];
        let mut visiting = FxHashSet::default();
        let mut lv_buf = Vec::new();
        while let Some((cur, done)) = stack.pop() {
            if self.exprs.contains_key(&cur) {
                continue;
            }
            let &hot = self.src.expr_hot.get(cur.0 as usize)?;
            if !done {
                if !visiting.insert(cur) {
                    return None;
                }
                match hot.tag {
                    ExprTag::BVar => {
                        visiting.remove(&cur);
                        self.exprs.insert(cur, self.dst.intern_bvar(hot.a));
                    }
                    ExprTag::FVar => {
                        visiting.remove(&cur);
                        self.exprs.insert(cur, self.dst.intern_fvar(FVarId(hot.a)));
                    }
                    ExprTag::Sort => {
                        visiting.remove(&cur);
                        let lv = self.copy_level(LevelId(hot.a))?;
                        self.exprs.insert(cur, self.dst.intern_sort(lv));
                    }
                    ExprTag::Const => {
                        visiting.remove(&cur);
                        let nm = self.copy_name(NameId(hot.a))?;
                        let start = hot.b as usize;
                        let end = start.checked_add(hot.c as usize)?;
                        let lvls = self.src.cold_levels.get(start..end)?;
                        lv_buf.clear();
                        for &lv in lvls {
                            lv_buf.push(self.copy_level(lv)?);
                        }
                        self.exprs.insert(cur, self.dst.intern_const(nm, &lv_buf));
                    }
                    ExprTag::LitNat => {
                        visiting.remove(&cur);
                        let id = if hot.c != 0 {
                            let big = self.src.cold_bignats.get((hot.c - 1) as usize)?;
                            self.dst.intern_nat_big(big)
                        } else {
                            self.dst
                                .intern_nat_u64(((hot.b as u64) << 32) | (hot.a as u64))
                        };
                        self.exprs.insert(cur, id);
                    }
                    ExprTag::LitStr => {
                        visiting.remove(&cur);
                        let s = self.src.cold_strings.get(hot.a as usize)?;
                        self.exprs.insert(cur, self.dst.intern_str(s));
                    }
                    ExprTag::App | ExprTag::Lam | ExprTag::ForallE => {
                        stack.push((cur, true));
                        for child in [ExprId(hot.b), ExprId(hot.a)] {
                            if !self.exprs.contains_key(&child) {
                                stack.push((child, false));
                            }
                        }
                    }
                    ExprTag::LetE => {
                        stack.push((cur, true));
                        for child in [ExprId(hot.c), ExprId(hot.b), ExprId(hot.a)] {
                            if !self.exprs.contains_key(&child) {
                                stack.push((child, false));
                            }
                        }
                    }
                    ExprTag::Proj => {
                        stack.push((cur, true));
                        if !self.exprs.contains_key(&ExprId(hot.c)) {
                            stack.push((ExprId(hot.c), false));
                        }
                    }
                    ExprTag::MData => {
                        stack.push((cur, true));
                        if !self.exprs.contains_key(&ExprId(hot.a)) {
                            stack.push((ExprId(hot.a), false));
                        }
                    }
                }
            } else {
                visiting.remove(&cur);
                let out = match hot.tag {
                    ExprTag::App => self.dst.intern_app(
                        *self.exprs.get(&ExprId(hot.a))?,
                        *self.exprs.get(&ExprId(hot.b))?,
                    ),
                    ExprTag::Lam | ExprTag::ForallE => {
                        let binder = *self.src.cold_binders.get(hot.c as usize)?;
                        let bn = self.copy_name(binder.name)?;
                        let a = *self.exprs.get(&ExprId(hot.a))?;
                        let b = *self.exprs.get(&ExprId(hot.b))?;
                        if hot.tag == ExprTag::Lam {
                            self.dst.intern_lam(bn, a, b, binder.info)
                        } else {
                            self.dst.intern_forall(bn, a, b, binder.info)
                        }
                    }
                    ExprTag::LetE => self.dst.intern_let(
                        NameId::ANONYMOUS,
                        *self.exprs.get(&ExprId(hot.a))?,
                        *self.exprs.get(&ExprId(hot.b))?,
                        *self.exprs.get(&ExprId(hot.c))?,
                        (hot.flags & flk_ir::types::expr_flags::NON_DEP_LET) != 0,
                    ),
                    ExprTag::Proj => {
                        let sname = self.copy_name(NameId(hot.a))?;
                        self.dst
                            .intern_proj(sname, hot.b, *self.exprs.get(&ExprId(hot.c))?)
                    }
                    ExprTag::MData => self.dst.intern_mdata(*self.exprs.get(&ExprId(hot.a))?),
                    ExprTag::BVar
                    | ExprTag::FVar
                    | ExprTag::Sort
                    | ExprTag::Const
                    | ExprTag::LitNat
                    | ExprTag::LitStr => *self.exprs.get(&cur)?,
                };
                self.exprs.insert(cur, out);
            }
        }
        self.exprs.get(&src_e).copied()
    }
}

/// Pure-structural extraction of the tiny transitive declaration subgraph reachable from
/// `WATCHED_STATIC_PATHS` into a self-contained `GlobalArena`.
pub fn extract_builtins_audit_subset(arena: &GlobalArena) -> Option<GlobalArena> {
    let mut block_of_decl: FxHashMap<u32, usize> = FxHashMap::default();
    for (bidx, span) in arena.inductive_blocks.iter().enumerate() {
        if span.types_start >= span.types_end
            || span.types_end != span.ctors_start
            || span.ctors_start > span.ctors_end
            || span.ctors_end != span.recs_start
            || span.recs_start > span.recs_end
            || (span.recs_end as usize) > arena.decls.len()
        {
            return None;
        }
        for d in span.types_start..span.recs_end {
            if block_of_decl.insert(d, bidx).is_some() {
                return None;
            }
        }
    }

    let closure = collect_watched_closure(
        arena,
        Some(&block_of_decl),
        Some((MAX_AUDIT_SUBSET_DECLS, MAX_AUDIT_SUBSET_EXPRS)),
    )?;
    if closure.ordered_decls.is_empty() {
        return Some(GlobalArena::new());
    }

    let mut cp = SubsetCopier::new(arena);
    let mut emitted_blocks: FxHashSet<usize> = FxHashSet::default();

    for did in closure.ordered_decls {
        if let Some(&bidx) = block_of_decl.get(&did.0) {
            if !emitted_blocks.insert(bidx) {
                continue;
            }
            let span = arena.inductive_blocks[bidx];
            let mut types = Vec::with_capacity((span.types_end - span.types_start) as usize);
            let mut ctors = Vec::with_capacity((span.ctors_end - span.ctors_start) as usize);
            let mut recs = Vec::with_capacity((span.recs_end - span.recs_start) as usize);
            for d in span.types_start..span.types_end {
                let Decl::Inductive(info) = &arena.decls[d as usize] else {
                    return None;
                };
                types.push(InductiveInfo {
                    name: cp.copy_name(info.name)?,
                    level_params: cp.copy_names(&info.level_params)?,
                    ty: cp.copy_expr(info.ty)?,
                    num_params: info.num_params,
                    num_indices: info.num_indices,
                    all: cp.copy_names(&info.all)?,
                    ctors: cp.copy_names(&info.ctors)?,
                    num_nested: info.num_nested,
                    is_rec: info.is_rec,
                    is_unsafe: info.is_unsafe,
                    is_reflexive: info.is_reflexive,
                });
            }
            for d in span.ctors_start..span.ctors_end {
                let Decl::Constructor(info) = &arena.decls[d as usize] else {
                    return None;
                };
                ctors.push(ConstructorInfo {
                    name: cp.copy_name(info.name)?,
                    level_params: cp.copy_names(&info.level_params)?,
                    ty: cp.copy_expr(info.ty)?,
                    indep_ind: cp.copy_name(info.indep_ind)?,
                    cidx: info.cidx,
                    num_params: info.num_params,
                    num_fields: info.num_fields,
                    is_unsafe: info.is_unsafe,
                });
            }
            for d in span.recs_start..span.recs_end {
                let Decl::Recursor(info) = &arena.decls[d as usize] else {
                    return None;
                };
                let mut rules = Vec::with_capacity(info.rules.len());
                for r in info.rules.iter() {
                    rules.push(RecursorRule {
                        ctor: cp.copy_name(r.ctor)?,
                        nfields: r.nfields,
                        rhs: cp.copy_expr(r.rhs)?,
                    });
                }
                recs.push(RecursorInfo {
                    name: cp.copy_name(info.name)?,
                    level_params: cp.copy_names(&info.level_params)?,
                    ty: cp.copy_expr(info.ty)?,
                    all: cp.copy_names(&info.all)?,
                    num_params: info.num_params,
                    num_indices: info.num_indices,
                    num_motives: info.num_motives,
                    num_minors: info.num_minors,
                    rules: rules.into_boxed_slice(),
                    k: info.k,
                    is_unsafe: info.is_unsafe,
                });
            }
            cp.dst.push_inductive_block(types, ctors, recs);
            continue;
        }
        let cloned = match &arena.decls[did.0 as usize] {
            Decl::Axiom {
                name,
                level_params,
                ty,
                is_unsafe,
            } => Decl::Axiom {
                name: cp.copy_name(*name)?,
                level_params: cp.copy_names(level_params)?,
                ty: cp.copy_expr(*ty)?,
                is_unsafe: *is_unsafe,
            },
            Decl::Definition {
                name,
                level_params,
                ty,
                val,
                hints,
                safety,
                all,
            } => Decl::Definition {
                name: cp.copy_name(*name)?,
                level_params: cp.copy_names(level_params)?,
                ty: cp.copy_expr(*ty)?,
                val: cp.copy_expr(*val)?,
                hints: *hints,
                safety: *safety,
                all: cp.copy_names(all)?,
            },
            Decl::Theorem {
                name,
                level_params,
                ty,
                val,
                all,
            } => Decl::Theorem {
                name: cp.copy_name(*name)?,
                level_params: cp.copy_names(level_params)?,
                ty: cp.copy_expr(*ty)?,
                val: cp.copy_expr(*val)?,
                all: cp.copy_names(all)?,
            },
            Decl::Opaque {
                name,
                level_params,
                ty,
                val,
                is_unsafe,
                all,
            } => Decl::Opaque {
                name: cp.copy_name(*name)?,
                level_params: cp.copy_names(level_params)?,
                ty: cp.copy_expr(*ty)?,
                val: cp.copy_expr(*val)?,
                is_unsafe: *is_unsafe,
                all: cp.copy_names(all)?,
            },
            Decl::Quot {
                name,
                level_params,
                ty,
                kind,
            } => Decl::Quot {
                name: cp.copy_name(*name)?,
                level_params: cp.copy_names(level_params)?,
                ty: cp.copy_expr(*ty)?,
                kind: *kind,
            },
            Decl::Inductive(_) | Decl::Constructor(_) | Decl::Recursor(_) => return None,
        };
        cp.dst.push_decl(cloned);
    }
    Some(cp.dst)
}
