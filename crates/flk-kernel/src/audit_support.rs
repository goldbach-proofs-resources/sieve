//! Thin internal adapter allowing the non-TCB `flk-builtins-audit` crate to inspect
//! declarations/expressions and run pure non-native symbolic reduction directly over
//! `ProgramView<'a>` without copying into temporary `GlobalArena`s or exposing kernel internals.

use num_bigint::BigUint;
use rustc_hash::FxHashMap;

use crate::arena::intern::{GlobalArena, WellKnownNames};
use crate::arena::names::CompactNames;
use crate::compute::SharedNaturals;
use crate::nat::Primitives;
use crate::source::{
    ColdNames, DeclEntry, DeclKind, OwnedProgram, ProgramView, RecRuleEntry, E, NAT_COLD_BIG,
    NAT_INLINE_U32, NAT_TABLE_U64, OPEN_LEVELS, PARTIAL_BIT, SKIPPED_PARTIAL, SKIPPED_UNSAFE,
    TAG_APP, TAG_BVAR, TAG_BYTES, TAG_CONST, TAG_FVAR, TAG_LAM, TAG_LET, TAG_NAT, TAG_PI, TAG_PROJ,
    TAG_SORT, TAG_STR,
};
use crate::types::{DeclId, KernelError, LevelId, LevelNode, NameId, QuotKind};
use crate::{Check, Scope, Val, ABS, V};

pub use crate::level::{Levels, U};
pub use crate::nat::NatOp;
pub use crate::prim_cert::CertifiedNatOps;

pub fn format_name(arena: &GlobalArena, name: NameId) -> String {
    crate::readback::format_name(arena, name)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AuditVal(V);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AuditScope(Scope);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AuditExpr(E);

impl AuditExpr {
    #[inline(always)]
    pub fn index(self) -> usize {
        self.0 as usize
    }

    #[inline(always)]
    pub fn raw(self) -> u32 {
        self.0
    }
}

#[derive(Clone, Copy, Debug)]
pub enum AuditExprKind<'a> {
    Sort(LevelId),
    BVar(u32),
    Const { name: NameId, levels: &'a [u32] },
    App(AuditExpr, AuditExpr),
    Pi(AuditExpr, AuditExpr),
    Lam(AuditExpr, AuditExpr),
    Other,
}

#[derive(Clone, Copy, Debug)]
pub enum AuditFullExprKind<'a> {
    BVar(u32),
    Sort(LevelId),
    Const {
        name: NameId,
        levels: &'a [u32],
    },
    App(AuditExpr, AuditExpr),
    Lam(AuditExpr, AuditExpr),
    Pi(AuditExpr, AuditExpr),
    Let {
        ty: AuditExpr,
        val: AuditExpr,
        body: AuditExpr,
    },
    LitNatU64(u64),
    LitNatBig(&'a BigUint),
    LitStr(&'a str),
    LitBytes(&'a [u8]),
    Proj {
        struct_name: NameId,
        field_idx: u32,
        struct_expr: AuditExpr,
    },
    FVar(u32),
    Invalid,
}

#[derive(Clone, Copy, Debug)]
pub struct AuditInd<'a> {
    pub num_params: u32,
    pub num_indices: u32,
    pub num_nested: u32,
    pub is_rec: bool,
    pub is_reflexive: bool,
    pub ctors: &'a [u32],
    pub all: &'a [u32],
}

#[derive(Clone, Copy, Debug)]
pub struct AuditCtor {
    pub induct: NameId,
    pub cidx: u32,
    pub num_params: u32,
    pub num_fields: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct AuditRecRule {
    pub ctor: NameId,
    pub nfields: u32,
    pub rhs: AuditExpr,
}

#[derive(Clone, Copy, Debug)]
pub struct AuditRec<'a> {
    pub num_params: u32,
    pub num_indices: u32,
    pub num_motives: u32,
    pub num_minors: u32,
    pub k: bool,
    pub all: &'a [u32],
    rules: &'a [RecRuleEntry],
}

impl<'a> AuditRec<'a> {
    #[inline]
    pub fn rule_count(&self) -> usize {
        self.rules.len()
    }

    #[inline]
    pub fn rule(&self, idx: usize) -> Option<AuditRecRule> {
        self.rules.get(idx).map(|r| AuditRecRule {
            ctor: NameId(r.ctor),
            nfields: r.fields,
            rhs: AuditExpr(r.rhs),
        })
    }

    #[inline]
    pub fn rules_iter(&self) -> impl ExactSizeIterator<Item = AuditRecRule> + 'a {
        self.rules.iter().map(|r| AuditRecRule {
            ctor: NameId(r.ctor),
            nfields: r.fields,
            rhs: AuditExpr(r.rhs),
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub enum AuditDeclKind<'a> {
    Axiom,
    Def { rhs: AuditExpr },
    Thm { rhs: AuditExpr },
    Opaque { rhs: AuditExpr },
    Quot(QuotKind),
    Ind(AuditInd<'a>),
    Ctor(AuditCtor),
    Rec(AuditRec<'a>),
}

#[derive(Clone, Copy, Debug)]
pub struct AuditDecl<'a> {
    pub name: NameId,
    pub level_params: &'a [u32],
    pub ty: AuditExpr,
    pub kind: AuditDeclKind<'a>,
}

#[derive(Clone, Copy, Debug)]
pub enum AuditSlot<'a> {
    Missing,
    Unsafe,
    Partial,
    Decl(AuditDecl<'a>),
}

#[derive(Clone, Debug)]
pub(crate) struct AuditExtraInd {
    pub(crate) params: u32,
    pub(crate) indices: u32,
    pub(crate) nested: u32,
    pub(crate) rec: bool,
    pub(crate) reflexive: bool,
    pub(crate) ctors: Box<[u32]>,
    pub(crate) all: Box<[u32]>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct AuditExtraCtor {
    pub(crate) induct: u32,
    pub(crate) idx: u32,
    pub(crate) params: u32,
    pub(crate) fields: u32,
}

#[derive(Clone, Debug)]
pub(crate) struct AuditExtraRec {
    pub(crate) params: u32,
    pub(crate) indices: u32,
    pub(crate) motives: u32,
    pub(crate) minors: u32,
    pub(crate) k: bool,
    pub(crate) all: Box<[u32]>,
    pub(crate) rules: Box<[RecRuleEntry]>,
}

/// Cold audit-only side table for `DirectProgram` declarations not admitted into
/// `OwnedProgram::decls` (`--allow-unsafe` skipped unsafe decls, compiler decline
/// axioms, and declarations parsed after the first deferred validation/decline error).
#[derive(Default)]
pub(crate) struct AuditExtraDecls {
    pub(crate) decls: Vec<DeclEntry>,
    pub(crate) inds: Vec<AuditExtraInd>,
    pub(crate) ctors: Vec<AuditExtraCtor>,
    pub(crate) recs: Vec<AuditExtraRec>,
    pub(crate) by_name: FxHashMap<u32, Vec<usize>>,
}

/// Zero-copy read-only audit handle over a live `ProgramView<'a>` (backed by either
/// `OwnedProgram + GlobalArena` or `DirectProgram`).
pub struct AuditProgramView<'a> {
    program: &'a ProgramView<'a>,
    audit_extra: Option<&'a AuditExtraDecls>,
}

impl<'a> AuditProgramView<'a> {
    pub(crate) fn new(program: &'a ProgramView<'a>) -> Self {
        Self {
            program,
            audit_extra: None,
        }
    }

    pub(crate) fn new_with_extra(
        program: &'a ProgramView<'a>,
        audit_extra: Option<&'a AuditExtraDecls>,
    ) -> Self {
        Self {
            program,
            audit_extra,
        }
    }

    pub fn format_name(&self, name: NameId) -> String {
        match self.program.cold {
            ColdNames::Arena(arena) => crate::readback::format_name(arena, name),
            ColdNames::Direct(cold) => cold.format_name(name.0),
        }
    }

    pub fn name_matches_str_path(&self, name: NameId, path: &[&str]) -> bool {
        match self.program.cold {
            ColdNames::Arena(arena) => arena.names.matches_str_path(name.0, path),
            ColdNames::Direct(cold) => cold.names.matches_str_path(name.0, path),
        }
    }

    /// Resolve all matching `(path_index, NameId)` pairs for `paths` in one pass.
    pub fn find_str_paths(&self, paths: &[&[&str]]) -> Vec<(usize, NameId)> {
        match self.program.cold {
            ColdNames::Arena(arena) => {
                let mut matched = Vec::with_capacity(paths.len());
                for (pi, &path) in paths.iter().enumerate() {
                    if let Some(nid) = arena.lookup_name_path(path) {
                        matched.push((pi, nid));
                    }
                }
                matched
            }
            ColdNames::Direct(cold) => cold
                .names
                .find_str_paths_indexed(paths)
                .into_iter()
                .map(|(pi, nid)| (pi, NameId(nid)))
                .collect(),
        }
    }

    #[inline]
    pub fn levels(&self) -> &'a [LevelNode] {
        self.program.levels
    }

    #[inline]
    pub fn names(&self) -> &'a CompactNames {
        match self.program.cold {
            ColdNames::Arena(arena) => &arena.names,
            ColdNames::Direct(cold) => &cold.names,
        }
    }

    #[inline]
    pub fn well_known(&self) -> WellKnownNames {
        self.program.well_known
    }

    #[inline]
    pub fn expr_count(&self) -> usize {
        self.program.nodes.len()
    }

    /// Total registered declarations across primary `decls`, `compiler_partials`, and
    /// any cold `audit_extra` declarations (skipped unsafe / post-error NDJSON decls).
    #[inline]
    pub fn decl_count(&self) -> usize {
        self.program.decls.len()
            + self.program.owned.compiler_partials.len()
            + self.audit_extra.map_or(0, |e| e.decls.len())
    }

    /// Look up declaration `idx` across `0..decls.len()` (primary),
    /// `decls.len()..decls.len()+compiler_partials.len()` (compiler partials), and
    /// cold `audit_extra` declarations (if attached by `with_raw_audit_view`).
    #[inline]
    pub fn decl_at(&self, idx: usize) -> Option<AuditDecl<'a>> {
        let primary_len = self.program.decls.len();
        if idx < primary_len {
            return Some(self.build_decl(self.program.decls[idx]));
        }
        let partial_idx = idx - primary_len;
        let partials_len = self.program.owned.compiler_partials.len();
        if partial_idx < partials_len {
            return Some(self.build_decl(self.program.owned.compiler_partials[partial_idx]));
        }
        let extra = self.audit_extra?;
        extra
            .decls
            .get(partial_idx - partials_len)
            .map(|&entry| self.build_extra_decl(entry, extra))
    }

    /// Resolve a `NameId` to its primary unified index in `0..decls.len() + compiler_partials.len()`.
    #[inline]
    pub fn decl_index_by_name(&self, name: NameId) -> Option<usize> {
        let &slot = self.program.by_name.get(name.0 as usize)?;
        if slot == u32::MAX || slot == SKIPPED_UNSAFE || slot == SKIPPED_PARTIAL {
            return None;
        }
        if (slot & PARTIAL_BIT) != 0 {
            let pidx = (slot & !PARTIAL_BIT) as usize;
            if pidx < self.program.owned.compiler_partials.len() {
                Some(self.program.decls.len() + pidx)
            } else {
                None
            }
        } else if (slot as usize) < self.program.decls.len() {
            Some(slot as usize)
        } else {
            None
        }
    }

    /// Visit every unified declaration index matching `name` across primary `decls`,
    /// `compiler_partials`, and cold `audit_extra` declarations (including duplicates
    /// or skipped unsafe declarations).
    #[inline]
    pub fn for_each_decl_index_by_name(&self, name: NameId, mut f: impl FnMut(usize)) {
        if let Some(idx) = self.decl_index_by_name(name) {
            f(idx);
        }
        if let Some(extra) = self.audit_extra {
            if let Some(indices) = extra.by_name.get(&name.0) {
                let base = self.program.decls.len() + self.program.owned.compiler_partials.len();
                for &eidx in indices {
                    f(base + eidx);
                }
            }
        }
    }

    #[inline]
    pub fn extra_theorems_len(&self) -> usize {
        self.program.owned.extra_theorems.len()
    }

    #[inline]
    pub fn extra_theorem_at(&self, idx: usize) -> Option<AuditDecl<'a>> {
        self.program
            .owned
            .extra_theorems
            .get(idx)
            .map(|&entry| self.build_decl(entry))
    }

    #[inline]
    pub fn expr_has_open_levels(&self, e: AuditExpr) -> bool {
        self.program
            .nodes
            .get(e.0 as usize)
            .is_some_and(|n| (n.uses & OPEN_LEVELS) != 0)
    }

    pub fn compute_level_has_param(&self) -> Vec<bool> {
        let levels = self.program.levels;
        let mut out = vec![false; levels.len()];
        for (i, &ln) in levels.iter().enumerate() {
            out[i] = match ln {
                LevelNode::Zero => false,
                LevelNode::Param(_) => true,
                LevelNode::Succ(u) => out.get(u.0 as usize).copied().unwrap_or(false),
                LevelNode::Max(u, v) | LevelNode::IMax(u, v) => {
                    out.get(u.0 as usize).copied().unwrap_or(false)
                        || out.get(v.0 as usize).copied().unwrap_or(false)
                }
            };
        }
        out
    }

    pub fn any_expr_mentions_names(&self, names: &[u32]) -> bool {
        if names.is_empty() {
            return false;
        }
        let projs = self.program.projs;
        self.program.nodes.iter().any(|n| match n.tag() {
            TAG_CONST => names.contains(&n.a()),
            TAG_PROJ => projs
                .get(n.a() as usize)
                .is_some_and(|&(sname, _)| names.contains(&sname)),
            _ => false,
        })
    }

    #[inline]
    pub fn expr_full_kind(&self, e: AuditExpr) -> Option<AuditFullExprKind<'a>> {
        let &node = self.program.nodes.get(e.0 as usize)?;
        Some(match node.tag() {
            TAG_BVAR => AuditFullExprKind::BVar(node.b()),
            TAG_SORT => AuditFullExprKind::Sort(LevelId(node.b())),
            TAG_CONST => AuditFullExprKind::Const {
                name: NameId(node.a()),
                levels: self.program.lists.get(node.b()),
            },
            TAG_APP => AuditFullExprKind::App(AuditExpr(node.a()), AuditExpr(node.b())),
            TAG_LAM => AuditFullExprKind::Lam(AuditExpr(node.a()), AuditExpr(node.b())),
            TAG_PI => AuditFullExprKind::Pi(AuditExpr(node.a()), AuditExpr(node.b())),
            TAG_LET => {
                let &(ty, val) = self.program.lets.get(node.a() as usize)?;
                AuditFullExprKind::Let {
                    ty: AuditExpr(ty),
                    val: AuditExpr(val),
                    body: AuditExpr(node.b()),
                }
            }
            TAG_NAT => match node.a() {
                NAT_INLINE_U32 => AuditFullExprKind::LitNatU64(u64::from(node.b())),
                NAT_TABLE_U64 => {
                    let &v = self.program.nat64s.get(node.b() as usize)?;
                    AuditFullExprKind::LitNatU64(v)
                }
                NAT_COLD_BIG => {
                    let big = self.program.big.get(node.b() as usize)?;
                    AuditFullExprKind::LitNatBig(big)
                }
                _ => AuditFullExprKind::Invalid,
            },
            TAG_STR => AuditFullExprKind::LitStr(self.program.strings.get(node.b() as usize)?),
            TAG_BYTES => {
                AuditFullExprKind::LitBytes(self.program.byte_arrays.get(node.b() as usize)?)
            }
            TAG_PROJ => {
                let &(struct_name, field_idx) = self.program.projs.get(node.a() as usize)?;
                AuditFullExprKind::Proj {
                    struct_name: NameId(struct_name),
                    field_idx,
                    struct_expr: AuditExpr(node.b()),
                }
            }
            TAG_FVAR => AuditFullExprKind::FVar(node.b()),
            _ => AuditFullExprKind::Invalid,
        })
    }

    pub fn get_slot(&self, name: NameId) -> AuditSlot<'a> {
        let Some(&slot) = self.program.by_name.get(name.0 as usize) else {
            return AuditSlot::Missing;
        };
        if slot == u32::MAX {
            return AuditSlot::Missing;
        }
        if slot == SKIPPED_UNSAFE {
            return AuditSlot::Unsafe;
        }
        if slot == SKIPPED_PARTIAL || (slot & PARTIAL_BIT) != 0 {
            return AuditSlot::Partial;
        }
        let Some(entry) = self.program.decls.get(slot as usize) else {
            return AuditSlot::Missing;
        };
        AuditSlot::Decl(self.build_decl(*entry))
    }

    fn build_decl(&self, entry: DeclEntry) -> AuditDecl<'a> {
        let kind = match entry.kind {
            DeclKind::Axiom => AuditDeclKind::Axiom,
            DeclKind::Def { rhs, .. } => AuditDeclKind::Def {
                rhs: AuditExpr(rhs),
            },
            DeclKind::Thm(rhs) => AuditDeclKind::Thm {
                rhs: AuditExpr(rhs),
            },
            DeclKind::Opaque(rhs) => AuditDeclKind::Opaque {
                rhs: AuditExpr(rhs),
            },
            DeclKind::Quot(q) => AuditDeclKind::Quot(q),
            DeclKind::Ind(ind_idx) => {
                let ind = &self.program.owned.inds[ind_idx as usize];
                AuditDeclKind::Ind(AuditInd {
                    num_params: ind.params,
                    num_indices: ind.indices,
                    num_nested: ind.nested,
                    is_rec: ind.rec,
                    is_reflexive: ind.reflexive,
                    ctors: &ind.ctors,
                    all: &ind.all,
                })
            }
            DeclKind::Ctor(ctor_idx) => {
                let c = self.program.owned.ctors[ctor_idx as usize];
                AuditDeclKind::Ctor(AuditCtor {
                    induct: NameId(c.induct),
                    cidx: c.idx,
                    num_params: c.params,
                    num_fields: c.fields,
                })
            }
            DeclKind::Rec(rec_idx) => {
                let r = &self.program.owned.recs[rec_idx as usize];
                AuditDeclKind::Rec(AuditRec {
                    num_params: r.params,
                    num_indices: r.indices,
                    num_motives: r.motives,
                    num_minors: r.minors,
                    k: r.k,
                    all: &r.all,
                    rules: &r.rules,
                })
            }
        };
        AuditDecl {
            name: NameId(entry.name),
            level_params: self.program.decl_lists.get(entry.params),
            ty: AuditExpr(entry.ty),
            kind,
        }
    }

    fn build_extra_decl(&self, entry: DeclEntry, extra: &'a AuditExtraDecls) -> AuditDecl<'a> {
        let kind = match entry.kind {
            DeclKind::Axiom => AuditDeclKind::Axiom,
            DeclKind::Def { rhs, .. } => AuditDeclKind::Def {
                rhs: AuditExpr(rhs),
            },
            DeclKind::Thm(rhs) => AuditDeclKind::Thm {
                rhs: AuditExpr(rhs),
            },
            DeclKind::Opaque(rhs) => AuditDeclKind::Opaque {
                rhs: AuditExpr(rhs),
            },
            DeclKind::Quot(q) => AuditDeclKind::Quot(q),
            DeclKind::Ind(ind_idx) => {
                let ind = &extra.inds[ind_idx as usize];
                AuditDeclKind::Ind(AuditInd {
                    num_params: ind.params,
                    num_indices: ind.indices,
                    num_nested: ind.nested,
                    is_rec: ind.rec,
                    is_reflexive: ind.reflexive,
                    ctors: &ind.ctors,
                    all: &ind.all,
                })
            }
            DeclKind::Ctor(ctor_idx) => {
                let c = extra.ctors[ctor_idx as usize];
                AuditDeclKind::Ctor(AuditCtor {
                    induct: NameId(c.induct),
                    cidx: c.idx,
                    num_params: c.params,
                    num_fields: c.fields,
                })
            }
            DeclKind::Rec(rec_idx) => {
                let r = &extra.recs[rec_idx as usize];
                AuditDeclKind::Rec(AuditRec {
                    num_params: r.params,
                    num_indices: r.indices,
                    num_motives: r.motives,
                    num_minors: r.minors,
                    k: r.k,
                    all: &r.all,
                    rules: &r.rules,
                })
            }
        };
        AuditDecl {
            name: NameId(entry.name),
            level_params: self.program.decl_lists.get(entry.params),
            ty: AuditExpr(entry.ty),
            kind,
        }
    }

    #[inline]
    pub fn expr_kind(&self, e: AuditExpr) -> Option<AuditExprKind<'a>> {
        let &node = self.program.nodes.get(e.0 as usize)?;
        Some(match node.tag() {
            TAG_SORT => AuditExprKind::Sort(LevelId(node.b())),
            TAG_BVAR => AuditExprKind::BVar(node.b()),
            TAG_CONST => AuditExprKind::Const {
                name: NameId(node.a()),
                levels: self.program.lists.get(node.b()),
            },
            TAG_APP => AuditExprKind::App(AuditExpr(node.a()), AuditExpr(node.b())),
            TAG_PI => AuditExprKind::Pi(AuditExpr(node.a()), AuditExpr(node.b())),
            TAG_LAM => AuditExprKind::Lam(AuditExpr(node.a()), AuditExpr(node.b())),
            _ => AuditExprKind::Other,
        })
    }

    /// True iff `e` contains no loose bound variables (`loose_bvar_range == 0`).
    pub fn expr_is_closed_bvars(&self, e: AuditExpr) -> bool {
        crate::prim_cert::expr_is_closed_bvars(self.program, e.0)
    }

    /// Run pure non-native symbolic certification over all present `Nat.*` binary operators.
    pub fn certify_nat_ops(&self) -> CertifiedNatOps {
        #[cfg(feature = "prim-cert")]
        {
            let mut prim = Primitives::new_uncertified(self.program);
            crate::prim_cert::certify_primitives(
                self.program,
                &mut prim,
                2_000_000,
                crate::MAX_HEAP_VALS,
            )
        }
        #[cfg(not(feature = "prim-cert"))]
        {
            CertifiedNatOps
        }
    }

    pub fn with_eval<R>(&self, f: impl FnOnce(AuditEval<'_>) -> R) -> R {
        let mut prim = Primitives::new_uncertified(self.program);
        prim.clear_ops();
        let naturals = SharedNaturals::default();
        let mut c = Check::new(self.program, prim, &naturals);
        c.limit = u32::MAX;
        c.allow_partials = false;
        let eval = AuditEval { c, next_token: 1 };
        f(eval)
    }
}

pub struct AuditProgram {
    owned: OwnedProgram,
}

impl AuditProgram {
    pub fn from_arena_subset(
        arena: &GlobalArena,
        ordered_decls: &[DeclId],
    ) -> Result<Self, KernelError> {
        let owned = OwnedProgram::from_arena_subset(arena, ordered_decls)
            .map_err(super::V2Error::into_kernel_error)?;
        Ok(Self { owned })
    }

    pub fn with_view<R>(
        &self,
        arena: &GlobalArena,
        f: impl FnOnce(&AuditProgramView<'_>) -> R,
    ) -> R {
        let view = self.owned.view(arena);
        let audit_view = AuditProgramView::new(&view);
        f(&audit_view)
    }
}

pub struct AuditEval<'a> {
    c: Check<'a>,
    next_token: u32,
}

impl AuditEval<'_> {
    pub fn check_quotient_eq(&mut self) -> Result<(), KernelError> {
        self.c
            .quotient_eq()
            .map(|_| ())
            .map_err(|e| KernelError::new("BUILTINS_PIN_ERROR", format!("{:?}", e.into_outcome())))
    }

    pub fn check_quot_decl(
        &mut self,
        name: NameId,
        kind: QuotKind,
        label: &str,
    ) -> Result<(), KernelError> {
        let d_entry = self.c.p.get(name.0).ok_or_else(|| {
            KernelError::new(
                "BUILTINS_PIN_ERROR",
                format!("`{label}` missing from scoped program"),
            )
        })?;
        let (_, env) = self.c.fresh(*d_entry);
        let ty_v = self.c.eval(d_entry.ty, env).map_err(|e| {
            KernelError::new(
                "BUILTINS_PIN_ERROR",
                format!("`{label}` type eval failed: {:?}", e.into_outcome()),
            )
        })?;
        self.c.quotient(*d_entry, kind, ty_v).map_err(|e| {
            KernelError::new(
                "BUILTINS_PIN_ERROR",
                format!("`{label}` failed pin check: {:?}", e.into_outcome()),
            )
        })
    }

    pub fn enable_nat_op(&mut self, name: NameId, op: NatOp) {
        self.c.prim.insert_op(name.0, op);
    }

    pub fn clear_heap(&mut self) {
        self.c.h.clear();
    }

    #[inline]
    pub fn level_one(&mut self) -> U {
        self.c.h.levels.succ(0)
    }

    #[inline]
    pub fn mk_sort(&mut self, u: U) -> AuditVal {
        AuditVal(self.c.v(Val::Sort(u)))
    }

    #[inline]
    pub fn mk_const(&mut self, name: NameId, levels: &[U]) -> AuditVal {
        let us = if levels.is_empty() {
            0
        } else {
            self.c.h.levels.intern_list(levels)
        };
        AuditVal(self.c.v(Val::Const(name.0, us)))
    }

    #[inline]
    pub fn mk_app(&mut self, f: AuditVal, a: AuditVal) -> AuditVal {
        AuditVal(self.c.app(f.0, a.0))
    }

    #[inline]
    pub fn mk_proj(&mut self, struct_n: NameId, idx: u32, obj: AuditVal) -> AuditVal {
        AuditVal(self.c.v(Val::Proj(struct_n.0, idx, obj.0)))
    }

    #[inline]
    pub fn mk_nat_u64(&mut self, k: u64) -> AuditVal {
        AuditVal(self.c.v(Val::Small(k)))
    }

    #[inline]
    pub fn push_local(&mut self, ty: AuditVal) -> AuditVal {
        let tok = self.next_token;
        self.next_token = self.next_token.wrapping_add(1).max(1);
        AuditVal(self.c.v(Val::Local(ABS | tok, ty.0)))
    }

    #[inline]
    pub fn mk_pi(&mut self, local_v: AuditVal, body: AuditVal) -> AuditVal {
        AuditVal(self.c.abstract_pi(local_v.0, body.0))
    }

    #[inline]
    pub fn mk_lam(&mut self, local_v: AuditVal, body: AuditVal) -> AuditVal {
        AuditVal(self.c.abstract_lam(local_v.0, body.0))
    }

    #[inline]
    pub fn expect_forall(&self, ty: AuditVal) -> Option<(AuditVal, AuditScope)> {
        if let Val::Pi(d, s) = self.c.node(ty.0) {
            Some((AuditVal(d), AuditScope(s)))
        } else {
            None
        }
    }

    #[inline]
    pub fn inst(&mut self, scope: AuditScope, arg: AuditVal) -> Result<AuditVal, KernelError> {
        self.c.inst(scope.0, arg.0).map(AuditVal).map_err(|e| {
            KernelError::new(
                "BUILTINS_PIN_ERROR",
                format!("instantiation failed: {:?}", e.into_outcome()),
            )
        })
    }

    #[inline]
    pub fn eval_expr(&mut self, expr: AuditExpr) -> Result<AuditVal, KernelError> {
        if (expr.0 as usize) >= self.c.p.nodes.len() {
            return Err(KernelError::new(
                "BUILTINS_PIN_ERROR",
                "built-in expression missing from scoped program",
            ));
        }
        self.c.eval(expr.0, 0).map(AuditVal).map_err(|err| {
            KernelError::new(
                "BUILTINS_PIN_ERROR",
                format!("expr eval failed: {:?}", err.into_outcome()),
            )
        })
    }

    #[inline]
    pub fn whnf(&mut self, v: AuditVal) -> Result<AuditVal, KernelError> {
        self.c.steps = 0;
        self.c.depth = 0;
        self.c.budget = u64::MAX;
        self.c.in_speculate = false;
        self.c.whnf(v.0).map(AuditVal).map_err(|e| {
            KernelError::new(
                "BUILTINS_PIN_ERROR",
                format!("whnf failed: {:?}", e.into_outcome()),
            )
        })
    }

    #[inline]
    pub fn infer_type(&mut self, v: AuditVal) -> Result<AuditVal, KernelError> {
        self.c.steps = 0;
        self.c.depth = 0;
        self.c.budget = u64::MAX;
        self.c.in_speculate = false;
        self.c.known_type(v.0).map(AuditVal).map_err(|e| {
            KernelError::new(
                "BUILTINS_PIN_ERROR",
                format!("infer_type failed: {:?}", e.into_outcome()),
            )
        })
    }

    #[inline]
    pub fn is_prop_type(&mut self, ty: AuditVal) -> bool {
        self.c.steps = 0;
        self.c.depth = 0;
        self.c.budget = u64::MAX;
        self.c.in_speculate = false;
        self.c.prop(ty.0).unwrap_or(false)
    }

    #[inline]
    pub fn def_eq_ok(&mut self, lhs: AuditVal, rhs: AuditVal) -> bool {
        self.c.steps = 0;
        self.c.depth = 0;
        self.c.budget = u64::MAX;
        self.c.in_speculate = false;
        self.c.eq(lhs.0, rhs.0).unwrap_or(false)
    }

    #[inline]
    pub fn unwrap_spine(&self, v: AuditVal, out: &mut Vec<AuditVal>) -> AuditVal {
        out.clear();
        if let Val::App(f, ..) = self.c.node(v.0) {
            out.extend(self.c.slice(v.0).iter().copied().map(AuditVal));
            AuditVal(f)
        } else {
            v
        }
    }

    #[inline]
    pub fn head_const_name(&self, v: AuditVal) -> Option<NameId> {
        if let Val::Const(n, _) = self.c.node(v.0) {
            Some(NameId(n))
        } else {
            None
        }
    }

    #[inline]
    pub fn head_const_no_levels(&self, v: AuditVal) -> Option<NameId> {
        if let Val::Const(n, 0) = self.c.node(v.0) {
            Some(NameId(n))
        } else {
            None
        }
    }
}
