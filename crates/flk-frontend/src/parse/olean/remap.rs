//! Unified arena remapping (`RemapBuf`) and public/private declaration reconciliation.
//!
//! Used by both parallel range merges (`olean::fast`) and private-module fallback
//! reconciliation (`olean::mod` / `olean::private`) without duplicating `Decl`, `NameId`,
//! `LevelId`, or `ExprId` remapping tables.
use crate::{
    arena::{intern::GlobalArena, names::NameRef},
    parse::{equiv::compare_common_decls, reexport::DeferredPropCheck},
    types::*,
};

type Result<T> = std::result::Result<T, KernelError>;

fn invalid(detail: &str) -> KernelError {
    KernelError::new("olean_format", detail)
}

/// Reusable remapping scratch buffers that map names, levels, expressions, and declarations
/// from a worker-local `GlobalArena` into a destination `GlobalArena`.
///
/// Supports both:
/// - [`Self::remap_into`]: consuming `src` by value (moving unique `Box<str>` allocations and
///   using O(1) bulk-append when `dst` is uninterned);
/// - [`Self::remap_borrowed`]: borrowing `src` without consuming it (needed when comparing
///   `public` against `private` before applying stub upgrades in [`reconcile`]).
pub(super) struct RemapBuf {
    names: Vec<NameId>,
    levels: Vec<LevelId>,
    exprs: Vec<ExprId>,
    expr_offset: Option<u32>,
    const_levels: Vec<LevelId>,
}

pub(super) struct RemapResult {
    pub(super) start: usize,
    pub(super) first_block: usize,
    pub(super) has_duplicates: bool,
    pub(super) axiom_upgrades: usize,
}

#[inline]
fn reserve_tight<T>(v: &mut Vec<T>, extra: usize, max_slack: usize) {
    let need = v.len().saturating_add(extra);
    if v.capacity() < need {
        // Grow by ~1.25x (capped at `max_slack`) instead of Rust's 2x doubling so large
        // `.olean` closures avoid multi-hundred-MiB over-allocation spikes on tail merges.
        let slack = (need / 4).min(max_slack).max(16_384);
        v.reserve_exact(extra.saturating_add(slack));
    }
}

impl RemapBuf {
    pub(super) fn new() -> Self {
        Self {
            names: Vec::new(),
            levels: Vec::new(),
            exprs: Vec::new(),
            expr_offset: None,
            const_levels: Vec::new(),
        }
    }

    #[inline]
    pub(super) fn name(&self, n: NameId) -> NameId {
        self.names[n.0 as usize]
    }

    #[inline]
    fn level(&self, u: LevelId) -> LevelId {
        self.levels[u.0 as usize]
    }

    #[inline]
    fn expr(&self, e: ExprId) -> ExprId {
        match self.expr_offset {
            Some(base) => ExprId(e.0 + base),
            None => self.exprs[e.0 as usize],
        }
    }

    fn remap_names(&self, list: &mut [NameId]) {
        for n in list {
            *n = self.name(*n);
        }
    }

    fn remap_common(&self, name: &mut NameId, params: &mut [NameId], ty: &mut ExprId) {
        *name = self.name(*name);
        self.remap_names(params);
        *ty = self.expr(*ty);
    }

    pub(super) fn remap_decl(&self, d: &mut Decl) {
        match d {
            Decl::Axiom {
                name,
                level_params,
                ty,
                ..
            }
            | Decl::Quot {
                name,
                level_params,
                ty,
                ..
            } => self.remap_common(name, level_params, ty),
            Decl::Definition {
                name,
                level_params,
                ty,
                val,
                all,
                ..
            }
            | Decl::Theorem {
                name,
                level_params,
                ty,
                val,
                all,
            }
            | Decl::Opaque {
                name,
                level_params,
                ty,
                val,
                all,
                ..
            } => {
                self.remap_common(name, level_params, ty);
                *val = self.expr(*val);
                self.remap_names(all);
            }
            Decl::Inductive(i) => {
                self.remap_common(&mut i.name, &mut i.level_params, &mut i.ty);
                self.remap_names(&mut i.all);
                self.remap_names(&mut i.ctors);
            }
            Decl::Constructor(c) => {
                self.remap_common(&mut c.name, &mut c.level_params, &mut c.ty);
                c.indep_ind = self.name(c.indep_ind);
            }
            Decl::Recursor(r) => {
                self.remap_common(&mut r.name, &mut r.level_params, &mut r.ty);
                self.remap_names(&mut r.all);
                for rule in &mut r.rules {
                    rule.ctor = self.name(rule.ctor);
                    rule.rhs = self.expr(rule.rhs);
                }
            }
        }
    }

    fn remap_levels(&mut self, src: &GlobalArena, dst: &mut GlobalArena) {
        self.levels.clear();
        self.levels.reserve(src.levels.len());
        for &l in &src.levels {
            let remapped = match l {
                LevelNode::Zero => LevelNode::Zero,
                LevelNode::Succ(u) => LevelNode::Succ(self.level(u)),
                LevelNode::Max(u, v) => LevelNode::Max(self.level(u), self.level(v)),
                LevelNode::IMax(u, v) => LevelNode::IMax(self.level(u), self.level(v)),
                LevelNode::Param(n) => LevelNode::Param(self.name(n)),
            };
            self.levels.push(dst.intern_level(remapped));
        }
    }

    fn remap_exprs_interned(&mut self, src: &GlobalArena, dst: &mut GlobalArena) {
        self.expr_offset = None;
        self.exprs.clear();
        self.exprs.reserve(src.num_exprs());
        for i in 0..src.num_exprs() {
            let id = ExprId(i as u32);
            let e = src.get_expr(id);
            let out = match e.tag {
                ExprTag::BVar => dst.intern_bvar(e.a),
                ExprTag::Sort => dst.intern_sort(self.level(LevelId(e.a))),
                ExprTag::Const => {
                    let name = self.name(NameId(e.a));
                    let lvls = src.get_const_levels(id);
                    match lvls.as_u32_slice() {
                        [] => dst.intern_const(name, &[]),
                        [u] => dst.intern_const(name, &[self.level(LevelId(*u))]),
                        slice => {
                            let levels = &self.levels;
                            self.const_levels.clear();
                            self.const_levels
                                .extend(slice.iter().map(|&u| levels[u as usize]));
                            dst.intern_const(name, &self.const_levels)
                        }
                    }
                }
                ExprTag::App => dst.intern_app(self.exprs[e.a as usize], self.exprs[e.b as usize]),
                ExprTag::Lam => {
                    let b = src.get_expr_binder(id).unwrap_or(ColdBinder {
                        name: NameId::ANONYMOUS,
                        info: BinderInfo::Default,
                    });
                    dst.intern_lam(
                        self.name(b.name),
                        self.exprs[e.a as usize],
                        self.exprs[e.b as usize],
                        b.info,
                    )
                }
                ExprTag::ForallE => {
                    let b = src.get_expr_binder(id).unwrap_or(ColdBinder {
                        name: NameId::ANONYMOUS,
                        info: BinderInfo::Default,
                    });
                    dst.intern_forall(
                        self.name(b.name),
                        self.exprs[e.a as usize],
                        self.exprs[e.b as usize],
                        b.info,
                    )
                }
                ExprTag::LetE => dst.intern_let(
                    NameId::ANONYMOUS,
                    self.exprs[e.a as usize],
                    self.exprs[e.b as usize],
                    self.exprs[e.c as usize],
                    e.flags & expr_flags::NON_DEP_LET != 0,
                ),
                ExprTag::LitNat => match src.get_lit_nat_u64(id) {
                    Some(n) => dst.intern_nat_u64(n),
                    None => {
                        dst.intern_nat_big(src.get_lit_bignat(id).expect("validated big literal"))
                    }
                },
                ExprTag::LitStr => dst.intern_str(src.get_lit_str(id)),
                ExprTag::LitBytes => dst.intern_bytes(src.get_lit_bytes(id)),
                ExprTag::MData => dst.intern_mdata(self.exprs[e.a as usize]),
                ExprTag::Proj => {
                    dst.intern_proj(self.name(NameId(e.a)), e.b, self.exprs[e.c as usize])
                }
                ExprTag::FVar => dst.intern_fvar(FVarId(e.a)),
            };
            self.exprs.push(out);
        }
    }

    /// Populate name/level/expression mappings from a borrowed `src` into `dst` without
    /// consuming `src` (preserves child-first insertion order and first-seen binder annotations).
    pub(super) fn remap_borrowed(&mut self, src: &GlobalArena, dst: &mut GlobalArena) {
        self.names.clear();
        self.names.reserve(src.num_names());
        for n in &src.names {
            let id = match n {
                NameRef::Anonymous => NameId::ANONYMOUS,
                NameRef::Num { parent, n } => dst.intern_name_num(self.name(parent), n),
                NameRef::Str { parent, s } => dst.intern_name_str(self.name(parent), s),
            };
            self.names.push(id);
        }
        self.remap_levels(src, dst);
        if dst.is_uninterned_exprs() {
            self.expr_offset = None;
            self.exprs.clear();
            self.exprs.reserve(src.num_exprs());
            for i in 0..src.num_exprs() {
                let id = ExprId(i as u32);
                let e = src.get_expr(id);
                let out = match e.tag {
                    ExprTag::BVar => dst.push_uninterned_bvar(e.a),
                    ExprTag::Sort => dst.push_uninterned_sort(self.level(LevelId(e.a))),
                    ExprTag::Const => {
                        let name = self.name(NameId(e.a));
                        self.const_levels.clear();
                        let levels = &self.levels;
                        self.const_levels.extend(
                            src.get_const_levels(id)
                                .iter()
                                .map(|u| levels[u.0 as usize]),
                        );
                        dst.push_uninterned_const(name, &self.const_levels)
                    }
                    ExprTag::App => {
                        dst.push_uninterned_app(self.exprs[e.a as usize], self.exprs[e.b as usize])
                    }
                    ExprTag::Lam | ExprTag::ForallE => {
                        let b = src.get_expr_binder(id).unwrap_or(ColdBinder {
                            name: NameId::ANONYMOUS,
                            info: BinderInfo::Default,
                        });
                        let n = self.name(b.name);
                        if e.tag == ExprTag::Lam {
                            dst.push_uninterned_lam(
                                n,
                                self.exprs[e.a as usize],
                                self.exprs[e.b as usize],
                                b.info,
                            )
                        } else {
                            dst.push_uninterned_forall(
                                n,
                                self.exprs[e.a as usize],
                                self.exprs[e.b as usize],
                                b.info,
                            )
                        }
                    }
                    ExprTag::LetE => dst.push_uninterned_let(
                        NameId::ANONYMOUS,
                        self.exprs[e.a as usize],
                        self.exprs[e.b as usize],
                        self.exprs[e.c as usize],
                        e.flags & expr_flags::NON_DEP_LET != 0,
                    ),
                    ExprTag::LitNat => match src.get_lit_nat_u64(id) {
                        Some(n) => dst.push_uninterned_nat_u64(n),
                        None => dst.push_uninterned_nat_big(
                            src.get_lit_bignat(id).expect("validated big literal"),
                        ),
                    },
                    ExprTag::LitStr => dst.push_uninterned_str(src.get_lit_str(id)),
                    ExprTag::LitBytes => dst.push_uninterned_bytes(src.get_lit_bytes(id)),
                    ExprTag::MData => dst.push_uninterned_mdata(self.exprs[e.a as usize]),
                    ExprTag::Proj => dst.push_uninterned_proj(
                        self.name(NameId(e.a)),
                        e.b,
                        self.exprs[e.c as usize],
                    ),
                    ExprTag::FVar => dst.push_uninterned_fvar(FVarId(e.a)),
                };
                self.exprs.push(out);
            }
        } else {
            self.remap_exprs_interned(src, dst);
        }
    }

    pub(super) fn remap_into(
        &mut self,
        dst: &mut GlobalArena,
        mut src: GlobalArena,
    ) -> Result<RemapResult> {
        let start = dst.num_decls();
        if start
            .checked_add(src.num_decls())
            .is_none_or(|end| end > u32::MAX as usize)
        {
            return Err(invalid("too many declarations for global arena"));
        }
        if (dst.num_decls() > 0 || dst.format_version.is_some())
            && (src.num_decls() > 0 || src.format_version.is_some())
            && (dst.format_version.as_deref() == Some("3.2.0"))
                != (src.format_version.as_deref() == Some("3.2.0"))
        {
            return Err(KernelError::new(
                "olean_format_version_mismatch",
                "cannot merge .olean v5 (v3.2.0) and pre-v5 arenas",
            ));
        }
        let first_block = dst.inductive_blocks.len();

        self.names.clear();
        self.names.reserve(src.names.len());
        for n in &src.names {
            let id = match n {
                NameRef::Anonymous => NameId::ANONYMOUS,
                NameRef::Num { parent, n } => dst.intern_name_num(self.name(parent), n),
                NameRef::Str { parent, s } => dst.intern_name_str(self.name(parent), s),
            };
            self.names.push(id);
        }

        self.remap_levels(&src, dst);

        if dst.is_uninterned_exprs() {
            self.exprs.clear();
            reserve_tight(&mut dst.exprs.nodes, src.exprs.nodes.len(), 2 * 1024 * 1024);
            reserve_tight(
                &mut dst.expr_wide.binder_entries,
                src.expr_wide.binder_entries.len(),
                512 * 1024,
            );
            reserve_tight(&mut dst.cold_binders, src.cold_binders.len(), 512 * 1024);
            let base = dst.append_uninterned_exprs_bulk(&mut src, &self.names, &self.levels)?;
            self.expr_offset = Some(base);
        } else {
            self.remap_exprs_interned(&src, dst);
        }

        if dst.format_version.is_none() {
            dst.format_version = src.format_version.take();
        }
        if !src.ind_v320_flags.is_empty() {
            for (name, flags) in std::mem::take(&mut src.ind_v320_flags) {
                dst.set_ind_v320_flags(self.name(name), flags);
            }
        }
        let src_decls = std::mem::take(&mut src.decls);
        reserve_tight(&mut dst.decls, src_decls.len(), 65_536);
        let mut has_duplicates = false;
        let mut axiom_upgrades = 0usize;
        for mut d in src_decls {
            self.remap_decl(&mut d);
            let id = DeclId(dst.decls.len() as u32);
            if let Some(&existing_id) = dst.decl_by_name.get(&d.name()) {
                has_duplicates = true;
                if matches!(dst.decls[existing_id.0 as usize], Decl::Axiom { .. })
                    && matches!(d, Decl::Theorem { .. })
                {
                    axiom_upgrades += 1;
                }
            } else {
                dst.decl_by_name.insert(d.name(), id);
            }
            dst.decls.push(d);
        }
        let src_blocks = std::mem::take(&mut src.inductive_blocks);
        dst.inductive_blocks.reserve(src_blocks.len());
        for mut span in src_blocks {
            for edge in [
                &mut span.types_start,
                &mut span.types_end,
                &mut span.ctors_start,
                &mut span.ctors_end,
                &mut span.recs_start,
                &mut span.recs_end,
            ] {
                *edge += start as u32;
            }
            dst.inductive_blocks.push(span);
        }
        let src_extras = std::mem::take(&mut src.extra_theorems);
        dst.extra_theorems.reserve(src_extras.len());
        for mut d in src_extras {
            self.remap_decl(&mut d);
            dst.extra_theorems.push(d);
        }
        drop(src);
        Ok(RemapResult {
            start,
            first_block,
            has_duplicates,
            axiom_upgrades,
        })
    }

    pub(super) fn remap_checks(&self, checks: &mut [DeferredPropCheck]) {
        for c in checks {
            c.name = self.name(c.name);
            c.ty = self.expr(c.ty);
        }
    }
}

pub(super) fn stub_signature(d: &Decl) -> Option<(ExprId, &[NameId], bool)> {
    let (level_params, ty, is_unsafe) = match d {
        Decl::Theorem {
            level_params, ty, ..
        } => (level_params, ty, false),
        Decl::Definition {
            level_params,
            ty,
            safety,
            ..
        } => (level_params, ty, *safety != DefinitionSafety::Safe),
        Decl::Opaque {
            level_params,
            ty,
            is_unsafe,
            ..
        } => (level_params, ty, *is_unsafe),
        Decl::Axiom { .. }
        | Decl::Quot { .. }
        | Decl::Inductive(_)
        | Decl::Constructor(_)
        | Decl::Recursor(_) => return None,
    };
    Some((*ty, level_params, is_unsafe))
}

pub(super) fn reconcile(public: &mut GlobalArena, mut private: GlobalArena) -> Result<usize> {
    if (public.num_decls() > 0 || public.format_version.is_some())
        && (private.num_decls() > 0 || private.format_version.is_some())
        && (public.format_version.as_deref() == Some("3.2.0"))
            != (private.format_version.as_deref() == Some("3.2.0"))
    {
        return Err(KernelError::new(
            "olean_format_version_mismatch",
            "cannot reconcile .olean v5 (v3.2.0) and pre-v5 parts",
        ));
    }
    let mut map = RemapBuf::new();
    map.remap_borrowed(&private, public);
    let mut upgrades = Vec::new();
    // Compare each candidate's own signature in its own arena. Restore bodies only
    // after all common declarations and block memberships have passed.
    for (index, d) in private.decls.iter_mut().enumerate() {
        if public
            .get_decl_id(map.name(d.name()))
            .is_some_and(|id| matches!(public.get_decl(id), Decl::Axiom { .. }))
        {
            if let Some((ty, params, is_unsafe)) = stub_signature(d) {
                let stub = Decl::Axiom {
                    name: d.name(),
                    ty,
                    level_params: params.into(),
                    is_unsafe,
                };
                upgrades.push((index, std::mem::replace(d, stub)))
            }
        }
    }
    compare_common_decls(public, &private)
        .map_err(|e| KernelError::new("olean_private_conflict", e.to_string()))?;
    let count = upgrades.len();
    for (i, full) in upgrades {
        private.decls[i] = full
    }
    if public
        .num_decls()
        .checked_add(private.num_decls())
        .is_none_or(|v| v > u32::MAX as usize)
    {
        return Err(invalid("too many declarations"));
    }
    if public.format_version.is_none() {
        public.format_version = private.format_version.take();
    }
    if !private.ind_v320_flags.is_empty() {
        for (name, flags) in std::mem::take(&mut private.ind_v320_flags) {
            public.set_ind_v320_flags(map.name(name), flags);
        }
    }
    let mut boundaries = Vec::with_capacity(private.num_decls() + 1);
    for mut d in private.decls {
        boundaries.push(public.num_decls() as u32);
        let existing = public.get_decl_id(map.name(d.name()));
        if let Some(id) = existing {
            if !matches!(public.get_decl(id), Decl::Axiom { .. })
                || !matches!(
                    d,
                    Decl::Definition { .. } | Decl::Theorem { .. } | Decl::Opaque { .. }
                )
            {
                continue;
            }
        }
        map.remap_decl(&mut d);
        public.push_decl(d);
        if let Some(id) = existing {
            // push_decl appends and retains the first name index.
            public.decls.swap_remove(id.0 as usize);
        }
    }
    boundaries.push(public.num_decls() as u32);
    for mut s in private.inductive_blocks {
        if boundaries[s.types_start as usize] == boundaries[s.recs_end as usize] {
            continue;
        }
        for edge in [
            &mut s.types_start,
            &mut s.types_end,
            &mut s.ctors_start,
            &mut s.ctors_end,
            &mut s.recs_start,
            &mut s.recs_end,
        ] {
            *edge = boundaries[*edge as usize]
        }
        public.inductive_blocks.push(s);
    }
    Ok(count)
}
