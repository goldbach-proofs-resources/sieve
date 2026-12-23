//! External ID tables (`IdMap`, `ExprIdMap`) and target sinks (`NdjsonSink`).
use super::{DENSE_ID_LIMIT, MAX_DENSE_GAP, UNSET_ID};
use crate::arena::intern::GlobalArena;
use crate::kernel::DirectProgramBuilder;
use crate::types::*;
use num_bigint::BigUint;
use rustc_hash::FxHashMap;

/// Hybrid external-ID (`u64`) -> internal arena ID (`u32`) mapper.
///
/// Sequential / dense / mildly-gapped IDs hit a flat `Vec<u32>` at array-index speed;
/// huge sparse external IDs fall back to `FxHashMap` without risking OOM.
pub(super) struct IdMap {
    dense: Vec<u32>,
    sparse: FxHashMap<u64, u32>,
    count: usize,
    kind: &'static str,
}

impl IdMap {
    pub(super) fn new(kind: &'static str, initial_cap: usize, pre_zero: Option<u32>) -> Self {
        let mut dense = Vec::new();
        let min_cap = usize::from(pre_zero.is_some());
        if dense.try_reserve(initial_cap.max(min_cap)).is_err() {
            dense.reserve(min_cap);
        }
        let mut count = 0;
        if let Some(z) = pre_zero {
            dense.push(z);
            count = 1;
        }
        Self {
            dense,
            sparse: FxHashMap::default(),
            count,
            kind,
        }
    }

    #[inline(always)]
    pub(super) fn get_dense(&self, ext: u64) -> Option<u32> {
        if ext < self.dense.len() as u64 {
            let v = self.dense[ext as usize];
            if v != UNSET_ID {
                return Some(v);
            }
        }
        None
    }

    #[inline]
    pub(super) fn get(&self, ext: u64, line_no: usize) -> Result<u32, KernelError> {
        if ext < self.dense.len() as u64 {
            let v = self.dense[ext as usize];
            if v != UNSET_ID {
                return Ok(v);
            }
        }
        if !self.sparse.is_empty() {
            if let Some(&v) = self.sparse.get(&ext) {
                return Ok(v);
            }
        }
        Err(KernelError::new(
            "PARSE_ERROR",
            format!("line {line_no}: undefined {} id {ext}", self.kind),
        ))
    }

    #[cold]
    fn duplicate_err(&self, ext: u64, line_no: usize) -> KernelError {
        KernelError::new(
            "PARSE_ERROR",
            format!("line {line_no}: duplicate {} id {ext}", self.kind),
        )
    }

    pub(super) fn init_dense_identity(&mut self, len: usize) {
        debug_assert!(self.dense.is_empty() && self.sparse.is_empty());
        self.dense.reserve(len);
        self.dense.extend(0..len as u32);
        self.count = len;
    }

    #[inline]
    pub(super) fn set(
        &mut self,
        ext: u64,
        internal: u32,
        line_no: usize,
    ) -> Result<(), KernelError> {
        if ext < DENSE_ID_LIMIT as u64 {
            let idx = ext as usize;
            if idx == self.dense.len() {
                if !self.sparse.is_empty() && self.sparse.contains_key(&ext) {
                    return Err(self.duplicate_err(ext, line_no));
                }
                self.dense.push(internal);
                self.count += 1;
                return Ok(());
            }
            if idx < self.dense.len() {
                if self.dense[idx] != UNSET_ID
                    || (!self.sparse.is_empty() && self.sparse.contains_key(&ext))
                {
                    return Err(self.duplicate_err(ext, line_no));
                }
                self.dense[idx] = internal;
                self.count += 1;
                return Ok(());
            }
            let max_dense_idx = (self.count + 4096).saturating_mul(8);
            if idx - self.dense.len() <= MAX_DENSE_GAP && idx < max_dense_idx {
                if !self.sparse.is_empty() && self.sparse.contains_key(&ext) {
                    return Err(self.duplicate_err(ext, line_no));
                }
                self.dense.resize(idx + 1, UNSET_ID);
                self.dense[idx] = internal;
                self.count += 1;
                return Ok(());
            }
        }
        if (ext < self.dense.len() as u64 && self.dense[ext as usize] != UNSET_ID)
            || self.sparse.insert(ext, internal).is_some()
        {
            return Err(self.duplicate_err(ext, line_no));
        }
        self.count += 1;
        Ok(())
    }
}

pub(super) struct ExprIdMap {
    /// When `Some(n)`, external `ie` IDs `0..n` map identically to `ExprId(0..n)` with
    /// zero backing table allocation. Falls back lazily to `IdMap` on any gap/sparse ID.
    pub(super) direct_len: Option<u32>,
    fallback: IdMap,
}

impl ExprIdMap {
    pub(super) fn new() -> Self {
        Self {
            direct_len: Some(0),
            fallback: IdMap::new("expr", 0, None),
        }
    }

    #[inline(always)]
    pub(super) fn get(&self, ext: u64, line_no: usize) -> Result<u32, KernelError> {
        if let Some(n) = self.direct_len {
            if ext < u64::from(n) {
                return Ok(ext as u32);
            }
            return Err(KernelError::new(
                "PARSE_ERROR",
                format!("line {line_no}: undefined expr id {ext}"),
            ));
        }
        self.fallback.get(ext, line_no)
    }

    #[inline(always)]
    pub(super) fn set(
        &mut self,
        ext: u64,
        internal: u32,
        line_no: usize,
    ) -> Result<(), KernelError> {
        if let Some(n) = self.direct_len {
            if ext == u64::from(n) && internal == n {
                self.direct_len = Some(n + 1);
                return Ok(());
            }
            if ext < u64::from(n) {
                return Err(self.fallback.duplicate_err(ext, line_no));
            }
            self.fallback.init_dense_identity(n as usize);
            self.direct_len = None;
        }
        self.fallback.set(ext, internal, line_no)
    }
}

/// Target sink abstraction for NDJSON decoding (`GlobalArena` or `DirectProgramBuilder`).
pub(super) trait NdjsonSink {
    fn set_format_version(&mut self, ver: Box<str>);
    fn intern_name_str(&mut self, parent: NameId, s: &str) -> Result<NameId, KernelError>;
    fn intern_name_num(&mut self, parent: NameId, n: u64) -> Result<NameId, KernelError>;
    fn intern_level(&mut self, node: LevelNode) -> Result<LevelId, KernelError>;
    fn push_bvar(&mut self, idx: u32) -> Result<ExprId, KernelError>;
    fn push_sort(&mut self, level: LevelId) -> Result<ExprId, KernelError>;
    fn push_const(&mut self, name: NameId, levels: &[LevelId]) -> Result<ExprId, KernelError>;
    fn push_const_0_fast(&mut self, name: u32) -> Option<u32>;
    fn push_const_1_fast(&mut self, name: u32, l0: u32) -> Option<u32>;
    fn push_const_2_fast(&mut self, name: u32, l0: u32, l1: u32) -> Option<u32>;
    fn push_app(&mut self, fn_id: ExprId, arg_id: ExprId) -> Result<ExprId, KernelError>;
    fn push_app_fast(&mut self, fn_id: u32, arg_id: u32) -> Option<u32>;
    fn push_lam(
        &mut self,
        binder_name: NameId,
        domain_ty: ExprId,
        body: ExprId,
        info: BinderInfo,
    ) -> Result<ExprId, KernelError>;
    fn push_lam_fast(
        &mut self,
        binder_name: NameId,
        domain_ty: u32,
        body: u32,
        info: BinderInfo,
    ) -> Option<u32>;
    fn push_forall(
        &mut self,
        binder_name: NameId,
        domain_ty: ExprId,
        body: ExprId,
        info: BinderInfo,
    ) -> Result<ExprId, KernelError>;
    fn push_forall_fast(
        &mut self,
        binder_name: NameId,
        domain_ty: u32,
        body: u32,
        info: BinderInfo,
    ) -> Option<u32>;
    fn push_let(
        &mut self,
        binder_name: NameId,
        ty: ExprId,
        val: ExprId,
        body: ExprId,
        non_dep: bool,
    ) -> Result<ExprId, KernelError>;
    fn push_nat_u64(&mut self, v: u64) -> Result<ExprId, KernelError>;
    fn push_nat_big(&mut self, v: &BigUint) -> Result<ExprId, KernelError>;
    fn push_str(&mut self, s: &str) -> Result<ExprId, KernelError>;
    fn push_bytes(&mut self, b: &[u8]) -> Result<ExprId, KernelError>;
    fn push_proj(
        &mut self,
        struct_name: NameId,
        field_idx: u32,
        struct_expr: ExprId,
    ) -> Result<ExprId, KernelError>;
    fn push_mdata(&mut self, inner: ExprId) -> Result<ExprId, KernelError>;
    fn push_axiom(&mut self, name: NameId, level_params: &[NameId], ty: ExprId, is_unsafe: bool);
    #[allow(clippy::too_many_arguments)]
    fn push_def(
        &mut self,
        name: NameId,
        level_params: &[NameId],
        ty: ExprId,
        val: ExprId,
        hints: ReducibilityHints,
        safety: DefinitionSafety,
        all: &[NameId],
    );
    fn push_thm(
        &mut self,
        name: NameId,
        level_params: &[NameId],
        ty: ExprId,
        val: ExprId,
        all: &[NameId],
    );
    fn push_opaque(
        &mut self,
        name: NameId,
        level_params: &[NameId],
        ty: ExprId,
        val: ExprId,
        is_unsafe: bool,
        all: &[NameId],
    );
    fn push_quot(&mut self, name: NameId, level_params: &[NameId], ty: ExprId, kind: QuotKind);
    fn push_inductive_block(
        &mut self,
        types: Vec<InductiveInfo>,
        type_flags: &[u8],
        ctors: Vec<ConstructorInfo>,
        recs: Vec<RecursorInfo>,
    );
}

impl NdjsonSink for GlobalArena {
    #[inline]
    fn set_format_version(&mut self, ver: Box<str>) {
        self.format_version = Some(ver);
    }

    #[inline]
    fn intern_name_str(&mut self, parent: NameId, s: &str) -> Result<NameId, KernelError> {
        Ok(GlobalArena::intern_name_str(self, parent, s))
    }

    #[inline]
    fn intern_name_num(&mut self, parent: NameId, n: u64) -> Result<NameId, KernelError> {
        Ok(GlobalArena::intern_name_num(self, parent, n))
    }

    #[inline]
    fn intern_level(&mut self, node: LevelNode) -> Result<LevelId, KernelError> {
        Ok(GlobalArena::intern_level(self, node))
    }

    #[inline]
    fn push_bvar(&mut self, idx: u32) -> Result<ExprId, KernelError> {
        Ok(self.push_uninterned_bvar(idx))
    }

    #[inline]
    fn push_sort(&mut self, level: LevelId) -> Result<ExprId, KernelError> {
        Ok(self.push_uninterned_sort(level))
    }

    #[inline]
    fn push_const(&mut self, name: NameId, levels: &[LevelId]) -> Result<ExprId, KernelError> {
        Ok(self.push_uninterned_const(name, levels))
    }

    #[inline(always)]
    fn push_const_0_fast(&mut self, name: u32) -> Option<u32> {
        Some(self.push_uninterned_const(NameId(name), &[]).0)
    }

    #[inline(always)]
    fn push_const_1_fast(&mut self, name: u32, l0: u32) -> Option<u32> {
        Some(self.push_uninterned_const(NameId(name), &[LevelId(l0)]).0)
    }

    #[inline(always)]
    fn push_const_2_fast(&mut self, name: u32, l0: u32, l1: u32) -> Option<u32> {
        Some(
            self.push_uninterned_const(NameId(name), &[LevelId(l0), LevelId(l1)])
                .0,
        )
    }

    #[inline]
    fn push_app(&mut self, fn_id: ExprId, arg_id: ExprId) -> Result<ExprId, KernelError> {
        Ok(self.push_uninterned_app(fn_id, arg_id))
    }

    #[inline(always)]
    fn push_app_fast(&mut self, fn_id: u32, arg_id: u32) -> Option<u32> {
        Some(self.push_uninterned_app(ExprId(fn_id), ExprId(arg_id)).0)
    }

    #[inline]
    fn push_lam(
        &mut self,
        binder_name: NameId,
        domain_ty: ExprId,
        body: ExprId,
        info: BinderInfo,
    ) -> Result<ExprId, KernelError> {
        Ok(self.push_uninterned_lam(binder_name, domain_ty, body, info))
    }

    #[inline(always)]
    fn push_lam_fast(
        &mut self,
        binder_name: NameId,
        domain_ty: u32,
        body: u32,
        info: BinderInfo,
    ) -> Option<u32> {
        Some(
            self.push_uninterned_lam(binder_name, ExprId(domain_ty), ExprId(body), info)
                .0,
        )
    }

    #[inline]
    fn push_forall(
        &mut self,
        binder_name: NameId,
        domain_ty: ExprId,
        body: ExprId,
        info: BinderInfo,
    ) -> Result<ExprId, KernelError> {
        Ok(self.push_uninterned_forall(binder_name, domain_ty, body, info))
    }

    #[inline(always)]
    fn push_forall_fast(
        &mut self,
        binder_name: NameId,
        domain_ty: u32,
        body: u32,
        info: BinderInfo,
    ) -> Option<u32> {
        Some(
            self.push_uninterned_forall(binder_name, ExprId(domain_ty), ExprId(body), info)
                .0,
        )
    }

    #[inline]
    fn push_let(
        &mut self,
        binder_name: NameId,
        ty: ExprId,
        val: ExprId,
        body: ExprId,
        non_dep: bool,
    ) -> Result<ExprId, KernelError> {
        Ok(self.push_uninterned_let(binder_name, ty, val, body, non_dep))
    }

    #[inline]
    fn push_nat_u64(&mut self, v: u64) -> Result<ExprId, KernelError> {
        Ok(self.push_uninterned_nat_u64(v))
    }

    #[inline]
    fn push_nat_big(&mut self, v: &BigUint) -> Result<ExprId, KernelError> {
        Ok(self.push_uninterned_nat_big(v))
    }

    #[inline]
    fn push_str(&mut self, s: &str) -> Result<ExprId, KernelError> {
        Ok(self.push_uninterned_str(s))
    }

    #[inline]
    fn push_bytes(&mut self, b: &[u8]) -> Result<ExprId, KernelError> {
        Ok(self.push_uninterned_bytes(b))
    }

    #[inline]
    fn push_proj(
        &mut self,
        struct_name: NameId,
        field_idx: u32,
        struct_expr: ExprId,
    ) -> Result<ExprId, KernelError> {
        Ok(self.push_uninterned_proj(struct_name, field_idx, struct_expr))
    }

    #[inline]
    fn push_mdata(&mut self, inner: ExprId) -> Result<ExprId, KernelError> {
        Ok(self.push_uninterned_mdata(inner))
    }

    #[inline]
    fn push_axiom(&mut self, name: NameId, level_params: &[NameId], ty: ExprId, is_unsafe: bool) {
        self.push_decl(Decl::Axiom {
            name,
            level_params: level_params.into(),
            ty,
            is_unsafe,
        });
    }

    #[inline]
    fn push_def(
        &mut self,
        name: NameId,
        level_params: &[NameId],
        ty: ExprId,
        val: ExprId,
        hints: ReducibilityHints,
        safety: DefinitionSafety,
        all: &[NameId],
    ) {
        self.push_decl(Decl::Definition {
            name,
            level_params: level_params.into(),
            ty,
            val,
            hints,
            safety,
            all: all.into(),
        });
    }

    #[inline]
    fn push_thm(
        &mut self,
        name: NameId,
        level_params: &[NameId],
        ty: ExprId,
        val: ExprId,
        all: &[NameId],
    ) {
        self.push_decl(Decl::Theorem {
            name,
            level_params: level_params.into(),
            ty,
            val,
            all: all.into(),
        });
    }

    #[inline]
    fn push_opaque(
        &mut self,
        name: NameId,
        level_params: &[NameId],
        ty: ExprId,
        val: ExprId,
        is_unsafe: bool,
        all: &[NameId],
    ) {
        self.push_decl(Decl::Opaque {
            name,
            level_params: level_params.into(),
            ty,
            val,
            is_unsafe,
            all: all.into(),
        });
    }

    #[inline]
    fn push_quot(&mut self, name: NameId, level_params: &[NameId], ty: ExprId, kind: QuotKind) {
        self.push_decl(Decl::Quot {
            name,
            level_params: level_params.into(),
            ty,
            kind,
        });
    }

    #[inline]
    fn push_inductive_block(
        &mut self,
        types: Vec<InductiveInfo>,
        type_flags: &[u8],
        ctors: Vec<ConstructorInfo>,
        recs: Vec<RecursorInfo>,
    ) {
        for (info, &flags) in types.iter().zip(type_flags.iter()) {
            if flags != 0 {
                self.set_ind_v320_flags(info.name, flags);
            }
        }
        GlobalArena::push_inductive_block(self, types, ctors, recs);
    }
}

impl NdjsonSink for DirectProgramBuilder {
    #[inline]
    fn set_format_version(&mut self, ver: Box<str>) {
        DirectProgramBuilder::set_format_version(self, ver);
    }

    #[inline]
    fn intern_name_str(&mut self, parent: NameId, s: &str) -> Result<NameId, KernelError> {
        DirectProgramBuilder::intern_name_str(self, parent, s)
    }

    #[inline]
    fn intern_name_num(&mut self, parent: NameId, n: u64) -> Result<NameId, KernelError> {
        DirectProgramBuilder::intern_name_num(self, parent, n)
    }

    #[inline]
    fn intern_level(&mut self, node: LevelNode) -> Result<LevelId, KernelError> {
        DirectProgramBuilder::intern_level(self, node)
    }

    #[inline]
    fn push_bvar(&mut self, idx: u32) -> Result<ExprId, KernelError> {
        DirectProgramBuilder::push_bvar(self, idx)
    }

    #[inline]
    fn push_sort(&mut self, level: LevelId) -> Result<ExprId, KernelError> {
        DirectProgramBuilder::push_sort(self, level)
    }

    #[inline]
    fn push_const(&mut self, name: NameId, levels: &[LevelId]) -> Result<ExprId, KernelError> {
        DirectProgramBuilder::push_const(self, name, levels)
    }

    #[inline(always)]
    fn push_const_0_fast(&mut self, name: u32) -> Option<u32> {
        DirectProgramBuilder::push_const_0_fast(self, name)
    }

    #[inline(always)]
    fn push_const_1_fast(&mut self, name: u32, l0: u32) -> Option<u32> {
        DirectProgramBuilder::push_const_1_fast(self, name, l0)
    }

    #[inline(always)]
    fn push_const_2_fast(&mut self, name: u32, l0: u32, l1: u32) -> Option<u32> {
        DirectProgramBuilder::push_const_2_fast(self, name, l0, l1)
    }

    #[inline]
    fn push_app(&mut self, fn_id: ExprId, arg_id: ExprId) -> Result<ExprId, KernelError> {
        DirectProgramBuilder::push_app(self, fn_id, arg_id)
    }

    #[inline(always)]
    fn push_app_fast(&mut self, fn_id: u32, arg_id: u32) -> Option<u32> {
        DirectProgramBuilder::push_app_fast(self, fn_id, arg_id)
    }

    #[inline]
    fn push_lam(
        &mut self,
        _binder_name: NameId,
        domain_ty: ExprId,
        body: ExprId,
        _info: BinderInfo,
    ) -> Result<ExprId, KernelError> {
        DirectProgramBuilder::push_lam(self, domain_ty, body)
    }

    #[inline(always)]
    fn push_lam_fast(
        &mut self,
        _binder_name: NameId,
        domain_ty: u32,
        body: u32,
        _info: BinderInfo,
    ) -> Option<u32> {
        DirectProgramBuilder::push_lam_fast(self, domain_ty, body)
    }

    #[inline]
    fn push_forall(
        &mut self,
        _binder_name: NameId,
        domain_ty: ExprId,
        body: ExprId,
        _info: BinderInfo,
    ) -> Result<ExprId, KernelError> {
        DirectProgramBuilder::push_forall(self, domain_ty, body)
    }

    #[inline(always)]
    fn push_forall_fast(
        &mut self,
        _binder_name: NameId,
        domain_ty: u32,
        body: u32,
        _info: BinderInfo,
    ) -> Option<u32> {
        DirectProgramBuilder::push_forall_fast(self, domain_ty, body)
    }

    #[inline]
    fn push_let(
        &mut self,
        _binder_name: NameId,
        ty: ExprId,
        val: ExprId,
        body: ExprId,
        _non_dep: bool,
    ) -> Result<ExprId, KernelError> {
        DirectProgramBuilder::push_let(self, ty, val, body)
    }

    #[inline]
    fn push_nat_u64(&mut self, v: u64) -> Result<ExprId, KernelError> {
        DirectProgramBuilder::push_nat_u64(self, v)
    }

    #[inline]
    fn push_nat_big(&mut self, v: &BigUint) -> Result<ExprId, KernelError> {
        DirectProgramBuilder::push_nat_big(self, v)
    }

    #[inline]
    fn push_str(&mut self, s: &str) -> Result<ExprId, KernelError> {
        DirectProgramBuilder::push_str(self, s)
    }

    #[inline]
    fn push_bytes(&mut self, b: &[u8]) -> Result<ExprId, KernelError> {
        DirectProgramBuilder::push_bytes(self, b)
    }

    #[inline]
    fn push_proj(
        &mut self,
        struct_name: NameId,
        field_idx: u32,
        struct_expr: ExprId,
    ) -> Result<ExprId, KernelError> {
        DirectProgramBuilder::push_proj(self, struct_name, field_idx, struct_expr)
    }

    #[inline]
    fn push_mdata(&mut self, inner: ExprId) -> Result<ExprId, KernelError> {
        DirectProgramBuilder::push_mdata(self, inner)
    }

    #[inline]
    fn push_axiom(&mut self, name: NameId, level_params: &[NameId], ty: ExprId, is_unsafe: bool) {
        DirectProgramBuilder::push_axiom(self, name, level_params, ty, is_unsafe);
    }

    #[inline]
    fn push_def(
        &mut self,
        name: NameId,
        level_params: &[NameId],
        ty: ExprId,
        val: ExprId,
        hints: ReducibilityHints,
        safety: DefinitionSafety,
        all: &[NameId],
    ) {
        DirectProgramBuilder::push_def_with_all(
            self,
            name,
            level_params,
            ty,
            val,
            hints,
            safety,
            all,
        );
    }

    #[inline]
    fn push_thm(
        &mut self,
        name: NameId,
        level_params: &[NameId],
        ty: ExprId,
        val: ExprId,
        all: &[NameId],
    ) {
        DirectProgramBuilder::push_thm_with_all(self, name, level_params, ty, val, all);
    }

    #[inline]
    fn push_opaque(
        &mut self,
        name: NameId,
        level_params: &[NameId],
        ty: ExprId,
        val: ExprId,
        is_unsafe: bool,
        all: &[NameId],
    ) {
        DirectProgramBuilder::push_opaque_with_all(
            self,
            name,
            level_params,
            ty,
            val,
            is_unsafe,
            all,
        );
    }

    #[inline]
    fn push_quot(&mut self, name: NameId, level_params: &[NameId], ty: ExprId, kind: QuotKind) {
        DirectProgramBuilder::push_quot(self, name, level_params, ty, kind);
    }

    #[inline]
    fn push_inductive_block(
        &mut self,
        types: Vec<InductiveInfo>,
        type_flags: &[u8],
        ctors: Vec<ConstructorInfo>,
        recs: Vec<RecursorInfo>,
    ) {
        DirectProgramBuilder::push_inductive_block_with_flags(self, types, type_flags, ctors, recs);
    }
}
