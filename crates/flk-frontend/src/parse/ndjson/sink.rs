//! External ID tables (`IdMap`, `ExprIdMap`) and target sinks (`NdjsonSink`).
use super::{DENSE_ID_LIMIT, MAX_DENSE_GAP, UNSET_ID};
use crate::arena::intern::GlobalArena;
use crate::kernel::{DirectAppWriter, DirectProgramBuilder};
use crate::types::*;
use num_bigint::BigUint;
use rustc_hash::FxHashMap;

/// Hybrid external-ID (`u64`) -> internal arena ID (`u32`) mapper.
///
/// When `direct_len == Some(n)`, sequential external IDs `0..n` map identically to
/// internal IDs `0..n` with zero `Vec<u32>` allocation (eliminating `name_map.dense`
/// and `level_map.dense` on canonical `lean4export` streams). Falls back lazily to
/// dense `Vec<u32>` / sparse `FxHashMap` on any gap, deduplicated internal ID, or
/// sparse external ID.
pub(super) struct IdMap {
    direct_len: Option<u32>,
    dense: Vec<u32>,
    sparse: FxHashMap<u64, u32>,
    count: usize,
    initial_cap: usize,
    kind: &'static str,
}

impl IdMap {
    pub(super) fn new(kind: &'static str, initial_cap: usize, pre_zero: Option<u32>) -> Self {
        match pre_zero {
            Some(0) => Self {
                direct_len: Some(1),
                dense: Vec::new(),
                sparse: FxHashMap::default(),
                count: 1,
                initial_cap,
                kind,
            },
            None => Self {
                direct_len: Some(0),
                dense: Vec::new(),
                sparse: FxHashMap::default(),
                count: 0,
                initial_cap,
                kind,
            },
            Some(z) => {
                let mut dense = Vec::new();
                if dense.try_reserve(initial_cap.max(1)).is_err() {
                    dense.reserve(1);
                }
                dense.push(z);
                Self {
                    direct_len: None,
                    dense,
                    sparse: FxHashMap::default(),
                    count: 1,
                    initial_cap: 0,
                    kind,
                }
            }
        }
    }

    #[cold]
    fn materialize_direct(&mut self, len: usize) {
        debug_assert!(self.dense.is_empty() && self.sparse.is_empty());
        let cap = len.max(self.initial_cap);
        if self.dense.try_reserve(cap).is_err() {
            self.dense.reserve(len);
        }
        self.dense.extend(0..len as u32);
        self.count = len;
        self.direct_len = None;
    }

    #[inline(always)]
    pub(super) fn direct_len(&self) -> Option<u32> {
        self.direct_len
    }

    /// Fast-path registration when `self.direct_len == Some(ext)`.
    /// Caller has already verified `self.direct_len == Some(ext)` so `ext` cannot duplicate an
    /// existing ID. If `internal == ext`, advances `direct_len` in 2 instructions and returns
    /// `true`; otherwise (semantic deduplication `internal < ext` or `ext == UNSET_ID`)
    /// materializes the dense table cleanly and returns `false`.
    #[inline(always)]
    pub(super) fn set_direct_unchecked_fresh(&mut self, ext: u32, internal: u32) -> bool {
        debug_assert_eq!(self.direct_len, Some(ext));
        if internal == ext && ext < UNSET_ID {
            self.direct_len = Some(ext + 1);
            self.count = (ext as usize) + 1;
            return true;
        }
        self.materialize_direct(ext as usize);
        if (ext as usize) < DENSE_ID_LIMIT {
            debug_assert_eq!(ext as usize, self.dense.len());
            self.dense.push(internal);
        } else {
            self.sparse.insert(u64::from(ext), internal);
        }
        self.count += 1;
        false
    }

    #[inline(always)]
    pub(super) fn get_dense(&self, ext: u64) -> Option<u32> {
        if let Some(n) = self.direct_len {
            return (ext < u64::from(n)).then_some(ext as u32);
        }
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
        if let Some(n) = self.direct_len {
            if ext < u64::from(n) {
                return Ok(ext as u32);
            }
            return Err(KernelError::new(
                "PARSE_ERROR",
                format!("line {line_no}: undefined {} id {ext}", self.kind),
            ));
        }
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

    #[inline]
    pub(super) fn init_suffix_after_prefix(&mut self, prefix_len: usize) {
        debug_assert!(self.dense.is_empty() && self.sparse.is_empty());
        self.direct_len = None;
        self.count = prefix_len;
    }

    #[inline]
    pub(super) fn get_with_prefix(
        &self,
        ext: u64,
        prefix: u32,
        line_no: usize,
    ) -> Result<u32, KernelError> {
        let p64 = u64::from(prefix);
        if ext < p64 {
            return Ok(ext as u32);
        }
        let rel = ext - p64;
        if rel < self.dense.len() as u64 {
            let v = self.dense[rel as usize];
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

    #[inline]
    pub(super) fn set_with_prefix(
        &mut self,
        ext: u64,
        internal: u32,
        prefix: u32,
        line_no: usize,
    ) -> Result<(), KernelError> {
        let p64 = u64::from(prefix);
        if ext < p64 {
            return Err(self.duplicate_err(ext, line_no));
        }
        if ext < DENSE_ID_LIMIT as u64 {
            let abs_idx = ext as usize;
            let rel_idx = (ext - p64) as usize;
            if rel_idx == self.dense.len() {
                if !self.sparse.is_empty() && self.sparse.contains_key(&ext) {
                    return Err(self.duplicate_err(ext, line_no));
                }
                self.dense.push(internal);
                self.count += 1;
                return Ok(());
            }
            if rel_idx < self.dense.len() {
                if self.dense[rel_idx] != UNSET_ID
                    || (!self.sparse.is_empty() && self.sparse.contains_key(&ext))
                {
                    return Err(self.duplicate_err(ext, line_no));
                }
                self.dense[rel_idx] = internal;
                self.count += 1;
                return Ok(());
            }
            let max_dense_idx = (self.count + 4096).saturating_mul(8);
            if rel_idx - self.dense.len() <= MAX_DENSE_GAP && abs_idx < max_dense_idx {
                if !self.sparse.is_empty() && self.sparse.contains_key(&ext) {
                    return Err(self.duplicate_err(ext, line_no));
                }
                self.dense.resize(rel_idx + 1, UNSET_ID);
                self.dense[rel_idx] = internal;
                self.count += 1;
                return Ok(());
            }
        }
        let rel = ext - p64;
        if (rel < self.dense.len() as u64 && self.dense[rel as usize] != UNSET_ID)
            || self.sparse.contains_key(&ext)
        {
            return Err(self.duplicate_err(ext, line_no));
        }
        self.sparse.insert(ext, internal);
        self.count += 1;
        Ok(())
    }

    #[inline]
    pub(super) fn set(
        &mut self,
        ext: u64,
        internal: u32,
        line_no: usize,
    ) -> Result<(), KernelError> {
        if let Some(n) = self.direct_len {
            if ext == u64::from(n) && internal == n && n < UNSET_ID {
                self.direct_len = Some(n + 1);
                self.count = (n as usize) + 1;
                return Ok(());
            }
            if ext < u64::from(n) {
                return Err(self.duplicate_err(ext, line_no));
            }
            self.materialize_direct(n as usize);
        }
        self.set_with_prefix(ext, internal, 0, line_no)
    }
}

pub(super) struct ExprIdMap {
    /// When `Some(n)`, external `ie` IDs `0..n` map identically to `ExprId(0..n)` with
    /// zero backing table allocation. When leaving the contiguous fast path on the first
    /// gap or non-identity ID, freezes `identity_prefix = n` so `0..n` remains O(1) implicit
    /// without allocating a `4n`-byte dense table; only IDs `>= identity_prefix` live in `fallback`.
    pub(super) direct_len: Option<u32>,
    identity_prefix: u32,
    fallback: IdMap,
}

impl ExprIdMap {
    pub(super) fn new() -> Self {
        Self {
            direct_len: Some(0),
            identity_prefix: 0,
            fallback: IdMap::new("expr", 0, None),
        }
    }

    #[cfg(test)]
    pub(super) fn fallback_dense_len(&self) -> usize {
        self.fallback.dense.len()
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
        self.fallback
            .get_with_prefix(ext, self.identity_prefix, line_no)
    }

    #[inline(always)]
    pub(super) fn set(
        &mut self,
        ext: u64,
        internal: u32,
        line_no: usize,
    ) -> Result<(), KernelError> {
        if let Some(n) = self.direct_len {
            if ext == u64::from(n) && internal == n && n < UNSET_ID {
                self.direct_len = Some(n + 1);
                return Ok(());
            }
            if ext < u64::from(n) {
                return Err(self.fallback.duplicate_err(ext, line_no));
            }
            self.identity_prefix = n;
            self.fallback.init_suffix_after_prefix(n as usize);
            self.direct_len = None;
        }
        self.fallback
            .set_with_prefix(ext, internal, self.identity_prefix, line_no)
    }
}

/// Target sink abstraction for NDJSON decoding (`GlobalArena` or `DirectProgramBuilder`).
pub(super) trait NdjsonSink {
    fn set_format_version(&mut self, ver: Box<str>);
    fn intern_name_str(&mut self, parent: NameId, s: &str) -> Result<NameId, KernelError>;
    #[inline]
    fn intern_name_ascii(
        &mut self,
        parent: NameId,
        s: crate::arena::names::AsciiNameBytes<'_>,
    ) -> Result<NameId, KernelError> {
        let utf8 = std::str::from_utf8(s.as_bytes())
            .expect("AsciiNameBytes witness guarantees valid UTF-8");
        self.intern_name_str(parent, utf8)
    }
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
    #[inline(always)]
    fn direct_app_writer(&mut self) -> Option<DirectAppWriter<'_>> {
        None
    }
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
    fn intern_name_ascii(
        &mut self,
        parent: NameId,
        s: crate::arena::names::AsciiNameBytes<'_>,
    ) -> Result<NameId, KernelError> {
        Ok(GlobalArena::intern_name_ascii(self, parent, s))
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
    fn intern_name_ascii(
        &mut self,
        parent: NameId,
        s: crate::arena::names::AsciiNameBytes<'_>,
    ) -> Result<NameId, KernelError> {
        DirectProgramBuilder::intern_name_ascii(self, parent, s)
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

    #[inline(always)]
    fn direct_app_writer(&mut self) -> Option<DirectAppWriter<'_>> {
        DirectProgramBuilder::app_writer(self)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn id_map_identity_fast_path_allocates_zero_and_enforces_errors() {
        let mut map = IdMap::new("name", 65_536, Some(0));
        assert_eq!(map.direct_len, Some(1));
        assert_eq!(map.dense.capacity(), 0);
        assert_eq!(map.get(0, 1).unwrap(), 0);
        assert_eq!(map.get_dense(0), Some(0));
        assert_eq!(map.get_dense(1), None);
        assert_eq!(map.get(1, 2).unwrap_err().code, "PARSE_ERROR");

        // Duplicate pre-populated ID 0 must fail cleanly without leaving identity mode.
        let dup0 = map.set(0, 0, 3).unwrap_err();
        assert_eq!(dup0.code, "PARSE_ERROR");
        assert!(dup0.detail.contains("duplicate name id 0"));
        assert_eq!(map.direct_len, Some(1));
        assert_eq!(map.dense.capacity(), 0);

        for i in 1..256u32 {
            map.set(u64::from(i), i, i as usize + 1).unwrap();
        }
        assert_eq!(map.direct_len, Some(256));
        assert_eq!(map.dense.capacity(), 0);
        assert_eq!(map.get(255, 10).unwrap(), 255);
        assert_eq!(map.get_dense(255), Some(255));
        assert_eq!(map.get(256, 10).unwrap_err().code, "PARSE_ERROR");
        assert!(map
            .set(42, 42, 11)
            .unwrap_err()
            .detail
            .contains("duplicate name id 42"));
        assert_eq!(map.direct_len, Some(256));
        assert_eq!(map.dense.capacity(), 0);
    }

    #[test]
    fn id_map_fallback_on_dedup_gap_and_sparse_ids() {
        // 1. Semantic deduplication (`ext == n`, `internal != n`) materializes dense table cleanly.
        let mut dedup = IdMap::new("name", 0, Some(0));
        dedup.set(1, 1, 1).unwrap();
        dedup.set(2, 2, 2).unwrap();
        assert_eq!(dedup.direct_len, Some(3));
        dedup.set(3, 1, 3).unwrap();
        assert_eq!(dedup.direct_len, None);
        assert_eq!(dedup.get(0, 4).unwrap(), 0);
        assert_eq!(dedup.get(1, 4).unwrap(), 1);
        assert_eq!(dedup.get(2, 4).unwrap(), 2);
        assert_eq!(dedup.get(3, 4).unwrap(), 1);
        assert_eq!(dedup.get_dense(3), Some(1));
        assert_eq!(dedup.set(3, 1, 5).unwrap_err().code, "PARSE_ERROR");
        assert_eq!(dedup.set(1, 9, 5).unwrap_err().code, "PARSE_ERROR");

        // 2. Gapped external IDs materialize with UNSET_ID holes that can be filled once.
        let mut gapped = IdMap::new("level", 0, Some(0));
        gapped.set(1, 1, 1).unwrap();
        gapped.set(5, 2, 2).unwrap();
        assert_eq!(gapped.direct_len, None);
        assert_eq!(gapped.get(0, 3).unwrap(), 0);
        assert_eq!(gapped.get(1, 3).unwrap(), 1);
        assert_eq!(gapped.get(3, 3).unwrap_err().code, "PARSE_ERROR");
        assert_eq!(gapped.get_dense(3), None);
        assert_eq!(gapped.get(5, 3).unwrap(), 2);
        gapped.set(3, 3, 4).unwrap();
        assert_eq!(gapped.get(3, 5).unwrap(), 3);
        assert_eq!(gapped.set(3, 4, 6).unwrap_err().code, "PARSE_ERROR");

        // 3. Huge sparse external IDs fall back to `sparse` map cleanly without dense OOM.
        let mut sparse = IdMap::new("name", 0, Some(0));
        sparse.set(1, 1, 1).unwrap();
        sparse.set(u64::MAX, 2, 2).unwrap();
        assert_eq!(sparse.direct_len, None);
        assert_eq!(sparse.get(0, 3).unwrap(), 0);
        assert_eq!(sparse.get(1, 3).unwrap(), 1);
        assert_eq!(sparse.get(u64::MAX, 3).unwrap(), 2);
        assert_eq!(sparse.get_dense(u64::MAX), None);
        assert_eq!(sparse.set(u64::MAX, 3, 4).unwrap_err().code, "PARSE_ERROR");
        assert_eq!(sparse.set(1, 4, 5).unwrap_err().code, "PARSE_ERROR");
    }
}
