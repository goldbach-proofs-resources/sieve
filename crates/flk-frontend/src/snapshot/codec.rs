//! Section encoders, decoders, and zero-drift `CountingSink` measurement.
use super::stream::*;
use super::*;
use flk_ir::src_ir::{
    SINGLETON_BIT, TAG_APP, TAG_BVAR, TAG_BYTES, TAG_CONST, TAG_FVAR, TAG_LAM, TAG_LET, TAG_NAT,
    TAG_PI, TAG_PROJ, TAG_SORT, TAG_STR,
};

pub(super) struct Writer<S: SnapSink> {
    pub(super) sink: S,
}

impl Writer<VecSink> {
    pub(super) fn with_prefixed_vec(buf: Vec<u8>) -> Self {
        let start_offset = buf.len();
        Self {
            sink: VecSink { buf, start_offset },
        }
    }
}

impl<S: SnapSink> Writer<S> {
    pub(super) fn new(sink: S) -> Self {
        Self { sink }
    }

    #[inline]
    pub(super) fn pos(&self) -> u64 {
        self.sink.written()
    }

    #[inline]
    fn push_u8(&mut self, v: u8) -> Result<(), KernelError> {
        self.sink.write_bytes(&[v])
    }

    #[inline]
    fn push_u32(&mut self, v: u32) -> Result<(), KernelError> {
        self.sink.write_bytes(&v.to_le_bytes())
    }

    #[inline]
    fn push_u64(&mut self, v: u64) -> Result<(), KernelError> {
        self.sink.write_bytes(&v.to_le_bytes())
    }

    fn push_bytes(&mut self, b: &[u8]) -> Result<(), KernelError> {
        let len = u32::try_from(b.len()).map_err(|_| corrupt("snapshot byte slice exceeds u32"))?;
        self.push_u32(len)?;
        self.sink.write_bytes(b)
    }

    fn push_str(&mut self, s: &str) -> Result<(), KernelError> {
        self.push_bytes(s.as_bytes())
    }

    fn push_name_slice(&mut self, names: &[NameId]) -> Result<(), KernelError> {
        let len = u32::try_from(names.len()).map_err(|_| corrupt("name slice exceeds u32"))?;
        self.push_u32(len)?;
        for &n in names {
            self.push_u32(n.0)?;
        }
        Ok(())
    }

    fn push_decl(&mut self, d: &Decl) -> Result<(), KernelError> {
        match d {
            Decl::Axiom {
                name,
                level_params,
                ty,
                is_unsafe,
            } => {
                self.push_u8(0)?;
                self.push_u32(name.0)?;
                self.push_name_slice(level_params)?;
                self.push_u32(ty.0)?;
                self.push_u8(u8::from(*is_unsafe))?;
            }
            Decl::Definition {
                name,
                level_params,
                ty,
                val,
                hints,
                safety,
                all,
            } => {
                self.push_u8(1)?;
                self.push_u32(name.0)?;
                self.push_name_slice(level_params)?;
                self.push_u32(ty.0)?;
                self.push_u32(val.0)?;
                match *hints {
                    ReducibilityHints::Opaque => self.push_u8(0)?,
                    ReducibilityHints::Abbrev => self.push_u8(1)?,
                    ReducibilityHints::Regular(h) => {
                        self.push_u8(2)?;
                        self.push_u32(h)?;
                    }
                }
                let s_tag = match *safety {
                    DefinitionSafety::Unsafe => 0,
                    DefinitionSafety::Safe => 1,
                    DefinitionSafety::Partial => 2,
                };
                self.push_u8(s_tag)?;
                self.push_name_slice(all)?;
            }
            Decl::Theorem {
                name,
                level_params,
                ty,
                val,
                all,
            } => {
                self.push_u8(2)?;
                self.push_u32(name.0)?;
                self.push_name_slice(level_params)?;
                self.push_u32(ty.0)?;
                self.push_u32(val.0)?;
                self.push_name_slice(all)?;
            }
            Decl::Opaque {
                name,
                level_params,
                ty,
                val,
                is_unsafe,
                all,
            } => {
                self.push_u8(3)?;
                self.push_u32(name.0)?;
                self.push_name_slice(level_params)?;
                self.push_u32(ty.0)?;
                self.push_u32(val.0)?;
                self.push_u8(u8::from(*is_unsafe))?;
                self.push_name_slice(all)?;
            }
            Decl::Quot {
                name,
                level_params,
                ty,
                kind,
            } => {
                self.push_u8(4)?;
                self.push_u32(name.0)?;
                self.push_name_slice(level_params)?;
                self.push_u32(ty.0)?;
                let q_tag = match *kind {
                    QuotKind::Type => 0,
                    QuotKind::Ctor => 1,
                    QuotKind::Lift => 2,
                    QuotKind::Ind => 3,
                };
                self.push_u8(q_tag)?;
            }
            Decl::Inductive(info) => {
                self.push_u8(5)?;
                self.push_u32(info.name.0)?;
                self.push_name_slice(&info.level_params)?;
                self.push_u32(info.ty.0)?;
                self.push_u32(info.num_params)?;
                self.push_u32(info.num_indices)?;
                self.push_name_slice(&info.all)?;
                self.push_name_slice(&info.ctors)?;
                self.push_u32(info.num_nested)?;
                self.push_u8(u8::from(info.is_rec))?;
                self.push_u8(u8::from(info.is_unsafe))?;
                self.push_u8(u8::from(info.is_reflexive))?;
            }
            Decl::Constructor(info) => {
                self.push_u8(6)?;
                self.push_u32(info.name.0)?;
                self.push_name_slice(&info.level_params)?;
                self.push_u32(info.ty.0)?;
                self.push_u32(info.indep_ind.0)?;
                self.push_u32(info.cidx)?;
                self.push_u32(info.num_params)?;
                self.push_u32(info.num_fields)?;
                self.push_u8(u8::from(info.is_unsafe))?;
            }
            Decl::Recursor(info) => {
                self.push_u8(7)?;
                self.push_u32(info.name.0)?;
                self.push_name_slice(&info.level_params)?;
                self.push_u32(info.ty.0)?;
                self.push_name_slice(&info.all)?;
                self.push_u32(info.num_params)?;
                self.push_u32(info.num_indices)?;
                self.push_u32(info.num_motives)?;
                self.push_u32(info.num_minors)?;
                let nrules = u32::try_from(info.rules.len())
                    .map_err(|_| corrupt("recursor rules exceed u32"))?;
                self.push_u32(nrules)?;
                for r in info.rules.iter() {
                    self.push_u32(r.ctor.0)?;
                    self.push_u32(r.nfields)?;
                    self.push_u32(r.rhs.0)?;
                }
                self.push_u8(u8::from(info.k))?;
                self.push_u8(u8::from(info.is_unsafe))?;
            }
        }
        Ok(())
    }
}

pub(super) struct Reader<S: SnapSource> {
    src: S,
    scratch: Vec<u8>,
}

impl<'a> Reader<SliceSource<'a>> {
    pub(super) fn new(data: &'a [u8]) -> Self {
        Self {
            src: SliceSource::new(data),
            scratch: Vec::new(),
        }
    }
}

impl<S: SnapSource> Reader<S> {
    #[cfg(feature = "native-io")]
    pub(super) fn from_source(src: S) -> Self {
        Self {
            src,
            scratch: Vec::new(),
        }
    }

    #[inline]
    fn remaining(&self) -> usize {
        self.src.remaining()
    }

    #[inline]
    fn read_u8(&mut self) -> Result<u8, KernelError> {
        let avail = self.src.peek_slice()?;
        if let Some(&b) = avail.first() {
            self.src.consume(1);
            return Ok(b);
        }
        Err(corrupt("unexpected EOF in snapshot section"))
    }

    #[inline]
    fn read_bool(&mut self) -> Result<bool, KernelError> {
        match self.read_u8()? {
            0 => Ok(false),
            1 => Ok(true),
            v => Err(corrupt(format!("invalid boolean byte {v} in snapshot"))),
        }
    }

    #[inline]
    fn read_u16(&mut self) -> Result<u16, KernelError> {
        let avail = self.src.peek_slice()?;
        if avail.len() >= 2 {
            let v = u16::from_le_bytes([avail[0], avail[1]]);
            self.src.consume(2);
            return Ok(v);
        }
        let mut b = [0u8; 2];
        self.src.read_exact_bytes(&mut b)?;
        Ok(u16::from_le_bytes(b))
    }

    #[inline]
    pub(super) fn read_u32(&mut self) -> Result<u32, KernelError> {
        let avail = self.src.peek_slice()?;
        if avail.len() >= 4 {
            let v = u32::from_le_bytes([avail[0], avail[1], avail[2], avail[3]]);
            self.src.consume(4);
            return Ok(v);
        }
        let mut b = [0u8; 4];
        self.src.read_exact_bytes(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    #[inline]
    pub(super) fn read_u64(&mut self) -> Result<u64, KernelError> {
        let avail = self.src.peek_slice()?;
        if avail.len() >= 8 {
            let v = u64::from_le_bytes([
                avail[0], avail[1], avail[2], avail[3], avail[4], avail[5], avail[6], avail[7],
            ]);
            self.src.consume(8);
            return Ok(v);
        }
        let mut b = [0u8; 8];
        self.src.read_exact_bytes(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }

    /// Cap vector pre-allocation by remaining bytes divided by minimum serialized element size.
    fn alloc_vec<T>(&self, count: usize, min_bytes_per_elem: usize) -> Result<Vec<T>, KernelError> {
        let min_total = count
            .checked_mul(min_bytes_per_elem)
            .ok_or_else(|| corrupt("snapshot element count overflow"))?;
        if min_total > self.remaining() {
            return Err(corrupt(
                "snapshot section truncated relative to declared count",
            ));
        }
        let mut v = Vec::new();
        v.try_reserve_exact(count)
            .map_err(|_| corrupt("snapshot allocation failed"))?;
        Ok(v)
    }

    fn read_bytes_into_scratch(&mut self) -> Result<&[u8], KernelError> {
        let len = self.read_u32()? as usize;
        if len > self.remaining() {
            return Err(corrupt("unexpected EOF in snapshot section"));
        }
        if self.scratch.capacity() < len {
            self.scratch.clear();
            self.scratch
                .try_reserve_exact(len)
                .map_err(|_| corrupt("snapshot allocation failed"))?;
        }
        self.scratch.resize(len, 0);
        self.src.read_exact_bytes(&mut self.scratch[..len])?;
        Ok(&self.scratch[..len])
    }

    fn read_string(&mut self) -> Result<String, KernelError> {
        let len = self.read_u32()? as usize;
        let raw = self.src.read_byte_vec(len)?;
        String::from_utf8(raw).map_err(|_| corrupt("invalid UTF-8 string in snapshot"))
    }

    fn read_boxed_str(&mut self) -> Result<Box<str>, KernelError> {
        Ok(self.read_string()?.into_boxed_str())
    }

    fn read_name_box_slice(&mut self) -> Result<Box<[NameId]>, KernelError> {
        let len = self.read_u32()? as usize;
        let mut out = self.alloc_vec(len, 4)?;
        for _ in 0..len {
            out.push(NameId(self.read_u32()?));
        }
        Ok(out.into_boxed_slice())
    }

    fn read_decl(&mut self) -> Result<Decl, KernelError> {
        match self.read_u8()? {
            0 => {
                let name = NameId(self.read_u32()?);
                let level_params = self.read_name_box_slice()?;
                let ty = ExprId(self.read_u32()?);
                let is_unsafe = self.read_bool()?;
                Ok(Decl::Axiom {
                    name,
                    level_params,
                    ty,
                    is_unsafe,
                })
            }
            1 => {
                let name = NameId(self.read_u32()?);
                let level_params = self.read_name_box_slice()?;
                let ty = ExprId(self.read_u32()?);
                let val = ExprId(self.read_u32()?);
                let hints = match self.read_u8()? {
                    0 => ReducibilityHints::Opaque,
                    1 => ReducibilityHints::Abbrev,
                    2 => ReducibilityHints::Regular(self.read_u32()?),
                    t => return Err(corrupt(format!("invalid ReducibilityHints tag {t}"))),
                };
                let safety = match self.read_u8()? {
                    0 => DefinitionSafety::Unsafe,
                    1 => DefinitionSafety::Safe,
                    2 => DefinitionSafety::Partial,
                    t => return Err(corrupt(format!("invalid DefinitionSafety tag {t}"))),
                };
                let all = self.read_name_box_slice()?;
                Ok(Decl::Definition {
                    name,
                    level_params,
                    ty,
                    val,
                    hints,
                    safety,
                    all,
                })
            }
            2 => {
                let name = NameId(self.read_u32()?);
                let level_params = self.read_name_box_slice()?;
                let ty = ExprId(self.read_u32()?);
                let val = ExprId(self.read_u32()?);
                let all = self.read_name_box_slice()?;
                Ok(Decl::Theorem {
                    name,
                    level_params,
                    ty,
                    val,
                    all,
                })
            }
            3 => {
                let name = NameId(self.read_u32()?);
                let level_params = self.read_name_box_slice()?;
                let ty = ExprId(self.read_u32()?);
                let val = ExprId(self.read_u32()?);
                let is_unsafe = self.read_bool()?;
                let all = self.read_name_box_slice()?;
                Ok(Decl::Opaque {
                    name,
                    level_params,
                    ty,
                    val,
                    is_unsafe,
                    all,
                })
            }
            4 => {
                let name = NameId(self.read_u32()?);
                let level_params = self.read_name_box_slice()?;
                let ty = ExprId(self.read_u32()?);
                let kind = match self.read_u8()? {
                    0 => QuotKind::Type,
                    1 => QuotKind::Ctor,
                    2 => QuotKind::Lift,
                    3 => QuotKind::Ind,
                    t => return Err(corrupt(format!("invalid QuotKind tag {t}"))),
                };
                Ok(Decl::Quot {
                    name,
                    level_params,
                    ty,
                    kind,
                })
            }
            5 => {
                let name = NameId(self.read_u32()?);
                let level_params = self.read_name_box_slice()?;
                let ty = ExprId(self.read_u32()?);
                let num_params = self.read_u32()?;
                let num_indices = self.read_u32()?;
                let all = self.read_name_box_slice()?;
                let ctors = self.read_name_box_slice()?;
                let num_nested = self.read_u32()?;
                let is_rec = self.read_bool()?;
                let is_unsafe = self.read_bool()?;
                let is_reflexive = self.read_bool()?;
                Ok(Decl::Inductive(InductiveInfo {
                    name,
                    level_params,
                    ty,
                    num_params,
                    num_indices,
                    all,
                    ctors,
                    num_nested,
                    is_rec,
                    is_unsafe,
                    is_reflexive,
                }))
            }
            6 => {
                let name = NameId(self.read_u32()?);
                let level_params = self.read_name_box_slice()?;
                let ty = ExprId(self.read_u32()?);
                let indep_ind = NameId(self.read_u32()?);
                let cidx = self.read_u32()?;
                let num_params = self.read_u32()?;
                let num_fields = self.read_u32()?;
                let is_unsafe = self.read_bool()?;
                Ok(Decl::Constructor(ConstructorInfo {
                    name,
                    level_params,
                    ty,
                    indep_ind,
                    cidx,
                    num_params,
                    num_fields,
                    is_unsafe,
                }))
            }
            7 => {
                let name = NameId(self.read_u32()?);
                let level_params = self.read_name_box_slice()?;
                let ty = ExprId(self.read_u32()?);
                let all = self.read_name_box_slice()?;
                let num_params = self.read_u32()?;
                let num_indices = self.read_u32()?;
                let num_motives = self.read_u32()?;
                let num_minors = self.read_u32()?;
                let nrules = self.read_u32()? as usize;
                let mut rules = self.alloc_vec(nrules, 12)?;
                for _ in 0..nrules {
                    let ctor = NameId(self.read_u32()?);
                    let nfields = self.read_u32()?;
                    let rhs = ExprId(self.read_u32()?);
                    rules.push(RecursorRule { ctor, nfields, rhs });
                }
                let k = self.read_bool()?;
                let is_unsafe = self.read_bool()?;
                Ok(Decl::Recursor(RecursorInfo {
                    name,
                    level_params,
                    ty,
                    all,
                    num_params,
                    num_indices,
                    num_motives,
                    num_minors,
                    rules: rules.into_boxed_slice(),
                    k,
                    is_unsafe,
                }))
            }
            t => Err(corrupt(format!(
                "invalid Decl discriminant {t} in snapshot"
            ))),
        }
    }

    fn finish(&self) -> Result<(), KernelError> {
        if self.remaining() != 0 {
            return Err(corrupt(format!(
                "trailing {} bytes in snapshot section",
                self.remaining()
            )));
        }
        Ok(())
    }
}

fn tag_to_u8(tag: ExprTag) -> u8 {
    match tag {
        ExprTag::BVar => 0,
        ExprTag::Sort => 1,
        ExprTag::Const => 2,
        ExprTag::App => 3,
        ExprTag::Lam => 4,
        ExprTag::ForallE => 5,
        ExprTag::LetE => 6,
        ExprTag::LitNat => 7,
        ExprTag::LitStr => 8,
        ExprTag::Proj => 9,
        ExprTag::MData => 10,
        ExprTag::FVar => 11,
        ExprTag::LitBytes => 12,
    }
}

fn u8_to_tag(raw: u8) -> Result<ExprTag, KernelError> {
    match raw {
        0 => Ok(ExprTag::BVar),
        1 => Ok(ExprTag::Sort),
        2 => Ok(ExprTag::Const),
        3 => Ok(ExprTag::App),
        4 => Ok(ExprTag::Lam),
        5 => Ok(ExprTag::ForallE),
        6 => Ok(ExprTag::LetE),
        7 => Ok(ExprTag::LitNat),
        8 => Ok(ExprTag::LitStr),
        9 => Ok(ExprTag::Proj),
        10 => Ok(ExprTag::MData),
        11 => Ok(ExprTag::FVar),
        12 => Ok(ExprTag::LitBytes),
        _ => Err(corrupt(format!("invalid ExprTag byte {raw} in snapshot"))),
    }
}

fn binder_info_to_u8(info: BinderInfo) -> u8 {
    match info {
        BinderInfo::Default => 0,
        BinderInfo::Implicit => 1,
        BinderInfo::StrictImplicit => 2,
        BinderInfo::InstImplicit => 3,
    }
}

fn u8_to_binder_info(raw: u8) -> Result<BinderInfo, KernelError> {
    match raw {
        0 => Ok(BinderInfo::Default),
        1 => Ok(BinderInfo::Implicit),
        2 => Ok(BinderInfo::StrictImplicit),
        3 => Ok(BinderInfo::InstImplicit),
        _ => Err(corrupt(format!(
            "invalid BinderInfo byte {raw} in snapshot"
        ))),
    }
}

fn decl_unit_span_in_arena(arena: &GlobalArena, decl_idx: usize) -> (usize, usize, bool) {
    let pos = arena
        .inductive_blocks
        .partition_point(|s| (s.types_start as usize) <= decl_idx);
    if pos > 0 {
        let span = arena.inductive_blocks[pos - 1];
        if (span.types_start as usize) <= decl_idx && decl_idx < (span.recs_end as usize) {
            return (span.types_start as usize, span.recs_end as usize, true);
        }
    }
    (decl_idx, decl_idx + 1, false)
}

pub(super) fn validate_lazy_meta_against_arena(
    lazy: &SnapshotLazyMeta,
    arena: &GlobalArena,
) -> Result<(), KernelError> {
    let decl_count = arena.decls.len();
    for &slot in &lazy.demoted_theorem_slots {
        let idx = slot as usize;
        let Some(decl) = arena.decls.get(idx) else {
            return Err(corrupt(format!(
                "demoted_theorem_slots entry {slot} out of bounds"
            )));
        };
        if !matches!(
            decl,
            Decl::Axiom {
                is_unsafe: false,
                ..
            }
        ) {
            return Err(corrupt(format!(
                "demoted_theorem_slots entry {slot} must point to a safe Decl::Axiom stub"
            )));
        }
        if decl_unit_span_in_arena(arena, idx).2 {
            return Err(corrupt(format!(
                "demoted_theorem_slots entry {slot} lies inside an inductive block"
            )));
        }
    }
    for (slot, _deps) in &lazy.stripped_val_deps {
        if lazy.demoted_theorem_slots.binary_search(slot).is_err() {
            return Err(corrupt(format!(
                "stripped_val_deps key {slot} is not listed in demoted_theorem_slots"
            )));
        }
    }
    for (slot, deps) in &lazy.elided_proof_deps {
        let idx = *slot as usize;
        let Some(decl) = arena.decls.get(idx) else {
            return Err(corrupt(format!(
                "elided_proof_deps key {slot} out of bounds"
            )));
        };
        let is_demoted = lazy.demoted_theorem_slots.binary_search(slot).is_ok();
        if !is_demoted && !matches!(decl, Decl::Theorem { .. }) {
            return Err(corrupt(format!(
                "elided_proof_deps key {slot} must belong to demoted_theorem_slots or Decl::Theorem"
            )));
        }
        if decl_unit_span_in_arena(arena, idx).2 {
            return Err(corrupt(format!(
                "elided_proof_deps key {slot} lies inside an inductive block"
            )));
        }
        for &dep in deps {
            let dep_idx = dep as usize;
            if dep_idx >= decl_count {
                return Err(corrupt(format!(
                    "elided_proof_deps target {dep} out of bounds"
                )));
            }
            if dep == *slot {
                return Err(corrupt(format!(
                    "elided_proof_deps contains self-loop at slot {slot}"
                )));
            }
            if decl_unit_span_in_arena(arena, dep_idx).0 != dep_idx {
                return Err(corrupt(format!(
                    "elided_proof_deps target {dep} is not a canonical declaration unit start"
                )));
            }
        }
    }
    Ok(())
}

fn validate_dep_table(
    entries: &[(u32, Vec<u32>)],
    decl_count: usize,
    label: &str,
) -> Result<(), KernelError> {
    let _ =
        u32::try_from(entries.len()).map_err(|_| corrupt(format!("{label} entries exceed u32")))?;
    let mut prev_slot: Option<u32> = None;
    let mut total_deps: u64 = 0;
    for (slot, deps) in entries {
        if (*slot as usize) >= decl_count {
            return Err(corrupt(format!("{label} slot {slot} out of bounds")));
        }
        if let Some(prev) = prev_slot {
            if *slot <= prev {
                return Err(corrupt(format!("{label} slots must be strictly ascending")));
            }
        }
        prev_slot = Some(*slot);
        let mut prev_dep: Option<u32> = None;
        for &dep in deps {
            if (dep as usize) >= decl_count {
                return Err(corrupt(format!("{label} dep {dep} out of bounds")));
            }
            if let Some(pd) = prev_dep {
                if dep <= pd {
                    return Err(corrupt(format!(
                        "{label} deps for slot {slot} must be strictly ascending"
                    )));
                }
            }
            prev_dep = Some(dep);
        }
        total_deps = total_deps
            .checked_add(deps.len() as u64)
            .ok_or_else(|| corrupt("snapshot payload length overflow"))?;
    }
    let _ = u32::try_from(total_deps).map_err(|_| corrupt(format!("{label} deps exceed u32")))?;
    Ok(())
}

fn validate_lazy_meta(lazy: &SnapshotLazyMeta, arena: &GlobalArena) -> Result<(), KernelError> {
    let decl_count = arena.decls.len();
    let _ = u32::try_from(lazy.demoted_theorem_slots.len())
        .map_err(|_| corrupt("demoted_theorem_slots exceed u32"))?;
    let mut prev: Option<u32> = None;
    for &slot in &lazy.demoted_theorem_slots {
        if (slot as usize) >= decl_count {
            return Err(corrupt(format!(
                "demoted_theorem_slots entry {slot} out of bounds"
            )));
        }
        if let Some(p) = prev {
            if slot <= p {
                return Err(corrupt("demoted_theorem_slots must be strictly ascending"));
            }
        }
        prev = Some(slot);
    }
    validate_dep_table(&lazy.elided_proof_deps, decl_count, "elided_proof_deps")?;
    validate_dep_table(&lazy.stripped_val_deps, decl_count, "stripped_val_deps")?;
    validate_lazy_meta_against_arena(lazy, arena)
}

pub(super) fn measure_snapshot_sections_v1(
    arena: &GlobalArena,
    opts: &SnapshotSaveOptions<'_>,
    cached_bignats: &[Vec<u8>],
) -> Result<(TocList, u64), KernelError> {
    let mut w = Writer::new(CountingSink(0));
    let toc = write_snapshot_sections_v1(&mut w, arena, opts, cached_bignats)?;
    Ok((toc, w.pos()))
}

pub(super) fn measure_snapshot_sections_v2(
    arena: &GlobalArena,
    opts: &SnapshotSaveOptions<'_>,
    cached_bignats: &[Vec<u8>],
    lazy_meta: Option<&SnapshotLazyMeta>,
) -> Result<(TocList, u64), KernelError> {
    if let Some(lazy) = lazy_meta {
        validate_lazy_meta(lazy, arena)?;
    }
    let mut w = Writer::new(CountingSink(0));
    let toc = write_snapshot_sections_v2(&mut w, arena, opts, cached_bignats, lazy_meta)?;
    Ok((toc, w.pos()))
}

fn write_u32_slice_batched<S: SnapSink>(
    payload: &mut Writer<S>,
    vals: &[u32],
) -> Result<(), KernelError> {
    let mut batch = [0u8; 4096];
    for chunk in vals.chunks(1024) {
        for (i, &v) in chunk.iter().enumerate() {
            batch[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        payload.sink.write_bytes(&batch[..chunk.len() * 4])?;
    }
    Ok(())
}

fn write_sec_metadata<S: SnapSink>(
    payload: &mut Writer<S>,
    opts: &SnapshotSaveOptions<'_>,
) -> Result<(u32, u64, u64), KernelError> {
    let start = payload.pos();
    let mod_len = u32::try_from(opts.modules.len()).map_err(|_| corrupt("modules exceed u32"))?;
    payload.push_u32(mod_len)?;
    for m in opts.modules {
        payload.push_str(m)?;
    }
    let prov_len =
        u32::try_from(opts.provenance.len()).map_err(|_| corrupt("provenance exceeds u32"))?;
    payload.push_u32(prov_len)?;
    for p in opts.provenance {
        payload.push_str(&p.module)?;
        payload.push_str(&p.kind)?;
        payload.push_str(&p.ext)?;
        payload.push_u64(p.bytes)?;
        payload.push_str(&p.sha256)?;
    }
    Ok((SEC_METADATA, start, payload.pos() - start))
}

fn write_sec_names<S: SnapSink>(
    payload: &mut Writer<S>,
    arena: &GlobalArena,
) -> Result<(u32, u64, u64), KernelError> {
    let start = payload.pos();
    let n = u32::try_from(arena.names.len()).map_err(|_| corrupt("names exceed u32"))?;
    payload.push_u32(n)?;
    for node in &arena.names {
        match node {
            NameRef::Anonymous => payload.push_u8(0)?,
            NameRef::Str { parent, s } => {
                let mut hdr = [0u8; 9];
                let slen = u32::try_from(s.len())
                    .map_err(|_| corrupt("snapshot byte slice exceeds u32"))?;
                hdr[0] = 1;
                hdr[1..5].copy_from_slice(&parent.0.to_le_bytes());
                hdr[5..9].copy_from_slice(&slen.to_le_bytes());
                payload.sink.write_bytes(&hdr)?;
                payload.sink.write_bytes(s.as_bytes())?;
            }
            NameRef::Num { parent, n } => {
                let mut rec = [0u8; 13];
                rec[0] = 2;
                rec[1..5].copy_from_slice(&parent.0.to_le_bytes());
                rec[5..13].copy_from_slice(&n.to_le_bytes());
                payload.sink.write_bytes(&rec)?;
            }
        }
    }
    Ok((SEC_NAMES, start, payload.pos() - start))
}

fn write_sec_levels<S: SnapSink>(
    payload: &mut Writer<S>,
    arena: &GlobalArena,
) -> Result<(u32, u64, u64), KernelError> {
    let start = payload.pos();
    let n = u32::try_from(arena.levels.len()).map_err(|_| corrupt("levels exceed u32"))?;
    payload.push_u32(n)?;
    let mut batch = [0u8; 4096];
    let mut used = 0usize;
    for &lv in &arena.levels {
        if used + 9 > batch.len() {
            payload.sink.write_bytes(&batch[..used])?;
            used = 0;
        }
        match lv {
            LevelNode::Zero => {
                batch[used] = 0;
                used += 1;
            }
            LevelNode::Succ(u) => {
                batch[used] = 1;
                batch[used + 1..used + 5].copy_from_slice(&u.0.to_le_bytes());
                used += 5;
            }
            LevelNode::Max(u, v) => {
                batch[used] = 2;
                batch[used + 1..used + 5].copy_from_slice(&u.0.to_le_bytes());
                batch[used + 5..used + 9].copy_from_slice(&v.0.to_le_bytes());
                used += 9;
            }
            LevelNode::IMax(u, v) => {
                batch[used] = 3;
                batch[used + 1..used + 5].copy_from_slice(&u.0.to_le_bytes());
                batch[used + 5..used + 9].copy_from_slice(&v.0.to_le_bytes());
                used += 9;
            }
            LevelNode::Param(p) => {
                batch[used] = 4;
                batch[used + 1..used + 5].copy_from_slice(&p.0.to_le_bytes());
                used += 5;
            }
        }
    }
    if used > 0 {
        payload.sink.write_bytes(&batch[..used])?;
    }
    Ok((SEC_LEVELS, start, payload.pos() - start))
}

fn compute_v1_node_uses(
    arena: &GlobalArena,
    idx: u32,
    node: flk_ir::src_ir::SrcNode,
    out: &[u16],
) -> u16 {
    use crate::arena::intern::expr_uses;
    match node.tag() {
        TAG_BVAR | TAG_SORT | TAG_CONST | TAG_FVAR | TAG_NAT | TAG_STR | TAG_BYTES => {
            arena.exprs.legacy_uses_u16(idx)
        }
        TAG_APP => {
            out.get(node.a() as usize).copied().unwrap_or(0)
                | out.get(node.b() as usize).copied().unwrap_or(0)
        }
        TAG_LAM | TAG_PI => {
            out.get(node.a() as usize).copied().unwrap_or(0)
                | expr_uses::under_binder(out.get(node.b() as usize).copied().unwrap_or(0))
        }
        TAG_LET => {
            let (ty, val) = arena.exprs.lets[node.a() as usize];
            out.get(ty as usize).copied().unwrap_or(0)
                | out.get(val as usize).copied().unwrap_or(0)
                | expr_uses::under_binder(out.get(node.b() as usize).copied().unwrap_or(0))
        }
        TAG_PROJ => out.get(node.b() as usize).copied().unwrap_or(0),
        _ => arena.exprs.legacy_uses_u16(idx),
    }
}

fn compute_v1_expr_uses(arena: &GlobalArena) -> Vec<u16> {
    let total = arena.exprs.nodes.len();
    let mut out: Vec<u16> = Vec::with_capacity(total);
    let has_mdata = !arena.expr_wide.mdata_aliases.is_empty();
    for i in 0..total {
        let idx = i as u32;
        let node = arena.exprs.nodes[i];
        let u = if has_mdata {
            if let Some(&(raw_in, _)) = arena.expr_wide.mdata_aliases.get(&idx) {
                out.get(raw_in as usize)
                    .copied()
                    .unwrap_or_else(|| arena.exprs.legacy_uses_u16(idx))
            } else {
                compute_v1_node_uses(arena, idx, node, &out)
            }
        } else {
            compute_v1_node_uses(arena, idx, node, &out)
        };
        out.push(u);
    }
    out
}

#[inline]
fn is_inline_const_singleton(arena: &GlobalArena, idx: usize) -> Option<u32> {
    let id = idx as u32;
    if !arena.expr_wide.mdata_aliases.is_empty() && arena.expr_wide.mdata_aliases.contains_key(&id)
    {
        return None;
    }
    if !arena.expr_wide.tampered.is_empty() && arena.expr_wide.tampered.contains_key(&id) {
        return None;
    }
    let node = arena.exprs.nodes[idx];
    if node.tag() == TAG_CONST && (node.b() & SINGLETON_BIT) != 0 {
        Some(node.b() & !SINGLETON_BIT)
    } else {
        None
    }
}

fn write_sec_exprs_v1<S: SnapSink>(
    payload: &mut Writer<S>,
    arena: &GlobalArena,
) -> Result<(u32, u64, u64), KernelError> {
    let start = payload.pos();
    let total = arena.exprs.nodes.len();
    let n = u32::try_from(total).map_err(|_| corrupt("exprs exceed u32"))?;
    payload.push_u32(n)?;
    let mut batch = [0u8; 4096];
    let mut binder_cursor = 0u32;
    let mut inline_level_cursor = u32::try_from(arena.exprs.lists.items.len())
        .map_err(|_| corrupt("cold_levels exceed u32"))?;
    let mut base = 0usize;
    while base < total {
        let count = (total - base).min(256);
        for i in 0..count {
            let idx = base + i;
            let mut e = arena.get_expr(ExprId(idx as u32));
            if matches!(e.tag, ExprTag::Lam | ExprTag::ForallE) {
                e.c = binder_cursor;
                binder_cursor = binder_cursor
                    .checked_add(1)
                    .ok_or_else(|| corrupt("cold_binders exceed u32"))?;
            } else if e.tag == ExprTag::Const
                && (arena.expr_wide.tampered.is_empty()
                    || !arena.expr_wide.tampered.contains_key(&(idx as u32)))
            {
                let b = arena.exprs.nodes[idx].b();
                if b == 0 {
                    e.b = 0;
                    e.c = 0;
                } else if (b & SINGLETON_BIT) != 0 {
                    e.b = inline_level_cursor;
                    e.c = 1;
                    inline_level_cursor = inline_level_cursor
                        .checked_add(1)
                        .ok_or_else(|| corrupt("cold_levels exceed u32"))?;
                } else {
                    let (st, len) = arena.exprs.lists.spans[b as usize];
                    e.b = st;
                    e.c = len;
                }
            }
            let off = i * 16;
            batch[off] = tag_to_u8(e.tag);
            batch[off + 1] = e.flags;
            batch[off + 2..off + 4].copy_from_slice(&e.loose_bvar_range.to_le_bytes());
            batch[off + 4..off + 8].copy_from_slice(&e.a.to_le_bytes());
            batch[off + 8..off + 12].copy_from_slice(&e.b.to_le_bytes());
            batch[off + 12..off + 16].copy_from_slice(&e.c.to_le_bytes());
        }
        payload.sink.write_bytes(&batch[..count * 16])?;
        base += count;
    }
    let v1_uses = compute_v1_expr_uses(arena);
    for chunk in v1_uses.chunks(2048) {
        for (i, &u) in chunk.iter().enumerate() {
            batch[i * 2..i * 2 + 2].copy_from_slice(&u.to_le_bytes());
        }
        payload.sink.write_bytes(&batch[..chunk.len() * 2])?;
    }
    Ok((SEC_EXPRS, start, payload.pos() - start))
}

fn write_sec_exprs_v2<S: SnapSink>(
    payload: &mut Writer<S>,
    arena: &GlobalArena,
) -> Result<(u32, u64, u64), KernelError> {
    let start = payload.pos();
    let total = arena.exprs.nodes.len();
    let n = u32::try_from(total).map_err(|_| corrupt("exprs exceed u32"))?;
    payload.push_u32(n)?;
    let mut batch = [0u8; 4096];
    let mut used = 0usize;
    let mut binder_cursor = 0u32;
    let mut inline_level_cursor = u32::try_from(arena.exprs.lists.items.len())
        .map_err(|_| corrupt("cold_levels exceed u32"))?;
    for idx in 0..total {
        if used + 13 > batch.len() {
            payload.sink.write_bytes(&batch[..used])?;
            used = 0;
        }
        let mut e = arena.get_expr(ExprId(idx as u32));
        if matches!(e.tag, ExprTag::Lam | ExprTag::ForallE) {
            e.c = binder_cursor;
            binder_cursor = binder_cursor
                .checked_add(1)
                .ok_or_else(|| corrupt("cold_binders exceed u32"))?;
        } else if e.tag == ExprTag::Const
            && (arena.expr_wide.tampered.is_empty()
                || !arena.expr_wide.tampered.contains_key(&(idx as u32)))
        {
            let b = arena.exprs.nodes[idx].b();
            if b == 0 {
                e.b = 0;
                e.c = 0;
            } else if (b & SINGLETON_BIT) != 0 {
                e.b = inline_level_cursor;
                e.c = 1;
                inline_level_cursor = inline_level_cursor
                    .checked_add(1)
                    .ok_or_else(|| corrupt("cold_levels exceed u32"))?;
            } else {
                let (st, len) = arena.exprs.lists.spans[b as usize];
                e.b = st;
                e.c = len;
            }
        }
        match e.tag {
            ExprTag::BVar => {
                if e.a <= u8::MAX as u32 {
                    batch[used] = 0;
                    batch[used + 1] = e.a as u8;
                    used += 2;
                } else {
                    batch[used] = 1;
                    batch[used + 1..used + 5].copy_from_slice(&e.a.to_le_bytes());
                    used += 5;
                }
            }
            ExprTag::Sort => {
                batch[used] = 2;
                batch[used + 1..used + 5].copy_from_slice(&e.a.to_le_bytes());
                used += 5;
            }
            ExprTag::Const => {
                if e.b == 0 && e.c == 0 {
                    batch[used] = 3;
                    batch[used + 1..used + 5].copy_from_slice(&e.a.to_le_bytes());
                    used += 5;
                } else {
                    batch[used] = 4;
                    batch[used + 1..used + 5].copy_from_slice(&e.a.to_le_bytes());
                    batch[used + 5..used + 9].copy_from_slice(&e.b.to_le_bytes());
                    batch[used + 9..used + 13].copy_from_slice(&e.c.to_le_bytes());
                    used += 13;
                }
            }
            ExprTag::App => {
                batch[used] = 5;
                batch[used + 1..used + 5].copy_from_slice(&e.a.to_le_bytes());
                batch[used + 5..used + 9].copy_from_slice(&e.b.to_le_bytes());
                used += 9;
            }
            ExprTag::Lam => {
                batch[used] = 6;
                batch[used + 1..used + 5].copy_from_slice(&e.a.to_le_bytes());
                batch[used + 5..used + 9].copy_from_slice(&e.b.to_le_bytes());
                batch[used + 9..used + 13].copy_from_slice(&e.c.to_le_bytes());
                used += 13;
            }
            ExprTag::ForallE => {
                batch[used] = 7;
                batch[used + 1..used + 5].copy_from_slice(&e.a.to_le_bytes());
                batch[used + 5..used + 9].copy_from_slice(&e.b.to_le_bytes());
                batch[used + 9..used + 13].copy_from_slice(&e.c.to_le_bytes());
                used += 13;
            }
            ExprTag::LetE => {
                batch[used] = if (e.flags & expr_flags::NON_DEP_LET) != 0 {
                    9
                } else {
                    8
                };
                batch[used + 1..used + 5].copy_from_slice(&e.a.to_le_bytes());
                batch[used + 5..used + 9].copy_from_slice(&e.b.to_le_bytes());
                batch[used + 9..used + 13].copy_from_slice(&e.c.to_le_bytes());
                used += 13;
            }
            ExprTag::LitNat => {
                if e.b == 0 && e.c == 0 {
                    batch[used] = 10;
                    batch[used + 1..used + 5].copy_from_slice(&e.a.to_le_bytes());
                    used += 5;
                } else {
                    batch[used] = 11;
                    batch[used + 1..used + 5].copy_from_slice(&e.a.to_le_bytes());
                    batch[used + 5..used + 9].copy_from_slice(&e.b.to_le_bytes());
                    batch[used + 9..used + 13].copy_from_slice(&e.c.to_le_bytes());
                    used += 13;
                }
            }
            ExprTag::LitStr => {
                batch[used] = 12;
                batch[used + 1..used + 5].copy_from_slice(&e.a.to_le_bytes());
                used += 5;
            }
            ExprTag::Proj => {
                batch[used] = 13;
                batch[used + 1..used + 5].copy_from_slice(&e.a.to_le_bytes());
                batch[used + 5..used + 9].copy_from_slice(&e.b.to_le_bytes());
                batch[used + 9..used + 13].copy_from_slice(&e.c.to_le_bytes());
                used += 13;
            }
            ExprTag::MData => {
                batch[used] = 14;
                batch[used + 1..used + 5].copy_from_slice(&e.a.to_le_bytes());
                used += 5;
            }
            ExprTag::FVar => {
                batch[used] = 15;
                batch[used + 1..used + 5].copy_from_slice(&e.a.to_le_bytes());
                used += 5;
            }
            ExprTag::LitBytes => {
                batch[used] = 16;
                batch[used + 1..used + 5].copy_from_slice(&e.a.to_le_bytes());
                used += 5;
            }
        }
    }
    if used > 0 {
        payload.sink.write_bytes(&batch[..used])?;
    }
    Ok((SEC_EXPRS_V2, start, payload.pos() - start))
}

fn write_sec_cold<S: SnapSink>(
    payload: &mut Writer<S>,
    arena: &GlobalArena,
    cached_bignats: &[Vec<u8>],
) -> Result<(u32, u64, u64), KernelError> {
    if !arena.cold_bytes.is_empty()
        || !arena.ind_v320_flags.is_empty()
        || arena.format_version.as_deref() == Some("3.2.0")
    {
        return Err(KernelError::new(
            "UNSUPPORTED_SNAPSHOT",
            "flksnap does not yet serialize Lean 4.38 (3.2.0) byteArrayVal or v320 inductive flags",
        ));
    }
    let start = payload.pos();
    let mut b_batch = [0u8; 512 * 5];
    if arena.expr_wide.tampered.is_empty() {
        let nb_usize = arena.expr_wide.binder_entries.len();
        let nb = u32::try_from(nb_usize).map_err(|_| corrupt("cold_binders exceed u32"))?;
        payload.push_u32(nb)?;
        let mut base = 0usize;
        while base < nb_usize {
            let count = (nb_usize - base).min(512);
            for i in 0..count {
                let b = arena
                    .expr_wide
                    .binder_at((base + i) as u32, &arena.cold_binders);
                let off = i * 5;
                b_batch[off..off + 4].copy_from_slice(&b.name.0.to_le_bytes());
                b_batch[off + 4] = binder_info_to_u8(b.info);
            }
            payload.sink.write_bytes(&b_batch[..count * 5])?;
            base += count;
        }
    } else {
        let mut nb_usize = 0usize;
        for idx in 0..arena.exprs.nodes.len() {
            if matches!(
                arena.get_expr(ExprId(idx as u32)).tag,
                ExprTag::Lam | ExprTag::ForallE
            ) {
                nb_usize += 1;
            }
        }
        let nb = u32::try_from(nb_usize).map_err(|_| corrupt("cold_binders exceed u32"))?;
        payload.push_u32(nb)?;
        let mut b_used = 0usize;
        for idx in 0..arena.exprs.nodes.len() {
            if !matches!(
                arena.get_expr(ExprId(idx as u32)).tag,
                ExprTag::Lam | ExprTag::ForallE
            ) {
                continue;
            }
            let b = arena
                .get_expr_binder(ExprId(idx as u32))
                .unwrap_or(ColdBinder {
                    name: NameId::ANONYMOUS,
                    info: BinderInfo::Default,
                });
            let off = b_used * 5;
            b_batch[off..off + 4].copy_from_slice(&b.name.0.to_le_bytes());
            b_batch[off + 4] = binder_info_to_u8(b.info);
            b_used += 1;
            if b_used == 512 {
                payload.sink.write_bytes(&b_batch[..b_used * 5])?;
                b_used = 0;
            }
        }
        if b_used > 0 {
            payload.sink.write_bytes(&b_batch[..b_used * 5])?;
        }
    }

    let n_inline_levels = (0..arena.exprs.nodes.len())
        .filter(|&idx| is_inline_const_singleton(arena, idx).is_some())
        .count();
    let nl = u32::try_from(
        arena
            .exprs
            .lists
            .items
            .len()
            .checked_add(n_inline_levels)
            .ok_or_else(|| corrupt("cold_levels exceed u32"))?,
    )
    .map_err(|_| corrupt("cold_levels exceed u32"))?;
    payload.push_u32(nl)?;
    let mut l_batch = [0u8; 4096];
    for chunk in arena.exprs.lists.items.chunks(1024) {
        for (i, &lv) in chunk.iter().enumerate() {
            l_batch[i * 4..i * 4 + 4].copy_from_slice(&lv.to_le_bytes());
        }
        payload.sink.write_bytes(&l_batch[..chunk.len() * 4])?;
    }
    if n_inline_levels > 0 {
        let mut l_used = 0usize;
        for idx in 0..arena.exprs.nodes.len() {
            if let Some(lid) = is_inline_const_singleton(arena, idx) {
                l_batch[l_used * 4..l_used * 4 + 4].copy_from_slice(&lid.to_le_bytes());
                l_used += 1;
                if l_used == 1024 {
                    payload.sink.write_bytes(&l_batch[..l_used * 4])?;
                    l_used = 0;
                }
            }
        }
        if l_used > 0 {
            payload.sink.write_bytes(&l_batch[..l_used * 4])?;
        }
    }

    let nbig =
        u32::try_from(cached_bignats.len()).map_err(|_| corrupt("cold_bignats exceed u32"))?;
    payload.push_u32(nbig)?;
    for bytes in cached_bignats {
        payload.push_bytes(bytes)?;
    }

    let ns =
        u32::try_from(arena.cold_strings.len()).map_err(|_| corrupt("cold_strings exceed u32"))?;
    payload.push_u32(ns)?;
    for s in &arena.cold_strings {
        payload.push_str(s)?;
    }
    Ok((SEC_COLD, start, payload.pos() - start))
}

fn write_sec_ind_blocks<S: SnapSink>(
    payload: &mut Writer<S>,
    arena: &GlobalArena,
) -> Result<(u32, u64, u64), KernelError> {
    let start = payload.pos();
    let nb = u32::try_from(arena.inductive_blocks.len())
        .map_err(|_| corrupt("inductive_blocks exceed u32"))?;
    payload.push_u32(nb)?;
    let mut batch = [0u8; 128 * 24];
    for chunk in arena.inductive_blocks.chunks(128) {
        for (i, &span) in chunk.iter().enumerate() {
            let off = i * 24;
            batch[off..off + 4].copy_from_slice(&span.types_start.to_le_bytes());
            batch[off + 4..off + 8].copy_from_slice(&span.types_end.to_le_bytes());
            batch[off + 8..off + 12].copy_from_slice(&span.ctors_start.to_le_bytes());
            batch[off + 12..off + 16].copy_from_slice(&span.ctors_end.to_le_bytes());
            batch[off + 16..off + 20].copy_from_slice(&span.recs_start.to_le_bytes());
            batch[off + 20..off + 24].copy_from_slice(&span.recs_end.to_le_bytes());
        }
        payload.sink.write_bytes(&batch[..chunk.len() * 24])?;
    }
    Ok((SEC_IND_BLOCKS, start, payload.pos() - start))
}

fn write_sec_extra_theorems<S: SnapSink>(
    payload: &mut Writer<S>,
    arena: &GlobalArena,
) -> Result<(u32, u64, u64), KernelError> {
    let start = payload.pos();
    let ne = u32::try_from(arena.extra_theorems.len())
        .map_err(|_| corrupt("extra_theorems exceed u32"))?;
    payload.push_u32(ne)?;
    for d in &arena.extra_theorems {
        payload.push_decl(d)?;
    }
    Ok((SEC_EXTRA_THEOREMS, start, payload.pos() - start))
}

fn write_dep_table<S: SnapSink>(
    payload: &mut Writer<S>,
    entries: &[(u32, Vec<u32>)],
) -> Result<(), KernelError> {
    let n_entries = entries.len() as u32;
    let total_deps: u32 = entries.iter().map(|(_, d)| d.len() as u32).sum();
    payload.push_u32(n_entries)?;
    payload.push_u32(total_deps)?;
    let mut hdr_batch = [0u8; 4096];
    for chunk in entries.chunks(512) {
        for (i, (slot, deps)) in chunk.iter().enumerate() {
            let off = i * 8;
            hdr_batch[off..off + 4].copy_from_slice(&slot.to_le_bytes());
            hdr_batch[off + 4..off + 8].copy_from_slice(&(deps.len() as u32).to_le_bytes());
        }
        payload.sink.write_bytes(&hdr_batch[..chunk.len() * 8])?;
    }
    let mut dep_batch = [0u8; 4096];
    let mut used = 0usize;
    for (_, deps) in entries {
        for &d in deps {
            if used == dep_batch.len() {
                payload.sink.write_bytes(&dep_batch)?;
                used = 0;
            }
            dep_batch[used..used + 4].copy_from_slice(&d.to_le_bytes());
            used += 4;
        }
    }
    if used > 0 {
        payload.sink.write_bytes(&dep_batch[..used])?;
    }
    Ok(())
}

fn write_sec_lazy_meta<S: SnapSink>(
    payload: &mut Writer<S>,
    lazy: &SnapshotLazyMeta,
) -> Result<(u32, u64, u64), KernelError> {
    let start = payload.pos();
    payload.push_u32(lazy.demoted_theorem_slots.len() as u32)?;
    write_u32_slice_batched(payload, &lazy.demoted_theorem_slots)?;
    write_dep_table(payload, &lazy.elided_proof_deps)?;
    write_dep_table(payload, &lazy.stripped_val_deps)?;
    Ok((SEC_LAZY_META, start, payload.pos() - start))
}

pub(super) fn write_snapshot_sections_v1<S: SnapSink>(
    payload: &mut Writer<S>,
    arena: &GlobalArena,
    opts: &SnapshotSaveOptions<'_>,
    cached_bignats: &[Vec<u8>],
) -> Result<Vec<(u32, u64, u64)>, KernelError> {
    let mut toc: Vec<(u32, u64, u64)> = Vec::with_capacity(8);
    toc.push(write_sec_metadata(payload, opts)?);
    toc.push(write_sec_names(payload, arena)?);
    toc.push(write_sec_levels(payload, arena)?);
    toc.push(write_sec_exprs_v1(payload, arena)?);
    toc.push(write_sec_cold(payload, arena, cached_bignats)?);

    // Section 6: DECLS + DECL_META
    {
        let start = payload.pos();
        let nd = u32::try_from(arena.decls.len()).map_err(|_| corrupt("decls exceed u32"))?;
        payload.push_u32(nd)?;
        for d in &arena.decls {
            payload.push_decl(d)?;
            payload.sink.write_bytes(&[0u8; 14])?;
        }
        toc.push((SEC_DECLS, start, payload.pos() - start));
    }

    toc.push(write_sec_ind_blocks(payload, arena)?);
    toc.push(write_sec_extra_theorems(payload, arena)?);
    Ok(toc)
}

pub(super) fn write_snapshot_sections_v2<S: SnapSink>(
    payload: &mut Writer<S>,
    arena: &GlobalArena,
    opts: &SnapshotSaveOptions<'_>,
    cached_bignats: &[Vec<u8>],
    lazy_meta: Option<&SnapshotLazyMeta>,
) -> Result<Vec<(u32, u64, u64)>, KernelError> {
    let mut toc: Vec<(u32, u64, u64)> = Vec::with_capacity(if lazy_meta.is_some() { 9 } else { 8 });
    toc.push(write_sec_metadata(payload, opts)?);
    toc.push(write_sec_names(payload, arena)?);
    toc.push(write_sec_levels(payload, arena)?);
    toc.push(write_sec_cold(payload, arena, cached_bignats)?);
    toc.push(write_sec_exprs_v2(payload, arena)?);

    // Section 10: DECLS_V2 (omits redundant zero DeclMeta)
    {
        let start = payload.pos();
        let nd = u32::try_from(arena.decls.len()).map_err(|_| corrupt("decls exceed u32"))?;
        payload.push_u32(nd)?;
        for d in &arena.decls {
            payload.push_decl(d)?;
        }
        toc.push((SEC_DECLS_V2, start, payload.pos() - start));
    }

    toc.push(write_sec_ind_blocks(payload, arena)?);
    toc.push(write_sec_extra_theorems(payload, arena)?);
    if let Some(lazy) = lazy_meta {
        toc.push(write_sec_lazy_meta(payload, lazy)?);
    }
    Ok(toc)
}

pub(super) fn decode_sec_metadata<S: SnapSource>(
    r: &mut Reader<S>,
) -> Result<(Vec<String>, Vec<SnapshotInputProvenance>), KernelError> {
    let nm = r.read_u32()? as usize;
    let mut modules = r.alloc_vec(nm, 4)?;
    for _ in 0..nm {
        modules.push(r.read_string()?);
    }
    let np = r.read_u32()? as usize;
    let mut provenance = r.alloc_vec(np, 24)?;
    for _ in 0..np {
        let module = r.read_string()?;
        let kind = r.read_string()?;
        let ext = r.read_string()?;
        let p_bytes = r.read_u64()?;
        let sha256 = r.read_string()?;
        provenance.push(SnapshotInputProvenance {
            module,
            kind,
            ext,
            bytes: p_bytes,
            sha256,
        });
    }
    r.finish()?;
    Ok((modules, provenance))
}

pub(super) fn decode_sec_names<S: SnapSource>(
    r: &mut Reader<S>,
) -> Result<CompactNames, KernelError> {
    let n = r.read_u32()? as usize;
    if n == 0 {
        return Err(corrupt("snapshot names table missing root Anonymous entry"));
    }
    if n > r.remaining() {
        return Err(corrupt(
            "snapshot section truncated relative to declared count",
        ));
    }
    let est_bytes = r.remaining().saturating_sub(n).min(n.saturating_mul(16));
    let mut out = CompactNames::try_with_snapshot_capacity(n, est_bytes)?;
    for i in 0..n {
        match r.read_u8()? {
            0 => {
                if i != 0 {
                    return Err(corrupt("duplicate Anonymous name in snapshot"));
                }
            }
            1 => {
                if i == 0 {
                    return Err(corrupt("snapshot names table missing root Anonymous entry"));
                }
                let parent = NameId(r.read_u32()?);
                let raw = r.read_bytes_into_scratch()?;
                let s = std::str::from_utf8(raw)
                    .map_err(|_| corrupt("invalid UTF-8 string in snapshot"))?;
                out.push_unique_snapshot_str(parent, s)?;
            }
            2 => {
                if i == 0 {
                    return Err(corrupt("snapshot names table missing root Anonymous entry"));
                }
                let parent = NameId(r.read_u32()?);
                let num = r.read_u64()?;
                out.push_unique_snapshot_num(parent, num)?;
            }
            t => return Err(corrupt(format!("invalid NameNode tag {t}"))),
        }
    }
    r.finish()?;
    Ok(out)
}

pub(super) fn decode_sec_levels<S: SnapSource>(
    r: &mut Reader<S>,
) -> Result<Vec<LevelNode>, KernelError> {
    let n = r.read_u32()? as usize;
    let mut out = r.alloc_vec(n, 1)?;
    while out.len() < n {
        let avail = r.src.peek_slice()?;
        if avail.len() >= 9 {
            let mut pos = 0usize;
            while out.len() < n && pos + 9 <= avail.len() {
                match avail[pos] {
                    0 => {
                        out.push(LevelNode::Zero);
                        pos += 1;
                    }
                    1 => {
                        let a = u32::from_le_bytes([
                            avail[pos + 1],
                            avail[pos + 2],
                            avail[pos + 3],
                            avail[pos + 4],
                        ]);
                        out.push(LevelNode::Succ(LevelId(a)));
                        pos += 5;
                    }
                    2 => {
                        let a = u32::from_le_bytes([
                            avail[pos + 1],
                            avail[pos + 2],
                            avail[pos + 3],
                            avail[pos + 4],
                        ]);
                        let b = u32::from_le_bytes([
                            avail[pos + 5],
                            avail[pos + 6],
                            avail[pos + 7],
                            avail[pos + 8],
                        ]);
                        out.push(LevelNode::Max(LevelId(a), LevelId(b)));
                        pos += 9;
                    }
                    3 => {
                        let a = u32::from_le_bytes([
                            avail[pos + 1],
                            avail[pos + 2],
                            avail[pos + 3],
                            avail[pos + 4],
                        ]);
                        let b = u32::from_le_bytes([
                            avail[pos + 5],
                            avail[pos + 6],
                            avail[pos + 7],
                            avail[pos + 8],
                        ]);
                        out.push(LevelNode::IMax(LevelId(a), LevelId(b)));
                        pos += 9;
                    }
                    4 => {
                        let a = u32::from_le_bytes([
                            avail[pos + 1],
                            avail[pos + 2],
                            avail[pos + 3],
                            avail[pos + 4],
                        ]);
                        out.push(LevelNode::Param(NameId(a)));
                        pos += 5;
                    }
                    t => return Err(corrupt(format!("invalid LevelNode tag {t}"))),
                }
            }
            r.src.consume(pos);
            continue;
        }
        match r.read_u8()? {
            0 => out.push(LevelNode::Zero),
            1 => out.push(LevelNode::Succ(LevelId(r.read_u32()?))),
            2 => {
                let a = LevelId(r.read_u32()?);
                let b = LevelId(r.read_u32()?);
                out.push(LevelNode::Max(a, b));
            }
            3 => {
                let a = LevelId(r.read_u32()?);
                let b = LevelId(r.read_u32()?);
                out.push(LevelNode::IMax(a, b));
            }
            4 => out.push(LevelNode::Param(NameId(r.read_u32()?))),
            t => return Err(corrupt(format!("invalid LevelNode tag {t}"))),
        }
    }
    r.finish()?;
    Ok(out)
}

pub(super) fn decode_sec_exprs<S: SnapSource>(
    r: &mut Reader<S>,
) -> Result<(Vec<ExprHot>, Vec<u16>), KernelError> {
    let n = r.read_u32()? as usize;
    if n >= MAX_GLOBAL_EXPR_ID {
        return Err(corrupt(
            "snapshot expr_hot count exceeds MAX_GLOBAL_EXPR_ID",
        ));
    }
    let mut hot = r.alloc_vec(n, 18)?;
    let mut uses = r.alloc_vec(n, 18)?;
    while hot.len() < n {
        let avail = r.src.peek_slice()?;
        let take = (n - hot.len()).min(avail.len() / 16);
        if take > 0 {
            let bytes = take * 16;
            for rec in avail[..bytes].as_chunks::<16>().0 {
                let tag = u8_to_tag(rec[0])?;
                hot.push(ExprHot {
                    tag,
                    flags: rec[1],
                    loose_bvar_range: u16::from_le_bytes([rec[2], rec[3]]),
                    a: u32::from_le_bytes([rec[4], rec[5], rec[6], rec[7]]),
                    b: u32::from_le_bytes([rec[8], rec[9], rec[10], rec[11]]),
                    c: u32::from_le_bytes([rec[12], rec[13], rec[14], rec[15]]),
                });
            }
            r.src.consume(bytes);
        } else {
            let mut rec = [0u8; 16];
            r.src.read_exact_bytes(&mut rec)?;
            let tag = u8_to_tag(rec[0])?;
            hot.push(ExprHot {
                tag,
                flags: rec[1],
                loose_bvar_range: u16::from_le_bytes([rec[2], rec[3]]),
                a: u32::from_le_bytes([rec[4], rec[5], rec[6], rec[7]]),
                b: u32::from_le_bytes([rec[8], rec[9], rec[10], rec[11]]),
                c: u32::from_le_bytes([rec[12], rec[13], rec[14], rec[15]]),
            });
        }
    }
    while uses.len() < n {
        let avail = r.src.peek_slice()?;
        let take = (n - uses.len()).min(avail.len() / 2);
        if take > 0 {
            let bytes = take * 2;
            for rec in avail[..bytes].as_chunks::<2>().0 {
                uses.push(u16::from_le_bytes(*rec));
            }
            r.src.consume(bytes);
        } else {
            uses.push(r.read_u16()?);
        }
    }
    r.finish()?;
    Ok((hot, uses))
}

#[inline]
fn u32_at(slice: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([slice[off], slice[off + 1], slice[off + 2], slice[off + 3]])
}

use crate::arena::intern::MAX_GLOBAL_EXPR_ID;

const V2_EXPR_LEN: [u8; 17] = [2, 5, 5, 5, 13, 9, 13, 13, 13, 13, 5, 13, 5, 13, 5, 5, 5];

#[inline(always)]
fn decode_v2_expr_slice(buf: &[u8]) -> Result<(ExprHot, usize), KernelError> {
    let tag_byte = buf[0];
    let expr = match tag_byte {
        0 => ExprHot {
            tag: ExprTag::BVar,
            flags: 0,
            loose_bvar_range: 0,
            a: buf[1] as u32,
            b: 0,
            c: 0,
        },
        1 => ExprHot {
            tag: ExprTag::BVar,
            flags: 0,
            loose_bvar_range: 0,
            a: u32_at(buf, 1),
            b: 0,
            c: 0,
        },
        2 => ExprHot {
            tag: ExprTag::Sort,
            flags: 0,
            loose_bvar_range: 0,
            a: u32_at(buf, 1),
            b: 0,
            c: 0,
        },
        3 => ExprHot {
            tag: ExprTag::Const,
            flags: 0,
            loose_bvar_range: 0,
            a: u32_at(buf, 1),
            b: 0,
            c: 0,
        },
        4 => ExprHot {
            tag: ExprTag::Const,
            flags: 0,
            loose_bvar_range: 0,
            a: u32_at(buf, 1),
            b: u32_at(buf, 5),
            c: u32_at(buf, 9),
        },
        5 => ExprHot {
            tag: ExprTag::App,
            flags: 0,
            loose_bvar_range: 0,
            a: u32_at(buf, 1),
            b: u32_at(buf, 5),
            c: 0,
        },
        6 => ExprHot {
            tag: ExprTag::Lam,
            flags: 0,
            loose_bvar_range: 0,
            a: u32_at(buf, 1),
            b: u32_at(buf, 5),
            c: u32_at(buf, 9),
        },
        7 => ExprHot {
            tag: ExprTag::ForallE,
            flags: 0,
            loose_bvar_range: 0,
            a: u32_at(buf, 1),
            b: u32_at(buf, 5),
            c: u32_at(buf, 9),
        },
        8 => ExprHot {
            tag: ExprTag::LetE,
            flags: 0,
            loose_bvar_range: 0,
            a: u32_at(buf, 1),
            b: u32_at(buf, 5),
            c: u32_at(buf, 9),
        },
        9 => ExprHot {
            tag: ExprTag::LetE,
            flags: expr_flags::NON_DEP_LET,
            loose_bvar_range: 0,
            a: u32_at(buf, 1),
            b: u32_at(buf, 5),
            c: u32_at(buf, 9),
        },
        10 => ExprHot {
            tag: ExprTag::LitNat,
            flags: 0,
            loose_bvar_range: 0,
            a: u32_at(buf, 1),
            b: 0,
            c: 0,
        },
        11 => ExprHot {
            tag: ExprTag::LitNat,
            flags: 0,
            loose_bvar_range: 0,
            a: u32_at(buf, 1),
            b: u32_at(buf, 5),
            c: u32_at(buf, 9),
        },
        12 => ExprHot {
            tag: ExprTag::LitStr,
            flags: 0,
            loose_bvar_range: 0,
            a: u32_at(buf, 1),
            b: 0,
            c: 0,
        },
        13 => ExprHot {
            tag: ExprTag::Proj,
            flags: 0,
            loose_bvar_range: 0,
            a: u32_at(buf, 1),
            b: u32_at(buf, 5),
            c: u32_at(buf, 9),
        },
        14 => ExprHot {
            tag: ExprTag::MData,
            flags: 0,
            loose_bvar_range: 0,
            a: u32_at(buf, 1),
            b: 0,
            c: 0,
        },
        15 => ExprHot {
            tag: ExprTag::FVar,
            flags: 0,
            loose_bvar_range: 0,
            a: u32_at(buf, 1),
            b: 0,
            c: 0,
        },
        16 => ExprHot {
            tag: ExprTag::LitBytes,
            flags: 0,
            loose_bvar_range: 0,
            a: u32_at(buf, 1),
            b: 0,
            c: 0,
        },
        t => return Err(corrupt(format!("invalid v2 ExprTag byte {t} in snapshot"))),
    };
    Ok((expr, V2_EXPR_LEN[tag_byte as usize] as usize))
}

pub(super) fn decode_sec_exprs_v2_streamed<S: SnapSource>(
    r: &mut Reader<S>,
    prefix: SnapshotStreamedPrefix,
) -> Result<SnapshotExprStoreBuilder, KernelError> {
    let n = r.read_u32()? as usize;
    if n >= MAX_GLOBAL_EXPR_ID {
        return Err(corrupt(
            "snapshot expr_hot count exceeds MAX_GLOBAL_EXPR_ID",
        ));
    }
    let min_total = n
        .checked_mul(2)
        .ok_or_else(|| corrupt("snapshot element count overflow"))?;
    if min_total > r.remaining() {
        return Err(corrupt(
            "snapshot section truncated relative to declared count",
        ));
    }
    let mut builder = prefix.begin_exprs(n)?;
    while builder.len() < n {
        let avail = r.src.peek_slice()?;
        if avail.len() >= 13 {
            let mut pos = 0usize;
            while builder.len() < n && pos + 13 <= avail.len() {
                let (expr, len) = decode_v2_expr_slice(&avail[pos..])?;
                builder.push_expr(expr)?;
                pos += len;
            }
            r.src.consume(pos);
            continue;
        }
        let tag_byte = r.read_u8()?;
        let Some(&total_len) = V2_EXPR_LEN.get(tag_byte as usize) else {
            return Err(corrupt(format!(
                "invalid v2 ExprTag byte {tag_byte} in snapshot"
            )));
        };
        let total_len = total_len as usize;
        let mut tmp = [0u8; 13];
        tmp[0] = tag_byte;
        r.src.read_exact_bytes(&mut tmp[1..total_len])?;
        let (expr, _) = decode_v2_expr_slice(&tmp[..total_len])?;
        builder.push_expr(expr)?;
    }
    r.finish()?;
    Ok(builder)
}

#[cfg(any(feature = "native-io", test))]
pub(super) fn decode_sec_exprs_v2<S: SnapSource>(
    r: &mut Reader<S>,
) -> Result<Vec<ExprHot>, KernelError> {
    let n = r.read_u32()? as usize;
    if n >= MAX_GLOBAL_EXPR_ID {
        return Err(corrupt(
            "snapshot expr_hot count exceeds MAX_GLOBAL_EXPR_ID",
        ));
    }
    let mut hot = r.alloc_vec(n, 2)?;
    while hot.len() < n {
        let avail = r.src.peek_slice()?;
        if avail.len() >= 13 {
            let mut pos = 0usize;
            while hot.len() < n && pos + 13 <= avail.len() {
                let (expr, len) = decode_v2_expr_slice(&avail[pos..])?;
                hot.push(expr);
                pos += len;
            }
            r.src.consume(pos);
            continue;
        }
        let tag_byte = r.read_u8()?;
        let Some(&total_len) = V2_EXPR_LEN.get(tag_byte as usize) else {
            return Err(corrupt(format!(
                "invalid v2 ExprTag byte {tag_byte} in snapshot"
            )));
        };
        let total_len = total_len as usize;
        let mut tmp = [0u8; 13];
        tmp[0] = tag_byte;
        r.src.read_exact_bytes(&mut tmp[1..total_len])?;
        let (expr, _) = decode_v2_expr_slice(&tmp[..total_len])?;
        hot.push(expr);
    }
    r.finish()?;
    Ok(hot)
}

pub(super) struct DecodedColdTables {
    pub(super) binders: Vec<ColdBinder>,
    pub(super) levels: Vec<LevelId>,
    pub(super) bignats: Vec<BigUint>,
    pub(super) strings: Vec<Box<str>>,
}

pub(super) fn decode_sec_cold<S: SnapSource>(
    r: &mut Reader<S>,
) -> Result<DecodedColdTables, KernelError> {
    let nb = r.read_u32()? as usize;
    let mut binders = r.alloc_vec(nb, 5)?;
    while binders.len() < nb {
        let avail = r.src.peek_slice()?;
        let take = (nb - binders.len()).min(avail.len() / 5);
        if take > 0 {
            let bytes = take * 5;
            for rec in avail[..bytes].as_chunks::<5>().0 {
                let name = NameId(u32::from_le_bytes([rec[0], rec[1], rec[2], rec[3]]));
                let info = u8_to_binder_info(rec[4])?;
                binders.push(ColdBinder { name, info });
            }
            r.src.consume(bytes);
        } else {
            let name = NameId(r.read_u32()?);
            let info = u8_to_binder_info(r.read_u8()?)?;
            binders.push(ColdBinder { name, info });
        }
    }

    let nl = r.read_u32()? as usize;
    let mut clevels = r.alloc_vec(nl, 4)?;
    while clevels.len() < nl {
        let avail = r.src.peek_slice()?;
        let take = (nl - clevels.len()).min(avail.len() / 4);
        if take > 0 {
            let bytes = take * 4;
            for rec in avail[..bytes].as_chunks::<4>().0 {
                clevels.push(LevelId(u32::from_le_bytes(*rec)));
            }
            r.src.consume(bytes);
        } else {
            clevels.push(LevelId(r.read_u32()?));
        }
    }

    let nbig = r.read_u32()? as usize;
    let mut bignats = r.alloc_vec(nbig, 4)?;
    for _ in 0..nbig {
        let raw = r.read_bytes_into_scratch()?;
        bignats.push(BigUint::from_bytes_be(raw));
    }

    let ns = r.read_u32()? as usize;
    let mut strings = r.alloc_vec(ns, 4)?;
    for _ in 0..ns {
        strings.push(r.read_boxed_str()?);
    }
    r.finish()?;
    Ok(DecodedColdTables {
        binders,
        levels: clevels,
        bignats,
        strings,
    })
}

pub(super) fn decode_sec_decls<S: SnapSource>(
    r: &mut Reader<S>,
    verified_decl_len: u64,
) -> Result<Vec<Decl>, KernelError> {
    let nd = r.read_u32()? as usize;
    let mut ds = r.alloc_vec(nd, 16)?;
    for _ in 0..nd {
        let d = r.read_decl()?;
        let lam_arity = r.read_u16()?;
        let used_args = r.read_u64()?;
        let body_head = r.read_u32()?;
        if lam_arity != 0 || used_args != 0 || body_head != 0 {
            return Err(corrupt("snapshot decl_meta mismatch recomputed value"));
        }
        ds.push(d);
    }
    r.finish()?;
    if ds.len() as u64 != verified_decl_len {
        return Err(corrupt(format!(
            "snapshot decl count {} does not match header verified_decl_len {verified_decl_len}",
            ds.len()
        )));
    }
    Ok(ds)
}

pub(super) fn decode_sec_decls_v2<S: SnapSource>(
    r: &mut Reader<S>,
    verified_decl_len: u64,
) -> Result<Vec<Decl>, KernelError> {
    let nd = r.read_u32()? as usize;
    let mut ds = r.alloc_vec(nd, 14)?;
    for _ in 0..nd {
        ds.push(r.read_decl()?);
    }
    r.finish()?;
    if ds.len() as u64 != verified_decl_len {
        return Err(corrupt(format!(
            "snapshot decl count {} does not match header verified_decl_len {verified_decl_len}",
            ds.len()
        )));
    }
    Ok(ds)
}

pub(super) fn decode_sec_ind_blocks<S: SnapSource>(
    r: &mut Reader<S>,
) -> Result<Vec<InductiveBlockSpan>, KernelError> {
    let nb = r.read_u32()? as usize;
    let mut out = r.alloc_vec(nb, 24)?;
    while out.len() < nb {
        let avail = r.src.peek_slice()?;
        let take = (nb - out.len()).min(avail.len() / 24);
        if take > 0 {
            let bytes = take * 24;
            for rec in avail[..bytes].as_chunks::<24>().0 {
                out.push(InductiveBlockSpan {
                    types_start: u32_at(rec, 0),
                    types_end: u32_at(rec, 4),
                    ctors_start: u32_at(rec, 8),
                    ctors_end: u32_at(rec, 12),
                    recs_start: u32_at(rec, 16),
                    recs_end: u32_at(rec, 20),
                });
            }
            r.src.consume(bytes);
        } else {
            out.push(InductiveBlockSpan {
                types_start: r.read_u32()?,
                types_end: r.read_u32()?,
                ctors_start: r.read_u32()?,
                ctors_end: r.read_u32()?,
                recs_start: r.read_u32()?,
                recs_end: r.read_u32()?,
            });
        }
    }
    r.finish()?;
    Ok(out)
}

pub(super) fn decode_sec_extra_theorems<S: SnapSource>(
    r: &mut Reader<S>,
) -> Result<Vec<Decl>, KernelError> {
    let ne = r.read_u32()? as usize;
    let mut out = r.alloc_vec(ne, 12)?;
    for _ in 0..ne {
        out.push(r.read_decl()?);
    }
    r.finish()?;
    Ok(out)
}

fn read_u32_vec_bulk<S: SnapSource>(
    r: &mut Reader<S>,
    count: usize,
) -> Result<Vec<u32>, KernelError> {
    let mut out = r.alloc_vec(count, 4)?;
    while out.len() < count {
        let avail = r.src.peek_slice()?;
        let take = (count - out.len()).min(avail.len() / 4);
        if take > 0 {
            let bytes = take * 4;
            for rec in avail[..bytes].as_chunks::<4>().0 {
                out.push(u32::from_le_bytes(*rec));
            }
            r.src.consume(bytes);
        } else {
            out.push(r.read_u32()?);
        }
    }
    Ok(out)
}

fn decode_dep_table<S: SnapSource>(
    r: &mut Reader<S>,
    decl_count: usize,
    label: &str,
) -> Result<Vec<(u32, Vec<u32>)>, KernelError> {
    let n_entries = r.read_u32()? as usize;
    let total_deps = r.read_u32()? as usize;
    let hdr_bytes = n_entries
        .checked_mul(8)
        .ok_or_else(|| corrupt(format!("{label} header size overflow")))?;
    let dep_bytes = total_deps
        .checked_mul(4)
        .ok_or_else(|| corrupt(format!("{label} dep size overflow")))?;
    let total_needed = hdr_bytes
        .checked_add(dep_bytes)
        .ok_or_else(|| corrupt(format!("{label} section size overflow")))?;
    if total_needed > r.remaining() {
        return Err(corrupt(format!(
            "snapshot {label} section truncated relative to declared count"
        )));
    }

    let mut headers: Vec<(u32, u32)> = Vec::new();
    headers
        .try_reserve_exact(n_entries)
        .map_err(|_| corrupt("snapshot allocation failed"))?;
    let mut prev_slot: Option<u32> = None;
    let mut sum_deps = 0usize;
    for _ in 0..n_entries {
        let slot = r.read_u32()?;
        let len = r.read_u32()?;
        if (slot as usize) >= decl_count {
            return Err(corrupt(format!("{label} slot {slot} out of bounds")));
        }
        if let Some(prev) = prev_slot {
            if slot <= prev {
                return Err(corrupt(format!("{label} slots must be strictly ascending")));
            }
        }
        prev_slot = Some(slot);
        sum_deps = sum_deps
            .checked_add(len as usize)
            .ok_or_else(|| corrupt(format!("{label} dep count overflow")))?;
        headers.push((slot, len));
    }
    if sum_deps != total_deps {
        return Err(corrupt(format!(
            "{label} total_deps {total_deps} does not match sum of entry lengths {sum_deps}"
        )));
    }

    let flat_deps = read_u32_vec_bulk(r, total_deps)?;
    let mut out: Vec<(u32, Vec<u32>)> = Vec::new();
    out.try_reserve_exact(n_entries)
        .map_err(|_| corrupt("snapshot allocation failed"))?;
    let mut off = 0usize;
    for (slot, len) in headers {
        let end = off + len as usize;
        let slice = &flat_deps[off..end];
        let mut prev_dep: Option<u32> = None;
        for &dep in slice {
            if (dep as usize) >= decl_count {
                return Err(corrupt(format!("{label} dep {dep} out of bounds")));
            }
            if let Some(pd) = prev_dep {
                if dep <= pd {
                    return Err(corrupt(format!(
                        "{label} deps for slot {slot} must be strictly ascending"
                    )));
                }
            }
            prev_dep = Some(dep);
        }
        let mut deps = Vec::new();
        deps.try_reserve_exact(slice.len())
            .map_err(|_| corrupt("snapshot allocation failed"))?;
        deps.extend_from_slice(slice);
        out.push((slot, deps));
        off = end;
    }
    Ok(out)
}

pub(super) fn decode_sec_lazy_meta<S: SnapSource>(
    r: &mut Reader<S>,
    verified_decl_len: u64,
) -> Result<SnapshotLazyMeta, KernelError> {
    let decl_count =
        usize::try_from(verified_decl_len).map_err(|_| corrupt("snapshot decl count overflow"))?;
    let n_demoted = r.read_u32()? as usize;
    let demoted_theorem_slots = read_u32_vec_bulk(r, n_demoted)?;
    let mut prev: Option<u32> = None;
    for &slot in &demoted_theorem_slots {
        if (slot as usize) >= decl_count {
            return Err(corrupt(format!(
                "demoted_theorem_slots entry {slot} out of bounds"
            )));
        }
        if let Some(p) = prev {
            if slot <= p {
                return Err(corrupt("demoted_theorem_slots must be strictly ascending"));
            }
        }
        prev = Some(slot);
    }
    let elided_proof_deps = decode_dep_table(r, decl_count, "elided_proof_deps")?;
    let stripped_val_deps = decode_dep_table(r, decl_count, "stripped_val_deps")?;
    r.finish()?;
    Ok(SnapshotLazyMeta {
        demoted_theorem_slots,
        elided_proof_deps,
        stripped_val_deps,
    })
}
