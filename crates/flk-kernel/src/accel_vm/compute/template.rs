use super::state::*;
use crate::nat::NatOp;
use crate::source::{
    DeclKind, Name, BVAR_MASK, E, HIGH_USE, NAT_COLD_BIG, NAT_INLINE_U32, NAT_TABLE_U64,
    OPEN_LEVELS, TAG_APP, TAG_BVAR, TAG_BYTES, TAG_CONST, TAG_LAM, TAG_LET, TAG_NAT, TAG_PI,
    TAG_PROJ, TAG_SORT, TAG_STR,
};

impl<'a> Machine<'a> {
    /// Attempt to run (or lazily compile and run) a `Def` template inside the `'tco` loop.
    pub(super) fn try_run_compiled_def(
        &mut self,
        name: Name,
        decl_ix: u32,
        rhs: E,
        call_arity: usize,
    ) -> CompiledCall {
        if self.p.expr(rhs).tag() != TAG_LAM {
            return CompiledCall::Fallback;
        }
        let lookup = self
            .s
            .templates
            .as_ref()
            .map_or(TemplateLookup::Unknown, |t| t.lookup(name));
        let def_id = match lookup {
            TemplateLookup::Compiled(id) => id,
            TemplateLookup::Uncompilable => return CompiledCall::Fallback,
            TemplateLookup::Unknown => {
                if self.s.templates.is_none() {
                    self.s.templates = Some(Box::new(TemplateStore::default()));
                }
                if !self.s.templates.as_ref().is_some_and(|t| t.has_capacity()) {
                    return CompiledCall::Fallback;
                }
                match self.compile_def_into_store(name, decl_ix, rhs) {
                    CompileOutcome::Compiled(id) => id,
                    CompileOutcome::Uncompilable => {
                        if let Some(t) = self.s.templates.as_mut() {
                            t.mark_uncompilable(name);
                        }
                        return CompiledCall::Fallback;
                    }
                    CompileOutcome::OutOfScope => return CompiledCall::Fallback,
                }
            }
        };

        let cdef = {
            let Some(store) = self.s.templates.as_ref() else {
                return CompiledCall::Fallback;
            };
            store.defs[def_id as usize]
        };
        if call_arity < cdef.arity as usize
            || self.limit < cdef.min_limit
            || (cdef.need_can_nat && !self.can_nat)
            || (cdef.need_can_bool && !self.can_bool)
            || (cdef.need_string_canonical && !self.string_canonical)
            || (cdef.need_byte_array_valid && !self.byte_array_valid)
        {
            return CompiledCall::Fallback;
        }

        let mut regs = [0u32; MAX_TCO_REGS];
        for slot in regs.iter_mut().take(cdef.arity as usize) {
            let Some(arg) = self.s.args.pop() else {
                return CompiledCall::Abort;
            };
            *slot = arg;
        }
        self.exec_template_block(cdef.entry_block, &mut regs)
    }

    #[inline(always)]
    fn read_lam_env_fast(&self, cur: T) -> Option<(usize, T, T, T, T)> {
        if cur == 0 {
            return Some((0, 0, 0, 0, 0));
        }
        if (cur & KIND) != 0 {
            return None;
        }
        let Cell::Slot(s0, p0) = self.s.cells[cur as usize] else {
            return None;
        };
        if p0 == 0 {
            return Some((1, s0, 0, 0, 0));
        }
        if (p0 & KIND) != 0 {
            return None;
        }
        let Cell::Slot(s1, p1) = self.s.cells[p0 as usize] else {
            return None;
        };
        if p1 == 0 {
            return Some((2, s1, s0, 0, 0));
        }
        if (p1 & KIND) != 0 {
            return None;
        }
        let Cell::Slot(s2, p2) = self.s.cells[p1 as usize] else {
            return None;
        };
        if p2 == 0 {
            return Some((3, s2, s1, s0, 0));
        }
        if (p2 & KIND) != 0 {
            return None;
        }
        let Cell::Slot(s3, p3) = self.s.cells[p2 as usize] else {
            return None;
        };
        if p3 == 0 {
            return Some((4, s3, s2, s1, s0));
        }
        None
    }

    /// Allocate a lazy thunk for `TemplateOp::Thunk` (guaranteed non-erased, non-ctor, open)
    /// while probing the 1-var `captured` cache BEFORE allocating `Cell::Slot`s on hit.
    #[inline]
    fn make_template_thunk(
        &mut self,
        e: E,
        env_regs: &[u16],
        regs: &[T; MAX_TCO_REGS],
    ) -> Option<T> {
        let uses_all = self.p.uses(e);
        if self.cap_cooldown == 0 && (uses_all & (HIGH_USE | OPEN_LEVELS)) == 0 {
            let uses = uses_all & BVAR_MASK;
            if uses.is_power_of_two() {
                let idx = uses.trailing_zeros() as usize;
                // `env_regs` is stored outer-to-inner (`env_regs[env_len - 1 - idx]` holds `BVar(idx)`).
                if let Some(pos) = env_regs.len().checked_sub(1 + idx) {
                    let r = env_regs[pos];
                    if r != UNUSED_REG {
                        return self.make_template_captured_thunk(
                            e,
                            env_regs,
                            regs,
                            regs[r as usize],
                        );
                    }
                }
            }
        }
        let mut env = 0u32;
        for &r in env_regs {
            let v = if r == UNUSED_REG { 0 } else { regs[r as usize] };
            env = self.alloc(Cell::Slot(v, env))?;
        }
        self.make_thunk::<false>(e, env)
    }

    /// Out-of-line 1-var `captured` lookup/insert for `TemplateOp::Thunk`: avoids allocating
    /// `Cell::Slot` chain on cache hit and avoids walking `Cell::Slot`s to extract `key`.
    #[inline(never)]
    fn make_template_captured_thunk(
        &mut self,
        e: E,
        env_regs: &[u16],
        regs: &[T; MAX_TCO_REGS],
        raw_val: T,
    ) -> Option<T> {
        self.cap_probes += 1;
        let key = self.deref(raw_val);
        if key != 0
            && (key & KIND) == 0
            && matches!(
                self.s.cells[key as usize],
                Cell::Data1(..)
                    | Cell::Data2(..)
                    | Cell::Data(..)
                    | Cell::ListSnoc(..)
                    | Cell::Quot(..)
                    | Cell::Lam(..)
                    | Cell::NatTrans(_)
                    | Cell::Big(..)
                    | Cell::Wide(..)
                    | Cell::Bytes(_)
            )
        {
            if let Some(&cached) = self.s.captured.get(&(e, key)) {
                self.cap_hits += 1;
                if self.cap_probes >= self.cap_window {
                    self.cap_probes = 0;
                    self.cap_hits = 0;
                    self.cap_backoff = CAP_INITIAL_BACKOFF;
                    self.cap_window = CAP_PROBE_WINDOW;
                }
                return Some(cached);
            }
            let mut env = 0u32;
            for &r in env_regs {
                let v = if r == UNUSED_REG { 0 } else { regs[r as usize] };
                env = self.alloc(Cell::Slot(v, env))?;
            }
            let t = self.alloc(Cell::Thunk(e, env))?;
            if self.s.captured.len() < MAX_CAPTURED_CACHE {
                self.s.captured.insert((e, key), t);
            }
            self.finish_cap_probe();
            return Some(t);
        }
        let mut env = 0u32;
        for &r in env_regs {
            let v = if r == UNUSED_REG { 0 } else { regs[r as usize] };
            env = self.alloc(Cell::Slot(v, env))?;
        }
        self.finish_cap_probe();
        self.alloc(Cell::Thunk(e, env))
    }

    #[cold]
    #[inline(never)]
    fn record_pending_answer(&mut self, pid: u32, val: T) {
        if pid as usize + 1 == self.s.pending_answers.len() {
            if let Some(key) = self.s.pending_answers.pop() {
                if val != 0 && self.s.answers.len() < MAX_ANSWERS {
                    self.s.answers.insert(key, val);
                }
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn copy_call_args_wide(
        regs: &mut [T; MAX_TCO_REGS],
        arg_regs: &[u16],
        ar: usize,
        args_stack: &mut Vec<T>,
    ) {
        let mut next_args = [0u32; 24];
        for k in 0..ar {
            next_args[k] = regs[arg_regs[k] as usize];
        }
        for &r in arg_regs[ar..].iter().rev() {
            args_stack.push(regs[r as usize]);
        }
        regs[..ar].copy_from_slice(&next_args[..ar]);
    }

    #[cold]
    #[inline(never)]
    fn try_call_lam_wide(
        &mut self,
        templates: &TemplateStore,
        body_e: E,
        lam_env: T,
        arg_regs: &[u16],
        regs: &mut [T; MAX_TCO_REGS],
    ) -> Option<u32> {
        let mut env_tmp = [0u32; 12];
        let env_len = self.read_lam_env_slots(lam_env, &mut env_tmp)?;
        let TemplateLookup::Compiled(callee_id) = templates.lookup_lam(body_e, env_len as u8)
        else {
            return None;
        };
        let callee = templates.defs[callee_id as usize];
        let ar = callee.arity as usize;
        if ar <= arg_regs.len()
            && env_len + ar <= MAX_TCO_REGS
            && self.limit >= callee.min_limit
            && (!callee.need_can_nat || self.can_nat)
            && (!callee.need_can_bool || self.can_bool)
            && (!callee.need_string_canonical || self.string_canonical)
            && (!callee.need_byte_array_valid || self.byte_array_valid)
        {
            let mut next_args = [0u32; 24];
            for k in 0..ar {
                next_args[k] = regs[arg_regs[k] as usize];
            }
            for &r in arg_regs[ar..].iter().rev() {
                self.s.args.push(regs[r as usize]);
            }
            for k in 0..env_len {
                regs[k] = env_tmp[env_len - 1 - k];
            }
            regs[env_len..env_len + ar].copy_from_slice(&next_args[..ar]);
            return Some(callee.entry_block);
        }
        None
    }

    #[inline(always)]
    pub(super) fn read_lam_env_slots(&self, mut cur: T, out: &mut [T; 12]) -> Option<usize> {
        let mut n = 0usize;
        while cur != 0 {
            if n >= 12 || (cur & KIND) != 0 {
                return None;
            }
            let Cell::Slot(val, prev) = self.s.cells[cur as usize] else {
                return None;
            };
            out[n] = val;
            n += 1;
            cur = prev;
        }
        Some(n)
    }

    /// Attempt to run (or lazily compile after 4 beta-calls) a hot anonymous `Cell::Lam(body_e, env)`
    /// closure via `TemplateStore` so higher-order loops (`Fin.all`, `Nat.decidableBallLT`, etc.)
    /// execute compiled bytecode directly without interpreted `drive::<false>` / `make_thunk` churn.
    pub(super) fn try_run_compiled_lam(&mut self, body_e: E, lam_env: T) -> CompiledCall {
        const HOT_LAM_CALLS: u8 = 4;
        let call_arity = self.s.args.len().saturating_sub(self.base);
        if call_arity == 0 {
            return CompiledCall::Fallback;
        }
        let mut env_tmp = [0u32; 12];
        let Some(env_len) = self.read_lam_env_slots(lam_env, &mut env_tmp) else {
            return CompiledCall::Fallback;
        };
        let env_len_u8 = env_len as u8;
        let lookup = self
            .s
            .templates
            .as_ref()
            .map_or(TemplateLookup::Unknown, |t| {
                t.lookup_lam(body_e, env_len_u8)
            });
        let def_id = match lookup {
            TemplateLookup::Compiled(id) => id,
            TemplateLookup::Uncompilable => return CompiledCall::Fallback,
            TemplateLookup::Unknown => {
                if self.s.templates.is_none() {
                    self.s.templates = Some(Box::new(TemplateStore::default()));
                }
                let ready = {
                    let Some(t) = self.s.templates.as_mut() else {
                        return CompiledCall::Fallback;
                    };
                    if !t.has_capacity() {
                        return CompiledCall::Fallback;
                    }
                    if t.lam_hits.len() >= MAX_COMPILED_DEFS * 2
                        && !t.lam_hits.contains_key(&(body_e, env_len_u8))
                    {
                        return CompiledCall::Fallback;
                    }
                    let cnt = t.lam_hits.entry((body_e, env_len_u8)).or_insert(0);
                    *cnt = cnt.saturating_add(1);
                    *cnt >= HOT_LAM_CALLS
                };
                if !ready {
                    return CompiledCall::Fallback;
                }
                match self.compile_lam_into_store(body_e, env_len_u8) {
                    CompileOutcome::Compiled(id) => id,
                    CompileOutcome::Uncompilable => {
                        if let Some(t) = self.s.templates.as_mut() {
                            t.mark_uncompilable_lam(body_e, env_len_u8);
                        }
                        return CompiledCall::Fallback;
                    }
                    CompileOutcome::OutOfScope => return CompiledCall::Fallback,
                }
            }
        };

        let cdef = {
            let Some(store) = self.s.templates.as_ref() else {
                return CompiledCall::Fallback;
            };
            store.defs[def_id as usize]
        };
        let ar = cdef.arity as usize;
        if call_arity < ar
            || env_len + ar > MAX_TCO_REGS
            || self.limit < cdef.min_limit
            || (cdef.need_can_nat && !self.can_nat)
            || (cdef.need_can_bool && !self.can_bool)
            || (cdef.need_string_canonical && !self.string_canonical)
            || (cdef.need_byte_array_valid && !self.byte_array_valid)
        {
            return CompiledCall::Fallback;
        }
        let mut regs = [0u32; MAX_TCO_REGS];
        for k in 0..env_len {
            regs[k] = env_tmp[env_len - 1 - k];
        }
        for slot in regs[env_len..env_len + ar].iter_mut() {
            let Some(arg) = self.s.args.pop() else {
                return CompiledCall::Abort;
            };
            *slot = arg;
        }
        self.exec_template_block(cdef.entry_block, &mut regs)
    }

    pub(super) fn exec_template_block(
        &mut self,
        start_block: u32,
        regs: &mut [T; MAX_TCO_REGS],
    ) -> CompiledCall {
        let Some(templates) = self.s.templates.take() else {
            return CompiledCall::Abort;
        };
        let exit = self.run_template_inner(&templates, start_block, regs);
        self.s.templates = Some(templates);
        match exit {
            TemplateExit::Control(ctrl) => CompiledCall::Control(ctrl),
            TemplateExit::DispatchConst(callee) => match self.dispatch_const::<false>(callee) {
                Some(ctrl) => CompiledCall::Control(ctrl),
                None => CompiledCall::Abort,
            },
            TemplateExit::Abort => CompiledCall::Abort,
        }
    }

    pub(super) fn resume_template_switch(&mut self, switch_id: u32, mut val: T) -> Option<Control> {
        let vd = self.deref(val);
        if (vd & KIND) == 0 && vd != 0 && matches!(self.s.cells[vd as usize], Cell::ListSnoc(..)) {
            match self.flatten_list_snoc_step(vd)? {
                Ok(cons_head) => {
                    if self.s.cells.len() >= self.threshold {
                        self.push_frame(Need::TemplateSwitch(switch_id));
                        return Some(Control::Atom(cons_head));
                    }
                    val = cons_head;
                }
                Err((deep_id, base_thunk)) => {
                    self.push_frame(Need::TemplateSwitch(switch_id));
                    self.s.args.push(vd);
                    self.push_frame(Need::FlattenListSnoc(deep_id));
                    return Some(Control::Atom(base_thunk));
                }
            }
        }
        let templates = self.s.templates.take()?;
        let Some(sw) = templates.switches.get(switch_id as usize).copied() else {
            self.s.templates = Some(templates);
            return None;
        };
        let mut regs = [0u32; MAX_TCO_REGS];
        let cap_slice = &templates.reg_args[sw.cap_start as usize..][..sw.cap_len as usize];
        let cap_n = cap_slice.len();
        let args_len = self.s.args.len();
        if args_len < cap_n {
            self.s.templates = Some(templates);
            return None;
        }
        let args_base = args_len - cap_n;
        for (k, &r) in cap_slice.iter().enumerate() {
            regs[r as usize] = self.s.args[args_base + k];
        }
        self.s.args.truncate(args_base);
        let val_d = self.deref(val);
        let Some(arm_block) = self
            .try_dispatch_switch_fast(&templates, sw, val_d, &mut regs)
            .or_else(|| self.match_switch_arm(&templates, sw, val_d, &mut regs))
        else {
            self.s.templates = Some(templates);
            return None;
        };
        let exit = self.run_template_inner(&templates, arm_block, &mut regs);
        self.s.templates = Some(templates);
        match exit {
            TemplateExit::Control(ctrl) => Some(ctrl),
            TemplateExit::DispatchConst(callee) => self.dispatch_const::<false>(callee),
            TemplateExit::Abort => None,
        }
    }

    #[inline(always)]
    fn find_switch_arm(arms: &[SwitchArm], ctor: Name, fields: u16) -> Option<SwitchArm> {
        if arms.len() == 2 {
            let a0 = arms[0];
            if a0.ctor == ctor && a0.fields == fields {
                return Some(a0);
            }
            let a1 = arms[1];
            if a1.ctor == ctor && a1.fields == fields {
                return Some(a1);
            }
            return None;
        }
        arms.iter()
            .find(|a| a.ctor == ctor && a.fields == fields)
            .copied()
    }

    /// Inline fast switch dispatch for `DATA0_TAG`, `NUM_TAG`, `Cell::Data1`, `Cell::Data2`, and
    /// `Cell::Data` (expecting `val` already `deref`'d). Returns `None` without mutating `regs`
    /// for non-fast cells (`Wide`, `Big`, `Bytes`, `Power`, `Ones`, `Shifted`, thunks, etc.).
    #[inline(always)]
    pub(super) fn try_dispatch_switch_fast(
        &self,
        templates: &TemplateStore,
        sw: TemplateSwitch,
        val: T,
        regs: &mut [T; MAX_TCO_REGS],
    ) -> Option<u32> {
        let kind = val & KIND;
        if sw.arms_len == 0 {
            if kind == NUM_TAG {
                regs[sw.major_reg as usize] = val;
                return Some(sw.arms_start);
            }
            return None;
        }
        let arms = &templates.arms[sw.arms_start as usize..][..sw.arms_len as usize];
        if kind == DATA0_TAG {
            let arm = Self::find_switch_arm(arms, val & ID_MASK, 0)?;
            return Some(arm.block);
        }
        if kind == NUM_TAG {
            let k = val & ID_MASK;
            if k == 0 {
                let arm = Self::find_switch_arm(arms, self.prim.zero, 0)?;
                return Some(arm.block);
            }
            let arm = Self::find_switch_arm(arms, self.prim.succ, 1)?;
            regs[arm.field_dst_reg as usize] = val - 1;
            return Some(arm.block);
        }
        if kind == 0 && val != 0 {
            match self.s.cells[val as usize] {
                Cell::Data1(ctor, f0) => {
                    let arm = Self::find_switch_arm(arms, ctor, 1)?;
                    regs[arm.field_dst_reg as usize] = f0;
                    return Some(arm.block);
                }
                Cell::Data2(ctor, f0, f1) => {
                    let arm = Self::find_switch_arm(arms, ctor, 2)?;
                    let dst = arm.field_dst_reg as usize;
                    regs[dst] = f0;
                    regs[dst + 1] = f1;
                    return Some(arm.block);
                }
                Cell::Data(ctor, fields) => {
                    let nf = u16::try_from(fields.len).ok()?;
                    let arm = Self::find_switch_arm(arms, ctor, nf)?;
                    let dst = arm.field_dst_reg as usize;
                    let st = fields.start as usize;
                    let ln = fields.len as usize;
                    for k in 0..ln {
                        regs[dst + k] = self.s.packed[st + ln - 1 - k];
                    }
                    return Some(arm.block);
                }
                Cell::Thunk(..)
                | Cell::Lam(..)
                | Cell::App(..)
                | Cell::Proj(..)
                | Cell::Quot(..)
                | Cell::Family(..)
                | Cell::TypeConst(_)
                | Cell::Slot(..)
                | Cell::Evacuated(..)
                | Cell::Wide(_)
                | Cell::Big(_)
                | Cell::Bytes(_)
                | Cell::Shifted(..)
                | Cell::MaskedShift(..)
                | Cell::Power(_)
                | Cell::Ones(_)
                | Cell::Inverted(..)
                | Cell::NatTrans(_)
                | Cell::ListSnoc(..)
                | Cell::Alias(_)
                | Cell::Moved(_)
                | Cell::Busy
                | Cell::Empty => {}
            }
        }
        None
    }

    #[inline]
    pub(super) fn match_switch_arm(
        &mut self,
        templates: &TemplateStore,
        sw: TemplateSwitch,
        val: T,
        regs: &mut [T; MAX_TCO_REGS],
    ) -> Option<u32> {
        if sw.arms_len == 0 {
            let v = self.deref(val);
            let kind = v & KIND;
            let out = if kind == NUM_TAG {
                v
            } else if kind == DATA0_TAG
                && (v & ID_MASK) == self.prim.zero
                && self.prim.zero != 0
                && self.can_nat
            {
                NUM_TAG
            } else if kind == 0 && v != 0 {
                match self.s.cells[v as usize] {
                    Cell::Wide(_) | Cell::Big(_) | Cell::Power(_) | Cell::Ones(_) => v,
                    Cell::Shifted(..) | Cell::MaskedShift(..) => {
                        if let Some((idx, shift, max_bits)) = self.big_slab_slice_ref(v) {
                            let width = match max_bits {
                                Some(w) => w,
                                None => u32::try_from(
                                    self.s.bigs.bit_len(idx).saturating_sub(u64::from(shift)),
                                )
                                .ok()?,
                            };
                            let mut buf = std::mem::take(&mut self.s.limb_scratch);
                            let ok = super::bignat_slab::limbs_slice_bits_into(
                                self.s.bigs.limbs(idx),
                                u64::from(shift),
                                width,
                                &mut buf,
                            );
                            let res = ok.and_then(|()| self.big_limbs(&buf));
                            self.s.limb_scratch = buf;
                            res?
                        } else {
                            let nv = self.as_nat_val(v)?;
                            self.nat_val_to_t(nv)?
                        }
                    }
                    Cell::Inverted(..) => {
                        let nv = self.as_nat_val(v)?;
                        self.nat_val_to_t(nv)?
                    }
                    Cell::Thunk(..)
                    | Cell::Lam(..)
                    | Cell::App(..)
                    | Cell::Proj(..)
                    | Cell::Data1(..)
                    | Cell::Data2(..)
                    | Cell::Data(..)
                    | Cell::Quot(..)
                    | Cell::Family(..)
                    | Cell::TypeConst(_)
                    | Cell::Bytes(_)
                    | Cell::Slot(..)
                    | Cell::Evacuated(..)
                    | Cell::NatTrans(_)
                    | Cell::ListSnoc(..)
                    | Cell::Alias(_)
                    | Cell::Moved(_)
                    | Cell::Busy
                    | Cell::Empty => return None,
                }
            } else {
                return None;
            };
            regs[sw.major_reg as usize] = out;
            return Some(sw.arms_start);
        }
        let (ctor_name, field_vals) = self.decompose_rec_major(val)?;
        let arms = &templates.arms[sw.arms_start as usize..][..sw.arms_len as usize];
        let arm = arms.iter().find(|a| a.ctor == ctor_name)?;
        if field_vals.len() != arm.fields as usize {
            return None;
        }
        let dst = arm.field_dst_reg as usize;
        match field_vals {
            RecFields::Empty => {}
            RecFields::One(f0) => {
                regs[dst] = f0;
            }
            RecFields::Two(f0, f1) => {
                regs[dst] = f0;
                regs[dst + 1] = f1;
            }
            RecFields::Packed(f) => {
                let st = f.start as usize;
                let ln = f.len as usize;
                for k in 0..ln {
                    regs[dst + k] = self.s.packed[st + ln - 1 - k];
                }
            }
        }
        Some(arm.block)
    }

    /// Attempt to directly enter a compiled template for a non-WHNF `Cell::App` (1..=3 args)
    /// or `Cell::Thunk(e, env)` (1..=3 `BVar`/`Nat` args) without exiting `run_template_inner`
    /// to `drive::<false>` / `dispatch_const` / `try_run_compiled_def`.
    /// Caller must guarantee `!need_gc` and `self.s.args.len() == self.base`.
    #[inline(never)]
    pub(super) fn try_enter_thunk_or_app(
        &mut self,
        templates: &TemplateStore,
        target: T,
        regs: &mut [T; MAX_TCO_REGS],
    ) -> EnterTarget {
        if (target & KIND) != 0 || target == 0 {
            return EnterTarget::Fallback;
        }
        let mut callee_name = 0u32;
        let mut app_args = [0u32; 3];
        let mut n_app = 0usize;
        match self.s.cells[target as usize] {
            Cell::App(f1, a2) => {
                if (f1 & KIND) == SYM_TAG {
                    callee_name = f1 & ID_MASK;
                    app_args[0] = a2;
                    n_app = 1;
                } else if (f1 & KIND) == 0 && f1 != 0 {
                    if let Cell::App(f0, a1) = self.s.cells[f1 as usize] {
                        if (f0 & KIND) == SYM_TAG {
                            callee_name = f0 & ID_MASK;
                            app_args[0] = a1;
                            app_args[1] = a2;
                            n_app = 2;
                        } else if (f0 & KIND) == 0 && f0 != 0 {
                            if let Cell::App(fh, a0) = self.s.cells[f0 as usize] {
                                if (fh & KIND) == SYM_TAG {
                                    callee_name = fh & ID_MASK;
                                    app_args[0] = a0;
                                    app_args[1] = a1;
                                    app_args[2] = a2;
                                    n_app = 3;
                                }
                            }
                        }
                    }
                }
            }
            Cell::Thunk(e, env) => {
                let mut cur = e;
                let mut arg_es = [0u32; 3];
                let mut k = 0usize;
                while k < 3 {
                    let n = self.p.expr(cur);
                    if n.tag() != TAG_APP {
                        break;
                    }
                    arg_es[k] = n.b();
                    cur = n.a();
                    k += 1;
                }
                if k == 0 {
                    return EnterTarget::Fallback;
                }
                let hn = self.p.expr(cur);
                if hn.tag() != TAG_CONST {
                    return EnterTarget::Fallback;
                }
                callee_name = hn.a();
                let TemplateLookup::Compiled(callee_id) = templates.lookup(callee_name) else {
                    return EnterTarget::Fallback;
                };
                let callee = templates.defs[callee_id as usize];
                if callee.arity as usize != k
                    || self.limit < callee.min_limit
                    || (callee.need_can_nat && !self.can_nat)
                    || (callee.need_can_bool && !self.can_bool)
                    || (callee.need_string_canonical && !self.string_canonical)
                    || (callee.need_byte_array_valid && !self.byte_array_valid)
                {
                    return EnterTarget::Fallback;
                }
                let mut bvar_idx = [u32::MAX; 3];
                let mut max_bvar = 0u32;
                let mut need_env = false;
                for i in 0..k {
                    let ae = arg_es[k - 1 - i];
                    let an = self.p.expr(ae);
                    if an.tag() == TAG_BVAR {
                        let b = an.b();
                        if b >= 16 {
                            return EnterTarget::Fallback;
                        }
                        bvar_idx[i] = b;
                        if b > max_bvar {
                            max_bvar = b;
                        }
                        need_env = true;
                    } else if an.tag() == TAG_NAT
                        && self.can_nat
                        && an.a() == NAT_INLINE_U32
                        && an.b() <= ID_MASK
                    {
                        app_args[i] = NUM_TAG | an.b();
                    } else {
                        return EnterTarget::Fallback;
                    }
                }
                if need_env {
                    let mut slots = [0u32; 16];
                    let mut cur_env = env;
                    let limit_idx = (max_bvar as usize) + 1;
                    for slot in slots.iter_mut().take(limit_idx) {
                        if cur_env == 0 || (cur_env & KIND) != 0 {
                            return EnterTarget::Fallback;
                        }
                        let Cell::Slot(v, prev) = self.s.cells[cur_env as usize] else {
                            return EnterTarget::Fallback;
                        };
                        *slot = v;
                        cur_env = prev;
                    }
                    for i in 0..k {
                        if bvar_idx[i] != u32::MAX {
                            app_args[i] = slots[bvar_idx[i] as usize];
                        }
                    }
                }
                self.begin_value_update(target);
                if callee.memoizable && self.fuel <= self.memo_warmup_fuel {
                    if let Some(cached) = self.try_probe_answer_args(callee_name, &app_args[..k]) {
                        return EnterTarget::Hit(cached);
                    }
                }
                regs[..k].copy_from_slice(&app_args[..k]);
                return EnterTarget::Jump(callee.entry_block);
            }
            Cell::Lam(..)
            | Cell::Proj(..)
            | Cell::Data1(..)
            | Cell::Data2(..)
            | Cell::Data(..)
            | Cell::Quot(..)
            | Cell::Family(..)
            | Cell::TypeConst(_)
            | Cell::Slot(..)
            | Cell::Evacuated(..)
            | Cell::Wide(_)
            | Cell::Big(_)
            | Cell::Bytes(_)
            | Cell::Shifted(..)
            | Cell::MaskedShift(..)
            | Cell::Power(_)
            | Cell::Ones(_)
            | Cell::Inverted(..)
            | Cell::NatTrans(_)
            | Cell::ListSnoc(..)
            | Cell::Alias(_)
            | Cell::Moved(_)
            | Cell::Busy
            | Cell::Empty => return EnterTarget::Fallback,
        }
        if n_app == 0 {
            return EnterTarget::Fallback;
        }
        let TemplateLookup::Compiled(callee_id) = templates.lookup(callee_name) else {
            return EnterTarget::Fallback;
        };
        let callee = templates.defs[callee_id as usize];
        if callee.arity as usize != n_app
            || self.limit < callee.min_limit
            || (callee.need_can_nat && !self.can_nat)
            || (callee.need_can_bool && !self.can_bool)
            || (callee.need_string_canonical && !self.string_canonical)
            || (callee.need_byte_array_valid && !self.byte_array_valid)
        {
            return EnterTarget::Fallback;
        }
        self.begin_value_update(target);
        if callee.memoizable && self.fuel <= self.memo_warmup_fuel {
            if let Some(cached) = self.try_probe_answer_args(callee_name, &app_args[..n_app]) {
                return EnterTarget::Hit(cached);
            }
        }
        regs[..n_app].copy_from_slice(&app_args[..n_app]);
        EnterTarget::Jump(callee.entry_block)
    }

    pub(super) fn run_template_inner(
        &mut self,
        templates: &TemplateStore,
        mut block_id: u32,
        regs: &mut [T; MAX_TCO_REGS],
    ) -> TemplateExit {
        'tco: loop {
            if self.fuel <= self.fuel_limit && !self.check_fuel_or_cancel() {
                return TemplateExit::Abort;
            }
            self.fuel -= 1;

            let block = templates.blocks[block_id as usize];
            let ops = &templates.ops[block.ops_start as usize..][..block.ops_len as usize];
            for (dst, &op) in (block.base_reg as usize..).zip(ops.iter()) {
                let val = match op {
                    TemplateOp::Imm(t) => t,
                    TemplateOp::Closed(e) => {
                        if let Some(&cached) = self.s.closed.get(&e) {
                            cached
                        } else {
                            let Some(v) = self.make_thunk::<false>(e, 0) else {
                                return TemplateExit::Abort;
                            };
                            v
                        }
                    }
                    TemplateOp::Data1(ctor, f0) => {
                        let Some(c) = self.alloc(Cell::Data1(ctor, regs[f0 as usize])) else {
                            return TemplateExit::Abort;
                        };
                        c
                    }
                    TemplateOp::Data2(ctor, f0, f1) => {
                        let Some(c) =
                            self.alloc(Cell::Data2(ctor, regs[f0 as usize], regs[f1 as usize]))
                        else {
                            return TemplateExit::Abort;
                        };
                        c
                    }
                    TemplateOp::Data(ctor, start, len) => {
                        let Ok(p_start) = u32::try_from(self.s.packed.len()) else {
                            return TemplateExit::Abort;
                        };
                        let arg_regs = &templates.reg_args[start as usize..][..len as usize];
                        for &r in arg_regs {
                            self.s.packed.push(regs[r as usize]);
                        }
                        let fields = Fields {
                            start: p_start,
                            len: u32::from(len),
                        };
                        let Some(c) = self.alloc(Cell::Data(ctor, fields)) else {
                            return TemplateExit::Abort;
                        };
                        c
                    }
                    TemplateOp::Proj(idx, src) => {
                        let v = self.deref(regs[src as usize]);
                        if (v & KIND) == 0
                            && v != 0
                            && matches!(
                                self.s.cells[v as usize],
                                Cell::Data1(..) | Cell::Data2(..) | Cell::Data(..)
                            )
                        {
                            let Some(fv) = self.project_data_field(v, idx) else {
                                return TemplateExit::Abort;
                            };
                            fv
                        } else {
                            let Some(c) = self.alloc(Cell::Proj(idx, v)) else {
                                return TemplateExit::Abort;
                            };
                            c
                        }
                    }
                    TemplateOp::NatBin(op_name, nat_op, ra, rb) => {
                        let a = self.deref(regs[ra as usize]);
                        let b = self.deref(regs[rb as usize]);
                        if (a & KIND) == NUM_TAG && (b & KIND) == NUM_TAG {
                            if let Some(res) = self.eval_nat_op_num_fast(nat_op, a, b) {
                                res
                            } else {
                                let Some(res) = self.eval_nat_op(nat_op, a, b) else {
                                    return TemplateExit::Abort;
                                };
                                res
                            }
                        } else if self.is_nat_whnf(a) && self.is_nat_whnf(b) {
                            let Some(res) = self.eval_nat_op(nat_op, a, b) else {
                                return TemplateExit::Abort;
                            };
                            res
                        } else {
                            let Some(c1) = self.alloc(Cell::App(SYM_TAG | op_name, a)) else {
                                return TemplateExit::Abort;
                            };
                            let Some(c2) = self.alloc(Cell::App(c1, b)) else {
                                return TemplateExit::Abort;
                            };
                            c2
                        }
                    }
                    TemplateOp::NatSucc(succ_name, ra) => {
                        let a = self.deref(regs[ra as usize]);
                        if (a & KIND) == NUM_TAG && (a & ID_MASK) < ID_MASK {
                            a + 1
                        } else if self.is_nat_whnf(a) {
                            let Some(res) = self.eval_nat_op(NatOp::Add, a, NUM_TAG | 1) else {
                                return TemplateExit::Abort;
                            };
                            res
                        } else {
                            let Some(c) = self.alloc(Cell::App(SYM_TAG | succ_name, a)) else {
                                return TemplateExit::Abort;
                            };
                            c
                        }
                    }
                    TemplateOp::App(rf, rx) => {
                        let Some(c) = self.alloc(Cell::App(regs[rf as usize], regs[rx as usize]))
                        else {
                            return TemplateExit::Abort;
                        };
                        c
                    }
                    TemplateOp::AppConst(name, start, len) => {
                        let mut acc = SYM_TAG | name;
                        let arg_regs = &templates.reg_args[start as usize..][..len as usize];
                        for &r in arg_regs {
                            let Some(c) = self.alloc(Cell::App(acc, regs[r as usize])) else {
                                return TemplateExit::Abort;
                            };
                            acc = c;
                        }
                        acc
                    }
                    TemplateOp::Lam(body_e, env_start, env_meta) => {
                        let idem_tag = (env_meta >> 8) as usize;
                        if idem_tag != 0 {
                            let fv = self.deref(regs[idem_tag - 1]);
                            if (fv & KIND) == 0 && fv != 0 {
                                if let Cell::Lam(b, _) = self.s.cells[fv as usize] {
                                    if b == body_e {
                                        regs[dst] = fv;
                                        continue;
                                    }
                                }
                            }
                        }
                        let env_len = (env_meta & 0xff) as usize;
                        let mut env = 0u32;
                        let env_regs = &templates.reg_args[env_start as usize..][..env_len];
                        for &r in env_regs {
                            let v = if r == UNUSED_REG { 0 } else { regs[r as usize] };
                            let Some(slot) = self.alloc(Cell::Slot(v, env)) else {
                                return TemplateExit::Abort;
                            };
                            env = slot;
                        }
                        let Some(c) = self.alloc(Cell::Lam(body_e, env)) else {
                            return TemplateExit::Abort;
                        };
                        c
                    }
                    TemplateOp::Thunk(e, env_start, env_len) => {
                        let env_regs =
                            &templates.reg_args[env_start as usize..][..env_len as usize];
                        let Some(c) = self.make_template_thunk(e, env_regs, regs) else {
                            return TemplateExit::Abort;
                        };
                        c
                    }
                    TemplateOp::LetThunk(e, env_start, env_len) => {
                        let mut env = 0u32;
                        let env_regs =
                            &templates.reg_args[env_start as usize..][..env_len as usize];
                        for &r in env_regs {
                            let v = if r == UNUSED_REG { 0 } else { regs[r as usize] };
                            let Some(slot) = self.alloc(Cell::Slot(v, env)) else {
                                return TemplateExit::Abort;
                            };
                            env = slot;
                        }
                        let Some(c) = (if self.fuel > self.memo_warmup_fuel {
                            self.make_thunk::<false>(e, env)
                        } else {
                            self.make_let_thunk(e, env)
                        }) else {
                            return TemplateExit::Abort;
                        };
                        c
                    }
                };
                regs[dst] = val;
            }

            let finish_raw: T = 'tail: {
                match block.tail {
                    TemplateTail::Return(r) => regs[r as usize],
                    TemplateTail::TailProj { idx, src } => {
                        let v = self.deref(regs[src as usize]);
                        if (v & KIND) == 0
                            && v != 0
                            && matches!(
                                self.s.cells[v as usize],
                                Cell::Data1(..) | Cell::Data2(..) | Cell::Data(..) | Cell::Bytes(_)
                            )
                        {
                            let Some(fv) = self.project_data_field_mut(v, idx) else {
                                return TemplateExit::Abort;
                            };
                            fv
                        } else {
                            self.push_frame(Need::Project(idx));
                            return TemplateExit::Control(Control::Atom(v));
                        }
                    }
                    TemplateTail::TailNatSucc(ra) => {
                        let a = self.deref(regs[ra as usize]);
                        if (a & KIND) == NUM_TAG && (a & ID_MASK) < ID_MASK {
                            a + 1
                        } else if self.is_nat_whnf(a) {
                            let Some(res) = self.eval_nat_op(NatOp::Add, a, NUM_TAG | 1) else {
                                return TemplateExit::Abort;
                            };
                            res
                        } else {
                            self.push_frame(Need::Succ);
                            return TemplateExit::Control(Control::Atom(a));
                        }
                    }
                    TemplateTail::TailNatBin { op, a: ra, b: rb } => {
                        let a = self.deref(regs[ra as usize]);
                        let b = self.deref(regs[rb as usize]);
                        if (a & KIND) == NUM_TAG && (b & KIND) == NUM_TAG {
                            if let Some(res) = self.eval_nat_op_num_fast(op, a, b) {
                                break 'tail res;
                            }
                            let Some(res) = self.eval_nat_op(op, a, b) else {
                                return TemplateExit::Abort;
                            };
                            break 'tail res;
                        }
                        let need_gc = self.s.cells.len() + 256 >= self.threshold
                            || self.s.packed.len() + 64 >= self.threshold
                            || self.big_bytes >= self.byte_target;
                        if self.is_nat_whnf(a) {
                            if self.is_nat_whnf(b) {
                                let Some(res) = self.eval_nat_op(op, a, b) else {
                                    return TemplateExit::Abort;
                                };
                                break 'tail res;
                            }
                            self.push_frame(Need::Right(op, a));
                            if !need_gc {
                                match self.try_enter_thunk_or_app(templates, b, regs) {
                                    EnterTarget::Jump(entry) => {
                                        block_id = entry;
                                        continue 'tco;
                                    }
                                    EnterTarget::Hit(cached) => break 'tail cached,
                                    EnterTarget::Fallback => {}
                                }
                            }
                            return TemplateExit::Control(Control::Atom(b));
                        }
                        self.s.args.push(b);
                        self.push_frame(Need::Left(op));
                        if !need_gc {
                            match self.try_enter_thunk_or_app(templates, a, regs) {
                                EnterTarget::Jump(entry) => {
                                    block_id = entry;
                                    continue 'tco;
                                }
                                EnterTarget::Hit(cached) => break 'tail cached,
                                EnterTarget::Fallback => {}
                            }
                        }
                        return TemplateExit::Control(Control::Atom(a));
                    }
                    TemplateTail::SwitchRec(switch_id) => {
                        let sw = templates.switches[switch_id as usize];
                        let major = self.deref(regs[sw.major_reg as usize]);
                        let need_gc = self.s.cells.len() + 256 >= self.threshold
                            || self.s.packed.len() + 64 >= self.threshold
                            || self.big_bytes >= self.byte_target;
                        if !need_gc {
                            if let Some(arm_block) =
                                self.try_dispatch_switch_fast(templates, sw, major, regs)
                            {
                                block_id = arm_block;
                                continue 'tco;
                            }
                            if sw.arms_len == 0 {
                                if self.is_nat_whnf(major) {
                                    let Some(arm_block) =
                                        self.match_switch_arm(templates, sw, major, regs)
                                    else {
                                        return TemplateExit::Abort;
                                    };
                                    block_id = arm_block;
                                    continue 'tco;
                                }
                            } else if self.is_rec_major_whnf(major) {
                                let Some(arm_block) =
                                    self.match_switch_arm(templates, sw, major, regs)
                                else {
                                    return TemplateExit::Abort;
                                };
                                block_id = arm_block;
                                continue 'tco;
                            }
                        }
                        let cap_slice =
                            &templates.reg_args[sw.cap_start as usize..][..sw.cap_len as usize];
                        for &r in cap_slice {
                            self.s.args.push(regs[r as usize]);
                        }
                        self.push_frame(Need::TemplateSwitch(switch_id));
                        if !need_gc && (major & KIND) == 0 && major != 0 {
                            if let Cell::App(f1, a1) = self.s.cells[major as usize] {
                                if (f1 & KIND) == 0 && f1 != 0 && self.can_nat {
                                    if let Cell::App(f0, a0) = self.s.cells[f1 as usize] {
                                        if (f0 & KIND) == SYM_TAG {
                                            let op_name = f0 & ID_MASK;
                                            if let Some(op) = self.prim.nat_op(op_name) {
                                                let in_scope_def = self
                                                    .p
                                                    .by_name
                                                    .get(op_name as usize)
                                                    .is_some_and(|&ix| {
                                                        ix < self.limit
                                                            && matches!(
                                                                self.p.decls[ix as usize].kind,
                                                                DeclKind::Def { .. }
                                                            )
                                                    });
                                                if in_scope_def
                                                    && (!matches!(op, NatOp::Beq | NatOp::Ble)
                                                        || self.can_bool)
                                                {
                                                    self.begin_value_update(major);
                                                    let a0d = self.deref(a0);
                                                    let a1d = self.deref(a1);
                                                    if self.is_nat_whnf(a0d) {
                                                        self.push_frame(Need::Right(op, a0d));
                                                        match self.try_enter_thunk_or_app(
                                                            templates, a1d, regs,
                                                        ) {
                                                            EnterTarget::Jump(entry) => {
                                                                block_id = entry;
                                                                continue 'tco;
                                                            }
                                                            EnterTarget::Hit(cached) => {
                                                                break 'tail cached;
                                                            }
                                                            EnterTarget::Fallback => {
                                                                return TemplateExit::Control(
                                                                    Control::Atom(a1d),
                                                                );
                                                            }
                                                        }
                                                    } else {
                                                        self.s.args.push(a1d);
                                                        self.push_frame(Need::Left(op));
                                                        match self.try_enter_thunk_or_app(
                                                            templates, a0d, regs,
                                                        ) {
                                                            EnterTarget::Jump(entry) => {
                                                                block_id = entry;
                                                                continue 'tco;
                                                            }
                                                            EnterTarget::Hit(cached) => {
                                                                break 'tail cached;
                                                            }
                                                            EnterTarget::Fallback => {
                                                                return TemplateExit::Control(
                                                                    Control::Atom(a0d),
                                                                );
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            match self.try_enter_thunk_or_app(templates, major, regs) {
                                EnterTarget::Jump(entry) => {
                                    block_id = entry;
                                    continue 'tco;
                                }
                                EnterTarget::Hit(cached) => break 'tail cached,
                                EnterTarget::Fallback => {}
                            }
                        }
                        return TemplateExit::Control(Control::Atom(major));
                    }
                    TemplateTail::CallConst {
                        name,
                        args_start,
                        args_len,
                    }
                    | TemplateTail::SwitchCallConst {
                        name,
                        args_start,
                        args_len,
                        ..
                    } => {
                        if let TemplateTail::SwitchCallConst { switch_id, .. } = block.tail {
                            let sw = templates.switches[switch_id as usize];
                            let cap_slice =
                                &templates.reg_args[sw.cap_start as usize..][..sw.cap_len as usize];
                            for &r in cap_slice {
                                self.s.args.push(regs[r as usize]);
                            }
                            self.push_frame(Need::TemplateSwitch(switch_id));
                        }
                        let arg_regs =
                            &templates.reg_args[args_start as usize..][..args_len as usize];
                        if let TemplateLookup::Compiled(callee_id) = templates.lookup(name) {
                            let callee = templates.defs[callee_id as usize];
                            let ar = callee.arity as usize;
                            if ar <= arg_regs.len()
                                && self.limit >= callee.min_limit
                                && (!callee.need_can_nat || self.can_nat)
                                && (!callee.need_can_bool || self.can_bool)
                                && (!callee.need_string_canonical || self.string_canonical)
                                && (!callee.need_byte_array_valid || self.byte_array_valid)
                            {
                                // Yield to `drive()` for GC before jumping if approaching thresholds.
                                if self.s.cells.len() + 256 >= self.threshold
                                    || self.s.packed.len() + 64 >= self.threshold
                                    || self.big_bytes >= self.byte_target
                                {
                                    for &r in arg_regs.iter().rev() {
                                        self.s.args.push(regs[r as usize]);
                                    }
                                    return TemplateExit::Control(Control::Atom(SYM_TAG | name));
                                }
                                match ar {
                                    1 => {
                                        let a0 = regs[arg_regs[0] as usize];
                                        if callee.memoizable
                                            && arg_regs.len() == 1
                                            && self.fuel <= self.memo_warmup_fuel
                                            && self.s.args.len() == self.base
                                        {
                                            if let Some(cached) =
                                                self.try_probe_answer_args(name, &[a0])
                                            {
                                                break 'tail cached;
                                            }
                                        }
                                        if arg_regs.len() > 1 {
                                            for &r in arg_regs[1..].iter().rev() {
                                                self.s.args.push(regs[r as usize]);
                                            }
                                        }
                                        regs[0] = a0;
                                    }
                                    2 => {
                                        let a0 = regs[arg_regs[0] as usize];
                                        let a1 = regs[arg_regs[1] as usize];
                                        if callee.memoizable
                                            && arg_regs.len() == 2
                                            && self.fuel <= self.memo_warmup_fuel
                                            && self.s.args.len() == self.base
                                        {
                                            if let Some(cached) =
                                                self.try_probe_answer_args(name, &[a0, a1])
                                            {
                                                break 'tail cached;
                                            }
                                        }
                                        if arg_regs.len() > 2 {
                                            for &r in arg_regs[2..].iter().rev() {
                                                self.s.args.push(regs[r as usize]);
                                            }
                                        }
                                        regs[0] = a0;
                                        regs[1] = a1;
                                    }
                                    3 => {
                                        let a0 = regs[arg_regs[0] as usize];
                                        let a1 = regs[arg_regs[1] as usize];
                                        let a2 = regs[arg_regs[2] as usize];
                                        if callee.memoizable
                                            && arg_regs.len() == 3
                                            && self.fuel <= self.memo_warmup_fuel
                                            && self.s.args.len() == self.base
                                        {
                                            if let Some(cached) =
                                                self.try_probe_answer_args(name, &[a0, a1, a2])
                                            {
                                                break 'tail cached;
                                            }
                                        }
                                        if arg_regs.len() > 3 {
                                            for &r in arg_regs[3..].iter().rev() {
                                                self.s.args.push(regs[r as usize]);
                                            }
                                        }
                                        regs[0] = a0;
                                        regs[1] = a1;
                                        regs[2] = a2;
                                    }
                                    4 => {
                                        let a0 = regs[arg_regs[0] as usize];
                                        let a1 = regs[arg_regs[1] as usize];
                                        let a2 = regs[arg_regs[2] as usize];
                                        let a3 = regs[arg_regs[3] as usize];
                                        if callee.memoizable
                                            && arg_regs.len() == 4
                                            && self.fuel <= self.memo_warmup_fuel
                                            && self.s.args.len() == self.base
                                        {
                                            if let Some(cached) =
                                                self.try_probe_answer_args(name, &[a0, a1, a2, a3])
                                            {
                                                break 'tail cached;
                                            }
                                        }
                                        if arg_regs.len() > 4 {
                                            for &r in arg_regs[4..].iter().rev() {
                                                self.s.args.push(regs[r as usize]);
                                            }
                                        }
                                        regs[0] = a0;
                                        regs[1] = a1;
                                        regs[2] = a2;
                                        regs[3] = a3;
                                    }
                                    _ => {
                                        Self::copy_call_args_wide(
                                            regs,
                                            arg_regs,
                                            ar,
                                            &mut self.s.args,
                                        );
                                    }
                                }
                                block_id = callee.entry_block;
                                continue 'tco;
                            }
                        }
                        for &r in arg_regs.iter().rev() {
                            self.s.args.push(regs[r as usize]);
                        }
                        return TemplateExit::DispatchConst(name);
                    }
                    TemplateTail::CallReg {
                        fn_reg,
                        args_start,
                        args_len,
                    }
                    | TemplateTail::SwitchCallReg {
                        fn_reg,
                        args_start,
                        args_len,
                        ..
                    } => {
                        if let TemplateTail::SwitchCallReg { switch_id, .. } = block.tail {
                            let sw = templates.switches[switch_id as usize];
                            let cap_slice =
                                &templates.reg_args[sw.cap_start as usize..][..sw.cap_len as usize];
                            for &r in cap_slice {
                                self.s.args.push(regs[r as usize]);
                            }
                            self.push_frame(Need::TemplateSwitch(switch_id));
                        }
                        let f = self.deref(regs[fn_reg as usize]);
                        let arg_regs =
                            &templates.reg_args[args_start as usize..][..args_len as usize];
                        let need_gc = self.s.cells.len() + 256 >= self.threshold
                            || self.s.packed.len() + 64 >= self.threshold
                            || self.big_bytes >= self.byte_target;
                        if (f & KIND) == SYM_TAG {
                            let name = f & ID_MASK;
                            if let TemplateLookup::Compiled(callee_id) = templates.lookup(name) {
                                let callee = templates.defs[callee_id as usize];
                                let ar = callee.arity as usize;
                                if ar <= arg_regs.len()
                                    && self.limit >= callee.min_limit
                                    && (!callee.need_can_nat || self.can_nat)
                                    && (!callee.need_can_bool || self.can_bool)
                                    && (!callee.need_string_canonical || self.string_canonical)
                                    && (!callee.need_byte_array_valid || self.byte_array_valid)
                                {
                                    if need_gc {
                                        for &r in arg_regs.iter().rev() {
                                            self.s.args.push(regs[r as usize]);
                                        }
                                        return TemplateExit::Control(Control::Atom(f));
                                    }
                                    match ar {
                                        1 => {
                                            let a0 = regs[arg_regs[0] as usize];
                                            if arg_regs.len() > 1 {
                                                for &r in arg_regs[1..].iter().rev() {
                                                    self.s.args.push(regs[r as usize]);
                                                }
                                            }
                                            regs[0] = a0;
                                        }
                                        2 => {
                                            let a0 = regs[arg_regs[0] as usize];
                                            let a1 = regs[arg_regs[1] as usize];
                                            if arg_regs.len() > 2 {
                                                for &r in arg_regs[2..].iter().rev() {
                                                    self.s.args.push(regs[r as usize]);
                                                }
                                            }
                                            regs[0] = a0;
                                            regs[1] = a1;
                                        }
                                        3 => {
                                            let a0 = regs[arg_regs[0] as usize];
                                            let a1 = regs[arg_regs[1] as usize];
                                            let a2 = regs[arg_regs[2] as usize];
                                            if arg_regs.len() > 3 {
                                                for &r in arg_regs[3..].iter().rev() {
                                                    self.s.args.push(regs[r as usize]);
                                                }
                                            }
                                            regs[0] = a0;
                                            regs[1] = a1;
                                            regs[2] = a2;
                                        }
                                        4 => {
                                            let a0 = regs[arg_regs[0] as usize];
                                            let a1 = regs[arg_regs[1] as usize];
                                            let a2 = regs[arg_regs[2] as usize];
                                            let a3 = regs[arg_regs[3] as usize];
                                            if arg_regs.len() > 4 {
                                                for &r in arg_regs[4..].iter().rev() {
                                                    self.s.args.push(regs[r as usize]);
                                                }
                                            }
                                            regs[0] = a0;
                                            regs[1] = a1;
                                            regs[2] = a2;
                                            regs[3] = a3;
                                        }
                                        _ => {
                                            Self::copy_call_args_wide(
                                                regs,
                                                arg_regs,
                                                ar,
                                                &mut self.s.args,
                                            );
                                        }
                                    }
                                    block_id = callee.entry_block;
                                    continue 'tco;
                                }
                            }
                            for &r in arg_regs.iter().rev() {
                                self.s.args.push(regs[r as usize]);
                            }
                            return TemplateExit::DispatchConst(name);
                        }
                        if (f & KIND) == 0 && f != 0 && !need_gc {
                            if let Cell::Lam(body_e, lam_env) = self.s.cells[f as usize] {
                                if let Some((env_len, e0, e1, e2, e3)) =
                                    self.read_lam_env_fast(lam_env)
                                {
                                    if let TemplateLookup::Compiled(callee_id) =
                                        templates.lookup_lam(body_e, env_len as u8)
                                    {
                                        let callee = templates.defs[callee_id as usize];
                                        let ar = callee.arity as usize;
                                        if ar <= arg_regs.len()
                                            && env_len + ar <= MAX_TCO_REGS
                                            && self.limit >= callee.min_limit
                                            && (!callee.need_can_nat || self.can_nat)
                                            && (!callee.need_can_bool || self.can_bool)
                                            && (!callee.need_string_canonical
                                                || self.string_canonical)
                                            && (!callee.need_byte_array_valid
                                                || self.byte_array_valid)
                                        {
                                            if ar <= 4 {
                                                let (a0, a1, a2, a3) = match ar {
                                                    1 => (regs[arg_regs[0] as usize], 0, 0, 0),
                                                    2 => (
                                                        regs[arg_regs[0] as usize],
                                                        regs[arg_regs[1] as usize],
                                                        0,
                                                        0,
                                                    ),
                                                    3 => (
                                                        regs[arg_regs[0] as usize],
                                                        regs[arg_regs[1] as usize],
                                                        regs[arg_regs[2] as usize],
                                                        0,
                                                    ),
                                                    _ => (
                                                        regs[arg_regs[0] as usize],
                                                        regs[arg_regs[1] as usize],
                                                        regs[arg_regs[2] as usize],
                                                        regs[arg_regs[3] as usize],
                                                    ),
                                                };
                                                if arg_regs.len() > ar {
                                                    for &r in arg_regs[ar..].iter().rev() {
                                                        self.s.args.push(regs[r as usize]);
                                                    }
                                                }
                                                match env_len {
                                                    0 => {}
                                                    1 => regs[0] = e0,
                                                    2 => {
                                                        regs[0] = e0;
                                                        regs[1] = e1;
                                                    }
                                                    3 => {
                                                        regs[0] = e0;
                                                        regs[1] = e1;
                                                        regs[2] = e2;
                                                    }
                                                    _ => {
                                                        regs[0] = e0;
                                                        regs[1] = e1;
                                                        regs[2] = e2;
                                                        regs[3] = e3;
                                                    }
                                                }
                                                match ar {
                                                    1 => regs[env_len] = a0,
                                                    2 => {
                                                        regs[env_len] = a0;
                                                        regs[env_len + 1] = a1;
                                                    }
                                                    3 => {
                                                        regs[env_len] = a0;
                                                        regs[env_len + 1] = a1;
                                                        regs[env_len + 2] = a2;
                                                    }
                                                    _ => {
                                                        regs[env_len] = a0;
                                                        regs[env_len + 1] = a1;
                                                        regs[env_len + 2] = a2;
                                                        regs[env_len + 3] = a3;
                                                    }
                                                }
                                                block_id = callee.entry_block;
                                                continue 'tco;
                                            }
                                            if let Some(entry_blk) = self.try_call_lam_wide(
                                                templates, body_e, lam_env, arg_regs, regs,
                                            ) {
                                                block_id = entry_blk;
                                                continue 'tco;
                                            }
                                        }
                                    }
                                } else if let Some(entry_blk) = self
                                    .try_call_lam_wide(templates, body_e, lam_env, arg_regs, regs)
                                {
                                    block_id = entry_blk;
                                    continue 'tco;
                                }
                            }
                        }
                        for &r in arg_regs.iter().rev() {
                            self.s.args.push(regs[r as usize]);
                        }
                        return TemplateExit::Control(Control::Atom(f));
                    }
                }
            };

            // Unified `finish_val` continuation: shared across all tail return / cache-hit sites
            // to keep `run_template_inner` L1I-resident (1 copy instead of 8).
            #[inline(always)]
            fn is_concrete_whnf(this: &Machine<'_>, v: T) -> bool {
                let k = v & KIND;
                if k == NUM_TAG || k == DATA0_TAG {
                    return true;
                }
                k == 0
                    && v != 0
                    && matches!(
                        this.s.cells[v as usize],
                        Cell::Data1(..)
                            | Cell::Data2(..)
                            | Cell::Data(..)
                            | Cell::Wide(_)
                            | Cell::Big(_)
                            | Cell::Power(_)
                            | Cell::Ones(_)
                    )
            }

            let mut val = self.deref(finish_raw);
            if !is_concrete_whnf(self, val) || self.s.args.len() != self.base {
                return TemplateExit::Control(Control::Atom(val));
            }
            loop {
                if self.fuel <= self.fuel_limit && !self.check_fuel_or_cancel() {
                    return TemplateExit::Abort;
                }
                self.fuel -= 1;
                if self.update != 0 {
                    let u = self.update;
                    self.update = 0;
                    if u == val {
                        return TemplateExit::Abort;
                    }
                    self.s.cells[u as usize] = Cell::Alias(val);
                }
                let Some(top_need) = self.s.frames.last().map(|f| f.need) else {
                    return TemplateExit::Control(Control::Atom(val));
                };
                match top_need {
                    Need::Update => {
                        let frame = self.s.frames.pop().unwrap();
                        self.base = frame.base;
                        self.update = frame.update;
                        if self.s.args.len() != self.base {
                            return TemplateExit::Control(Control::Atom(val));
                        }
                    }
                    Need::Answer(pid) => {
                        let frame = self.s.frames.pop().unwrap();
                        self.base = frame.base;
                        self.update = frame.update;
                        self.record_pending_answer(pid, val);
                        if self.s.args.len() != self.base {
                            return TemplateExit::Control(Control::Atom(val));
                        }
                    }
                    Need::Succ => {
                        if !self.is_nat_whnf(val) {
                            return TemplateExit::Control(Control::Atom(val));
                        }
                        let may_alloc = (val & KIND) != NUM_TAG || (val & ID_MASK) == ID_MASK;
                        if may_alloc
                            && (self.s.cells.len() + 256 >= self.threshold
                                || self.big_bytes >= self.byte_target)
                        {
                            return TemplateExit::Control(Control::Atom(val));
                        }
                        let frame = self.s.frames.pop().unwrap();
                        self.base = frame.base;
                        self.update = frame.update;
                        val = if (val & KIND) == NUM_TAG && (val & ID_MASK) < ID_MASK {
                            val + 1
                        } else {
                            let Some(r) = self.eval_nat_op(NatOp::Add, val, NUM_TAG | 1) else {
                                return TemplateExit::Abort;
                            };
                            r
                        };
                        if !is_concrete_whnf(self, val) || self.s.args.len() != self.base {
                            return TemplateExit::Control(Control::Atom(val));
                        }
                    }
                    Need::Right(op, lhs) => {
                        if (lhs & KIND) == NUM_TAG && (val & KIND) == NUM_TAG {
                            if let Some(r) = self.eval_nat_op_num_fast(op, lhs, val) {
                                let frame = self.s.frames.pop().unwrap();
                                self.base = frame.base;
                                self.update = frame.update;
                                val = r;
                                if self.s.args.len() != self.base {
                                    return TemplateExit::Control(Control::Atom(val));
                                }
                                continue;
                            }
                        }
                        if !self.is_nat_whnf(val) {
                            return TemplateExit::Control(Control::Atom(val));
                        }
                        if self.s.cells.len() + 256 >= self.threshold
                            || self.big_bytes >= self.byte_target
                        {
                            return TemplateExit::Control(Control::Atom(val));
                        }
                        let frame = self.s.frames.pop().unwrap();
                        self.base = frame.base;
                        self.update = frame.update;
                        let Some(r) = self.eval_nat_op(op, lhs, val) else {
                            return TemplateExit::Abort;
                        };
                        val = r;
                        if !is_concrete_whnf(self, val) || self.s.args.len() != self.base {
                            return TemplateExit::Control(Control::Atom(val));
                        }
                    }
                    Need::Left(op) => {
                        if (val & KIND) == NUM_TAG {
                            let Some(&raw_rhs) = self.s.args.last() else {
                                return TemplateExit::Abort;
                            };
                            let rhs = self.deref(raw_rhs);
                            if (rhs & KIND) == NUM_TAG {
                                if let Some(r) = self.eval_nat_op_num_fast(op, val, rhs) {
                                    let frame = self.s.frames.pop().unwrap();
                                    self.s.args.pop();
                                    self.base = frame.base;
                                    self.update = frame.update;
                                    val = r;
                                    if self.s.args.len() != self.base {
                                        return TemplateExit::Control(Control::Atom(val));
                                    }
                                    continue;
                                }
                            }
                        }
                        if !self.is_nat_whnf(val) {
                            return TemplateExit::Control(Control::Atom(val));
                        }
                        let Some(&raw_rhs) = self.s.args.last() else {
                            return TemplateExit::Abort;
                        };
                        let rhs = self.deref(raw_rhs);
                        if !self.is_nat_whnf(rhs) {
                            if self.s.cells.len() + 256 < self.threshold
                                && self.s.packed.len() + 64 < self.threshold
                                && self.big_bytes < self.byte_target
                            {
                                let frame = self.s.frames.pop().unwrap();
                                self.s.args.pop();
                                self.base = frame.base;
                                self.update = frame.update;
                                self.push_frame(Need::Right(op, val));
                                match self.try_enter_thunk_or_app(templates, rhs, regs) {
                                    EnterTarget::Jump(entry) => {
                                        block_id = entry;
                                        continue 'tco;
                                    }
                                    EnterTarget::Hit(cached) => {
                                        val = self.deref(cached);
                                        if !is_concrete_whnf(self, val)
                                            || self.s.args.len() != self.base
                                        {
                                            return TemplateExit::Control(Control::Atom(val));
                                        }
                                        continue;
                                    }
                                    EnterTarget::Fallback => {
                                        return TemplateExit::Control(Control::Atom(rhs));
                                    }
                                }
                            }
                            return TemplateExit::Control(Control::Atom(val));
                        }
                        if self.s.cells.len() + 256 >= self.threshold
                            || self.big_bytes >= self.byte_target
                        {
                            return TemplateExit::Control(Control::Atom(val));
                        }
                        let frame = self.s.frames.pop().unwrap();
                        self.s.args.pop();
                        self.base = frame.base;
                        self.update = frame.update;
                        let Some(r) = self.eval_nat_op(op, val, rhs) else {
                            return TemplateExit::Abort;
                        };
                        val = r;
                        if !is_concrete_whnf(self, val) || self.s.args.len() != self.base {
                            return TemplateExit::Control(Control::Atom(val));
                        }
                    }
                    Need::Project(idx) => {
                        if (val & KIND) != 0
                            || val == 0
                            || !matches!(
                                self.s.cells[val as usize],
                                Cell::Data1(..) | Cell::Data2(..) | Cell::Data(..)
                            )
                        {
                            return TemplateExit::Control(Control::Atom(val));
                        }
                        let frame = self.s.frames.pop().unwrap();
                        self.base = frame.base;
                        self.update = frame.update;
                        let Some(fv) = self.project_data_field(val, idx) else {
                            return TemplateExit::Abort;
                        };
                        val = self.deref(fv);
                        if !is_concrete_whnf(self, val) || self.s.args.len() != self.base {
                            return TemplateExit::Control(Control::Atom(val));
                        }
                    }
                    Need::TemplateSwitch(sw_id) => {
                        let need_gc = self.s.cells.len() + 256 >= self.threshold
                            || self.s.packed.len() + 64 >= self.threshold
                            || self.big_bytes >= self.byte_target;
                        if need_gc {
                            return TemplateExit::Control(Control::Atom(val));
                        }
                        let sw = templates.switches[sw_id as usize];
                        let cap_slice =
                            &templates.reg_args[sw.cap_start as usize..][..sw.cap_len as usize];
                        let cap_n = cap_slice.len();
                        let args_len = self.s.args.len();
                        if args_len < cap_n {
                            return TemplateExit::Abort;
                        }
                        let args_base = args_len - cap_n;
                        if cap_n > 0 {
                            let src = &self.s.args[args_base..];
                            for (k, &cr) in cap_slice.iter().enumerate() {
                                regs[cr as usize] = src[k];
                            }
                        }
                        debug_assert!(if sw.arms_len == 0 {
                            !cap_slice.contains(&sw.major_reg)
                        } else {
                            let arms =
                                &templates.arms[sw.arms_start as usize..][..sw.arms_len as usize];
                            arms.iter().all(|a| {
                                !cap_slice.iter().any(|&cr| {
                                    cr >= a.field_dst_reg && cr < a.field_dst_reg + a.fields
                                })
                            })
                        });
                        if let Some(arm_block) =
                            self.try_dispatch_switch_fast(templates, sw, val, regs)
                        {
                            let frame = self.s.frames.pop().unwrap();
                            self.base = frame.base;
                            self.update = frame.update;
                            self.s.args.truncate(args_base);
                            block_id = arm_block;
                            continue 'tco;
                        }
                        let ready = if sw.arms_len == 0 {
                            self.is_nat_whnf(val)
                        } else {
                            self.is_rec_major_whnf(val)
                        };
                        if !ready {
                            return TemplateExit::Control(Control::Atom(val));
                        }
                        let frame = self.s.frames.pop().unwrap();
                        self.base = frame.base;
                        self.update = frame.update;
                        self.s.args.truncate(args_base);
                        let Some(arm_block) = self.match_switch_arm(templates, sw, val, regs)
                        else {
                            return TemplateExit::Abort;
                        };
                        block_id = arm_block;
                        continue 'tco;
                    }
                    Need::Observe(_)
                    | Need::Rec(_)
                    | Need::Quot
                    | Need::KLeft
                    | Need::FieldLeft(_)
                    | Need::KRight(_)
                    | Need::StdlibIteTwoCtor
                    | Need::StdlibIteStruct(_)
                    | Need::StdlibIteBool
                    | Need::StdlibDiteTwoCtor
                    | Need::StdlibDiteStruct(_)
                    | Need::StdlibDiteBool
                    | Need::StdlibListLen(_)
                    | Need::StdlibListGetOptIdx
                    | Need::StdlibListGetOptWalk(_)
                    | Need::StdlibListGetFin
                    | Need::StdlibListGetIdx
                    | Need::StdlibListGetWalk(_)
                    | Need::StdlibListLast(_)
                    | Need::FlattenListSnoc(_)
                    | Need::StdlibListSetIdx
                    | Need::StdlibListSetWalk(_)
                    | Need::StdlibNatLog2
                    | Need::ByteArraySize(_)
                    | Need::ByteArrayGetArr(_)
                    | Need::ByteArrayGetIdx(_)
                    | Need::NatTransScale(_) => {
                        return TemplateExit::Control(Control::Atom(val));
                    }
                }
            }
        }
    }

    fn append_staged_template(
        &mut self,
        staged: StagedTemplate,
        memoizable: bool,
    ) -> Option<CompiledDef> {
        let (
            entry_block,
            arity,
            min_limit,
            need_nat,
            need_bool,
            need_str,
            need_ba,
            blocks,
            ops,
            switches,
            arms,
            reg_args,
        ) = staged;
        let store = self.s.templates.as_mut()?;
        if !store.has_capacity() {
            return None;
        }
        let block_off = u32::try_from(store.blocks.len()).ok()?;
        let op_off = u32::try_from(store.ops.len()).ok()?;
        let sw_off = u32::try_from(store.switches.len()).ok()?;
        let arm_off = u32::try_from(store.arms.len()).ok()?;
        let arg_off = u32::try_from(store.reg_args.len()).ok()?;

        store.reg_args.extend_from_slice(&reg_args);
        for mut op in ops {
            match &mut op {
                TemplateOp::Data(_, st, _)
                | TemplateOp::AppConst(_, st, _)
                | TemplateOp::Lam(_, st, _)
                | TemplateOp::Thunk(_, st, _)
                | TemplateOp::LetThunk(_, st, _) => *st += arg_off,
                TemplateOp::Imm(_)
                | TemplateOp::Closed(_)
                | TemplateOp::Data1(..)
                | TemplateOp::Data2(..)
                | TemplateOp::Proj(..)
                | TemplateOp::NatBin(..)
                | TemplateOp::NatSucc(..)
                | TemplateOp::App(..) => {}
            }
            store.ops.push(op);
        }
        for mut arm in arms {
            arm.block += block_off;
            store.arms.push(arm);
        }
        for mut sw in switches {
            sw.cap_start += arg_off;
            sw.arms_start += if sw.arms_len == 0 { block_off } else { arm_off };
            store.switches.push(sw);
        }
        for mut blk in blocks {
            blk.ops_start += op_off;
            match &mut blk.tail {
                TemplateTail::CallReg { args_start, .. }
                | TemplateTail::CallConst { args_start, .. } => *args_start += arg_off,
                TemplateTail::SwitchRec(sw_id) => *sw_id += sw_off,
                TemplateTail::SwitchCallConst {
                    switch_id,
                    args_start,
                    ..
                }
                | TemplateTail::SwitchCallReg {
                    switch_id,
                    args_start,
                    ..
                } => {
                    *switch_id += sw_off;
                    *args_start += arg_off;
                }
                TemplateTail::Return(_)
                | TemplateTail::TailNatBin { .. }
                | TemplateTail::TailNatSucc(_)
                | TemplateTail::TailProj { .. } => {}
            }
            store.blocks.push(blk);
        }
        Some(CompiledDef {
            arity,
            min_limit,
            entry_block: entry_block + block_off,
            need_can_nat: need_nat,
            need_can_bool: need_bool,
            need_string_canonical: need_str,
            need_byte_array_valid: need_ba,
            memoizable,
        })
    }

    #[cfg(test)]
    pub(super) fn test_expr_uses_params_runtime(
        &mut self,
        root: E,
        forbidden_mask: u32,
    ) -> Option<bool> {
        let mut compiler = TemplateCompiler::new(self, 0, 0);
        compiler.expr_uses_params_runtime(root, forbidden_mask)
    }

    pub(super) fn compile_def_into_store(
        &mut self,
        name: Name,
        decl_ix: u32,
        rhs: E,
    ) -> CompileOutcome {
        let compiler = TemplateCompiler::new(self, name, decl_ix);
        let staged = match compiler.compile(rhs) {
            CompilerResult::Ok(data) => data,
            CompilerResult::Uncompilable => return CompileOutcome::Uncompilable,
            CompilerResult::OutOfScope => return CompileOutcome::OutOfScope,
        };
        let arity = staged.1;
        let has_call_or_thunk = staged.7.iter().any(|b| {
            matches!(
                b.tail,
                TemplateTail::CallConst { .. }
                    | TemplateTail::CallReg { .. }
                    | TemplateTail::SwitchCallConst { .. }
                    | TemplateTail::SwitchCallReg { .. }
            )
        }) || staged.8.iter().any(|op| {
            matches!(
                op,
                TemplateOp::Thunk(..)
                    | TemplateOp::LetThunk(..)
                    | TemplateOp::App(..)
                    | TemplateOp::AppConst(..)
            )
        });
        let memoizable = has_call_or_thunk
            && (1..=4).contains(&arity)
            && self
                .p
                .decl_lists
                .get(self.p.decls[decl_ix as usize].params)
                .is_empty()
            && (self.p.uses(rhs) & OPEN_LEVELS) == 0;
        let Some(cdef) = self.append_staged_template(staged, memoizable) else {
            return CompileOutcome::Uncompilable;
        };
        let Some(store) = self.s.templates.as_mut() else {
            return CompileOutcome::Uncompilable;
        };
        CompileOutcome::Compiled(store.insert_compiled(name, cdef))
    }

    pub(super) fn compile_lam_into_store(&mut self, body_e: E, env_len: u8) -> CompileOutcome {
        let compiler = TemplateCompiler::new(self, u32::MAX, 0);
        let staged = match compiler.compile_lam(body_e, env_len as usize) {
            CompilerResult::Ok(data) => data,
            CompilerResult::Uncompilable => return CompileOutcome::Uncompilable,
            CompilerResult::OutOfScope => return CompileOutcome::OutOfScope,
        };
        let Some(cdef) = self.append_staged_template(staged, false) else {
            return CompileOutcome::Uncompilable;
        };
        let Some(store) = self.s.templates.as_mut() else {
            return CompileOutcome::Uncompilable;
        };
        CompileOutcome::Compiled(store.insert_compiled_lam(body_e, env_len, cdef))
    }
}

pub(super) enum CompiledCall {
    Fallback,
    Control(Control),
    Abort,
}

pub(super) enum EnterTarget {
    Jump(u32),
    Hit(T),
    Fallback,
}

pub(super) enum TemplateExit {
    Control(Control),
    DispatchConst(Name),
    Abort,
}

pub(super) enum CompileOutcome {
    Compiled(u32),
    Uncompilable,
    OutOfScope,
}

pub(super) type StagedTemplate = (
    u32,
    u16,
    u32,
    bool,
    bool,
    bool,
    bool,
    Vec<TemplateBlock>,
    Vec<TemplateOp>,
    Vec<TemplateSwitch>,
    Vec<SwitchArm>,
    Vec<u16>,
);

pub(super) enum CompilerResult {
    Ok(StagedTemplate),
    Uncompilable,
    OutOfScope,
}

#[derive(Clone, Copy)]
pub(super) enum BrecNode {
    Unit(Name),
    /// Recursive field index (during analysis) or register ID (during arm compilation).
    GoRec(u16),
    Pair(u16, u16),
}

#[derive(Clone)]
struct BrecRootCtx {
    pprod_name: Name,
    base_arity: u16,
    major_param: u16,
    extra_param_slots: Vec<u16>,
}

#[derive(Clone, Copy)]
pub(super) enum CompileBinding {
    Reg(u16),
    Unused,
    Deferred {
        expr: E,
        env_id: u16,
    },
    /// Statically known constructor from `T.brecOn` arm dispatch (`SwitchRec` folds statically).
    KnownCtor {
        ctor: Name,
        field_dst_reg: u16,
        n_fields: u16,
    },
    /// Compile-time `below` tree (`PUnit` / `GoRec` / `PProd.mk`) projected statically via `TAG_PROJ`.
    BrecBelow(u16),
    /// Direct recursive call handle (`Proj(PProd, 0, GoRec(rec_field_reg))` -> calls `root_name`).
    BrecRecCall(u16),
    /// Direct inner self-recursive call handle inside a double-structural `T1.rec` -> `T2.rec`
    /// function (`Mon.revlex_k`, `Poly.combine_k`): calls `root_name regs[0..base_arity] rec_reg`.
    InnerSelfRecCall(u16),
}

/// Erasure classification for expressions in the compute VM.
///
/// `PropProof` is strictly reserved for `Prop`-valued theorem proofs (subject to Lean 4 proof
/// irrelevance), whereas `NonProp` covers compute-erased terms (`Sort`, `Pi`, `Opaque`, `Axiom`)
/// that are NOT proof-irrelevant for definitional equality.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ErasedKind {
    None,
    NonProp,
    PropProof,
}

pub(super) struct TemplateCompiler<'m, 'a> {
    m: &'m mut Machine<'a>,
    root_name: Name,
    root_arity: u16,
    min_limit: u32,
    need_can_nat: bool,
    need_can_bool: bool,
    need_string_canonical: bool,
    need_byte_array_valid: bool,
    saw_out_of_scope: bool,
    brec_ctx: Option<BrecRootCtx>,
    brec_nodes: Vec<BrecNode>,
    envs: Vec<Vec<CompileBinding>>,
    blocks: Vec<TemplateBlock>,
    ops: Vec<TemplateOp>,
    switches: Vec<TemplateSwitch>,
    arms: Vec<SwitchArm>,
    reg_args: Vec<u16>,
}

impl<'m, 'a> TemplateCompiler<'m, 'a> {
    fn new(m: &'m mut Machine<'a>, root_name: Name, decl_ix: u32) -> Self {
        Self {
            m,
            root_name,
            root_arity: 0,
            min_limit: decl_ix.saturating_add(1),
            need_can_nat: false,
            need_can_bool: false,
            need_string_canonical: false,
            need_byte_array_valid: false,
            saw_out_of_scope: false,
            brec_ctx: None,
            brec_nodes: Vec::new(),
            envs: Vec::with_capacity(8),
            blocks: Vec::with_capacity(8),
            ops: Vec::with_capacity(32),
            switches: Vec::with_capacity(4),
            arms: Vec::with_capacity(8),
            reg_args: Vec::with_capacity(32),
        }
    }

    fn compile_lam(mut self, body_e: E, env_len: usize) -> CompilerResult {
        if env_len > 12 {
            return CompilerResult::Uncompilable;
        }
        self.min_limit = 0;
        let mut cur = body_e;
        let mut lam_arity = 1usize;
        while env_len + lam_arity < 24 {
            let node = self.m.p.expr(cur);
            if node.tag() != TAG_LAM {
                break;
            }
            cur = node.b();
            lam_arity += 1;
        }
        if self.m.p.expr(cur).tag() == TAG_LAM {
            return CompilerResult::Uncompilable;
        }
        let total_regs = env_len + lam_arity;
        self.root_arity = lam_arity as u16;
        let mut root_env = Vec::with_capacity(total_regs);
        for r in 0..total_regs {
            root_env.push(CompileBinding::Reg(r as u16));
        }
        self.envs.push(root_env);
        let Some(entry_block) = self.compile_tail_block(cur, 0, total_regs as u16, &[], 40, 0)
        else {
            return if self.saw_out_of_scope {
                CompilerResult::OutOfScope
            } else {
                CompilerResult::Uncompilable
            };
        };
        CompilerResult::Ok((
            entry_block,
            lam_arity as u16,
            self.min_limit,
            self.need_can_nat,
            self.need_can_bool,
            self.need_string_canonical,
            self.need_byte_array_valid,
            self.blocks,
            self.ops,
            self.switches,
            self.arms,
            self.reg_args,
        ))
    }

    fn compile(mut self, rhs: E) -> CompilerResult {
        let mut cur = rhs;
        let mut arity = 0usize;
        while arity < 24 {
            let node = self.m.p.expr(cur);
            if node.tag() != TAG_LAM {
                break;
            }
            cur = node.b();
            arity += 1;
        }
        if arity == 0 || self.m.p.expr(cur).tag() == TAG_LAM {
            return CompilerResult::Uncompilable;
        }
        self.root_arity = arity as u16;
        let mut root_env = Vec::with_capacity(arity);
        for r in 0..arity {
            root_env.push(CompileBinding::Reg(r as u16));
        }
        self.envs.push(root_env);
        let entry_opt = self
            .try_compile_self_rec(cur, arity, 40)
            .or_else(|| self.compile_tail_block(cur, 0, arity as u16, &[], 40, 0));
        let Some(entry_block) = entry_opt else {
            return if self.saw_out_of_scope {
                CompilerResult::OutOfScope
            } else {
                CompilerResult::Uncompilable
            };
        };
        CompilerResult::Ok((
            entry_block,
            self.root_arity,
            self.min_limit,
            self.need_can_nat,
            self.need_can_bool,
            self.need_string_canonical,
            self.need_byte_array_valid,
            self.blocks,
            self.ops,
            self.switches,
            self.arms,
            self.reg_args,
        ))
    }

    #[inline]
    fn lookup_decl_ix(&mut self, name: Name) -> Option<u32> {
        let &ix = self.m.p.by_name.get(name as usize)?;
        if ix >= self.m.limit {
            self.saw_out_of_scope = true;
            return None;
        }
        let next = ix.saturating_add(1);
        if next > self.min_limit {
            self.min_limit = next;
        }
        Some(ix)
    }

    #[inline]
    fn resolve_bvar(&self, env_id: u16, idx: u32) -> Option<CompileBinding> {
        let env = self.envs.get(env_id as usize)?;
        env.get(env.len().checked_sub(1 + idx as usize)?).copied()
    }

    fn push_env(&mut self, base_env: u16, extra: &[CompileBinding]) -> Option<u16> {
        if self.envs.len() >= 256 {
            return None;
        }
        let mut next = self.envs.get(base_env as usize)?.clone();
        next.extend_from_slice(extra);
        let id = u16::try_from(self.envs.len()).ok()?;
        self.envs.push(next);
        Some(id)
    }

    fn push_fresh_env(&mut self, bindings: Vec<CompileBinding>) -> Option<u16> {
        if self.envs.len() >= 256 {
            return None;
        }
        let id = u16::try_from(self.envs.len()).ok()?;
        self.envs.push(bindings);
        Some(id)
    }

    fn push_reg_args(&mut self, slice: &[u16]) -> Option<(u32, u16)> {
        let start = u32::try_from(self.reg_args.len()).ok()?;
        let len = u16::try_from(slice.len()).ok()?;
        self.reg_args.extend_from_slice(slice);
        Some((start, len))
    }

    fn emit_op(
        &mut self,
        block_ops: &mut Vec<TemplateOp>,
        base_reg: u16,
        op: TemplateOp,
    ) -> Option<u16> {
        if let TemplateOp::Imm(imm) = op {
            for (k, existing) in block_ops.iter().enumerate() {
                if matches!(*existing, TemplateOp::Imm(v) if v == imm) {
                    return Some(base_reg + k as u16);
                }
            }
        }
        let reg = (base_reg as usize) + block_ops.len();
        if reg >= MAX_TCO_REGS || self.ops.len() + block_ops.len() >= 1024 {
            return None;
        }
        block_ops.push(op);
        Some(reg as u16)
    }

    fn finalize_block(
        &mut self,
        base_reg: u16,
        block_ops: Vec<TemplateOp>,
        tail: TemplateTail,
    ) -> Option<u32> {
        if self.blocks.len() >= 192 || self.ops.len() + block_ops.len() >= 1024 {
            return None;
        }
        let ops_start = u32::try_from(self.ops.len()).ok()?;
        let ops_len = u16::try_from(block_ops.len()).ok()?;
        self.ops.extend(block_ops);
        let id = u32::try_from(self.blocks.len()).ok()?;
        self.blocks.push(TemplateBlock {
            base_reg,
            ops_start,
            ops_len,
            tail,
        });
        Some(id)
    }

    /// Classifies whether `e` is definitely erased in the compute VM, distinguishing
    /// strictly `Prop`-valued theorem proofs (`PropProof`, subject to Lean 4 proof irrelevance)
    /// from non-`Prop` compute-erased terms (`NonProp`: `Sort`, `Pi`, `Opaque`, `Axiom`).
    /// Folds any inspected declaration index into `min_limit`.
    fn classify_erased(&mut self, e: E) -> Option<ErasedKind> {
        let mut cur = e;
        for _ in 0..8 {
            let n = self.m.p.expr(cur);
            if n.tag() == TAG_LAM {
                cur = n.b();
            } else {
                break;
            }
        }
        let node = self.m.p.expr(cur);
        if matches!(node.tag(), TAG_SORT | TAG_PI) {
            return Some(ErasedKind::NonProp);
        }
        for _ in 0..16 {
            let n = self.m.p.expr(cur);
            match n.tag() {
                TAG_APP => cur = n.a(),
                TAG_CONST => {
                    let name = n.a();
                    let ix = self.lookup_decl_ix(name)?;
                    let d = self.m.p.decls[ix as usize];
                    return match d.kind {
                        DeclKind::Opaque(_) | DeclKind::Axiom => Some(ErasedKind::NonProp),
                        DeclKind::Thm(_) => Some(if !self.m.thm_may_be_rec_major(d.ty) {
                            ErasedKind::PropProof
                        } else {
                            ErasedKind::None
                        }),
                        DeclKind::Def { .. }
                        | DeclKind::Ind(_)
                        | DeclKind::Ctor(_)
                        | DeclKind::Rec(_)
                        | DeclKind::Quot(_) => Some(ErasedKind::None),
                    };
                }
                _ => return Some(ErasedKind::None),
            }
        }
        Some(ErasedKind::None)
    }

    /// Returns `Some(true)` if `e` is definitely erased (proof/type or lambda returning a
    /// provably erased proof/type -> `0`), folding any inspected declaration index into `min_limit`.
    fn check_erased(&mut self, e: E) -> Option<bool> {
        Some(self.classify_erased(e)? != ErasedKind::None)
    }

    /// Detect an idempotent eta/proof-erasing wrapper lambda:
    /// `λ x_0 .. x_{k-1} => (#(k + m) a_0 ... a_{k-1})` (`1 <= k <= 8 < 30`) where each `a_i` is:
    /// - pass-through `BVar(k - 1 - i)`, OR
    /// - a strictly `Prop`-valued theorem proof (`ErasedKind::PropProof`), which is definitionally
    ///   equal under iterated wrapping by Lean 4 proof irrelevance (e.g. `Nat.lt_succ_of_lt h`), OR
    /// - a non-`Prop` erased term (`ErasedKind::NonProp`: `Sort`/`Pi`/`Axiom`/`Opaque`) that does
    ///   NOT depend on any non-pass-through bound variable (`(uses(a_i) & (HIGH_USE | erased_bvars_mask)) == 0`).
    ///
    /// Outer variable `m` must be bound to `CompileBinding::Reg(fn_reg)`.
    ///
    /// Note on outer captures: even if `a_i` captures another outer variable `c`, collapsing
    /// `W(c_out, W(c_in, g))` to `fv = W(c_in, g)` is exact because the inner `W(c_in, g)`
    /// discards every non-pass-through `x_j` (or only uses it in a `PropProof` position) while
    /// preserving pass-through `x_j` and its own inner capture `c_in`.
    fn detect_idem_lam_fn_reg(&mut self, e: E, env_id: u16) -> Option<u16> {
        let mut cur = e;
        let mut k = 0usize;
        while k < 8 && self.m.p.expr(cur).tag() == TAG_LAM {
            cur = self.m.p.expr(cur).b();
            k += 1;
        }
        if k == 0 || self.m.p.expr(cur).tag() != TAG_APP {
            return None;
        }
        let (head, args) = self.peel_app_spine(cur)?;
        if args.len() != k {
            return None;
        }
        let hn = self.m.p.expr(head);
        if hn.tag() != TAG_BVAR {
            return None;
        }
        let hb = hn.b();
        let outer = hb.checked_sub(k as u32)?;
        let CompileBinding::Reg(fn_reg) = self.resolve_bvar(env_id, outer)? else {
            return None;
        };
        let mut passthrough = [false; 8];
        let mut erased_bvars_mask = 0u32;
        for (i, &ae) in args.iter().enumerate() {
            let an = self.m.p.expr(ae);
            if an.tag() == TAG_BVAR && an.b() == (k - 1 - i) as u32 {
                passthrough[i] = true;
            } else {
                erased_bvars_mask |= 1u32 << (k - 1 - i);
            }
        }
        for (i, &ae) in args.iter().enumerate() {
            if passthrough[i] {
                continue;
            }
            match self.classify_erased(ae)? {
                ErasedKind::PropProof => continue,
                ErasedKind::NonProp => {
                    if (self.m.p.uses(ae) & (HIGH_USE | erased_bvars_mask)) != 0 {
                        return None;
                    }
                }
                ErasedKind::None => return None,
            }
        }
        Some(fn_reg)
    }

    fn build_env_regs(&mut self, env_id: u16, mask: u32) -> Option<(u32, u16)> {
        if (mask & HIGH_USE) != 0 {
            return None;
        }
        let m = mask & BVAR_MASK;
        if m == 0 {
            return Some((0, 0));
        }
        let env_len = (32 - m.leading_zeros()) as usize;
        let mut out = Vec::with_capacity(env_len);
        for k in (0..env_len).rev() {
            if (m & (1u32 << k)) != 0 {
                match self.resolve_bvar(env_id, k as u32)? {
                    CompileBinding::Reg(r) => out.push(r),
                    CompileBinding::Unused => out.push(UNUSED_REG),
                    CompileBinding::Deferred { .. }
                    | CompileBinding::KnownCtor { .. }
                    | CompileBinding::BrecBelow(_)
                    | CompileBinding::BrecRecCall(_)
                    | CompileBinding::InnerSelfRecCall(_) => return None,
                }
            } else {
                out.push(UNUSED_REG);
            }
        }
        self.push_reg_args(&out)
    }

    fn alloc_brec_node(&mut self, node: BrecNode) -> Option<u16> {
        if self.brec_nodes.len() >= 256 {
            return None;
        }
        let id = u16::try_from(self.brec_nodes.len()).ok()?;
        self.brec_nodes.push(node);
        Some(id)
    }

    /// Resolve `e` to a compile-time special binding (`KnownCtor`, `BrecBelow`, `BrecRecCall`),
    /// statically stepping through `Deferred` chains and `PProd` projections on `BrecBelow`.
    fn resolve_special_binding(
        &self,
        mut e: E,
        mut env_id: u16,
        depth: u8,
    ) -> Option<CompileBinding> {
        if depth == 0 || self.brec_ctx.is_none() {
            return None;
        }
        for _ in 0..8 {
            let n = self.m.p.expr(e);
            match n.tag() {
                TAG_BVAR => match self.resolve_bvar(env_id, n.b())? {
                    CompileBinding::Deferred { expr, env_id: de } => {
                        e = expr;
                        env_id = de;
                    }
                    b @ (CompileBinding::KnownCtor { .. }
                    | CompileBinding::BrecBelow(_)
                    | CompileBinding::BrecRecCall(_)
                    | CompileBinding::InnerSelfRecCall(_)) => return Some(b),
                    CompileBinding::Reg(_) | CompileBinding::Unused => return None,
                },
                TAG_PROJ => {
                    let (struct_name, idx) = self.m.p.projs[n.a() as usize];
                    let ctx = self.brec_ctx.as_ref()?;
                    if ctx.pprod_name == 0 || struct_name != ctx.pprod_name || idx > 1 {
                        return None;
                    }
                    let CompileBinding::BrecBelow(nid) =
                        self.resolve_special_binding(n.b(), env_id, depth - 1)?
                    else {
                        return None;
                    };
                    return match self.brec_nodes[nid as usize] {
                        BrecNode::Pair(l, r) => {
                            Some(CompileBinding::BrecBelow(if idx == 0 { l } else { r }))
                        }
                        BrecNode::GoRec(rec_reg) if idx == 0 => {
                            Some(CompileBinding::BrecRecCall(rec_reg))
                        }
                        BrecNode::GoRec(_) | BrecNode::Unit(_) => None,
                    };
                }
                _ => return None,
            }
        }
        None
    }

    /// Build `root_name` argument register list for a fused `brecOn` recursive call,
    /// replacing `major_param` with `rec_reg` and `extra_param_slots[q]` with `extra_regs[q]`.
    fn build_brec_call_regs(&self, rec_reg: u16, extra_regs: &[u16]) -> Option<(Vec<u16>, usize)> {
        let ctx = self.brec_ctx.as_ref()?;
        let need_extra = ctx.extra_param_slots.len();
        if extra_regs.len() < need_extra {
            return None;
        }
        let ar = ctx.base_arity as usize;
        let mut call_regs = Vec::with_capacity(ar + (extra_regs.len() - need_extra));
        for r in 0..ar {
            call_regs.push(r as u16);
        }
        call_regs[ctx.major_param as usize] = rec_reg;
        for (q, &slot) in ctx.extra_param_slots.iter().enumerate() {
            call_regs[slot as usize] = extra_regs[q];
        }
        call_regs.extend_from_slice(&extra_regs[need_extra..]);
        Some((call_regs, need_extra))
    }

    fn build_inner_self_rec_call_regs(&self, rec_reg: u16, extra_regs: &[u16]) -> Option<Vec<u16>> {
        let ctx = self.brec_ctx.as_ref()?;
        if ctx.pprod_name != 0 || !ctx.extra_param_slots.is_empty() {
            return None;
        }
        let ar = ctx.base_arity as usize;
        let mut call_regs = Vec::with_capacity(ar + 1 + extra_regs.len());
        for r in 0..ar {
            call_regs.push(r as u16);
        }
        call_regs.push(rec_reg);
        call_regs.extend_from_slice(extra_regs);
        Some(call_regs)
    }

    fn compile_binding_arg(
        &mut self,
        e: E,
        env_id: u16,
        block_ops: &mut Vec<TemplateOp>,
        base_reg: u16,
        depth: u8,
    ) -> Option<CompileBinding> {
        if let Some(sb) = self.resolve_special_binding(e, env_id, 8) {
            return Some(sb);
        }
        if self.m.p.expr(e).tag() == TAG_LAM {
            return Some(CompileBinding::Deferred { expr: e, env_id });
        }
        let r = self.compile_val_expr(e, env_id, block_ops, base_reg, depth)?;
        Some(CompileBinding::Reg(r))
    }

    /// Follow 0-lambda `Def` aliases (`def instDecidableEqNat := Nat.decEq`) up to 4 hops,
    /// folding every inspected declaration index into `min_limit`.
    fn chase_const_alias(&mut self, mut name: Name) -> Option<Name> {
        for _ in 0..4 {
            let ix = self.lookup_decl_ix(name)?;
            let DeclKind::Def { rhs, .. } = self.m.p.decls[ix as usize].kind else {
                break;
            };
            let rn = self.m.p.expr(rhs);
            if rn.tag() != TAG_CONST || rn.a() == name || rn.a() == self.root_name {
                break;
            }
            name = rn.a();
        }
        Some(name)
    }

    /// Statically fold `Proj(struct_name, idx, expr)` when `expr` resolves (directly, through a
    /// 0-lambda `Def` like `countermodel.inst`, or through a `k`-lambda `Def` like `Nat.decEq`,
    /// `instOfNatNat`, `countermodel.op`, `instDecidableEqFin`) to a saturated 1-ctor structure
    /// constructor of `struct_name`. Returns `(field_expr, field_env_id)`.
    #[allow(clippy::too_many_arguments)]
    fn try_static_proj_struct(
        &mut self,
        struct_name: Name,
        e: E,
        env_id: u16,
        idx: u32,
        block_ops: &mut Vec<TemplateOp>,
        base_reg: u16,
        depth: u8,
    ) -> Option<(E, u16)> {
        if depth == 0 {
            return None;
        }
        let s_ix = self.lookup_decl_ix(struct_name)?;
        let DeclKind::Ind(s_ii) = self.m.p.decls[s_ix as usize].kind else {
            return None;
        };
        let (expected_ctor, s_indices) = {
            let s_ind = &self.m.p.inds[s_ii as usize];
            if s_ind.ctors.len() != 1 || (self.m.p.v320 && !s_ind.has_projections()) {
                return None;
            }
            (s_ind.ctors[0], s_ind.indices)
        };
        if s_indices != 0 {
            return None;
        }
        let c_ix = self.lookup_decl_ix(expected_ctor)?;
        let DeclKind::Ctor(ci) = self.m.p.decls[c_ix as usize].kind else {
            return None;
        };
        let ctor = self.m.p.ctors[ci as usize];
        if ctor.induct != struct_name || (idx as usize) >= (ctor.fields as usize) {
            return None;
        }
        let need_args = (ctor.params + ctor.fields) as usize;
        let field_pos = (ctor.params + idx) as usize;

        let (mut cur, mut cur_env) = self.chase_deferred(e, env_id)?;
        let mut from_closed_def = false;
        for _ in 0..4 {
            let n = self.m.p.expr(cur);
            if n.tag() == TAG_CONST {
                let cname = n.a();
                if cname == self.root_name {
                    return None;
                }
                let ix = self.lookup_decl_ix(cname)?;
                let DeclKind::Def { rhs, .. } = self.m.p.decls[ix as usize].kind else {
                    return None;
                };
                if (self.m.p.uses(rhs) & (BVAR_MASK | HIGH_USE)) != 0 {
                    return None;
                }
                cur = rhs;
                cur_env = 0;
                from_closed_def = true;
                continue;
            }
            break;
        }
        let (mut head, mut args) = self.peel_app_spine(cur)?;
        let saved_ops = block_ops.len();
        let saved_reg_args = self.reg_args.len();
        let res = (|| -> Option<(E, u16)> {
            for _hop in 0..4 {
                let hn = self.m.p.expr(head);
                if hn.tag() != TAG_CONST {
                    break;
                }
                let hname = self.chase_const_alias(hn.a())?;
                if hname == expected_ctor {
                    if args.len() != need_args {
                        break;
                    }
                    let field_e = args[field_pos];
                    if from_closed_def && (self.m.p.uses(field_e) & (BVAR_MASK | HIGH_USE)) != 0 {
                        break;
                    }
                    return Some((field_e, cur_env));
                }
                if hname == self.root_name || args.is_empty() || args.len() > 16 {
                    break;
                }
                let h_ix = self.lookup_decl_ix(hname)?;
                let DeclKind::Def { rhs, .. } = self.m.p.decls[h_ix as usize].kind else {
                    break;
                };
                let mut rcur = rhs;
                let mut k = 0usize;
                while k < args.len() && k < 8 {
                    let ln = self.m.p.expr(rcur);
                    if ln.tag() != TAG_LAM {
                        break;
                    }
                    rcur = ln.b();
                    k += 1;
                }
                if k == 0 || self.m.p.expr(rcur).tag() == TAG_LAM {
                    break;
                }
                let rn = self.m.p.expr(rcur);
                // Chase tiny projection-wrapper heads (`Magma.op _ countermodel.inst x y` -> `countermodel.op x y`)!
                if rn.tag() == TAG_PROJ {
                    let (pstruct, pidx) = self.m.p.projs[rn.a() as usize];
                    let inner = self.m.p.expr(rn.b());
                    if inner.tag() == TAG_BVAR && (inner.b() as usize) < k {
                        let s_arg = args[k - 1 - (inner.b() as usize)];
                        if let Some((fe, fenv)) = self.try_static_proj_struct(
                            pstruct,
                            s_arg,
                            cur_env,
                            pidx,
                            block_ops,
                            base_reg,
                            depth - 1,
                        ) {
                            let rem = &args[k..];
                            if rem.is_empty() {
                                return self.try_static_proj_struct(
                                    struct_name,
                                    fe,
                                    fenv,
                                    idx,
                                    block_ops,
                                    base_reg,
                                    depth - 1,
                                );
                            }
                            let (ch, _) = self.chase_deferred(fe, fenv)?;
                            if self.m.p.expr(ch).tag() == TAG_CONST {
                                head = ch;
                                args = rem.to_vec();
                                continue;
                            }
                        }
                    }
                    break;
                }
                if k != args.len() || k > 8 {
                    break;
                }
                let (bh, bargs) = self.peel_app_spine(rcur)?;
                let bhn = self.m.p.expr(bh);
                if bhn.tag() != TAG_CONST || bhn.a() != expected_ctor || bargs.len() != need_args {
                    break;
                }
                let field_e = bargs[field_pos];
                let Some(counts) = self.count_wrapper_param_uses(field_e, k) else {
                    break;
                };
                let mut bindings = Vec::with_capacity(k);
                let mut ok = true;
                for j in 0..k {
                    let b = match counts[j] {
                        0 => CompileBinding::Unused,
                        1 => CompileBinding::Deferred {
                            expr: args[j],
                            env_id: cur_env,
                        },
                        _ => {
                            let Some(cb) = self.compile_binding_arg(
                                args[j],
                                cur_env,
                                block_ops,
                                base_reg,
                                depth - 1,
                            ) else {
                                ok = false;
                                break;
                            };
                            cb
                        }
                    };
                    bindings.push(b);
                }
                if !ok {
                    break;
                }
                if let Some(fenv) = self.push_fresh_env(bindings) {
                    return Some((field_e, fenv));
                }
                break;
            }
            None
        })();
        if res.is_none() {
            block_ops.truncate(saved_ops);
            self.reg_args.truncate(saved_reg_args);
        }
        res
    }

    /// Recognize a tiny 2-lambda `Def` wrapping a single canonical `NatOp` whose arguments are
    /// each `BVar` or `Nat.succ(BVar)` (e.g. `Nat.blt := λ a b => Nat.ble (Nat.succ a) b`).
    #[allow(clippy::type_complexity)]
    fn inspect_tiny_nat_bin_wrapper(
        &mut self,
        name: Name,
        rhs: E,
    ) -> Option<(Name, NatOp, (u8, bool), (u8, bool))> {
        if name == self.root_name || !self.m.can_nat {
            return None;
        }
        let l1 = self.m.p.expr(rhs);
        if l1.tag() != TAG_LAM {
            return None;
        }
        let l2 = self.m.p.expr(l1.b());
        if l2.tag() != TAG_LAM {
            return None;
        }
        let body = l2.b();
        let (bh, bargs) = self.peel_app_spine(body)?;
        let bhn = self.m.p.expr(bh);
        if bhn.tag() != TAG_CONST || bargs.len() != 2 {
            return None;
        }
        let op_name = bhn.a();
        if op_name > ID_MASK {
            return None;
        }
        let op = self.m.prim.nat_op(op_name)?;
        if matches!(op, NatOp::Beq | NatOp::Ble) && !self.m.can_bool {
            return None;
        }
        let parse_arg = |e: E| -> Option<(u8, bool)> {
            let n = self.m.p.expr(e);
            if n.tag() == TAG_BVAR && n.b() < 2 {
                return Some((1 - n.b() as u8, false));
            }
            if n.tag() == TAG_APP {
                let h = self.m.p.expr(n.a());
                let a = self.m.p.expr(n.b());
                if h.tag() == TAG_CONST
                    && h.a() == self.m.prim.succ
                    && a.tag() == TAG_BVAR
                    && a.b() < 2
                {
                    return Some((1 - a.b() as u8, true));
                }
            }
            None
        };
        let a_spec = parse_arg(bargs[0])?;
        let b_spec = parse_arg(bargs[1])?;
        let op_ix = self.lookup_decl_ix(op_name)?;
        if !matches!(self.m.p.decls[op_ix as usize].kind, DeclKind::Def { .. }) {
            return None;
        }
        if a_spec.1 || b_spec.1 {
            self.lookup_decl_ix(self.m.prim.succ)?;
        }
        self.need_can_nat = true;
        if matches!(op, NatOp::Beq | NatOp::Ble) {
            self.need_can_bool = true;
        }
        Some((op_name, op, a_spec, b_spec))
    }

    fn materialize_binding(
        &mut self,
        b: CompileBinding,
        block_ops: &mut Vec<TemplateOp>,
        base_reg: u16,
        depth: u8,
    ) -> Option<u16> {
        match b {
            CompileBinding::Reg(r) => Some(r),
            CompileBinding::Unused => self.emit_op(block_ops, base_reg, TemplateOp::Imm(0)),
            CompileBinding::Deferred { expr, env_id } => {
                self.compile_val_expr(expr, env_id, block_ops, base_reg, depth)
            }
            CompileBinding::KnownCtor {
                ctor,
                field_dst_reg,
                n_fields,
            } => {
                if ctor == self.m.prim.zero && n_fields == 0 && self.m.can_nat {
                    self.need_can_nat = true;
                    return self.emit_op(block_ops, base_reg, TemplateOp::Imm(NUM_TAG));
                }
                if ctor == self.m.prim.succ && n_fields == 1 && self.m.can_nat {
                    self.need_can_nat = true;
                    return self.emit_op(
                        block_ops,
                        base_reg,
                        TemplateOp::NatSucc(ctor, field_dst_reg),
                    );
                }
                if ctor > ID_MASK {
                    return None;
                }
                match n_fields {
                    0 => self.emit_op(block_ops, base_reg, TemplateOp::Imm(DATA0_TAG | ctor)),
                    1 => self.emit_op(block_ops, base_reg, TemplateOp::Data1(ctor, field_dst_reg)),
                    2 => self.emit_op(
                        block_ops,
                        base_reg,
                        TemplateOp::Data2(ctor, field_dst_reg, field_dst_reg + 1),
                    ),
                    _ => {
                        let mut fregs = Vec::with_capacity(n_fields as usize);
                        for k in (0..n_fields).rev() {
                            fregs.push(field_dst_reg + k);
                        }
                        let (st, ln) = self.push_reg_args(&fregs)?;
                        self.emit_op(block_ops, base_reg, TemplateOp::Data(ctor, st, ln))
                    }
                }
            }
            CompileBinding::BrecBelow(nid) => match self.brec_nodes[nid as usize] {
                BrecNode::Unit(u) if u <= ID_MASK => {
                    self.emit_op(block_ops, base_reg, TemplateOp::Imm(DATA0_TAG | u))
                }
                BrecNode::Unit(_) | BrecNode::GoRec(_) | BrecNode::Pair(..) => None,
            },
            CompileBinding::BrecRecCall(rec_reg) => {
                let (call_regs, _) = self.build_brec_call_regs(rec_reg, &[])?;
                let (st, ln) = self.push_reg_args(&call_regs)?;
                self.emit_op(
                    block_ops,
                    base_reg,
                    TemplateOp::AppConst(self.root_name, st, ln),
                )
            }
            CompileBinding::InnerSelfRecCall(rec_reg) => {
                let call_regs = self.build_inner_self_rec_call_regs(rec_reg, &[])?;
                let (st, ln) = self.push_reg_args(&call_regs)?;
                self.emit_op(
                    block_ops,
                    base_reg,
                    TemplateOp::AppConst(self.root_name, st, ln),
                )
            }
        }
    }

    fn materialize_extra_regs(
        &mut self,
        extra: &[CompileBinding],
        block_ops: &mut Vec<TemplateOp>,
        base_reg: u16,
        depth: u8,
    ) -> Option<Vec<u16>> {
        let mut out = Vec::with_capacity(extra.len());
        for &b in extra {
            out.push(self.materialize_binding(b, block_ops, base_reg, depth)?);
        }
        Some(out)
    }

    /// Follow `BVar` chains through `Binding::Deferred` to inspect the underlying expression.
    fn chase_deferred(&self, mut e: E, mut env_id: u16) -> Option<(E, u16)> {
        for _ in 0..8 {
            let n = self.m.p.expr(e);
            if n.tag() == TAG_BVAR {
                if let Some(CompileBinding::Deferred { expr, env_id: de }) =
                    self.resolve_bvar(env_id, n.b())
                {
                    e = expr;
                    env_id = de;
                    continue;
                }
            }
            return Some((e, env_id));
        }
        None
    }

    /// Count runtime uses of each parameter `0..arity` inside a small wrapper body (`<= 256` nodes),
    /// skipping erased proof/type subterms, dropped constructor type parameters, and unused leading
    /// lambda parameters of called `Def`s (`Decidable.decide`, `Fin.val`, `Magma.op`).
    fn count_wrapper_param_uses(&mut self, root: E, arity: usize) -> Option<[u8; 16]> {
        let mut counts = [0u8; 16];
        let mut stack: Vec<(E, u32)> = Vec::with_capacity(16);
        stack.push((root, 0));
        let mut visited = 0usize;
        while let Some((e, depth)) = stack.pop() {
            visited += 1;
            if visited > 256 {
                return None;
            }
            let n = self.m.p.expr(e);
            match n.tag() {
                TAG_BVAR => {
                    let b = n.b();
                    if b >= depth {
                        let outer = (b - depth) as usize;
                        if outer >= arity {
                            return None;
                        }
                        let param_idx = arity - 1 - outer;
                        counts[param_idx] = counts[param_idx].saturating_add(1);
                    }
                }
                TAG_APP => {
                    if self.check_erased(e)? {
                        continue;
                    }
                    if let Some((bh, bargs)) = self.peel_app_spine(e) {
                        let bhn = self.m.p.expr(bh);
                        if bhn.tag() == TAG_CONST {
                            if let Some(ix) = self.lookup_decl_ix(bhn.a()) {
                                match self.m.p.decls[ix as usize].kind {
                                    DeclKind::Ctor(ci) => {
                                        let ctor = self.m.p.ctors[ci as usize];
                                        if bargs.len() == (ctor.params + ctor.fields) as usize {
                                            for &ae in &bargs[ctor.params as usize..] {
                                                stack.push((ae, depth));
                                            }
                                            continue;
                                        }
                                    }
                                    DeclKind::Def { rhs, .. } => {
                                        let mut rcur = rhs;
                                        let mut k = 0usize;
                                        let max_k = bargs.len().min(8);
                                        while k < max_k && self.m.p.expr(rcur).tag() == TAG_LAM {
                                            rcur = self.m.p.expr(rcur).b();
                                            k += 1;
                                        }
                                        if k > 0 {
                                            let body_uses = self.m.p.uses(rcur);
                                            let exact = (body_uses & HIGH_USE) == 0;
                                            for (j, &ae) in bargs[..k].iter().enumerate() {
                                                let bit = k - 1 - j;
                                                if !exact || (body_uses & (1u32 << bit)) != 0 {
                                                    stack.push((ae, depth));
                                                }
                                            }
                                            for &ae in &bargs[k..] {
                                                stack.push((ae, depth));
                                            }
                                            continue;
                                        }
                                    }
                                    DeclKind::Axiom
                                    | DeclKind::Thm(_)
                                    | DeclKind::Opaque(_)
                                    | DeclKind::Quot(_)
                                    | DeclKind::Ind(_)
                                    | DeclKind::Rec(_) => {}
                                }
                            }
                        }
                    }
                    stack.push((n.a(), depth));
                    stack.push((n.b(), depth));
                }
                TAG_PROJ => stack.push((n.b(), depth)),
                TAG_LAM => {
                    if self.check_erased(e)? {
                        continue;
                    }
                    stack.push((n.b(), depth + 1));
                }
                TAG_LET => {
                    let (_, val_e) = self.m.p.lets[n.a() as usize];
                    stack.push((val_e, depth));
                    stack.push((n.b(), depth + 1));
                }
                TAG_SORT | TAG_PI | TAG_CONST | TAG_NAT | TAG_STR | TAG_BYTES => {}
                _ => return None,
            }
        }
        Some(counts)
    }

    /// Structurally recognize a pure `casesOn` / `match_*` wrapper `Def` whose body (after
    /// peeling `k` leading lambdas) directly applies a non-K `simple_minor` `Rec` (or chains
    /// in 1 more hop to such a wrapper). Zero constant names are hardcoded.
    fn inspect_switch_wrapper(
        &mut self,
        wrapper_name: Name,
        wrapper_rhs: E,
        call_arity: usize,
        hops_left: u8,
    ) -> Option<(usize, E, [u8; 16])> {
        if wrapper_name == self.root_name {
            return None;
        }
        let mut cur = wrapper_rhs;
        let mut k = 0usize;
        while k < 16 {
            let n = self.m.p.expr(cur);
            if n.tag() != TAG_LAM {
                break;
            }
            cur = n.b();
            k += 1;
        }
        if k == 0 || k > call_arity || self.m.p.expr(cur).tag() == TAG_LAM {
            return None;
        }
        let body = cur;
        let body_node = self.m.p.expr(body);
        // Zero-cost inline for tiny pure projection/identity/forwarder wrappers (`Fin.val`, `Prod.fst`, `id`, `decEq`).
        let is_tiny_forwarder = body_node.tag() == TAG_BVAR
            || (body_node.tag() == TAG_PROJ && self.m.p.expr(body_node.b()).tag() == TAG_BVAR)
            || (body_node.tag() == TAG_APP
                && self.peel_app_spine(body).is_some_and(|(bh, bargs)| {
                    let bhn = self.m.p.expr(bh);
                    bargs.len() <= 4
                        && bhn.tag() == TAG_BVAR
                        && (bhn.b() as usize) < k
                        && bargs.iter().all(|&ba| {
                            let ban = self.m.p.expr(ba);
                            ban.tag() == TAG_BVAR && (ban.b() as usize) < k
                        })
                }));
        if is_tiny_forwarder {
            let counts = self.count_wrapper_param_uses(body, k)?;
            return Some((k, body, counts));
        }
        // Inline tiny non-recursive 1-ctor structure constructor wrappers (e.g. `instDecidableEqFin`,
        // `decidable_of_iff`, `Nat.decEq`) and tiny 2-arg `NatOp` wrappers (e.g. `Nat.blt`) so
        // structure projections (`Fin.val`/`Decidable.decide`) fold completely at compile time.
        if k <= 8 && body_node.tag() == TAG_APP {
            if let Some((bh, bargs)) = self.peel_app_spine(body) {
                let bhn = self.m.p.expr(bh);
                if bhn.tag() == TAG_CONST && bhn.a() != wrapper_name && bhn.a() != self.root_name {
                    if let Some(bix) = self.lookup_decl_ix(bhn.a()) {
                        let ok_ctor =
                            match self.m.p.decls[bix as usize].kind {
                                DeclKind::Ctor(ci) => {
                                    let ctor = self.m.p.ctors[ci as usize];
                                    bargs.len() == (ctor.params + ctor.fields) as usize
                                        && self.m.p.ind(ctor.induct).is_some_and(|ind| {
                                            ind.indices == 0 && ind.ctors.len() == 1
                                        })
                                }
                                DeclKind::Axiom
                                | DeclKind::Def { .. }
                                | DeclKind::Thm(_)
                                | DeclKind::Opaque(_)
                                | DeclKind::Quot(_)
                                | DeclKind::Ind(_)
                                | DeclKind::Rec(_) => false,
                            };
                        if ok_ctor {
                            if let Some(counts) = self.count_wrapper_param_uses(body, k) {
                                return Some((k, body, counts));
                            }
                        }
                    }
                }
            }
            if k == 2
                && self
                    .inspect_tiny_nat_bin_wrapper(wrapper_name, wrapper_rhs)
                    .is_some()
            {
                if let Some(counts) = self.count_wrapper_param_uses(body, k) {
                    return Some((k, body, counts));
                }
            }
        }
        let mut head = body;
        let mut spine_args = 0usize;
        for _ in 0..4 {
            while self.m.p.expr(head).tag() == TAG_APP {
                head = self.m.p.expr(head).a();
                spine_args += 1;
                if spine_args > 32 {
                    return None;
                }
            }
            if self.m.p.expr(head).tag() == TAG_LAM && spine_args > 0 {
                head = self.m.p.expr(head).b();
                spine_args -= 1;
                continue;
            }
            break;
        }
        let hn = self.m.p.expr(head);
        if hn.tag() != TAG_CONST {
            return None;
        }
        let target = hn.a();
        if target == wrapper_name || target == self.root_name {
            return None;
        }
        let target_ix = self.lookup_decl_ix(target)?;
        let direct_spine = self.peel_app_spine(body).filter(|(bh, _)| *bh == head);
        let ok = match self.m.p.decls[target_ix as usize].kind {
            DeclKind::Rec(ri) => {
                let rec = &self.m.p.recs[ri as usize];
                !rec.k
                    && rec.checked_major().is_some_and(|m| spine_args > m)
                    && rec.rules.len() <= 16
                    && rec.rules.iter().all(|r| {
                        let (minor_pos, rc) = if r.simple_minor != u32::MAX {
                            let rc = if r.rec_field == u8::MAX {
                                0usize
                            } else {
                                1usize
                            };
                            (r.simple_minor as usize, rc)
                        } else if rec.indices == 0 {
                            let Some((mp, rfs)) = self.extract_rec_rule_brec_shape(rec, r) else {
                                return false;
                            };
                            (mp, rfs.len())
                        } else {
                            return false;
                        };
                        if rc == 0 {
                            return true;
                        }
                        // Never inline a genuinely recursive `T.rec` function (`Mon.revlex_k`,
                        // `Poly.combine_k`, `Mon.degree_k`) as a `casesOn` wrapper — let it compile
                        // via `try_compile_self_rec` into a direct `'tco` loop!
                        let Some((_, ref bargs)) = direct_spine else {
                            return false;
                        };
                        let Some(&minor_e) = bargs.get(minor_pos) else {
                            return false;
                        };
                        let mut mcur = minor_e;
                        let nf = r.fields as usize;
                        for _ in 0..(nf + rc) {
                            let ln = self.m.p.expr(mcur);
                            if ln.tag() != TAG_LAM {
                                return false;
                            }
                            mcur = ln.b();
                        }
                        rc < 30 && (self.m.p.uses(mcur) & ((1u32 << rc) - 1)) == 0
                    })
            }
            DeclKind::Def { rhs: inner_rhs, .. } if hops_left > 0 => self
                .inspect_switch_wrapper(target, inner_rhs, spine_args, hops_left - 1)
                .is_some(),
            DeclKind::Axiom
            | DeclKind::Def { .. }
            | DeclKind::Thm(_)
            | DeclKind::Opaque(_)
            | DeclKind::Quot(_)
            | DeclKind::Ind(_)
            | DeclKind::Ctor(_) => false,
        };
        if !ok {
            return None;
        }
        let counts = self.count_wrapper_param_uses(body, k)?;
        Some((k, body, counts))
    }

    fn compile_val_expr(
        &mut self,
        e: E,
        env_id: u16,
        block_ops: &mut Vec<TemplateOp>,
        base_reg: u16,
        depth: u8,
    ) -> Option<u16> {
        if depth == 0 {
            return None;
        }
        let node = self.m.p.expr(e);
        match node.tag() {
            TAG_SORT | TAG_PI => self.emit_op(block_ops, base_reg, TemplateOp::Imm(0)),
            TAG_BVAR => {
                let b = self.resolve_bvar(env_id, node.b())?;
                self.materialize_binding(b, block_ops, base_reg, depth - 1)
            }
            TAG_NAT => match node.a() {
                NAT_INLINE_U32 if node.b() <= ID_MASK => {
                    self.emit_op(block_ops, base_reg, TemplateOp::Imm(NUM_TAG | node.b()))
                }
                NAT_TABLE_U64 => {
                    let k = self.m.p.nat64s[node.b() as usize];
                    if k <= u64::from(ID_MASK) {
                        self.emit_op(block_ops, base_reg, TemplateOp::Imm(NUM_TAG | (k as u32)))
                    } else {
                        self.emit_op(block_ops, base_reg, TemplateOp::Closed(e))
                    }
                }
                NAT_INLINE_U32 | NAT_COLD_BIG => {
                    self.emit_op(block_ops, base_reg, TemplateOp::Closed(e))
                }
                _ => None,
            },
            TAG_STR => {
                self.need_string_canonical = true;
                self.emit_op(block_ops, base_reg, TemplateOp::Closed(e))
            }
            TAG_BYTES => {
                if !self.m.p.v320 {
                    return None;
                }
                self.need_byte_array_valid = true;
                self.emit_op(block_ops, base_reg, TemplateOp::Closed(e))
            }
            TAG_CONST => {
                if self.check_erased(e)? {
                    return self.emit_op(block_ops, base_reg, TemplateOp::Imm(0));
                }
                let name = self.chase_const_alias(node.a())?;
                if name > ID_MASK {
                    return None;
                }
                let ix = self.lookup_decl_ix(name)?;
                if let DeclKind::Ctor(ci) = self.m.p.decls[ix as usize].kind {
                    let ctor = self.m.p.ctors[ci as usize];
                    if ctor.params == 0 && ctor.fields == 0 {
                        if name == self.m.prim.zero && self.m.can_nat {
                            self.need_can_nat = true;
                            return self.emit_op(block_ops, base_reg, TemplateOp::Imm(NUM_TAG));
                        }
                        return self.emit_op(
                            block_ops,
                            base_reg,
                            TemplateOp::Imm(DATA0_TAG | name),
                        );
                    }
                }
                self.emit_op(block_ops, base_reg, TemplateOp::Imm(SYM_TAG | name))
            }
            TAG_PROJ => {
                if let Some(sb) = self.resolve_special_binding(e, env_id, 8) {
                    return self.materialize_binding(sb, block_ops, base_reg, depth - 1);
                }
                let (struct_name, idx) = self.m.p.projs[node.a() as usize];
                if let Some((fe, fenv)) = self.try_static_proj_struct(
                    struct_name,
                    node.b(),
                    env_id,
                    idx,
                    block_ops,
                    base_reg,
                    depth - 1,
                ) {
                    return self.compile_val_expr(fe, fenv, block_ops, base_reg, depth - 1);
                }
                let src =
                    self.compile_val_expr(node.b(), env_id, block_ops, base_reg, depth - 1)?;
                self.emit_op(block_ops, base_reg, TemplateOp::Proj(idx, src))
            }
            TAG_LET => {
                let (_, val_e) = self.m.p.lets[node.a() as usize];
                let body_e = node.b();
                let b = if (self.m.p.uses(body_e) & 1) == 0 {
                    CompileBinding::Unused
                } else {
                    let b =
                        self.compile_binding_arg(val_e, env_id, block_ops, base_reg, depth - 1)?;
                    if matches!(b, CompileBinding::Reg(_)) {
                        if let Some(last) = block_ops.last_mut() {
                            if let TemplateOp::Thunk(te, st, ln) = *last {
                                if te == val_e {
                                    *last = TemplateOp::LetThunk(te, st, ln);
                                }
                            }
                        }
                    }
                    b
                };
                let next_env = self.push_env(env_id, &[b])?;
                self.compile_val_expr(body_e, next_env, block_ops, base_reg, depth - 1)
            }
            TAG_LAM => {
                if self.check_erased(e)? {
                    return self.emit_op(block_ops, base_reg, TemplateOp::Imm(0));
                }
                let uses_e = self.m.p.uses(e);
                let free_e = uses_e & BVAR_MASK;
                if free_e == 0 {
                    return self.emit_op(block_ops, base_reg, TemplateOp::Closed(e));
                }
                if (uses_e & OPEN_LEVELS) != 0
                    && (uses_e & HIGH_USE) == 0
                    && free_e.is_power_of_two()
                {
                    if let Some((env_start, env_len)) = self.build_env_regs(env_id, uses_e) {
                        return self.emit_op(
                            block_ops,
                            base_reg,
                            TemplateOp::Thunk(e, env_start, env_len),
                        );
                    }
                }
                let body_e = node.b();
                let uses = self.m.p.uses(body_e);
                let (env_start, env_len) = if (uses & HIGH_USE) != 0 {
                    return None;
                } else if (uses & BVAR_MASK) < 2 {
                    (0, 0)
                } else {
                    self.build_env_regs(env_id, (uses & BVAR_MASK) >> 1)?
                };
                let mut env_meta = env_len;
                if (uses_e & OPEN_LEVELS) == 0 && env_len <= 0xff {
                    if let Some(fn_reg) = self.detect_idem_lam_fn_reg(e, env_id) {
                        if (fn_reg as usize) < MAX_TCO_REGS {
                            env_meta = ((fn_reg + 1) << 8) | env_len;
                        }
                    }
                }
                self.emit_op(
                    block_ops,
                    base_reg,
                    TemplateOp::Lam(body_e, env_start, env_meta),
                )
            }
            TAG_APP => {
                if self.check_erased(e)? {
                    return self.emit_op(block_ops, base_reg, TemplateOp::Imm(0));
                }
                // Check binary typeclass wrapper (`HAdd.hAdd ... a b`).
                let lh = self.m.p.expr(node.a());
                if lh.tag() == TAG_APP {
                    let bin_fn = lh.a();
                    if (self.m.p.uses(bin_fn) & (BVAR_MASK | HIGH_USE | OPEN_LEVELS)) == 0
                        && matches!(self.m.p.expr(bin_fn).tag(), TAG_APP | TAG_CONST)
                    {
                        if let Some((op, bin_min_l)) = self.m.lookup_binary_with_limit(bin_fn) {
                            let bool_ok = !matches!(op, NatOp::Beq | NatOp::Ble) || self.m.can_bool;
                            if self.m.can_nat && bool_ok {
                                if let Some(op_name) = self.m.prim.name_for_nat_op(op) {
                                    if op_name <= ID_MASK && self.lookup_decl_ix(op_name).is_some()
                                    {
                                        if bin_min_l > self.min_limit {
                                            self.min_limit = bin_min_l;
                                        }
                                        self.need_can_nat = true;
                                        if matches!(op, NatOp::Beq | NatOp::Ble) {
                                            self.need_can_bool = true;
                                        }
                                        let ra = self.compile_val_expr(
                                            lh.b(),
                                            env_id,
                                            block_ops,
                                            base_reg,
                                            depth - 1,
                                        )?;
                                        let rb = self.compile_val_expr(
                                            node.b(),
                                            env_id,
                                            block_ops,
                                            base_reg,
                                            depth - 1,
                                        )?;
                                        return self.emit_op(
                                            block_ops,
                                            base_reg,
                                            TemplateOp::NatBin(op_name, op, ra, rb),
                                        );
                                    }
                                }
                            }
                        }
                    }
                }

                // Peel spine to detect `NatOp`, `Nat.succ`, and saturated constructors.
                let mut spine: Vec<E> = Vec::with_capacity(6);
                let mut cur = e;
                while self.m.p.expr(cur).tag() == TAG_APP && spine.len() < 32 {
                    let n = self.m.p.expr(cur);
                    spine.push(n.b());
                    cur = n.a();
                }
                spine.reverse();
                if let Some(sb) = self.resolve_special_binding(cur, env_id, 8) {
                    if let CompileBinding::BrecRecCall(rec_reg) = sb {
                        let mut arg_regs = Vec::with_capacity(spine.len());
                        for &ae in &spine {
                            arg_regs.push(self.compile_val_expr(
                                ae,
                                env_id,
                                block_ops,
                                base_reg,
                                depth - 1,
                            )?);
                        }
                        let (call_regs, _) = self.build_brec_call_regs(rec_reg, &arg_regs)?;
                        let (st, ln) = self.push_reg_args(&call_regs)?;
                        return self.emit_op(
                            block_ops,
                            base_reg,
                            TemplateOp::AppConst(self.root_name, st, ln),
                        );
                    }
                    if let CompileBinding::InnerSelfRecCall(rec_reg) = sb {
                        let mut arg_regs = Vec::with_capacity(spine.len());
                        for &ae in &spine {
                            arg_regs.push(self.compile_val_expr(
                                ae,
                                env_id,
                                block_ops,
                                base_reg,
                                depth - 1,
                            )?);
                        }
                        let call_regs = self.build_inner_self_rec_call_regs(rec_reg, &arg_regs)?;
                        let (st, ln) = self.push_reg_args(&call_regs)?;
                        return self.emit_op(
                            block_ops,
                            base_reg,
                            TemplateOp::AppConst(self.root_name, st, ln),
                        );
                    }
                }
                let head = self.m.p.expr(cur);
                if head.tag() == TAG_CONST {
                    let name = self.chase_const_alias(head.a())?;
                    if name <= ID_MASK {
                        let ix = self.lookup_decl_ix(name)?;
                        let kind = self.m.p.decls[ix as usize].kind;
                        // Zero-cost inline of tiny pure projection/identity/forwarder `Def`s in
                        // argument position (`Fin.val`, `Magma.op`, `BEq.beq`, `Power.x`, `decEq`).
                        if let DeclKind::Def { rhs, .. } = kind {
                            if name != self.root_name {
                                let mut wcur = rhs;
                                let mut k = 0usize;
                                while k < spine.len() && k < 8 {
                                    let ln = self.m.p.expr(wcur);
                                    if ln.tag() != TAG_LAM {
                                        break;
                                    }
                                    wcur = ln.b();
                                    k += 1;
                                }
                                if k > 0 && self.m.p.expr(wcur).tag() != TAG_LAM {
                                    let (wh, wargs) = self.peel_app_spine(wcur)?;
                                    let whn = self.m.p.expr(wh);
                                    let all_bvar_args = wargs.iter().all(|&a| {
                                        let an = self.m.p.expr(a);
                                        an.tag() == TAG_BVAR && (an.b() as usize) < k
                                    });
                                    let saved_mapped_ops = block_ops.len();
                                    let saved_mapped_reg_args = self.reg_args.len();
                                    let mapped_head = if !all_bvar_args {
                                        None
                                    } else if whn.tag() == TAG_BVAR && (whn.b() as usize) < k {
                                        Some((spine[k - 1 - (whn.b() as usize)], env_id, None))
                                    } else if whn.tag() == TAG_PROJ {
                                        let (pstruct, pidx) = self.m.p.projs[whn.a() as usize];
                                        let inner = self.m.p.expr(whn.b());
                                        if inner.tag() == TAG_BVAR && (inner.b() as usize) < k {
                                            let s_arg = spine[k - 1 - (inner.b() as usize)];
                                            if let Some((fe, fenv)) = self.try_static_proj_struct(
                                                pstruct,
                                                s_arg,
                                                env_id,
                                                pidx,
                                                block_ops,
                                                base_reg,
                                                depth - 1,
                                            ) {
                                                Some((fe, fenv, None))
                                            } else {
                                                Some((s_arg, env_id, Some(pidx)))
                                            }
                                        } else {
                                            None
                                        }
                                    } else {
                                        None
                                    };
                                    if let Some((h_e, h_env, proj_opt)) = mapped_head {
                                        let mut total_args: Vec<E> =
                                            Vec::with_capacity(wargs.len() + (spine.len() - k));
                                        for &wa in &wargs {
                                            total_args.push(
                                                spine[k - 1 - (self.m.p.expr(wa).b() as usize)],
                                            );
                                        }
                                        total_args.extend_from_slice(&spine[k..]);
                                        if total_args.is_empty() {
                                            return match proj_opt {
                                                None => self.compile_val_expr(
                                                    h_e,
                                                    h_env,
                                                    block_ops,
                                                    base_reg,
                                                    depth - 1,
                                                ),
                                                Some(pidx) => {
                                                    let src = self.compile_val_expr(
                                                        h_e,
                                                        h_env,
                                                        block_ops,
                                                        base_reg,
                                                        depth - 1,
                                                    )?;
                                                    self.emit_op(
                                                        block_ops,
                                                        base_reg,
                                                        TemplateOp::Proj(pidx, src),
                                                    )
                                                }
                                            };
                                        } else if proj_opt.is_none() && total_args.len() <= 16 {
                                            let (ch, ch_env) = self.chase_deferred(h_e, h_env)?;
                                            let chn = self.m.p.expr(ch);
                                            if chn.tag() == TAG_CONST {
                                                let cname = self.chase_const_alias(chn.a())?;
                                                if cname <= ID_MASK {
                                                    self.lookup_decl_ix(cname)?;
                                                    let mut aregs =
                                                        Vec::with_capacity(total_args.len());
                                                    for &ae in &total_args {
                                                        aregs.push(self.compile_val_expr(
                                                            ae,
                                                            env_id,
                                                            block_ops,
                                                            base_reg,
                                                            depth - 1,
                                                        )?);
                                                    }
                                                    let (st, ln) = self.push_reg_args(&aregs)?;
                                                    return self.emit_op(
                                                        block_ops,
                                                        base_reg,
                                                        TemplateOp::AppConst(cname, st, ln),
                                                    );
                                                }
                                            } else if total_args.len() <= 8 {
                                                let mut acc = self.compile_val_expr(
                                                    ch,
                                                    ch_env,
                                                    block_ops,
                                                    base_reg,
                                                    depth - 1,
                                                )?;
                                                for &ae in &total_args {
                                                    let ar = self.compile_val_expr(
                                                        ae,
                                                        env_id,
                                                        block_ops,
                                                        base_reg,
                                                        depth - 1,
                                                    )?;
                                                    acc = self.emit_op(
                                                        block_ops,
                                                        base_reg,
                                                        TemplateOp::App(acc, ar),
                                                    )?;
                                                }
                                                return Some(acc);
                                            }
                                        } else if let Some(pidx) = proj_opt {
                                            if total_args.len() <= 8 {
                                                let src = self.compile_val_expr(
                                                    h_e,
                                                    h_env,
                                                    block_ops,
                                                    base_reg,
                                                    depth - 1,
                                                )?;
                                                let mut acc = self.emit_op(
                                                    block_ops,
                                                    base_reg,
                                                    TemplateOp::Proj(pidx, src),
                                                )?;
                                                for &ae in &total_args {
                                                    let ar = self.compile_val_expr(
                                                        ae,
                                                        env_id,
                                                        block_ops,
                                                        base_reg,
                                                        depth - 1,
                                                    )?;
                                                    acc = self.emit_op(
                                                        block_ops,
                                                        base_reg,
                                                        TemplateOp::App(acc, ar),
                                                    )?;
                                                }
                                                return Some(acc);
                                            }
                                        }
                                        block_ops.truncate(saved_mapped_ops);
                                        self.reg_args.truncate(saved_mapped_reg_args);
                                    }
                                }
                            }
                        }
                        if spine.len() == 2 {
                            if let DeclKind::Def { rhs, .. } = kind {
                                if let Some((op_name, op, (ia, sa), (ib, sb))) =
                                    self.inspect_tiny_nat_bin_wrapper(name, rhs)
                                {
                                    let mut ra = self.compile_val_expr(
                                        spine[ia as usize],
                                        env_id,
                                        block_ops,
                                        base_reg,
                                        depth - 1,
                                    )?;
                                    if sa {
                                        ra = self.emit_op(
                                            block_ops,
                                            base_reg,
                                            TemplateOp::NatSucc(self.m.prim.succ, ra),
                                        )?;
                                    }
                                    let mut rb = self.compile_val_expr(
                                        spine[ib as usize],
                                        env_id,
                                        block_ops,
                                        base_reg,
                                        depth - 1,
                                    )?;
                                    if sb {
                                        rb = self.emit_op(
                                            block_ops,
                                            base_reg,
                                            TemplateOp::NatSucc(self.m.prim.succ, rb),
                                        )?;
                                    }
                                    return self.emit_op(
                                        block_ops,
                                        base_reg,
                                        TemplateOp::NatBin(op_name, op, ra, rb),
                                    );
                                }
                            }
                            if matches!(kind, DeclKind::Def { .. }) {
                                if let Some(op) = self.m.prim.nat_op(name) {
                                    let bool_ok =
                                        !matches!(op, NatOp::Beq | NatOp::Ble) || self.m.can_bool;
                                    if self.m.can_nat && bool_ok {
                                        self.need_can_nat = true;
                                        if matches!(op, NatOp::Beq | NatOp::Ble) {
                                            self.need_can_bool = true;
                                        }
                                        let ra = self.compile_val_expr(
                                            spine[0],
                                            env_id,
                                            block_ops,
                                            base_reg,
                                            depth - 1,
                                        )?;
                                        let rb = self.compile_val_expr(
                                            spine[1],
                                            env_id,
                                            block_ops,
                                            base_reg,
                                            depth - 1,
                                        )?;
                                        return self.emit_op(
                                            block_ops,
                                            base_reg,
                                            TemplateOp::NatBin(name, op, ra, rb),
                                        );
                                    }
                                }
                            }
                        }
                        if name == self.m.prim.succ && spine.len() == 1 && self.m.can_nat {
                            self.need_can_nat = true;
                            let ra = self.compile_val_expr(
                                spine[0],
                                env_id,
                                block_ops,
                                base_reg,
                                depth - 1,
                            )?;
                            return self.emit_op(
                                block_ops,
                                base_reg,
                                TemplateOp::NatSucc(name, ra),
                            );
                        }
                        if let DeclKind::Ctor(ci) = kind {
                            let ctor = self.m.p.ctors[ci as usize];
                            if spine.len() == (ctor.params + ctor.fields) as usize {
                                let p = ctor.params as usize;
                                return match ctor.fields {
                                    0 => {
                                        if name == self.m.prim.zero && self.m.can_nat {
                                            self.need_can_nat = true;
                                            self.emit_op(
                                                block_ops,
                                                base_reg,
                                                TemplateOp::Imm(NUM_TAG),
                                            )
                                        } else {
                                            self.emit_op(
                                                block_ops,
                                                base_reg,
                                                TemplateOp::Imm(DATA0_TAG | name),
                                            )
                                        }
                                    }
                                    1 => {
                                        let r0 = self.compile_val_expr(
                                            spine[p],
                                            env_id,
                                            block_ops,
                                            base_reg,
                                            depth - 1,
                                        )?;
                                        self.emit_op(
                                            block_ops,
                                            base_reg,
                                            TemplateOp::Data1(name, r0),
                                        )
                                    }
                                    2 => {
                                        let r0 = self.compile_val_expr(
                                            spine[p],
                                            env_id,
                                            block_ops,
                                            base_reg,
                                            depth - 1,
                                        )?;
                                        let r1 = self.compile_val_expr(
                                            spine[p + 1],
                                            env_id,
                                            block_ops,
                                            base_reg,
                                            depth - 1,
                                        )?;
                                        self.emit_op(
                                            block_ops,
                                            base_reg,
                                            TemplateOp::Data2(name, r0, r1),
                                        )
                                    }
                                    _ => {
                                        let mut fregs = Vec::with_capacity(ctor.fields as usize);
                                        for &fe in &spine[p..] {
                                            fregs.push(self.compile_val_expr(
                                                fe,
                                                env_id,
                                                block_ops,
                                                base_reg,
                                                depth - 1,
                                            )?);
                                        }
                                        // Store in reversed stack order to match `Cell::Data`.
                                        fregs.reverse();
                                        let (st, ln) = self.push_reg_args(&fregs)?;
                                        self.emit_op(
                                            block_ops,
                                            base_reg,
                                            TemplateOp::Data(name, st, ln),
                                        )
                                    }
                                };
                            }
                        }
                    }
                }

                // General lazy `TAG_APP`: share closed expressions or build a lazy `Cell::Thunk`.
                let uses = self.m.p.uses(e);
                if (uses & BVAR_MASK) == 0 {
                    return self.emit_op(block_ops, base_reg, TemplateOp::Closed(e));
                }
                if let Some((env_start, env_len)) = self.build_env_regs(env_id, uses) {
                    return self.emit_op(
                        block_ops,
                        base_reg,
                        TemplateOp::Thunk(e, env_start, env_len),
                    );
                }
                // Fallback when inside an inlined `Deferred` wrapper env: build lazy `Cell::App`.
                if spine.len() <= 8 {
                    let mut acc =
                        self.compile_val_expr(cur, env_id, block_ops, base_reg, depth - 1)?;
                    for &ae in &spine {
                        let ar =
                            self.compile_val_expr(ae, env_id, block_ops, base_reg, depth - 1)?;
                        acc = self.emit_op(block_ops, base_reg, TemplateOp::App(acc, ar))?;
                    }
                    return Some(acc);
                }
                None
            }
            _ => None,
        }
    }

    fn compile_tail_block(
        &mut self,
        e: E,
        env_id: u16,
        base_reg: u16,
        extra_args: &[CompileBinding],
        depth: u8,
        inline_depth: u8,
    ) -> Option<u32> {
        let mut block_ops = Vec::new();
        self.compile_tail_into(
            e,
            env_id,
            base_reg,
            &mut block_ops,
            extra_args,
            depth,
            inline_depth,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn compile_tail_into(
        &mut self,
        mut e: E,
        mut env_id: u16,
        base_reg: u16,
        block_ops: &mut Vec<TemplateOp>,
        extra_args: &[CompileBinding],
        depth: u8,
        inline_depth: u8,
    ) -> Option<u32> {
        if depth == 0 {
            return None;
        }
        let mut extra = extra_args;
        loop {
            let node = self.m.p.expr(e);
            match node.tag() {
                TAG_LET => {
                    let (_, val_e) = self.m.p.lets[node.a() as usize];
                    let body_e = node.b();
                    let b = if (self.m.p.uses(body_e) & 1) == 0 {
                        CompileBinding::Unused
                    } else {
                        let b = self.compile_binding_arg(
                            val_e,
                            env_id,
                            block_ops,
                            base_reg,
                            depth - 1,
                        )?;
                        if matches!(b, CompileBinding::Reg(_)) {
                            if let Some(last) = block_ops.last_mut() {
                                if let TemplateOp::Thunk(te, st, ln) = *last {
                                    if te == val_e {
                                        *last = TemplateOp::LetThunk(te, st, ln);
                                    }
                                }
                            }
                        }
                        b
                    };
                    env_id = self.push_env(env_id, &[b])?;
                    e = body_e;
                    continue;
                }
                TAG_LAM if !extra.is_empty() => {
                    let body_e = node.b();
                    let b = if (self.m.p.uses(body_e) & 1) == 0 {
                        CompileBinding::Unused
                    } else {
                        extra[0]
                    };
                    env_id = self.push_env(env_id, &[b])?;
                    extra = &extra[1..];
                    e = body_e;
                    continue;
                }
                TAG_BVAR => match self.resolve_bvar(env_id, node.b())? {
                    CompileBinding::Deferred { expr, env_id: de } => {
                        e = expr;
                        env_id = de;
                        continue;
                    }
                    CompileBinding::BrecRecCall(rec_reg) => {
                        let extra_regs =
                            self.materialize_extra_regs(extra, block_ops, base_reg, depth - 1)?;
                        let (call_regs, _) = self.build_brec_call_regs(rec_reg, &extra_regs)?;
                        let (st, ln) = self.push_reg_args(&call_regs)?;
                        return self.finalize_block(
                            base_reg,
                            std::mem::take(block_ops),
                            TemplateTail::CallConst {
                                name: self.root_name,
                                args_start: st,
                                args_len: ln,
                            },
                        );
                    }
                    CompileBinding::InnerSelfRecCall(rec_reg) => {
                        let extra_regs =
                            self.materialize_extra_regs(extra, block_ops, base_reg, depth - 1)?;
                        let call_regs =
                            self.build_inner_self_rec_call_regs(rec_reg, &extra_regs)?;
                        let (st, ln) = self.push_reg_args(&call_regs)?;
                        return self.finalize_block(
                            base_reg,
                            std::mem::take(block_ops),
                            TemplateTail::CallConst {
                                name: self.root_name,
                                args_start: st,
                                args_len: ln,
                            },
                        );
                    }
                    b @ (CompileBinding::Reg(_)
                    | CompileBinding::KnownCtor { .. }
                    | CompileBinding::BrecBelow(_)) => {
                        let r = self.materialize_binding(b, block_ops, base_reg, depth - 1)?;
                        let tail = if extra.is_empty() {
                            TemplateTail::Return(r)
                        } else {
                            let extra_regs =
                                self.materialize_extra_regs(extra, block_ops, base_reg, depth - 1)?;
                            let (st, ln) = self.push_reg_args(&extra_regs)?;
                            TemplateTail::CallReg {
                                fn_reg: r,
                                args_start: st,
                                args_len: ln,
                            }
                        };
                        return self.finalize_block(base_reg, std::mem::take(block_ops), tail);
                    }
                    CompileBinding::Unused => {
                        if !extra.is_empty() {
                            return None;
                        }
                        let r = self.emit_op(block_ops, base_reg, TemplateOp::Imm(0))?;
                        return self.finalize_block(
                            base_reg,
                            std::mem::take(block_ops),
                            TemplateTail::Return(r),
                        );
                    }
                },
                TAG_PROJ => {
                    if let Some(CompileBinding::BrecRecCall(rec_reg)) =
                        self.resolve_special_binding(e, env_id, 8)
                    {
                        let extra_regs =
                            self.materialize_extra_regs(extra, block_ops, base_reg, depth - 1)?;
                        let (call_regs, _) = self.build_brec_call_regs(rec_reg, &extra_regs)?;
                        let (st, ln) = self.push_reg_args(&call_regs)?;
                        return self.finalize_block(
                            base_reg,
                            std::mem::take(block_ops),
                            TemplateTail::CallConst {
                                name: self.root_name,
                                args_start: st,
                                args_len: ln,
                            },
                        );
                    }
                    let (struct_name, idx) = self.m.p.projs[node.a() as usize];
                    if let Some((fe, fenv)) = self.try_static_proj_struct(
                        struct_name,
                        node.b(),
                        env_id,
                        idx,
                        block_ops,
                        base_reg,
                        depth - 1,
                    ) {
                        return self.compile_tail_into(
                            fe,
                            fenv,
                            base_reg,
                            block_ops,
                            extra,
                            depth - 1,
                            inline_depth,
                        );
                    }
                    let src =
                        self.compile_val_expr(node.b(), env_id, block_ops, base_reg, depth - 1)?;
                    if extra.is_empty() {
                        return self.finalize_block(
                            base_reg,
                            std::mem::take(block_ops),
                            TemplateTail::TailProj { idx, src },
                        );
                    }
                    let pr = self.emit_op(block_ops, base_reg, TemplateOp::Proj(idx, src))?;
                    let extra_regs =
                        self.materialize_extra_regs(extra, block_ops, base_reg, depth - 1)?;
                    let (st, ln) = self.push_reg_args(&extra_regs)?;
                    return self.finalize_block(
                        base_reg,
                        std::mem::take(block_ops),
                        TemplateTail::CallReg {
                            fn_reg: pr,
                            args_start: st,
                            args_len: ln,
                        },
                    );
                }
                TAG_APP => {
                    if self.check_erased(e)? && extra.is_empty() {
                        let r = self.emit_op(block_ops, base_reg, TemplateOp::Imm(0))?;
                        return self.finalize_block(
                            base_reg,
                            std::mem::take(block_ops),
                            TemplateTail::Return(r),
                        );
                    }
                    // Tail binary typeclass wrapper (`HAdd.hAdd ... a b`).
                    if extra.is_empty() {
                        let lh = self.m.p.expr(node.a());
                        if lh.tag() == TAG_APP {
                            let bin_fn = lh.a();
                            if (self.m.p.uses(bin_fn) & (BVAR_MASK | HIGH_USE | OPEN_LEVELS)) == 0
                                && matches!(self.m.p.expr(bin_fn).tag(), TAG_APP | TAG_CONST)
                            {
                                if let Some((op, bin_min_l)) =
                                    self.m.lookup_binary_with_limit(bin_fn)
                                {
                                    let bool_ok =
                                        !matches!(op, NatOp::Beq | NatOp::Ble) || self.m.can_bool;
                                    if self.m.can_nat && bool_ok {
                                        if bin_min_l > self.min_limit {
                                            self.min_limit = bin_min_l;
                                        }
                                        self.need_can_nat = true;
                                        if matches!(op, NatOp::Beq | NatOp::Ble) {
                                            self.need_can_bool = true;
                                        }
                                        let ra = self.compile_val_expr(
                                            lh.b(),
                                            env_id,
                                            block_ops,
                                            base_reg,
                                            depth - 1,
                                        )?;
                                        let rb = self.compile_val_expr(
                                            node.b(),
                                            env_id,
                                            block_ops,
                                            base_reg,
                                            depth - 1,
                                        )?;
                                        return self.finalize_block(
                                            base_reg,
                                            std::mem::take(block_ops),
                                            TemplateTail::TailNatBin { op, a: ra, b: rb },
                                        );
                                    }
                                }
                            }
                        }
                    }

                    // Peel application spine.
                    let mut spine: Vec<E> = Vec::with_capacity(8);
                    let mut head_e = e;
                    while self.m.p.expr(head_e).tag() == TAG_APP {
                        if spine.len() >= 32 {
                            return None;
                        }
                        let n = self.m.p.expr(head_e);
                        spine.push(n.b());
                        head_e = n.a();
                    }
                    spine.reverse();

                    // Fused `brecOn` / `SelfRec` recursive tail call.
                    if let Some(sb) = self.resolve_special_binding(head_e, env_id, 8) {
                        if let CompileBinding::BrecRecCall(rec_reg) = sb {
                            let mut arg_regs = Vec::with_capacity(spine.len() + extra.len());
                            for &ae in &spine {
                                arg_regs.push(self.compile_val_expr(
                                    ae,
                                    env_id,
                                    block_ops,
                                    base_reg,
                                    depth - 1,
                                )?);
                            }
                            let extra_regs =
                                self.materialize_extra_regs(extra, block_ops, base_reg, depth - 1)?;
                            arg_regs.extend_from_slice(&extra_regs);
                            let (call_regs, _) = self.build_brec_call_regs(rec_reg, &arg_regs)?;
                            let (st, ln) = self.push_reg_args(&call_regs)?;
                            return self.finalize_block(
                                base_reg,
                                std::mem::take(block_ops),
                                TemplateTail::CallConst {
                                    name: self.root_name,
                                    args_start: st,
                                    args_len: ln,
                                },
                            );
                        }
                        if let CompileBinding::InnerSelfRecCall(rec_reg) = sb {
                            let mut arg_regs = Vec::with_capacity(spine.len() + extra.len());
                            for &ae in &spine {
                                arg_regs.push(self.compile_val_expr(
                                    ae,
                                    env_id,
                                    block_ops,
                                    base_reg,
                                    depth - 1,
                                )?);
                            }
                            let extra_regs =
                                self.materialize_extra_regs(extra, block_ops, base_reg, depth - 1)?;
                            arg_regs.extend_from_slice(&extra_regs);
                            let call_regs =
                                self.build_inner_self_rec_call_regs(rec_reg, &arg_regs)?;
                            let (st, ln) = self.push_reg_args(&call_regs)?;
                            return self.finalize_block(
                                base_reg,
                                std::mem::take(block_ops),
                                TemplateTail::CallConst {
                                    name: self.root_name,
                                    args_start: st,
                                    args_len: ln,
                                },
                            );
                        }
                    }

                    // Compile-time beta reduction when head resolves (directly or through
                    // `Deferred`) to a `TAG_LAM` (eliminates `Cell::Lam` for `casesOn`/`match` arms!).
                    let (chased_head, chased_env) = self.chase_deferred(head_e, env_id)?;
                    if self.m.p.expr(chased_head).tag() == TAG_LAM {
                        let mut lam_cur = chased_head;
                        let mut peeled = 0usize;
                        let mut bodies = [0u32; 16];
                        while peeled < spine.len() && peeled < 16 {
                            let ln = self.m.p.expr(lam_cur);
                            if ln.tag() != TAG_LAM {
                                break;
                            }
                            lam_cur = ln.b();
                            bodies[peeled] = lam_cur;
                            peeled += 1;
                        }
                        if peeled > 0 {
                            let mut bindings = Vec::with_capacity(peeled);
                            for k in 0..peeled {
                                if (self.m.p.uses(bodies[k]) & 1) == 0 {
                                    bindings.push(CompileBinding::Unused);
                                } else {
                                    bindings.push(self.compile_binding_arg(
                                        spine[k],
                                        env_id,
                                        block_ops,
                                        base_reg,
                                        depth - 1,
                                    )?);
                                }
                            }
                            let next_env = self.push_env(chased_env, &bindings)?;
                            if peeled == spine.len() {
                                env_id = next_env;
                                e = lam_cur;
                                continue;
                            }
                            let mut next_extra =
                                Vec::with_capacity((spine.len() - peeled) + extra.len());
                            for &ae in &spine[peeled..] {
                                next_extra.push(self.compile_binding_arg(
                                    ae,
                                    env_id,
                                    block_ops,
                                    base_reg,
                                    depth - 1,
                                )?);
                            }
                            next_extra.extend_from_slice(extra);
                            return self.compile_tail_into(
                                lam_cur,
                                next_env,
                                base_reg,
                                block_ops,
                                &next_extra,
                                depth - 1,
                                inline_depth,
                            );
                        }
                    }

                    let head_node = self.m.p.expr(chased_head);
                    if head_node.tag() == TAG_CONST {
                        let name = self.chase_const_alias(head_node.a())?;
                        if name > ID_MASK {
                            return None;
                        }
                        let ix = self.lookup_decl_ix(name)?;
                        let kind = self.m.p.decls[ix as usize].kind;

                        // Tail `NatOp`
                        if extra.is_empty()
                            && spine.len() == 2
                            && matches!(kind, DeclKind::Def { .. })
                        {
                            if let Some(op) = self.m.prim.nat_op(name) {
                                let bool_ok =
                                    !matches!(op, NatOp::Beq | NatOp::Ble) || self.m.can_bool;
                                if self.m.can_nat && bool_ok {
                                    self.need_can_nat = true;
                                    if matches!(op, NatOp::Beq | NatOp::Ble) {
                                        self.need_can_bool = true;
                                    }
                                    let ra = self.compile_val_expr(
                                        spine[0],
                                        env_id,
                                        block_ops,
                                        base_reg,
                                        depth - 1,
                                    )?;
                                    let rb = self.compile_val_expr(
                                        spine[1],
                                        env_id,
                                        block_ops,
                                        base_reg,
                                        depth - 1,
                                    )?;
                                    return self.finalize_block(
                                        base_reg,
                                        std::mem::take(block_ops),
                                        TemplateTail::TailNatBin { op, a: ra, b: rb },
                                    );
                                }
                            }
                        }
                        // Tail `Nat.succ`
                        if extra.is_empty()
                            && name == self.m.prim.succ
                            && spine.len() == 1
                            && self.m.can_nat
                        {
                            self.need_can_nat = true;
                            let ra = self.compile_val_expr(
                                spine[0],
                                env_id,
                                block_ops,
                                base_reg,
                                depth - 1,
                            )?;
                            return self.finalize_block(
                                base_reg,
                                std::mem::take(block_ops),
                                TemplateTail::TailNatSucc(ra),
                            );
                        }
                        // Tail saturated constructor
                        if extra.is_empty() {
                            if let DeclKind::Ctor(ci) = kind {
                                let ctor = self.m.p.ctors[ci as usize];
                                if spine.len() == (ctor.params + ctor.fields) as usize {
                                    let r = self.compile_val_expr(
                                        e,
                                        env_id,
                                        block_ops,
                                        base_reg,
                                        depth - 1,
                                    )?;
                                    return self.finalize_block(
                                        base_reg,
                                        std::mem::take(block_ops),
                                        TemplateTail::Return(r),
                                    );
                                }
                            }
                        }
                        // Inline `SwitchRec` on non-K `simple_minor` recursors!
                        if let DeclKind::Rec(ri) = kind {
                            if let Some(blk_id) = self.try_compile_switch_rec(
                                ri,
                                &spine,
                                env_id,
                                base_reg,
                                block_ops,
                                extra,
                                depth,
                                inline_depth,
                            ) {
                                return Some(blk_id);
                            }
                        }
                        // Generic structural `T.brecOn` fusion (zero hardcoded names): eliminates
                        // `PProd.mk` / `Need::Project(0)` / `brecOn.go` / double-dispatch on
                        // structurally recursive `Def`s (`Nat`/`List`/`Poly`/`Mon`/`Expr`/...).
                        if env_id == 0
                            && inline_depth == 0
                            && extra.is_empty()
                            && self.brec_ctx.is_none()
                        {
                            if let DeclKind::Def { rhs: brec_rhs, .. } = kind {
                                if let Some(blk_id) = self.try_compile_brec_on(
                                    name, brec_rhs, &spine, base_reg, block_ops, depth,
                                ) {
                                    return Some(blk_id);
                                }
                            }
                        }
                        // Inline pure `casesOn` / `match_*` / projection wrappers (`inline_depth < 12`).
                        if inline_depth < 12 {
                            if let DeclKind::Def { rhs: w_rhs, .. } = kind {
                                if let Some((k, w_body, counts)) =
                                    self.inspect_switch_wrapper(name, w_rhs, spine.len(), 4)
                                {
                                    let mut bindings = Vec::with_capacity(k);
                                    for j in 0..k {
                                        let b = match counts[j] {
                                            0 => CompileBinding::Unused,
                                            1 => CompileBinding::Deferred {
                                                expr: spine[j],
                                                env_id,
                                            },
                                            _ if self.brec_ctx.is_some()
                                                && self.m.p.expr(spine[j]).tag() == TAG_LAM =>
                                            {
                                                CompileBinding::Deferred {
                                                    expr: spine[j],
                                                    env_id,
                                                }
                                            }
                                            _ => self.compile_binding_arg(
                                                spine[j],
                                                env_id,
                                                block_ops,
                                                base_reg,
                                                depth - 1,
                                            )?,
                                        };
                                        bindings.push(b);
                                    }
                                    let mut next_extra =
                                        Vec::with_capacity((spine.len() - k) + extra.len());
                                    for &ae in &spine[k..] {
                                        next_extra.push(self.compile_binding_arg(
                                            ae,
                                            env_id,
                                            block_ops,
                                            base_reg,
                                            depth - 1,
                                        )?);
                                    }
                                    next_extra.extend_from_slice(extra);
                                    let w_env = self.push_fresh_env(bindings)?;
                                    return self.compile_tail_into(
                                        w_body,
                                        w_env,
                                        base_reg,
                                        block_ops,
                                        &next_extra,
                                        depth - 1,
                                        inline_depth + 1,
                                    );
                                }
                            }
                        }
                        // General `CallConst` tail call (jumps directly inside `'tco` if compiled!).
                        let total_args = spine.len() + extra.len();
                        if total_args <= 24 {
                            let mut call_regs = Vec::with_capacity(total_args);
                            for &ae in &spine {
                                call_regs.push(self.compile_val_expr(
                                    ae,
                                    env_id,
                                    block_ops,
                                    base_reg,
                                    depth - 1,
                                )?);
                            }
                            let extra_regs =
                                self.materialize_extra_regs(extra, block_ops, base_reg, depth - 1)?;
                            call_regs.extend_from_slice(&extra_regs);
                            let (st, ln) = self.push_reg_args(&call_regs)?;
                            return self.finalize_block(
                                base_reg,
                                std::mem::take(block_ops),
                                TemplateTail::CallConst {
                                    name,
                                    args_start: st,
                                    args_len: ln,
                                },
                            );
                        }
                        return None;
                    }

                    // General `CallReg` tail call.
                    let total_args = spine.len() + extra.len();
                    if total_args > 24 {
                        return None;
                    }
                    let fn_reg = self.compile_val_expr(
                        chased_head,
                        chased_env,
                        block_ops,
                        base_reg,
                        depth - 1,
                    )?;
                    let mut call_regs = Vec::with_capacity(total_args);
                    for &ae in &spine {
                        call_regs.push(self.compile_val_expr(
                            ae,
                            env_id,
                            block_ops,
                            base_reg,
                            depth - 1,
                        )?);
                    }
                    let extra_regs =
                        self.materialize_extra_regs(extra, block_ops, base_reg, depth - 1)?;
                    call_regs.extend_from_slice(&extra_regs);
                    let (st, ln) = self.push_reg_args(&call_regs)?;
                    return self.finalize_block(
                        base_reg,
                        std::mem::take(block_ops),
                        TemplateTail::CallReg {
                            fn_reg,
                            args_start: st,
                            args_len: ln,
                        },
                    );
                }
                TAG_CONST if !extra.is_empty() => {
                    let name = node.a();
                    if name > ID_MASK || extra.len() > 24 {
                        return None;
                    }
                    self.lookup_decl_ix(name)?;
                    let extra_regs =
                        self.materialize_extra_regs(extra, block_ops, base_reg, depth - 1)?;
                    let (st, ln) = self.push_reg_args(&extra_regs)?;
                    return self.finalize_block(
                        base_reg,
                        std::mem::take(block_ops),
                        TemplateTail::CallConst {
                            name,
                            args_start: st,
                            args_len: ln,
                        },
                    );
                }
                _ => {
                    let r = self.compile_val_expr(e, env_id, block_ops, base_reg, depth - 1)?;
                    let tail = if extra.is_empty() {
                        TemplateTail::Return(r)
                    } else {
                        let extra_regs =
                            self.materialize_extra_regs(extra, block_ops, base_reg, depth - 1)?;
                        let (st, ln) = self.push_reg_args(&extra_regs)?;
                        TemplateTail::CallReg {
                            fn_reg: r,
                            args_start: st,
                            args_len: ln,
                        }
                    };
                    return self.finalize_block(base_reg, std::mem::take(block_ops), tail);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn try_compile_switch_rec(
        &mut self,
        ri: u32,
        spine: &[E],
        env_id: u16,
        base_reg: u16,
        block_ops: &mut Vec<TemplateOp>,
        extra: &[CompileBinding],
        depth: u8,
        inline_depth: u8,
    ) -> Option<u32> {
        let rec = &self.m.p.recs[ri as usize];
        let major_pos = rec.checked_major()?;
        let keep = (rec.params as usize)
            .checked_add(rec.motives as usize)?
            .checked_add(rec.minors as usize)?;
        if rec.k || spine.len() <= major_pos || rec.rules.is_empty() || rec.rules.len() > 16 {
            return None;
        }
        let rec_name = rec.name;
        let mut rules: Vec<(Name, u32, u32, u8, u8)> = Vec::with_capacity(rec.rules.len());
        for r in &rec.rules {
            if r.simple_minor != u32::MAX && (r.simple_minor as usize) < keep {
                let rc = if r.rec_field == u8::MAX { 0 } else { 1 };
                rules.push((r.ctor, r.fields, r.simple_minor, r.rec_field, rc));
            } else if rec.indices == 0 {
                let (mp, rfs) = self.extract_rec_rule_brec_shape(rec, r)?;
                let rc = u8::try_from(rfs.len()).ok()?;
                if mp >= keep || !(2..14).contains(&rc) {
                    return None;
                }
                rules.push((r.ctor, r.fields, mp as u32, u8::MAX, rc));
            } else {
                return None;
            }
        }

        // Static folding when `major` is a `KnownCtor` from an enclosing fused `T.brecOn` arm:
        // eliminates double pattern-matching (`T.brecOn` -> `T.casesOn` / `match_1`) completely!
        if let Some(CompileBinding::KnownCtor {
            ctor: known_ctor,
            field_dst_reg,
            n_fields: known_fields,
        }) = self.resolve_special_binding(spine[major_pos], env_id, 8)
        {
            if let Some(&(_, fields_u32, simple_minor, _, rec_count)) = rules
                .iter()
                .find(|&&(c, f, _, _, _)| c == known_ctor && f as u16 == known_fields)
            {
                let n_fields = fields_u32 as usize;
                let minor_e = spine[simple_minor as usize];
                let (real_minor, minor_env) = self.chase_deferred(minor_e, env_id)?;
                let mut cur = real_minor;
                let rc = rec_count as usize;
                let expected_lams = n_fields + rc;
                let mut ok_lams = true;
                for _ in 0..expected_lams {
                    let ln = self.m.p.expr(cur);
                    if ln.tag() != TAG_LAM {
                        ok_lams = false;
                        break;
                    }
                    cur = ln.b();
                }
                let ih_ok = rc == 0
                    || (ok_lams && rc < 30 && (self.m.p.uses(cur) & ((1u32 << rc) - 1)) == 0);
                if ih_ok && (ok_lams || n_fields == 0) {
                    let mut arm_extra =
                        Vec::with_capacity((spine.len() - major_pos - 1) + extra.len());
                    for &ae in &spine[major_pos + 1..] {
                        arm_extra.push(self.compile_binding_arg(
                            ae,
                            env_id,
                            block_ops,
                            base_reg,
                            depth - 1,
                        )?);
                    }
                    arm_extra.extend_from_slice(extra);
                    let next_env = if expected_lams > 0 {
                        let mut fbind = Vec::with_capacity(expected_lams);
                        for k in 0..n_fields {
                            fbind.push(CompileBinding::Reg(field_dst_reg + k as u16));
                        }
                        for _ in 0..rc {
                            fbind.push(CompileBinding::Unused);
                        }
                        self.push_env(minor_env, &fbind)?
                    } else {
                        minor_env
                    };
                    return self.compile_tail_into(
                        cur,
                        next_env,
                        base_reg,
                        block_ops,
                        &arm_extra,
                        depth - 1,
                        inline_depth,
                    );
                }
            }
        }

        // Snapshot staged state so a bailed `SwitchRec` leaves `block_ops` / staged tables clean.
        let saved_ops_len = block_ops.len();
        let saved_blocks = self.blocks.len();
        let saved_store_ops = self.ops.len();
        let saved_switches = self.switches.len();
        let saved_arms = self.arms.len();
        let saved_reg_args = self.reg_args.len();
        let saved_envs = self.envs.len();

        let compiled = (|| -> Option<u32> {
            let mut arm_extra = Vec::with_capacity((spine.len() - major_pos - 1) + extra.len());
            for &ae in &spine[major_pos + 1..] {
                arm_extra.push(self.compile_binding_arg(
                    ae,
                    env_id,
                    block_ops,
                    base_reg,
                    depth - 1,
                )?);
            }
            arm_extra.extend_from_slice(extra);

            // Zero-copy strict-identity `Nat.rec`: `Nat.rec (f 0) (λ m _ => f (Nat.succ m)) major`
            // forces `major` to canonical `Nat` WHNF and invokes `f major` directly without
            // allocating `major - 1` or `(major - 1) + 1` (crucial for huge BigUint forcing).
            if self.m.can_nat && rules.len() == 2 {
                let z_rule = rules
                    .iter()
                    .find(|&&(c, f, _, _, rc)| c == self.m.prim.zero && f == 0 && rc == 0)
                    .copied();
                let s_rule = rules
                    .iter()
                    .find(|&&(c, f, _, rf, rc)| {
                        c == self.m.prim.succ && f == 1 && rf == 0 && rc == 1
                    })
                    .copied();
                if let (Some((_, _, z_minor, _, _)), Some((_, _, s_minor, _, _))) = (z_rule, s_rule)
                {
                    let (z_e, z_env) = self.chase_deferred(spine[z_minor as usize], env_id)?;
                    let (s_e, s_env) = self.chase_deferred(spine[s_minor as usize], env_id)?;
                    let zn = self.m.p.expr(z_e);
                    let sl1 = self.m.p.expr(s_e);
                    if z_env == s_env && zn.tag() == TAG_APP && sl1.tag() == TAG_LAM {
                        let sl2 = self.m.p.expr(sl1.b());
                        if sl2.tag() == TAG_LAM {
                            let s_body = sl2.b();
                            let sn = self.m.p.expr(s_body);
                            if (self.m.p.uses(s_body) & 1) == 0 && sn.tag() == TAG_APP {
                                let succ_arg = self.m.p.expr(sn.b());
                                let is_succ_m = succ_arg.tag() == TAG_APP && {
                                    let h = self.m.p.expr(succ_arg.a());
                                    let a = self.m.p.expr(succ_arg.b());
                                    h.tag() == TAG_CONST
                                        && h.a() == self.m.prim.succ
                                        && a.tag() == TAG_BVAR
                                        && a.b() == 1
                                };
                                let fz = zn.a();
                                let fs = sn.a();
                                let same_fn = (fz == fs
                                    && (self.m.p.uses(fz) & (BVAR_MASK | HIGH_USE)) == 0)
                                    || {
                                        let fzn = self.m.p.expr(fz);
                                        let fsn = self.m.p.expr(fs);
                                        fzn.tag() == TAG_BVAR
                                            && fsn.tag() == TAG_BVAR
                                            && fsn.b() == fzn.b().wrapping_add(2)
                                    };
                                if is_succ_m
                                    && same_fn
                                    && self.is_verified_nat_zero_expr(zn.b(), 4)?
                                {
                                    let major_reg = self.compile_val_expr(
                                        spine[major_pos],
                                        env_id,
                                        block_ops,
                                        base_reg,
                                        depth - 1,
                                    )?;
                                    let pre_reg_limit =
                                        base_reg + u16::try_from(block_ops.len()).ok()?;
                                    self.lookup_decl_ix(self.m.prim.zero)?;
                                    self.lookup_decl_ix(self.m.prim.succ)?;
                                    self.need_can_nat = true;
                                    let cont_block_start = self.blocks.len();
                                    let (ch_fz, ch_zenv) = self.chase_deferred(fz, z_env)?;
                                    let cont_block = if self.m.p.expr(ch_fz).tag() == TAG_LAM {
                                        let lam_body = self.m.p.expr(ch_fz).b();
                                        let bind = if (self.m.p.uses(lam_body) & 1) == 0 {
                                            CompileBinding::Unused
                                        } else {
                                            CompileBinding::Reg(major_reg)
                                        };
                                        let next_env = self.push_env(ch_zenv, &[bind])?;
                                        self.compile_tail_block(
                                            lam_body,
                                            next_env,
                                            pre_reg_limit,
                                            &arm_extra,
                                            depth - 1,
                                            inline_depth,
                                        )?
                                    } else {
                                        let mut cops = Vec::new();
                                        let fn_reg = self.compile_val_expr(
                                            fz,
                                            z_env,
                                            &mut cops,
                                            pre_reg_limit,
                                            depth - 1,
                                        )?;
                                        let mut call_args = Vec::with_capacity(1 + arm_extra.len());
                                        call_args.push(major_reg);
                                        let extra_regs = self.materialize_extra_regs(
                                            &arm_extra,
                                            &mut cops,
                                            pre_reg_limit,
                                            depth - 1,
                                        )?;
                                        call_args.extend_from_slice(&extra_regs);
                                        let (st, ln) = self.push_reg_args(&call_args)?;
                                        self.finalize_block(
                                            pre_reg_limit,
                                            cops,
                                            TemplateTail::CallReg {
                                                fn_reg,
                                                args_start: st,
                                                args_len: ln,
                                            },
                                        )?
                                    };
                                    let used_mask = self
                                        .collect_live_regs_mask(cont_block_start, pre_reg_limit)
                                        & !(1u64 << major_reg);
                                    let mut cap_regs =
                                        Vec::with_capacity(used_mask.count_ones() as usize);
                                    let mut m = used_mask;
                                    while m != 0 {
                                        let r = m.trailing_zeros() as u16;
                                        cap_regs.push(r);
                                        m &= m - 1;
                                    }
                                    let (cap_start, cap_len) = self.push_reg_args(&cap_regs)?;
                                    let sw_id = u32::try_from(self.switches.len()).ok()?;
                                    self.switches.push(TemplateSwitch {
                                        major_reg,
                                        cap_start,
                                        cap_len,
                                        arms_start: cont_block,
                                        arms_len: 0,
                                    });
                                    return self.finalize_block(
                                        base_reg,
                                        std::mem::take(block_ops),
                                        TemplateTail::SwitchRec(sw_id),
                                    );
                                }
                            }
                        }
                    }
                }
            }

            let pre_reg_limit = base_reg + u16::try_from(block_ops.len()).ok()?;
            let arms_block_start = self.blocks.len();
            let mut built_arms = Vec::with_capacity(rules.len());

            for &(ctor, fields_u32, simple_minor, rec_field, rec_count) in &rules {
                self.lookup_decl_ix(ctor)?;
                if ctor == self.m.prim.zero || ctor == self.m.prim.succ {
                    if !self.m.can_nat {
                        return None;
                    }
                    self.need_can_nat = true;
                }
                let n_fields = usize::try_from(fields_u32).ok()?;
                if (pre_reg_limit as usize) + n_fields >= MAX_TCO_REGS {
                    return None;
                }
                let field_dst_reg = pre_reg_limit;
                let arm_base_reg = pre_reg_limit + (n_fields as u16);
                let minor_e = spine[simple_minor as usize];
                let (real_minor, minor_env) = self.chase_deferred(minor_e, env_id)?;

                let arm_block = if rec_count == 0 {
                    // Non-recursive rule: inline `n_fields` lambdas if present.
                    let mut cur = real_minor;
                    let mut ok_lams = true;
                    for _ in 0..n_fields {
                        let ln = self.m.p.expr(cur);
                        if ln.tag() != TAG_LAM {
                            ok_lams = false;
                            break;
                        }
                        cur = ln.b();
                    }
                    if ok_lams && n_fields > 0 {
                        let mut fbind = Vec::with_capacity(n_fields);
                        for k in 0..n_fields {
                            fbind.push(CompileBinding::Reg(field_dst_reg + k as u16));
                        }
                        let aenv = self.push_env(minor_env, &fbind)?;
                        self.compile_tail_block(
                            cur,
                            aenv,
                            arm_base_reg,
                            &arm_extra,
                            depth - 1,
                            inline_depth,
                        )?
                    } else if n_fields == 0 {
                        self.compile_tail_block(
                            real_minor,
                            minor_env,
                            arm_base_reg,
                            &arm_extra,
                            depth - 1,
                            inline_depth,
                        )?
                    } else {
                        let mut aops = Vec::new();
                        let mr = self.compile_val_expr(
                            real_minor,
                            minor_env,
                            &mut aops,
                            arm_base_reg,
                            depth - 1,
                        )?;
                        let mut call_args = Vec::with_capacity(n_fields + arm_extra.len());
                        for k in 0..n_fields {
                            call_args.push(field_dst_reg + k as u16);
                        }
                        let extra_regs = self.materialize_extra_regs(
                            &arm_extra,
                            &mut aops,
                            arm_base_reg,
                            depth - 1,
                        )?;
                        call_args.extend_from_slice(&extra_regs);
                        let (st, ln) = self.push_reg_args(&call_args)?;
                        self.finalize_block(
                            arm_base_reg,
                            aops,
                            TemplateTail::CallReg {
                                fn_reg: mr,
                                args_start: st,
                                args_len: ln,
                            },
                        )?
                    }
                } else if rec_count >= 2 {
                    // Multi-recursive-field rule (e.g. `Expr.add`, `Expr.mul`): supported when
                    // all `rec_count` induction hypotheses are unused (e.g. `Expr.casesOn`).
                    let rc = rec_count as usize;
                    let mut cur = real_minor;
                    for _ in 0..(n_fields + rc) {
                        let ln = self.m.p.expr(cur);
                        if ln.tag() != TAG_LAM {
                            return None;
                        }
                        cur = ln.b();
                    }
                    if rc >= 30 {
                        return None;
                    }
                    let ih_mask = (1u32 << rc) - 1;
                    if (self.m.p.uses(cur) & ih_mask) != 0 {
                        return None;
                    }
                    let mut fbind = Vec::with_capacity(n_fields + rc);
                    for k in 0..n_fields {
                        fbind.push(CompileBinding::Reg(field_dst_reg + k as u16));
                    }
                    for _ in 0..rc {
                        fbind.push(CompileBinding::Unused);
                    }
                    let aenv = self.push_env(minor_env, &fbind)?;
                    self.compile_tail_block(
                        cur,
                        aenv,
                        arm_base_reg,
                        &arm_extra,
                        depth - 1,
                        inline_depth,
                    )?
                } else {
                    // 1-recursive-field rule (e.g. `Nat.succ`, `List.cons`):
                    let rf = rec_field as usize;
                    if rf >= n_fields {
                        return None;
                    }
                    let mut cur = real_minor;
                    let mut ok_lams = true;
                    for _ in 0..=n_fields {
                        let ln = self.m.p.expr(cur);
                        if ln.tag() != TAG_LAM {
                            ok_lams = false;
                            break;
                        }
                        cur = ln.b();
                    }
                    if ok_lams && (self.m.p.uses(cur) & 1) == 0 {
                        // Unused induction hypothesis (`Nat.casesOn`, `List.casesOn`, all `match`es)!
                        let mut fbind = Vec::with_capacity(n_fields + 1);
                        for k in 0..n_fields {
                            fbind.push(CompileBinding::Reg(field_dst_reg + k as u16));
                        }
                        fbind.push(CompileBinding::Unused);
                        let aenv = self.push_env(minor_env, &fbind)?;
                        self.compile_tail_block(
                            cur,
                            aenv,
                            arm_base_reg,
                            &arm_extra,
                            depth - 1,
                            inline_depth,
                        )?
                    } else {
                        // `ih` is used (e.g. `List.length`, `List.brecOn`): build lazy `ih` inside this arm.
                        if rec_name > ID_MASK || keep > 16 {
                            return None;
                        }
                        let mut aops = Vec::new();
                        let mut ih_args = Vec::with_capacity(keep + 1);
                        for &pe in &spine[..keep] {
                            ih_args.push(self.compile_val_expr(
                                pe,
                                env_id,
                                &mut aops,
                                arm_base_reg,
                                depth - 1,
                            )?);
                        }
                        ih_args.push(field_dst_reg + rf as u16);
                        let (ih_st, ih_ln) = self.push_reg_args(&ih_args)?;
                        let ih_reg = self.emit_op(
                            &mut aops,
                            arm_base_reg,
                            TemplateOp::AppConst(rec_name, ih_st, ih_ln),
                        )?;
                        if ok_lams {
                            let mut fbind = Vec::with_capacity(n_fields + 1);
                            for k in 0..n_fields {
                                fbind.push(CompileBinding::Reg(field_dst_reg + k as u16));
                            }
                            fbind.push(CompileBinding::Reg(ih_reg));
                            let aenv = self.push_env(minor_env, &fbind)?;
                            self.compile_tail_into(
                                cur,
                                aenv,
                                arm_base_reg,
                                &mut aops,
                                &arm_extra,
                                depth - 1,
                                inline_depth,
                            )?
                        } else {
                            let mr = self.compile_val_expr(
                                real_minor,
                                minor_env,
                                &mut aops,
                                arm_base_reg,
                                depth - 1,
                            )?;
                            let mut call_args = Vec::with_capacity(n_fields + 1 + arm_extra.len());
                            for k in 0..n_fields {
                                call_args.push(field_dst_reg + k as u16);
                            }
                            call_args.push(ih_reg);
                            let extra_regs = self.materialize_extra_regs(
                                &arm_extra,
                                &mut aops,
                                arm_base_reg,
                                depth - 1,
                            )?;
                            call_args.extend_from_slice(&extra_regs);
                            let (st, ln) = self.push_reg_args(&call_args)?;
                            self.finalize_block(
                                arm_base_reg,
                                aops,
                                TemplateTail::CallReg {
                                    fn_reg: mr,
                                    args_start: st,
                                    args_len: ln,
                                },
                            )?
                        }
                    }
                };

                built_arms.push(SwitchArm {
                    ctor,
                    fields: u16::try_from(n_fields).ok()?,
                    field_dst_reg,
                    block: arm_block,
                });
            }

            // Collect exact bitmask of outer registers `< pre_reg_limit` live in any arm block.
            let used_mask = self.collect_live_regs_mask(arms_block_start, pre_reg_limit);
            let mut cap_regs = Vec::with_capacity(used_mask.count_ones() as usize);
            let mut m = used_mask;
            while m != 0 {
                let r = m.trailing_zeros() as u16;
                cap_regs.push(r);
                m &= m - 1;
            }
            let (cap_start, cap_len) = self.push_reg_args(&cap_regs)?;
            let arms_start = u32::try_from(self.arms.len()).ok()?;
            let arms_len = u16::try_from(built_arms.len()).ok()?;
            self.arms.extend(built_arms);
            let sw_id = u32::try_from(self.switches.len()).ok()?;

            // Direct zero-thunk switch-scrutinee call: when the scrutinee is a direct function call
            // (`Mon.grevlex_k m1 m2`, `Nat.blt a b`, `Ordering.then' ...`, `p i _`), invoke it
            // directly via `SwitchCallConst`/`SwitchCallReg` without allocating `Cell::Slot`/`Cell::Thunk`!
            let major_e = spine[major_pos];
            if let Some(tail) = self.try_compile_switch_major_call(
                sw_id,
                major_e,
                env_id,
                block_ops,
                base_reg,
                depth - 1,
            ) {
                self.switches.push(TemplateSwitch {
                    major_reg: UNUSED_REG,
                    cap_start,
                    cap_len,
                    arms_start,
                    arms_len,
                });
                return self.finalize_block(base_reg, std::mem::take(block_ops), tail);
            }

            let major_reg =
                self.compile_val_expr(major_e, env_id, block_ops, base_reg, depth - 1)?;
            self.switches.push(TemplateSwitch {
                major_reg,
                cap_start,
                cap_len,
                arms_start,
                arms_len,
            });
            self.finalize_block(
                base_reg,
                std::mem::take(block_ops),
                TemplateTail::SwitchRec(sw_id),
            )
        })();

        if compiled.is_none() {
            block_ops.truncate(saved_ops_len);
            self.blocks.truncate(saved_blocks);
            self.ops.truncate(saved_store_ops);
            self.switches.truncate(saved_switches);
            self.arms.truncate(saved_arms);
            self.reg_args.truncate(saved_reg_args);
            self.envs.truncate(saved_envs);
        }
        compiled
    }

    /// Compile a direct `SwitchRec` scrutinee application (`f a_0 .. a_{k-1}`) into a zero-thunk
    /// `SwitchCallConst` or `SwitchCallReg`, skipping `Cell::Slot`/`Cell::Thunk` allocation and
    /// `drive::<false>` bouncing when the scrutinee is a `Def`, `BrecRecCall`, or closure register.
    fn try_compile_switch_major_call(
        &mut self,
        switch_id: u32,
        major_e: E,
        env_id: u16,
        block_ops: &mut Vec<TemplateOp>,
        base_reg: u16,
        depth: u8,
    ) -> Option<TemplateTail> {
        if depth == 0 {
            return None;
        }
        let (me, menv) = self.chase_deferred(major_e, env_id)?;
        if let Some(sb) = self.resolve_special_binding(me, menv, 8) {
            match sb {
                CompileBinding::InnerSelfRecCall(rec_reg) => {
                    let call_regs = self.build_inner_self_rec_call_regs(rec_reg, &[])?;
                    let (st, ln) = self.push_reg_args(&call_regs)?;
                    return Some(TemplateTail::SwitchCallConst {
                        switch_id,
                        name: self.root_name,
                        args_start: st,
                        args_len: ln,
                    });
                }
                CompileBinding::BrecRecCall(rec_reg) => {
                    if let Some((call_regs, _)) = self.build_brec_call_regs(rec_reg, &[]) {
                        let (st, ln) = self.push_reg_args(&call_regs)?;
                        return Some(TemplateTail::SwitchCallConst {
                            switch_id,
                            name: self.root_name,
                            args_start: st,
                            args_len: ln,
                        });
                    }
                }
                CompileBinding::Reg(_)
                | CompileBinding::Unused
                | CompileBinding::Deferred { .. }
                | CompileBinding::KnownCtor { .. }
                | CompileBinding::BrecBelow(_) => {}
            }
        }
        if self.m.p.expr(me).tag() != TAG_APP || self.check_erased(me)? {
            return None;
        }
        // Leave binary typeclass wrappers (`HAdd.hAdd ...`) to `compile_val_expr`'s inline `NatBin`.
        let lh = self.m.p.expr(self.m.p.expr(me).a());
        if lh.tag() == TAG_APP {
            let bin_fn = lh.a();
            if (self.m.p.uses(bin_fn) & (BVAR_MASK | HIGH_USE | OPEN_LEVELS)) == 0
                && matches!(self.m.p.expr(bin_fn).tag(), TAG_APP | TAG_CONST)
                && self.m.lookup_binary_with_limit(bin_fn).is_some()
            {
                return None;
            }
        }
        let (head, margs) = self.peel_app_spine(me)?;
        if margs.is_empty() || margs.len() > 24 {
            return None;
        }
        let saved_ops = block_ops.len();
        let saved_args = self.reg_args.len();
        let res = (|| -> Option<TemplateTail> {
            if let Some(sb) = self.resolve_special_binding(head, menv, 8) {
                if let CompileBinding::BrecRecCall(rec_reg) = sb {
                    let mut arg_regs = Vec::with_capacity(margs.len());
                    for &ae in &margs {
                        arg_regs.push(self.compile_val_expr(
                            ae,
                            menv,
                            block_ops,
                            base_reg,
                            depth - 1,
                        )?);
                    }
                    let (call_regs, _) = self.build_brec_call_regs(rec_reg, &arg_regs)?;
                    let (st, ln) = self.push_reg_args(&call_regs)?;
                    return Some(TemplateTail::SwitchCallConst {
                        switch_id,
                        name: self.root_name,
                        args_start: st,
                        args_len: ln,
                    });
                }
                if let CompileBinding::InnerSelfRecCall(rec_reg) = sb {
                    let mut arg_regs = Vec::with_capacity(margs.len());
                    for &ae in &margs {
                        arg_regs.push(self.compile_val_expr(
                            ae,
                            menv,
                            block_ops,
                            base_reg,
                            depth - 1,
                        )?);
                    }
                    let call_regs = self.build_inner_self_rec_call_regs(rec_reg, &arg_regs)?;
                    let (st, ln) = self.push_reg_args(&call_regs)?;
                    return Some(TemplateTail::SwitchCallConst {
                        switch_id,
                        name: self.root_name,
                        args_start: st,
                        args_len: ln,
                    });
                }
            }
            let (ch, ch_env) = self.chase_deferred(head, menv)?;
            let hn = self.m.p.expr(ch);
            if hn.tag() == TAG_CONST {
                let name = self.chase_const_alias(hn.a())?;
                if name > ID_MASK {
                    return None;
                }
                let ix = self.lookup_decl_ix(name)?;
                let DeclKind::Def { rhs, .. } = self.m.p.decls[ix as usize].kind else {
                    return None;
                };
                // Keep direct `NatOp` (`Nat.beq`/`Nat.ble`) and tiny `NatOp` wrappers (`Nat.blt`)
                // on inline `TemplateOp::NatBin`.
                if margs.len() == 2
                    && (self.m.prim.nat_op(name).is_some()
                        || self.inspect_tiny_nat_bin_wrapper(name, rhs).is_some())
                {
                    return None;
                }
                // Skip trivial 1-projection/identity forwarders (`Fin.val`, `Prod.fst`) that
                // `compile_val_expr` already compiles inline to a single `Proj`/`Reg`.
                let mut wcur = rhs;
                let mut k = 0usize;
                while k < margs.len() && k < 8 && self.m.p.expr(wcur).tag() == TAG_LAM {
                    wcur = self.m.p.expr(wcur).b();
                    k += 1;
                }
                let wn = self.m.p.expr(wcur);
                if k > 0
                    && wn.tag() != TAG_LAM
                    && (wn.tag() == TAG_BVAR
                        || (wn.tag() == TAG_PROJ && self.m.p.expr(wn.b()).tag() == TAG_BVAR))
                {
                    return None;
                }
                let mut arg_regs = Vec::with_capacity(margs.len());
                for &ae in &margs {
                    arg_regs.push(self.compile_val_expr(
                        ae,
                        menv,
                        block_ops,
                        base_reg,
                        depth - 1,
                    )?);
                }
                let (st, ln) = self.push_reg_args(&arg_regs)?;
                return Some(TemplateTail::SwitchCallConst {
                    switch_id,
                    name,
                    args_start: st,
                    args_len: ln,
                });
            }
            if hn.tag() == TAG_BVAR {
                if let Some(CompileBinding::Reg(fn_reg)) = self.resolve_bvar(ch_env, hn.b()) {
                    let mut arg_regs = Vec::with_capacity(margs.len());
                    for &ae in &margs {
                        arg_regs.push(self.compile_val_expr(
                            ae,
                            menv,
                            block_ops,
                            base_reg,
                            depth - 1,
                        )?);
                    }
                    let (st, ln) = self.push_reg_args(&arg_regs)?;
                    return Some(TemplateTail::SwitchCallReg {
                        switch_id,
                        fn_reg,
                        args_start: st,
                        args_len: ln,
                    });
                }
            }
            None
        })();
        if res.is_none() {
            block_ops.truncate(saved_ops);
            self.reg_args.truncate(saved_args);
        }
        res
    }

    /// Structurally verify that `e` reduces to canonical `Nat` `0` without trusting any
    /// wrapper names (handles `0`, `Nat.zero`, and `OfNat.ofNat _ 0 (instOfNatNat 0)`).
    fn is_verified_nat_zero_expr(&mut self, e: E, fuel: u8) -> Option<bool> {
        if fuel == 0 {
            return Some(false);
        }
        let n = self.m.p.expr(e);
        match n.tag() {
            TAG_NAT => Some(n.a() == NAT_INLINE_U32 && n.b() == 0),
            TAG_CONST => {
                if n.a() == self.m.prim.zero && self.m.can_nat {
                    self.lookup_decl_ix(n.a())?;
                    return Some(true);
                }
                Some(false)
            }
            TAG_APP => {
                let (head, args) = self.peel_app_spine(e)?;
                let hn = self.m.p.expr(head);
                if hn.tag() != TAG_CONST {
                    return Some(false);
                }
                let hname = hn.a();
                let ix = self.lookup_decl_ix(hname)?;
                let DeclKind::Def { rhs, .. } = self.m.p.decls[ix as usize].kind else {
                    return Some(false);
                };
                // Case 1: `proj_wrapper = λ a_0..a_{k-1} => Proj(S, idx, a_m)` (e.g. `OfNat.ofNat`)
                let mut cur = rhs;
                let mut k = 0usize;
                while k < args.len() {
                    let ln = self.m.p.expr(cur);
                    if ln.tag() != TAG_LAM {
                        break;
                    }
                    cur = ln.b();
                    k += 1;
                }
                if k == args.len() && self.m.p.expr(cur).tag() == TAG_PROJ {
                    let pn = self.m.p.expr(cur);
                    let (struct_name, proj_idx) = self.m.p.projs[pn.a() as usize];
                    let inner = self.m.p.expr(pn.b());
                    if inner.tag() == TAG_BVAR && (inner.b() as usize) < k {
                        let s_arg = args[k - 1 - (inner.b() as usize)];
                        let s_ix = self.lookup_decl_ix(struct_name)?;
                        let DeclKind::Ind(s_ii) = self.m.p.decls[s_ix as usize].kind else {
                            return Some(false);
                        };
                        let s_ind = &self.m.p.inds[s_ii as usize];
                        if s_ind.ctors.len() != 1 {
                            return Some(false);
                        }
                        let s_ctor = s_ind.ctors[0];
                        let s_ctor_ix = self.lookup_decl_ix(s_ctor)?;
                        let DeclKind::Ctor(ci) = self.m.p.decls[s_ctor_ix as usize].kind else {
                            return Some(false);
                        };
                        let ctor = self.m.p.ctors[ci as usize];
                        if (proj_idx as usize) >= (ctor.fields as usize) {
                            return Some(false);
                        }
                        // Unwrap `s_arg` (either direct `s_ctor` app or `Def` returning `s_ctor`).
                        let (sh, sargs) = self.peel_app_spine(s_arg)?;
                        let shn = self.m.p.expr(sh);
                        if shn.tag() != TAG_CONST {
                            return Some(false);
                        }
                        let field_pos = (ctor.params + proj_idx) as usize;
                        if shn.a() == s_ctor && sargs.len() == (ctor.params + ctor.fields) as usize
                        {
                            return self.is_verified_nat_zero_expr(sargs[field_pos], fuel - 1);
                        }
                        let sh_ix = self.lookup_decl_ix(shn.a())?;
                        if let DeclKind::Def { rhs: inst_rhs, .. } =
                            self.m.p.decls[sh_ix as usize].kind
                        {
                            let mut icur = inst_rhs;
                            let mut ik = 0usize;
                            while ik < sargs.len() {
                                let ln = self.m.p.expr(icur);
                                if ln.tag() != TAG_LAM {
                                    break;
                                }
                                icur = ln.b();
                                ik += 1;
                            }
                            if ik == sargs.len() {
                                let (ch, cargs) = self.peel_app_spine(icur)?;
                                let chn = self.m.p.expr(ch);
                                if chn.tag() == TAG_CONST
                                    && chn.a() == s_ctor
                                    && cargs.len() == (ctor.params + ctor.fields) as usize
                                {
                                    let fv = cargs[field_pos];
                                    let fvn = self.m.p.expr(fv);
                                    if fvn.tag() == TAG_BVAR && (fvn.b() as usize) < ik {
                                        return self.is_verified_nat_zero_expr(
                                            sargs[ik - 1 - (fvn.b() as usize)],
                                            fuel - 1,
                                        );
                                    }
                                    if (self.m.p.uses(fv) & (BVAR_MASK | HIGH_USE)) == 0 {
                                        return self.is_verified_nat_zero_expr(fv, fuel - 1);
                                    }
                                }
                            }
                        }
                    }
                }
                Some(false)
            }
            _ => Some(false),
        }
    }

    fn peel_app_spine(&self, mut e: E) -> Option<(E, Vec<E>)> {
        let mut spine = Vec::new();
        while self.m.p.expr(e).tag() == TAG_APP {
            if spine.len() >= 32 {
                return None;
            }
            let n = self.m.p.expr(e);
            spine.push(n.b());
            e = n.a();
        }
        spine.reverse();
        Some((e, spine))
    }

    /// Structurally extract `(minor_pos_in_rec_spine, rec_fields)` from a non-indexed
    /// `RecRuleEntry::rhs`, generalizing `detect_rec_rule_shape` to any number `>= 0` of
    /// recursive fields (e.g. `Nat.succ` (1), `List.cons` (1), `Expr.add` (2)).
    fn extract_rec_rule_brec_shape(
        &self,
        rec: &crate::source::RecEntry,
        rule: &crate::source::RecRuleEntry,
    ) -> Option<(usize, Vec<u16>)> {
        let keep = (rec.params as usize)
            .checked_add(rec.motives as usize)?
            .checked_add(rec.minors as usize)?;
        let nf = rule.fields as usize;
        let total_lams = keep.checked_add(nf)?;
        let mut cur = rule.rhs;
        for _ in 0..total_lams {
            let n = self.m.p.expr(cur);
            if n.tag() != TAG_LAM {
                return None;
            }
            cur = n.b();
        }
        if self.m.p.expr(cur).tag() == TAG_LAM {
            return None;
        }
        let (head, args) = self.peel_app_spine(cur)?;
        let hn = self.m.p.expr(head);
        if hn.tag() != TAG_BVAR {
            return None;
        }
        let mb = hn.b() as usize;
        if mb < nf || mb >= total_lams {
            return None;
        }
        let minor_pos = total_lams - 1 - mb;
        let minor_start = (rec.params + rec.motives) as usize;
        if minor_pos < minor_start || minor_pos >= keep {
            return None;
        }
        if args.len() < nf {
            return None;
        }
        for (k, &arg_e) in args[..nf].iter().enumerate() {
            let an = self.m.p.expr(arg_e);
            if an.tag() != TAG_BVAR || an.b() as usize != nf - 1 - k {
                return None;
            }
        }
        let mut rec_fields = Vec::with_capacity(args.len() - nf);
        for &ih_e in &args[nf..] {
            let (ih_head, ih_args) = self.peel_app_spine(ih_e)?;
            let ihn = self.m.p.expr(ih_head);
            if ihn.tag() != TAG_CONST || ihn.a() != rec.name || ih_args.len() != keep + 1 {
                return None;
            }
            for (p, &pa) in ih_args[..keep].iter().enumerate() {
                let pan = self.m.p.expr(pa);
                if pan.tag() != TAG_BVAR || pan.b() as usize != total_lams - 1 - p {
                    return None;
                }
            }
            let fan = self.m.p.expr(ih_args[keep]);
            if fan.tag() != TAG_BVAR || (fan.b() as usize) >= nf {
                return None;
            }
            rec_fields.push((nf - 1 - fan.b() as usize) as u16);
        }
        Some((minor_pos, rec_fields))
    }

    fn parse_brec_below_node(
        &mut self,
        e: E,
        pprod_mk: Name,
        nr: usize,
        rec_fields: &[u16],
        depth: u8,
    ) -> Option<u16> {
        if depth == 0 {
            return None;
        }
        let (head, args) = self.peel_app_spine(e)?;
        let hn = self.m.p.expr(head);
        match hn.tag() {
            TAG_BVAR if args.is_empty() => {
                let b = hn.b() as usize;
                if b < nr {
                    self.alloc_brec_node(BrecNode::GoRec(rec_fields[nr - 1 - b]))
                } else {
                    None
                }
            }
            TAG_CONST => {
                let c = hn.a();
                if c == pprod_mk && args.len() == 4 {
                    let l =
                        self.parse_brec_below_node(args[2], pprod_mk, nr, rec_fields, depth - 1)?;
                    let r =
                        self.parse_brec_below_node(args[3], pprod_mk, nr, rec_fields, depth - 1)?;
                    return self.alloc_brec_node(BrecNode::Pair(l, r));
                }
                let ix = self.lookup_decl_ix(c)?;
                if let DeclKind::Ctor(ci) = self.m.p.decls[ix as usize].kind {
                    let ctor = self.m.p.ctors[ci as usize];
                    if ctor.fields == 0 && args.len() == ctor.params as usize {
                        return self.alloc_brec_node(BrecNode::Unit(c));
                    }
                }
                None
            }
            _ => None,
        }
    }

    fn remap_brec_node_regs(&mut self, nid: u16, field_dst_reg: u16) -> Option<u16> {
        match self.brec_nodes[nid as usize] {
            BrecNode::Unit(_) => Some(nid),
            BrecNode::GoRec(rf) => self.alloc_brec_node(BrecNode::GoRec(field_dst_reg + rf)),
            BrecNode::Pair(l, r) => {
                let nl = self.remap_brec_node_regs(l, field_dst_reg)?;
                let nr = self.remap_brec_node_regs(r, field_dst_reg)?;
                self.alloc_brec_node(BrecNode::Pair(nl, nr))
            }
        }
    }

    /// True iff `root` has any definitionally-relevant (non-`PropProof`) free `BVar` in
    /// `forbidden_mask`.
    ///
    /// Soundness invariant (#597): recursive template fusion (`try_compile_self_rec`,
    /// `try_compile_brec_on`, `try_compile_inner_self_rec_arm`) rewrites recursive calls to
    /// re-enter `self.root_name` with updated `major_param` / `extra_param_slots`, which is
    /// only definitionally sound when prefix arguments are invariant up to Lean 4 definitional
    /// equality. Only strictly `Prop`-valued theorem proofs (`ErasedKind::PropProof`) may be
    /// skipped by proof irrelevance; non-`Prop` compute-erased terms (`TAG_PI`, `TAG_LAM`
    /// binder domains, `Opaque`, `Axiom`) MUST still be traversed so distinct calls never alias
    /// the same `Cid` in `answers` / `same_endpoint`.
    fn expr_uses_params_runtime(&mut self, root: E, forbidden_mask: u32) -> Option<bool> {
        if (self.m.p.uses(root) & (forbidden_mask | HIGH_USE)) == 0 {
            return Some(false);
        }
        let mut stack: Vec<(E, u32)> = Vec::with_capacity(32);
        stack.push((root, 0));
        let mut visited = 0usize;
        while let Some((e, depth)) = stack.pop() {
            visited += 1;
            if visited > 512 {
                return None;
            }
            let n = self.m.p.expr(e);
            match n.tag() {
                TAG_SORT | TAG_NAT | TAG_STR | TAG_BYTES | TAG_CONST => {}
                TAG_BVAR => {
                    let b = n.b();
                    if b >= depth {
                        let outer = b - depth;
                        if outer < 32 && (forbidden_mask & (1u32 << outer)) != 0 {
                            return Some(true);
                        }
                    }
                }
                TAG_PI => {
                    stack.push((n.a(), depth));
                    stack.push((n.b(), depth + 1));
                }
                TAG_APP => {
                    if self.classify_erased(e)? == ErasedKind::PropProof {
                        continue;
                    }
                    stack.push((n.a(), depth));
                    stack.push((n.b(), depth));
                }
                TAG_PROJ => stack.push((n.b(), depth)),
                TAG_LAM => {
                    stack.push((n.a(), depth));
                    stack.push((n.b(), depth + 1));
                }
                TAG_LET => {
                    let (_, val_e) = self.m.p.lets[n.a() as usize];
                    if (self.m.p.uses(n.b()) & 1) != 0 {
                        stack.push((val_e, depth));
                    }
                    stack.push((n.b(), depth + 1));
                }
                _ => return None,
            }
        }
        Some(false)
    }

    /// Structurally verify and fuse a top-level `T.brecOn` call directly into `SwitchRec`
    /// with compile-time `KnownCtor` + `BrecBelow` elimination (zero hardcoded names).
    fn try_compile_brec_on(
        &mut self,
        brec_name: Name,
        brec_rhs: E,
        spine: &[E],
        base_reg: u16,
        block_ops: &mut Vec<TemplateOp>,
        depth: u8,
    ) -> Option<u32> {
        if brec_name == self.root_name || self.root_name > ID_MASK || self.root_arity > 24 {
            return None;
        }
        // Snapshot all compiler state so any bailout restores cleanly.
        let saved_ops_len = block_ops.len();
        let saved_blocks = self.blocks.len();
        let saved_store_ops = self.ops.len();
        let saved_switches = self.switches.len();
        let saved_arms = self.arms.len();
        let saved_reg_args = self.reg_args.len();
        let saved_envs = self.envs.len();
        let saved_brec_nodes = self.brec_nodes.len();
        let saved_need_nat = self.need_can_nat;
        let saved_need_bool = self.need_can_bool;
        let saved_need_str = self.need_string_canonical;
        let saved_need_ba = self.need_byte_array_valid;

        let compiled = (|| -> Option<u32> {
            // 1. Verify `T.brecOn = λ p_0..p_{np-1} motive major F => Proj(PProd, 0, go p.. motive major F)`.
            let mut cur = brec_rhs;
            let mut brec_k = 0usize;
            while brec_k < 16 {
                let n = self.m.p.expr(cur);
                if n.tag() != TAG_LAM {
                    break;
                }
                cur = n.b();
                brec_k += 1;
            }
            if brec_k < 3 || self.m.p.expr(cur).tag() == TAG_LAM || spine.len() < brec_k {
                return None;
            }
            let proj_node = self.m.p.expr(cur);
            if proj_node.tag() != TAG_PROJ {
                return None;
            }
            let (pprod_name, proj_idx) = self.m.p.projs[proj_node.a() as usize];
            if proj_idx != 0 {
                return None;
            }
            // Structurally verify `PProd` is a 1-ctor 2-param 2-field non-indexed structure.
            let pprod_ix = self.lookup_decl_ix(pprod_name)?;
            let DeclKind::Ind(pprod_ii) = self.m.p.decls[pprod_ix as usize].kind else {
                return None;
            };
            let pprod_ind = &self.m.p.inds[pprod_ii as usize];
            if pprod_ind.params != 2 || pprod_ind.indices != 0 || pprod_ind.ctors.len() != 1 {
                return None;
            }
            let pprod_mk = pprod_ind.ctors[0];
            let pprod_mk_ix = self.lookup_decl_ix(pprod_mk)?;
            let DeclKind::Ctor(pmk_ci) = self.m.p.decls[pprod_mk_ix as usize].kind else {
                return None;
            };
            let pmk_ctor = self.m.p.ctors[pmk_ci as usize];
            if pmk_ctor.induct != pprod_name || pmk_ctor.params != 2 || pmk_ctor.fields != 2 {
                return None;
            }

            let (go_head, go_call_args) = self.peel_app_spine(proj_node.b())?;
            let go_hn = self.m.p.expr(go_head);
            if go_hn.tag() != TAG_CONST || go_call_args.len() != brec_k {
                return None;
            }
            for (j, &ga) in go_call_args.iter().enumerate() {
                let gan = self.m.p.expr(ga);
                if gan.tag() != TAG_BVAR || gan.b() as usize != brec_k - 1 - j {
                    return None;
                }
            }
            let go_name = go_hn.a();
            if go_name == brec_name || go_name == self.root_name {
                return None;
            }
            let go_ix = self.lookup_decl_ix(go_name)?;
            let DeclKind::Def { rhs: go_rhs, .. } = self.m.p.decls[go_ix as usize].kind else {
                return None;
            };

            // 2. Verify `T.brecOn.go = λ^brec_k => T.rec p.. motive_below minor_0.. minor_{m-1} major`.
            let mut gcur = go_rhs;
            for _ in 0..brec_k {
                let n = self.m.p.expr(gcur);
                if n.tag() != TAG_LAM {
                    return None;
                }
                gcur = n.b();
            }
            if self.m.p.expr(gcur).tag() == TAG_LAM {
                return None;
            }
            let (rec_head, rec_args) = self.peel_app_spine(gcur)?;
            let rec_hn = self.m.p.expr(rec_head);
            if rec_hn.tag() != TAG_CONST {
                return None;
            }
            let rec_name = rec_hn.a();
            let rec_ix = self.lookup_decl_ix(rec_name)?;
            let DeclKind::Rec(ri) = self.m.p.decls[rec_ix as usize].kind else {
                return None;
            };
            let (np, rec_major_pos, rule_specs) = {
                let rec = &self.m.p.recs[ri as usize];
                if rec.k
                    || rec.indices != 0
                    || rec.motives != 1
                    || rec.rules.is_empty()
                    || rec.rules.len() > 16
                {
                    return None;
                }
                let np = rec.params as usize;
                let rec_major_pos = rec.checked_major()?;
                if brec_k != np + 3 || rec_args.len() != rec_major_pos + 1 {
                    return None;
                }
                let mut specs = Vec::with_capacity(rec.rules.len());
                for rule in &rec.rules {
                    let (minor_pos, rec_fields) = self.extract_rec_rule_brec_shape(rec, rule)?;
                    specs.push((rule.ctor, rule.fields, minor_pos, rec_fields));
                }
                (np, rec_major_pos, specs)
            };
            // Verify pass-through params `0..np` and `major` (`BVar(1)`) in `T.brecOn.go`.
            for (j, &pa) in rec_args[..np].iter().enumerate() {
                let pan = self.m.p.expr(pa);
                if pan.tag() != TAG_BVAR || pan.b() as usize != brec_k - 1 - j {
                    return None;
                }
            }
            let gmajor = self.m.p.expr(rec_args[rec_major_pos]);
            if gmajor.tag() != TAG_BVAR || gmajor.b() != 1 {
                return None;
            }

            // 3. Verify every rule minor in `T.brecOn.go` builds `PProd.mk _ _ (F (C p.. x..) below) below`.
            let mut parsed_arms: Vec<(Name, u16, u16)> = Vec::with_capacity(rule_specs.len());
            for (ctor, fields_u32, minor_pos, rec_fields) in rule_specs {
                self.lookup_decl_ix(ctor)?;
                if ctor == self.m.prim.zero || ctor == self.m.prim.succ {
                    if !self.m.can_nat {
                        return None;
                    }
                    self.need_can_nat = true;
                }
                let nf = usize::try_from(fields_u32).ok()?;
                let nr = rec_fields.len();
                let mut mcur = rec_args[minor_pos];
                for _ in 0..(nf + nr) {
                    let ln = self.m.p.expr(mcur);
                    if ln.tag() != TAG_LAM {
                        return None;
                    }
                    mcur = ln.b();
                }
                let (pm_head, pm_args) = self.peel_app_spine(mcur)?;
                let pm_hn = self.m.p.expr(pm_head);
                if pm_hn.tag() != TAG_CONST || pm_hn.a() != pprod_mk || pm_args.len() != 4 {
                    return None;
                }
                // `fst = F (C p_0..p_{np-1} x_0..x_{nf-1}) below_e`
                let (f_head, f_args) = self.peel_app_spine(pm_args[2])?;
                let f_hn = self.m.p.expr(f_head);
                if f_hn.tag() != TAG_BVAR || f_hn.b() as usize != nf + nr || f_args.len() != 2 {
                    return None;
                }
                // Verify `f_args[0]` is `C p_0..p_{np-1} x_0..x_{nf-1}`.
                let (c_head, c_args) = self.peel_app_spine(f_args[0])?;
                let c_hn = self.m.p.expr(c_head);
                if c_hn.tag() != TAG_CONST || c_hn.a() != ctor || c_args.len() != np + nf {
                    return None;
                }
                for (p, &pa) in c_args[..np].iter().enumerate() {
                    let pan = self.m.p.expr(pa);
                    if pan.tag() != TAG_BVAR || pan.b() as usize != (brec_k - 1 - p) + nf + nr {
                        return None;
                    }
                }
                for (k, &fa) in c_args[np..].iter().enumerate() {
                    let fan = self.m.p.expr(fa);
                    if fan.tag() != TAG_BVAR || fan.b() as usize != nr + (nf - 1 - k) {
                        return None;
                    }
                }
                let below_nid =
                    self.parse_brec_below_node(f_args[1], pprod_mk, nr, &rec_fields, 16)?;
                parsed_arms.push((ctor, u16::try_from(nf).ok()?, below_nid));
            }

            // 4. Verify `root_name` parameter mapping (`major_param` + distinct `extra_param_slots`)
            //    and confirm runtime-reachable `F` never references `major_param` or `extra_param_slots`.
            let major_pos_in_brec = np + 1;
            let f_pos_in_brec = np + 2;
            let major_node = self.m.p.expr(spine[major_pos_in_brec]);
            if major_node.tag() != TAG_BVAR {
                return None;
            }
            let CompileBinding::Reg(major_param) = self.resolve_bvar(0, major_node.b())? else {
                return None;
            };
            if major_param >= self.root_arity {
                return None;
            }
            let mut used_param_bits = 1u32 << major_param;
            let mut forbidden_bvar_mask = 1u32 << (self.root_arity - 1 - major_param);
            let mut extra_param_slots = Vec::with_capacity(spine.len() - brec_k);
            let mut arm_extra_bindings = Vec::with_capacity(spine.len() - brec_k);
            for &ae in &spine[brec_k..] {
                let an = self.m.p.expr(ae);
                if an.tag() != TAG_BVAR {
                    return None;
                }
                let CompileBinding::Reg(slot) = self.resolve_bvar(0, an.b())? else {
                    return None;
                };
                if slot >= self.root_arity || (used_param_bits & (1u32 << slot)) != 0 {
                    return None;
                }
                used_param_bits |= 1u32 << slot;
                forbidden_bvar_mask |= 1u32 << (self.root_arity - 1 - slot);
                extra_param_slots.push(slot);
                arm_extra_bindings.push(CompileBinding::Reg(slot));
            }

            for &se in &spine[..=np] {
                if self.expr_uses_params_runtime(se, forbidden_bvar_mask)? {
                    return None;
                }
            }
            let f_expr = spine[f_pos_in_brec];
            if self.expr_uses_params_runtime(f_expr, forbidden_bvar_mask)? {
                return None;
            }

            // 5. Inspect `F` (either inline `TAG_LAM` `λ x below => body`, or `Def` `f_name prefix...`).
            enum StepFn {
                InlineLam {
                    body: E,
                    x_used: bool,
                    below_used: bool,
                },
                DefFn {
                    body: E,
                    prefix_bindings: Vec<CompileBinding>,
                    x_used: bool,
                    below_used: bool,
                },
            }
            let step_fn = if self.m.p.expr(f_expr).tag() == TAG_LAM {
                let l1 = self.m.p.expr(f_expr);
                let l2 = self.m.p.expr(l1.b());
                if l2.tag() != TAG_LAM {
                    return None;
                }
                let body = l2.b();
                let below_used = (self.m.p.uses(body) & 1) != 0;
                let x_used = (self.m.p.uses(l1.b()) & 1) != 0;
                StepFn::InlineLam {
                    body,
                    x_used,
                    below_used,
                }
            } else {
                let (fh, f_prefix) = self.peel_app_spine(f_expr)?;
                let fhn = self.m.p.expr(fh);
                if fhn.tag() != TAG_CONST {
                    return None;
                }
                let f_name = fhn.a();
                if f_name == self.root_name {
                    return None;
                }
                let f_ix = self.lookup_decl_ix(f_name)?;
                let DeclKind::Def { rhs: f_rhs, .. } = self.m.p.decls[f_ix as usize].kind else {
                    return None;
                };
                let mut fcur = f_rhs;
                let mut prefix_bodies = Vec::with_capacity(f_prefix.len());
                for _ in 0..f_prefix.len() {
                    let ln = self.m.p.expr(fcur);
                    if ln.tag() != TAG_LAM {
                        return None;
                    }
                    fcur = ln.b();
                    prefix_bodies.push(fcur);
                }
                let l1 = self.m.p.expr(fcur);
                if l1.tag() != TAG_LAM {
                    return None;
                }
                let l2 = self.m.p.expr(l1.b());
                if l2.tag() != TAG_LAM {
                    return None;
                }
                let body = l2.b();
                let below_used = (self.m.p.uses(body) & 1) != 0;
                let x_used = (self.m.p.uses(l1.b()) & 1) != 0;
                let mut prefix_bindings = Vec::with_capacity(f_prefix.len());
                for (k, &pe) in f_prefix.iter().enumerate() {
                    if (self.m.p.uses(prefix_bodies[k]) & 1) == 0 {
                        prefix_bindings.push(CompileBinding::Unused);
                    } else {
                        let r = self.compile_val_expr(pe, 0, block_ops, base_reg, depth - 1)?;
                        prefix_bindings.push(CompileBinding::Reg(r));
                    }
                }
                StepFn::DefFn {
                    body,
                    prefix_bindings,
                    x_used,
                    below_used,
                }
            };

            // 6. Activate `brec_ctx` and compile each constructor arm directly into `SwitchRec`.
            self.brec_ctx = Some(BrecRootCtx {
                pprod_name,
                base_arity: self.root_arity,
                major_param,
                extra_param_slots,
            });
            let pre_reg_limit = base_reg + u16::try_from(block_ops.len()).ok()?;
            let arms_block_start = self.blocks.len();
            let mut built_arms = Vec::with_capacity(parsed_arms.len());

            for &(ctor, nf, below_nid) in &parsed_arms {
                if (pre_reg_limit as usize) + (nf as usize) >= MAX_TCO_REGS {
                    return None;
                }
                let field_dst_reg = pre_reg_limit;
                let arm_base_reg = pre_reg_limit + nf;
                let arm_below_nid = self.remap_brec_node_regs(below_nid, field_dst_reg)?;
                let x_bind = CompileBinding::KnownCtor {
                    ctor,
                    field_dst_reg,
                    n_fields: nf,
                };
                let below_bind = CompileBinding::BrecBelow(arm_below_nid);
                let (arm_body, arm_env) = match &step_fn {
                    StepFn::InlineLam {
                        body,
                        x_used,
                        below_used,
                    } => {
                        let xb = if *x_used {
                            x_bind
                        } else {
                            CompileBinding::Unused
                        };
                        let bb = if *below_used {
                            below_bind
                        } else {
                            CompileBinding::Unused
                        };
                        (*body, self.push_env(0, &[xb, bb])?)
                    }
                    StepFn::DefFn {
                        body,
                        prefix_bindings,
                        x_used,
                        below_used,
                    } => {
                        let mut env_vec = Vec::with_capacity(prefix_bindings.len() + 2);
                        env_vec.extend_from_slice(prefix_bindings);
                        env_vec.push(if *x_used {
                            x_bind
                        } else {
                            CompileBinding::Unused
                        });
                        env_vec.push(if *below_used {
                            below_bind
                        } else {
                            CompileBinding::Unused
                        });
                        (*body, self.push_fresh_env(env_vec)?)
                    }
                };
                let arm_block = self.compile_tail_block(
                    arm_body,
                    arm_env,
                    arm_base_reg,
                    &arm_extra_bindings,
                    depth - 1,
                    1,
                )?;
                built_arms.push(SwitchArm {
                    ctor,
                    fields: nf,
                    field_dst_reg,
                    block: arm_block,
                });
            }

            let used_mask = self.collect_live_regs_mask(arms_block_start, pre_reg_limit);
            let mut cap_regs = Vec::with_capacity(used_mask.count_ones() as usize);
            let mut m = used_mask;
            while m != 0 {
                let r = m.trailing_zeros() as u16;
                cap_regs.push(r);
                m &= m - 1;
            }
            let (cap_start, cap_len) = self.push_reg_args(&cap_regs)?;
            let arms_start = u32::try_from(self.arms.len()).ok()?;
            let arms_len = u16::try_from(built_arms.len()).ok()?;
            self.arms.extend(built_arms);
            let sw_id = u32::try_from(self.switches.len()).ok()?;
            self.switches.push(TemplateSwitch {
                major_reg: major_param,
                cap_start,
                cap_len,
                arms_start,
                arms_len,
            });
            self.finalize_block(
                base_reg,
                std::mem::take(block_ops),
                TemplateTail::SwitchRec(sw_id),
            )
        })();

        self.brec_ctx = None;
        if compiled.is_none() {
            block_ops.truncate(saved_ops_len);
            self.blocks.truncate(saved_blocks);
            self.ops.truncate(saved_store_ops);
            self.switches.truncate(saved_switches);
            self.arms.truncate(saved_arms);
            self.reg_args.truncate(saved_reg_args);
            self.envs.truncate(saved_envs);
            self.brec_nodes.truncate(saved_brec_nodes);
            self.need_can_nat = saved_need_nat;
            self.need_can_bool = saved_need_bool;
            self.need_string_canonical = saved_need_str;
            self.need_byte_array_valid = saved_need_ba;
        }
        compiled
    }

    /// Structurally fuse a top-level self-recursive `T.rec` definition (`Mon.degree_k`,
    /// `Mon.revlex_k`, `Poly.combine_k`, `Expr.toPoly_k`, `List.length`, ...) into direct
    /// `SwitchRec` + self-call `BrecRecCall` (with optional eta-minor arity promotion when
    /// every minor takes extra trailing lambdas like `λ m₂ => ...` / `λ p₂ => ...`).
    fn try_compile_self_rec(&mut self, body: E, orig_arity: usize, depth: u8) -> Option<u32> {
        if self.root_name == u32::MAX || self.root_name > ID_MASK || orig_arity > 24 {
            return None;
        }
        let (head, spine) = self.peel_app_spine(body)?;
        let hn = self.m.p.expr(head);
        if hn.tag() != TAG_CONST {
            return None;
        }
        let rec_name = hn.a();
        let rec_ix = self.lookup_decl_ix(rec_name)?;
        let DeclKind::Rec(ri) = self.m.p.decls[rec_ix as usize].kind else {
            return None;
        };
        // Do not lower iterated self-composition `Nat.rec motive z (λ _ ih a => ih^k a) n`
        // into an exponential recursive template; let `Machine::reduce_rec` fold `k^n` in O(1).
        if rec_name == self.m.prim.nat_rec && self.m.can_nat && spine.len() >= 4 {
            let s0 = self.m.p.expr(spine[2]);
            if s0.tag() == TAG_LAM {
                let s1 = self.m.p.expr(s0.b());
                if s1.tag() == TAG_LAM {
                    let s2 = self.m.p.expr(s1.b());
                    if s2.tag() == TAG_LAM {
                        let mut cur = s2.b();
                        let mut k = 0u32;
                        while k < 8 {
                            let cn = self.m.p.expr(cur);
                            if cn.tag() != TAG_APP {
                                break;
                            }
                            let fn_n = self.m.p.expr(cn.a());
                            if fn_n.tag() != TAG_BVAR || fn_n.b() != 1 {
                                k = 0;
                                break;
                            }
                            k += 1;
                            cur = cn.b();
                        }
                        let end_n = self.m.p.expr(cur);
                        if k >= 2 && end_n.tag() == TAG_BVAR && end_n.b() == 0 {
                            return None;
                        }
                    }
                }
            }
        }

        let saved_blocks = self.blocks.len();
        let saved_store_ops = self.ops.len();
        let saved_switches = self.switches.len();
        let saved_arms = self.arms.len();
        let saved_reg_args = self.reg_args.len();
        let saved_envs = self.envs.len();
        let saved_root_arity = self.root_arity;
        let saved_need_nat = self.need_can_nat;
        let saved_need_bool = self.need_can_bool;
        let saved_need_str = self.need_string_canonical;
        let saved_need_ba = self.need_byte_array_valid;

        let compiled = (|| -> Option<u32> {
            let (keep, major_pos, rule_specs) = {
                let rec = &self.m.p.recs[ri as usize];
                if rec.k || rec.indices != 0 || rec.rules.is_empty() || rec.rules.len() > 16 {
                    return None;
                }
                let keep = (rec.params as usize)
                    .checked_add(rec.motives as usize)?
                    .checked_add(rec.minors as usize)?;
                let major_pos = rec.checked_major()?;
                if spine.len() <= major_pos {
                    return None;
                }
                let mut specs = Vec::with_capacity(rec.rules.len());
                let mut any_rec = false;
                for rule in &rec.rules {
                    let (minor_pos, rec_fields) = self.extract_rec_rule_brec_shape(rec, rule)?;
                    if !rec_fields.is_empty() {
                        any_rec = true;
                    }
                    specs.push((rule.ctor, rule.fields, minor_pos, rec_fields));
                }
                if !any_rec {
                    return None;
                }
                (keep, major_pos, specs)
            };

            let major_node = self.m.p.expr(spine[major_pos]);
            if major_node.tag() != TAG_BVAR {
                return None;
            }
            let CompileBinding::Reg(major_param) = self.resolve_bvar(0, major_node.b())? else {
                return None;
            };
            if (major_param as usize) >= orig_arity {
                return None;
            }

            let mut used_param_bits = 1u32 << major_param;
            let mut forbidden_bvar_mask = 1u32 << (orig_arity as u16 - 1 - major_param);
            let mut extra_param_slots = Vec::with_capacity(spine.len() - major_pos - 1);
            let mut arm_extra_bindings = Vec::with_capacity(spine.len() - major_pos - 1);
            for &ae in &spine[major_pos + 1..] {
                let an = self.m.p.expr(ae);
                if an.tag() != TAG_BVAR {
                    return None;
                }
                let CompileBinding::Reg(slot) = self.resolve_bvar(0, an.b())? else {
                    return None;
                };
                if (slot as usize) >= orig_arity || (used_param_bits & (1u32 << slot)) != 0 {
                    return None;
                }
                used_param_bits |= 1u32 << slot;
                forbidden_bvar_mask |= 1u32 << (orig_arity as u16 - 1 - slot);
                extra_param_slots.push(slot);
                arm_extra_bindings.push(CompileBinding::Reg(slot));
            }
            // Every prefix argument (params, motives, minors) must be invariant in `major_param`
            // and trailing `extra_param_slots` so `Rec spine[..keep] sub` equals `root_name ...`.
            for &se in &spine[..keep] {
                if self.expr_uses_params_runtime(se, forbidden_bvar_mask)? {
                    return None;
                }
            }

            // Detect eta-minor extra lambdas (`λ m₂ => ...` in `Mon.revlex_k` / `Poly.combine_k`)
            // when `T.rec` has no trailing args (`spine.len() == major_pos + 1`).
            let mut eta_extra = if spine.len() == major_pos + 1 {
                (24 - orig_arity).min(4)
            } else {
                0
            };
            let mut parsed_arms: Vec<(Name, u16, E, Vec<u16>)> =
                Vec::with_capacity(rule_specs.len());
            for (ctor, fields_u32, minor_pos, rec_fields) in rule_specs {
                self.lookup_decl_ix(ctor)?;
                if ctor == self.m.prim.zero || ctor == self.m.prim.succ {
                    if !self.m.can_nat {
                        return None;
                    }
                    self.need_can_nat = true;
                }
                let nf = usize::try_from(fields_u32).ok()?;
                let nr = rec_fields.len();
                let mut cur = spine[minor_pos];
                for _ in 0..(nf + nr) {
                    let ln = self.m.p.expr(cur);
                    if ln.tag() != TAG_LAM {
                        return None;
                    }
                    cur = ln.b();
                }
                if eta_extra > 0 {
                    let mut extra_lams = 0usize;
                    let mut probe = cur;
                    while extra_lams < eta_extra && self.m.p.expr(probe).tag() == TAG_LAM {
                        probe = self.m.p.expr(probe).b();
                        extra_lams += 1;
                    }
                    eta_extra = eta_extra.min(extra_lams);
                }
                parsed_arms.push((ctor, u16::try_from(nf).ok()?, cur, rec_fields));
            }

            let total_arity = orig_arity + eta_extra;
            self.root_arity = total_arity as u16;
            for r in orig_arity..total_arity {
                arm_extra_bindings.push(CompileBinding::Reg(r as u16));
            }

            self.brec_ctx = Some(BrecRootCtx {
                pprod_name: 0,
                base_arity: orig_arity as u16,
                major_param,
                extra_param_slots,
            });

            let pre_reg_limit = total_arity as u16;
            let arms_block_start = self.blocks.len();
            let mut built_arms = Vec::with_capacity(parsed_arms.len());

            for (ctor, nf, minor_body, rec_fields) in parsed_arms {
                if (pre_reg_limit as usize) + (nf as usize) >= MAX_TCO_REGS {
                    return None;
                }
                let field_dst_reg = pre_reg_limit;
                let arm_base_reg = pre_reg_limit + nf;
                let nr = rec_fields.len();
                let mut fbind = Vec::with_capacity((nf as usize) + nr);
                for k in 0..nf {
                    fbind.push(CompileBinding::Reg(field_dst_reg + k));
                }
                for &rf in &rec_fields {
                    if rf >= nf {
                        return None;
                    }
                    fbind.push(CompileBinding::BrecRecCall(field_dst_reg + rf));
                }
                let arm_env = self.push_env(0, &fbind)?;
                let arm_block = if eta_extra == 1 && spine.len() == major_pos + 1 {
                    self.try_compile_inner_self_rec_arm(
                        minor_body,
                        arm_env,
                        arm_base_reg,
                        orig_arity as u16,
                        depth - 1,
                    )
                    .or_else(|| {
                        self.compile_tail_block(
                            minor_body,
                            arm_env,
                            arm_base_reg,
                            &arm_extra_bindings,
                            depth - 1,
                            1,
                        )
                    })?
                } else {
                    self.compile_tail_block(
                        minor_body,
                        arm_env,
                        arm_base_reg,
                        &arm_extra_bindings,
                        depth - 1,
                        1,
                    )?
                };
                built_arms.push(SwitchArm {
                    ctor,
                    fields: nf,
                    field_dst_reg,
                    block: arm_block,
                });
            }

            let used_mask = self.collect_live_regs_mask(arms_block_start, pre_reg_limit);
            let mut cap_regs = Vec::with_capacity(used_mask.count_ones() as usize);
            let mut m = used_mask;
            while m != 0 {
                let r = m.trailing_zeros() as u16;
                cap_regs.push(r);
                m &= m - 1;
            }
            let (cap_start, cap_len) = self.push_reg_args(&cap_regs)?;
            let arms_start = u32::try_from(self.arms.len()).ok()?;
            let arms_len = u16::try_from(built_arms.len()).ok()?;
            self.arms.extend(built_arms);
            let sw_id = u32::try_from(self.switches.len()).ok()?;
            self.switches.push(TemplateSwitch {
                major_reg: major_param,
                cap_start,
                cap_len,
                arms_start,
                arms_len,
            });
            self.finalize_block(
                total_arity as u16,
                Vec::new(),
                TemplateTail::SwitchRec(sw_id),
            )
        })();

        self.brec_ctx = None;
        if compiled.is_none() {
            self.blocks.truncate(saved_blocks);
            self.ops.truncate(saved_store_ops);
            self.switches.truncate(saved_switches);
            self.arms.truncate(saved_arms);
            self.reg_args.truncate(saved_reg_args);
            self.envs.truncate(saved_envs);
            self.root_arity = saved_root_arity;
            self.need_can_nat = saved_need_nat;
            self.need_can_bool = saved_need_bool;
            self.need_string_canonical = saved_need_str;
            self.need_byte_array_valid = saved_need_ba;
        }
        compiled
    }

    /// Structurally fuse an inner `T2.rec` inside an eta-promoted `T1.rec` arm
    /// (`λ y => T2.rec s_0..s_{k-1} y`, e.g. `Mon.revlex_k` and `Poly.combine_k`):
    /// since `s_0..s_{k-1}` do not depend on `y`, each inner induction hypothesis `ih₂(sub_y)`
    /// is definitionally equal to `self.root_name regs[0..base_arity] sub_y`.
    fn try_compile_inner_self_rec_arm(
        &mut self,
        minor_body: E,
        arm_env: u16,
        arm_base_reg: u16,
        inner_major_reg: u16,
        depth: u8,
    ) -> Option<u32> {
        if depth <= 1 {
            return None;
        }
        let ln = self.m.p.expr(minor_body);
        if ln.tag() != TAG_LAM {
            return None;
        }
        let inner_body = ln.b();
        let (head, spine) = self.peel_app_spine(inner_body)?;
        let hn = self.m.p.expr(head);
        if hn.tag() != TAG_CONST {
            return None;
        }
        let rec_ix = self.lookup_decl_ix(hn.a())?;
        let DeclKind::Rec(ri) = self.m.p.decls[rec_ix as usize].kind else {
            return None;
        };

        let saved_blocks = self.blocks.len();
        let saved_store_ops = self.ops.len();
        let saved_switches = self.switches.len();
        let saved_arms = self.arms.len();
        let saved_reg_args = self.reg_args.len();
        let saved_envs = self.envs.len();
        let saved_need_nat = self.need_can_nat;
        let saved_need_bool = self.need_can_bool;
        let saved_need_str = self.need_string_canonical;
        let saved_need_ba = self.need_byte_array_valid;

        let compiled = (|| -> Option<u32> {
            let (keep, major_pos, rule_specs) = {
                let rec = &self.m.p.recs[ri as usize];
                if rec.k || rec.indices != 0 || rec.rules.is_empty() || rec.rules.len() > 16 {
                    return None;
                }
                let keep = (rec.params as usize)
                    .checked_add(rec.motives as usize)?
                    .checked_add(rec.minors as usize)?;
                let major_pos = rec.checked_major()?;
                if spine.len() != major_pos + 1 {
                    return None;
                }
                let mut specs = Vec::with_capacity(rec.rules.len());
                let mut any_rec = false;
                for rule in &rec.rules {
                    let (minor_pos, rec_fields) = self.extract_rec_rule_brec_shape(rec, rule)?;
                    if !rec_fields.is_empty() {
                        any_rec = true;
                    }
                    specs.push((rule.ctor, rule.fields, minor_pos, rec_fields));
                }
                if !any_rec {
                    return None;
                }
                (keep, major_pos, specs)
            };
            // Major premise must be the inner lambda parameter `#0`, and none of `spine[..keep]`
            // may runtime-reference `#0`.
            let maj_n = self.m.p.expr(spine[major_pos]);
            if maj_n.tag() != TAG_BVAR || maj_n.b() != 0 {
                return None;
            }
            for &se in &spine[..keep] {
                if self.expr_uses_params_runtime(se, 1)? {
                    return None;
                }
            }
            let inner_env = self.push_env(arm_env, &[CompileBinding::Reg(inner_major_reg)])?;
            let pre_reg_limit = arm_base_reg;
            let arms_block_start = self.blocks.len();
            let mut built_arms = Vec::with_capacity(rule_specs.len());

            for (ctor, fields_u32, minor_pos, rec_fields) in rule_specs {
                self.lookup_decl_ix(ctor)?;
                if ctor == self.m.prim.zero || ctor == self.m.prim.succ {
                    if !self.m.can_nat {
                        return None;
                    }
                    self.need_can_nat = true;
                }
                let nf = usize::try_from(fields_u32).ok()?;
                let nr = rec_fields.len();
                if (pre_reg_limit as usize) + nf >= MAX_TCO_REGS {
                    return None;
                }
                let field_dst_reg = pre_reg_limit;
                let inner_arm_base = pre_reg_limit + (nf as u16);
                let mut cur = spine[minor_pos];
                for _ in 0..(nf + nr) {
                    let mln = self.m.p.expr(cur);
                    if mln.tag() != TAG_LAM {
                        return None;
                    }
                    cur = mln.b();
                }
                let mut fbind = Vec::with_capacity(nf + nr);
                for k in 0..nf {
                    fbind.push(CompileBinding::Reg(field_dst_reg + k as u16));
                }
                for &rf in &rec_fields {
                    if (rf as usize) >= nf {
                        return None;
                    }
                    fbind.push(CompileBinding::InnerSelfRecCall(field_dst_reg + rf));
                }
                let aenv = self.push_env(inner_env, &fbind)?;
                let arm_block =
                    self.compile_tail_block(cur, aenv, inner_arm_base, &[], depth - 1, 1)?;
                built_arms.push(SwitchArm {
                    ctor,
                    fields: u16::try_from(nf).ok()?,
                    field_dst_reg,
                    block: arm_block,
                });
            }

            let used_mask = self.collect_live_regs_mask(arms_block_start, pre_reg_limit);
            let mut cap_regs = Vec::with_capacity(used_mask.count_ones() as usize);
            let mut m = used_mask;
            while m != 0 {
                let r = m.trailing_zeros() as u16;
                cap_regs.push(r);
                m &= m - 1;
            }
            let (cap_start, cap_len) = self.push_reg_args(&cap_regs)?;
            let arms_start = u32::try_from(self.arms.len()).ok()?;
            let arms_len = u16::try_from(built_arms.len()).ok()?;
            self.arms.extend(built_arms);
            let sw_id = u32::try_from(self.switches.len()).ok()?;
            self.switches.push(TemplateSwitch {
                major_reg: inner_major_reg,
                cap_start,
                cap_len,
                arms_start,
                arms_len,
            });
            self.finalize_block(arm_base_reg, Vec::new(), TemplateTail::SwitchRec(sw_id))
        })();

        if compiled.is_none() {
            self.blocks.truncate(saved_blocks);
            self.ops.truncate(saved_store_ops);
            self.switches.truncate(saved_switches);
            self.arms.truncate(saved_arms);
            self.reg_args.truncate(saved_reg_args);
            self.envs.truncate(saved_envs);
            self.need_can_nat = saved_need_nat;
            self.need_can_bool = saved_need_bool;
            self.need_string_canonical = saved_need_str;
            self.need_byte_array_valid = saved_need_ba;
        }
        compiled
    }

    fn collect_live_regs_mask(&self, arms_block_start: usize, pre_reg_limit: u16) -> u64 {
        let mut mask = 0u64;
        let mut mark = |r: u16| {
            if r != UNUSED_REG && r < pre_reg_limit {
                mask |= 1u64 << r;
            }
        };
        for blk in &self.blocks[arms_block_start..] {
            let ops = &self.ops[blk.ops_start as usize..][..blk.ops_len as usize];
            for &op in ops {
                match op {
                    TemplateOp::Data1(_, r0)
                    | TemplateOp::Proj(_, r0)
                    | TemplateOp::NatSucc(_, r0) => mark(r0),
                    TemplateOp::Data2(_, r0, r1)
                    | TemplateOp::NatBin(_, _, r0, r1)
                    | TemplateOp::App(r0, r1) => {
                        mark(r0);
                        mark(r1);
                    }
                    TemplateOp::Data(_, st, ln)
                    | TemplateOp::AppConst(_, st, ln)
                    | TemplateOp::Thunk(_, st, ln)
                    | TemplateOp::LetThunk(_, st, ln) => {
                        for &r in &self.reg_args[st as usize..][..ln as usize] {
                            mark(r);
                        }
                    }
                    TemplateOp::Lam(_, st, meta) => {
                        let idem_tag = meta >> 8;
                        if idem_tag != 0 {
                            mark(idem_tag - 1);
                        }
                        let ln = (meta & 0xff) as usize;
                        for &r in &self.reg_args[st as usize..][..ln] {
                            mark(r);
                        }
                    }
                    TemplateOp::Imm(_) | TemplateOp::Closed(_) => {}
                }
            }
            match blk.tail {
                TemplateTail::Return(r)
                | TemplateTail::TailNatSucc(r)
                | TemplateTail::TailProj { src: r, .. } => mark(r),
                TemplateTail::TailNatBin { a, b, .. } => {
                    mark(a);
                    mark(b);
                }
                TemplateTail::CallReg {
                    fn_reg,
                    args_start,
                    args_len,
                } => {
                    mark(fn_reg);
                    for &r in &self.reg_args[args_start as usize..][..args_len as usize] {
                        mark(r);
                    }
                }
                TemplateTail::CallConst {
                    args_start,
                    args_len,
                    ..
                } => {
                    for &r in &self.reg_args[args_start as usize..][..args_len as usize] {
                        mark(r);
                    }
                }
                TemplateTail::SwitchRec(inner_sw_id) => {
                    let sw = self.switches[inner_sw_id as usize];
                    mark(sw.major_reg);
                    for &r in &self.reg_args[sw.cap_start as usize..][..sw.cap_len as usize] {
                        mark(r);
                    }
                }
                TemplateTail::SwitchCallConst {
                    switch_id,
                    args_start,
                    args_len,
                    ..
                } => {
                    for &r in &self.reg_args[args_start as usize..][..args_len as usize] {
                        mark(r);
                    }
                    let sw = self.switches[switch_id as usize];
                    for &r in &self.reg_args[sw.cap_start as usize..][..sw.cap_len as usize] {
                        mark(r);
                    }
                }
                TemplateTail::SwitchCallReg {
                    switch_id,
                    fn_reg,
                    args_start,
                    args_len,
                } => {
                    mark(fn_reg);
                    for &r in &self.reg_args[args_start as usize..][..args_len as usize] {
                        mark(r);
                    }
                    let sw = self.switches[switch_id as usize];
                    for &r in &self.reg_args[sw.cap_start as usize..][..sw.cap_len as usize] {
                        mark(r);
                    }
                }
            }
        }
        mask
    }
}
