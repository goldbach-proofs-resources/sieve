use super::state::*;
use crate::nat::NatOp;
use crate::source::{
    DeclKind, Name, BVAR_MASK, E, HIGH_USE, NAT_COLD_BIG, NAT_INLINE_U32, NAT_TABLE_U64,
    OPEN_LEVELS, TAG_APP, TAG_BVAR, TAG_CONST, TAG_LAM, TAG_LET, TAG_NAT, TAG_PI, TAG_PROJ,
    TAG_SORT, TAG_STR,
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

    pub(super) fn resume_template_switch(&mut self, switch_id: u32, val: T) -> Option<Control> {
        let templates = self.s.templates.take()?;
        let Some(sw) = templates.switches.get(switch_id as usize).copied() else {
            self.s.templates = Some(templates);
            return None;
        };
        let mut regs = [0u32; MAX_TCO_REGS];
        let cap_slice = &templates.reg_args[sw.cap_start as usize..][..sw.cap_len as usize];
        for &r in cap_slice.iter().rev() {
            let Some(v) = self.s.args.pop() else {
                self.s.templates = Some(templates);
                return None;
            };
            regs[r as usize] = v;
        }
        let Some(arm_block) = self.match_switch_arm(&templates, sw, val, &mut regs) else {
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

    #[inline]
    pub(super) fn match_switch_arm(
        &mut self,
        templates: &TemplateStore,
        sw: TemplateSwitch,
        val: T,
        regs: &mut [T; MAX_TCO_REGS],
    ) -> Option<u32> {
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

    pub(super) fn run_template_inner(
        &mut self,
        templates: &TemplateStore,
        mut block_id: u32,
        regs: &mut [T; MAX_TCO_REGS],
    ) -> TemplateExit {
        'tco: loop {
            if self.fuel == 0 {
                return TemplateExit::Abort;
            }
            self.fuel -= 1;

            let block = templates.blocks[block_id as usize];
            let ops = &templates.ops[block.ops_start as usize..][..block.ops_len as usize];
            for (dst, &op) in (block.base_reg as usize..).zip(ops.iter()) {
                let val = match op {
                    TemplateOp::Imm(t) => t,
                    TemplateOp::Closed(e) => {
                        let Some(v) = self.make_thunk::<false>(e, 0) else {
                            return TemplateExit::Abort;
                        };
                        v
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
                        if self.is_nat_whnf(a) && self.is_nat_whnf(b) {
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
                    TemplateOp::Lam(body_e, env_start, env_len) => {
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
                        let Some(c) = self.alloc(Cell::Lam(body_e, env)) else {
                            return TemplateExit::Abort;
                        };
                        c
                    }
                    TemplateOp::Thunk(e, env_start, env_len) => {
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
                        let Some(c) = self.make_thunk::<false>(e, env) else {
                            return TemplateExit::Abort;
                        };
                        c
                    }
                };
                regs[dst] = val;
            }

            match block.tail {
                TemplateTail::Return(r) => {
                    return TemplateExit::Control(Control::Atom(regs[r as usize]));
                }
                TemplateTail::TailProj { idx, src } => {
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
                        return TemplateExit::Control(Control::Atom(fv));
                    }
                    self.push_frame(Need::Project(idx));
                    return TemplateExit::Control(Control::Atom(v));
                }
                TemplateTail::TailNatSucc(ra) => {
                    let a = self.deref(regs[ra as usize]);
                    if (a & KIND) == NUM_TAG && (a & ID_MASK) < ID_MASK {
                        return TemplateExit::Control(Control::Atom(a + 1));
                    }
                    if self.is_nat_whnf(a) {
                        let Some(res) = self.eval_nat_op(NatOp::Add, a, NUM_TAG | 1) else {
                            return TemplateExit::Abort;
                        };
                        return TemplateExit::Control(Control::Atom(res));
                    }
                    self.push_frame(Need::Succ);
                    return TemplateExit::Control(Control::Atom(a));
                }
                TemplateTail::TailNatBin { op, a: ra, b: rb } => {
                    let a = self.deref(regs[ra as usize]);
                    let b = self.deref(regs[rb as usize]);
                    if self.is_nat_whnf(a) {
                        if self.is_nat_whnf(b) {
                            let Some(res) = self.eval_nat_op(op, a, b) else {
                                return TemplateExit::Abort;
                            };
                            return TemplateExit::Control(Control::Atom(res));
                        }
                        self.push_frame(Need::Right(op, a));
                        return TemplateExit::Control(Control::Atom(b));
                    }
                    self.s.args.push(b);
                    self.push_frame(Need::Left(op));
                    return TemplateExit::Control(Control::Atom(a));
                }
                TemplateTail::SwitchRec(switch_id) => {
                    let sw = templates.switches[switch_id as usize];
                    let major = self.deref(regs[sw.major_reg as usize]);
                    if self.is_rec_major_whnf(major) {
                        let Some(arm_block) = self.match_switch_arm(templates, sw, major, regs)
                        else {
                            return TemplateExit::Abort;
                        };
                        block_id = arm_block;
                        continue 'tco;
                    }
                    let cap_slice =
                        &templates.reg_args[sw.cap_start as usize..][..sw.cap_len as usize];
                    for &r in cap_slice {
                        self.s.args.push(regs[r as usize]);
                    }
                    self.push_frame(Need::TemplateSwitch(switch_id));
                    return TemplateExit::Control(Control::Atom(major));
                }
                TemplateTail::CallConst {
                    name,
                    args_start,
                    args_len,
                } => {
                    let arg_regs = &templates.reg_args[args_start as usize..][..args_len as usize];
                    if let TemplateLookup::Compiled(callee_id) = templates.lookup(name) {
                        let callee = templates.defs[callee_id as usize];
                        let ar = callee.arity as usize;
                        if ar <= arg_regs.len()
                            && self.limit >= callee.min_limit
                            && (!callee.need_can_nat || self.can_nat)
                            && (!callee.need_can_bool || self.can_bool)
                            && (!callee.need_string_canonical || self.string_canonical)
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
                            let mut next_args = [0u32; 24];
                            for k in 0..ar {
                                next_args[k] = regs[arg_regs[k] as usize];
                            }
                            for &r in arg_regs[ar..].iter().rev() {
                                self.s.args.push(regs[r as usize]);
                            }
                            regs[..ar].copy_from_slice(&next_args[..ar]);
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
                } => {
                    let f = self.deref(regs[fn_reg as usize]);
                    let arg_regs = &templates.reg_args[args_start as usize..][..args_len as usize];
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
                            {
                                if self.s.cells.len() + 256 >= self.threshold
                                    || self.s.packed.len() + 64 >= self.threshold
                                    || self.big_bytes >= self.byte_target
                                {
                                    for &r in arg_regs.iter().rev() {
                                        self.s.args.push(regs[r as usize]);
                                    }
                                    return TemplateExit::Control(Control::Atom(f));
                                }
                                let mut next_args = [0u32; 24];
                                for k in 0..ar {
                                    next_args[k] = regs[arg_regs[k] as usize];
                                }
                                for &r in arg_regs[ar..].iter().rev() {
                                    self.s.args.push(regs[r as usize]);
                                }
                                regs[..ar].copy_from_slice(&next_args[..ar]);
                                block_id = callee.entry_block;
                                continue 'tco;
                            }
                        }
                        for &r in arg_regs.iter().rev() {
                            self.s.args.push(regs[r as usize]);
                        }
                        return TemplateExit::DispatchConst(name);
                    }
                    for &r in arg_regs.iter().rev() {
                        self.s.args.push(regs[r as usize]);
                    }
                    return TemplateExit::Control(Control::Atom(f));
                }
            }
        }
    }

    pub(super) fn compile_def_into_store(
        &mut self,
        name: Name,
        decl_ix: u32,
        rhs: E,
    ) -> CompileOutcome {
        let compiler = TemplateCompiler::new(self, name, decl_ix);
        let outcome = compiler.compile(rhs);
        let (
            entry_block,
            arity,
            min_limit,
            need_nat,
            need_bool,
            need_str,
            blocks,
            ops,
            switches,
            arms,
            reg_args,
        ) = match outcome {
            CompilerResult::Ok(data) => data,
            CompilerResult::Uncompilable => return CompileOutcome::Uncompilable,
            CompilerResult::OutOfScope => return CompileOutcome::OutOfScope,
        };
        let Some(store) = self.s.templates.as_mut() else {
            return CompileOutcome::Uncompilable;
        };
        if !store.has_capacity() {
            return CompileOutcome::Uncompilable;
        }
        let Ok(block_off) = u32::try_from(store.blocks.len()) else {
            return CompileOutcome::Uncompilable;
        };
        let Ok(op_off) = u32::try_from(store.ops.len()) else {
            return CompileOutcome::Uncompilable;
        };
        let Ok(sw_off) = u32::try_from(store.switches.len()) else {
            return CompileOutcome::Uncompilable;
        };
        let Ok(arm_off) = u32::try_from(store.arms.len()) else {
            return CompileOutcome::Uncompilable;
        };
        let Ok(arg_off) = u32::try_from(store.reg_args.len()) else {
            return CompileOutcome::Uncompilable;
        };

        store.reg_args.extend_from_slice(&reg_args);
        for mut op in ops {
            match &mut op {
                TemplateOp::Data(_, st, _)
                | TemplateOp::AppConst(_, st, _)
                | TemplateOp::Lam(_, st, _)
                | TemplateOp::Thunk(_, st, _) => *st += arg_off,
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
            sw.arms_start += arm_off;
            store.switches.push(sw);
        }
        for mut blk in blocks {
            blk.ops_start += op_off;
            match &mut blk.tail {
                TemplateTail::CallReg { args_start, .. }
                | TemplateTail::CallConst { args_start, .. } => *args_start += arg_off,
                TemplateTail::SwitchRec(sw_id) => *sw_id += sw_off,
                TemplateTail::Return(_)
                | TemplateTail::TailNatBin { .. }
                | TemplateTail::TailNatSucc(_)
                | TemplateTail::TailProj { .. } => {}
            }
            store.blocks.push(blk);
        }
        let id = store.insert_compiled(
            name,
            CompiledDef {
                arity,
                min_limit,
                entry_block: entry_block + block_off,
                need_can_nat: need_nat,
                need_can_bool: need_bool,
                need_string_canonical: need_str,
            },
        );
        CompileOutcome::Compiled(id)
    }
}

pub(super) enum CompiledCall {
    Fallback,
    Control(Control),
    Abort,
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
pub(super) enum CompileBinding {
    Reg(u16),
    Unused,
    Deferred { expr: E, env_id: u16 },
}

pub(super) struct TemplateCompiler<'m, 'a> {
    m: &'m mut Machine<'a>,
    root_name: Name,
    min_limit: u32,
    need_can_nat: bool,
    need_can_bool: bool,
    need_string_canonical: bool,
    saw_out_of_scope: bool,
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
            min_limit: decl_ix.saturating_add(1),
            need_can_nat: false,
            need_can_bool: false,
            need_string_canonical: false,
            saw_out_of_scope: false,
            envs: Vec::with_capacity(8),
            blocks: Vec::with_capacity(8),
            ops: Vec::with_capacity(32),
            switches: Vec::with_capacity(4),
            arms: Vec::with_capacity(8),
            reg_args: Vec::with_capacity(32),
        }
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
        let mut root_env = Vec::with_capacity(arity);
        for r in 0..arity {
            root_env.push(CompileBinding::Reg(r as u16));
        }
        self.envs.push(root_env);
        let Some(entry_block) = self.compile_tail_block(cur, 0, arity as u16, &[], 24, 0) else {
            return if self.saw_out_of_scope {
                CompilerResult::OutOfScope
            } else {
                CompilerResult::Uncompilable
            };
        };
        CompilerResult::Ok((
            entry_block,
            arity as u16,
            self.min_limit,
            self.need_can_nat,
            self.need_can_bool,
            self.need_string_canonical,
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
        if self.envs.len() >= 48 {
            return None;
        }
        let mut next = self.envs.get(base_env as usize)?.clone();
        next.extend_from_slice(extra);
        let id = u16::try_from(self.envs.len()).ok()?;
        self.envs.push(next);
        Some(id)
    }

    fn push_fresh_env(&mut self, bindings: Vec<CompileBinding>) -> Option<u16> {
        if self.envs.len() >= 48 {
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
        if reg >= MAX_TCO_REGS || self.ops.len() + block_ops.len() >= 192 {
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
        if self.blocks.len() >= 40 || self.ops.len() + block_ops.len() >= 256 {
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

    /// Returns `Some(true)` if `e` is definitely erased (proof/type -> `0`), folding any
    /// inspected declaration index into `min_limit`.
    fn check_erased(&mut self, e: E) -> Option<bool> {
        let node = self.m.p.expr(e);
        if matches!(node.tag(), TAG_SORT | TAG_PI) {
            return Some(true);
        }
        let mut cur = e;
        for _ in 0..16 {
            let n = self.m.p.expr(cur);
            match n.tag() {
                TAG_APP => cur = n.a(),
                TAG_CONST => {
                    let name = n.a();
                    let ix = self.lookup_decl_ix(name)?;
                    let d = self.m.p.decls[ix as usize];
                    return match d.kind {
                        DeclKind::Opaque(_) | DeclKind::Axiom => Some(true),
                        DeclKind::Thm(_) => Some(!self.m.thm_may_be_rec_major(d.ty)),
                        DeclKind::Def { .. }
                        | DeclKind::Ind(_)
                        | DeclKind::Ctor(_)
                        | DeclKind::Rec(_)
                        | DeclKind::Quot(_) => Some(false),
                    };
                }
                _ => return Some(false),
            }
        }
        Some(false)
    }

    fn build_env_regs(&mut self, env_id: u16, mask_u16: u16) -> Option<(u32, u16)> {
        if (mask_u16 & HIGH_USE) != 0 {
            return None;
        }
        let m = mask_u16 & BVAR_MASK;
        if m == 0 {
            return Some((0, 0));
        }
        let env_len = (16 - m.leading_zeros()) as usize;
        let mut out = Vec::with_capacity(env_len);
        for k in (0..env_len).rev() {
            if (m & (1u16 << k)) != 0 {
                match self.resolve_bvar(env_id, k as u32)? {
                    CompileBinding::Reg(r) => out.push(r),
                    CompileBinding::Unused => out.push(UNUSED_REG),
                    CompileBinding::Deferred { .. } => return None,
                }
            } else {
                out.push(UNUSED_REG);
            }
        }
        self.push_reg_args(&out)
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

    /// Count uses of each parameter `0..arity` inside a small wrapper body (`<= 48` AST nodes).
    fn count_wrapper_param_uses(&self, root: E, arity: usize) -> Option<[u8; 16]> {
        let mut counts = [0u8; 16];
        let mut stack: Vec<(E, u32)> = Vec::with_capacity(16);
        stack.push((root, 0));
        let mut visited = 0usize;
        while let Some((e, depth)) = stack.pop() {
            visited += 1;
            if visited > 48 {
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
                    stack.push((n.a(), depth));
                    stack.push((n.b(), depth));
                }
                TAG_PROJ => stack.push((n.b(), depth)),
                TAG_LAM => stack.push((n.b(), depth + 1)),
                TAG_LET => {
                    let (_, val_e) = self.m.p.lets[n.a() as usize];
                    stack.push((val_e, depth));
                    stack.push((n.b(), depth + 1));
                }
                TAG_SORT | TAG_PI | TAG_CONST | TAG_NAT | TAG_STR => {}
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
        let mut head = body;
        let mut spine_args = 0usize;
        while self.m.p.expr(head).tag() == TAG_APP {
            head = self.m.p.expr(head).a();
            spine_args += 1;
            if spine_args > 32 {
                return None;
            }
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
        let ok = match self.m.p.decls[target_ix as usize].kind {
            DeclKind::Rec(ri) => {
                let rec = &self.m.p.recs[ri as usize];
                !rec.k
                    && rec.checked_major().is_some_and(|m| spine_args > m)
                    && rec.rules.len() <= 16
                    && rec.rules.iter().all(|r| r.simple_minor != u32::MAX)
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
            TAG_BVAR => match self.resolve_bvar(env_id, node.b())? {
                CompileBinding::Reg(r) => Some(r),
                CompileBinding::Unused => self.emit_op(block_ops, base_reg, TemplateOp::Imm(0)),
                CompileBinding::Deferred { expr, env_id: de } => {
                    self.compile_val_expr(expr, de, block_ops, base_reg, depth - 1)
                }
            },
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
                if self.m.p.v320 {
                    return None;
                }
                self.need_string_canonical = true;
                self.emit_op(block_ops, base_reg, TemplateOp::Closed(e))
            }
            TAG_CONST => {
                if self.check_erased(e)? {
                    return self.emit_op(block_ops, base_reg, TemplateOp::Imm(0));
                }
                let name = node.a();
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
                let (_, idx) = self.m.p.projs[node.a() as usize];
                let src =
                    self.compile_val_expr(node.b(), env_id, block_ops, base_reg, depth - 1)?;
                self.emit_op(block_ops, base_reg, TemplateOp::Proj(idx, src))
            }
            TAG_LET => {
                let (_, val_e) = self.m.p.lets[node.a() as usize];
                let body_e = node.b();
                let b = if (self.m.p.uses[body_e as usize] & 1) == 0 {
                    CompileBinding::Unused
                } else {
                    let r = self.compile_val_expr(val_e, env_id, block_ops, base_reg, depth - 1)?;
                    CompileBinding::Reg(r)
                };
                let next_env = self.push_env(env_id, &[b])?;
                self.compile_val_expr(body_e, next_env, block_ops, base_reg, depth - 1)
            }
            TAG_LAM => {
                let uses_e = self.m.p.uses[e as usize];
                let free_e = uses_e & BVAR_MASK;
                if free_e == 0 {
                    return self.emit_op(block_ops, base_reg, TemplateOp::Closed(e));
                }
                if (uses_e & HIGH_USE) == 0 && free_e.is_power_of_two() {
                    if let Some((env_start, env_len)) = self.build_env_regs(env_id, uses_e) {
                        return self.emit_op(
                            block_ops,
                            base_reg,
                            TemplateOp::Thunk(e, env_start, env_len),
                        );
                    }
                }
                let body_e = node.b();
                let uses = self.m.p.uses[body_e as usize];
                let (env_start, env_len) = if (uses & HIGH_USE) != 0 {
                    return None;
                } else if (uses & BVAR_MASK) < 2 {
                    (0, 0)
                } else {
                    self.build_env_regs(env_id, (uses & BVAR_MASK) >> 1)?
                };
                self.emit_op(
                    block_ops,
                    base_reg,
                    TemplateOp::Lam(body_e, env_start, env_len),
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
                    if (self.m.p.uses[bin_fn as usize] & (BVAR_MASK | HIGH_USE | OPEN_LEVELS)) == 0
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
                let head = self.m.p.expr(cur);
                if head.tag() == TAG_CONST {
                    let name = head.a();
                    if name <= ID_MASK {
                        let ix = self.lookup_decl_ix(name)?;
                        let kind = self.m.p.decls[ix as usize].kind;
                        if spine.len() == 2 {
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
                let uses = self.m.p.uses[e as usize];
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
        extra_regs: &[u16],
        depth: u8,
        inline_depth: u8,
    ) -> Option<u32> {
        let mut block_ops = Vec::new();
        self.compile_tail_into(
            e,
            env_id,
            base_reg,
            &mut block_ops,
            extra_regs,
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
        extra_regs: &[u16],
        depth: u8,
        inline_depth: u8,
    ) -> Option<u32> {
        if depth == 0 {
            return None;
        }
        let mut extra = extra_regs;
        loop {
            let node = self.m.p.expr(e);
            match node.tag() {
                TAG_LET => {
                    let (_, val_e) = self.m.p.lets[node.a() as usize];
                    let body_e = node.b();
                    let b = if (self.m.p.uses[body_e as usize] & 1) == 0 {
                        CompileBinding::Unused
                    } else {
                        let r =
                            self.compile_val_expr(val_e, env_id, block_ops, base_reg, depth - 1)?;
                        CompileBinding::Reg(r)
                    };
                    env_id = self.push_env(env_id, &[b])?;
                    e = body_e;
                    continue;
                }
                TAG_LAM if !extra.is_empty() => {
                    let body_e = node.b();
                    let b = if (self.m.p.uses[body_e as usize] & 1) == 0 {
                        CompileBinding::Unused
                    } else {
                        CompileBinding::Reg(extra[0])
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
                    CompileBinding::Reg(r) => {
                        let tail = if extra.is_empty() {
                            TemplateTail::Return(r)
                        } else {
                            let (st, ln) = self.push_reg_args(extra)?;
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
                    let (_, idx) = self.m.p.projs[node.a() as usize];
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
                    let (st, ln) = self.push_reg_args(extra)?;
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
                            if (self.m.p.uses[bin_fn as usize]
                                & (BVAR_MASK | HIGH_USE | OPEN_LEVELS))
                                == 0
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
                        if peeled > 0 && peeled == spine.len() {
                            let mut bindings = Vec::with_capacity(peeled);
                            for k in 0..peeled {
                                if (self.m.p.uses[bodies[k] as usize] & 1) == 0 {
                                    bindings.push(CompileBinding::Unused);
                                } else {
                                    let r = self.compile_val_expr(
                                        spine[k],
                                        env_id,
                                        block_ops,
                                        base_reg,
                                        depth - 1,
                                    )?;
                                    bindings.push(CompileBinding::Reg(r));
                                }
                            }
                            env_id = self.push_env(chased_env, &bindings)?;
                            e = lam_cur;
                            continue;
                        }
                    }

                    let head_node = self.m.p.expr(chased_head);
                    if head_node.tag() == TAG_CONST {
                        let name = head_node.a();
                        if name > ID_MASK {
                            return None;
                        }
                        let ix = self.lookup_decl_ix(name)?;
                        let kind = self.m.p.decls[ix as usize].kind;

                        // Tail `NatOp`
                        if extra.is_empty() && spine.len() == 2 {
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
                        // Inline pure `casesOn` / `match_*` wrappers (`inline_depth < 3`).
                        if inline_depth < 3 {
                            if let DeclKind::Def { rhs: w_rhs, .. } = kind {
                                if let Some((k, w_body, counts)) = self.inspect_switch_wrapper(
                                    name,
                                    w_rhs,
                                    spine.len(),
                                    2u8.saturating_sub(inline_depth),
                                ) {
                                    let mut bindings = Vec::with_capacity(k);
                                    for j in 0..k {
                                        let b = match counts[j] {
                                            0 => CompileBinding::Unused,
                                            1 => CompileBinding::Deferred {
                                                expr: spine[j],
                                                env_id,
                                            },
                                            _ => {
                                                let r = self.compile_val_expr(
                                                    spine[j],
                                                    env_id,
                                                    block_ops,
                                                    base_reg,
                                                    depth - 1,
                                                )?;
                                                CompileBinding::Reg(r)
                                            }
                                        };
                                        bindings.push(b);
                                    }
                                    let mut next_extra =
                                        Vec::with_capacity((spine.len() - k) + extra.len());
                                    for &ae in &spine[k..] {
                                        next_extra.push(self.compile_val_expr(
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
                            call_regs.extend_from_slice(extra);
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
                    call_regs.extend_from_slice(extra);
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
                    let (st, ln) = self.push_reg_args(extra)?;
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
                        let (st, ln) = self.push_reg_args(extra)?;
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
        extra: &[u16],
        depth: u8,
        inline_depth: u8,
    ) -> Option<u32> {
        let rec = &self.m.p.recs[ri as usize];
        let major_pos = rec.checked_major()?;
        let keep = (rec.params as usize)
            .checked_add(rec.motives as usize)?
            .checked_add(rec.minors as usize)?;
        if rec.k
            || spine.len() <= major_pos
            || rec.rules.is_empty()
            || rec.rules.len() > 16
            || !rec
                .rules
                .iter()
                .all(|r| r.simple_minor != u32::MAX && (r.simple_minor as usize) < keep)
        {
            return None;
        }
        let rec_name = rec.name;
        let rules: Vec<(Name, u32, u32, u8)> = rec
            .rules
            .iter()
            .map(|r| (r.ctor, r.fields, r.simple_minor, r.rec_field))
            .collect();

        // Snapshot staged state so a bailed `SwitchRec` leaves `block_ops` / staged tables clean.
        let saved_ops_len = block_ops.len();
        let saved_blocks = self.blocks.len();
        let saved_store_ops = self.ops.len();
        let saved_switches = self.switches.len();
        let saved_arms = self.arms.len();
        let saved_reg_args = self.reg_args.len();
        let saved_envs = self.envs.len();

        let compiled = (|| -> Option<u32> {
            let major_reg =
                self.compile_val_expr(spine[major_pos], env_id, block_ops, base_reg, depth - 1)?;
            let mut arm_extra = Vec::with_capacity((spine.len() - major_pos - 1) + extra.len());
            for &ae in &spine[major_pos + 1..] {
                arm_extra.push(self.compile_val_expr(
                    ae,
                    env_id,
                    block_ops,
                    base_reg,
                    depth - 1,
                )?);
            }
            arm_extra.extend_from_slice(extra);

            let pre_reg_limit = base_reg + u16::try_from(block_ops.len()).ok()?;
            let arms_block_start = self.blocks.len();
            let mut built_arms = Vec::with_capacity(rules.len());

            for &(ctor, fields_u32, simple_minor, rec_field) in &rules {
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

                let arm_block = if rec_field == u8::MAX {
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
                        call_args.extend_from_slice(&arm_extra);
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
                    if ok_lams && (self.m.p.uses[cur as usize] & 1) == 0 {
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
                        if rec_name > ID_MASK || keep > 8 {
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
                            call_args.extend_from_slice(&arm_extra);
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
                    | TemplateOp::Lam(_, st, ln)
                    | TemplateOp::Thunk(_, st, ln) => {
                        for &r in &self.reg_args[st as usize..][..ln as usize] {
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
            }
        }
        mask
    }
}
