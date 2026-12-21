//! Single-read public module loading with parallel typed decoding and ordered interning.
use super::{
    olean::load_olean_into_arena,
    olean_loader::{
        check_prop_cheap, clamp_loader_threads, context, merge_reexports_range, metadata,
        DeferredPropCheck, LoadOptions, LoadedInputDigest, Metadata, ModuleClosureSummary,
        OleanSearchPath, PropCheck, ResolveCache,
    },
};
use crate::{arena::intern::GlobalArena, types::*};
use std::{
    collections::{HashMap, HashSet, VecDeque},
    io::Cursor,
    sync::{Condvar, Mutex},
    thread,
    time::Instant,
};

type Result<T> = std::result::Result<T, KernelError>;

pub(super) struct Buffered {
    pub(super) path: std::path::PathBuf,
    pub(super) bytes: Vec<u8>,
    pub(super) meta: Metadata,
}
fn read(cache: &ResolveCache<'_>, name: &str) -> Result<Buffered> {
    let (path, bytes) = cache.resolve_and_read(name)?;
    let meta = metadata(Cursor::new(bytes.as_slice()), bytes.len() as u64)?;
    Ok(Buffered { path, bytes, meta })
}

type Files = HashMap<String, Result<Buffered>>;

/// Generic parallel BFS discovery over a module import DAG.
///
/// Discovery can complete out of order; errors are retained per module so the subsequent
/// deterministic postorder DFS reports the exact same dependency chain as the serial reader.
pub(super) fn discover_generic<T: Send>(
    entries: &[impl AsRef<str>],
    threads: usize,
    read: impl Fn(&str) -> Result<T> + Sync,
    imports_of: impl Fn(&T) -> &[String] + Sync,
) -> HashMap<String, Result<T>> {
    let threads = clamp_loader_threads(threads);
    let mut scheduled = HashSet::new();
    let mut queue = VecDeque::new();
    for entry in entries {
        let name = entry.as_ref();
        if scheduled.insert(name.to_owned()) {
            queue.push_back(name.to_owned());
        }
    }
    if queue.is_empty() {
        return HashMap::new();
    }
    let mut files = HashMap::new();
    // Read on the calling thread while single-threaded or whenever the frontier holds a single
    // module, avoiding worker thread churn for empty/single-module/linear closures while keeping
    // parallel discovery once a single root fans out into multiple imports.
    while threads <= 1 || queue.len() == 1 {
        let Some(name) = queue.pop_front() else {
            return files;
        };
        let file = read(&name);
        if let Ok(f) = &file {
            for imp in imports_of(f) {
                if scheduled.insert(imp.clone()) {
                    queue.push_back(imp.clone());
                }
            }
        }
        files.insert(name, file);
    }
    if queue.is_empty() {
        return files;
    }

    struct DiscoverState<T> {
        queue: VecDeque<String>,
        scheduled: HashSet<String>,
        files: HashMap<String, Result<T>>,
        in_flight: usize,
    }
    struct InFlightGuard<'a, T> {
        state: &'a Mutex<DiscoverState<T>>,
        cv: &'a Condvar,
        active: bool,
    }
    impl<T> Drop for InFlightGuard<'_, T> {
        fn drop(&mut self) {
            if self.active {
                if let Ok(mut s) = self.state.lock() {
                    s.in_flight = s.in_flight.saturating_sub(1);
                }
                self.cv.notify_all();
            }
        }
    }

    let state = Mutex::new(DiscoverState {
        queue,
        scheduled,
        files,
        in_flight: 0,
    });
    let cv = Condvar::new();
    let worker = || loop {
        let name = {
            let mut s = state.lock().expect("discover queue");
            loop {
                if let Some(n) = s.queue.pop_front() {
                    s.in_flight += 1;
                    break n;
                }
                if s.in_flight == 0 {
                    return;
                }
                s = cv.wait(s).expect("discover wait");
            }
        };
        let mut guard = InFlightGuard {
            state: &state,
            cv: &cv,
            active: true,
        };
        let file = read(&name);
        {
            let mut s = state.lock().expect("discover queue");
            s.in_flight -= 1;
            guard.active = false;
            let mut added = 0usize;
            if let Ok(f) = &file {
                for imp in imports_of(f) {
                    if s.scheduled.insert(imp.clone()) {
                        s.queue.push_back(imp.clone());
                        added += 1;
                    }
                }
            }
            s.files.insert(name, file);
            if s.queue.is_empty() && s.in_flight == 0 {
                cv.notify_all();
            } else if added == 1 {
                cv.notify_one();
            } else if added > 1 {
                cv.notify_all();
            }
        }
    };
    thread::scope(|scope| {
        let mut peers = Vec::with_capacity(threads - 1);
        for _ in 1..threads {
            match thread::Builder::new().spawn_scoped(scope, worker) {
                Ok(peer) => peers.push(peer),
                Err(_) => break,
            }
        }
        worker();
        for peer in peers {
            peer.join().expect("discover worker panicked");
        }
    });
    state.into_inner().expect("discover queue").files
}

// Discovery can complete out of order. Keep errors with the module so that
// the DFS below reports the same dependency chain as the serial reader.
pub(super) fn discover(
    entries: &[impl AsRef<str>],
    threads: usize,
    read: impl Fn(&str) -> Result<Buffered> + Sync,
) -> Files {
    discover_generic(entries, threads, read, |f| &f.meta.imports)
}

enum Visit<'a> {
    Enter(&'a str),
    Leave(&'a str),
}

/// Deterministic postorder DFS with complete `"A -> B -> A"` import-cycle chain reporting,
/// parent-context error attribution, and optional strict toolchain homogeneity checking.
pub(super) fn postorder_generic<'a, T>(
    files: &'a HashMap<String, Result<T>>,
    entries: &'a [impl AsRef<str>],
    strict_toolchain: bool,
    meta_of: impl Fn(&'a T) -> &'a Metadata,
) -> Result<Vec<String>> {
    let mut todo: Vec<_> = entries
        .iter()
        .rev()
        .map(|e| Visit::Enter(e.as_ref()))
        .collect();
    let mut path = Vec::<&str>::new();
    let mut active = HashSet::new();
    let mut finished = HashSet::new();
    let mut order = Vec::new();
    let mut identity = None;
    while let Some(visit) = todo.pop() {
        match visit {
            Visit::Leave(n) => {
                active.remove(n);
                path.pop();
                finished.insert(n);
                order.push(n.to_owned());
            }
            Visit::Enter(n) => {
                if finished.contains(n) {
                    continue;
                }
                if !active.insert(n) {
                    let cycle = path
                        .iter()
                        .copied()
                        .skip_while(|&p| p != n)
                        .chain(std::iter::once(n))
                        .collect::<Vec<_>>()
                        .join(" -> ");
                    return Err(KernelError::new("olean_import_cycle", cycle));
                }
                let file = match files.get(n) {
                    Some(Ok(f)) => f,
                    Some(Err(e)) => {
                        return Err(if let Some(parent) = path.last() {
                            context(&format!("{parent} imports {n}"), e.clone())
                        } else {
                            context(n, e.clone())
                        });
                    }
                    None => {
                        return Err(context(
                            n,
                            KernelError::new("olean_missing", "module not discovered"),
                        ));
                    }
                };
                let meta = meta_of(file);
                if strict_toolchain {
                    let (first, expected) = *identity.get_or_insert((n, &meta.toolchain));
                    if expected != &meta.toolchain {
                        return Err(KernelError::new(
                            "olean_toolchain_mismatch",
                            format!("{first} {expected:?} and {n} {:?}", meta.toolchain),
                        ));
                    }
                }
                path.push(n);
                todo.push(Visit::Leave(n));
                todo.extend(meta.imports.iter().rev().map(|i| Visit::Enter(i)));
            }
        }
    }
    Ok(order)
}

pub(super) fn postorder<'a>(
    files: &'a Files,
    entries: &'a [impl AsRef<str>],
    options: LoadOptions,
) -> Result<Vec<String>> {
    postorder_generic(files, entries, options.strict_toolchain, |f| &f.meta)
}

// A worker's arena contains only validated, child-first interned nodes. Replaying
// that insertion order gives the same handles and first-seen binder annotations
// as interning the source directly into the shared arena.
pub(super) struct Remap {
    names: Vec<NameId>,
    levels: Vec<LevelId>,
    exprs: Vec<ExprId>,
}
impl Remap {
    pub(super) fn new(src: &GlobalArena, dst: &mut GlobalArena) -> Self {
        let mut m = Self {
            names: Vec::with_capacity(src.num_names()),
            levels: Vec::with_capacity(src.num_levels()),
            exprs: Vec::with_capacity(src.num_exprs()),
        };
        for n in &src.names {
            let id = match n {
                NameNode::Anonymous => NameId::ANONYMOUS,
                NameNode::Num { parent, n } => dst.intern_name_num(m.name(*parent), *n),
                NameNode::Str { parent, s } => dst.intern_name_str(m.name(*parent), s),
            };
            m.names.push(id)
        }
        for &l in &src.levels {
            let remapped = match l {
                LevelNode::Zero => LevelNode::Zero,
                LevelNode::Succ(u) => LevelNode::Succ(m.level(u)),
                LevelNode::Max(u, v) => LevelNode::Max(m.level(u), m.level(v)),
                LevelNode::IMax(u, v) => LevelNode::IMax(m.level(u), m.level(v)),
                LevelNode::Param(n) => LevelNode::Param(m.name(n)),
            };
            m.levels.push(dst.intern_level(remapped))
        }
        let mut levels = Vec::new();
        let uninterned = dst.is_uninterned_exprs();
        for (i, &e) in src.expr_hot.iter().enumerate() {
            let expr = |x| m.exprs[x as usize];
            let id = ExprId(i as u32);
            let out = if uninterned {
                match e.tag {
                    ExprTag::BVar => dst.push_uninterned_bvar(e.a),
                    ExprTag::Sort => dst.push_uninterned_sort(m.level(LevelId(e.a))),
                    ExprTag::Const => {
                        levels.clear();
                        levels.extend(src.get_const_levels_from_hot(e).iter().map(|u| m.level(*u)));
                        dst.push_uninterned_const(m.name(NameId(e.a)), &levels)
                    }
                    ExprTag::App => dst.push_uninterned_app(expr(e.a), expr(e.b)),
                    ExprTag::Lam | ExprTag::ForallE => {
                        let b = src.get_binder(e.c);
                        let n = m.name(b.name);
                        if e.tag == ExprTag::Lam {
                            dst.push_uninterned_lam(n, expr(e.a), expr(e.b), b.info)
                        } else {
                            dst.push_uninterned_forall(n, expr(e.a), expr(e.b), b.info)
                        }
                    }
                    ExprTag::LetE => dst.push_uninterned_let(
                        NameId::ANONYMOUS,
                        expr(e.a),
                        expr(e.b),
                        expr(e.c),
                        e.flags & expr_flags::NON_DEP_LET != 0,
                    ),
                    ExprTag::LitNat => match src.get_lit_nat_u64(id) {
                        Some(n) => dst.push_uninterned_nat_u64(n),
                        None => dst.push_uninterned_nat_big(
                            src.get_lit_bignat(id).expect("validated big literal"),
                        ),
                    },
                    ExprTag::LitStr => dst.push_uninterned_str(src.get_lit_str(id)),
                    ExprTag::MData => dst.push_uninterned_mdata(expr(e.a)),
                    ExprTag::Proj => dst.push_uninterned_proj(m.name(NameId(e.a)), e.b, expr(e.c)),
                    ExprTag::FVar => dst.push_uninterned_fvar(FVarId(e.a)),
                }
            } else {
                match e.tag {
                    ExprTag::BVar => dst.intern_bvar(e.a),
                    ExprTag::Sort => dst.intern_sort(m.level(LevelId(e.a))),
                    ExprTag::Const => {
                        levels.clear();
                        levels.extend(src.get_const_levels_from_hot(e).iter().map(|u| m.level(*u)));
                        dst.intern_const(m.name(NameId(e.a)), &levels)
                    }
                    ExprTag::App => dst.intern_app(expr(e.a), expr(e.b)),
                    ExprTag::Lam | ExprTag::ForallE => {
                        let b = src.get_binder(e.c);
                        let n = m.name(b.name);
                        if e.tag == ExprTag::Lam {
                            dst.intern_lam(n, expr(e.a), expr(e.b), b.info)
                        } else {
                            dst.intern_forall(n, expr(e.a), expr(e.b), b.info)
                        }
                    }
                    ExprTag::LetE => dst.intern_let(
                        NameId::ANONYMOUS,
                        expr(e.a),
                        expr(e.b),
                        expr(e.c),
                        e.flags & expr_flags::NON_DEP_LET != 0,
                    ),
                    ExprTag::LitNat => match src.get_lit_nat_u64(id) {
                        Some(n) => dst.intern_nat_u64(n),
                        None => dst
                            .intern_nat_big(src.get_lit_bignat(id).expect("validated big literal")),
                    },
                    ExprTag::LitStr => dst.intern_str(src.get_lit_str(id)),
                    ExprTag::MData => dst.intern_mdata(expr(e.a)),
                    ExprTag::Proj => dst.intern_proj(m.name(NameId(e.a)), e.b, expr(e.c)),
                    ExprTag::FVar => dst.intern_fvar(FVarId(e.a)),
                }
            };
            m.exprs.push(out)
        }
        m
    }
    pub(super) fn name(&self, n: NameId) -> NameId {
        self.names[n.0 as usize]
    }
    fn level(&self, u: LevelId) -> LevelId {
        self.levels[u.0 as usize]
    }
    fn expr(&self, e: ExprId) -> ExprId {
        self.exprs[e.0 as usize]
    }
    fn names(&self, list: &mut [NameId]) {
        for n in list {
            *n = self.name(*n)
        }
    }
    fn common(&self, name: &mut NameId, params: &mut [NameId], ty: &mut ExprId) {
        *name = self.name(*name);
        self.names(params);
        *ty = self.expr(*ty)
    }
    pub(super) fn decl(&self, d: &mut Decl) {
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
            } => self.common(name, level_params, ty),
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
                self.common(name, level_params, ty);
                *val = self.expr(*val);
                self.names(all);
            }
            Decl::Inductive(i) => {
                self.common(&mut i.name, &mut i.level_params, &mut i.ty);
                self.names(&mut i.all);
                self.names(&mut i.ctors);
            }
            Decl::Constructor(c) => {
                self.common(&mut c.name, &mut c.level_params, &mut c.ty);
                c.indep_ind = self.name(c.indep_ind);
            }
            Decl::Recursor(r) => {
                self.common(&mut r.name, &mut r.level_params, &mut r.ty);
                self.names(&mut r.all);
                for rule in &mut r.rules {
                    rule.ctor = self.name(rule.ctor);
                    rule.rhs = self.expr(rule.rhs);
                }
            }
        }
    }
}
/// Reusable remapping scratch buffers that consume `src.names` by value to move
/// unique `Box<str>` allocations directly into `dst` without cloning.
pub(super) struct RemapBuf {
    names: Vec<NameId>,
    levels: Vec<LevelId>,
    exprs: Vec<ExprId>,
    expr_offset: Option<u32>,
    const_levels: Vec<LevelId>,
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
    fn name(&self, n: NameId) -> NameId {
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
    fn remap_decl(&self, d: &mut Decl) {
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

    fn remap_into(
        &mut self,
        dst: &mut GlobalArena,
        mut src: GlobalArena,
    ) -> Result<(usize, usize)> {
        let start = dst.num_decls();
        if start
            .checked_add(src.num_decls())
            .is_none_or(|end| end > u32::MAX as usize)
        {
            return Err(KernelError::new(
                "olean_format",
                "too many declarations for global arena",
            ));
        }
        let first_block = dst.inductive_blocks.len();

        let src_names = std::mem::take(&mut src.names);
        self.names.clear();
        self.names.reserve(src_names.len());
        for n in src_names {
            let id = match n {
                NameNode::Anonymous => NameId::ANONYMOUS,
                NameNode::Num { parent, n } => dst.intern_name_num(self.name(parent), n),
                NameNode::Str { parent, s } => dst.intern_name(NameNode::Str {
                    parent: self.name(parent),
                    s,
                }),
            };
            self.names.push(id);
        }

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

        self.exprs.clear();
        if dst.is_uninterned_exprs() {
            let base = dst.append_uninterned_exprs_bulk(&mut src, &self.names, &self.levels)?;
            self.expr_offset = Some(base);
        } else {
            self.expr_offset = None;
            self.exprs.reserve(src.expr_hot.len());
            for &e in &src.expr_hot {
                let out = match e.tag {
                    ExprTag::BVar => dst.intern_bvar(e.a),
                    ExprTag::Sort => dst.intern_sort(self.level(LevelId(e.a))),
                    ExprTag::Const => {
                        let name = self.name(NameId(e.a));
                        match e.c {
                            0 => dst.intern_const(name, &[]),
                            1 => {
                                let u = self.level(src.cold_levels[e.b as usize]);
                                dst.intern_const(name, &[u])
                            }
                            _ => {
                                let s = e.b as usize;
                                let len = e.c as usize;
                                let levels = &self.levels;
                                self.const_levels.clear();
                                self.const_levels.extend(
                                    src.cold_levels[s..s + len]
                                        .iter()
                                        .map(|&u| levels[u.0 as usize]),
                                );
                                dst.intern_const(name, &self.const_levels)
                            }
                        }
                    }
                    ExprTag::App => {
                        dst.intern_app(self.exprs[e.a as usize], self.exprs[e.b as usize])
                    }
                    ExprTag::Lam => {
                        let b = src.cold_binders[e.c as usize];
                        dst.intern_lam(
                            self.name(b.name),
                            self.exprs[e.a as usize],
                            self.exprs[e.b as usize],
                            b.info,
                        )
                    }
                    ExprTag::ForallE => {
                        let b = src.cold_binders[e.c as usize];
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
                    ExprTag::LitNat => {
                        if e.c == 0 {
                            dst.intern_nat_u64(((e.b as u64) << 32) | (e.a as u64))
                        } else {
                            dst.intern_nat_big(&src.cold_bignats[(e.c - 1) as usize])
                        }
                    }
                    ExprTag::LitStr => dst.intern_str(&src.cold_strings[e.a as usize]),
                    ExprTag::MData => dst.intern_mdata(self.exprs[e.a as usize]),
                    ExprTag::Proj => {
                        dst.intern_proj(self.name(NameId(e.a)), e.b, self.exprs[e.c as usize])
                    }
                    ExprTag::FVar => dst.intern_fvar(FVarId(e.a)),
                };
                self.exprs.push(out);
            }
        }

        let src_decls = std::mem::take(&mut src.decls);
        dst.decls.reserve(src_decls.len());
        for mut d in src_decls {
            self.remap_decl(&mut d);
            let id = DeclId(dst.decls.len() as u32);
            dst.decl_by_name.entry(d.name()).or_insert(id);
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
        Ok((start, first_block))
    }

    fn remap_checks(&self, checks: &mut [DeferredPropCheck]) {
        for c in checks {
            c.name = self.name(c.name);
            c.ty = self.expr(c.ty);
        }
    }
}

pub(super) struct DecodedShard {
    pub(super) arena: GlobalArena,
    pub(super) bytes: u64,
    pub(super) constants: usize,
    pub(super) upgrades: usize,
    pub(super) has_private: bool,
}

pub(super) struct MergedClosure {
    pub(super) arena: GlobalArena,
    pub(super) total_bytes: u64,
    pub(super) constants: usize,
    pub(super) upgrades: usize,
    pub(super) cross_module_upgrades: usize,
    pub(super) private_files: usize,
}

struct RangeArena {
    arena: GlobalArena,
    first_module: usize,
    decl_origins: Vec<(u32, usize)>,
    deferred_prop_checks: Vec<DeferredPropCheck>,
    upgraded_from_axiom: Vec<DeferredPropCheck>,
    bytes: u64,
    constants: usize,
    upgrades: usize,
    cross_module_upgrades: usize,
    private_files: usize,
}

impl RangeArena {
    fn from_single(module: usize, shard: DecodedShard) -> Self {
        let decl_origins = if shard.arena.num_decls() > 0 {
            vec![(0, module)]
        } else {
            Vec::new()
        };
        Self {
            arena: shard.arena,
            first_module: module,
            decl_origins,
            deferred_prop_checks: Vec::new(),
            upgraded_from_axiom: Vec::new(),
            bytes: shard.bytes,
            constants: shard.constants,
            upgrades: shard.upgrades,
            cross_module_upgrades: 0,
            private_files: usize::from(shard.has_private),
        }
    }

    fn with_capacity(first_module: usize, caps: (usize, usize, usize, usize)) -> Self {
        Self {
            arena: GlobalArena::with_capacity_uninterned_exprs(caps.0, caps.1, caps.2, caps.3),
            first_module,
            decl_origins: Vec::new(),
            deferred_prop_checks: Vec::new(),
            upgraded_from_axiom: Vec::new(),
            bytes: 0,
            constants: 0,
            upgrades: 0,
            cross_module_upgrades: 0,
            private_files: 0,
        }
    }

    fn merge_range(
        &mut self,
        dst_is_global_prefix: bool,
        mut src: RangeArena,
        buf: &mut RemapBuf,
    ) -> std::result::Result<(), (usize, KernelError)> {
        self.bytes = self.bytes.checked_add(src.bytes).ok_or_else(|| {
            (
                src.first_module,
                KernelError::new("olean_format", "closure size overflow"),
            )
        })?;
        self.constants += src.constants;
        self.upgrades += src.upgrades;
        self.cross_module_upgrades += src.cross_module_upgrades;
        self.private_files += src.private_files;

        if src.arena.num_names() == 1
            && src.arena.num_levels() == 1
            && src.arena.num_exprs() == 0
            && src.arena.num_decls() == 0
        {
            return Ok(());
        }

        let (start, first_block) = buf
            .remap_into(&mut self.arena, src.arena)
            .map_err(|e| (src.first_module, e))?;
        buf.remap_checks(&mut src.deferred_prop_checks);
        buf.remap_checks(&mut src.upgraded_from_axiom);

        let mut earliest_err: Option<(usize, KernelError)> = None;
        let record_err = |slot: &mut Option<(usize, KernelError)>, m: usize, e: KernelError| {
            if slot.as_ref().is_none_or(|(prev, _)| m < *prev) {
                *slot = Some((m, e));
            }
        };

        for chk in src.deferred_prop_checks {
            match check_prop_cheap(&self.arena, chk.ty, start) {
                PropCheck::IsProp => {}
                PropCheck::NotProp => record_err(
                    &mut earliest_err,
                    chk.module,
                    KernelError::new("olean_duplicate_constant", self.arena.format_name(chk.name)),
                ),
                PropCheck::UnknownHead => {
                    if dst_is_global_prefix {
                        record_err(
                            &mut earliest_err,
                            chk.module,
                            KernelError::new(
                                "olean_duplicate_constant",
                                self.arena.format_name(chk.name),
                            ),
                        );
                    } else {
                        self.deferred_prop_checks.push(chk);
                    }
                }
            }
        }

        for upg in src.upgraded_from_axiom {
            if let Some(first_id) = self.arena.get_decl_id(upg.name) {
                if (first_id.0 as usize) < start {
                    if matches!(self.arena.get_decl(first_id), Decl::Axiom { .. }) {
                        match check_prop_cheap(&self.arena, upg.ty, start) {
                            PropCheck::IsProp => {}
                            PropCheck::NotProp => record_err(
                                &mut earliest_err,
                                upg.module,
                                KernelError::new(
                                    "olean_duplicate_constant",
                                    self.arena.format_name(upg.name),
                                ),
                            ),
                            PropCheck::UnknownHead => {
                                if dst_is_global_prefix {
                                    record_err(
                                        &mut earliest_err,
                                        upg.module,
                                        KernelError::new(
                                            "olean_duplicate_constant",
                                            self.arena.format_name(upg.name),
                                        ),
                                    );
                                } else {
                                    self.deferred_prop_checks.push(upg);
                                }
                            }
                        }
                    }
                    continue;
                }
            }
            if !dst_is_global_prefix {
                self.upgraded_from_axiom.push(upg);
            }
        }

        match merge_reexports_range(
            &mut self.arena,
            start,
            first_block,
            dst_is_global_prefix,
            &mut self.decl_origins,
            &src.decl_origins,
            &mut self.deferred_prop_checks,
            &mut self.upgraded_from_axiom,
        ) {
            Ok(merged_upgrades) => {
                self.cross_module_upgrades += merged_upgrades;
            }
            Err((m, e)) => {
                record_err(&mut earliest_err, m, e);
            }
        }

        if let Some(err) = earliest_err {
            return Err(err);
        }
        Ok(())
    }
}

fn partition_weighted<J>(
    jobs: Vec<J>,
    target_chunks: usize,
    weight: impl Fn(&J) -> usize,
) -> Vec<(usize, Vec<J>)> {
    let n = jobs.len();
    let chunks_count = target_chunks.clamp(1, n);
    let weights: Vec<usize> = jobs.iter().map(&weight).collect();
    let mut remaining_weight: usize = weights.iter().sum();
    let mut remaining_chunks = chunks_count;
    let mut iter = jobs.into_iter().zip(weights).enumerate();
    let mut out = Vec::with_capacity(chunks_count);

    // Keep the very first chunk small (1 module) so the ordered merger starts
    // immediately without waiting for a full batch to decode.
    if n > 2 && remaining_chunks > 1 {
        if let Some((idx, (job, w))) = iter.next() {
            remaining_weight = remaining_weight.saturating_sub(w);
            remaining_chunks -= 1;
            out.push((idx, vec![job]));
        }
    }

    while remaining_chunks > 0 {
        let target = remaining_weight.div_ceil(remaining_chunks);
        let mut group = Vec::new();
        let mut group_weight = 0usize;
        let mut first_idx = 0usize;
        let min_left_after = remaining_chunks - 1;
        for (idx, (job, w)) in iter.by_ref() {
            if group.is_empty() {
                first_idx = idx;
            }
            group.push(job);
            group_weight += w;
            let items_left = n - 1 - idx;
            if items_left == min_left_after
                || (group_weight >= target && items_left >= min_left_after)
            {
                break;
            }
        }
        remaining_weight = remaining_weight.saturating_sub(group_weight);
        remaining_chunks -= 1;
        out.push((first_idx, group));
    }
    out
}

fn build_chunk<J>(
    first_module: usize,
    jobs: Vec<J>,
    is_global_prefix: bool,
    decode: &(impl Fn(usize, J) -> Result<DecodedShard> + Sync),
    buf: &mut RemapBuf,
) -> std::result::Result<RangeArena, (usize, KernelError)> {
    let mut iter = jobs.into_iter().enumerate();
    let (_, first_job) = iter.next().expect("non-empty chunk");
    let first = decode(first_module, first_job).map_err(|e| (first_module, e))?;
    let mut range = RangeArena::from_single(first_module, first);
    for (offset, job) in iter {
        let mod_idx = first_module + offset;
        let shard = decode(mod_idx, job).map_err(|e| (mod_idx, e))?;
        range.merge_range(
            is_global_prefix,
            RangeArena::from_single(mod_idx, shard),
            buf,
        )?;
    }
    Ok(range)
}

/// Decode and associatively merge modules in contiguous topological sub-ranges.
///
/// Workers decode and locally reduce contiguous chunks within a bounded memory window
/// while also performing bounded adjacent-pair tree reductions on waiting chunks;
/// the merger thread absorbs completed ranges into one pre-sized `GlobalArena` in exact
/// topological order and drops each consumed range immediately to keep peak RSS low.
pub(super) fn load_and_merge_ranges<J: Send>(
    load_order: &[String],
    jobs: Vec<J>,
    threads: usize,
    weight: impl Fn(&J) -> usize,
    decode: impl Fn(usize, J) -> Result<DecodedShard> + Sync,
    final_capacity: impl Fn(bool) -> (usize, usize, usize, usize),
) -> Result<MergedClosure> {
    let n = jobs.len();
    if n == 0 {
        return Ok(MergedClosure {
            arena: GlobalArena::new_uninterned(),
            total_bytes: 0,
            constants: 0,
            upgrades: 0,
            cross_module_upgrades: 0,
            private_files: 0,
        });
    }
    if n == 1 {
        let job = jobs.into_iter().next().expect("single job");
        let shard = decode(0, job).map_err(|e| context(&load_order[0], e))?;
        return Ok(MergedClosure {
            arena: shard.arena,
            total_bytes: shard.bytes,
            constants: shard.constants,
            upgrades: shard.upgrades,
            cross_module_upgrades: 0,
            private_files: usize::from(shard.has_private),
        });
    }
    if threads <= 1 {
        let mut buf = RemapBuf::new();
        let mut iter = jobs.into_iter().enumerate();
        let (_, first_job) = iter.next().expect("first job");
        let first = decode(0, first_job).map_err(|e| context(&load_order[0], e))?;
        let mut acc = RangeArena::with_capacity(0, final_capacity(first.has_private));
        acc.merge_range(true, RangeArena::from_single(0, first), &mut buf)
            .map_err(|(m, e)| context(&load_order[m], e))?;
        for (idx, job) in iter {
            let shard = decode(idx, job).map_err(|e| context(&load_order[idx], e))?;
            acc.merge_range(true, RangeArena::from_single(idx, shard), &mut buf)
                .map_err(|(m, e)| context(&load_order[m], e))?;
        }
        return Ok(MergedClosure {
            arena: acc.arena,
            total_bytes: acc.bytes,
            constants: acc.constants,
            upgrades: acc.upgrades,
            cross_module_upgrades: acc.cross_module_upgrades,
            private_files: acc.private_files,
        });
    }

    let target_chunks = (n / 5).clamp(threads.saturating_mul(2), 400).min(n);
    let partitioned = partition_weighted(jobs, target_chunks, weight);
    let num_chunks = partitioned.len();
    let window = threads.saturating_mul(2).max(2).min(num_chunks);
    const MAX_REDUCE_SPAN: usize = 2;

    enum Slot {
        Pending,
        Ready(usize, Box<RangeArena>),
        Failed(usize, KernelError),
    }

    struct Pool<J> {
        chunks: Vec<Option<(usize, Vec<J>)>>,
        slots: Vec<Slot>,
        next_decode: usize,
        next_merge: usize,
        active_workers: usize,
        earliest_err_chunk: usize,
        aborted: bool,
    }

    let pool = Mutex::new(Pool {
        chunks: partitioned.into_iter().map(Some).collect(),
        slots: (0..num_chunks).map(|_| Slot::Pending).collect(),
        next_decode: 0,
        next_merge: 0,
        active_workers: 0,
        earliest_err_chunk: num_chunks,
        aborted: false,
    });
    let cv = Condvar::new();

    enum WorkerTask<J> {
        Decode {
            chunk_idx: usize,
            first_module: usize,
            jobs: Vec<J>,
        },
        Reduce {
            left_idx: usize,
            end_idx: usize,
            left: Box<RangeArena>,
            right: Box<RangeArena>,
        },
    }

    let take_work = |allow_reduce: bool, block: bool| -> Option<WorkerTask<J>> {
        let mut p = pool.lock().expect("merge pool");
        loop {
            if p.aborted || p.next_merge >= num_chunks {
                return None;
            }
            if p.next_decode < p.earliest_err_chunk
                && p.next_decode < p.next_merge.saturating_add(window)
            {
                let chunk_idx = p.next_decode;
                p.next_decode += 1;
                p.active_workers += 1;
                let (first_module, chunk_jobs) =
                    p.chunks[chunk_idx].take().expect("scheduled chunk");
                return Some(WorkerTask::Decode {
                    chunk_idx,
                    first_module,
                    jobs: chunk_jobs,
                });
            }
            if allow_reduce {
                // Leave slots[next_merge] and slots[next_merge + 1] untouched so the
                // ordered merger never stalls behind an in-progress pair reduction.
                let start_scan = p.next_merge.saturating_add(2);
                let limit = p.earliest_err_chunk;
                let mut found = None;
                let mut i = start_scan;
                while i < limit {
                    if let Slot::Ready(mid, _) = &p.slots[i] {
                        let mid = *mid;
                        if mid < limit {
                            if let Slot::Ready(end, _) = &p.slots[mid] {
                                let end = *end;
                                if end <= limit && end - i <= MAX_REDUCE_SPAN {
                                    found = Some((i, mid, end));
                                    break;
                                }
                            }
                        }
                        i = mid;
                    } else {
                        i += 1;
                    }
                }
                if let Some((left_idx, mid_idx, end_idx)) = found {
                    let Slot::Ready(_, left) =
                        std::mem::replace(&mut p.slots[left_idx], Slot::Pending)
                    else {
                        unreachable!()
                    };
                    let Slot::Ready(_, right) =
                        std::mem::replace(&mut p.slots[mid_idx], Slot::Pending)
                    else {
                        unreachable!()
                    };
                    p.active_workers += 1;
                    return Some(WorkerTask::Reduce {
                        left_idx,
                        end_idx,
                        left,
                        right,
                    });
                }
            }
            if !block {
                return None;
            }
            if p.next_decode >= p.earliest_err_chunk && p.active_workers == 0 {
                return None;
            }
            p = cv.wait(p).expect("merge pool wait");
        }
    };

    struct WorkerPanicGuard<'a, J> {
        pool: &'a Mutex<Pool<J>>,
        cv: &'a Condvar,
        in_task: bool,
        armed: bool,
    }
    impl<J> Drop for WorkerPanicGuard<'_, J> {
        fn drop(&mut self) {
            if self.armed {
                let mut p = match self.pool.lock() {
                    Ok(guard) => guard,
                    Err(poisoned) => poisoned.into_inner(),
                };
                if self.in_task {
                    p.active_workers = p.active_workers.saturating_sub(1);
                }
                p.aborted = true;
                self.cv.notify_all();
            }
        }
    }

    let finish_task = |slot_idx: usize,
                       end_idx: usize,
                       res: std::result::Result<Box<RangeArena>, (usize, KernelError)>,
                       task_guard: &mut WorkerPanicGuard<'_, J>| {
        let mut p = pool.lock().expect("merge pool");
        p.active_workers -= 1;
        task_guard.armed = false;
        match res {
            Ok(range) => {
                p.slots[slot_idx] = Slot::Ready(end_idx, range);
            }
            Err((mod_idx, err)) => {
                p.slots[slot_idx] = Slot::Failed(mod_idx, err);
                if slot_idx < p.earliest_err_chunk {
                    p.earliest_err_chunk = slot_idx;
                }
            }
        }
        cv.notify_all();
    };

    let run_task = |task: WorkerTask<J>, buf: &mut RemapBuf| {
        let mut task_guard = WorkerPanicGuard {
            pool: &pool,
            cv: &cv,
            in_task: true,
            armed: true,
        };
        match task {
            WorkerTask::Decode {
                chunk_idx,
                first_module,
                jobs,
            } => {
                let res =
                    build_chunk(first_module, jobs, chunk_idx == 0, &decode, buf).map(Box::new);
                finish_task(chunk_idx, chunk_idx + 1, res, &mut task_guard);
            }
            WorkerTask::Reduce {
                left_idx,
                end_idx,
                mut left,
                right,
            } => {
                let res = left.merge_range(false, *right, buf).map(|()| left);
                finish_task(left_idx, end_idx, res, &mut task_guard);
            }
        }
    };

    let workers = (threads - 1).min(num_chunks);
    let mut main_buf = RemapBuf::new();
    let mut final_acc: Option<RangeArena> = None;

    thread::scope(|scope| -> Result<()> {
        let mut handles = Vec::with_capacity(workers);
        for _ in 0..workers {
            match thread::Builder::new().spawn_scoped(scope, || {
                let mut worker_guard = WorkerPanicGuard {
                    pool: &pool,
                    cv: &cv,
                    in_task: false,
                    armed: true,
                };
                let mut buf = RemapBuf::new();
                while let Some(task) = take_work(true, true) {
                    run_task(task, &mut buf);
                }
                worker_guard.armed = false;
            }) {
                Ok(h) => handles.push(h),
                Err(_) => break,
            }
        }

        let mut main_guard = WorkerPanicGuard {
            pool: &pool,
            cv: &cv,
            in_task: false,
            armed: true,
        };
        let merge_result: Result<()> = (|| {
            loop {
                enum Next {
                    Done,
                    Aborted,
                    Ready(Box<RangeArena>),
                    Failed(usize, KernelError),
                    Steal,
                }
                let next = {
                    let mut p = pool.lock().expect("merge pool");
                    loop {
                        if p.aborted {
                            break Next::Aborted;
                        }
                        if p.next_merge >= num_chunks {
                            break Next::Done;
                        }
                        let cur = p.next_merge;
                        match std::mem::replace(&mut p.slots[cur], Slot::Pending) {
                            Slot::Ready(end, range) => {
                                p.next_merge = end;
                                cv.notify_all();
                                break Next::Ready(range);
                            }
                            Slot::Failed(mod_idx, err) => {
                                p.aborted = true;
                                cv.notify_all();
                                break Next::Failed(mod_idx, err);
                            }
                            Slot::Pending => {
                                if (cur > 0 || handles.is_empty())
                                    && p.next_decode < p.earliest_err_chunk
                                    && p.next_decode < p.next_merge.saturating_add(window)
                                {
                                    break Next::Steal;
                                }
                                p = cv.wait(p).expect("merge wait");
                            }
                        }
                    }
                };
                match next {
                    Next::Done | Next::Aborted => break,
                    Next::Failed(mod_idx, err) => return Err(context(&load_order[mod_idx], err)),
                    Next::Steal => {
                        if let Some(task) = take_work(false, false) {
                            run_task(task, &mut main_buf);
                        }
                    }
                    Next::Ready(range) => {
                        let acc = match &mut final_acc {
                            Some(acc) => acc,
                            None => {
                                let caps = final_capacity(range.private_files > 0);
                                final_acc.insert(RangeArena::with_capacity(0, caps))
                            }
                        };
                        if let Err((mod_idx, err)) = acc.merge_range(true, *range, &mut main_buf) {
                            let mut p = pool.lock().expect("merge pool");
                            p.aborted = true;
                            cv.notify_all();
                            return Err(context(&load_order[mod_idx], err));
                        }
                    }
                }
            }
            Ok(())
        })();
        main_guard.armed = false;

        {
            let mut p = pool.lock().expect("merge pool");
            p.aborted = true;
            cv.notify_all();
        }
        for h in handles {
            h.join().expect("merge worker panicked");
        }
        merge_result
    })?;

    let acc = final_acc.expect("non-empty closure");
    Ok(MergedClosure {
        arena: acc.arena,
        total_bytes: acc.bytes,
        constants: acc.constants,
        upgrades: acc.upgrades,
        cross_module_upgrades: acc.cross_module_upgrades,
        private_files: acc.private_files,
    })
}

/// Read each reachable file once. Zero threads selects the host's available parallelism.
/// No partially decoded environment escapes if any dependency fails.
pub fn load_module_closure_parallel(
    search: &OleanSearchPath,
    entries: &[impl AsRef<str>],
    options: LoadOptions,
    num_threads: usize,
) -> Result<(GlobalArena, ModuleClosureSummary)> {
    load_module_closure_parallel_with_digests(search, entries, options, num_threads, None)
}

/// Read each reachable file once, optionally recording exact SHA-256 digests of the decoded
/// `.olean` buffers for zero-TOCTOU receipt generation.
pub fn load_module_closure_parallel_with_digests(
    search: &OleanSearchPath,
    entries: &[impl AsRef<str>],
    options: LoadOptions,
    num_threads: usize,
    digests: Option<&mut Vec<LoadedInputDigest>>,
) -> Result<(GlobalArena, ModuleClosureSummary)> {
    let start = Instant::now();
    let threads = clamp_loader_threads(num_threads);
    let cache = ResolveCache::new(search);
    let mut files = discover(entries, threads, |n| read(&cache, n));
    let load_order = postorder(&files, entries, options)?;
    let loading = Instant::now();
    let mut public_bytes = 0usize;
    let mut jobs = Vec::with_capacity(load_order.len());
    for name in &load_order {
        let file = files.remove(name).expect("discovered module")?;
        public_bytes = public_bytes.saturating_add(file.bytes.len());
        jobs.push(file.bytes);
    }
    drop(files);
    let digest_sink = digests
        .as_ref()
        .map(|_| Mutex::new(Vec::<LoadedInputDigest>::with_capacity(load_order.len())));
    let merged_res = load_and_merge_ranges(
        &load_order,
        jobs,
        threads,
        |bytes| bytes.len().max(4096),
        |idx, bytes| {
            let len = bytes.len() as u64;
            if let Some(sink) = digest_sink.as_ref() {
                let sha256 = crate::receipt::sha256_hex(&bytes);
                sink.lock()
                    .expect("public digest sink")
                    .push(LoadedInputDigest {
                        module: load_order[idx].clone(),
                        kind: "olean",
                        ext: "olean",
                        bytes: len,
                        sha256,
                    });
            }
            let mut local = GlobalArena::new_uninterned();
            let stats = load_olean_into_arena(&bytes, &mut local)?;
            Ok(DecodedShard {
                arena: local,
                bytes: len,
                constants: stats.constants,
                upgrades: 0,
                has_private: false,
            })
        },
        |_has_private| {
            (
                (public_bytes / 512).min(4 << 20),
                load_order.len().clamp(64, 4096),
                (public_bytes / 48).min(16 << 20),
                (public_bytes / 1600).min(2 << 20),
            )
        },
    );
    if let (Some(out), Some(sink)) = (digests, digest_sink) {
        out.extend(sink.into_inner().expect("public digest sink"));
    }
    let merged = merged_res?;
    let end = Instant::now();
    let summary = ModuleClosureSummary {
        modules: load_order.len(),
        load_order,
        total_bytes: merged.total_bytes,
        constants: merged.constants,
        unique_constants: merged.arena.num_decls(),
        expr_nodes: merged.arena.num_exprs(),
        cross_module_upgrades: merged.cross_module_upgrades,
        pre_sorted: false,
        discovery_time: loading - start,
        loading_time: end - loading,
        elapsed: end - start,
    };
    Ok((merged.arena, summary))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merging_ranges_relocates_cached_body_heads_at_every_stage() {
        use crate::types::{BinderInfo, DefinitionSafety, ReducibilityHints};

        let mut src = GlobalArena::new();
        let target = src.intern_name_str(NameId::ANONYMOUS, "target");
        let wrapper = src.intern_name_str(NameId::ANONYMOUS, "wrapper");
        let identity = src.intern_name_str(NameId::ANONYMOUS, "identity");
        let prop = src.intern_sort(LevelId::ZERO);
        let b0 = src.intern_bvar(0);
        let fn_ty = src.intern_forall(NameId::ANONYMOUS, prop, prop, BinderInfo::Default);
        src.push_decl(Decl::Axiom {
            name: target,
            level_params: Box::new([]),
            ty: fn_ty,
            is_unsafe: false,
        });
        let head = src.intern_const(target, &[]);
        let app = src.intern_app(head, b0);
        let body = src.intern_mdata(app);
        let wrapper_val = src.intern_lam(NameId::ANONYMOUS, prop, body, BinderInfo::Default);
        let identity_val = src.intern_lam(NameId::ANONYMOUS, prop, b0, BinderInfo::Default);
        for (name, val) in [(wrapper, wrapper_val), (identity, identity_val)] {
            src.push_decl(Decl::Definition {
                name,
                level_params: Box::new([]),
                ty: fn_ty,
                val,
                hints: ReducibilityHints::Regular(1),
                safety: DefinitionSafety::Safe,
                all: Box::new([name]),
            });
        }

        // Pairwise parallel loading merges already-merged ranges. Force a new
        // name layout at each level and check against the actual destination
        // names, not the source numeric IDs or the remapper's own expectations.
        for stage in 0..3 {
            let src_wrapper = src.get_decl(
                src.get_decl_id(src.lookup_name_str(NameId::ANONYMOUS, "wrapper").unwrap())
                    .unwrap(),
            );
            let source_target = src.lookup_name_str(NameId::ANONYMOUS, "target").unwrap();
            let Decl::Definition { val: src_val, .. } = *src_wrapper else {
                panic!("wrapper must be Definition");
            };
            let _ = src_val;
            let mut dst = GlobalArena::new();
            for i in 0..src.names.len() + 19 {
                dst.intern_name_str(NameId::ANONYMOUS, &format!("padding_{stage}_{i}"));
            }
            RemapBuf::new().remap_into(&mut dst, src).unwrap();
            let expected = dst.lookup_name_str(NameId::ANONYMOUS, "target").unwrap();
            assert_ne!(
                source_target, expected,
                "test must exercise NameId relocation"
            );
            let wrapper_id = dst
                .get_decl_id(dst.lookup_name_str(NameId::ANONYMOUS, "wrapper").unwrap())
                .unwrap();
            let Decl::Definition { val, .. } = *dst.get_decl(wrapper_id) else {
                panic!("wrapper must be Definition");
            };
            let lam = dst.get_expr(val);
            assert_eq!(lam.tag, ExprTag::Lam);
            let mdata = dst.get_expr(ExprId(lam.b));
            assert_eq!(mdata.tag, ExprTag::MData);
            let app = dst.get_expr(ExprId(mdata.a));
            assert_eq!(app.tag, ExprTag::App);
            let head = dst.get_expr(ExprId(app.a));
            assert_eq!(head.tag, ExprTag::Const);
            assert_eq!(NameId(head.a), expected);
            let identity_id = dst
                .get_decl_id(dst.lookup_name_str(NameId::ANONYMOUS, "identity").unwrap())
                .unwrap();
            assert!(matches!(dst.get_decl(identity_id), Decl::Definition { .. }));
            src = dst;
        }
    }

    #[test]
    fn repeated_imports_schedule_one_read_per_logical_module() {
        // Empty v2 metadata; supply the graph separately to count reader invocations.
        let base = 0x8000u64;
        let mut b = vec![0; 176];
        b[..6].copy_from_slice(b"olean\x02");
        b[80..88].copy_from_slice(&base.to_le_bytes());
        b[88..96].copy_from_slice(&(base + 120).to_le_bytes());
        b[100] = 1;
        b[103] = 246;
        b[124] = 56;
        b[126] = 5;
        b[128..136].copy_from_slice(&(base + 96).to_le_bytes());
        let calls = Mutex::new(HashMap::new());
        let files = discover(&["Root", "Root"], 4, |name| {
            *calls.lock().unwrap().entry(name.to_string()).or_insert(0) += 1;
            let mut meta = metadata(Cursor::new(&b), b.len() as u64)?;
            let deps: &[&str] = match name {
                "Root" => &["A", "B", "A"],
                "A" | "B" => &["Leaf"],
                _ => &[],
            };
            meta.imports = deps.iter().map(|s| s.to_string()).collect();
            Ok(Buffered {
                path: std::path::PathBuf::new(),
                bytes: b.clone(),
                meta,
            })
        });
        assert_eq!(files.len(), 4);
        assert!(calls
            .into_inner()
            .unwrap()
            .values()
            .all(|&count| count == 1));
        assert_eq!(
            postorder(&files, &["Root"], LoadOptions::default()).unwrap(),
            ["Leaf", "A", "B", "Root"]
        );
    }

    #[test]
    fn discover_empty_and_single_frontier_stay_on_caller_thread() {
        let caller = thread::current().id();
        let make_buf = |deps: &[&str]| {
            let base = 0x8000u64;
            let mut b = vec![0; 176];
            b[..6].copy_from_slice(b"olean\x02");
            b[80..88].copy_from_slice(&base.to_le_bytes());
            b[88..96].copy_from_slice(&(base + 120).to_le_bytes());
            b[100] = 1;
            b[103] = 246;
            b[124] = 56;
            b[126] = 5;
            b[128..136].copy_from_slice(&(base + 96).to_le_bytes());
            let mut meta = metadata(Cursor::new(&b), b.len() as u64).unwrap();
            meta.imports = deps.iter().map(|s| (*s).to_string()).collect();
            Ok(Buffered {
                path: std::path::PathBuf::new(),
                bytes: b,
                meta,
            })
        };

        let empty: [&str; 0] = [];
        assert!(discover(&empty, 4, |_| panic!("empty discover must not read")).is_empty());

        for entries in [&["Solo"][..], &["Solo", "Solo"][..]] {
            let seen = Mutex::new(Vec::new());
            let files = discover(entries, 4, |name| {
                seen.lock().unwrap().push(thread::current().id());
                assert_eq!(name, "Solo");
                make_buf(&[])
            });
            assert_eq!(files.len(), 1);
            assert_eq!(*seen.lock().unwrap(), vec![caller]);
        }

        let seen_chain = Mutex::new(Vec::new());
        let chain = discover(&["A"], 4, |name| {
            seen_chain.lock().unwrap().push(thread::current().id());
            match name {
                "A" => make_buf(&["B"]),
                "B" => make_buf(&[]),
                other => panic!("unexpected module {other}"),
            }
        });
        assert_eq!(chain.len(), 2);
        assert_eq!(*seen_chain.lock().unwrap(), vec![caller, caller]);
    }

    #[test]
    fn issue269_load_and_merge_ranges_worker_panic_does_not_deadlock() {
        use std::sync::mpsc;
        use std::time::Duration;

        let (tx, rx) = mpsc::channel();
        let handle = thread::spawn(move || {
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let load_order: Vec<String> = (0..6).map(|i| format!("Mod{i}")).collect();
                let jobs: Vec<usize> = (0..6).collect();
                let _ = load_and_merge_ranges(
                    &load_order,
                    jobs,
                    3,
                    |_| 4096,
                    |idx, _job| {
                        if idx == 1 {
                            panic!("simulated decode worker panic");
                        }
                        Ok(DecodedShard {
                            arena: GlobalArena::new_uninterned(),
                            bytes: 64,
                            constants: 0,
                            upgrades: 0,
                            has_private: false,
                        })
                    },
                    |_| (16, 16, 16, 16),
                );
            }));
            let _ = tx.send(res.is_err());
        });

        match rx.recv_timeout(Duration::from_secs(3)) {
            Ok(panicked) => {
                handle.join().expect("wrapper thread joined");
                assert!(
                    panicked,
                    "worker panic must propagate instead of succeeding"
                );
            }
            Err(_) => {
                panic!("load_and_merge_ranges deadlocked when a worker thread panicked");
            }
        }
    }
}
