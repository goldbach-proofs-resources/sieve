#![forbid(unsafe_code)]

//! Gruszka-style lazy proof-block materialization and check-and-reclaim `.olean` loader (`#172`).
//!
//! Instead of buffering every `.olean`/`.olean.private` file and retaining every `Decl::Theorem`
//! proof term (`val`) in `GlobalArena` across an entire library closure (which dominates RSS on
//! large `Std`/`Mathlib` closures), this module:
//! 1. Discovers the module import DAG using streaming header reads (zero `.olean` payload retention);
//! 2. Streams modules in memory-budgeted topological waves;
//! 3. Copies only persistent signatures, unfoldable definitions, inductives, and theorem stubs
//!    before taking `GlobalArena::checkpoint()`;
//! 4. Materializes each wave's theorem proof bodies strictly above the checkpoint, invokes the
//!    caller's verification hook on the full proof-bearing declarations, and immediately demotes
//!    verified theorems back to proof-stripped stubs + `GlobalArena::rollback(proof_ckpt)`.

use super::{
    olean::{load_olean_into_arena, lower_private_parts},
    olean_fast::{discover_generic, postorder_generic},
    olean_loader::{
        clamp_loader_threads, context, merge_reexports, metadata_with_private,
        open_regular_contained_file, read_exact_file, LoadOptions, LoadedInputDigest, Metadata,
        OleanSearchPath, ResolveCache, Toolchain,
    },
    olean_private::{
        inspect_module_metadata_with_sidecars, read_sibling_bytes_matching_identity, FileIdentity,
    },
};
use crate::arena::intern::{GlobalArena, InductiveBlockSpan};
use crate::types::*;
use rustc_hash::{FxHashMap, FxHashSet};
use std::{
    io::Cursor,
    path::PathBuf,
    sync::Mutex,
    thread,
    time::{Duration, Instant},
};

type Result<T> = std::result::Result<T, KernelError>;

const DEFAULT_WAVE_BUDGET_BYTES: u64 = 32 * 1024 * 1024;

/// Configuration for streaming wave-batched lazy proof materialization.
#[derive(Clone, Debug)]
pub struct LazyLoadOptions {
    pub base: LoadOptions,
    /// Target byte budget of `.olean` + sidecar inputs decoded per topological wave.
    pub wave_budget_bytes: u64,
    /// Load `.olean.private` / `.olean.server` sidecars when present.
    pub include_private: bool,
    /// Overlap decoding of wave `i + 1` in a bounded 1-wave background prefetch thread
    /// while wave `i` is verified (`threads >= 2` only).
    pub prefetch_next_wave: bool,
}

impl Default for LazyLoadOptions {
    fn default() -> Self {
        Self {
            base: LoadOptions::default(),
            wave_budget_bytes: DEFAULT_WAVE_BUDGET_BYTES,
            include_private: true,
            prefetch_next_wave: false,
        }
    }
}

/// Lightweight streaming discovery record for a single `.olean` module (no file bytes retained).
#[derive(Clone, Debug)]
pub struct LazyModuleEntry {
    pub name: String,
    pub public_path: PathBuf,
    pub has_private: bool,
    pub public_bytes: u64,
    pub private_bytes: u64,
    pub server_bytes: u64,
    pub imports: Vec<String>,
    canonical_root: PathBuf,
    public_id: Option<FileIdentity>,
    private_id: Option<FileIdentity>,
    server_id: Option<FileIdentity>,
    has_server: bool,
    toolchain: Toolchain,
    is_module: bool,
    import_flags: u8,
}

impl LazyModuleEntry {
    #[inline]
    pub fn total_bytes(&self) -> u64 {
        self.public_bytes
            .saturating_add(self.private_bytes)
            .saturating_add(self.server_bytes)
    }
}

/// Topologically ordered discovery plan produced without retaining `.olean` payloads in RAM.
#[derive(Clone, Debug)]
pub struct LazyClosurePlan {
    pub load_order: Vec<LazyModuleEntry>,
    pub total_public_bytes: u64,
    pub total_private_bytes: u64,
    pub discovery_time: Duration,
}

/// Per-wave materialization and immediate proof-block reclamation telemetry.
#[derive(Clone, Debug, Default)]
pub struct LazyWaveReport {
    pub wave_index: usize,
    pub modules: usize,
    pub wave_bytes: u64,
    pub persistent_decls_added: usize,
    pub theorems_materialized: usize,
    pub exprs_before_wave: usize,
    pub exprs_peak_in_wave: usize,
    pub exprs_after_reclaim: usize,
    pub exprs_reclaimed: usize,
}

/// Summary of a complete streaming lazy proof-block load & check-and-reclaim run.
#[derive(Clone, Debug, Default)]
pub struct LazyClosureSummary {
    pub modules: usize,
    pub waves: usize,
    pub total_bytes: u64,
    pub private_files_loaded: usize,
    pub total_decls: usize,
    pub theorems_verified_and_stripped: usize,
    pub peak_expr_nodes: usize,
    pub retained_expr_nodes: usize,
    pub total_exprs_reclaimed: usize,
    pub discovery_time: Duration,
    pub loading_time: Duration,
    pub elapsed: Duration,
    pub wave_reports: Vec<LazyWaveReport>,
}

impl LazyClosureSummary {
    /// Fraction of cumulative materialized expression nodes reclaimed by stripping verified proofs.
    pub fn reclaim_ratio(&self) -> f64 {
        let total = self.retained_expr_nodes + self.total_exprs_reclaimed;
        if total == 0 {
            0.0
        } else {
            self.total_exprs_reclaimed as f64 / total as f64
        }
    }
}

/// Stage passed to `load_closure_lazy_with_two_phase_hook`:
/// - `Durable`: invoked BEFORE `proof_ckpt` while `arena` contains only persistent declarations
///   and proof-stripped theorem stubs (safe to retain in `MonotonicSessionCache` across waves).
/// - `Theorems`: invoked AFTER `proof_ckpt` while wave theorem proof bodies are materialized
///   (ephemeral cache entries must be evicted via `retain_below` before Phase-D rollback).
#[derive(Clone, Debug)]
pub enum LazyWaveStage<'a> {
    Durable(LazyDurableWaveContext<'a>),
    Theorems(LazyWaveContext<'a>),
}

/// Metadata passed to a per-wave durable verification hook BEFORE wave theorem proofs are materialized.
///
/// At this point `arena.decls[wave_decl_start..wave_decl_end]` is topologically ordered and
/// contains only persistent declarations and proof-stripped theorem stubs (`ExprId < proof_ckpt`).
#[derive(Clone, Debug)]
pub struct LazyDurableWaveContext<'a> {
    pub wave_index: usize,
    pub module_names: &'a [String],
    pub wave_decl_start: usize,
    pub wave_decl_end: usize,
}

/// Metadata passed to a per-wave verification hook while wave theorem proofs are materialized.
#[derive(Clone, Debug)]
pub struct LazyWaveContext<'a> {
    pub wave_index: usize,
    pub module_names: &'a [String],
    pub wave_decl_start: usize,
    pub wave_decl_end: usize,
    pub proof_ckpt_exprs: usize,
    pub materialized_theorem_slots: &'a [usize],
    /// Duplicate / re-exported `Decl::Theorem` proof bodies in this wave (same-wave or
    /// cross-wave) whose signature matches an already-materialized or already-verified theorem
    /// slot; must also be cycle-checked, typechecked, and axiom-audited before Phase-D rollback.
    pub extra_theorems: &'a [Decl],
}

struct DiscoveredMeta {
    entry: LazyModuleEntry,
    meta: Metadata,
}

fn inspect_module_metadata(
    cache: &ResolveCache<'_>,
    module: &str,
    include_private: bool,
) -> Result<DiscoveredMeta> {
    let (path, meta, sidecar) =
        inspect_module_metadata_with_sidecars(cache, module, include_private)?;
    let entry = LazyModuleEntry {
        name: module.to_owned(),
        public_path: path,
        has_private: sidecar.has_private,
        public_bytes: sidecar.public_bytes,
        private_bytes: sidecar.private_bytes,
        server_bytes: sidecar.server_bytes,
        imports: meta.imports.clone(),
        canonical_root: sidecar.canonical_root,
        public_id: sidecar.public_id,
        private_id: sidecar.private_id,
        server_id: sidecar.server_id,
        has_server: sidecar.has_server,
        toolchain: meta.toolchain.clone(),
        is_module: meta.is_module,
        import_flags: meta.import_flags,
    };
    Ok(DiscoveredMeta { entry, meta })
}

/// Discover the complete transitive import DAG and topological load order without retaining
/// `.olean` or `.olean.private` byte buffers in memory.
pub fn plan_lazy_closure(
    search: &OleanSearchPath,
    entries: &[impl AsRef<str>],
    options: &LazyLoadOptions,
    num_threads: usize,
) -> Result<LazyClosurePlan> {
    let start = Instant::now();
    let threads = clamp_loader_threads(num_threads);
    let cache = ResolveCache::new(search);
    let include_private = options.include_private;

    let mut discovered = discover_generic(
        entries,
        threads,
        |name| inspect_module_metadata(&cache, name, include_private),
        |dm| &dm.meta.imports,
    );
    let order_names =
        postorder_generic(&discovered, entries, options.base.strict_toolchain, |dm| {
            &dm.meta
        })?;

    let mut total_public_bytes = 0u64;
    let mut total_private_bytes = 0u64;
    let mut load_order = Vec::with_capacity(order_names.len());
    for name in order_names {
        let dm = discovered.remove(&name).expect("ordered module present")?;
        total_public_bytes = total_public_bytes.saturating_add(dm.entry.public_bytes);
        total_private_bytes = total_private_bytes
            .saturating_add(dm.entry.private_bytes)
            .saturating_add(dm.entry.server_bytes);
        load_order.push(dm.entry);
    }

    Ok(LazyClosurePlan {
        load_order,
        total_public_bytes,
        total_private_bytes,
        discovery_time: start.elapsed(),
    })
}

/// Partition topological module order into contiguous byte-budgeted waves (≥ 1 module per wave).
pub fn partition_into_waves(
    entries: &[LazyModuleEntry],
    wave_budget_bytes: u64,
) -> Vec<std::ops::Range<usize>> {
    let budget = wave_budget_bytes.max(1);
    let mut waves = Vec::new();
    let mut start = 0usize;
    while start < entries.len() {
        let mut acc = 0u64;
        let mut end = start;
        while end < entries.len() {
            let sz = entries[end].total_bytes().max(4096);
            if end > start && acc.saturating_add(sz) > budget {
                break;
            }
            acc = acc.saturating_add(sz);
            end += 1;
        }
        waves.push(start..end);
        start = end;
    }
    waves
}

/// Iterative selective DAG copier from a decoded module shard `src` into persistent `dst`.
///
/// Retained under `#[cfg(test)]` for regression coverage of `GlobalArena::checkpoint`/`rollback`
/// against arbitrary interned DAGs; production `--lazy-proofs` uses parallel worker-side
/// [`split_lazy_module`] + O(1) bulk-append.
#[cfg(test)]
struct SelectiveRemap {
    names: Vec<u32>,
    levels: Vec<u32>,
    exprs: Vec<u32>,
    // Reuse traversal storage across all declaration roots of one shard.
    // All three stacks are drained before returning to the caller.
    name_chain: Vec<NameId>,
    level_stack: Vec<LevelId>,
    expr_stack: Vec<ExprId>,
    const_levels: Vec<LevelId>,
}

#[cfg(test)]
impl SelectiveRemap {
    fn new(src: &GlobalArena) -> Self {
        let mut names = vec![u32::MAX; src.num_names()];
        let mut levels = vec![u32::MAX; src.num_levels()];
        names[NameId::ANONYMOUS.0 as usize] = NameId::ANONYMOUS.0;
        levels[LevelId::ZERO.0 as usize] = LevelId::ZERO.0;
        Self {
            names,
            levels,
            exprs: vec![u32::MAX; src.num_exprs()],
            name_chain: Vec::new(),
            level_stack: Vec::new(),
            expr_stack: Vec::new(),
            const_levels: Vec::new(),
        }
    }

    fn copy_name(&mut self, src: &GlobalArena, dst: &mut GlobalArena, root: NameId) -> NameId {
        if self.names[root.0 as usize] != u32::MAX {
            return NameId(self.names[root.0 as usize]);
        }
        let mut cur = root;
        while self.names[cur.0 as usize] == u32::MAX {
            self.name_chain.push(cur);
            match src.get_name(cur) {
                NameNode::Anonymous => break,
                NameNode::Str { parent, .. } | NameNode::Num { parent, .. } => cur = *parent,
            }
        }
        while let Some(nid) = self.name_chain.pop() {
            let interned = match src.get_name(nid) {
                NameNode::Anonymous => NameId::ANONYMOUS,
                NameNode::Num { parent, n } => {
                    let p = NameId(self.names[parent.0 as usize]);
                    dst.intern_name_num(p, *n)
                }
                NameNode::Str { parent, s } => {
                    let p = NameId(self.names[parent.0 as usize]);
                    dst.intern_name_str(p, s)
                }
            };
            self.names[nid.0 as usize] = interned.0;
        }
        NameId(self.names[root.0 as usize])
    }

    fn copy_level(&mut self, src: &GlobalArena, dst: &mut GlobalArena, root: LevelId) -> LevelId {
        if self.levels[root.0 as usize] != u32::MAX {
            return LevelId(self.levels[root.0 as usize]);
        }
        self.level_stack.push(root);
        while let Some(&lid) = self.level_stack.last() {
            if self.levels[lid.0 as usize] != u32::MAX {
                self.level_stack.pop();
                continue;
            }
            let node = src.get_level(lid);
            let remapped = match node {
                LevelNode::Zero => LevelNode::Zero,
                LevelNode::Param(n) => LevelNode::Param(self.copy_name(src, dst, n)),
                LevelNode::Succ(a) => {
                    let child = self.levels[a.0 as usize];
                    if child == u32::MAX {
                        self.level_stack.push(a);
                        continue;
                    }
                    LevelNode::Succ(LevelId(child))
                }
                LevelNode::Max(a, b) | LevelNode::IMax(a, b) => {
                    let lhs = self.levels[a.0 as usize];
                    let rhs = self.levels[b.0 as usize];
                    if lhs == u32::MAX || rhs == u32::MAX {
                        if rhs == u32::MAX && a != b {
                            self.level_stack.push(b);
                        }
                        if lhs == u32::MAX {
                            self.level_stack.push(a);
                        }
                        continue;
                    }
                    if matches!(node, LevelNode::Max(..)) {
                        LevelNode::Max(LevelId(lhs), LevelId(rhs))
                    } else {
                        LevelNode::IMax(LevelId(lhs), LevelId(rhs))
                    }
                }
            };
            self.levels[lid.0 as usize] = dst.intern_level(remapped).0;
            self.level_stack.pop();
        }
        LevelId(self.levels[root.0 as usize])
    }

    fn copy_expr(&mut self, src: &GlobalArena, dst: &mut GlobalArena, root: ExprId) -> ExprId {
        if self.exprs[root.0 as usize] != u32::MAX {
            return ExprId(self.exprs[root.0 as usize]);
        }
        // Leave a parent on the stack only while its uncopied children are
        // processed, in source order. Leaves and fully shared applications
        // finish on the first visit, without a separate expansion frame.
        self.expr_stack.push(root);
        while let Some(&eid) = self.expr_stack.last() {
            if self.exprs[eid.0 as usize] != u32::MAX {
                self.expr_stack.pop();
                continue;
            }
            let e = src.get_expr(eid);
            let out = match e.tag {
                ExprTag::BVar => dst.push_uninterned_bvar(e.a),
                ExprTag::Sort => {
                    let u = self.copy_level(src, dst, LevelId(e.a));
                    dst.push_uninterned_sort(u)
                }
                ExprTag::Const => {
                    let nm = self.copy_name(src, dst, NameId(e.a));
                    self.const_levels.clear();
                    for &u in src.get_const_levels_from_hot(e) {
                        let mapped = self.copy_level(src, dst, u);
                        self.const_levels.push(mapped);
                    }
                    dst.push_uninterned_const(nm, &self.const_levels)
                }
                ExprTag::App | ExprTag::Lam | ExprTag::ForallE => {
                    let a = self.exprs[e.a as usize];
                    let b = self.exprs[e.b as usize];
                    if a == u32::MAX || b == u32::MAX {
                        if b == u32::MAX && e.a != e.b {
                            self.expr_stack.push(ExprId(e.b));
                        }
                        if a == u32::MAX {
                            self.expr_stack.push(ExprId(e.a));
                        }
                        continue;
                    }
                    if e.tag == ExprTag::App {
                        dst.push_uninterned_app(ExprId(a), ExprId(b))
                    } else {
                        let binder = src.get_binder(e.c);
                        let nm = self.copy_name(src, dst, binder.name);
                        if e.tag == ExprTag::Lam {
                            dst.push_uninterned_lam(nm, ExprId(a), ExprId(b), binder.info)
                        } else {
                            dst.push_uninterned_forall(nm, ExprId(a), ExprId(b), binder.info)
                        }
                    }
                }
                ExprTag::LetE => {
                    let a = self.exprs[e.a as usize];
                    let b = self.exprs[e.b as usize];
                    let c = self.exprs[e.c as usize];
                    if a == u32::MAX || b == u32::MAX || c == u32::MAX {
                        if c == u32::MAX && e.c != e.a && e.c != e.b {
                            self.expr_stack.push(ExprId(e.c));
                        }
                        if b == u32::MAX && e.a != e.b {
                            self.expr_stack.push(ExprId(e.b));
                        }
                        if a == u32::MAX {
                            self.expr_stack.push(ExprId(e.a));
                        }
                        continue;
                    }
                    dst.push_uninterned_let(
                        NameId::ANONYMOUS,
                        ExprId(a),
                        ExprId(b),
                        ExprId(c),
                        e.flags & expr_flags::NON_DEP_LET != 0,
                    )
                }
                ExprTag::LitNat => match src.get_lit_nat_u64(eid) {
                    Some(n) => dst.push_uninterned_nat_u64(n),
                    None => dst.push_uninterned_nat_big(
                        src.get_lit_bignat(eid).expect("validated big literal"),
                    ),
                },
                ExprTag::LitStr => dst.push_uninterned_str(src.get_lit_str(eid)),
                ExprTag::MData => {
                    let inner = self.exprs[e.a as usize];
                    if inner == u32::MAX {
                        self.expr_stack.push(ExprId(e.a));
                        continue;
                    }
                    dst.push_uninterned_mdata(ExprId(inner))
                }
                ExprTag::Proj => {
                    let inner = self.exprs[e.c as usize];
                    if inner == u32::MAX {
                        self.expr_stack.push(ExprId(e.c));
                        continue;
                    }
                    let nm = self.copy_name(src, dst, NameId(e.a));
                    dst.push_uninterned_proj(nm, e.b, ExprId(inner))
                }
                ExprTag::FVar => dst.push_uninterned_fvar(FVarId(e.a)),
            };
            self.exprs[eid.0 as usize] = out.0;
            self.expr_stack.pop();
        }
        ExprId(self.exprs[root.0 as usize])
    }
}

/// Persistent (non-proof) portion of one decoded `.olean` module, produced in parallel inside
/// worker threads and immediately dropped as soon as Phase A bulk-appends it into `GlobalArena`.
struct PersistShard {
    names: Vec<NameNode>,
    levels: Vec<LevelNode>,
    expr_hot: Vec<ExprHot>,
    expr_uses: Vec<u16>,
    cold_binders: Vec<ColdBinder>,
    cold_levels: Vec<LevelId>,
    cold_bignats: Vec<num_bigint::BigUint>,
    cold_strings: Vec<Box<str>>,
    decls: Vec<Decl>,
    inductive_blocks: Vec<InductiveBlockSpan>,
}

/// Proof-exclusive portion of one decoded `.olean` module (`ExprId >= persist_exprs_len`,
/// `NameId >= persist_names_len`, `LevelId >= persist_levels_len`), bulk-appended strictly above
/// `GlobalArena::checkpoint()` in Phase B and immediately dropped before Phase C verification.
struct ProofTailShard {
    extra_names: Vec<NameNode>,
    extra_levels: Vec<LevelNode>,
    expr_hot: Vec<ExprHot>,
    expr_uses: Vec<u16>,
    cold_binders: Vec<ColdBinder>,
    cold_levels: Vec<LevelId>,
    cold_bignats: Vec<num_bigint::BigUint>,
    cold_strings: Vec<Box<str>>,
}

struct DecodedLazyModule {
    persist: Option<PersistShard>,
    proof_tail: Option<ProofTailShard>,
    persist_exprs_len: u32,
    persist_base: u32,
    name_map: Vec<NameId>,
    level_map: Vec<LevelId>,
    has_private: bool,
    total_bytes: u64,
    digests: Vec<LoadedInputDigest>,
}

/// Compact set of verified theorem `all` lists: >99.9% of theorems are singletons (`all == [name]`)
/// and live in a zero-allocation `FxHashSet<NameId>`; only mutual theorem blocks allocate a
/// `Box<[NameId]>` slice.
#[derive(Default)]
struct VerifiedTheoremAll {
    singleton: FxHashSet<NameId>,
    mutual: FxHashMap<NameId, Box<[NameId]>>,
}

impl VerifiedTheoremAll {
    #[inline]
    fn contains(&self, name: NameId) -> bool {
        self.singleton.contains(&name) || self.mutual.contains_key(&name)
    }

    #[inline]
    fn matches_compact(&self, name: NameId, all: Option<&[NameId]>) -> Option<bool> {
        if self.singleton.contains(&name) {
            Some(all.is_none())
        } else {
            self.mutual.get(&name).map(|orig| match all {
                Some(slice) => orig.as_ref() == slice,
                None => orig.as_ref() == [name],
            })
        }
    }

    #[inline]
    fn is_singleton(&self, name: NameId) -> Option<bool> {
        if self.singleton.contains(&name) {
            Some(true)
        } else if self.mutual.contains_key(&name) {
            Some(false)
        } else {
            None
        }
    }

    #[inline]
    fn insert_compact(&mut self, name: NameId, all: Option<Box<[NameId]>>) {
        match all {
            None => {
                self.mutual.remove(&name);
                self.singleton.insert(name);
            }
            Some(slice) if slice.as_ref() == [name] => {
                self.mutual.remove(&name);
                self.singleton.insert(name);
            }
            Some(slice) => {
                self.singleton.remove(&name);
                self.mutual.insert(name, slice);
            }
        }
    }
}

/// Split a freshly decoded module `GlobalArena` inside the decode worker thread into
/// `(PersistShard, Option<ProofTailShard>, persist_exprs_len)` with zero recursion and zero
/// `BigUint`/`Box<str>` clones in the common unique-reference case.
///
/// Coordinate invariant:
/// - `PersistShard` contains all names (`0..P_n`), levels (`0..P_l`), and expressions (`0..P_e`)
///   reachable from non-theorem declarations and theorem signatures (`name`, `level_params`, `ty`,
///   `all`), plus all declarations (with `Decl::Theorem::val` remapped into the unified
///   `0..(P_e + T_e)` split space).
/// - `ProofTailShard` contains ONLY names (`P_n..`), levels (`P_l..`), and expressions (`P_e..`)
///   exclusively reachable from `Decl::Theorem::val` proof bodies.
fn split_lazy_module(mut raw: GlobalArena) -> (PersistShard, Option<ProofTailShard>, u32) {
    let mut name_state = vec![0u8; raw.names.len()];
    if !name_state.is_empty() {
        name_state[NameId::ANONYMOUS.0 as usize] = 1;
    }
    let mut level_state = vec![0u8; raw.levels.len()];
    if !level_state.is_empty() {
        level_state[LevelId::ZERO.0 as usize] = 1;
    }
    let mut expr_state = vec![0u8; raw.expr_hot.len()];
    let mut level_stack: Vec<LevelId> = Vec::new();
    let mut expr_stack: Vec<ExprId> = Vec::new();

    #[inline]
    fn mark_name(names: &[NameNode], name_state: &mut [u8], root: NameId, state: u8) {
        let mut cur = root;
        while (cur.0 as usize) < name_state.len() && name_state[cur.0 as usize] == 0 {
            name_state[cur.0 as usize] = state;
            match names[cur.0 as usize] {
                NameNode::Anonymous => break,
                NameNode::Str { parent, .. } | NameNode::Num { parent, .. } => cur = parent,
            }
        }
    }

    fn mark_level(
        names: &[NameNode],
        levels: &[LevelNode],
        name_state: &mut [u8],
        level_state: &mut [u8],
        level_stack: &mut Vec<LevelId>,
        root: LevelId,
        state: u8,
    ) {
        if (root.0 as usize) >= level_state.len() || level_state[root.0 as usize] != 0 {
            return;
        }
        level_stack.push(root);
        while let Some(lid) = level_stack.pop() {
            let idx = lid.0 as usize;
            if idx >= level_state.len() || level_state[idx] != 0 {
                continue;
            }
            level_state[idx] = state;
            match levels[idx] {
                LevelNode::Zero => {}
                LevelNode::Param(n) => mark_name(names, name_state, n, state),
                LevelNode::Succ(a) => level_stack.push(a),
                LevelNode::Max(a, b) | LevelNode::IMax(a, b) => {
                    level_stack.push(a);
                    level_stack.push(b);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn mark_expr(
        raw: &GlobalArena,
        name_state: &mut [u8],
        level_state: &mut [u8],
        expr_state: &mut [u8],
        level_stack: &mut Vec<LevelId>,
        expr_stack: &mut Vec<ExprId>,
        root: ExprId,
        state: u8,
    ) {
        if (root.0 as usize) >= expr_state.len() || expr_state[root.0 as usize] != 0 {
            return;
        }
        #[inline(always)]
        fn push_unmarked(expr_state: &[u8], expr_stack: &mut Vec<ExprId>, id: u32) {
            let idx = id as usize;
            if idx < expr_state.len() && expr_state[idx] == 0 {
                expr_stack.push(ExprId(id));
            }
        }

        expr_stack.push(root);
        while let Some(eid) = expr_stack.pop() {
            let idx = eid.0 as usize;
            if idx >= expr_state.len() || expr_state[idx] != 0 {
                continue;
            }
            expr_state[idx] = state;
            let e = raw.expr_hot[idx];
            match e.tag {
                ExprTag::BVar | ExprTag::LitNat | ExprTag::LitStr | ExprTag::FVar => {}
                ExprTag::Sort => {
                    mark_level(
                        &raw.names,
                        &raw.levels,
                        name_state,
                        level_state,
                        level_stack,
                        LevelId(e.a),
                        state,
                    );
                }
                ExprTag::Const => {
                    mark_name(&raw.names, name_state, NameId(e.a), state);
                    let start = e.b as usize;
                    let end = start + e.c as usize;
                    for &u in &raw.cold_levels[start..end] {
                        mark_level(
                            &raw.names,
                            &raw.levels,
                            name_state,
                            level_state,
                            level_stack,
                            u,
                            state,
                        );
                    }
                }
                ExprTag::App => {
                    push_unmarked(expr_state, expr_stack, e.a);
                    push_unmarked(expr_state, expr_stack, e.b);
                }
                ExprTag::Lam | ExprTag::ForallE => {
                    let b = raw.cold_binders[e.c as usize];
                    mark_name(&raw.names, name_state, b.name, state);
                    push_unmarked(expr_state, expr_stack, e.a);
                    push_unmarked(expr_state, expr_stack, e.b);
                }
                ExprTag::LetE => {
                    push_unmarked(expr_state, expr_stack, e.a);
                    push_unmarked(expr_state, expr_stack, e.b);
                    push_unmarked(expr_state, expr_stack, e.c);
                }
                ExprTag::MData => push_unmarked(expr_state, expr_stack, e.a),
                ExprTag::Proj => {
                    mark_name(&raw.names, name_state, NameId(e.a), state);
                    push_unmarked(expr_state, expr_stack, e.c);
                }
            }
        }
    }

    // Pass 1: Mark all persistent roots (`state = 1`).
    for d in &raw.decls {
        match d {
            Decl::Theorem {
                name,
                level_params,
                ty,
                all,
                ..
            } => {
                mark_name(&raw.names, &mut name_state, *name, 1);
                for &n in level_params.iter() {
                    mark_name(&raw.names, &mut name_state, n, 1);
                }
                for &n in all.iter() {
                    mark_name(&raw.names, &mut name_state, n, 1);
                }
                mark_expr(
                    &raw,
                    &mut name_state,
                    &mut level_state,
                    &mut expr_state,
                    &mut level_stack,
                    &mut expr_stack,
                    *ty,
                    1,
                );
            }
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
            } => {
                mark_name(&raw.names, &mut name_state, *name, 1);
                for &n in level_params.iter() {
                    mark_name(&raw.names, &mut name_state, n, 1);
                }
                mark_expr(
                    &raw,
                    &mut name_state,
                    &mut level_state,
                    &mut expr_state,
                    &mut level_stack,
                    &mut expr_stack,
                    *ty,
                    1,
                );
            }
            Decl::Definition {
                name,
                level_params,
                ty,
                val,
                all,
                ..
            }
            | Decl::Opaque {
                name,
                level_params,
                ty,
                val,
                all,
                ..
            } => {
                mark_name(&raw.names, &mut name_state, *name, 1);
                for &n in level_params.iter() {
                    mark_name(&raw.names, &mut name_state, n, 1);
                }
                for &n in all.iter() {
                    mark_name(&raw.names, &mut name_state, n, 1);
                }
                mark_expr(
                    &raw,
                    &mut name_state,
                    &mut level_state,
                    &mut expr_state,
                    &mut level_stack,
                    &mut expr_stack,
                    *ty,
                    1,
                );
                mark_expr(
                    &raw,
                    &mut name_state,
                    &mut level_state,
                    &mut expr_state,
                    &mut level_stack,
                    &mut expr_stack,
                    *val,
                    1,
                );
            }
            Decl::Inductive(info) => {
                mark_name(&raw.names, &mut name_state, info.name, 1);
                for &n in info.level_params.iter() {
                    mark_name(&raw.names, &mut name_state, n, 1);
                }
                for &n in info.all.iter() {
                    mark_name(&raw.names, &mut name_state, n, 1);
                }
                for &n in info.ctors.iter() {
                    mark_name(&raw.names, &mut name_state, n, 1);
                }
                mark_expr(
                    &raw,
                    &mut name_state,
                    &mut level_state,
                    &mut expr_state,
                    &mut level_stack,
                    &mut expr_stack,
                    info.ty,
                    1,
                );
            }
            Decl::Constructor(info) => {
                mark_name(&raw.names, &mut name_state, info.name, 1);
                mark_name(&raw.names, &mut name_state, info.indep_ind, 1);
                for &n in info.level_params.iter() {
                    mark_name(&raw.names, &mut name_state, n, 1);
                }
                mark_expr(
                    &raw,
                    &mut name_state,
                    &mut level_state,
                    &mut expr_state,
                    &mut level_stack,
                    &mut expr_stack,
                    info.ty,
                    1,
                );
            }
            Decl::Recursor(info) => {
                mark_name(&raw.names, &mut name_state, info.name, 1);
                for &n in info.level_params.iter() {
                    mark_name(&raw.names, &mut name_state, n, 1);
                }
                for &n in info.all.iter() {
                    mark_name(&raw.names, &mut name_state, n, 1);
                }
                mark_expr(
                    &raw,
                    &mut name_state,
                    &mut level_state,
                    &mut expr_state,
                    &mut level_stack,
                    &mut expr_stack,
                    info.ty,
                    1,
                );
                for r in info.rules.iter() {
                    mark_name(&raw.names, &mut name_state, r.ctor, 1);
                    mark_expr(
                        &raw,
                        &mut name_state,
                        &mut level_state,
                        &mut expr_state,
                        &mut level_stack,
                        &mut expr_stack,
                        r.rhs,
                        1,
                    );
                }
            }
        }
    }

    // Pass 2: Mark all proof-exclusive nodes reachable from `Decl::Theorem::val` (`state = 2`).
    for d in &raw.decls {
        if let Decl::Theorem { val, .. } = d {
            mark_expr(
                &raw,
                &mut name_state,
                &mut level_state,
                &mut expr_state,
                &mut level_stack,
                &mut expr_stack,
                *val,
                2,
            );
        }
    }

    // Assign dense split indices preserving ascending parent/child topological order.
    let mut name_remap = vec![u32::MAX; raw.names.len()];
    let mut p_names_len = 0u32;
    let mut t_names_len = 0u32;
    for (i, &st) in name_state.iter().enumerate() {
        if st == 1 {
            name_remap[i] = p_names_len;
            p_names_len += 1;
        }
    }
    for (i, &st) in name_state.iter().enumerate() {
        if st == 2 {
            name_remap[i] = p_names_len + t_names_len;
            t_names_len += 1;
        }
    }

    let mut level_remap = vec![u32::MAX; raw.levels.len()];
    let mut p_levels_len = 0u32;
    let mut t_levels_len = 0u32;
    for (i, &st) in level_state.iter().enumerate() {
        if st == 1 {
            level_remap[i] = p_levels_len;
            p_levels_len += 1;
        }
    }
    for (i, &st) in level_state.iter().enumerate() {
        if st == 2 {
            level_remap[i] = p_levels_len + t_levels_len;
            t_levels_len += 1;
        }
    }

    let mut expr_remap = vec![u32::MAX; raw.expr_hot.len()];
    let mut p_exprs_len = 0u32;
    let mut t_exprs_len = 0u32;
    let mut bignat_refs = vec![0u32; raw.cold_bignats.len()];
    let mut string_refs = vec![0u32; raw.cold_strings.len()];
    for (i, &st) in expr_state.iter().enumerate() {
        if st == 1 {
            expr_remap[i] = p_exprs_len;
            p_exprs_len += 1;
        }
        if st != 0 {
            let e = raw.expr_hot[i];
            match e.tag {
                ExprTag::LitNat if e.c > 0 => {
                    bignat_refs[(e.c - 1) as usize] += 1;
                }
                ExprTag::LitStr => {
                    string_refs[e.a as usize] += 1;
                }
                ExprTag::BVar
                | ExprTag::Sort
                | ExprTag::Const
                | ExprTag::App
                | ExprTag::Lam
                | ExprTag::ForallE
                | ExprTag::LetE
                | ExprTag::LitNat
                | ExprTag::Proj
                | ExprTag::MData
                | ExprTag::FVar => {}
            }
        }
    }
    for (i, &st) in expr_state.iter().enumerate() {
        if st == 2 {
            expr_remap[i] = p_exprs_len + t_exprs_len;
            t_exprs_len += 1;
        }
    }

    // Consume names with zero string clones.
    let mut p_names = Vec::with_capacity(p_names_len as usize);
    let mut t_names = Vec::with_capacity(t_names_len as usize);
    for (i, node) in std::mem::take(&mut raw.names).into_iter().enumerate() {
        let st = name_state[i];
        if st == 0 {
            continue;
        }
        let remapped = match node {
            NameNode::Anonymous => NameNode::Anonymous,
            NameNode::Num { parent, n } => NameNode::Num {
                parent: NameId(name_remap[parent.0 as usize]),
                n,
            },
            NameNode::Str { parent, s } => NameNode::Str {
                parent: NameId(name_remap[parent.0 as usize]),
                s,
            },
        };
        if st == 1 {
            p_names.push(remapped);
        } else {
            t_names.push(remapped);
        }
    }

    // Consume levels.
    let mut p_levels = Vec::with_capacity(p_levels_len as usize);
    let mut t_levels = Vec::with_capacity(t_levels_len as usize);
    for (i, &node) in raw.levels.iter().enumerate() {
        let st = level_state[i];
        if st == 0 {
            continue;
        }
        let remapped = match node {
            LevelNode::Zero => LevelNode::Zero,
            LevelNode::Param(n) => LevelNode::Param(NameId(name_remap[n.0 as usize])),
            LevelNode::Succ(a) => LevelNode::Succ(LevelId(level_remap[a.0 as usize])),
            LevelNode::Max(a, b) => LevelNode::Max(
                LevelId(level_remap[a.0 as usize]),
                LevelId(level_remap[b.0 as usize]),
            ),
            LevelNode::IMax(a, b) => LevelNode::IMax(
                LevelId(level_remap[a.0 as usize]),
                LevelId(level_remap[b.0 as usize]),
            ),
        };
        if st == 1 {
            p_levels.push(remapped);
        } else {
            t_levels.push(remapped);
        }
    }

    // Partition expressions and cold tables into persistent vs proof-tail vectors.
    let mut p_expr_hot = Vec::with_capacity(p_exprs_len as usize);
    let mut p_expr_uses = Vec::with_capacity(p_exprs_len as usize);
    let mut p_cold_binders = Vec::new();
    let mut p_cold_levels = Vec::new();
    let mut p_cold_bignats = Vec::new();
    let mut p_cold_strings = Vec::new();

    let mut t_expr_hot = Vec::with_capacity(t_exprs_len as usize);
    let mut t_expr_uses = Vec::with_capacity(t_exprs_len as usize);
    let mut t_cold_binders = Vec::new();
    let mut t_cold_levels = Vec::new();
    let mut t_cold_bignats = Vec::new();
    let mut t_cold_strings = Vec::new();

    for (i, &st) in expr_state.iter().enumerate() {
        if st == 0 {
            continue;
        }
        let mut e = raw.expr_hot[i];
        let uses = raw.expr_uses[i];
        let (dst_hot, dst_uses, dst_binders, dst_levels, dst_bignats, dst_strings) = if st == 1 {
            (
                &mut p_expr_hot,
                &mut p_expr_uses,
                &mut p_cold_binders,
                &mut p_cold_levels,
                &mut p_cold_bignats,
                &mut p_cold_strings,
            )
        } else {
            (
                &mut t_expr_hot,
                &mut t_expr_uses,
                &mut t_cold_binders,
                &mut t_cold_levels,
                &mut t_cold_bignats,
                &mut t_cold_strings,
            )
        };
        match e.tag {
            ExprTag::BVar | ExprTag::FVar => {}
            ExprTag::Sort => {
                e.a = level_remap[e.a as usize];
            }
            ExprTag::Const => {
                e.a = name_remap[e.a as usize];
                if e.c > 0 {
                    let old_s = e.b as usize;
                    let old_e = old_s + e.c as usize;
                    e.b = dst_levels.len() as u32;
                    dst_levels.extend(
                        raw.cold_levels[old_s..old_e]
                            .iter()
                            .map(|u| LevelId(level_remap[u.0 as usize])),
                    );
                }
            }
            ExprTag::App => {
                e.a = expr_remap[e.a as usize];
                e.b = expr_remap[e.b as usize];
            }
            ExprTag::Lam | ExprTag::ForallE => {
                let b = raw.cold_binders[e.c as usize];
                e.a = expr_remap[e.a as usize];
                e.b = expr_remap[e.b as usize];
                e.c = dst_binders.len() as u32;
                dst_binders.push(ColdBinder {
                    name: NameId(name_remap[b.name.0 as usize]),
                    info: b.info,
                });
            }
            ExprTag::LetE => {
                e.a = expr_remap[e.a as usize];
                e.b = expr_remap[e.b as usize];
                e.c = expr_remap[e.c as usize];
            }
            ExprTag::LitNat => {
                if e.c > 0 {
                    let slot = (e.c - 1) as usize;
                    let v = if bignat_refs[slot] <= 1 {
                        std::mem::take(&mut raw.cold_bignats[slot])
                    } else {
                        bignat_refs[slot] -= 1;
                        raw.cold_bignats[slot].clone()
                    };
                    dst_bignats.push(v);
                    e.c = dst_bignats.len() as u32;
                }
            }
            ExprTag::LitStr => {
                let slot = e.a as usize;
                let s = if string_refs[slot] <= 1 {
                    std::mem::take(&mut raw.cold_strings[slot])
                } else {
                    string_refs[slot] -= 1;
                    raw.cold_strings[slot].clone()
                };
                e.a = dst_strings.len() as u32;
                dst_strings.push(s);
            }
            ExprTag::MData => {
                e.a = expr_remap[e.a as usize];
            }
            ExprTag::Proj => {
                e.a = name_remap[e.a as usize];
                e.c = expr_remap[e.c as usize];
            }
        }
        dst_hot.push(e);
        dst_uses.push(uses);
    }

    // Remap all declaration indices in-place without cloning `Box<[NameId]>`.
    let mut decls = std::mem::take(&mut raw.decls);
    let remap_names_in_place = |xs: &mut [NameId]| {
        for n in xs.iter_mut() {
            *n = NameId(name_remap[n.0 as usize]);
        }
    };
    for d in &mut decls {
        match d {
            Decl::Theorem {
                name,
                level_params,
                ty,
                val,
                all,
            } => {
                *name = NameId(name_remap[name.0 as usize]);
                remap_names_in_place(level_params);
                *ty = ExprId(expr_remap[ty.0 as usize]);
                *val = ExprId(expr_remap[val.0 as usize]);
                remap_names_in_place(all);
            }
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
            } => {
                *name = NameId(name_remap[name.0 as usize]);
                remap_names_in_place(level_params);
                *ty = ExprId(expr_remap[ty.0 as usize]);
            }
            Decl::Definition {
                name,
                level_params,
                ty,
                val,
                all,
                ..
            }
            | Decl::Opaque {
                name,
                level_params,
                ty,
                val,
                all,
                ..
            } => {
                *name = NameId(name_remap[name.0 as usize]);
                remap_names_in_place(level_params);
                *ty = ExprId(expr_remap[ty.0 as usize]);
                *val = ExprId(expr_remap[val.0 as usize]);
                remap_names_in_place(all);
            }
            Decl::Inductive(info) => {
                info.name = NameId(name_remap[info.name.0 as usize]);
                remap_names_in_place(&mut info.level_params);
                info.ty = ExprId(expr_remap[info.ty.0 as usize]);
                remap_names_in_place(&mut info.all);
                remap_names_in_place(&mut info.ctors);
            }
            Decl::Constructor(info) => {
                info.name = NameId(name_remap[info.name.0 as usize]);
                remap_names_in_place(&mut info.level_params);
                info.ty = ExprId(expr_remap[info.ty.0 as usize]);
                info.indep_ind = NameId(name_remap[info.indep_ind.0 as usize]);
            }
            Decl::Recursor(info) => {
                info.name = NameId(name_remap[info.name.0 as usize]);
                remap_names_in_place(&mut info.level_params);
                info.ty = ExprId(expr_remap[info.ty.0 as usize]);
                remap_names_in_place(&mut info.all);
                for r in info.rules.iter_mut() {
                    r.ctor = NameId(name_remap[r.ctor.0 as usize]);
                    r.rhs = ExprId(expr_remap[r.rhs.0 as usize]);
                }
            }
        }
    }
    let inductive_blocks = std::mem::take(&mut raw.inductive_blocks);

    let persist = PersistShard {
        names: p_names,
        levels: p_levels,
        expr_hot: p_expr_hot,
        expr_uses: p_expr_uses,
        cold_binders: p_cold_binders,
        cold_levels: p_cold_levels,
        cold_bignats: p_cold_bignats,
        cold_strings: p_cold_strings,
        decls,
        inductive_blocks,
    };
    let proof_tail = if t_expr_hot.is_empty() && t_names.is_empty() && t_levels.is_empty() {
        None
    } else {
        Some(ProofTailShard {
            extra_names: t_names,
            extra_levels: t_levels,
            expr_hot: t_expr_hot,
            expr_uses: t_expr_uses,
            cold_binders: t_cold_binders,
            cold_levels: t_cold_levels,
            cold_bignats: t_cold_bignats,
            cold_strings: t_cold_strings,
        })
    };
    (persist, proof_tail, p_exprs_len)
}

fn decode_lazy_module(
    entry: &LazyModuleEntry,
    include_private: bool,
    collect_digests: bool,
) -> Result<DecodedLazyModule> {
    let (resolved, pub_file, pub_len) = open_regular_contained_file(
        &entry.public_path,
        &entry.canonical_root,
        &entry.public_path,
    )?;
    let public_id = Some(FileIdentity::from_metadata(
        &pub_file
            .metadata()
            .map_err(|e| KernelError::new("olean_io", e.to_string()))?,
    ));
    if resolved != entry.public_path
        || pub_len != entry.public_bytes
        || public_id != entry.public_id
    {
        return Err(KernelError::new(
            "olean_changed_since_discovery",
            "module path, size, or file identity changed between discovery and decode",
        ));
    }
    let pub_bytes = read_exact_file(pub_file, pub_len, "module")?;
    let private = if include_private {
        read_sibling_bytes_matching_identity(&entry.public_path, "olean.private", entry.private_id)?
    } else {
        None
    };
    let server = if include_private {
        read_sibling_bytes_matching_identity(&entry.public_path, "olean.server", entry.server_id)?
    } else {
        None
    };
    // Discovery and decoding are separated in time. Reject any on-disk drift
    // (missing/new private or server sidecars, size/inode/ctime changes, or
    // same-size header/import rewrites) instead of silently dropping a private
    // part or checking an inconsistent import closure.
    if private.is_some() != entry.has_private
        || server.is_some() != entry.has_server
        || pub_bytes.len() as u64 != entry.public_bytes
        || private.as_ref().map_or(0, |b| b.len() as u64) != entry.private_bytes
        || server.as_ref().map_or(0, |b| b.len() as u64) != entry.server_bytes
    {
        return Err(KernelError::new(
            "olean_changed_since_discovery",
            "module size, sidecar set, or file identity changed between discovery and decode",
        ));
    }
    let current = if let Some(priv_bytes) = private.as_deref() {
        metadata_with_private(
            &pub_bytes,
            Some((Cursor::new(priv_bytes), priv_bytes.len() as u64)),
            || Ok(server.as_deref().map(|b| (Cursor::new(b), b.len() as u64))),
        )?
    } else if let Some(srv_bytes) = server.as_deref() {
        metadata_with_private(
            &pub_bytes,
            Some((Cursor::new(srv_bytes), srv_bytes.len() as u64)),
            || Ok(None),
        )?
    } else {
        metadata_with_private::<Cursor<&[u8]>>(&pub_bytes, None, || Ok(None))?
    };
    if current.toolchain != entry.toolchain
        || current.imports != entry.imports
        || current.is_module != entry.is_module
        || current.import_flags != entry.import_flags
    {
        return Err(KernelError::new(
            "olean_changed_since_discovery",
            "module metadata changed between discovery and decode",
        ));
    }
    let mut digests = Vec::new();
    if collect_digests {
        digests.push(LoadedInputDigest {
            module: entry.name.clone(),
            kind: "olean",
            ext: "olean",
            bytes: pub_bytes.len() as u64,
            sha256: crate::receipt::sha256_hex(&pub_bytes),
        });
        if let Some(ref priv_bytes) = private {
            digests.push(LoadedInputDigest {
                module: entry.name.clone(),
                kind: "olean_private",
                ext: "olean.private",
                bytes: priv_bytes.len() as u64,
                sha256: crate::receipt::sha256_hex(priv_bytes),
            });
        }
        if let Some(ref srv_bytes) = server {
            digests.push(LoadedInputDigest {
                module: entry.name.clone(),
                kind: "olean_server",
                ext: "olean.server",
                bytes: srv_bytes.len() as u64,
                sha256: crate::receipt::sha256_hex(srv_bytes),
            });
        }
    }
    if let Some(priv_bytes) = private {
        let srv_bytes = server;
        let (arena, _constants, _upgrades) =
            lower_private_parts(&pub_bytes, srv_bytes.as_deref(), &priv_bytes)?;
        let total_bytes = (pub_bytes.len() as u64)
            .saturating_add(priv_bytes.len() as u64)
            .saturating_add(srv_bytes.as_ref().map_or(0, |v| v.len() as u64));
        drop(pub_bytes);
        drop(priv_bytes);
        drop(srv_bytes);
        let (persist, proof_tail, persist_exprs_len) = split_lazy_module(arena);
        return Ok(DecodedLazyModule {
            persist: Some(persist),
            proof_tail,
            persist_exprs_len,
            persist_base: 0,
            name_map: Vec::new(),
            level_map: Vec::new(),
            has_private: true,
            total_bytes,
            digests,
        });
    }
    if let Some(srv_bytes) = server {
        let (arena, _constants, _upgrades) = lower_private_parts(&pub_bytes, None, &srv_bytes)?;
        let total_bytes = (pub_bytes.len() as u64).saturating_add(srv_bytes.len() as u64);
        drop(pub_bytes);
        drop(srv_bytes);
        let (persist, proof_tail, persist_exprs_len) = split_lazy_module(arena);
        return Ok(DecodedLazyModule {
            persist: Some(persist),
            proof_tail,
            persist_exprs_len,
            persist_base: 0,
            name_map: Vec::new(),
            level_map: Vec::new(),
            has_private: false,
            total_bytes,
            digests,
        });
    }
    let total_bytes = pub_bytes.len() as u64;
    // `load_olean_into_arena` immediately allocates an exact-sized staged arena for
    // empty targets, so avoid redundant upfront preallocation here.
    let mut arena = GlobalArena::new();
    load_olean_into_arena(&pub_bytes, &mut arena)?;
    drop(pub_bytes);
    let (persist, proof_tail, persist_exprs_len) = split_lazy_module(arena);
    Ok(DecodedLazyModule {
        persist: Some(persist),
        proof_tail,
        persist_exprs_len,
        persist_base: 0,
        name_map: Vec::new(),
        level_map: Vec::new(),
        has_private: false,
        total_bytes,
        digests,
    })
}

fn decode_wave_modules(
    wave_entries: &[LazyModuleEntry],
    include_private: bool,
    threads: usize,
    collect_digests: bool,
) -> Result<Vec<DecodedLazyModule>> {
    let worker_count = threads.min(wave_entries.len()).max(1);
    if worker_count == 1 {
        let mut shards = Vec::with_capacity(wave_entries.len());
        for entry in wave_entries {
            shards.push(
                decode_lazy_module(entry, include_private, collect_digests)
                    .map_err(|err| context(&entry.name, err))?,
            );
        }
        return Ok(shards);
    }

    let mut decoded_slots: Vec<Option<Result<DecodedLazyModule>>> =
        (0..wave_entries.len()).map(|_| None).collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let shared_slots = Mutex::new(&mut decoded_slots);

    let worker = || loop {
        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let Some(entry) = wave_entries.get(i) else {
            break;
        };
        let res = decode_lazy_module(entry, include_private, collect_digests)
            .map_err(|err| context(&entry.name, err));
        shared_slots.lock().expect("wave decode slot")[i] = Some(res);
    };

    thread::scope(|scope| {
        let mut peers = Vec::with_capacity(worker_count.saturating_sub(1));
        for _ in 1..worker_count {
            match thread::Builder::new().spawn_scoped(scope, worker) {
                Ok(peer) => peers.push(peer),
                Err(_) => break,
            }
        }
        worker();
        for peer in peers {
            peer.join().expect("lazy wave decode worker panicked");
        }
    });

    let mut shards = Vec::with_capacity(wave_entries.len());
    for slot in decoded_slots {
        shards.push(slot.expect("decoded wave module")?);
    }
    Ok(shards)
}

#[inline]
fn lazy_expr_eq(arena: &GlobalArena, a: ExprId, b: ExprId) -> bool {
    a == b || super::equiv::expr_alpha_equiv(arena, a, arena, b)
}

struct PendingTheoremProof {
    shard_idx: usize,
    name: NameId,
    level_params: Box<[NameId]>,
    ty: ExprId,
    /// `None` encodes the >99.9% singleton case `all == [name]`; `Some` holds mutual blocks.
    all: Option<Box<[NameId]>>,
    /// Expression ID in the shard's split `(0..persist_exprs_len || persist_exprs_len..)` space.
    src_val: ExprId,
}

struct UndoTheoremSlot {
    slot: usize,
    stub_decl: Decl,
    name: NameId,
    all: Option<Box<[NameId]>>,
}

#[inline]
fn remap_names_slice(name_map: &[NameId], xs: &mut [NameId]) {
    for n in xs.iter_mut() {
        *n = name_map[n.0 as usize];
    }
}

#[inline]
fn remap_all_compact(name_map: &[NameId], r_name: NameId, all: &[NameId]) -> Option<Box<[NameId]>> {
    if all.len() == 1 && name_map[all[0].0 as usize] == r_name {
        None
    } else {
        Some(all.iter().map(|&n| name_map[n.0 as usize]).collect())
    }
}

#[inline]
fn intern_name_nodes_into(
    nodes: Vec<NameNode>,
    name_map: &mut Vec<NameId>,
    arena: &mut GlobalArena,
) {
    name_map.reserve(nodes.len());
    for node in nodes {
        let id = match node {
            NameNode::Anonymous => NameId::ANONYMOUS,
            NameNode::Num { parent, n } => arena.intern_name_num(name_map[parent.0 as usize], n),
            NameNode::Str { parent, s } => arena.intern_name(NameNode::Str {
                parent: name_map[parent.0 as usize],
                s,
            }),
        };
        name_map.push(id);
    }
}

#[inline]
fn intern_level_nodes_into(
    nodes: &[LevelNode],
    name_map: &[NameId],
    level_map: &mut Vec<LevelId>,
    arena: &mut GlobalArena,
) {
    level_map.reserve(nodes.len());
    for &l in nodes {
        let remapped = match l {
            LevelNode::Zero => LevelNode::Zero,
            LevelNode::Succ(u) => LevelNode::Succ(level_map[u.0 as usize]),
            LevelNode::Max(u, v) => {
                LevelNode::Max(level_map[u.0 as usize], level_map[v.0 as usize])
            }
            LevelNode::IMax(u, v) => {
                LevelNode::IMax(level_map[u.0 as usize], level_map[v.0 as usize])
            }
            LevelNode::Param(n) => LevelNode::Param(name_map[n.0 as usize]),
        };
        level_map.push(arena.intern_level(remapped));
    }
}

/// Phase A shared by single-phase and two-phase lazy loaders:
/// 1. Intern each shard's persistent names once and pre-scan all `Decl::Theorem` in this wave into
///    `pending_theorem_all`, checking `all` consistency against previously verified theorems and
///    other theorems in the wave so same-wave `[Axiom, Axiom, Theorem]` orderings are never
///    spuriously rejected;
/// 2. Bulk-append each shard's pre-split persistent expressions into `arena`, stage persistent
///    declarations and proof-stripped theorem stubs, and IMMEDIATELY drop each shard's
///    `PersistShard` before moving on to the next shard / `merge_reexports` / `verify_wave_durable`.
fn stage_wave_persistent(
    shards: &mut [DecodedLazyModule],
    arena: &mut GlobalArena,
    verified_theorem_all: &VerifiedTheoremAll,
) -> Result<Vec<PendingTheoremProof>> {
    let mut pending_theorem_all = VerifiedTheoremAll::default();
    for shard in shards.iter_mut() {
        let persist = shard.persist.as_mut().expect("persist shard present");
        let p_names = std::mem::take(&mut persist.names);
        intern_name_nodes_into(p_names, &mut shard.name_map, arena);
        for d in &persist.decls {
            if let Decl::Theorem { name, all, .. } = d {
                let r_name = shard.name_map[name.0 as usize];
                let r_all = remap_all_compact(&shard.name_map, r_name, all);
                if verified_theorem_all.matches_compact(r_name, r_all.as_deref()) == Some(false) {
                    return Err(KernelError::new(
                        "olean_duplicate_constant",
                        arena.format_name(r_name),
                    ));
                }
                match pending_theorem_all.matches_compact(r_name, r_all.as_deref()) {
                    Some(true) => {}
                    Some(false) => {
                        return Err(KernelError::new(
                            "olean_duplicate_constant",
                            arena.format_name(r_name),
                        ));
                    }
                    None => pending_theorem_all.insert_compact(r_name, r_all),
                }
            }
        }
    }

    let mut pending_proofs: Vec<PendingTheoremProof> = Vec::new();
    let mut wave_theorem_origin: FxHashSet<NameId> = FxHashSet::default();

    for (shard_idx, shard) in shards.iter_mut().enumerate() {
        let mut persist = shard.persist.take().expect("persist shard present");
        intern_level_nodes_into(
            &persist.levels,
            &shard.name_map,
            &mut shard.level_map,
            arena,
        );
        let persist_base = arena.append_uninterned_exprs_split_bulk(
            &mut persist.expr_hot,
            &mut persist.expr_uses,
            &mut persist.cold_binders,
            &mut persist.cold_levels,
            &mut persist.cold_bignats,
            &mut persist.cold_strings,
            0,
            0,
            &shard.name_map,
            &shard.level_map,
        )?;
        shard.persist_base = persist_base;
        let name_map = &shard.name_map;
        let mut had_theorem = false;
        let mut boundaries = Vec::with_capacity(persist.decls.len() + 1);
        for d in persist.decls {
            boundaries.push(arena.num_decls() as u32);
            match d {
                Decl::Theorem {
                    name,
                    mut level_params,
                    ty,
                    val,
                    all,
                } => {
                    had_theorem = true;
                    let r_name = name_map[name.0 as usize];
                    remap_names_slice(name_map, &mut level_params);
                    let r_ty = ExprId(persist_base + ty.0);
                    let r_all = remap_all_compact(name_map, r_name, &all);
                    if let Some(id) = arena.get_decl_id(r_name) {
                        let sig_matches = matches!(
                            arena.get_decl(id),
                            Decl::Axiom {
                                level_params: ex_lps,
                                ty: ex_ty,
                                is_unsafe: false,
                                ..
                            } if ex_lps.as_ref() == level_params.as_ref()
                                && lazy_expr_eq(arena, *ex_ty, r_ty)
                        );
                        if !sig_matches {
                            return Err(KernelError::new(
                                "olean_duplicate_constant",
                                arena.format_name(r_name),
                            ));
                        }
                        if let Some(matches) =
                            verified_theorem_all.matches_compact(r_name, r_all.as_deref())
                        {
                            if !matches {
                                return Err(KernelError::new(
                                    "olean_duplicate_constant",
                                    arena.format_name(r_name),
                                ));
                            }
                        } else if !wave_theorem_origin.contains(&r_name) && r_all.is_some() {
                            // Upgrading a real public Axiom requires `all == [name]`.
                            return Err(KernelError::new(
                                "olean_duplicate_constant",
                                arena.format_name(r_name),
                            ));
                        }
                    } else {
                        // Push proof-stripped persistent stub before checkpoint!
                        arena.push_decl(Decl::Axiom {
                            name: r_name,
                            level_params: level_params.clone(),
                            ty: r_ty,
                            is_unsafe: false,
                        });
                        wave_theorem_origin.insert(r_name);
                    }
                    pending_proofs.push(PendingTheoremProof {
                        shard_idx,
                        name: r_name,
                        level_params,
                        ty: r_ty,
                        all: r_all,
                        src_val: val,
                    });
                }
                Decl::Axiom {
                    name,
                    mut level_params,
                    ty,
                    is_unsafe,
                } => {
                    let r_name = name_map[name.0 as usize];
                    remap_names_slice(name_map, &mut level_params);
                    let r_ty = ExprId(persist_base + ty.0);
                    if let Some(is_singleton) = verified_theorem_all
                        .is_singleton(r_name)
                        .or_else(|| pending_theorem_all.is_singleton(r_name))
                    {
                        if is_unsafe || !is_singleton {
                            return Err(KernelError::new(
                                "olean_duplicate_constant",
                                arena.format_name(r_name),
                            ));
                        }
                        if let Some(id) = arena.get_decl_id(r_name) {
                            let sig_matches = matches!(
                                arena.get_decl(id),
                                Decl::Axiom {
                                    level_params: ex_lps,
                                    ty: ex_ty,
                                    is_unsafe: false,
                                    ..
                                } if ex_lps.as_ref() == level_params.as_ref()
                                    && lazy_expr_eq(arena, *ex_ty, r_ty)
                            );
                            if !sig_matches {
                                return Err(KernelError::new(
                                    "olean_duplicate_constant",
                                    arena.format_name(r_name),
                                ));
                            }
                        } else {
                            arena.push_decl(Decl::Axiom {
                                name: r_name,
                                level_params,
                                ty: r_ty,
                                is_unsafe: false,
                            });
                        }
                    } else {
                        arena.push_decl(Decl::Axiom {
                            name: r_name,
                            level_params,
                            ty: r_ty,
                            is_unsafe,
                        });
                    }
                }
                Decl::Definition {
                    name,
                    mut level_params,
                    ty,
                    val,
                    hints,
                    safety,
                    mut all,
                } => {
                    let r_name = name_map[name.0 as usize];
                    remap_names_slice(name_map, &mut level_params);
                    remap_names_slice(name_map, &mut all);
                    arena.push_decl(Decl::Definition {
                        name: r_name,
                        level_params,
                        ty: ExprId(persist_base + ty.0),
                        val: ExprId(persist_base + val.0),
                        hints,
                        safety,
                        all,
                    });
                }
                Decl::Opaque {
                    name,
                    mut level_params,
                    ty,
                    val,
                    is_unsafe,
                    mut all,
                } => {
                    let r_name = name_map[name.0 as usize];
                    remap_names_slice(name_map, &mut level_params);
                    remap_names_slice(name_map, &mut all);
                    arena.push_decl(Decl::Opaque {
                        name: r_name,
                        level_params,
                        ty: ExprId(persist_base + ty.0),
                        val: ExprId(persist_base + val.0),
                        is_unsafe,
                        all,
                    });
                }
                Decl::Quot {
                    name,
                    mut level_params,
                    ty,
                    kind,
                } => {
                    let r_name = name_map[name.0 as usize];
                    remap_names_slice(name_map, &mut level_params);
                    arena.push_decl(Decl::Quot {
                        name: r_name,
                        level_params,
                        ty: ExprId(persist_base + ty.0),
                        kind,
                    });
                }
                Decl::Inductive(mut info) => {
                    info.name = name_map[info.name.0 as usize];
                    remap_names_slice(name_map, &mut info.level_params);
                    info.ty = ExprId(persist_base + info.ty.0);
                    remap_names_slice(name_map, &mut info.all);
                    remap_names_slice(name_map, &mut info.ctors);
                    arena.push_decl(Decl::Inductive(info));
                }
                Decl::Constructor(mut info) => {
                    info.name = name_map[info.name.0 as usize];
                    remap_names_slice(name_map, &mut info.level_params);
                    info.ty = ExprId(persist_base + info.ty.0);
                    info.indep_ind = name_map[info.indep_ind.0 as usize];
                    arena.push_decl(Decl::Constructor(info));
                }
                Decl::Recursor(mut info) => {
                    info.name = name_map[info.name.0 as usize];
                    remap_names_slice(name_map, &mut info.level_params);
                    info.ty = ExprId(persist_base + info.ty.0);
                    remap_names_slice(name_map, &mut info.all);
                    for r in info.rules.iter_mut() {
                        r.ctor = name_map[r.ctor.0 as usize];
                        r.rhs = ExprId(persist_base + r.rhs.0);
                    }
                    arena.push_decl(Decl::Recursor(info));
                }
            }
        }
        boundaries.push(arena.num_decls() as u32);
        for mut span in persist.inductive_blocks {
            for edge in [
                &mut span.types_start,
                &mut span.types_end,
                &mut span.ctors_start,
                &mut span.ctors_end,
                &mut span.recs_start,
                &mut span.recs_end,
            ] {
                *edge = boundaries[*edge as usize];
            }
            arena.inductive_blocks.push(span);
        }
        // Release persistent shard storage immediately; if no proof tail will be needed in Phase B,
        // drop `name_map` / `level_map` right away too.
        if !had_theorem || shard.proof_tail.is_none() {
            shard.proof_tail = None;
            shard.name_map = Vec::new();
            shard.level_map = Vec::new();
        }
    }

    Ok(pending_proofs)
}

/// Phase B shared helper: bulk-append each shard's pre-split `ProofTailShard` strictly above
/// `proof_ckpt` with O(1) proof-root remapping and immediately drop each tail before Phase C.
#[allow(clippy::too_many_arguments)]
fn materialize_wave_proofs(
    pending_proofs: Vec<PendingTheoremProof>,
    shards: &mut [DecodedLazyModule],
    arena: &mut GlobalArena,
    verified_theorem_all: &VerifiedTheoremAll,
    wave_decl_start: usize,
    undo_slots: &mut Vec<UndoTheoremSlot>,
    materialized_slots: Option<&mut Vec<usize>>,
    upgraded_base_slots: Option<&mut Vec<usize>>,
    extra_theorems: &mut Vec<Decl>,
) -> Result<()> {
    let mut materialized_slots = materialized_slots;
    let mut upgraded_base_slots = upgraded_base_slots;
    let mut seen_slot_in_wave: FxHashSet<usize> = FxHashSet::default();
    let mut tail_bases: Vec<u32> = vec![u32::MAX; shards.len()];

    if !pending_proofs.is_empty() {
        let mut total_exprs = 0usize;
        let mut total_binders = 0usize;
        let mut total_levels = 0usize;
        for shard in shards.iter() {
            if let Some(tail) = shard.proof_tail.as_ref() {
                total_exprs = total_exprs.saturating_add(tail.expr_hot.len());
                total_binders = total_binders.saturating_add(tail.cold_binders.len());
                total_levels = total_levels.saturating_add(tail.cold_levels.len());
            }
        }
        arena.reserve_ephemeral_tail(total_exprs, total_binders, total_levels);
    }

    let ensure_tail_expr = |shard_idx: usize,
                            src_val: ExprId,
                            shards: &mut [DecodedLazyModule],
                            tail_bases: &mut [u32],
                            arena: &mut GlobalArena|
     -> Result<ExprId> {
        let shard = &mut shards[shard_idx];
        if src_val.0 < shard.persist_exprs_len {
            return Ok(ExprId(shard.persist_base + src_val.0));
        }
        let tail_base = if tail_bases[shard_idx] != u32::MAX {
            tail_bases[shard_idx]
        } else {
            let base = if let Some(mut tail) = shard.proof_tail.take() {
                intern_name_nodes_into(tail.extra_names, &mut shard.name_map, arena);
                intern_level_nodes_into(
                    &tail.extra_levels,
                    &shard.name_map,
                    &mut shard.level_map,
                    arena,
                );
                let b = arena.append_uninterned_exprs_split_bulk(
                    &mut tail.expr_hot,
                    &mut tail.expr_uses,
                    &mut tail.cold_binders,
                    &mut tail.cold_levels,
                    &mut tail.cold_bignats,
                    &mut tail.cold_strings,
                    shard.persist_exprs_len,
                    shard.persist_base,
                    &shard.name_map,
                    &shard.level_map,
                )?;
                shard.name_map = Vec::new();
                shard.level_map = Vec::new();
                b
            } else {
                shard.name_map = Vec::new();
                shard.level_map = Vec::new();
                arena.num_exprs() as u32
            };
            tail_bases[shard_idx] = base;
            base
        };
        Ok(ExprId(tail_base + (src_val.0 - shard.persist_exprs_len)))
    };

    for pt in pending_proofs {
        let Some(slot_id) = arena.get_decl_id(pt.name) else {
            continue;
        };
        let slot = slot_id.0 as usize;
        let is_primary = !verified_theorem_all.contains(pt.name) && seen_slot_in_wave.insert(slot);
        if is_primary {
            if !matches!(arena.decls[slot], Decl::Axiom { .. }) {
                return Err(KernelError::new(
                    "olean_duplicate_constant",
                    arena.format_name(pt.name),
                ));
            }
            let r_val = ensure_tail_expr(pt.shard_idx, pt.src_val, shards, &mut tail_bases, arena)?;
            let thm_all = match &pt.all {
                Some(slice) => slice.clone(),
                None => Box::new([pt.name]),
            };
            let thm_decl = Decl::Theorem {
                name: pt.name,
                level_params: pt.level_params,
                ty: pt.ty,
                val: r_val,
                all: thm_all,
            };
            // Push appends without modifying decl_by_name (already mapped to `slot`),
            // then swap_remove moves the old stub into the undo log without cloning its levels.
            arena.push_decl(thm_decl);
            let stub_decl = arena.decls.swap_remove(slot);
            undo_slots.push(UndoTheoremSlot {
                slot,
                stub_decl,
                name: pt.name,
                all: pt.all,
            });
            if let Some(slots) = materialized_slots.as_deref_mut() {
                slots.push(slot);
            }
            if slot < wave_decl_start {
                if let Some(upgraded) = upgraded_base_slots.as_deref_mut() {
                    upgraded.push(slot);
                }
            }
        } else {
            let sig_and_all_ok = match &arena.decls[slot] {
                Decl::Theorem {
                    level_params: cur_lps,
                    ty: cur_ty,
                    all: cur_all,
                    ..
                } => {
                    let all_ok = match pt.all.as_deref() {
                        Some(slice) => cur_all.as_ref() == slice,
                        None => cur_all.as_ref() == [pt.name],
                    };
                    cur_lps.as_ref() == pt.level_params.as_ref()
                        && lazy_expr_eq(arena, *cur_ty, pt.ty)
                        && all_ok
                }
                Decl::Axiom {
                    level_params: cur_lps,
                    ty: cur_ty,
                    is_unsafe: false,
                    ..
                } => {
                    verified_theorem_all.matches_compact(pt.name, pt.all.as_deref()) == Some(true)
                        && cur_lps.as_ref() == pt.level_params.as_ref()
                        && lazy_expr_eq(arena, *cur_ty, pt.ty)
                }
                Decl::Axiom { .. }
                | Decl::Definition { .. }
                | Decl::Opaque { .. }
                | Decl::Quot { .. }
                | Decl::Inductive(_)
                | Decl::Constructor(_)
                | Decl::Recursor(_) => false,
            };
            if !sig_and_all_ok {
                return Err(KernelError::new(
                    "olean_duplicate_constant",
                    arena.format_name(pt.name),
                ));
            }
            let r_val = ensure_tail_expr(pt.shard_idx, pt.src_val, shards, &mut tail_bases, arena)?;
            let same_as_materialized = matches!(
                &arena.decls[slot],
                Decl::Theorem {
                    level_params: cur_lps,
                    ty: cur_ty,
                    val: cur_val,
                    all: cur_all,
                    ..
                } if cur_lps.as_ref() == pt.level_params.as_ref()
                    && lazy_expr_eq(arena, *cur_ty, pt.ty)
                    && lazy_expr_eq(arena, *cur_val, r_val)
                    && match pt.all.as_deref() {
                        Some(slice) => cur_all.as_ref() == slice,
                        None => cur_all.as_ref() == [pt.name],
                    }
            );
            if !same_as_materialized {
                let already_queued = extra_theorems.iter().any(|ex| {
                    matches!(
                        ex,
                        Decl::Theorem {
                            name: ex_name,
                            level_params: ex_lps,
                            ty: ex_ty,
                            val: ex_val,
                            all: ex_all,
                        } if *ex_name == pt.name
                            && ex_lps.as_ref() == pt.level_params.as_ref()
                            && lazy_expr_eq(arena, *ex_ty, pt.ty)
                            && lazy_expr_eq(arena, *ex_val, r_val)
                            && match pt.all.as_deref() {
                                Some(slice) => ex_all.as_ref() == slice,
                                None => ex_all.as_ref() == [pt.name],
                            }
                    )
                });
                if !already_queued {
                    let thm_all = pt.all.unwrap_or_else(|| Box::new([pt.name]));
                    extra_theorems.push(Decl::Theorem {
                        name: pt.name,
                        level_params: pt.level_params,
                        ty: pt.ty,
                        val: r_val,
                        all: thm_all,
                    });
                }
            }
        }
    }
    Ok(())
}

/// Stream a module closure in memory-budgeted topological waves, materializing each wave's
/// `Decl::Theorem` proof bodies strictly above `GlobalArena::checkpoint()`, invoking `verify_wave`,
/// and immediately reclaiming all proof-exclusive expressions via `GlobalArena::rollback()`.
pub fn load_closure_lazy_with_hook<F>(
    search: &OleanSearchPath,
    entries: &[impl AsRef<str>],
    options: &LazyLoadOptions,
    num_threads: usize,
    mut verify_wave: F,
) -> Result<(GlobalArena, LazyClosureSummary)>
where
    F: FnMut(&GlobalArena, &LazyWaveContext<'_>) -> Result<()>,
{
    load_closure_lazy_core(
        search,
        entries,
        options,
        num_threads,
        None,
        false,
        |arena, stage| match stage {
            LazyWaveStage::Durable(_) => Ok(()),
            LazyWaveStage::Theorems(ctx) => verify_wave(arena, &ctx),
        },
    )
}

/// Two-phase streaming wave loader that verifies durable declarations & theorem signatures BEFORE
/// taking `GlobalArena::checkpoint()` (so durable `MonotonicSessionCache` entries stay warm across
/// waves with zero ephemeral `ExprId` references), then materializes wave theorem proof bodies
/// strictly above the checkpoint, invokes `verify_theorems`, and immediately demotes & rolls back.
pub fn load_closure_lazy_with_two_phase_hooks<F>(
    search: &OleanSearchPath,
    entries: &[impl AsRef<str>],
    options: &LazyLoadOptions,
    num_threads: usize,
    on_stage: F,
) -> Result<(GlobalArena, LazyClosureSummary)>
where
    F: FnMut(&GlobalArena, LazyWaveStage<'_>) -> Result<()>,
{
    load_closure_lazy_core(search, entries, options, num_threads, None, true, on_stage)
}

/// Two-phase streaming wave loader that also optionally collects exact SHA-256 digests of every
/// decoded `.olean`/sidecar buffer in each wave for zero-TOCTOU receipt generation.
pub fn load_closure_lazy_with_two_phase_hooks_and_digests<F>(
    search: &OleanSearchPath,
    entries: &[impl AsRef<str>],
    options: &LazyLoadOptions,
    num_threads: usize,
    digests: Option<&mut Vec<LoadedInputDigest>>,
    on_stage: F,
) -> Result<(GlobalArena, LazyClosureSummary)>
where
    F: FnMut(&GlobalArena, LazyWaveStage<'_>) -> Result<()>,
{
    load_closure_lazy_core(
        search,
        entries,
        options,
        num_threads,
        digests,
        true,
        on_stage,
    )
}

/// Unified streaming wave state machine shared by single-phase (`load_closure_lazy_with_hook`)
/// and two-phase (`load_closure_lazy_with_two_phase_hooks*`) loaders.
fn load_closure_lazy_core<F>(
    search: &OleanSearchPath,
    entries: &[impl AsRef<str>],
    options: &LazyLoadOptions,
    num_threads: usize,
    mut digests: Option<&mut Vec<LoadedInputDigest>>,
    two_phase: bool,
    mut on_stage: F,
) -> Result<(GlobalArena, LazyClosureSummary)>
where
    F: FnMut(&GlobalArena, LazyWaveStage<'_>) -> Result<()>,
{
    let total_start = Instant::now();
    let threads = clamp_loader_threads(num_threads);

    let plan = plan_lazy_closure(search, entries, options, threads)?;
    let waves = partition_into_waves(&plan.load_order, options.wave_budget_bytes);

    let mut arena = GlobalArena::new_uninterned();
    let mut verified_theorem_all = VerifiedTheoremAll::default();
    let mut hook_time = Duration::ZERO;
    let mut summary = LazyClosureSummary {
        modules: plan.load_order.len(),
        waves: waves.len(),
        discovery_time: plan.discovery_time,
        ..LazyClosureSummary::default()
    };

    let use_prefetch = options.prefetch_next_wave && threads >= 2 && waves.len() >= 2;
    let collect_digests = digests.is_some();
    let prefetch_threads = if collect_digests {
        (threads / 2).clamp(1, 2)
    } else {
        1
    };
    let mut prefetched: Option<Result<Vec<DecodedLazyModule>>> = None;

    for (wave_index, range) in waves.iter().cloned().enumerate() {
        let wave_entries = &plan.load_order[range];
        let wave_mod_names: Vec<String> = wave_entries.iter().map(|e| e.name.clone()).collect();

        let mut shards = match prefetched.take() {
            Some(res) => res?,
            None => decode_wave_modules(
                wave_entries,
                options.include_private,
                threads,
                collect_digests,
            )?,
        };
        let next_entries = if use_prefetch && wave_index + 1 < waves.len() {
            Some(&plan.load_order[waves[wave_index + 1].clone()])
        } else {
            None
        };

        let run_wave_body = || -> Result<()> {
            let mut wave_bytes = 0u64;
            for m in &mut shards {
                wave_bytes = wave_bytes.saturating_add(m.total_bytes);
                if m.has_private {
                    summary.private_files_loaded += 1;
                }
                if let Some(out) = digests.as_deref_mut() {
                    out.append(&mut m.digests);
                }
            }
            summary.total_bytes = summary.total_bytes.saturating_add(wave_bytes);

            let exprs_before_wave = arena.num_exprs();
            let wave_decl_start = arena.num_decls();
            let wave_block_start = arena.inductive_blocks.len();

            // Phase A: Bulk-append pre-split persistent shards & drop them immediately BEFORE
            // `merge_reexports`, `topo_sort_arena_range`, and Phase A2 `verify_wave_durable`.
            let pending_proofs =
                stage_wave_persistent(&mut shards, &mut arena, &verified_theorem_all)?;

            merge_reexports(&mut arena, wave_decl_start, wave_block_start)?;
            if two_phase {
                crate::kernel::decl::topo_sort_arena_range(&mut arena, wave_decl_start)?;
            }

            let persistent_decls_added = arena.num_decls() - wave_decl_start;
            let proof_ckpt = arena.checkpoint();

            if two_phase {
                let durable_ctx = LazyDurableWaveContext {
                    wave_index,
                    module_names: &wave_mod_names,
                    wave_decl_start,
                    wave_decl_end: arena.num_decls(),
                };
                let durable_hook_start = Instant::now();
                let durable_res = on_stage(&arena, LazyWaveStage::Durable(durable_ctx));
                hook_time += durable_hook_start.elapsed();
                durable_res?;
            }

            // Phase B: Bulk-append wave theorem proof tails strictly ABOVE `proof_ckpt`.
            let mut undo_slots: Vec<UndoTheoremSlot> = Vec::with_capacity(pending_proofs.len());
            let mut materialized_slots: Vec<usize> = Vec::with_capacity(pending_proofs.len());
            let mut extra_theorems: Vec<Decl> = Vec::new();
            let mut upgraded_base_slots: Vec<usize> = Vec::new();
            materialize_wave_proofs(
                pending_proofs,
                &mut shards,
                &mut arena,
                &verified_theorem_all,
                wave_decl_start,
                &mut undo_slots,
                two_phase.then_some(&mut materialized_slots),
                (!two_phase).then_some(&mut upgraded_base_slots),
                &mut extra_theorems,
            )?;

            // Release all decoded wave shards BEFORE theorem verification runs!
            drop(shards);

            let exprs_peak_in_wave = arena.num_exprs();
            if exprs_peak_in_wave > summary.peak_expr_nodes {
                summary.peak_expr_nodes = exprs_peak_in_wave;
            }

            let verify_res = if two_phase {
                let wave_ctx = LazyWaveContext {
                    wave_index,
                    module_names: &wave_mod_names,
                    wave_decl_start,
                    wave_decl_end: arena.num_decls(),
                    proof_ckpt_exprs: proof_ckpt.exprs_len,
                    materialized_theorem_slots: &materialized_slots,
                    extra_theorems: &extra_theorems,
                };
                let hook_start = Instant::now();
                let res = on_stage(&arena, LazyWaveStage::Theorems(wave_ctx));
                hook_time += hook_start.elapsed();
                res
            } else {
                match crate::kernel::decl::topo_sort_arena_range_with_upgrades(
                    &mut arena,
                    wave_decl_start,
                    &upgraded_base_slots,
                ) {
                    Ok(()) => {
                        for u in &mut undo_slots {
                            let post_topo_slot = arena
                                .get_decl_id(u.name)
                                .expect("materialized theorem remains indexed after wave topo-sort")
                                .0 as usize;
                            u.slot = post_topo_slot;
                            materialized_slots.push(post_topo_slot);
                        }
                        let wave_ctx = LazyWaveContext {
                            wave_index,
                            module_names: &wave_mod_names,
                            wave_decl_start,
                            wave_decl_end: arena.num_decls(),
                            proof_ckpt_exprs: proof_ckpt.exprs_len,
                            materialized_theorem_slots: &materialized_slots,
                            extra_theorems: &extra_theorems,
                        };
                        let hook_start = Instant::now();
                        let res = on_stage(&arena, LazyWaveStage::Theorems(wave_ctx));
                        hook_time += hook_start.elapsed();
                        res
                    }
                    Err(err) => Err(err),
                }
            };

            // Phase D: Unconditionally demote verified theorems back to proof-stripped stubs & reclaim!
            drop(extra_theorems);
            let theorems_materialized = undo_slots.len();
            for u in undo_slots {
                arena.decls[u.slot] = u.stub_decl;
                if verify_res.is_ok() {
                    verified_theorem_all.insert_compact(u.name, u.all);
                }
            }
            arena.rollback(proof_ckpt);

            verify_res?;

            let exprs_after_reclaim = arena.num_exprs();
            let exprs_reclaimed = exprs_peak_in_wave.saturating_sub(exprs_after_reclaim);
            summary.theorems_verified_and_stripped += theorems_materialized;
            summary.total_exprs_reclaimed += exprs_reclaimed;
            summary.wave_reports.push(LazyWaveReport {
                wave_index,
                modules: wave_mod_names.len(),
                wave_bytes,
                persistent_decls_added,
                theorems_materialized,
                exprs_before_wave,
                exprs_peak_in_wave,
                exprs_after_reclaim,
                exprs_reclaimed,
            });
            Ok(())
        };

        if let Some(next_wave_entries) = next_entries {
            let include_priv = options.include_private;
            let (body_res, next_res) = thread::scope(|scope| {
                let handle = scope.spawn(move || {
                    decode_wave_modules(
                        next_wave_entries,
                        include_priv,
                        prefetch_threads,
                        collect_digests,
                    )
                });
                let body_res = run_wave_body();
                let next_res = handle.join().expect("lazy wave prefetch worker panicked");
                (body_res, next_res)
            });
            body_res?;
            prefetched = Some(next_res);
        } else {
            run_wave_body()?;
        }
    }

    summary.total_decls = arena.num_decls();
    summary.retained_expr_nodes = arena.num_exprs();
    if summary.retained_expr_nodes > summary.peak_expr_nodes {
        summary.peak_expr_nodes = summary.retained_expr_nodes;
    }
    summary.elapsed = total_start.elapsed();
    summary.loading_time = summary.elapsed.saturating_sub(hook_time);
    Ok((arena, summary))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selective_remap_preserves_shared_dag_and_proof_checkpoint() {
        fn roots(arena: &mut GlobalArena) -> (ExprId, ExprId) {
            let n = arena.intern_name_str(NameId::ANONYMOUS, "f");
            let u = arena.intern_name_num(n, 7);
            let param = arena.intern_level(LevelNode::Param(u));
            let succ = arena.intern_level(LevelNode::Succ(param));
            let max = arena.intern_level(LevelNode::Max(succ, succ));
            let imax = arena.intern_level(LevelNode::IMax(max, param));
            let sig = arena.intern_const(n, &[imax, LevelId::ZERO, max]);
            let proof_name = arena.intern_name_str(n, "proof");
            let leaf = arena.intern_const(proof_name, &[]);
            let proj = arena.intern_proj(proof_name, 1, leaf);
            let annot = arena.intern_mdata(proj);
            let mut body = arena.intern_let(n, sig, annot, leaf, true);
            for _ in 0..16_384 {
                body = arena.intern_app(body, body);
            }
            let lam = arena.intern_lam(u, sig, body, BinderInfo::Implicit);
            (sig, arena.intern_forall(n, sig, lam, BinderInfo::Default))
        }

        let mut src = GlobalArena::new();
        let (sig, proof) = roots(&mut src);
        src.intern_str("unreachable");
        let mut dst = GlobalArena::new();
        // Ensure that name, level and expression IDs differ between arenas.
        dst.intern_name_str(NameId::ANONYMOUS, "unrelated");
        dst.intern_level(LevelNode::Succ(LevelId::ZERO));
        dst.intern_bvar(0);
        let mut remap = SelectiveRemap::new(&src);
        let mapped_sig = remap.copy_expr(&src, &mut dst, sig);
        assert_eq!(dst.num_exprs(), 2);
        assert!(dst.lookup_name_path(&["f", "proof"]).is_none());

        let checkpoint = dst.checkpoint();
        let mapped_proof = remap.copy_expr(&src, &mut dst, proof);
        assert_eq!(remap.copy_expr(&src, &mut dst, proof), mapped_proof);
        assert!(!dst.cold_strings.iter().any(|s| s.as_ref() == "unreachable"));
        let copied = dst.num_exprs();
        // Rebuilding in the destination must hit the same interned nodes.
        assert_eq!(roots(&mut dst), (mapped_sig, mapped_proof));
        assert_eq!(dst.num_exprs(), copied);
        let binder = dst.get_expr_binder(mapped_proof).unwrap();
        assert_eq!(dst.format_name(binder.name), "f");
        dst.rollback(checkpoint);
        assert_eq!(dst.num_exprs(), 2);
        assert!(dst.lookup_name_path(&["f", "proof"]).is_none());
        assert_eq!(dst.get_const_levels(mapped_sig).len(), 3);
    }

    #[test]
    fn split_lazy_module_preserves_shared_dag_literals_and_proof_checkpoint() {
        let mut raw = GlobalArena::new_uninterned();
        let n_f = raw.intern_name_str(NameId::ANONYMOUS, "f");
        let n_u = raw.intern_name_num(n_f, 7);
        let n_proof = raw.intern_name_str(n_f, "proof_only");
        let n_dead = raw.intern_name_str(NameId::ANONYMOUS, "dead_name");
        let l_param = raw.intern_level(LevelNode::Param(n_u));
        let l_succ = raw.intern_level(LevelNode::Succ(l_param));
        let l_proof_only = raw.intern_level(LevelNode::Param(n_proof));

        let big_val = num_bigint::BigUint::from(1u128 << 100);
        let e_big_shared = raw.push_uninterned_nat_big(&big_val);
        let e_str_shared = raw.push_uninterned_str("shared_lit");
        let e_sig = raw.push_uninterned_const(n_f, &[l_succ, LevelId::ZERO]);
        let e_ty = raw.push_uninterned_app(e_sig, e_big_shared);
        let _e_dead = raw.push_uninterned_const(n_dead, &[]);

        let e_proof_leaf = raw.push_uninterned_const(n_proof, &[l_proof_only]);
        let e_proof_str = raw.push_uninterned_str("proof_only_lit");
        let e_proj = raw.push_uninterned_proj(n_proof, 1, e_proof_leaf);
        let e_mdata = raw.push_uninterned_mdata(e_proj);
        let mut body = raw.push_uninterned_let(n_f, e_ty, e_mdata, e_str_shared, true);
        body = raw.push_uninterned_app(body, e_proof_str);
        for _ in 0..8_192 {
            body = raw.push_uninterned_app(body, body);
        }
        let lam = raw.push_uninterned_lam(n_u, e_ty, body, BinderInfo::Implicit);

        raw.push_decl(Decl::Theorem {
            name: n_f,
            level_params: Box::new([n_u]),
            ty: e_ty,
            val: lam,
            all: Box::new([n_f]),
        });

        let (mut persist, mut proof_tail_opt, persist_exprs_len) = split_lazy_module(raw);
        assert!(proof_tail_opt.is_some());
        assert_eq!(persist.decls.len(), 1);

        let mut dst = GlobalArena::new_uninterned();
        dst.intern_name_str(NameId::ANONYMOUS, "unrelated");
        dst.intern_level(LevelNode::Succ(LevelId::ZERO));
        dst.push_uninterned_bvar(0);

        let mut name_map = Vec::new();
        let mut level_map = Vec::new();
        intern_name_nodes_into(std::mem::take(&mut persist.names), &mut name_map, &mut dst);
        intern_level_nodes_into(&persist.levels, &name_map, &mut level_map, &mut dst);
        let persist_base = dst
            .append_uninterned_exprs_split_bulk(
                &mut persist.expr_hot,
                &mut persist.expr_uses,
                &mut persist.cold_binders,
                &mut persist.cold_levels,
                &mut persist.cold_bignats,
                &mut persist.cold_strings,
                0,
                0,
                &name_map,
                &level_map,
            )
            .expect("persist bulk append");

        // Zero proof-only or dead names exist before checkpoint.
        assert!(dst.lookup_name_path(&["f", "proof_only"]).is_none());
        assert!(dst.lookup_name_path(&["dead_name"]).is_none());
        let exprs_at_ckpt = dst.num_exprs();
        let ckpt = dst.checkpoint();

        let Decl::Theorem {
            ty: p_ty,
            val: split_val,
            ..
        } = &persist.decls[0]
        else {
            panic!("expected theorem");
        };
        let mapped_ty = ExprId(persist_base + p_ty.0);
        assert!(mapped_ty.0 < exprs_at_ckpt as u32);
        assert!(split_val.0 >= persist_exprs_len);

        let mut tail = proof_tail_opt.take().unwrap();
        intern_name_nodes_into(tail.extra_names, &mut name_map, &mut dst);
        intern_level_nodes_into(&tail.extra_levels, &name_map, &mut level_map, &mut dst);
        let tail_base = dst
            .append_uninterned_exprs_split_bulk(
                &mut tail.expr_hot,
                &mut tail.expr_uses,
                &mut tail.cold_binders,
                &mut tail.cold_levels,
                &mut tail.cold_bignats,
                &mut tail.cold_strings,
                persist_exprs_len,
                persist_base,
                &name_map,
                &level_map,
            )
            .expect("proof tail bulk append");
        let mapped_val = ExprId(tail_base + (split_val.0 - persist_exprs_len));
        assert!(mapped_val.0 >= exprs_at_ckpt as u32);
        assert!(dst.lookup_name_path(&["f", "proof_only"]).is_some());
        assert!(dst.lookup_name_path(&["dead_name"]).is_none());
        // Persistent domain type referenced from proof-tail Lam points strictly below checkpoint.
        let lam_hot = dst.get_expr(mapped_val);
        assert_eq!(lam_hot.tag, ExprTag::Lam);
        assert_eq!(ExprId(lam_hot.a), mapped_ty);

        dst.rollback(ckpt);
        assert_eq!(dst.num_exprs(), exprs_at_ckpt);
        assert!(dst.lookup_name_path(&["f", "proof_only"]).is_none());
    }

    #[test]
    fn verified_theorem_all_singleton_and_mutual() {
        let mut arena = GlobalArena::new();
        let a = arena.intern_name_str(NameId::ANONYMOUS, "a");
        let b = arena.intern_name_str(NameId::ANONYMOUS, "b");
        let mut v = VerifiedTheoremAll::default();

        v.insert_compact(a, None);
        assert!(v.contains(a));
        assert_eq!(v.is_singleton(a), Some(true));
        assert_eq!(v.matches_compact(a, None), Some(true));
        assert_eq!(v.matches_compact(a, Some(&[a, b])), Some(false));
        assert!(v.mutual.is_empty());

        v.insert_compact(b, Some(Box::new([a, b])));
        assert!(v.contains(b));
        assert_eq!(v.is_singleton(b), Some(false));
        assert_eq!(v.matches_compact(b, Some(&[a, b])), Some(true));
        assert_eq!(v.matches_compact(b, None), Some(false));
        assert_eq!(v.mutual.len(), 1);
    }
}
