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
    discover::{
        clamp_loader_threads, context, merge_reexports, metadata_with_private,
        open_regular_contained_file, read_exact_file, LoadOptions, LoadedInputDigest, Metadata,
        OleanSearchPath, ResolveCache, Toolchain,
    },
    fast::{discover_generic, postorder_generic},
    load_olean_into_arena_with_scratch, lower_private_parts_with_scratch,
    private::{
        inspect_module_metadata_with_sidecars, read_sibling_bytes_matching_identity, FileIdentity,
    },
    DecodeScratch,
};
use crate::arena::intern::{GlobalArena, InductiveBlockSpan};
use crate::arena::names::{CompactNames, NameRef};
use crate::parse::reexport::{ExtraTheoremOrigin, ModuleAncestors};
use crate::types::*;
use flk_ir::src_ir::{
    ExprStore, SrcNode, HIGH_USE, MAX_28BIT, NAT_COLD_BIG, NAT_INLINE_U32, NAT_TABLE_U64,
    SINGLETON_BIT, TAG_APP, TAG_BVAR, TAG_BYTES, TAG_CONST, TAG_FVAR, TAG_LAM, TAG_LET, TAG_NAT,
    TAG_PI, TAG_PROJ, TAG_SORT, TAG_STR,
};
use rustc_hash::{FxHashMap, FxHashSet};
use std::{
    io::Cursor,
    path::PathBuf,
    sync::{Condvar, Mutex},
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
    pub cross_module_upgrades: usize,
    pub extra_theorems_count: usize,
    pub extra_theorem_origins: Vec<ExtraTheoremOrigin>,
    pub has_cross_module_axiom_collision: bool,
    pub has_non_ancestor_extra_theorems: bool,
    pub load_order: Vec<String>,
    pub module_imports: Vec<Vec<String>>,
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
        let dm = discovered.remove(&name).ok_or_else(|| {
            KernelError::new(
                "olean_internal",
                format!("ordered module `{name}` missing from discovery table"),
            )
        })??;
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

/// Flat compact name buffer for pre-split `.olean` lazy shards (zero per-name `Box<str>`
/// heap allocations). Slot `0` is `NameId::ANONYMOUS` iff `has_anon_zero` is `true`
/// (`PersistShard`); `ProofTailShard` never contains `Anonymous` (`has_anon_zero == false`).
#[derive(Default)]
struct CompactNameChunk {
    nodes: Vec<(u32, u32, u32)>,
    bytes: String,
    has_anon_zero: bool,
}

impl CompactNameChunk {
    fn with_capacity(n_nodes: usize, has_anon_zero: bool) -> Self {
        Self {
            nodes: Vec::with_capacity(n_nodes),
            bytes: String::with_capacity(n_nodes.saturating_mul(6)),
            has_anon_zero,
        }
    }

    #[inline]
    fn push_anon(&mut self) {
        debug_assert!(self.has_anon_zero && self.nodes.is_empty());
        self.nodes.push((0, 0, 0));
    }

    #[inline]
    fn push_str(&mut self, parent: NameId, s: &str) {
        let start = self.bytes.len() as u32;
        let len = s.len() as u32;
        self.bytes.push_str(s);
        self.nodes.push((parent.0, start, len));
    }

    #[inline]
    fn push_num(&mut self, parent: NameId, n: u64) {
        self.nodes
            .push((parent.0 | (1 << 31), n as u32, (n >> 32) as u32));
    }
}

/// Persistent (non-proof) portion of one decoded `.olean` module, produced in parallel inside
/// worker threads and immediately dropped as soon as Phase A bulk-appends it into `GlobalArena`.
struct PersistShard {
    names: CompactNameChunk,
    levels: Vec<LevelNode>,
    exprs: ExprStore,
    expr_wide: WideStore,
    cold_binders: Vec<ColdBinder>,
    cold_bignats: Vec<num_bigint::BigUint>,
    cold_strings: Vec<Box<str>>,
    cold_bytes: Vec<Box<[u8]>>,
    ind_v320_flags: Vec<(NameId, u8)>,
    format_version: Option<Box<str>>,
    decls: Vec<Decl>,
    decl_origins: Vec<(u32, usize)>,
    inductive_blocks: Vec<InductiveBlockSpan>,
}

/// Proof-exclusive portion of one decoded `.olean` module (`ExprId >= persist_exprs_len`,
/// `NameId >= persist_names_len`, `LevelId >= persist_levels_len`), bulk-appended strictly above
/// `GlobalArena::checkpoint()` in Phase B and immediately dropped before Phase C verification.
struct ProofTailShard {
    extra_names: CompactNameChunk,
    extra_levels: Vec<LevelNode>,
    exprs: ExprStore,
    expr_wide: WideStore,
    cold_binders: Vec<ColdBinder>,
    cold_bignats: Vec<num_bigint::BigUint>,
    cold_strings: Vec<Box<str>>,
    cold_bytes: Vec<Box<[u8]>>,
}

struct DecodedLazyModule {
    persist: Option<PersistShard>,
    proof_tail: Option<ProofTailShard>,
    persist_exprs_len: u32,
    persist_base: u32,
    name_map: Vec<NameId>,
    level_map: Vec<LevelId>,
    private_files_loaded: usize,
    total_bytes: u64,
    digests: Vec<LoadedInputDigest>,
    blake3_parts: Vec<(String, super::cache::ModulePartHashes)>,
    /// `true` when this chunk contains an out-of-order/cyclic module or defines a `Quot` or
    /// well-known literal/nat-cmp type, requiring wave-level `topo_sort_arena_range`.
    needs_wave_topo: bool,
    /// Deduplicated chunk-local persistent `NameId`s referenced by `Const`/`Proj` in this chunk
    /// that were NOT defined earlier within the same chunk. If every name here is already in
    /// `arena.decl_by_name` before this chunk's decls are pushed (and `!needs_wave_topo`),
    /// the chunk introduces zero backward dependencies within the wave.
    external_persist_refs: Vec<NameId>,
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

/// Temporary tail-partition tag for chunk-local `ExprId` / `NameId` remapping (bit 27 so
/// tagged IDs still fit cleanly inside `PackedExpr::a()`'s 28-bit field without truncation).
const TAIL_TAG: u32 = 1 << 27;
/// Temporary tail-partition tag for chunk-local `LevelId` remapping (bit 30 so tagged IDs
/// never collide with bit 31 `packed_tag::CONST_SINGLETON_BIT`).
const TAIL_LEVEL_TAG: u32 = 1 << 30;
const TAIL_NAME_NUM_BIT: u32 = 1 << 31;
const TAIL_NAME_PARENT_IS_TAIL: u32 = 1 << 30;
const TAIL_NAME_MAX_ID: usize = 1 << 27;
const MAX_RETAINED_SPLIT_SCRATCH_ELEMS: usize = 131_072;

/// Reusable per-worker decode, reachability, remapping, and order-verification buffers
/// persisted across all chunks and waves in a `--lazy-proofs` run.
#[derive(Default)]
struct LazySplitScratch {
    decode: DecodeScratch,
    name_state: Vec<u8>,
    level_state: Vec<u8>,
    expr_state: Vec<u8>,
    name_remap: Vec<u32>,
    level_remap: Vec<u32>,
    expr_remap: Vec<u32>,
    level_stack: Vec<LevelId>,
    expr_stack: Vec<ExprId>,
    bignat_refs: Vec<u32>,
    string_refs: Vec<u32>,
    bytes_refs: Vec<u32>,
    unit_of_name: Vec<u32>,
    max_unit: Vec<u32>,
    seen_ext_names: Vec<u32>,
}

impl LazySplitScratch {
    #[inline]
    fn trim_if_huge(&mut self) {
        #[inline]
        fn trim_vec<T>(v: &mut Vec<T>, max_cap: usize) {
            if v.capacity() > max_cap {
                *v = Vec::new();
            } else {
                v.clear();
            }
        }
        trim_vec(&mut self.name_state, MAX_RETAINED_SPLIT_SCRATCH_ELEMS);
        trim_vec(&mut self.level_state, MAX_RETAINED_SPLIT_SCRATCH_ELEMS);
        trim_vec(&mut self.expr_state, MAX_RETAINED_SPLIT_SCRATCH_ELEMS);
        trim_vec(&mut self.name_remap, MAX_RETAINED_SPLIT_SCRATCH_ELEMS);
        trim_vec(&mut self.level_remap, MAX_RETAINED_SPLIT_SCRATCH_ELEMS);
        trim_vec(&mut self.expr_remap, MAX_RETAINED_SPLIT_SCRATCH_ELEMS);
        trim_vec(&mut self.level_stack, 65_536);
        trim_vec(&mut self.expr_stack, 262_144);
        trim_vec(&mut self.bignat_refs, 65_536);
        trim_vec(&mut self.string_refs, 65_536);
        trim_vec(&mut self.bytes_refs, 65_536);
        trim_vec(&mut self.unit_of_name, MAX_RETAINED_SPLIT_SCRATCH_ELEMS);
        trim_vec(&mut self.max_unit, MAX_RETAINED_SPLIT_SCRATCH_ELEMS);
        trim_vec(&mut self.seen_ext_names, 262_144);
    }
}

#[inline(always)]
fn untag_tail(id: u32, persist_len: u32) -> u32 {
    if (id & TAIL_TAG) != 0 {
        persist_len + (id & !TAIL_TAG)
    } else {
        id
    }
}

#[inline(always)]
fn untag_level_tail(id: u32, persist_len: u32) -> u32 {
    if (id & TAIL_LEVEL_TAG) != 0 {
        persist_len + (id & !TAIL_LEVEL_TAG)
    } else {
        id
    }
}

/// Returns `true` if `decl` is a `Decl::Quot` or defines one of the well-known literal / `Nat`
/// comparison / equality types that `topo_sort_arena_range` injects implicit dependency edges to.
#[inline]
fn defines_well_known_topo_name(names: &CompactNames, decl: &Decl) -> bool {
    if matches!(decl, Decl::Quot { .. }) {
        return true;
    }
    let id = decl.name().0;
    let Some((parent, leaf)) = names.str_seg_bytes(id) else {
        return false;
    };
    match leaf {
        b"Nat" | b"Bool" | b"Eq" | b"String" | b"List" | b"Char" | b"ByteArray" | b"UInt8" => {
            parent == 0
        }
        b"ofList" | b"mk" => {
            matches!(
                names.str_seg_bytes(parent),
                Some((0, b"String")) | Some((0, b"Array"))
            )
        }
        b"ofNat" => {
            matches!(
                names.str_seg_bytes(parent),
                Some((0, b"Char")) | Some((0, b"UInt8"))
            )
        }
        _ => false,
    }
}

/// Verify in O(E_persist) that every active persistent declaration unit in `raw` is already in
/// non-decreasing unit order (`max_unit[root] <= u_idx + 1`), defines no `Quot` or well-known
/// literal type, and collect all `Const`/`Proj` `NameId`s referenced by persistent expressions
/// that are NOT defined within `raw`.
fn check_module_persist_order(
    raw: &GlobalArena,
    expr_state: &[u8],
    unit_of_name: &mut Vec<u32>,
    max_unit: &mut Vec<u32>,
    seen_ext_names: &mut Vec<u32>,
) -> bool {
    seen_ext_names.clear();
    if raw.decls.is_empty() {
        return true;
    }
    unit_of_name.clear();
    unit_of_name.resize(raw.names.len(), 0);

    #[derive(Clone, Copy)]
    enum LocalUnit {
        Single(u32),
        Block(InductiveBlockSpan),
    }

    let mut units: Vec<LocalUnit> = Vec::with_capacity(raw.decls.len());
    let mut block_idx = 0usize;
    let mut decl_idx = 0usize;
    while decl_idx < raw.decls.len() {
        if let Some(span) = raw.inductive_blocks.get(block_idx).copied() {
            if span.types_start as usize == decl_idx {
                let encoded = (units.len() as u32) + 1;
                for d in span.types_start..span.recs_end {
                    let decl = &raw.decls[d as usize];
                    if defines_well_known_topo_name(&raw.names, decl) {
                        return false;
                    }
                    let ni = decl.name().0 as usize;
                    if let Some(slot) = unit_of_name.get_mut(ni) {
                        if *slot == 0 {
                            *slot = encoded;
                        }
                    }
                }
                units.push(LocalUnit::Block(span));
                decl_idx = span.recs_end as usize;
                block_idx += 1;
                continue;
            }
        }
        let decl = &raw.decls[decl_idx];
        if defines_well_known_topo_name(&raw.names, decl) {
            return false;
        }
        let encoded = (units.len() as u32) + 1;
        if let Some(slot) = unit_of_name.get_mut(decl.name().0 as usize) {
            if *slot == 0 {
                *slot = encoded;
            }
        }
        units.push(LocalUnit::Single(decl_idx as u32));
        decl_idx += 1;
    }

    max_unit.clear();
    max_unit.resize(raw.exprs.nodes.len(), 0);
    let has_mdata = !raw.expr_wide.mdata_aliases.is_empty();
    for (i, &st) in expr_state.iter().enumerate() {
        if st != 1 {
            continue;
        }
        let i_u32 = i as u32;
        if has_mdata {
            if let Some(&(raw_in, _)) = raw.expr_wide.mdata_aliases.get(&i_u32) {
                if raw_in >= i_u32 {
                    return false;
                }
                max_unit[i] = max_unit[raw_in as usize];
                continue;
            }
        }
        let node = raw.exprs.nodes[i];
        let m = match node.tag() {
            TAG_CONST => {
                let u = unit_of_name.get(node.a() as usize).copied().unwrap_or(0);
                if u == 0 {
                    seen_ext_names.push(node.a());
                }
                u
            }
            TAG_PROJ => {
                let obj = node.b();
                if obj >= i_u32 {
                    return false;
                }
                let sname = raw.exprs.projs[node.a() as usize].0;
                let u = unit_of_name.get(sname as usize).copied().unwrap_or(0);
                if u == 0 {
                    seen_ext_names.push(sname);
                }
                u.max(max_unit[obj as usize])
            }
            TAG_APP | TAG_LAM | TAG_PI => {
                let a = node.a();
                let b = node.b();
                if a >= i_u32 || b >= i_u32 {
                    return false;
                }
                max_unit[a as usize].max(max_unit[b as usize])
            }
            TAG_LET => {
                let (ty, val) = raw.exprs.lets[node.a() as usize];
                let body = node.b();
                if ty >= i_u32 || val >= i_u32 || body >= i_u32 {
                    return false;
                }
                max_unit[ty as usize]
                    .max(max_unit[val as usize])
                    .max(max_unit[body as usize])
            }
            TAG_NAT | TAG_STR | TAG_BYTES | TAG_SORT | TAG_BVAR | TAG_FVAR => 0,
            _ => return false,
        };
        max_unit[i] = m;
    }

    for (u_idx, &unit) in units.iter().enumerate() {
        let limit_enc = (u_idx as u32) + 1;
        let root_ok = |eid: ExprId| -> bool {
            max_unit
                .get(eid.0 as usize)
                .copied()
                .is_none_or(|m| m <= limit_enc)
        };
        let ok = match unit {
            LocalUnit::Single(d_idx) => match &raw.decls[d_idx as usize] {
                Decl::Theorem { ty, .. } => root_ok(*ty),
                Decl::Axiom { ty, is_unsafe, .. } => *is_unsafe || root_ok(*ty),
                Decl::Definition {
                    name,
                    ty,
                    val,
                    safety,
                    ..
                } => match safety {
                    DefinitionSafety::Safe => root_ok(*ty) && root_ok(*val),
                    DefinitionSafety::Partial => {
                        raw.names.is_last_seg_str(*name, "_unsafe_rec")
                            || (root_ok(*ty) && root_ok(*val))
                    }
                    DefinitionSafety::Unsafe => true,
                },
                Decl::Opaque {
                    ty, val, is_unsafe, ..
                } => *is_unsafe || (root_ok(*ty) && root_ok(*val)),
                Decl::Quot { .. } => return false,
                Decl::Inductive(_) | Decl::Constructor(_) | Decl::Recursor(_) => true,
            },
            LocalUnit::Block(span) => {
                let u_start = span.types_start as usize;
                let u_end = span.recs_end as usize;
                let block_unsafe = raw.decls[u_start..u_end].iter().any(|d| match d {
                    Decl::Inductive(i) => i.is_unsafe,
                    Decl::Constructor(c) => c.is_unsafe,
                    Decl::Recursor(r) => r.is_unsafe,
                    Decl::Axiom { .. }
                    | Decl::Definition { .. }
                    | Decl::Theorem { .. }
                    | Decl::Opaque { .. }
                    | Decl::Quot { .. } => false,
                });
                if block_unsafe {
                    true
                } else {
                    let mut all_ok = true;
                    for decl in &raw.decls[u_start..u_end] {
                        match decl {
                            Decl::Inductive(i) => all_ok &= root_ok(i.ty),
                            Decl::Constructor(c) => all_ok &= root_ok(c.ty),
                            Decl::Recursor(r) => {
                                all_ok &=
                                    root_ok(r.ty) && r.rules.iter().all(|rule| root_ok(rule.rhs));
                            }
                            Decl::Axiom { .. }
                            | Decl::Definition { .. }
                            | Decl::Theorem { .. }
                            | Decl::Opaque { .. }
                            | Decl::Quot { .. } => {}
                        }
                        if !all_ok {
                            break;
                        }
                    }
                    all_ok
                }
            }
        };
        if !ok {
            return false;
        }
    }
    true
}

/// Worker-side builder that splits and pre-merges a contiguous slice of topological modules into
/// ONE deduplicated [`DecodedLazyModule`] chunk (deduplicating persistent names & levels in
/// parallel before the main thread ever touches `GlobalArena`).
struct LazyChunkBuilder {
    persist_names: CompactNames,
    persist_levels: Vec<LevelNode>,
    persist_level_map: FxHashMap<LevelNode, LevelId>,
    p_exprs: ExprStore,
    p_expr_wide: WideStore,
    p_cold_binders: Vec<ColdBinder>,
    p_cold_bignats: Vec<num_bigint::BigUint>,
    p_cold_strings: Vec<Box<str>>,
    p_cold_bytes: Vec<Box<[u8]>>,
    ind_v320_flags: Vec<(NameId, u8)>,
    format_version: Option<Box<str>>,
    decls: Vec<Decl>,
    decl_origins: Vec<(u32, usize)>,
    inductive_blocks: Vec<InductiveBlockSpan>,

    // Proof-tail accumulation using temporary `TAIL_TAG` / `TAIL_LEVEL_TAG` encoding,
    // resolved into the exact `0..persist_len` / `persist_len..` split space in `finish()`.
    tail_name_nodes: Vec<(u32, u32, u32)>,
    tail_name_bytes: String,
    t_levels: Vec<LevelNode>,
    t_exprs: ExprStore,
    t_expr_wide: WideStore,
    t_cold_binders: Vec<ColdBinder>,
    t_cold_bignats: Vec<num_bigint::BigUint>,
    t_cold_strings: Vec<Box<str>>,
    t_cold_bytes: Vec<Box<[u8]>>,

    private_files_loaded: usize,
    total_bytes: u64,
    digests: Vec<LoadedInputDigest>,
    blake3_parts: Vec<(String, super::cache::ModulePartHashes)>,
    needs_wave_topo: bool,
    chunk_defined: Vec<bool>,
    ext_ref_seen: Vec<bool>,
    external_persist_refs: Vec<NameId>,
}

impl LazyChunkBuilder {
    fn new() -> Self {
        let mut persist_level_map = FxHashMap::default();
        persist_level_map.insert(LevelNode::Zero, LevelId::ZERO);
        Self {
            persist_names: CompactNames::new(),
            persist_levels: vec![LevelNode::Zero],
            persist_level_map,
            p_exprs: ExprStore::new(),
            p_expr_wide: WideStore::new(),
            p_cold_binders: Vec::new(),
            p_cold_bignats: Vec::new(),
            p_cold_strings: Vec::new(),
            p_cold_bytes: Vec::new(),
            ind_v320_flags: Vec::new(),
            format_version: None,
            decls: Vec::new(),
            decl_origins: Vec::new(),
            inductive_blocks: Vec::new(),
            tail_name_nodes: Vec::new(),
            tail_name_bytes: String::new(),
            t_levels: Vec::new(),
            t_exprs: ExprStore::new(),
            t_expr_wide: WideStore::new(),
            t_cold_binders: Vec::new(),
            t_cold_bignats: Vec::new(),
            t_cold_strings: Vec::new(),
            t_cold_bytes: Vec::new(),
            private_files_loaded: 0,
            total_bytes: 0,
            digests: Vec::new(),
            blake3_parts: Vec::new(),
            needs_wave_topo: false,
            chunk_defined: Vec::new(),
            ext_ref_seen: Vec::new(),
            external_persist_refs: Vec::new(),
        }
    }

    fn push_module(
        &mut self,
        mut raw: GlobalArena,
        scratch: &mut LazySplitScratch,
        check_order: bool,
    ) -> Result<()> {
        scratch.name_state.clear();
        scratch.name_state.resize(raw.names.len(), 0);
        if !scratch.name_state.is_empty() {
            scratch.name_state[NameId::ANONYMOUS.0 as usize] = 1;
        }
        scratch.level_state.clear();
        scratch.level_state.resize(raw.levels.len(), 0);
        if !scratch.level_state.is_empty() {
            scratch.level_state[LevelId::ZERO.0 as usize] = 1;
        }
        scratch.expr_state.clear();
        scratch.expr_state.resize(raw.exprs.nodes.len(), 0);
        scratch.level_stack.clear();
        scratch.expr_stack.clear();

        #[inline]
        fn mark_name(names: &CompactNames, name_state: &mut [u8], root: NameId, state: u8) {
            let mut cur = root;
            while (cur.0 as usize) < name_state.len() && name_state[cur.0 as usize] == 0 {
                name_state[cur.0 as usize] = state;
                let Some(parent) = names.parent_of(cur) else {
                    break;
                };
                cur = parent;
            }
        }

        fn mark_level(
            names: &CompactNames,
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

            let has_mdata = !raw.expr_wide.mdata_aliases.is_empty();
            expr_stack.push(root);
            while let Some(eid) = expr_stack.pop() {
                let idx = eid.0 as usize;
                if idx >= expr_state.len() || expr_state[idx] != 0 {
                    continue;
                }
                expr_state[idx] = state;
                if has_mdata {
                    if let Some(&(raw_in, _)) = raw.expr_wide.mdata_aliases.get(&eid.0) {
                        push_unmarked(expr_state, expr_stack, raw_in);
                        continue;
                    }
                }
                let node = raw.exprs.nodes[idx];
                match node.tag() {
                    TAG_BVAR | TAG_NAT | TAG_STR | TAG_BYTES | TAG_FVAR => {}
                    TAG_SORT => {
                        mark_level(
                            &raw.names,
                            &raw.levels,
                            name_state,
                            level_state,
                            level_stack,
                            LevelId(node.b()),
                            state,
                        );
                    }
                    TAG_CONST => {
                        mark_name(&raw.names, name_state, NameId(node.a()), state);
                        let lvls = raw.get_const_levels(eid);
                        for u in lvls.iter() {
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
                    TAG_APP | TAG_LAM | TAG_PI => {
                        push_unmarked(expr_state, expr_stack, node.a());
                        push_unmarked(expr_state, expr_stack, node.b());
                    }
                    TAG_LET => {
                        let (ty, val) = raw.exprs.lets[node.a() as usize];
                        push_unmarked(expr_state, expr_stack, ty);
                        push_unmarked(expr_state, expr_stack, val);
                        push_unmarked(expr_state, expr_stack, node.b());
                    }
                    TAG_PROJ => {
                        let (sname, _) = raw.exprs.projs[node.a() as usize];
                        mark_name(&raw.names, name_state, NameId(sname), state);
                        push_unmarked(expr_state, expr_stack, node.b());
                    }
                    _ => {}
                }
            }
        }

        // Pass 1: Mark all persistent roots (`state = 1`).
        let mut has_theorem = false;
        for d in &raw.decls {
            match d {
                Decl::Theorem {
                    name,
                    level_params,
                    ty,
                    all,
                    ..
                } => {
                    has_theorem = true;
                    mark_name(&raw.names, &mut scratch.name_state, *name, 1);
                    for &n in level_params.iter() {
                        mark_name(&raw.names, &mut scratch.name_state, n, 1);
                    }
                    for &n in all.iter() {
                        mark_name(&raw.names, &mut scratch.name_state, n, 1);
                    }
                    mark_expr(
                        &raw,
                        &mut scratch.name_state,
                        &mut scratch.level_state,
                        &mut scratch.expr_state,
                        &mut scratch.level_stack,
                        &mut scratch.expr_stack,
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
                    mark_name(&raw.names, &mut scratch.name_state, *name, 1);
                    for &n in level_params.iter() {
                        mark_name(&raw.names, &mut scratch.name_state, n, 1);
                    }
                    mark_expr(
                        &raw,
                        &mut scratch.name_state,
                        &mut scratch.level_state,
                        &mut scratch.expr_state,
                        &mut scratch.level_stack,
                        &mut scratch.expr_stack,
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
                    mark_name(&raw.names, &mut scratch.name_state, *name, 1);
                    for &n in level_params.iter() {
                        mark_name(&raw.names, &mut scratch.name_state, n, 1);
                    }
                    for &n in all.iter() {
                        mark_name(&raw.names, &mut scratch.name_state, n, 1);
                    }
                    mark_expr(
                        &raw,
                        &mut scratch.name_state,
                        &mut scratch.level_state,
                        &mut scratch.expr_state,
                        &mut scratch.level_stack,
                        &mut scratch.expr_stack,
                        *ty,
                        1,
                    );
                    mark_expr(
                        &raw,
                        &mut scratch.name_state,
                        &mut scratch.level_state,
                        &mut scratch.expr_state,
                        &mut scratch.level_stack,
                        &mut scratch.expr_stack,
                        *val,
                        1,
                    );
                }
                Decl::Inductive(info) => {
                    mark_name(&raw.names, &mut scratch.name_state, info.name, 1);
                    for &n in info.level_params.iter() {
                        mark_name(&raw.names, &mut scratch.name_state, n, 1);
                    }
                    for &n in info.all.iter() {
                        mark_name(&raw.names, &mut scratch.name_state, n, 1);
                    }
                    for &n in info.ctors.iter() {
                        mark_name(&raw.names, &mut scratch.name_state, n, 1);
                    }
                    mark_expr(
                        &raw,
                        &mut scratch.name_state,
                        &mut scratch.level_state,
                        &mut scratch.expr_state,
                        &mut scratch.level_stack,
                        &mut scratch.expr_stack,
                        info.ty,
                        1,
                    );
                }
                Decl::Constructor(info) => {
                    mark_name(&raw.names, &mut scratch.name_state, info.name, 1);
                    mark_name(&raw.names, &mut scratch.name_state, info.indep_ind, 1);
                    for &n in info.level_params.iter() {
                        mark_name(&raw.names, &mut scratch.name_state, n, 1);
                    }
                    mark_expr(
                        &raw,
                        &mut scratch.name_state,
                        &mut scratch.level_state,
                        &mut scratch.expr_state,
                        &mut scratch.level_stack,
                        &mut scratch.expr_stack,
                        info.ty,
                        1,
                    );
                }
                Decl::Recursor(info) => {
                    mark_name(&raw.names, &mut scratch.name_state, info.name, 1);
                    for &n in info.level_params.iter() {
                        mark_name(&raw.names, &mut scratch.name_state, n, 1);
                    }
                    for &n in info.all.iter() {
                        mark_name(&raw.names, &mut scratch.name_state, n, 1);
                    }
                    mark_expr(
                        &raw,
                        &mut scratch.name_state,
                        &mut scratch.level_state,
                        &mut scratch.expr_state,
                        &mut scratch.level_stack,
                        &mut scratch.expr_stack,
                        info.ty,
                        1,
                    );
                    for r in info.rules.iter() {
                        mark_name(&raw.names, &mut scratch.name_state, r.ctor, 1);
                        mark_expr(
                            &raw,
                            &mut scratch.name_state,
                            &mut scratch.level_state,
                            &mut scratch.expr_state,
                            &mut scratch.level_stack,
                            &mut scratch.expr_stack,
                            r.rhs,
                            1,
                        );
                    }
                }
            }
        }

        // Mark persistent binder names in one O(B) linear sweep over `binder_entries`,
        // avoiding O(log B) binary searches inside `mark_expr`.
        for &(expr_id, packed) in &raw.expr_wide.binder_entries {
            if scratch.expr_state[expr_id as usize] == 1 {
                let b = flk_ir::types::WideStore::decode_binder(packed, &raw.cold_binders);
                mark_name(&raw.names, &mut scratch.name_state, b.name, 1);
            }
        }

        // Verify intra-module persistent topological order and collect module-external refs
        // while `expr_state` marks only persistent nodes (`1`).
        if check_order && !self.needs_wave_topo {
            if !check_module_persist_order(
                &raw,
                &scratch.expr_state,
                &mut scratch.unit_of_name,
                &mut scratch.max_unit,
                &mut scratch.seen_ext_names,
            ) {
                self.needs_wave_topo = true;
                self.external_persist_refs.clear();
            }
        } else {
            scratch.seen_ext_names.clear();
        }

        // Pass 2: Mark proof-exclusive nodes reachable from `Decl::Theorem::val` (`state = 2`).
        if has_theorem {
            for d in &raw.decls {
                if let Decl::Theorem { val, .. } = d {
                    mark_expr(
                        &raw,
                        &mut scratch.name_state,
                        &mut scratch.level_state,
                        &mut scratch.expr_state,
                        &mut scratch.level_stack,
                        &mut scratch.expr_stack,
                        *val,
                        2,
                    );
                }
            }
            for &(expr_id, packed) in &raw.expr_wide.binder_entries {
                if scratch.expr_state[expr_id as usize] == 2 {
                    let b = flk_ir::types::WideStore::decode_binder(packed, &raw.cold_binders);
                    mark_name(&raw.names, &mut scratch.name_state, b.name, 2);
                }
            }
        }

        // Single-pass name mapping: deduplicate persistent names into `self.persist_names` and
        // accumulate proof-only names into `self.tail_name_nodes` (probing `persist_names` first).
        scratch.name_remap.clear();
        scratch.name_remap.resize(raw.names.len(), u32::MAX);
        for (i, node) in raw.names.iter().enumerate() {
            let st = scratch.name_state[i];
            if st == 0 {
                continue;
            }
            if st == 1 {
                let id = match node {
                    NameRef::Anonymous => NameId::ANONYMOUS.0,
                    NameRef::Num { parent, n } => {
                        let p = NameId(scratch.name_remap[parent.0 as usize]);
                        self.persist_names
                            .try_intern_num(p, n, TAIL_NAME_MAX_ID)
                            .map_err(|err| {
                                if err.code == "DECLINED_LIMIT" {
                                    KernelError::new(
                                        "olean_format",
                                        "lazy wave chunk persistent name space exhausted",
                                    )
                                } else {
                                    err
                                }
                            })?
                            .0
                    }
                    NameRef::Str { parent, s } => {
                        let p = NameId(scratch.name_remap[parent.0 as usize]);
                        self.persist_names
                            .try_intern_str(p, s, TAIL_NAME_MAX_ID)
                            .map_err(|err| {
                                if err.code == "DECLINED_LIMIT" {
                                    KernelError::new(
                                        "olean_format",
                                        "lazy wave chunk persistent name space exhausted",
                                    )
                                } else {
                                    err
                                }
                            })?
                            .0
                    }
                };
                if (id as usize) >= TAIL_NAME_MAX_ID {
                    return Err(KernelError::new(
                        "olean_format",
                        "lazy wave chunk persistent name space exhausted",
                    ));
                }
                scratch.name_remap[i] = id;
            } else {
                match node {
                    NameRef::Anonymous => {
                        scratch.name_remap[i] = NameId::ANONYMOUS.0;
                    }
                    NameRef::Str { parent, s } => {
                        let p_raw = scratch.name_remap[parent.0 as usize];
                        if (p_raw & TAIL_TAG) == 0 {
                            if let Some(existing) = self.persist_names.lookup_str(NameId(p_raw), s)
                            {
                                scratch.name_remap[i] = existing.0;
                                continue;
                            }
                        }
                        let tid = self.tail_name_nodes.len();
                        if tid >= TAIL_NAME_MAX_ID {
                            return Err(KernelError::new(
                                "olean_format",
                                "lazy wave chunk proof-tail name space exhausted",
                            ));
                        }
                        let start = u32::try_from(self.tail_name_bytes.len()).map_err(|_| {
                            KernelError::new(
                                "olean_format",
                                "lazy wave chunk proof-tail name bytes overflow",
                            )
                        })?;
                        let len = u32::try_from(s.len()).map_err(|_| {
                            KernelError::new("olean_format", "name segment length overflow")
                        })?;
                        self.tail_name_bytes.push_str(s);
                        let p_tag = if (p_raw & TAIL_TAG) != 0 {
                            (p_raw & !TAIL_TAG) | TAIL_NAME_PARENT_IS_TAIL
                        } else {
                            p_raw
                        };
                        self.tail_name_nodes.push((p_tag, start, len));
                        scratch.name_remap[i] = TAIL_TAG | (tid as u32);
                    }
                    NameRef::Num { parent, n } => {
                        let p_raw = scratch.name_remap[parent.0 as usize];
                        let tid = self.tail_name_nodes.len();
                        if tid >= TAIL_NAME_MAX_ID {
                            return Err(KernelError::new(
                                "olean_format",
                                "lazy wave chunk proof-tail name space exhausted",
                            ));
                        }
                        let p_tag = if (p_raw & TAIL_TAG) != 0 {
                            (p_raw & !TAIL_TAG) | TAIL_NAME_PARENT_IS_TAIL
                        } else {
                            p_raw
                        };
                        self.tail_name_nodes.push((
                            p_tag | TAIL_NAME_NUM_BIT,
                            n as u32,
                            (n >> 32) as u32,
                        ));
                        scratch.name_remap[i] = TAIL_TAG | (tid as u32);
                    }
                }
            }
        }

        // Record chunk-external persistent refs BEFORE marking this module's own declarations
        // in `chunk_defined` so backward refs within the same chunk remain visible to Phase A.
        if check_order && !self.needs_wave_topo {
            let p_names_len = self.persist_names.len();
            if self.chunk_defined.len() < p_names_len {
                self.chunk_defined.resize(p_names_len, false);
                self.ext_ref_seen.resize(p_names_len, false);
            }
            for raw_ni in scratch.seen_ext_names.drain(..) {
                let raw_idx = raw_ni as usize;
                if scratch.name_state.get(raw_idx).copied() == Some(1) {
                    let p_id = scratch.name_remap[raw_idx] as usize;
                    if !self.chunk_defined[p_id] && !self.ext_ref_seen[p_id] {
                        self.ext_ref_seen[p_id] = true;
                        self.external_persist_refs.push(NameId(p_id as u32));
                    }
                }
            }
            for d in &raw.decls {
                let p_id = scratch.name_remap[d.name().0 as usize] as usize;
                self.chunk_defined[p_id] = true;
            }
        }

        // Single-pass level mapping: deduplicate persistent levels across modules in the chunk.
        scratch.level_remap.clear();
        scratch.level_remap.resize(raw.levels.len(), u32::MAX);
        for (i, &node) in raw.levels.iter().enumerate() {
            let st = scratch.level_state[i];
            if st == 0 {
                continue;
            }
            let remapped = match node {
                LevelNode::Zero => LevelNode::Zero,
                LevelNode::Param(n) => LevelNode::Param(NameId(scratch.name_remap[n.0 as usize])),
                LevelNode::Succ(a) => LevelNode::Succ(LevelId(scratch.level_remap[a.0 as usize])),
                LevelNode::Max(a, b) => LevelNode::Max(
                    LevelId(scratch.level_remap[a.0 as usize]),
                    LevelId(scratch.level_remap[b.0 as usize]),
                ),
                LevelNode::IMax(a, b) => LevelNode::IMax(
                    LevelId(scratch.level_remap[a.0 as usize]),
                    LevelId(scratch.level_remap[b.0 as usize]),
                ),
            };
            if st == 1 {
                let id = if let Some(&existing) = self.persist_level_map.get(&remapped) {
                    existing.0
                } else {
                    let next = self.persist_levels.len();
                    if next >= (TAIL_LEVEL_TAG as usize) {
                        return Err(KernelError::new(
                            "olean_format",
                            "lazy wave chunk persistent level space exhausted",
                        ));
                    }
                    let lid = LevelId(next as u32);
                    self.persist_levels.push(remapped);
                    self.persist_level_map.insert(remapped, lid);
                    lid.0
                };
                scratch.level_remap[i] = id;
            } else {
                let all_persist = match remapped {
                    LevelNode::Zero => true,
                    LevelNode::Param(n) => (n.0 & TAIL_TAG) == 0,
                    LevelNode::Succ(a) => (a.0 & TAIL_LEVEL_TAG) == 0,
                    LevelNode::Max(a, b) | LevelNode::IMax(a, b) => {
                        (a.0 & TAIL_LEVEL_TAG) == 0 && (b.0 & TAIL_LEVEL_TAG) == 0
                    }
                };
                if all_persist {
                    if let Some(&existing) = self.persist_level_map.get(&remapped) {
                        scratch.level_remap[i] = existing.0;
                        continue;
                    }
                }
                let tid = self.t_levels.len();
                if tid >= (TAIL_LEVEL_TAG as usize) {
                    return Err(KernelError::new(
                        "olean_format",
                        "lazy wave chunk proof-tail level space exhausted",
                    ));
                }
                self.t_levels.push(remapped);
                scratch.level_remap[i] = TAIL_LEVEL_TAG | (tid as u32);
            }
        }

        // Single-pass dense split expression ID assignment + literal reference counting.
        scratch.expr_remap.clear();
        scratch.expr_remap.resize(raw.exprs.nodes.len(), u32::MAX);
        let has_cold_lits = !raw.cold_bignats.is_empty()
            || !raw.cold_strings.is_empty()
            || !raw.cold_bytes.is_empty();
        if has_cold_lits {
            scratch.bignat_refs.clear();
            scratch.bignat_refs.resize(raw.cold_bignats.len(), 0);
            scratch.string_refs.clear();
            scratch.string_refs.resize(raw.cold_strings.len(), 0);
            scratch.bytes_refs.clear();
            scratch.bytes_refs.resize(raw.cold_bytes.len(), 0);
        }
        let mut p_next = self.p_exprs.nodes.len();
        let mut t_next = self.t_exprs.nodes.len();
        let p_start = p_next;
        let t_start = t_next;
        for (i, &st) in scratch.expr_state.iter().enumerate() {
            if st == 0 {
                continue;
            }
            if st == 1 {
                if p_next >= (TAIL_TAG as usize) {
                    return Err(KernelError::new(
                        "olean_format",
                        "lazy wave chunk persistent expression space exhausted",
                    ));
                }
                scratch.expr_remap[i] = p_next as u32;
                p_next += 1;
            } else {
                if t_next >= (TAIL_TAG as usize) {
                    return Err(KernelError::new(
                        "olean_format",
                        "lazy wave chunk proof-tail expression space exhausted",
                    ));
                }
                scratch.expr_remap[i] = TAIL_TAG | (t_next as u32);
                t_next += 1;
            }
            if has_cold_lits {
                let node = raw.exprs.nodes[i];
                match node.tag() {
                    TAG_NAT if node.a() == NAT_COLD_BIG => {
                        scratch.bignat_refs[node.b() as usize] += 1;
                    }
                    TAG_STR => {
                        scratch.string_refs[node.b() as usize] += 1;
                    }
                    TAG_BYTES => {
                        scratch.bytes_refs[node.b() as usize] += 1;
                    }
                    _ => {}
                }
            }
        }

        #[inline]
        fn reserve_chunk_tight<T>(v: &mut Vec<T>, extra: usize) {
            let need = v.len().saturating_add(extra);
            if v.capacity() < need {
                let slack = (need / 8).min(8_192);
                v.reserve_exact(extra.saturating_add(slack));
            }
        }

        let p_add = p_next - p_start;
        let t_add = t_next - t_start;
        reserve_chunk_tight(&mut self.p_exprs.nodes, p_add);
        if t_add > 0 {
            reserve_chunk_tight(&mut self.t_exprs.nodes, t_add);
        }

        let name_remap = &scratch.name_remap;
        let level_remap = &scratch.level_remap;
        let expr_remap = &scratch.expr_remap;
        let has_mdata = !raw.expr_wide.mdata_aliases.is_empty();
        let binder_entries = raw.expr_wide.binder_entries.as_slice();
        let mut binder_cur = 0usize;
        let mut lvl_buf: Vec<u32> = Vec::with_capacity(8);
        for (i, &st) in scratch.expr_state.iter().enumerate() {
            if st == 0 {
                continue;
            }
            let src_id = ExprId(i as u32);
            let node = raw.exprs.nodes[i];
            let uses = node.uses;
            let mdata_pair = if has_mdata {
                raw.expr_wide.mdata_aliases.get(&(i as u32)).copied()
            } else {
                None
            };
            let (dst_exprs, dst_wide, dst_binders, dst_bignats, dst_strings, dst_bytes) = if st == 1
            {
                (
                    &mut self.p_exprs,
                    &mut self.p_expr_wide,
                    &mut self.p_cold_binders,
                    &mut self.p_cold_bignats,
                    &mut self.p_cold_strings,
                    &mut self.p_cold_bytes,
                )
            } else {
                (
                    &mut self.t_exprs,
                    &mut self.t_expr_wide,
                    &mut self.t_cold_binders,
                    &mut self.t_cold_bignats,
                    &mut self.t_cold_strings,
                    &mut self.t_cold_bytes,
                )
            };
            let local_id = dst_exprs.nodes.len() as u32;
            if (uses & HIGH_USE) != 0 {
                let hi = raw.exprs.uses_hi.get(i as u32);
                if hi != 0 {
                    dst_exprs.uses_hi.set(local_id, hi);
                    if (hi & flk_ir::src_ir::HIGH_USE_HI_OVERFLOW) != 0 {
                        dst_wide
                            .overflow_loose
                            .push((local_id, raw.loose_bvar_range(src_id)));
                    }
                }
            }
            if raw.expr_has_fvar(src_id) {
                dst_wide.fvar_exprs.push(local_id);
            }
            if let Some((raw_in, canon)) = mdata_pair {
                dst_wide.record_mdata(local_id);
                dst_wide.mdata_aliases.insert(
                    local_id,
                    (expr_remap[raw_in as usize], expr_remap[canon as usize]),
                );
            }
            let new_node = match node.tag() {
                TAG_BVAR | TAG_FVAR => node,
                TAG_BYTES => {
                    let slot = node.b() as usize;
                    let b = if scratch.bytes_refs[slot] <= 1 {
                        std::mem::take(&mut raw.cold_bytes[slot])
                    } else {
                        scratch.bytes_refs[slot] -= 1;
                        raw.cold_bytes[slot].clone()
                    };
                    let new_idx = dst_bytes.len() as u32;
                    dst_bytes.push(b);
                    SrcNode::new(TAG_BYTES, 0, new_idx, 0)
                }
                TAG_SORT => SrcNode::new(TAG_SORT, 0, level_remap[node.b() as usize], uses),
                TAG_CONST => {
                    let nm = name_remap[node.a() as usize];
                    let b = node.b();
                    let new_b = if b == 0 {
                        0
                    } else if (b & SINGLETON_BIT) != 0 {
                        let u = level_remap[(b & !SINGLETON_BIT) as usize];
                        SINGLETON_BIT | u
                    } else {
                        lvl_buf.clear();
                        for &u in raw.exprs.lists.get(b) {
                            lvl_buf.push(level_remap[u as usize]);
                        }
                        dst_exprs
                            .lists
                            .try_intern_bounded(&lvl_buf, u32::MAX as usize)
                            .map_err(|msg| KernelError::new("olean_format", msg))?
                    };
                    SrcNode::new(TAG_CONST, nm, new_b, uses)
                }
                TAG_APP => SrcNode::new(
                    TAG_APP,
                    expr_remap[node.a() as usize],
                    expr_remap[node.b() as usize],
                    uses,
                ),
                TAG_LAM | TAG_PI => {
                    if mdata_pair.is_none() {
                        let i_u32 = i as u32;
                        while binder_cur < binder_entries.len()
                            && binder_entries[binder_cur].0 < i_u32
                        {
                            binder_cur += 1;
                        }
                        let b = if binder_cur < binder_entries.len()
                            && binder_entries[binder_cur].0 == i_u32
                        {
                            let packed = binder_entries[binder_cur].1;
                            binder_cur += 1;
                            flk_ir::types::WideStore::decode_binder(packed, &raw.cold_binders)
                        } else {
                            ColdBinder {
                                name: NameId::ANONYMOUS,
                                info: BinderInfo::Default,
                            }
                        };
                        dst_wide.push_binder(
                            local_id,
                            ColdBinder {
                                name: NameId(name_remap[b.name.0 as usize]),
                                info: b.info,
                            },
                            dst_binders,
                        );
                    }
                    SrcNode::new(
                        node.tag(),
                        expr_remap[node.a() as usize],
                        expr_remap[node.b() as usize],
                        uses,
                    )
                }
                TAG_LET => {
                    let old_idx = node.a();
                    let (old_ty, old_val) = raw.exprs.lets[old_idx as usize];
                    let non_dep = raw.expr_wide.let_is_non_dep(old_idx);
                    let new_let_idx = dst_exprs.lets.len() as u32;
                    if (new_let_idx as usize) >= MAX_28BIT {
                        return Err(KernelError::new(
                            "olean_format",
                            "lazy chunk LetE index exceeds 28-bit limit",
                        ));
                    }
                    dst_exprs
                        .lets
                        .push((expr_remap[old_ty as usize], expr_remap[old_val as usize]));
                    dst_wide.mark_let_non_dep(new_let_idx, non_dep);
                    SrcNode::new(TAG_LET, new_let_idx, expr_remap[node.b() as usize], uses)
                }
                TAG_NAT => match node.a() {
                    NAT_INLINE_U32 => node,
                    NAT_TABLE_U64 => {
                        let v = raw.exprs.nat64s[node.b() as usize];
                        let idx64 = u32::try_from(dst_exprs.nat64s.len()).map_err(|_| {
                            KernelError::new("olean_format", "lazy chunk nat64 table overflow")
                        })?;
                        dst_exprs.nat64s.push(v);
                        SrcNode::new(TAG_NAT, NAT_TABLE_U64, idx64, 0)
                    }
                    NAT_COLD_BIG => {
                        let slot = node.b() as usize;
                        let v = if scratch.bignat_refs[slot] <= 1 {
                            std::mem::take(&mut raw.cold_bignats[slot])
                        } else {
                            scratch.bignat_refs[slot] -= 1;
                            raw.cold_bignats[slot].clone()
                        };
                        let new_idx = dst_bignats.len() as u32;
                        dst_bignats.push(v);
                        SrcNode::new(TAG_NAT, NAT_COLD_BIG, new_idx, 0)
                    }
                    _ => {
                        return Err(KernelError::new(
                            "olean_format",
                            "invalid LitNat sub-kind in lazy chunk",
                        ));
                    }
                },
                TAG_STR => {
                    let slot = node.b() as usize;
                    let s = if scratch.string_refs[slot] <= 1 {
                        std::mem::take(&mut raw.cold_strings[slot])
                    } else {
                        scratch.string_refs[slot] -= 1;
                        raw.cold_strings[slot].clone()
                    };
                    let new_idx = dst_strings.len() as u32;
                    dst_strings.push(s);
                    SrcNode::new(TAG_STR, 0, new_idx, 0)
                }
                TAG_PROJ => {
                    let (sname, fidx) = raw.exprs.projs[node.a() as usize];
                    let new_proj_idx = dst_exprs.projs.len() as u32;
                    if (new_proj_idx as usize) >= MAX_28BIT {
                        return Err(KernelError::new(
                            "olean_format",
                            "lazy chunk Proj index exceeds 28-bit limit",
                        ));
                    }
                    dst_exprs.projs.push((name_remap[sname as usize], fidx));
                    SrcNode::new(TAG_PROJ, new_proj_idx, expr_remap[node.b() as usize], uses)
                }
                _ => {
                    return Err(KernelError::new(
                        "olean_format",
                        "invalid SrcNode tag in lazy chunk",
                    ));
                }
            };
            dst_exprs.nodes.push(new_node);
        }

        // Remap all declaration indices in-place and append to the chunk.
        if (!self.decls.is_empty() || self.format_version.is_some())
            && (!raw.decls.is_empty() || raw.format_version.is_some())
            && (self.format_version.as_deref() == Some("3.2.0"))
                != (raw.format_version.as_deref() == Some("3.2.0"))
        {
            return Err(KernelError::new(
                "olean_format_version_mismatch",
                "cannot mix .olean v5 (v3.2.0) and pre-v5 modules in a lazy wave chunk",
            ));
        }
        if self.format_version.is_none() {
            self.format_version = raw.format_version.take();
        }
        if !raw.ind_v320_flags.is_empty() {
            for (name, flags) in std::mem::take(&mut raw.ind_v320_flags) {
                let mapped = name_remap[name.0 as usize];
                if mapped != u32::MAX && (mapped & TAIL_TAG) == 0 {
                    self.ind_v320_flags.push((NameId(mapped), flags));
                }
            }
        }
        let decl_base = u32::try_from(self.decls.len())
            .map_err(|_| KernelError::new("olean_format", "lazy wave chunk decl count overflow"))?;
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
        self.decls.append(&mut decls);
        self.inductive_blocks.reserve(raw.inductive_blocks.len());
        for mut span in raw.inductive_blocks {
            span.types_start = span.types_start.checked_add(decl_base).ok_or_else(|| {
                KernelError::new("olean_format", "inductive block offset overflow")
            })?;
            span.types_end = span.types_end.checked_add(decl_base).ok_or_else(|| {
                KernelError::new("olean_format", "inductive block offset overflow")
            })?;
            span.ctors_start = span.ctors_start.checked_add(decl_base).ok_or_else(|| {
                KernelError::new("olean_format", "inductive block offset overflow")
            })?;
            span.ctors_end = span.ctors_end.checked_add(decl_base).ok_or_else(|| {
                KernelError::new("olean_format", "inductive block offset overflow")
            })?;
            span.recs_start = span.recs_start.checked_add(decl_base).ok_or_else(|| {
                KernelError::new("olean_format", "inductive block offset overflow")
            })?;
            span.recs_end = span.recs_end.checked_add(decl_base).ok_or_else(|| {
                KernelError::new("olean_format", "inductive block offset overflow")
            })?;
            self.inductive_blocks.push(span);
        }
        Ok(())
    }

    fn finish(mut self) -> Result<DecodedLazyModule> {
        let p_names_len = self.persist_names.len() as u32;
        let p_levels_len = self.persist_levels.len() as u32;
        let p_exprs_len = self.p_exprs.nodes.len() as u32;

        if p_names_len
            .checked_add(self.tail_name_nodes.len() as u32)
            .is_none_or(|n| (n as usize) >= MAX_28BIT)
        {
            return Err(KernelError::new(
                "olean_format",
                "lazy wave chunk combined name count overflow",
            ));
        }
        if p_exprs_len
            .checked_add(self.t_exprs.nodes.len() as u32)
            .is_none_or(|n| (n as usize) >= MAX_28BIT)
        {
            return Err(KernelError::new(
                "olean_format",
                "lazy wave chunk combined expression count overflow",
            ));
        }
        if p_levels_len
            .checked_add(self.t_levels.len() as u32)
            .is_none_or(|n| (n & SINGLETON_BIT) != 0)
        {
            return Err(KernelError::new(
                "olean_format",
                "lazy wave chunk combined level count overflow",
            ));
        }

        // Convert deduplicated persistent names to a flat `CompactNameChunk` and drop the
        // worker-local `CompactNames` intern table immediately inside the worker thread.
        let mut p_names = CompactNameChunk::with_capacity(self.persist_names.len(), true);
        for node in self.persist_names.iter() {
            match node {
                NameRef::Anonymous => p_names.push_anon(),
                NameRef::Num { parent, n } => p_names.push_num(parent, n),
                NameRef::Str { parent, s } => p_names.push_str(parent, s),
            }
        }
        drop(self.persist_names);
        drop(self.persist_level_map);
        drop(self.chunk_defined);
        drop(self.ext_ref_seen);

        let has_tail = !self.t_exprs.nodes.is_empty()
            || !self.tail_name_nodes.is_empty()
            || !self.t_levels.is_empty();

        let proof_tail = if !has_tail {
            None
        } else {
            for (parent_and_tag, _, _) in &mut self.tail_name_nodes {
                let is_num = *parent_and_tag & TAIL_NAME_NUM_BIT;
                let is_tail = (*parent_and_tag & TAIL_NAME_PARENT_IS_TAIL) != 0;
                let raw_parent = *parent_and_tag & !(TAIL_NAME_NUM_BIT | TAIL_NAME_PARENT_IS_TAIL);
                let resolved_parent = if is_tail {
                    p_names_len + raw_parent
                } else {
                    raw_parent
                };
                *parent_and_tag = resolved_parent | is_num;
            }
            for l in &mut self.t_levels {
                match l {
                    LevelNode::Zero => {}
                    LevelNode::Param(n) => {
                        *n = NameId(untag_tail(n.0, p_names_len));
                    }
                    LevelNode::Succ(a) => {
                        *a = LevelId(untag_level_tail(a.0, p_levels_len));
                    }
                    LevelNode::Max(a, b) | LevelNode::IMax(a, b) => {
                        *a = LevelId(untag_level_tail(a.0, p_levels_len));
                        *b = LevelId(untag_level_tail(b.0, p_levels_len));
                    }
                }
            }
            for b in &mut self.t_cold_binders {
                b.name = NameId(untag_tail(b.name.0, p_names_len));
            }
            for (_, encoded) in &mut self.t_expr_wide.binder_entries {
                if (*encoded & WideStore::BINDER_COLD_BIT) == 0 {
                    let mut b = WideStore::decode_binder(*encoded, &self.t_cold_binders);
                    b.name = NameId(untag_tail(b.name.0, p_names_len));
                    *encoded = WideStore::encode_binder(b, &mut self.t_cold_binders);
                }
            }
            for (raw_in, canon) in self.t_expr_wide.mdata_aliases.values_mut() {
                *raw_in = untag_tail(*raw_in, p_exprs_len);
                *canon = untag_tail(*canon, p_exprs_len);
            }
            for u in &mut self.t_exprs.lists.items {
                *u = untag_level_tail(*u, p_levels_len);
            }
            for (ty, val) in &mut self.t_exprs.lets {
                *ty = untag_tail(*ty, p_exprs_len);
                *val = untag_tail(*val, p_exprs_len);
            }
            for (sname, _) in &mut self.t_exprs.projs {
                *sname = untag_tail(*sname, p_names_len);
            }
            for slot in &mut self.t_exprs.nodes {
                let tag = slot.tag();
                let uses = slot.uses;
                match tag {
                    TAG_BVAR | TAG_FVAR | TAG_NAT | TAG_STR | TAG_BYTES => {}
                    TAG_SORT => {
                        *slot = SrcNode::new(
                            TAG_SORT,
                            0,
                            untag_level_tail(slot.b(), p_levels_len),
                            uses,
                        );
                    }
                    TAG_CONST => {
                        let nm = untag_tail(slot.a(), p_names_len);
                        let b = if (slot.b() & SINGLETON_BIT) != 0 {
                            SINGLETON_BIT
                                | untag_level_tail(slot.b() & !SINGLETON_BIT, p_levels_len)
                        } else {
                            slot.b()
                        };
                        *slot = SrcNode::new(TAG_CONST, nm, b, uses);
                    }
                    TAG_APP | TAG_LAM | TAG_PI => {
                        *slot = SrcNode::new(
                            tag,
                            untag_tail(slot.a(), p_exprs_len),
                            untag_tail(slot.b(), p_exprs_len),
                            uses,
                        );
                    }
                    TAG_LET | TAG_PROJ => {
                        *slot =
                            SrcNode::new(tag, slot.a(), untag_tail(slot.b(), p_exprs_len), uses);
                    }
                    _ => {}
                }
            }
            for d in &mut self.decls {
                if let Decl::Theorem { val, .. } = d {
                    *val = ExprId(untag_tail(val.0, p_exprs_len));
                }
            }
            Some(ProofTailShard {
                extra_names: CompactNameChunk {
                    nodes: self.tail_name_nodes,
                    bytes: self.tail_name_bytes,
                    has_anon_zero: false,
                },
                extra_levels: self.t_levels,
                exprs: self.t_exprs,
                expr_wide: self.t_expr_wide,
                cold_binders: self.t_cold_binders,
                cold_bignats: self.t_cold_bignats,
                cold_strings: self.t_cold_strings,
                cold_bytes: self.t_cold_bytes,
            })
        };

        let persist = PersistShard {
            names: p_names,
            levels: self.persist_levels,
            exprs: self.p_exprs,
            expr_wide: self.p_expr_wide,
            cold_binders: self.p_cold_binders,
            cold_bignats: self.p_cold_bignats,
            cold_strings: self.p_cold_strings,
            cold_bytes: self.p_cold_bytes,
            ind_v320_flags: self.ind_v320_flags,
            format_version: self.format_version,
            decls: self.decls,
            decl_origins: self.decl_origins,
            inductive_blocks: self.inductive_blocks,
        };

        Ok(DecodedLazyModule {
            persist: Some(persist),
            proof_tail,
            persist_exprs_len: p_exprs_len,
            persist_base: 0,
            name_map: Vec::new(),
            level_map: Vec::new(),
            private_files_loaded: self.private_files_loaded,
            total_bytes: self.total_bytes,
            digests: self.digests,
            blake3_parts: self.blake3_parts,
            needs_wave_topo: self.needs_wave_topo,
            external_persist_refs: self.external_persist_refs,
        })
    }
}

/// Split a single module `GlobalArena` into `(PersistShard, Option<ProofTailShard>, persist_exprs_len)`.
#[cfg(test)]
fn split_lazy_module(raw: GlobalArena) -> (PersistShard, Option<ProofTailShard>, u32) {
    let mut scratch = LazySplitScratch::default();
    let mut builder = LazyChunkBuilder::new();
    builder
        .push_module(raw, &mut scratch, false)
        .expect("split_lazy_module single module");
    let mut decoded = builder.finish().expect("finish single module");
    (
        decoded.persist.take().expect("persist shard"),
        decoded.proof_tail.take(),
        decoded.persist_exprs_len,
    )
}

fn decode_module_into_chunk(
    entry: &LazyModuleEntry,
    include_private: bool,
    collect_digests: bool,
    collect_blake3: bool,
    builder: &mut LazyChunkBuilder,
    scratch: &mut LazySplitScratch,
) -> Result<()> {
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
    if collect_digests {
        builder.digests.push(LoadedInputDigest {
            module: entry.name.clone(),
            kind: "olean",
            ext: "olean",
            bytes: pub_bytes.len() as u64,
            sha256: crate::receipt::sha256_hex(&pub_bytes),
        });
        if let Some(ref priv_bytes) = private {
            builder.digests.push(LoadedInputDigest {
                module: entry.name.clone(),
                kind: "olean_private",
                ext: "olean.private",
                bytes: priv_bytes.len() as u64,
                sha256: crate::receipt::sha256_hex(priv_bytes),
            });
        }
        if let Some(ref srv_bytes) = server {
            builder.digests.push(LoadedInputDigest {
                module: entry.name.clone(),
                kind: "olean_server",
                ext: "olean.server",
                bytes: srv_bytes.len() as u64,
                sha256: crate::receipt::sha256_hex(srv_bytes),
            });
        }
    }
    if collect_blake3 {
        let ph = super::cache::ModulePartHashes {
            pub_bytes: pub_bytes.len() as u64,
            pub_hash: crate::blake3::blake3_bytes(&pub_bytes),
            has_server: server.is_some(),
            srv_bytes: server.as_ref().map_or(0, |b| b.len() as u64),
            srv_hash: server
                .as_deref()
                .map(crate::blake3::blake3_bytes)
                .unwrap_or([0u8; 32]),
            has_private: private.is_some(),
            priv_bytes: private.as_ref().map_or(0, |b| b.len() as u64),
            priv_hash: private
                .as_deref()
                .map(crate::blake3::blake3_bytes)
                .unwrap_or([0u8; 32]),
        };
        builder.blake3_parts.push((entry.name.clone(), ph));
    }
    let (mut arena, mod_bytes, has_private) = if let Some(priv_bytes) = private {
        let srv_bytes = server;
        let (arena, _constants, _upgrades) = lower_private_parts_with_scratch(
            &pub_bytes,
            srv_bytes.as_deref(),
            &priv_bytes,
            &mut scratch.decode,
        )?;
        let total_bytes = (pub_bytes.len() as u64)
            .saturating_add(priv_bytes.len() as u64)
            .saturating_add(srv_bytes.as_ref().map_or(0, |v| v.len() as u64));
        drop(pub_bytes);
        drop(priv_bytes);
        drop(srv_bytes);
        (arena, total_bytes, true)
    } else if let Some(srv_bytes) = server {
        let (arena, _constants, _upgrades) =
            lower_private_parts_with_scratch(&pub_bytes, None, &srv_bytes, &mut scratch.decode)?;
        let total_bytes = (pub_bytes.len() as u64).saturating_add(srv_bytes.len() as u64);
        drop(pub_bytes);
        drop(srv_bytes);
        (arena, total_bytes, false)
    } else {
        let total_bytes = pub_bytes.len() as u64;
        // `load_olean_into_arena_with_scratch` immediately allocates an exact-sized staged arena
        // for empty targets, so avoid redundant upfront preallocation here.
        let mut arena = GlobalArena::new();
        load_olean_into_arena_with_scratch(&pub_bytes, &mut arena, &mut scratch.decode)?;
        drop(pub_bytes);
        (arena, total_bytes, false)
    };

    // Sort intra-module declarations in parallel on the decode worker thread so Phase A can
    // skip the single-threaded wave-level `topo_sort_arena_range` whenever cross-module
    // persistent references are already satisfied.
    crate::kernel::decl::topo_sort_olean_arena(&mut arena)?;

    builder.total_bytes = builder.total_bytes.saturating_add(mod_bytes);
    if has_private {
        builder.private_files_loaded += 1;
    }
    builder.push_module(arena, scratch, true)
}

fn decode_lazy_chunk(
    base_mod_idx: usize,
    chunk_entries: &[LazyModuleEntry],
    include_private: bool,
    collect_digests: bool,
    collect_blake3: bool,
    scratch: &mut LazySplitScratch,
) -> Result<DecodedLazyModule> {
    let mut builder = LazyChunkBuilder::new();
    for (offset, entry) in chunk_entries.iter().enumerate() {
        let decl_start = builder.decls.len() as u32;
        builder
            .decl_origins
            .push((decl_start, base_mod_idx + offset));
        decode_module_into_chunk(
            entry,
            include_private,
            collect_digests,
            collect_blake3,
            &mut builder,
            scratch,
        )
        .map_err(|err| context(&entry.name, err))?;
    }
    scratch.trim_if_huge();
    builder.finish()
}

/// Partition one wave's contiguous module list into byte-weighted contiguous chunk ranges so
/// decode workers balance cleanly and deduplicate persistent names/levels per chunk in parallel.
fn partition_wave_chunks(
    wave_entries: &[LazyModuleEntry],
    target_chunks: usize,
) -> Vec<std::ops::Range<usize>> {
    let n = wave_entries.len();
    if n == 0 {
        return Vec::new();
    }
    let chunks_count = target_chunks.clamp(1, n);
    if chunks_count == 1 {
        return std::iter::once(0..n).collect();
    }
    if chunks_count == n {
        return (0..n).map(|i| i..i + 1).collect();
    }
    let mut remaining_weight: u64 = wave_entries.iter().map(|e| e.total_bytes().max(4096)).sum();
    let mut remaining_chunks = chunks_count;
    let mut out = Vec::with_capacity(chunks_count);
    let mut idx = 0usize;
    while remaining_chunks > 0 && idx < n {
        let target = remaining_weight.div_ceil(remaining_chunks as u64);
        let start = idx;
        let mut group_weight = 0u64;
        let min_left_after = remaining_chunks - 1;
        while idx < n {
            group_weight = group_weight.saturating_add(wave_entries[idx].total_bytes().max(4096));
            idx += 1;
            let items_left = n - idx;
            if items_left == min_left_after
                || (group_weight >= target && items_left >= min_left_after)
            {
                break;
            }
        }
        remaining_weight = remaining_weight.saturating_sub(group_weight);
        remaining_chunks -= 1;
        out.push(start..idx);
    }
    out
}

/// O(delta) validation of inductive block spans in `wave_decl_start..arena.decls.len()` used when
/// a wave satisfies the topological-order fast path and skips full `topo_sort_arena_range`.
fn validate_wave_inductive_block_spans(
    arena: &GlobalArena,
    wave_decl_start: usize,
    wave_block_start: usize,
) -> Result<()> {
    if wave_block_start > arena.inductive_blocks.len() {
        return Err(KernelError::new(
            "INVALID_IND_BLOCK_SPAN",
            "wave_block_start out of bounds",
        ));
    }
    if let Some(prev) = arena.inductive_blocks[..wave_block_start]
        .iter()
        .rev()
        .find(|s| s.recs_end > s.types_start)
    {
        if (prev.recs_end as usize) > wave_decl_start {
            return Err(KernelError::new(
                "INVALID_BASE_DECL",
                format!(
                    "base_decl_len {wave_decl_start} splits inductive block {}..{}",
                    prev.types_start, prev.recs_end
                ),
            ));
        }
    }
    let mut block_idx = wave_block_start;
    let mut decl_idx = wave_decl_start;
    while decl_idx < arena.decls.len() {
        if let Some(span) = arena.inductive_blocks.get(block_idx).copied() {
            if span.types_start as usize == decl_idx {
                if !(span.types_start <= span.types_end
                    && span.types_end == span.ctors_start
                    && span.ctors_start <= span.ctors_end
                    && span.ctors_end == span.recs_start
                    && span.recs_start <= span.recs_end
                    && (span.recs_end as usize) <= arena.decls.len())
                {
                    return Err(KernelError::new(
                        "INVALID_IND_BLOCK_SPAN",
                        "malformed inductive block slice bounds",
                    ));
                }
                if span.types_start == span.types_end {
                    return Err(KernelError::new(
                        "IND_EMPTY_BLOCK",
                        "inductive block must contain at least one inductive type",
                    ));
                }
                for idx in span.types_start..span.types_end {
                    if !matches!(arena.decls[idx as usize], Decl::Inductive(_)) {
                        return Err(KernelError::new(
                            "INVALID_IND_BLOCK_SPAN",
                            "expected Inductive decl in types slice",
                        ));
                    }
                }
                for idx in span.ctors_start..span.ctors_end {
                    if !matches!(arena.decls[idx as usize], Decl::Constructor(_)) {
                        return Err(KernelError::new(
                            "INVALID_IND_BLOCK_SPAN",
                            "expected Constructor decl in ctors slice",
                        ));
                    }
                }
                for idx in span.recs_start..span.recs_end {
                    if !matches!(arena.decls[idx as usize], Decl::Recursor(_)) {
                        return Err(KernelError::new(
                            "INVALID_IND_BLOCK_SPAN",
                            "expected Recursor decl in recs slice",
                        ));
                    }
                }
                decl_idx = span.recs_end as usize;
                block_idx += 1;
                continue;
            } else if (span.types_start as usize) < decl_idx {
                return Err(KernelError::new(
                    "INVALID_IND_BLOCK_SPAN",
                    "inductive block span out of order",
                ));
            }
        }
        if matches!(
            arena.decls[decl_idx],
            Decl::Inductive(_) | Decl::Constructor(_) | Decl::Recursor(_)
        ) {
            return Err(KernelError::new(
                "INVALID_IND_BLOCK_SPAN",
                "stray inductive/constructor/recursor outside inductive block span",
            ));
        }
        decl_idx += 1;
    }
    if block_idx != arena.inductive_blocks.len() {
        return Err(KernelError::new(
            "INVALID_IND_BLOCK_SPAN",
            "trailing inductive block span out of range",
        ));
    }
    Ok(())
}

#[inline]
fn lazy_expr_eq(arena: &GlobalArena, a: ExprId, b: ExprId) -> bool {
    a == b || super::super::equiv::expr_alpha_equiv(arena, a, arena, b)
}

struct PendingTheoremProof {
    shard_idx: usize,
    read_mod: Option<usize>,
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
    chunk: CompactNameChunk,
    name_map: &mut Vec<NameId>,
    arena: &mut GlobalArena,
) {
    const NUM_BIT: u32 = 1 << 31;
    name_map.reserve(chunk.nodes.len());
    for (idx, &(parent_and_tag, a, b)) in chunk.nodes.iter().enumerate() {
        let id = if idx == 0 && chunk.has_anon_zero {
            NameId::ANONYMOUS
        } else if (parent_and_tag & NUM_BIT) != 0 {
            let parent = name_map[(parent_and_tag & !NUM_BIT) as usize];
            let n = u64::from(a) | (u64::from(b) << 32);
            arena.intern_name_num(parent, n)
        } else {
            let parent = name_map[parent_and_tag as usize];
            let start = a as usize;
            let end = start + (b as usize);
            let s = &chunk.bytes[start..end];
            if let Some(ascii) = crate::arena::names::AsciiNameBytes::try_from_ascii(s.as_bytes()) {
                arena.intern_name_ascii(parent, ascii)
            } else {
                arena.intern_name_str(parent, s)
            }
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

/// Grow `v` smoothly (~1.4x of `base_len_after_wave` + `slack`) while staying strictly below
/// `GlobalArena::rollback`'s `1.5 * base + slack` shrink ceiling so consecutive waves avoid
/// realloc/shrink ping-pong, while outlier spikes allocate exact peak and reclaim on rollback.
#[inline]
fn reserve_vec_smooth<T>(v: &mut Vec<T>, extra: usize, base_len_after_wave: usize, slack: usize) {
    let need = v.len().saturating_add(extra);
    if v.capacity() >= need {
        return;
    }
    let rollback_ceiling = base_len_after_wave
        .saturating_add(base_len_after_wave / 2)
        .saturating_add(slack);
    let geometric_target = base_len_after_wave
        .saturating_add((base_len_after_wave / 5).saturating_mul(2))
        .saturating_add(slack);
    let target = geometric_target.min(rollback_ceiling).max(need);
    v.reserve_exact(target.saturating_sub(v.len()));
}

/// Reserve a vector in Phase A for persistent additions (`p_extra`) and, whenever the wave's
/// proof-tail (`t_extra`) fits within `GlobalArena::rollback`'s shrink ceiling, include `t_extra`
/// in the same reservation so Phase B performs zero additional reallocations.
#[inline]
fn reserve_vec_phase_a<T>(v: &mut Vec<T>, p_extra: usize, t_extra: usize, slack: usize) {
    let base_after_wave = v.len().saturating_add(p_extra);
    let rollback_ceiling = base_after_wave
        .saturating_add(base_after_wave / 2)
        .saturating_add(slack);
    let combined_extra = if base_after_wave.saturating_add(t_extra) <= rollback_ceiling {
        p_extra.saturating_add(t_extra)
    } else {
        p_extra
    };
    reserve_vec_smooth(v, combined_extra, base_after_wave, slack);
}

struct StageWaveOutcome {
    pending_proofs: Vec<PendingTheoremProof>,
    has_merge_dups: bool,
    needs_wave_topo: bool,
    cross_module_upgrades: usize,
    has_cross_module_axiom_collision: bool,
}

/// Phase A shared by single-phase and two-phase lazy loaders:
/// 1. Intern each shard's persistent names once, pre-scan all `Decl::Theorem` in this wave into
///    `pending_theorem_all`, and pre-reserve `arena` vectors smoothly to avoid realloc ping-pong;
/// 2. Verify whether every chunk's external persistent refs are already declared in `arena`,
///    bulk-append each shard's pre-split persistent expressions into `arena`, stage persistent
///    declarations and proof-stripped theorem stubs, and IMMEDIATELY drop each shard's
///    `PersistShard` before moving on to the next shard / `merge_reexports` / `verify_wave_durable`.
fn stage_wave_persistent(
    shards: &mut [DecodedLazyModule],
    arena: &mut GlobalArena,
    verified_theorem_all: &VerifiedTheoremAll,
    mut decl_origin_by_name: Option<&mut FxHashMap<NameId, usize>>,
    mut decl_extra_owners: Option<&mut FxHashMap<NameId, Vec<usize>>>,
) -> Result<StageWaveOutcome> {
    let mut pending_theorem_all = VerifiedTheoremAll::default();
    let mut total_p_exprs = 0usize;
    let mut total_p_binder_entries = 0usize;
    let mut total_p_binders = 0usize;
    let mut total_p_bignats = 0usize;
    let mut total_p_strings = 0usize;
    let mut total_decls = 0usize;
    let mut total_blocks = 0usize;
    let mut total_t_exprs = 0usize;
    let mut total_t_binder_entries = 0usize;
    let mut total_t_binders = 0usize;
    let mut total_t_bignats = 0usize;
    let mut total_t_strings = 0usize;

    for shard in shards.iter_mut() {
        let persist = shard.persist.as_mut().ok_or_else(|| {
            KernelError::new(
                "olean_internal",
                "missing persistent shard during lazy wave staging",
            )
        })?;
        total_p_exprs = total_p_exprs.saturating_add(persist.exprs.nodes.len());
        total_p_binder_entries =
            total_p_binder_entries.saturating_add(persist.expr_wide.binder_entries.len());
        total_p_binders = total_p_binders.saturating_add(persist.cold_binders.len());
        total_p_bignats = total_p_bignats.saturating_add(persist.cold_bignats.len());
        total_p_strings = total_p_strings.saturating_add(persist.cold_strings.len());
        total_decls = total_decls.saturating_add(persist.decls.len());
        total_blocks = total_blocks.saturating_add(persist.inductive_blocks.len());
        if let Some(tail) = shard.proof_tail.as_ref() {
            total_t_exprs = total_t_exprs.saturating_add(tail.exprs.nodes.len());
            total_t_binder_entries =
                total_t_binder_entries.saturating_add(tail.expr_wide.binder_entries.len());
            total_t_binders = total_t_binders.saturating_add(tail.cold_binders.len());
            total_t_bignats = total_t_bignats.saturating_add(tail.cold_bignats.len());
            total_t_strings = total_t_strings.saturating_add(tail.cold_strings.len());
        }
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

    // Reserve smoothly once per wave with slacks matching `GlobalArena::rollback` so consecutive
    // waves perform O(log N) reallocations and zero shrink/regrow ping-pong.
    reserve_vec_phase_a(&mut arena.exprs.nodes, total_p_exprs, total_t_exprs, 65_536);
    reserve_vec_phase_a(
        &mut arena.expr_wide.binder_entries,
        total_p_binder_entries,
        total_t_binder_entries,
        16_384,
    );
    reserve_vec_phase_a(
        &mut arena.cold_binders,
        total_p_binders,
        total_t_binders,
        16_384,
    );
    reserve_vec_phase_a(
        &mut arena.cold_bignats,
        total_p_bignats,
        total_t_bignats,
        4_096,
    );
    reserve_vec_phase_a(
        &mut arena.cold_strings,
        total_p_strings,
        total_t_strings,
        4_096,
    );
    reserve_vec_phase_a(&mut arena.decls, total_decls, 0, 4_096);
    reserve_vec_phase_a(&mut arena.inductive_blocks, total_blocks, 0, 4_096);

    let mut pending_proofs: Vec<PendingTheoremProof> = Vec::new();
    let mut wave_theorem_origin: FxHashSet<NameId> = FxHashSet::default();
    let mut has_merge_dups = false;
    let mut needs_wave_topo = false;
    let mut cross_module_upgrades = 0usize;
    let mut has_cross_module_axiom_collision = false;

    for (shard_idx, shard) in shards.iter_mut().enumerate() {
        let mut persist = shard.persist.take().ok_or_else(|| {
            KernelError::new(
                "olean_internal",
                "missing persistent shard during lazy wave staging",
            )
        })?;
        let ext_refs = std::mem::take(&mut shard.external_persist_refs);
        if !needs_wave_topo {
            if shard.needs_wave_topo {
                needs_wave_topo = true;
            } else {
                for ext_local in ext_refs {
                    let global_name = shard.name_map[ext_local.0 as usize];
                    if arena.get_decl_id(global_name).is_none() {
                        needs_wave_topo = true;
                        break;
                    }
                }
            }
        }
        intern_level_nodes_into(
            &persist.levels,
            &shard.name_map,
            &mut shard.level_map,
            arena,
        );
        if (arena.num_decls() > 0 || arena.format_version.is_some())
            && (!persist.decls.is_empty() || persist.format_version.is_some())
            && (arena.format_version.as_deref() == Some("3.2.0"))
                != (persist.format_version.as_deref() == Some("3.2.0"))
        {
            return Err(KernelError::new(
                "olean_format_version_mismatch",
                "cannot mix .olean v5 (v3.2.0) and pre-v5 modules across lazy waves",
            ));
        }
        if arena.format_version.is_none() {
            arena.format_version = persist.format_version.take();
        }
        if !persist.ind_v320_flags.is_empty() {
            for (name, flags) in std::mem::take(&mut persist.ind_v320_flags) {
                arena.set_ind_v320_flags(shard.name_map[name.0 as usize], flags);
            }
        }
        let persist_base = arena.append_uninterned_exprs_split_bulk(
            &mut persist.exprs,
            &mut persist.expr_wide,
            &mut persist.cold_binders,
            &mut persist.cold_bignats,
            &mut persist.cold_strings,
            &mut persist.cold_bytes,
            0,
            0,
            &shard.name_map,
            &shard.level_map,
        )?;
        shard.persist_base = persist_base;
        let name_map = &shard.name_map;
        let mut had_theorem = false;
        let mut boundaries = Vec::with_capacity(persist.decls.len() + 1);
        let decl_origins = persist.decl_origins;
        let mut origin_cursor = 0usize;
        for (local_idx, d) in persist.decls.into_iter().enumerate() {
            while origin_cursor + 1 < decl_origins.len()
                && (decl_origins[origin_cursor + 1].0 as usize) <= local_idx
            {
                origin_cursor += 1;
            }
            let cur_mod_idx = decl_origins.get(origin_cursor).map(|&(_, m)| m);
            if let (Some(origin_map), Some(mod_idx)) =
                (decl_origin_by_name.as_deref_mut(), cur_mod_idx)
            {
                let r_name = name_map[d.name().0 as usize];
                match origin_map.entry(r_name) {
                    std::collections::hash_map::Entry::Vacant(v) => {
                        v.insert(mod_idx);
                    }
                    std::collections::hash_map::Entry::Occupied(o) => {
                        if *o.get() != mod_idx && matches!(d, Decl::Theorem { .. }) {
                            if let Some(extra_map) = decl_extra_owners.as_deref_mut() {
                                let owners = extra_map.entry(r_name).or_default();
                                if !owners.contains(&mod_idx) {
                                    owners.push(mod_idx);
                                }
                            }
                        }
                    }
                }
            }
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
                        } else if !wave_theorem_origin.contains(&r_name) {
                            if r_all.is_some() {
                                // Upgrading a real public Axiom requires `all == [name]`.
                                return Err(KernelError::new(
                                    "olean_duplicate_constant",
                                    arena.format_name(r_name),
                                ));
                            }
                            cross_module_upgrades += 1;
                            has_cross_module_axiom_collision = true;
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
                        read_mod: cur_mod_idx,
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
                            has_cross_module_axiom_collision = true;
                        } else {
                            arena.push_decl(Decl::Axiom {
                                name: r_name,
                                level_params,
                                ty: r_ty,
                                is_unsafe: false,
                            });
                        }
                    } else {
                        if let Some(existing) = arena.get_decl_id(r_name) {
                            has_merge_dups = true;
                            has_cross_module_axiom_collision = true;
                            if matches!(arena.get_decl(existing), Decl::Axiom { .. }) {
                                needs_wave_topo = true;
                            }
                        }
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
                    if let Some(existing) = arena.get_decl_id(r_name) {
                        has_merge_dups = true;
                        if matches!(arena.get_decl(existing), Decl::Axiom { .. }) {
                            needs_wave_topo = true;
                        }
                    }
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
                    if let Some(existing) = arena.get_decl_id(r_name) {
                        has_merge_dups = true;
                        if matches!(arena.get_decl(existing), Decl::Axiom { .. }) {
                            needs_wave_topo = true;
                        }
                    }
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
                    if arena.get_decl_id(r_name).is_some() {
                        has_merge_dups = true;
                    }
                    needs_wave_topo = true;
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
                    if let Some(existing) = arena.get_decl_id(info.name) {
                        has_merge_dups = true;
                        if matches!(arena.get_decl(existing), Decl::Axiom { .. }) {
                            needs_wave_topo = true;
                        }
                    }
                    arena.push_decl(Decl::Inductive(info));
                }
                Decl::Constructor(mut info) => {
                    info.name = name_map[info.name.0 as usize];
                    remap_names_slice(name_map, &mut info.level_params);
                    info.ty = ExprId(persist_base + info.ty.0);
                    info.indep_ind = name_map[info.indep_ind.0 as usize];
                    if let Some(existing) = arena.get_decl_id(info.name) {
                        has_merge_dups = true;
                        if matches!(arena.get_decl(existing), Decl::Axiom { .. }) {
                            needs_wave_topo = true;
                        }
                    }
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
                    if let Some(existing) = arena.get_decl_id(info.name) {
                        has_merge_dups = true;
                        if matches!(arena.get_decl(existing), Decl::Axiom { .. }) {
                            needs_wave_topo = true;
                        }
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

    Ok(StageWaveOutcome {
        pending_proofs,
        has_merge_dups,
        needs_wave_topo,
        cross_module_upgrades,
        has_cross_module_axiom_collision,
    })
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
    decl_origin_by_name: Option<&FxHashMap<NameId, usize>>,
    decl_extra_owners: Option<&FxHashMap<NameId, Vec<usize>>>,
    module_ancestors: Option<&ModuleAncestors>,
    extra_theorem_origins: &mut Vec<ExtraTheoremOrigin>,
    has_non_ancestor_extra_theorems: &mut bool,
) -> Result<()> {
    let mut materialized_slots = materialized_slots;
    let mut upgraded_base_slots = upgraded_base_slots;
    let mut seen_slot_in_wave: FxHashSet<usize> = FxHashSet::default();
    let mut tail_bases: Vec<u32> = vec![u32::MAX; shards.len()];

    if !pending_proofs.is_empty() {
        let mut total_exprs = 0usize;
        let mut total_binder_entries = 0usize;
        let mut total_binders = 0usize;
        let mut total_bignats = 0usize;
        let mut total_strings = 0usize;
        for shard in shards.iter() {
            if let Some(tail) = shard.proof_tail.as_ref() {
                total_exprs = total_exprs.saturating_add(tail.exprs.nodes.len());
                total_binder_entries =
                    total_binder_entries.saturating_add(tail.expr_wide.binder_entries.len());
                total_binders = total_binders.saturating_add(tail.cold_binders.len());
                total_bignats = total_bignats.saturating_add(tail.cold_bignats.len());
                total_strings = total_strings.saturating_add(tail.cold_strings.len());
            }
        }
        let base_exprs = arena.exprs.nodes.len();
        let base_binder_entries = arena.expr_wide.binder_entries.len();
        let base_binders = arena.cold_binders.len();
        let base_bignats = arena.cold_bignats.len();
        let base_strings = arena.cold_strings.len();
        reserve_vec_smooth(&mut arena.exprs.nodes, total_exprs, base_exprs, 65_536);
        reserve_vec_smooth(
            &mut arena.expr_wide.binder_entries,
            total_binder_entries,
            base_binder_entries,
            16_384,
        );
        reserve_vec_smooth(&mut arena.cold_binders, total_binders, base_binders, 16_384);
        reserve_vec_smooth(&mut arena.cold_bignats, total_bignats, base_bignats, 4_096);
        reserve_vec_smooth(&mut arena.cold_strings, total_strings, base_strings, 4_096);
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
                    &mut tail.exprs,
                    &mut tail.expr_wide,
                    &mut tail.cold_binders,
                    &mut tail.cold_bignats,
                    &mut tail.cold_strings,
                    &mut tail.cold_bytes,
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
            let first_mod_opt = decl_origin_by_name.and_then(|m| m.get(&pt.name).copied());
            let is_ancestor = match (first_mod_opt, pt.read_mod, module_ancestors) {
                (Some(fm), Some(rm), Some(anc)) => anc.is_ancestor(fm, rm),
                _ => false,
            };
            if same_as_materialized {
                if let (Some(rm), Some(origins), Some(extra_owners), Some(anc)) = (
                    pt.read_mod,
                    decl_origin_by_name,
                    decl_extra_owners,
                    module_ancestors,
                ) {
                    let prims = crate::parse::reexport::ImplicitPrimNames::from_arena(arena);
                    if !crate::parse::reexport::decl_refs_within_ancestors(
                        arena,
                        &prims,
                        &arena.decls[slot],
                        origins,
                        extra_owners,
                        anc,
                        rm,
                    ) {
                        *has_non_ancestor_extra_theorems = true;
                    }
                }
            } else {
                let existing_pos = extra_theorems.iter().position(|ex| {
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
                match existing_pos {
                    None => {
                        let thm_all = pt.all.unwrap_or_else(|| Box::new([pt.name]));
                        let extra_decl = Decl::Theorem {
                            name: pt.name,
                            level_params: pt.level_params,
                            ty: pt.ty,
                            val: r_val,
                            all: thm_all,
                        };
                        if !is_ancestor {
                            let safe_sibling = match (
                                pt.read_mod,
                                decl_origin_by_name,
                                decl_extra_owners,
                                module_ancestors,
                            ) {
                                (Some(rm), Some(origins), Some(extra_owners), Some(anc)) => {
                                    let prims =
                                        crate::parse::reexport::ImplicitPrimNames::from_arena(
                                            arena,
                                        );
                                    crate::parse::reexport::decl_refs_within_ancestors(
                                        arena,
                                        &prims,
                                        &extra_decl,
                                        origins,
                                        extra_owners,
                                        anc,
                                        rm,
                                    )
                                }
                                _ => false,
                            };
                            if !safe_sibling {
                                *has_non_ancestor_extra_theorems = true;
                            }
                        }
                        extra_theorems.push(extra_decl);
                        if let (Some(rm), Some(fm)) = (pt.read_mod, first_mod_opt) {
                            extra_theorem_origins.push(ExtraTheoremOrigin {
                                read_mod: rm,
                                first_mod: fm,
                                is_ancestor,
                            });
                        } else {
                            *has_non_ancestor_extra_theorems = true;
                        }
                    }
                    Some(pos) => {
                        let safe_dedup = match (
                            extra_theorem_origins.get(pos),
                            extra_theorems.get(pos),
                            pt.read_mod,
                            decl_origin_by_name,
                            decl_extra_owners,
                            module_ancestors,
                        ) {
                            (Some(prev), _, Some(rm), _, _, Some(anc))
                                if anc.is_ancestor(prev.read_mod, rm) =>
                            {
                                true
                            }
                            (
                                _,
                                Some(ex_decl),
                                Some(rm),
                                Some(origins),
                                Some(extra_owners),
                                Some(anc),
                            ) => {
                                let prims =
                                    crate::parse::reexport::ImplicitPrimNames::from_arena(arena);
                                crate::parse::reexport::decl_refs_within_ancestors(
                                    arena,
                                    &prims,
                                    ex_decl,
                                    origins,
                                    extra_owners,
                                    anc,
                                    rm,
                                )
                            }
                            _ => false,
                        };
                        if !safe_dedup {
                            *has_non_ancestor_extra_theorems = true;
                        }
                    }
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
        None,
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
    load_closure_lazy_core(
        search,
        entries,
        options,
        num_threads,
        None,
        None,
        None,
        true,
        on_stage,
    )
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
        None,
        None,
        true,
        on_stage,
    )
}

/// Two-phase streaming wave loader additionally capturing per-module BLAKE3 part hashes and
/// exact `NameId -> load_order index` declaration ownership for cold `--lazy-proofs --olean-cache <DIR>`.
#[allow(clippy::too_many_arguments)]
pub fn load_closure_lazy_with_two_phase_hooks_digests_and_origins<F>(
    search: &OleanSearchPath,
    entries: &[impl AsRef<str>],
    options: &LazyLoadOptions,
    num_threads: usize,
    digests: Option<&mut Vec<LoadedInputDigest>>,
    blake3_parts: Option<&mut Vec<(String, super::cache::ModulePartHashes)>>,
    decl_origin_by_name: Option<&mut FxHashMap<NameId, usize>>,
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
        blake3_parts,
        decl_origin_by_name,
        true,
        on_stage,
    )
}

/// Unified streaming wave state machine shared by single-phase (`load_closure_lazy_with_hook`)
/// and two-phase (`load_closure_lazy_with_two_phase_hooks*`) loaders.
///
/// When `threads >= 2`, spawns ONE persistent scoped background worker pool (`threads - 1`
/// workers, each retaining reusable `LazySplitScratch` buffers across all waves) so:
/// - zero per-wave OS threads are spawned/destroyed;
/// - while the main thread runs single-threaded Phase A/B/D staging & rollback, all background
///   workers decode wave `i + 1` in parallel;
/// - during parallel verification hooks (`on_stage`), background prefetch throttles to a
///   low-contention cap;
/// - at wave boundaries, any remaining chunks of wave `i + 1` are finished cooperatively at full
///   parallelism by all workers + the main thread, eliminating single-core prefetch tails.
#[allow(clippy::too_many_arguments)]
fn load_closure_lazy_core<F>(
    search: &OleanSearchPath,
    entries: &[impl AsRef<str>],
    options: &LazyLoadOptions,
    num_threads: usize,
    mut digests: Option<&mut Vec<LoadedInputDigest>>,
    mut blake3_parts: Option<&mut Vec<(String, super::cache::ModulePartHashes)>>,
    mut decl_origin_by_name: Option<&mut FxHashMap<NameId, usize>>,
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
        load_order: plan.load_order.iter().map(|e| e.name.clone()).collect(),
        module_imports: plan.load_order.iter().map(|e| e.imports.clone()).collect(),
        discovery_time: plan.discovery_time,
        ..LazyClosureSummary::default()
    };

    let module_ancestors = decl_origin_by_name
        .as_ref()
        .map(|_| ModuleAncestors::build(&summary.load_order, |i| &summary.module_imports[i]));
    let mut decl_extra_owners: FxHashMap<NameId, Vec<usize>> = FxHashMap::default();

    if waves.is_empty() {
        summary.elapsed = total_start.elapsed();
        summary.loading_time = summary.elapsed;
        return Ok((arena, summary));
    }

    let collect_digests = digests.is_some();
    let collect_blake3 = blake3_parts.is_some();
    let include_private = options.include_private;

    #[allow(clippy::too_many_arguments)]
    fn execute_wave_body<F>(
        wave_index: usize,
        wave_mod_names: &[String],
        mut shards: Vec<DecodedLazyModule>,
        two_phase: bool,
        arena: &mut GlobalArena,
        verified_theorem_all: &mut VerifiedTheoremAll,
        digests: &mut Option<&mut Vec<LoadedInputDigest>>,
        blake3_parts: &mut Option<&mut Vec<(String, super::cache::ModulePartHashes)>>,
        decl_origin_by_name: &mut Option<&mut FxHashMap<NameId, usize>>,
        decl_extra_owners: &mut FxHashMap<NameId, Vec<usize>>,
        module_ancestors: Option<&ModuleAncestors>,
        summary: &mut LazyClosureSummary,
        hook_time: &mut Duration,
        on_stage: &mut F,
    ) -> Result<()>
    where
        F: FnMut(&GlobalArena, LazyWaveStage<'_>) -> Result<()>,
    {
        let mut wave_bytes = 0u64;
        for m in &mut shards {
            wave_bytes = wave_bytes.saturating_add(m.total_bytes);
            summary.private_files_loaded += m.private_files_loaded;
            if let Some(out) = digests.as_deref_mut() {
                out.append(&mut m.digests);
            }
            if let Some(out) = blake3_parts.as_deref_mut() {
                out.append(&mut m.blake3_parts);
            }
        }
        summary.total_bytes = summary.total_bytes.saturating_add(wave_bytes);

        let exprs_before_wave = arena.num_exprs();
        let wave_decl_start = arena.num_decls();
        let wave_block_start = arena.inductive_blocks.len();

        // Phase A: Bulk-append pre-split persistent shards & drop them immediately BEFORE
        // `merge_reexports`, `topo_sort_arena_range`, and Phase A2 `verify_wave_durable`.
        let track_origins = decl_origin_by_name.is_some();
        let staged = stage_wave_persistent(
            &mut shards,
            arena,
            verified_theorem_all,
            decl_origin_by_name.as_deref_mut(),
            track_origins.then_some(decl_extra_owners),
        )?;
        summary.cross_module_upgrades += staged.cross_module_upgrades;
        summary.has_cross_module_axiom_collision |= staged.has_cross_module_axiom_collision;
        let pending_proofs = staged.pending_proofs;

        if staged.has_merge_dups {
            let extras_before = arena.extra_theorems.len();
            merge_reexports(arena, wave_decl_start, wave_block_start)?;
            let added_merge_extras = arena.extra_theorems.len().saturating_sub(extras_before);
            if added_merge_extras > 0 {
                summary.extra_theorems_count += added_merge_extras;
                summary.has_non_ancestor_extra_theorems = true;
            }
        }
        if two_phase {
            if staged.needs_wave_topo {
                crate::kernel::decl::topo_sort_arena_range(arena, wave_decl_start)?;
            } else {
                validate_wave_inductive_block_spans(arena, wave_decl_start, wave_block_start)?;
            }
        }

        let persistent_decls_added = arena.num_decls() - wave_decl_start;
        let proof_ckpt = arena.checkpoint();

        if two_phase {
            let durable_ctx = LazyDurableWaveContext {
                wave_index,
                module_names: wave_mod_names,
                wave_decl_start,
                wave_decl_end: arena.num_decls(),
            };
            let durable_hook_start = Instant::now();
            let durable_res = on_stage(arena, LazyWaveStage::Durable(durable_ctx));
            *hook_time += durable_hook_start.elapsed();
            durable_res?;
        }

        // Phase B: Bulk-append wave theorem proof tails strictly ABOVE `proof_ckpt`.
        let mut undo_slots: Vec<UndoTheoremSlot> = Vec::with_capacity(pending_proofs.len());
        let mut materialized_slots: Vec<usize> = Vec::with_capacity(pending_proofs.len());
        let mut extra_theorems: Vec<Decl> = Vec::new();
        let mut wave_extra_origins: Vec<ExtraTheoremOrigin> = Vec::new();
        let mut wave_has_non_ancestor_extras = false;
        let mut upgraded_base_slots: Vec<usize> = Vec::new();
        materialize_wave_proofs(
            pending_proofs,
            &mut shards,
            arena,
            verified_theorem_all,
            wave_decl_start,
            &mut undo_slots,
            two_phase.then_some(&mut materialized_slots),
            (!two_phase).then_some(&mut upgraded_base_slots),
            &mut extra_theorems,
            decl_origin_by_name.as_deref(),
            decl_origin_by_name.is_some().then_some(&*decl_extra_owners),
            module_ancestors,
            &mut wave_extra_origins,
            &mut wave_has_non_ancestor_extras,
        )?;

        // Release all decoded wave shards BEFORE theorem verification runs!
        drop(shards);
        summary.extra_theorems_count += extra_theorems.len();
        summary.has_non_ancestor_extra_theorems |= wave_has_non_ancestor_extras;
        if module_ancestors.is_some() {
            summary
                .extra_theorem_origins
                .extend_from_slice(&wave_extra_origins);
        }

        let exprs_peak_in_wave = arena.num_exprs();
        if exprs_peak_in_wave > summary.peak_expr_nodes {
            summary.peak_expr_nodes = exprs_peak_in_wave;
        }

        let verify_res = if two_phase {
            let wave_ctx = LazyWaveContext {
                wave_index,
                module_names: wave_mod_names,
                wave_decl_start,
                wave_decl_end: arena.num_decls(),
                proof_ckpt_exprs: proof_ckpt.exprs_len(),
                materialized_theorem_slots: &materialized_slots,
                extra_theorems: &extra_theorems,
            };
            let hook_start = Instant::now();
            let res = on_stage(arena, LazyWaveStage::Theorems(wave_ctx));
            *hook_time += hook_start.elapsed();
            res
        } else {
            match crate::kernel::decl::topo_sort_arena_range_with_upgrades(
                arena,
                wave_decl_start,
                &upgraded_base_slots,
            ) {
                Ok(()) => {
                    for u in &mut undo_slots {
                        let post_topo_slot = arena
                            .get_decl_id(u.name)
                            .ok_or_else(|| {
                                KernelError::new(
                                    "olean_internal",
                                    "materialized theorem missing after wave topo-sort",
                                )
                            })?
                            .0 as usize;
                        u.slot = post_topo_slot;
                        materialized_slots.push(post_topo_slot);
                    }
                    let wave_ctx = LazyWaveContext {
                        wave_index,
                        module_names: wave_mod_names,
                        wave_decl_start,
                        wave_decl_end: arena.num_decls(),
                        proof_ckpt_exprs: proof_ckpt.exprs_len(),
                        materialized_theorem_slots: &materialized_slots,
                        extra_theorems: &extra_theorems,
                    };
                    let hook_start = Instant::now();
                    let res = on_stage(arena, LazyWaveStage::Theorems(wave_ctx));
                    *hook_time += hook_start.elapsed();
                    res
                }
                Err(err) => Err(err),
            }
        };

        // Before Phase-D rollback discards wave theorem bodies, verify that every materialized
        // theorem body and every wave `extra_theorem` only references constants within its owning
        // module's transitive imports (`ancestors[owner]`), defeating cross-sibling axiom/constant
        // laundering into standalone intermediate `.cert`s under cold `--lazy-proofs`.
        if verify_res.is_ok() && summary.modules > 1 && !summary.has_non_ancestor_extra_theorems {
            if let (Some(origins), Some(anc)) = (decl_origin_by_name.as_deref(), module_ancestors) {
                let prims = crate::parse::reexport::ImplicitPrimNames::from_arena(arena);
                let mut visited = crate::parse::reexport::SparseExprVisited::default();
                let mut all_within_anc = true;
                for u in &undo_slots {
                    let decl = &arena.decls[u.slot];
                    let Some(&primary_owner) = origins.get(&decl.name()) else {
                        all_within_anc = false;
                        break;
                    };
                    visited.clear();
                    if !crate::parse::reexport::decl_refs_within_ancestors_with_visited(
                        arena,
                        &prims,
                        decl,
                        origins,
                        decl_extra_owners,
                        anc,
                        primary_owner,
                        &mut visited,
                    ) {
                        all_within_anc = false;
                        break;
                    }
                }
                if all_within_anc {
                    if wave_extra_origins.len() != extra_theorems.len() {
                        all_within_anc = false;
                    } else {
                        for (ex_idx, ex) in extra_theorems.iter().enumerate() {
                            let orig = wave_extra_origins[ex_idx];
                            visited.clear();
                            if !crate::parse::reexport::decl_refs_within_ancestors_with_visited(
                                arena,
                                &prims,
                                ex,
                                origins,
                                decl_extra_owners,
                                anc,
                                orig.read_mod,
                                &mut visited,
                            ) {
                                all_within_anc = false;
                                break;
                            }
                        }
                    }
                }
                if !all_within_anc {
                    summary.has_non_ancestor_extra_theorems = true;
                }
            }
        }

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
    }

    if threads <= 1 {
        let mut scratch = LazySplitScratch::default();
        for (wave_index, range) in waves.iter().cloned().enumerate() {
            let base_mod_idx = range.start;
            let wave_entries = &plan.load_order[range];
            let wave_mod_names: Vec<String> = wave_entries.iter().map(|e| e.name.clone()).collect();
            let chunk = decode_lazy_chunk(
                base_mod_idx,
                wave_entries,
                include_private,
                collect_digests,
                collect_blake3,
                &mut scratch,
            )?;
            execute_wave_body(
                wave_index,
                &wave_mod_names,
                vec![chunk],
                two_phase,
                &mut arena,
                &mut verified_theorem_all,
                &mut digests,
                &mut blake3_parts,
                &mut decl_origin_by_name,
                &mut decl_extra_owners,
                module_ancestors.as_ref(),
                &mut summary,
                &mut hook_time,
                &mut on_stage,
            )?;
        }
    } else {
        struct LazyWavePool {
            wave_offset: usize,
            chunk_ranges: Vec<std::ops::Range<usize>>,
            results: Vec<Option<Result<DecodedLazyModule>>>,
            next_chunk: usize,
            earliest_err_chunk: usize,
            active_bg_workers: usize,
            max_bg_workers: usize,
            wave_gen: usize,
            shutdown: bool,
        }

        struct BgWorkerGuard<'a> {
            pool: &'a Mutex<LazyWavePool>,
            cv: &'a Condvar,
            in_chunk: bool,
            armed: bool,
        }

        impl Drop for BgWorkerGuard<'_> {
            fn drop(&mut self) {
                if self.armed {
                    let mut p = match self.pool.lock() {
                        Ok(g) => g,
                        Err(poisoned) => poisoned.into_inner(),
                    };
                    if self.in_chunk {
                        p.active_bg_workers = p.active_bg_workers.saturating_sub(1);
                    }
                    p.shutdown = true;
                    self.cv.notify_all();
                }
            }
        }

        struct MainShutdownGuard<'a> {
            pool: &'a Mutex<LazyWavePool>,
            cv: &'a Condvar,
        }

        impl Drop for MainShutdownGuard<'_> {
            fn drop(&mut self) {
                let mut p = match self.pool.lock() {
                    Ok(g) => g,
                    Err(poisoned) => poisoned.into_inner(),
                };
                p.shutdown = true;
                self.cv.notify_all();
            }
        }

        let all_entries: &[LazyModuleEntry] = &plan.load_order;
        let use_prefetch = options.prefetch_next_wave && waves.len() >= 2;
        // Keep only a low-contention persistent prefetch worker count alive during verification
        // (`1` in standard `--lazy-proofs`, `<= 2` when also hashing SHA-256 or BLAKE3 digests) so extra
        // sleeping decode threads never pin idle allocator heaps alongside verification workers.
        // At wave boundaries, any remaining chunks are burst-finished cooperatively across all
        // `threads` cores by the main thread + short-lived scoped helpers that exit before the
        // next verification phase begins.
        let prefetch_bg_workers = if !use_prefetch {
            0
        } else if collect_digests || collect_blake3 {
            (threads / 2).clamp(1, 2)
        } else {
            1
        };
        let target_chunks_per_wave = threads.saturating_mul(2);

        let pool = Mutex::new(LazyWavePool {
            wave_offset: 0,
            chunk_ranges: Vec::new(),
            results: Vec::new(),
            next_chunk: 0,
            earliest_err_chunk: 0,
            active_bg_workers: 0,
            max_bg_workers: 0,
            wave_gen: 0,
            shutdown: false,
        });
        let cv = Condvar::new();

        let publish_wave = |wave_range: std::ops::Range<usize>,
                            initial_bg_limit: usize|
         -> Result<()> {
            let offset = wave_range.start;
            let ranges = partition_wave_chunks(&all_entries[wave_range], target_chunks_per_wave);
            let n = ranges.len();
            let mut p = pool
                .lock()
                .map_err(|_| KernelError::new("olean_io", "lazy wave decode pool lock poisoned"))?;
            debug_assert_eq!(p.active_bg_workers, 0);
            p.wave_offset = offset;
            p.chunk_ranges = ranges;
            p.results = (0..n).map(|_| None).collect();
            p.next_chunk = 0;
            p.earliest_err_chunk = n;
            p.max_bg_workers = initial_bg_limit;
            p.wave_gen = p.wave_gen.wrapping_add(1);
            if initial_bg_limit > 0 {
                cv.notify_all();
            }
            Ok(())
        };

        let claim_and_run_chunks = |scratch: &mut LazySplitScratch| -> Result<()> {
            loop {
                let claimed = {
                    let mut p = pool.lock().map_err(|_| {
                        KernelError::new("olean_io", "lazy wave decode pool lock poisoned")
                    })?;
                    if p.shutdown {
                        return Err(KernelError::new(
                            "olean_io",
                            "lazy wave decode worker aborted unexpectedly",
                        ));
                    }
                    if p.next_chunk < p.earliest_err_chunk {
                        let cidx = p.next_chunk;
                        p.next_chunk += 1;
                        let rel = &p.chunk_ranges[cidx];
                        let abs_start = p.wave_offset + rel.start;
                        let abs = abs_start..(p.wave_offset + rel.end);
                        Some((cidx, abs_start, &all_entries[abs]))
                    } else {
                        None
                    }
                };
                let Some((cidx, abs_start, chunk_entries)) = claimed else {
                    return Ok(());
                };
                let res = decode_lazy_chunk(
                    abs_start,
                    chunk_entries,
                    include_private,
                    collect_digests,
                    collect_blake3,
                    scratch,
                );
                let mut p = pool.lock().map_err(|_| {
                    KernelError::new("olean_io", "lazy wave decode pool lock poisoned")
                })?;
                if res.is_err() && cidx < p.earliest_err_chunk {
                    p.earliest_err_chunk = cidx;
                }
                p.results[cidx] = Some(res);
                cv.notify_all();
            }
        };

        let finish_active_wave =
            |main_scratch: &mut LazySplitScratch| -> Result<Vec<DecodedLazyModule>> {
                let remaining = {
                    let mut p = pool.lock().map_err(|_| {
                        KernelError::new("olean_io", "lazy wave decode pool lock poisoned")
                    })?;
                    if p.shutdown {
                        return Err(KernelError::new(
                            "olean_io",
                            "lazy wave decode worker aborted unexpectedly",
                        ));
                    }
                    p.max_bg_workers = usize::MAX;
                    cv.notify_all();
                    p.earliest_err_chunk.saturating_sub(p.next_chunk)
                };

                let burst_helpers = threads
                    .saturating_sub(1 + prefetch_bg_workers)
                    .min(remaining.saturating_sub(1));

                if burst_helpers > 0 {
                    thread::scope(|burst_scope| -> Result<()> {
                        let mut burst_handles = Vec::with_capacity(burst_helpers);
                        for _ in 0..burst_helpers {
                            let pool_ref = &pool;
                            let cv_ref = &cv;
                            let claim_fn = &claim_and_run_chunks;
                            match thread::Builder::new().spawn_scoped(burst_scope, move || {
                                let mut guard = BgWorkerGuard {
                                    pool: pool_ref,
                                    cv: cv_ref,
                                    in_chunk: false,
                                    armed: true,
                                };
                                let mut helper_scratch = LazySplitScratch::default();
                                let _ = claim_fn(&mut helper_scratch);
                                guard.armed = false;
                            }) {
                                Ok(h) => burst_handles.push(h),
                                Err(_) => break,
                            }
                        }
                        let main_res = claim_and_run_chunks(main_scratch);
                        let mut burst_panicked = false;
                        for h in burst_handles {
                            if h.join().is_err() {
                                burst_panicked = true;
                            }
                        }
                        main_res?;
                        if burst_panicked {
                            return Err(KernelError::new(
                                "olean_io",
                                "lazy wave burst decode worker panicked",
                            ));
                        }
                        Ok(())
                    })?;
                } else if remaining > 0 {
                    claim_and_run_chunks(main_scratch)?;
                }

                let mut p = pool.lock().map_err(|_| {
                    KernelError::new("olean_io", "lazy wave decode pool lock poisoned")
                })?;
                while !p.shutdown && p.active_bg_workers > 0 {
                    p = cv.wait(p).map_err(|_| {
                        KernelError::new("olean_io", "lazy wave decode pool condvar poisoned")
                    })?;
                }
                if p.shutdown {
                    return Err(KernelError::new(
                        "olean_io",
                        "lazy wave decode worker aborted unexpectedly",
                    ));
                }
                let total = p.chunk_ranges.len();
                let err_idx = p.earliest_err_chunk;
                let mut raw_results = std::mem::take(&mut p.results);
                p.chunk_ranges.clear();
                p.wave_offset = 0;
                p.next_chunk = 0;
                p.earliest_err_chunk = 0;
                drop(p);

                if err_idx < total {
                    if let Some(Err(err)) = raw_results[err_idx].take() {
                        return Err(err);
                    }
                }
                let mut shards = Vec::with_capacity(total);
                for slot in raw_results {
                    let decoded = slot.ok_or_else(|| {
                        KernelError::new("olean_io", "lazy wave decode chunk missing result")
                    })??;
                    shards.push(decoded);
                }
                Ok(shards)
            };

        let mut main_scratch = LazySplitScratch::default();
        let loop_res: Result<()> = thread::scope(|scope| {
            let mut handles = Vec::with_capacity(prefetch_bg_workers);
            for _ in 0..prefetch_bg_workers {
                let pool_ref = &pool;
                let cv_ref = &cv;
                match thread::Builder::new().spawn_scoped(scope, move || {
                    let mut guard = BgWorkerGuard {
                        pool: pool_ref,
                        cv: cv_ref,
                        in_chunk: false,
                        armed: true,
                    };
                    let mut scratch = LazySplitScratch::default();
                    loop {
                        let task = {
                            let Ok(mut p) = pool_ref.lock() else {
                                return;
                            };
                            loop {
                                if p.shutdown {
                                    break None;
                                }
                                if p.next_chunk < p.earliest_err_chunk
                                    && p.active_bg_workers < p.max_bg_workers
                                {
                                    let cidx = p.next_chunk;
                                    p.next_chunk += 1;
                                    p.active_bg_workers += 1;
                                    let rel = &p.chunk_ranges[cidx];
                                    let abs_start = p.wave_offset + rel.start;
                                    let abs = abs_start..(p.wave_offset + rel.end);
                                    break Some((cidx, abs_start, &all_entries[abs], p.wave_gen));
                                }
                                p = match cv_ref.wait(p) {
                                    Ok(g) => g,
                                    Err(_) => return,
                                };
                            }
                        };
                        let Some((cidx, abs_start, chunk_entries, gen)) = task else {
                            guard.armed = false;
                            return;
                        };
                        guard.in_chunk = true;
                        let res = decode_lazy_chunk(
                            abs_start,
                            chunk_entries,
                            include_private,
                            collect_digests,
                            collect_blake3,
                            &mut scratch,
                        );
                        {
                            let Ok(mut p) = pool_ref.lock() else {
                                return;
                            };
                            p.active_bg_workers -= 1;
                            guard.in_chunk = false;
                            if p.wave_gen == gen && !p.shutdown {
                                if res.is_err() && cidx < p.earliest_err_chunk {
                                    p.earliest_err_chunk = cidx;
                                }
                                p.results[cidx] = Some(res);
                            }
                            cv_ref.notify_all();
                        }
                    }
                }) {
                    Ok(h) => handles.push(h),
                    Err(_) => break,
                }
            }

            let shutdown_guard = MainShutdownGuard {
                pool: &pool,
                cv: &cv,
            };

            let wave_res: Result<()> = (|| {
                publish_wave(waves[0].clone(), usize::MAX)?;

                for (wave_index, range) in waves.iter().cloned().enumerate() {
                    let wave_entries = &all_entries[range];
                    let wave_mod_names: Vec<String> =
                        wave_entries.iter().map(|e| e.name.clone()).collect();
                    let shards = finish_active_wave(&mut main_scratch)?;

                    if use_prefetch && wave_index + 1 < waves.len() {
                        publish_wave(waves[wave_index + 1].clone(), prefetch_bg_workers)?;
                    }

                    execute_wave_body(
                        wave_index,
                        &wave_mod_names,
                        shards,
                        two_phase,
                        &mut arena,
                        &mut verified_theorem_all,
                        &mut digests,
                        &mut blake3_parts,
                        &mut decl_origin_by_name,
                        &mut decl_extra_owners,
                        module_ancestors.as_ref(),
                        &mut summary,
                        &mut hook_time,
                        &mut on_stage,
                    )?;

                    if !use_prefetch && wave_index + 1 < waves.len() {
                        publish_wave(waves[wave_index + 1].clone(), usize::MAX)?;
                    }
                }
                Ok(())
            })();

            drop(shutdown_guard);
            let mut bg_panicked = false;
            for h in handles {
                if h.join().is_err() {
                    bg_panicked = true;
                }
            }
            wave_res?;
            if bg_panicked {
                return Err(KernelError::new(
                    "olean_io",
                    "lazy wave decode worker panicked",
                ));
            }
            Ok(())
        });
        loop_res?;
    }

    // Verify all surviving durable declarations (Axiom, Def, Opaque, Quot, Inductive,
    // Constructor, Recursor, and stripped theorem types) only reference constants within
    // their owning module's transitive imports before returning.
    if summary.modules > 1 && !summary.has_non_ancestor_extra_theorems {
        if let (Some(origins), Some(anc)) =
            (decl_origin_by_name.as_deref(), module_ancestors.as_ref())
        {
            let n = summary.modules;
            let mut decls_by_owner: Vec<Vec<usize>> = vec![Vec::new(); n];
            let mut missing_owner = false;
            for (idx, decl) in arena.decls.iter().enumerate() {
                if let Some(&owner) = origins.get(&decl.name()) {
                    if owner < n {
                        decls_by_owner[owner].push(idx);
                    } else {
                        missing_owner = true;
                        break;
                    }
                } else {
                    missing_owner = true;
                    break;
                }
                if let Some(extra_mods) = decl_extra_owners.get(&decl.name()) {
                    for &em in extra_mods {
                        if em < n {
                            decls_by_owner[em].push(idx);
                        } else {
                            missing_owner = true;
                            break;
                        }
                    }
                    if missing_owner {
                        break;
                    }
                }
            }
            if missing_owner {
                summary.has_non_ancestor_extra_theorems = true;
            } else {
                let prims = crate::parse::reexport::ImplicitPrimNames::from_arena(&arena);
                let mut visited = crate::parse::reexport::SparseExprVisited::default();
                'owner_loop: for (owner_mod, slots) in decls_by_owner.iter().enumerate() {
                    if slots.is_empty() {
                        continue;
                    }
                    visited.clear();
                    for &slot in slots {
                        if !crate::parse::reexport::decl_refs_within_ancestors_with_visited(
                            &arena,
                            &prims,
                            &arena.decls[slot],
                            origins,
                            &decl_extra_owners,
                            anc,
                            owner_mod,
                            &mut visited,
                        ) {
                            summary.has_non_ancestor_extra_theorems = true;
                            break 'owner_loop;
                        }
                    }
                }
            }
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
                &mut persist.exprs,
                &mut persist.expr_wide,
                &mut persist.cold_binders,
                &mut persist.cold_bignats,
                &mut persist.cold_strings,
                &mut persist.cold_bytes,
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
                &mut tail.exprs,
                &mut tail.expr_wide,
                &mut tail.cold_binders,
                &mut tail.cold_bignats,
                &mut tail.cold_strings,
                &mut tail.cold_bytes,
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

    #[test]
    fn issue310_lazy_chunk_builder_dedup_proof_promotion_and_order_tracking() {
        let mut scratch = LazySplitScratch::default();
        let mut builder = LazyChunkBuilder::new();

        // Module 0: defines `P : Prop` and `t0 : Ext -> P := proof_only` (`proof_only` is
        // proof-exclusive in Module 0, while `Ext` is an external persistent ref).
        let mut m0 = GlobalArena::new_uninterned();
        let prop0 = m0.push_uninterned_sort(LevelId::ZERO);
        let n_p0 = m0.intern_name_str(NameId::ANONYMOUS, "P");
        let n_ext0 = m0.intern_name_str(NameId::ANONYMOUS, "Ext");
        let n_t0 = m0.intern_name_str(NameId::ANONYMOUS, "t0");
        let n_po0 = m0.intern_name_str(NameId::ANONYMOUS, "proof_only");
        let e_p0 = m0.push_uninterned_const(n_p0, &[]);
        let e_ext0 = m0.push_uninterned_const(n_ext0, &[]);
        let e_t0_ty = m0.push_uninterned_app(e_ext0, e_p0);
        let e_po0 = m0.push_uninterned_const(n_po0, &[]);
        m0.push_decl(Decl::Axiom {
            name: n_p0,
            level_params: Box::default(),
            ty: prop0,
            is_unsafe: false,
        });
        m0.push_decl(Decl::Theorem {
            name: n_t0,
            level_params: Box::default(),
            ty: e_t0_ty,
            val: e_po0,
            all: Box::new([n_t0]),
        });
        builder.push_module(m0, &mut scratch, true).unwrap();

        // Module 1: promotes `proof_only` to a persistent declaration and references `P` from
        // Module 0 (which must NOT be recorded in `external_persist_refs`).
        let mut m1 = GlobalArena::new_uninterned();
        let n_p1 = m1.intern_name_str(NameId::ANONYMOUS, "P");
        let n_po1 = m1.intern_name_str(NameId::ANONYMOUS, "proof_only");
        let e_p1 = m1.push_uninterned_const(n_p1, &[]);
        m1.push_decl(Decl::Axiom {
            name: n_po1,
            level_params: Box::default(),
            ty: e_p1,
            is_unsafe: false,
        });
        builder.push_module(m1, &mut scratch, true).unwrap();

        let chunk = builder.finish().unwrap();
        assert!(!chunk.needs_wave_topo);

        // Stage into a target arena that already declares `Ext` -> fast path skips wave topo-sort!
        let mut dst = GlobalArena::new_uninterned();
        let dst_prop = dst.push_uninterned_sort(LevelId::ZERO);
        let dst_ext = dst.intern_name_str(NameId::ANONYMOUS, "Ext");
        dst.push_decl(Decl::Axiom {
            name: dst_ext,
            level_params: Box::default(),
            ty: dst_prop,
            is_unsafe: false,
        });

        let verified = VerifiedTheoremAll::default();
        let mut shards = vec![chunk];
        let staged = stage_wave_persistent(&mut shards, &mut dst, &verified, None, None).unwrap();
        assert!(!staged.has_merge_dups);
        assert!(!staged.needs_wave_topo);
        assert_eq!(staged.pending_proofs.len(), 1);
        assert!(dst.lookup_name_path(&["proof_only"]).is_some());

        let ckpt = dst.checkpoint();
        let mut undo = Vec::new();
        let mut mat = Vec::new();
        let mut extra = Vec::new();
        let mut extra_origins = Vec::new();
        let mut non_anc = false;
        materialize_wave_proofs(
            staged.pending_proofs,
            &mut shards,
            &mut dst,
            &verified,
            1,
            &mut undo,
            Some(&mut mat),
            None,
            &mut extra,
            None,
            None,
            None,
            &mut extra_origins,
            &mut non_anc,
        )
        .unwrap();
        assert_eq!(mat.len(), 1);
        let Decl::Theorem { val, .. } = dst.decls[mat[0]] else {
            panic!("expected materialized theorem");
        };
        let val_hot = dst.get_expr(val);
        assert_eq!(val_hot.tag, ExprTag::Const);
        assert_eq!(
            NameId(val_hot.a),
            dst.lookup_name_path(&["proof_only"]).unwrap()
        );

        for u in undo {
            dst.decls[u.slot] = u.stub_decl;
        }
        dst.rollback(ckpt);
        // `proof_only` remains persistent after rollback because Module 1 declared it persistently.
        assert!(dst.lookup_name_path(&["proof_only"]).is_some());
    }

    #[test]
    fn issue310_lazy_chunk_builder_backward_intra_chunk_ref_triggers_wave_topo_fallback() {
        let mut scratch = LazySplitScratch::default();
        let mut builder = LazyChunkBuilder::new();

        // Module 0 references `LaterDef` (defined only in Module 1 of the SAME chunk).
        let mut m0 = GlobalArena::new_uninterned();
        let n_early = m0.intern_name_str(NameId::ANONYMOUS, "Early");
        let n_later0 = m0.intern_name_str(NameId::ANONYMOUS, "LaterDef");
        let e_later = m0.push_uninterned_const(n_later0, &[]);
        m0.push_decl(Decl::Axiom {
            name: n_early,
            level_params: Box::default(),
            ty: e_later,
            is_unsafe: false,
        });
        builder.push_module(m0, &mut scratch, true).unwrap();

        let mut m1 = GlobalArena::new_uninterned();
        let prop = m1.push_uninterned_sort(LevelId::ZERO);
        let n_later1 = m1.intern_name_str(NameId::ANONYMOUS, "LaterDef");
        m1.push_decl(Decl::Axiom {
            name: n_later1,
            level_params: Box::default(),
            ty: prop,
            is_unsafe: false,
        });
        builder.push_module(m1, &mut scratch, true).unwrap();

        let chunk = builder.finish().unwrap();
        let mut dst = GlobalArena::new_uninterned();
        let verified = VerifiedTheoremAll::default();
        let mut shards = vec![chunk];
        let staged = stage_wave_persistent(&mut shards, &mut dst, &verified, None, None).unwrap();
        assert!(
            staged.needs_wave_topo,
            "backward intra-chunk reference must force wave-level topo_sort_arena_range"
        );

        // Well-known literal type definition (`Nat`) must also force wave topo-sort.
        let mut nat_builder = LazyChunkBuilder::new();
        let mut m_nat = GlobalArena::new_uninterned();
        let s0 = m_nat.push_uninterned_sort(LevelId::ZERO);
        let n_nat = m_nat.intern_name_str(NameId::ANONYMOUS, "Nat");
        m_nat.push_decl(Decl::Axiom {
            name: n_nat,
            level_params: Box::default(),
            ty: s0,
            is_unsafe: false,
        });
        nat_builder.push_module(m_nat, &mut scratch, true).unwrap();
        assert!(nat_builder.finish().unwrap().needs_wave_topo);
    }

    #[test]
    fn issue310_reserve_vec_smooth_stays_below_rollback_shrink_ceiling() {
        const SLACK: usize = 65_536;
        let mut v: Vec<u32> = Vec::new();
        let mut reallocs = 0usize;
        for _wave in 0..40 {
            let p_extra = 120_000usize;
            let t_extra = 180_000usize;
            let cap_before = v.capacity();
            reserve_vec_phase_a(&mut v, p_extra, t_extra, SLACK);
            if v.capacity() != cap_before {
                reallocs += 1;
            }
            v.resize(v.len() + p_extra, 0);
            let base = v.len();
            let cap_mid = v.capacity();
            reserve_vec_smooth(&mut v, t_extra, base, SLACK);
            if v.capacity() != cap_mid {
                reallocs += 1;
            }
            v.resize(base + t_extra, 1);
            // Simulate `GlobalArena::rollback` shrink threshold (`1.5 * base + SLACK`).
            v.truncate(base);
            let rollback_ceiling = base + base / 2 + SLACK;
            if base + t_extra <= rollback_ceiling {
                assert!(
                    v.capacity() <= rollback_ceiling,
                    "normal wave cap {} exceeded rollback ceiling {}",
                    v.capacity(),
                    rollback_ceiling
                );
            }
        }
        assert!(
            reallocs < 20,
            "expected O(log N) reallocations across 40 waves, got {reallocs}"
        );
    }
}
