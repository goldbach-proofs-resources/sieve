//! Single-read public module loading with parallel typed decoding and ordered interning.
use super::{
    discover::{
        check_prop_cheap, clamp_loader_threads, context, merge_reexports_range, metadata,
        open_regular_contained_file, read_exact_file, DeferredPropCheck, LoadOptions,
        LoadedInputDigest, Metadata, ModuleClosureSummary, OleanSearchPath, PropCheck,
        ResolveCache,
    },
    load_olean_into_arena_with_scratch,
    private::{inspect_module_metadata_with_sidecars, FileIdentity},
    remap::RemapBuf,
    DecodeScratch,
};
use crate::parse::reexport::{ExtraTheoremOrigin, ModuleAncestors};
use crate::{arena::intern::GlobalArena, types::*};
use rustc_hash::{FxHashMap, FxHashSet};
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
    pub(super) meta: Metadata,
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
                let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
                s.in_flight = s.in_flight.saturating_sub(1);
                drop(s);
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
            let mut s = state.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(n) = s.queue.pop_front() {
                    s.in_flight += 1;
                    break n;
                }
                if s.in_flight == 0 {
                    return;
                }
                s = cv.wait(s).unwrap_or_else(|e| e.into_inner());
            }
        };
        let mut guard = InFlightGuard {
            state: &state,
            cv: &cv,
            active: true,
        };
        let file = read(&name);
        {
            let mut s = state.lock().unwrap_or_else(|e| e.into_inner());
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
    let mut worker_panicked = false;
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
            if peer.join().is_err() {
                worker_panicked = true;
            }
        }
    });
    let mut out_files = state.into_inner().unwrap_or_else(|e| e.into_inner()).files;
    if worker_panicked {
        for entry in entries {
            out_files.insert(
                entry.as_ref().to_string(),
                Err(KernelError::new(
                    "olean_internal",
                    "olean discovery worker thread panicked",
                )),
            );
        }
    }
    out_files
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
    let mut v5_mode: Option<(&str, u8)> = None;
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
                let cur_fv = meta.toolchain.format_version();
                let (first_fv_name, expected_fv) = *v5_mode.get_or_insert((n, cur_fv));
                if (expected_fv >= 5) != (cur_fv >= 5) {
                    return Err(KernelError::new(
                        "olean_format_version_mismatch",
                        format!(
                            "cannot mix .olean v5 (v3.2.0) and pre-v5 modules: {first_fv_name} (v{expected_fv}) and {n} (v{cur_fv})"
                        ),
                    ));
                }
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

pub(super) struct DecodedShard {
    pub(super) arena: GlobalArena,
    pub(super) bytes: u64,
    pub(super) constants: usize,
    pub(super) upgrades: usize,
    pub(super) has_private: bool,
    pub(super) demoted_theorems: Vec<NameId>,
}

pub(super) struct MergedClosure {
    pub(super) arena: GlobalArena,
    pub(super) total_bytes: u64,
    pub(super) constants: usize,
    pub(super) upgrades: usize,
    pub(super) cross_module_upgrades: usize,
    pub(super) private_files: usize,
    pub(super) decl_origins: Vec<(u32, usize)>,
    pub(super) decl_extra_owners: FxHashMap<NameId, Vec<usize>>,
    pub(super) demoted_theorems: FxHashSet<NameId>,
    pub(super) dirty_decl_names: FxHashSet<NameId>,
    pub(super) extra_theorem_origins: Vec<ExtraTheoremOrigin>,
    pub(super) needs_full_cached_theorems: bool,
    pub(super) has_cross_module_axiom_collision: bool,
    pub(super) has_non_ancestor_extra_theorems: bool,
}

struct RangeArena {
    arena: GlobalArena,
    first_module: usize,
    decl_origins: Vec<(u32, usize)>,
    decl_extra_owners: FxHashMap<NameId, Vec<usize>>,
    deferred_prop_checks: Vec<DeferredPropCheck>,
    upgraded_from_axiom: Vec<DeferredPropCheck>,
    decl_is_demoted: Vec<bool>,
    dirty_decl_names: FxHashSet<NameId>,
    extra_theorem_origins: Vec<ExtraTheoremOrigin>,
    common_cached_witness: Option<Vec<u64>>,
    needs_full_cached_theorems: bool,
    has_cross_module_axiom_collision: bool,
    has_non_ancestor_extra_theorems: bool,
    bytes: u64,
    constants: usize,
    upgrades: usize,
    cross_module_upgrades: usize,
    private_files: usize,
}

impl RangeArena {
    fn from_single(module: usize, shard: DecodedShard, is_dirty: Option<&[bool]>) -> Self {
        let decl_origins = if shard.arena.num_decls() > 0 {
            vec![(0, module)]
        } else {
            Vec::new()
        };
        let decl_is_demoted = if shard.demoted_theorems.is_empty() {
            vec![false; shard.arena.decls.len()]
        } else {
            let demoted_set: FxHashSet<NameId> = shard.demoted_theorems.into_iter().collect();
            shard
                .arena
                .decls
                .iter()
                .map(|d| {
                    matches!(
                        d,
                        Decl::Axiom {
                            is_unsafe: false,
                            ..
                        }
                    ) && demoted_set.contains(&d.name())
                })
                .collect()
        };
        let extra_theorem_origins = vec![
            ExtraTheoremOrigin {
                read_mod: module,
                first_mod: module,
                is_ancestor: true,
            };
            shard.arena.extra_theorems.len()
        ];
        let dirty_decl_names =
            if is_dirty.is_some_and(|flags| flags.get(module).copied().unwrap_or(true)) {
                let mut set = FxHashSet::with_capacity_and_hasher(
                    shard.arena.decls.len() + shard.arena.extra_theorems.len(),
                    Default::default(),
                );
                for d in &shard.arena.decls {
                    set.insert(d.name());
                }
                for d in &shard.arena.extra_theorems {
                    set.insert(d.name());
                }
                set
            } else {
                FxHashSet::default()
            };
        Self {
            arena: shard.arena,
            first_module: module,
            decl_origins,
            decl_extra_owners: FxHashMap::default(),
            deferred_prop_checks: Vec::new(),
            upgraded_from_axiom: Vec::new(),
            decl_is_demoted,
            dirty_decl_names,
            extra_theorem_origins,
            common_cached_witness: None,
            needs_full_cached_theorems: false,
            has_cross_module_axiom_collision: false,
            has_non_ancestor_extra_theorems: false,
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
            decl_extra_owners: FxHashMap::default(),
            deferred_prop_checks: Vec::new(),
            upgraded_from_axiom: Vec::new(),
            decl_is_demoted: Vec::new(),
            dirty_decl_names: FxHashSet::default(),
            extra_theorem_origins: Vec::new(),
            common_cached_witness: None,
            needs_full_cached_theorems: false,
            has_cross_module_axiom_collision: false,
            has_non_ancestor_extra_theorems: false,
            bytes: 0,
            constants: 0,
            upgrades: 0,
            cross_module_upgrades: 0,
            private_files: 0,
        }
    }

    fn demoted_name_set(&self) -> FxHashSet<NameId> {
        let mut set = FxHashSet::default();
        for (i, &is_dem) in self.decl_is_demoted.iter().enumerate() {
            if is_dem {
                set.insert(self.arena.decls[i].name());
            }
        }
        set
    }

    fn merge_range(
        &mut self,
        dst_is_global_prefix: bool,
        mut src: RangeArena,
        buf: &mut RemapBuf,
        is_dirty: Option<&[bool]>,
        module_ancestors: Option<&ModuleAncestors>,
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
        self.needs_full_cached_theorems |= src.needs_full_cached_theorems;
        self.has_cross_module_axiom_collision |= src.has_cross_module_axiom_collision;
        self.has_non_ancestor_extra_theorems |= src.has_non_ancestor_extra_theorems;
        if let Some(src_witness) = src.common_cached_witness {
            match &mut self.common_cached_witness {
                None => {
                    self.common_cached_witness = Some(src_witness);
                }
                Some(dst_witness) => {
                    if dst_witness.len() != src_witness.len() {
                        dst_witness.clear();
                        self.needs_full_cached_theorems = true;
                    } else {
                        let mut any = false;
                        for (d, &s) in dst_witness.iter_mut().zip(src_witness.iter()) {
                            *d &= s;
                            any |= *d != 0;
                        }
                        if !any {
                            self.needs_full_cached_theorems = true;
                        }
                    }
                }
            }
        }

        if src.arena.num_names() == 1
            && src.arena.num_levels() == 1
            && src.arena.num_exprs() == 0
            && src.arena.num_decls() == 0
        {
            return Ok(());
        }

        let remapped = buf
            .remap_into(&mut self.arena, src.arena)
            .map_err(|e| (src.first_module, e))?;
        let start = remapped.start;
        let first_block = remapped.first_block;
        buf.remap_checks(&mut src.deferred_prop_checks);
        buf.remap_checks(&mut src.upgraded_from_axiom);
        self.decl_is_demoted.extend_from_slice(&src.decl_is_demoted);
        self.extra_theorem_origins
            .extend_from_slice(&src.extra_theorem_origins);
        if !src.dirty_decl_names.is_empty() {
            self.dirty_decl_names.reserve(src.dirty_decl_names.len());
            for n in src.dirty_decl_names {
                self.dirty_decl_names.insert(buf.name(n));
            }
        }
        if !src.decl_extra_owners.is_empty() {
            for (n, mods) in src.decl_extra_owners {
                let dst = self.decl_extra_owners.entry(buf.name(n)).or_default();
                for m in mods {
                    if !dst.contains(&m) {
                        dst.push(m);
                    }
                }
            }
        }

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

        if !remapped.has_duplicates {
            self.decl_origins.reserve(src.decl_origins.len());
            for &(off, module) in &src.decl_origins {
                self.decl_origins.push((off + start as u32, module));
            }
        } else {
            match merge_reexports_range(
                &mut self.arena,
                start,
                first_block,
                dst_is_global_prefix,
                &mut self.decl_origins,
                &src.decl_origins,
                &mut self.deferred_prop_checks,
                &mut self.upgraded_from_axiom,
                &mut self.decl_is_demoted,
                &mut self.extra_theorem_origins,
                &mut self.decl_extra_owners,
                is_dirty,
                module_ancestors,
                &mut self.common_cached_witness,
                &mut self.needs_full_cached_theorems,
                &mut self.has_cross_module_axiom_collision,
                &mut self.has_non_ancestor_extra_theorems,
            ) {
                Ok(upgrades) => {
                    self.cross_module_upgrades += upgrades;
                }
                Err((m, e)) => {
                    record_err(&mut earliest_err, m, e);
                }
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

#[allow(clippy::too_many_arguments)]
fn build_chunk<J>(
    first_module: usize,
    jobs: Vec<J>,
    is_global_prefix: bool,
    is_dirty: Option<&[bool]>,
    module_ancestors: Option<&ModuleAncestors>,
    decode: &(impl Fn(usize, J, &mut DecodeScratch) -> Result<DecodedShard> + Sync),
    buf: &mut RemapBuf,
    scratch: &mut DecodeScratch,
) -> std::result::Result<RangeArena, (usize, KernelError)> {
    let mut iter = jobs.into_iter().enumerate();
    let Some((_, first_job)) = iter.next() else {
        return Err((
            first_module,
            KernelError::new("olean_internal", "empty decode chunk"),
        ));
    };
    let first = decode(first_module, first_job, scratch).map_err(|e| (first_module, e))?;
    let mut range = RangeArena::from_single(first_module, first, is_dirty);
    for (offset, job) in iter {
        let mod_idx = first_module + offset;
        let shard = decode(mod_idx, job, scratch).map_err(|e| (mod_idx, e))?;
        range.merge_range(
            is_global_prefix,
            RangeArena::from_single(mod_idx, shard, is_dirty),
            buf,
            is_dirty,
            module_ancestors,
        )?;
    }
    Ok(range)
}

pub(super) fn load_and_merge_ranges<J: Send>(
    load_order: &[String],
    jobs: Vec<J>,
    threads: usize,
    weight: impl Fn(&J) -> usize,
    decode: impl Fn(usize, J, &mut DecodeScratch) -> Result<DecodedShard> + Sync,
    final_capacity: impl Fn(bool) -> (usize, usize, usize, usize),
) -> Result<MergedClosure> {
    load_and_merge_ranges_with_dirty(
        load_order,
        jobs,
        threads,
        None,
        None,
        weight,
        decode,
        final_capacity,
    )
}

/// Decode and associatively merge modules in contiguous topological sub-ranges.
///
/// Workers decode and locally reduce contiguous chunks within a bounded memory window
/// while also performing bounded adjacent-pair tree reductions on waiting chunks;
/// the merger thread absorbs completed ranges into one pre-sized `GlobalArena` in exact
/// topological order and drops each consumed range immediately to keep peak RSS low.
#[allow(clippy::too_many_arguments)]
pub(super) fn load_and_merge_ranges_with_dirty<J: Send>(
    load_order: &[String],
    jobs: Vec<J>,
    threads: usize,
    is_dirty: Option<&[bool]>,
    module_ancestors: Option<&ModuleAncestors>,
    weight: impl Fn(&J) -> usize,
    decode: impl Fn(usize, J, &mut DecodeScratch) -> Result<DecodedShard> + Sync,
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
            decl_origins: Vec::new(),
            decl_extra_owners: FxHashMap::default(),
            demoted_theorems: FxHashSet::default(),
            dirty_decl_names: FxHashSet::default(),
            extra_theorem_origins: Vec::new(),
            needs_full_cached_theorems: false,
            has_cross_module_axiom_collision: false,
            has_non_ancestor_extra_theorems: false,
        });
    }
    if n == 1 {
        let mut scratch = DecodeScratch::default();
        let Some(job) = jobs.into_iter().next() else {
            return Err(KernelError::new("olean_internal", "missing single job"));
        };
        let shard = decode(0, job, &mut scratch).map_err(|e| context(&load_order[0], e))?;
        let single = RangeArena::from_single(0, shard, is_dirty);
        let demoted_theorems = single.demoted_name_set();
        return Ok(MergedClosure {
            arena: single.arena,
            total_bytes: single.bytes,
            constants: single.constants,
            upgrades: single.upgrades,
            cross_module_upgrades: 0,
            private_files: single.private_files,
            decl_origins: single.decl_origins,
            decl_extra_owners: single.decl_extra_owners,
            demoted_theorems,
            dirty_decl_names: single.dirty_decl_names,
            extra_theorem_origins: single.extra_theorem_origins,
            needs_full_cached_theorems: false,
            has_cross_module_axiom_collision: false,
            has_non_ancestor_extra_theorems: false,
        });
    }
    if threads <= 1 {
        let mut buf = RemapBuf::new();
        let mut scratch = DecodeScratch::default();
        let mut iter = jobs.into_iter().enumerate();
        let Some((_, first_job)) = iter.next() else {
            return Err(KernelError::new("olean_internal", "missing first job"));
        };
        let first = decode(0, first_job, &mut scratch).map_err(|e| context(&load_order[0], e))?;
        let mut acc = RangeArena::with_capacity(0, final_capacity(first.has_private));
        acc.merge_range(
            true,
            RangeArena::from_single(0, first, is_dirty),
            &mut buf,
            is_dirty,
            module_ancestors,
        )
        .map_err(|(m, e)| context(&load_order[m], e))?;
        for (idx, job) in iter {
            let shard = decode(idx, job, &mut scratch).map_err(|e| context(&load_order[idx], e))?;
            acc.merge_range(
                true,
                RangeArena::from_single(idx, shard, is_dirty),
                &mut buf,
                is_dirty,
                module_ancestors,
            )
            .map_err(|(m, e)| context(&load_order[m], e))?;
        }
        let demoted_theorems = acc.demoted_name_set();
        return Ok(MergedClosure {
            arena: acc.arena,
            total_bytes: acc.bytes,
            constants: acc.constants,
            upgrades: acc.upgrades,
            cross_module_upgrades: acc.cross_module_upgrades,
            private_files: acc.private_files,
            decl_origins: acc.decl_origins,
            decl_extra_owners: acc.decl_extra_owners,
            demoted_theorems,
            dirty_decl_names: acc.dirty_decl_names,
            extra_theorem_origins: acc.extra_theorem_origins,
            needs_full_cached_theorems: acc.needs_full_cached_theorems,
            has_cross_module_axiom_collision: acc.has_cross_module_axiom_collision,
            has_non_ancestor_extra_theorems: acc.has_non_ancestor_extra_theorems,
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
        let mut p = pool.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if p.aborted || p.next_merge >= num_chunks {
                return None;
            }
            if p.next_decode < p.earliest_err_chunk
                && p.next_decode < p.next_merge.saturating_add(window)
            {
                let chunk_idx = p.next_decode;
                p.next_decode += 1;
                let Some((first_module, chunk_jobs)) = p.chunks[chunk_idx].take() else {
                    p.aborted = true;
                    cv.notify_all();
                    return None;
                };
                p.active_workers += 1;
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
            p = cv.wait(p).unwrap_or_else(|e| e.into_inner());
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
        let mut p = pool.lock().unwrap_or_else(|e| e.into_inner());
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

    let run_task = |task: WorkerTask<J>, buf: &mut RemapBuf, scratch: &mut DecodeScratch| {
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
                let res = build_chunk(
                    first_module,
                    jobs,
                    chunk_idx == 0,
                    is_dirty,
                    module_ancestors,
                    &decode,
                    buf,
                    scratch,
                )
                .map(Box::new);
                finish_task(chunk_idx, chunk_idx + 1, res, &mut task_guard);
            }
            WorkerTask::Reduce {
                left_idx,
                end_idx,
                mut left,
                right,
            } => {
                let res = left
                    .merge_range(false, *right, buf, is_dirty, module_ancestors)
                    .map(|()| left);
                finish_task(left_idx, end_idx, res, &mut task_guard);
            }
        }
    };

    let workers = (threads - 1).min(num_chunks);
    let mut main_buf = RemapBuf::new();
    let mut main_scratch = DecodeScratch::default();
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
                let mut scratch = DecodeScratch::default();
                while let Some(task) = take_work(true, true) {
                    run_task(task, &mut buf, &mut scratch);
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
                    let mut p = pool.lock().unwrap_or_else(|e| e.into_inner());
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
                                p = cv.wait(p).unwrap_or_else(|e| e.into_inner());
                            }
                        }
                    }
                };
                match next {
                    Next::Done => break,
                    Next::Aborted => {
                        return Err(KernelError::new(
                            "olean_internal",
                            "olean merge aborted before merging all chunks",
                        ));
                    }
                    Next::Failed(mod_idx, err) => return Err(context(&load_order[mod_idx], err)),
                    Next::Steal => {
                        if let Some(task) = take_work(false, false) {
                            run_task(task, &mut main_buf, &mut main_scratch);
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
                        if let Err((mod_idx, err)) =
                            acc.merge_range(true, *range, &mut main_buf, is_dirty, module_ancestors)
                        {
                            let mut p = pool.lock().unwrap_or_else(|e| e.into_inner());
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
            let mut p = pool.lock().unwrap_or_else(|e| e.into_inner());
            p.aborted = true;
            cv.notify_all();
        }
        let mut worker_panicked = false;
        for h in handles {
            if h.join().is_err() {
                worker_panicked = true;
            }
        }
        merge_result?;
        if worker_panicked {
            return Err(KernelError::new(
                "olean_internal",
                "olean merge worker thread panicked",
            ));
        }
        let merged_chunks = pool.lock().unwrap_or_else(|e| e.into_inner()).next_merge;
        if merged_chunks < num_chunks {
            return Err(KernelError::new(
                "olean_internal",
                format!("olean merge completed only {merged_chunks} of {num_chunks} chunks"),
            ));
        }
        Ok(())
    })?;

    let Some(acc) = final_acc else {
        return Err(KernelError::new(
            "olean_internal",
            "olean merge completed without producing closure arena",
        ));
    };
    let demoted_theorems = acc.demoted_name_set();
    Ok(MergedClosure {
        arena: acc.arena,
        total_bytes: acc.bytes,
        constants: acc.constants,
        upgrades: acc.upgrades,
        cross_module_upgrades: acc.cross_module_upgrades,
        private_files: acc.private_files,
        decl_origins: acc.decl_origins,
        decl_extra_owners: acc.decl_extra_owners,
        demoted_theorems,
        dirty_decl_names: acc.dirty_decl_names,
        extra_theorem_origins: acc.extra_theorem_origins,
        needs_full_cached_theorems: acc.needs_full_cached_theorems,
        has_cross_module_axiom_collision: acc.has_cross_module_axiom_collision,
        has_non_ancestor_extra_theorems: acc.has_non_ancestor_extra_theorems,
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

/// Stream-discover the public `.olean` import DAG using header-only reads (zero full-file
/// buffering during discovery), then decode each module on demand with strict `FileIdentity` +
/// metadata TOCTOU verification and optional SHA-256 digest collection.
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

    struct PublicDiscovered {
        path: std::path::PathBuf,
        canonical_root: std::path::PathBuf,
        public_bytes: u64,
        public_id: Option<FileIdentity>,
        meta: Metadata,
    }

    let mut discovered = discover_generic(
        entries,
        threads,
        |n| {
            let (path, meta, sidecar) = inspect_module_metadata_with_sidecars(&cache, n, false)?;
            Ok(PublicDiscovered {
                path,
                canonical_root: sidecar.canonical_root,
                public_bytes: sidecar.public_bytes,
                public_id: sidecar.public_id,
                meta,
            })
        },
        |d| &d.meta.imports,
    );
    let load_order =
        postorder_generic(&discovered, entries, options.strict_toolchain, |d| &d.meta)?;
    let loading = Instant::now();
    let mut public_bytes = 0usize;
    let mut jobs = Vec::with_capacity(load_order.len());
    for name in &load_order {
        let Some(item_res) = discovered.remove(name) else {
            return Err(KernelError::new(
                "olean_internal",
                format!("discovered module missing during load: {name}"),
            ));
        };
        let item = item_res?;
        public_bytes =
            public_bytes.saturating_add(usize::try_from(item.public_bytes).unwrap_or(usize::MAX));
        jobs.push(item);
    }
    drop(discovered);
    let digest_sink = digests
        .as_ref()
        .map(|_| Mutex::new(Vec::<LoadedInputDigest>::with_capacity(load_order.len())));
    let merged_res = load_and_merge_ranges(
        &load_order,
        jobs,
        threads,
        |job| {
            usize::try_from(job.public_bytes)
                .unwrap_or(usize::MAX)
                .max(4096)
        },
        |idx, job, scratch| {
            let (resolved, pub_file, pub_len) =
                open_regular_contained_file(&job.path, &job.canonical_root, &job.path).map_err(
                    |_| {
                        KernelError::new(
                            "olean_changed_since_discovery",
                            "public module path became unreadable or escaped root between discovery and decode",
                        )
                    },
                )?;
            let public_id = Some(FileIdentity::from_metadata(
                &pub_file
                    .metadata()
                    .map_err(|e| KernelError::new("olean_io", e.to_string()))?,
            ));
            if resolved != job.path || pub_len != job.public_bytes || public_id != job.public_id {
                return Err(KernelError::new(
                    "olean_changed_since_discovery",
                    "public module path, size, or file identity changed between discovery and decode",
                ));
            }
            let bytes = read_exact_file(pub_file, pub_len, "module")?;
            if bytes.len() as u64 != job.public_bytes {
                return Err(KernelError::new(
                    "olean_changed_since_discovery",
                    "public module size changed between discovery and decode",
                ));
            }
            let current =
                metadata(Cursor::new(bytes.as_slice()), bytes.len() as u64).map_err(|_| {
                    KernelError::new(
                        "olean_changed_since_discovery",
                        "public module header became invalid between discovery and decode",
                    )
                })?;
            if current.toolchain != job.meta.toolchain
                || current.imports != job.meta.imports
                || current.is_module != job.meta.is_module
                || current.import_flags != job.meta.import_flags
            {
                return Err(KernelError::new(
                    "olean_changed_since_discovery",
                    "public module metadata changed between discovery and decode",
                ));
            }
            let len = bytes.len() as u64;
            if let Some(sink) = digest_sink.as_ref() {
                let sha256 = crate::receipt::sha256_hex(&bytes);
                sink.lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(LoadedInputDigest {
                        module: load_order[idx].clone(),
                        kind: "olean",
                        ext: "olean",
                        bytes: len,
                        sha256,
                    });
            }
            let mut local = GlobalArena::new_uninterned();
            let stats = load_olean_into_arena_with_scratch(&bytes, &mut local, scratch)?;
            drop(bytes);
            Ok(DecodedShard {
                arena: local,
                bytes: len,
                constants: stats.constants,
                upgrades: 0,
                has_private: false,
                demoted_theorems: Vec::new(),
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
        out.extend(sink.into_inner().unwrap_or_else(|e| e.into_inner()));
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
            // Unified ExprStore transparently strips MData wrappers from child links so
            // `ProgramView` borrows `GlobalArena::exprs` zero-copy without MData hops.
            let body = dst.get_expr(ExprId(lam.b));
            let app = if body.tag == ExprTag::MData {
                dst.get_expr(ExprId(body.a))
            } else {
                body
            };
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
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::{mpsc, Arc};
        use std::time::Duration;

        let (tx, rx) = mpsc::channel();
        let panicked_on_worker = Arc::new(AtomicBool::new(false));
        let panicked_flag = Arc::clone(&panicked_on_worker);
        let handle = thread::spawn(move || {
            let main_tid = thread::current().id();
            let load_order: Vec<String> = (0..6).map(|i| format!("Mod{i}")).collect();
            let jobs: Vec<usize> = (0..6).collect();
            let res = load_and_merge_ranges(
                &load_order,
                jobs,
                3,
                |_| 4096,
                |idx, _job, _scratch| {
                    // Chunk 0 is never stolen by the merger thread while any worker exists
                    // (`cur == 0`), so panicking on `idx == 0` deterministically exercises
                    // worker-thread panic recovery instead of main-thread work stealing.
                    if idx == 0 {
                        assert_ne!(
                            thread::current().id(),
                            main_tid,
                            "chunk 0 must be decoded on a worker thread when workers are spawned"
                        );
                        panicked_flag.store(true, Ordering::Release);
                        panic!("simulated decode worker panic");
                    }
                    Ok(DecodedShard {
                        arena: GlobalArena::new_uninterned(),
                        bytes: 64,
                        constants: 0,
                        upgrades: 0,
                        has_private: false,
                        demoted_theorems: Vec::new(),
                    })
                },
                |_| (16, 16, 16, 16),
            );
            let _ = tx.send(res.err().map(|e| e.code));
        });

        match rx.recv_timeout(Duration::from_secs(3)) {
            Ok(err_code) => {
                handle.join().expect("wrapper thread joined");
                assert!(
                    panicked_on_worker.load(Ordering::Acquire),
                    "simulated panic must execute on a decode worker thread"
                );
                assert_eq!(
                    err_code,
                    Some("olean_internal"),
                    "worker panic must return clean olean_internal error instead of succeeding or aborting"
                );
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                panic!("load_and_merge_ranges deadlocked when a worker thread panicked");
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                let join_err = handle.join().err();
                panic!(
                    "load_and_merge_ranges wrapper thread panicked instead of returning olean_internal (join_err={join_err:?})"
                );
            }
        }
    }
}
