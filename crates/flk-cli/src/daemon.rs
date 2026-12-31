//! Persistent `--serve-kproof` JSONL daemon backend and parallel batch verification.

use std::collections::HashSet;
use std::fs::{self, File};
use std::io;
use std::path::{Component, Path, PathBuf};
use std::process;
use std::time::Instant;

use crate::builtins_audit::{verify_builtins, BuiltinsPinWatchlist};
use flk_frontend::axiom_audit::{collect_transitive_axioms_core, LazyAxiomTracker, PagedBitset};
use flk_frontend::daemon::{serve_stdio, CheckOutcome, CheckRequest, CheckResponse, DaemonBackend};
use flk_frontend::fs_safe::{
    open_regular_file_nofollow, open_regular_file_within_roots, read_open_regular_file_bounded,
};
use flk_frontend::parse::kproof::{
    decode_kproof_decls_detached_with_scratch, load_kproof_overlay_daemon_bytes_with_scratch,
    load_kproof_overlay_daemon_with_demoted_bytes_with_scratch, KProofParseScratch,
    DEFAULT_MAX_KPROOF_FILE_BYTES,
};
use flk_frontend::parse::olean_loader::{ModuleClosureSummary, ReexportMergeDelta};
use flk_frontend::receipt::{is_compiler_trust_axiom, is_standard_lean_axiom, VerificationTaint};
use flk_frontend::snapshot::{SNAPSHOT_FLAG_LAZY_ELIDED_PROOFS, SNAPSHOT_FLAG_PUBLIC_ONLY};
use flk_ir::arena::intern::{ArenaCheckpoint, GlobalArena, WellKnownNames};
use flk_ir::arena::names::NameRef;
use flk_ir::types::{Decl, ExprId, ExprTag, KernelError, KernelOutcome, NameId};
use flk_kernel::decl::{topo_sort_arena_range_with_upgrades, CheckConfig};
use flk_kernel::{CheckPolicy, V2Session};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::args::{build_search_path, effective_thread_count, CliArgs};
use crate::base_env::{
    load_olean_base, load_snapshot_base, loader_error_outcome, prepare_olean_arena_order,
};
use crate::exit_for_outcome;
use crate::report::{
    build_name_to_decls, disallowed_axioms_error, enforce_builtins_pin,
    is_compiler_trust_axiom_name, json_non_neg_f64, peak_rss_mib, unknown_decl_roots_error,
};
use crate::sandbox_linux;

/// Execute `work(local_state, idx)` over `0..count` across `workers` scoped threads (falling back
/// cleanly to serial execution when `workers <= 1` or thread spawn fails).
fn run_scoped_indexed<T, S, Init, Work>(
    name_prefix: &str,
    count: usize,
    workers: usize,
    init_state: Init,
    work: Work,
) -> Vec<(usize, T)>
where
    T: Send,
    Init: Fn() -> S + Sync,
    Work: Fn(&mut S, usize) -> T + Sync,
{
    if workers <= 1 || count <= 1 {
        let mut state = init_state();
        let mut out = Vec::with_capacity(count);
        for idx in 0..count {
            out.push((idx, work(&mut state, idx)));
        }
        return out;
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for worker_id in 0..workers {
            let next = &next;
            let init_state = &init_state;
            let work = &work;
            let spawned = std::thread::Builder::new()
                .name(format!("{name_prefix}-{worker_id}"))
                .spawn_scoped(scope, move || {
                    let mut state = init_state();
                    let mut local = Vec::new();
                    loop {
                        let idx = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if idx >= count {
                            break;
                        }
                        local.push((idx, work(&mut state, idx)));
                    }
                    local
                });
            match spawned {
                Ok(h) => handles.push(h),
                Err(_) => break,
            }
        }
        let mut merged = Vec::with_capacity(count);
        if handles.is_empty() {
            let mut state = init_state();
            for idx in 0..count {
                merged.push((idx, work(&mut state, idx)));
            }
        } else {
            for h in handles {
                if let Ok(part) = h.join() {
                    merged.extend(part);
                }
            }
        }
        merged
    })
}

pub(crate) fn names_need_formatted_fallback(
    names: &flk_ir::arena::names::CompactNames,
    mut nid: NameId,
) -> bool {
    if nid == NameId::ANONYMOUS {
        return true;
    }
    loop {
        match names.get(nid) {
            Some(NameRef::Anonymous) => return false,
            Some(NameRef::Num { .. }) | None => return true,
            Some(NameRef::Str { parent, s }) => {
                if s.is_empty() || s.contains('.') {
                    return true;
                }
                nid = parent;
            }
        }
    }
}

pub(crate) fn name_needs_formatted_fallback(arena: &GlobalArena, nid: NameId) -> bool {
    names_need_formatted_fallback(&arena.names, nid)
}

const SANITIZED_KPROOF_IO_ERROR: &str = "kproof_io: failed to access kproof file";

pub(crate) fn canonicalize_kproof_roots(raw_roots: &[String]) -> Result<Vec<PathBuf>, String> {
    let mut canonical = Vec::with_capacity(raw_roots.len());
    for raw in raw_roots {
        if raw.is_empty() || raw.trim().is_empty() || raw.as_bytes().contains(&0) {
            return Err("--kproof-root requires a non-empty directory path".to_string());
        }
        let canon = std::fs::canonicalize(Path::new(raw))
            .map_err(|e| format!("invalid --kproof-root {raw:?}: {e}"))?;
        let meta =
            std::fs::metadata(&canon).map_err(|e| format!("invalid --kproof-root {raw:?}: {e}"))?;
        if !meta.is_dir() {
            return Err(format!("--kproof-root is not a directory: {raw:?}"));
        }
        if !canonical.iter().any(|existing| existing == &canon) {
            canonical.push(canon);
        }
    }
    Ok(canonical)
}

#[cfg(windows)]
fn windows_prefixes_equal(a: std::path::Prefix<'_>, b: std::path::Prefix<'_>) -> bool {
    use std::path::Prefix;
    match (a, b) {
        (Prefix::Disk(x) | Prefix::VerbatimDisk(x), Prefix::Disk(y) | Prefix::VerbatimDisk(y)) => {
            x.eq_ignore_ascii_case(&y)
        }
        (
            Prefix::UNC(s1, sh1) | Prefix::VerbatimUNC(s1, sh1),
            Prefix::UNC(s2, sh2) | Prefix::VerbatimUNC(s2, sh2),
        ) => {
            s1.to_string_lossy()
                .eq_ignore_ascii_case(&s2.to_string_lossy())
                && sh1
                    .to_string_lossy()
                    .eq_ignore_ascii_case(&sh2.to_string_lossy())
        }
        _ => a == b,
    }
}

/// Check whether `canon_path` is strictly contained within `canon_root` (never equal to
/// `canon_root` itself and immune to sibling prefix collisions such as `/root_evil`).
/// Handles Windows `\\?\` verbatim disk/UNC prefixes returned by `std::fs::canonicalize`.
pub(crate) fn canonical_path_within_root(canon_path: &Path, canon_root: &Path) -> bool {
    #[cfg(windows)]
    {
        let mut p_it = canon_path.components();
        let mut r_it = canon_root.components();
        for r_comp in r_it.by_ref() {
            let Some(p_comp) = p_it.next() else {
                return false;
            };
            let matched = match (p_comp, r_comp) {
                (Component::Prefix(p1), Component::Prefix(p2)) => {
                    windows_prefixes_equal(p1.kind(), p2.kind())
                }
                _ => p_comp == r_comp,
            };
            if !matched {
                return false;
            }
        }
        p_it.next().is_some()
    }
    #[cfg(not(windows))]
    {
        canon_path.starts_with(canon_root) && canon_path != canon_root
    }
}

pub(crate) fn open_daemon_kproof_file(
    raw: &str,
    kproof_roots: &[PathBuf],
) -> Result<(PathBuf, File, fs::Metadata), &'static str> {
    if raw.is_empty() || raw.as_bytes().contains(&0) {
        return Err(SANITIZED_KPROOF_IO_ERROR);
    }
    let req_path = Path::new(raw);
    if kproof_roots.is_empty() {
        let (file, meta) = open_regular_file_nofollow(req_path, "kproof_io")
            .map_err(|_| SANITIZED_KPROOF_IO_ERROR)?;
        return Ok((req_path.to_path_buf(), file, meta));
    }

    let mut has_prefix_or_root = false;
    for comp in req_path.components() {
        match comp {
            Component::ParentDir => return Err(SANITIZED_KPROOF_IO_ERROR),
            Component::Prefix(_) | Component::RootDir => has_prefix_or_root = true,
            Component::CurDir | Component::Normal(_) => {}
        }
    }

    let in_any_root = |resolved: &Path| {
        kproof_roots
            .iter()
            .any(|root| canonical_path_within_root(resolved, root))
    };

    if req_path.is_absolute() {
        return open_regular_file_within_roots(req_path, in_any_root, "kproof_io")
            .map_err(|_| SANITIZED_KPROOF_IO_ERROR);
    }

    if has_prefix_or_root {
        return Err(SANITIZED_KPROOF_IO_ERROR);
    }

    for root in kproof_roots {
        let candidate = root.join(req_path);
        if let Ok(opened) = open_regular_file_within_roots(
            &candidate,
            |resolved| canonical_path_within_root(resolved, root),
            "kproof_io",
        ) {
            return Ok(opened);
        }
    }

    open_regular_file_within_roots(req_path, in_any_root, "kproof_io")
        .map_err(|_| SANITIZED_KPROOF_IO_ERROR)
}

pub(crate) fn clamp_daemon_request_threads(requested: Option<usize>, ceiling: usize) -> usize {
    let max_threads = ceiling.max(1);
    requested.unwrap_or(max_threads).clamp(1, max_threads)
}

fn wk_has_all_audit_names(wk: &WellKnownNames) -> bool {
    wk.nat.is_some()
        && wk.nat_zero.is_some()
        && wk.nat_succ.is_some()
        && wk.nat_beq.is_some()
        && wk.nat_ble.is_some()
        && wk.bool_.is_some()
        && wk.bool_true.is_some()
        && wk.bool_false.is_some()
        && wk.string.is_some()
        && wk.string_of_list.is_some()
        && wk.string_mk.is_some()
        && wk.list.is_some()
        && wk.list_nil.is_some()
        && wk.list_cons.is_some()
        && wk.char_.is_some()
        && wk.char_of_nat.is_some()
}

fn is_audit_well_known_name(arena: &GlobalArena, nid: NameId) -> bool {
    const AUDIT_WK_PATHS: &[&[&str]] = &[
        &["Nat"],
        &["Nat", "zero"],
        &["Nat", "succ"],
        &["Nat", "beq"],
        &["Nat", "ble"],
        &["Bool"],
        &["Bool", "true"],
        &["Bool", "false"],
        &["String"],
        &["String", "ofList"],
        &["String", "mk"],
        &["List"],
        &["List", "nil"],
        &["List", "cons"],
        &["Char"],
        &["Char", "ofNat"],
    ];
    AUDIT_WK_PATHS
        .iter()
        .any(|path| arena.lookup_name_path(path) == Some(nid))
}

/// Return `true` iff any `ty` or `val` inside `decls` references a constant/projection name
/// declared in `decls` itself (self-reference or intra-bundle dependency).
fn decls_have_internal_const_ref(arena: &GlobalArena, decls: &[Decl]) -> bool {
    if decls.is_empty() {
        return false;
    }
    let single_name = (decls.len() == 1).then(|| decls[0].name());
    let multi_names: Option<FxHashSet<NameId>> = if decls.len() > 1 {
        Some(decls.iter().map(Decl::name).collect())
    } else {
        None
    };
    let is_internal = |nid: NameId| -> bool {
        if let Some(s) = single_name {
            nid == s
        } else {
            multi_names.as_ref().is_some_and(|set| set.contains(&nid))
        }
    };

    let expr_len = arena.num_exprs();
    let mut stack: Vec<ExprId> = Vec::with_capacity(decls.len() * 2);
    let mut seen: FxHashSet<ExprId> = FxHashSet::default();
    for decl in decls {
        if let Decl::Theorem { ty, val, .. } = decl {
            if seen.insert(*ty) {
                stack.push(*ty);
            }
            if seen.insert(*val) {
                stack.push(*val);
            }
        }
    }
    while let Some(eid) = stack.pop() {
        if (eid.0 as usize) >= expr_len {
            continue;
        }
        let hot = arena.get_expr(eid);
        match hot.tag {
            ExprTag::Const => {
                if is_internal(NameId(hot.a)) {
                    return true;
                }
            }
            ExprTag::Proj => {
                if is_internal(NameId(hot.a)) {
                    return true;
                }
                let child = ExprId(hot.c);
                if seen.insert(child) {
                    stack.push(child);
                }
            }
            ExprTag::App | ExprTag::Lam | ExprTag::ForallE => {
                let a = ExprId(hot.a);
                let b = ExprId(hot.b);
                if seen.insert(a) {
                    stack.push(a);
                }
                if seen.insert(b) {
                    stack.push(b);
                }
            }
            ExprTag::LetE => {
                let a = ExprId(hot.a);
                let b = ExprId(hot.b);
                let c = ExprId(hot.c);
                if seen.insert(a) {
                    stack.push(a);
                }
                if seen.insert(b) {
                    stack.push(b);
                }
                if seen.insert(c) {
                    stack.push(c);
                }
            }
            ExprTag::MData => {
                let a = ExprId(hot.a);
                if seen.insert(a) {
                    stack.push(a);
                }
            }
            ExprTag::BVar
            | ExprTag::Sort
            | ExprTag::LitNat
            | ExprTag::LitStr
            | ExprTag::LitBytes
            | ExprTag::FVar => {}
        }
    }
    false
}

/// Immutable shared view of a daemon backend's verified base indexes and axiom policy,
/// safe to share across worker threads during parallel `check_batch` auditing.
struct DaemonAuditBase<'a> {
    arena: &'a GlobalArena,
    base_decls_len: usize,
    base_name_to_decls: &'a FxHashMap<NameId, Vec<usize>>,
    base_special_formatted_names: &'a FxHashMap<String, Vec<usize>>,
    base_extra_theorems_by_name: &'a FxHashMap<NameId, Vec<(ExprId, ExprId)>>,
    base_lazy_axioms: Option<&'a LazyAxiomTracker>,
    default_allowed_axioms: Option<&'a [String]>,
    default_allowed_set: Option<&'a HashSet<String>>,
    default_check_axioms_of: &'a [String],
    base_taint_reasons: &'a [String],
}

impl<'a> DaemonAuditBase<'a> {
    fn lookup_decls_by_name(
        &self,
        delta_name_to_decls: &FxHashMap<NameId, Vec<usize>>,
        name: NameId,
        out: &mut Vec<usize>,
    ) {
        if let Some(indices) = self.base_name_to_decls.get(&name) {
            out.extend_from_slice(indices);
        }
        if let Some(indices) = delta_name_to_decls.get(&name) {
            out.extend_from_slice(indices);
        }
    }

    fn resolve_daemon_roots(
        &self,
        delta_name_to_decls: &FxHashMap<NameId, Vec<usize>>,
        delta_special_formatted_names: &FxHashMap<String, Vec<usize>>,
        targets: &[String],
    ) -> (Vec<usize>, Vec<String>) {
        let mut roots = Vec::new();
        let mut missing = Vec::new();

        for target in targets {
            let before = roots.len();
            if !target.is_empty() && target != "[anonymous]" {
                let parts: Vec<&str> = target.split('.').collect();
                if let Some(nid) = self.arena.lookup_name_path(&parts) {
                    if self.arena.format_name(nid) == *target {
                        self.lookup_decls_by_name(delta_name_to_decls, nid, &mut roots);
                    }
                }
            }
            if let Some(entries) = self.base_special_formatted_names.get(target.as_str()) {
                roots.extend_from_slice(entries);
            }
            if let Some(entries) = delta_special_formatted_names.get(target.as_str()) {
                roots.extend_from_slice(entries);
            }
            if roots.len() == before {
                missing.push(target.clone());
            }
        }

        (roots, missing)
    }

    #[allow(clippy::too_many_arguments)]
    fn audit_axioms(
        &self,
        wk: &WellKnownNames,
        delta_decls_slice: &[Decl],
        extra_decls_for_core: &[Decl],
        kproof_root_names: &[NameId],
        req_allowed: Option<&[String]>,
        req_roots: Option<&[String]>,
        extra_theorems: &[Decl],
        outcome: &mut KernelOutcome,
        visited_decls: &mut PagedBitset,
        visited_exprs: &mut PagedBitset,
    ) -> (Vec<String>, Vec<String>, usize) {
        let base_decls = self.base_decls_len;
        let mut delta_name_to_decls: FxHashMap<NameId, Vec<usize>> = FxHashMap::default();
        let mut delta_special_formatted_names: FxHashMap<String, Vec<usize>> = FxHashMap::default();
        for (off, decl) in delta_decls_slice.iter().enumerate() {
            let nid = decl.name();
            delta_name_to_decls
                .entry(nid)
                .or_default()
                .push(base_decls + off);
            if name_needs_formatted_fallback(self.arena, nid) {
                delta_special_formatted_names
                    .entry(self.arena.format_name(nid))
                    .or_default()
                    .push(base_decls + off);
            }
        }

        let mut delta_extra_theorems_by_name: FxHashMap<NameId, Vec<(ExprId, ExprId)>> =
            FxHashMap::default();
        for extra in extra_theorems {
            if let Decl::Theorem { name, ty, val, .. } = extra {
                delta_extra_theorems_by_name
                    .entry(*name)
                    .or_default()
                    .push((*ty, *val));
            }
        }

        if matches!(req_roots, Some([])) {
            if matches!(outcome, KernelOutcome::Accepted) {
                *outcome = KernelOutcome::Rejected(KernelError::new(
                    "INVALID_AXIOM_ROOTS",
                    "empty roots array is not allowed in daemon audit request",
                ));
            }
            return (Vec::new(), Vec::new(), 0);
        }

        let mut kproof_roots = Vec::new();
        let mut seen_kproof_names = HashSet::with_capacity(kproof_root_names.len());
        for &nid in kproof_root_names {
            if seen_kproof_names.insert(nid) {
                self.lookup_decls_by_name(&delta_name_to_decls, nid, &mut kproof_roots);
            }
        }
        kproof_roots.sort_unstable();
        kproof_roots.dedup();

        let (mut roots, mut missing_roots, roots_cover_all_kproof) =
            if self.default_allowed_axioms.is_some() {
                let mut r = kproof_roots.clone();
                let mut m = Vec::new();
                if !self.default_check_axioms_of.is_empty() {
                    let (dr, dm) = self.resolve_daemon_roots(
                        &delta_name_to_decls,
                        &delta_special_formatted_names,
                        self.default_check_axioms_of,
                    );
                    r.extend(dr);
                    m.extend(dm);
                }
                if let Some(explicit) = req_roots {
                    let (er, em) = self.resolve_daemon_roots(
                        &delta_name_to_decls,
                        &delta_special_formatted_names,
                        explicit,
                    );
                    r.extend(er);
                    m.extend(em);
                }
                (r, m, true)
            } else if !self.default_check_axioms_of.is_empty() {
                let (mut r, mut m) = self.resolve_daemon_roots(
                    &delta_name_to_decls,
                    &delta_special_formatted_names,
                    self.default_check_axioms_of,
                );
                if let Some(explicit) = req_roots {
                    let (er, em) = self.resolve_daemon_roots(
                        &delta_name_to_decls,
                        &delta_special_formatted_names,
                        explicit,
                    );
                    r.extend(er);
                    m.extend(em);
                }
                (r, m, false)
            } else if let Some(explicit) = req_roots {
                let (r, m) = self.resolve_daemon_roots(
                    &delta_name_to_decls,
                    &delta_special_formatted_names,
                    explicit,
                );
                (r, m, false)
            } else {
                (kproof_roots.clone(), Vec::new(), true)
            };
        missing_roots.sort();
        missing_roots.dedup();
        roots.sort_unstable();
        roots.dedup();

        let mut total_touched_decls = 0usize;
        let run_collect = |root_slice: &[usize],
                           v_decls: &mut PagedBitset,
                           v_exprs: &mut PagedBitset|
         -> (Vec<String>, usize) {
            v_decls.clear_and_cap();
            v_exprs.clear_and_cap();
            let used = collect_transitive_axioms_core(
                self.arena,
                extra_decls_for_core,
                wk,
                root_slice,
                self.base_lazy_axioms,
                v_decls,
                v_exprs,
                |name, push| {
                    for map in [self.base_name_to_decls, &delta_name_to_decls] {
                        if let Some(indices) = map.get(&name) {
                            for &idx in indices {
                                push(idx);
                            }
                        }
                    }
                },
                |name, push| {
                    for map in [
                        self.base_extra_theorems_by_name,
                        &delta_extra_theorems_by_name,
                    ] {
                        if let Some(extras) = map.get(&name) {
                            for &(extra_ty, extra_val) in extras {
                                push(extra_ty, extra_val);
                            }
                        }
                    }
                },
            );
            (used, v_decls.len())
        };

        let (used_axioms, touched_main) = run_collect(&roots, visited_decls, visited_exprs);
        total_touched_decls += touched_main;

        // Server CLI `--allowed-axioms` is an un-widenable security ceiling: client requests may
        // only narrow (intersect) it, never add axioms outside the server whitelist.
        let disallowed_axioms = match (self.default_allowed_set, req_allowed) {
            (Some(server_set), Some(client)) => {
                let client_set: HashSet<&str> = client
                    .iter()
                    .map(String::as_str)
                    .filter(|ax| server_set.contains(*ax))
                    .collect();
                used_axioms
                    .iter()
                    .filter(|ax| !client_set.contains(ax.as_str()))
                    .cloned()
                    .collect()
            }
            (Some(server_set), None) => used_axioms
                .iter()
                .filter(|ax| !server_set.contains(ax.as_str()))
                .cloned()
                .collect(),
            (None, Some(client)) => {
                let client_set: HashSet<&str> = client.iter().map(String::as_str).collect();
                used_axioms
                    .iter()
                    .filter(|ax| !client_set.contains(ax.as_str()))
                    .cloned()
                    .collect()
            }
            (None, None) => Vec::new(),
        };

        if matches!(outcome, KernelOutcome::Accepted) {
            let roots_eq_kproof = roots == kproof_roots;
            let kproof_compiler_ax = if kproof_roots.is_empty() {
                None
            } else if roots_eq_kproof {
                used_axioms
                    .iter()
                    .find(|a| is_compiler_trust_axiom_name(a))
                    .cloned()
            } else if roots_cover_all_kproof
                && !used_axioms.iter().any(|a| is_compiler_trust_axiom_name(a))
            {
                None
            } else {
                let (kp_used, touched_kp) =
                    run_collect(&kproof_roots, visited_decls, visited_exprs);
                total_touched_decls += touched_kp;
                kp_used
                    .iter()
                    .find(|a| is_compiler_trust_axiom_name(a))
                    .cloned()
            };

            if let Some(ax) = kproof_compiler_ax {
                *outcome = KernelOutcome::Declined(format!("unsupported compiler axiom: {ax}"));
            } else if !missing_roots.is_empty() {
                *outcome = unknown_decl_roots_error(&missing_roots);
            } else if !disallowed_axioms.is_empty() {
                *outcome = disallowed_axioms_error(&disallowed_axioms);
            } else if let Some(ax) = used_axioms.iter().find(|a| is_compiler_trust_axiom_name(a)) {
                *outcome = KernelOutcome::Declined(format!("unsupported compiler axiom: {ax}"));
            }
        }

        (used_axioms, disallowed_axioms, total_touched_decls)
    }

    fn build_response(
        &self,
        kernel_outcome: KernelOutcome,
        decls: u64,
        parse_ms: u64,
        elapsed_ms: u64,
        used_axioms: Vec<String>,
        disallowed_axioms: Vec<String>,
    ) -> CheckResponse {
        let (outcome, error) = match kernel_outcome {
            KernelOutcome::Accepted => (CheckOutcome::Accepted, None),
            KernelOutcome::Rejected(err) => (CheckOutcome::Rejected, Some(err.to_string())),
            KernelOutcome::Declined(reason) => (CheckOutcome::Declined, Some(reason)),
        };
        let mut taint_reasons = self.base_taint_reasons.to_vec();
        let mut push_taint = |label: &'static str| {
            if !taint_reasons.iter().any(|r| r == label) {
                taint_reasons.push(label.to_string());
            }
        };
        if used_axioms.iter().any(|a| is_compiler_trust_axiom(a)) {
            push_taint(VerificationTaint::TrustCompilerAxiomsPresent.as_str());
        }
        if used_axioms.iter().any(|a| a == "sorryAx") {
            push_taint(VerificationTaint::SorryAxiomsPresent.as_str());
        }
        if outcome == CheckOutcome::Accepted
            && used_axioms.iter().any(|a| {
                !is_standard_lean_axiom(a) && !is_compiler_trust_axiom(a) && a != "sorryAx"
            })
        {
            push_taint(VerificationTaint::PermittedExtraAxioms.as_str());
        }
        CheckResponse {
            outcome,
            decls,
            elapsed_ms,
            parse_ms,
            used_axioms,
            disallowed_axioms,
            taint_reasons,
            error,
        }
    }
}

enum BatchPayload {
    Inline,
    Owned(Vec<u8>),
    Deferred,
    Error(Box<CheckResponse>),
}

fn load_daemon_request_bytes(
    req: &CheckRequest,
    kproof_roots: &[PathBuf],
    base_taint_reasons: &[String],
    started: Instant,
    max_payload_bytes: u64,
    custom_quota: bool,
) -> Result<Vec<u8>, Box<CheckResponse>> {
    if let Some(inline) = req.kproof_bytes.as_ref() {
        if inline.len() as u64 > max_payload_bytes {
            let elapsed_ms = started.elapsed().as_millis().min(u64::MAX as u128) as u64;
            return Err(Box::new(CheckResponse {
                outcome: if custom_quota {
                    CheckOutcome::Declined
                } else {
                    CheckOutcome::Rejected
                },
                decls: 0,
                elapsed_ms,
                parse_ms: 0,
                used_axioms: Vec::new(),
                disallowed_axioms: Vec::new(),
                taint_reasons: base_taint_reasons.to_vec(),
                error: Some(if custom_quota {
                    "kproof_memory_limit: kproof payload exceeds --max-request-mib quota"
                        .to_string()
                } else {
                    "kproof_limit: kproof payload exceeds maximum size limit".to_string()
                }),
            }));
        }
        return Ok(inline.clone());
    }
    let (resolved_path, kproof_file, kproof_meta) =
        match open_daemon_kproof_file(&req.kproof, kproof_roots) {
            Ok(opened) => opened,
            Err(sanitized) => {
                let elapsed_ms = started.elapsed().as_millis().min(u64::MAX as u128) as u64;
                return Err(Box::new(CheckResponse {
                    outcome: CheckOutcome::Error,
                    decls: 0,
                    elapsed_ms,
                    parse_ms: 0,
                    used_axioms: Vec::new(),
                    disallowed_axioms: Vec::new(),
                    taint_reasons: base_taint_reasons.to_vec(),
                    error: Some(sanitized.to_string()),
                }));
            }
        };
    read_open_regular_file_bounded(
        kproof_file,
        kproof_meta,
        &resolved_path,
        max_payload_bytes,
        "kproof_io",
        if custom_quota {
            "kproof_memory_limit"
        } else {
            "kproof_limit"
        },
    )
    .map_err(|err| {
        Box::new(map_daemon_kproof_load_error(
            err,
            kproof_roots,
            base_taint_reasons,
            started,
        ))
    })
}

#[derive(Clone, Copy)]
struct BatchIoLimits {
    max_window_bytes: u64,
    max_payload_bytes: u64,
    custom_quota: bool,
}

fn load_batch_payload(
    req: &CheckRequest,
    kproof_roots: &[PathBuf],
    base_taint_reasons: &[String],
    started: Instant,
    window_bytes_used: &std::sync::atomic::AtomicU64,
    limits: BatchIoLimits,
) -> BatchPayload {
    if let Some(inline) = req.kproof_bytes.as_deref() {
        if inline.len() as u64 > limits.max_payload_bytes {
            let elapsed_ms = started.elapsed().as_millis().min(u64::MAX as u128) as u64;
            BatchPayload::Error(Box::new(CheckResponse {
                outcome: if limits.custom_quota {
                    CheckOutcome::Declined
                } else {
                    CheckOutcome::Rejected
                },
                decls: 0,
                elapsed_ms,
                parse_ms: 0,
                used_axioms: Vec::new(),
                disallowed_axioms: Vec::new(),
                taint_reasons: base_taint_reasons.to_vec(),
                error: Some(if limits.custom_quota {
                    "kproof_memory_limit: kproof payload exceeds --max-request-mib quota"
                        .to_string()
                } else {
                    "kproof_limit: kproof payload exceeds maximum size limit".to_string()
                }),
            }))
        } else {
            BatchPayload::Inline
        }
    } else {
        let (resolved_path, kproof_file, kproof_meta) =
            match open_daemon_kproof_file(&req.kproof, kproof_roots) {
                Ok(opened) => opened,
                Err(sanitized) => {
                    let elapsed_ms = started.elapsed().as_millis().min(u64::MAX as u128) as u64;
                    return BatchPayload::Error(Box::new(CheckResponse {
                        outcome: CheckOutcome::Error,
                        decls: 0,
                        elapsed_ms,
                        parse_ms: 0,
                        used_axioms: Vec::new(),
                        disallowed_axioms: Vec::new(),
                        taint_reasons: base_taint_reasons.to_vec(),
                        error: Some(sanitized.to_string()),
                    }));
                }
            };
        let file_len = kproof_meta.len();
        if file_len <= limits.max_payload_bytes {
            let mut cur = window_bytes_used.load(std::sync::atomic::Ordering::Relaxed);
            loop {
                let next = cur.saturating_add(file_len);
                if cur > 0 && next > limits.max_window_bytes {
                    return BatchPayload::Deferred;
                }
                match window_bytes_used.compare_exchange_weak(
                    cur,
                    next,
                    std::sync::atomic::Ordering::AcqRel,
                    std::sync::atomic::Ordering::Relaxed,
                ) {
                    Ok(_) => break,
                    Err(observed) => cur = observed,
                }
            }
        }
        match read_open_regular_file_bounded(
            kproof_file,
            kproof_meta,
            &resolved_path,
            limits.max_payload_bytes,
            "kproof_io",
            if limits.custom_quota {
                "kproof_memory_limit"
            } else {
                "kproof_limit"
            },
        ) {
            Ok(bytes) => {
                let actual_len = bytes.len() as u64;
                if actual_len > file_len {
                    window_bytes_used
                        .fetch_add(actual_len - file_len, std::sync::atomic::Ordering::AcqRel);
                }
                BatchPayload::Owned(bytes)
            }
            Err(err) => BatchPayload::Error(Box::new(map_daemon_kproof_load_error(
                err,
                kproof_roots,
                base_taint_reasons,
                started,
            ))),
        }
    }
}

fn map_daemon_kproof_load_error(
    err: KernelError,
    kproof_roots: &[PathBuf],
    base_taint_reasons: &[String],
    started: Instant,
) -> CheckResponse {
    let elapsed_ms = started.elapsed().as_millis().min(u64::MAX as u128) as u64;
    let (outcome, error_msg) = if err.code == "kproof_io" {
        (CheckOutcome::Error, SANITIZED_KPROOF_IO_ERROR.to_string())
    } else if err.code == "kproof_memory_limit" {
        (
            CheckOutcome::Declined,
            "kproof_memory_limit: kproof file exceeds --max-request-mib quota".to_string(),
        )
    } else if err.code == "kproof_limit"
        && !kproof_roots.is_empty()
        && (err.detail.contains("file size") || err.detail.contains("file grew"))
    {
        (
            CheckOutcome::Rejected,
            "kproof_limit: kproof file exceeds maximum size limit".to_string(),
        )
    } else {
        (CheckOutcome::Rejected, err.to_string())
    };
    CheckResponse {
        outcome,
        decls: 0,
        elapsed_ms,
        parse_ms: 0,
        used_axioms: Vec::new(),
        disallowed_axioms: Vec::new(),
        taint_reasons: base_taint_reasons.to_vec(),
        error: Some(error_msg),
    }
}

pub(crate) struct KProofDaemonBackend {
    pub(crate) arena: GlobalArena,
    pub(crate) base_ckpt: ArenaCheckpoint,
    session: V2Session,
    default_threads: usize,
    default_allowed_axioms: Option<Vec<String>>,
    default_allowed_set: Option<HashSet<String>>,
    default_check_axioms_of: Vec<String>,
    pub(crate) builtins_watchlist: Option<BuiltinsPinWatchlist>,
    base_taint_reasons: Vec<String>,
    kproof_roots: Vec<PathBuf>,
    base_name_to_decls: FxHashMap<NameId, Vec<usize>>,
    base_special_formatted_names: FxHashMap<String, Vec<usize>>,
    base_extra_theorems_by_name: FxHashMap<NameId, Vec<(ExprId, ExprId)>>,
    base_lazy_axioms: Option<LazyAxiomTracker>,
    base_wk: WellKnownNames,
    base_wk_complete: bool,
    kproof_scratch: KProofParseScratch,
    visited_decls: PagedBitset,
    visited_exprs: PagedBitset,
    pub(crate) last_audit_touched_decls: usize,
    pending_merge_delta: Option<ReexportMergeDelta>,
    max_request_bytes: Option<u64>,
}

/// Conservative byte estimate for an ephemeral `.kproof` overlay decoded into `arena` since `ckpt`.
fn estimate_decoded_delta_bytes(
    arena: &GlobalArena,
    ckpt: ArenaCheckpoint,
    extra_decls: usize,
) -> u64 {
    let delta_exprs = arena.num_exprs().saturating_sub(ckpt.exprs_len()) as u64;
    let delta_decls = arena
        .decls
        .len()
        .saturating_sub(ckpt.decls_len)
        .saturating_add(extra_decls) as u64;
    let delta_names = arena.names.len().saturating_sub(ckpt.names_len) as u64;
    let delta_levels = arena.levels.len().saturating_sub(ckpt.levels_len) as u64;
    let delta_strings = arena
        .cold_strings
        .len()
        .saturating_sub(ckpt.cold_strings_len) as u64;
    let delta_bignats = arena
        .cold_bignats
        .len()
        .saturating_sub(ckpt.cold_bignats_len) as u64;
    let delta_bytes = arena.cold_bytes.len().saturating_sub(ckpt.cold_bytes_len) as u64;
    delta_exprs
        .saturating_mul(24)
        .saturating_add(delta_decls.saturating_mul(128))
        .saturating_add(delta_names.saturating_mul(32))
        .saturating_add(delta_levels.saturating_mul(16))
        .saturating_add(delta_strings.saturating_mul(64))
        .saturating_add(delta_bignats.saturating_mul(64))
        .saturating_add(delta_bytes.saturating_mul(64))
}

impl KProofDaemonBackend {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        mut arena: GlobalArena,
        session: V2Session,
        default_threads: usize,
        default_allowed_axioms: Option<Vec<String>>,
        default_check_axioms_of: Vec<String>,
        verify_builtins: bool,
        base_taint_reasons: Vec<String>,
        kproof_roots: Vec<PathBuf>,
        base_lazy_axioms: Option<LazyAxiomTracker>,
    ) -> Self {
        if !arena.exprs.nodes.is_empty() {
            arena.reserve_ephemeral_tail(1, 1, 1);
        }
        if arena.levels.len() > 1 {
            arena.reserve_ephemeral_levels(1);
        }
        if !arena.decls.is_empty() {
            arena.reserve_ephemeral_decls(1);
        }
        let base_ckpt = arena.checkpoint();
        let base_name_to_decls = build_name_to_decls(&arena);
        let mut base_special_formatted_names: FxHashMap<String, Vec<usize>> = FxHashMap::default();
        for (idx, decl) in arena.decls.iter().enumerate() {
            let nid = decl.name();
            if name_needs_formatted_fallback(&arena, nid) {
                base_special_formatted_names
                    .entry(arena.format_name(nid))
                    .or_default()
                    .push(idx);
            }
        }
        let mut base_extra_theorems_by_name: FxHashMap<NameId, Vec<(ExprId, ExprId)>> =
            FxHashMap::default();
        for extra in &arena.extra_theorems {
            if let Decl::Theorem { name, ty, val, .. } = extra {
                base_extra_theorems_by_name
                    .entry(*name)
                    .or_default()
                    .push((*ty, *val));
            }
        }
        let base_wk = WellKnownNames::from_arena(&arena);
        let base_wk_complete = wk_has_all_audit_names(&base_wk);
        let default_allowed_set = default_allowed_axioms
            .as_ref()
            .map(|list| list.iter().cloned().collect());
        let builtins_watchlist = verify_builtins.then(|| BuiltinsPinWatchlist::from_arena(&arena));
        Self {
            arena,
            base_ckpt,
            session,
            default_threads,
            default_allowed_axioms,
            default_allowed_set,
            default_check_axioms_of,
            builtins_watchlist,
            base_taint_reasons,
            kproof_roots,
            base_name_to_decls,
            base_special_formatted_names,
            base_extra_theorems_by_name,
            base_lazy_axioms,
            base_wk,
            base_wk_complete,
            kproof_scratch: KProofParseScratch::new(),
            visited_decls: PagedBitset::default(),
            visited_exprs: PagedBitset::default(),
            last_audit_touched_decls: 0,
            pending_merge_delta: None,
            max_request_bytes: None,
        }
    }

    pub(crate) fn with_max_request_mib(mut self, max_request_mib: Option<usize>) -> Self {
        self.max_request_bytes =
            max_request_mib.map(|mib| (mib as u64).saturating_mul(1024 * 1024));
        self
    }

    #[cfg(test)]
    pub(crate) fn with_max_request_bytes_for_test(mut self, max_bytes: u64) -> Self {
        self.max_request_bytes = Some(max_bytes);
        self
    }

    #[inline]
    fn effective_max_payload_bytes(&self) -> (u64, bool) {
        match self.max_request_bytes {
            Some(lim) if lim <= DEFAULT_MAX_KPROOF_FILE_BYTES => (lim, true),
            _ => (DEFAULT_MAX_KPROOF_FILE_BYTES, false),
        }
    }

    fn audit_base(&self) -> DaemonAuditBase<'_> {
        DaemonAuditBase {
            arena: &self.arena,
            base_decls_len: self.base_ckpt.decls_len,
            base_name_to_decls: &self.base_name_to_decls,
            base_special_formatted_names: &self.base_special_formatted_names,
            base_extra_theorems_by_name: &self.base_extra_theorems_by_name,
            base_lazy_axioms: self.base_lazy_axioms.as_ref(),
            default_allowed_axioms: self.default_allowed_axioms.as_deref(),
            default_allowed_set: self.default_allowed_set.as_ref(),
            default_check_axioms_of: &self.default_check_axioms_of,
            base_taint_reasons: &self.base_taint_reasons,
        }
    }

    pub(crate) fn audit_daemon_axioms(
        &mut self,
        kproof_root_names: &[NameId],
        req_allowed: Option<&[String]>,
        req_roots: Option<&[String]>,
        extra_theorems: &[Decl],
        outcome: &mut KernelOutcome,
    ) -> (Vec<String>, Vec<String>) {
        let computed_wk;
        let wk = if self.base_wk_complete {
            &self.base_wk
        } else {
            computed_wk = WellKnownNames::from_arena(&self.arena);
            &computed_wk
        };
        let audit_base = DaemonAuditBase {
            arena: &self.arena,
            base_decls_len: self.base_ckpt.decls_len,
            base_name_to_decls: &self.base_name_to_decls,
            base_special_formatted_names: &self.base_special_formatted_names,
            base_extra_theorems_by_name: &self.base_extra_theorems_by_name,
            base_lazy_axioms: self.base_lazy_axioms.as_ref(),
            default_allowed_axioms: self.default_allowed_axioms.as_deref(),
            default_allowed_set: self.default_allowed_set.as_ref(),
            default_check_axioms_of: &self.default_check_axioms_of,
            base_taint_reasons: &self.base_taint_reasons,
        };
        let (used, disallowed, touched) = audit_base.audit_axioms(
            wk,
            &self.arena.decls[self.base_ckpt.decls_len..],
            &[],
            kproof_root_names,
            req_allowed,
            req_roots,
            extra_theorems,
            outcome,
            &mut self.visited_decls,
            &mut self.visited_exprs,
        );
        self.last_audit_touched_decls = touched;
        (used, disallowed)
    }

    fn check_kproof_with_threads(
        &mut self,
        req: &CheckRequest,
        threads_override: Option<usize>,
    ) -> CheckResponse {
        let started = Instant::now();
        let (max_payload, custom_quota) = self.effective_max_payload_bytes();
        if let Some(inline_bytes) = req.kproof_bytes.as_deref() {
            if inline_bytes.len() as u64 > max_payload {
                let elapsed_ms = started.elapsed().as_millis().min(u64::MAX as u128) as u64;
                return CheckResponse {
                    outcome: if custom_quota {
                        CheckOutcome::Declined
                    } else {
                        CheckOutcome::Rejected
                    },
                    decls: 0,
                    elapsed_ms,
                    parse_ms: 0,
                    used_axioms: Vec::new(),
                    disallowed_axioms: Vec::new(),
                    taint_reasons: self.base_taint_reasons.clone(),
                    error: Some(if custom_quota {
                        "kproof_memory_limit: kproof payload exceeds --max-request-mib quota"
                            .to_string()
                    } else {
                        "kproof_limit: kproof payload exceeds maximum size limit".to_string()
                    }),
                };
            }
            return self.check_kproof_from_bytes(req, inline_bytes, started, threads_override);
        }

        let bytes = match load_daemon_request_bytes(
            req,
            &self.kproof_roots,
            &self.base_taint_reasons,
            started,
            max_payload,
            custom_quota,
        ) {
            Ok(b) => b,
            Err(resp) => return *resp,
        };
        self.check_kproof_from_bytes(req, &bytes, started, threads_override)
    }

    fn check_kproof_from_bytes(
        &mut self,
        req: &CheckRequest,
        bytes: &[u8],
        started: Instant,
        threads_override: Option<usize>,
    ) -> CheckResponse {
        let mut kproof_root_names = Vec::new();
        let load_res = if let Some(lazy_tracker) = self.base_lazy_axioms.as_ref() {
            load_kproof_overlay_daemon_with_demoted_bytes_with_scratch(
                bytes,
                &mut self.arena,
                &mut kproof_root_names,
                Some(&lazy_tracker.demoted_theorem_slots),
                &mut self.kproof_scratch,
            )
        } else {
            load_kproof_overlay_daemon_bytes_with_scratch(
                bytes,
                &mut self.arena,
                &mut kproof_root_names,
                &mut self.kproof_scratch,
            )
        };
        let (kp_stats, merge_delta) = match load_res {
            Ok(loaded) => loaded,
            Err(err) => {
                return map_daemon_kproof_load_error(
                    err,
                    &self.kproof_roots,
                    &self.base_taint_reasons,
                    started,
                );
            }
        };

        let decls = kp_stats.constants as u64;
        let parse_ms = json_non_neg_f64(kp_stats.parse_ms).round() as u64;
        let extra_theorems = merge_delta.extra_theorems.clone();
        let upgraded_indices: Vec<usize> = merge_delta
            .upgraded_base_undo
            .iter()
            .map(|(idx, _)| *idx)
            .collect();
        self.pending_merge_delta = Some(merge_delta);

        if let Some(limit_bytes) = self.max_request_bytes {
            let est_bytes = (bytes.len() as u64).saturating_add(estimate_decoded_delta_bytes(
                &self.arena,
                self.base_ckpt,
                extra_theorems.len(),
            ));
            if est_bytes > limit_bytes {
                let elapsed_ms = started.elapsed().as_millis().min(u64::MAX as u128) as u64;
                return CheckResponse {
                    outcome: CheckOutcome::Declined,
                    decls,
                    elapsed_ms,
                    parse_ms,
                    used_axioms: Vec::new(),
                    disallowed_axioms: Vec::new(),
                    taint_reasons: self.base_taint_reasons.clone(),
                    error: Some(format!(
                        "kproof_memory_limit: request delta ({est_bytes} bytes) exceeds --max-request-mib quota ({limit_bytes} bytes)"
                    )),
                };
            }
        }

        if let Err(err) = topo_sort_arena_range_with_upgrades(
            &mut self.arena,
            self.base_ckpt.decls_len,
            &upgraded_indices,
        ) {
            let elapsed_ms = started.elapsed().as_millis().min(u64::MAX as u128) as u64;
            return CheckResponse {
                outcome: CheckOutcome::Rejected,
                decls,
                elapsed_ms,
                parse_ms,
                used_axioms: Vec::new(),
                disallowed_axioms: Vec::new(),
                taint_reasons: self.base_taint_reasons.clone(),
                error: Some(err.to_string()),
            };
        }

        let req_threads =
            clamp_daemon_request_threads(req.threads.or(threads_override), self.default_threads);
        let (mut kernel_outcome, _stats) = self.session.check_delta_ephemeral_with_policy(
            &self.arena,
            req_threads,
            &extra_theorems,
            &upgraded_indices,
            CheckPolicy::StrictArena,
        );
        if let Some(watchlist) = self.builtins_watchlist.as_ref() {
            if watchlist.delta_touches_builtins(
                &self.arena,
                self.base_ckpt.decls_len,
                &upgraded_indices,
                &extra_theorems,
            ) {
                enforce_builtins_pin(&self.arena, true, &mut kernel_outcome);
            }
        }

        let (used_axioms, disallowed_axioms) = self.audit_daemon_axioms(
            &kproof_root_names,
            req.allowed_axioms.as_deref(),
            req.roots.as_deref(),
            &extra_theorems,
            &mut kernel_outcome,
        );
        let elapsed_ms = started.elapsed().as_millis().min(u64::MAX as u128) as u64;
        self.audit_base().build_response(
            kernel_outcome,
            decls,
            parse_ms,
            elapsed_ms,
            used_axioms,
            disallowed_axioms,
        )
    }

    fn flush_parallel_batch_chunk(
        &mut self,
        reqs: &[CheckRequest],
        staged_items: &mut Vec<(usize, u64, u64, std::ops::Range<usize>)>,
        flat_theorems: &mut Vec<Decl>,
        eff_threads: usize,
        chunk_started: Instant,
        responses: &mut [Option<CheckResponse>],
    ) {
        if staged_items.is_empty() {
            return;
        }
        let flat_outcomes =
            self.session
                .check_batch_theorems_parallel(&self.arena, flat_theorems, eff_threads);
        let audit_base = self.audit_base();
        let wk = &self.base_wk;
        let audit_workers = eff_threads.min(staged_items.len()).max(1);
        let flat_theorems_slice = flat_theorems.as_slice();
        let flat_outcomes_slice = flat_outcomes.as_slice();
        let staged_slice = staged_items.as_slice();

        let audited: Vec<(usize, CheckResponse)> = run_scoped_indexed(
            "daemon-audit",
            staged_slice.len(),
            audit_workers,
            || (PagedBitset::default(), PagedBitset::default()),
            |(v_decls, v_exprs), idx| {
                let (req_idx, decls_count, parse_ms, ref range) = staged_slice[idx];
                let mut item_outcome = flat_outcomes_slice[range.clone()]
                    .iter()
                    .find(|o| !matches!(o, KernelOutcome::Accepted))
                    .cloned()
                    .unwrap_or(KernelOutcome::Accepted);
                let item_decls = &flat_theorems_slice[range.clone()];
                let root_names: Vec<NameId> = item_decls.iter().map(Decl::name).collect();
                let req = &reqs[req_idx];
                let (used, disallowed, _) = audit_base.audit_axioms(
                    wk,
                    item_decls,
                    item_decls,
                    &root_names,
                    req.allowed_axioms.as_deref(),
                    req.roots.as_deref(),
                    &[],
                    &mut item_outcome,
                    v_decls,
                    v_exprs,
                );
                let elapsed_ms = chunk_started.elapsed().as_millis().min(u64::MAX as u128) as u64;
                let resp = audit_base.build_response(
                    item_outcome,
                    decls_count,
                    parse_ms,
                    elapsed_ms,
                    used,
                    disallowed,
                );
                (req_idx, resp)
            },
        )
        .into_iter()
        .map(|(_, pair)| pair)
        .collect();

        for (req_idx, resp) in audited {
            responses[req_idx] = Some(resp);
        }
        for &(req_idx, _, _, _) in staged_items.iter() {
            if responses[req_idx].is_none() {
                responses[req_idx] = Some(CheckResponse::error("batch audit worker panicked"));
            }
        }
        staged_items.clear();
        flat_theorems.clear();
        self.arena.rollback(self.base_ckpt);
    }
}

impl DaemonBackend for KProofDaemonBackend {
    fn check_kproof(&mut self, req: &CheckRequest) -> CheckResponse {
        self.check_kproof_with_threads(req, None)
    }

    fn check_kproof_batch(
        &mut self,
        reqs: &[CheckRequest],
        batch_threads: Option<usize>,
    ) -> Vec<CheckResponse> {
        if reqs.is_empty() {
            return Vec::new();
        }
        if reqs.len() == 1 {
            let resp = self.check_kproof_with_threads(&reqs[0], batch_threads);
            self.rollback_after_check();
            return vec![resp];
        }

        const MAX_CHUNK_EXPRS: usize = 2_000_000;
        const MAX_CHUNK_THEOREMS: usize = 512;
        // Keep shared batch arena safely below `OwnedProgram`'s 28-bit `SrcExpr` index ceiling
        // so a single oversized candidate never poisons sibling theorems in the same chunk.
        const MAX_28BIT_SAFE_EXPR_LIMIT: usize = (1 << 28) - 1;
        // Cap concurrently buffered file payloads in Phase 1 to at most one max kproof budget
        // (`256 MiB`) and 64 files per window to prevent batch OOM DoS.
        const MAX_IO_WINDOW_BYTES: u64 = DEFAULT_MAX_KPROOF_FILE_BYTES;
        const MAX_IO_WINDOW_FILES: usize = 64;

        let batch_started = Instant::now();
        let eff_threads = clamp_daemon_request_threads(batch_threads, self.default_threads);
        let mut responses: Vec<Option<CheckResponse>> = vec![None; reqs.len()];

        let mut cursor = 0usize;
        while cursor < reqs.len() {
            let mut win_end = cursor;
            let mut win_files = 0usize;
            while win_end < reqs.len() {
                let req = &reqs[win_end];
                if req.kproof_bytes.is_some() {
                    win_end += 1;
                    continue;
                }
                if win_files >= MAX_IO_WINDOW_FILES {
                    break;
                }
                win_files += 1;
                win_end += 1;
            }
            let win_reqs = &reqs[cursor..win_end];
            let win_len = win_reqs.len();

            // Phase 1 (bounded window): Load bytes (parallel for multi-file windows; zero-I/O
            // for inline `kproof_b64`). An `AtomicU64` byte budget guarantees even TOCTOU-grown
            // files cannot exceed `MAX_IO_WINDOW_BYTES` concurrently held in RAM.
            let window_bytes_used = std::sync::atomic::AtomicU64::new(0);
            let io_workers = if win_files >= 4 && eff_threads > 1 {
                eff_threads.min(win_files)
            } else {
                1
            };
            let kproof_roots = &self.kproof_roots;
            let base_taints = &self.base_taint_reasons;
            let (max_payload, custom_quota) = self.effective_max_payload_bytes();
            let io_limits = BatchIoLimits {
                max_window_bytes: MAX_IO_WINDOW_BYTES,
                max_payload_bytes: max_payload,
                custom_quota,
            };
            let mut results: Vec<Option<BatchPayload>> = (0..win_len).map(|_| None).collect();
            for (local_idx, item) in run_scoped_indexed(
                "daemon-io",
                win_len,
                io_workers,
                || (),
                |(), local_idx| {
                    load_batch_payload(
                        &win_reqs[local_idx],
                        kproof_roots,
                        base_taints,
                        batch_started,
                        &window_bytes_used,
                        io_limits,
                    )
                },
            ) {
                results[local_idx] = Some(item);
            }
            let loaded_payloads: Vec<BatchPayload> = results
                .into_iter()
                .map(|opt| {
                    opt.unwrap_or_else(|| {
                        BatchPayload::Error(Box::new(CheckResponse::error(
                            "batch I/O task missing",
                        )))
                    })
                })
                .collect();

            // Phase 2: Stage pure base-only `Decl::Theorem` bundles into bounded chunks for
            // lock-free parallel verification; isolate oversized candidates and route multi-decl /
            // helper / upgrade / re-export bundles to exact isolated sequential fallback.
            let mut fallback_indices: Vec<usize> = Vec::new();
            let mut deferred_indices: Vec<usize> = Vec::new();
            let mut staged_items: Vec<(usize, u64, u64, std::ops::Range<usize>)> = Vec::new();
            let mut flat_theorems: Vec<Decl> = Vec::new();
            let mut chunk_started = Instant::now();

            for (local_idx, payload) in loaded_payloads.iter().enumerate() {
                let req_idx = cursor + local_idx;
                let bytes: &[u8] = match payload {
                    BatchPayload::Owned(owned) => owned.as_slice(),
                    BatchPayload::Inline => reqs[req_idx].kproof_bytes.as_deref().unwrap_or(&[]),
                    BatchPayload::Deferred => {
                        deferred_indices.push(req_idx);
                        continue;
                    }
                    BatchPayload::Error(err_resp) => {
                        responses[req_idx] = Some((**err_resp).clone());
                        continue;
                    }
                };

                let item_ckpt = self.arena.checkpoint();
                let decoded = decode_kproof_decls_detached_with_scratch(
                    bytes,
                    &mut self.arena,
                    &mut self.kproof_scratch,
                );
                let (kp_stats, decls, has_inductive_decls) = match decoded {
                    Ok(ok) => ok,
                    Err(err) => {
                        self.arena.rollback(item_ckpt);
                        responses[req_idx] = Some(map_daemon_kproof_load_error(
                            err,
                            &self.kproof_roots,
                            &self.base_taint_reasons,
                            batch_started,
                        ));
                        continue;
                    }
                };

                if let Some(limit_bytes) = self.max_request_bytes {
                    let est_bytes = (bytes.len() as u64).saturating_add(
                        estimate_decoded_delta_bytes(&self.arena, item_ckpt, decls.len()),
                    );
                    if est_bytes > limit_bytes {
                        self.arena.rollback(item_ckpt);
                        let elapsed_ms =
                            batch_started.elapsed().as_millis().min(u64::MAX as u128) as u64;
                        responses[req_idx] = Some(CheckResponse {
                            outcome: CheckOutcome::Declined,
                            decls: kp_stats.constants as u64,
                            elapsed_ms,
                            parse_ms: json_non_neg_f64(kp_stats.parse_ms).round() as u64,
                            used_axioms: Vec::new(),
                            disallowed_axioms: Vec::new(),
                            taint_reasons: self.base_taint_reasons.clone(),
                            error: Some(format!(
                                "kproof_memory_limit: request delta ({est_bytes} bytes) exceeds --max-request-mib quota ({limit_bytes} bytes)"
                            )),
                        });
                        continue;
                    }
                }

                let eligible = !has_inductive_decls
                    && !decls.is_empty()
                    && decls.iter().all(|d| matches!(d, Decl::Theorem { .. }))
                    && !decls
                        .iter()
                        .any(|d| self.base_name_to_decls.contains_key(&d.name()))
                    && self.builtins_watchlist.as_ref().is_none_or(|wl| {
                        !wl.delta_touches_builtins(
                            &self.arena,
                            self.base_ckpt.decls_len,
                            &[],
                            &decls,
                        )
                    })
                    && (self.base_wk_complete
                        || !decls
                            .iter()
                            .any(|d| is_audit_well_known_name(&self.arena, d.name())))
                    && !decls_have_internal_const_ref(&self.arena, &decls);

                if !eligible {
                    self.arena.rollback(item_ckpt);
                    fallback_indices.push(local_idx);
                    continue;
                }

                let total_exprs = self.arena.num_exprs();
                let total_names = self.arena.names.len();
                let staged_exprs = total_exprs - self.base_ckpt.exprs_len();
                let exceeds_28bit = total_exprs >= MAX_28BIT_SAFE_EXPR_LIMIT
                    || total_names >= MAX_28BIT_SAFE_EXPR_LIMIT;
                let pushes_over_chunk = !staged_items.is_empty()
                    && (exceeds_28bit
                        || staged_exprs >= MAX_CHUNK_EXPRS
                        || flat_theorems.len().saturating_add(decls.len()) > MAX_CHUNK_THEOREMS);

                if pushes_over_chunk {
                    // Roll back ONLY this oversized candidate so previously staged innocent items
                    // flush cleanly without being poisoned by `MAX_28BIT` or chunk overflow.
                    self.arena.rollback(item_ckpt);
                    self.flush_parallel_batch_chunk(
                        reqs,
                        &mut staged_items,
                        &mut flat_theorems,
                        eff_threads,
                        chunk_started,
                        &mut responses,
                    );
                    chunk_started = Instant::now();
                    // Route the oversized candidate to isolated sequential fallback so it gets
                    // exact single-request semantics without sharing `sync_exprs`.
                    fallback_indices.push(local_idx);
                    continue;
                }

                if exceeds_28bit {
                    self.arena.rollback(item_ckpt);
                    fallback_indices.push(local_idx);
                    continue;
                }

                let start_idx = flat_theorems.len();
                flat_theorems.extend(decls);
                let end_idx = flat_theorems.len();
                staged_items.push((
                    req_idx,
                    kp_stats.constants as u64,
                    json_non_neg_f64(kp_stats.parse_ms).round() as u64,
                    start_idx..end_idx,
                ));

                if flat_theorems.len() >= MAX_CHUNK_THEOREMS || staged_exprs >= MAX_CHUNK_EXPRS {
                    self.flush_parallel_batch_chunk(
                        reqs,
                        &mut staged_items,
                        &mut flat_theorems,
                        eff_threads,
                        chunk_started,
                        &mut responses,
                    );
                    chunk_started = Instant::now();
                }
            }

            // Flush remaining parallel items (also restores `self.arena` to `self.base_ckpt`).
            self.flush_parallel_batch_chunk(
                reqs,
                &mut staged_items,
                &mut flat_theorems,
                eff_threads,
                chunk_started,
                &mut responses,
            );

            // Phase 3 (window-local): Isolated sequential fallback before dropping `loaded_payloads`.
            for local_idx in fallback_indices {
                let req_idx = cursor + local_idx;
                let started = Instant::now();
                let bytes: &[u8] = match &loaded_payloads[local_idx] {
                    BatchPayload::Owned(owned) => owned.as_slice(),
                    BatchPayload::Inline => reqs[req_idx].kproof_bytes.as_deref().unwrap_or(&[]),
                    BatchPayload::Deferred | BatchPayload::Error(_) => continue,
                };
                let resp =
                    self.check_kproof_from_bytes(&reqs[req_idx], bytes, started, batch_threads);
                self.rollback_after_check();
                responses[req_idx] = Some(resp);
            }

            // Drop all buffered file payloads from this window BEFORE reading any deferred files
            // or advancing to the next window.
            drop(loaded_payloads);

            for req_idx in deferred_indices {
                let resp = self.check_kproof_with_threads(&reqs[req_idx], batch_threads);
                self.rollback_after_check();
                responses[req_idx] = Some(resp);
            }

            cursor = win_end;
        }

        responses
            .into_iter()
            .map(|r| r.unwrap_or_else(|| CheckResponse::error("internal batch response missing")))
            .collect()
    }

    fn rollback_after_check(&mut self) {
        if let Some(mut delta) = self.pending_merge_delta.take() {
            delta.restore_base(&mut self.arena);
        }
        self.session.rollback_delta();
        self.arena.rollback(self.base_ckpt);
        self.visited_decls.clear_and_cap();
        self.visited_exprs.clear_and_cap();
    }
}

pub(crate) fn run_serve_kproof_mode(cli: &CliArgs) -> ! {
    let kproof_roots = match canonicalize_kproof_roots(&cli.kproof_roots) {
        Ok(roots) => roots,
        Err(msg) => {
            eprintln!("error: {msg}");
            process::exit(2);
        }
    };
    let sandbox_dir = match cli.sandbox_dir.as_deref() {
        Some(raw) => match sandbox_linux::pin_sandbox_dir(raw) {
            Ok(dir) => Some(dir),
            Err(msg) => {
                eprintln!("error: {msg}");
                process::exit(2);
            }
        },
        None => None,
    };
    let hw_threads = effective_thread_count(0).max(1);
    let eff_threads = effective_thread_count(cli.threads.unwrap_or(0)).clamp(1, hw_threads);
    let mut policy = cli.policy.unwrap_or(
        if cli.olean_modules.is_empty() && cli.snapshot_in.is_none() {
            CheckPolicy::StrictArena
        } else {
            CheckPolicy::OleanLibrary
        },
    );
    let preload_start = Instant::now();

    let mut arena = GlobalArena::new();
    let mut load_summary: Option<ModuleClosureSummary> = None;
    let mut base_modules_label: Vec<String> = cli.olean_modules.clone();
    let mut loaded_snapshot_flags: u32 = 0;
    let mut base_lazy_axioms: Option<LazyAxiomTracker> = None;
    let effective_session_budget_mib = cli.session_budget_mib.unwrap_or(0);
    let (session, base_stats) = if let Some(snap_path) = cli.snapshot_in.as_deref() {
        let loaded_snap = match load_snapshot_base(
            snap_path,
            cli,
            eff_threads,
            &kproof_roots,
            None,
            |flags, lazy_meta| {
                if (flags & SNAPSHOT_FLAG_LAZY_ELIDED_PROOFS) != 0 && lazy_meta.is_none() {
                    return Err(KernelError::new(
                        "SNAPSHOT_LAZY_UNSUPPORTED_IN_DAEMON",
                        "cannot load a legacy v1 --lazy-proofs .flksnap in --serve-kproof mode (elided proof dependency graph is not preserved in v1 snapshots)",
                    ));
                }
                Ok(())
            },
        ) {
            Ok(s) => s,
            Err(err) => exit_for_outcome(&KernelOutcome::Rejected(err)),
        };
        let elided_deps_owned = if (loaded_snap.flags & SNAPSHOT_FLAG_LAZY_ELIDED_PROOFS) != 0 {
            let Some(lm) = loaded_snap.lazy_meta else {
                exit_for_outcome(&KernelOutcome::Rejected(KernelError::new(
                    "SNAPSHOT_LAZY_UNSUPPORTED_IN_DAEMON",
                    "snapshot flagged with lazy elided proofs is missing lazy metadata",
                )));
            };
            base_lazy_axioms = Some(LazyAxiomTracker::from_snapshot_meta(&lm));
            lm.elided_proof_deps
        } else {
            Vec::new()
        };
        policy = loaded_snap.policy;
        loaded_snapshot_flags = loaded_snap.flags;
        base_modules_label = loaded_snap.modules;
        arena = loaded_snap.arena;
        let config = CheckConfig {
            num_threads: eff_threads,
            policy,
            session_budget_mib: effective_session_budget_mib,
            ..CheckConfig::default()
        };
        let (session_res, base_stats) =
            V2Session::from_verified_snapshot_with_elided_deps(&arena, config, &elided_deps_owned);
        let session = match session_res {
            Ok(s) => s,
            Err(outcome) => exit_for_outcome(&outcome),
        };
        (session, base_stats)
    } else {
        if !cli.olean_modules.is_empty() {
            let search = build_search_path(&cli.lean_paths);
            let load_res = load_olean_base(
                &search,
                &cli.olean_modules,
                cli.public_only,
                eff_threads,
                None,
            );
            match load_res {
                Ok((loaded, summary)) => {
                    arena = loaded;
                    load_summary = Some(summary);
                }
                Err(err) => {
                    exit_for_outcome(&loader_error_outcome(err));
                }
            }
        }

        if let Err(err) = prepare_olean_arena_order(
            &mut arena,
            load_summary.as_ref(),
            cli.olean_modules.len() == 1,
        ) {
            exit_for_outcome(&KernelOutcome::Rejected(err));
        }

        let config = CheckConfig {
            num_threads: eff_threads,
            policy,
            session_budget_mib: effective_session_budget_mib,
            ..CheckConfig::default()
        };
        let (session_res, base_stats) = V2Session::from_arena(&arena, config);
        let session = match session_res {
            Ok(s) => s,
            Err(outcome) => exit_for_outcome(&outcome),
        };
        (session, base_stats)
    };
    if cli.verify_builtins {
        if let Err(err) = verify_builtins(&arena) {
            exit_for_outcome(&KernelOutcome::Rejected(err));
        }
    }

    let effective_public_only =
        cli.public_only || (loaded_snapshot_flags & SNAPSHOT_FLAG_PUBLIC_ONLY) != 0;
    let mut base_taint_reasons: Vec<String> = Vec::new();
    if policy == CheckPolicy::OleanLibrary || base_stats.unsafe_skipped > 0 {
        base_taint_reasons.push(
            VerificationTaint::OleanLibraryUnsafeSkipped
                .as_str()
                .to_string(),
        );
    }
    if effective_public_only {
        base_taint_reasons.push(
            VerificationTaint::PublicOnlySkippedPrivate
                .as_str()
                .to_string(),
        );
    }
    if (loaded_snapshot_flags & SNAPSHOT_FLAG_LAZY_ELIDED_PROOFS) != 0 {
        base_taint_reasons.push(VerificationTaint::LazyProofsPartial.as_str().to_string());
    }
    if cli.snapshot_in.is_some() {
        base_taint_reasons.push(VerificationTaint::SnapshotLoadedBase.as_str().to_string());
    }

    let mut backend = KProofDaemonBackend::new(
        arena,
        session,
        eff_threads,
        cli.allowed_axioms.clone(),
        cli.check_axioms_of.clone(),
        cli.verify_builtins,
        base_taint_reasons.clone(),
        kproof_roots,
        base_lazy_axioms,
    )
    .with_max_request_mib(cli.max_request_mib);

    let ready_rss_mib = if cli.stats { peak_rss_mib() } else { 0.0 };

    if let Some(dir) = sandbox_dir {
        if let Err(msg) = sandbox_linux::apply_sandbox(dir) {
            eprintln!("error: {msg}");
            process::exit(2);
        }
    } else if cli.sandbox_strict {
        if let Err(msg) = sandbox_linux::apply_strict_sandbox() {
            eprintln!("error: {msg}");
            process::exit(2);
        }
    }

    if cli.stats {
        eprintln!(
            "[fast-lean-kernel] daemon ready | base_modules=[{}] base_decls={} policy={:?} public_only={} taint=[{}] threads={} preload={:.3}s rss={:.1}MiB",
            base_modules_label.join(","),
            base_stats.total_decls,
            policy,
            effective_public_only,
            base_taint_reasons.join(","),
            eff_threads,
            preload_start.elapsed().as_secs_f64(),
            ready_rss_mib,
        );
        if let Some(load) = &load_summary {
            eprintln!(
                "  preload: modules={} bytes={} exprs={} elapsed={:.3}s",
                load.modules,
                load.total_bytes,
                load.expr_nodes,
                load.elapsed.as_secs_f64(),
            );
        }
    }

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut stdout_lock = stdout.lock();
    match serve_stdio(stdin.lock(), &mut stdout_lock, &mut backend) {
        Ok(summary) => {
            if cli.stats {
                let cache = backend.session.cache_stats();
                eprintln!(
                    "[fast-lean-kernel] daemon exit | requests={} accepted={} rejected={} declined={} errors={} uptime_ms={} cache_hits={} cache_misses={} rss={:.1}MiB",
                    summary.requests,
                    summary.accepted,
                    summary.rejected,
                    summary.declined,
                    summary.errors,
                    summary.uptime_ms,
                    cache.hits,
                    cache.misses,
                    peak_rss_mib(),
                );
            }
            process::exit(0);
        }
        Err(err) => {
            eprintln!("I/O error in --serve-kproof: {err}");
            process::exit(2);
        }
    }
}
