//! One-shot `.olean`, `.kproof`, `.flksnap`, and `--lazy-proofs` verification orchestration.

use std::path::Path;
use std::process;
use std::time::{Duration, Instant};

use crate::builtins_audit::verify_builtins_view;
use flk_frontend::axiom_audit::{
    arena_mentions_sorry_ax, collect_all_arena_axioms, collect_sorry_declarations_with_lazy,
    LazyAxiomTracker,
};
use flk_frontend::parse::kproof::{
    load_kproof_overlay_bytes, load_kproof_overlay_daemon_with_demoted_bytes,
    read_kproof_file_bounded, DEFAULT_MAX_KPROOF_FILE_BYTES,
};
use flk_frontend::parse::olean_cache::{
    build_certs_to_write, extract_per_module_cert_data, load_cached_closure_arena,
    plan_cached_closure, populate_plan_part_hashes, IncrementalArenaMeta, ModulePartHashes,
    OleanCacheKeyConfig, OleanCachePlan, OleanCacheStore, PendingCertBuildData,
};
use flk_frontend::parse::olean_lazy::{
    load_closure_lazy_with_two_phase_hooks_digests_and_origins, LazyLoadOptions, LazyWaveStage,
};
use flk_frontend::parse::olean_loader::{LoadOptions, LoadedInputDigest, ModuleClosureSummary};
use flk_frontend::receipt::ReceiptInput;
use flk_frontend::sha256::sha256_hex;
use flk_frontend::snapshot::{
    save_snapshot_file, save_snapshot_v2_file, SnapshotInputProvenance, SnapshotLazyMeta,
    SnapshotSaveOptions, SNAPSHOT_FLAG_LAZY_ELIDED_PROOFS, SNAPSHOT_FLAG_PUBLIC_ONLY,
};
use flk_ir::arena::intern::GlobalArena;
use flk_ir::types::{Decl, KernelError, KernelOutcome, NameId};
use flk_kernel::decl::{topo_sort_arena_range_with_upgrades, CheckConfig, CheckStats};
use flk_kernel::{
    check_arena_v2, check_arena_v2_consuming_with_post_check, check_arena_v2_subset,
    check_arena_v2_subset_consuming_with_post_check, CheckPolicy, StreamingV2Session, V2Session,
};
use rustc_hash::FxHashMap;

use crate::args::{
    build_search_path, effective_thread_count, CliArgs, RunMode, DEFAULT_LAZY_WAVE_BUDGET_MIB,
};
use crate::base_env::{
    load_olean_base, load_snapshot_base, loader_error_outcome, prepare_olean_arena_order,
};
use crate::daemon::canonicalize_kproof_roots;
use crate::report::{
    append_olean_digests_to_receipt, audit_axioms_with_lazy, build_name_to_decls, build_run_label,
    build_verifier_flags, collect_receipt_data, collect_receipt_data_with_sorry_seeds,
    empty_audit_report, enforce_builtins_pin, enforce_kproof_compiler_axiom_gate,
    fail_loaded_arena, finalize_audit_and_receipt, finalize_axiom_audit_report, finish_run,
    peak_rss_mib, record_kproof_bytes_input, snapshot_kproof_provenance_path, LazyRunStats,
    OleanCacheRunStats, ReceiptCollectOpts, ReceiptData, RunReport,
};
use crate::sandbox_linux;

pub(crate) fn run_module_or_kproof_mode(cli: &CliArgs) -> ! {
    let verify_kproof_roots = if cli.verify_snapshot_inputs {
        match canonicalize_kproof_roots(&cli.kproof_roots) {
            Ok(roots) => roots,
            Err(msg) => {
                eprintln!("error: {msg}");
                process::exit(2);
            }
        }
    } else {
        Vec::new()
    };
    let has_base_env = !cli.olean_modules.is_empty() || cli.snapshot_in.is_some();
    let mode = match (has_base_env, !cli.kproof_files.is_empty()) {
        (true, false) => RunMode::Olean,
        (false, true) => RunMode::KProof,
        (true, true) => RunMode::OleanAndKProof,
        (false, false) => unreachable!("NDJSON mode handled separately"),
    };
    let req_threads = cli.threads.unwrap_or(0);
    let eff_threads = effective_thread_count(req_threads);
    let mut policy = cli.policy.unwrap_or(if !has_base_env {
        CheckPolicy::StrictArena
    } else {
        CheckPolicy::OleanLibrary
    });
    let full_receipt = cli.receipt_out.is_some();
    let capture_olean_digests = full_receipt || cli.snapshot_out.is_some();
    let receipt_summary_needed = full_receipt || cli.json;
    let target_hashing_needed = full_receipt || !cli.check_axioms_of.is_empty();
    let track_theorem_val_deps = receipt_summary_needed
        || !cli.check_axioms_of.is_empty()
        || !cli.kproof_files.is_empty()
        || cli.snapshot_out.is_some();
    let receipt_opts = ReceiptCollectOpts {
        include_targets: target_hashing_needed,
        skip_sorry_scan: cli.lazy_proofs && !track_theorem_val_deps,
    };
    let verifier_flags = build_verifier_flags(cli, mode);
    let wall_start = Instant::now();

    let mut arena = GlobalArena::new();
    let mut load_summary: Option<ModuleClosureSummary> = None;
    let mut lazy_stats: Option<LazyRunStats> = None;
    let olean_cache_store = cli.olean_cache.as_deref().map(OleanCacheStore::new);
    let mut olean_cache_plan: Option<OleanCachePlan> = None;
    let mut olean_cache_stats: Option<OleanCacheRunStats> = None;
    let mut incremental_meta: Option<IncrementalArenaMeta> = None;
    let mut kproof_modules = Vec::with_capacity(cli.kproof_files.len());
    let mut kproof_parse_ms = 0.0f64;
    let mut receipt_inputs: Vec<ReceiptInput> = Vec::new();
    let olean_search = (!cli.olean_modules.is_empty()).then(|| build_search_path(&cli.lean_paths));
    let mut olean_digests: Vec<LoadedInputDigest> = Vec::new();
    let mut effective_modules: Vec<String> = cli.olean_modules.clone();
    let mut snapshot_provenance: Vec<SnapshotInputProvenance> = Vec::new();
    let mut kproof_provenance: Vec<SnapshotInputProvenance> = Vec::new();
    let mut loaded_snapshot_policy: Option<CheckPolicy> = None;
    let mut loaded_snapshot_flags: u32 = 0;
    let mut lazy_snapshot_meta: Option<SnapshotLazyMeta> = None;
    let mut actually_ran_lazy_proofs = false;

    let (mut outcome, stats, audit, receipt_data, total_wall) = (|| {
        if let Some(snap_path) = cli.snapshot_in.as_deref() {
            let loaded_snap = match load_snapshot_base(
                snap_path,
                cli,
                eff_threads,
                &verify_kproof_roots,
                full_receipt.then_some(&mut receipt_inputs),
                |flags, lazy_meta| {
                    let is_legacy_lazy =
                        (flags & SNAPSHOT_FLAG_LAZY_ELIDED_PROOFS) != 0 && lazy_meta.is_none();
                    if is_legacy_lazy && !cli.kproof_files.is_empty() {
                        return Err(KernelError::new(
                            "SNAPSHOT_LAZY_UNSUPPORTED_WITH_KPROOF",
                            "cannot overlay --kproof onto a legacy v1 --lazy-proofs .flksnap (elided proof dependency graph is not preserved in v1 snapshots)",
                        ));
                    }
                    if is_legacy_lazy
                        && (cli.allowed_axioms.is_some() || !cli.check_axioms_of.is_empty())
                    {
                        return Err(KernelError::new(
                            "SNAPSHOT_LAZY_UNSUPPORTED_WITH_AXIOM_AUDIT",
                            "cannot run --allowed-axioms or --check-axioms-of on a legacy v1 --lazy-proofs .flksnap (elided proof dependency graph is not preserved in v1 snapshots)",
                        ));
                    }
                    Ok(())
                },
            ) {
                Ok(s) => s,
                Err(err) => {
                    return (
                        KernelOutcome::Rejected(err),
                        CheckStats::default(),
                        empty_audit_report(cli.allowed_axioms.as_deref(), &cli.check_axioms_of),
                        ReceiptData::default(),
                        wall_start.elapsed(),
                    );
                }
            };
            let is_legacy_lazy_snapshot = (loaded_snap.flags & SNAPSHOT_FLAG_LAZY_ELIDED_PROOFS)
                != 0
                && loaded_snap.lazy_meta.is_none();
            policy = loaded_snap.policy;
            loaded_snapshot_policy = Some(loaded_snap.meta_policy);
            loaded_snapshot_flags = loaded_snap.flags;
            effective_modules = loaded_snap.modules;
            snapshot_provenance = loaded_snap.provenance;
            arena = loaded_snap.arena;
            lazy_snapshot_meta = loaded_snap.lazy_meta;

            if cli.kproof_files.is_empty() {
                if cli.sandbox_strict {
                    if let Err(msg) = sandbox_linux::apply_strict_sandbox() {
                        eprintln!("error: {msg}");
                        process::exit(2);
                    }
                }
                let loaded_lazy_tracker = lazy_snapshot_meta
                    .as_ref()
                    .map(LazyAxiomTracker::from_snapshot_meta);
                let base_config = CheckConfig {
                    num_threads: eff_threads,
                    policy,
                    verify_cache_rate: cli.verify_cache_rate,
                    session_budget_mib: cli.session_budget_mib.unwrap_or(0),
                    ..CheckConfig::default()
                };
                let elided_deps_slice: &[(u32, Vec<u32>)] = lazy_snapshot_meta
                    .as_ref()
                    .map_or(&[], |m| m.elided_proof_deps.as_slice());
                let (session_res, stats) = V2Session::from_verified_snapshot_with_elided_deps(
                    &arena,
                    base_config,
                    elided_deps_slice,
                );
                let mut outcome = match session_res {
                    Ok(_) => KernelOutcome::Accepted,
                    Err(out) => out,
                };
                enforce_builtins_pin(&arena, cli.verify_builtins, &mut outcome);
                let audit = if is_legacy_lazy_snapshot {
                    None
                } else {
                    audit_axioms_with_lazy(
                        &arena,
                        mode,
                        &[],
                        None,
                        &[],
                        cli.allowed_axioms.as_deref(),
                        &cli.check_axioms_of,
                        loaded_lazy_tracker.as_ref(),
                        &[],
                        None,
                        &mut outcome,
                    )
                };
                let total_wall = wall_start.elapsed();
                let receipt_data = if receipt_summary_needed {
                    if is_legacy_lazy_snapshot {
                        // A legacy v1 `--lazy-proofs` snapshot does not preserve `LazyAxiomTracker`
                        // edges or demoted-theorem slot indices:
                        // - Withhold `targets` rather than attesting unaudited target hashes.
                        // - Conservatively retain all `Decl::Axiom` entries (including genuine
                        //   `sorryAx`, compiler-trust, and custom axioms) and un-elided sorry
                        //   dependencies so no axiom/sorry taint is ever silently dropped.
                        let axioms = collect_all_arena_axioms(&arena, None);
                        let sorry_declarations = if arena_mentions_sorry_ax(&arena, None) {
                            let name_to_decls = build_name_to_decls(&arena);
                            let all_roots: Vec<usize> = (0..arena.decls.len()).collect();
                            collect_sorry_declarations_with_lazy(
                                &arena,
                                &name_to_decls,
                                &all_roots,
                                None,
                                &[],
                            )
                        } else {
                            Vec::new()
                        };
                        ReceiptData {
                            targets: Vec::new(),
                            axioms,
                            sorry_declarations,
                        }
                    } else {
                        collect_receipt_data(
                            &arena,
                            mode,
                            &[],
                            None,
                            &[],
                            &cli.check_axioms_of,
                            loaded_lazy_tracker.as_ref(),
                            &[],
                            audit.as_ref(),
                            receipt_opts,
                        )
                    }
                } else {
                    ReceiptData::default()
                };
                return (outcome, stats, audit, receipt_data, total_wall);
            }
        }

        // Enforce `--verify-caches` / `--verify-sample` compilation gate BEFORE Case A so a
        // non-`verify-caches` build NEVER returns `Accepted` on a warm cache hit.
        if cli.verify_cache_rate != 0 && !flk_kernel::VERIFY_CACHES_COMPILED {
            return (
                KernelOutcome::Declined(flk_kernel::VERIFY_CACHES_UNAVAILABLE_MSG.to_string()),
                CheckStats::default(),
                empty_audit_report(cli.allowed_axioms.as_deref(), &cli.check_axioms_of),
                ReceiptData::default(),
                wall_start.elapsed(),
            );
        }

        // Incremental cryptographic Merkle `.olean` cache discovery & lookup.
        if let (Some(store), Some(search)) = (olean_cache_store.as_ref(), olean_search.as_ref()) {
            let key_cfg = OleanCacheKeyConfig {
                policy,
                public_only: cli.public_only,
                verify_builtins: cli.verify_builtins,
                strict_toolchain: LoadOptions::default().strict_toolchain,
                verify_cache_rate: cli.verify_cache_rate,
                kernel_feature_profile: flk_kernel::KERNEL_FEATURE_PROFILE,
                builtins_audit_compiled: cfg!(feature = "builtins-audit"),
            };
            let plan = match plan_cached_closure(
                search,
                &cli.olean_modules,
                LoadOptions::default(),
                key_cfg,
                store,
                eff_threads,
            ) {
                Ok(p) => p,
                Err(err) => {
                    return (
                        loader_error_outcome(err),
                        CheckStats::default(),
                        empty_audit_report(cli.allowed_axioms.as_deref(), &cli.check_axioms_of),
                        ReceiptData::default(),
                        wall_start.elapsed(),
                    );
                }
            };
            olean_cache_stats = Some(OleanCacheRunStats {
                hits: plan.hits,
                misses: plan.misses,
            });

            // Case A — 100% Cache Hit zero-decode fast path (all modules + closure verified,
            // and no per-decl target hashing / `--check-axioms-of` / `--snapshot-out` / `--kproof`).
            let can_use_zero_decode_fast_path = cli.kproof_files.is_empty()
                && cli.check_axioms_of.is_empty()
                && cli.receipt_out.is_none()
                && cli.snapshot_out.is_none();
            if can_use_zero_decode_fast_path {
                if let Some(cert) = plan.all_cached_fast_path().cloned() {
                    let to_usize = |v: u64| usize::try_from(v).unwrap_or(usize::MAX);
                    let closure_decls = to_usize(cert.closure_decls);
                    load_summary = Some(ModuleClosureSummary {
                        modules: plan.load_order.len(),
                        load_order: plan.load_order.clone(),
                        total_bytes: plan.total_bytes,
                        constants: closure_decls,
                        unique_constants: closure_decls,
                        expr_nodes: 0,
                        cross_module_upgrades: 0,
                        pre_sorted: true,
                        discovery_time: plan.discovery_time,
                        loading_time: Duration::ZERO,
                        elapsed: plan.discovery_time,
                    });
                    let stats = CheckStats {
                        total_decls: closure_decls,
                        safe_checked: to_usize(cert.closure_safe_checked),
                        inductive_blocks: to_usize(cert.closure_inductive_blocks),
                        unsafe_skipped: to_usize(cert.closure_unsafe_skipped),
                        trust_axioms: to_usize(cert.closure_trust_axioms),
                        ..CheckStats::default()
                    };
                    let mut outcome = KernelOutcome::Accepted;
                    let audit = cli.allowed_axioms.as_deref().map(|allowed| {
                        finalize_axiom_audit_report(
                            cert.transitive_axioms.clone(),
                            closure_decls,
                            Vec::new(),
                            Some(allowed),
                            &mut outcome,
                        )
                    });
                    let receipt_data = if receipt_summary_needed {
                        ReceiptData {
                            targets: Vec::new(),
                            axioms: cert.transitive_axioms,
                            sorry_declarations: cert.transitive_sorry_decls,
                        }
                    } else {
                        ReceiptData::default()
                    };
                    return (outcome, stats, audit, receipt_data, wall_start.elapsed());
                }
            }
            olean_cache_plan = Some(plan);
        }

        // Streaming `--lazy-proofs` mode: used whenever `--olean-cache` is absent, OR on a
        // completely cold cache (`hits == 0`) so cold `--lazy-proofs --olean-cache` preserves
        // low wave-streaming RSS while populating verified Merkle certs on `Accepted`.
        // When partial cache hits exist (`hits > 0`), fall through to the incremental loader
        // which already elides all cached theorem bodies and checks only dirty modules.
        if cli.lazy_proofs && olean_cache_plan.as_ref().is_none_or(|p| p.hits == 0) {
            actually_ran_lazy_proofs = true;
            let Some(search) = olean_search.as_ref() else {
                return (
                    KernelOutcome::Declined(
                        "--lazy-proofs requires at least one --olean module".to_string(),
                    ),
                    CheckStats::default(),
                    empty_audit_report(cli.allowed_axioms.as_deref(), &cli.check_axioms_of),
                    ReceiptData::default(),
                    wall_start.elapsed(),
                );
            };
            let caching_lazy = olean_cache_plan.is_some();
            let wave_budget_mib = cli.wave_budget_mib.unwrap_or(DEFAULT_LAZY_WAVE_BUDGET_MIB);
            let lazy_opts = LazyLoadOptions {
                base: LoadOptions::default(),
                wave_budget_bytes: wave_budget_mib * 1024 * 1024,
                include_private: true,
                prefetch_next_wave: eff_threads >= 2,
            };
            let config = CheckConfig {
                num_threads: eff_threads,
                policy,
                verify_cache_rate: cli.verify_cache_rate,
                session_budget_mib: cli.session_budget_mib.unwrap_or(0),
                ..CheckConfig::default()
            };
            let mut session = StreamingV2Session::new(config);
            let audit_needed = cli.allowed_axioms.is_some() || !cli.check_axioms_of.is_empty();
            let mut axiom_tracker = (receipt_summary_needed
                || audit_needed
                || !cli.kproof_files.is_empty()
                || cli.snapshot_out.is_some()
                || caching_lazy)
                .then(|| LazyAxiomTracker::new(track_theorem_val_deps || caching_lazy));
            let mut lazy_decl_origins: FxHashMap<NameId, usize> = FxHashMap::default();
            let mut lazy_extra_had_sorry = false;
            let mut lazy_blake3_parts: Vec<(String, ModulePartHashes)> = Vec::new();
            let mut hook_outcome: Option<KernelOutcome> = None;
            let mut partial_waves = 0usize;
            let mut partial_modules = 0usize;
            let mut partial_thms_stripped = 0usize;
            let mut partial_peak_exprs = 0usize;
            let mut partial_retained_exprs = 0usize;
            let mut partial_reclaimed_exprs = 0usize;

            let lazy_res = load_closure_lazy_with_two_phase_hooks_digests_and_origins(
                search,
                &cli.olean_modules,
                &lazy_opts,
                eff_threads,
                capture_olean_digests.then_some(&mut olean_digests),
                caching_lazy.then_some(&mut lazy_blake3_parts),
                caching_lazy.then_some(&mut lazy_decl_origins),
                |wave_arena, stage| match stage {
                    LazyWaveStage::Durable(dctx) => {
                        partial_waves = dctx.wave_index + 1;
                        partial_modules += dctx.module_names.len();
                        partial_retained_exprs = wave_arena.num_exprs();
                        partial_peak_exprs = partial_peak_exprs.max(partial_retained_exprs);

                        let durable_outcome =
                            session.verify_wave_durable(wave_arena, dctx.wave_decl_start);
                        if !matches!(durable_outcome, KernelOutcome::Accepted) {
                            hook_outcome = Some(durable_outcome);
                            return Err(KernelError::new(
                                "WAVE_VERIFICATION_FAILED",
                                "streaming durable wave verification failed",
                            ));
                        }
                        Ok(())
                    }
                    LazyWaveStage::Theorems(ctx) => {
                        let wave_peak = wave_arena.num_exprs();
                        partial_peak_exprs = partial_peak_exprs.max(wave_peak);
                        partial_retained_exprs = ctx.proof_ckpt_exprs;
                        partial_reclaimed_exprs += wave_peak.saturating_sub(ctx.proof_ckpt_exprs);

                        let mut wave_exact_deps = Vec::new();
                        let need_exact_deps = axiom_tracker
                            .as_ref()
                            .is_some_and(|t| t.track_theorem_val_deps);
                        let wave_outcome = session.verify_wave_theorems_with_extras_and_deps(
                            wave_arena,
                            ctx.wave_decl_start,
                            ctx.materialized_theorem_slots,
                            ctx.extra_theorems,
                            need_exact_deps.then_some(&mut wave_exact_deps),
                        );
                        if !matches!(wave_outcome, KernelOutcome::Accepted) {
                            hook_outcome = Some(wave_outcome);
                            return Err(KernelError::new(
                                "WAVE_VERIFICATION_FAILED",
                                "streaming theorem wave verification failed",
                            ));
                        }
                        partial_thms_stripped += ctx.materialized_theorem_slots.len();
                        if caching_lazy && !ctx.extra_theorems.is_empty() && !lazy_extra_had_sorry {
                            let mut sorry_slots: Vec<usize> = Vec::new();
                            for (idx, d) in wave_arena.decls.iter().enumerate() {
                                let is_demoted = axiom_tracker
                                    .as_ref()
                                    .is_some_and(|la| la.demoted_theorem_slots.contains(&idx));
                                if !is_demoted
                                    && matches!(d, Decl::Axiom { .. })
                                    && wave_arena.format_name(d.name()) == "sorryAx"
                                {
                                    sorry_slots.push(idx);
                                }
                            }
                            if !sorry_slots.is_empty() {
                                for ex in ctx.extra_theorems {
                                    if let Some(did) = wave_arena.get_decl_id(ex.name()) {
                                        let slot = did.0 as usize;
                                        if wave_exact_deps.iter().any(|(s, deps)| {
                                            *s == slot
                                                && deps.iter().any(|d| sorry_slots.contains(d))
                                        }) {
                                            lazy_extra_had_sorry = true;
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                        if let Some(tracker) = axiom_tracker.as_mut() {
                            tracker.record_wave_precomputed(wave_arena, &ctx, wave_exact_deps);
                        }
                        Ok(())
                    }
                },
            );

            let lazy_summary = match lazy_res {
                Ok((loaded, sum)) => {
                    arena = loaded;
                    lazy_stats = Some(LazyRunStats {
                        modules: sum.modules,
                        waves: sum.waves,
                        wave_budget_mib,
                        total_bytes: sum.total_bytes,
                        theorems_verified_and_stripped: sum.theorems_verified_and_stripped,
                        reclaimed_exprs: sum.total_exprs_reclaimed,
                        retained_exprs: sum.retained_expr_nodes,
                        peak_exprs: sum.peak_expr_nodes,
                        discovery_time: sum.discovery_time,
                        loading_time: sum.loading_time,
                    });
                    sum
                }
                Err(err) => {
                    let total_wall = wall_start.elapsed();
                    let stats = session.stats();
                    lazy_stats = Some(LazyRunStats {
                        modules: partial_modules,
                        waves: partial_waves,
                        wave_budget_mib,
                        total_bytes: 0,
                        theorems_verified_and_stripped: partial_thms_stripped,
                        reclaimed_exprs: partial_reclaimed_exprs,
                        retained_exprs: partial_retained_exprs,
                        peak_exprs: partial_peak_exprs,
                        discovery_time: Duration::ZERO,
                        loading_time: total_wall.saturating_sub(stats.dag_time + stats.check_time),
                    });
                    let outcome = hook_outcome.unwrap_or_else(|| loader_error_outcome(err));
                    return (
                        outcome,
                        stats,
                        empty_audit_report(cli.allowed_axioms.as_deref(), &cli.check_axioms_of),
                        ReceiptData::default(),
                        total_wall,
                    );
                }
            };

            let delta_decl_start = arena.num_decls();
            let mut all_upgraded_indices = Vec::new();
            let mut kproof_root_names = Vec::new();
            let mut extra_theorems = Vec::new();
            let mut outcome = KernelOutcome::Accepted;
            for path in &cli.kproof_files {
                let kproof_start = arena.num_decls();
                let kproof_bytes = match read_kproof_file_bounded(
                    Path::new(path),
                    DEFAULT_MAX_KPROOF_FILE_BYTES,
                ) {
                    Ok(bytes) => bytes,
                    Err(err) => {
                        outcome = loader_error_outcome(err);
                        break;
                    }
                };
                if full_receipt {
                    record_kproof_bytes_input(path, &kproof_bytes, &mut receipt_inputs);
                }
                if cli.snapshot_out.is_some() {
                    kproof_provenance.push(SnapshotInputProvenance {
                        module: snapshot_kproof_provenance_path(path),
                        kind: "kproof".to_string(),
                        ext: "kproof".to_string(),
                        bytes: kproof_bytes.len() as u64,
                        sha256: sha256_hex(&kproof_bytes),
                    });
                }
                let (kp_stats, merge_delta) = match load_kproof_overlay_daemon_with_demoted_bytes(
                    &kproof_bytes,
                    &mut arena,
                    &mut kproof_root_names,
                    axiom_tracker.as_ref().map(|t| &t.demoted_theorem_slots),
                ) {
                    Ok(loaded) => loaded,
                    Err(err) => {
                        outcome = loader_error_outcome(err);
                        break;
                    }
                };
                kproof_modules.push(kp_stats.header.module_name);
                kproof_parse_ms += kp_stats.parse_ms;
                let upgraded_indices: Vec<usize> = merge_delta
                    .upgraded_base_undo
                    .iter()
                    .map(|(idx, _)| *idx)
                    .collect();
                for &u in &upgraded_indices {
                    if u < delta_decl_start && !all_upgraded_indices.contains(&u) {
                        all_upgraded_indices.push(u);
                    }
                }
                if let Err(err) =
                    topo_sort_arena_range_with_upgrades(&mut arena, kproof_start, &upgraded_indices)
                {
                    outcome = KernelOutcome::Rejected(err);
                    break;
                }
                let kp_outcome = session.verify_wave_with_extras_and_policy(
                    &arena,
                    kproof_start,
                    &upgraded_indices,
                    &merge_delta.extra_theorems,
                    CheckPolicy::StrictArena,
                );
                extra_theorems.extend(merge_delta.extra_theorems);
                if !matches!(kp_outcome, KernelOutcome::Accepted) {
                    outcome = kp_outcome;
                    break;
                }
            }

            enforce_builtins_pin(&arena, cli.verify_builtins, &mut outcome);
            let need_name_map = !kproof_root_names.is_empty()
                || delta_decl_start < arena.num_decls()
                || !all_upgraded_indices.is_empty()
                || cli.allowed_axioms.is_some()
                || !cli.check_axioms_of.is_empty();
            let name_to_decls = need_name_map.then(|| build_name_to_decls(&arena));
            if let Some(ref map) = name_to_decls {
                enforce_kproof_compiler_axiom_gate(
                    &arena,
                    map,
                    &kproof_root_names,
                    Some(delta_decl_start),
                    &all_upgraded_indices,
                    axiom_tracker.as_ref(),
                    &extra_theorems,
                    &mut outcome,
                );
            }
            let (audit, receipt_data, total_wall) = finalize_audit_and_receipt(
                &arena,
                mode,
                &kproof_root_names,
                Some(delta_decl_start),
                &all_upgraded_indices,
                cli.allowed_axioms.as_deref(),
                &cli.check_axioms_of,
                axiom_tracker.as_ref(),
                &extra_theorems,
                name_to_decls.as_ref(),
                receipt_summary_needed,
                receipt_opts,
                wall_start,
                &mut outcome,
            );
            if cli.snapshot_out.is_some() && matches!(outcome, KernelOutcome::Accepted) {
                if !extra_theorems.is_empty() {
                    arena.extra_theorems.extend(extra_theorems);
                }
                if let Some(tracker) = axiom_tracker.as_ref() {
                    lazy_snapshot_meta =
                        Some(tracker.export_snapshot_meta(session.export_elided_proof_deps()));
                }
            }
            if matches!(outcome, KernelOutcome::Accepted) && cli.kproof_files.is_empty() {
                if let (Some(store), Some(plan)) =
                    (olean_cache_store.as_ref(), olean_cache_plan.as_mut())
                {
                    if populate_plan_part_hashes(
                        plan,
                        &lazy_blake3_parts,
                        &lazy_summary.load_order,
                        &lazy_summary.module_imports,
                    ) {
                        let pending = extract_per_module_cert_data(
                            &arena,
                            &lazy_decl_origins,
                            None,
                            plan,
                            axiom_tracker.as_ref(),
                            None,
                            lazy_summary.cross_module_upgrades,
                            &lazy_summary.extra_theorem_origins,
                            lazy_summary.extra_theorems_count,
                            lazy_summary.has_non_ancestor_extra_theorems || lazy_extra_had_sorry,
                            lazy_summary.has_cross_module_axiom_collision,
                        );
                        let certs = build_certs_to_write(plan, &pending);
                        if let Err(err) = store.save_certs_parallel(&certs, eff_threads) {
                            eprintln!("warning: olean-cache write failed: {err}");
                        }
                    }
                }
            }
            return (outcome, session.stats(), audit, receipt_data, total_wall);
        }

        if let Some(plan) = olean_cache_plan.as_mut() {
            let want_skip_theorems = cli.kproof_files.is_empty()
                && cli.check_axioms_of.is_empty()
                && cli.receipt_out.is_none()
                && cli.snapshot_out.is_none()
                && plan.hits > 0
                && plan.misses > 0
                && plan.root_modules.len() == 1;
            let load_res = load_cached_closure_arena(
                plan,
                want_skip_theorems,
                eff_threads,
                capture_olean_digests.then_some(&mut olean_digests),
            )
            .and_then(|(loaded, summary, inc_meta)| {
                if want_skip_theorems && inc_meta.needs_full_cached_theorems {
                    // Fail-closed guard: a cross-module collision touched `demoted_theorems` or
                    // upgraded an `Axiom -> Theorem` slot; re-decode with all cached theorem
                    // bodies intact (`demoted_theorems` empty) and force full kernel + cycle check.
                    drop(loaded);
                    olean_digests.clear();
                    load_cached_closure_arena(
                        plan,
                        false,
                        eff_threads,
                        capture_olean_digests.then_some(&mut olean_digests),
                    )
                    .map(|(reloaded, resummary, mut reinc)| {
                        reinc.needs_full_cached_theorems = true;
                        (reloaded, resummary, reinc)
                    })
                } else {
                    Ok((loaded, summary, inc_meta))
                }
            });
            match load_res {
                Ok((loaded, summary, inc_meta)) => {
                    arena = loaded;
                    load_summary = Some(summary);
                    incremental_meta = Some(inc_meta);
                }
                Err(err) => {
                    let total_wall = wall_start.elapsed();
                    return (
                        loader_error_outcome(err),
                        CheckStats::default(),
                        empty_audit_report(cli.allowed_axioms.as_deref(), &cli.check_axioms_of),
                        ReceiptData::default(),
                        total_wall,
                    );
                }
            }
        } else if let Some(search) = olean_search.as_ref() {
            let load_res = load_olean_base(
                search,
                &cli.olean_modules,
                cli.public_only,
                eff_threads,
                capture_olean_digests.then_some(&mut olean_digests),
            );
            match load_res {
                Ok((loaded, summary)) => {
                    arena = loaded;
                    load_summary = Some(summary);
                }
                Err(err) => {
                    let total_wall = wall_start.elapsed();
                    return (
                        loader_error_outcome(err),
                        CheckStats::default(),
                        empty_audit_report(cli.allowed_axioms.as_deref(), &cli.check_axioms_of),
                        ReceiptData::default(),
                        total_wall,
                    );
                }
            }
        }

        let mut kproof_root_names = Vec::new();
        if mode == RunMode::OleanAndKProof {
            // Under `--sandbox-strict`, pre-read all `.kproof` inputs into memory BEFORE activating
            // the zero-filesystem Landlock+seccomp sandbox so neither base verification nor `.kproof`
            // overlay decoding/verification can perform any `open`/`openat` syscall.
            let mut preloaded_kproofs: Option<Vec<Result<Vec<u8>, KernelError>>> =
                if cli.sandbox_strict {
                    let loaded: Vec<Result<Vec<u8>, KernelError>> = cli
                        .kproof_files
                        .iter()
                        .map(|path| {
                            read_kproof_file_bounded(Path::new(path), DEFAULT_MAX_KPROOF_FILE_BYTES)
                        })
                        .collect();
                    if let Err(msg) = sandbox_linux::apply_strict_sandbox() {
                        eprintln!("error: {msg}");
                        process::exit(2);
                    }
                    Some(loaded)
                } else {
                    None
                };

            // Layered policy: verify base `.olean` closure under `policy` (default `OleanLibrary`)
            // OR restore pre-verified `.flksnap` snapshot directly without re-checking base decls,
            // then strictly verify every untrusted `.kproof` delta declaration and upgraded base
            // theorem under `CheckPolicy::StrictArena`.
            let base_config = CheckConfig {
                num_threads: eff_threads,
                policy,
                verify_cache_rate: cli.verify_cache_rate,
                session_budget_mib: cli.session_budget_mib.unwrap_or(0),
                ..CheckConfig::default()
            };
            let loaded_lazy_tracker = lazy_snapshot_meta
                .as_ref()
                .map(LazyAxiomTracker::from_snapshot_meta);
            let mut pending_base_certs: Option<PendingCertBuildData> = None;
            let mut session = if loaded_snapshot_policy.is_some() {
                let elided_deps_slice: &[(u32, Vec<u32>)] = lazy_snapshot_meta
                    .as_ref()
                    .map_or(&[], |m| m.elided_proof_deps.as_slice());
                let (session_res, base_stats) = V2Session::from_verified_snapshot_with_elided_deps(
                    &arena,
                    base_config,
                    elided_deps_slice,
                );
                match session_res {
                    Ok(v2) => v2,
                    Err(mut base_outcome) => {
                        let (audit, receipt_data, total_wall) = finalize_audit_and_receipt(
                            &arena,
                            mode,
                            &kproof_root_names,
                            None,
                            &[],
                            cli.allowed_axioms.as_deref(),
                            &cli.check_axioms_of,
                            loaded_lazy_tracker.as_ref(),
                            &[],
                            None,
                            receipt_summary_needed,
                            receipt_opts,
                            wall_start,
                            &mut base_outcome,
                        );
                        return (base_outcome, base_stats, audit, receipt_data, total_wall);
                    }
                }
            } else {
                if let Err(err) = prepare_olean_arena_order(
                    &mut arena,
                    load_summary.as_ref(),
                    cli.olean_modules.len() == 1,
                ) {
                    let total_wall = wall_start.elapsed();
                    let (outcome, stats, audit, receipt_data) = fail_loaded_arena(
                        &arena,
                        mode,
                        &kproof_root_names,
                        None,
                        &[],
                        cli.allowed_axioms.as_deref(),
                        &cli.check_axioms_of,
                        None,
                        &[],
                        receipt_summary_needed,
                        receipt_opts,
                        err,
                    );
                    return (outcome, stats, audit, receipt_data, total_wall);
                }
                if let (Some(plan), Some(inc)) =
                    (olean_cache_plan.as_ref(), incremental_meta.as_ref())
                {
                    let base_already_verified = plan.all_cached_fast_path().is_some()
                        && !inc.has_unverified_extra_theorems
                        && inc.cross_module_upgrades == 0
                        && !inc.needs_full_cached_theorems;
                    let can_use_subset = plan.hits > 0
                        && plan.misses > 0
                        && !inc.has_unverified_extra_theorems
                        && inc.cross_module_upgrades == 0
                        && !inc.needs_full_cached_theorems;
                    if !base_already_verified {
                        pending_base_certs = Some(extract_per_module_cert_data(
                            &arena,
                            &inc.decl_origin_by_name,
                            Some(&inc.decl_extra_owners),
                            plan,
                            None,
                            None,
                            inc.cross_module_upgrades,
                            &inc.extra_theorem_origins,
                            0,
                            inc.has_non_ancestor_extra_theorems,
                            inc.has_cross_module_axiom_collision,
                        ));
                    }
                    if base_already_verified {
                        match V2Session::from_verified_snapshot(&arena, base_config) {
                            (Ok(v2), _) => v2,
                            (Err(mut snap_outcome), snap_stats) => {
                                let (audit, receipt_data, total_wall) = finalize_audit_and_receipt(
                                    &arena,
                                    mode,
                                    &kproof_root_names,
                                    None,
                                    &[],
                                    cli.allowed_axioms.as_deref(),
                                    &cli.check_axioms_of,
                                    None,
                                    &[],
                                    None,
                                    receipt_summary_needed,
                                    receipt_opts,
                                    wall_start,
                                    &mut snap_outcome,
                                );
                                return (snap_outcome, snap_stats, audit, receipt_data, total_wall);
                            }
                        }
                    } else if can_use_subset {
                        let (mut base_outcome, base_stats) =
                            check_arena_v2_subset(&arena, base_config, &inc.dirty_decl_names);
                        if !matches!(base_outcome, KernelOutcome::Accepted) {
                            let (audit, receipt_data, total_wall) = finalize_audit_and_receipt(
                                &arena,
                                mode,
                                &kproof_root_names,
                                None,
                                &[],
                                cli.allowed_axioms.as_deref(),
                                &cli.check_axioms_of,
                                None,
                                &[],
                                None,
                                receipt_summary_needed,
                                receipt_opts,
                                wall_start,
                                &mut base_outcome,
                            );
                            return (base_outcome, base_stats, audit, receipt_data, total_wall);
                        }
                        match V2Session::from_verified_snapshot(&arena, base_config) {
                            (Ok(v2), _) => v2,
                            (Err(mut snap_outcome), snap_stats) => {
                                let (audit, receipt_data, total_wall) = finalize_audit_and_receipt(
                                    &arena,
                                    mode,
                                    &kproof_root_names,
                                    None,
                                    &[],
                                    cli.allowed_axioms.as_deref(),
                                    &cli.check_axioms_of,
                                    None,
                                    &[],
                                    None,
                                    receipt_summary_needed,
                                    receipt_opts,
                                    wall_start,
                                    &mut snap_outcome,
                                );
                                return (snap_outcome, snap_stats, audit, receipt_data, total_wall);
                            }
                        }
                    } else {
                        let mut v2 = StreamingV2Session::new(base_config);
                        let base_outcome = v2.verify_wave_with_extras_and_policy(
                            &arena,
                            0,
                            &[],
                            &arena.extra_theorems,
                            policy,
                        );
                        let base_stats = v2.stats();
                        if !matches!(base_outcome, KernelOutcome::Accepted) {
                            let mut base_outcome = base_outcome;
                            let (audit, receipt_data, total_wall) = finalize_audit_and_receipt(
                                &arena,
                                mode,
                                &kproof_root_names,
                                None,
                                &[],
                                cli.allowed_axioms.as_deref(),
                                &cli.check_axioms_of,
                                None,
                                &[],
                                None,
                                receipt_summary_needed,
                                receipt_opts,
                                wall_start,
                                &mut base_outcome,
                            );
                            return (base_outcome, base_stats, audit, receipt_data, total_wall);
                        }
                        v2
                    }
                } else {
                    let mut v2 = StreamingV2Session::new(base_config);
                    let base_outcome = v2.verify_wave_with_extras_and_policy(
                        &arena,
                        0,
                        &[],
                        &arena.extra_theorems,
                        policy,
                    );
                    let base_stats = v2.stats();
                    if !matches!(base_outcome, KernelOutcome::Accepted) {
                        let mut base_outcome = base_outcome;
                        let (audit, receipt_data, total_wall) = finalize_audit_and_receipt(
                            &arena,
                            mode,
                            &kproof_root_names,
                            None,
                            &[],
                            cli.allowed_axioms.as_deref(),
                            &cli.check_axioms_of,
                            None,
                            &[],
                            None,
                            receipt_summary_needed,
                            receipt_opts,
                            wall_start,
                            &mut base_outcome,
                        );
                        return (base_outcome, base_stats, audit, receipt_data, total_wall);
                    }
                    v2
                }
            };

            // Soundness guard (P1-1): under `--verify-builtins`, never persist base `.olean`
            // certs stamped `verify_builtins=true` unless the base-only `.olean` closure
            // independently passes `enforce_builtins_pin` BEFORE `.kproof` overlay declarations
            // are appended (otherwise a partial base like `Quot`-only would be poisoned into
            // falsely accepting standalone). The combined `OleanAndKProof` run still proceeds
            // so `.kproof` overlays supplying companion builtin declarations behave identically
            // to uncached mode.
            let would_write_base_certs = olean_cache_plan.as_ref().is_some_and(|p| {
                p.misses > 0 || (p.closure_merkle.is_some() && p.closure_cert.is_none())
            });
            if cli.verify_builtins && pending_base_certs.is_some() && would_write_base_certs {
                let mut base_pin_outcome = KernelOutcome::Accepted;
                enforce_builtins_pin(&arena, true, &mut base_pin_outcome);
                if !matches!(base_pin_outcome, KernelOutcome::Accepted) {
                    pending_base_certs = None;
                }
            }

            let base_decl_len = arena.num_decls();
            let mut all_upgraded_indices: Vec<usize> = Vec::new();
            let mut all_extra_theorems: Vec<Decl> = Vec::new();
            let mut preloaded_iter = preloaded_kproofs.take().map(Vec::into_iter);
            for path in &cli.kproof_files {
                let raw_res = if let Some(iter) = preloaded_iter.as_mut() {
                    iter.next().unwrap_or_else(|| {
                        Err(KernelError::new(
                            "KPROOF_IO",
                            format!("missing preloaded kproof buffer for `{path}`"),
                        ))
                    })
                } else {
                    read_kproof_file_bounded(Path::new(path), DEFAULT_MAX_KPROOF_FILE_BYTES)
                };
                let load_res = raw_res.and_then(|kproof_bytes| {
                    if full_receipt {
                        record_kproof_bytes_input(path, &kproof_bytes, &mut receipt_inputs);
                    }
                    if cli.snapshot_out.is_some() {
                        kproof_provenance.push(SnapshotInputProvenance {
                            module: snapshot_kproof_provenance_path(path),
                            kind: "kproof".to_string(),
                            ext: "kproof".to_string(),
                            bytes: kproof_bytes.len() as u64,
                            sha256: sha256_hex(&kproof_bytes),
                        });
                    }
                    load_kproof_overlay_daemon_with_demoted_bytes(
                        &kproof_bytes,
                        &mut arena,
                        &mut kproof_root_names,
                        loaded_lazy_tracker
                            .as_ref()
                            .map(|t| &t.demoted_theorem_slots),
                    )
                });
                match load_res {
                    Ok((kp_stats, merge_delta)) => {
                        kproof_modules.push(kp_stats.header.module_name);
                        kproof_parse_ms += kp_stats.parse_ms;
                        for (idx, _) in merge_delta.upgraded_base_undo {
                            if idx < base_decl_len && !all_upgraded_indices.contains(&idx) {
                                all_upgraded_indices.push(idx);
                            }
                        }
                        all_extra_theorems.extend(merge_delta.extra_theorems);
                    }
                    Err(err) => {
                        let total_wall = wall_start.elapsed();
                        let (outcome, stats, audit, receipt_data) = fail_loaded_arena(
                            &arena,
                            mode,
                            &kproof_root_names,
                            Some(base_decl_len),
                            &all_upgraded_indices,
                            cli.allowed_axioms.as_deref(),
                            &cli.check_axioms_of,
                            loaded_lazy_tracker.as_ref(),
                            &all_extra_theorems,
                            receipt_summary_needed,
                            receipt_opts,
                            err,
                        );
                        return (outcome, stats, audit, receipt_data, total_wall);
                    }
                }
            }

            if let Err(err) = topo_sort_arena_range_with_upgrades(
                &mut arena,
                base_decl_len,
                &all_upgraded_indices,
            ) {
                let total_wall = wall_start.elapsed();
                let (outcome, stats, audit, receipt_data) = fail_loaded_arena(
                    &arena,
                    mode,
                    &kproof_root_names,
                    Some(base_decl_len),
                    &all_upgraded_indices,
                    cli.allowed_axioms.as_deref(),
                    &cli.check_axioms_of,
                    loaded_lazy_tracker.as_ref(),
                    &all_extra_theorems,
                    receipt_summary_needed,
                    receipt_opts,
                    err,
                );
                return (outcome, stats, audit, receipt_data, total_wall);
            }

            let mut outcome = session.verify_wave_with_extras_and_policy(
                &arena,
                base_decl_len,
                &all_upgraded_indices,
                &all_extra_theorems,
                CheckPolicy::StrictArena,
            );
            let stats = session.stats();
            enforce_builtins_pin(&arena, cli.verify_builtins, &mut outcome);
            let name_to_decls = build_name_to_decls(&arena);
            enforce_kproof_compiler_axiom_gate(
                &arena,
                &name_to_decls,
                &kproof_root_names,
                Some(base_decl_len),
                &all_upgraded_indices,
                loaded_lazy_tracker.as_ref(),
                &all_extra_theorems,
                &mut outcome,
            );
            let (audit, receipt_data, total_wall) = finalize_audit_and_receipt(
                &arena,
                mode,
                &kproof_root_names,
                Some(base_decl_len),
                &all_upgraded_indices,
                cli.allowed_axioms.as_deref(),
                &cli.check_axioms_of,
                loaded_lazy_tracker.as_ref(),
                &all_extra_theorems,
                Some(&name_to_decls),
                receipt_summary_needed,
                receipt_opts,
                wall_start,
                &mut outcome,
            );
            save_olean_cache_certs_if_accepted(
                &outcome,
                olean_cache_store.as_ref(),
                olean_cache_plan.as_ref(),
                pending_base_certs.as_ref(),
                eff_threads,
            );
            if matches!(outcome, KernelOutcome::Accepted) && cli.snapshot_out.is_some() {
                if !all_extra_theorems.is_empty() {
                    arena.extra_theorems.extend(all_extra_theorems);
                }
                if let Some(tracker) = loaded_lazy_tracker.as_ref() {
                    lazy_snapshot_meta =
                        Some(tracker.export_snapshot_meta(session.export_elided_proof_deps()));
                }
            }
            return (outcome, stats, audit, receipt_data, total_wall);
        }

        for path in &cli.kproof_files {
            let load_res = read_kproof_file_bounded(Path::new(path), DEFAULT_MAX_KPROOF_FILE_BYTES)
                .and_then(|kproof_bytes| {
                    if full_receipt {
                        record_kproof_bytes_input(path, &kproof_bytes, &mut receipt_inputs);
                    }
                    load_kproof_overlay_bytes(&kproof_bytes, &mut arena, &mut kproof_root_names)
                });
            match load_res {
                Ok(kp_stats) => {
                    kproof_modules.push(kp_stats.header.module_name);
                    kproof_parse_ms += kp_stats.parse_ms;
                }
                Err(err) => {
                    let total_wall = wall_start.elapsed();
                    let (outcome, stats, audit, receipt_data) = fail_loaded_arena(
                        &arena,
                        mode,
                        &kproof_root_names,
                        None,
                        &[],
                        cli.allowed_axioms.as_deref(),
                        &cli.check_axioms_of,
                        None,
                        &[],
                        receipt_summary_needed,
                        receipt_opts,
                        err,
                    );
                    return (outcome, stats, audit, receipt_data, total_wall);
                }
            }
        }

        if let Err(err) = prepare_olean_arena_order(
            &mut arena,
            load_summary.as_ref(),
            mode == RunMode::Olean && cli.olean_modules.len() == 1,
        ) {
            let total_wall = wall_start.elapsed();
            let (outcome, stats, audit, receipt_data) = fail_loaded_arena(
                &arena,
                mode,
                &kproof_root_names,
                None,
                &[],
                cli.allowed_axioms.as_deref(),
                &cli.check_axioms_of,
                None,
                &[],
                receipt_summary_needed,
                receipt_opts,
                err,
            );
            return (outcome, stats, audit, receipt_data, total_wall);
        }

        arena.finalize_readonly();
        arena.drop_expr_intern_tables();
        if cli.sandbox_strict {
            if let Err(msg) = sandbox_linux::apply_strict_sandbox() {
                eprintln!("error: {msg}");
                process::exit(2);
            }
        }
        let config = CheckConfig {
            num_threads: eff_threads,
            policy,
            verify_cache_rate: cli.verify_cache_rate,
            session_budget_mib: cli.session_budget_mib.unwrap_or(0),
            ..CheckConfig::default()
        };
        // Standalone `--kproof` enforces the compiler-axiom decline gate once up front so both
        // consuming and non-consuming (`--snapshot-out`) paths share a single source of truth.
        let mut pre_kproof_outcome = KernelOutcome::Accepted;
        if mode == RunMode::KProof {
            let name_to_decls = build_name_to_decls(&arena);
            enforce_kproof_compiler_axiom_gate(
                &arena,
                &name_to_decls,
                &kproof_root_names,
                Some(0),
                &[],
                None,
                &[],
                &mut pre_kproof_outcome,
            );
        }
        // Build demoted-theorem tracker and cached-sorry seeds for incremental `.olean` runs
        // whose cached modules elided `Decl::Theorem` proof bodies. Never hide any axiom slot
        // when `needs_full_cached_theorems` fired (re-decode already cleared demoted stubs).
        let demoted_tracker: Option<LazyAxiomTracker> = incremental_meta.as_ref().and_then(|inc| {
            if inc.demoted_theorems.is_empty() || inc.needs_full_cached_theorems {
                return None;
            }
            let mut tracker = LazyAxiomTracker::new(false);
            for (idx, decl) in arena.decls.iter().enumerate() {
                if inc.demoted_theorems.contains(&decl.name()) {
                    tracker.demoted_theorem_slots.insert(idx);
                }
            }
            Some(tracker)
        });
        let cached_sorry_seeds = olean_cache_plan
            .as_ref()
            .map(OleanCachePlan::cached_sorry_seeds)
            .filter(|s| !s.is_empty());
        let pending_certs: Option<PendingCertBuildData> = if let (Some(plan), Some(inc)) =
            (olean_cache_plan.as_ref(), incremental_meta.as_ref())
        {
            Some(extract_per_module_cert_data(
                &arena,
                &inc.decl_origin_by_name,
                Some(&inc.decl_extra_owners),
                plan,
                demoted_tracker.as_ref(),
                cached_sorry_seeds.as_ref(),
                inc.cross_module_upgrades,
                &inc.extra_theorem_origins,
                0,
                inc.has_non_ancestor_extra_theorems,
                inc.has_cross_module_axiom_collision,
            ))
        } else {
            None
        };
        let use_subset_check = olean_cache_plan.as_ref().is_some_and(|p| p.hits > 0)
            && incremental_meta.as_ref().is_some_and(|inc| {
                !inc.needs_full_cached_theorems
                    && inc.cross_module_upgrades == 0
                    && !inc.has_unverified_extra_theorems
            });

        // When `--snapshot-out` is not requested, always verify in consuming mode and run
        // zero-copy `verify_builtins_view` strictly inside the post-check callback (after kernel
        // verification returns `Accepted` and `first_decline.is_none()`), so `AuditEval` never
        // touches an unverified arena and no temporary `GlobalArena` copy is allocated.
        let can_consume = cli.snapshot_out.is_none();
        if can_consume && use_subset_check {
            let mut pre_audit_outcome = pre_kproof_outcome;
            let audit = audit_axioms_with_lazy(
                &arena,
                mode,
                &kproof_root_names,
                None,
                &[],
                cli.allowed_axioms.as_deref(),
                &cli.check_axioms_of,
                demoted_tracker.as_ref(),
                &[],
                None,
                &mut pre_audit_outcome,
            );
            let receipt_data = if receipt_summary_needed {
                collect_receipt_data_with_sorry_seeds(
                    &arena,
                    mode,
                    &kproof_root_names,
                    None,
                    &[],
                    &cli.check_axioms_of,
                    demoted_tracker.as_ref(),
                    &[],
                    audit.as_ref(),
                    receipt_opts,
                    cached_sorry_seeds.as_ref(),
                )
            } else {
                ReceiptData::default()
            };
            let verify_builtins_flag = cli.verify_builtins;
            let dirty_names = &incremental_meta
                .as_ref()
                .expect("incremental_meta present when olean_cache_plan hits > 0")
                .dirty_decl_names;
            let (mut outcome, mut stats) = check_arena_v2_subset_consuming_with_post_check(
                &mut arena,
                config,
                dirty_names,
                |view| {
                    if verify_builtins_flag {
                        verify_builtins_view(view).map(|_| ())
                    } else {
                        Ok(())
                    }
                },
            );
            if matches!(outcome, KernelOutcome::Accepted) {
                if stats.safe_checked == 0 {
                    if let Some(plan) = olean_cache_plan.as_ref().filter(|p| p.misses == 0) {
                        if let Some(cert) = plan.all_cached_fast_path() {
                            stats.safe_checked =
                                usize::try_from(cert.closure_safe_checked).unwrap_or(usize::MAX);
                        } else if let Some(pending) = pending_certs.as_ref() {
                            stats.safe_checked =
                                usize::try_from(pending.total_safe_checked()).unwrap_or(usize::MAX);
                        }
                    }
                }
                outcome = pre_audit_outcome;
            }
            save_olean_cache_certs_if_accepted(
                &outcome,
                olean_cache_store.as_ref(),
                olean_cache_plan.as_ref(),
                pending_certs.as_ref(),
                eff_threads,
            );
            let total_wall = wall_start.elapsed();
            (outcome, stats, audit, receipt_data, total_wall)
        } else if can_consume {
            let mut pre_audit_outcome = pre_kproof_outcome;
            let audit = audit_axioms_with_lazy(
                &arena,
                mode,
                &kproof_root_names,
                None,
                &[],
                cli.allowed_axioms.as_deref(),
                &cli.check_axioms_of,
                demoted_tracker.as_ref(),
                &[],
                None,
                &mut pre_audit_outcome,
            );
            let receipt_data = if receipt_summary_needed {
                collect_receipt_data_with_sorry_seeds(
                    &arena,
                    mode,
                    &kproof_root_names,
                    None,
                    &[],
                    &cli.check_axioms_of,
                    demoted_tracker.as_ref(),
                    &[],
                    audit.as_ref(),
                    receipt_opts,
                    cached_sorry_seeds.as_ref(),
                )
            } else {
                ReceiptData::default()
            };
            let verify_builtins_flag = cli.verify_builtins;
            let (mut outcome, stats) =
                check_arena_v2_consuming_with_post_check(&mut arena, config, |view| {
                    if verify_builtins_flag {
                        verify_builtins_view(view).map(|_| ())
                    } else {
                        Ok(())
                    }
                });
            if matches!(outcome, KernelOutcome::Accepted) {
                outcome = pre_audit_outcome;
            }
            save_olean_cache_certs_if_accepted(
                &outcome,
                olean_cache_store.as_ref(),
                olean_cache_plan.as_ref(),
                pending_certs.as_ref(),
                eff_threads,
            );
            let total_wall = wall_start.elapsed();
            (outcome, stats, audit, receipt_data, total_wall)
        } else if use_subset_check {
            let dirty_names = &incremental_meta
                .as_ref()
                .expect("incremental_meta present when olean_cache_plan hits > 0")
                .dirty_decl_names;
            let (mut outcome, mut stats) = check_arena_v2_subset(&arena, config, dirty_names);
            enforce_builtins_pin(&arena, cli.verify_builtins, &mut outcome);
            if matches!(outcome, KernelOutcome::Accepted) {
                if stats.safe_checked == 0 {
                    if let Some(plan) = olean_cache_plan.as_ref().filter(|p| p.misses == 0) {
                        if let Some(cert) = plan.all_cached_fast_path() {
                            stats.safe_checked =
                                usize::try_from(cert.closure_safe_checked).unwrap_or(usize::MAX);
                        } else if let Some(pending) = pending_certs.as_ref() {
                            stats.safe_checked =
                                usize::try_from(pending.total_safe_checked()).unwrap_or(usize::MAX);
                        }
                    }
                }
                outcome = pre_kproof_outcome;
            }
            let (audit, receipt_data, total_wall) = finalize_audit_and_receipt(
                &arena,
                mode,
                &kproof_root_names,
                None,
                &[],
                cli.allowed_axioms.as_deref(),
                &cli.check_axioms_of,
                demoted_tracker.as_ref(),
                &[],
                None,
                receipt_summary_needed,
                receipt_opts,
                wall_start,
                &mut outcome,
            );
            save_olean_cache_certs_if_accepted(
                &outcome,
                olean_cache_store.as_ref(),
                olean_cache_plan.as_ref(),
                pending_certs.as_ref(),
                eff_threads,
            );
            (outcome, stats, audit, receipt_data, total_wall)
        } else {
            let (mut outcome, stats) = check_arena_v2(&arena, config);
            enforce_builtins_pin(&arena, cli.verify_builtins, &mut outcome);
            if matches!(outcome, KernelOutcome::Accepted) {
                outcome = pre_kproof_outcome;
            }
            let (audit, receipt_data, total_wall) = finalize_audit_and_receipt(
                &arena,
                mode,
                &kproof_root_names,
                None,
                &[],
                cli.allowed_axioms.as_deref(),
                &cli.check_axioms_of,
                demoted_tracker.as_ref(),
                &[],
                None,
                receipt_summary_needed,
                receipt_opts,
                wall_start,
                &mut outcome,
            );
            save_olean_cache_certs_if_accepted(
                &outcome,
                olean_cache_store.as_ref(),
                olean_cache_plan.as_ref(),
                pending_certs.as_ref(),
                eff_threads,
            );
            (outcome, stats, audit, receipt_data, total_wall)
        }
    })();

    let effective_public_only =
        cli.public_only || (loaded_snapshot_flags & SNAPSHOT_FLAG_PUBLIC_ONLY) != 0;
    let snapshot_lazy_elided =
        actually_ran_lazy_proofs || (loaded_snapshot_flags & SNAPSHOT_FLAG_LAZY_ELIDED_PROOFS) != 0;
    let effective_lazy_proofs =
        cli.lazy_proofs || (loaded_snapshot_flags & SNAPSHOT_FLAG_LAZY_ELIDED_PROOFS) != 0;

    if let Some(out_path) = cli.snapshot_out.as_deref() {
        if matches!(outcome, KernelOutcome::Accepted) {
            let mut prov: Vec<SnapshotInputProvenance> = if !snapshot_provenance.is_empty() {
                snapshot_provenance
            } else {
                olean_digests
                    .iter()
                    .map(SnapshotInputProvenance::from)
                    .collect()
            };
            prov.extend(kproof_provenance);
            let snap_modules: Vec<String> = if effective_modules.is_empty() {
                kproof_modules.clone()
            } else {
                effective_modules.clone()
            };
            let mut snap_flags = loaded_snapshot_flags
                & (SNAPSHOT_FLAG_LAZY_ELIDED_PROOFS | SNAPSHOT_FLAG_PUBLIC_ONLY);
            if snapshot_lazy_elided {
                snap_flags |= SNAPSHOT_FLAG_LAZY_ELIDED_PROOFS;
            }
            if effective_public_only {
                snap_flags |= SNAPSHOT_FLAG_PUBLIC_ONLY;
            }
            let save_opts = SnapshotSaveOptions {
                policy,
                flags: snap_flags,
                modules: &snap_modules,
                provenance: &prov,
                threads: eff_threads,
            };
            let save_res = if (snap_flags & SNAPSHOT_FLAG_LAZY_ELIDED_PROOFS) != 0
                && lazy_snapshot_meta.is_none()
            {
                // Preserve legacy v1 lazy-snapshot fail-closed guard when re-saving a v1 lazy snapshot.
                save_snapshot_file(Path::new(out_path), &arena, &save_opts)
            } else {
                save_snapshot_v2_file(
                    Path::new(out_path),
                    &arena,
                    &save_opts,
                    lazy_snapshot_meta.as_ref(),
                )
            };
            if let Err(err) = save_res {
                outcome = KernelOutcome::Rejected(err);
            }
        }
    }

    if full_receipt {
        append_olean_digests_to_receipt(olean_digests, &mut receipt_inputs);
    }

    let label = build_run_label(mode, &effective_modules, &cli.kproof_files, &kproof_modules);
    let report = RunReport {
        mode,
        label: &label,
        modules: &effective_modules,
        kproof_files: &cli.kproof_files,
        kproof_modules: &kproof_modules,
        kproof_parse_ms,
        threads: eff_threads,
        policy,
        public_only: effective_public_only,
        lazy_proofs: effective_lazy_proofs,
        snapshot_loaded: cli.snapshot_in.is_some(),
        verifier_flags: &verifier_flags,
        load_summary: load_summary.as_ref(),
        lazy_stats: lazy_stats.as_ref(),
        olean_cache_stats,
        stats: &stats,
        total_wall,
        rss_mib: peak_rss_mib(),
        outcome: &outcome,
        allowed_axioms: cli.allowed_axioms.as_deref(),
        used_axioms: audit.as_ref().map(|a| a.used_axioms.as_slice()),
        disallowed_axioms: audit.as_ref().and_then(|a| a.disallowed_axioms.as_deref()),
        checked_axiom_roots: audit.as_ref().map(|a| a.checked_axiom_roots),
        receipt_inputs: &receipt_inputs,
        receipt_targets: &receipt_data.targets,
        receipt_axioms: &receipt_data.axioms,
        receipt_sorry_declarations: &receipt_data.sorry_declarations,
    };
    finish_run(cli, &report);
}

fn save_olean_cache_certs_if_accepted(
    outcome: &KernelOutcome,
    store: Option<&OleanCacheStore>,
    plan: Option<&OleanCachePlan>,
    pending: Option<&PendingCertBuildData>,
    threads: usize,
) {
    if !matches!(outcome, KernelOutcome::Accepted) {
        return;
    }
    if let (Some(store), Some(plan), Some(pending)) = (store, plan, pending) {
        let certs = build_certs_to_write(plan, pending);
        if let Err(err) = store.save_certs_parallel(&certs, threads) {
            eprintln!("warning: olean-cache write failed: {err}");
        }
    }
}
