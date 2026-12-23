//! Shared `.flksnap` snapshot and `.olean` closure base environment loaders used by both
//! one-shot verification (`runner.rs`) and the persistent `--serve-kproof` daemon (`daemon.rs`).

use std::path::{Path, PathBuf};

use flk_frontend::parse::olean_fast::{
    load_module_closure_parallel, load_module_closure_parallel_with_digests,
};
use flk_frontend::parse::olean_loader::{
    LoadOptions, LoadedInputDigest, ModuleClosureSummary, OleanSearchPath,
};
use flk_frontend::parse::olean_private::{
    load_module_closure_with_private, load_module_closure_with_private_with_digests,
};
use flk_frontend::receipt::ReceiptInput;
use flk_frontend::snapshot::{
    load_snapshot_file, load_snapshot_file_with_digest, verify_snapshot_inputs_with_roots,
    SnapshotInputProvenance, SnapshotLazyMeta,
};
use flk_ir::arena::intern::GlobalArena;
use flk_ir::types::{KernelError, KernelOutcome};
use flk_kernel::decl::{topo_sort_olean_arena, validate_inductive_block_spans};
use flk_kernel::CheckPolicy;

use crate::args::{build_search_path, CliArgs};
use crate::report::record_snapshot_inputs_to_receipt;

pub(crate) struct LoadedSnapshotBase {
    pub(crate) arena: GlobalArena,
    pub(crate) policy: CheckPolicy,
    pub(crate) meta_policy: CheckPolicy,
    pub(crate) flags: u32,
    pub(crate) modules: Vec<String>,
    pub(crate) provenance: Vec<SnapshotInputProvenance>,
    pub(crate) lazy_meta: Option<SnapshotLazyMeta>,
}

pub(crate) fn loader_error_outcome(err: KernelError) -> KernelOutcome {
    if matches!(err.code, "kproof_io" | "olean_io") {
        KernelOutcome::Declined(err.to_string())
    } else {
        KernelOutcome::Rejected(err)
    }
}

pub(crate) fn prepare_olean_arena_order(
    arena: &mut GlobalArena,
    load_summary: Option<&ModuleClosureSummary>,
    single_root_olean: bool,
) -> Result<(), KernelError> {
    if single_root_olean
        && load_summary.is_some_and(|s| s.pre_sorted && s.cross_module_upgrades == 0)
    {
        validate_inductive_block_spans(arena)
    } else {
        topo_sort_olean_arena(arena)
    }
}

/// Load a `.flksnap` snapshot file, enforce `StrictArena` policy compatibility, optionally
/// record receipt input provenance, and optionally re-hash recorded source provenance.
pub(crate) fn load_snapshot_base(
    snap_path: &str,
    cli: &CliArgs,
    eff_threads: usize,
    verify_kproof_roots: &[PathBuf],
    receipt_inputs: Option<&mut Vec<ReceiptInput>>,
    check_lazy_compat: impl FnOnce(u32, Option<&SnapshotLazyMeta>) -> Result<(), KernelError>,
) -> Result<LoadedSnapshotBase, KernelError> {
    let loaded_snap = if let Some(inputs) = receipt_inputs {
        let (snap, snap_bytes, snap_sha256) =
            load_snapshot_file_with_digest(Path::new(snap_path), eff_threads)?;
        record_snapshot_inputs_to_receipt(
            snap_path,
            snap_bytes,
            snap_sha256,
            &snap.meta.provenance,
            inputs,
        );
        snap
    } else {
        load_snapshot_file(Path::new(snap_path), eff_threads)?
    };

    if cli.policy == Some(CheckPolicy::StrictArena)
        && loaded_snap.meta.policy == CheckPolicy::OleanLibrary
    {
        return Err(KernelError::new(
            "SNAPSHOT_POLICY_MISMATCH",
            "cannot load an OleanLibrary .flksnap under --strict-arena",
        ));
    }

    check_lazy_compat(loaded_snap.meta.flags, loaded_snap.lazy_meta.as_ref())?;

    if cli.verify_snapshot_inputs {
        let search = build_search_path(&cli.lean_paths);
        verify_snapshot_inputs_with_roots(
            &loaded_snap.meta.provenance,
            &search,
            verify_kproof_roots,
            eff_threads,
        )?;
    }

    let policy = cli.policy.unwrap_or(loaded_snap.meta.policy);
    Ok(LoadedSnapshotBase {
        arena: loaded_snap.arena,
        policy,
        meta_policy: loaded_snap.meta.policy,
        flags: loaded_snap.meta.flags,
        modules: loaded_snap.meta.modules,
        provenance: loaded_snap.meta.provenance,
        lazy_meta: loaded_snap.lazy_meta,
    })
}

/// Load a `.olean` module closure (either public-only or with `.olean.private` sidecars),
/// optionally capturing loaded input digests for receipts / snapshot provenance.
pub(crate) fn load_olean_base(
    search: &OleanSearchPath,
    modules: &[String],
    public_only: bool,
    eff_threads: usize,
    olean_digests: Option<&mut Vec<LoadedInputDigest>>,
) -> Result<(GlobalArena, ModuleClosureSummary), KernelError> {
    if let Some(digests) = olean_digests {
        if public_only {
            load_module_closure_parallel_with_digests(
                search,
                modules,
                LoadOptions::default(),
                eff_threads,
                Some(digests),
            )
        } else {
            load_module_closure_with_private_with_digests(
                search,
                modules,
                LoadOptions::default(),
                eff_threads,
                Some(digests),
            )
            .map(|(loaded, priv_summary)| (loaded, priv_summary.base))
        }
    } else if public_only {
        load_module_closure_parallel(search, modules, LoadOptions::default(), eff_threads)
    } else {
        load_module_closure_with_private(search, modules, LoadOptions::default(), eff_threads)
            .map(|(loaded, priv_summary)| (loaded, priv_summary.base))
    }
}
