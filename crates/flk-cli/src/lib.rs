#![deny(unsafe_code)]
#![cfg_attr(not(test), deny(clippy::wildcard_enum_match_arm))]

use flk_builtins_audit::{
    extract_builtins_audit_subset, verify_builtins, verify_builtins_direct, BuiltinsPinWatchlist,
};
use flk_frontend::daemon::{serve_stdio, CheckOutcome, CheckRequest, CheckResponse, DaemonBackend};
use flk_frontend::io::check_file_v2;
use flk_frontend::parse::kproof::{
    decode_kproof_decls_detached_with_scratch, load_kproof_overlay_bytes,
    load_kproof_overlay_daemon_bytes_with_scratch, load_kproof_overlay_daemon_with_demoted_bytes,
    read_kproof_file_bounded, KProofParseScratch, DEFAULT_MAX_KPROOF_FILE_BYTES,
};
use flk_frontend::parse::ndjson::{
    parse_ndjson_file_bounded, parse_ndjson_file_direct_bounded,
    parse_ndjson_reader_direct_with_summary, parse_ndjson_reader_with_summary, NdjsonStreamSummary,
};
use flk_frontend::parse::olean_fast::{
    load_module_closure_parallel, load_module_closure_parallel_with_digests,
};
use flk_frontend::parse::olean_lazy::{
    load_closure_lazy_with_two_phase_hooks_and_digests, LazyLoadOptions, LazyWaveContext,
    LazyWaveStage,
};
use flk_frontend::parse::olean_loader::{
    open_regular_file_nofollow, open_regular_file_within_roots, read_open_regular_file_bounded,
    LoadOptions, LoadedInputDigest, ModuleClosureSummary, OleanSearchPath, ReexportMergeDelta,
    DEFAULT_MAX_NDJSON_FILE_BYTES,
};
use flk_frontend::parse::olean_private::{
    load_module_closure_with_private, load_module_closure_with_private_with_digests,
};
use flk_frontend::receipt::{
    diff_receipts, is_compiler_trust_axiom, is_standard_lean_axiom, is_valid_sha256_hex,
    pre_clean_output_path, sha256_hex, write_atomic, CanonicalExprHasher, FailureKind,
    ReceiptInput, ReceiptTarget, ReceiptV1, TaintSet, TimingSidecarV1, Verdict, VerificationTaint,
    VerifierInfo,
};
use flk_frontend::snapshot::{
    load_snapshot_file, load_snapshot_file_with_digest, save_snapshot_file, save_snapshot_v2_file,
    verify_snapshot_inputs_with_roots, SnapshotInputProvenance, SnapshotLazyMeta,
    SnapshotSaveOptions, SNAPSHOT_FLAG_LAZY_ELIDED_PROOFS, SNAPSHOT_FLAG_PUBLIC_ONLY,
};
use flk_ir::arena::intern::{ArenaCheckpoint, GlobalArena, WellKnownNames};
use flk_ir::types::{Decl, ExprId, ExprTag, KernelError, KernelOutcome, NameId, NameNode};
use flk_kernel::decl::{
    topo_sort_arena_range_with_upgrades, topo_sort_olean_arena, validate_inductive_block_spans,
    CheckConfig, CheckStats,
};
use flk_kernel::{
    check_arena_v2, check_arena_v2_consuming, check_direct_program, CheckPolicy, DirectProgram,
    StreamingV2Session, V2Session,
};
mod sandbox_linux;

use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::HashSet;
use std::env;
use std::fs::{self, File};
use std::io::{self, Read};
use std::path::{Component, Path, PathBuf};
use std::process;
use std::time::{Duration, Instant};

const DEFAULT_LAZY_WAVE_BUDGET_MIB: u64 = 32;

struct CliArgs {
    input_file: Option<String>,
    olean_modules: Vec<String>,
    kproof_files: Vec<String>,
    kproof_roots: Vec<String>,
    sandbox_dir: Option<String>,
    sandbox_strict: bool,
    lean_paths: Vec<String>,
    allowed_axioms: Option<Vec<String>>,
    check_axioms_of: Vec<String>,
    threads: Option<usize>,
    policy: Option<CheckPolicy>,
    serve_kproof: bool,
    public_only: bool,
    lazy_proofs: bool,
    wave_budget_mib: Option<u64>,
    receipt_out: Option<String>,
    timing_sidecar_out: Option<String>,
    snapshot_out: Option<String>,
    snapshot_in: Option<String>,
    verify_snapshot_inputs: bool,
    diff_receipt: Option<(String, String)>,
    no_regressions: bool,
    verify_builtins: bool,
    stats: bool,
    json: bool,
    help: bool,
}

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
enum RunMode {
    Ndjson,
    Olean,
    KProof,
    OleanAndKProof,
}

impl RunMode {
    fn as_str(self) -> &'static str {
        match self {
            RunMode::Ndjson => "ndjson",
            RunMode::Olean => "olean",
            RunMode::KProof => "kproof",
            RunMode::OleanAndKProof => "olean+kproof",
        }
    }
}

fn print_usage() {
    println!(
        "Usage: fast-lean-kernel [OPTIONS] [FILE.ndjson]\n\
         \n\
         Modes:\n\
         \x20 [FILE.ndjson]            Verify a Lean4Lean NDJSON export (or $IN env var, or stdin)\n\
         \x20 --olean <Module>         Verify Lean 4 .olean module closure (repeatable)\n\
         \x20 --kproof <File>          Verify Goldbach \"KPRF\\x01\" binary proof bundle (repeatable; combinable with --olean)\n\
         \x20 --serve-kproof           Run persistent JSONL daemon over stdin/stdout (combinable with --olean)\n\
         \x20 --diff-receipt <B> <H>   Compare two Receipt v1 JSON files (offline regression gate)\n\
         \n\
         Options:\n\
         \x20 -j, --threads <N>        Worker threads (0 = all cores; default 1 for NDJSON, 0 for --olean/--kproof)\n\
         \x20 --lean-path <Dir>        Search path for .olean lookup (repeatable, ':'/';'-separated; fallback: LEAN_PATH, LEAN_INIT_LIB)\n\
         \x20 --kproof-root <Dir>      Trusted root directory for --serve-kproof and --verify-snapshot-inputs .kproof provenance (repeatable)\n\
         \x20 --sandbox-dir <Dir>      Linux PureKernel self-sandbox directory (Landlock + seccomp, --serve-kproof)\n\
         \x20 --public-only            Load public .olean only (skip .olean.private proof bodies)\n\
         \x20 --lazy-proofs            Stream .olean waves, verify theorem proofs, and immediately reclaim proof terms\n\
         \x20 --wave-budget-mib <N>    Target byte budget per --lazy-proofs wave in MiB (default: 32, >= 1)\n\
         \x20 --strict-arena           Enforce strict Arena policy (reject unsafe/partial, decline trustCompiler)\n\
         \x20 --allow-unsafe           Use OleanLibrary policy (skip unsafe, typecheck partial & trust axioms)\n\
         \x20 --allowed-axioms <List>  Comma-separated axiom whitelist (repeatable; empty string forbids all axioms)\n\
         \x20 --check-axioms-of <Decl> Audit transitive axioms of target declaration(s) only (repeatable)\n\
         \x20 --receipt-out <Path>     Write deterministic Receipt v1 JSON (no timing noise; pre-cleaned & atomic)\n\
         \x20 --timing-sidecar-out <P> Write timing/RSS telemetry JSON sidecar separately from receipt\n\
         \x20 --snapshot-out <Path>    Write verified binary .flksnap snapshot (16 MiB striped SHA-256 integrity root)\n\
         \x20 --snapshot-in <Path>     Load verified .flksnap base environment (combinable with --kproof / --serve-kproof)\n\
         \x20 --verify-snapshot-inputs Re-hash recorded .olean/.kproof provenance files against --lean-path/--kproof-root before trusting --snapshot-in\n\
         \x20 --no-regressions         With --diff-receipt, exit 1 on any TierA trust regression\n\
         \x20 --verify-builtins        Verify canonical signatures & semantics of kernel-accelerated built-in primitives\n\
         \x20 --sandbox-strict         Linux zero-filesystem Landlock+seccomp sandbox (forbids open/openat after input load; in --serve-kproof mode blocks file-path kproofs)\n\
         \x20 --kernel-v2              Compatibility no-op (unified value-domain kernel is the sole engine)\n\
         \x20 --stats                  Print verification statistics to stderr\n\
         \x20 --json                   Print benchmark + Receipt v1 JSON summary to stdout\n\
         \x20 -h, --help               Show this help message"
    );
}

fn parse_threads_value(val: &str) -> Result<usize, String> {
    val.parse::<usize>()
        .map_err(|_| format!("invalid thread count: {val:?}"))
}

fn parse_wave_budget_mib(val: &str) -> Result<u64, String> {
    let mib = val
        .parse::<u64>()
        .map_err(|_| format!("invalid --wave-budget-mib value: {val:?}"))?;
    if mib == 0 {
        return Err("--wave-budget-mib must be >= 1".to_string());
    }
    if mib.checked_mul(1024 * 1024).is_none() {
        return Err(format!("--wave-budget-mib overflows byte budget: {val:?}"));
    }
    Ok(mib)
}

fn push_allowed_axioms(slot: &mut Option<Vec<String>>, raw: &str) {
    let list = slot.get_or_insert_with(Vec::new);
    for part in raw.split(',') {
        let trimmed = part.trim();
        if !trimmed.is_empty() && !list.iter().any(|existing| existing == trimmed) {
            list.push(trimmed.to_string());
        }
    }
}

fn push_check_axioms_of(list: &mut Vec<String>, raw: &str) {
    let trimmed = raw.trim();
    if !list.iter().any(|existing| existing == trimmed) {
        list.push(trimmed.to_string());
    }
}

fn parse_args() -> Result<CliArgs, String> {
    parse_args_from(env::args().skip(1))
}

fn parse_args_from<I: Iterator<Item = String>>(mut it: I) -> Result<CliArgs, String> {
    let mut cli = CliArgs {
        input_file: None,
        olean_modules: Vec::new(),
        kproof_files: Vec::new(),
        kproof_roots: Vec::new(),
        sandbox_dir: None,
        sandbox_strict: false,
        lean_paths: Vec::new(),
        allowed_axioms: None,
        check_axioms_of: Vec::new(),
        threads: None,
        policy: None,
        serve_kproof: false,
        public_only: false,
        lazy_proofs: false,
        wave_budget_mib: None,
        receipt_out: None,
        timing_sidecar_out: None,
        snapshot_out: None,
        snapshot_in: None,
        verify_snapshot_inputs: false,
        diff_receipt: None,
        no_regressions: false,
        verify_builtins: false,
        stats: false,
        json: false,
        help: false,
    };

    let mut positional_only = false;

    while let Some(arg) = it.next() {
        if positional_only {
            if cli.input_file.is_some() {
                return Err(format!("unexpected extra positional argument: {arg}"));
            }
            cli.input_file = Some(arg);
            continue;
        }
        match arg.as_str() {
            "--" => {
                positional_only = true;
            }
            "-h" | "--help" => {
                cli.help = true;
            }
            "--strict-arena" => {
                cli.policy = Some(CheckPolicy::StrictArena);
            }
            "--allow-unsafe" => {
                cli.policy = Some(CheckPolicy::OleanLibrary);
            }
            "--serve-kproof" => {
                cli.serve_kproof = true;
            }
            "--public-only" => {
                cli.public_only = true;
            }
            "--lazy-proofs" => {
                cli.lazy_proofs = true;
            }
            "--no-regressions" => {
                cli.no_regressions = true;
            }
            "--diff-receipt" => {
                if cli.diff_receipt.is_some() {
                    return Err("--diff-receipt can only be specified once".to_string());
                }
                let base = it
                    .next()
                    .ok_or_else(|| "--diff-receipt requires <BASE> and <HEAD> paths".to_string())?;
                let head = it
                    .next()
                    .ok_or_else(|| "--diff-receipt requires <BASE> and <HEAD> paths".to_string())?;
                if base.is_empty() || head.is_empty() {
                    return Err("--diff-receipt paths must be non-empty".to_string());
                }
                cli.diff_receipt = Some((base, head));
            }
            "--receipt-out" => {
                let val = it
                    .next()
                    .ok_or_else(|| "--receipt-out requires a file path".to_string())?;
                if val.is_empty() {
                    return Err("--receipt-out path must be non-empty".to_string());
                }
                cli.receipt_out = Some(val);
            }
            "--timing-sidecar-out" => {
                let val = it
                    .next()
                    .ok_or_else(|| "--timing-sidecar-out requires a file path".to_string())?;
                if val.is_empty() {
                    return Err("--timing-sidecar-out path must be non-empty".to_string());
                }
                cli.timing_sidecar_out = Some(val);
            }
            "--snapshot-out" => {
                let val = it
                    .next()
                    .ok_or_else(|| "--snapshot-out requires a file path".to_string())?;
                if val.is_empty() {
                    return Err("--snapshot-out path must be non-empty".to_string());
                }
                cli.snapshot_out = Some(val);
            }
            "--snapshot-in" => {
                let val = it
                    .next()
                    .ok_or_else(|| "--snapshot-in requires a file path".to_string())?;
                if val.is_empty() {
                    return Err("--snapshot-in path must be non-empty".to_string());
                }
                cli.snapshot_in = Some(val);
            }
            "--verify-snapshot-inputs" => {
                cli.verify_snapshot_inputs = true;
            }
            "--wave-budget-mib" => {
                let val = it.next().ok_or_else(|| {
                    "--wave-budget-mib requires a positive integer (MiB)".to_string()
                })?;
                cli.wave_budget_mib = Some(parse_wave_budget_mib(&val)?);
            }
            "--verify-builtins" => {
                cli.verify_builtins = true;
            }
            "--sandbox-strict" => {
                cli.sandbox_strict = true;
            }
            "--kernel-v2" => {
                // Compatibility no-op: unified value-domain kernel is the sole engine.
            }
            "--stats" => {
                cli.stats = true;
            }
            "--json" => {
                cli.json = true;
            }
            "-j" | "--threads" => {
                let val = it
                    .next()
                    .ok_or_else(|| format!("{arg} requires a numeric argument"))?;
                cli.threads = Some(parse_threads_value(&val)?);
            }
            "--olean" => {
                let val = it
                    .next()
                    .ok_or_else(|| "--olean requires a module name".to_string())?;
                cli.olean_modules.push(val);
            }
            "--kproof" => {
                let val = it
                    .next()
                    .ok_or_else(|| "--kproof requires a file path".to_string())?;
                cli.kproof_files.push(val);
            }
            "--lean-path" => {
                let val = it
                    .next()
                    .ok_or_else(|| "--lean-path requires a directory path".to_string())?;
                cli.lean_paths.push(val);
            }
            "--kproof-root" => {
                let val = it
                    .next()
                    .ok_or_else(|| "--kproof-root requires a directory path".to_string())?;
                if val.is_empty() || val.trim().is_empty() || val.as_bytes().contains(&0) {
                    return Err("--kproof-root requires a non-empty directory path".to_string());
                }
                cli.kproof_roots.push(val);
            }
            "--sandbox-dir" => {
                if cli.sandbox_dir.is_some() {
                    return Err("--sandbox-dir can only be specified once".to_string());
                }
                let val = it
                    .next()
                    .ok_or_else(|| "--sandbox-dir requires a directory path".to_string())?;
                if val.is_empty() || val.trim().is_empty() || val.as_bytes().contains(&0) {
                    return Err("--sandbox-dir requires a non-empty directory path".to_string());
                }
                cli.sandbox_dir = Some(val);
            }
            "--allowed-axioms" => {
                let val = it.next().ok_or_else(|| {
                    "--allowed-axioms requires a comma-separated axiom list".to_string()
                })?;
                push_allowed_axioms(&mut cli.allowed_axioms, &val);
            }
            "--check-axioms-of" => {
                let val = it
                    .next()
                    .ok_or_else(|| "--check-axioms-of requires a declaration name".to_string())?;
                push_check_axioms_of(&mut cli.check_axioms_of, &val);
            }
            s if s.starts_with("--threads=") => {
                let val = &s["--threads=".len()..];
                cli.threads = Some(parse_threads_value(val)?);
            }
            s if s.starts_with("-j=") => {
                let val = &s["-j=".len()..];
                cli.threads = Some(parse_threads_value(val)?);
            }
            s if s.starts_with("--olean=") => {
                cli.olean_modules.push(s["--olean=".len()..].to_string());
            }
            s if s.starts_with("--kproof=") => {
                cli.kproof_files.push(s["--kproof=".len()..].to_string());
            }
            s if s.starts_with("--lean-path=") => {
                cli.lean_paths.push(s["--lean-path=".len()..].to_string());
            }
            s if s.starts_with("--kproof-root=") => {
                let val = &s["--kproof-root=".len()..];
                if val.is_empty() || val.trim().is_empty() || val.as_bytes().contains(&0) {
                    return Err("--kproof-root requires a non-empty directory path".to_string());
                }
                cli.kproof_roots.push(val.to_string());
            }
            s if s.starts_with("--sandbox-dir=") => {
                if cli.sandbox_dir.is_some() {
                    return Err("--sandbox-dir can only be specified once".to_string());
                }
                let val = &s["--sandbox-dir=".len()..];
                if val.is_empty() || val.trim().is_empty() || val.as_bytes().contains(&0) {
                    return Err("--sandbox-dir requires a non-empty directory path".to_string());
                }
                cli.sandbox_dir = Some(val.to_string());
            }
            s if s.starts_with("--allowed-axioms=") => {
                push_allowed_axioms(&mut cli.allowed_axioms, &s["--allowed-axioms=".len()..]);
            }
            s if s.starts_with("--check-axioms-of=") => {
                push_check_axioms_of(&mut cli.check_axioms_of, &s["--check-axioms-of=".len()..]);
            }
            s if s.starts_with("--wave-budget-mib=") => {
                let val = &s["--wave-budget-mib=".len()..];
                cli.wave_budget_mib = Some(parse_wave_budget_mib(val)?);
            }
            s if s.starts_with("--receipt-out=") => {
                let val = &s["--receipt-out=".len()..];
                if val.is_empty() {
                    return Err("--receipt-out path must be non-empty".to_string());
                }
                cli.receipt_out = Some(val.to_string());
            }
            s if s.starts_with("--timing-sidecar-out=") => {
                let val = &s["--timing-sidecar-out=".len()..];
                if val.is_empty() {
                    return Err("--timing-sidecar-out path must be non-empty".to_string());
                }
                cli.timing_sidecar_out = Some(val.to_string());
            }
            s if s.starts_with("--snapshot-out=") => {
                let val = &s["--snapshot-out=".len()..];
                if val.is_empty() {
                    return Err("--snapshot-out path must be non-empty".to_string());
                }
                cli.snapshot_out = Some(val.to_string());
            }
            s if s.starts_with("--snapshot-in=") => {
                let val = &s["--snapshot-in=".len()..];
                if val.is_empty() {
                    return Err("--snapshot-in path must be non-empty".to_string());
                }
                cli.snapshot_in = Some(val.to_string());
            }
            s if s.starts_with('-') && s.len() > 1 => {
                return Err(format!("unknown option: {s}"));
            }
            _ => {
                if cli.input_file.is_some() {
                    return Err(format!("unexpected extra positional argument: {arg}"));
                }
                cli.input_file = Some(arg);
            }
        }
    }

    if cli.no_regressions && cli.diff_receipt.is_none() {
        return Err("--no-regressions requires --diff-receipt".to_string());
    }
    if cli.diff_receipt.is_some()
        && (!cli.olean_modules.is_empty()
            || !cli.kproof_files.is_empty()
            || !cli.kproof_roots.is_empty()
            || cli.sandbox_dir.is_some()
            || cli.input_file.is_some()
            || cli.serve_kproof
            || cli.public_only
            || cli.lazy_proofs
            || cli.policy.is_some()
            || cli.verify_builtins
            || cli.allowed_axioms.is_some()
            || !cli.check_axioms_of.is_empty()
            || cli.receipt_out.is_some()
            || cli.timing_sidecar_out.is_some()
            || cli.snapshot_out.is_some()
            || cli.snapshot_in.is_some()
            || cli.verify_snapshot_inputs)
    {
        return Err("--diff-receipt cannot be combined with verification options".to_string());
    }
    if cli.verify_snapshot_inputs && cli.snapshot_in.is_none() {
        return Err("--verify-snapshot-inputs requires --snapshot-in".to_string());
    }
    if cli.snapshot_in.is_some() {
        if !cli.olean_modules.is_empty() {
            return Err("cannot combine --snapshot-in with --olean".to_string());
        }
        if cli.lazy_proofs {
            return Err("cannot combine --snapshot-in with --lazy-proofs".to_string());
        }
        if cli.public_only {
            return Err("cannot combine --snapshot-in with --public-only".to_string());
        }
        if cli.input_file.is_some() {
            return Err("cannot combine --snapshot-in with a positional NDJSON file".to_string());
        }
    }
    if cli.snapshot_out.is_some() {
        if cli.serve_kproof {
            return Err("--snapshot-out is not supported in --serve-kproof mode".to_string());
        }
        if cli.input_file.is_some() {
            return Err("cannot combine --snapshot-out with a positional NDJSON file".to_string());
        }
        if !cli.help && cli.olean_modules.is_empty() && cli.snapshot_in.is_none() {
            return Err("--snapshot-out requires --olean (or --snapshot-in)".to_string());
        }
    }
    if cli.serve_kproof && (cli.receipt_out.is_some() || cli.timing_sidecar_out.is_some()) {
        return Err(
            "--receipt-out and --timing-sidecar-out are not supported in --serve-kproof mode"
                .to_string(),
        );
    }
    if !cli.olean_modules.is_empty() && cli.input_file.is_some() {
        return Err("cannot combine --olean with a positional NDJSON file".to_string());
    }
    if !cli.kproof_files.is_empty() && cli.input_file.is_some() {
        return Err("cannot combine --kproof with a positional NDJSON file".to_string());
    }
    if cli.serve_kproof && cli.input_file.is_some() {
        return Err("cannot combine --serve-kproof with a positional NDJSON file".to_string());
    }
    if cli.serve_kproof && !cli.kproof_files.is_empty() {
        return Err(
            "cannot combine --serve-kproof with --kproof; pass kproof paths via stdin JSONL"
                .to_string(),
        );
    }
    if !cli.kproof_roots.is_empty() && !cli.serve_kproof && !cli.verify_snapshot_inputs {
        return Err(
            "--kproof-root requires --serve-kproof or --verify-snapshot-inputs".to_string(),
        );
    }
    if cli.sandbox_dir.is_some() && !cli.serve_kproof {
        return Err("--sandbox-dir requires --serve-kproof".to_string());
    }
    if cli.sandbox_strict && cli.sandbox_dir.is_some() {
        return Err("cannot combine --sandbox-strict with --sandbox-dir".to_string());
    }
    if cli.sandbox_strict && cli.lazy_proofs {
        return Err(
            "cannot combine --sandbox-strict with --lazy-proofs (lazy waves open .olean files on demand)"
                .to_string(),
        );
    }
    if cli.sandbox_strict
        && (cli.receipt_out.is_some()
            || cli.timing_sidecar_out.is_some()
            || cli.snapshot_out.is_some()
            || cli.diff_receipt.is_some())
    {
        return Err(
            "--sandbox-strict forbids post-load filesystem writes/opens; cannot combine with --receipt-out, --timing-sidecar-out, --snapshot-out, or --diff-receipt"
                .to_string(),
        );
    }
    if cli.wave_budget_mib.is_some() && !cli.lazy_proofs {
        return Err("--wave-budget-mib requires --lazy-proofs".to_string());
    }
    if cli.lazy_proofs && cli.public_only {
        return Err("cannot combine --lazy-proofs with --public-only".to_string());
    }
    if cli.lazy_proofs && cli.serve_kproof {
        return Err("cannot combine --lazy-proofs with --serve-kproof".to_string());
    }
    if cli.lazy_proofs && cli.input_file.is_some() {
        return Err("cannot combine --lazy-proofs with a positional NDJSON file".to_string());
    }
    if !cli.help && cli.lazy_proofs && cli.olean_modules.is_empty() {
        return Err("--lazy-proofs requires at least one --olean module".to_string());
    }

    Ok(cli)
}

fn push_split_paths(roots: &mut Vec<PathBuf>, value: &std::ffi::OsStr) {
    for part in env::split_paths(value) {
        #[cfg(windows)]
        {
            if !part.as_os_str().is_empty() {
                roots.push(part);
            }
        }
        #[cfg(not(windows))]
        {
            if let Some(s) = part.to_str() {
                for sub in s.split(';') {
                    if !sub.is_empty() {
                        roots.push(PathBuf::from(sub));
                    }
                }
            } else if !part.as_os_str().is_empty() {
                roots.push(part);
            }
        }
    }
}

fn build_search_path(cli_paths: &[String]) -> OleanSearchPath {
    let mut roots: Vec<PathBuf> = Vec::new();
    if !cli_paths.is_empty() {
        for p in cli_paths {
            push_split_paths(&mut roots, std::ffi::OsStr::new(p));
        }
    } else {
        if let Some(lp) = env::var_os("LEAN_PATH") {
            push_split_paths(&mut roots, &lp);
        }
        if let Some(init_lib) = env::var_os("LEAN_INIT_LIB") {
            if !init_lib.is_empty() {
                roots.push(PathBuf::from(init_lib));
            }
        }
    }
    OleanSearchPath::new(roots)
}

const MAX_CLI_THREADS: usize = 256;

fn effective_thread_count(requested: usize) -> usize {
    let hw = std::thread::available_parallelism().map_or(1, |n| n.get());
    let ceiling = hw.clamp(16, MAX_CLI_THREADS);
    if requested == 0 {
        hw.clamp(1, ceiling)
    } else {
        requested.clamp(1, ceiling)
    }
}

fn json_non_neg_f64(v: f64) -> f64 {
    if v.is_finite() && v >= 0.0 {
        v
    } else {
        0.0
    }
}

fn peak_rss_mib() -> f64 {
    #[cfg(target_os = "linux")]
    {
        // Primary source: `getrusage(RUSAGE_SELF)` (`ru_maxrss` in KiB) — works even inside
        // `--sandbox-dir` and `--sandbox-strict` where `/proc/self/status` is blocked.
        if let Some(kib) = sandbox_linux::peak_rss_kib_getrusage() {
            if kib > 0 {
                return json_non_neg_f64((kib as f64) / 1024.0);
            }
        }
        if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
            for line in status.lines() {
                if let Some(rest) = line.strip_prefix("VmHWM:") {
                    if let Some(tok) = rest.split_whitespace().next() {
                        if let Ok(kib) = tok.parse::<f64>() {
                            return json_non_neg_f64(kib / 1024.0);
                        }
                    }
                }
            }
        }
        0.0
    }
    #[cfg(not(target_os = "linux"))]
    {
        0.0
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn json_str_array(items: &[String]) -> String {
    let escaped: Vec<String> = items.iter().map(|s| json_escape(s)).collect();
    format!("[{}]", escaped.join(", "))
}

fn append_json_str_array_field(out: &mut String, key: &str, items: &[String]) {
    out.push_str(", \"");
    out.push_str(key);
    out.push_str("\": ");
    out.push_str(&json_str_array(items));
}

struct LazyRunStats {
    modules: usize,
    waves: usize,
    wave_budget_mib: u64,
    total_bytes: u64,
    theorems_verified_and_stripped: usize,
    reclaimed_exprs: usize,
    retained_exprs: usize,
    peak_exprs: usize,
    discovery_time: Duration,
    loading_time: Duration,
}

struct RunReport<'a> {
    mode: RunMode,
    label: &'a str,
    modules: &'a [String],
    kproof_files: &'a [String],
    kproof_modules: &'a [String],
    kproof_parse_ms: f64,
    threads: usize,
    policy: CheckPolicy,
    public_only: bool,
    lazy_proofs: bool,
    snapshot_loaded: bool,
    verifier_flags: &'a [String],
    load_summary: Option<&'a ModuleClosureSummary>,
    lazy_stats: Option<&'a LazyRunStats>,
    stats: &'a CheckStats,
    total_wall: Duration,
    rss_mib: f64,
    outcome: &'a KernelOutcome,
    allowed_axioms: Option<&'a [String]>,
    used_axioms: Option<&'a [String]>,
    disallowed_axioms: Option<&'a [String]>,
    checked_axiom_roots: Option<usize>,
    receipt_inputs: &'a [ReceiptInput],
    receipt_targets: &'a [ReceiptTarget],
    receipt_axioms: &'a [String],
    receipt_sorry_declarations: &'a [String],
}

fn policy_name(policy: CheckPolicy) -> &'static str {
    match policy {
        CheckPolicy::OleanLibrary => "olean_library",
        CheckPolicy::StrictArena => "strict_arena",
    }
}

fn outcome_exit_code(outcome: &KernelOutcome) -> i32 {
    match outcome {
        KernelOutcome::Accepted => 0,
        KernelOutcome::Rejected(_) => 1,
        KernelOutcome::Declined(_) => 2,
    }
}

fn verifier_git_rev() -> &'static str {
    option_env!("FLK_GIT_REV")
        .or(option_env!("GIT_REV"))
        .unwrap_or("unknown")
}

fn build_verifier_flags(cli: &CliArgs, mode: RunMode) -> Vec<String> {
    let mut flags = vec![format!("mode={}", mode.as_str())];
    match cli.policy {
        Some(CheckPolicy::StrictArena) => flags.push("--strict-arena".to_string()),
        Some(CheckPolicy::OleanLibrary) => flags.push("--allow-unsafe".to_string()),
        None => {}
    }
    if cli.public_only {
        flags.push("--public-only".to_string());
    }
    if cli.lazy_proofs {
        flags.push("--lazy-proofs".to_string());
    }
    if cli.snapshot_in.is_some() {
        flags.push("--snapshot-in".to_string());
    }
    if cli.verify_snapshot_inputs {
        flags.push("--verify-snapshot-inputs".to_string());
    }
    if cli.verify_builtins {
        flags.push("--verify-builtins".to_string());
    }
    if cli.sandbox_strict {
        flags.push("--sandbox-strict".to_string());
    }
    if let Some(allowed) = cli.allowed_axioms.as_deref() {
        let mut sorted = allowed.to_vec();
        sorted.sort();
        sorted.dedup();
        flags.push(format!("--allowed-axioms={}", sorted.join(",")));
    }
    if !cli.check_axioms_of.is_empty() {
        let mut sorted = cli.check_axioms_of.clone();
        sorted.sort();
        sorted.dedup();
        flags.push(format!("--check-axioms-of={}", sorted.join(",")));
    }
    flags.sort();
    flags.dedup();
    flags
}

fn classify_outcome_for_receipt(
    outcome: &KernelOutcome,
    taint: &TaintSet,
) -> (Verdict, Option<FailureKind>, Option<String>) {
    match outcome {
        KernelOutcome::Accepted => (taint.verdict_for_accepted(), None, None),
        KernelOutcome::Declined(reason) => {
            let is_io = reason.starts_with("[kproof_io]")
                || reason.starts_with("[olean_io]")
                || reason.starts_with("[NDJSON_IO]")
                || reason.starts_with("cannot open ")
                || reason.starts_with("metadata error ")
                || reason.starts_with("read error ")
                || reason.starts_with("mmap error ")
                || reason.starts_with("I/O error");
            if is_io {
                (
                    Verdict::ToolError,
                    Some(FailureKind::IoError),
                    Some(reason.clone()),
                )
            } else {
                (
                    Verdict::Declined,
                    Some(FailureKind::UnsupportedFeature),
                    Some(reason.clone()),
                )
            }
        }
        KernelOutcome::Rejected(err) => {
            if err.code == "kproof_io" || err.code == "olean_io" {
                (
                    Verdict::ToolError,
                    Some(FailureKind::IoError),
                    Some(err.to_string()),
                )
            } else if matches!(
                err.code,
                "DISALLOWED_AXIOM" | "UNKNOWN_DECL" | "INVALID_AXIOM_ROOTS"
            ) {
                (
                    Verdict::Rejected,
                    Some(FailureKind::AxiomPolicyViolation),
                    Some(err.to_string()),
                )
            } else if err.code == "PARSE_ERROR"
                || err.code == "EMPTY_INPUT"
                || err.code.starts_with("kproof_")
                || err.code.starts_with("olean_")
            {
                (
                    Verdict::Rejected,
                    Some(FailureKind::ParseError),
                    Some(err.to_string()),
                )
            } else {
                (
                    Verdict::Rejected,
                    Some(FailureKind::TypeError),
                    Some(err.to_string()),
                )
            }
        }
    }
}

fn build_receipt_and_sidecar(r: &RunReport<'_>) -> (ReceiptV1, TimingSidecarV1) {
    let mut taint = TaintSet::empty();
    if r.policy == CheckPolicy::OleanLibrary || r.stats.unsafe_skipped > 0 {
        taint.insert(VerificationTaint::OleanLibraryUnsafeSkipped);
    }
    if r.public_only {
        taint.insert(VerificationTaint::PublicOnlySkippedPrivate);
    }
    if r.lazy_proofs {
        taint.insert(VerificationTaint::LazyProofsPartial);
    }
    if r.snapshot_loaded {
        taint.insert(VerificationTaint::SnapshotLoadedBase);
    }
    if r.stats.trust_axioms > 0 || r.receipt_axioms.iter().any(|a| is_compiler_trust_axiom(a)) {
        taint.insert(VerificationTaint::TrustCompilerAxiomsPresent);
    }
    if !r.receipt_sorry_declarations.is_empty() || r.receipt_axioms.iter().any(|a| a == "sorryAx") {
        taint.insert(VerificationTaint::SorryAxiomsPresent);
    }
    let allowed_permits_extra = r.allowed_axioms.is_some_and(|list| {
        list.iter().any(|ax| {
            !is_standard_lean_axiom(ax) && !is_compiler_trust_axiom(ax) && ax != "sorryAx"
        })
    });
    let used_has_extra = r
        .receipt_axioms
        .iter()
        .any(|ax| !is_standard_lean_axiom(ax) && !is_compiler_trust_axiom(ax) && ax != "sorryAx");
    if allowed_permits_extra || used_has_extra {
        taint.insert(VerificationTaint::PermittedExtraAxioms);
    }

    let (verdict, failure_kind, failure_reason) = classify_outcome_for_receipt(r.outcome, &taint);

    let mut inputs = r.receipt_inputs.to_vec();
    inputs.sort();
    inputs.dedup();
    let mut targets = r.receipt_targets.to_vec();
    targets.sort();
    targets.dedup();
    let mut axioms = r.receipt_axioms.to_vec();
    axioms.sort();
    axioms.dedup();
    let mut sorry_declarations = r.receipt_sorry_declarations.to_vec();
    sorry_declarations.sort();
    sorry_declarations.dedup();

    let mut flags = r.verifier_flags.to_vec();
    flags.sort();
    flags.dedup();

    let receipt = ReceiptV1 {
        schema_version: 1,
        verifier: VerifierInfo {
            git_rev: verifier_git_rev().to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
            policy: r.policy,
            flags,
        },
        inputs,
        targets,
        verdict,
        axioms,
        sorry_declarations,
        unsafe_skipped: r.stats.unsafe_skipped,
        trust_axioms: r.stats.trust_axioms,
        failure_kind,
        failure_reason,
        taint_reasons: taint.to_vec(),
    };
    debug_assert_eq!(receipt.validate_invariants(), Ok(()));

    let kproof_parse_ms = json_non_neg_f64(r.kproof_parse_ms);
    let load_s = json_non_neg_f64(
        r.load_summary.map_or(0.0, |l| l.elapsed.as_secs_f64())
            + r.lazy_stats.map_or(0.0, |l| l.loading_time.as_secs_f64())
            + kproof_parse_ms / 1000.0,
    );
    let sidecar = TimingSidecarV1 {
        threads: r.threads,
        wall_s: json_non_neg_f64(r.total_wall.as_secs_f64()).max(1e-9),
        elapsed_ms: json_non_neg_f64(r.total_wall.as_secs_f64() * 1000.0),
        peak_rss_mib: json_non_neg_f64(r.rss_mib),
        load_s,
        dag_s: json_non_neg_f64(r.stats.dag_time.as_secs_f64()),
        check_s: json_non_neg_f64(r.stats.check_time.as_secs_f64()),
        kproof_parse_ms,
        dag_nodes: r.stats.dag_nodes,
        dag_edges: r.stats.dag_edges,
        ideal_weighted_speedup: json_non_neg_f64(r.stats.ideal_weighted_speedup),
        cache_hits: r.stats.cache_stats.hits,
        cache_misses: r.stats.cache_stats.misses,
    };

    (receipt, sidecar)
}

fn print_stats_stderr(r: &RunReport<'_>) {
    let status = match r.outcome {
        KernelOutcome::Accepted => "ACCEPTED",
        KernelOutcome::Rejected(_) => "REJECTED",
        KernelOutcome::Declined(_) => "DECLINED",
    };
    eprintln!(
        "[fast-lean-kernel] {} | mode={} status={status} policy={:?} threads={} wall={:.3}s rss={:.1}MiB",
        r.label,
        r.mode.as_str(),
        r.policy,
        r.threads,
        r.total_wall.as_secs_f64(),
        r.rss_mib,
    );
    if let Some(load) = r.load_summary {
        eprintln!(
            "  load: modules={} bytes={} constants={} unique={} exprs={} elapsed={:.3}s (discover={:.3}s decode={:.3}s)",
            load.modules,
            load.total_bytes,
            load.constants,
            load.unique_constants,
            load.expr_nodes,
            load.elapsed.as_secs_f64(),
            load.discovery_time.as_secs_f64(),
            load.loading_time.as_secs_f64(),
        );
    }
    if let Some(lazy) = r.lazy_stats {
        let total_exprs = lazy.retained_exprs + lazy.reclaimed_exprs;
        let reclaim_pct = if total_exprs == 0 {
            0.0
        } else {
            (lazy.reclaimed_exprs as f64 / total_exprs as f64) * 100.0
        };
        eprintln!(
            "  lazy: waves={} wave_budget_mib={} modules={} bytes={} thms_stripped={} peak_exprs={} retained_exprs={} reclaimed_exprs={} ({:.1}%) load_elapsed={:.3}s (discover={:.3}s) peak_rss_mib={:.1}",
            lazy.waves,
            lazy.wave_budget_mib,
            lazy.modules,
            lazy.total_bytes,
            lazy.theorems_verified_and_stripped,
            lazy.peak_exprs,
            lazy.retained_exprs,
            lazy.reclaimed_exprs,
            reclaim_pct,
            lazy.loading_time.as_secs_f64(),
            lazy.discovery_time.as_secs_f64(),
            r.rss_mib,
        );
    }
    if !r.kproof_files.is_empty() {
        eprintln!(
            "  kproof: files={} modules=[{}] parse_ms={:.3}",
            r.kproof_files.len(),
            r.kproof_modules.join(","),
            json_non_neg_f64(r.kproof_parse_ms),
        );
    }
    eprintln!(
        "  check: total={} safe_checked={} ind_blocks={} unsafe_skipped={} trust_axioms={} dag_time={:.3}s check_time={:.3}s",
        r.stats.total_decls,
        r.stats.safe_checked,
        r.stats.inductive_blocks,
        r.stats.unsafe_skipped,
        r.stats.trust_axioms,
        r.stats.dag_time.as_secs_f64(),
        r.stats.check_time.as_secs_f64(),
    );
    if r.stats.dag_nodes > 0 {
        eprintln!(
            "  dag: nodes={} edges={} ideal_weighted_speedup={:.2}x | cache: hits={} misses={} inserts={} evictions={}",
            r.stats.dag_nodes,
            r.stats.dag_edges,
            r.stats.ideal_weighted_speedup,
            r.stats.cache_stats.hits,
            r.stats.cache_stats.misses,
            r.stats.cache_stats.inserts,
            r.stats.cache_stats.evictions,
        );
    }
    if let Some(allowed) = r.allowed_axioms {
        eprintln!(
            "  axioms: roots={} used=[{}] allowed=[{}] disallowed=[{}]",
            r.checked_axiom_roots.unwrap_or(0),
            r.used_axioms.unwrap_or(&[]).join(","),
            allowed.join(","),
            r.disallowed_axioms.unwrap_or(&[]).join(","),
        );
    } else if let Some(used) = r.used_axioms {
        eprintln!(
            "  axioms: roots={} used=[{}]",
            r.checked_axiom_roots.unwrap_or(0),
            used.join(","),
        );
    }
}

fn format_json_report_with_receipt(r: &RunReport<'_>, receipt: &ReceiptV1) -> String {
    let ok = matches!(r.outcome, KernelOutcome::Accepted);
    let exit_code = outcome_exit_code(r.outcome);
    let wall_s = json_non_neg_f64(r.total_wall.as_secs_f64()).max(1e-9);
    let elapsed_ms = json_non_neg_f64(r.total_wall.as_secs_f64() * 1000.0);
    let rss_mib = json_non_neg_f64(r.rss_mib);
    let kproof_parse_ms = json_non_neg_f64(r.kproof_parse_ms);
    let load_s = json_non_neg_f64(
        r.load_summary.map_or(0.0, |l| l.elapsed.as_secs_f64())
            + r.lazy_stats.map_or(0.0, |l| l.loading_time.as_secs_f64())
            + kproof_parse_ms / 1000.0,
    );
    let dag_s = json_non_neg_f64(r.stats.dag_time.as_secs_f64());
    let check_s = json_non_neg_f64(r.stats.check_time.as_secs_f64());
    let ideal_speedup = json_non_neg_f64(r.stats.ideal_weighted_speedup);
    let base_modules = r
        .load_summary
        .map(|l| l.modules)
        .or_else(|| r.lazy_stats.map(|l| l.modules));
    let modules_loaded = if r.kproof_files.is_empty() {
        base_modules.unwrap_or(1)
    } else {
        base_modules.unwrap_or(0) + r.kproof_modules.len()
    };
    let policy_str = policy_name(r.policy);
    let mut extra_fields = String::new();
    if !r.modules.is_empty() {
        append_json_str_array_field(&mut extra_fields, "modules", r.modules);
    }
    if let Some(lazy) = r.lazy_stats {
        extra_fields.push_str(&format!(
            ", \"lazy_proofs\": true, \"wave_budget_mib\": {}, \"waves\": {}, \"theorems_stripped\": {}, \"peak_exprs\": {}, \"retained_exprs\": {}, \"reclaimed_exprs\": {}",
            lazy.wave_budget_mib,
            lazy.waves,
            lazy.theorems_verified_and_stripped,
            lazy.peak_exprs,
            lazy.retained_exprs,
            lazy.reclaimed_exprs,
        ));
    }
    if !r.kproof_files.is_empty() {
        append_json_str_array_field(&mut extra_fields, "kproof_files", r.kproof_files);
        append_json_str_array_field(&mut extra_fields, "kproof_modules", r.kproof_modules);
        extra_fields.push_str(&format!(", \"kproof_parse_ms\": {kproof_parse_ms:.3}"));
    }
    if let Some(allowed) = r.allowed_axioms {
        append_json_str_array_field(&mut extra_fields, "allowed_axioms", allowed);
        append_json_str_array_field(
            &mut extra_fields,
            "disallowed_axioms",
            r.disallowed_axioms.unwrap_or(&[]),
        );
    }
    if let Some(used) = r.used_axioms {
        append_json_str_array_field(&mut extra_fields, "used_axioms", used);
        extra_fields.push_str(&format!(
            ", \"checked_axiom_roots\": {}",
            r.checked_axiom_roots.unwrap_or(0)
        ));
    }
    let taint_strs: Vec<String> = receipt
        .taint_reasons
        .iter()
        .map(|t| t.as_str().to_string())
        .collect();
    extra_fields.push_str(&format!(
        ", \"verdict\": {}, \"tainted\": {}",
        json_escape(receipt.verdict.as_str()),
        receipt.is_tainted()
    ));
    append_json_str_array_field(&mut extra_fields, "taint_reasons", &taint_strs);
    append_json_str_array_field(&mut extra_fields, "axioms", &receipt.axioms);
    append_json_str_array_field(
        &mut extra_fields,
        "sorry_declarations",
        &receipt.sorry_declarations,
    );
    let fk_json = receipt
        .failure_kind
        .map_or_else(|| "null".to_string(), |k| json_escape(k.as_str()));
    let fr_json = receipt
        .failure_reason
        .as_deref()
        .map_or_else(|| "null".to_string(), json_escape);
    extra_fields.push_str(&format!(
        ", \"failure_kind\": {fk_json}, \"failure_reason\": {fr_json}"
    ));

    let (outcome_str, err_field) = match r.outcome {
        KernelOutcome::Accepted => ("accepted", String::new()),
        KernelOutcome::Rejected(e) => (
            "rejected",
            format!(", \"error\": {}", json_escape(&e.to_string())),
        ),
        KernelOutcome::Declined(reason) => {
            ("declined", format!(", \"error\": {}", json_escape(reason)))
        }
    };
    format!(
        "{{\"kernel\": \"fast-lean-kernel\", \"schema_version\": 1, \"runs\": [{{\"module\": {}, \"mode\": {}, \"constants\": {}, \"decls\": {}, \"wall_s\": {:.6}, \"elapsed_ms\": {:.3}, \"peak_rss_mib\": {:.3}, \"ok\": {}, \"outcome\": {}, \"exit_code\": {}, \"policy\": {}, \"threads\": {}, \"modules_loaded\": {}, \"load_s\": {:.6}, \"dag_s\": {:.6}, \"check_s\": {:.6}, \"safe_checked\": {}, \"inductive_blocks\": {}, \"unsafe_skipped\": {}, \"trust_axioms\": {}, \"dag_nodes\": {}, \"dag_edges\": {}, \"ideal_weighted_speedup\": {:.3}, \"cache_hits\": {}, \"cache_misses\": {}{}{}}}], \"receipt\": {}}}",
        json_escape(r.label),
        json_escape(r.mode.as_str()),
        r.stats.total_decls,
        r.stats.total_decls,
        wall_s,
        elapsed_ms,
        rss_mib,
        ok,
        json_escape(outcome_str),
        exit_code,
        json_escape(policy_str),
        r.threads,
        modules_loaded,
        load_s,
        dag_s,
        check_s,
        r.stats.safe_checked,
        r.stats.inductive_blocks,
        r.stats.unsafe_skipped,
        r.stats.trust_axioms,
        r.stats.dag_nodes,
        r.stats.dag_edges,
        ideal_speedup,
        r.stats.cache_stats.hits,
        r.stats.cache_stats.misses,
        extra_fields,
        err_field,
        receipt.to_json_compact(),
    )
}

#[cfg(test)]
fn format_json_report(r: &RunReport<'_>) -> String {
    let (receipt, _) = build_receipt_and_sidecar(r);
    format_json_report_with_receipt(r, &receipt)
}

fn finish_run(cli: &CliArgs, report: &RunReport<'_>) -> ! {
    let need_artifacts = cli.json || cli.receipt_out.is_some() || cli.timing_sidecar_out.is_some();
    let artifacts = need_artifacts.then(|| build_receipt_and_sidecar(report));

    if let (Some(path), Some((receipt, _))) = (cli.receipt_out.as_deref(), artifacts.as_ref()) {
        if let Err(err) = write_atomic(Path::new(path), receipt.to_json_pretty().as_bytes()) {
            eprintln!("error: {err}");
            process::exit(2);
        }
    }
    if let (Some(path), Some((_, sidecar))) =
        (cli.timing_sidecar_out.as_deref(), artifacts.as_ref())
    {
        if let Err(err) = write_atomic(Path::new(path), sidecar.to_json_pretty().as_bytes()) {
            eprintln!("error: {err}");
            process::exit(2);
        }
    }

    if cli.stats {
        print_stats_stderr(report);
    }
    if cli.json {
        if let Some((receipt, _)) = artifacts.as_ref() {
            println!("{}", format_json_report_with_receipt(report, receipt));
        }
    }
    exit_for_outcome(report.outcome);
}

fn run_diff_receipt_mode(base_path: &str, head_path: &str, cli: &CliArgs) -> ! {
    let base = match ReceiptV1::from_file(Path::new(base_path)) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("error loading base receipt {base_path}: {err}");
            process::exit(2);
        }
    };
    let head = match ReceiptV1::from_file(Path::new(head_path)) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("error loading head receipt {head_path}: {err}");
            process::exit(2);
        }
    };
    let diff = diff_receipts(&base, &head);
    if cli.json {
        println!("{}", diff.to_json());
    } else {
        print!("{}", diff.format_text());
    }
    if cli.no_regressions && diff.has_regressions() {
        process::exit(1);
    }
    process::exit(0);
}

struct AxiomAuditReport {
    used_axioms: Vec<String>,
    disallowed_axioms: Option<Vec<String>>,
    checked_axiom_roots: usize,
}

fn build_name_to_decls(arena: &GlobalArena) -> FxHashMap<NameId, Vec<usize>> {
    let mut map: FxHashMap<NameId, Vec<usize>> =
        FxHashMap::with_capacity_and_hasher(arena.decls.len(), Default::default());
    for (idx, decl) in arena.decls.iter().enumerate() {
        map.entry(decl.name()).or_default().push(idx);
    }
    map
}

fn resolve_explicit_roots(
    arena: &GlobalArena,
    name_to_decls: &FxHashMap<NameId, Vec<usize>>,
    targets: &[String],
) -> (Vec<usize>, Vec<String>) {
    let mut roots = Vec::new();
    let mut missing = Vec::new();
    let mut special_by_formatted: FxHashMap<String, Vec<usize>> = FxHashMap::default();
    if !targets.is_empty() {
        let target_set: HashSet<&str> = targets.iter().map(String::as_str).collect();
        for (idx, decl) in arena.decls.iter().enumerate() {
            if name_needs_formatted_fallback(arena, decl.name()) {
                let formatted = arena.format_name(decl.name());
                if target_set.contains(formatted.as_str()) {
                    special_by_formatted.entry(formatted).or_default().push(idx);
                }
            }
        }
    }

    for target in targets {
        let before = roots.len();
        if !target.is_empty() && target != "[anonymous]" {
            let parts: Vec<&str> = target.split('.').collect();
            if let Some(nid) = arena.lookup_name_path(&parts) {
                if arena.format_name(nid) == *target {
                    if let Some(indices) = name_to_decls.get(&nid) {
                        roots.extend_from_slice(indices);
                    }
                }
            }
        }
        if let Some(indices) = special_by_formatted.get(target.as_str()) {
            roots.extend_from_slice(indices);
        }
        if roots.len() == before {
            missing.push(target.clone());
        }
    }

    (roots, missing)
}

#[derive(Default)]
struct ImplicitDepFlags {
    lit_nat: bool,
    lit_str: bool,
    nat_cmp: bool,
}

fn enqueue_implicit_lit_nat(wk: &WellKnownNames, on_name: &mut impl FnMut(NameId)) {
    for n in [wk.nat, wk.nat_zero, wk.nat_succ].into_iter().flatten() {
        on_name(n);
    }
}

fn enqueue_implicit_lit_str(wk: &WellKnownNames, on_name: &mut impl FnMut(NameId)) {
    for n in [
        wk.string,
        wk.string_of_list,
        wk.string_mk,
        wk.list,
        wk.list_nil,
        wk.list_cons,
        wk.char_,
        wk.char_of_nat,
        wk.nat,
        wk.nat_zero,
        wk.nat_succ,
    ]
    .into_iter()
    .flatten()
    {
        on_name(n);
    }
}

fn enqueue_implicit_nat_cmp(wk: &WellKnownNames, on_name: &mut impl FnMut(NameId)) {
    for n in [wk.bool_, wk.bool_true, wk.bool_false]
        .into_iter()
        .flatten()
    {
        on_name(n);
    }
}

/// Unified expression-graph traversal for transitive axiom closure and lazy-proof dependency
/// capture. Includes implicit kernel dependencies for `ExprTag::LitNat`, `ExprTag::LitStr`, and
/// native `Nat.beq`/`Nat.ble` reductions (`Bool`/`Bool.true`/`Bool.false`).
fn drain_expr_stack(
    arena: &GlobalArena,
    wk: &WellKnownNames,
    expr_stack: &mut Vec<ExprId>,
    implicit_seen: &mut ImplicitDepFlags,
    mut mark_expr: impl FnMut(ExprId) -> bool,
    mut on_name: impl FnMut(NameId),
) {
    let expr_len = arena.expr_hot.len();
    let mut push = |eid: ExprId, stack: &mut Vec<ExprId>| {
        if (eid.0 as usize) < expr_len && mark_expr(eid) {
            stack.push(eid);
        }
    };
    while let Some(eid) = expr_stack.pop() {
        if (eid.0 as usize) >= expr_len {
            continue;
        }
        let hot = arena.get_expr(eid);
        match hot.tag {
            ExprTag::Const => {
                let cname = NameId(hot.a);
                on_name(cname);
                if !implicit_seen.nat_cmp
                    && (Some(cname) == wk.nat_beq || Some(cname) == wk.nat_ble)
                {
                    implicit_seen.nat_cmp = true;
                    enqueue_implicit_nat_cmp(wk, &mut on_name);
                }
            }
            ExprTag::App | ExprTag::Lam | ExprTag::ForallE => {
                push(ExprId(hot.a), expr_stack);
                push(ExprId(hot.b), expr_stack);
            }
            ExprTag::LetE => {
                push(ExprId(hot.a), expr_stack);
                push(ExprId(hot.b), expr_stack);
                push(ExprId(hot.c), expr_stack);
            }
            ExprTag::Proj => {
                on_name(NameId(hot.a));
                push(ExprId(hot.c), expr_stack);
            }
            ExprTag::MData => {
                push(ExprId(hot.a), expr_stack);
            }
            ExprTag::LitNat => {
                if !implicit_seen.lit_nat {
                    implicit_seen.lit_nat = true;
                    enqueue_implicit_lit_nat(wk, &mut on_name);
                }
            }
            ExprTag::LitStr => {
                if !implicit_seen.lit_str {
                    implicit_seen.lit_str = true;
                    enqueue_implicit_lit_str(wk, &mut on_name);
                }
            }
            ExprTag::BVar | ExprTag::Sort | ExprTag::FVar => {}
        }
    }
}

struct LazyAxiomTracker {
    track_theorem_val_deps: bool,
    demoted_theorem_slots: FxHashSet<usize>,
    stripped_val_deps: FxHashMap<usize, Vec<usize>>,
}

impl LazyAxiomTracker {
    fn new(track_theorem_val_deps: bool) -> Self {
        Self {
            track_theorem_val_deps,
            demoted_theorem_slots: FxHashSet::default(),
            stripped_val_deps: FxHashMap::default(),
        }
    }

    /// Capture verified theorem slots and (when subgraph auditing is active) merge the exact
    /// per-theorem declaration-index dependencies precomputed in parallel during
    /// `V2Session::verify_wave_theorems_with_extras_and_deps`.
    fn record_wave_precomputed(
        &mut self,
        arena: &GlobalArena,
        ctx: &LazyWaveContext<'_>,
        exact_deps: Vec<(usize, Vec<usize>)>,
    ) {
        for &slot in ctx.materialized_theorem_slots {
            self.demoted_theorem_slots.insert(slot);
        }
        for extra in ctx.extra_theorems {
            if let Some(did) = arena.get_decl_id(extra.name()) {
                self.demoted_theorem_slots.insert(did.0 as usize);
            }
        }
        if !self.track_theorem_val_deps {
            return;
        }
        for (slot, mut deps) in exact_deps {
            if deps.is_empty() {
                continue;
            }
            let entry = self.stripped_val_deps.entry(slot).or_default();
            if entry.is_empty() {
                deps.sort_unstable();
                deps.dedup();
                *entry = deps;
            } else {
                entry.extend(deps);
                entry.sort_unstable();
                entry.dedup();
            }
        }
    }

    fn export_snapshot_meta(&self, elided_proof_deps: Vec<(u32, Vec<u32>)>) -> SnapshotLazyMeta {
        let mut demoted_theorem_slots: Vec<u32> = self
            .demoted_theorem_slots
            .iter()
            .map(|&s| u32::try_from(s).expect("decl slot fits in u32"))
            .collect();
        demoted_theorem_slots.sort_unstable();
        demoted_theorem_slots.dedup();

        let mut stripped_val_deps: Vec<(u32, Vec<u32>)> = self
            .stripped_val_deps
            .iter()
            .filter_map(|(&slot, deps)| {
                if deps.is_empty() {
                    return None;
                }
                let mut out: Vec<u32> = deps
                    .iter()
                    .map(|&d| u32::try_from(d).expect("dep slot fits in u32"))
                    .collect();
                out.sort_unstable();
                out.dedup();
                Some((u32::try_from(slot).expect("decl slot fits in u32"), out))
            })
            .collect();
        stripped_val_deps.sort_unstable_by_key(|(slot, _)| *slot);

        SnapshotLazyMeta {
            demoted_theorem_slots,
            elided_proof_deps,
            stripped_val_deps,
        }
    }

    fn from_snapshot_meta(meta: &SnapshotLazyMeta) -> Self {
        let mut demoted_theorem_slots = FxHashSet::with_capacity_and_hasher(
            meta.demoted_theorem_slots.len(),
            Default::default(),
        );
        for &slot in &meta.demoted_theorem_slots {
            demoted_theorem_slots.insert(slot as usize);
        }
        let mut stripped_val_deps =
            FxHashMap::with_capacity_and_hasher(meta.stripped_val_deps.len(), Default::default());
        for (slot, deps) in &meta.stripped_val_deps {
            stripped_val_deps.insert(
                *slot as usize,
                deps.iter().map(|&d| d as usize).collect::<Vec<usize>>(),
            );
        }
        Self {
            track_theorem_val_deps: true,
            demoted_theorem_slots,
            stripped_val_deps,
        }
    }
}

/// Sparse two-level paged bitset (4096 bits / 512 B per page) with O(touched) reset.
/// Eliminates the O(arena.expr_hot.len()) (~400 MiB on Mathlib) per-daemon / per-worker
/// generation-array allocation while keeping dense local traversals cache-hot.
#[derive(Default)]
struct PagedBitset {
    /// Maps `page_idx = idx >> 12` -> slot in `pages` (`u32::MAX` = untouched).
    dir: Vec<u32>,
    /// Reusable pool of 4096-bit pages (`[u64; 64]`).
    pages: Vec<[u64; 64]>,
    /// `(dir_idx, page_slot)` entries dirtied during the current traversal.
    dirty: Vec<(u32, u32)>,
    /// Distinct elements inserted since the last reset.
    count: usize,
}

impl PagedBitset {
    #[inline]
    fn insert(&mut self, idx: usize) -> bool {
        let page_idx = idx >> 12;
        let word_idx = (idx >> 6) & 63;
        let bit = 1u64 << (idx & 63);
        if page_idx >= self.dir.len() {
            self.dir.resize(page_idx + 1, u32::MAX);
        }
        let slot = match self.dir[page_idx] {
            u32::MAX => {
                let s = self.dirty.len();
                if s == self.pages.len() {
                    self.pages.push([0u64; 64]);
                }
                self.dir[page_idx] = s as u32;
                self.dirty.push((page_idx as u32, s as u32));
                s
            }
            s => s as usize,
        };
        let w = &mut self.pages[slot][word_idx];
        if (*w & bit) != 0 {
            return false;
        }
        *w |= bit;
        self.count += 1;
        true
    }

    fn clear_and_cap(&mut self) {
        for &(dir_idx, slot) in &self.dirty {
            self.pages[slot as usize] = [0u64; 64];
            self.dir[dir_idx as usize] = u32::MAX;
        }
        self.dirty.clear();
        self.count = 0;
        const MAX_POOLED_PAGES: usize = 256; // 128 KiB warm cap
        if self.pages.len() > MAX_POOLED_PAGES {
            self.pages.truncate(MAX_POOLED_PAGES);
            self.pages.shrink_to(MAX_POOLED_PAGES);
        }
        const MAX_DIR_CAP: usize = 65_536; // covers 268M exprs in 256 KiB
        if self.dir.capacity() > MAX_DIR_CAP {
            self.dir.clear();
            self.dir.shrink_to(0);
        }
    }
}

/// Single shared transitive axiom-closure engine used by one-shot CLI (`--kproof`,
/// `--olean`, `--lazy-proofs`, NDJSON), incremental `--serve-kproof` daemon auditing, and
/// parallel `check_batch` workers.
///
/// `extra_decls` optionally supplies detached candidate declarations indexed virtually at
/// `arena.decls.len() .. arena.decls.len() + extra_decls.len()` without mutating `arena.decls`.
#[allow(clippy::too_many_arguments)]
fn collect_transitive_axioms_core(
    arena: &GlobalArena,
    extra_decls: &[Decl],
    wk: &WellKnownNames,
    roots: &[usize],
    lazy_axioms: Option<&LazyAxiomTracker>,
    visited_decls: &mut PagedBitset,
    visited_exprs: &mut PagedBitset,
    mut for_each_decl_by_name: impl FnMut(NameId, &mut dyn FnMut(usize)),
    mut for_each_extra_theorem: impl FnMut(NameId, &mut dyn FnMut(ExprId, ExprId)),
) -> Vec<String> {
    let base_decls_len = arena.decls.len();
    let total_decls_len = base_decls_len + extra_decls.len();
    let expr_len = arena.expr_hot.len();

    let mut decl_stack: Vec<usize> = Vec::with_capacity(roots.len());
    let mut expr_stack: Vec<ExprId> = Vec::new();
    let mut implicit_seen = ImplicitDepFlags::default();
    let mut used_axioms = Vec::new();
    let mut seen_axiom_names = HashSet::new();

    let push_decl = |idx: usize, visited: &mut PagedBitset, stack: &mut Vec<usize>| {
        if idx < total_decls_len && visited.insert(idx) {
            stack.push(idx);
        }
    };

    let push_expr = |eid: ExprId, visited: &mut PagedBitset, stack: &mut Vec<ExprId>| {
        let idx = eid.0 as usize;
        if idx < expr_len && visited.insert(idx) {
            stack.push(eid);
        }
    };

    for &root in roots {
        push_decl(root, visited_decls, &mut decl_stack);
    }

    while let Some(decl_idx) = decl_stack.pop() {
        let decl = if decl_idx < base_decls_len {
            &arena.decls[decl_idx]
        } else {
            &extra_decls[decl_idx - base_decls_len]
        };
        match decl {
            Decl::Axiom { name, ty, .. } => {
                let is_demoted_theorem =
                    lazy_axioms.is_some_and(|la| la.demoted_theorem_slots.contains(&decl_idx));
                if is_demoted_theorem {
                    push_expr(*ty, visited_exprs, &mut expr_stack);
                    if let Some(deps) =
                        lazy_axioms.and_then(|la| la.stripped_val_deps.get(&decl_idx))
                    {
                        for &dep_idx in deps {
                            push_decl(dep_idx, visited_decls, &mut decl_stack);
                        }
                    }
                    for_each_extra_theorem(*name, &mut |extra_ty, extra_val| {
                        push_expr(extra_ty, visited_exprs, &mut expr_stack);
                        push_expr(extra_val, visited_exprs, &mut expr_stack);
                    });
                } else {
                    let formatted = arena.format_name(*name);
                    if seen_axiom_names.insert(formatted.clone()) {
                        used_axioms.push(formatted);
                    }
                    push_expr(*ty, visited_exprs, &mut expr_stack);
                }
            }
            Decl::Theorem { name, ty, val, .. } => {
                push_expr(*ty, visited_exprs, &mut expr_stack);
                push_expr(*val, visited_exprs, &mut expr_stack);
                if let Some(deps) = lazy_axioms.and_then(|la| la.stripped_val_deps.get(&decl_idx)) {
                    for &dep_idx in deps {
                        push_decl(dep_idx, visited_decls, &mut decl_stack);
                    }
                }
                for_each_extra_theorem(*name, &mut |extra_ty, extra_val| {
                    push_expr(extra_ty, visited_exprs, &mut expr_stack);
                    push_expr(extra_val, visited_exprs, &mut expr_stack);
                });
            }
            Decl::Definition { ty, val, .. } | Decl::Opaque { ty, val, .. } => {
                push_expr(*ty, visited_exprs, &mut expr_stack);
                push_expr(*val, visited_exprs, &mut expr_stack);
            }
            Decl::Quot { ty, .. } => {
                push_expr(*ty, visited_exprs, &mut expr_stack);
            }
            Decl::Inductive(info) => {
                push_expr(info.ty, visited_exprs, &mut expr_stack);
                for &sibling_name in &info.all {
                    for_each_decl_by_name(sibling_name, &mut |idx| {
                        push_decl(idx, visited_decls, &mut decl_stack);
                    });
                }
                for &ctor_name in &info.ctors {
                    for_each_decl_by_name(ctor_name, &mut |idx| {
                        push_decl(idx, visited_decls, &mut decl_stack);
                    });
                }
            }
            Decl::Constructor(info) => {
                push_expr(info.ty, visited_exprs, &mut expr_stack);
                for_each_decl_by_name(info.indep_ind, &mut |idx| {
                    push_decl(idx, visited_decls, &mut decl_stack);
                });
            }
            Decl::Recursor(info) => {
                push_expr(info.ty, visited_exprs, &mut expr_stack);
                for &ind_name in &info.all {
                    for_each_decl_by_name(ind_name, &mut |idx| {
                        push_decl(idx, visited_decls, &mut decl_stack);
                    });
                }
                for rule in &info.rules {
                    push_expr(rule.rhs, visited_exprs, &mut expr_stack);
                }
            }
        }

        drain_expr_stack(
            arena,
            wk,
            &mut expr_stack,
            &mut implicit_seen,
            |eid| {
                let idx = eid.0 as usize;
                idx < expr_len && visited_exprs.insert(idx)
            },
            |name| {
                for_each_decl_by_name(name, &mut |idx| {
                    push_decl(idx, visited_decls, &mut decl_stack);
                });
            },
        );
    }

    used_axioms.sort();
    used_axioms
}

fn collect_transitive_axioms_with_lazy(
    arena: &GlobalArena,
    name_to_decls: &FxHashMap<NameId, Vec<usize>>,
    roots: &[usize],
    lazy_axioms: Option<&LazyAxiomTracker>,
    extra_theorems: &[Decl],
) -> Vec<String> {
    let mut extra_theorems_by_name: FxHashMap<NameId, Vec<(ExprId, ExprId)>> = FxHashMap::default();
    for extra in arena.extra_theorems.iter().chain(extra_theorems.iter()) {
        if let Decl::Theorem { name, ty, val, .. } = extra {
            extra_theorems_by_name
                .entry(*name)
                .or_default()
                .push((*ty, *val));
        }
    }

    let wk = WellKnownNames::from_arena(arena);
    let mut visited_decls = PagedBitset::default();
    let mut visited_exprs = PagedBitset::default();
    collect_transitive_axioms_core(
        arena,
        &[],
        &wk,
        roots,
        lazy_axioms,
        &mut visited_decls,
        &mut visited_exprs,
        |name, push| {
            if let Some(indices) = name_to_decls.get(&name) {
                for &idx in indices {
                    push(idx);
                }
            }
        },
        |name, push| {
            if let Some(extras) = extra_theorems_by_name.get(&name) {
                for &(extra_ty, extra_val) in extras {
                    push(extra_ty, extra_val);
                }
            }
        },
    )
}

fn is_compiler_trust_axiom_name(name: &str) -> bool {
    is_compiler_trust_axiom(name)
}

#[derive(Default)]
struct ReceiptData {
    targets: Vec<ReceiptTarget>,
    axioms: Vec<String>,
    sorry_declarations: Vec<String>,
}

#[derive(Copy, Clone, Default)]
struct ReceiptCollectOpts {
    include_targets: bool,
    skip_sorry_scan: bool,
}

fn collect_all_arena_axioms(
    arena: &GlobalArena,
    lazy_axioms: Option<&LazyAxiomTracker>,
) -> Vec<String> {
    let mut used = Vec::new();
    let mut seen = HashSet::new();
    for (idx, decl) in arena.decls.iter().enumerate() {
        let is_demoted = lazy_axioms.is_some_and(|la| la.demoted_theorem_slots.contains(&idx));
        if !is_demoted {
            if let Decl::Axiom { name, .. } = decl {
                let formatted = arena.format_name(*name);
                if seen.insert(formatted.clone()) {
                    used.push(formatted);
                }
            }
        }
    }
    used.sort();
    used
}

fn resolve_scope_roots(
    arena: &GlobalArena,
    mode: RunMode,
    name_to_decls: &FxHashMap<NameId, Vec<usize>>,
    kproof_root_names: &[NameId],
    delta_decl_start: Option<usize>,
    upgraded_indices: &[usize],
    check_axioms_of: &[String],
) -> (Vec<usize>, Vec<String>) {
    let (mut roots, missing_roots) = if !check_axioms_of.is_empty() {
        resolve_explicit_roots(arena, name_to_decls, check_axioms_of)
    } else if mode == RunMode::OleanAndKProof {
        let mut r = Vec::new();
        for &name in kproof_root_names {
            if let Some(indices) = name_to_decls.get(&name) {
                r.extend_from_slice(indices);
            }
        }
        if let Some(start) = delta_decl_start {
            r.extend(start..arena.decls.len());
        }
        r.extend_from_slice(upgraded_indices);
        (r, Vec::new())
    } else {
        ((0..arena.decls.len()).collect(), Vec::new())
    };
    roots.sort_unstable();
    roots.dedup();
    (roots, missing_roots)
}

/// O(E) linear scan checking whether ANY expression in `arena.expr_hot` (or any stripped
/// lazy theorem dependency) actually references `sorryAx`. In real libraries importing
/// `Init.Prelude` (which defines `sorryAx` without using it), this avoids building an
/// 800k-node reverse dependency graph and walking ~80M expressions on every `--json` run.
fn arena_mentions_sorry_ax(arena: &GlobalArena, lazy_axioms: Option<&LazyAxiomTracker>) -> bool {
    let mut sorry_slots: Vec<usize> = Vec::new();
    let mut sorry_name_ids: Vec<u32> = Vec::new();
    for (idx, decl) in arena.decls.iter().enumerate() {
        let is_demoted = lazy_axioms.is_some_and(|la| la.demoted_theorem_slots.contains(&idx));
        if !is_demoted {
            if let Decl::Axiom { name, .. } = decl {
                if arena.format_name(*name) == "sorryAx" {
                    sorry_slots.push(idx);
                    if !sorry_name_ids.contains(&name.0) {
                        sorry_name_ids.push(name.0);
                    }
                }
            }
        }
    }
    if sorry_slots.is_empty() {
        return false;
    }
    if arena.expr_hot.iter().any(|e| {
        (e.tag == ExprTag::Const || e.tag == ExprTag::Proj) && sorry_name_ids.contains(&e.a)
    }) {
        return true;
    }
    if let Some(la) = lazy_axioms {
        if la
            .stripped_val_deps
            .values()
            .any(|deps| deps.iter().any(|d| sorry_slots.contains(d)))
        {
            return true;
        }
    }
    false
}

fn collect_sorry_declarations_with_lazy(
    arena: &GlobalArena,
    name_to_decls: &FxHashMap<NameId, Vec<usize>>,
    scope_roots: &[usize],
    lazy_axioms: Option<&LazyAxiomTracker>,
    extra_theorems: &[Decl],
) -> Vec<String> {
    if arena.decls.is_empty()
        || scope_roots.is_empty()
        || !arena_mentions_sorry_ax(arena, lazy_axioms)
    {
        return Vec::new();
    }

    let mut sorry_ax_indices = Vec::new();
    let mut is_sorry_ax = vec![false; arena.decls.len()];
    for (idx, decl) in arena.decls.iter().enumerate() {
        let is_demoted = lazy_axioms.is_some_and(|la| la.demoted_theorem_slots.contains(&idx));
        if !is_demoted {
            if let Decl::Axiom { name, .. } = decl {
                if arena.format_name(*name) == "sorryAx" {
                    is_sorry_ax[idx] = true;
                    sorry_ax_indices.push(idx);
                }
            }
        }
    }
    if sorry_ax_indices.is_empty() {
        return Vec::new();
    }

    let mut extra_theorems_by_name: FxHashMap<NameId, Vec<(ExprId, ExprId)>> = FxHashMap::default();
    for extra in arena.extra_theorems.iter().chain(extra_theorems.iter()) {
        if let Decl::Theorem { name, ty, val, .. } = extra {
            extra_theorems_by_name
                .entry(*name)
                .or_default()
                .push((*ty, *val));
        }
    }

    let wk = WellKnownNames::from_arena(arena);
    let mut rev_adj: Vec<Vec<usize>> = vec![Vec::new(); arena.decls.len()];
    let mut expr_stamp = vec![0u32; arena.expr_hot.len()];
    let mut dep_stamp = vec![0u32; arena.decls.len()];
    let mut expr_stack: Vec<ExprId> = Vec::new();

    for (idx, decl) in arena.decls.iter().enumerate() {
        let stamp = (idx as u32).saturating_add(1);
        expr_stack.clear();

        let push_expr = |eid: ExprId, stamps: &mut [u32], stack: &mut Vec<ExprId>| {
            if let Some(slot) = stamps.get_mut(eid.0 as usize) {
                if *slot != stamp {
                    *slot = stamp;
                    stack.push(eid);
                }
            }
        };
        let add_name_deps = |target: NameId, rev: &mut [Vec<usize>], dstamp: &mut [u32]| {
            if let Some(indices) = name_to_decls.get(&target) {
                for &dep_idx in indices {
                    if dep_idx != idx && dep_idx < rev.len() && dstamp[dep_idx] != stamp {
                        dstamp[dep_idx] = stamp;
                        rev[dep_idx].push(idx);
                    }
                }
            }
        };

        match decl {
            Decl::Axiom { name, ty, .. } => {
                let is_demoted =
                    lazy_axioms.is_some_and(|la| la.demoted_theorem_slots.contains(&idx));
                push_expr(*ty, &mut expr_stamp, &mut expr_stack);
                if is_demoted {
                    if let Some(deps) = lazy_axioms.and_then(|la| la.stripped_val_deps.get(&idx)) {
                        for &dep_idx in deps {
                            if dep_idx != idx
                                && dep_idx < rev_adj.len()
                                && dep_stamp[dep_idx] != stamp
                            {
                                dep_stamp[dep_idx] = stamp;
                                rev_adj[dep_idx].push(idx);
                            }
                        }
                    }
                    if let Some(extras) = extra_theorems_by_name.get(name) {
                        for &(ety, eval) in extras {
                            push_expr(ety, &mut expr_stamp, &mut expr_stack);
                            push_expr(eval, &mut expr_stamp, &mut expr_stack);
                        }
                    }
                }
            }
            Decl::Theorem { name, ty, val, .. } => {
                push_expr(*ty, &mut expr_stamp, &mut expr_stack);
                push_expr(*val, &mut expr_stamp, &mut expr_stack);
                if let Some(deps) = lazy_axioms.and_then(|la| la.stripped_val_deps.get(&idx)) {
                    for &dep_idx in deps {
                        if dep_idx != idx && dep_idx < rev_adj.len() && dep_stamp[dep_idx] != stamp
                        {
                            dep_stamp[dep_idx] = stamp;
                            rev_adj[dep_idx].push(idx);
                        }
                    }
                }
                if let Some(extras) = extra_theorems_by_name.get(name) {
                    for &(ety, eval) in extras {
                        push_expr(ety, &mut expr_stamp, &mut expr_stack);
                        push_expr(eval, &mut expr_stamp, &mut expr_stack);
                    }
                }
            }
            Decl::Definition { ty, val, .. } | Decl::Opaque { ty, val, .. } => {
                push_expr(*ty, &mut expr_stamp, &mut expr_stack);
                push_expr(*val, &mut expr_stamp, &mut expr_stack);
            }
            Decl::Quot { ty, .. } => {
                push_expr(*ty, &mut expr_stamp, &mut expr_stack);
            }
            Decl::Inductive(info) => {
                push_expr(info.ty, &mut expr_stamp, &mut expr_stack);
                for &sib in &info.all {
                    add_name_deps(sib, &mut rev_adj, &mut dep_stamp);
                }
                for &ctor in &info.ctors {
                    add_name_deps(ctor, &mut rev_adj, &mut dep_stamp);
                }
            }
            Decl::Constructor(info) => {
                push_expr(info.ty, &mut expr_stamp, &mut expr_stack);
                add_name_deps(info.indep_ind, &mut rev_adj, &mut dep_stamp);
            }
            Decl::Recursor(info) => {
                push_expr(info.ty, &mut expr_stamp, &mut expr_stack);
                for &ind_n in &info.all {
                    add_name_deps(ind_n, &mut rev_adj, &mut dep_stamp);
                }
                for rule in &info.rules {
                    push_expr(rule.rhs, &mut expr_stamp, &mut expr_stack);
                }
            }
        }

        let mut implicit_seen = ImplicitDepFlags::default();
        drain_expr_stack(
            arena,
            &wk,
            &mut expr_stack,
            &mut implicit_seen,
            |eid| match expr_stamp.get_mut(eid.0 as usize) {
                Some(slot) if *slot != stamp => {
                    *slot = stamp;
                    true
                }
                _ => false,
            },
            |target_name| {
                add_name_deps(target_name, &mut rev_adj, &mut dep_stamp);
            },
        );
    }

    let mut reaches_sorry = vec![false; arena.decls.len()];
    let mut queue = Vec::new();
    for &s_idx in &sorry_ax_indices {
        reaches_sorry[s_idx] = true;
        queue.push(s_idx);
    }
    while let Some(cur) = queue.pop() {
        for &parent in &rev_adj[cur] {
            if !reaches_sorry[parent] {
                reaches_sorry[parent] = true;
                queue.push(parent);
            }
        }
    }

    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for &root in scope_roots {
        if root < reaches_sorry.len() && reaches_sorry[root] && !is_sorry_ax[root] {
            let formatted = arena.format_name(arena.decls[root].name());
            if seen.insert(formatted.clone()) {
                out.push(formatted);
            }
        }
    }
    out.sort();
    out
}

#[allow(clippy::too_many_arguments)]
fn collect_receipt_data(
    arena: &GlobalArena,
    mode: RunMode,
    kproof_root_names: &[NameId],
    delta_decl_start: Option<usize>,
    upgraded_indices: &[usize],
    check_axioms_of: &[String],
    lazy_axioms: Option<&LazyAxiomTracker>,
    extra_theorems: &[Decl],
    audit: Option<&AxiomAuditReport>,
    opts: ReceiptCollectOpts,
) -> ReceiptData {
    if arena.decls.is_empty() {
        return ReceiptData::default();
    }

    // Fast path for plain `--json` without `--receipt-out` or `--check-axioms-of`:
    // skip target hashing (`CanonicalExprHasher`) and skip building `name_to_decls`
    // unless `sorryAx` actually exists in non-lazy / tracked scope.
    if !opts.include_targets && check_axioms_of.is_empty() && mode != RunMode::OleanAndKProof {
        let axioms = if let Some(a) = audit {
            a.used_axioms.clone()
        } else {
            collect_all_arena_axioms(arena, lazy_axioms)
        };
        let sorry_declarations =
            if opts.skip_sorry_scan || !arena_mentions_sorry_ax(arena, lazy_axioms) {
                Vec::new()
            } else {
                let name_to_decls = build_name_to_decls(arena);
                let scope_roots: Vec<usize> = (0..arena.decls.len()).collect();
                collect_sorry_declarations_with_lazy(
                    arena,
                    &name_to_decls,
                    &scope_roots,
                    lazy_axioms,
                    extra_theorems,
                )
            };
        return ReceiptData {
            targets: Vec::new(),
            axioms,
            sorry_declarations,
        };
    }

    let name_to_decls = build_name_to_decls(arena);
    let (axiom_roots, _) = resolve_scope_roots(
        arena,
        mode,
        &name_to_decls,
        kproof_root_names,
        delta_decl_start,
        upgraded_indices,
        check_axioms_of,
    );

    let axioms = if let Some(a) = audit
        .filter(|a| mode != RunMode::OleanAndKProof && a.checked_axiom_roots == axiom_roots.len())
    {
        a.used_axioms.clone()
    } else {
        collect_transitive_axioms_with_lazy(
            arena,
            &name_to_decls,
            &axiom_roots,
            lazy_axioms,
            extra_theorems,
        )
    };
    let sorry_declarations = if opts.skip_sorry_scan {
        Vec::new()
    } else {
        collect_sorry_declarations_with_lazy(
            arena,
            &name_to_decls,
            &axiom_roots,
            lazy_axioms,
            extra_theorems,
        )
    };

    let targets = if opts.include_targets {
        // Soundness invariant: `target_roots ⊆ axiom_roots` in every mode so no
        // target can be attested in `receipt.targets` without full axiom/sorry auditing.
        let target_roots = &axiom_roots;
        let mut hasher = CanonicalExprHasher::new();
        let mut out = Vec::with_capacity(target_roots.len());
        for &idx in target_roots {
            if let Some(decl) = arena.decls.get(idx) {
                out.push(ReceiptTarget {
                    name: format_receipt_target_name(arena, decl.name()),
                    type_sha256: hasher.decl_type_sha256(arena, decl),
                });
            }
        }
        out.sort();
        out.dedup();
        out
    } else {
        Vec::new()
    };

    ReceiptData {
        targets,
        axioms,
        sorry_declarations,
    }
}

fn format_receipt_target_name(arena: &GlobalArena, id: NameId) -> String {
    let name = arena.format_name(id);
    if name.is_empty() {
        "[empty]".to_string()
    } else {
        name
    }
}

fn canonical_olean_input_path(mod_name: &str, ext: &str) -> String {
    format!("{}.{ext}", mod_name.replace('.', "/"))
}

fn normalize_slash_path(path: &Path) -> String {
    let mut parts: Vec<String> = Vec::new();
    let mut is_abs = false;
    for comp in path.components() {
        match comp {
            Component::Prefix(p) => {
                let s = p.as_os_str().to_string_lossy();
                let stripped = s
                    .strip_prefix(r"\\?\UNC\")
                    .map(|rest| format!("//{rest}"))
                    .or_else(|| s.strip_prefix(r"\\?\").map(str::to_string))
                    .unwrap_or_else(|| s.into_owned());
                parts.push(stripped.replace('\\', "/"));
            }
            Component::RootDir => is_abs = true,
            Component::CurDir => {}
            Component::ParentDir => {
                if parts.last().is_some_and(|p| p != "..") {
                    parts.pop();
                } else if !is_abs {
                    parts.push("..".to_string());
                }
            }
            Component::Normal(seg) => {
                parts.push(seg.to_string_lossy().into_owned());
            }
        }
    }
    let mut out = if is_abs {
        if parts.first().is_some_and(|p| p.ends_with(':')) {
            format!("{}/{}", parts[0], parts[1..].join("/"))
        } else {
            format!("/{}", parts.join("/"))
        }
    } else {
        parts.join("/")
    };
    if out.is_empty() {
        out.push('.');
    }
    out
}

fn canonical_input_file_path(raw: &str) -> String {
    let p = Path::new(raw);
    if let (Ok(cwd), Ok(canon)) = (
        env::current_dir().and_then(fs::canonicalize),
        fs::canonicalize(p),
    ) {
        if let Ok(rel) = canon.strip_prefix(&cwd) {
            let norm = normalize_slash_path(rel);
            if !norm.is_empty() && norm != "." {
                return norm;
            }
        }
    }
    normalize_slash_path(p)
}

fn append_olean_digests_to_receipt(digests: Vec<LoadedInputDigest>, out: &mut Vec<ReceiptInput>) {
    for d in digests {
        out.push(ReceiptInput {
            kind: d.kind.to_string(),
            path: canonical_olean_input_path(&d.module, d.ext),
            bytes: d.bytes,
            sha256: d.sha256,
        });
    }
}

fn snapshot_kproof_provenance_path(raw: &str) -> String {
    fs::canonicalize(raw)
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|_| raw.to_string())
}

fn record_kproof_bytes_input(path: &str, bytes: &[u8], out: &mut Vec<ReceiptInput>) {
    out.push(ReceiptInput {
        kind: "kproof".to_string(),
        path: canonical_input_file_path(path),
        bytes: bytes.len() as u64,
        sha256: sha256_hex(bytes),
    });
}

fn record_snapshot_inputs_to_receipt(
    snap_path: &str,
    snap_bytes: u64,
    snap_sha256: String,
    provenance: &[SnapshotInputProvenance],
    out: &mut Vec<ReceiptInput>,
) {
    out.push(ReceiptInput {
        kind: "flksnap".to_string(),
        path: canonical_input_file_path(snap_path),
        bytes: snap_bytes,
        sha256: snap_sha256,
    });
    for p in provenance {
        if !p.kind.is_empty() && !p.module.is_empty() && is_valid_sha256_hex(&p.sha256) {
            let path = if p.ext == "kproof" {
                // Never call `fs::canonicalize` on untrusted provenance strings from a `.flksnap`.
                normalize_slash_path(Path::new(&p.module))
            } else {
                canonical_olean_input_path(&p.module, &p.ext)
            };
            out.push(ReceiptInput {
                kind: p.kind.clone(),
                path,
                bytes: p.bytes,
                sha256: p.sha256.clone(),
            });
        }
    }
}

fn paths_refer_to_same_file(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    if let (Ok(ca), Ok(cb)) = (fs::canonicalize(a), fs::canonicalize(b)) {
        if ca == cb {
            return true;
        }
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if let (Ok(ma), Ok(mb)) = (fs::metadata(a), fs::metadata(b)) {
            if ma.dev() == mb.dev() && ma.ino() == mb.ino() {
                return true;
            }
        }
    }
    false
}

fn loader_error_outcome(err: KernelError) -> KernelOutcome {
    if matches!(err.code, "kproof_io" | "olean_io") {
        KernelOutcome::Declined(err.to_string())
    } else {
        KernelOutcome::Rejected(err)
    }
}

#[allow(clippy::too_many_arguments)]
fn enforce_kproof_compiler_axiom_gate(
    arena: &GlobalArena,
    name_to_decls: &FxHashMap<NameId, Vec<usize>>,
    kproof_root_names: &[NameId],
    delta_decl_start: Option<usize>,
    upgraded_indices: &[usize],
    lazy_axioms: Option<&LazyAxiomTracker>,
    extra_theorems: &[Decl],
    outcome: &mut KernelOutcome,
) {
    if !matches!(outcome, KernelOutcome::Accepted)
        || (kproof_root_names.is_empty()
            && delta_decl_start.is_none_or(|start| start >= arena.decls.len())
            && upgraded_indices.is_empty())
    {
        return;
    }
    let mut roots = Vec::new();
    for &name in kproof_root_names {
        if let Some(indices) = name_to_decls.get(&name) {
            roots.extend_from_slice(indices);
        }
    }
    if let Some(start) = delta_decl_start {
        roots.extend(start..arena.decls.len());
    }
    roots.extend_from_slice(upgraded_indices);
    roots.sort_unstable();
    roots.dedup();
    if roots.is_empty() {
        return;
    }
    let used = collect_transitive_axioms_with_lazy(
        arena,
        name_to_decls,
        &roots,
        lazy_axioms,
        extra_theorems,
    );
    if let Some(ax) = used.iter().find(|a| is_compiler_trust_axiom_name(a)) {
        *outcome = KernelOutcome::Declined(format!("unsupported compiler axiom: {ax}"));
    }
}

fn prepare_olean_arena_order(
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

fn enforce_builtins_pin(arena: &GlobalArena, verify: bool, outcome: &mut KernelOutcome) {
    if verify && matches!(outcome, KernelOutcome::Accepted) {
        if let Err(err) = verify_builtins(arena) {
            *outcome = KernelOutcome::Rejected(err);
        }
    }
}

fn disallowed_axioms_error(disallowed: &[String]) -> KernelOutcome {
    KernelOutcome::Rejected(KernelError::new(
        "DISALLOWED_AXIOM",
        format!("disallowed axiom(s): {}", disallowed.join(", ")),
    ))
}

fn unknown_decl_roots_error(missing: &[String]) -> KernelOutcome {
    KernelOutcome::Rejected(KernelError::new(
        "UNKNOWN_DECL",
        format!(
            "declaration(s) not found for --check-axioms-of: {}",
            missing.join(", ")
        ),
    ))
}

fn audit_axioms(
    arena: &GlobalArena,
    mode: RunMode,
    kproof_root_names: &[NameId],
    allowed: Option<&[String]>,
    check_axioms_of: &[String],
    outcome: &mut KernelOutcome,
) -> Option<AxiomAuditReport> {
    audit_axioms_with_lazy(
        arena,
        mode,
        kproof_root_names,
        None,
        &[],
        allowed,
        check_axioms_of,
        None,
        &[],
        None,
        outcome,
    )
}

#[allow(clippy::too_many_arguments)]
fn audit_axioms_with_lazy(
    arena: &GlobalArena,
    mode: RunMode,
    kproof_root_names: &[NameId],
    delta_decl_start: Option<usize>,
    upgraded_indices: &[usize],
    allowed: Option<&[String]>,
    check_axioms_of: &[String],
    lazy_axioms: Option<&LazyAxiomTracker>,
    extra_theorems: &[Decl],
    precomputed_name_to_decls: Option<&FxHashMap<NameId, Vec<usize>>>,
    outcome: &mut KernelOutcome,
) -> Option<AxiomAuditReport> {
    if allowed.is_none() && check_axioms_of.is_empty() {
        return None;
    }

    // Fast path for full-arena `--allowed-axioms` without `--check-axioms-of` or `.kproof`
    // overlays: every `Decl::Axiom` in `arena.decls` is already a root, so transitive
    // reachability equals `collect_all_arena_axioms()` in O(N_decls) without walking exprs.
    let (used_axioms, checked_axiom_roots, missing_roots) = if check_axioms_of.is_empty()
        && mode != RunMode::OleanAndKProof
        && delta_decl_start.is_none()
        && upgraded_indices.is_empty()
    {
        (
            collect_all_arena_axioms(arena, lazy_axioms),
            arena.decls.len(),
            Vec::new(),
        )
    } else {
        let owned_map;
        let name_to_decls = match precomputed_name_to_decls {
            Some(map) => map,
            None => {
                owned_map = build_name_to_decls(arena);
                &owned_map
            }
        };
        let (roots, missing_roots) = resolve_scope_roots(
            arena,
            mode,
            name_to_decls,
            kproof_root_names,
            delta_decl_start,
            upgraded_indices,
            check_axioms_of,
        );
        let checked_axiom_roots = roots.len();
        let used_axioms = collect_transitive_axioms_with_lazy(
            arena,
            name_to_decls,
            &roots,
            lazy_axioms,
            extra_theorems,
        );
        (used_axioms, checked_axiom_roots, missing_roots)
    };
    let disallowed_axioms = allowed.map(|allowed_list| {
        let allowed_set: HashSet<&str> = allowed_list.iter().map(String::as_str).collect();
        used_axioms
            .iter()
            .filter(|ax| !allowed_set.contains(ax.as_str()))
            .cloned()
            .collect::<Vec<_>>()
    });

    if matches!(outcome, KernelOutcome::Accepted) {
        if !missing_roots.is_empty() {
            *outcome = unknown_decl_roots_error(&missing_roots);
        } else if let Some(disallowed) = disallowed_axioms.as_deref() {
            if !disallowed.is_empty() {
                *outcome = disallowed_axioms_error(disallowed);
            }
        }
    }

    Some(AxiomAuditReport {
        used_axioms,
        disallowed_axioms,
        checked_axiom_roots,
    })
}

fn empty_audit_report(
    allowed: Option<&[String]>,
    check_axioms_of: &[String],
) -> Option<AxiomAuditReport> {
    if allowed.is_none() && check_axioms_of.is_empty() {
        return None;
    }
    Some(AxiomAuditReport {
        used_axioms: Vec::new(),
        disallowed_axioms: allowed.map(|_| Vec::new()),
        checked_axiom_roots: 0,
    })
}

fn build_run_label(
    mode: RunMode,
    olean_modules: &[String],
    kproof_files: &[String],
    kproof_modules: &[String],
) -> String {
    match mode {
        RunMode::Olean => olean_modules.join(","),
        RunMode::KProof => {
            if kproof_modules.len() == kproof_files.len() && !kproof_modules.is_empty() {
                kproof_modules.join(",")
            } else {
                kproof_files.join(",")
            }
        }
        RunMode::OleanAndKProof => {
            let mut parts = olean_modules.to_vec();
            if kproof_modules.len() == kproof_files.len() && !kproof_modules.is_empty() {
                parts.extend(kproof_modules.iter().cloned());
            } else {
                parts.extend(kproof_files.iter().cloned());
            }
            parts.join(",")
        }
        RunMode::Ndjson => String::new(),
    }
}

#[allow(clippy::too_many_arguments)]
fn fail_loaded_arena(
    arena: &GlobalArena,
    mode: RunMode,
    kproof_root_names: &[NameId],
    delta_decl_start: Option<usize>,
    upgraded_indices: &[usize],
    allowed: Option<&[String]>,
    check_axioms_of: &[String],
    lazy_axioms: Option<&LazyAxiomTracker>,
    extra_theorems: &[Decl],
    receipt_summary_needed: bool,
    receipt_opts: ReceiptCollectOpts,
    err: KernelError,
) -> (
    KernelOutcome,
    CheckStats,
    Option<AxiomAuditReport>,
    ReceiptData,
) {
    let stats = CheckStats {
        total_decls: arena.num_decls(),
        ..CheckStats::default()
    };
    let mut outcome = loader_error_outcome(err);
    let audit = audit_axioms_with_lazy(
        arena,
        mode,
        kproof_root_names,
        delta_decl_start,
        upgraded_indices,
        allowed,
        check_axioms_of,
        lazy_axioms,
        extra_theorems,
        None,
        &mut outcome,
    );
    let receipt_data = if receipt_summary_needed {
        collect_receipt_data(
            arena,
            mode,
            kproof_root_names,
            delta_decl_start,
            upgraded_indices,
            check_axioms_of,
            lazy_axioms,
            extra_theorems,
            audit.as_ref(),
            receipt_opts,
        )
    } else {
        ReceiptData::default()
    };
    (outcome, stats, audit, receipt_data)
}

fn run_module_or_kproof_mode(cli: &CliArgs) -> ! {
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

    let (mut outcome, stats, audit, receipt_data, total_wall) = (|| {
        if let Some(snap_path) = cli.snapshot_in.as_deref() {
            let loaded_snap = if full_receipt {
                match load_snapshot_file_with_digest(Path::new(snap_path), eff_threads) {
                    Ok((snap, snap_bytes, snap_sha256)) => {
                        record_snapshot_inputs_to_receipt(
                            snap_path,
                            snap_bytes,
                            snap_sha256,
                            &snap.meta.provenance,
                            &mut receipt_inputs,
                        );
                        snap
                    }
                    Err(err) => {
                        let total_wall = wall_start.elapsed();
                        return (
                            KernelOutcome::Rejected(err),
                            CheckStats::default(),
                            empty_audit_report(cli.allowed_axioms.as_deref(), &cli.check_axioms_of),
                            ReceiptData::default(),
                            total_wall,
                        );
                    }
                }
            } else {
                match load_snapshot_file(Path::new(snap_path), eff_threads) {
                    Ok(snap) => snap,
                    Err(err) => {
                        let total_wall = wall_start.elapsed();
                        return (
                            KernelOutcome::Rejected(err),
                            CheckStats::default(),
                            empty_audit_report(cli.allowed_axioms.as_deref(), &cli.check_axioms_of),
                            ReceiptData::default(),
                            total_wall,
                        );
                    }
                }
            };
            if cli.policy == Some(CheckPolicy::StrictArena)
                && loaded_snap.meta.policy == CheckPolicy::OleanLibrary
            {
                let total_wall = wall_start.elapsed();
                return (
                    KernelOutcome::Rejected(KernelError::new(
                        "SNAPSHOT_POLICY_MISMATCH",
                        "cannot load an OleanLibrary .flksnap under --strict-arena",
                    )),
                    CheckStats::default(),
                    empty_audit_report(cli.allowed_axioms.as_deref(), &cli.check_axioms_of),
                    ReceiptData::default(),
                    total_wall,
                );
            }
            let is_lazy_snapshot = (loaded_snap.meta.flags & SNAPSHOT_FLAG_LAZY_ELIDED_PROOFS) != 0;
            let loaded_lazy_meta = loaded_snap.lazy_meta;
            let is_legacy_lazy_snapshot = is_lazy_snapshot && loaded_lazy_meta.is_none();
            if is_legacy_lazy_snapshot && !cli.kproof_files.is_empty() {
                let total_wall = wall_start.elapsed();
                return (
                    KernelOutcome::Rejected(KernelError::new(
                        "SNAPSHOT_LAZY_UNSUPPORTED_WITH_KPROOF",
                        "cannot overlay --kproof onto a legacy v1 --lazy-proofs .flksnap (elided proof dependency graph is not preserved in v1 snapshots)",
                    )),
                    CheckStats::default(),
                    empty_audit_report(cli.allowed_axioms.as_deref(), &cli.check_axioms_of),
                    ReceiptData::default(),
                    total_wall,
                );
            }
            if is_legacy_lazy_snapshot
                && (cli.allowed_axioms.is_some() || !cli.check_axioms_of.is_empty())
            {
                let total_wall = wall_start.elapsed();
                return (
                    KernelOutcome::Rejected(KernelError::new(
                        "SNAPSHOT_LAZY_UNSUPPORTED_WITH_AXIOM_AUDIT",
                        "cannot run --allowed-axioms or --check-axioms-of on a legacy v1 --lazy-proofs .flksnap (elided proof dependency graph is not preserved in v1 snapshots)",
                    )),
                    CheckStats::default(),
                    empty_audit_report(cli.allowed_axioms.as_deref(), &cli.check_axioms_of),
                    ReceiptData::default(),
                    total_wall,
                );
            }
            if cli.verify_snapshot_inputs {
                let search = build_search_path(&cli.lean_paths);
                if let Err(err) = verify_snapshot_inputs_with_roots(
                    &loaded_snap.meta.provenance,
                    &search,
                    &verify_kproof_roots,
                    eff_threads,
                ) {
                    let total_wall = wall_start.elapsed();
                    return (
                        KernelOutcome::Rejected(err),
                        CheckStats::default(),
                        empty_audit_report(cli.allowed_axioms.as_deref(), &cli.check_axioms_of),
                        ReceiptData::default(),
                        total_wall,
                    );
                }
            }
            policy = cli.policy.unwrap_or(loaded_snap.meta.policy);
            loaded_snapshot_policy = Some(loaded_snap.meta.policy);
            loaded_snapshot_flags = loaded_snap.meta.flags;
            effective_modules = loaded_snap.meta.modules;
            snapshot_provenance = loaded_snap.meta.provenance;
            arena = loaded_snap.arena;
            lazy_snapshot_meta = loaded_lazy_meta;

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

        if cli.lazy_proofs {
            let search = olean_search.as_ref().expect("lazy_proofs requires --olean");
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
                ..CheckConfig::default()
            };
            let mut session = StreamingV2Session::new(config);
            let audit_needed = cli.allowed_axioms.is_some() || !cli.check_axioms_of.is_empty();
            let mut axiom_tracker = (receipt_summary_needed
                || audit_needed
                || !cli.kproof_files.is_empty()
                || cli.snapshot_out.is_some())
            .then(|| LazyAxiomTracker::new(track_theorem_val_deps));
            let mut hook_outcome: Option<KernelOutcome> = None;
            let mut partial_waves = 0usize;
            let mut partial_modules = 0usize;
            let mut partial_thms_stripped = 0usize;
            let mut partial_peak_exprs = 0usize;
            let mut partial_retained_exprs = 0usize;
            let mut partial_reclaimed_exprs = 0usize;

            let lazy_res = load_closure_lazy_with_two_phase_hooks_and_digests(
                search,
                &cli.olean_modules,
                &lazy_opts,
                eff_threads,
                capture_olean_digests.then_some(&mut olean_digests),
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
                        if let Some(tracker) = axiom_tracker.as_mut() {
                            tracker.record_wave_precomputed(wave_arena, &ctx, wave_exact_deps);
                        }
                        Ok(())
                    }
                },
            );

            match lazy_res {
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
            }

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
                    .map(|(idx, _, _)| *idx)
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
            let audit = audit_axioms_with_lazy(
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
                &mut outcome,
            );
            let total_wall = wall_start.elapsed();
            let receipt_data = if receipt_summary_needed {
                collect_receipt_data(
                    &arena,
                    mode,
                    &kproof_root_names,
                    Some(delta_decl_start),
                    &all_upgraded_indices,
                    &cli.check_axioms_of,
                    axiom_tracker.as_ref(),
                    &extra_theorems,
                    audit.as_ref(),
                    receipt_opts,
                )
            } else {
                ReceiptData::default()
            };
            if cli.snapshot_out.is_some() && matches!(outcome, KernelOutcome::Accepted) {
                if !extra_theorems.is_empty() {
                    arena.extra_theorems.extend(extra_theorems);
                }
                if let Some(tracker) = axiom_tracker.as_ref() {
                    lazy_snapshot_meta =
                        Some(tracker.export_snapshot_meta(session.export_elided_proof_deps()));
                }
            }
            return (outcome, session.stats(), audit, receipt_data, total_wall);
        }

        if let Some(search) = olean_search.as_ref() {
            let load_res: Result<(GlobalArena, ModuleClosureSummary), KernelError> =
                if cli.public_only {
                    load_module_closure_parallel_with_digests(
                        search,
                        &cli.olean_modules,
                        LoadOptions::default(),
                        eff_threads,
                        capture_olean_digests.then_some(&mut olean_digests),
                    )
                } else {
                    load_module_closure_with_private_with_digests(
                        search,
                        &cli.olean_modules,
                        LoadOptions::default(),
                        eff_threads,
                        capture_olean_digests.then_some(&mut olean_digests),
                    )
                    .map(|(loaded, priv_summary)| (loaded, priv_summary.base))
                };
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
                ..CheckConfig::default()
            };
            let loaded_lazy_tracker = lazy_snapshot_meta
                .as_ref()
                .map(LazyAxiomTracker::from_snapshot_meta);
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
                        let audit = audit_axioms_with_lazy(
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
                            &mut base_outcome,
                        );
                        let total_wall = wall_start.elapsed();
                        let receipt_data = if receipt_summary_needed {
                            collect_receipt_data(
                                &arena,
                                mode,
                                &kproof_root_names,
                                None,
                                &[],
                                &cli.check_axioms_of,
                                loaded_lazy_tracker.as_ref(),
                                &[],
                                audit.as_ref(),
                                receipt_opts,
                            )
                        } else {
                            ReceiptData::default()
                        };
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
                    let audit = audit_axioms(
                        &arena,
                        mode,
                        &kproof_root_names,
                        cli.allowed_axioms.as_deref(),
                        &cli.check_axioms_of,
                        &mut base_outcome,
                    );
                    let total_wall = wall_start.elapsed();
                    let receipt_data = if receipt_summary_needed {
                        collect_receipt_data(
                            &arena,
                            mode,
                            &kproof_root_names,
                            None,
                            &[],
                            &cli.check_axioms_of,
                            None,
                            &[],
                            audit.as_ref(),
                            receipt_opts,
                        )
                    } else {
                        ReceiptData::default()
                    };
                    return (base_outcome, base_stats, audit, receipt_data, total_wall);
                }
                v2
            };

            let base_decl_len = arena.num_decls();
            let mut all_upgraded_indices: Vec<usize> = Vec::new();
            let mut all_extra_theorems: Vec<Decl> = Vec::new();
            let mut preloaded_iter = preloaded_kproofs.take().map(Vec::into_iter);
            for path in &cli.kproof_files {
                let raw_res = if let Some(iter) = preloaded_iter.as_mut() {
                    iter.next()
                        .expect("preloaded kproof count matches cli.kproof_files")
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
                        for (idx, _, _) in merge_delta.upgraded_base_undo {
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
            let audit = audit_axioms_with_lazy(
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
                &mut outcome,
            );
            let total_wall = wall_start.elapsed();
            let receipt_data = if receipt_summary_needed {
                collect_receipt_data(
                    &arena,
                    mode,
                    &kproof_root_names,
                    Some(base_decl_len),
                    &all_upgraded_indices,
                    &cli.check_axioms_of,
                    loaded_lazy_tracker.as_ref(),
                    &all_extra_theorems,
                    audit.as_ref(),
                    receipt_opts,
                )
            } else {
                ReceiptData::default()
            };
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
            ..CheckConfig::default()
        };
        // When `--verify-builtins` is active in consuming mode, extract ONLY the pure-structural
        // watched-builtins declaration subgraph (< 1 MiB, zero symbolic evaluation) BEFORE
        // consuming `arena`, then run `enforce_builtins_pin(&mini_arena, ...)` STRICTLY AFTER
        // `check_arena_v2_consuming` returns `Accepted`. This guarantees `AuditEval` NEVER touches
        // an unverified arena (preventing Ω infinite loops, OOMs, and malformed-RecEntry aborts).
        let builtins_mini = if cli.snapshot_out.is_none() && cli.verify_builtins {
            extract_builtins_audit_subset(&arena)
        } else {
            None
        };
        let can_consume =
            cli.snapshot_out.is_none() && (!cli.verify_builtins || builtins_mini.is_some());
        if can_consume {
            let mut pre_audit_outcome = KernelOutcome::Accepted;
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
                    &mut pre_audit_outcome,
                );
            }
            let audit = audit_axioms(
                &arena,
                mode,
                &kproof_root_names,
                cli.allowed_axioms.as_deref(),
                &cli.check_axioms_of,
                &mut pre_audit_outcome,
            );
            let receipt_data = if receipt_summary_needed {
                collect_receipt_data(
                    &arena,
                    mode,
                    &kproof_root_names,
                    None,
                    &[],
                    &cli.check_axioms_of,
                    None,
                    &[],
                    audit.as_ref(),
                    receipt_opts,
                )
            } else {
                ReceiptData::default()
            };
            let (mut outcome, stats) = check_arena_v2_consuming(&mut arena, config);
            if let Some(mini_arena) = builtins_mini.as_ref() {
                enforce_builtins_pin(mini_arena, cli.verify_builtins, &mut outcome);
            }
            if matches!(outcome, KernelOutcome::Accepted) {
                outcome = pre_audit_outcome;
            }
            let total_wall = wall_start.elapsed();
            (outcome, stats, audit, receipt_data, total_wall)
        } else {
            let (mut outcome, stats) = check_arena_v2(&arena, config);
            enforce_builtins_pin(&arena, cli.verify_builtins, &mut outcome);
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
                    &mut outcome,
                );
            }
            let audit = audit_axioms(
                &arena,
                mode,
                &kproof_root_names,
                cli.allowed_axioms.as_deref(),
                &cli.check_axioms_of,
                &mut outcome,
            );
            let total_wall = wall_start.elapsed();
            let receipt_data = if receipt_summary_needed {
                collect_receipt_data(
                    &arena,
                    mode,
                    &kproof_root_names,
                    None,
                    &[],
                    &cli.check_axioms_of,
                    None,
                    &[],
                    audit.as_ref(),
                    receipt_opts,
                )
            } else {
                ReceiptData::default()
            };
            (outcome, stats, audit, receipt_data, total_wall)
        }
    })();

    let effective_public_only =
        cli.public_only || (loaded_snapshot_flags & SNAPSHOT_FLAG_PUBLIC_ONLY) != 0;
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
            if effective_lazy_proofs {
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

#[allow(clippy::too_many_arguments)]
fn check_ndjson_parse_result_for_audit(
    parse_result: Result<GlobalArena, KernelError>,
    summary: &NdjsonStreamSummary,
    empty_file_msg: &'static str,
    config: CheckConfig,
    verify_builtins_flag: bool,
    sandbox_strict: bool,
    allowed: Option<&[String]>,
    check_axioms_of: &[String],
    receipt_summary_needed: bool,
    receipt_opts: ReceiptCollectOpts,
    wall_start: Option<Instant>,
) -> (
    KernelOutcome,
    CheckStats,
    Option<AxiomAuditReport>,
    ReceiptData,
    Duration,
) {
    match parse_result {
        Ok(_) if !summary.has_records => {
            let msg = if summary.bytes_read == 0 {
                empty_file_msg
            } else {
                "empty ndjson input"
            };
            (
                KernelOutcome::Rejected(KernelError::new("EMPTY_INPUT", msg)),
                CheckStats::default(),
                empty_audit_report(allowed, check_axioms_of),
                ReceiptData::default(),
                wall_start.map_or(Duration::ZERO, |t| t.elapsed()),
            )
        }
        Ok(mut arena) => {
            arena.finalize_readonly();
            arena.drop_expr_intern_tables();
            if sandbox_strict {
                if let Err(msg) = sandbox_linux::apply_strict_sandbox() {
                    return (
                        KernelOutcome::Declined(format!("sandbox error: {msg}")),
                        CheckStats::default(),
                        empty_audit_report(allowed, check_axioms_of),
                        ReceiptData::default(),
                        wall_start.map_or(Duration::ZERO, |t| t.elapsed()),
                    );
                }
            }
            let builtins_mini = if verify_builtins_flag {
                extract_builtins_audit_subset(&arena)
            } else {
                None
            };
            let mut pre_audit_outcome = KernelOutcome::Accepted;
            let audit = audit_axioms(
                &arena,
                RunMode::Ndjson,
                &[],
                allowed,
                check_axioms_of,
                &mut pre_audit_outcome,
            );
            let receipt_data = if receipt_summary_needed {
                collect_receipt_data(
                    &arena,
                    RunMode::Ndjson,
                    &[],
                    None,
                    &[],
                    check_axioms_of,
                    None,
                    &[],
                    audit.as_ref(),
                    receipt_opts,
                )
            } else {
                ReceiptData::default()
            };
            let (mut outcome, stats) = if !verify_builtins_flag || builtins_mini.is_some() {
                let (mut o, s) = check_arena_v2_consuming(&mut arena, config);
                if let Some(mini_arena) = builtins_mini.as_ref() {
                    enforce_builtins_pin(mini_arena, verify_builtins_flag, &mut o);
                }
                (o, s)
            } else {
                let (mut o, s) = check_arena_v2(&arena, config);
                enforce_builtins_pin(&arena, verify_builtins_flag, &mut o);
                (o, s)
            };
            if matches!(outcome, KernelOutcome::Accepted) {
                outcome = pre_audit_outcome;
            }
            let total_wall = wall_start.map_or(Duration::ZERO, |t| t.elapsed());
            (outcome, stats, audit, receipt_data, total_wall)
        }
        Err(e)
            if e.code == "UNIMPLEMENTED"
                || e.code == "DECLINED_LIMIT"
                || e.code == "UNSUPPORTED_FORMAT" =>
        {
            (
                KernelOutcome::Declined(e.detail),
                CheckStats::default(),
                empty_audit_report(allowed, check_axioms_of),
                ReceiptData::default(),
                wall_start.map_or(Duration::ZERO, |t| t.elapsed()),
            )
        }
        Err(e) => (
            KernelOutcome::Rejected(e),
            CheckStats::default(),
            empty_audit_report(allowed, check_axioms_of),
            ReceiptData::default(),
            wall_start.map_or(Duration::ZERO, |t| t.elapsed()),
        ),
    }
}

fn check_ndjson_direct_parse_result(
    parse_result: Result<DirectProgram, KernelError>,
    summary: &NdjsonStreamSummary,
    empty_file_msg: &'static str,
    config: CheckConfig,
    verify_builtins_flag: bool,
    sandbox_strict: bool,
) -> (KernelOutcome, CheckStats) {
    match parse_result {
        Ok(_) if !summary.has_records => {
            let msg = if summary.bytes_read == 0 {
                empty_file_msg
            } else {
                "empty ndjson input"
            };
            (
                KernelOutcome::Rejected(KernelError::new("EMPTY_INPUT", msg)),
                CheckStats::default(),
            )
        }
        Ok(program) => {
            if sandbox_strict {
                if let Err(msg) = sandbox_linux::apply_strict_sandbox() {
                    return (
                        KernelOutcome::Declined(format!("sandbox error: {msg}")),
                        CheckStats::default(),
                    );
                }
            }
            let (mut outcome, stats) = check_direct_program(&program, config);
            if verify_builtins_flag && matches!(outcome, KernelOutcome::Accepted) {
                if let Err(err) = verify_builtins_direct(&program) {
                    outcome = KernelOutcome::Rejected(err);
                }
            }
            (outcome, stats)
        }
        Err(e)
            if e.code == "UNIMPLEMENTED"
                || e.code == "DECLINED_LIMIT"
                || e.code == "UNSUPPORTED_FORMAT" =>
        {
            (KernelOutcome::Declined(e.detail), CheckStats::default())
        }
        Err(e) => (KernelOutcome::Rejected(e), CheckStats::default()),
    }
}

#[allow(clippy::too_many_arguments)]
fn check_ndjson_file_for_audit(
    path: &str,
    config: CheckConfig,
    verify_builtins_flag: bool,
    sandbox_strict: bool,
    allowed: Option<&[String]>,
    check_axioms_of: &[String],
    receipt_summary_needed: bool,
    include_inputs: bool,
    receipt_opts: ReceiptCollectOpts,
    wall_start: Instant,
) -> (
    KernelOutcome,
    CheckStats,
    Option<AxiomAuditReport>,
    Vec<ReceiptInput>,
    ReceiptData,
    Duration,
) {
    if allowed.is_none() && check_axioms_of.is_empty() && !receipt_summary_needed {
        let (parse_result, summary) = match parse_ndjson_file_direct_bounded(
            Path::new(path),
            DEFAULT_MAX_NDJSON_FILE_BYTES,
            include_inputs,
            config.policy,
        ) {
            Ok(res) => res,
            Err(e) if e.code == "NDJSON_LIMIT" => {
                return (
                    KernelOutcome::Rejected(e),
                    CheckStats::default(),
                    None,
                    Vec::new(),
                    ReceiptData::default(),
                    wall_start.elapsed(),
                );
            }
            Err(e) => {
                return (
                    KernelOutcome::Declined(format!("[{}] {}", e.code, e.detail)),
                    CheckStats::default(),
                    None,
                    Vec::new(),
                    ReceiptData::default(),
                    wall_start.elapsed(),
                );
            }
        };
        let (outcome, stats) = check_ndjson_direct_parse_result(
            parse_result,
            &summary,
            "empty file",
            config,
            verify_builtins_flag,
            sandbox_strict,
        );
        let total_wall = wall_start.elapsed();
        let inputs = if include_inputs {
            vec![ReceiptInput {
                kind: "ndjson".to_string(),
                path: canonical_input_file_path(path),
                bytes: summary.bytes_read,
                sha256: summary.sha256.unwrap_or_default(),
            }]
        } else {
            Vec::new()
        };
        return (
            outcome,
            stats,
            None,
            inputs,
            ReceiptData::default(),
            total_wall,
        );
    }

    let (parse_result, summary) = match parse_ndjson_file_bounded(
        Path::new(path),
        DEFAULT_MAX_NDJSON_FILE_BYTES,
        include_inputs,
    ) {
        Ok(res) => res,
        Err(e) if e.code == "NDJSON_LIMIT" => {
            return (
                KernelOutcome::Rejected(e),
                CheckStats::default(),
                empty_audit_report(allowed, check_axioms_of),
                Vec::new(),
                ReceiptData::default(),
                wall_start.elapsed(),
            );
        }
        Err(e) => {
            return (
                KernelOutcome::Declined(format!("[{}] {}", e.code, e.detail)),
                CheckStats::default(),
                empty_audit_report(allowed, check_axioms_of),
                Vec::new(),
                ReceiptData::default(),
                wall_start.elapsed(),
            );
        }
    };
    let (outcome, stats, audit, receipt_data, total_wall) = check_ndjson_parse_result_for_audit(
        parse_result,
        &summary,
        "empty file",
        config,
        verify_builtins_flag,
        sandbox_strict,
        allowed,
        check_axioms_of,
        receipt_summary_needed,
        receipt_opts,
        Some(wall_start),
    );
    let inputs = if include_inputs {
        vec![ReceiptInput {
            kind: "ndjson".to_string(),
            path: canonical_input_file_path(path),
            bytes: summary.bytes_read,
            sha256: summary.sha256.unwrap_or_default(),
        }]
    } else {
        Vec::new()
    };
    (outcome, stats, audit, inputs, receipt_data, total_wall)
}

fn name_needs_formatted_fallback(arena: &GlobalArena, mut nid: NameId) -> bool {
    if nid == NameId::ANONYMOUS {
        return true;
    }
    loop {
        match arena.names.get(nid.0 as usize) {
            Some(NameNode::Anonymous) => return false,
            Some(NameNode::Num { .. }) | None => return true,
            Some(NameNode::Str { parent, s }) => {
                if s.is_empty() || s.contains('.') {
                    return true;
                }
                nid = *parent;
            }
        }
    }
}

const SANITIZED_KPROOF_IO_ERROR: &str = "kproof_io: failed to access kproof file";

fn canonicalize_kproof_roots(raw_roots: &[String]) -> Result<Vec<PathBuf>, String> {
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
fn canonical_path_within_root(canon_path: &Path, canon_root: &Path) -> bool {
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

fn open_daemon_kproof_file(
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

fn clamp_daemon_request_threads(requested: Option<usize>, ceiling: usize) -> usize {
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

    let expr_len = arena.expr_hot.len();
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
            ExprTag::BVar | ExprTag::Sort | ExprTag::LitNat | ExprTag::LitStr | ExprTag::FVar => {}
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
            (used, v_decls.count)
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
) -> Result<Vec<u8>, Box<CheckResponse>> {
    if let Some(inline) = req.kproof_bytes.as_ref() {
        if inline.len() as u64 > DEFAULT_MAX_KPROOF_FILE_BYTES {
            let elapsed_ms = started.elapsed().as_millis().min(u64::MAX as u128) as u64;
            return Err(Box::new(CheckResponse {
                outcome: CheckOutcome::Rejected,
                decls: 0,
                elapsed_ms,
                parse_ms: 0,
                used_axioms: Vec::new(),
                disallowed_axioms: Vec::new(),
                taint_reasons: base_taint_reasons.to_vec(),
                error: Some("kproof_limit: kproof payload exceeds maximum size limit".to_string()),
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
        DEFAULT_MAX_KPROOF_FILE_BYTES,
        "kproof_io",
        "kproof_limit",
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

fn load_batch_payload(
    req: &CheckRequest,
    kproof_roots: &[PathBuf],
    base_taint_reasons: &[String],
    started: Instant,
    window_bytes_used: &std::sync::atomic::AtomicU64,
    max_window_bytes: u64,
) -> BatchPayload {
    if let Some(inline) = req.kproof_bytes.as_deref() {
        if inline.len() as u64 > DEFAULT_MAX_KPROOF_FILE_BYTES {
            let elapsed_ms = started.elapsed().as_millis().min(u64::MAX as u128) as u64;
            BatchPayload::Error(Box::new(CheckResponse {
                outcome: CheckOutcome::Rejected,
                decls: 0,
                elapsed_ms,
                parse_ms: 0,
                used_axioms: Vec::new(),
                disallowed_axioms: Vec::new(),
                taint_reasons: base_taint_reasons.to_vec(),
                error: Some("kproof_limit: kproof payload exceeds maximum size limit".to_string()),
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
        if file_len <= DEFAULT_MAX_KPROOF_FILE_BYTES {
            let mut cur = window_bytes_used.load(std::sync::atomic::Ordering::Relaxed);
            loop {
                let next = cur.saturating_add(file_len);
                if cur > 0 && next > max_window_bytes {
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
            DEFAULT_MAX_KPROOF_FILE_BYTES,
            "kproof_io",
            "kproof_limit",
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

struct KProofDaemonBackend {
    arena: GlobalArena,
    base_ckpt: ArenaCheckpoint,
    session: V2Session,
    default_threads: usize,
    default_allowed_axioms: Option<Vec<String>>,
    default_allowed_set: Option<HashSet<String>>,
    default_check_axioms_of: Vec<String>,
    builtins_watchlist: Option<BuiltinsPinWatchlist>,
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
    last_audit_touched_decls: usize,
    pending_merge_delta: Option<ReexportMergeDelta>,
}

impl KProofDaemonBackend {
    #[allow(clippy::too_many_arguments)]
    fn new(
        arena: GlobalArena,
        session: V2Session,
        default_threads: usize,
        default_allowed_axioms: Option<Vec<String>>,
        default_check_axioms_of: Vec<String>,
        verify_builtins: bool,
        base_taint_reasons: Vec<String>,
        kproof_roots: Vec<PathBuf>,
        base_lazy_axioms: Option<LazyAxiomTracker>,
    ) -> Self {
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

    fn audit_daemon_axioms(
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
        if let Some(inline_bytes) = req.kproof_bytes.as_deref() {
            if inline_bytes.len() as u64 > DEFAULT_MAX_KPROOF_FILE_BYTES {
                let elapsed_ms = started.elapsed().as_millis().min(u64::MAX as u128) as u64;
                return CheckResponse {
                    outcome: CheckOutcome::Rejected,
                    decls: 0,
                    elapsed_ms,
                    parse_ms: 0,
                    used_axioms: Vec::new(),
                    disallowed_axioms: Vec::new(),
                    taint_reasons: self.base_taint_reasons.clone(),
                    error: Some(
                        "kproof_limit: kproof payload exceeds maximum size limit".to_string(),
                    ),
                };
            }
            return self.check_kproof_from_bytes(req, inline_bytes, started, threads_override);
        }

        let bytes = match load_daemon_request_bytes(
            req,
            &self.kproof_roots,
            &self.base_taint_reasons,
            started,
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
            load_kproof_overlay_daemon_with_demoted_bytes(
                bytes,
                &mut self.arena,
                &mut kproof_root_names,
                Some(&lazy_tracker.demoted_theorem_slots),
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
            .map(|(idx, _, _)| *idx)
            .collect();
        self.pending_merge_delta = Some(merge_delta);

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

        let audited: Vec<(usize, CheckResponse)> = if audit_workers <= 1 {
            let mut v_decls = PagedBitset::default();
            let mut v_exprs = PagedBitset::default();
            let mut out = Vec::with_capacity(staged_slice.len());
            for &(req_idx, decls_count, parse_ms, ref range) in staged_slice {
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
                    &mut v_decls,
                    &mut v_exprs,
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
                out.push((req_idx, resp));
            }
            out
        } else {
            let next = std::sync::atomic::AtomicUsize::new(0);
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(audit_workers);
                for worker_id in 0..audit_workers {
                    let next = &next;
                    let audit_base = &audit_base;
                    let spawned = std::thread::Builder::new()
                        .name(format!("daemon-audit-{worker_id}"))
                        .spawn_scoped(scope, move || {
                            let mut v_decls = PagedBitset::default();
                            let mut v_exprs = PagedBitset::default();
                            let mut local = Vec::new();
                            loop {
                                let idx = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                let Some(&(req_idx, decls_count, parse_ms, ref range)) =
                                    staged_slice.get(idx)
                                else {
                                    break;
                                };
                                let mut item_outcome = flat_outcomes_slice[range.clone()]
                                    .iter()
                                    .find(|o| !matches!(o, KernelOutcome::Accepted))
                                    .cloned()
                                    .unwrap_or(KernelOutcome::Accepted);
                                let item_decls = &flat_theorems_slice[range.clone()];
                                let root_names: Vec<NameId> =
                                    item_decls.iter().map(Decl::name).collect();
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
                                    &mut v_decls,
                                    &mut v_exprs,
                                );
                                let elapsed_ms =
                                    chunk_started.elapsed().as_millis().min(u64::MAX as u128)
                                        as u64;
                                let resp = audit_base.build_response(
                                    item_outcome,
                                    decls_count,
                                    parse_ms,
                                    elapsed_ms,
                                    used,
                                    disallowed,
                                );
                                local.push((req_idx, resp));
                            }
                            local
                        });
                    match spawned {
                        Ok(h) => handles.push(h),
                        Err(_) => break,
                    }
                }
                let mut merged = Vec::with_capacity(staged_slice.len());
                if handles.is_empty() {
                    let mut v_decls = PagedBitset::default();
                    let mut v_exprs = PagedBitset::default();
                    for &(req_idx, decls_count, parse_ms, ref range) in staged_slice {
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
                            &mut v_decls,
                            &mut v_exprs,
                        );
                        let elapsed_ms =
                            chunk_started.elapsed().as_millis().min(u64::MAX as u128) as u64;
                        let resp = audit_base.build_response(
                            item_outcome,
                            decls_count,
                            parse_ms,
                            elapsed_ms,
                            used,
                            disallowed,
                        );
                        merged.push((req_idx, resp));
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
        };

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
            let loaded_payloads: Vec<BatchPayload> = if win_files >= 4 && eff_threads > 1 {
                let kproof_roots = &self.kproof_roots;
                let base_taints = &self.base_taint_reasons;
                let io_workers = eff_threads.min(win_files);
                let next = std::sync::atomic::AtomicUsize::new(0);
                let mut results: Vec<Option<BatchPayload>> = (0..win_len).map(|_| None).collect();
                let parts: Vec<Vec<(usize, BatchPayload)>> = std::thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(io_workers);
                    for worker_id in 0..io_workers {
                        let next = &next;
                        let window_bytes_used = &window_bytes_used;
                        let spawned = std::thread::Builder::new()
                            .name(format!("daemon-io-{worker_id}"))
                            .spawn_scoped(scope, move || {
                                let mut local = Vec::new();
                                loop {
                                    let local_idx =
                                        next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                    let Some(req) = win_reqs.get(local_idx) else {
                                        break;
                                    };
                                    local.push((
                                        local_idx,
                                        load_batch_payload(
                                            req,
                                            kproof_roots,
                                            base_taints,
                                            batch_started,
                                            window_bytes_used,
                                            MAX_IO_WINDOW_BYTES,
                                        ),
                                    ));
                                }
                                local
                            });
                        match spawned {
                            Ok(h) => handles.push(h),
                            Err(_) => break,
                        }
                    }
                    if handles.is_empty() {
                        let mut local = Vec::with_capacity(win_len);
                        for (local_idx, req) in win_reqs.iter().enumerate() {
                            local.push((
                                local_idx,
                                load_batch_payload(
                                    req,
                                    kproof_roots,
                                    base_taints,
                                    batch_started,
                                    &window_bytes_used,
                                    MAX_IO_WINDOW_BYTES,
                                ),
                            ));
                        }
                        vec![local]
                    } else {
                        handles.into_iter().filter_map(|h| h.join().ok()).collect()
                    }
                });
                for part in parts {
                    for (local_idx, item) in part {
                        results[local_idx] = Some(item);
                    }
                }
                results
                    .into_iter()
                    .map(|opt| {
                        opt.unwrap_or_else(|| {
                            BatchPayload::Error(Box::new(CheckResponse::error(
                                "batch I/O task missing",
                            )))
                        })
                    })
                    .collect()
            } else {
                win_reqs
                    .iter()
                    .map(|req| {
                        load_batch_payload(
                            req,
                            &self.kproof_roots,
                            &self.base_taint_reasons,
                            batch_started,
                            &window_bytes_used,
                            MAX_IO_WINDOW_BYTES,
                        )
                    })
                    .collect()
            };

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

                let total_exprs = self.arena.expr_hot.len();
                let total_names = self.arena.names.len();
                let staged_exprs = total_exprs - self.base_ckpt.exprs_len;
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

fn run_serve_kproof_mode(cli: &CliArgs) -> ! {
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
    let (session, base_stats) = if let Some(snap_path) = cli.snapshot_in.as_deref() {
        let loaded_snap = match load_snapshot_file(Path::new(snap_path), eff_threads) {
            Ok(s) => s,
            Err(err) => exit_for_outcome(&KernelOutcome::Rejected(err)),
        };
        if cli.policy == Some(CheckPolicy::StrictArena)
            && loaded_snap.meta.policy == CheckPolicy::OleanLibrary
        {
            exit_for_outcome(&KernelOutcome::Rejected(KernelError::new(
                "SNAPSHOT_POLICY_MISMATCH",
                "cannot load an OleanLibrary .flksnap under --strict-arena",
            )));
        }
        let is_lazy_snap = (loaded_snap.meta.flags & SNAPSHOT_FLAG_LAZY_ELIDED_PROOFS) != 0;
        let elided_deps_owned = if is_lazy_snap {
            match loaded_snap.lazy_meta {
                Some(lm) => {
                    base_lazy_axioms = Some(LazyAxiomTracker::from_snapshot_meta(&lm));
                    lm.elided_proof_deps
                }
                None => {
                    exit_for_outcome(&KernelOutcome::Rejected(KernelError::new(
                        "SNAPSHOT_LAZY_UNSUPPORTED_IN_DAEMON",
                        "cannot load a legacy v1 --lazy-proofs .flksnap in --serve-kproof mode (elided proof dependency graph is not preserved in v1 snapshots)",
                    )));
                }
            }
        } else {
            Vec::new()
        };
        if cli.verify_snapshot_inputs {
            let search = build_search_path(&cli.lean_paths);
            if let Err(err) = verify_snapshot_inputs_with_roots(
                &loaded_snap.meta.provenance,
                &search,
                &kproof_roots,
                eff_threads,
            ) {
                exit_for_outcome(&KernelOutcome::Rejected(err));
            }
        }
        policy = cli.policy.unwrap_or(loaded_snap.meta.policy);
        loaded_snapshot_flags = loaded_snap.meta.flags;
        base_modules_label = loaded_snap.meta.modules;
        arena = loaded_snap.arena;
        let config = CheckConfig {
            num_threads: eff_threads,
            policy,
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
            let load_res: Result<(GlobalArena, ModuleClosureSummary), KernelError> =
                if cli.public_only {
                    load_module_closure_parallel(
                        &search,
                        &cli.olean_modules,
                        LoadOptions::default(),
                        eff_threads,
                    )
                } else {
                    load_module_closure_with_private(
                        &search,
                        &cli.olean_modules,
                        LoadOptions::default(),
                        eff_threads,
                    )
                    .map(|(loaded, priv_summary)| (loaded, priv_summary.base))
                };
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
    );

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

struct NdjsonReadOutcome {
    outcome: KernelOutcome,
    stats: CheckStats,
    audit: Option<AxiomAuditReport>,
    inputs: Vec<ReceiptInput>,
    receipt_data: ReceiptData,
    total_wall: Duration,
}

#[cfg(test)]
fn read_bounded_stdin<R: Read>(reader: &mut R, max_bytes: u64) -> Result<Vec<u8>, KernelOutcome> {
    let mut buf = Vec::new();
    if let Err(e) = reader
        .take(max_bytes.saturating_add(1))
        .read_to_end(&mut buf)
    {
        return Err(KernelOutcome::Declined(format!(
            "I/O error reading stdin: {e}"
        )));
    }
    if (buf.len() as u64) > max_bytes {
        return Err(KernelOutcome::Rejected(KernelError::new(
            "NDJSON_LIMIT",
            format!("<stdin>: stream exceeds limit {max_bytes} bytes"),
        )));
    }
    Ok(buf)
}

fn check_ndjson_parse_result_plain(
    parse_result: Result<GlobalArena, KernelError>,
    summary: &NdjsonStreamSummary,
    config: CheckConfig,
) -> (KernelOutcome, CheckStats) {
    match parse_result {
        Ok(_) if !summary.has_records => (
            KernelOutcome::Rejected(KernelError::new("EMPTY_INPUT", "empty ndjson input")),
            CheckStats::default(),
        ),
        Ok(mut arena) => {
            arena.finalize_readonly();
            arena.drop_expr_intern_tables();
            check_arena_v2(&arena, config)
        }
        Err(e)
            if e.code == "UNIMPLEMENTED"
                || e.code == "DECLINED_LIMIT"
                || e.code == "UNSUPPORTED_FORMAT" =>
        {
            (KernelOutcome::Declined(e.detail), CheckStats::default())
        }
        Err(e) => (KernelOutcome::Rejected(e), CheckStats::default()),
    }
}

#[cfg(test)]
fn read_ndjson_from_reader<R: Read>(
    reader: &mut R,
    config: CheckConfig,
    audit_needed: bool,
    verify_builtins_flag: bool,
    allowed: Option<&[String]>,
    check_axioms_of: &[String],
) -> (KernelOutcome, CheckStats, Option<AxiomAuditReport>) {
    read_ndjson_from_reader_inner(
        reader,
        config,
        audit_needed,
        verify_builtins_flag,
        false,
        allowed,
        check_axioms_of,
    )
}

#[allow(clippy::too_many_arguments)]
fn read_ndjson_from_reader_inner<R: Read>(
    reader: &mut R,
    config: CheckConfig,
    audit_needed: bool,
    verify_builtins_flag: bool,
    sandbox_strict: bool,
    allowed: Option<&[String]>,
    check_axioms_of: &[String],
) -> (KernelOutcome, CheckStats, Option<AxiomAuditReport>) {
    if !audit_needed {
        let (parse_result, summary) = match parse_ndjson_reader_direct_with_summary(
            reader,
            0,
            DEFAULT_MAX_NDJSON_FILE_BYTES,
            "<stdin>",
            false,
            config.policy,
        ) {
            Ok(res) => res,
            Err(e) if e.code == "NDJSON_LIMIT" => {
                return (KernelOutcome::Rejected(e), CheckStats::default(), None);
            }
            Err(e) => {
                return (
                    KernelOutcome::Declined(format!("[{}] {}", e.code, e.detail)),
                    CheckStats::default(),
                    None,
                );
            }
        };
        let (outcome, stats) = check_ndjson_direct_parse_result(
            parse_result,
            &summary,
            "empty ndjson input",
            config,
            verify_builtins_flag,
            sandbox_strict,
        );
        return (outcome, stats, None);
    }
    let (parse_result, summary) = match parse_ndjson_reader_with_summary(
        reader,
        0,
        DEFAULT_MAX_NDJSON_FILE_BYTES,
        "<stdin>",
        false,
    ) {
        Ok(res) => res,
        Err(e) if e.code == "NDJSON_LIMIT" => {
            return (
                KernelOutcome::Rejected(e),
                CheckStats::default(),
                empty_audit_report(allowed, check_axioms_of),
            );
        }
        Err(e) => {
            return (
                KernelOutcome::Declined(format!("[{}] {}", e.code, e.detail)),
                CheckStats::default(),
                empty_audit_report(allowed, check_axioms_of),
            );
        }
    };
    let (outcome, stats, audit, _, _) = check_ndjson_parse_result_for_audit(
        parse_result,
        &summary,
        "empty ndjson input",
        config,
        verify_builtins_flag,
        sandbox_strict,
        allowed,
        check_axioms_of,
        false,
        ReceiptCollectOpts::default(),
        None,
    );
    (outcome, stats, audit)
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn read_ndjson_from_reader_for_receipt<R: Read>(
    reader: &mut R,
    config: CheckConfig,
    audit_needed: bool,
    verify_builtins_flag: bool,
    allowed: Option<&[String]>,
    check_axioms_of: &[String],
    receipt_summary_needed: bool,
    include_inputs: bool,
    receipt_opts: ReceiptCollectOpts,
    wall_start: Instant,
) -> NdjsonReadOutcome {
    read_ndjson_from_reader_for_receipt_inner(
        reader,
        config,
        audit_needed,
        verify_builtins_flag,
        false,
        allowed,
        check_axioms_of,
        receipt_summary_needed,
        include_inputs,
        receipt_opts,
        wall_start,
    )
}

#[allow(clippy::too_many_arguments)]
fn read_ndjson_from_reader_for_receipt_inner<R: Read>(
    reader: &mut R,
    config: CheckConfig,
    audit_needed: bool,
    verify_builtins_flag: bool,
    sandbox_strict: bool,
    allowed: Option<&[String]>,
    check_axioms_of: &[String],
    receipt_summary_needed: bool,
    include_inputs: bool,
    receipt_opts: ReceiptCollectOpts,
    wall_start: Instant,
) -> NdjsonReadOutcome {
    if !receipt_summary_needed && !include_inputs {
        let (outcome, stats, audit) = read_ndjson_from_reader_inner(
            reader,
            config,
            audit_needed,
            verify_builtins_flag,
            sandbox_strict,
            allowed,
            check_axioms_of,
        );
        return NdjsonReadOutcome {
            outcome,
            stats,
            audit,
            inputs: Vec::new(),
            receipt_data: ReceiptData::default(),
            total_wall: wall_start.elapsed(),
        };
    }
    if !audit_needed && !receipt_summary_needed {
        let (parse_result, summary) = match parse_ndjson_reader_direct_with_summary(
            reader,
            0,
            DEFAULT_MAX_NDJSON_FILE_BYTES,
            "<stdin>",
            include_inputs,
            config.policy,
        ) {
            Ok(res) => res,
            Err(e) if e.code == "NDJSON_LIMIT" => {
                return NdjsonReadOutcome {
                    outcome: KernelOutcome::Rejected(e),
                    stats: CheckStats::default(),
                    audit: None,
                    inputs: Vec::new(),
                    receipt_data: ReceiptData::default(),
                    total_wall: wall_start.elapsed(),
                };
            }
            Err(e) => {
                return NdjsonReadOutcome {
                    outcome: KernelOutcome::Declined(format!("[{}] {}", e.code, e.detail)),
                    stats: CheckStats::default(),
                    audit: None,
                    inputs: Vec::new(),
                    receipt_data: ReceiptData::default(),
                    total_wall: wall_start.elapsed(),
                };
            }
        };
        let (outcome, stats) = check_ndjson_direct_parse_result(
            parse_result,
            &summary,
            "empty ndjson input",
            config,
            verify_builtins_flag,
            sandbox_strict,
        );
        let total_wall = wall_start.elapsed();
        let inputs = if include_inputs {
            vec![ReceiptInput {
                kind: "ndjson".to_string(),
                path: "<stdin>".to_string(),
                bytes: summary.bytes_read,
                sha256: summary.sha256.unwrap_or_default(),
            }]
        } else {
            Vec::new()
        };
        return NdjsonReadOutcome {
            outcome,
            stats,
            audit: None,
            inputs,
            receipt_data: ReceiptData::default(),
            total_wall,
        };
    }
    let (parse_result, summary) = match parse_ndjson_reader_with_summary(
        reader,
        0,
        DEFAULT_MAX_NDJSON_FILE_BYTES,
        "<stdin>",
        include_inputs,
    ) {
        Ok(res) => res,
        Err(e) if e.code == "NDJSON_LIMIT" => {
            return NdjsonReadOutcome {
                outcome: KernelOutcome::Rejected(e),
                stats: CheckStats::default(),
                audit: empty_audit_report(allowed, check_axioms_of),
                inputs: Vec::new(),
                receipt_data: ReceiptData::default(),
                total_wall: wall_start.elapsed(),
            };
        }
        Err(e) => {
            return NdjsonReadOutcome {
                outcome: KernelOutcome::Declined(format!("[{}] {}", e.code, e.detail)),
                stats: CheckStats::default(),
                audit: empty_audit_report(allowed, check_axioms_of),
                inputs: Vec::new(),
                receipt_data: ReceiptData::default(),
                total_wall: wall_start.elapsed(),
            };
        }
    };
    let (outcome, stats, audit, receipt_data, total_wall) =
        if audit_needed || receipt_summary_needed || verify_builtins_flag {
            check_ndjson_parse_result_for_audit(
                parse_result,
                &summary,
                "empty ndjson input",
                config,
                verify_builtins_flag,
                sandbox_strict,
                allowed,
                check_axioms_of,
                receipt_summary_needed,
                receipt_opts,
                Some(wall_start),
            )
        } else {
            let (outcome, stats) = check_ndjson_parse_result_plain(parse_result, &summary, config);
            (
                outcome,
                stats,
                None,
                ReceiptData::default(),
                wall_start.elapsed(),
            )
        };
    let mut inputs = Vec::new();
    if include_inputs {
        inputs.push(ReceiptInput {
            kind: "ndjson_stdin".to_string(),
            path: "<stdin>".to_string(),
            bytes: summary.bytes_read,
            sha256: summary.sha256.unwrap_or_default(),
        });
    }
    NdjsonReadOutcome {
        outcome,
        stats,
        audit,
        inputs,
        receipt_data,
        total_wall,
    }
}

pub fn run_cli() {
    let cli = match parse_args() {
        Ok(c) => c,
        Err(msg) => {
            eprintln!("error: {msg}");
            eprintln!("Run with --help for usage.");
            process::exit(2);
        }
    };

    if cli.help {
        print_usage();
        process::exit(0);
    }

    if let Some((base, head)) = cli.diff_receipt.as_ref() {
        run_diff_receipt_mode(base, head, &cli);
    }

    // Reject output paths that collide with input paths BEFORE pre-cleaning, so
    // `--snapshot-in X --snapshot-out X` (or any output matching an input) never deletes inputs.
    for (out_flag, out_opt) in [
        ("--receipt-out", cli.receipt_out.as_deref()),
        ("--timing-sidecar-out", cli.timing_sidecar_out.as_deref()),
        ("--snapshot-out", cli.snapshot_out.as_deref()),
    ] {
        if let Some(out_str) = out_opt {
            let out_p = std::path::Path::new(out_str);
            if let Some(snap_in) = cli.snapshot_in.as_deref() {
                if paths_refer_to_same_file(out_p, std::path::Path::new(snap_in)) {
                    eprintln!("error: {out_flag} `{out_str}` cannot refer to the same file as --snapshot-in `{snap_in}`");
                    process::exit(2);
                }
            }
            for kp in &cli.kproof_files {
                if paths_refer_to_same_file(out_p, std::path::Path::new(kp)) {
                    eprintln!("error: {out_flag} `{out_str}` cannot refer to the same file as --kproof `{kp}`");
                    process::exit(2);
                }
            }
            if let Some(nd) = cli.input_file.as_deref() {
                if paths_refer_to_same_file(out_p, std::path::Path::new(nd)) {
                    eprintln!("error: {out_flag} `{out_str}` cannot refer to the same file as input `{nd}`");
                    process::exit(2);
                }
            }
        }
    }

    if let Some(path) = cli.receipt_out.as_deref() {
        if let Err(e) = pre_clean_output_path(std::path::Path::new(path)) {
            eprintln!("error: cannot prepare --receipt-out `{path}`: {e}");
            process::exit(2);
        }
    }
    if let Some(path) = cli.timing_sidecar_out.as_deref() {
        if let Err(e) = pre_clean_output_path(std::path::Path::new(path)) {
            eprintln!("error: cannot prepare --timing-sidecar-out `{path}`: {e}");
            process::exit(2);
        }
    }
    if let Some(path) = cli.snapshot_out.as_deref() {
        if let Err(e) = pre_clean_output_path(std::path::Path::new(path)) {
            eprintln!("error: cannot prepare --snapshot-out `{path}`: {e}");
            process::exit(2);
        }
    }

    if cli.serve_kproof {
        run_serve_kproof_mode(&cli);
    }

    if !cli.olean_modules.is_empty() || !cli.kproof_files.is_empty() || cli.snapshot_in.is_some() {
        run_module_or_kproof_mode(&cli);
    }

    // NDJSON / Arena mode (100% backward-compatible with positional arg, $IN, and stdin).
    let req_threads = cli.threads.unwrap_or(1);
    let eff_threads = effective_thread_count(req_threads);
    let policy = cli.policy.unwrap_or(CheckPolicy::StrictArena);
    let config = CheckConfig {
        num_threads: eff_threads,
        policy,
        ..CheckConfig::default()
    };

    let audit_needed = cli.allowed_axioms.is_some() || !cli.check_axioms_of.is_empty();
    let full_receipt = cli.receipt_out.is_some();
    let receipt_summary_needed = cli.json || full_receipt;
    let target_hashing_needed = full_receipt || !cli.check_axioms_of.is_empty();
    let receipt_opts = ReceiptCollectOpts {
        include_targets: target_hashing_needed,
        skip_sorry_scan: !receipt_summary_needed,
    };
    let verifier_flags = build_verifier_flags(&cli, RunMode::Ndjson);
    let wall_start = Instant::now();
    let (label, outcome, stats, audit, receipt_inputs, receipt_data, total_wall) =
        if let Some(path) = cli.input_file.as_deref() {
            if audit_needed || receipt_summary_needed || cli.verify_builtins || cli.sandbox_strict {
                let (outcome, stats, audit, receipt_inputs, receipt_data, total_wall) =
                    check_ndjson_file_for_audit(
                        path,
                        config,
                        cli.verify_builtins,
                        cli.sandbox_strict,
                        cli.allowed_axioms.as_deref(),
                        &cli.check_axioms_of,
                        receipt_summary_needed,
                        full_receipt,
                        receipt_opts,
                        wall_start,
                    );
                (
                    path.to_string(),
                    outcome,
                    stats,
                    audit,
                    receipt_inputs,
                    receipt_data,
                    total_wall,
                )
            } else {
                let (outcome, stats) = check_file_v2(path, config);
                (
                    path.to_string(),
                    outcome,
                    stats,
                    None,
                    Vec::new(),
                    ReceiptData::default(),
                    wall_start.elapsed(),
                )
            }
        } else if let Ok(in_path) = env::var("IN") {
            if audit_needed || receipt_summary_needed || cli.verify_builtins || cli.sandbox_strict {
                let (outcome, stats, audit, receipt_inputs, receipt_data, total_wall) =
                    check_ndjson_file_for_audit(
                        &in_path,
                        config,
                        cli.verify_builtins,
                        cli.sandbox_strict,
                        cli.allowed_axioms.as_deref(),
                        &cli.check_axioms_of,
                        receipt_summary_needed,
                        full_receipt,
                        receipt_opts,
                        wall_start,
                    );
                (
                    in_path,
                    outcome,
                    stats,
                    audit,
                    receipt_inputs,
                    receipt_data,
                    total_wall,
                )
            } else {
                let (outcome, stats) = check_file_v2(&in_path, config);
                (
                    in_path,
                    outcome,
                    stats,
                    None,
                    Vec::new(),
                    ReceiptData::default(),
                    wall_start.elapsed(),
                )
            }
        } else {
            let mut stdin = io::stdin();
            let res = read_ndjson_from_reader_for_receipt_inner(
                &mut stdin,
                config,
                audit_needed,
                cli.verify_builtins,
                cli.sandbox_strict,
                cli.allowed_axioms.as_deref(),
                &cli.check_axioms_of,
                receipt_summary_needed,
                full_receipt,
                receipt_opts,
                wall_start,
            );
            (
                "<stdin>".to_string(),
                res.outcome,
                res.stats,
                res.audit,
                res.inputs,
                res.receipt_data,
                res.total_wall,
            )
        };
    let report = RunReport {
        mode: RunMode::Ndjson,
        label: &label,
        modules: &[],
        kproof_files: &[],
        kproof_modules: &[],
        kproof_parse_ms: 0.0,
        threads: eff_threads,
        policy,
        public_only: cli.public_only,
        lazy_proofs: cli.lazy_proofs,
        snapshot_loaded: false,
        verifier_flags: &verifier_flags,
        load_summary: None,
        lazy_stats: None,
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

    finish_run(&cli, &report);
}

fn exit_for_outcome(outcome: &KernelOutcome) -> ! {
    match outcome {
        KernelOutcome::Accepted => process::exit(0),
        KernelOutcome::Rejected(err) => {
            eprintln!("REJECTED: {err}");
            process::exit(1);
        }
        KernelOutcome::Declined(reason) => {
            eprintln!("DECLINED: {reason}");
            process::exit(2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use flk_ir::types::KernelError;

    #[test]
    fn push_split_paths_handles_colon_semicolon_and_empty_segments() {
        let mut roots = Vec::new();
        #[cfg(not(windows))]
        push_split_paths(&mut roots, std::ffi::OsStr::new("dir1:dir2::dir3"));
        push_split_paths(&mut roots, std::ffi::OsStr::new("dir4;dir5;"));
        push_split_paths(&mut roots, std::ffi::OsStr::new(""));
        #[cfg(not(windows))]
        assert_eq!(
            roots,
            vec![
                PathBuf::from("dir1"),
                PathBuf::from("dir2"),
                PathBuf::from("dir3"),
                PathBuf::from("dir4"),
                PathBuf::from("dir5"),
            ]
        );
        #[cfg(windows)]
        assert_eq!(roots, vec![PathBuf::from("dir4"), PathBuf::from("dir5")]);
    }

    #[test]
    fn parse_args_supports_kproof_allowed_axioms_and_conflicts() {
        let args = [
            "--olean",
            "Init.Core",
            "--kproof",
            "a.kproof",
            "--kproof=b.kproof",
            "--allowed-axioms",
            "propext, Classical.choice",
            "--allowed-axioms=Quot.sound,propext",
            "--check-axioms-of",
            "Nat.add_comm",
            "--check-axioms-of=Nat.mul_comm",
            "--check-axioms-of",
            "Nat.add_comm",
            "--verify-builtins",
            "--json",
        ]
        .into_iter()
        .map(String::from);
        let parsed = parse_args_from(args).expect("valid args");
        assert!(parsed.verify_builtins);
        assert_eq!(parsed.olean_modules, vec!["Init.Core"]);
        assert_eq!(parsed.kproof_files, vec!["a.kproof", "b.kproof"]);
        assert_eq!(
            parsed.allowed_axioms,
            Some(vec![
                "propext".to_string(),
                "Classical.choice".to_string(),
                "Quot.sound".to_string(),
            ])
        );
        assert_eq!(
            parsed.check_axioms_of,
            vec!["Nat.add_comm".to_string(), "Nat.mul_comm".to_string()]
        );
        assert!(parsed.json);

        let empty_allow = parse_args_from(
            ["--kproof", "a.kproof", "--allowed-axioms="]
                .into_iter()
                .map(String::from),
        )
        .expect("empty allowed axioms");
        assert_eq!(empty_allow.allowed_axioms, Some(Vec::new()));

        let conflict = parse_args_from(
            ["--kproof", "a.kproof", "file.ndjson"]
                .into_iter()
                .map(String::from),
        );
        assert!(conflict.is_err());

        let missing_check_target = parse_args_from(
            ["--kproof", "a.kproof", "--check-axioms-of"]
                .into_iter()
                .map(String::from),
        );
        assert!(missing_check_target.is_err());

        let daemon = parse_args_from(
            [
                "--serve-kproof",
                "--olean",
                "Init.Core",
                "--allowed-axioms",
                "propext",
                "-j",
                "4",
            ]
            .into_iter()
            .map(String::from),
        )
        .expect("valid daemon args");
        assert!(daemon.serve_kproof);
        assert_eq!(daemon.olean_modules, vec!["Init.Core"]);
        assert_eq!(daemon.threads, Some(4));

        assert!(parse_args_from(
            ["--serve-kproof", "--kproof", "a.kproof"]
                .into_iter()
                .map(String::from),
        )
        .is_err());
        assert!(parse_args_from(
            ["--serve-kproof", "file.ndjson"]
                .into_iter()
                .map(String::from),
        )
        .is_err());

        assert_eq!(clamp_daemon_request_threads(None, 4), 4);
        assert_eq!(clamp_daemon_request_threads(Some(2), 4), 2);
        assert_eq!(clamp_daemon_request_threads(Some(100_000), 4), 4);
        assert_eq!(clamp_daemon_request_threads(Some(0), 4), 1);
        assert_eq!(clamp_daemon_request_threads(Some(100_000), 0), 1);

        let lazy_default = parse_args_from(
            ["--olean", "Init", "--lazy-proofs"]
                .into_iter()
                .map(String::from),
        )
        .expect("valid --lazy-proofs args");
        assert!(lazy_default.lazy_proofs);
        assert_eq!(lazy_default.wave_budget_mib, None);
        assert_eq!(lazy_default.olean_modules, vec!["Init"]);

        let lazy_custom = parse_args_from(
            [
                "--olean",
                "Std",
                "--lazy-proofs",
                "--wave-budget-mib",
                "24",
                "--threads",
                "4",
            ]
            .into_iter()
            .map(String::from),
        )
        .expect("valid --lazy-proofs with --wave-budget-mib");
        assert!(lazy_custom.lazy_proofs);
        assert_eq!(lazy_custom.wave_budget_mib, Some(24));

        let lazy_eq = parse_args_from(
            ["--olean=Init", "--lazy-proofs", "--wave-budget-mib=16"]
                .into_iter()
                .map(String::from),
        )
        .expect("valid --wave-budget-mib=");
        assert_eq!(lazy_eq.wave_budget_mib, Some(16));

        // Incompatible combinations and invalid budgets must be rejected.
        for bad in [
            vec!["--olean", "Init", "--lazy-proofs", "--public-only"],
            vec!["--olean", "Init", "--lazy-proofs", "--serve-kproof"],
            vec!["--lazy-proofs", "file.ndjson"],
            vec!["--lazy-proofs"],
            vec!["--olean", "Init", "--wave-budget-mib", "16"],
            vec!["--olean", "Init", "--lazy-proofs", "--wave-budget-mib", "0"],
            vec![
                "--olean",
                "Init",
                "--lazy-proofs",
                "--wave-budget-mib",
                "abc",
            ],
            vec![
                "--olean",
                "Init",
                "--lazy-proofs",
                "--wave-budget-mib",
                "18446744073709551615",
            ],
        ] {
            assert!(
                parse_args_from(bad.iter().map(|s| s.to_string())).is_err(),
                "expected invalid CLI combination to fail: {bad:?}"
            );
        }
    }

    #[test]
    fn format_json_report_includes_policy_modules_and_safe_floats() {
        let mods = vec!["Init.Prelude".to_string(), "Init.Core".to_string()];
        let stats = CheckStats {
            total_decls: 12,
            ideal_weighted_speedup: f64::NAN,
            ..CheckStats::default()
        };
        let outcome = KernelOutcome::Accepted;
        let report = RunReport {
            mode: RunMode::Olean,
            label: "Init.Prelude,Init.Core",
            modules: &mods,
            kproof_files: &[],
            kproof_modules: &[],
            kproof_parse_ms: 0.0,
            threads: 4,
            policy: CheckPolicy::OleanLibrary,
            public_only: false,
            lazy_proofs: false,
            snapshot_loaded: false,
            verifier_flags: &[],
            load_summary: None,
            lazy_stats: None,
            stats: &stats,
            total_wall: Duration::from_millis(25),
            rss_mib: f64::NEG_INFINITY,
            outcome: &outcome,
            allowed_axioms: None,
            used_axioms: None,
            disallowed_axioms: None,
            checked_axiom_roots: None,
            receipt_inputs: &[],
            receipt_targets: &[],
            receipt_axioms: &[],
            receipt_sorry_declarations: &[],
        };
        let json = format_json_report(&report);
        assert!(json.contains("\"kernel\": \"fast-lean-kernel\""));
        assert!(json.contains("\"schema_version\": 1"));
        assert!(json.contains("\"mode\": \"olean\""));
        assert!(json.contains("\"module\": \"Init.Prelude,Init.Core\""));
        assert!(json.contains("\"policy\": \"olean_library\""));
        assert!(json.contains("\"verdict\": \"tainted_verified\""));
        assert!(json.contains("\"tainted\": true"));
        assert!(json.contains("\"taint_reasons\": [\"olean_library_unsafe_skipped\"]"));
        assert!(json.contains("\"receipt\": {"));
        assert!(json.contains("\"modules\": [\"Init.Prelude\", \"Init.Core\"]"));
        assert!(json.contains("\"decls\": 12"));
        assert!(json.contains("\"exit_code\": 0"));
        assert!(json.contains("\"peak_rss_mib\": 0.000"));
        assert!(json.contains("\"ideal_weighted_speedup\": 0.000"));
        assert!(json.contains("\"ok\": true"));
        assert!(!json.contains("\"used_axioms\""));
        assert!(!json.contains("\"checked_axiom_roots\""));

        let err_outcome = KernelOutcome::Rejected(KernelError::new("TEST", "bad"));
        let kfiles = vec!["a\"b.kproof".to_string()];
        let kmods = vec!["Mod.A".to_string()];
        let allowed = vec!["propext".to_string()];
        let used = vec!["propext".to_string(), "sorryAx".to_string()];
        let disallowed = vec!["sorryAx".to_string()];
        let err_report = RunReport {
            mode: RunMode::OleanAndKProof,
            label: "Missing,Mod.A",
            modules: &["Missing".to_string()],
            kproof_files: &kfiles,
            kproof_modules: &kmods,
            kproof_parse_ms: 1.25,
            threads: 1,
            policy: CheckPolicy::StrictArena,
            public_only: false,
            lazy_proofs: false,
            snapshot_loaded: false,
            verifier_flags: &[],
            load_summary: None,
            lazy_stats: None,
            stats: &stats,
            total_wall: Duration::ZERO,
            rss_mib: -1.0,
            outcome: &err_outcome,
            allowed_axioms: Some(&allowed),
            used_axioms: Some(&used),
            disallowed_axioms: Some(&disallowed),
            checked_axiom_roots: Some(2),
            receipt_inputs: &[],
            receipt_targets: &[],
            receipt_axioms: &[],
            receipt_sorry_declarations: &[],
        };
        let err_json = format_json_report(&err_report);
        assert!(err_json.contains("\"mode\": \"olean+kproof\""));
        assert!(err_json.contains("\"policy\": \"strict_arena\""));
        assert!(err_json.contains("\"verdict\": \"rejected\""));
        assert!(err_json.contains("\"modules\": [\"Missing\"]"));
        assert!(err_json.contains("\"kproof_files\": [\"a\\\"b.kproof\"]"));
        assert!(err_json.contains("\"kproof_modules\": [\"Mod.A\"]"));
        assert!(err_json.contains("\"kproof_parse_ms\": 1.250"));
        assert!(err_json.contains("\"allowed_axioms\": [\"propext\"]"));
        assert!(err_json.contains("\"used_axioms\": [\"propext\", \"sorryAx\"]"));
        assert!(err_json.contains("\"disallowed_axioms\": [\"sorryAx\"]"));
        assert!(err_json.contains("\"checked_axiom_roots\": 2"));
        assert!(err_json.contains("\"exit_code\": 1"));
        assert!(err_json.contains("\"ok\": false"));
        assert!(err_json.contains("\"peak_rss_mib\": 0.000"));

        let lazy_meta = LazyRunStats {
            modules: 5,
            waves: 3,
            wave_budget_mib: 24,
            total_bytes: 123_456,
            theorems_verified_and_stripped: 42,
            reclaimed_exprs: 9_000,
            retained_exprs: 1_000,
            peak_exprs: 4_500,
            discovery_time: Duration::from_millis(5),
            loading_time: Duration::from_millis(20),
        };
        let lazy_report = RunReport {
            mode: RunMode::Olean,
            label: "Init",
            modules: &["Init".to_string()],
            kproof_files: &[],
            kproof_modules: &[],
            kproof_parse_ms: 0.0,
            threads: 4,
            policy: CheckPolicy::OleanLibrary,
            public_only: false,
            lazy_proofs: true,
            snapshot_loaded: false,
            verifier_flags: &[],
            load_summary: None,
            lazy_stats: Some(&lazy_meta),
            stats: &stats,
            total_wall: Duration::from_millis(50),
            rss_mib: 128.5,
            outcome: &outcome,
            allowed_axioms: None,
            used_axioms: None,
            disallowed_axioms: None,
            checked_axiom_roots: None,
            receipt_inputs: &[],
            receipt_targets: &[],
            receipt_axioms: &[],
            receipt_sorry_declarations: &[],
        };
        let lazy_json = format_json_report(&lazy_report);
        assert!(lazy_json.contains("\"lazy_proofs\": true"));
        assert!(lazy_json.contains("\"lazy_proofs_partial\""));
        assert!(lazy_json.contains("\"wave_budget_mib\": 24"));
        assert!(lazy_json.contains("\"waves\": 3"));
        assert!(lazy_json.contains("\"theorems_stripped\": 42"));
        assert!(lazy_json.contains("\"peak_exprs\": 4500"));
        assert!(lazy_json.contains("\"retained_exprs\": 1000"));
        assert!(lazy_json.contains("\"reclaimed_exprs\": 9000"));
        assert!(lazy_json.contains("\"peak_rss_mib\": 128.500"));
        assert!(lazy_json.contains("\"modules_loaded\": 5"));
    }

    #[test]
    fn transitive_axiom_closure_handles_cycles_proj_let_mdata_and_recursor_rules() {
        use flk_ir::arena::intern::ExprInput;
        use flk_ir::types::{
            BinderInfo, ConstructorInfo, InductiveInfo, LevelId, RecursorInfo, RecursorRule,
        };

        let mut arena = GlobalArena::new();
        let n_ax_rec = arena.intern_name_str(NameId::ANONYMOUS, "Ax.Rec");
        let n_ax_proj = arena.intern_name_str(NameId::ANONYMOUS, "Ax.Proj");
        let n_ax_let = arena.intern_name_str(NameId::ANONYMOUS, "Ax.Let");
        let n_ax_unused = arena.intern_name_str(NameId::ANONYMOUS, "Ax.Unused");
        let n_ind = arena.intern_name_str(NameId::ANONYMOUS, "MyInd");
        let n_ctor = arena.intern_name_str(n_ind, "mk");
        let n_rec = arena.intern_name_str(n_ind, "rec");
        let n_cyc_a = arena.intern_name_str(NameId::ANONYMOUS, "CycA");
        let n_cyc_b = arena.intern_name_str(NameId::ANONYMOUS, "CycB");
        let n_root = arena.intern_name_str(NameId::ANONYMOUS, "Root");
        let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");

        let e_prop = arena.intern_expr(ExprInput::Sort(LevelId::ZERO));
        let e_ax_rec = arena.intern_expr(ExprInput::Const {
            name: n_ax_rec,
            levels: &[],
        });
        let e_ax_proj = arena.intern_expr(ExprInput::Const {
            name: n_ax_proj,
            levels: &[],
        });
        let e_ax_let = arena.intern_expr(ExprInput::Const {
            name: n_ax_let,
            levels: &[],
        });
        let e_cyc_a = arena.intern_expr(ExprInput::Const {
            name: n_cyc_a,
            levels: &[],
        });
        let e_cyc_b = arena.intern_expr(ExprInput::Const {
            name: n_cyc_b,
            levels: &[],
        });
        let e_rec = arena.intern_expr(ExprInput::Const {
            name: n_rec,
            levels: &[],
        });
        let e_b0 = arena.intern_expr(ExprInput::BVar(0));
        let e_proj = arena.intern_expr(ExprInput::Proj {
            struct_name: n_ind,
            field_idx: 0,
            struct_expr: e_b0,
        });
        let e_mdata_proj = arena.intern_expr(ExprInput::MData { inner: e_proj });
        let e_let = arena.intern_expr(ExprInput::LetE {
            binder_name: n_x,
            ty: e_prop,
            value: e_ax_let,
            body: e_mdata_proj,
            non_dep: false,
        });
        let e_lam = arena.intern_expr(ExprInput::Lam {
            binder_name: n_x,
            domain_ty: e_cyc_a,
            body: e_let,
            binder_info: BinderInfo::Default,
        });
        let e_app = arena.intern_expr(ExprInput::App {
            fn_id: e_lam,
            arg_id: e_rec,
        });

        arena.push_decl(Decl::Axiom {
            name: n_ax_rec,
            level_params: Box::default(),
            ty: e_prop,
            is_unsafe: false,
        });
        arena.push_decl(Decl::Axiom {
            name: n_ax_proj,
            level_params: Box::default(),
            ty: e_prop,
            is_unsafe: false,
        });
        arena.push_decl(Decl::Axiom {
            name: n_ax_let,
            level_params: Box::default(),
            ty: e_prop,
            is_unsafe: false,
        });
        arena.push_decl(Decl::Axiom {
            name: n_ax_unused,
            level_params: Box::default(),
            ty: e_prop,
            is_unsafe: false,
        });
        arena.push_inductive_block(
            vec![InductiveInfo {
                name: n_ind,
                level_params: Box::default(),
                ty: e_prop,
                num_params: 0,
                num_indices: 0,
                all: vec![n_ind].into(),
                ctors: vec![n_ctor].into(),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: n_ctor,
                level_params: Box::default(),
                ty: e_ax_proj,
                indep_ind: n_ind,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: n_rec,
                level_params: Box::default(),
                ty: e_prop,
                all: vec![n_ind].into(),
                num_params: 0,
                num_indices: 0,
                num_motives: 0,
                num_minors: 0,
                rules: vec![RecursorRule {
                    ctor: n_ctor,
                    nfields: 0,
                    rhs: e_ax_rec,
                }]
                .into(),
                k: false,
                is_unsafe: false,
            }],
        );
        arena.push_decl(Decl::Theorem {
            name: n_cyc_a,
            level_params: Box::default(),
            ty: e_prop,
            val: e_cyc_b,
            all: vec![n_cyc_a].into(),
        });
        arena.push_decl(Decl::Theorem {
            name: n_cyc_b,
            level_params: Box::default(),
            ty: e_prop,
            val: e_cyc_a,
            all: vec![n_cyc_b].into(),
        });
        arena.push_decl(Decl::Theorem {
            name: n_root,
            level_params: Box::default(),
            ty: e_prop,
            val: e_app,
            all: vec![n_root].into(),
        });

        let mut outcome = KernelOutcome::Accepted;
        let targets = vec!["Root".to_string()];
        let allowed = vec!["Ax.Let".to_string()];
        let report = audit_axioms(
            &arena,
            RunMode::KProof,
            &[],
            Some(&allowed),
            &targets,
            &mut outcome,
        )
        .expect("audit report");

        assert_eq!(report.checked_axiom_roots, 1);
        assert_eq!(
            report.used_axioms,
            vec![
                "Ax.Let".to_string(),
                "Ax.Proj".to_string(),
                "Ax.Rec".to_string()
            ]
        );
        assert_eq!(
            report.disallowed_axioms,
            Some(vec!["Ax.Proj".to_string(), "Ax.Rec".to_string()])
        );
        assert!(matches!(outcome, KernelOutcome::Rejected(_)));
    }

    #[test]
    fn parse_args_supports_receipt_timing_sidecar_and_diff_flags() {
        let parsed = parse_args_from(
            [
                "--receipt-out",
                "out/receipt.json",
                "--timing-sidecar-out=out/timing.json",
                "proof.ndjson",
            ]
            .into_iter()
            .map(String::from),
        )
        .expect("valid receipt args");
        assert_eq!(parsed.receipt_out.as_deref(), Some("out/receipt.json"));
        assert_eq!(
            parsed.timing_sidecar_out.as_deref(),
            Some("out/timing.json")
        );
        assert_eq!(parsed.input_file.as_deref(), Some("proof.ndjson"));

        let diff_args = parse_args_from(
            [
                "--diff-receipt",
                "base.json",
                "head.json",
                "--no-regressions",
            ]
            .into_iter()
            .map(String::from),
        )
        .expect("valid diff-receipt args");
        assert_eq!(
            diff_args.diff_receipt,
            Some(("base.json".to_string(), "head.json".to_string()))
        );
        assert!(diff_args.no_regressions);

        for bad in [
            vec!["--no-regressions"],
            vec!["--diff-receipt", "a.json"],
            vec!["--diff-receipt", "", "b.json"],
            vec![
                "--diff-receipt",
                "a.json",
                "b.json",
                "--diff-receipt",
                "c.json",
                "d.json",
            ],
            vec![
                "--diff-receipt",
                "a.json",
                "b.json",
                "--receipt-out",
                "r.json",
            ],
            vec![
                "--diff-receipt",
                "a.json",
                "b.json",
                "--timing-sidecar-out",
                "t.json",
            ],
            vec!["--diff-receipt", "a.json", "b.json", "--olean", "Init"],
            vec![
                "--diff-receipt",
                "a.json",
                "b.json",
                "--kproof-root",
                "/srv",
            ],
            vec!["--diff-receipt", "a.json", "b.json", "file.ndjson"],
            vec!["--serve-kproof", "--receipt-out", "r.json"],
            vec!["--serve-kproof", "--timing-sidecar-out", "t.json"],
            vec!["--receipt-out="],
            vec!["--timing-sidecar-out", ""],
        ] {
            assert!(
                parse_args_from(bad.iter().map(|s| s.to_string())).is_err(),
                "expected invalid receipt CLI combination to fail: {bad:?}"
            );
        }
    }

    #[test]
    fn parse_args_validates_kproof_root_options() {
        let ok = parse_args_from(
            [
                "--serve-kproof",
                "--kproof-root",
                "/srv/kproofs",
                "--kproof-root=/srv/more",
            ]
            .into_iter()
            .map(String::from),
        )
        .expect("valid --kproof-root");
        assert_eq!(ok.kproof_roots, vec!["/srv/kproofs", "/srv/more"]);

        let snap_ok = parse_args_from(
            [
                "--snapshot-in",
                "/srv/base.flksnap",
                "--verify-snapshot-inputs",
                "--kproof-root",
                "/srv/kproofs",
            ]
            .into_iter()
            .map(String::from),
        )
        .expect("valid --kproof-root with --verify-snapshot-inputs");
        assert_eq!(snap_ok.kproof_roots, vec!["/srv/kproofs"]);

        let sb_ok = parse_args_from(
            ["--serve-kproof", "--sandbox-dir", "/srv/sandbox"]
                .into_iter()
                .map(String::from),
        )
        .expect("valid --sandbox-dir");
        assert_eq!(sb_ok.sandbox_dir.as_deref(), Some("/srv/sandbox"));
        let sb_eq = parse_args_from(
            ["--serve-kproof", "--sandbox-dir=/srv/sandbox"]
                .into_iter()
                .map(String::from),
        )
        .expect("valid --sandbox-dir=");
        assert_eq!(sb_eq.sandbox_dir.as_deref(), Some("/srv/sandbox"));

        for bad in [
            vec!["--sandbox-dir", "/srv/sandbox"],
            vec!["--serve-kproof", "--sandbox-dir"],
            vec!["--serve-kproof", "--sandbox-dir", ""],
            vec!["--serve-kproof", "--sandbox-dir", "   "],
            vec!["--serve-kproof", "--sandbox-dir", "/srv/bad\0sb"],
            vec!["--serve-kproof", "--sandbox-dir="],
            vec![
                "--serve-kproof",
                "--sandbox-dir",
                "/srv/a",
                "--sandbox-dir",
                "/srv/b",
            ],
            vec![
                "--diff-receipt",
                "a.json",
                "b.json",
                "--sandbox-dir",
                "/srv/a",
            ],
            vec!["--kproof-root", "/srv/kproofs"],
            vec!["--kproof", "a.kproof", "--kproof-root", "/srv/kproofs"],
            vec!["--serve-kproof", "--kproof-root"],
            vec!["--serve-kproof", "--kproof-root", ""],
            vec!["--serve-kproof", "--kproof-root", "   "],
            vec!["--serve-kproof", "--kproof-root", "/srv/bad\0root"],
            vec!["--serve-kproof", "--kproof-root="],
        ] {
            assert!(
                parse_args_from(bad.iter().map(|s| s.to_string())).is_err(),
                "expected invalid --kproof-root args to fail: {bad:?}"
            );
        }
    }

    #[test]
    fn build_receipt_taint_rules_cover_all_sources_and_clean_verified() {
        let accepted = KernelOutcome::Accepted;
        let clean_stats = CheckStats::default();
        let std_axioms = vec![
            "propext".to_string(),
            "Classical.choice".to_string(),
            "Quot.sound".to_string(),
        ];
        let clean_report = RunReport {
            mode: RunMode::Ndjson,
            label: "clean.ndjson",
            modules: &[],
            kproof_files: &[],
            kproof_modules: &[],
            kproof_parse_ms: 0.0,
            threads: 1,
            policy: CheckPolicy::StrictArena,
            public_only: false,
            lazy_proofs: false,
            snapshot_loaded: false,
            verifier_flags: &[],
            load_summary: None,
            lazy_stats: None,
            stats: &clean_stats,
            total_wall: Duration::from_millis(12),
            rss_mib: 4.0,
            outcome: &accepted,
            allowed_axioms: Some(&std_axioms),
            used_axioms: Some(&std_axioms),
            disallowed_axioms: Some(&[]),
            checked_axiom_roots: Some(1),
            receipt_inputs: &[],
            receipt_targets: &[],
            receipt_axioms: &std_axioms,
            receipt_sorry_declarations: &[],
        };
        let (clean_receipt, sidecar) = build_receipt_and_sidecar(&clean_report);
        assert_eq!(clean_receipt.verdict, Verdict::Verified);
        assert!(!clean_receipt.is_tainted());
        assert!(clean_receipt.taint_reasons.is_empty());
        assert_eq!(
            clean_receipt.axioms,
            vec!["Classical.choice", "Quot.sound", "propext"]
        );
        assert_eq!(sidecar.threads, 1);

        // unsafe_skipped > 0 even under StrictArena must taint as OleanLibraryUnsafeSkipped.
        let unsafe_stats = CheckStats {
            unsafe_skipped: 1,
            trust_axioms: 1,
            ..CheckStats::default()
        };
        let extra_axioms = vec![
            "propext".to_string(),
            "Lean.ofReduceBool".to_string(),
            "sorryAx".to_string(),
            "Custom.ExtraAxiom".to_string(),
        ];
        let sorry_decls = vec!["Mod.stub".to_string()];
        let tainted_report = RunReport {
            policy: CheckPolicy::StrictArena,
            public_only: true,
            lazy_proofs: true,
            snapshot_loaded: true,
            stats: &unsafe_stats,
            receipt_axioms: &extra_axioms,
            receipt_sorry_declarations: &sorry_decls,
            ..clean_report
        };
        let (tainted_receipt, _) = build_receipt_and_sidecar(&tainted_report);
        assert_eq!(tainted_receipt.verdict, Verdict::TaintedVerified);
        assert!(tainted_receipt.is_tainted());
        for expected in [
            VerificationTaint::OleanLibraryUnsafeSkipped,
            VerificationTaint::PublicOnlySkippedPrivate,
            VerificationTaint::TrustCompilerAxiomsPresent,
            VerificationTaint::SorryAxiomsPresent,
            VerificationTaint::PermittedExtraAxioms,
            VerificationTaint::LazyProofsPartial,
            VerificationTaint::SnapshotLoadedBase,
        ] {
            assert!(
                tainted_receipt.taint_reasons.contains(&expected),
                "missing taint reason {expected:?} in {:?}",
                tainted_receipt.taint_reasons
            );
        }

        let io_err = KernelOutcome::Rejected(KernelError::new("olean_io", "missing file"));
        let io_report = RunReport {
            outcome: &io_err,
            ..clean_report
        };
        let (io_receipt, _) = build_receipt_and_sidecar(&io_report);
        assert_eq!(io_receipt.verdict, Verdict::ToolError);
        assert_eq!(io_receipt.failure_kind, Some(FailureKind::IoError));

        for msg in [
            "cannot open proof.ndjson: not found",
            "[kproof_io] missing overlay",
            "[olean_io] failed to open .olean",
        ] {
            let declined = KernelOutcome::Declined(msg.to_string());
            let declined_io_report = RunReport {
                outcome: &declined,
                ..clean_report
            };
            let (declined_io_receipt, _) = build_receipt_and_sidecar(&declined_io_report);
            assert_eq!(
                declined_io_receipt.verdict,
                Verdict::ToolError,
                "expected ToolError for {msg}"
            );
            assert_eq!(
                declined_io_receipt.failure_kind,
                Some(FailureKind::IoError),
                "expected IoError for {msg}"
            );
        }

        let parse_err = KernelOutcome::Rejected(KernelError::new("PARSE_ERROR", "bad json"));
        let parse_report = RunReport {
            outcome: &parse_err,
            ..clean_report
        };
        let (parse_receipt, _) = build_receipt_and_sidecar(&parse_report);
        assert_eq!(parse_receipt.verdict, Verdict::Rejected);
        assert_eq!(parse_receipt.failure_kind, Some(FailureKind::ParseError));
    }

    #[test]
    fn canonicalize_kproof_roots_preserves_leading_space_and_rejects_blank_or_nul() {
        assert!(canonicalize_kproof_roots(&["".to_string()]).is_err());
        assert!(canonicalize_kproof_roots(&["   ".to_string()]).is_err());
        assert!(canonicalize_kproof_roots(&["foo\0bar".to_string()]).is_err());

        let base =
            std::env::temp_dir().join(format!("flk-kproof-root-lead-space-{}", std::process::id()));
        let spaced = base.join(" leading_space_dir");
        std::fs::create_dir_all(&spaced).expect("create spaced dir");
        // Verify verbatim path with a leading space in the final component resolves cleanly
        // (would fail if `canonicalize_kproof_roots` trimmed whitespace).
        let raw_with_leading_space = spaced.to_string_lossy().into_owned();
        let resolved = canonicalize_kproof_roots(&[raw_with_leading_space])
            .expect("leading-space directory path must not be trimmed");
        assert_eq!(resolved.len(), 1);
        assert_eq!(resolved[0], std::fs::canonicalize(&spaced).unwrap());
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn canonical_path_within_root_rejects_sibling_prefix_and_root_equality() {
        #[cfg(windows)]
        {
            let root = Path::new(r"\\?\C:\srv\kproofs");
            assert!(canonical_path_within_root(
                Path::new(r"\\?\C:\srv\kproofs\a.kproof"),
                root
            ));
            assert!(canonical_path_within_root(
                Path::new(r"\\?\c:\srv\kproofs\sub\b.kproof"),
                root
            ));
            assert!(canonical_path_within_root(
                Path::new(r"C:\srv\kproofs\a.kproof"),
                root
            ));
            assert!(!canonical_path_within_root(root, root));
            assert!(!canonical_path_within_root(
                Path::new(r"\\?\C:\srv\kproofs_evil\a.kproof"),
                root
            ));
            assert!(!canonical_path_within_root(
                Path::new(r"\\?\D:\srv\kproofs\a.kproof"),
                root
            ));
        }
        #[cfg(not(windows))]
        {
            let root = Path::new("/srv/kproofs");
            assert!(canonical_path_within_root(
                Path::new("/srv/kproofs/a.kproof"),
                root
            ));
            assert!(!canonical_path_within_root(root, root));
            assert!(!canonical_path_within_root(
                Path::new("/srv/kproofs_evil/a.kproof"),
                root
            ));
        }
    }

    #[test]
    fn read_ndjson_from_reader_declines_cleanly_on_io_error() {
        struct FailingReader;
        impl Read for FailingReader {
            fn read(&mut self, _buf: &mut [u8]) -> io::Result<usize> {
                Err(io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "simulated stdin failure",
                ))
            }
        }

        let mut reader = FailingReader;
        let (outcome, _stats, audit) = read_ndjson_from_reader(
            &mut reader,
            CheckConfig::default(),
            true,
            false,
            Some(&["propext".to_string()]),
            &[],
        );
        assert_eq!(outcome_exit_code(&outcome), 2);
        assert!(matches!(outcome, KernelOutcome::Declined(ref msg) if msg.contains("stdin")));
        assert!(audit.is_some());

        let mut reader2 = FailingReader;
        let res = read_ndjson_from_reader_for_receipt(
            &mut reader2,
            CheckConfig::default(),
            true,
            false,
            Some(&["propext".to_string()]),
            &[],
            true,
            true,
            ReceiptCollectOpts {
                include_targets: true,
                skip_sorry_scan: false,
            },
            Instant::now(),
        );
        assert_eq!(outcome_exit_code(&res.outcome), 2);
        assert!(matches!(res.outcome, KernelOutcome::Declined(ref msg) if msg.contains("stdin")));
        assert!(res.audit.is_some());
        assert!(res.inputs.is_empty());
    }

    #[test]
    fn daemon_roots_audit_and_compiler_gate_stay_incremental_without_base_scan() {
        use flk_ir::types::{BinderInfo, LevelId};

        let mut arena = GlobalArena::new();
        let e_prop = arena.intern_sort(LevelId::ZERO);
        let n_p = arena.intern_name_str(NameId::ANONYMOUS, "P");
        let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
        let eb0 = arena.intern_bvar(0);
        let eb1 = arena.intern_bvar(1);
        let e_p_to_p = arena.intern_forall(n_x, eb0, eb1, BinderInfo::Default);
        let e_poly_id_ty = arena.intern_forall(n_p, e_prop, e_p_to_p, BinderInfo::Default);
        let e_lam_x = arena.intern_lam(n_x, eb0, eb0, BinderInfo::Default);
        let e_poly_id_val = arena.intern_lam(n_p, e_prop, e_lam_x, BinderInfo::Default);

        // Preload 20,000 clean base declarations + `True` + `Lean.trustCompiler`.
        let n_true = arena.intern_name_str(NameId::ANONYMOUS, "True");
        arena.push_decl(Decl::Theorem {
            name: n_true,
            level_params: Box::default(),
            ty: e_poly_id_ty,
            val: e_poly_id_val,
            all: vec![n_true].into(),
        });
        let n_lean = arena.intern_name_str(NameId::ANONYMOUS, "Lean");
        let n_tc = arena.intern_name_str(n_lean, "trustCompiler");
        arena.push_decl(Decl::Axiom {
            name: n_tc,
            level_params: Box::default(),
            ty: e_prop,
            is_unsafe: false,
        });
        let n_bulk = arena.intern_name_str(NameId::ANONYMOUS, "BulkBase");
        for i in 0..20_000u64 {
            let nm = arena.intern_name_num(n_bulk, i);
            arena.push_decl(Decl::Axiom {
                name: nm,
                level_params: Box::default(),
                ty: e_prop,
                is_unsafe: false,
            });
        }

        let (session_res, _) = V2Session::from_arena(
            &arena,
            CheckConfig {
                num_threads: 1,
                policy: CheckPolicy::OleanLibrary,
                ..CheckConfig::default()
            },
        );
        let session = session_res.expect("base session");
        let mut backend = KProofDaemonBackend::new(
            arena,
            session,
            1,
            None,
            Vec::new(),
            false,
            Vec::new(),
            Vec::new(),
            None,
        );

        // Append a 1-decl delta referencing `Lean.trustCompiler`.
        let n_delta = backend
            .arena
            .intern_name_str(NameId::ANONYMOUS, "DeltaGoal");
        let e_tc = backend.arena.intern_const(n_tc, &[]);
        let e_tc_imp = backend
            .arena
            .intern_forall(n_x, e_tc, e_tc, BinderInfo::Default);
        let e_tc_val = backend
            .arena
            .intern_lam(n_x, e_tc, eb0, BinderInfo::Default);
        backend.arena.push_decl(Decl::Theorem {
            name: n_delta,
            level_params: Box::default(),
            ty: e_tc_imp,
            val: e_tc_val,
            all: vec![n_delta].into(),
        });

        // Client requests `roots: ["True"]` trying to dodge the compiler-axiom gate.
        let mut outcome = KernelOutcome::Accepted;
        let roots_req = vec!["True".to_string()];
        let _ = backend.audit_daemon_axioms(&[n_delta], None, Some(&roots_req), &[], &mut outcome);
        assert!(
            matches!(outcome, KernelOutcome::Declined(ref msg) if msg.contains("Lean.trustCompiler")),
            "expected Declined for smuggled Lean.trustCompiler, got {outcome:?}"
        );

        // Mathematical proof of O(delta): out of 20,002 base decls, ONLY the tiny reachable set
        // (`True`, `DeltaGoal`, `Lean.trustCompiler`) was touched in the sparse `PagedBitset`!
        let touched = backend.last_audit_touched_decls;
        assert!(
            touched <= 8,
            "daemon req.roots audit must stay O(delta), not scan base: touched {touched} of {}",
            backend.arena.decls.len()
        );
    }

    #[test]
    fn daemon_builtins_watchlist_skips_unrelated_delta_and_catches_forged_builtin_or_helper() {
        use flk_ir::types::{BinderInfo, LevelId};

        // Build a valid base arena containing canonical `outParam` referencing a base helper `BaseHelper`.
        let mut arena = GlobalArena::new();
        let n_u = arena.intern_name_str(NameId::ANONYMOUS, "u");
        let l_u = arena.intern_level(flk_ir::types::LevelNode::Param(n_u));
        let sort_u = arena.intern_sort(l_u);
        let eb0 = arena.intern_bvar(0);
        let e_prop = arena.intern_sort(LevelId::ZERO);

        let n_out = arena.intern_name_str(NameId::ANONYMOUS, "outParam");
        let out_ty = arena.intern_forall(NameId::ANONYMOUS, sort_u, sort_u, BinderInfo::Default);
        let out_val = arena.intern_lam(NameId::ANONYMOUS, sort_u, eb0, BinderInfo::Default);
        arena.push_decl(Decl::Definition {
            name: n_out,
            level_params: vec![n_u].into(),
            ty: out_ty,
            val: out_val,
            hints: flk_ir::types::ReducibilityHints::Abbrev,
            safety: flk_ir::types::DefinitionSafety::Safe,
            all: vec![n_out].into(),
        });

        let (session_res, _) = V2Session::from_arena(
            &arena,
            CheckConfig {
                num_threads: 1,
                policy: CheckPolicy::OleanLibrary,
                ..CheckConfig::default()
            },
        );
        let session = session_res.expect("base session");
        assert!(verify_builtins(&arena).is_ok());

        let mut backend = KProofDaemonBackend::new(
            arena,
            session,
            1,
            None,
            Vec::new(),
            true,
            Vec::new(),
            Vec::new(),
            None,
        );
        let wl = backend
            .builtins_watchlist
            .as_ref()
            .expect("verify_builtins=true must construct watchlist");

        // 1. Unrelated delta declaration must NOT trigger full `verify_builtins`.
        let n_unrel = backend
            .arena
            .intern_name_str(NameId::ANONYMOUS, "UnrelatedUserThm");
        let n_x = backend.arena.intern_name_str(NameId::ANONYMOUS, "x");
        let id_prop_ty = backend
            .arena
            .intern_forall(n_x, e_prop, e_prop, BinderInfo::Default);
        let id_prop_val = backend
            .arena
            .intern_lam(n_x, e_prop, eb0, BinderInfo::Default);
        backend.arena.push_decl(Decl::Theorem {
            name: n_unrel,
            level_params: Box::default(),
            ty: id_prop_ty,
            val: id_prop_val,
            all: vec![n_unrel].into(),
        });
        assert!(
            !wl.delta_touches_builtins(&backend.arena, backend.base_ckpt.decls_len, &[], &[]),
            "unrelated delta must fast-skip full verify_builtins"
        );

        // 2. Delta introducing a forged pinned built-in (`axiom Nat : Prop`) MUST trigger re-check and reject!
        let n_nat = backend.arena.intern_name_str(NameId::ANONYMOUS, "Nat");
        backend.arena.push_decl(Decl::Axiom {
            name: n_nat,
            level_params: Box::default(),
            ty: e_prop,
            is_unsafe: false,
        });
        assert!(
            wl.delta_touches_builtins(&backend.arena, backend.base_ckpt.decls_len, &[], &[]),
            "delta introducing pinned built-in `Nat` must trigger verify_builtins"
        );
        let mut outcome = KernelOutcome::Accepted;
        enforce_builtins_pin(&backend.arena, true, &mut outcome);
        assert!(
            matches!(outcome, KernelOutcome::Rejected(ref err) if err.code == "BUILTIN_PIN_VIOLATION"),
            "expected BUILTIN_PIN_VIOLATION, got {outcome:?}"
        );
    }

    #[test]
    fn read_bounded_stdin_rejects_oversized_stream_with_ndjson_limit() {
        let data = vec![b' '; 128];
        let mut cursor = std::io::Cursor::new(&data);
        let ok = read_bounded_stdin(&mut cursor, 128).expect("exact limit should succeed");
        assert_eq!(ok.len(), 128);

        let mut cursor2 = std::io::Cursor::new(&data);
        let err = read_bounded_stdin(&mut cursor2, 64)
            .expect_err("stream exceeding max_bytes must be rejected");
        assert!(
            matches!(err, KernelOutcome::Rejected(ref ke) if ke.code == "NDJSON_LIMIT"),
            "expected NDJSON_LIMIT, got {err:?}"
        );
    }

    #[test]
    fn issue300_lazy_theorem_audit_retains_stripped_val_deps_even_when_slot_is_theorem() {
        let mut arena = GlobalArena::new();
        let prop = arena.intern_sort(flk_ir::types::LevelId::ZERO);
        let n_sorry = arena.intern_name_str(NameId::ANONYMOUS, "sorryAx");
        let n_bad_ax = arena.intern_name_str(NameId::ANONYMOUS, "DisallowedBaseAxiom");
        let n_thm = arena.intern_name_str(NameId::ANONYMOUS, "ReexportedThm");
        let e_clean_ty = arena.intern_forall(
            NameId::ANONYMOUS,
            prop,
            prop,
            flk_ir::types::BinderInfo::Default,
        );
        let b0 = arena.intern_bvar(0);
        let e_clean_val = arena.intern_lam(
            NameId::ANONYMOUS,
            prop,
            b0,
            flk_ir::types::BinderInfo::Default,
        );

        arena.push_decl(Decl::Axiom {
            name: n_sorry,
            level_params: Box::default(),
            ty: prop,
            is_unsafe: false,
        });
        arena.push_decl(Decl::Axiom {
            name: n_bad_ax,
            level_params: Box::default(),
            ty: prop,
            is_unsafe: false,
        });
        // Slot 2 is a Decl::Theorem with a clean proof body, while LazyAxiomTracker still records
        // stripped base-proof dependencies on `sorryAx` (0) and `DisallowedBaseAxiom` (1).
        arena.push_decl(Decl::Theorem {
            name: n_thm,
            level_params: Box::default(),
            ty: e_clean_ty,
            val: e_clean_val,
            all: Box::new([n_thm]),
        });

        let mut tracker = LazyAxiomTracker::new(true);
        tracker.demoted_theorem_slots.insert(2);
        tracker.stripped_val_deps.insert(2, vec![0, 1]);

        let name_to_decls = build_name_to_decls(&arena);
        let axioms =
            collect_transitive_axioms_with_lazy(&arena, &name_to_decls, &[2], Some(&tracker), &[]);
        assert!(
            axioms.iter().any(|a| a == "sorryAx"),
            "must retain stripped sorryAx dep, got {axioms:?}"
        );
        assert!(
            axioms.iter().any(|a| a == "DisallowedBaseAxiom"),
            "must retain stripped DisallowedBaseAxiom dep, got {axioms:?}"
        );

        let sorries =
            collect_sorry_declarations_with_lazy(&arena, &name_to_decls, &[2], Some(&tracker), &[]);
        assert!(
            sorries.iter().any(|s| s == "ReexportedThm"),
            "must retain ReexportedThm in sorry_declarations, got {sorries:?}"
        );
    }

    #[test]
    fn issue390_daemon_check_batch_concurrent_isolation_and_serial_parity() {
        use flk_ir::types::{BinderInfo, LevelId};

        fn put_var(out: &mut Vec<u8>, mut v: u64) {
            while v >= 0x80 {
                out.push(((v & 0x7f) as u8) | 0x80);
                v >>= 7;
            }
            out.push(v as u8);
        }
        fn put_str(out: &mut Vec<u8>, s: &str) {
            put_var(out, s.len() as u64);
            out.extend_from_slice(s.as_bytes());
        }
        // Build minimal `"KPRF\x01"` binary payloads cleanly for test cases.
        #[derive(Clone)]
        enum KExpr {
            BVar(u32),
            Const0(u64),
            Lam(u64, u64, u64),
            Forall(u64, u64, u64),
        }
        enum KDecl {
            Thm { name: u64, ty: u64, val: u64 },
            Def { name: u64, ty: u64, val: u64 },
        }
        fn build_kproof(names: &[(u64, &str)], exprs: &[KExpr], decls: &[KDecl]) -> Vec<u8> {
            let mut buf = Vec::new();
            buf.extend_from_slice(b"KPRF\x01");
            // Name table: idx 0 is Anonymous, followed by `names`.
            put_var(&mut buf, (names.len() + 1) as u64);
            for &(parent, seg) in names {
                buf.push(1); // Name::Str
                put_var(&mut buf, parent);
                put_str(&mut buf, seg);
            }
            // Level table: just Zero.
            put_var(&mut buf, 1);
            // Expr table.
            put_var(&mut buf, exprs.len() as u64);
            for e in exprs {
                match *e {
                    KExpr::BVar(i) => {
                        buf.push(0);
                        put_var(&mut buf, i as u64);
                    }
                    KExpr::Const0(n) => {
                        buf.push(2);
                        put_var(&mut buf, n);
                        put_var(&mut buf, 0);
                    }
                    KExpr::Lam(nm, ty, bd) => {
                        buf.push(4);
                        put_var(&mut buf, nm);
                        put_var(&mut buf, ty);
                        put_var(&mut buf, bd);
                        buf.push(0); // Default
                    }
                    KExpr::Forall(nm, ty, bd) => {
                        buf.push(5);
                        put_var(&mut buf, nm);
                        put_var(&mut buf, ty);
                        put_var(&mut buf, bd);
                        buf.push(0); // Default
                    }
                }
            }
            // Module metadata: anonymous module, 0 extras.
            put_var(&mut buf, 0);
            put_var(&mut buf, 0);
            // Constant decls.
            put_var(&mut buf, decls.len() as u64);
            for d in decls {
                match *d {
                    KDecl::Thm { name, ty, val } => {
                        buf.push(0); // Theorem
                        put_var(&mut buf, name);
                        put_var(&mut buf, 0); // level_params
                        put_var(&mut buf, ty);
                        put_var(&mut buf, val);
                        put_var(&mut buf, 1); // all = [name]
                        put_var(&mut buf, name);
                    }
                    KDecl::Def { name, ty, val } => {
                        buf.push(1); // Definition
                        put_var(&mut buf, name);
                        put_var(&mut buf, 0); // level_params
                        put_var(&mut buf, ty);
                        put_var(&mut buf, val);
                        buf.push(1); // Abbrev
                        put_var(&mut buf, 0);
                        buf.push(1); // Safe
                        put_var(&mut buf, 1); // all = [name]
                        put_var(&mut buf, name);
                    }
                }
            }
            buf
        }

        // Base arena: `P : Prop` (axiom), `True : P -> P` (theorem), `BaseAx : P -> P` (axiom),
        // `sorryAx : Prop`, `Lean.trustCompiler : Prop`.
        let mut arena = GlobalArena::new();
        let e_prop = arena.intern_sort(LevelId::ZERO);
        let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
        let n_p = arena.intern_name_str(NameId::ANONYMOUS, "P");
        let n_true = arena.intern_name_str(NameId::ANONYMOUS, "True");
        let n_base_ax = arena.intern_name_str(NameId::ANONYMOUS, "BaseAx");
        let n_sorry = arena.intern_name_str(NameId::ANONYMOUS, "sorryAx");
        let n_lean = arena.intern_name_str(NameId::ANONYMOUS, "Lean");
        let n_tc = arena.intern_name_str(n_lean, "trustCompiler");
        let e_b0 = arena.intern_bvar(0);
        let e_p = arena.intern_const(n_p, &[]);
        let e_id_p_ty = arena.intern_forall(n_x, e_p, e_p, BinderInfo::Default);
        let e_id_p_val = arena.intern_lam(n_x, e_p, e_b0, BinderInfo::Default);

        // Define `P : Prop := ∀ (q : Prop), q -> q` so referencing `P` introduces zero axioms.
        let n_q = arena.intern_name_str(NameId::ANONYMOUS, "q");
        let e_b1 = arena.intern_bvar(1);
        let e_q_to_q = arena.intern_forall(n_x, e_b0, e_b1, BinderInfo::Default);
        let e_p_val = arena.intern_forall(n_q, e_prop, e_q_to_q, BinderInfo::Default);
        arena.push_decl(Decl::Definition {
            name: n_p,
            level_params: Box::default(),
            ty: e_prop,
            val: e_p_val,
            hints: flk_ir::types::ReducibilityHints::Regular(1),
            safety: flk_ir::types::DefinitionSafety::Safe,
            all: vec![n_p].into(),
        });
        arena.push_decl(Decl::Theorem {
            name: n_true,
            level_params: Box::default(),
            ty: e_id_p_ty,
            val: e_id_p_val,
            all: vec![n_true].into(),
        });
        arena.push_decl(Decl::Axiom {
            name: n_base_ax,
            level_params: Box::default(),
            ty: e_id_p_ty,
            is_unsafe: false,
        });
        arena.push_decl(Decl::Axiom {
            name: n_sorry,
            level_params: Box::default(),
            ty: e_prop,
            is_unsafe: false,
        });
        arena.push_decl(Decl::Axiom {
            name: n_tc,
            level_params: Box::default(),
            ty: e_prop,
            is_unsafe: false,
        });

        let (session_res, _) = V2Session::from_arena(
            &arena,
            CheckConfig {
                num_threads: 2,
                policy: CheckPolicy::OleanLibrary,
                ..CheckConfig::default()
            },
        );
        let session = session_res.expect("base session");
        let mut backend = KProofDaemonBackend::new(
            arena,
            session,
            4,
            None,
            Vec::new(),
            false,
            Vec::new(),
            Vec::new(),
            None,
        );

        // 1. Valid pure theorem `Goal : P -> P := fun x => x`
        let kp_valid_goal = build_kproof(
            &[(0, "Goal"), (0, "P"), (0, "x")],
            &[
                KExpr::Const0(2),       // 0: P
                KExpr::BVar(0),         // 1: b0
                KExpr::Forall(3, 0, 0), // 2: P -> P
                KExpr::Lam(3, 0, 1),    // 3: fun x : P => x
            ],
            &[KDecl::Thm {
                name: 1,
                ty: 2,
                val: 3,
            }],
        );
        // 2. Second valid proof with the EXACT SAME NAME `Goal` (via `True`)
        let kp_valid_goal_alt = build_kproof(
            &[(0, "Goal"), (0, "P"), (0, "True"), (0, "x")],
            &[
                KExpr::Const0(2),       // 0: P
                KExpr::Forall(4, 0, 0), // 1: P -> P
                KExpr::Const0(3),       // 2: True
            ],
            &[KDecl::Thm {
                name: 1,
                ty: 1,
                val: 2,
            }],
        );
        // 3. Ill-typed theorem `Goal : P -> P := P`
        let kp_ill_typed_goal = build_kproof(
            &[(0, "Goal"), (0, "P"), (0, "x")],
            &[
                KExpr::Const0(2),       // 0: P
                KExpr::Forall(3, 0, 0), // 1: P -> P
            ],
            &[KDecl::Thm {
                name: 1,
                ty: 1,
                val: 0,
            }],
        );
        // 4 & 5. Valid theorem using `sorryAx` (`SorryGoal : sorryAx -> sorryAx := fun x => x`)
        let kp_sorry = build_kproof(
            &[(0, "SorryGoal"), (0, "sorryAx"), (0, "x")],
            &[
                KExpr::Const0(2),       // 0: sorryAx
                KExpr::BVar(0),         // 1: b0
                KExpr::Forall(3, 0, 0), // 2: sorryAx -> sorryAx
                KExpr::Lam(3, 0, 1),    // 3: fun x => x
            ],
            &[KDecl::Thm {
                name: 1,
                ty: 2,
                val: 3,
            }],
        );
        // 6. Theorem smuggling `Lean.trustCompiler`
        let kp_trust_compiler = build_kproof(
            &[(0, "TcGoal"), (0, "Lean"), (2, "trustCompiler"), (0, "x")],
            &[
                KExpr::Const0(3),       // 0: Lean.trustCompiler
                KExpr::BVar(0),         // 1: b0
                KExpr::Forall(4, 0, 0), // 2: tc -> tc
                KExpr::Lam(4, 0, 1),    // 3: fun x => x
            ],
            &[KDecl::Thm {
                name: 1,
                ty: 2,
                val: 3,
            }],
        );
        // 7. Distinct valid theorem `ThmB`
        let kp_valid_b = build_kproof(
            &[(0, "ThmB"), (0, "P"), (0, "x")],
            &[
                KExpr::Const0(2),
                KExpr::BVar(0),
                KExpr::Forall(3, 0, 0),
                KExpr::Lam(3, 0, 1),
            ],
            &[KDecl::Thm {
                name: 1,
                ty: 2,
                val: 3,
            }],
        );
        // 8. Corrupt kproof
        let kp_corrupt = b"KPRF\x01\xff\xff".to_vec();
        // 10. Multi-decl helper Def + Theorem (routes to sequential fallback)
        let kp_multi_def_thm = build_kproof(
            &[(0, "HelperDef"), (0, "HelperThm"), (0, "P"), (0, "x")],
            &[
                KExpr::Const0(3),       // 0: P
                KExpr::BVar(0),         // 1: b0
                KExpr::Forall(4, 0, 0), // 2: P -> P
                KExpr::Lam(4, 0, 1),    // 3: fun x => x
                KExpr::Const0(1),       // 4: HelperDef
            ],
            &[
                KDecl::Def {
                    name: 1,
                    ty: 2,
                    val: 3,
                },
                KDecl::Thm {
                    name: 2,
                    ty: 2,
                    val: 4,
                },
            ],
        );
        // 11. Base-axiom upgrade (`BaseAx` upgraded from Axiom to Theorem -> fallback, MUST roll back!)
        let kp_upgrade_base_ax = build_kproof(
            &[(0, "BaseAx"), (0, "P"), (0, "x")],
            &[
                KExpr::Const0(2),
                KExpr::BVar(0),
                KExpr::Forall(3, 0, 0),
                KExpr::Lam(3, 0, 1),
            ],
            &[KDecl::Thm {
                name: 1,
                ty: 2,
                val: 3,
            }],
        );
        // 12. Pure theorem referencing `BaseAx` (must still report `used_axioms: ["BaseAx"]`!)
        let kp_uses_base_ax = build_kproof(
            &[(0, "UsesBaseAx"), (0, "BaseAx"), (0, "P"), (0, "x")],
            &[
                KExpr::Const0(3),       // 0: P
                KExpr::Forall(4, 0, 0), // 1: P -> P
                KExpr::Const0(2),       // 2: BaseAx
            ],
            &[KDecl::Thm {
                name: 1,
                ty: 1,
                val: 2,
            }],
        );
        // 13. Self-referential theorem (routes to fallback -> Rejected)
        let kp_self_ref = build_kproof(
            &[(0, "SelfRef"), (0, "P"), (0, "x")],
            &[KExpr::Const0(2), KExpr::Forall(3, 0, 0), KExpr::Const0(1)],
            &[KDecl::Thm {
                name: 1,
                ty: 1,
                val: 2,
            }],
        );
        // 16. Two independent theorems `[GoodT1, BadT2]` (parallel path, first-failure parity)
        let kp_two_thms_second_bad = build_kproof(
            &[(0, "GoodT1"), (0, "BadT2"), (0, "P"), (0, "x")],
            &[
                KExpr::Const0(3),       // 0: P
                KExpr::BVar(0),         // 1: b0
                KExpr::Forall(4, 0, 0), // 2: P -> P
                KExpr::Lam(4, 0, 1),    // 3: fun x => x
            ],
            &[
                KDecl::Thm {
                    name: 1,
                    ty: 2,
                    val: 3,
                },
                KDecl::Thm {
                    name: 2,
                    ty: 2,
                    val: 0,
                },
            ],
        );

        let mk_inline = |id: &str, bytes: &[u8]| CheckRequest {
            id: Some(id.into()),
            kproof: String::new(),
            kproof_bytes: Some(bytes.to_vec()),
            allowed_axioms: None,
            roots: None,
            threads: None,
        };
        let reqs = vec![
            mk_inline("r01_valid_goal", &kp_valid_goal),
            mk_inline("r02_same_name_goal", &kp_valid_goal_alt),
            mk_inline("r03_ill_typed_goal", &kp_ill_typed_goal),
            CheckRequest {
                allowed_axioms: Some(vec!["propext".into()]),
                ..mk_inline("r04_sorry_disallowed", &kp_sorry)
            },
            mk_inline("r05_sorry_allowed", &kp_sorry),
            CheckRequest {
                roots: Some(vec!["True".into()]),
                ..mk_inline("r06_trust_compiler_dodge", &kp_trust_compiler)
            },
            mk_inline("r07_valid_after_bad", &kp_valid_b),
            mk_inline("r08_corrupt", &kp_corrupt),
            CheckRequest {
                id: Some("r09_missing_file".into()),
                kproof: "/nonexistent/path/definitely_missing_issue390.kproof".into(),
                kproof_bytes: None,
                allowed_axioms: None,
                roots: None,
                threads: None,
            },
            mk_inline("r10_multi_def_thm", &kp_multi_def_thm),
            mk_inline("r11_upgrade_base_ax", &kp_upgrade_base_ax),
            mk_inline("r12_uses_base_ax", &kp_uses_base_ax),
            mk_inline("r13_self_ref", &kp_self_ref),
            CheckRequest {
                roots: Some(vec![]),
                ..mk_inline("r14_empty_roots", &kp_valid_goal)
            },
            CheckRequest {
                roots: Some(vec!["NoSuchDecl".into()]),
                ..mk_inline("r15_missing_root", &kp_valid_goal)
            },
            mk_inline("r16_two_thms_second_bad", &kp_two_thms_second_bad),
        ];

        // Baseline: sequential one-by-one execution.
        let serial: Vec<CheckResponse> = reqs
            .iter()
            .map(|r| {
                let resp = backend.check_kproof(r);
                backend.rollback_after_check();
                resp
            })
            .collect();

        // Sanity-check key expected verdicts in the adversarial mix.
        assert_eq!(serial[0].outcome, CheckOutcome::Accepted);
        assert_eq!(serial[1].outcome, CheckOutcome::Accepted);
        assert_eq!(serial[2].outcome, CheckOutcome::Rejected);
        assert_eq!(serial[3].outcome, CheckOutcome::Rejected);
        assert_eq!(serial[3].disallowed_axioms, vec!["sorryAx".to_string()]);
        assert_eq!(serial[4].outcome, CheckOutcome::Accepted);
        assert_eq!(serial[4].used_axioms, vec!["sorryAx".to_string()]);
        assert_eq!(serial[5].outcome, CheckOutcome::Declined);
        assert_eq!(serial[6].outcome, CheckOutcome::Accepted);
        assert_eq!(serial[7].outcome, CheckOutcome::Rejected);
        assert_eq!(serial[8].outcome, CheckOutcome::Error);
        assert_eq!(serial[9].outcome, CheckOutcome::Accepted);
        assert_eq!(serial[10].outcome, CheckOutcome::Accepted);
        assert_eq!(serial[11].outcome, CheckOutcome::Accepted);
        assert_eq!(serial[11].used_axioms, vec!["BaseAx".to_string()]);
        assert_eq!(serial[12].outcome, CheckOutcome::Rejected);
        assert_eq!(serial[13].outcome, CheckOutcome::Rejected);
        assert_eq!(serial[14].outcome, CheckOutcome::Rejected);
        assert_eq!(serial[15].outcome, CheckOutcome::Rejected);

        // Concurrent 4-thread `check_kproof_batch` run twice to prove zero cross-batch leakage.
        for run_idx in 0..2 {
            let batch = backend.check_kproof_batch(&reqs, Some(4));
            assert_eq!(batch.len(), serial.len());
            for (i, (s, b)) in serial.iter().zip(batch.iter()).enumerate() {
                assert_eq!(
                    b.outcome, s.outcome,
                    "run={run_idx} req={i} ({:?})",
                    reqs[i].id
                );
                assert_eq!(b.decls, s.decls, "run={run_idx} req={i}");
                assert_eq!(b.used_axioms, s.used_axioms, "run={run_idx} req={i}");
                assert_eq!(
                    b.disallowed_axioms, s.disallowed_axioms,
                    "run={run_idx} req={i}"
                );
                assert_eq!(b.taint_reasons, s.taint_reasons, "run={run_idx} req={i}");
                assert_eq!(b.error, s.error, "run={run_idx} req={i}");
            }
        }
    }
}
