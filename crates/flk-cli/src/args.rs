//! CLI argument parsing, search-path construction, and thread-count resolution.

use std::env;
use std::path::PathBuf;

use flk_frontend::parse::olean_loader::OleanSearchPath;
use flk_kernel::CheckPolicy;

pub(crate) const DEFAULT_LAZY_WAVE_BUDGET_MIB: u64 = 32;
pub(crate) const MAX_CLI_THREADS: usize = 256;

#[derive(Default)]
pub(crate) struct CliArgs {
    pub(crate) input_file: Option<String>,
    pub(crate) lake_mode: bool,
    pub(crate) project_dir: Option<String>,
    pub(crate) fresh: bool,
    pub(crate) olean_modules: Vec<String>,
    pub(crate) kproof_files: Vec<String>,
    pub(crate) kproof_roots: Vec<String>,
    pub(crate) sandbox_dir: Option<String>,
    pub(crate) sandbox_strict: bool,
    pub(crate) lean_paths: Vec<String>,
    pub(crate) allowed_axioms: Option<Vec<String>>,
    pub(crate) check_axioms_of: Vec<String>,
    pub(crate) threads: Option<usize>,
    pub(crate) parse_threads: Option<usize>,
    pub(crate) policy: Option<CheckPolicy>,
    pub(crate) serve_kproof: bool,
    pub(crate) max_request_mib: Option<usize>,
    pub(crate) public_only: bool,
    pub(crate) lazy_proofs: bool,
    pub(crate) wave_budget_mib: Option<u64>,
    pub(crate) olean_cache: Option<String>,
    pub(crate) receipt_out: Option<String>,
    pub(crate) timing_sidecar_out: Option<String>,
    pub(crate) snapshot_out: Option<String>,
    pub(crate) snapshot_in: Option<String>,
    pub(crate) verify_snapshot_inputs: bool,
    pub(crate) diff_receipt: Option<(String, String)>,
    pub(crate) no_regressions: bool,
    pub(crate) verify_builtins: bool,
    pub(crate) verify_cache_rate: u32,
    pub(crate) session_budget_mib: Option<usize>,
    pub(crate) stats: bool,
    pub(crate) json: bool,
    pub(crate) version: bool,
    pub(crate) help: bool,
}

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub(crate) enum RunMode {
    Ndjson,
    Olean,
    KProof,
    OleanAndKProof,
}

impl RunMode {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            RunMode::Ndjson => "ndjson",
            RunMode::Olean => "olean",
            RunMode::KProof => "kproof",
            RunMode::OleanAndKProof => "olean+kproof",
        }
    }
}

pub(crate) fn print_usage() {
    println!(
        "Usage: sieve [OPTIONS] [FILE.ndjson]\n\
         \n\
         Modes:\n\
         \x20 [FILE.ndjson]            Verify a Lean4Lean NDJSON export (or $IN env var, or stdin)\n\
         \x20 lake [OPTIONS] [Mod...]  Lake/lean4checker-compatible mode: auto-discover .lake/build/lib + toolchain LEAN_PATH\n\
         \x20 --olean <Module>         Verify Lean 4 .olean module closure (repeatable)\n\
         \x20 --kproof <File>          Verify Goldbach \"KPRF\\x01\" binary proof bundle (repeatable; combinable with --olean)\n\
         \x20 --serve-kproof           Run persistent JSONL daemon over stdin/stdout (combinable with --olean)\n\
         \x20 --diff-receipt <B> <H>   Compare two Receipt v1 JSON files (offline regression gate)\n\
         \n\
         Options:\n\
         \x20 -j, --threads <N>        Worker threads (0 = all cores; default 1 for NDJSON, 0 for --olean/--kproof)\n\
         \x20 --parse-threads <N>      NDJSON parser threads (default: min(-j, 4); 0 = match -j; 1 = zero-copy serial parse while checking runs with -j workers)\n\
         \x20 --project-dir <Dir>      Lake project root directory for `lake` / `--lake` mode (default: current directory)\n\
         \x20 --fresh                  lean4checker-compatible flag (independent full-closure checking; always enabled)\n\
         \x20 --lean-path <Dir>        Search path for .olean lookup (repeatable, ':'/';'-separated; fallback: LEAN_PATH, LEAN_INIT_LIB)\n\
         \x20 --kproof-root <Dir>      Trusted root directory for --serve-kproof and --verify-snapshot-inputs .kproof provenance (repeatable)\n\
         \x20 --max-request-mib <MiB>  Per-request payload & decoded-delta memory quota for --serve-kproof (MiB >= 1)\n\
         \x20 --sandbox-dir <Dir>      Linux PureKernel self-sandbox directory (Landlock + seccomp, --serve-kproof)\n\
         \x20 --public-only            Load public .olean only (skip .olean.private proof bodies)\n\
         \x20 --lazy-proofs            Stream .olean waves, verify theorem proofs, and immediately reclaim proof terms\n\
         \x20 --wave-budget-mib <N>    Target byte budget per --lazy-proofs wave in MiB (default: 32, >= 1)\n\
         \x20 --olean-cache <Dir>      Content-addressed Merkle verification cache directory for .olean closures\n\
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
         \x20 --verify-caches          Cross-audit every kernel cache hit by uncached recomputation (rate 1)\n\
         \x20 --verify-sample <N>      Cross-audit 1 out of every N kernel cache hits (N >= 1)\n\
         \x20 --session-budget <MiB>   Enable budgeted high-throughput worker heap retention strategy (MiB >= 1)\n\
         \x20 --sandbox-strict         Linux zero-filesystem Landlock+seccomp sandbox (forbids open/openat after input load; in --serve-kproof mode blocks file-path kproofs)\n\
         \x20 --kernel-v2              Compatibility no-op (unified value-domain kernel is the sole engine)\n\
         \x20 --stats                  Print verification statistics to stderr\n\
         \x20 --json                   Print benchmark + Receipt v1 JSON summary to stdout\n\
         \x20 -V, --version            Show version information\n\
         \x20 -h, --help               Show this help message"
    );
}

pub(crate) fn print_version() {
    println!("sieve {}", env!("CARGO_PKG_VERSION"));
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

fn parse_verify_sample_rate(val: &str) -> Result<u32, String> {
    let rate = val
        .parse::<u32>()
        .map_err(|_| format!("invalid --verify-sample value: {val:?}"))?;
    if rate == 0 {
        return Err("--verify-sample must be >= 1".to_string());
    }
    Ok(rate)
}

fn parse_session_budget_mib(val: &str) -> Result<usize, String> {
    let mib = val
        .parse::<usize>()
        .map_err(|_| format!("invalid --session-budget value: {val:?}"))?;
    if mib == 0 {
        return Err("--session-budget must be >= 1".to_string());
    }
    if (mib as u64).checked_mul(1024 * 1024).is_none() {
        return Err(format!("--session-budget overflows byte budget: {val:?}"));
    }
    Ok(mib)
}

fn parse_max_request_mib(val: &str) -> Result<usize, String> {
    let mib = val
        .parse::<usize>()
        .map_err(|_| format!("invalid --max-request-mib value: {val:?}"))?;
    if mib == 0 {
        return Err("--max-request-mib must be >= 1".to_string());
    }
    if (mib as u64).checked_mul(1024 * 1024).is_none() {
        return Err(format!("--max-request-mib overflows byte budget: {val:?}"));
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

fn take_opt_val<I: Iterator<Item = String>>(
    inline: Option<&str>,
    it: &mut I,
    missing_msg: &str,
) -> Result<String, String> {
    match inline {
        Some(v) => Ok(v.to_string()),
        None => it.next().ok_or_else(|| missing_msg.to_string()),
    }
}

fn parse_non_empty_file_path<I: Iterator<Item = String>>(
    flag: &str,
    inline: Option<&str>,
    it: &mut I,
) -> Result<String, String> {
    let val = take_opt_val(inline, it, &format!("{flag} requires a file path"))?;
    if val.is_empty() {
        return Err(format!("{flag} path must be non-empty"));
    }
    Ok(val)
}

fn parse_non_empty_dir_path<I: Iterator<Item = String>>(
    flag: &str,
    inline: Option<&str>,
    it: &mut I,
) -> Result<String, String> {
    let val = take_opt_val(inline, it, &format!("{flag} requires a directory path"))?;
    if val.is_empty() || val.trim().is_empty() || val.as_bytes().contains(&0) {
        return Err(format!("{flag} requires a non-empty directory path"));
    }
    Ok(val)
}

pub(crate) fn parse_args() -> Result<CliArgs, String> {
    parse_args_from(env::args().skip(1))
}

pub(crate) fn parse_args_from<I: Iterator<Item = String>>(mut it: I) -> Result<CliArgs, String> {
    let mut cli = CliArgs::default();
    let mut positional_only = false;
    let mut first_arg = true;

    while let Some(arg) = it.next() {
        let is_first = first_arg;
        first_arg = false;
        if is_first && arg == "lake" {
            cli.lake_mode = true;
            continue;
        }
        if positional_only {
            if cli.lake_mode {
                cli.olean_modules.push(arg);
                continue;
            }
            if cli.input_file.is_some() {
                return Err(format!("unexpected extra positional argument: {arg}"));
            }
            cli.input_file = Some(arg);
            continue;
        }
        let (flag, inline) = match arg.split_once('=') {
            Some((f, v)) if f.starts_with('-') => (f, Some(v)),
            _ => (arg.as_str(), None),
        };
        match (flag, inline) {
            ("--", None) => positional_only = true,
            ("-V" | "--version", None) => cli.version = true,
            ("-h" | "--help", None) => cli.help = true,
            ("--lake", None) => cli.lake_mode = true,
            ("--fresh", None) => cli.fresh = true,
            ("--project-dir", inline) => {
                if cli.project_dir.is_some() {
                    return Err("--project-dir can only be specified once".to_string());
                }
                cli.project_dir = Some(parse_non_empty_dir_path("--project-dir", inline, &mut it)?);
            }
            ("--strict-arena", None) => cli.policy = Some(CheckPolicy::StrictArena),
            ("--allow-unsafe", None) => cli.policy = Some(CheckPolicy::OleanLibrary),
            ("--serve-kproof", None) => cli.serve_kproof = true,
            ("--max-request-mib", inline) => {
                let val = take_opt_val(
                    inline,
                    &mut it,
                    "--max-request-mib requires a positive integer (MiB >= 1)",
                )?;
                cli.max_request_mib = Some(parse_max_request_mib(&val)?);
            }
            ("--public-only", None) => cli.public_only = true,
            ("--lazy-proofs", None) => cli.lazy_proofs = true,
            ("--no-regressions", None) => cli.no_regressions = true,
            ("--verify-snapshot-inputs", None) => cli.verify_snapshot_inputs = true,
            ("--verify-builtins", None) => cli.verify_builtins = true,
            ("--verify-caches", None) => cli.verify_cache_rate = 1,
            ("--verify-sample", inline) => {
                let val = take_opt_val(
                    inline,
                    &mut it,
                    "--verify-sample requires a positive integer (>= 1)",
                )?;
                cli.verify_cache_rate = parse_verify_sample_rate(&val)?;
            }
            ("--session-budget", inline) => {
                let val = take_opt_val(
                    inline,
                    &mut it,
                    "--session-budget requires a positive integer (MiB >= 1)",
                )?;
                cli.session_budget_mib = Some(parse_session_budget_mib(&val)?);
            }
            ("--sandbox-strict", None) => cli.sandbox_strict = true,
            ("--kernel-v2", None) => {
                // Compatibility no-op: unified value-domain kernel is the sole engine.
            }
            ("--stats", None) => cli.stats = true,
            ("--json", None) => cli.json = true,
            ("--diff-receipt", None) => {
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
            ("--receipt-out", inline) => {
                cli.receipt_out =
                    Some(parse_non_empty_file_path("--receipt-out", inline, &mut it)?);
            }
            ("--timing-sidecar-out", inline) => {
                cli.timing_sidecar_out = Some(parse_non_empty_file_path(
                    "--timing-sidecar-out",
                    inline,
                    &mut it,
                )?);
            }
            ("--snapshot-out", inline) => {
                cli.snapshot_out = Some(parse_non_empty_file_path(
                    "--snapshot-out",
                    inline,
                    &mut it,
                )?);
            }
            ("--snapshot-in", inline) => {
                cli.snapshot_in =
                    Some(parse_non_empty_file_path("--snapshot-in", inline, &mut it)?);
            }
            ("--wave-budget-mib", inline) => {
                let val = take_opt_val(
                    inline,
                    &mut it,
                    "--wave-budget-mib requires a positive integer (MiB)",
                )?;
                cli.wave_budget_mib = Some(parse_wave_budget_mib(&val)?);
            }
            ("--olean-cache", inline) => {
                if cli.olean_cache.is_some() {
                    return Err("--olean-cache can only be specified once".to_string());
                }
                cli.olean_cache = Some(parse_non_empty_dir_path("--olean-cache", inline, &mut it)?);
            }
            ("-j" | "--threads", inline) => {
                let val = take_opt_val(
                    inline,
                    &mut it,
                    &format!("{flag} requires a numeric argument"),
                )?;
                cli.threads = Some(parse_threads_value(&val)?);
            }
            ("--parse-threads", inline) => {
                let val = take_opt_val(
                    inline,
                    &mut it,
                    "--parse-threads requires a numeric argument",
                )?;
                cli.parse_threads = Some(parse_threads_value(&val)?);
            }
            ("--olean", inline) => {
                cli.olean_modules.push(take_opt_val(
                    inline,
                    &mut it,
                    "--olean requires a module name",
                )?);
            }
            ("--kproof", inline) => {
                cli.kproof_files.push(take_opt_val(
                    inline,
                    &mut it,
                    "--kproof requires a file path",
                )?);
            }
            ("--lean-path", inline) => {
                cli.lean_paths.push(take_opt_val(
                    inline,
                    &mut it,
                    "--lean-path requires a directory path",
                )?);
            }
            ("--kproof-root", inline) => {
                cli.kproof_roots
                    .push(parse_non_empty_dir_path("--kproof-root", inline, &mut it)?);
            }
            ("--sandbox-dir", inline) => {
                if cli.sandbox_dir.is_some() {
                    return Err("--sandbox-dir can only be specified once".to_string());
                }
                cli.sandbox_dir = Some(parse_non_empty_dir_path("--sandbox-dir", inline, &mut it)?);
            }
            ("--allowed-axioms", inline) => {
                let val = take_opt_val(
                    inline,
                    &mut it,
                    "--allowed-axioms requires a comma-separated axiom list",
                )?;
                push_allowed_axioms(&mut cli.allowed_axioms, &val);
            }
            ("--check-axioms-of", inline) => {
                let val = take_opt_val(
                    inline,
                    &mut it,
                    "--check-axioms-of requires a declaration name",
                )?;
                push_check_axioms_of(&mut cli.check_axioms_of, &val);
            }
            _ if arg.starts_with('-') && arg.len() > 1 => {
                return Err(format!("unknown option: {arg}"));
            }
            _ => {
                if cli.lake_mode {
                    cli.olean_modules.push(arg);
                    continue;
                }
                if cli.input_file.is_some() {
                    return Err(format!("unexpected extra positional argument: {arg}"));
                }
                cli.input_file = Some(arg);
            }
        }
    }

    validate_cli_args(&cli)?;
    Ok(cli)
}

fn validate_cli_args(cli: &CliArgs) -> Result<(), String> {
    if cli.no_regressions && cli.diff_receipt.is_none() {
        return Err("--no-regressions requires --diff-receipt".to_string());
    }
    if cli.diff_receipt.is_some()
        && (cli.lake_mode
            || cli.project_dir.is_some()
            || cli.fresh
            || cli.max_request_mib.is_some()
            || !cli.olean_modules.is_empty()
            || !cli.kproof_files.is_empty()
            || !cli.kproof_roots.is_empty()
            || cli.sandbox_dir.is_some()
            || cli.input_file.is_some()
            || cli.serve_kproof
            || cli.public_only
            || cli.lazy_proofs
            || cli.olean_cache.is_some()
            || cli.policy.is_some()
            || cli.parse_threads.is_some()
            || cli.verify_builtins
            || cli.verify_cache_rate != 0
            || cli.session_budget_mib.is_some()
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
    if cli.project_dir.is_some() && !cli.lake_mode {
        return Err("--project-dir requires `lake` / `--lake` mode".to_string());
    }
    if cli.fresh && !cli.lake_mode {
        return Err("--fresh requires `lake` / `--lake` mode".to_string());
    }
    if cli.lake_mode && cli.input_file.is_some() {
        return Err("cannot combine `lake` mode with a positional NDJSON file".to_string());
    }
    if cli.lake_mode && cli.snapshot_in.is_some() {
        return Err("cannot combine `lake` mode with --snapshot-in".to_string());
    }
    if cli.max_request_mib.is_some() && !cli.serve_kproof {
        return Err("--max-request-mib requires --serve-kproof".to_string());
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
        if cli.olean_cache.is_some() {
            return Err("cannot combine --snapshot-in with --olean-cache".to_string());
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
        if !cli.help
            && !cli.version
            && !cli.lake_mode
            && cli.olean_modules.is_empty()
            && cli.snapshot_in.is_none()
        {
            return Err("--snapshot-out requires --olean, `lake`, or --snapshot-in".to_string());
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
            || cli.olean_cache.is_some()
            || cli.diff_receipt.is_some())
    {
        return Err(
            "--sandbox-strict forbids post-load filesystem writes/opens; cannot combine with --receipt-out, --timing-sidecar-out, --snapshot-out, --olean-cache, or --diff-receipt"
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
    if !cli.help
        && !cli.version
        && cli.lazy_proofs
        && !cli.lake_mode
        && cli.olean_modules.is_empty()
    {
        return Err("--lazy-proofs requires at least one --olean module".to_string());
    }
    if cli.olean_cache.is_some() {
        if cli.serve_kproof {
            return Err("cannot combine --olean-cache with --serve-kproof".to_string());
        }
        if cli.input_file.is_some() {
            return Err("cannot combine --olean-cache with a positional NDJSON file".to_string());
        }
        if !cli.help && !cli.lake_mode && cli.olean_modules.is_empty() {
            return Err(
                "--olean-cache requires at least one --olean module or `lake` mode".to_string(),
            );
        }
    }
    Ok(())
}

pub(crate) fn push_split_paths(roots: &mut Vec<PathBuf>, value: &std::ffi::OsStr) {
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
                for seg in s.split(';') {
                    if !seg.is_empty() {
                        roots.push(PathBuf::from(seg));
                    }
                }
            } else if !part.as_os_str().is_empty() {
                roots.push(part);
            }
        }
    }
}

pub(crate) fn build_search_path(cli_paths: &[String]) -> OleanSearchPath {
    let mut roots = Vec::new();
    for p in cli_paths {
        push_split_paths(&mut roots, std::ffi::OsStr::new(p));
    }
    if let Some(val) = env::var_os("LEAN_PATH") {
        push_split_paths(&mut roots, &val);
    }
    if let Some(val) = env::var_os("LEAN_INIT_LIB") {
        push_split_paths(&mut roots, &val);
    }
    let mut seen = std::collections::HashSet::new();
    roots.retain(|p| seen.insert(p.clone()));
    OleanSearchPath::new(roots)
}

pub(crate) fn effective_thread_count(requested: usize) -> usize {
    if requested == 0 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .clamp(1, MAX_CLI_THREADS)
    } else {
        requested.clamp(1, MAX_CLI_THREADS)
    }
}

pub(crate) fn effective_parse_thread_count(
    requested: Option<usize>,
    check_threads: usize,
) -> usize {
    match requested {
        None => check_threads.min(4).clamp(1, MAX_CLI_THREADS),
        Some(0) => check_threads.clamp(1, MAX_CLI_THREADS),
        Some(n) => n.clamp(1, MAX_CLI_THREADS),
    }
}
