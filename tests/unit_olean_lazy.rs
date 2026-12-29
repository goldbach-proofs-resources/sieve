#![forbid(unsafe_code)]

//! Unit, red-team, and real-corpus tests for M5 `#172` Gruszka-style lazy proof-block
//! materialization and immediate check-and-reclaim (`src/parse/olean_lazy.rs`).

use fast_lean_kernel::{
    arena::intern::GlobalArena,
    kernel::{
        decl::{
            check_arena_with_config, topo_sort_olean_arena, CheckConfig, StreamingOleanSession,
        },
        CheckPolicy,
    },
    parse::{
        olean_lazy::{
            load_closure_lazy_with_hook, load_closure_lazy_with_two_phase_hooks,
            partition_into_waves, plan_lazy_closure, LazyLoadOptions, LazyWaveStage,
        },
        olean_loader::{LoadOptions, OleanSearchPath},
        olean_private::load_module_closure_with_private,
    },
    types::{
        BinderInfo, ConstructorInfo, Decl, DefinitionSafety, InductiveInfo, KernelError,
        KernelOutcome, LevelId, LevelNode, NameId, RecursorInfo, RecursorRule, ReducibilityHints,
    },
};
use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
    sync::{
        atomic::{AtomicUsize, Ordering},
        mpsc,
    },
    time::Duration,
};

const BIN: &str = env!("CARGO_BIN_EXE_fast-lean-kernel");

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        loop {
            let p = env::temp_dir().join(format!(
                "flk-olean-lazy-{prefix}-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            match fs::create_dir(&p) {
                Ok(()) => return Self(p),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => panic!("failed to create temp dir {}: {e}", p.display()),
            }
        }
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

// Minimal Lean 4.36.0 `.olean` builder (zero unsafe, zero external deps).
const BASE_ADDR: u64 = 0x50000;

struct OleanBuilder(Vec<u8>, u64);

impl OleanBuilder {
    fn new() -> Self {
        Self::with_base(BASE_ADDR)
    }

    fn with_base(base_addr: u64) -> Self {
        let mut b = vec![0; 96];
        b[..6].copy_from_slice(b"olean\x02");
        b[7..13].copy_from_slice(b"4.36.0");
        b[40..80].fill(b'b');
        b[80..88].copy_from_slice(&base_addr.to_le_bytes());
        Self(b, base_addr)
    }

    fn at(&self) -> u64 {
        self.1 + self.0.len() as u64
    }

    fn ctor(&mut self, tag: u8, fields: &[u64], scalars: &[u8]) -> u64 {
        let at = self.at();
        let n = (8 + fields.len() * 8 + scalars.len()).next_multiple_of(8);
        self.0
            .extend([0, 0, 0, 0, n as u8, 0, fields.len() as u8, tag]);
        for &p in fields {
            self.0.extend(p.to_le_bytes());
        }
        self.0.extend(scalars);
        self.0.resize(self.0.len().next_multiple_of(8), 0);
        at
    }

    fn string(&mut self, s: &str) -> u64 {
        let at = self.at();
        self.0.extend([0, 0, 0, 0, 1, 0, 0, 249]);
        let n = s.len() as u64 + 1;
        for k in [n, n, s.chars().count() as u64] {
            self.0.extend(k.to_le_bytes());
        }
        self.0.extend(s.as_bytes());
        self.0.push(0);
        self.0.resize(self.0.len().next_multiple_of(8), 0);
        at
    }

    fn name(&mut self, segs: &[&str]) -> u64 {
        let mut p = 1;
        for seg in segs {
            let s = self.string(seg);
            p = self.ctor(1, &[p, s], &[0; 8]);
        }
        p
    }

    fn array(&mut self, fields: &[u64]) -> u64 {
        let p = self.at();
        let n = fields.len() as u64;
        self.0.extend([0, 0, 0, 0, 1, 0, 0, 246]);
        self.0.extend(n.to_le_bytes());
        self.0.extend(n.to_le_bytes());
        for &v in fields {
            self.0.extend(v.to_le_bytes());
        }
        p
    }

    /// Build a module with a base axiom + `num_theorems` theorems whose proof bodies contain
    /// deep proof-exclusive beta-redex chains `(fun (x : P) => ... x) h`, verifying that every
    /// proof-exclusive expression is materialized during the wave hook and reclaimed immediately.
    fn build_chain_module(
        imports: &[&str],
        ax_name: Option<&str>,
        prop_const: &str,
        thm_prefix: &str,
        num_theorems: usize,
        proof_depth: usize,
    ) -> Vec<u8> {
        let mut b = Self::new();
        let mut imp_items = Vec::new();
        for imp in imports {
            let n = b.name(&imp.split('.').collect::<Vec<_>>());
            imp_items.push(b.ctor(0, &[n], &[0, 1, 0]));
        }
        let imports_arr = b.array(&imp_items);
        let sort_prop = b.ctor(3, &[1], &[0; 8]); // Sort 0
        let bvar0 = b.ctor(0, &[1], &[0; 8]); // BVar 0
        let n_p = b.name(&prop_const.split('.').collect::<Vec<_>>());
        let e_p = b.ctor(4, &[n_p, 1], &[0; 8]); // Const prop_const []
        let n_x = b.name(&["x"]);
        let e_imp = b.ctor(7, &[n_x, e_p, e_p], &[0; 9]); // ForallE x : P => P

        let mut names_vec = Vec::new();
        let mut consts_vec = Vec::new();

        if let Some(ax) = ax_name {
            let n_ax = b.name(&ax.split('.').collect::<Vec<_>>());
            let common = b.ctor(0, &[n_ax, 1, sort_prop], &[]);
            let ax_val = b.ctor(0, &[common], &[0]);
            let wrap = b.ctor(0, &[ax_val], &[]);
            names_vec.push(n_ax);
            consts_vec.push(wrap);
        }

        for i in 0..num_theorems {
            let n_thm = b.name(&[thm_prefix, &format!("thm_{i}")]);
            // Construct a wave-unique proof-exclusive beta chain of distinct binder arity so
            // alpha-equivalence hash-consing cannot collapse distinct waves' proof terms.
            let mut body = bvar0;
            let unique_depth = proof_depth + i;
            for d in 0..unique_depth {
                let n_y = b.name(&[&format!("{thm_prefix}_y_{i}_{d}")]);
                let mut inner_lam = bvar0;
                // Wrap with a nested identity lambda of depth (1 + (d % 3)) to make subterms unique.
                let extra = 1 + ((proof_depth + d) % 4);
                for k in 0..extra {
                    let n_z = b.name(&[&format!("z_{k}")]);
                    let lam_z = b.ctor(6, &[n_z, e_p, bvar0], &[0; 9]);
                    inner_lam = b.ctor(5, &[lam_z, inner_lam], &[0; 8]);
                }
                let lam = b.ctor(6, &[n_y, e_p, inner_lam], &[0; 9]);
                body = b.ctor(5, &[lam, body], &[0; 8]); // App lam body
            }
            let proof = b.ctor(6, &[n_x, e_p, body], &[0; 9]);
            let common = b.ctor(0, &[n_thm, 1, e_imp], &[]);
            let all_list = b.ctor(1, &[n_thm, 1], &[]);
            let thm_val = b.ctor(0, &[common, proof, all_list], &[]);
            let wrap = b.ctor(2, &[thm_val], &[]); // ConstantInfo.thmInfo
            names_vec.push(n_thm);
            consts_vec.push(wrap);
        }

        let names = b.array(&names_vec);
        let constants = b.array(&consts_vec);
        let empty = b.array(&[]);
        let root = b.ctor(0, &[imports_arr, names, constants, empty, empty], &[1]);
        b.0[88..96].copy_from_slice(&root.to_le_bytes());
        b.0
    }

    fn finish(mut self, imports: &[&str], entries: &[(u64, u64)]) -> Vec<u8> {
        let mut imp_items = Vec::new();
        for imp in imports {
            let n = self.name(&imp.split('.').collect::<Vec<_>>());
            imp_items.push(self.ctor(0, &[n], &[0, 1, 0]));
        }
        let imports_arr = self.array(&imp_items);
        let names_vec: Vec<u64> = entries.iter().map(|&(n, _)| n).collect();
        let consts_vec: Vec<u64> = entries.iter().map(|&(_, c)| c).collect();
        let names = self.array(&names_vec);
        let constants = self.array(&consts_vec);
        let empty = self.array(&[]);
        let root = self.ctor(0, &[imports_arr, names, constants, empty, empty], &[1]);
        self.0[88..96].copy_from_slice(&root.to_le_bytes());
        self.0
    }

    fn axiom_entry(&mut self, name_segs: &[&str], ty: u64, is_unsafe: bool) -> (u64, u64) {
        let n = self.name(name_segs);
        let common = self.ctor(0, &[n, 1, ty], &[]);
        let ax_val = self.ctor(0, &[common], &[u8::from(is_unsafe)]);
        let wrap = self.ctor(0, &[ax_val], &[]);
        (n, wrap)
    }

    fn safe_abbrev_def_entry(&mut self, name_segs: &[&str], ty: u64, val: u64) -> (u64, u64) {
        let n = self.name(name_segs);
        let common = self.ctor(0, &[n, 1, ty], &[]);
        let all_list = self.ctor(1, &[n, 1], &[]);
        // hints = 3 (ReducibilityHints.abbrev), safety = 1 (DefinitionSafety.safe)
        let def_val = self.ctor(0, &[common, val, 3, all_list], &[1]);
        let wrap = self.ctor(1, &[def_val], &[]);
        (n, wrap)
    }

    fn theorem_entry(&mut self, name_segs: &[&str], ty: u64, val: u64) -> (u64, u64) {
        let n = self.name(name_segs);
        let common = self.ctor(0, &[n, 1, ty], &[]);
        let all_list = self.ctor(1, &[n, 1], &[]);
        let thm_val = self.ctor(0, &[common, val, all_list], &[]);
        let wrap = self.ctor(2, &[thm_val], &[]);
        (n, wrap)
    }
}

fn write_mod_ext(root: &Path, mod_name: &str, ext: &str, bytes: &[u8]) {
    let mut p = root.to_path_buf();
    for seg in mod_name.split('.') {
        p.push(seg);
    }
    p.set_extension(ext);
    fs::create_dir_all(p.parent().unwrap()).unwrap();
    fs::write(p, bytes).unwrap();
}

fn write_mod(root: &Path, mod_name: &str, bytes: &[u8]) {
    write_mod_ext(root, mod_name, "olean", bytes);
}

#[test]
fn lazy_plan_preserves_topological_order_and_wave_partition_bounds() {
    let dir = TempDir::new("plan-waves");
    let lib = dir.path();
    write_mod(
        lib,
        "A",
        &OleanBuilder::build_chain_module(&[], Some("BaseP"), "BaseP", "A", 4, 5),
    );
    write_mod(
        lib,
        "B",
        &OleanBuilder::build_chain_module(&["A"], None, "BaseP", "B", 6, 8),
    );
    write_mod(
        lib,
        "C",
        &OleanBuilder::build_chain_module(&["B"], None, "BaseP", "C", 6, 8),
    );

    let search = OleanSearchPath::new(vec![lib.to_path_buf()]);
    let opts = LazyLoadOptions {
        base: LoadOptions::default(),
        wave_budget_bytes: 1, // force 1 module per wave
        include_private: true,
        prefetch_next_wave: false,
    };
    let plan = plan_lazy_closure(&search, &["C"], &opts, 2).expect("plan succeeds");
    let names: Vec<&str> = plan.load_order.iter().map(|m| m.name.as_str()).collect();
    assert_eq!(names, vec!["A", "B", "C"]);

    let waves = partition_into_waves(&plan.load_order, 1);
    assert_eq!(waves.len(), 3);
    assert_eq!(waves[0], 0..1);
    assert_eq!(waves[1], 1..2);
    assert_eq!(waves[2], 2..3);
}

#[test]
fn lazy_wave_materializes_full_proofs_for_hook_then_reclaims_all_proof_exclusive_exprs() {
    let dir = TempDir::new("materialize-reclaim");
    let lib = dir.path();
    write_mod(
        lib,
        "M0",
        &OleanBuilder::build_chain_module(&[], Some("BaseP"), "BaseP", "M0", 8, 10),
    );
    write_mod(
        lib,
        "M1",
        &OleanBuilder::build_chain_module(&["M0"], None, "BaseP", "M1", 8, 22),
    );
    write_mod(
        lib,
        "M2",
        &OleanBuilder::build_chain_module(&["M1"], None, "BaseP", "M2", 8, 34),
    );

    let search = OleanSearchPath::new(vec![lib.to_path_buf()]);
    let opts = LazyLoadOptions {
        base: LoadOptions::default(),
        wave_budget_bytes: 1, // 3 distinct waves
        include_private: true,
        prefetch_next_wave: false,
    };

    // Compare eager baseline expression count vs lazy streaming check-and-reclaim.
    let (eager_arena, _) =
        load_module_closure_with_private(&search, &["M2"], LoadOptions::default(), 2)
            .expect("eager load");

    let mut seen_waves = 0usize;
    let mut total_hook_theorems = 0usize;
    let (mut lazy_arena, summary) =
        load_closure_lazy_with_hook(&search, &["M2"], &opts, 2, |arena, ctx| {
            seen_waves += 1;
            assert_eq!(ctx.materialized_theorem_slots.len(), 8);
            // Every materialized theorem in this wave MUST be a full Decl::Theorem during hook!
            for &slot in ctx.materialized_theorem_slots {
                assert!(
                    matches!(arena.decls[slot], Decl::Theorem { .. }),
                    "slot {slot} must be materialized Decl::Theorem during verification hook"
                );
            }
            // Full kernel verification of the wave (including every materialized proof term!)
            // MUST succeed cleanly!
            let (outcome, _) = check_arena_with_config(
                arena,
                CheckConfig {
                    num_threads: 2,
                    policy: CheckPolicy::OleanLibrary,
                    ..CheckConfig::default()
                },
            );
            assert!(
                matches!(outcome, KernelOutcome::Accepted),
                "wave {} failed kernel verification: {outcome:?}",
                ctx.wave_index
            );
            total_hook_theorems += ctx.materialized_theorem_slots.len();
            Ok(())
        })
        .expect("lazy load + wave verification");

    assert_eq!(seen_waves, 3);
    assert_eq!(total_hook_theorems, 24);
    assert_eq!(summary.waves, 3);
    assert_eq!(summary.theorems_verified_and_stripped, 24);
    assert_eq!(lazy_arena.num_decls(), eager_arena.num_decls());

    // After reclamation, zero Decl::Theorem proof bodies remain in persistent arena.
    assert!(
        lazy_arena
            .decls
            .iter()
            .all(|d| !matches!(d, Decl::Theorem { .. })),
        "all verified theorems must be demoted to proof-stripped stubs after wave rollback"
    );

    // Massive proof-exclusive expression reclamation: retained << eager, and peak << eager!
    assert!(
        summary.total_exprs_reclaimed > 0,
        "expected proof-exclusive expressions to be reclaimed"
    );
    assert!(
        summary.retained_expr_nodes * 5 < eager_arena.num_exprs(),
        "expected >80% expression retention reduction: retained={} vs eager={}",
        summary.retained_expr_nodes,
        eager_arena.num_exprs()
    );
    assert!(
        summary.peak_expr_nodes < eager_arena.num_exprs(),
        "expected wave peak exprs ({}) < eager total ({})",
        summary.peak_expr_nodes,
        eager_arena.num_exprs()
    );

    // Persistent stripped arena itself must remain 100% valid & checkable!
    topo_sort_olean_arena(&mut lazy_arena).expect("topo sort stripped arena");
    let (final_outcome, _) = check_arena_with_config(
        &lazy_arena,
        CheckConfig {
            num_threads: 2,
            policy: CheckPolicy::OleanLibrary,
            ..CheckConfig::default()
        },
    );
    assert!(
        matches!(final_outcome, KernelOutcome::Accepted),
        "stripped persistent arena check failed: {final_outcome:?}"
    );
}

#[test]
fn lazy_hook_error_propagates_and_still_rolls_back_cleanly() {
    let dir = TempDir::new("hook-error");
    let lib = dir.path();
    write_mod(
        lib,
        "BadWave",
        &OleanBuilder::build_chain_module(&[], Some("BaseP"), "BaseP", "BW", 3, 6),
    );
    let search = OleanSearchPath::new(vec![lib.to_path_buf()]);
    let err = load_closure_lazy_with_hook(
        &search,
        &["BadWave"],
        &LazyLoadOptions::default(),
        1,
        |_arena, _ctx| {
            Err(fast_lean_kernel::types::KernelError::new(
                "TEST_FAIL",
                "injected",
            ))
        },
    )
    .expect_err("hook error must abort lazy load");
    assert_eq!(err.code, "TEST_FAIL");
}

#[test]
fn streaming_session_multi_wave_valid_proofs_and_out_of_order_decls_accepted() {
    let dir = TempDir::new("stream-valid");
    let lib = dir.path();

    // Wave 0: base axiom + proof chain theorems.
    write_mod(
        lib,
        "W0",
        &OleanBuilder::build_chain_module(&[], Some("BaseP"), "BaseP", "W0", 4, 8),
    );

    // Wave 1: deliberately emit `W1.uses_helper` BEFORE `W1.helper` (simulating Lean 4 SMap
    // hash-bucket order!) so per-wave topological sorting MUST order them before verification.
    let w1_bytes = {
        let mut b = OleanBuilder::new();
        let bvar0 = b.ctor(0, &[1], &[0; 8]);
        let n_p = b.name(&["BaseP"]);
        let e_p = b.ctor(4, &[n_p, 1], &[0; 8]);
        let n_x = b.name(&["x"]);
        let e_imp = b.ctor(7, &[n_x, e_p, e_p], &[0; 9]);

        let n_helper = b.name(&["W1", "helper"]);
        let e_helper = b.ctor(4, &[n_helper, 1], &[0; 8]);
        let app_helper_x = b.ctor(5, &[e_helper, bvar0], &[0; 8]);
        let proof_uses = b.ctor(6, &[n_x, e_p, app_helper_x], &[0; 9]);
        let proof_helper = b.ctor(6, &[n_x, e_p, bvar0], &[0; 9]);

        let e_uses = b.theorem_entry(&["W1", "uses_helper"], e_imp, proof_uses);
        let e_hlp = b.theorem_entry(&["W1", "helper"], e_imp, proof_helper);
        b.finish(&["W0"], &[e_uses, e_hlp])
    };
    write_mod(lib, "W1", &w1_bytes);

    // Wave 2: depends on W1.
    write_mod(
        lib,
        "W2",
        &OleanBuilder::build_chain_module(&["W1"], None, "BaseP", "W2", 4, 14),
    );

    let search = OleanSearchPath::new(vec![lib.to_path_buf()]);
    let opts = LazyLoadOptions {
        base: LoadOptions::default(),
        wave_budget_bytes: 1, // force 3 separate waves
        include_private: true,
        prefetch_next_wave: false,
    };

    let mut session = StreamingOleanSession::new(CheckConfig {
        num_threads: 2,
        policy: CheckPolicy::OleanLibrary,
        ..CheckConfig::default()
    });
    let (arena, summary) = load_closure_lazy_with_hook(&search, &["W2"], &opts, 2, |a, ctx| {
        let outcome = session.verify_wave(a, ctx.wave_decl_start, ctx.materialized_theorem_slots);
        assert!(
            matches!(outcome, KernelOutcome::Accepted),
            "wave {} rejected: {outcome:?}",
            ctx.wave_index
        );
        Ok(())
    })
    .expect("multi-wave streaming verification must succeed");

    assert_eq!(summary.waves, 3);
    assert_eq!(session.waves_verified(), 3);
    assert_eq!(session.verified_decl_len(), arena.num_decls());
    assert_eq!(session.stats().total_decls, arena.num_decls());
    assert_eq!(session.stats().safe_checked, arena.num_decls());
    assert_eq!(summary.theorems_verified_and_stripped, 10);
    assert!(summary.total_exprs_reclaimed > 0);
    assert!(arena
        .decls
        .iter()
        .all(|d| !matches!(d, Decl::Theorem { .. })));
}

#[test]
fn streaming_session_rejects_ill_typed_theorem_proof_in_wave_k() {
    let dir = TempDir::new("stream-bad-proof");
    let lib = dir.path();

    // Wave 0: valid base axiom + valid theorems.
    write_mod(
        lib,
        "Good0",
        &OleanBuilder::build_chain_module(&[], Some("BaseP"), "BaseP", "Good0", 2, 5),
    );

    // Wave 1: theorem has a WELL-TYPED Prop signature `(x : BaseP) -> BaseP`,
    // but an ILL-TYPED proof body `fun (x : BaseP) => Sort 0` (Sort 0 : Type 0 != BaseP)!
    let bad1_bytes = {
        let mut b = OleanBuilder::new();
        let sort_prop = b.ctor(3, &[1], &[0; 8]);
        let n_p = b.name(&["BaseP"]);
        let e_p = b.ctor(4, &[n_p, 1], &[0; 8]);
        let n_x = b.name(&["x"]);
        let e_imp = b.ctor(7, &[n_x, e_p, e_p], &[0; 9]);
        let bad_proof = b.ctor(6, &[n_x, e_p, sort_prop], &[0; 9]);
        let e_bad = b.theorem_entry(&["Bad1", "ill_typed_thm"], e_imp, bad_proof);
        b.finish(&["Good0"], &[e_bad])
    };
    write_mod(lib, "Bad1", &bad1_bytes);

    // Wave 2: valid downstream module (MUST NOT be reached after Wave 1 aborts!).
    write_mod(
        lib,
        "After2",
        &OleanBuilder::build_chain_module(&["Bad1"], None, "BaseP", "After2", 2, 5),
    );

    let search = OleanSearchPath::new(vec![lib.to_path_buf()]);
    let opts = LazyLoadOptions {
        base: LoadOptions::default(),
        wave_budget_bytes: 1, // 3 distinct waves
        include_private: true,
        prefetch_next_wave: false,
    };

    // Baseline check: explicitly stripping with a no-op hook (unverified!) WOULD accept the
    // well-typed stub alone, proving only Phase-C streaming verification catches the bogus proof body!
    let (stripped_only, _) =
        load_closure_lazy_with_hook(&search, &["After2"], &opts, 2, |_arena, _ctx| Ok(()))
            .expect("unverified stripped load");
    let (stripped_outcome, _) = check_arena_with_config(
        &stripped_only,
        CheckConfig {
            num_threads: 2,
            policy: CheckPolicy::OleanLibrary,
            ..CheckConfig::default()
        },
    );
    assert!(matches!(stripped_outcome, KernelOutcome::Accepted));

    // Streaming verification MUST reject Wave 1 and short-circuit BEFORE Wave 2 runs!
    let mut session = StreamingOleanSession::new(CheckConfig {
        num_threads: 2,
        policy: CheckPolicy::OleanLibrary,
        ..CheckConfig::default()
    });
    let mut waves_seen = Vec::new();
    let mut captured_outcome = None;
    let res = load_closure_lazy_with_hook(&search, &["After2"], &opts, 2, |a, ctx| {
        waves_seen.push(ctx.wave_index);
        let outcome = session.verify_wave(a, ctx.wave_decl_start, ctx.materialized_theorem_slots);
        if !matches!(outcome, KernelOutcome::Accepted) {
            captured_outcome = Some(outcome);
            return Err(KernelError::new("WAVE_REJECTED", "ill-typed proof"));
        }
        Ok(())
    });
    assert!(res.is_err(), "ill-typed wave theorem must abort lazy load");
    assert_eq!(waves_seen, vec![0, 1], "must short-circuit before wave 2");
    assert!(
        matches!(captured_outcome, Some(KernelOutcome::Rejected(_))),
        "expected Rejected outcome, got {captured_outcome:?}"
    );
    assert_eq!(session.waves_verified(), 1);

    // End-to-end CLI `--lazy-proofs` MUST also exit with code 1 (REJECTED)!
    let output = Command::new(BIN)
        .args([
            "--olean",
            "After2",
            "--lean-path",
            lib.to_str().unwrap(),
            "--lazy-proofs",
            "--wave-budget-mib",
            "1",
            "--threads",
            "2",
            "--json",
        ])
        .output()
        .expect("run fast-lean-kernel");
    assert_eq!(
        output.status.code(),
        Some(1),
        "CLI must exit 1 on ill-typed proof; stdout={} stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("REJECTED"), "stderr={stderr}");
    assert!(stdout.contains("\"ok\": false"), "stdout={stdout}");
    assert!(
        stdout.contains("\"outcome\": \"rejected\""),
        "stdout={stdout}"
    );
}

#[test]
fn streaming_session_rollback_expr_id_reuse_isolates_session_cache() {
    // Helper that builds Wave 0 with an ephemeral closed expression `e_ephem = idP P` strictly
    // above `proof_ckpt`, verifies Wave 0 (populating `MonotonicSessionCache`), demotes the
    // theorem and rolls back `proof_ckpt`, then reuses the EXACT SAME `ExprId` slot for `idP Q`!
    let setup_wave0_and_rollback = || {
        let mut arena = GlobalArena::new();
        let prop = arena.intern_sort(LevelId::ZERO);
        let b0 = arena.intern_bvar(0);
        let n_p = arena.intern_name_str(NameId::ANONYMOUS, "P");
        let n_q = arena.intern_name_str(NameId::ANONYMOUS, "Q");
        let n_id = arena.intern_name_str(NameId::ANONYMOUS, "idP");
        let n_t0 = arena.intern_name_str(NameId::ANONYMOUS, "t0");
        let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
        let n_y = arena.intern_name_str(NameId::ANONYMOUS, "y");

        let e_p = arena.intern_const(n_p, &[]);
        let e_q = arena.intern_const(n_q, &[]);
        let e_id = arena.intern_const(n_id, &[]);
        let e_prop_to_prop = arena.intern_forall(n_x, prop, prop, BinderInfo::Default);
        let e_id_val = arena.intern_lam(n_x, prop, b0, BinderInfo::Default);
        let e_p_to_p = arena.intern_forall(n_x, e_p, e_p, BinderInfo::Default);

        arena.push_decl(Decl::Axiom {
            name: n_p,
            level_params: Box::default(),
            ty: prop,
            is_unsafe: false,
        });
        arena.push_decl(Decl::Axiom {
            name: n_q,
            level_params: Box::default(),
            ty: prop,
            is_unsafe: false,
        });
        arena.push_decl(Decl::Definition {
            name: n_id,
            level_params: Box::default(),
            ty: e_prop_to_prop,
            val: e_id_val,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: vec![n_id].into(),
        });
        let stub_t0 = Decl::Axiom {
            name: n_t0,
            level_params: Box::default(),
            ty: e_p_to_p,
            is_unsafe: false,
        };
        let t0_slot = arena.push_decl(stub_t0.clone()).0 as usize;

        // Checkpoint BEFORE materializing Wave 0 theorem proof expressions!
        let proof_ckpt = arena.checkpoint();

        // Ephemeral closed expression `idP P` allocated strictly at `ExprId(proof_ckpt.exprs_len)`.
        let e_ephem_id_p = arena.intern_app(e_id, e_p);
        assert_eq!(e_ephem_id_p.0 as usize, proof_ckpt.exprs_len());
        // Proof: `fun (x : P) => (fun (y : idP P) => y) x`.
        // Checking this triggers `whnf(e_ephem_id_p) = P` and `defeq(P, e_ephem_id_p) = true`,
        // inserting `e_ephem_id_p` into `MonotonicSessionCache`!
        let inner_lam = arena.intern_lam(n_y, e_ephem_id_p, b0, BinderInfo::Default);
        let inner_app = arena.intern_app(inner_lam, b0);
        let proof_t0 = arena.intern_lam(n_x, e_p, inner_app, BinderInfo::Default);
        arena.decls[t0_slot] = Decl::Theorem {
            name: n_t0,
            level_params: Box::default(),
            ty: e_p_to_p,
            val: proof_t0,
            all: vec![n_t0].into(),
        };

        let mut session = StreamingOleanSession::new(CheckConfig {
            num_threads: 2,
            policy: CheckPolicy::OleanLibrary,
            cache_shard_limit: 4096,
            verify_cache_rate: 0,
            session_budget_mib: 0,
        });
        let w0_out = session.verify_wave(&arena, 0, &[t0_slot]);
        assert!(
            matches!(w0_out, KernelOutcome::Accepted),
            "wave 0 must be accepted: {w0_out:?}"
        );

        // Phase D: Demote `t0` back to stub and roll back `proof_ckpt`.
        arena.decls[t0_slot] = stub_t0;
        arena.rollback(proof_ckpt);

        // Wave 1: Intern `idP Q` — MUST reuse the EXACT SAME `ExprId` slot `e_ephem_id_p`!
        let e_reused_id_q = arena.intern_app(e_id, e_q);
        assert_eq!(
            e_reused_id_q, e_ephem_id_p,
            "wave 1 expression must reuse the rolled-back ExprId slot"
        );

        (arena, session, e_p, e_q, e_reused_id_q, b0, n_x)
    };

    // Sub-test A (Soundness): Bogus theorem claims `(x : P) -> idP Q := fun x => x`.
    // If Wave 0's stale cache entry `whnf(ExprId(K)) = P` or `defeq(P, ExprId(K)) = true`
    // leaked across rollback, this unsound theorem would be FALSELY ACCEPTED!
    {
        let (mut arena, mut session, e_p, _e_q, e_reused_id_q, b0, n_x) =
            setup_wave0_and_rollback();
        let wave1_start = arena.num_decls();
        let n_bogus = arena.intern_name_str(NameId::ANONYMOUS, "bogus_p_to_id_q");
        let ty_bogus = arena.intern_forall(n_x, e_p, e_reused_id_q, BinderInfo::Default);
        let val_bogus = arena.intern_lam(n_x, e_p, b0, BinderInfo::Default);
        let slot = arena
            .push_decl(Decl::Theorem {
                name: n_bogus,
                level_params: Box::default(),
                ty: ty_bogus,
                val: val_bogus,
                all: vec![n_bogus].into(),
            })
            .0 as usize;
        let out = session.verify_wave(&arena, wave1_start, &[slot]);
        assert!(
            matches!(out, KernelOutcome::Rejected(_)),
            "stale cache entry must NEVER cause bogus theorem to be accepted: {out:?}"
        );
    }

    // Sub-test B (Completeness): Valid theorem proves `(x : Q) -> idP Q := fun x => x`.
    // If Wave 0's stale cache entry `whnf(ExprId(K)) = P` leaked, this valid theorem would fail!
    {
        let (mut arena, mut session, _e_p, e_q, e_reused_id_q, b0, n_x) =
            setup_wave0_and_rollback();
        let wave1_start = arena.num_decls();
        let n_good = arena.intern_name_str(NameId::ANONYMOUS, "good_q_to_id_q");
        let ty_good = arena.intern_forall(n_x, e_q, e_reused_id_q, BinderInfo::Default);
        let val_good = arena.intern_lam(n_x, e_q, b0, BinderInfo::Default);
        let slot = arena
            .push_decl(Decl::Theorem {
                name: n_good,
                level_params: Box::default(),
                ty: ty_good,
                val: val_good,
                all: vec![n_good].into(),
            })
            .0 as usize;
        let out = session.verify_wave(&arena, wave1_start, &[slot]);
        assert!(
            matches!(out, KernelOutcome::Accepted),
            "valid wave 1 theorem using reused ExprId must be accepted: {out:?}"
        );
    }
}

#[test]
fn streaming_session_cross_wave_def_unfolding_in_later_wave_theorem() {
    let dir = TempDir::new("cross-wave-def");
    let lib = dir.path();

    // Wave 0 (`DefMod`): `axiom BaseP : Prop`, `axiom hBaseP : BaseP`, `axiom OtherP : Prop`,
    // `def aliasP : Prop := BaseP`, and a wave-0 theorem `t0 : aliasP := hBaseP` (stripped after wave 0).
    let def_mod = {
        let mut b = OleanBuilder::new();
        let sort_prop = b.ctor(3, &[1], &[0; 8]);
        let n_p = b.name(&["BaseP"]);
        let e_p = b.ctor(4, &[n_p, 1], &[0; 8]);
        let n_hp = b.name(&["hBaseP"]);
        let e_hp = b.ctor(4, &[n_hp, 1], &[0; 8]);
        let n_alias = b.name(&["DefMod", "aliasP"]);
        let e_alias = b.ctor(4, &[n_alias, 1], &[0; 8]);

        let a_p = b.axiom_entry(&["BaseP"], sort_prop, false);
        let a_other = b.axiom_entry(&["OtherP"], sort_prop, false);
        let a_hp = b.axiom_entry(&["hBaseP"], e_p, false);
        let d_alias = b.safe_abbrev_def_entry(&["DefMod", "aliasP"], sort_prop, e_p);
        let t0 = b.theorem_entry(&["DefMod", "t0"], e_alias, e_hp);
        b.finish(&[], &[a_p, a_other, a_hp, d_alias, t0])
    };
    write_mod(lib, "DefMod", &def_mod);

    // Wave 1 (`UseMod`): unfolds `DefMod.aliasP` (from Wave 0!) to check `use_alias : DefMod.aliasP := hBaseP`.
    let use_mod = {
        let mut b = OleanBuilder::new();
        let n_hp = b.name(&["hBaseP"]);
        let e_hp = b.ctor(4, &[n_hp, 1], &[0; 8]);
        let n_alias = b.name(&["DefMod", "aliasP"]);
        let e_alias = b.ctor(4, &[n_alias, 1], &[0; 8]);
        let t1 = b.theorem_entry(&["UseMod", "use_alias"], e_alias, e_hp);
        b.finish(&["DefMod"], &[t1])
    };
    write_mod(lib, "UseMod", &use_mod);

    let search = OleanSearchPath::new(vec![lib.to_path_buf()]);
    let opts = LazyLoadOptions {
        base: LoadOptions::default(),
        wave_budget_bytes: 1, // force DefMod in Wave 0 and UseMod in Wave 1
        include_private: true,
        prefetch_next_wave: false,
    };

    let mut session = StreamingOleanSession::new(CheckConfig {
        num_threads: 2,
        policy: CheckPolicy::OleanLibrary,
        ..CheckConfig::default()
    });
    let (_arena, summary) =
        load_closure_lazy_with_hook(&search, &["UseMod"], &opts, 2, |a, ctx| {
            let outcome =
                session.verify_wave(a, ctx.wave_decl_start, ctx.materialized_theorem_slots);
            assert!(
                matches!(outcome, KernelOutcome::Accepted),
                "cross-wave def unfolding wave {} failed: {outcome:?}",
                ctx.wave_index
            );
            Ok(())
        })
        .expect("cross-wave def unfolding must succeed");

    assert_eq!(summary.waves, 2);
    assert_eq!(session.waves_verified(), 2);
    assert_eq!(summary.theorems_verified_and_stripped, 2);
}

#[test]
fn cli_lazy_proofs_e2e_stats_json_axioms_and_flag_validation() {
    let dir = TempDir::new("cli-e2e-lazy");
    let lib = dir.path();

    // Multi-wave valid modules for stats & JSON check.
    write_mod(
        lib,
        "L0",
        &OleanBuilder::build_chain_module(&[], Some("BaseP"), "BaseP", "L0", 4, 8),
    );
    write_mod(
        lib,
        "L1",
        &OleanBuilder::build_chain_module(&["L0"], None, "BaseP", "L1", 4, 14),
    );

    let ok_out = Command::new(BIN)
        .args([
            "--olean",
            "L1",
            "--lean-path",
            lib.to_str().unwrap(),
            "--lazy-proofs",
            "--wave-budget-mib",
            "1",
            "--threads",
            "2",
            "--stats",
            "--json",
        ])
        .output()
        .expect("run fast-lean-kernel --lazy-proofs");
    assert_eq!(
        ok_out.status.code(),
        Some(0),
        "stdout={} stderr={}",
        String::from_utf8_lossy(&ok_out.stdout),
        String::from_utf8_lossy(&ok_out.stderr),
    );
    let stdout = String::from_utf8_lossy(&ok_out.stdout);
    let stderr = String::from_utf8_lossy(&ok_out.stderr);
    for needle in [
        "waves=",
        "reclaimed_exprs=",
        "retained_exprs=",
        "peak_exprs=",
        "peak_rss_mib=",
    ] {
        assert!(stderr.contains(needle), "stderr missing {needle}: {stderr}");
    }
    for needle in [
        "\"ok\": true",
        "\"lazy_proofs\": true",
        "\"wave_budget_mib\": 1",
        "\"waves\":",
        "\"reclaimed_exprs\":",
        "\"retained_exprs\":",
        "\"peak_exprs\":",
        "\"peak_rss_mib\":",
    ] {
        assert!(stdout.contains(needle), "stdout missing {needle}: {stdout}");
    }

    // Axiom audit soundness under `--lazy-proofs`:
    // Demoted verified theorems MUST NOT be flagged as axioms, AND axioms used ONLY inside
    // stripped theorem proof bodies (like `sorryAx`) MUST still be detected!
    let ax_mod = {
        let mut b = OleanBuilder::new();
        let sort_prop = b.ctor(3, &[1], &[0; 8]);
        let bvar0 = b.ctor(0, &[1], &[0; 8]);
        let n_p = b.name(&["AxP"]);
        let e_p = b.ctor(4, &[n_p, 1], &[0; 8]);
        let n_x = b.name(&["x"]);
        let e_imp = b.ctor(7, &[n_x, e_p, e_p], &[0; 9]);
        let e_sorry_ty = b.ctor(7, &[n_x, sort_prop, bvar0], &[0; 9]); // (p : Prop) -> p
        let n_sorry = b.name(&["sorryAx"]);
        let e_sorry = b.ctor(4, &[n_sorry, 1], &[0; 8]);

        let a_p = b.axiom_entry(&["AxP"], sort_prop, false);
        let a_sorry = b.axiom_entry(&["sorryAx"], e_sorry_ty, false);
        let clean_proof = b.ctor(6, &[n_x, e_p, bvar0], &[0; 9]);
        let t_clean = b.theorem_entry(&["AxMod", "clean_thm"], e_imp, clean_proof);
        let sorry_proof = b.ctor(5, &[e_sorry, e_p], &[0; 8]); // sorryAx AxP
        let t_sorry = b.theorem_entry(&["AxMod", "sorry_thm"], e_p, sorry_proof);
        b.finish(&[], &[a_p, a_sorry, t_clean, t_sorry])
    };
    write_mod(lib, "AxMod", &ax_mod);

    // 1. `--check-axioms-of AxMod.clean_thm --allowed-axioms AxP`: MUST ACCEPT (exit 0)
    //    and report ONLY `["AxP"]` (NOT `AxMod.clean_thm`!).
    let clean_ax = Command::new(BIN)
        .args([
            "--olean",
            "AxMod",
            "--lean-path",
            lib.to_str().unwrap(),
            "--lazy-proofs",
            "--check-axioms-of",
            "AxMod.clean_thm",
            "--allowed-axioms",
            "AxP",
            "--json",
        ])
        .output()
        .expect("run clean axiom audit");
    assert_eq!(
        clean_ax.status.code(),
        Some(0),
        "clean_thm must pass axiom audit; stdout={} stderr={}",
        String::from_utf8_lossy(&clean_ax.stdout),
        String::from_utf8_lossy(&clean_ax.stderr),
    );
    let clean_stdout = String::from_utf8_lossy(&clean_ax.stdout);
    assert!(
        clean_stdout.contains("\"used_axioms\": [\"AxP\"]"),
        "clean_stdout={clean_stdout}"
    );

    // 2. `--check-axioms-of AxMod.sorry_thm --allowed-axioms AxP`: MUST REJECT (exit 1)
    //    because `sorryAx` was used inside `sorry_thm`'s proof body before stripping!
    let sorry_ax = Command::new(BIN)
        .args([
            "--olean",
            "AxMod",
            "--lean-path",
            lib.to_str().unwrap(),
            "--lazy-proofs",
            "--check-axioms-of",
            "AxMod.sorry_thm",
            "--allowed-axioms",
            "AxP",
            "--json",
        ])
        .output()
        .expect("run sorry axiom audit");
    assert_eq!(
        sorry_ax.status.code(),
        Some(1),
        "sorry_thm must fail axiom audit even after proof stripping; stdout={} stderr={}",
        String::from_utf8_lossy(&sorry_ax.stdout),
        String::from_utf8_lossy(&sorry_ax.stderr),
    );
    let sorry_stdout = String::from_utf8_lossy(&sorry_ax.stdout);
    assert!(
        sorry_stdout.contains("\"disallowed_axioms\": [\"sorryAx\"]"),
        "sorry_stdout={sorry_stdout}"
    );

    // 3. Whole-closure `--allowed-axioms AxP`: MUST REJECT `sorryAx` and NOT list verified theorems.
    let whole_ax = Command::new(BIN)
        .args([
            "--olean",
            "AxMod",
            "--lean-path",
            lib.to_str().unwrap(),
            "--lazy-proofs",
            "--allowed-axioms",
            "AxP",
            "--json",
        ])
        .output()
        .expect("run whole-closure axiom audit");
    assert_eq!(whole_ax.status.code(), Some(1));
    let whole_stdout = String::from_utf8_lossy(&whole_ax.stdout);
    assert!(
        whole_stdout.contains("\"disallowed_axioms\": [\"sorryAx\"]"),
        "whole_stdout={whole_stdout}"
    );
    assert!(
        whole_stdout.contains("\"used_axioms\": [\"AxP\", \"sorryAx\"]")
            && !whole_stdout.contains("clean_thm"),
        "demoted theorems must never be reported as axioms: {whole_stdout}"
    );
    assert!(
        whole_stdout.contains("\"sorry_declarations\": [\"AxMod.sorry_thm\"]"),
        "--lazy-proofs --json must populate sorry_declarations: {whole_stdout}"
    );

    // 4. Incompatible CLI flags return exit code 2.
    for bad_args in [
        vec!["--olean", "L0", "--lazy-proofs", "--public-only"],
        vec!["--olean", "L0", "--wave-budget-mib", "16"],
        vec!["--olean", "L0", "--lazy-proofs", "--wave-budget-mib", "0"],
    ] {
        let out = Command::new(BIN)
            .args(&bad_args)
            .output()
            .expect("run invalid cli args");
        assert_eq!(
            out.status.code(),
            Some(2),
            "expected exit 2 for {bad_args:?}, got {:?}",
            out.status.code()
        );
    }
}

#[test]
fn two_phase_streaming_preserves_durable_session_cache_across_waves() {
    let mut arena = GlobalArena::new();
    let prop = arena.intern_sort(LevelId::ZERO);
    let b0 = arena.intern_bvar(0);
    let n_p = arena.intern_name_str(NameId::ANONYMOUS, "P");
    let n_id = arena.intern_name_str(NameId::ANONYMOUS, "idP");
    let n_d0 = arena.intern_name_str(NameId::ANONYMOUS, "d0");
    let n_t0 = arena.intern_name_str(NameId::ANONYMOUS, "t0");
    let n_d1 = arena.intern_name_str(NameId::ANONYMOUS, "d1");
    let n_t1 = arena.intern_name_str(NameId::ANONYMOUS, "t1");
    let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let n_y = arena.intern_name_str(NameId::ANONYMOUS, "y");

    let e_p = arena.intern_const(n_p, &[]);
    let e_id = arena.intern_const(n_id, &[]);
    let e_prop_to_prop = arena.intern_forall(n_x, prop, prop, BinderInfo::Default);
    let e_id_val = arena.intern_lam(n_x, prop, b0, BinderInfo::Default);
    // Durable closed reducible term `idP P` (lives strictly below `proof_ckpt`).
    let e_durable_id_p = arena.intern_app(e_id, e_p);
    let e_id_p_to_p = arena.intern_forall(n_x, e_durable_id_p, e_p, BinderInfo::Default);
    let e_id_fn = arena.intern_lam(n_x, e_durable_id_p, b0, BinderInfo::Default);
    let e_p_to_p = arena.intern_forall(n_x, e_p, e_p, BinderInfo::Default);

    // Wave 0 durable decls: `P`, `idP`, `d0 : idP P -> P := fun x => x`, and stub `t0 : P -> P`.
    arena.push_decl(Decl::Axiom {
        name: n_p,
        level_params: Box::default(),
        ty: prop,
        is_unsafe: false,
    });
    arena.push_decl(Decl::Definition {
        name: n_id,
        level_params: Box::default(),
        ty: e_prop_to_prop,
        val: e_id_val,
        hints: ReducibilityHints::Abbrev,
        safety: DefinitionSafety::Safe,
        all: vec![n_id].into(),
    });
    arena.push_decl(Decl::Definition {
        name: n_d0,
        level_params: Box::default(),
        ty: e_id_p_to_p,
        val: e_id_fn,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: vec![n_d0].into(),
    });
    let stub_t0 = Decl::Axiom {
        name: n_t0,
        level_params: Box::default(),
        ty: e_p_to_p,
        is_unsafe: false,
    };
    let t0_slot = arena.push_decl(stub_t0.clone()).0 as usize;

    let proof_ckpt = arena.checkpoint();
    let mut session = StreamingOleanSession::new(CheckConfig {
        num_threads: 2,
        policy: CheckPolicy::StrictArena,
        cache_shard_limit: 4096,
        verify_cache_rate: 0,
        session_budget_mib: 0,
    });

    // Phase A2 (Wave 0 durable): verifies durable `idP P` before ephemeral theorem proofs.
    assert!(matches!(
        session.verify_wave_durable(&arena, 0),
        KernelOutcome::Accepted
    ));

    // Phase B & C (Wave 0 leaf theorem): allocates ephemeral proof exprs above `proof_ckpt`,
    // verifies `t0`, then calls `retain_below(durable_end)` and rolls back `proof_ckpt`.
    let e_ephem_nested = arena.intern_app(e_id, e_durable_id_p);
    assert!(e_ephem_nested.0 as usize >= proof_ckpt.exprs_len());
    let inner_lam = arena.intern_lam(n_y, e_ephem_nested, b0, BinderInfo::Default);
    let inner_app = arena.intern_app(inner_lam, b0);
    let proof_t0 = arena.intern_lam(n_x, e_p, inner_app, BinderInfo::Default);
    arena.decls[t0_slot] = Decl::Theorem {
        name: n_t0,
        level_params: Box::default(),
        ty: e_p_to_p,
        val: proof_t0,
        all: vec![n_t0].into(),
    };
    assert!(matches!(
        session.verify_wave_theorems(&arena, 0, &[t0_slot]),
        KernelOutcome::Accepted
    ));
    // Phase D: demote `t0` and reclaim all ephemeral theorem proof expressions.
    arena.decls[t0_slot] = stub_t0;
    arena.rollback(proof_ckpt);

    // Wave 1: durable def `d1` and theorem `t1` reuse Wave 0's durable term `idP P` AFTER Wave 0's
    // leaf theorem proofs were reclaimed — must verify cleanly without stale state.
    let wave1_start = arena.num_decls();
    arena.push_decl(Decl::Definition {
        name: n_d1,
        level_params: Box::default(),
        ty: e_id_p_to_p,
        val: e_id_fn,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: vec![n_d1].into(),
    });
    let stub_t1 = Decl::Axiom {
        name: n_t1,
        level_params: Box::default(),
        ty: e_id_p_to_p,
        is_unsafe: false,
    };
    let t1_slot = arena.push_decl(stub_t1.clone()).0 as usize;

    let proof_ckpt_w1 = arena.checkpoint();
    assert!(matches!(
        session.verify_wave_durable(&arena, wave1_start),
        KernelOutcome::Accepted
    ));

    // Materialize Wave 1 theorem proof reusing durable `idP P`, verify, and reclaim.
    let e_w1_ephem = arena.intern_lam(n_y, e_durable_id_p, b0, BinderInfo::Default);
    let e_w1_app = arena.intern_app(e_w1_ephem, b0);
    let proof_t1 = arena.intern_lam(n_x, e_durable_id_p, e_w1_app, BinderInfo::Default);
    arena.decls[t1_slot] = Decl::Theorem {
        name: n_t1,
        level_params: Box::default(),
        ty: e_id_p_to_p,
        val: proof_t1,
        all: vec![n_t1].into(),
    };
    assert!(matches!(
        session.verify_wave_theorems(&arena, wave1_start, &[t1_slot]),
        KernelOutcome::Accepted
    ));
    arena.decls[t1_slot] = stub_t1;
    arena.rollback(proof_ckpt_w1);
    assert_eq!(session.waves_verified(), 2);
}

#[test]
fn two_phase_streaming_rollback_expr_id_reuse_isolates_session_cache() {
    // Two-phase counterpart to `streaming_session_rollback_expr_id_reuse_isolates_session_cache`:
    // proves that `verify_wave_durable` + `verify_wave_theorems` preserves durable entries while
    // purging 100% of ephemeral theorem-proof entries (`valid_from >= durable_end`), leaving ZERO
    // stale entries when Wave 1 reuses the exact same `ExprId` slot for a distinct expression.
    let setup_wave0_two_phase_and_rollback = || {
        let mut arena = GlobalArena::new();
        let prop = arena.intern_sort(LevelId::ZERO);
        let b0 = arena.intern_bvar(0);
        let n_p = arena.intern_name_str(NameId::ANONYMOUS, "P");
        let n_q = arena.intern_name_str(NameId::ANONYMOUS, "Q");
        let n_id = arena.intern_name_str(NameId::ANONYMOUS, "idP");
        let n_d0 = arena.intern_name_str(NameId::ANONYMOUS, "d0");
        let n_t0 = arena.intern_name_str(NameId::ANONYMOUS, "t0");
        let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
        let n_y = arena.intern_name_str(NameId::ANONYMOUS, "y");

        let e_p = arena.intern_const(n_p, &[]);
        let e_q = arena.intern_const(n_q, &[]);
        let e_id = arena.intern_const(n_id, &[]);
        let e_prop_to_prop = arena.intern_forall(n_x, prop, prop, BinderInfo::Default);
        let e_id_val = arena.intern_lam(n_x, prop, b0, BinderInfo::Default);
        let e_p_to_p = arena.intern_forall(n_x, e_p, e_p, BinderInfo::Default);
        let e_p_id_fn = arena.intern_lam(n_x, e_p, b0, BinderInfo::Default);

        arena.push_decl(Decl::Axiom {
            name: n_p,
            level_params: Box::default(),
            ty: prop,
            is_unsafe: false,
        });
        arena.push_decl(Decl::Axiom {
            name: n_q,
            level_params: Box::default(),
            ty: prop,
            is_unsafe: false,
        });
        arena.push_decl(Decl::Definition {
            name: n_id,
            level_params: Box::default(),
            ty: e_prop_to_prop,
            val: e_id_val,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: vec![n_id].into(),
        });
        arena.push_decl(Decl::Definition {
            name: n_d0,
            level_params: Box::default(),
            ty: e_p_to_p,
            val: e_p_id_fn,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: vec![n_d0].into(),
        });
        let stub_t0 = Decl::Axiom {
            name: n_t0,
            level_params: Box::default(),
            ty: e_p_to_p,
            is_unsafe: false,
        };
        let t0_slot = arena.push_decl(stub_t0.clone()).0 as usize;

        let proof_ckpt = arena.checkpoint();
        let mut session = StreamingOleanSession::new(CheckConfig {
            num_threads: 2,
            policy: CheckPolicy::StrictArena,
            cache_shard_limit: 4096,
            verify_cache_rate: 0,
            session_budget_mib: 0,
        });

        assert!(matches!(
            session.verify_wave_durable(&arena, 0),
            KernelOutcome::Accepted
        ));

        // Ephemeral closed term `idP P` allocated strictly at `ExprId(proof_ckpt.exprs_len)`.
        let e_ephem_id_p = arena.intern_app(e_id, e_p);
        assert_eq!(e_ephem_id_p.0 as usize, proof_ckpt.exprs_len());
        let inner_lam = arena.intern_lam(n_y, e_ephem_id_p, b0, BinderInfo::Default);
        let inner_app = arena.intern_app(inner_lam, b0);
        let proof_t0 = arena.intern_lam(n_x, e_p, inner_app, BinderInfo::Default);
        arena.decls[t0_slot] = Decl::Theorem {
            name: n_t0,
            level_params: Box::default(),
            ty: e_p_to_p,
            val: proof_t0,
            all: vec![n_t0].into(),
        };

        assert!(matches!(
            session.verify_wave_theorems(&arena, 0, &[t0_slot]),
            KernelOutcome::Accepted
        ));

        // Phase D: demote `t0` and roll back `proof_ckpt`.
        arena.decls[t0_slot] = stub_t0;
        arena.rollback(proof_ckpt);
        assert_eq!(arena.num_exprs(), proof_ckpt.exprs_len());

        (arena, session, e_ephem_id_p, e_p, e_q, e_id, b0, n_x)
    };

    // Subcase A (valid Wave 1 reusing exact same `ExprId` for `idP Q` -> `Q`): MUST ACCEPT.
    {
        let (mut arena, mut session, old_ephem_id, _e_p, e_q, e_id, b0, n_x) =
            setup_wave0_two_phase_and_rollback();
        let wave1_start = arena.num_decls();
        let reused_id_q = arena.intern_app(e_id, e_q);
        assert_eq!(
            reused_id_q, old_ephem_id,
            "Wave 1 must reuse exact rolled-back ExprId slot"
        );
        let ty_q = arena.intern_forall(n_x, reused_id_q, e_q, BinderInfo::Default);
        let n_t1_ok = arena.intern_name_str(NameId::ANONYMOUS, "t1_ok");
        let stub_t1 = Decl::Axiom {
            name: n_t1_ok,
            level_params: Box::default(),
            ty: ty_q,
            is_unsafe: false,
        };
        let t1_slot = arena.push_decl(stub_t1).0 as usize;
        assert!(matches!(
            session.verify_wave_durable(&arena, wave1_start),
            KernelOutcome::Accepted
        ));
        let val_q = arena.intern_lam(n_x, reused_id_q, b0, BinderInfo::Default);
        arena.decls[t1_slot] = Decl::Theorem {
            name: n_t1_ok,
            level_params: Box::default(),
            ty: ty_q,
            val: val_q,
            all: vec![n_t1_ok].into(),
        };
        assert!(matches!(
            session.verify_wave_theorems(&arena, wave1_start, &[t1_slot]),
            KernelOutcome::Accepted
        ));
    }

    // Subcase B (unsound Wave 1 reusing exact same `ExprId` for `idP Q` claiming `P`): MUST REJECT.
    {
        let (mut arena, mut session, old_ephem_id, e_p, e_q, e_id, b0, n_x) =
            setup_wave0_two_phase_and_rollback();
        let wave1_start = arena.num_decls();
        let reused_id_q = arena.intern_app(e_id, e_q);
        assert_eq!(reused_id_q, old_ephem_id);
        let ty_bogus = arena.intern_forall(n_x, reused_id_q, e_p, BinderInfo::Default);
        let n_t1_bad = arena.intern_name_str(NameId::ANONYMOUS, "t1_bad");
        let stub_t1 = Decl::Axiom {
            name: n_t1_bad,
            level_params: Box::default(),
            ty: ty_bogus,
            is_unsafe: false,
        };
        let t1_slot = arena.push_decl(stub_t1).0 as usize;
        assert!(matches!(
            session.verify_wave_durable(&arena, wave1_start),
            KernelOutcome::Accepted
        ));
        let val_bogus = arena.intern_lam(n_x, reused_id_q, b0, BinderInfo::Default);
        arena.decls[t1_slot] = Decl::Theorem {
            name: n_t1_bad,
            level_params: Box::default(),
            ty: ty_bogus,
            val: val_bogus,
            all: vec![n_t1_bad].into(),
        };
        let out = session.verify_wave_theorems(&arena, wave1_start, &[t1_slot]);
        assert!(
            matches!(out, KernelOutcome::Rejected(ref e) if e.code == "TYPE_MISMATCH"),
            "two-phase rollback MUST NOT allow stale `idP P = P` cache hit on reused ExprId `idP Q`; got {out:?}"
        );
    }
}

#[test]
fn two_phase_streaming_rejects_cyclic_theorems_and_non_prop_theorem() {
    // 1. Self-referential theorem `thm_self : P := thm_self` must be rejected with CYCLIC_DECL.
    {
        let mut arena = GlobalArena::new();
        let prop = arena.intern_sort(LevelId::ZERO);
        let n_p = arena.intern_name_str(NameId::ANONYMOUS, "P");
        let n_self = arena.intern_name_str(NameId::ANONYMOUS, "thm_self");
        let e_p = arena.intern_const(n_p, &[]);
        arena.push_decl(Decl::Axiom {
            name: n_p,
            level_params: Box::default(),
            ty: prop,
            is_unsafe: false,
        });
        let slot = arena
            .push_decl(Decl::Axiom {
                name: n_self,
                level_params: Box::default(),
                ty: e_p,
                is_unsafe: false,
            })
            .0 as usize;
        let mut session = StreamingOleanSession::new(CheckConfig {
            num_threads: 2,
            policy: CheckPolicy::StrictArena,
            cache_shard_limit: 4096,
            verify_cache_rate: 0,
            session_budget_mib: 0,
        });
        assert!(matches!(
            session.verify_wave_durable(&arena, 0),
            KernelOutcome::Accepted
        ));
        let e_self = arena.intern_const(n_self, &[]);
        arena.decls[slot] = Decl::Theorem {
            name: n_self,
            level_params: Box::default(),
            ty: e_p,
            val: e_self,
            all: vec![n_self].into(),
        };
        let out = session.verify_wave_theorems(&arena, 0, &[slot]);
        assert!(
            matches!(out, KernelOutcome::Rejected(ref e) if e.code == "CYCLIC_DECL"),
            "self-referential theorem must be rejected with CYCLIC_DECL, got {out:?}"
        );
    }

    // 2. Mutual cycle `thm_a := thm_b; thm_b := thm_a` must be rejected with CYCLIC_DECL.
    {
        let mut arena = GlobalArena::new();
        let prop = arena.intern_sort(LevelId::ZERO);
        let n_p = arena.intern_name_str(NameId::ANONYMOUS, "P");
        let n_a = arena.intern_name_str(NameId::ANONYMOUS, "thm_a");
        let n_b = arena.intern_name_str(NameId::ANONYMOUS, "thm_b");
        let e_p = arena.intern_const(n_p, &[]);
        arena.push_decl(Decl::Axiom {
            name: n_p,
            level_params: Box::default(),
            ty: prop,
            is_unsafe: false,
        });
        let slot_a = arena
            .push_decl(Decl::Axiom {
                name: n_a,
                level_params: Box::default(),
                ty: e_p,
                is_unsafe: false,
            })
            .0 as usize;
        let slot_b = arena
            .push_decl(Decl::Axiom {
                name: n_b,
                level_params: Box::default(),
                ty: e_p,
                is_unsafe: false,
            })
            .0 as usize;
        let mut session = StreamingOleanSession::new(CheckConfig {
            num_threads: 2,
            policy: CheckPolicy::StrictArena,
            cache_shard_limit: 4096,
            verify_cache_rate: 0,
            session_budget_mib: 0,
        });
        assert!(matches!(
            session.verify_wave_durable(&arena, 0),
            KernelOutcome::Accepted
        ));
        let e_a = arena.intern_const(n_a, &[]);
        let e_b = arena.intern_const(n_b, &[]);
        arena.decls[slot_a] = Decl::Theorem {
            name: n_a,
            level_params: Box::default(),
            ty: e_p,
            val: e_b,
            all: vec![n_a].into(),
        };
        arena.decls[slot_b] = Decl::Theorem {
            name: n_b,
            level_params: Box::default(),
            ty: e_p,
            val: e_a,
            all: vec![n_b].into(),
        };
        let out = session.verify_wave_theorems(&arena, 0, &[slot_a, slot_b]);
        assert!(
            matches!(out, KernelOutcome::Rejected(ref e) if e.code == "CYCLIC_DECL"),
            "mutually cyclic theorems must be rejected with CYCLIC_DECL, got {out:?}"
        );
    }

    // 3. Non-Prop theorem `bad_type_thm : Type 0 := T` (valid as Axiom stub in Phase A2, invalid
    //    theorem in Phase C because `Type 0` is `Sort 1`, not `Prop`) MUST be rejected!
    {
        let mut arena = GlobalArena::new();
        let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = arena.intern_sort(l1);
        let n_t = arena.intern_name_str(NameId::ANONYMOUS, "T");
        let n_bad = arena.intern_name_str(NameId::ANONYMOUS, "bad_type_thm");
        let e_t = arena.intern_const(n_t, &[]);
        arena.push_decl(Decl::Axiom {
            name: n_t,
            level_params: Box::default(),
            ty: type0,
            is_unsafe: false,
        });
        let slot = arena
            .push_decl(Decl::Axiom {
                name: n_bad,
                level_params: Box::default(),
                ty: type0,
                is_unsafe: false,
            })
            .0 as usize;
        let mut session = StreamingOleanSession::new(CheckConfig {
            num_threads: 2,
            policy: CheckPolicy::StrictArena,
            cache_shard_limit: 4096,
            verify_cache_rate: 0,
            session_budget_mib: 0,
        });
        assert!(matches!(
            session.verify_wave_durable(&arena, 0),
            KernelOutcome::Accepted
        ));
        arena.decls[slot] = Decl::Theorem {
            name: n_bad,
            level_params: Box::default(),
            ty: type0,
            val: e_t,
            all: vec![n_bad].into(),
        };
        let out = session.verify_wave_theorems(&arena, 0, &[slot]);
        assert!(
            matches!(out, KernelOutcome::Rejected(_)),
            "non-Prop theorem must be rejected in verify_wave_theorems, got {out:?}"
        );
    }

    // 4. End-to-end multi-wave `load_closure_lazy_with_two_phase_hooks` verifies all waves cleanly.
    let dir = TempDir::new("two-phase-e2e");
    let lib = dir.path();
    write_mod(
        lib,
        "TP0",
        &OleanBuilder::build_chain_module(&[], Some("BaseP"), "BaseP", "TP0", 3, 6),
    );
    write_mod(
        lib,
        "TP1",
        &OleanBuilder::build_chain_module(&["TP0"], None, "BaseP", "TP1", 3, 6),
    );
    let search = OleanSearchPath::new(vec![lib.to_path_buf()]);
    let opts = LazyLoadOptions {
        base: LoadOptions::default(),
        wave_budget_bytes: 1,
        include_private: true,
        prefetch_next_wave: false,
    };
    let mut session = StreamingOleanSession::new(CheckConfig {
        num_threads: 2,
        policy: CheckPolicy::OleanLibrary,
        ..CheckConfig::default()
    });
    let mut durable_waves = 0usize;
    let mut theorem_waves = 0usize;
    let (arena, summary) = load_closure_lazy_with_two_phase_hooks(
        &search,
        &["TP1"],
        &opts,
        2,
        |a, stage| match stage {
            LazyWaveStage::Durable(dctx) => {
                durable_waves += 1;
                let out = session.verify_wave_durable(a, dctx.wave_decl_start);
                assert!(matches!(out, KernelOutcome::Accepted), "{out:?}");
                Ok(())
            }
            LazyWaveStage::Theorems(tctx) => {
                theorem_waves += 1;
                let out = session.verify_wave_theorems(
                    a,
                    tctx.wave_decl_start,
                    tctx.materialized_theorem_slots,
                );
                assert!(matches!(out, KernelOutcome::Accepted), "{out:?}");
                Ok(())
            }
        },
    )
    .expect("two-phase lazy load must succeed");
    assert_eq!(summary.waves, 2);
    assert_eq!(durable_waves, 2);
    assert_eq!(theorem_waves, 2);
    assert_eq!(session.waves_verified(), 2);
    assert_eq!(summary.theorems_verified_and_stripped, 6);
    assert!(summary.total_exprs_reclaimed > 0);
    assert!(arena
        .decls
        .iter()
        .all(|d| !matches!(d, Decl::Theorem { .. })));
}

#[test]
fn duplicate_theorem_distinct_proof_body_rejected_order_independently_same_and_cross_wave() {
    // Regression test for duplicate `Decl::Theorem` with identical signature `(name, level_params, ty)`
    // across modules where one carries a valid proof body and the other carries an ill-typed proof
    // body. MUST reject regardless of ordering (`good -> bad` OR `bad -> good`) and regardless of
    // whether both modules fall into the SAME wave or DIFFERENT waves (both two-phase and
    // single-phase streaming APIs, plus end-to-end `--lazy-proofs` CLI).
    let build_base = || {
        let mut b = OleanBuilder::new();
        let sort_prop = b.ctor(3, &[1], &[0; 8]);
        let ax_p = b.axiom_entry(&["BaseP"], sort_prop, false);
        b.finish(&[], &[ax_p])
    };
    let build_good_dup = |imports: &[&str], pad_over_1mib: bool| {
        let mut b = OleanBuilder::new();
        if pad_over_1mib {
            let _ = b.string(&"p".repeat(1_100_000));
        }
        let bvar0 = b.ctor(0, &[1], &[0; 8]);
        let n_p = b.name(&["BaseP"]);
        let e_p = b.ctor(4, &[n_p, 1], &[0; 8]);
        let n_x = b.name(&["x"]);
        let e_imp = b.ctor(7, &[n_x, e_p, e_p], &[0; 9]);
        let good_val = b.ctor(6, &[n_x, e_p, bvar0], &[0; 9]);
        let thm = b.theorem_entry(&["DupThm"], e_imp, good_val);
        b.finish(imports, &[thm])
    };
    let build_bad_dup = |imports: &[&str], pad_over_1mib: bool| {
        let mut b = OleanBuilder::new();
        if pad_over_1mib {
            let _ = b.string(&"p".repeat(1_100_000));
        }
        let sort_prop = b.ctor(3, &[1], &[0; 8]);
        let n_p = b.name(&["BaseP"]);
        let e_p = b.ctor(4, &[n_p, 1], &[0; 8]);
        let n_x = b.name(&["x"]);
        let e_imp = b.ctor(7, &[n_x, e_p, e_p], &[0; 9]);
        // Ill-typed proof body: `fun (x : BaseP) => Sort 0` (`Sort 0 : Type 0 != BaseP`).
        let bad_val = b.ctor(6, &[n_x, e_p, sort_prop], &[0; 9]);
        let thm = b.theorem_entry(&["DupThm"], e_imp, bad_val);
        b.finish(imports, &[thm])
    };

    for (order_label, bad_first) in [("good_then_bad", false), ("bad_then_good", true)] {
        for (wave_label, wave_budget_bytes, wave_budget_mib_arg, pad_first) in [
            ("same_wave", 64 * 1024 * 1024u64, "32", false),
            ("cross_wave", 1u64, "1", true),
        ] {
            let dir = TempDir::new(&format!("dup-thm-{order_label}-{wave_label}"));
            let lib = dir.path();
            write_mod(lib, "Base", &build_base());
            if bad_first {
                write_mod(lib, "ModFirst", &build_bad_dup(&["Base"], pad_first));
                write_mod(lib, "ModSecond", &build_good_dup(&["ModFirst"], false));
            } else {
                write_mod(lib, "ModFirst", &build_good_dup(&["Base"], pad_first));
                write_mod(lib, "ModSecond", &build_bad_dup(&["ModFirst"], false));
            }
            let search = OleanSearchPath::new(vec![lib.to_path_buf()]);
            let opts = LazyLoadOptions {
                base: LoadOptions::default(),
                wave_budget_bytes,
                include_private: true,
                prefetch_next_wave: false,
            };

            // 1. Two-phase streaming API MUST reject.
            let mut two_phase_session = StreamingOleanSession::new(CheckConfig {
                num_threads: 2,
                policy: CheckPolicy::OleanLibrary,
                ..CheckConfig::default()
            });
            let mut captured_two_phase: Option<KernelOutcome> = None;
            let res_two_phase = load_closure_lazy_with_two_phase_hooks(
                &search,
                &["ModSecond"],
                &opts,
                2,
                |a, stage| match stage {
                    LazyWaveStage::Durable(dctx) => {
                        let out = two_phase_session.verify_wave_durable(a, dctx.wave_decl_start);
                        if !matches!(out, KernelOutcome::Accepted) {
                            captured_two_phase = Some(out);
                            return Err(KernelError::new("WAVE_REJECTED", "durable rejected"));
                        }
                        Ok(())
                    }
                    LazyWaveStage::Theorems(tctx) => {
                        let out = two_phase_session.verify_wave_theorems_with_extras(
                            a,
                            tctx.wave_decl_start,
                            tctx.materialized_theorem_slots,
                            tctx.extra_theorems,
                        );
                        if !matches!(out, KernelOutcome::Accepted) {
                            captured_two_phase = Some(out);
                            return Err(KernelError::new("WAVE_REJECTED", "theorem rejected"));
                        }
                        Ok(())
                    }
                },
            );
            assert!(
                res_two_phase.is_err(),
                "two-phase ({order_label}, {wave_label}) must reject ill-typed duplicate theorem"
            );
            assert!(
                matches!(captured_two_phase, Some(KernelOutcome::Rejected(_))),
                "two-phase ({order_label}, {wave_label}) expected Rejected, got {captured_two_phase:?}"
            );

            // 2. Single-phase streaming API MUST reject.
            let mut single_session = StreamingOleanSession::new(CheckConfig {
                num_threads: 2,
                policy: CheckPolicy::OleanLibrary,
                ..CheckConfig::default()
            });
            let mut captured_single: Option<KernelOutcome> = None;
            let res_single =
                load_closure_lazy_with_hook(&search, &["ModSecond"], &opts, 2, |a, ctx| {
                    let out = single_session.verify_wave_with_extras(
                        a,
                        ctx.wave_decl_start,
                        ctx.materialized_theorem_slots,
                        ctx.extra_theorems,
                    );
                    if !matches!(out, KernelOutcome::Accepted) {
                        captured_single = Some(out);
                        return Err(KernelError::new("WAVE_REJECTED", "wave rejected"));
                    }
                    Ok(())
                });
            assert!(
                res_single.is_err(),
                "single-phase ({order_label}, {wave_label}) must reject ill-typed duplicate theorem"
            );
            assert!(
                matches!(captured_single, Some(KernelOutcome::Rejected(_))),
                "single-phase ({order_label}, {wave_label}) expected Rejected, got {captured_single:?}"
            );

            // 3. End-to-end CLI `--lazy-proofs` MUST exit 1 (REJECTED).
            let cli_out = Command::new(BIN)
                .args([
                    "--olean",
                    "ModSecond",
                    "--lean-path",
                    lib.to_str().unwrap(),
                    "--lazy-proofs",
                    "--wave-budget-mib",
                    wave_budget_mib_arg,
                    "--threads",
                    "2",
                    "--json",
                ])
                .output()
                .expect("run fast-lean-kernel");
            assert_eq!(
                cli_out.status.code(),
                Some(1),
                "CLI ({order_label}, {wave_label}) must exit 1; stdout={} stderr={}",
                String::from_utf8_lossy(&cli_out.stdout),
                String::from_utf8_lossy(&cli_out.stderr),
            );
        }
    }
}

#[test]
fn duplicate_theorem_reexport_axiom_audit_catches_cross_wave_disallowed_axiom() {
    // `ModFirst` proves `DupThm : BaseP -> BaseP` axiom-free (`fun x => x`).
    // `ModSecond` (later wave or same wave) re-exports `DupThm : BaseP -> BaseP` with a VALID
    // proof body referencing `EvilAx : BaseP -> BaseP`.
    // `--lazy-proofs --allowed-axioms BaseP --check-axioms-of DupThm` MUST catch `EvilAx`!
    let dir = TempDir::new("dup-thm-evil-axiom");
    let lib = dir.path();

    let base_bytes = {
        let mut b = OleanBuilder::new();
        let sort_prop = b.ctor(3, &[1], &[0; 8]);
        let ax_p = b.axiom_entry(&["BaseP"], sort_prop, false);
        let n_p = b.name(&["BaseP"]);
        let e_p = b.ctor(4, &[n_p, 1], &[0; 8]);
        let n_x = b.name(&["x"]);
        let e_imp = b.ctor(7, &[n_x, e_p, e_p], &[0; 9]);
        let ax_evil = b.axiom_entry(&["EvilAx"], e_imp, false);
        b.finish(&[], &[ax_p, ax_evil])
    };
    let clean_mod_bytes = {
        let mut b = OleanBuilder::new();
        // Pad ModClean above 1 MiB so CLI `--wave-budget-mib 1` forces ModClean and
        // ModEvilReexport into genuinely separate waves!
        let _ = b.string(&"p".repeat(1_100_000));
        let bvar0 = b.ctor(0, &[1], &[0; 8]);
        let n_p = b.name(&["BaseP"]);
        let e_p = b.ctor(4, &[n_p, 1], &[0; 8]);
        let n_x = b.name(&["x"]);
        let e_imp = b.ctor(7, &[n_x, e_p, e_p], &[0; 9]);
        let clean_val = b.ctor(6, &[n_x, e_p, bvar0], &[0; 9]);
        let thm = b.theorem_entry(&["DupThm"], e_imp, clean_val);
        b.finish(&["Base"], &[thm])
    };
    let evil_reexport_bytes = {
        let mut b = OleanBuilder::new();
        let n_p = b.name(&["BaseP"]);
        let e_p = b.ctor(4, &[n_p, 1], &[0; 8]);
        let n_x = b.name(&["x"]);
        let e_imp = b.ctor(7, &[n_x, e_p, e_p], &[0; 9]);
        let n_evil = b.name(&["EvilAx"]);
        let e_evil = b.ctor(4, &[n_evil, 1], &[0; 8]);
        let thm = b.theorem_entry(&["DupThm"], e_imp, e_evil);
        b.finish(&["ModClean"], &[thm])
    };
    write_mod(lib, "Base", &base_bytes);
    write_mod(lib, "ModClean", &clean_mod_bytes);
    write_mod(lib, "ModEvilReexport", &evil_reexport_bytes);

    // Also test cross-wave with a tiny budget (1 byte via API) AND CLI (`--wave-budget-mib 1`).
    // To force `ModClean` and `ModEvilReexport` into separate waves even at 1 MiB CLI budget,
    // verify BOTH CLI (same-wave) AND add a >1 MiB padding check? Better: test CLI at 1 MiB
    // AND test cross-wave (`wave_budget_bytes = 1`) directly by verifying `extra_theorems` is
    // non-empty in Wave 2!
    let search = OleanSearchPath::new(vec![lib.to_path_buf()]);
    let cross_opts = LazyLoadOptions {
        base: LoadOptions::default(),
        wave_budget_bytes: 1,
        include_private: true,
        prefetch_next_wave: false,
    };
    let mut saw_cross_wave_extra = false;
    let mut session = StreamingOleanSession::new(CheckConfig {
        num_threads: 2,
        policy: CheckPolicy::OleanLibrary,
        ..CheckConfig::default()
    });
    let (_, sum) = load_closure_lazy_with_two_phase_hooks(
        &search,
        &["ModEvilReexport"],
        &cross_opts,
        2,
        |a, stage| match stage {
            LazyWaveStage::Durable(dctx) => {
                assert!(matches!(
                    session.verify_wave_durable(a, dctx.wave_decl_start),
                    KernelOutcome::Accepted
                ));
                Ok(())
            }
            LazyWaveStage::Theorems(tctx) => {
                if !tctx.extra_theorems.is_empty() {
                    saw_cross_wave_extra = true;
                }
                assert!(matches!(
                    session.verify_wave_theorems_with_extras(
                        a,
                        tctx.wave_decl_start,
                        tctx.materialized_theorem_slots,
                        tctx.extra_theorems,
                    ),
                    KernelOutcome::Accepted
                ));
                Ok(())
            }
        },
    )
    .expect("valid re-exported theorem using EvilAx must typecheck");
    assert_eq!(sum.waves, 3, "must run across 3 distinct waves");
    assert!(
        saw_cross_wave_extra,
        "Wave 2 must surface cross-wave duplicate theorem via ctx.extra_theorems"
    );

    // CLI `--allowed-axioms BaseP --check-axioms-of DupThm` MUST reject `EvilAx`!
    let out_reject = Command::new(BIN)
        .args([
            "--olean",
            "ModEvilReexport",
            "--lean-path",
            lib.to_str().unwrap(),
            "--lazy-proofs",
            "--wave-budget-mib",
            "1",
            "--threads",
            "2",
            "--allowed-axioms",
            "BaseP",
            "--check-axioms-of",
            "DupThm",
            "--json",
        ])
        .output()
        .expect("run fast-lean-kernel disallowed axiom check");
    assert_eq!(
        out_reject.status.code(),
        Some(1),
        "disallowed axiom in duplicate theorem proof must exit 1; stdout={} stderr={}",
        String::from_utf8_lossy(&out_reject.stdout),
        String::from_utf8_lossy(&out_reject.stderr),
    );
    let stdout_rej = String::from_utf8_lossy(&out_reject.stdout);
    assert!(
        stdout_rej.contains("\"DISALLOWED_AXIOM\"")
            || stdout_rej.contains("\"disallowed_axioms\": [\"EvilAx\"]"),
        "expected EvilAx disallowed in JSON, got {stdout_rej}"
    );
    assert!(
        stdout_rej.contains("\"EvilAx\""),
        "expected EvilAx in used/disallowed axioms, got {stdout_rej}"
    );

    // Permitting `EvilAx` alongside `BaseP` MUST accept!
    let out_ok = Command::new(BIN)
        .args([
            "--olean",
            "ModEvilReexport",
            "--lean-path",
            lib.to_str().unwrap(),
            "--lazy-proofs",
            "--wave-budget-mib",
            "1",
            "--threads",
            "2",
            "--allowed-axioms",
            "BaseP,EvilAx",
            "--check-axioms-of",
            "DupThm",
            "--json",
        ])
        .output()
        .expect("run fast-lean-kernel allowed axiom check");
    assert_eq!(
        out_ok.status.code(),
        Some(0),
        "expected exit 0 when EvilAx is allowed; stdout={} stderr={}",
        String::from_utf8_lossy(&out_ok.stdout),
        String::from_utf8_lossy(&out_ok.stderr),
    );
    let stdout_ok = String::from_utf8_lossy(&out_ok.stdout);
    assert!(
        stdout_ok.contains("\"waves\": 3") || stdout_ok.contains("\"waves\": 2"),
        "expected multi-wave CLI execution (> 1 wave), got {stdout_ok}"
    );
    assert!(
        stdout_ok.contains("\"used_axioms\": [\"BaseP\", \"EvilAx\"]"),
        "expected EvilAx recorded in used_axioms across wave boundary, got {stdout_ok}"
    );
}

#[test]
fn cross_wave_axiom_upgrade_and_extra_theorem_cycles_through_stripped_proofs_rejected() {
    // Red-team cross-wave cycle regression tests proving `StreamingOleanSession` retains elided
    // proof-body dependency edges across Phase-D proof stripping so later waves cannot close
    // hidden dependency cycles through stripped earlier theorems:
    //   1. Direct 2-hop upgrade cycle:  W0 (`axiom A : P`, `theorem T : P := A` stripped) -> W1 (`theorem A : P := T`)
    //   2. Multi-hop def + stripped thm: W0 (`axiom A : P`, `theorem T : P := A`, `def D : P := T`) -> W1 (`theorem A : P := D`)
    //   3. Forward-slot-order cycle:    W0 (`theorem T : P := A` at slot 1, `axiom A : P` at slot 2) -> W1 (`theorem A : P := T`)
    //   4. Cross-wave extra_theorem cycle: W0 (`theorem T0 := BaseAx`, `theorem T1 := T0`) -> W1 (`theorem T0 := T1`)

    // Helper verifying that a 2-module closure (`W0` -> `W1`) is rejected with `CYCLIC_DECL`
    // across two-phase API, single-phase API, and CLI `--lazy-proofs --wave-budget-mib 1`.
    let assert_cross_wave_cycle_rejected = |label: &str, w0_bytes: &[u8], w1_bytes: &[u8]| {
        let dir = TempDir::new(&format!("cross-wave-cycle-{label}"));
        let lib = dir.path();
        write_mod(lib, "W0", w0_bytes);
        write_mod(lib, "W1", w1_bytes);
        let search = OleanSearchPath::new(vec![lib.to_path_buf()]);
        let opts = LazyLoadOptions {
            base: LoadOptions::default(),
            wave_budget_bytes: 1, // Force W0 and W1 into distinct waves
            include_private: true,
            prefetch_next_wave: false,
        };

        // 1. Two-phase streaming API MUST reject with CYCLIC_DECL in Wave 1.
        let mut two_phase = StreamingOleanSession::new(CheckConfig {
            num_threads: 2,
            policy: CheckPolicy::OleanLibrary,
            ..CheckConfig::default()
        });
        let mut captured_tp: Option<KernelOutcome> = None;
        let res_tp =
            load_closure_lazy_with_two_phase_hooks(&search, &["W1"], &opts, 2, |a, stage| {
                match stage {
                    LazyWaveStage::Durable(dctx) => {
                        let out = two_phase.verify_wave_durable(a, dctx.wave_decl_start);
                        if !matches!(out, KernelOutcome::Accepted) {
                            captured_tp = Some(out);
                            return Err(KernelError::new("WAVE_REJECTED", "durable rejected"));
                        }
                        Ok(())
                    }
                    LazyWaveStage::Theorems(tctx) => {
                        let out = two_phase.verify_wave_theorems_with_extras(
                            a,
                            tctx.wave_decl_start,
                            tctx.materialized_theorem_slots,
                            tctx.extra_theorems,
                        );
                        if !matches!(out, KernelOutcome::Accepted) {
                            captured_tp = Some(out);
                            return Err(KernelError::new("WAVE_REJECTED", "theorem rejected"));
                        }
                        Ok(())
                    }
                }
            });
        assert!(res_tp.is_err(), "{label}: two-phase must reject cycle");
        assert!(
            matches!(captured_tp, Some(KernelOutcome::Rejected(ref e)) if e.code == "CYCLIC_DECL"),
            "{label}: two-phase expected CYCLIC_DECL, got {captured_tp:?}"
        );

        // 2. Single-phase streaming API MUST also reject with CYCLIC_DECL.
        let mut single = StreamingOleanSession::new(CheckConfig {
            num_threads: 2,
            policy: CheckPolicy::OleanLibrary,
            ..CheckConfig::default()
        });
        let mut captured_sp: Option<KernelOutcome> = None;
        let res_sp = load_closure_lazy_with_hook(&search, &["W1"], &opts, 2, |a, ctx| {
            let out = single.verify_wave_with_extras(
                a,
                ctx.wave_decl_start,
                ctx.materialized_theorem_slots,
                ctx.extra_theorems,
            );
            if !matches!(out, KernelOutcome::Accepted) {
                captured_sp = Some(out);
                return Err(KernelError::new("WAVE_REJECTED", "wave rejected"));
            }
            Ok(())
        });
        assert!(res_sp.is_err(), "{label}: single-phase must reject cycle");
        assert!(
            matches!(captured_sp, Some(KernelOutcome::Rejected(ref e)) if e.code == "CYCLIC_DECL"),
            "{label}: single-phase expected CYCLIC_DECL, got {captured_sp:?}"
        );

        // 3. End-to-end CLI `--lazy-proofs --wave-budget-mib 1` (W0 is padded > 1 MiB) MUST exit 1.
        let cli = Command::new(BIN)
            .args([
                "--olean",
                "W1",
                "--lean-path",
                lib.to_str().unwrap(),
                "--lazy-proofs",
                "--wave-budget-mib",
                "1",
                "--threads",
                "2",
                "--json",
            ])
            .output()
            .expect("run fast-lean-kernel");
        assert_eq!(
            cli.status.code(),
            Some(1),
            "{label}: CLI must exit 1 on cross-wave cycle; stdout={} stderr={}",
            String::from_utf8_lossy(&cli.stdout),
            String::from_utf8_lossy(&cli.stderr),
        );
        let stdout = String::from_utf8_lossy(&cli.stdout);
        assert!(
            stdout.contains("[CYCLIC_DECL]"),
            "{label}: CLI JSON must report [CYCLIC_DECL], got {stdout}"
        );
        assert!(
            stdout.contains("\"waves\": 2"),
            "{label}: CLI JSON must run across 2 distinct waves, got {stdout}"
        );
    };

    // Case 1: Direct 2-hop cross-wave upgrade cycle (`W0: A, T := A` -> `W1: A := T`).
    {
        let w0 = {
            let mut b = OleanBuilder::new();
            let _ = b.string(&"p".repeat(1_100_000));
            let sort_prop = b.ctor(3, &[1], &[0; 8]);
            let ax_p = b.axiom_entry(&["P"], sort_prop, false);
            let n_p = b.name(&["P"]);
            let e_p = b.ctor(4, &[n_p, 1], &[0; 8]);
            let ax_a = b.axiom_entry(&["A"], e_p, false);
            let n_a = b.name(&["A"]);
            let e_a = b.ctor(4, &[n_a, 1], &[0; 8]);
            let thm_t = b.theorem_entry(&["T"], e_p, e_a);
            b.finish(&[], &[ax_p, ax_a, thm_t])
        };
        let w1 = {
            let mut b = OleanBuilder::new();
            let n_p = b.name(&["P"]);
            let e_p = b.ctor(4, &[n_p, 1], &[0; 8]);
            let n_t = b.name(&["T"]);
            let e_t = b.ctor(4, &[n_t, 1], &[0; 8]);
            let thm_a = b.theorem_entry(&["A"], e_p, e_t);
            b.finish(&["W0"], &[thm_a])
        };
        assert_cross_wave_cycle_rejected("direct-2hop", &w0, &w1);
    }

    // Case 2: Multi-hop cycle through durable `Definition D := T` and stripped `Theorem T := A`.
    {
        let w0 = {
            let mut b = OleanBuilder::new();
            let _ = b.string(&"p".repeat(1_100_000));
            let sort_prop = b.ctor(3, &[1], &[0; 8]);
            let ax_p = b.axiom_entry(&["P"], sort_prop, false);
            let n_p = b.name(&["P"]);
            let e_p = b.ctor(4, &[n_p, 1], &[0; 8]);
            let ax_a = b.axiom_entry(&["A"], e_p, false);
            let n_a = b.name(&["A"]);
            let e_a = b.ctor(4, &[n_a, 1], &[0; 8]);
            let thm_t = b.theorem_entry(&["T"], e_p, e_a);
            let n_t = b.name(&["T"]);
            let e_t = b.ctor(4, &[n_t, 1], &[0; 8]);
            let def_d = b.safe_abbrev_def_entry(&["D"], e_p, e_t);
            b.finish(&[], &[ax_p, ax_a, thm_t, def_d])
        };
        let w1 = {
            let mut b = OleanBuilder::new();
            let n_p = b.name(&["P"]);
            let e_p = b.ctor(4, &[n_p, 1], &[0; 8]);
            let n_d = b.name(&["D"]);
            let e_d = b.ctor(4, &[n_d, 1], &[0; 8]);
            let thm_a = b.theorem_entry(&["A"], e_p, e_d);
            b.finish(&["W0"], &[thm_a])
        };
        assert_cross_wave_cycle_rejected("multihop-def", &w0, &w1);
    }

    // Case 3: Forward-slot-order cycle (`W0` declares `T := A` at slot 1 BEFORE `axiom A` at slot 2;
    // `W1` upgrades `A` at slot 2 to `A := T` at slot 1, dipping below `slot_A`!).
    {
        let w0 = {
            let mut b = OleanBuilder::new();
            let _ = b.string(&"p".repeat(1_100_000));
            let sort_prop = b.ctor(3, &[1], &[0; 8]);
            let ax_p = b.axiom_entry(&["P"], sort_prop, false);
            let n_p = b.name(&["P"]);
            let e_p = b.ctor(4, &[n_p, 1], &[0; 8]);
            let n_a = b.name(&["A"]);
            let e_a = b.ctor(4, &[n_a, 1], &[0; 8]);
            let thm_t = b.theorem_entry(&["T"], e_p, e_a);
            let ax_a = b.axiom_entry(&["A"], e_p, false);
            b.finish(&[], &[ax_p, thm_t, ax_a])
        };
        let w1 = {
            let mut b = OleanBuilder::new();
            let n_p = b.name(&["P"]);
            let e_p = b.ctor(4, &[n_p, 1], &[0; 8]);
            let n_t = b.name(&["T"]);
            let e_t = b.ctor(4, &[n_t, 1], &[0; 8]);
            let thm_a = b.theorem_entry(&["A"], e_p, e_t);
            b.finish(&["W0"], &[thm_a])
        };
        assert_cross_wave_cycle_rejected("forward-slot", &w0, &w1);
    }

    // Case 4: Cross-wave re-exported `extra_theorem` cycle through a stripped proof
    // (`W0: BaseAx, T0 := BaseAx, T1 := T0` -> `W1: T0 := T1`).
    {
        let w0 = {
            let mut b = OleanBuilder::new();
            let _ = b.string(&"p".repeat(1_100_000));
            let sort_prop = b.ctor(3, &[1], &[0; 8]);
            let ax_p = b.axiom_entry(&["P"], sort_prop, false);
            let n_p = b.name(&["P"]);
            let e_p = b.ctor(4, &[n_p, 1], &[0; 8]);
            let ax_base = b.axiom_entry(&["BaseAx"], e_p, false);
            let n_base = b.name(&["BaseAx"]);
            let e_base = b.ctor(4, &[n_base, 1], &[0; 8]);
            let thm_t0 = b.theorem_entry(&["T0"], e_p, e_base);
            let n_t0 = b.name(&["T0"]);
            let e_t0 = b.ctor(4, &[n_t0, 1], &[0; 8]);
            let thm_t1 = b.theorem_entry(&["T1"], e_p, e_t0);
            b.finish(&[], &[ax_p, ax_base, thm_t0, thm_t1])
        };
        let w1 = {
            let mut b = OleanBuilder::new();
            let n_p = b.name(&["P"]);
            let e_p = b.ctor(4, &[n_p, 1], &[0; 8]);
            let n_t1 = b.name(&["T1"]);
            let e_t1 = b.ctor(4, &[n_t1, 1], &[0; 8]);
            let thm_t0_cyc = b.theorem_entry(&["T0"], e_p, e_t1);
            b.finish(&["W0"], &[thm_t0_cyc])
        };
        assert_cross_wave_cycle_rejected("extra-reexport", &w0, &w1);
    }
}

#[test]
fn lazy_decode_rejects_same_size_import_rewrite_after_discovery() {
    let mod_a = {
        let mut b = OleanBuilder::new();
        let sort_prop = b.ctor(3, &[1], &[0; 8]);
        let ax_p = b.axiom_entry(&["P"], sort_prop, false);
        b.finish(&[], &[ax_p])
    };
    let before = OleanBuilder::new().finish(&["A"], &[]);
    let after = OleanBuilder::new().finish(&["Z"], &[]);
    assert_eq!(before.len(), after.len());

    let opts = LazyLoadOptions {
        base: LoadOptions::default(),
        wave_budget_bytes: 1, // force A in wave 0, B in wave 1
        include_private: true,
        prefetch_next_wave: false,
    };

    // Cover both inline single-worker (`threads = 1`) and parallel (`threads = 2`) decode paths.
    for threads in [1usize, 2] {
        let dir = TempDir::new(&format!("toctou-imports-hook-t{threads}"));
        write_mod(dir.path(), "A", &mod_a);
        write_mod(dir.path(), "B", &before);
        let search = OleanSearchPath::new(vec![dir.path().to_path_buf()]);
        let err = load_closure_lazy_with_hook(&search, &["B"], &opts, threads, |_, wave| {
            if wave.wave_index == 0 {
                write_mod(dir.path(), "B", &after);
            }
            Ok(())
        })
        .expect_err("same-size import rewrite after discovery must be rejected");
        assert_eq!(err.code, "olean_changed_since_discovery", "{err:?}");
    }

    // Cover the two-phase streaming loader (`load_closure_lazy_with_two_phase_hooks`).
    {
        let dir = TempDir::new("toctou-imports-two-phase");
        write_mod(dir.path(), "A", &mod_a);
        write_mod(dir.path(), "B", &before);
        let search = OleanSearchPath::new(vec![dir.path().to_path_buf()]);
        let err = load_closure_lazy_with_two_phase_hooks(&search, &["B"], &opts, 1, |_, stage| {
            if let LazyWaveStage::Durable(ctx) = stage {
                if ctx.wave_index == 0 {
                    write_mod(dir.path(), "B", &after);
                }
            }
            Ok(())
        })
        .expect_err("two-phase streaming loader must reject same-size import rewrite");
        assert_eq!(err.code, "olean_changed_since_discovery", "{err:?}");
    }
}

#[test]
fn lazy_decode_rejects_private_sidecar_drift_and_toolchain_rewrite_after_discovery() {
    let mod_a = {
        let mut b = OleanBuilder::new();
        let sort_prop = b.ctor(3, &[1], &[0; 8]);
        let ax_p = b.axiom_entry(&["P"], sort_prop, false);
        let n_p = b.name(&["P"]);
        let e_p = b.ctor(4, &[n_p, 1], &[0; 8]);
        let ax_h = b.axiom_entry(&["H"], e_p, false);
        b.finish(&[], &[ax_p, ax_h])
    };
    let mod_b_pub = {
        let mut b = OleanBuilder::with_base(0x50000);
        let n_p = b.name(&["P"]);
        let e_p = b.ctor(4, &[n_p, 1], &[0; 8]);
        let ax_t = b.axiom_entry(&["T"], e_p, false);
        b.finish(&["A"], &[ax_t])
    };
    let mod_b_priv = {
        let mut b = OleanBuilder::with_base(0x90000);
        let n_p = b.name(&["P"]);
        let e_p = b.ctor(4, &[n_p, 1], &[0; 8]);
        let n_h = b.name(&["H"]);
        let e_h = b.ctor(4, &[n_h, 1], &[0; 8]);
        let thm_t = b.theorem_entry(&["T"], e_p, e_h);
        b.finish(&["A"], &[thm_t])
    };
    let opts = LazyLoadOptions {
        base: LoadOptions::default(),
        wave_budget_bytes: 1, // force A in wave 0, B in wave 1
        include_private: true,
        prefetch_next_wave: false,
    };

    // Untampered control: valid `.olean` + `.olean.private` loads cleanly and loads private part.
    {
        let dir = TempDir::new("toctou-private-control");
        write_mod(dir.path(), "A", &mod_a);
        write_mod(dir.path(), "B", &mod_b_pub);
        write_mod_ext(dir.path(), "B", "olean.private", &mod_b_priv);
        let search = OleanSearchPath::new(vec![dir.path().to_path_buf()]);
        let (_arena, summary) =
            load_closure_lazy_with_two_phase_hooks(&search, &["B"], &opts, 1, |_, _| Ok(()))
                .expect("untampered public + private closure must succeed");
        assert_eq!(summary.private_files_loaded, 1);
    }

    // Disappearing `.olean.private` between discovery and wave 1 decode must fail closed
    // (never silently fall back to public-only decode!).
    {
        let dir = TempDir::new("toctou-private-removed");
        write_mod(dir.path(), "A", &mod_a);
        write_mod(dir.path(), "B", &mod_b_pub);
        write_mod_ext(dir.path(), "B", "olean.private", &mod_b_priv);
        let search = OleanSearchPath::new(vec![dir.path().to_path_buf()]);
        let err = load_closure_lazy_with_two_phase_hooks(&search, &["B"], &opts, 1, |_, stage| {
            if let LazyWaveStage::Durable(ctx) = stage {
                if ctx.wave_index == 0 {
                    fs::remove_file(dir.path().join("B.olean.private")).unwrap();
                }
            }
            Ok(())
        })
        .expect_err("deleted .olean.private after discovery must not fall back silently");
        assert_eq!(err.code, "olean_changed_since_discovery", "{err:?}");
    }

    // Newly appearing `.olean.private` between discovery and wave 1 decode must also fail closed.
    {
        let dir = TempDir::new("toctou-private-added");
        write_mod(dir.path(), "A", &mod_a);
        write_mod(dir.path(), "B", &mod_b_pub);
        let search = OleanSearchPath::new(vec![dir.path().to_path_buf()]);
        let err = load_closure_lazy_with_hook(&search, &["B"], &opts, 1, |_, wave| {
            if wave.wave_index == 0 {
                write_mod_ext(dir.path(), "B", "olean.private", &mod_b_priv);
            }
            Ok(())
        })
        .expect_err("newly appearing .olean.private after discovery must be rejected");
        assert_eq!(err.code, "olean_changed_since_discovery", "{err:?}");
    }

    // Same-size toolchain header rewrite between discovery and decode must be rejected.
    {
        let dir = TempDir::new("toctou-toolchain-rewrite");
        write_mod(dir.path(), "A", &mod_a);
        write_mod(dir.path(), "B", &mod_b_pub);
        let mut mutated = mod_b_pub.clone();
        assert_eq!(mutated[12], b'0');
        mutated[12] = b'1'; // "4.36.0" -> "4.36.1" (identical byte length & imports)
        let search = OleanSearchPath::new(vec![dir.path().to_path_buf()]);
        let err = load_closure_lazy_with_two_phase_hooks(&search, &["B"], &opts, 1, |_, stage| {
            if let LazyWaveStage::Durable(ctx) = stage {
                if ctx.wave_index == 0 {
                    write_mod(dir.path(), "B", &mutated);
                }
            }
            Ok(())
        })
        .expect_err("same-size toolchain rewrite after discovery must be rejected");
        assert_eq!(err.code, "olean_changed_since_discovery", "{err:?}");
    }
}

#[test]
fn issue267_two_phase_wave_omega_theorem_with_dependent_sibling_rejects_without_hanging() {
    // Regression test for Issue #267 (defense-in-depth inside `verify_wave_theorems_with_extras`):
    // Construct a two-phase wave containing:
    //   - `T1 : MyFalse := (fun x : MyFalse => x x) (fun x : MyFalse => x x)` (acyclic, closed, ill-typed omega)
    //   - `T2` referencing `T1` (directly OR transitively via durable `def D : MyFalse := T1`) inside
    //     a non-Prop `MyFalse.rec` major premise (`Eq Bool (MyFalse.rec ... T1) Bool.true`).
    // Without dependency-ordered scheduling in `verify_wave_theorems_with_extras`, checking `T2`
    // before `T1` completes can delta-unfold unverified `T1.val = omega` and hang forever!
    // With sub-DAG scheduling, `T1` MUST run before `T2`, fail fast, and cancel `T2` cleanly.
    let build_wave_arena = |via_durable_def: bool, valid_positive_control: bool| {
        let mut a = GlobalArena::new();
        let prop = a.intern_sort(LevelId::ZERO);
        let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = a.intern_sort(l1);
        let u_n = a.intern_name_str(NameId::ANONYMOUS, "u");
        let u1_n = a.intern_name_str(NameId::ANONYMOUS, "u_1");
        let lu = a.intern_level(LevelNode::Param(u_n));
        let lu1 = a.intern_level(LevelNode::Param(u1_n));
        let sort_u = a.intern_sort(lu);
        let sort_u1 = a.intern_sort(lu1);
        let b0 = a.intern_bvar(0);
        let b1 = a.intern_bvar(1);
        let b2 = a.intern_bvar(2);
        let b3 = a.intern_bvar(3);
        let b4 = a.intern_bvar(4);

        // 1. Eq inductive block
        let eq_n = a.intern_name_str(NameId::ANONYMOUS, "Eq");
        let refl_n = a.intern_name_str(eq_n, "refl");
        let eq_rec_n = a.intern_name_str(eq_n, "rec");
        let eq_u = a.intern_const(eq_n, &[lu]);
        let refl_u = a.intern_const(refl_n, &[lu]);
        let eq_ty = {
            let t = a.intern_forall(NameId::ANONYMOUS, b1, prop, BinderInfo::Default);
            let t = a.intern_forall(NameId::ANONYMOUS, b0, t, BinderInfo::Default);
            a.intern_forall(NameId::ANONYMOUS, sort_u, t, BinderInfo::Default)
        };
        let refl_ret = {
            let t = a.intern_app(eq_u, b1);
            let t = a.intern_app(t, b0);
            a.intern_app(t, b0)
        };
        let refl_ty = {
            let t = a.intern_forall(NameId::ANONYMOUS, b0, refl_ret, BinderInfo::Default);
            a.intern_forall(NameId::ANONYMOUS, sort_u, t, BinderInfo::Default)
        };
        let eq_in_mot = {
            let t = a.intern_app(eq_u, b2);
            let t = a.intern_app(t, b1);
            a.intern_app(t, b0)
        };
        let mot_ty = {
            let t = a.intern_forall(NameId::ANONYMOUS, eq_in_mot, sort_u1, BinderInfo::Default);
            a.intern_forall(NameId::ANONYMOUS, b1, t, BinderInfo::Default)
        };
        let refl_in_minor = {
            let t = a.intern_app(refl_u, b2);
            a.intern_app(t, b1)
        };
        let minor_ty = {
            let t = a.intern_app(b0, b1);
            a.intern_app(t, refl_in_minor)
        };
        let eq_major = {
            let t = a.intern_app(eq_u, b4);
            let t = a.intern_app(t, b3);
            a.intern_app(t, b0)
        };
        let eq_rec_ret = {
            let t = a.intern_app(b3, b1);
            a.intern_app(t, b0)
        };
        let eq_rec_ty = {
            let t = a.intern_forall(NameId::ANONYMOUS, eq_major, eq_rec_ret, BinderInfo::Default);
            let t = a.intern_forall(NameId::ANONYMOUS, b3, t, BinderInfo::Default);
            let t = a.intern_forall(NameId::ANONYMOUS, minor_ty, t, BinderInfo::Default);
            let t = a.intern_forall(NameId::ANONYMOUS, mot_ty, t, BinderInfo::Default);
            let t = a.intern_forall(NameId::ANONYMOUS, b0, t, BinderInfo::Default);
            a.intern_forall(NameId::ANONYMOUS, sort_u, t, BinderInfo::Default)
        };
        let eq_rhs = {
            let t = a.intern_lam(NameId::ANONYMOUS, minor_ty, b0, BinderInfo::Default);
            let t = a.intern_lam(NameId::ANONYMOUS, mot_ty, t, BinderInfo::Default);
            let t = a.intern_lam(NameId::ANONYMOUS, b0, t, BinderInfo::Default);
            a.intern_lam(NameId::ANONYMOUS, sort_u, t, BinderInfo::Default)
        };
        a.push_inductive_block(
            vec![InductiveInfo {
                name: eq_n,
                level_params: Box::new([u_n]),
                ty: eq_ty,
                num_params: 2,
                num_indices: 1,
                all: Box::new([eq_n]),
                ctors: Box::new([refl_n]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: refl_n,
                level_params: Box::new([u_n]),
                ty: refl_ty,
                indep_ind: eq_n,
                cidx: 0,
                num_params: 2,
                num_fields: 0,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: eq_rec_n,
                level_params: Box::new([u1_n, u_n]),
                ty: eq_rec_ty,
                all: Box::new([eq_n]),
                num_params: 2,
                num_indices: 1,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: refl_n,
                    nfields: 0,
                    rhs: eq_rhs,
                }]),
                k: true,
                is_unsafe: false,
            }],
        );

        // 2. Bool inductive block
        let bool_n = a.intern_name_str(NameId::ANONYMOUS, "Bool");
        let false_n = a.intern_name_str(bool_n, "false");
        let true_n = a.intern_name_str(bool_n, "true");
        let bool_rec_n = a.intern_name_str(bool_n, "rec");
        let bc = a.intern_const(bool_n, &[]);
        let fc = a.intern_const(false_n, &[]);
        let tc = a.intern_const(true_n, &[]);
        let b_mot = a.intern_forall(NameId::ANONYMOUS, bc, sort_u, BinderInfo::Default);
        let b_mf = a.intern_app(b0, fc);
        let b_mt = a.intern_app(b1, tc);
        let b_ret = a.intern_app(b3, b0);
        let b_rec_ty = {
            let t = a.intern_forall(NameId::ANONYMOUS, bc, b_ret, BinderInfo::Default);
            let t = a.intern_forall(NameId::ANONYMOUS, b_mt, t, BinderInfo::Default);
            let t = a.intern_forall(NameId::ANONYMOUS, b_mf, t, BinderInfo::Default);
            a.intern_forall(NameId::ANONYMOUS, b_mot, t, BinderInfo::Default)
        };
        let b_rhs_f = {
            let t = a.intern_lam(NameId::ANONYMOUS, b_mt, b1, BinderInfo::Default);
            let t = a.intern_lam(NameId::ANONYMOUS, b_mf, t, BinderInfo::Default);
            a.intern_lam(NameId::ANONYMOUS, b_mot, t, BinderInfo::Default)
        };
        let b_rhs_t = {
            let t = a.intern_lam(NameId::ANONYMOUS, b_mt, b0, BinderInfo::Default);
            let t = a.intern_lam(NameId::ANONYMOUS, b_mf, t, BinderInfo::Default);
            a.intern_lam(NameId::ANONYMOUS, b_mot, t, BinderInfo::Default)
        };
        a.push_inductive_block(
            vec![InductiveInfo {
                name: bool_n,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([bool_n]),
                ctors: Box::new([false_n, true_n]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![
                ConstructorInfo {
                    name: false_n,
                    level_params: Box::new([]),
                    ty: bc,
                    indep_ind: bool_n,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 0,
                    is_unsafe: false,
                },
                ConstructorInfo {
                    name: true_n,
                    level_params: Box::new([]),
                    ty: bc,
                    indep_ind: bool_n,
                    cidx: 1,
                    num_params: 0,
                    num_fields: 0,
                    is_unsafe: false,
                },
            ],
            vec![RecursorInfo {
                name: bool_rec_n,
                level_params: Box::new([u_n]),
                ty: b_rec_ty,
                all: Box::new([bool_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                rules: Box::new([
                    RecursorRule {
                        ctor: false_n,
                        nfields: 0,
                        rhs: b_rhs_f,
                    },
                    RecursorRule {
                        ctor: true_n,
                        nfields: 0,
                        rhs: b_rhs_t,
                    },
                ]),
                k: false,
                is_unsafe: false,
            }],
        );

        // 3. `False : Prop` (0 constructors, `k = false`, subsingleton elimination into `Sort u`)
        //    so `False.rec.{1} (fun _ => Bool) major : Bool` MUST evaluate its major premise in
        //    WHNF (`DeltaMode::Full`), exposing any unverified `Decl::Theorem` body (`omega`).
        let false_ind_n = a.intern_name_str(NameId::ANONYMOUS, "MyFalse");
        let false_rec_n = a.intern_name_str(false_ind_n, "rec");
        let false_ind_c = a.intern_const(false_ind_n, &[]);
        let f_mot = a.intern_forall(NameId::ANONYMOUS, false_ind_c, sort_u, BinderInfo::Default);
        let f_ret = a.intern_app(b1, b0);
        let f_rec_ty = {
            let t = a.intern_forall(NameId::ANONYMOUS, false_ind_c, f_ret, BinderInfo::Default);
            a.intern_forall(NameId::ANONYMOUS, f_mot, t, BinderInfo::Default)
        };
        a.push_inductive_block(
            vec![InductiveInfo {
                name: false_ind_n,
                level_params: Box::new([]),
                ty: prop,
                num_params: 0,
                num_indices: 0,
                all: Box::new([false_ind_n]),
                ctors: Box::new([]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![],
            vec![RecursorInfo {
                name: false_rec_n,
                level_params: Box::new([u_n]),
                ty: f_rec_ty,
                all: Box::new([false_ind_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 0,
                rules: Box::new([]),
                k: false,
                is_unsafe: false,
            }],
        );

        let p_n = a.intern_name_str(NameId::ANONYMOUS, "P");
        let p_ax_n = a.intern_name_str(NameId::ANONYMOUS, "pAx");
        a.push_decl(Decl::Axiom {
            name: p_n,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });
        let p_c = a.intern_const(p_n, &[]);
        a.push_decl(Decl::Axiom {
            name: p_ax_n,
            level_params: Box::new([]),
            ty: p_c,
            is_unsafe: false,
        });
        let p_ax_c = a.intern_const(p_ax_n, &[]);

        // 4. Phase A2 durable wave declarations: T1 stub, optional durable def D := T1, T2 stub.
        let t1_n = a.intern_name_str(NameId::ANONYMOUS, "T1");
        let t2_n = a.intern_name_str(NameId::ANONYMOUS, "T2");
        let t1_ty = if valid_positive_control {
            p_c
        } else {
            false_ind_c
        };
        let slot_t1 = a.num_decls();
        a.push_decl(Decl::Axiom {
            name: t1_n,
            level_params: Box::new([]),
            ty: t1_ty,
            is_unsafe: false,
        });
        let t1_c = a.intern_const(t1_n, &[]);

        let major_expr = if via_durable_def {
            let d_n = a.intern_name_str(NameId::ANONYMOUS, "D");
            a.push_decl(Decl::Definition {
                name: d_n,
                level_params: Box::new([]),
                ty: t1_ty,
                val: t1_c,
                hints: ReducibilityHints::Abbrev,
                safety: DefinitionSafety::Safe,
                all: Box::new([d_n]),
            });
            a.intern_const(d_n, &[])
        } else {
            t1_c
        };

        let eq1 = a.intern_const(eq_n, &[l1]);
        let refl1 = a.intern_const(refl_n, &[l1]);
        let eq0 = a.intern_const(eq_n, &[LevelId::ZERO]);
        let refl0 = a.intern_const(refl_n, &[LevelId::ZERO]);
        let (t2_ty, t2_val) = if valid_positive_control {
            // Proof-irrelevant Prop equality (`Eq.{0} P major_expr pAx`) so the positive control
            // stays valid even when `whnf.rs` forbids unfolding `Decl::Theorem`.
            let ty = {
                let t = a.intern_app(eq0, p_c);
                let t = a.intern_app(t, major_expr);
                a.intern_app(t, p_ax_c)
            };
            let val = {
                let t = a.intern_app(refl0, p_c);
                a.intern_app(t, major_expr)
            };
            (ty, val)
        } else {
            // Non-Prop eliminator (`MyFalse.rec.{1} (fun _ => Bool) major_expr : Bool`)
            // which forces WHNF (`DeltaMode::Full`) on `major_expr` -> `T1` when checking `T2`.
            let f_rec1 = a.intern_const(false_rec_n, &[l1]);
            let mot_bool = a.intern_lam(NameId::ANONYMOUS, false_ind_c, bc, BinderInfo::Default);
            let elim = {
                let t = a.intern_app(f_rec1, mot_bool);
                a.intern_app(t, major_expr)
            };
            let ty = {
                let t = a.intern_app(eq1, bc);
                let t = a.intern_app(t, elim);
                a.intern_app(t, tc)
            };
            let val = {
                let t = a.intern_app(refl1, bc);
                a.intern_app(t, tc)
            };
            (ty, val)
        };

        let slot_t2 = a.num_decls();
        a.push_decl(Decl::Axiom {
            name: t2_n,
            level_params: Box::new([]),
            ty: t2_ty,
            is_unsafe: false,
        });

        // Phase B materialization helper values:
        let self_app = a.intern_app(b0, b0);
        let half_omega = a.intern_lam(
            NameId::ANONYMOUS,
            false_ind_c,
            self_app,
            BinderInfo::Default,
        );
        let omega = a.intern_app(half_omega, half_omega);
        let t1_val = if valid_positive_control {
            p_ax_c
        } else {
            omega
        };
        let t1_thm = Decl::Theorem {
            name: t1_n,
            level_params: Box::new([]),
            ty: t1_ty,
            val: t1_val,
            all: Box::new([t1_n]),
        };
        let t2_thm = Decl::Theorem {
            name: t2_n,
            level_params: Box::new([]),
            ty: t2_ty,
            val: t2_val,
            all: Box::new([t2_n]),
        };

        (a, slot_t1, slot_t2, t1_thm, t2_thm)
    };

    // Negative cases: `T1.val = omega` + `T2` referencing `T1` (directly and via durable `def D`),
    // tested on both 1T and 4T with reversed `[slot_t2, slot_t1]` and `[slot_t1, slot_t2]`.
    for via_def in [false, true] {
        for threads in [1usize, 4] {
            for reversed in [true, false] {
                let (mut arena, slot_t1, slot_t2, t1_thm, t2_thm) =
                    build_wave_arena(via_def, false);
                let mut session = StreamingOleanSession::new(CheckConfig {
                    num_threads: threads,
                    policy: CheckPolicy::OleanLibrary,
                    cache_shard_limit: 256,
                    verify_cache_rate: 0,
                    session_budget_mib: 0,
                });
                let dur_out = session.verify_wave_durable(&arena, 0);
                assert!(
                    matches!(dur_out, KernelOutcome::Accepted),
                    "durable phase must accept stripped stubs, got {dur_out:?}"
                );
                arena.decls[slot_t1] = t1_thm;
                arena.decls[slot_t2] = t2_thm;
                let slots = if reversed {
                    vec![slot_t2, slot_t1]
                } else {
                    vec![slot_t1, slot_t2]
                };

                let (tx, rx) = mpsc::channel();
                std::thread::spawn(move || {
                    let out = session.verify_wave_theorems_with_extras(&arena, 0, &slots, &[]);
                    let _ = tx.send(out);
                });
                let out = rx
                    .recv_timeout(Duration::from_secs(5))
                    .unwrap_or_else(|_| {
                        panic!(
                            "verify_wave_theorems_with_extras hung (>5s) on omega T1 (via_def={via_def}, threads={threads}, reversed={reversed})"
                        )
                    });
                assert!(
                    matches!(
                        out,
                        KernelOutcome::Rejected(ref e)
                            if e.code == "FUNCTION_EXPECTED" && e.detail.contains("[decl=T1]")
                    ),
                    "expected fast Rejected(FUNCTION_EXPECTED) on T1 before T2 runs (via_def={via_def}, threads={threads}, reversed={reversed}), got {out:?}"
                );
            }
        }
    }

    // Cross-wave upgraded-base case (`has_upgraded_base == true`, `search_min_unit == 0`):
    // Wave 0 has `axiom T1 : MyFalse` and durable `def D : MyFalse := T1`.
    // Wave 1 upgrades `T1` (`slot < wave1_start`) to `omega` and adds `T2` referencing `D`.
    // `T1` MUST still be scheduled before `T2` through Wave 0's `D`, rejecting fast without hanging!
    {
        for threads in [1usize, 4] {
            let (mut arena, slot_t1, slot_t2, t1_thm, t2_thm) = build_wave_arena(true, false);
            // Split before `slot_t2`: Wave 0 = `0..slot_t2` (includes `T1` stub and durable `D`),
            // Wave 1 = `slot_t2..` (adds `T2` stub, then materializes upgraded `T1` + `T2`).
            let t2_stub = arena.decls.pop().expect("T2 stub");
            arena.decl_by_name.remove(&t2_stub.name());
            let wave1_start = arena.num_decls();
            assert_eq!(wave1_start, slot_t2);

            let mut session = StreamingOleanSession::new(CheckConfig {
                num_threads: threads,
                policy: CheckPolicy::OleanLibrary,
                cache_shard_limit: 256,
                verify_cache_rate: 0,
                session_budget_mib: 0,
            });
            assert!(matches!(
                session.verify_wave_durable(&arena, 0),
                KernelOutcome::Accepted
            ));
            assert!(matches!(
                session.verify_wave_theorems_with_extras(&arena, 0, &[], &[]),
                KernelOutcome::Accepted
            ));

            // Wave 1 durable: append `T2` stub.
            let t2_name = t2_stub.name();
            arena.decls.push(t2_stub);
            arena
                .decl_by_name
                .insert(t2_name, fast_lean_kernel::types::DeclId(slot_t2 as u32));
            assert!(matches!(
                session.verify_wave_durable(&arena, wave1_start),
                KernelOutcome::Accepted
            ));

            // Wave 1 theorem phase: upgrade Wave-0 `slot_t1` to `omega` and materialize `slot_t2`.
            arena.decls[slot_t1] = t1_thm;
            arena.decls[slot_t2] = t2_thm;
            let slots = vec![slot_t2, slot_t1];
            let (tx, rx) = mpsc::channel();
            std::thread::spawn(move || {
                let out =
                    session.verify_wave_theorems_with_extras(&arena, wave1_start, &slots, &[]);
                let _ = tx.send(out);
            });
            let out = rx
                .recv_timeout(Duration::from_secs(5))
                .unwrap_or_else(|_| {
                    panic!(
                        "cross-wave upgraded omega hung (>5s) in verify_wave_theorems_with_extras (threads={threads})"
                    )
                });
            assert!(
                matches!(
                    out,
                    KernelOutcome::Rejected(ref e)
                        if e.code == "FUNCTION_EXPECTED" && e.detail.contains("[decl=T1]")
                ),
                "cross-wave upgraded omega must reject T1 before T2 (threads={threads}), got {out:?}"
            );
        }
    }

    // Positive control: valid intra-wave theorem dependency chain (direct and via durable `def D`),
    // listed in reverse order `[slot_t2, slot_t1]`, MUST accept cleanly on 1T and 4T.
    for via_def in [false, true] {
        for threads in [1usize, 4] {
            let (mut arena, slot_t1, slot_t2, t1_thm, t2_thm) = build_wave_arena(via_def, true);
            let mut session = StreamingOleanSession::new(CheckConfig {
                num_threads: threads,
                policy: CheckPolicy::OleanLibrary,
                cache_shard_limit: 256,
                verify_cache_rate: 0,
                session_budget_mib: 0,
            });
            assert!(matches!(
                session.verify_wave_durable(&arena, 0),
                KernelOutcome::Accepted
            ));
            arena.decls[slot_t1] = t1_thm;
            arena.decls[slot_t2] = t2_thm;
            let out = session.verify_wave_theorems_with_extras(&arena, 0, &[slot_t2, slot_t1], &[]);
            assert!(
                matches!(out, KernelOutcome::Accepted),
                "valid intra-wave theorem chain must accept (via_def={via_def}, threads={threads}), got {out:?}"
            );
        }
    }
}

#[test]
fn issue267_two_phase_safe_checked_matches_eager_with_extra_theorems() {
    // Regression test for Issue #267 P1: `verify_wave_theorems_with_extras` MUST accumulate
    // `extra_theorems` into `stats.safe_checked` so `safe_checked_lazy == safe_checked_eager`
    // both within the same wave and across waves.
    let dir = TempDir::new("issue267-safe-checked-extra");
    let lib = dir.path();

    let base_bytes = {
        let mut b = OleanBuilder::new();
        let sort_prop = b.ctor(3, &[1], &[0; 8]);
        let ax_p = b.axiom_entry(&["P"], sort_prop, false);
        let n_p = b.name(&["P"]);
        let e_p = b.ctor(4, &[n_p, 1], &[0; 8]);
        let ax_h1 = b.axiom_entry(&["H1"], e_p, false);
        let ax_h2 = b.axiom_entry(&["H2"], e_p, false);
        let ax_h3 = b.axiom_entry(&["H3"], e_p, false);
        b.finish(&[], &[ax_p, ax_h1, ax_h2, ax_h3])
    };
    let mod_a_bytes = {
        let mut b = OleanBuilder::new();
        let n_p = b.name(&["P"]);
        let e_p = b.ctor(4, &[n_p, 1], &[0; 8]);
        let n_h1 = b.name(&["H1"]);
        let e_h1 = b.ctor(4, &[n_h1, 1], &[0; 8]);
        let thm1 = b.theorem_entry(&["DupOne"], e_p, e_h1);
        let thm2 = b.theorem_entry(&["DupTwo"], e_p, e_h1);
        b.finish(&["Base"], &[thm1, thm2])
    };
    let mod_b_bytes = {
        let mut b = OleanBuilder::new();
        let n_p = b.name(&["P"]);
        let e_p = b.ctor(4, &[n_p, 1], &[0; 8]);
        let n_h2 = b.name(&["H2"]);
        let e_h2 = b.ctor(4, &[n_h2, 1], &[0; 8]);
        let n_h3 = b.name(&["H3"]);
        let e_h3 = b.ctor(4, &[n_h3, 1], &[0; 8]);
        let thm1 = b.theorem_entry(&["DupOne"], e_p, e_h2);
        let thm2 = b.theorem_entry(&["DupTwo"], e_p, e_h3);
        b.finish(&["Base", "ModA"], &[thm1, thm2])
    };

    write_mod(lib, "Base", &base_bytes);
    write_mod(lib, "ModA", &mod_a_bytes);
    write_mod(lib, "ModB", &mod_b_bytes);
    let search = OleanSearchPath::new(vec![lib.to_path_buf()]);

    // 1. Eager reference count (contains 2 `extra_theorems` from `ModB`'s distinct proof bodies).
    let (mut eager_arena, _) =
        load_module_closure_with_private(&search, &["ModB"], LoadOptions::default(), 2)
            .expect("eager closure load");
    assert_eq!(
        eager_arena.extra_theorems.len(),
        2,
        "expected 2 distinct-body re-exported extra theorems"
    );
    topo_sort_olean_arena(&mut eager_arena).expect("topo sort");
    let (eager_out, eager_stats) = check_arena_with_config(
        &eager_arena,
        CheckConfig {
            num_threads: 2,
            policy: CheckPolicy::OleanLibrary,
            ..CheckConfig::default()
        },
    );
    assert!(matches!(eager_out, KernelOutcome::Accepted));
    assert_eq!(eager_stats.safe_checked, eager_arena.num_decls() + 2);

    // 2. Compare both same-wave (`64 MiB`) and cross-wave (`1 byte`) budgets for two-phase and
    //    single-phase streaming sessions against `eager_stats.safe_checked`.
    for wave_budget_bytes in [64 * 1024 * 1024u64, 1u64] {
        let opts = LazyLoadOptions {
            base: LoadOptions::default(),
            wave_budget_bytes,
            include_private: true,
            prefetch_next_wave: false,
        };

        let mut two_phase = StreamingOleanSession::new(CheckConfig {
            num_threads: 2,
            policy: CheckPolicy::OleanLibrary,
            ..CheckConfig::default()
        });
        let mut saw_extra = 0usize;
        load_closure_lazy_with_two_phase_hooks(&search, &["ModB"], &opts, 2, |a, stage| {
            match stage {
                LazyWaveStage::Durable(dctx) => {
                    let out = two_phase.verify_wave_durable(a, dctx.wave_decl_start);
                    assert!(matches!(out, KernelOutcome::Accepted), "durable: {out:?}");
                }
                LazyWaveStage::Theorems(tctx) => {
                    saw_extra += tctx.extra_theorems.len();
                    let out = two_phase.verify_wave_theorems_with_extras(
                        a,
                        tctx.wave_decl_start,
                        tctx.materialized_theorem_slots,
                        tctx.extra_theorems,
                    );
                    assert!(matches!(out, KernelOutcome::Accepted), "theorems: {out:?}");
                }
            }
            Ok(())
        })
        .expect("two-phase lazy verification");
        assert_eq!(saw_extra, 2);
        assert_eq!(
            two_phase.stats().safe_checked,
            eager_stats.safe_checked,
            "two-phase safe_checked must equal eager safe_checked (budget={wave_budget_bytes})"
        );

        let mut single_phase = StreamingOleanSession::new(CheckConfig {
            num_threads: 2,
            policy: CheckPolicy::OleanLibrary,
            ..CheckConfig::default()
        });
        load_closure_lazy_with_hook(&search, &["ModB"], &opts, 2, |a, ctx| {
            let out = single_phase.verify_wave_with_extras(
                a,
                ctx.wave_decl_start,
                ctx.materialized_theorem_slots,
                ctx.extra_theorems,
            );
            assert!(matches!(out, KernelOutcome::Accepted), "single: {out:?}");
            Ok(())
        })
        .expect("single-phase lazy verification");
        assert_eq!(
            single_phase.stats().safe_checked,
            eager_stats.safe_checked,
            "single-phase safe_checked must equal eager safe_checked (budget={wave_budget_bytes})"
        );
    }
}

fn read_rss_mib() -> (f64, f64) {
    let mut rss = 0.0;
    let mut hwm = 0.0;
    if let Ok(text) = fs::read_to_string("/proc/self/status") {
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                if let Some(kb) = rest
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse::<f64>().ok())
                {
                    rss = kb / 1024.0;
                }
            } else if let Some(rest) = line.strip_prefix("VmHWM:") {
                if let Some(kb) = rest
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse::<f64>().ok())
                {
                    hwm = kb / 1024.0;
                }
            }
        }
    }
    (rss, hwm)
}

#[test]
#[ignore = "requires local Lean 4.36.0 olean library via FLK_LAZY_BENCH_LIB"]
fn bench_real_corpus_lazy_reclaim_and_stripped_soundness() {
    let lib_dir = PathBuf::from(env::var("FLK_LAZY_BENCH_LIB").expect("set FLK_LAZY_BENCH_LIB"));
    let module = env::var("FLK_LAZY_BENCH_MOD").unwrap_or_else(|_| "Init".to_string());
    let mode = env::var("FLK_LAZY_BENCH_MODE").unwrap_or_else(|_| "stream".to_string());
    let wave_mb: u64 = env::var("FLK_LAZY_WAVE_MB")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(24);
    let verify_stripped = env::var("FLK_LAZY_VERIFY_STRIPPED").as_deref() == Ok("1");

    let search = OleanSearchPath::new(vec![lib_dir]);
    match mode.as_str() {
        "eager" => {
            let (mut arena, sum) = load_module_closure_with_private(
                &search,
                &[module.as_str()],
                LoadOptions::default(),
                8,
            )
            .expect("eager closure load");
            let (rss_load, hwm_load) = read_rss_mib();
            let mut check_s = 0.0;
            if verify_stripped {
                let t0 = std::time::Instant::now();
                topo_sort_olean_arena(&mut arena).expect("topo");
                let (out, _) = check_arena_with_config(
                    &arena,
                    CheckConfig {
                        num_threads: 8,
                        policy: CheckPolicy::OleanLibrary,
                        ..CheckConfig::default()
                    },
                );
                check_s = t0.elapsed().as_secs_f64();
                assert!(
                    matches!(out, KernelOutcome::Accepted),
                    "eager check failed: {out:?}"
                );
            }
            let (rss_end, hwm_end) = read_rss_mib();
            println!(
                "MODE=eager MOD={} modules={} decls={} exprs={} load_s={:.3} check_s={:.3} rss_load_mib={:.1} hwm_load_mib={:.1} rss_end_mib={:.1} hwm_end_mib={:.1}",
                module,
                sum.modules,
                arena.num_decls(),
                arena.num_exprs(),
                sum.elapsed.as_secs_f64(),
                check_s,
                rss_load,
                hwm_load,
                rss_end,
                hwm_end,
            );
        }
        "stream" => {
            let threads: usize = env::var("FLK_LAZY_THREADS")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(4);
            let opts = LazyLoadOptions {
                base: LoadOptions::default(),
                wave_budget_bytes: wave_mb * 1024 * 1024,
                include_private: true,
                prefetch_next_wave: false,
            };
            let mut session = StreamingOleanSession::new(CheckConfig {
                num_threads: threads,
                policy: CheckPolicy::OleanLibrary,
                ..CheckConfig::default()
            });
            let (_arena, sum) = load_closure_lazy_with_two_phase_hooks(
                &search,
                &[module.as_str()],
                &opts,
                threads,
                |a, stage| match stage {
                    LazyWaveStage::Durable(dctx) => {
                        let out = session.verify_wave_durable(a, dctx.wave_decl_start);
                        assert!(
                            matches!(out, KernelOutcome::Accepted),
                            "stream durable wave {} failed: {out:?}",
                            dctx.wave_index
                        );
                        Ok(())
                    }
                    LazyWaveStage::Theorems(tctx) => {
                        let out = session.verify_wave_theorems_with_extras(
                            a,
                            tctx.wave_decl_start,
                            tctx.materialized_theorem_slots,
                            tctx.extra_theorems,
                        );
                        assert!(
                            matches!(out, KernelOutcome::Accepted),
                            "stream theorem wave {} failed: {out:?}",
                            tctx.wave_index
                        );
                        Ok(())
                    }
                },
            )
            .expect("stream lazy verify");
            let (rss_end, hwm_end) = read_rss_mib();
            let st = session.stats();
            println!(
                "MODE=stream MOD={} threads={} waves={} wave_mb={} modules={} decls={} safe_checked={} thms_stripped={} retained_exprs={} peak_exprs={} reclaimed_exprs={} load_s={:.3} check_s={:.3} cache_hits={} rss_end_mib={:.1} hwm_end_mib={:.1}",
                module,
                threads,
                sum.waves,
                wave_mb,
                sum.modules,
                sum.total_decls,
                st.safe_checked,
                sum.theorems_verified_and_stripped,
                sum.retained_expr_nodes,
                sum.peak_expr_nodes,
                sum.total_exprs_reclaimed,
                sum.loading_time.as_secs_f64(),
                st.check_time.as_secs_f64(),
                st.cache_stats.hits,
                rss_end,
                hwm_end,
            );
        }
        other => {
            panic!(
                "unsupported FLK_LAZY_BENCH_MODE={other:?}: supported modes are \"stream\" (default, full proof verification) and \"eager\"; empty-hook \"lazy\" mode is forbidden"
            );
        }
    }
}

#[test]
fn p0_1_streaming_session_multi_wave_persisted_inductive_result_level_soundness() {
    use fast_lean_kernel::types::{
        ConstructorInfo, ExprId, InductiveInfo, RecursorInfo, RecursorRule,
    };

    fn mk_pi(a: &mut GlobalArena, binders: &[(NameId, ExprId)], ret: ExprId) -> ExprId {
        let mut cur = ret;
        for &(name, ty) in binders.iter().rev() {
            cur = a.intern_forall(name, ty, cur, BinderInfo::Default);
        }
        cur
    }

    fn mk_lam(a: &mut GlobalArena, binders: &[(NameId, ExprId)], body: ExprId) -> ExprId {
        let mut cur = body;
        for &(name, ty) in binders.iter().rev() {
            cur = a.intern_lam(name, ty, cur, BinderInfo::Default);
        }
        cur
    }

    fn mk_app(a: &mut GlobalArena, f: ExprId, args: &[ExprId]) -> ExprId {
        let mut cur = f;
        for &arg in args {
            cur = a.intern_app(cur, arg);
        }
        cur
    }

    struct Ids {
        nu: NameId,
        n_box: NameId,
        n_bmk: NameId,
        n_brec: NameId,
        n_myprop: NameId,
        n_bool: NameId,
        n_b_true: NameId,
        n_b_false: NameId,
        n_nat: NameId,
        n_zero: NameId,
        n_succ: NameId,
        n_eq: NameId,
        n_refl: NameId,
    }

    fn build_wave0_arena() -> (GlobalArena, Ids) {
        let mut a = GlobalArena::new();
        let prop = a.intern_sort(LevelId::ZERO);
        let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
        let sort1 = a.intern_sort(l1);
        let nu = a.intern_name_str(NameId::ANONYMOUS, "u");
        let nu1 = a.intern_name_str(NameId::ANONYMOUS, "u_1");
        let lu = a.intern_level(LevelNode::Param(nu));
        let lu1 = a.intern_level(LevelNode::Param(nu1));
        let type_u = a.intern_level(LevelNode::Succ(lu));
        let sort_u = a.intern_sort(lu);
        let sort_type_u = a.intern_sort(type_u);
        let sort_u1 = a.intern_sort(lu1);

        let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
        let ny = a.intern_name_str(NameId::ANONYMOUS, "y");
        let b0 = a.intern_bvar(0);
        let b1 = a.intern_bvar(1);
        let b2 = a.intern_bvar(2);
        let b3 = a.intern_bvar(3);
        let b4 = a.intern_bvar(4);

        // 1. `MyProp : Prop | MyProp.intro : MyProp`
        let n_myprop = a.intern_name_str(NameId::ANONYMOUS, "MyProp");
        let n_mp_intro = a.intern_name_str(n_myprop, "intro");
        let n_mp_rec = a.intern_name_str(n_myprop, "rec");
        let myprop_c = a.intern_const(n_myprop, &[]);
        let mp_intro_c = a.intern_const(n_mp_intro, &[]);
        let mp_mot_ty = a.intern_forall(nx, myprop_c, sort_u, BinderInfo::Default);
        let mp_m_intro = a.intern_app(b0, mp_intro_c);
        let mp_m_t = a.intern_app(b2, b0);
        let mp_rec_ty = mk_pi(
            &mut a,
            &[(nx, mp_mot_ty), (nx, mp_m_intro), (nx, myprop_c)],
            mp_m_t,
        );
        let mp_rhs = mk_lam(&mut a, &[(nx, mp_mot_ty), (nx, mp_m_intro)], b0);
        a.push_inductive_block(
            vec![InductiveInfo {
                name: n_myprop,
                level_params: Box::new([]),
                ty: prop,
                num_params: 0,
                num_indices: 0,
                all: Box::new([n_myprop]),
                ctors: Box::new([n_mp_intro]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: n_mp_intro,
                level_params: Box::new([]),
                ty: myprop_c,
                indep_ind: n_myprop,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: n_mp_rec,
                level_params: Box::new([nu]),
                ty: mp_rec_ty,
                all: Box::new([n_myprop]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: n_mp_intro,
                    nfields: 0,
                    rhs: mp_rhs,
                }]),
                k: true,
                is_unsafe: false,
            }],
        );

        // 2. `Bool : Type 0 | Bool.true | Bool.false`
        let n_bool = a.intern_name_str(NameId::ANONYMOUS, "Bool");
        let n_b_true = a.intern_name_str(n_bool, "true");
        let n_b_false = a.intern_name_str(n_bool, "false");
        let n_b_rec = a.intern_name_str(n_bool, "rec");
        let bool_c = a.intern_const(n_bool, &[]);
        let b_true_c = a.intern_const(n_b_true, &[]);
        let b_false_c = a.intern_const(n_b_false, &[]);
        let b_mot_ty = a.intern_forall(nx, bool_c, sort_u, BinderInfo::Default);
        let b_m_true = a.intern_app(b0, b_true_c);
        let b_m_false = a.intern_app(b1, b_false_c);
        let b_m_t = a.intern_app(b3, b0);
        let b_rec_ty = mk_pi(
            &mut a,
            &[
                (nx, b_mot_ty),
                (nx, b_m_true),
                (nx, b_m_false),
                (nx, bool_c),
            ],
            b_m_t,
        );
        let b_rhs_true = mk_lam(
            &mut a,
            &[(nx, b_mot_ty), (nx, b_m_true), (nx, b_m_false)],
            b1,
        );
        let b_rhs_false = mk_lam(
            &mut a,
            &[(nx, b_mot_ty), (nx, b_m_true), (nx, b_m_false)],
            b0,
        );
        a.push_inductive_block(
            vec![InductiveInfo {
                name: n_bool,
                level_params: Box::new([]),
                ty: sort1,
                num_params: 0,
                num_indices: 0,
                all: Box::new([n_bool]),
                ctors: Box::new([n_b_true, n_b_false]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![
                ConstructorInfo {
                    name: n_b_true,
                    level_params: Box::new([]),
                    ty: bool_c,
                    indep_ind: n_bool,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 0,
                    is_unsafe: false,
                },
                ConstructorInfo {
                    name: n_b_false,
                    level_params: Box::new([]),
                    ty: bool_c,
                    indep_ind: n_bool,
                    cidx: 1,
                    num_params: 0,
                    num_fields: 0,
                    is_unsafe: false,
                },
            ],
            vec![RecursorInfo {
                name: n_b_rec,
                level_params: Box::new([nu]),
                ty: b_rec_ty,
                all: Box::new([n_bool]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                rules: Box::new([
                    RecursorRule {
                        ctor: n_b_true,
                        nfields: 0,
                        rhs: b_rhs_true,
                    },
                    RecursorRule {
                        ctor: n_b_false,
                        nfields: 0,
                        rhs: b_rhs_false,
                    },
                ]),
                k: false,
                is_unsafe: false,
            }],
        );

        // 3. `Nat : Type 0 | Nat.zero | Nat.succ`
        let n_nat = a.intern_name_str(NameId::ANONYMOUS, "Nat");
        let n_zero = a.intern_name_str(n_nat, "zero");
        let n_succ = a.intern_name_str(n_nat, "succ");
        let n_nrec = a.intern_name_str(n_nat, "rec");
        let nat_c = a.intern_const(n_nat, &[]);
        let zero_c = a.intern_const(n_zero, &[]);
        let succ_c = a.intern_const(n_succ, &[]);
        let succ_ty = a.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);
        let nat_mot_ty = a.intern_forall(nx, nat_c, sort_u, BinderInfo::Default);
        let z_ty = a.intern_app(b0, zero_c);
        let succ_b1 = a.intern_app(succ_c, b1);
        let m_succ_b1 = a.intern_app(b3, succ_b1);
        let m_b2_b0 = a.intern_app(b2, b0);
        let s_ty = mk_pi(&mut a, &[(nx, nat_c), (ny, m_b2_b0)], m_succ_b1);
        let m_b0 = a.intern_app(b3, b0);
        let nrec_ty = mk_pi(
            &mut a,
            &[(nx, nat_mot_ty), (nx, z_ty), (nx, s_ty), (nx, nat_c)],
            m_b0,
        );
        let n_zero_rhs = mk_lam(&mut a, &[(nx, nat_mot_ty), (nx, z_ty), (nx, s_ty)], b1);
        let nrec_u = a.intern_const(n_nrec, &[lu]);
        let r_a4 = mk_app(&mut a, nrec_u, &[b3, b2, b1, b0]);
        let s_app = mk_app(&mut a, b1, &[b0, r_a4]);
        let n_succ_rhs = mk_lam(
            &mut a,
            &[(nx, nat_mot_ty), (nx, z_ty), (nx, s_ty), (nx, nat_c)],
            s_app,
        );
        a.push_inductive_block(
            vec![InductiveInfo {
                name: n_nat,
                level_params: Box::new([]),
                ty: sort1,
                num_params: 0,
                num_indices: 0,
                all: Box::new([n_nat]),
                ctors: Box::new([n_zero, n_succ]),
                num_nested: 0,
                is_rec: true,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![
                ConstructorInfo {
                    name: n_zero,
                    level_params: Box::new([]),
                    ty: nat_c,
                    indep_ind: n_nat,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 0,
                    is_unsafe: false,
                },
                ConstructorInfo {
                    name: n_succ,
                    level_params: Box::new([]),
                    ty: succ_ty,
                    indep_ind: n_nat,
                    cidx: 1,
                    num_params: 0,
                    num_fields: 1,
                    is_unsafe: false,
                },
            ],
            vec![RecursorInfo {
                name: n_nrec,
                level_params: Box::new([nu]),
                ty: nrec_ty,
                all: Box::new([n_nat]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                rules: Box::new([
                    RecursorRule {
                        ctor: n_zero,
                        nfields: 0,
                        rhs: n_zero_rhs,
                    },
                    RecursorRule {
                        ctor: n_succ,
                        nfields: 1,
                        rhs: n_succ_rhs,
                    },
                ]),
                k: false,
                is_unsafe: false,
            }],
        );

        // 4. `PolyBox.{u} (α : Type u) : Type u | PolyBox.mk (val : α) : PolyBox.{u} α`
        let n_box = a.intern_name_str(NameId::ANONYMOUS, "PolyBox");
        let n_bmk = a.intern_name_str(n_box, "mk");
        let n_brec = a.intern_name_str(n_box, "rec");
        let box_u = a.intern_const(n_box, &[lu]);
        let bmk_u = a.intern_const(n_bmk, &[lu]);
        let box_ind_ty = a.intern_forall(nx, sort_type_u, sort_type_u, BinderInfo::Default);
        let box_b1 = a.intern_app(box_u, b1);
        let box_mk_ty = mk_pi(&mut a, &[(nx, sort_type_u), (ny, b0)], box_b1);
        let box_b0 = a.intern_app(box_u, b0);
        let box_mot_ty = a.intern_forall(nx, box_b0, sort_u1, BinderInfo::Default);
        let mk_app_val = mk_app(&mut a, bmk_u, &[b2, b0]);
        let minor_ret = a.intern_app(b1, mk_app_val);
        let box_minor_ty = a.intern_forall(ny, b1, minor_ret, BinderInfo::Default);
        let box_b2 = a.intern_app(box_u, b2);
        let box_rec_ret = a.intern_app(b2, b0);
        let box_rec_ty = mk_pi(
            &mut a,
            &[
                (nx, sort_type_u),
                (nx, box_mot_ty),
                (nx, box_minor_ty),
                (nx, box_b2),
            ],
            box_rec_ret,
        );
        let box_rhs_body = a.intern_app(b1, b0);
        let box_rhs = mk_lam(
            &mut a,
            &[
                (nx, sort_type_u),
                (nx, box_mot_ty),
                (nx, box_minor_ty),
                (ny, b2),
            ],
            box_rhs_body,
        );
        a.push_inductive_block(
            vec![InductiveInfo {
                name: n_box,
                level_params: Box::new([nu]),
                ty: box_ind_ty,
                num_params: 1,
                num_indices: 0,
                all: Box::new([n_box]),
                ctors: Box::new([n_bmk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: n_bmk,
                level_params: Box::new([nu]),
                ty: box_mk_ty,
                indep_ind: n_box,
                cidx: 0,
                num_params: 1,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: n_brec,
                level_params: Box::new([nu1, nu]),
                ty: box_rec_ty,
                all: Box::new([n_box]),
                num_params: 1,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: n_bmk,
                    nfields: 1,
                    rhs: box_rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );

        // 5. `Eq.{u} (α : Sort u) (a : α) : α → Prop | Eq.refl (a : α) : Eq.{u} α a a`
        let n_eq = a.intern_name_str(NameId::ANONYMOUS, "Eq");
        let n_refl = a.intern_name_str(n_eq, "refl");
        let n_eqrec = a.intern_name_str(n_eq, "rec");
        let eq_u = a.intern_const(n_eq, &[lu]);
        let refl_u = a.intern_const(n_refl, &[lu]);
        let eq_ty = mk_pi(&mut a, &[(nx, sort_u), (nx, b0), (nx, b1)], prop);
        let refl_ret = mk_app(&mut a, eq_u, &[b1, b0, b0]);
        let refl_ty = mk_pi(&mut a, &[(nx, sort_u), (nx, b0)], refl_ret);
        let eq_aab = mk_app(&mut a, eq_u, &[b2, b1, b0]);
        let eq_mot_ty = mk_pi(&mut a, &[(ny, b1), (nx, eq_aab)], sort_u1);
        let refl_aa = mk_app(&mut a, refl_u, &[b2, b1]);
        let eq_minor_ty = mk_app(&mut a, b0, &[b1, refl_aa]);
        let eq_abh = mk_app(&mut a, eq_u, &[b4, b3, b0]);
        let eq_ret = mk_app(&mut a, b3, &[b1, b0]);
        let eq_rec_ty = mk_pi(
            &mut a,
            &[
                (nx, sort_u),
                (nx, b0),
                (nx, eq_mot_ty),
                (nx, eq_minor_ty),
                (ny, b3),
                (nx, eq_abh),
            ],
            eq_ret,
        );
        let eq_rhs = mk_lam(
            &mut a,
            &[(nx, sort_u), (nx, b0), (nx, eq_mot_ty), (nx, eq_minor_ty)],
            b0,
        );
        a.push_inductive_block(
            vec![InductiveInfo {
                name: n_eq,
                level_params: Box::new([nu]),
                ty: eq_ty,
                num_params: 2,
                num_indices: 1,
                all: Box::new([n_eq]),
                ctors: Box::new([n_refl]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: n_refl,
                level_params: Box::new([nu]),
                ty: refl_ty,
                indep_ind: n_eq,
                cidx: 0,
                num_params: 2,
                num_fields: 0,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: n_eqrec,
                level_params: Box::new([nu1, nu]),
                ty: eq_rec_ty,
                all: Box::new([n_eq]),
                num_params: 2,
                num_indices: 1,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: n_refl,
                    nfields: 0,
                    rhs: eq_rhs,
                }]),
                k: true,
                is_unsafe: false,
            }],
        );

        (
            a,
            Ids {
                nu,
                n_box,
                n_bmk,
                n_brec,
                n_myprop,
                n_bool,
                n_b_true,
                n_b_false,
                n_nat,
                n_zero,
                n_succ,
                n_eq,
                n_refl,
            },
        )
    }

    let make_valid_wave1 = |a: &mut GlobalArena, ids: &Ids| {
        let lu = a.intern_level(LevelNode::Param(ids.nu));
        let type_u = a.intern_level(LevelNode::Succ(lu));
        let sort_type_u = a.intern_sort(type_u);
        let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
        let na = a.intern_name_str(NameId::ANONYMOUS, "α");
        let b0 = a.intern_bvar(0);
        let b1 = a.intern_bvar(1);
        let b2 = a.intern_bvar(2);

        let box_u = a.intern_const(ids.n_box, &[lu]);
        let bmk_u = a.intern_const(ids.n_bmk, &[lu]);
        let brec_up1_u = a.intern_const(ids.n_brec, &[type_u, lu]);
        let eq_up1 = a.intern_const(ids.n_eq, &[type_u]);
        let refl_up1 = a.intern_const(ids.n_refl, &[type_u]);
        let eq_0 = a.intern_const(ids.n_eq, &[LevelId::ZERO]);
        let refl_0 = a.intern_const(ids.n_refl, &[LevelId::ZERO]);
        let myprop_c = a.intern_const(ids.n_myprop, &[]);

        // `def polyUnbox.{u} (α : Type u) (p : PolyBox.{u} α) : α := PolyBox.rec.{u+1, u} α (fun _ => α) (fun a => a) p`
        let n_unbox = a.intern_name_str(NameId::ANONYMOUS, "polyUnbox");
        let box_b0 = a.intern_app(box_u, b0);
        let box_b1 = a.intern_app(box_u, b1);
        let unbox_ty = mk_pi(a, &[(na, sort_type_u), (nx, box_b0)], b1);
        let mot = a.intern_lam(nx, box_b1, b2, BinderInfo::Default);
        let minor = a.intern_lam(nx, b1, b0, BinderInfo::Default);
        let unbox_body = mk_app(a, brec_up1_u, &[b1, mot, minor, b0]);
        let unbox_val = mk_lam(a, &[(na, sort_type_u), (nx, box_b0)], unbox_body);
        a.push_decl(Decl::Definition {
            name: n_unbox,
            level_params: Box::new([ids.nu]),
            ty: unbox_ty,
            val: unbox_val,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_unbox]),
        });

        // `theorem wave1_poly_eta.{u} (α : Type u) (p : PolyBox.{u} α) :
        //    Eq.{u+1} (PolyBox.{u} α) (PolyBox.mk.{u} α (polyUnbox.{u} α p)) p := Eq.refl.{u+1} _ p`
        let n_thm_eta = a.intern_name_str(NameId::ANONYMOUS, "wave1_poly_eta");
        let unbox_u = a.intern_const(n_unbox, &[lu]);
        let unbox_app = mk_app(a, unbox_u, &[b1, b0]);
        let reboxed = mk_app(a, bmk_u, &[b1, unbox_app]);
        let eq_eta = mk_app(a, eq_up1, &[box_b1, reboxed, b0]);
        let eta_ty = mk_pi(a, &[(na, sort_type_u), (nx, box_b0)], eq_eta);
        let refl_eta = mk_app(a, refl_up1, &[box_b1, b0]);
        let eta_val = mk_lam(a, &[(na, sort_type_u), (nx, box_b0)], refl_eta);
        a.push_decl(Decl::Theorem {
            name: n_thm_eta,
            level_params: Box::new([ids.nu]),
            ty: eta_ty,
            val: eta_val,
            all: Box::new([n_thm_eta]),
        });

        // `theorem wave1_prop_irr (h1 h2 : MyProp) : Eq.{0} MyProp h1 h2 := Eq.refl.{0} MyProp h1`
        let n_thm_prop = a.intern_name_str(NameId::ANONYMOUS, "wave1_prop_irr");
        let eq_prop = mk_app(a, eq_0, &[myprop_c, b1, b0]);
        let prop_irr_ty = mk_pi(a, &[(nx, myprop_c), (nx, myprop_c)], eq_prop);
        let refl_prop = mk_app(a, refl_0, &[myprop_c, b1]);
        let prop_irr_val = mk_lam(a, &[(nx, myprop_c), (nx, myprop_c)], refl_prop);
        a.push_decl(Decl::Theorem {
            name: n_thm_prop,
            level_params: Box::new([]),
            ty: prop_irr_ty,
            val: prop_irr_val,
            all: Box::new([n_thm_prop]),
        });
    };

    // Wave 0 + Wave 1 accepted in a single multi-wave `StreamingOleanSession`.
    let (mut a, ids) = build_wave0_arena();
    let cfg = CheckConfig {
        num_threads: 2,
        policy: CheckPolicy::OleanLibrary,
        ..CheckConfig::default()
    };
    let mut session = StreamingOleanSession::new(cfg);
    let out0 = session.verify_wave(&a, 0, &[]);
    assert!(
        matches!(out0, KernelOutcome::Accepted),
        "wave0 failed: {out0:?}"
    );

    let w1_start = a.num_decls();
    make_valid_wave1(&mut a, &ids);
    let out1 = session.verify_wave(&a, w1_start, &[]);
    assert!(
        matches!(out1, KernelOutcome::Accepted),
        "wave1 failed: {out1:?}"
    );

    // Negative soundness checks in Wave 2 on fresh streaming sessions seeded with Wave 0+1:
    // forged `Bool.true = Bool.false`, `Nat.zero = Nat.succ Nat.zero`, and
    // `PolyBox.mk Bool true = PolyBox.mk Bool false` MUST all be REJECTED.
    for forge_kind in 0..3 {
        let (mut fa, fids) = build_wave0_arena();
        let mut f_sess = StreamingOleanSession::new(cfg);
        assert!(matches!(
            f_sess.verify_wave(&fa, 0, &[]),
            KernelOutcome::Accepted
        ));
        let f_w1 = fa.num_decls();
        make_valid_wave1(&mut fa, &fids);
        assert!(matches!(
            f_sess.verify_wave(&fa, f_w1, &[]),
            KernelOutcome::Accepted
        ));

        let f_w2 = fa.num_decls();
        let l1 = fa.intern_level(LevelNode::Succ(LevelId::ZERO));
        let eq_1 = fa.intern_const(fids.n_eq, &[l1]);
        let refl_1 = fa.intern_const(fids.n_refl, &[l1]);
        let n_forged = fa.intern_name_str(NameId::ANONYMOUS, "forged");
        let (ty_target, lhs, rhs) = match forge_kind {
            0 => (
                fa.intern_const(fids.n_bool, &[]),
                fa.intern_const(fids.n_b_true, &[]),
                fa.intern_const(fids.n_b_false, &[]),
            ),
            1 => {
                let nc = fa.intern_const(fids.n_nat, &[]);
                let zc = fa.intern_const(fids.n_zero, &[]);
                let sc = fa.intern_const(fids.n_succ, &[]);
                let one = fa.intern_app(sc, zc);
                (nc, zc, one)
            }
            _ => {
                let bool_c = fa.intern_const(fids.n_bool, &[]);
                let box_0 = fa.intern_const(fids.n_box, &[LevelId::ZERO]);
                let bmk_0 = fa.intern_const(fids.n_bmk, &[LevelId::ZERO]);
                let bt_c = fa.intern_const(fids.n_b_true, &[]);
                let bf_c = fa.intern_const(fids.n_b_false, &[]);
                let box_bool = fa.intern_app(box_0, bool_c);
                let bt = mk_app(&mut fa, bmk_0, &[bool_c, bt_c]);
                let bf = mk_app(&mut fa, bmk_0, &[bool_c, bf_c]);
                (box_bool, bt, bf)
            }
        };
        let forged_ty = mk_app(&mut fa, eq_1, &[ty_target, lhs, rhs]);
        let forged_val = mk_app(&mut fa, refl_1, &[ty_target, lhs]);
        fa.push_decl(Decl::Theorem {
            name: n_forged,
            level_params: Box::new([]),
            ty: forged_ty,
            val: forged_val,
            all: Box::new([n_forged]),
        });
        let out_forged = f_sess.verify_wave(&fa, f_w2, &[]);
        assert!(
            matches!(out_forged, KernelOutcome::Rejected(_)),
            "forged wave2 proof (kind={forge_kind}) MUST be rejected, got {out_forged:?}"
        );
    }
}

#[test]
fn phase2_lazy_one_wave_prefetch_and_uninterned_rollback_parity() {
    let dir = TempDir::new("phase2-prefetch-parity");
    let lib = dir.path();
    write_mod(
        lib,
        "M0",
        &OleanBuilder::build_chain_module(&[], Some("BaseP"), "BaseP", "M0", 6, 8),
    );
    write_mod(
        lib,
        "M1",
        &OleanBuilder::build_chain_module(&["M0"], None, "BaseP", "M1", 6, 16),
    );
    write_mod(
        lib,
        "M2",
        &OleanBuilder::build_chain_module(&["M1"], None, "BaseP", "M2", 6, 24),
    );
    write_mod(
        lib,
        "M3",
        &OleanBuilder::build_chain_module(&["M2"], None, "BaseP", "M3", 6, 32),
    );

    let search = OleanSearchPath::new(vec![lib.to_path_buf()]);
    let run_with_prefetch = |prefetch: bool| {
        let opts = LazyLoadOptions {
            base: LoadOptions::default(),
            wave_budget_bytes: 1, // 4 distinct waves
            include_private: true,
            prefetch_next_wave: prefetch,
        };
        let mut sess = StreamingOleanSession::new(CheckConfig {
            num_threads: 2,
            policy: CheckPolicy::OleanLibrary,
            ..CheckConfig::default()
        });
        load_closure_lazy_with_two_phase_hooks(&search, &["M3"], &opts, 2, |a, stage| {
            assert!(
                a.is_uninterned_exprs(),
                "lazy streaming arena must run in uninterned O(1)-rollback mode"
            );
            let out = match stage {
                LazyWaveStage::Durable(d) => sess.verify_wave_durable(a, d.wave_decl_start),
                LazyWaveStage::Theorems(t) => sess.verify_wave_theorems_with_extras(
                    a,
                    t.wave_decl_start,
                    t.materialized_theorem_slots,
                    t.extra_theorems,
                ),
            };
            match out {
                KernelOutcome::Accepted => Ok(()),
                KernelOutcome::Rejected(e) => Err(e),
                KernelOutcome::Declined(msg) => Err(KernelError::new("DECLINED", msg)),
            }
        })
        .expect("4-wave lazy check must succeed")
    };

    let (a_no_pf, s_no_pf) = run_with_prefetch(false);
    let (a_pf, s_pf) = run_with_prefetch(true);
    assert_eq!(s_no_pf.waves, 4);
    assert_eq!(s_pf.waves, 4);
    assert_eq!(s_no_pf.total_decls, s_pf.total_decls);
    assert_eq!(
        s_no_pf.theorems_verified_and_stripped,
        s_pf.theorems_verified_and_stripped
    );
    assert_eq!(s_no_pf.retained_expr_nodes, s_pf.retained_expr_nodes);
    assert_eq!(s_no_pf.total_exprs_reclaimed, s_pf.total_exprs_reclaimed);
    assert_eq!(a_no_pf.num_decls(), a_pf.num_decls());
    assert_eq!(a_no_pf.num_exprs(), a_pf.num_exprs());
}

/// Red-Before-Fix regression for IND-202(a):
/// Replacing a downstream `.olean` with an identical-size, identical-header file between
/// discovery (Wave 0) and Wave 1 decode MUST be rejected via `FileIdentity` TOCTOU checking.
#[cfg(unix)]
#[test]
fn ind202_lazy_same_size_atomic_replace_between_waves_rejected_by_file_identity() {
    let dir = TempDir::new("ind202-lazy-toctou");
    let lib = dir.path();
    let m0_bytes = OleanBuilder::build_chain_module(&[], Some("BaseP"), "BaseP", "M0", 2, 4);
    let m1_bytes = OleanBuilder::build_chain_module(&["M0"], None, "BaseP", "M1", 2, 4);
    write_mod(lib, "M0", &m0_bytes);
    write_mod(lib, "M1", &m1_bytes);

    let search = OleanSearchPath::new(vec![lib.to_path_buf()]);
    let opts = LazyLoadOptions {
        base: LoadOptions::default(),
        wave_budget_bytes: 1, // force M0 in wave 0 and M1 in wave 1
        include_private: true,
        prefetch_next_wave: false,
    };
    let m1_path = lib.join("M1.olean");
    let swapped = std::cell::Cell::new(false);
    let res = load_closure_lazy_with_two_phase_hooks(&search, &["M1"], &opts, 1, |_a, stage| {
        if let LazyWaveStage::Durable(d) = stage {
            if d.wave_index == 0 && !swapped.get() {
                swapped.set(true);
                // Atomically swap M1.olean with a fresh inode having the EXACT same bytes/size/metadata.
                let tmp = lib.join("M1.olean.swap");
                fs::write(&tmp, &m1_bytes).unwrap();
                fs::rename(&tmp, &m1_path).unwrap();
            }
        }
        Ok(())
    });
    assert!(swapped.get(), "wave 0 hook must have executed the swap");
    let err = res.expect_err("same-size atomic replace between waves must fail FileIdentity check");
    assert_eq!(
        err.code, "olean_changed_since_discovery",
        "unexpected error: {err:?}"
    );
}

/// Regression for #367 (P2):
/// Replacing `.olean.private` OR `.olean.server` with an identical-size, identical-bytes file
/// (new inode via atomic rename) between discovery (Wave 0) and Wave 1 decode MUST be rejected
/// via `FileIdentity` TOCTOU checking before reading payload bytes.
#[cfg(unix)]
#[test]
fn issue367_lazy_sidecar_same_size_atomic_replace_rejected_by_file_identity() {
    let mod_a = {
        let mut b = OleanBuilder::new();
        let sort_prop = b.ctor(3, &[1], &[0; 8]);
        let ax_p = b.axiom_entry(&["P"], sort_prop, false);
        let n_p = b.name(&["P"]);
        let e_p = b.ctor(4, &[n_p, 1], &[0; 8]);
        let ax_h = b.axiom_entry(&["H"], e_p, false);
        b.finish(&[], &[ax_p, ax_h])
    };
    let mod_b_pub = {
        let mut b = OleanBuilder::with_base(0x50000);
        let n_p = b.name(&["P"]);
        let e_p = b.ctor(4, &[n_p, 1], &[0; 8]);
        let ax_t = b.axiom_entry(&["T"], e_p, false);
        b.finish(&["A"], &[ax_t])
    };
    let mod_b_sidecar = {
        let mut b = OleanBuilder::with_base(0x90000);
        let n_p = b.name(&["P"]);
        let e_p = b.ctor(4, &[n_p, 1], &[0; 8]);
        let n_h = b.name(&["H"]);
        let e_h = b.ctor(4, &[n_h, 1], &[0; 8]);
        let thm_t = b.theorem_entry(&["T"], e_p, e_h);
        b.finish(&["A"], &[thm_t])
    };
    let opts = LazyLoadOptions {
        base: LoadOptions::default(),
        wave_budget_bytes: 1, // force A in wave 0, B in wave 1
        include_private: true,
        prefetch_next_wave: false,
    };

    for ext in ["olean.private", "olean.server"] {
        let dir = TempDir::new(&format!("issue367-sidecar-toctou-{ext}"));
        let lib = dir.path();
        write_mod(lib, "A", &mod_a);
        write_mod(lib, "B", &mod_b_pub);
        write_mod_ext(lib, "B", ext, &mod_b_sidecar);

        let sidecar_path = lib.join(format!("B.{ext}"));
        let swapped = std::cell::Cell::new(false);
        let search = OleanSearchPath::new(vec![lib.to_path_buf()]);
        let res = load_closure_lazy_with_two_phase_hooks(&search, &["B"], &opts, 1, |_a, stage| {
            if let LazyWaveStage::Durable(d) = stage {
                if d.wave_index == 0 && !swapped.get() {
                    swapped.set(true);
                    let tmp = lib.join(format!("B.{ext}.swap"));
                    fs::write(&tmp, &mod_b_sidecar).unwrap();
                    fs::rename(&tmp, &sidecar_path).unwrap();
                }
            }
            Ok(())
        });
        assert!(swapped.get(), "wave 0 hook must have swapped {ext}");
        let err = res.expect_err(&format!(
            "same-size atomic replace of {ext} must fail FileIdentity"
        ));
        assert_eq!(
            err.code, "olean_changed_since_discovery",
            "unexpected error for {ext}: {err:?}"
        );
    }
}

#[test]
fn issue391_lazy_plan_import_cycle_reports_full_cycle_chain() {
    let dir = TempDir::new("issue391-lazy-cycle");
    let lib = dir.path();
    let mod_a = OleanBuilder::build_chain_module(&["CycleB"], None, "P", "ta", 0, 0);
    let mod_b = OleanBuilder::build_chain_module(&["CycleA"], None, "P", "tb", 0, 0);
    write_mod(lib, "CycleA", &mod_a);
    write_mod(lib, "CycleB", &mod_b);

    let search = OleanSearchPath::new(vec![lib.to_path_buf()]);
    let opts = LazyLoadOptions::default();
    let err = plan_lazy_closure(&search, &["CycleA"], &opts, 2)
        .expect_err("import cycle must be rejected by plan_lazy_closure");
    assert_eq!(err.code, "olean_import_cycle");
    assert!(
        err.detail.contains("CycleA -> CycleB -> CycleA"),
        "expected full cycle chain in error detail, got: {}",
        err.detail
    );
}

#[test]
fn issue310_lazy_multi_chunk_burst_prefetch_parity_and_hook_error_shutdown() {
    let dir = TempDir::new("issue310-lazy-burst-parity");
    let lib = dir.path();

    // Build a 16-module DAG: `Base` -> 14 parallel branches `M0..M13` -> `Root`,
    // giving enough modules per wave to exercise multi-chunk pre-merging (`LazyChunkBuilder`)
    // and cooperative burst helpers across `-j 1`, `-j 2`, and `-j 4`.
    write_mod(
        lib,
        "Base",
        &OleanBuilder::build_chain_module(&[], Some("P310"), "P310", "Base", 2, 4),
    );
    let mut branch_names = Vec::new();
    for i in 0..14 {
        let mname = format!("M{i}");
        // Mix theorem-bearing and zero-theorem modules in the same wave chunks.
        let thms = if i % 3 == 0 { 0 } else { 2 };
        let depth = if thms == 0 { 0 } else { 5 };
        write_mod(
            lib,
            &mname,
            &OleanBuilder::build_chain_module(&["Base"], None, "P310", &mname, thms, depth),
        );
        branch_names.push(mname);
    }
    let root_imports: Vec<&str> = branch_names.iter().map(String::as_str).collect();
    write_mod(
        lib,
        "Root",
        &OleanBuilder::build_chain_module(&root_imports, None, "P310", "Root", 2, 4),
    );

    let search = OleanSearchPath::new(vec![lib.to_path_buf()]);
    let run = |threads: usize, prefetch: bool, budget: u64| {
        let opts = LazyLoadOptions {
            base: LoadOptions::default(),
            wave_budget_bytes: budget,
            include_private: true,
            prefetch_next_wave: prefetch,
        };
        let mut session = StreamingOleanSession::new(CheckConfig {
            num_threads: threads,
            policy: CheckPolicy::OleanLibrary,
            ..CheckConfig::default()
        });
        let (arena, summary) = load_closure_lazy_with_two_phase_hooks(
            &search,
            &["Root"],
            &opts,
            threads,
            |a, stage| match stage {
                LazyWaveStage::Durable(d) => {
                    assert!(matches!(
                        session.verify_wave_durable(a, d.wave_decl_start),
                        KernelOutcome::Accepted
                    ));
                    Ok(())
                }
                LazyWaveStage::Theorems(t) => {
                    assert!(matches!(
                        session.verify_wave_theorems(
                            a,
                            t.wave_decl_start,
                            t.materialized_theorem_slots
                        ),
                        KernelOutcome::Accepted
                    ));
                    Ok(())
                }
            },
        )
        .expect("lazy multi-chunk verification must succeed");
        (arena, summary)
    };

    // Budget sized to split into multiple multi-module waves (each module is ~4 KiB min weight).
    let budget = 24 * 1024;
    let (_a1, s1) = run(1, false, budget);
    assert!(s1.waves >= 2, "expected >= 2 waves, got {}", s1.waves);
    assert!(s1.theorems_verified_and_stripped > 0);
    assert!(s1.total_exprs_reclaimed > 0);

    for (threads, prefetch) in [(2, false), (2, true), (4, false), (4, true)] {
        let (arena, summary) = run(threads, prefetch, budget);
        assert_eq!(
            summary.waves, s1.waves,
            "threads={threads} prefetch={prefetch}"
        );
        assert_eq!(
            summary.total_decls, s1.total_decls,
            "threads={threads} prefetch={prefetch}"
        );
        assert_eq!(
            summary.theorems_verified_and_stripped, s1.theorems_verified_and_stripped,
            "threads={threads} prefetch={prefetch}"
        );
        assert_eq!(
            summary.retained_expr_nodes, s1.retained_expr_nodes,
            "threads={threads} prefetch={prefetch}"
        );
        assert_eq!(
            summary.total_exprs_reclaimed, s1.total_exprs_reclaimed,
            "threads={threads} prefetch={prefetch}"
        );
        assert!(arena
            .decls
            .iter()
            .all(|d| !matches!(d, Decl::Theorem { .. })));
    }

    // Hook failure in wave 0 while wave 1 prefetch is active must shut down the persistent
    // worker pool cleanly without hanging and propagate the exact wave 0 hook error.
    let opts = LazyLoadOptions {
        base: LoadOptions::default(),
        wave_budget_bytes: budget,
        include_private: true,
        prefetch_next_wave: true,
    };
    let err = load_closure_lazy_with_two_phase_hooks(&search, &["Root"], &opts, 4, |_a, stage| {
        if let LazyWaveStage::Durable(d) = stage {
            if d.wave_index == 0 {
                return Err(KernelError::new(
                    "SIMULATED_WAVE0_FAIL",
                    "stop after wave 0",
                ));
            }
        }
        Ok(())
    })
    .expect_err("wave 0 hook error must abort cleanly");
    assert_eq!(err.code, "SIMULATED_WAVE0_FAIL");
}
