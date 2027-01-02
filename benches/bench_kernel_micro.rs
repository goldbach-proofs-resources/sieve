#![forbid(unsafe_code)]
//! Zero-dependency, zero-unsafe Rust microbenchmark and multi-core cache stress suite
//! for `sieve` (Issue #148).
//!
//! - Fast smoke test (`microbench_smoke_format_valid`, non-ignored): runs minimal iterations of
//!   every benchmark function and strictly validates the generated JSON report schema and values.
//! - Full benchmarks (`#[ignore]`): run with
//!   `cargo test --offline --release --test bench_kernel_micro -- --ignored --nocapture`.
//! - Optional environment variables:
//!   - `FLK_BENCH_KPROOF=<path>`: additionally benchmark parsing a real `.kproof` file.
//!   - `FLK_MICROBENCH_OUT=<path>`: write pure JSON report from `bench_suite_json_report`.

use sieve::{
    arena::intern::GlobalArena,
    kernel::{
        decl::CheckConfig,
        nat_fast::{gcd_u64, NatVal},
        CheckPolicy,
    },
    parse::{
        kproof::{load_kproof_bytes, KPROOF_MAGIC},
        ndjson::{check_ndjson_bytes_with_config, parse_ndjson},
    },
    types::KernelOutcome,
};
use std::{
    env,
    fmt::Write as _,
    fs,
    hint::black_box,
    path::{Path, PathBuf},
    sync::Mutex,
    thread,
    time::{Duration, Instant},
};

const JSON_BEGIN_MARKER: &str = "FLK_MICROBENCH_JSON_BEGIN";
const JSON_END_MARKER: &str = "FLK_MICROBENCH_JSON_END";

/// Serializes full-mode benchmarks when `cargo test` invokes multiple `#[ignore]` tests in parallel.
static BENCH_SERIALIZER: Mutex<()> = Mutex::new(());

#[derive(Copy, Clone, Eq, PartialEq)]
enum BenchMode {
    Smoke,
    Full,
}

impl BenchMode {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Smoke => "smoke",
            Self::Full => "full",
        }
    }
}

/// Deterministic SplitMix64 PRNG (zero external dependencies).
#[derive(Clone)]
struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

#[inline]
fn safe_secs(d: Duration) -> f64 {
    d.as_secs_f64().max(1e-9)
}

#[inline]
fn safe_rate(count: f64, secs: f64) -> f64 {
    let r = count / secs.max(1e-9);
    if r.is_finite() && r > 0.0 {
        r
    } else {
        1e-9
    }
}

#[derive(Clone, Debug)]
struct TimingStats {
    iterations: usize,
    p50_ms: f64,
    mean_ms: f64,
    min_ms: f64,
    total_s: f64,
}

fn summarize_ns(samples_ns: &mut [u128]) -> TimingStats {
    assert!(
        !samples_ns.is_empty(),
        "timing sample slice must not be empty"
    );
    samples_ns.sort_unstable();
    let n = samples_ns.len();
    let p50_ns = if n % 2 == 1 {
        samples_ns[n / 2] as f64
    } else {
        (samples_ns[n / 2 - 1] + samples_ns[n / 2]) as f64 * 0.5
    };
    let min_ns = samples_ns[0] as f64;
    let sum_ns: u128 = samples_ns.iter().copied().sum();
    let mean_ns = sum_ns as f64 / n as f64;
    let total_s = (sum_ns as f64 / 1e9).max(1e-9);
    TimingStats {
        iterations: n,
        p50_ms: p50_ns / 1e6,
        mean_ms: mean_ns / 1e6,
        min_ms: min_ns / 1e6,
        total_s,
    }
}

fn measure_adaptive<T>(
    warmups: usize,
    min_iters: usize,
    max_iters: usize,
    target_budget: Duration,
    mut op: impl FnMut() -> T,
) -> (TimingStats, T) {
    assert!(min_iters >= 1 && max_iters >= min_iters);
    for _ in 0..warmups {
        let out = black_box(op());
        drop(out);
    }

    let mut samples_ns = Vec::with_capacity(max_iters);
    let suite_start = Instant::now();
    let mut last_out = None;
    for i in 0..max_iters {
        let t0 = Instant::now();
        let out = black_box(op());
        let elapsed_ns = t0.elapsed().as_nanos().max(1);
        drop(last_out.replace(out));
        samples_ns.push(elapsed_ns);
        if i + 1 >= min_iters && suite_start.elapsed() >= target_budget {
            break;
        }
    }
    let stats = summarize_ns(&mut samples_ns);
    (stats, last_out.expect("at least one measured iteration"))
}

// ============================================================================
// 1. KProof Binary Parse & Arena Intern Benchmark
// ============================================================================

#[derive(Clone, Debug)]
struct KProofRunMetrics {
    path: Option<String>,
    iterations: usize,
    bytes: usize,
    names: usize,
    levels: usize,
    exprs: usize,
    constants: usize,
    inductive_blocks: usize,
    p50_ms: f64,
    mean_ms: f64,
    min_ms: f64,
    ops_per_s: f64,
    exprs_per_s: f64,
    mb_per_s: f64,
}

#[derive(Clone, Debug)]
struct KProofBenchReport {
    synthetic: KProofRunMetrics,
    real_file: Option<KProofRunMetrics>,
}

fn put_var_u64(buf: &mut Vec<u8>, mut n: u64) {
    while n >= 128 {
        buf.push(((n & 0x7f) as u8) | 0x80);
        n >>= 7;
    }
    buf.push(n as u8);
}

fn put_str(buf: &mut Vec<u8>, s: &str) {
    put_var_u64(buf, s.len() as u64);
    buf.extend_from_slice(s.as_bytes());
}

fn put_nat_list(buf: &mut Vec<u8>, xs: &[u64]) {
    put_var_u64(buf, xs.len() as u64);
    for &x in xs {
        put_var_u64(buf, x);
    }
}

struct KProofSynthBuilder {
    name_buf: Vec<u8>,
    name_count: u64,
    level_buf: Vec<u8>,
    level_count: u64,
    expr_buf: Vec<u8>,
    expr_count: u64,
    const_buf: Vec<u8>,
    const_count: u64,
}

impl KProofSynthBuilder {
    fn new() -> Self {
        Self {
            name_buf: Vec::new(),
            name_count: 1, // 0 = Anonymous
            level_buf: Vec::new(),
            level_count: 1, // 0 = Zero
            expr_buf: Vec::new(),
            expr_count: 0,
            const_buf: Vec::new(),
            const_count: 0,
        }
    }

    fn name_str(&mut self, parent: u64, s: &str) -> u64 {
        let idx = self.name_count;
        self.name_count += 1;
        self.name_buf.push(1);
        put_var_u64(&mut self.name_buf, parent);
        put_str(&mut self.name_buf, s);
        idx
    }

    fn name_num(&mut self, parent: u64, n: u64) -> u64 {
        let idx = self.name_count;
        self.name_count += 1;
        self.name_buf.push(2);
        put_var_u64(&mut self.name_buf, parent);
        put_var_u64(&mut self.name_buf, n);
        idx
    }

    fn level_succ(&mut self, u: u64) -> u64 {
        let idx = self.level_count;
        self.level_count += 1;
        self.level_buf.push(1);
        put_var_u64(&mut self.level_buf, u);
        idx
    }

    fn level_max(&mut self, u: u64, v: u64) -> u64 {
        let idx = self.level_count;
        self.level_count += 1;
        self.level_buf.push(2);
        put_var_u64(&mut self.level_buf, u);
        put_var_u64(&mut self.level_buf, v);
        idx
    }

    fn level_imax(&mut self, u: u64, v: u64) -> u64 {
        let idx = self.level_count;
        self.level_count += 1;
        self.level_buf.push(3);
        put_var_u64(&mut self.level_buf, u);
        put_var_u64(&mut self.level_buf, v);
        idx
    }

    fn level_param(&mut self, nm: u64) -> u64 {
        let idx = self.level_count;
        self.level_count += 1;
        self.level_buf.push(4);
        put_var_u64(&mut self.level_buf, nm);
        idx
    }

    fn expr_bvar(&mut self, k: u64) -> u64 {
        let idx = self.expr_count;
        self.expr_count += 1;
        self.expr_buf.push(0);
        put_var_u64(&mut self.expr_buf, k);
        idx
    }

    fn expr_sort(&mut self, u: u64) -> u64 {
        let idx = self.expr_count;
        self.expr_count += 1;
        self.expr_buf.push(1);
        put_var_u64(&mut self.expr_buf, u);
        idx
    }

    fn expr_const(&mut self, nm: u64, us: &[u64]) -> u64 {
        let idx = self.expr_count;
        self.expr_count += 1;
        self.expr_buf.push(2);
        put_var_u64(&mut self.expr_buf, nm);
        put_nat_list(&mut self.expr_buf, us);
        idx
    }

    fn expr_app(&mut self, f: u64, a: u64) -> u64 {
        let idx = self.expr_count;
        self.expr_count += 1;
        self.expr_buf.push(3);
        put_var_u64(&mut self.expr_buf, f);
        put_var_u64(&mut self.expr_buf, a);
        idx
    }

    fn expr_lam(&mut self, nm: u64, ty: u64, bd: u64, bi: u8) -> u64 {
        let idx = self.expr_count;
        self.expr_count += 1;
        self.expr_buf.push(4);
        put_var_u64(&mut self.expr_buf, nm);
        put_var_u64(&mut self.expr_buf, ty);
        put_var_u64(&mut self.expr_buf, bd);
        self.expr_buf.push(bi);
        idx
    }

    fn expr_forall(&mut self, nm: u64, ty: u64, bd: u64, bi: u8) -> u64 {
        let idx = self.expr_count;
        self.expr_count += 1;
        self.expr_buf.push(5);
        put_var_u64(&mut self.expr_buf, nm);
        put_var_u64(&mut self.expr_buf, ty);
        put_var_u64(&mut self.expr_buf, bd);
        self.expr_buf.push(bi);
        idx
    }

    fn expr_let(&mut self, nm: u64, ty: u64, vl: u64, bd: u64, nd: bool) -> u64 {
        let idx = self.expr_count;
        self.expr_count += 1;
        self.expr_buf.push(6);
        put_var_u64(&mut self.expr_buf, nm);
        put_var_u64(&mut self.expr_buf, ty);
        put_var_u64(&mut self.expr_buf, vl);
        put_var_u64(&mut self.expr_buf, bd);
        self.expr_buf.push(u8::from(nd));
        idx
    }

    fn expr_nat_u64(&mut self, n: u64) -> u64 {
        let idx = self.expr_count;
        self.expr_count += 1;
        self.expr_buf.push(7);
        put_var_u64(&mut self.expr_buf, n);
        idx
    }

    fn expr_nat_le128(&mut self, v: u128) -> u64 {
        let idx = self.expr_count;
        self.expr_count += 1;
        self.expr_buf.push(7);
        let mut cur = v;
        while cur >= 128 {
            self.expr_buf.push(((cur & 0x7f) as u8) | 0x80);
            cur >>= 7;
        }
        self.expr_buf.push(cur as u8);
        idx
    }

    fn expr_str(&mut self, s: &str) -> u64 {
        let idx = self.expr_count;
        self.expr_count += 1;
        self.expr_buf.push(8);
        put_str(&mut self.expr_buf, s);
        idx
    }

    fn expr_proj(&mut self, tn: u64, fidx: u64, st: u64) -> u64 {
        let idx = self.expr_count;
        self.expr_count += 1;
        self.expr_buf.push(9);
        put_var_u64(&mut self.expr_buf, tn);
        put_var_u64(&mut self.expr_buf, fidx);
        put_var_u64(&mut self.expr_buf, st);
        idx
    }

    fn push_const_hdr(&mut self, tag: u8, name: u64, lps: &[u64], ty: u64) {
        self.const_count += 1;
        self.const_buf.push(tag);
        put_var_u64(&mut self.const_buf, name);
        put_nat_list(&mut self.const_buf, lps);
        put_var_u64(&mut self.const_buf, ty);
    }

    fn decl_thm(&mut self, name: u64, lps: &[u64], ty: u64, val: u64, all: &[u64]) {
        self.push_const_hdr(0, name, lps, ty);
        put_var_u64(&mut self.const_buf, val);
        put_nat_list(&mut self.const_buf, all);
    }

    fn decl_defn(&mut self, name: u64, lps: &[u64], ty: u64, val: u64, height: u64) {
        self.push_const_hdr(1, name, lps, ty);
        put_var_u64(&mut self.const_buf, val);
        self.const_buf.push(2); // ReducibilityHints::Regular
        put_var_u64(&mut self.const_buf, height);
        self.const_buf.push(1); // DefinitionSafety::Safe
        put_nat_list(&mut self.const_buf, &[name]);
    }

    fn decl_opaque(&mut self, name: u64, lps: &[u64], ty: u64, val: u64) {
        self.push_const_hdr(2, name, lps, ty);
        put_var_u64(&mut self.const_buf, val);
        self.const_buf.push(0); // is_unsafe = false
        put_nat_list(&mut self.const_buf, &[name]);
    }

    fn decl_axiom(&mut self, name: u64, lps: &[u64], ty: u64) {
        self.push_const_hdr(3, name, lps, ty);
        self.const_buf.push(0); // is_unsafe = false
    }

    fn decl_induct(&mut self, name: u64, lps: &[u64], ty: u64, ctors: &[u64]) {
        self.push_const_hdr(4, name, lps, ty);
        put_var_u64(&mut self.const_buf, 0); // num_params
        put_var_u64(&mut self.const_buf, 0); // num_indices
        put_nat_list(&mut self.const_buf, &[name]); // all
        put_nat_list(&mut self.const_buf, ctors);
        put_var_u64(&mut self.const_buf, 0); // num_nested
        self.const_buf.extend_from_slice(&[0, 0, 0]); // is_rec, is_unsafe, is_reflexive
    }

    fn decl_ctor(&mut self, name: u64, lps: &[u64], ty: u64, induct: u64, cidx: u64) {
        self.push_const_hdr(5, name, lps, ty);
        put_var_u64(&mut self.const_buf, induct);
        put_var_u64(&mut self.const_buf, cidx);
        put_var_u64(&mut self.const_buf, 0); // num_params
        put_var_u64(&mut self.const_buf, 0); // num_fields
        self.const_buf.push(0); // is_unsafe
    }

    fn decl_rec(&mut self, name: u64, lps: &[u64], ty: u64, ind: u64, ctor: u64, rhs: u64) {
        self.push_const_hdr(6, name, lps, ty);
        put_nat_list(&mut self.const_buf, &[ind]); // all
        put_var_u64(&mut self.const_buf, 0); // num_params
        put_var_u64(&mut self.const_buf, 0); // num_indices
        put_var_u64(&mut self.const_buf, 1); // num_motives
        put_var_u64(&mut self.const_buf, 1); // num_minors
        put_var_u64(&mut self.const_buf, 1); // 1 rule
        put_var_u64(&mut self.const_buf, ctor);
        put_var_u64(&mut self.const_buf, 0); // nfields
        put_var_u64(&mut self.const_buf, rhs);
        self.const_buf.extend_from_slice(&[0, 0]); // k, is_unsafe
    }

    fn finish(&self, module: u64, extras: &[u64]) -> Vec<u8> {
        let mut out = Vec::with_capacity(
            KPROOF_MAGIC.len()
                + self.name_buf.len()
                + self.level_buf.len()
                + self.expr_buf.len()
                + self.const_buf.len()
                + 64,
        );
        out.extend_from_slice(KPROOF_MAGIC);
        put_var_u64(&mut out, self.name_count);
        out.extend_from_slice(&self.name_buf);
        put_var_u64(&mut out, self.level_count);
        out.extend_from_slice(&self.level_buf);
        put_var_u64(&mut out, self.expr_count);
        out.extend_from_slice(&self.expr_buf);
        put_var_u64(&mut out, module);
        put_nat_list(&mut out, extras);
        put_var_u64(&mut out, self.const_count);
        out.extend_from_slice(&self.const_buf);
        out
    }
}

fn build_synthetic_kproof(
    target_names: usize,
    target_exprs: usize,
    target_decls: usize,
) -> Vec<u8> {
    assert!(target_names >= 32 && target_exprs >= 64 && target_decls >= 8);
    let mut b = KProofSynthBuilder::new();
    let n_mod = b.name_str(0, "BenchMod");
    let n_u = b.name_str(0, "u");
    let n_v = b.name_str(0, "v");

    let mut sections = Vec::new();
    for s in 0..8usize {
        sections.push(b.name_str(n_mod, &format!("Sec{s}")));
    }
    let mut decl_names = Vec::new();
    let mut i = 0usize;
    while (b.name_count as usize) < target_names {
        let parent = sections[i % sections.len()];
        let nid = if i.is_multiple_of(5) {
            b.name_num(parent, i as u64)
        } else {
            b.name_str(parent, &format!("sym_{i}"))
        };
        decl_names.push(nid);
        i += 1;
    }

    // Levels (16 entries total including 0)
    let l1 = b.level_succ(0);
    let l2 = b.level_succ(l1);
    let lu = b.level_param(n_u);
    let lv = b.level_param(n_v);
    let lmax = b.level_max(l1, lu);
    let limax = b.level_imax(lu, lv);
    let levels = [0, l1, l2, lu, lv, lmax, limax];

    // Seed base expressions
    let e_prop = b.expr_sort(0);
    let e_type0 = b.expr_sort(l1);
    let mut rng = SplitMix64::new(0x148_CAFE_BABE);
    for k in 0..8u64 {
        b.expr_bvar(k);
    }
    for &lvl in &levels {
        b.expr_sort(lvl);
    }
    b.expr_nat_le128((1u128 << 80) + 12345);
    b.expr_str("synthetic_kproof_seed");

    // Generate diverse bottom-up DAG expressions up to `target_exprs`.
    while (b.expr_count as usize) < target_exprs {
        let idx = b.expr_count;
        let span = idx.max(1);
        let e1 = rng.next_u64() % span;
        let e2 = rng.next_u64() % span;
        let e3 = rng.next_u64() % span;
        let nm = decl_names[(rng.next_u64() as usize) % decl_names.len()];
        match idx % 10 {
            0..=2 => {
                b.expr_app(e1, e2);
            }
            3 => {
                b.expr_const(nm, &[levels[(idx as usize) % levels.len()]]);
            }
            4 => {
                b.expr_lam(nm, e1, e2, (idx % 4) as u8);
            }
            5 => {
                b.expr_forall(nm, e1, e2, (idx % 4) as u8);
            }
            6 => {
                b.expr_let(nm, e1, e2, e3, idx.is_multiple_of(2));
            }
            7 => {
                b.expr_nat_u64(10_000 + idx);
            }
            8 => {
                b.expr_proj(nm, idx % 4, e1);
            }
            _ => {
                b.expr_str(&format!("lit_{idx}"));
            }
        }
    }

    // Generate `target_decls` declarations using distinct names from `decl_names`.
    assert!(decl_names.len() >= target_decls);
    let mut name_cursor = 0usize;
    // Include one inductive block (3 decls) when target_decls >= 8.
    let n_ind = decl_names[name_cursor];
    let n_ctor = decl_names[name_cursor + 1];
    let n_rec = decl_names[name_cursor + 2];
    name_cursor += 3;
    b.decl_induct(n_ind, &[n_u], e_type0, &[n_ctor]);
    b.decl_ctor(n_ctor, &[n_u], e_type0, n_ind, 0);
    b.decl_rec(n_rec, &[n_u], e_type0, n_ind, n_ctor, b.expr_count - 1);

    let mut d_idx = 3usize;
    while d_idx < target_decls {
        let nm = decl_names[name_cursor];
        name_cursor += 1;
        let ty = ((d_idx as u64 * 17 + 1) % b.expr_count).max(e_prop);
        let val = ((d_idx as u64 * 31 + 3) % b.expr_count).max(e_prop);
        match d_idx % 4 {
            0 => b.decl_axiom(nm, &[n_u], ty),
            1 => b.decl_defn(nm, &[n_u], ty, val, (d_idx % 16) as u64),
            2 => b.decl_thm(nm, &[], e_prop, val, &[nm]),
            _ => b.decl_opaque(nm, &[], ty, val),
        }
        d_idx += 1;
    }

    let extras = [decl_names[0], decl_names[3]];
    b.finish(n_mod, &extras)
}

fn measure_kproof_blob(
    bytes: &[u8],
    path_label: Option<String>,
    mode: BenchMode,
) -> KProofRunMetrics {
    let (warmups, min_iters, max_iters, budget) = match mode {
        BenchMode::Smoke => (1, 3, 3, Duration::from_millis(50)),
        BenchMode::Full => (2, 11, 61, Duration::from_millis(400)),
    };
    let (timing, stats) = measure_adaptive(warmups, min_iters, max_iters, budget, || {
        let mut arena = GlobalArena::new();
        let st = load_kproof_bytes(black_box(bytes), &mut arena).expect("valid kproof bundle");
        (st, arena)
    });
    let st = stats.0;
    assert_eq!(st.bytes, bytes.len());
    let ops_per_s = safe_rate(timing.iterations as f64, timing.total_s);
    let exprs_per_s = safe_rate(st.exprs as f64 * timing.iterations as f64, timing.total_s);
    let mib = bytes.len() as f64 / (1024.0 * 1024.0);
    let mb_per_s = safe_rate(mib * timing.iterations as f64, timing.total_s);
    KProofRunMetrics {
        path: path_label,
        iterations: timing.iterations,
        bytes: st.bytes,
        names: st.names,
        levels: st.levels,
        exprs: st.exprs,
        constants: st.constants,
        inductive_blocks: st.inductive_blocks,
        p50_ms: timing.p50_ms,
        mean_ms: timing.mean_ms,
        min_ms: timing.min_ms,
        ops_per_s,
        exprs_per_s,
        mb_per_s,
    }
}

fn run_kproof_bench(mode: BenchMode) -> KProofBenchReport {
    let (n_names, n_exprs, n_decls) = match mode {
        BenchMode::Smoke => (48, 250, 16),
        BenchMode::Full => (1_000, 20_000, 200),
    };
    let bytes = build_synthetic_kproof(n_names, n_exprs, n_decls);
    let synthetic = measure_kproof_blob(&bytes, None, mode);
    assert_eq!(synthetic.names, n_names);
    assert_eq!(synthetic.exprs, n_exprs);
    assert_eq!(synthetic.constants, n_decls);

    let real_file = if mode == BenchMode::Full {
        env::var_os("FLK_BENCH_KPROOF")
            .filter(|s| !s.is_empty())
            .map(|p| {
                let path = PathBuf::from(p);
                let real_bytes = fs::read(&path).unwrap_or_else(|e| {
                    panic!("failed reading FLK_BENCH_KPROOF {}: {e}", path.display())
                });
                measure_kproof_blob(&real_bytes, Some(path.display().to_string()), mode)
            })
    } else {
        None
    };

    KProofBenchReport {
        synthetic,
        real_file,
    }
}

// ============================================================================
// 4. nat_fast Hot-Path Microbenchmarks
// ============================================================================

#[derive(Clone, Debug)]
struct NatCaseMetrics {
    name: &'static str,
    category: &'static str,
    ops: u64,
    elapsed_ms: f64,
    mops_per_s: f64,
}

#[derive(Clone, Debug)]
struct NatBenchReport {
    aggregate_mops_per_s: f64,
    cases: Vec<NatCaseMetrics>,
}

fn bench_nat_case<F>(
    name: &'static str,
    category: &'static str,
    ops: u64,
    rounds: usize,
    mut f: F,
) -> NatCaseMetrics
where
    F: FnMut(usize) -> u64,
{
    // Warmup
    let mut warm_acc = 0u64;
    let warm_iters = (ops / 20).clamp(16, 2000) as usize;
    for i in 0..warm_iters {
        warm_acc = warm_acc.wrapping_add(f(i));
    }
    black_box(warm_acc);

    let mut samples = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let t0 = Instant::now();
        let mut acc = 0u64;
        for i in 0..ops as usize {
            acc = acc.wrapping_add(f(i));
        }
        let elapsed = t0.elapsed();
        black_box(acc);
        samples.push(elapsed);
    }
    samples.sort();
    let elapsed = samples[rounds / 2];

    let secs = safe_secs(elapsed);
    let mops_per_s = safe_rate(ops as f64 / 1e6, secs);
    NatCaseMetrics {
        name,
        category,
        ops,
        elapsed_ms: secs * 1000.0,
        mops_per_s,
    }
}

fn run_nat_fast_bench(mode: BenchMode) -> NatBenchReport {
    let mut rng = SplitMix64::new(0x4A7_FA57_u64);
    const N: usize = 256;

    let mut small_a = Vec::with_capacity(N);
    let mut small_b = Vec::with_capacity(N);
    let mut small_mul_a = Vec::with_capacity(N);
    let mut small_mul_b = Vec::with_capacity(N);
    let mut small_div_b = Vec::with_capacity(N);
    let mut small_pow_base = Vec::with_capacity(N);
    let mut small_pow_exp = Vec::with_capacity(N);
    let mut ovf_add_a = Vec::with_capacity(N);
    let mut ovf_add_b = Vec::with_capacity(N);
    let mut ovf_mul_a = Vec::with_capacity(N);
    let mut ovf_mul_b = Vec::with_capacity(N);
    let mut ovf_pow_base = Vec::with_capacity(N);
    let mut ovf_pow_exp = Vec::with_capacity(N);
    let mut big_a = Vec::with_capacity(N);
    let mut big_b = Vec::with_capacity(N);
    let mut big_mod_div = Vec::with_capacity(N);
    let mut dec_strs: Vec<String> = Vec::with_capacity(N);

    for i in 0..N {
        let a = (rng.next_u64() & 0x0FFF_FFFF_FFFF_FFFF).max(1);
        let b = (rng.next_u64() & 0x0FFF_FFFF_FFFF_FFFF).max(1);
        small_a.push(NatVal::from_u64(a));
        small_b.push(NatVal::from_u64(b));
        small_mul_a.push(NatVal::from_u64((a & 0xFFFF_FFFF).max(1)));
        small_mul_b.push(NatVal::from_u64((b & 0xFFFF_FFFF).max(1)));
        small_div_b.push(NatVal::from_u64((rng.next_u64() % 1_000_000_007).max(3)));

        // Small pow staying <= u64::MAX
        let base = 2 + (rng.next_u64() % 14);
        let max_exp = match base {
            2 => 63,
            3 => 39,
            4 => 31,
            5..=7 => 22,
            _ => 15,
        };
        let exp = 1 + (rng.next_u64() % max_exp);
        small_pow_base.push(NatVal::from_u64(base));
        small_pow_exp.push(NatVal::from_u64(exp));

        // Overflow add & mul
        ovf_add_a.push(NatVal::from_u64(u64::MAX - (rng.next_u64() % 1024)));
        ovf_add_b.push(NatVal::from_u64(2048 + (rng.next_u64() % 8192)));
        ovf_mul_a.push(NatVal::from_u64(
            (1u64 << 36) + (rng.next_u64() & 0xFFFF_FFFF),
        ));
        ovf_mul_b.push(NatVal::from_u64(
            (1u64 << 36) + (rng.next_u64() & 0xFFFF_FFFF),
        ));

        // Overflow pow (stays bounded in 65..=256 bits)
        let ob = 3 + (rng.next_u64() % 7);
        let oe = 42 + (rng.next_u64() % 24);
        ovf_pow_base.push(NatVal::from_u64(ob));
        ovf_pow_exp.push(NatVal::from_u64(oe));

        // Multi-limb Big values (128..320 bits)
        let p_hi = NatVal::from_u64(2 + (rng.next_u64() % 13))
            .checked_pow(&NatVal::from_u64(75 + (i as u64 % 30)))
            .unwrap();
        let p_lo = NatVal::from_u64(3 + (rng.next_u64() % 17))
            .checked_pow(&NatVal::from_u64(60 + (i as u64 % 25)))
            .unwrap();
        let ba = p_hi.add(&NatVal::from_u64((rng.next_u64() | 1) & 0xFFFF_FFFF));
        let bb = p_lo.add(&NatVal::from_u64((rng.next_u64() | 1) & 0xFFFF_FFFF));
        big_a.push(ba);
        big_b.push(bb);
        let d = if i % 4 == 0 {
            1u64 << (20 + (i % 30))
        } else if i % 4 == 1 {
            (rng.next_u64() & 0xFFFF_FFFF).max(3)
        } else {
            ((1u64 << 40) + (rng.next_u64() & 0xFFFF_FFFF)).max(3)
        };
        big_mod_div.push(NatVal::from_u64(d));

        // Mix <= 19-digit SWAR decimals and 25..=48-digit Big decimals
        if i % 2 == 0 {
            dec_strs.push(format!(
                "{}",
                1_000_000_000_000u64 + (rng.next_u64() % 8_999_999_999_999)
            ));
        } else {
            let hi = 1_000_000_000_000_000_000u64 + (rng.next_u64() % 8_999_999_999_999_999_999);
            let lo = 1_000_000_000_000_000_000u64 + (rng.next_u64() % 8_999_999_999_999_999_999);
            dec_strs.push(format!("{hi}{lo}"));
        }
    }

    let (fast_ops, med_ops, heavy_ops, rounds): (u64, u64, u64, usize) = match mode {
        BenchMode::Smoke => (1_024, 256, 128, 1),
        BenchMode::Full => (2_000_000, 500_000, 100_000, 3),
    };

    let small_a_bb = black_box(&small_a);
    let small_b_bb = black_box(&small_b);
    let small_mul_a_bb = black_box(&small_mul_a);
    let small_mul_b_bb = black_box(&small_mul_b);
    let small_div_b_bb = black_box(&small_div_b);
    let small_pow_base_bb = black_box(&small_pow_base);
    let small_pow_exp_bb = black_box(&small_pow_exp);
    let ovf_add_a_bb = black_box(&ovf_add_a);
    let ovf_add_b_bb = black_box(&ovf_add_b);
    let ovf_mul_a_bb = black_box(&ovf_mul_a);
    let ovf_mul_b_bb = black_box(&ovf_mul_b);
    let ovf_pow_base_bb = black_box(&ovf_pow_base);
    let ovf_pow_exp_bb = black_box(&ovf_pow_exp);
    let big_a_bb = black_box(&big_a);
    let big_b_bb = black_box(&big_b);
    let big_mod_div_bb = black_box(&big_mod_div);
    let dec_strs_bb = black_box(&dec_strs);

    let mut cases = Vec::with_capacity(9);

    cases.push(bench_nat_case(
        "small_add_sub_mul",
        "small_u64",
        fast_ops,
        rounds,
        |i| {
            let idx = i & (N - 1);
            let a = &small_a_bb[idx];
            let b = &small_b_bb[idx];
            let r = match i & 3 {
                0 => a.add(b),
                1 => a.sub(b),
                2 => small_mul_a_bb[idx].mul(&small_mul_b_bb[idx]),
                _ => a.land(b),
            };
            black_box(r.to_u64().unwrap_or(1))
        },
    ));

    cases.push(bench_nat_case(
        "small_div_mod",
        "small_u64",
        fast_ops,
        rounds,
        |i| {
            let idx = i & (N - 1);
            let a = &small_a_bb[idx];
            let b = &small_div_b_bb[idx];
            let r = if i & 1 == 0 { a.div(b) } else { a.mod_(b) };
            black_box(r.to_u64().unwrap_or(1))
        },
    ));

    cases.push(bench_nat_case(
        "small_gcd_u64",
        "small_u64",
        med_ops * 2,
        rounds,
        |i| {
            let idx = i & (N - 1);
            let a = small_a_bb[idx].to_u64().unwrap();
            let b = small_b_bb[idx].to_u64().unwrap();
            black_box(gcd_u64(a, b))
        },
    ));

    cases.push(bench_nat_case(
        "small_pow",
        "small_u64",
        fast_ops,
        rounds,
        |i| {
            let idx = i & (N - 1);
            let r = small_pow_base_bb[idx]
                .checked_pow(&small_pow_exp_bb[idx])
                .unwrap();
            black_box(r.to_u64().unwrap_or(1))
        },
    ));

    cases.push(bench_nat_case(
        "overflow_add_mul_to_big",
        "overflow_to_big",
        med_ops,
        rounds,
        |i| {
            let idx = i & (N - 1);
            let r = if i & 1 == 0 {
                ovf_add_a_bb[idx].add(&ovf_add_b_bb[idx])
            } else {
                ovf_mul_a_bb[idx].mul(&ovf_mul_b_bb[idx])
            };
            let bits = r.bit_len();
            black_box(bits)
        },
    ));

    cases.push(bench_nat_case(
        "overflow_pow_to_big",
        "overflow_to_big",
        heavy_ops,
        rounds,
        |i| {
            let idx = i & (N - 1);
            let r = ovf_pow_base_bb[idx]
                .checked_pow(&ovf_pow_exp_bb[idx])
                .unwrap();
            let bits = r.bit_len();
            black_box(bits)
        },
    ));

    cases.push(bench_nat_case(
        "big_div_mod",
        "big_arith",
        med_ops,
        rounds,
        |i| {
            let idx = i & (N - 1);
            let r = match i % 3 {
                0 => big_a_bb[idx].mod_(&big_mod_div_bb[idx]),
                1 => big_a_bb[idx].div(&big_mod_div_bb[idx]),
                _ => big_a_bb[idx].mod_(&big_b_bb[idx]),
            };
            black_box(r.bit_len())
        },
    ));

    cases.push(bench_nat_case(
        "big_gcd_lehmer",
        "big_arith",
        heavy_ops,
        rounds,
        |i| {
            let idx = i & (N - 1);
            let r = if i & 1 == 0 {
                big_a_bb[idx].gcd(&big_b_bb[idx])
            } else {
                big_a_bb[idx].gcd(&big_mod_div_bb[idx])
            };
            black_box(r.bit_len())
        },
    ));

    cases.push(bench_nat_case(
        "decimal_parse_swar_and_big",
        "decimal_parse",
        med_ops,
        rounds,
        |i| {
            let idx = i & (N - 1);
            let parsed = NatVal::from_decimal_bytes(dec_strs_bb[idx].as_bytes()).unwrap();
            black_box(parsed.bit_len())
        },
    ));

    let total_ops: u64 = cases.iter().map(|c| c.ops).sum();
    let total_secs: f64 = cases
        .iter()
        .map(|c| c.elapsed_ms / 1000.0)
        .sum::<f64>()
        .max(1e-9);
    let aggregate_mops_per_s = safe_rate(total_ops as f64 / 1e6, total_secs);

    NatBenchReport {
        aggregate_mops_per_s,
        cases,
    }
}

// ============================================================================
// 5. NDJSON Parse & Check Throughput Benchmark
// ============================================================================

#[derive(Clone, Debug)]
struct NdjsonPhaseMetrics {
    iterations: usize,
    threads: usize,
    p50_ms: f64,
    mean_ms: f64,
    min_ms: f64,
    ops_per_s: f64,
    decls_per_s: f64,
    mb_per_s: f64,
    last_dag_ms: f64,
    last_check_ms: f64,
}

#[derive(Clone, Debug)]
struct NdjsonBenchReport {
    bytes: usize,
    lines: usize,
    decls: usize,
    exprs: usize,
    parse_only: NdjsonPhaseMetrics,
    parse_and_check_1t: NdjsonPhaseMetrics,
    parse_and_check_mt: NdjsonPhaseMetrics,
}

/// Synthesize a valid `lean4export` v3.1.0 NDJSON stream accepted by `check_ndjson_bytes_with_config`.
fn build_synthetic_ndjson(num_chains: usize, chain_len: usize) -> (Vec<u8>, usize, usize) {
    assert!(num_chains >= 2 && chain_len >= 2);
    let mut s = String::with_capacity(num_chains * chain_len * 256);

    // Header + base universe/names/expressions
    s.push_str(
        r#"{"meta":{"lean":{"version":"4.36.0","githash":"bench148"},"format":{"version":"3.1.0"},"exporter":{"name":"lean4export","version":"3.1.0"}}}
{"in":1,"str":{"pre":0,"str":"u"}}
{"in":2,"str":{"pre":0,"str":"x"}}
{"in":3,"str":{"pre":0,"str":"P"}}
{"in":4,"str":{"pre":0,"str":"p0"}}
{"in":5,"str":{"pre":0,"str":"BenchNdjson"}}
{"il":1,"succ":0}
{"il":2,"param":1}
{"ie":0,"sort":0}
{"ie":1,"sort":2}
{"bvar":0,"ie":2}
{"bvar":1,"ie":3}
{"const":{"name":3,"us":[]},"ie":4}
{"const":{"name":4,"us":[]},"ie":5}
{"forallE":{"binderInfo":"default","body":3,"name":2,"type":2},"ie":6}
{"forallE":{"binderInfo":"default","body":6,"name":1,"type":1},"ie":7}
{"ie":8,"lam":{"binderInfo":"default","body":2,"name":2,"type":2}}
{"ie":9,"lam":{"binderInfo":"default","body":8,"name":1,"type":1}}
{"axiom":{"name":3,"levelParams":[],"type":0,"isUnsafe":false}}
{"axiom":{"name":4,"levelParams":[],"type":4,"isUnsafe":false}}
"#,
    );

    let mut next_in = 6u64;
    let mut next_ie = 10u64;
    let mut decl_count = 2usize; // P, p0

    // One polymorphic identity definition per chain root, then `chain_len - 1` chained defs/theorems.
    for c in 0..num_chains {
        let def_name = next_in;
        next_in += 1;
        let _ = writeln!(s, r#"{{"in":{def_name},"str":{{"pre":5,"str":"id_{c}"}}}}"#);
        let _ = writeln!(
            s,
            r#"{{"def":{{"name":{def_name},"levelParams":[1],"type":7,"value":9,"hints":"abbrev","safety":"safe","all":[{def_name}]}}}}"#
        );
        decl_count += 1;

        let def_const_0 = next_ie;
        next_ie += 1;
        let _ = writeln!(
            s,
            r#"{{"const":{{"name":{def_name},"us":[0]}},"ie":{def_const_0}}}"#
        );

        let app_p = next_ie;
        next_ie += 1;
        let _ = writeln!(
            s,
            r#"{{"app":{{"arg":4,"fn":{def_const_0}}},"ie":{app_p}}}"#
        );

        let mut prev_proof = 5u64; // p0 : P
        for step in 1..chain_len {
            let proof_ie = next_ie;
            next_ie += 1;
            let _ = writeln!(
                s,
                r#"{{"app":{{"arg":{prev_proof},"fn":{app_p}}},"ie":{proof_ie}}}"#
            );
            let thm_name = next_in;
            next_in += 1;
            let _ = writeln!(
                s,
                r#"{{"in":{thm_name},"str":{{"pre":5,"str":"t_{c}_{step}"}}}}"#
            );
            let _ = writeln!(
                s,
                r#"{{"thm":{{"name":{thm_name},"levelParams":[],"type":4,"value":{proof_ie},"all":[{thm_name}]}}}}"#
            );
            prev_proof = proof_ie;
            decl_count += 1;
        }
    }

    let lines = s.bytes().filter(|&b| b == b'\n').count();
    (s.into_bytes(), lines, decl_count)
}

fn run_ndjson_bench(mode: BenchMode) -> NdjsonBenchReport {
    let (num_chains, chain_len, mt_threads) = match mode {
        BenchMode::Smoke => (4, 10, 2usize),
        BenchMode::Full => {
            let cpus = thread::available_parallelism().map_or(1, |n| n.get());
            (200, 10, cpus.clamp(1, 4))
        }
    };
    let (bytes, lines, expected_decls) = build_synthetic_ndjson(num_chains, chain_len);
    let mib = bytes.len() as f64 / (1024.0 * 1024.0);

    let (warmups, min_iters, max_iters, budget) = match mode {
        BenchMode::Smoke => (1, 3, 3, Duration::from_millis(30)),
        BenchMode::Full => (2, 9, 41, Duration::from_millis(400)),
    };

    let (parse_t, arena) = measure_adaptive(warmups, min_iters, max_iters, budget, || {
        parse_ndjson(black_box(&bytes)).expect("synthetic ndjson must parse")
    });
    assert_eq!(arena.num_decls(), expected_decls);
    let exprs = arena.num_exprs();
    drop(arena);

    let cfg_1t = CheckConfig {
        num_threads: 1,
        policy: CheckPolicy::StrictArena,
        cache_shard_limit: 4096,
        verify_cache_rate: 0,
        session_budget_mib: 0,
    };
    let (check1_t, (out1, st1)) = measure_adaptive(warmups, min_iters, max_iters, budget, || {
        check_ndjson_bytes_with_config(black_box(&bytes), cfg_1t)
    });
    assert!(
        matches!(out1, KernelOutcome::Accepted),
        "1-thread check must accept synthetic ndjson, got {out1:?}"
    );
    assert_eq!(st1.total_decls, expected_decls);

    let cfg_mt = CheckConfig {
        num_threads: mt_threads,
        policy: CheckPolicy::StrictArena,
        cache_shard_limit: 4096,
        verify_cache_rate: 0,
        session_budget_mib: 0,
    };
    let (check_mt_t, (out_mt, st_mt)) =
        measure_adaptive(warmups, min_iters, max_iters, budget, || {
            check_ndjson_bytes_with_config(black_box(&bytes), cfg_mt)
        });
    assert!(
        matches!(out_mt, KernelOutcome::Accepted),
        "mt check must accept synthetic ndjson, got {out_mt:?}"
    );
    assert_eq!(st_mt.total_decls, expected_decls);

    let mk_phase =
        |t: TimingStats, threads: usize, last_dag_ms: f64, last_check_ms: f64| NdjsonPhaseMetrics {
            iterations: t.iterations,
            threads,
            p50_ms: t.p50_ms,
            mean_ms: t.mean_ms,
            min_ms: t.min_ms,
            ops_per_s: safe_rate(t.iterations as f64, t.total_s),
            decls_per_s: safe_rate(expected_decls as f64 * t.iterations as f64, t.total_s),
            mb_per_s: safe_rate(mib * t.iterations as f64, t.total_s),
            last_dag_ms,
            last_check_ms,
        };

    NdjsonBenchReport {
        bytes: bytes.len(),
        lines,
        decls: expected_decls,
        exprs,
        parse_only: mk_phase(parse_t, 1, 0.0, 0.0),
        parse_and_check_1t: mk_phase(
            check1_t,
            1,
            st1.dag_time.as_secs_f64() * 1000.0,
            st1.check_time.as_secs_f64() * 1000.0,
        ),
        parse_and_check_mt: mk_phase(
            check_mt_t,
            mt_threads,
            st_mt.dag_time.as_secs_f64() * 1000.0,
            st_mt.check_time.as_secs_f64() * 1000.0,
        ),
    }
}

// ============================================================================
// Hand-written JSON Serializer (Zero `serde`) & Suite Report Aggregator
// ============================================================================

struct SuiteReport {
    mode: BenchMode,
    host_cpus: usize,
    kproof: KProofBenchReport,
    nat_fast: NatBenchReport,
    ndjson: NdjsonBenchReport,
}

fn run_full_suite(mode: BenchMode) -> SuiteReport {
    let host_cpus = thread::available_parallelism().map_or(1, |n| n.get());
    let kproof = run_kproof_bench(mode);
    let nat_fast = run_nat_fast_bench(mode);
    let ndjson = run_ndjson_bench(mode);
    SuiteReport {
        mode,
        host_cpus,
        kproof,
        nat_fast,
        ndjson,
    }
}

fn json_str(input: &str) -> String {
    let mut s = String::with_capacity(input.len() + 2);
    s.push('"');
    for ch in input.chars() {
        match ch {
            '"' => s.push_str("\\\""),
            '\\' => s.push_str("\\\\"),
            '\n' => s.push_str("\\n"),
            '\r' => s.push_str("\\r"),
            '\t' => s.push_str("\\t"),
            '\u{0}'..='\u{1f}' => {
                let _ = write!(s, "\\u{:04x}", ch as u32);
            }
            c => s.push(c),
        }
    }
    s.push('"');
    s
}

fn json_f64(v: f64) -> String {
    assert!(
        v.is_finite(),
        "non-finite float cannot be serialized to JSON: {v}"
    );
    if v == 0.0 {
        return "0.0".to_string();
    }
    if v.abs() >= 1e-3 && v.abs() < 1e12 {
        let formatted = format!("{v:.6}");
        let trimmed = formatted.trim_end_matches('0').trim_end_matches('.');
        if trimmed.contains('.') {
            trimmed.to_string()
        } else {
            format!("{trimmed}.0")
        }
    } else {
        format!("{v}")
    }
}

fn push_kproof_run_json(out: &mut String, indent: &str, m: &KProofRunMetrics) {
    out.push_str("{\n");
    if let Some(p) = &m.path {
        let _ = writeln!(out, "{indent}  \"path\": {},", json_str(p));
    }
    let _ = writeln!(out, "{indent}  \"iterations\": {},", m.iterations);
    let _ = writeln!(out, "{indent}  \"bytes\": {},", m.bytes);
    let _ = writeln!(out, "{indent}  \"names\": {},", m.names);
    let _ = writeln!(out, "{indent}  \"levels\": {},", m.levels);
    let _ = writeln!(out, "{indent}  \"exprs\": {},", m.exprs);
    let _ = writeln!(out, "{indent}  \"constants\": {},", m.constants);
    let _ = writeln!(
        out,
        "{indent}  \"inductive_blocks\": {},",
        m.inductive_blocks
    );
    let _ = writeln!(out, "{indent}  \"p50_ms\": {},", json_f64(m.p50_ms));
    let _ = writeln!(out, "{indent}  \"mean_ms\": {},", json_f64(m.mean_ms));
    let _ = writeln!(out, "{indent}  \"min_ms\": {},", json_f64(m.min_ms));
    let _ = writeln!(out, "{indent}  \"ops_per_s\": {},", json_f64(m.ops_per_s));
    let _ = writeln!(
        out,
        "{indent}  \"exprs_per_s\": {},",
        json_f64(m.exprs_per_s)
    );
    let _ = writeln!(out, "{indent}  \"mb_per_s\": {}", json_f64(m.mb_per_s));
    let _ = write!(out, "{indent}}}");
}

fn push_ndjson_phase_json(out: &mut String, indent: &str, m: &NdjsonPhaseMetrics) {
    out.push_str("{\n");
    let _ = writeln!(out, "{indent}  \"iterations\": {},", m.iterations);
    let _ = writeln!(out, "{indent}  \"threads\": {},", m.threads);
    let _ = writeln!(out, "{indent}  \"p50_ms\": {},", json_f64(m.p50_ms));
    let _ = writeln!(out, "{indent}  \"mean_ms\": {},", json_f64(m.mean_ms));
    let _ = writeln!(out, "{indent}  \"min_ms\": {},", json_f64(m.min_ms));
    let _ = writeln!(out, "{indent}  \"ops_per_s\": {},", json_f64(m.ops_per_s));
    let _ = writeln!(
        out,
        "{indent}  \"decls_per_s\": {},",
        json_f64(m.decls_per_s)
    );
    let _ = writeln!(out, "{indent}  \"mb_per_s\": {},", json_f64(m.mb_per_s));
    let _ = writeln!(
        out,
        "{indent}  \"last_dag_ms\": {},",
        json_f64(m.last_dag_ms)
    );
    let _ = writeln!(
        out,
        "{indent}  \"last_check_ms\": {}",
        json_f64(m.last_check_ms)
    );
    let _ = write!(out, "{indent}}}");
}

fn render_json_report(r: &SuiteReport) -> String {
    let mut out = String::with_capacity(8192);
    out.push_str("{\n");
    out.push_str("  \"schema_version\": 1,\n");
    out.push_str("  \"suite\": \"sieve-microbench\",\n");
    let _ = writeln!(out, "  \"mode\": {},", json_str(r.mode.as_str()));
    let _ = writeln!(out, "  \"host_cpus\": {},", r.host_cpus);
    out.push_str("  \"benchmarks\": {\n");

    // 1. kproof_parse_and_intern
    out.push_str("    \"kproof_parse_and_intern\": {\n");
    out.push_str("      \"synthetic\": ");
    push_kproof_run_json(&mut out, "      ", &r.kproof.synthetic);
    out.push_str(",\n");
    out.push_str("      \"real_file\": ");
    if let Some(real) = &r.kproof.real_file {
        push_kproof_run_json(&mut out, "      ", real);
    } else {
        out.push_str("null");
    }
    out.push('\n');
    out.push_str("    },\n");

    // 4. nat_fast_hotpath
    out.push_str("    \"nat_fast_hotpath\": {\n");
    let _ = writeln!(
        out,
        "      \"aggregate_mops_per_s\": {},",
        json_f64(r.nat_fast.aggregate_mops_per_s)
    );
    out.push_str("      \"cases\": [\n");
    for (i, c) in r.nat_fast.cases.iter().enumerate() {
        out.push_str("        {\n");
        let _ = writeln!(out, "          \"name\": {},", json_str(c.name));
        let _ = writeln!(out, "          \"category\": {},", json_str(c.category));
        let _ = writeln!(out, "          \"ops\": {},", c.ops);
        let _ = writeln!(out, "          \"elapsed_ms\": {},", json_f64(c.elapsed_ms));
        let _ = writeln!(out, "          \"mops_per_s\": {}", json_f64(c.mops_per_s));
        if i + 1 < r.nat_fast.cases.len() {
            out.push_str("        },\n");
        } else {
            out.push_str("        }\n");
        }
    }
    out.push_str("      ]\n");
    out.push_str("    },\n");

    // 5. ndjson_parse_and_check
    out.push_str("    \"ndjson_parse_and_check\": {\n");
    let _ = writeln!(out, "      \"bytes\": {},", r.ndjson.bytes);
    let _ = writeln!(out, "      \"lines\": {},", r.ndjson.lines);
    let _ = writeln!(out, "      \"decls\": {},", r.ndjson.decls);
    let _ = writeln!(out, "      \"exprs\": {},", r.ndjson.exprs);
    out.push_str("      \"parse_only\": ");
    push_ndjson_phase_json(&mut out, "      ", &r.ndjson.parse_only);
    out.push_str(",\n");
    out.push_str("      \"parse_and_check_1t\": ");
    push_ndjson_phase_json(&mut out, "      ", &r.ndjson.parse_and_check_1t);
    out.push_str(",\n");
    out.push_str("      \"parse_and_check_mt\": ");
    push_ndjson_phase_json(&mut out, "      ", &r.ndjson.parse_and_check_mt);
    out.push('\n');
    out.push_str("    }\n");

    out.push_str("  }\n");
    out.push('}');
    out
}

fn format_marked_json_block(json: &str) -> String {
    format!("{JSON_BEGIN_MARKER}\n{json}\n{JSON_END_MARKER}")
}

fn write_json_out_if_set(json: &str) -> Option<PathBuf> {
    let out = env::var_os("FLK_MICROBENCH_OUT").filter(|s| !s.is_empty())?;
    let path = PathBuf::from(out);
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .unwrap_or_else(|e| panic!("failed creating parent dir {}: {e}", parent.display()));
        }
    }
    fs::write(&path, format!("{json}\n"))
        .unwrap_or_else(|e| panic!("failed writing FLK_MICROBENCH_OUT {}: {e}", path.display()));
    Some(path)
}

// ============================================================================
// Standalone RFC-8259 JSON Validator (for `microbench_smoke_format_valid`)
// ============================================================================

#[derive(Debug, PartialEq)]
enum JsonVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(Vec<(String, JsonVal)>),
}

impl JsonVal {
    fn as_obj(&self) -> &[(String, JsonVal)] {
        match self {
            Self::Obj(fields) => fields,
            other => panic!("expected JSON object, got {other:?}"),
        }
    }

    fn as_arr(&self) -> &[JsonVal] {
        match self {
            Self::Arr(items) => items,
            other => panic!("expected JSON array, got {other:?}"),
        }
    }

    fn as_f64(&self) -> f64 {
        match self {
            Self::Num(v) => *v,
            other => panic!("expected JSON number, got {other:?}"),
        }
    }

    fn field(&self, key: &str) -> &JsonVal {
        self.as_obj()
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
            .unwrap_or_else(|| panic!("missing required JSON key `{key}`"))
    }
}

struct SimpleJsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> SimpleJsonParser<'a> {
    fn parse(input: &str) -> Result<JsonVal, String> {
        let mut p = SimpleJsonParser {
            bytes: input.as_bytes(),
            pos: 0,
        };
        let val = p.parse_value()?;
        p.skip_ws();
        if p.pos != p.bytes.len() {
            return Err(format!("trailing bytes at offset {}", p.pos));
        }
        Ok(val)
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\r' | b'\n')
        {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> Result<JsonVal, String> {
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_obj(),
            Some(b'[') => self.parse_arr(),
            Some(b'"') => self.parse_string().map(JsonVal::Str),
            Some(b't') => {
                if self.bytes[self.pos..].starts_with(b"true") {
                    self.pos += 4;
                    Ok(JsonVal::Bool(true))
                } else {
                    Err(format!("invalid literal at {}", self.pos))
                }
            }
            Some(b'f') => {
                if self.bytes[self.pos..].starts_with(b"false") {
                    self.pos += 5;
                    Ok(JsonVal::Bool(false))
                } else {
                    Err(format!("invalid literal at {}", self.pos))
                }
            }
            Some(b'n') => {
                if self.bytes[self.pos..].starts_with(b"null") {
                    self.pos += 4;
                    Ok(JsonVal::Null)
                } else {
                    Err(format!("invalid literal at {}", self.pos))
                }
            }
            Some(b'-' | b'0'..=b'9') => self.parse_number().map(JsonVal::Num),
            other => Err(format!("unexpected byte {other:?} at {}", self.pos)),
        }
    }

    fn parse_obj(&mut self) -> Result<JsonVal, String> {
        self.pos += 1; // '{'
        self.skip_ws();
        let mut fields = Vec::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonVal::Obj(fields));
        }
        loop {
            self.skip_ws();
            let k = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(format!("expected ':' at {}", self.pos));
            }
            self.pos += 1;
            let v = self.parse_value()?;
            fields.push((k, v));
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonVal::Obj(fields));
                }
                _ => return Err(format!("expected ',' or '}}' at {}", self.pos)),
            }
        }
    }

    fn parse_arr(&mut self) -> Result<JsonVal, String> {
        self.pos += 1; // '['
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonVal::Arr(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonVal::Arr(items));
                }
                _ => return Err(format!("expected ',' or ']' at {}", self.pos)),
            }
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        if self.peek() != Some(b'"') {
            return Err(format!("expected '\"' at {}", self.pos));
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = *self
                    .bytes
                    .get(self.pos)
                    .ok_or_else(|| "unterminated escape".to_string())?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000c}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let hex = std::str::from_utf8(
                            self.bytes
                                .get(self.pos..self.pos + 4)
                                .ok_or_else(|| "truncated \\u escape".to_string())?,
                        )
                        .map_err(|e| e.to_string())?;
                        let code = u32::from_str_radix(hex, 16).map_err(|e| e.to_string())?;
                        self.pos += 4;
                        let ch = char::from_u32(code)
                            .ok_or_else(|| "invalid unicode codepoint".to_string())?;
                        out.push(ch);
                    }
                    other => return Err(format!("invalid escape \\{other}")),
                }
                continue;
            }
            if b < 0x20 {
                return Err(format!("unescaped control byte at {}", self.pos));
            }
            let s = std::str::from_utf8(&self.bytes[self.pos..]).map_err(|e| e.to_string())?;
            let ch = s.chars().next().unwrap();
            out.push(ch);
            self.pos += ch.len_utf8();
        }
        Err("unterminated JSON string".to_string())
    }

    fn parse_number(&mut self) -> Result<f64, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(format!("invalid JSON number at {start}")),
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(format!("invalid fraction at {start}"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(format!("invalid exponent at {start}"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let slice = std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|e| e.to_string())?;
        let val: f64 = slice
            .parse()
            .map_err(|e: std::num::ParseFloatError| e.to_string())?;
        if !val.is_finite() {
            return Err(format!("non-finite JSON number `{slice}`"));
        }
        Ok(val)
    }
}

fn assert_nonneg_finite(v: f64, label: &str) {
    assert!(
        v.is_finite() && v >= 0.0,
        "{label} must be finite >= 0, got {v}"
    );
}

fn assert_pos_finite(v: f64, label: &str) {
    assert!(
        v.is_finite() && v > 0.0,
        "{label} must be finite > 0, got {v}"
    );
}

fn validate_report_json(json: &str) {
    let root =
        SimpleJsonParser::parse(json).expect("generated microbench report must be valid JSON");
    assert_eq!(root.field("schema_version").as_f64(), 1.0);
    assert!(matches!(root.field("suite"), JsonVal::Str(s) if s == "sieve-microbench"));
    assert!(matches!(root.field("mode"), JsonVal::Str(s) if s == "smoke" || s == "full"));
    assert_pos_finite(root.field("host_cpus").as_f64(), "host_cpus");

    let benchmarks = root.field("benchmarks");

    // 1. kproof_parse_and_intern
    let kp = benchmarks.field("kproof_parse_and_intern");
    let validate_kproof_run = |run: &JsonVal| {
        for k in ["p50_ms", "mean_ms", "min_ms"] {
            assert_nonneg_finite(run.field(k).as_f64(), k);
        }
        for k in [
            "iterations",
            "bytes",
            "names",
            "levels",
            "exprs",
            "constants",
            "ops_per_s",
            "exprs_per_s",
            "mb_per_s",
        ] {
            assert_pos_finite(run.field(k).as_f64(), k);
        }
        assert_nonneg_finite(run.field("inductive_blocks").as_f64(), "inductive_blocks");
    };
    validate_kproof_run(kp.field("synthetic"));
    let real_kp = kp.field("real_file");
    if !matches!(real_kp, JsonVal::Null) {
        assert!(matches!(real_kp.field("path"), JsonVal::Str(s) if !s.is_empty()));
        validate_kproof_run(real_kp);
    }

    // 4. nat_fast_hotpath
    let nf = benchmarks.field("nat_fast_hotpath");
    assert_pos_finite(
        nf.field("aggregate_mops_per_s").as_f64(),
        "aggregate_mops_per_s",
    );
    let cases = nf.field("cases").as_arr();
    assert_eq!(cases.len(), 9);
    for c in cases {
        assert!(matches!(c.field("name"), JsonVal::Str(s) if !s.is_empty()));
        assert!(matches!(c.field("category"), JsonVal::Str(s) if !s.is_empty()));
        assert_pos_finite(c.field("ops").as_f64(), "nat.ops");
        assert_nonneg_finite(c.field("elapsed_ms").as_f64(), "nat.elapsed_ms");
        assert_pos_finite(c.field("mops_per_s").as_f64(), "nat.mops_per_s");
    }

    // 5. ndjson_parse_and_check
    let nd = benchmarks.field("ndjson_parse_and_check");
    for k in ["bytes", "lines", "decls", "exprs"] {
        assert_pos_finite(nd.field(k).as_f64(), k);
    }
    for phase in ["parse_only", "parse_and_check_1t", "parse_and_check_mt"] {
        let p = nd.field(phase);
        for k in [
            "p50_ms",
            "mean_ms",
            "min_ms",
            "last_dag_ms",
            "last_check_ms",
        ] {
            assert_nonneg_finite(p.field(k).as_f64(), k);
        }
        for k in [
            "iterations",
            "threads",
            "ops_per_s",
            "decls_per_s",
            "mb_per_s",
        ] {
            assert_pos_finite(p.field(k).as_f64(), k);
        }
    }
}

// ============================================================================
// Tests: 1 Always-On Smoke Test + 6 Ignored Full Microbenchmark Entry Points
// ============================================================================

#[test]
fn microbench_smoke_format_valid() {
    let report = run_full_suite(BenchMode::Smoke);
    let json = render_json_report(&report);
    validate_report_json(&json);

    let marked = format_marked_json_block(&json);
    let inner = marked
        .strip_prefix(&format!("{JSON_BEGIN_MARKER}\n"))
        .and_then(|s| s.strip_suffix(&format!("\n{JSON_END_MARKER}")))
        .expect("JSON block markers must wrap valid JSON cleanly");
    assert_eq!(inner, json);

    // Ensure non-zero output path check helper handles normal paths safely.
    assert!(Path::new("microbench.json").file_name().is_some());
}

#[test]
#[ignore = "microbenchmark: run with -- --ignored --nocapture"]
fn bench_kproof_parse_and_intern() {
    let _lock = BENCH_SERIALIZER.lock().unwrap_or_else(|e| e.into_inner());
    let r = run_kproof_bench(BenchMode::Full);
    println!(
        "[kproof synthetic] bytes={} names={} levels={} exprs={} consts={} blocks={} iters={} p50_ms={:.3} mean_ms={:.3} ops/s={:.1} exprs/s={:.0} MB/s={:.2}",
        r.synthetic.bytes,
        r.synthetic.names,
        r.synthetic.levels,
        r.synthetic.exprs,
        r.synthetic.constants,
        r.synthetic.inductive_blocks,
        r.synthetic.iterations,
        r.synthetic.p50_ms,
        r.synthetic.mean_ms,
        r.synthetic.ops_per_s,
        r.synthetic.exprs_per_s,
        r.synthetic.mb_per_s,
    );
    if let Some(real) = &r.real_file {
        println!(
            "[kproof real] path={} bytes={} names={} exprs={} consts={} iters={} p50_ms={:.3} ops/s={:.1} exprs/s={:.0} MB/s={:.2}",
            real.path.as_deref().unwrap_or(""),
            real.bytes,
            real.names,
            real.exprs,
            real.constants,
            real.iterations,
            real.p50_ms,
            real.ops_per_s,
            real.exprs_per_s,
            real.mb_per_s,
        );
    }
}

#[test]
#[ignore = "microbenchmark: run with -- --ignored --nocapture"]
fn bench_nat_fast_hotpath() {
    let _lock = BENCH_SERIALIZER.lock().unwrap_or_else(|e| e.into_inner());
    let r = run_nat_fast_bench(BenchMode::Full);
    println!("[nat_fast] aggregate_Mops/s={:.2}", r.aggregate_mops_per_s);
    for c in &r.cases {
        println!(
            "  {:<28} ({:<15}) ops={:8} elapsed_ms={:7.3} Mops/s={:8.2}",
            c.name, c.category, c.ops, c.elapsed_ms, c.mops_per_s
        );
    }
}

#[test]
#[ignore = "microbenchmark: run with -- --ignored --nocapture"]
fn bench_ndjson_parse_and_check() {
    let _lock = BENCH_SERIALIZER.lock().unwrap_or_else(|e| e.into_inner());
    let r = run_ndjson_bench(BenchMode::Full);
    println!(
        "[ndjson] bytes={} lines={} decls={} exprs={}",
        r.bytes, r.lines, r.decls, r.exprs
    );
    println!(
        "  parse_only:          iters={} p50_ms={:.3} mean_ms={:.3} ops/s={:.1} decls/s={:.0} MB/s={:.2}",
        r.parse_only.iterations,
        r.parse_only.p50_ms,
        r.parse_only.mean_ms,
        r.parse_only.ops_per_s,
        r.parse_only.decls_per_s,
        r.parse_only.mb_per_s,
    );
    println!(
        "  parse_and_check_1t:  iters={} p50_ms={:.3} mean_ms={:.3} ops/s={:.1} decls/s={:.0} MB/s={:.2} dag_ms={:.3} check_ms={:.3}",
        r.parse_and_check_1t.iterations,
        r.parse_and_check_1t.p50_ms,
        r.parse_and_check_1t.mean_ms,
        r.parse_and_check_1t.ops_per_s,
        r.parse_and_check_1t.decls_per_s,
        r.parse_and_check_1t.mb_per_s,
        r.parse_and_check_1t.last_dag_ms,
        r.parse_and_check_1t.last_check_ms,
    );
    println!(
        "  parse_and_check_{}t:  iters={} p50_ms={:.3} mean_ms={:.3} ops/s={:.1} decls/s={:.0} MB/s={:.2} dag_ms={:.3} check_ms={:.3}",
        r.parse_and_check_mt.threads,
        r.parse_and_check_mt.iterations,
        r.parse_and_check_mt.p50_ms,
        r.parse_and_check_mt.mean_ms,
        r.parse_and_check_mt.ops_per_s,
        r.parse_and_check_mt.decls_per_s,
        r.parse_and_check_mt.mb_per_s,
        r.parse_and_check_mt.last_dag_ms,
        r.parse_and_check_mt.last_check_ms,
    );
}

#[test]
#[ignore = "microbenchmark suite: emits FLK_MICROBENCH_JSON_BEGIN..END and optional FLK_MICROBENCH_OUT"]
fn bench_suite_json_report() {
    let _lock = BENCH_SERIALIZER.lock().unwrap_or_else(|e| e.into_inner());
    let report = run_full_suite(BenchMode::Full);
    let json = render_json_report(&report);
    validate_report_json(&json);
    println!("{}", format_marked_json_block(&json));
    if let Some(out_path) = write_json_out_if_set(&json) {
        println!("wrote microbench JSON report to {}", out_path.display());
    }
}
