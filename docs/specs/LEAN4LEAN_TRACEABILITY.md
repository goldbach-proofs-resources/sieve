# Lean 4 / `lean4lean` Formal Specification Traceability Matrix (Ring 0 `tcb_core/`)

This document maps every typing, definitional-equality, universe-level, inductive, quotient, literal, and environment-ordering rule in the official Lean 4 C++ kernel (`src/kernel/`) and the formalized `lean4lean` specification (`Lean4Lean.Theory.*`) directly to:

1. **Ring 0 Authoritative Implementation** (`crates/flk-kernel/src/tcb_core/`, compiled standalone via `cargo test --no-default-features --features minimal-tcb -p flk-kernel --lib` with `#![forbid(unsafe_code)]`, zero I/O, zero `flk-frontend`, and zero Ring 1 dependencies);
2. **Ring 1 Optional Acceleration Counterparts** (`crates/flk-kernel/src/accel_vm/`, strictly compiled out whenever `accel-vm` is disabled — both standalone `minimal-tcb` and CLI `--no-default-features --features native-io,minimal-tcb` — and verified via `--features verify-caches` and Ring 0 vs Ring 1 differential parity);
3. **Mutation-Tested Soundness Guards** (`tests/guard_mutation/guards.toml`, enforced at 100% kill rate in CI via `scripts/check_guard_mutation.py`).

---

## 1. Two-Ring Trust Boundary Overview

| Layer | Directory / Crate | `#![forbid(unsafe_code)]` | Compiled in `minimal-tcb` | Role |
|---|---|---:|---|---|
| **Ring 0 Core TCB** | `crates/flk-kernel/src/tcb_core/` | Yes | **Yes** | Authoritative CIC kernel: universe algebra, typing, DefEq, WHNF/iota/quot, inductive positivity & eliminators, literal canonical validation, unified `Val` heap |
| **Core IR** | `crates/flk-ir/` | Yes | **Yes** | `GlobalArena`, compact `NameId`/`LevelId`/`ExprHot`/`SrcNode` storage, bounds validation |
| **Ring 1 Accelerators** | `crates/flk-kernel/src/accel_vm/` | Yes | No | `PlanVm`, `CasesVm`, `quick_ind`, `TelePatNode`, `compute/` demand VM (`TemplateVM`, zero-memset SLP `BigNatSlab`, `#342`-verified `ListSnoc`/`ListSet`), `nat_fast`, `prim_cert`, parallel work-stealing `scheduler` |
| **Built-ins Auditor** | `crates/flk-builtins-audit/` | Yes | No | Optional `--verify-builtins` canonical primitive pinning (non-TCB post-check) |
| **Frontends** | `crates/flk-frontend/` | Yes | CLI only (`native-io,minimal-tcb`) | NDJSON (`v3.1.0`/`v3.2.0`), `.olean` v2/v4/v5 (Lean `v4.36`–`v4.38-rc1`), `.kproof` (`KPRF\x01`), `.flksnap` v1/v2, transitive axiom closure (`PagedBitset`, `LazyAxiomTracker`) |

- **Ring 0 vs Ring 1 module split**: All authoritative type-checking, DefEq, reduction, inductive, quotient, and literal validation live in `crates/flk-kernel/src/tcb_core/`, while optional fast-path caches, speculative/compiled VMs, and parallel scheduling live in `crates/flk-kernel/src/accel_vm/`.
- **Minimal-TCB build targets**: `-p flk-kernel --no-default-features --features minimal-tcb` builds Ring 0 (`flk-kernel` + `flk-ir`) without `flk-frontend`, `flk-builtins-audit`, or any Ring 1 code; the CLI build `--no-default-features --features native-io,minimal-tcb --bin sieve` pairs Ring 0 with `flk-frontend` and `flk-cli` with zero Ring 1 acceleration crates.

---

## 2. Universe Level Algebra (`Lean4Lean.Theory.VLevel`)

| Formal Rule (`lean4lean` / Lean 4 Kernel) | Ring 0 Implementation (`tcb_core/`) | Soundness Guards (`guards.toml`) | Verification Coverage |
|---|---|---|---|
| `Level.isNotZero` (`succ _`, `max` disjunct, `imax` RHS) | `tcb_core/level.rs::Levels::nonzero` | `level_nonzero_param_false` | `unit_level_nat`, Arena `bad/level_*` |
| `Level.imax u 0 = 0`, `imax u (succ v) = max u (succ v)` | `tcb_core/level.rs::Levels::imax`, `Levels::decide` | `level_imax_split` | `unit_level_nat`, `level_nat_boundary` |
| Semantic `u ≤ v` (polynomial/disjunctive decision procedure + guard case split) | `tcb_core/level.rs::Levels::leq`, `Levels::decide` | `level_leq_b_zero_rejects_nonzero`, `level_imax_split` | `unit_level_nat`, `redteam_compute_levels` |
| Semantic `u ≈ v` (`u ≤ v ∧ v ≤ u`) | `tcb_core/level.rs::Levels::eq` | `level_eq_antisymmetry` | `unit_level_nat`, Arena `bad/level_eq_*` |
| Polymorphic universe instantiation & parameter arity/declaration check | `tcb_core/level.rs::Levels::instantiate_inner`, `Levels::apply_miss` | `v2_level_instantiate_undeclared_param`, `v2_direct_undeclared_level_param`, `source_dup_level_param_reject`, `issue589_level_instantiate_arity_bounds_guard` | `unit_kernel_v2`, Arena-494 |

---

## 3. Expression Typing & Bidirectional Checking (`Lean4Lean.Theory.Typing.HasType`)

| Formal Rule (`lean4lean` / Lean 4 Kernel) | Ring 0 Implementation (`tcb_core/`) | Ring 1 Fast Path (`accel_vm/`) | Soundness Guards (`guards.toml`) |
|---|---|---|---|
| `Sort u : Sort (succ u)` | `tcb_core/infer.rs::Check::infer`, `Check::sort` | — | `infer_sort_reject_non_sort` |
| `Const c ls : instantiate(type(c), ls)` with strict prefix visibility `id < limit` | `tcb_core/check.rs::Check::decl`, `tcb_core/infer.rs::Check::infer` | `accel_vm/telescope.rs` (`TelePatNode`) | `mod_decl_prefix_cutoff`, `v2_check_root_nonempty_bounds_guard` |
| `App f a`: `f : ∀ (x : A), B`, `a : A` ⇒ `f a : B[a/x]` | `tcb_core/infer.rs::Check::infer_app_v`, `Check::infer_app_partial_const`, `Check::infer_app_slow_verify` | `accel_vm/telescope.rs::Check::infer_app_tele_fast_verify` | `infer_function_expected`, `v2_infer_app_verify_arg_type`, `v2_infer_app_const_raw_pi_verify_arg_type`, `v2_infer_app_bvar_domain_check_gate`, `v7_tele_app_verify_arg_type`, `v3_tele_pat_mono_const_name_check` |
| `Lam (x : A) b` checking against `∀ (x : A'), B` & synthesis | `tcb_core/infer.rs::Check::check`, `Check::infer` | — | `infer_lam_dom_mismatch`, `infer_check_type_mismatch`, `v2_infer_known_type_abs_tag` |
| `ForallE (x : A) B : Sort (imax u v)` (`A : Sort u`, `B : Sort v`) | `tcb_core/infer.rs::Check::infer`, `Check::sort` | — | `infer_sort_reject_non_sort` |
| `LetE (x : A := v) b` (`A : Sort u`, `v : A`, `b[v/x] : T`) | `tcb_core/infer.rs::Check::infer`, `Check::check` | — | `infer_check_type_mismatch` |
| `Proj S i e` (single-ctor non-recursive structure, field bounds, Prop-projection restriction, Format 3.2.0 `hasProjections`) | `tcb_core/infer.rs::Check::project_type`, `Check::project_type_from_obj_ty` | — | `infer_proj_field_oob`, `infer_proj_single_ctor`, `infer_proj_prop_target_field`, `infer_proj_prop_dep_prior_field`, `v320_proj_requires_has_projections` |
| `LitNat` / `LitStr` / `LitBytes` typing (`Nat`, `String`, `ByteArray`, `ByteArray.IsValidUTF8` canonical prerequisites) | `tcb_core/nat.rs::Check::validate_nat`, `Check::validate_string_lit`, `Check::validate_byte_array`, `Check::verify_string_lit_utf8_witness` | `accel_vm/prim_cert.rs` (`certify_utf8_encode`) | `nat_validate_nat_inductive_gate`, `nat_validate_string_inductive_gate`, `v2_nat_validate_string_no_premature_cache`, `v320_validate_string_rejects_legacy_string_mk`, `v320_validate_byte_array_checks_ctor_signature`, `issue586_validate_string_checks_utf8_ctor`, `issue586_validate_string_always_validates_byte_array`, `issue586_validate_byte_array_checks_uint8_inhabitation`, `issue586_canonical_utf8_witness_rejects_forged_encode`, `issue589_prim_cert_utf8_encode_u8_type0_sort_guard`, `issue589_prim_cert_safe_def_n_def_kind_guard`, `issue589_verify_utf8_witness_char_of_nat_sig_guard`, `issue589_verify_utf8_witness_reducible_transparency_guard` |
| Capture-avoiding substitution & environment closure capture | `tcb_core/replace.rs::Check::replace_scope`, `tcb_core/capture.rs`, `tcb_core/eval.rs` | `accel_vm/copies.rs` | `v2_mod_replace_capture_avoidance`, `v2_mod_replace_scope_capture_uses_authoritative_domain`, `v2_capture_free_mask_app_spine_budget_gate`, `v2_capture_sparse_env_room_gate`, `v2_eval_app_checks_heap_capacity` |

---

## 4. Reduction & Definitional Equality (`Lean4Lean.Theory.Typing.IsDefEq`)

| Formal Rule (`lean4lean` / Lean 4 Kernel) | Ring 0 Implementation (`tcb_core/`) | Ring 1 Fast Path (`accel_vm/`) | Soundness Guards (`guards.toml`) |
|---|---|---|---|
| Structural alpha-equality (`same_syntax`, no proof-irrel) | `tcb_core/equality.rs::Check::same_syntax` | — | `equality_same_syntax_sort_levels`, `v2_eq_same_syntax_const_levels`, `v2_eq_same_syntax_no_var_capture` |
| Proof irrelevance (`a, b : P` with `P : Prop` ⇒ `a ≡ b`) | `tcb_core/equality.rs::Check::compare_opt`, `Check::proof_argument` | — | `equality_proof_irrel_prop_check` |
| Universe-level Sort DefEq (`Sort l ≡ Sort r ↔ l ≈ r`) | `tcb_core/equality.rs::Check::compare_opt`, `Check::eq_iter_compare` | — | `equality_sort_levels_equiv` |
| Beta / Zeta / Delta / Proj WHNF reduction | `tcb_core/reduce.rs::Check::core`, `Check::whnf`, `Check::delta` | `accel_vm/plan_vm.rs`, `accel_vm/cases_vm.rs` | `v2_memo_delta_only_on_def_thm`, `v3_plan_vm_open_body_outer_mask_guard`, `v3_cases_vm_ctor_rule_dispatch_match` |
| Iota recursor reduction & K-like elimination (`r.k`, major type defeq to ctor type) | `tcb_core/reduce.rs::Check::iota`, `Check::iota_step`, `Check::finish_iota` (inline K-like reduction) | `accel_vm/cases_vm.rs`, `accel_vm/compute/template.rs` (`TemplateVM`, `expr_uses_params_runtime`, `try_compile_brec_on`, `classify_erased`, `detect_idem_lam_fn_reg`, `#595`/`#598`), `accel_vm/compute/machine.rs` (`try_fold_nat_rec_iterated_trans`, `#578`) | `reduce_k_like_index_defeq`, `v2_reduce_structure_eta_gates`, `v2_reduce_iota_struct_eta_non_prop`, `issue573_nat_rec_iterated_trans_requires_certified_add`, `pr595_idem_lam_rejects_non_prop_bvar_dep`, `pr595_switch_rec_nat_op_in_scope_def`, `issue597_expr_uses_params_runtime_traverses_pi`, `issue597_expr_uses_params_runtime_rejects_nonprop_app`, `issue597_expr_uses_params_runtime_traverses_lam_domain`, `issue597_try_compile_brec_on_checks_params_and_motive` |
| Quotient reduction (`Quot.lift` / `Quot.ind` on `Quot.mk`) | `tcb_core/reduce.rs::Check::reduce_app_step`, `Check::reduce_iter_inner` (inline `Quot` reduction alongside `Check::iota_step`) | — | `reduce_quot_ctor_gate` |
| Function eta (`λ x, f x ≡ f`) & Structure eta (`S.mk (e.0) ... ≡ e` with equal types, Format 3.2.0 `hasEta`) | `tcb_core/equality.rs::Check::eta`, `Check::struct_eta`, `Check::is_unit_like` | — | `v2_eq_struct_eta_type_check`, `v320_has_eta_requires_nonrec_and_proj`, `v320_tx_warm_heap_clears_unit_like` |
| Native `Nat` / `String` / `ByteArray` literal reduction & expansion (certified primitives only, total `div`/`mod` by 0, non-zero endpoint sentinel, canonical `Bool` disjointness, bounded bits -> `Declined`) | `tcb_core/nat.rs::Check::reduce_nat`, `Check::expand_literal` | `accel_vm/nat_fast.rs`, `accel_vm/compute/bignat_slab.rs` (zero-memset SLP `BigNatSlab`, `filter_sparse_bits`, `push_mul_disjoint_sparse_id`, `#594`), `accel_vm/compute/nat_ops.rs` (`same_endpoint`, scalar `Nat` ops), `accel_vm/compute/disjoint.rs`, `accel_vm/prim_cert.rs` | `v2_nat_eq_refl_shape_gate`, `v2_nat_canonical_primitives_gate`, `v2_nat_expand_string_of_list_type_gate`, `v2_nat_list_cons_signature_gate`, `v2_bool_canonical_primitives_gate`, `v2_bool_canonical_ctor_order_gate`, `v2_nat_overflow_returns_declined`, `v2_prim_cert_enabled_gate`, `v2_prim_cert_eq_ok_gate`, `v2_prim_cert_uint8_of_nat_gate`, `v2_eq_nat_succ_canonical_gate`, `v2_eq_iter_nat_succ_canonical_gate`, `nat_div_by_zero_total`, `nat_mod_by_zero_total`, `v2_compute_nat_div_by_zero_total`, `v2_compute_same_endpoint_zero_sentinel`, `v2_compute_disjoint_bool_canonical_gate`, `issue489_disjoint_sparse_mul_gap_strict` |
| `#342`-Verified stdlib list shortcuts (`List.concat` / `List.set`, strictly gated by universal symbolic induction probes below `limit`) | `tcb_core/reduce.rs` (authoritative `iota` / `delta` fallback) | `accel_vm/compute/stdlib_probe.rs` (`verify_list_concat`, `verify_list_set`), `accel_vm/compute/machine.rs` (`Cell::ListSnoc`, `flatten_list_snoc_step`, `step_list_set_loop`, `#591`) | `v2_compute_verify_list_concat_step_ih`, `v2_compute_verify_list_set_zero_step_val`, `v2_compute_verify_list_set_succ_step_ih` |
| Memo & cache generation/invalidation soundness (including `OPEN_LEVELS` closed/captured thunk exclusion & rollback eviction) | `tcb_core/heap.rs`, `tcb_core/index.rs` | `accel_vm/scheduler.rs`, `accel_vm/compute/machine.rs`, `accel_vm/compute/state.rs` (`SharedNaturals::retain_names_below`) | `v2_index_sparse_register_uses_len`, `v2_heap_maybe_clear_bounds_env`, `v2_heap_default_session_budget_zero_gate`, `v2_start_checks_heap_capacity`, `v2_value_cache_dirty_clear_gate`, `v2_value_cache_upgrade_resets_dirty`, `v2_eq_cache_clear_bumps_gen`, `v2_q2_backward_steal_monotonicity`, `v2_compute_shared_naturals_rollback`, `v2_compute_closed_cache_open_levels_def`, `v2_compute_closed_cache_open_levels_thunk`, `v2_compute_captured_cache_open_levels`, `issue589_scheduler_pin_end_utf8_encode_valid_after_guard` |

---

## 5. Inductive Types & Recursor Verification (`Lean4Lean.Theory.Inductive`)

| Formal Rule (`lean4lean` / Lean 4 Kernel) | Ring 0 Implementation (`tcb_core/`) | Ring 1 Fast Path (`accel_vm/`) | Soundness Guards (`guards.toml`) |
|---|---|---|---|
| Mutual inductive block `all` bijection & parameter uniformity | `tcb_core/inductive.rs::Check::inductive` | `accel_vm/quick_ind.rs` | `inductive_block_all_bijection` |
| Strict positivity (no negative occurrences in arrow domains; no hidden delta-reduced nesting; reflexive after WHNF; nested index independence) | `tcb_core/inductive.rs::Check::occurs`, `Check::nested_family`, `Check::recursive_field`, `Check::mark_nested` | `accel_vm/quick_ind.rs` | `inductive_positivity_dom_occ_check`, `v2_ind_nested_by_reduction`, `v2_ind_reflexive_after_whnf`, `v2_ind_nested_index_type_occ` |
| Constructor field universe constraints (`field_u ≤ ind_u` unless `Prop`) | `tcb_core/inductive.rs::Check::constructors` | `accel_vm/quick_ind.rs` | `inductive_field_universe_constraint`, `v3_quick_ind_field_universe_bound` |
| Large elimination & singleton Prop elimination (`eliminates_into_type`, Format 3.2.0 `impredicative` / `hasLargeElim` / `hasEta` / `isK`) | `tcb_core/inductive.rs::Check::eliminates_into_type`, `Check::recursors` (inline `is_k` computation), `Check::inductive` | — | `inductive_can_elim_to_type_ctor_check`, `inductive_can_elim_to_type_multi_ctor`, `inductive_compute_is_k_zero_level`, `v320_impredicative_requires_prop`, `v320_has_eta_requires_nonrec_and_proj`, `v320_large_elim_rejects_impredicative`, `v320_small_elim_requires_empty_rules` |
| Recursor signature, `k` flag, `nfields`, and strict alpha-equality of iota rule RHS (no proof-irrel poisoning) | `tcb_core/inductive.rs::Check::recursors`, `Check::rule_rhs` | — | `inductive_validate_rec_k_flag`, `inductive_validate_rec_rule_nfields`, `inductive_strict_alpha_eq_rule_rhs`, `inductive_type_ann_identity_check` |

---

## 6. Quotient Primitive Verification (`Lean4Lean.Theory.Quot`)

| Formal Rule (`lean4lean` / Lean 4 Kernel) | Ring 0 Implementation (`tcb_core/`) | Soundness Guards (`guards.toml`) |
|---|---|---|
| Reserved quotient names (`Quot`, `Quot.mk`, `Quot.lift`, `Quot.ind`) | `crates/flk-kernel/src/source/lower.rs` | `source_reserved_quot_name` |
| `Eq` / `Eq.refl` prerequisite check before accepting `Quot` | `tcb_core/quot.rs::Check::quotient_eq`, `Check::quotient` | `quot_require_eq_prereq`, `quot_validate_eq_ctor_shape` |
| Exact universe parameter arity, Format 3.2.0 `Sort (max 1 u)`, and strict structural type syntax of all 4 primitives | `tcb_core/quot.rs::Check::quotient`, `Check::quotient_name` | `quot_validate_type_syntax`, `v2_quot_level_param_arity`, `v320_quot_sort_max_1_u` |

---

## 7. Declarations, Safety Policies, & Environment Integrity

| Formal Rule / Trust Policy | Implementation | Soundness Guards (`guards.toml`) |
|---|---|---|
| Theorem type must live in `Prop` (`Sort 0`) | `tcb_core/infer.rs::Check::declaration`, `Check::declaration_check_raw`, `Check::declaration_type_only` (dispatched by `tcb_core/check.rs::Check::check_group`) | `infer_theorem_require_prop` |
| Unique constant names, closed expressions (no loose BVars), valid `Const` & `all`-group NameId bounds, acyclic expression DAG, worker panic propagation | `source/lower.rs`, `source/subset.rs`, `direct.rs`, `tx.rs` | `source_dup_decl_reject`, `v2_src_decl_all_oob_name_rejected`, `v2_src_const_name_bounds_unified`, `v2_src_subset_cycle_detection`, `v2_direct_const_name_bounds`, `v2_direct_loose_bvar_exact`, `v2_direct_high_root_worker_panic_propagate`, `v2_tx_validate_expr_u16_max_exact_fallback`, `v2_direct_compact_name_dedup` |
| `StrictArena` policy: reject `unsafe`/`partial`, decline compiler axioms (`Lean.trustCompiler`, `ofReduceBool`, `ofReduceNat`) | `source/sync.rs`, `crates/flk-cli/src/runner.rs` | `source_strict_arena_unsafe_partial_def`, `source_strict_arena_unsafe_axiom`, `source_strict_arena_unsafe_inductive`, `source_strict_arena_decline_axiom`, `main_standalone_kproof_compiler_axiom_gate` |
| Built-in canonical pinning (`--verify-builtins`) & transitive axiom auditing (`--allowed-axioms`, `--check-axioms-of`) | `crates/flk-builtins-audit/`, `crates/flk-frontend/src/axiom_audit.rs`, `crates/flk-cli/src/report.rs` | `v2_builtins_pin_def_eq_gate`, `v2_builtins_spec_ind_meta_gate`, `v320_audit_pins_byte_array_size_step`, `v320_audit_pins_byte_array_get_as_nat_head`, `issue589_audit_utf8_chain_def_lparams_guard`, `main_allowed_axioms_whitelist`, `main_check_axioms_missing_root`, `main_transitive_axiom_closure_let`, `main_non_consuming_verify_builtins_pin_gate`, `main_consuming_verify_builtins_pin_gate`, `main_ndjson_consuming_verify_builtins_pin_gate` |
| Frontend binary integrity (`.olean` header flags, `.kproof` magic/no-FVar, lazy `.olean` TOCTOU `FileIdentity`, NDJSON leading `meta` header & Format 3.2.0 hex case) | `crates/flk-frontend/src/parse/` | `olean_header_flags`, `kproof_magic_check`, `kproof_reject_fvar_mvar_expr_tags`, `olean_lazy_file_identity_toctou_gate`, `olean_lazy_sidecar_file_identity_toctou_gate`, `v320_byte_array_reject_uppercase_hex`, `issue590_strict_arena_require_meta_header` |
| Differential & builtin-declaration mutation fuzzing (`#593`: Ring 0 vs Ring 1 parity under `--features verify-caches`, `GlobalArena` vs `DirectProgram`, `-j 1` vs `-j 2`, zero axiom-free `False` accepts) | `tests/fuzz_differential_soundness.rs`, `tests/common/builtin_fuzzer.rs`, `fuzz/fuzz_targets/fuzz_builtin_soundness.rs` | Enforced continuously across `v3.1.0`/`v3.2.0` mutated builtin environments (non-vacuous canonical prelude controls + exploit targets) |

---

## 8. Reproducible Verification Commands

```bash
# 1. Verify standalone Ring 0 TCB (zero flk-frontend, zero Ring 1 accelerators compiled in)
cargo test --offline --locked --no-default-features --features minimal-tcb -p flk-kernel --lib --release

# 2. Verify minimal-TCB CLI pairing Ring 0 with flk-frontend (zero Ring 1 crates)
cargo check --offline --locked --no-default-features --features native-io,minimal-tcb --bin sieve

# 3. Verify iterative-driver parity (`NATIVE_DEPTH_LIMIT = 0`)
cargo test --offline --locked --features force-iter -p flk-kernel --lib --release

# 4. Verify Ring 1 cache self-verification & differential builtin-mutation suite (`0` mismatches against Ring 0)
cargo test --offline --locked --features verify-caches -p flk-kernel --lib --release
cargo test --offline --locked --features verify-caches --test fuzz_differential_soundness --release

# 5. Run full 160-guard mutation gate
python3 scripts/check_guard_mutation.py --jobs 4 --strict

# 6. Run official Lean 4 C++ kernel .olean parity benchmark
python3 scripts/bench_olean_lean4checker_parity.py --bin target/release/sieve --with-lazy
```
