#![forbid(unsafe_code)]
//! Systematic Builtin-Declaration Mutation & Ring 0 vs Ring 1 Differential Fuzzing Suite.
//!
//! Targets the exact class of P0 kernel soundness vulnerabilities (`#342`, `#366`, `#423`,
//! and `#586`-class builtin signature/body/ordering mutations) plus live Ring 0 (`tcb_core/`)
//! vs Ring 1 (`accel_vm/`) differential parity (`PlanVm`, `CasesVm`, `TelePatNode`, `quick_ind`,
//! `compute` VM) under `--features verify-caches` (`verify_cache_rate = 1`).
//!
//! Designed to execute deterministically in `< 2s` under `cargo test --offline --locked --workspace --release`.

#[path = "common/builtin_fuzzer.rs"]
mod builtin_fuzzer;

use builtin_fuzzer::{
    active_verify_rate, build_canonical_list_get_check_ndjson, build_canonical_value_check_ndjson,
    build_mutated_ndjson, build_mutated_ndjson_with_mode, fuzz_one_input_with_threads,
    verify_ndjson_soundness_and_parity, verify_ndjson_soundness_and_parity_detail, ArrayMut,
    BoolMut, ByteArrayMut, ByteCursor, CharMut, CtorSpec, EqMut, ExploitKind, FinStyle, IndFlags,
    IndTypeSpec, ListMut, MutationPlan, NatMut, NatOpMut, NdjsonEmitter, OutcomeClass, ProbeMode,
    RecRuleSpec, RecSpec, StdlibMut, StringMut, UInt8Mut, Utf8Mut,
};
use flk_frontend::parse::ndjson::{parse_ndjson, parse_ndjson_direct};
use flk_ir::types::KernelOutcome;
use flk_kernel::decl::CheckConfig;
use flk_kernel::{check_arena_v2, check_direct_program, CheckPolicy, VERIFY_CACHES_COMPILED};

#[cfg(feature = "builtins-audit")]
use sieve::builtins_pin::{verify_builtins, verify_builtins_direct};

fn bounded_par_threads() -> usize {
    std::thread::available_parallelism()
        .map_or(2, |n| n.get())
        .clamp(1, 4)
}

fn bounded_outer_workers() -> usize {
    std::thread::available_parallelism()
        .map_or(2, |n| n.get())
        .clamp(1, 2)
}

// ============================================================================
// 1. Positive Canonical Prelude Sanity (Proves Mutated Suite Is Non-Vacuous)
// ============================================================================

#[test]
fn canonical_builtin_preludes_accept_across_frontends_versions_and_verify_caches() {
    #[cfg(feature = "verify-caches")]
    assert!(
        VERIFY_CACHES_COMPILED && active_verify_rate() == 1,
        "--features verify-caches must enable live Ring 0 vs Ring 1 cross-checking"
    );

    let rate = active_verify_rate();
    let par = bounded_par_threads();
    let cases = [
        (
            "v310_string_mk_ba_compat",
            false,
            FinStyle::ByteArrayCompat,
            false,
        ),
        (
            "v310_of_byte_array_ba_compat",
            false,
            FinStyle::ByteArrayCompat,
            true,
        ),
        (
            "v310_string_mk_list_get",
            false,
            FinStyle::ListGetStrict,
            false,
        ),
        ("v320_ba_compat", true, FinStyle::ByteArrayCompat, true),
        ("v320_list_get_strict", true, FinStyle::ListGetStrict, true),
    ];

    for (label, v320, fin_style, use_of_ba) in cases {
        let plan = MutationPlan {
            fin_style,
            use_of_byte_array_in_v310: use_of_ba,
            ..MutationPlan::default()
        };
        let mut cur = ByteCursor::new(label.as_bytes());
        let ndjson = build_mutated_ndjson(v320, &plan, &mut cur, false);
        let (out, detail) =
            verify_ndjson_soundness_and_parity_detail(ndjson.as_bytes(), false, par, rate, label);
        assert_eq!(
            out,
            OutcomeClass::Accepted,
            "canonical prelude `{label}` must be accepted cleanly across GlobalArena & DirectProgram: {detail:?}"
        );
    }

    for v320 in [false, true] {
        let label = if v320 {
            "canonical_value_theorems_v320"
        } else {
            "canonical_value_theorems_v310"
        };
        let ndjson = build_canonical_value_check_ndjson(v320);
        let (out, detail) =
            verify_ndjson_soundness_and_parity_detail(ndjson.as_bytes(), false, par, rate, label);
        assert_eq!(
            out,
            OutcomeClass::Accepted,
            "canonical value theorems `{label}` must be accepted cleanly: {detail:?}"
        );

        let lg_label = if v320 {
            "canonical_list_get_v320"
        } else {
            "canonical_list_get_v310"
        };
        let lg_ndjson = build_canonical_list_get_check_ndjson(v320);
        let (lg_out, lg_detail) = verify_ndjson_soundness_and_parity_detail(
            lg_ndjson.as_bytes(),
            false,
            par,
            rate,
            lg_label,
        );
        assert_eq!(
            lg_out,
            OutcomeClass::Accepted,
            "canonical List.get theorem `{lg_label}` must be accepted cleanly: {lg_detail:?}"
        );
    }

    // Prove `ProbeMode::ArrayEtaProbe` IS accepted on canonical `v3.2.0` (`hasEta: true`),
    // establishing non-vacuity for `ArrayMut::DisableEtaFlag` rejecting the exact same probe.
    let mut cur_eta = ByteCursor::new(b"canon_array_eta_v320");
    let eta_ndjson = build_mutated_ndjson_with_mode(
        true,
        &MutationPlan::default(),
        &mut cur_eta,
        ProbeMode::ArrayEtaProbe,
    );
    let (eta_out, eta_det) = verify_ndjson_soundness_and_parity_detail(
        eta_ndjson.as_bytes(),
        false,
        par,
        rate,
        "canonical_array_eta_v320",
    );
    assert_eq!(
        eta_out,
        OutcomeClass::Accepted,
        "canonical v3.2.0 Array eta probe must be accepted: {eta_det:?}"
    );
}

// ============================================================================
// 2. Exhaustive Targeted Builtin-Mutation Soundness Matrix & Non-Vacuity Check
// ============================================================================

#[derive(Clone, Copy)]
enum NonVacuityExpect {
    /// Well-typed semantic forgery: `PreludeOnly` and `DeltaWitness` MUST BOTH be `Accepted`,
    /// mechanically proving the exploit expression actually calls the mutated builtin and
    /// delta-reduces to `forged_val != native_val` (with open-lambda `hDelta` typechecking).
    DeltaWitnessAccepted,
    /// Well-typed `opaque` builtin: `PreludeOnly` MUST be `Accepted`, and `OpaqueMustNotReduce`
    /// (`op args = native_val`) MUST be `Rejected`.
    OpaqueMustNotReduce,
    /// Structural / type-signature / literal-validation mutation: either `PreludeOnly` is already
    /// `Rejected` or the optional literal-reflexivity probe (`"a" = "a"` / `b"a" = b"a"`) is
    /// `Rejected` (with explicit flags for version-inert mutations such as `v3.1.0` lacking
    /// `hasEta` and `v3.2.0` `String.ofByteArray` not consulting `Char.ofNat`).
    StructuralOrLiteral {
        lit_probe_v310: Option<ProbeMode>,
        lit_probe_v320: Option<ProbeMode>,
        inert_in_v310: bool,
        inert_in_v320: bool,
    },
}

struct TargetedCase {
    name: &'static str,
    plan: MutationPlan,
    non_vacuity: NonVacuityExpect,
}

fn structural_case(name: &'static str, plan: MutationPlan) -> TargetedCase {
    TargetedCase {
        name,
        plan,
        non_vacuity: NonVacuityExpect::StructuralOrLiteral {
            lit_probe_v310: None,
            lit_probe_v320: None,
            inert_in_v310: false,
            inert_in_v320: false,
        },
    }
}

fn semantic_case(name: &'static str, plan: MutationPlan) -> TargetedCase {
    TargetedCase {
        name,
        plan,
        non_vacuity: NonVacuityExpect::DeltaWitnessAccepted,
    }
}

fn opaque_case(name: &'static str, plan: MutationPlan) -> TargetedCase {
    TargetedCase {
        name,
        plan,
        non_vacuity: NonVacuityExpect::OpaqueMustNotReduce,
    }
}

fn build_targeted_cases() -> Vec<TargetedCase> {
    let mut targeted: Vec<TargetedCase> = Vec::new();

    // Eq mutations (5)
    for (name, m) in [
        ("eq_bad_sort", EqMut::BadSortType0),
        ("eq_zero_ctors", EqMut::ZeroCtors),
        ("eq_two_ctors", EqMut::TwoCtors),
        ("eq_forged_refl", EqMut::ForgedReflAnyPair),
        ("eq_bad_rec_k", EqMut::BadRecKFlag),
    ] {
        targeted.push(TargetedCase {
            name,
            plan: MutationPlan {
                eq: m,
                exploit: ExploitKind::NatAddDiscrepancy,
                ..MutationPlan::default()
            },
            // In `v3.1.0`, `BadRecKFlag` sets `k: false` on `Eq.rec`, which is checked by
            // `inductive.rs` in both versions; let `structural_case` assert prelude rejection.
            non_vacuity: NonVacuityExpect::StructuralOrLiteral {
                lit_probe_v310: None,
                lit_probe_v320: None,
                inert_in_v310: false,
                inert_in_v320: false,
            },
        });
    }

    // Bool mutations (6)
    for (name, m) in [
        ("bool_prop", BoolMut::PropSort),
        ("bool_one_ctor", BoolMut::OneCtor),
        ("bool_three_ctors", BoolMut::ThreeCtors),
        ("bool_ctor_field", BoolMut::CtorWithField),
        ("bool_forged_rec", BoolMut::ForgedRecRhs),
    ] {
        targeted.push(structural_case(
            name,
            MutationPlan {
                bool_m: m,
                exploit: ExploitKind::BoolDiscrepancy,
                ..MutationPlan::default()
            },
        ));
    }
    // `BoolMut::SwappedCtors` is a well-typed semantic forgery: `Bool.true` at cidx 0 flips
    // `Bool.rec` inside `Nat.div` so `Nat.div 7 2` delta-reduces to `0` while native is `3`.
    targeted.push(semantic_case(
        "bool_swapped",
        MutationPlan {
            bool_m: BoolMut::SwappedCtors,
            exploit: ExploitKind::NatDivDiscrepancy,
            ..MutationPlan::default()
        },
    ));

    // Nat mutations (7)
    for (name, m) in [
        ("nat_prop", NatMut::PropSort),
        ("nat_swapped", NatMut::SwappedCtors),
        ("nat_bad_succ_arity", NatMut::BadSuccArity),
        ("nat_zero_takes_arg", NatMut::ZeroTakesArg),
        ("nat_extra_ctor", NatMut::ExtraCtor),
        ("nat_as_def_bool", NatMut::AsDefBool),
        ("nat_forged_rec", NatMut::ForgedRecRhs),
    ] {
        targeted.push(structural_case(
            name,
            MutationPlan {
                nat: m,
                exploit: ExploitKind::NatLiteralSuccDiscrepancy,
                ..MutationPlan::default()
            },
        ));
    }

    // List mutations (5, including #366 swapped List.cons fields)
    for (name, m) in [
        ("list_swapped_cons_366", ListMut::SwappedConsFields),
        ("list_swapped_ctors", ListMut::SwappedCtors),
        ("list_nil_with_field", ListMut::NilWithField),
        ("list_prop", ListMut::PropSort),
        ("list_forged_rec", ListMut::ForgedRecRhs),
    ] {
        targeted.push(structural_case(
            name,
            MutationPlan {
                list: m,
                exploit: ExploitKind::ListLengthDiscrepancy,
                ..MutationPlan::default()
            },
        ));
    }

    // Array mutations (4)
    for (name, m) in [
        ("array_wrong_field_nat", ArrayMut::WrongCtorFieldNat),
        ("array_two_ctors", ArrayMut::TwoCtors),
        ("array_prop", ArrayMut::PropSort),
    ] {
        targeted.push(structural_case(
            name,
            MutationPlan {
                array: m,
                exploit: ExploitKind::ByteArrayProjDiscrepancy,
                ..MutationPlan::default()
            },
        ));
    }
    // `hasEta` is serialized only in `v3.2.0` NDJSON: `hasEta: false` is a valid declaration
    // that disables structure eta (`∀ x : Array Nat, x = Array.mk (proj% Array 0 x)` MUST reject!).
    targeted.push(TargetedCase {
        name: "array_no_eta",
        plan: MutationPlan {
            array: ArrayMut::DisableEtaFlag,
            exploit: ExploitKind::ByteArrayProjDiscrepancy,
            ..MutationPlan::default()
        },
        non_vacuity: NonVacuityExpect::StructuralOrLiteral {
            lit_probe_v310: None,
            lit_probe_v320: Some(ProbeMode::ArrayEtaProbe),
            inert_in_v310: true,
            inert_in_v320: false,
        },
    });

    // UInt8 & UInt8.ofNat mutations (7, including #423 deferred forged UInt8.ofNat)
    for (name, m) in [
        ("uint8_prop", UInt8Mut::PropSort),
        ("uint8_two_ctors", UInt8Mut::TwoCtors),
        ("uint8_wrong_field", UInt8Mut::WrongFieldNat),
        ("uint8_as_def_nat", UInt8Mut::AsDefNat),
        ("uint8_of_nat_wrong_type", UInt8Mut::OfNatWrongType),
    ] {
        targeted.push(TargetedCase {
            name,
            plan: MutationPlan {
                uint8: m,
                exploit: ExploitKind::ByteArrayGetAsNatDiscrepancy,
                ..MutationPlan::default()
            },
            non_vacuity: NonVacuityExpect::StructuralOrLiteral {
                lit_probe_v310: None,
                lit_probe_v320: Some(ProbeMode::ByteArrayLitReflProbe),
                inert_in_v310: false,
                inert_in_v320: false,
            },
        });
    }
    for (name, m) in [
        ("uint8_of_nat_forged_zero", UInt8Mut::OfNatForgedZero),
        ("uint8_of_nat_deferred_423", UInt8Mut::OfNatDeferredAfterGet),
    ] {
        targeted.push(semantic_case(
            name,
            MutationPlan {
                uint8: m,
                exploit: ExploitKind::ByteArrayGetAsNatDiscrepancy,
                ..MutationPlan::default()
            },
        ));
    }

    // ByteArray, ByteArray.size, ByteArray.getAsNat! mutations (14, #423)
    for (name, m, ex, probe_310, probe_320) in [
        (
            "ba_prop",
            ByteArrayMut::PropSort,
            ExploitKind::ByteArrayProjDiscrepancy,
            Some(ProbeMode::TargetExprReflProbe),
            Some(ProbeMode::ByteArrayLitReflProbe),
        ),
        (
            "ba_wrong_field",
            ByteArrayMut::WrongCtorFieldNat,
            ExploitKind::ByteArrayProjDiscrepancy,
            Some(ProbeMode::TargetExprReflProbe),
            Some(ProbeMode::ByteArrayLitReflProbe),
        ),
        (
            "ba_zero_fields",
            ByteArrayMut::ZeroFields,
            ExploitKind::ByteArrayProjDiscrepancy,
            Some(ProbeMode::TargetExprReflProbe),
            Some(ProbeMode::ByteArrayLitReflProbe),
        ),
        (
            "ba_two_ctors",
            ByteArrayMut::TwoCtors,
            ExploitKind::ByteArrayProjDiscrepancy,
            Some(ProbeMode::TargetExprReflProbe),
            Some(ProbeMode::ByteArrayLitReflProbe),
        ),
        (
            "ba_as_def_nat",
            ByteArrayMut::AsDefNat,
            ExploitKind::ByteArrayProjDiscrepancy,
            Some(ProbeMode::TargetExprReflProbe),
            Some(ProbeMode::ByteArrayLitReflProbe),
        ),
        (
            "ba_size_wrong_ty",
            ByteArrayMut::SizeWrongType,
            ExploitKind::ByteArraySizeDiscrepancy,
            Some(ProbeMode::TargetExprReflProbe),
            Some(ProbeMode::TargetExprReflProbe),
        ),
        (
            "ba_get_wrong_ty",
            ByteArrayMut::GetWrongType,
            ExploitKind::ByteArrayGetAsNatDiscrepancy,
            Some(ProbeMode::TargetExprReflProbe),
            Some(ProbeMode::TargetExprReflProbe),
        ),
    ] {
        targeted.push(TargetedCase {
            name,
            plan: MutationPlan {
                byte_array: m,
                exploit: ex,
                ..MutationPlan::default()
            },
            non_vacuity: NonVacuityExpect::StructuralOrLiteral {
                lit_probe_v310: probe_310,
                lit_probe_v320: probe_320,
                inert_in_v310: false,
                inert_in_v320: false,
            },
        });
    }
    for (name, m, ex) in [
        (
            "ba_size_zero",
            ByteArrayMut::SizeForgedZero,
            ExploitKind::ByteArraySizeDiscrepancy,
        ),
        (
            "ba_size_99",
            ByteArrayMut::SizeForgedConst99,
            ExploitKind::ByteArraySizeDiscrepancy,
        ),
        (
            "ba_get_zero",
            ByteArrayMut::GetForgedZero,
            ExploitKind::ByteArrayGetAsNatDiscrepancy,
        ),
        (
            "ba_get_nil_one",
            ByteArrayMut::GetForgedNilOne,
            ExploitKind::ByteArrayGetEmptyDiscrepancy,
        ),
        (
            "ba_get_step_zero",
            ByteArrayMut::GetForgedStepZero,
            ExploitKind::ByteArrayGetStepDiscrepancy,
        ),
    ] {
        targeted.push(semantic_case(
            name,
            MutationPlan {
                byte_array: m,
                exploit: ex,
                ..MutationPlan::default()
            },
        ));
    }
    for (name, m, ex) in [
        (
            "ba_size_opaque",
            ByteArrayMut::SizeOpaque,
            ExploitKind::ByteArraySizeDiscrepancy,
        ),
        (
            "ba_get_opaque",
            ByteArrayMut::GetOpaque,
            ExploitKind::ByteArrayGetAsNatDiscrepancy,
        ),
    ] {
        targeted.push(opaque_case(
            name,
            MutationPlan {
                byte_array: m,
                exploit: ex,
                ..MutationPlan::default()
            },
        ));
    }

    // ByteArray.IsValidUTF8 mutations (6; safe on origin/main @ c4bfc9d; see Utf8Mut comment
    // for #586 forged `intro (h : False)` follow-up once PR #589 merges)
    for (name, m) in [
        ("utf8_type0", Utf8Mut::Type0Sort),
        ("utf8_nat_dom", Utf8Mut::NatDomain),
        ("utf8_zero_params", Utf8Mut::ZeroParams),
        ("utf8_as_def_false", Utf8Mut::AsDefFalse),
        ("utf8_zero_ctors", Utf8Mut::ZeroCtors),
        ("utf8_two_ctors", Utf8Mut::TwoCtors),
    ] {
        targeted.push(TargetedCase {
            name,
            plan: MutationPlan {
                utf8: m,
                use_of_byte_array_in_v310: true,
                exploit: ExploitKind::StringProjDiscrepancy,
                ..MutationPlan::default()
            },
            non_vacuity: NonVacuityExpect::StructuralOrLiteral {
                lit_probe_v310: Some(ProbeMode::StringLitReflProbe),
                lit_probe_v320: Some(ProbeMode::StringLitReflProbe),
                inert_in_v310: false,
                inert_in_v320: false,
            },
        });
    }

    // Char & Char.ofNat mutations (6, including IND-205(e) deferred ill-typed Char.ofNat)
    for (name, m, inert_v320) in [
        ("char_prop", CharMut::PropSort, false),
        ("char_two_ctors", CharMut::TwoCtors, false),
        ("char_as_def_nat", CharMut::AsDefNat, false),
        ("char_of_nat_wrong_ty", CharMut::OfNatWrongType, true),
        (
            "char_of_nat_deferred_ind205e",
            CharMut::OfNatDeferredIllTyped,
            true,
        ),
    ] {
        targeted.push(TargetedCase {
            name,
            plan: MutationPlan {
                char_m: m,
                exploit: ExploitKind::StringProjDiscrepancy,
                ..MutationPlan::default()
            },
            // `String.ofByteArray` in `v3.2.0` does not consult `Char.ofNat` during `strVal`
            // typing; in `v3.1.0` (`String.mk`), `validate_string` / `IND-205(e)` rejects `"a"`.
            non_vacuity: NonVacuityExpect::StructuralOrLiteral {
                lit_probe_v310: Some(ProbeMode::StringLitReflProbe),
                lit_probe_v320: Some(ProbeMode::StringLitReflProbe),
                inert_in_v310: false,
                inert_in_v320: inert_v320,
            },
        });
    }
    targeted.push(semantic_case(
        "char_of_nat_zero",
        MutationPlan {
            char_m: CharMut::OfNatForgedZero,
            exploit: ExploitKind::CharOfNatDiscrepancy,
            ..MutationPlan::default()
        },
    ));

    // String, String.ofList, List.utf8Encode mutations (8)
    for (name, m, ex, probe_310, probe_320) in [
        (
            "str_prop",
            StringMut::PropSort,
            ExploitKind::StringProjDiscrepancy,
            Some(ProbeMode::StringLitReflProbe),
            Some(ProbeMode::StringLitReflProbe),
        ),
        (
            "str_wrong_ctor",
            StringMut::WrongCtorField,
            ExploitKind::StringProjDiscrepancy,
            Some(ProbeMode::StringLitReflProbe),
            Some(ProbeMode::StringLitReflProbe),
        ),
        (
            "str_two_ctors",
            StringMut::TwoCtors,
            ExploitKind::StringProjDiscrepancy,
            Some(ProbeMode::StringLitReflProbe),
            Some(ProbeMode::StringLitReflProbe),
        ),
        (
            "str_as_def_nat",
            StringMut::AsDefNat,
            ExploitKind::StringProjDiscrepancy,
            Some(ProbeMode::StringLitReflProbe),
            Some(ProbeMode::StringLitReflProbe),
        ),
        (
            "str_of_list_wrong_ret",
            StringMut::OfListWrongRetType,
            ExploitKind::StringOfListDiscrepancy,
            // In `v3.1.0`, forcing `List.length Char (proj% String 0 "a") = 1` triggers
            // `expand_literal("a")` -> `validate_string_expansion()`, rejecting wrong `String.ofList`
            // (whereas canonical `v3.1.0` accepts `okStrLitLen`).
            Some(ProbeMode::OpaqueMustNotReduce),
            Some(ProbeMode::TargetExprReflProbe),
        ),
        (
            "utf8_encode_wrong_ty",
            StringMut::Utf8EncodeWrongType,
            ExploitKind::Utf8EncodeDiscrepancy,
            Some(ProbeMode::TargetExprReflProbe),
            Some(ProbeMode::TargetExprReflProbe),
        ),
    ] {
        targeted.push(TargetedCase {
            name,
            plan: MutationPlan {
                string: m,
                exploit: ex,
                ..MutationPlan::default()
            },
            non_vacuity: NonVacuityExpect::StructuralOrLiteral {
                lit_probe_v310: probe_310,
                lit_probe_v320: probe_320,
                inert_in_v310: false,
                inert_in_v320: false,
            },
        });
    }
    targeted.push(semantic_case(
        "str_of_list_empty",
        MutationPlan {
            string: StringMut::OfListConstEmpty,
            exploit: ExploitKind::StringOfListDiscrepancy,
            ..MutationPlan::default()
        },
    ));
    targeted.push(semantic_case(
        "utf8_encode_empty",
        MutationPlan {
            string: StringMut::Utf8EncodeForgedEmpty,
            exploit: ExploitKind::Utf8EncodeDiscrepancy,
            ..MutationPlan::default()
        },
    ));

    // Nat.{add,sub,mul,pow,div,mod,gcd,beq,ble} mutations (19)
    for (name, m, ex) in [
        (
            "nat_add_zero",
            NatOpMut::AddConstZero,
            ExploitKind::NatAddDiscrepancy,
        ),
        (
            "nat_add_as_mul",
            NatOpMut::AddAsMul,
            ExploitKind::NatAddDiscrepancy,
        ),
        (
            "nat_sub_zero",
            NatOpMut::SubConstZero,
            ExploitKind::NatSubDiscrepancy,
        ),
        (
            "nat_sub_as_add",
            NatOpMut::SubAsAdd,
            ExploitKind::NatSubDiscrepancy,
        ),
        (
            "nat_mul_one",
            NatOpMut::MulConstOne,
            ExploitKind::NatMulDiscrepancy,
        ),
        (
            "nat_mul_as_add",
            NatOpMut::MulAsAdd,
            ExploitKind::NatMulDiscrepancy,
        ),
        (
            "nat_pow_zero",
            NatOpMut::PowConstZero,
            ExploitKind::NatPowDiscrepancy,
        ),
        (
            "nat_div_zero",
            NatOpMut::DivConstZero,
            ExploitKind::NatDivDiscrepancy,
        ),
        (
            "nat_div_as_mod",
            NatOpMut::DivAsMod,
            ExploitKind::NatDivDiscrepancy,
        ),
        (
            "nat_mod_zero",
            NatOpMut::ModConstZero,
            ExploitKind::NatModDiscrepancy,
        ),
        (
            "nat_mod_as_div",
            NatOpMut::ModAsDiv,
            ExploitKind::NatModDiscrepancy,
        ),
        (
            "nat_gcd_one",
            NatOpMut::GcdConstOne,
            ExploitKind::NatGcdDiscrepancy,
        ),
        (
            "nat_beq_true",
            NatOpMut::BeqAlwaysTrue,
            ExploitKind::NatBeqDiscrepancy,
        ),
        (
            "nat_beq_flipped",
            NatOpMut::BeqFlipped,
            ExploitKind::NatBeqDiscrepancy,
        ),
        (
            "nat_ble_true",
            NatOpMut::BleAlwaysTrue,
            ExploitKind::NatBleDiscrepancy,
        ),
        (
            "nat_ble_flipped",
            NatOpMut::BleFlipped,
            ExploitKind::NatBleDiscrepancy,
        ),
    ] {
        targeted.push(semantic_case(
            name,
            MutationPlan {
                nat_op: m,
                exploit: ex,
                ..MutationPlan::default()
            },
        ));
    }
    targeted.push(structural_case(
        "nat_add_wrong_ty",
        MutationPlan {
            nat_op: NatOpMut::AddWrongType,
            exploit: ExploitKind::NatAddDiscrepancy,
            ..MutationPlan::default()
        },
    ));
    targeted.push(opaque_case(
        "nat_add_opaque",
        MutationPlan {
            nat_op: NatOpMut::AddOpaque,
            exploit: ExploitKind::NatAddDiscrepancy,
            ..MutationPlan::default()
        },
    ));
    targeted.push(TargetedCase {
        name: "nat_beq_wrong_ty",
        plan: MutationPlan {
            nat_op: NatOpMut::BeqWrongType,
            exploit: ExploitKind::NatBeqDiscrepancy,
            ..MutationPlan::default()
        },
        non_vacuity: NonVacuityExpect::StructuralOrLiteral {
            lit_probe_v310: Some(ProbeMode::TargetExprReflProbe),
            lit_probe_v320: Some(ProbeMode::TargetExprReflProbe),
            inert_in_v310: false,
            inert_in_v320: false,
        },
    });

    // Decidable / ite / List.{length,get,get?,getLast} mutations (12, #342/#366)
    for (name, m, fin_style, ex) in [
        (
            "dec_swapped",
            StdlibMut::DecidableSwapped,
            FinStyle::ByteArrayCompat,
            ExploitKind::IteTrueDiscrepancy,
        ),
        (
            "ite_swapped",
            StdlibMut::IteSwapped,
            FinStyle::ByteArrayCompat,
            ExploitKind::IteTrueDiscrepancy,
        ),
        (
            "ite_always_then",
            StdlibMut::IteAlwaysThen,
            FinStyle::ByteArrayCompat,
            ExploitKind::IteFalseDiscrepancy,
        ),
        (
            "ite_always_else",
            StdlibMut::IteAlwaysElse,
            FinStyle::ByteArrayCompat,
            ExploitKind::IteTrueDiscrepancy,
        ),
        (
            "list_len_zero",
            StdlibMut::ListLenZero,
            FinStyle::ByteArrayCompat,
            ExploitKind::ListLengthDiscrepancy,
        ),
        (
            "list_len_plus_one",
            StdlibMut::ListLenPlusOne,
            FinStyle::ByteArrayCompat,
            ExploitKind::ListLengthDiscrepancy,
        ),
        (
            "list_get_always_head",
            StdlibMut::ListGetAlwaysHead,
            FinStyle::ListGetStrict,
            ExploitKind::ListGetDiscrepancy,
        ),
        (
            "list_get_opt_none",
            StdlibMut::ListGetOptAlwaysNone,
            FinStyle::ByteArrayCompat,
            ExploitKind::ListGetOptDiscrepancy,
        ),
        (
            "list_get_last_head",
            StdlibMut::ListGetLastAlwaysHead,
            FinStyle::ByteArrayCompat,
            ExploitKind::ListGetLastDiscrepancy,
        ),
    ] {
        targeted.push(semantic_case(
            name,
            MutationPlan {
                stdlib: m,
                fin_style,
                exploit: ex,
                ..MutationPlan::default()
            },
        ));
    }
    targeted.push(structural_case(
        "dec_prop",
        MutationPlan {
            stdlib: StdlibMut::DecidableProp,
            fin_style: FinStyle::ByteArrayCompat,
            exploit: ExploitKind::IteTrueDiscrepancy,
            ..MutationPlan::default()
        },
    ));
    targeted.push(TargetedCase {
        name: "ite_wrong_ty",
        plan: MutationPlan {
            stdlib: StdlibMut::IteWrongType,
            fin_style: FinStyle::ByteArrayCompat,
            exploit: ExploitKind::IteTrueDiscrepancy,
            ..MutationPlan::default()
        },
        non_vacuity: NonVacuityExpect::StructuralOrLiteral {
            lit_probe_v310: Some(ProbeMode::TargetExprReflProbe),
            lit_probe_v320: Some(ProbeMode::TargetExprReflProbe),
            inert_in_v310: false,
            inert_in_v320: false,
        },
    });
    targeted.push(opaque_case(
        "list_len_opaque",
        MutationPlan {
            stdlib: StdlibMut::ListLenOpaque,
            fin_style: FinStyle::ByteArrayCompat,
            exploit: ExploitKind::ListLengthDiscrepancy,
            ..MutationPlan::default()
        },
    ));

    assert_eq!(
        targeted.len(),
        99,
        "expected all 99 single-family targeted builtin mutations"
    );
    targeted
}

#[test]
fn targeted_builtin_mutation_matrix_rejects_axiom_free_false_with_frontend_parity() {
    let targeted = build_targeted_cases();
    let rate = active_verify_rate();
    let par_threads = bounded_par_threads();

    // Split `-j 1` cases across <= 2 outer workers and run the `-j par_threads` parity subset
    // sequentially so `outer * inner <= available_parallelism` and CI 4-vCPU runners are never
    // oversubscribed.
    let single_cases: Vec<&TargetedCase> = targeted
        .iter()
        .enumerate()
        .filter(|(i, _)| !i.is_multiple_of(8))
        .map(|(_, c)| c)
        .collect();
    let par_cases: Vec<&TargetedCase> = targeted
        .iter()
        .enumerate()
        .filter(|(i, _)| i.is_multiple_of(8))
        .map(|(_, c)| c)
        .collect();

    let workers = bounded_outer_workers();
    let chunk_size = single_cases.len().div_ceil(workers);
    std::thread::scope(|scope| {
        for chunk in single_cases.chunks(chunk_size) {
            scope.spawn(move || {
                for tc in chunk {
                    for v320 in [false, true] {
                        let label = format!("{}_{}", tc.name, if v320 { "v320" } else { "v310" });
                        let mut cur = ByteCursor::new(label.as_bytes());
                        let ndjson = build_mutated_ndjson(v320, &tc.plan, &mut cur, true);
                        let out = verify_ndjson_soundness_and_parity(
                            ndjson.as_bytes(),
                            true,
                            1,
                            rate,
                            &label,
                        );
                        assert_eq!(
                            out,
                            OutcomeClass::Rejected,
                            "mutated builtin exploit `{label}` must be REJECTED (never Accepted or Declined)"
                        );
                    }
                }
            });
        }
    });

    for tc in par_cases {
        for v320 in [false, true] {
            let label = format!("{}_{}_mt", tc.name, if v320 { "v320" } else { "v310" });
            let mut cur = ByteCursor::new(label.as_bytes());
            let ndjson = build_mutated_ndjson(v320, &tc.plan, &mut cur, true);
            let out = verify_ndjson_soundness_and_parity(
                ndjson.as_bytes(),
                true,
                par_threads,
                rate,
                &label,
            );
            assert_eq!(
                out,
                OutcomeClass::Rejected,
                "mutated builtin exploit `{label}` must be REJECTED under -j {par_threads}"
            );
        }
    }
}

/// Mechanical non-vacuity self-check across ALL 99 targeted mutation cases (`v3.1.0` & `v3.2.0`):
/// - For all 36 well-typed semantic-forgery mutations (72 envs): proves `PreludeOnly` AND
///   `DeltaWitness` (`target_expr ≡ forged_val != native_val` plus open-lambda `hDelta` bridge!)
///   are BOTH `Accepted` with exact `GlobalArena` vs `DirectProgram` parity!
/// - For all 4 `opaque` mutations (8 envs): proves `PreludeOnly` is `Accepted` while
///   `OpaqueMustNotReduce` (`op args = native_val`) is `Rejected`!
/// - For all 59 structural/literal-validation mutations: proves either `PreludeOnly` itself or
///   a trivial reflexive literal probe (`"a" = "a"` / `b"a" = b"a"`) is `Rejected` on every
///   applicable format version!
#[test]
fn targeted_builtin_mutation_non_vacuity_self_check() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let targeted = build_targeted_cases();
    let rate = active_verify_rate();
    let semantic_verified = AtomicUsize::new(0);
    let opaque_verified = AtomicUsize::new(0);
    let structural_verified = AtomicUsize::new(0);

    let workers = bounded_outer_workers();
    let chunk_size = targeted.len().div_ceil(workers);
    std::thread::scope(|scope| {
        for chunk in targeted.chunks(chunk_size) {
            let sem_cnt = &semantic_verified;
            let opq_cnt = &opaque_verified;
            let str_cnt = &structural_verified;
            scope.spawn(move || {
                for tc in chunk {
                    for v320 in [false, true] {
                        let ver = if v320 { "v320" } else { "v310" };
                        let label = format!("nonvac_{}_{ver}", tc.name);
                        let mut cur = ByteCursor::new(label.as_bytes());
                        match tc.non_vacuity {
                            NonVacuityExpect::DeltaWitnessAccepted => {
                                let prelude = build_mutated_ndjson_with_mode(
                                    v320,
                                    &tc.plan,
                                    &mut cur,
                                    ProbeMode::PreludeOnly,
                                );
                                let (p_out, p_det) = verify_ndjson_soundness_and_parity_detail(
                                    prelude.as_bytes(),
                                    false,
                                    1,
                                    rate,
                                    &format!("{label}_prelude"),
                                );
                                assert_eq!(
                                    p_out,
                                    OutcomeClass::Accepted,
                                    "semantic forgery `{label}` prelude must be well-typed (Accepted): {p_det:?}"
                                );

                                let witness = build_mutated_ndjson_with_mode(
                                    v320,
                                    &tc.plan,
                                    &mut cur,
                                    ProbeMode::DeltaWitness,
                                );
                                let (w_out, w_det) = verify_ndjson_soundness_and_parity_detail(
                                    witness.as_bytes(),
                                    false,
                                    1,
                                    rate,
                                    &format!("{label}_delta_witness"),
                                );
                                assert_eq!(
                                    w_out,
                                    OutcomeClass::Accepted,
                                    "semantic forgery `{label}` MUST reduce target_expr to forged_val != native_val: {w_det:?}"
                                );
                                sem_cnt.fetch_add(1, Ordering::Relaxed);
                            }
                            NonVacuityExpect::OpaqueMustNotReduce => {
                                let prelude = build_mutated_ndjson_with_mode(
                                    v320,
                                    &tc.plan,
                                    &mut cur,
                                    ProbeMode::PreludeOnly,
                                );
                                let (p_out, p_det) = verify_ndjson_soundness_and_parity_detail(
                                    prelude.as_bytes(),
                                    false,
                                    1,
                                    rate,
                                    &format!("{label}_opaque_prelude"),
                                );
                                assert_eq!(
                                    p_out,
                                    OutcomeClass::Accepted,
                                    "opaque builtin `{label}` prelude must be Accepted: {p_det:?}"
                                );

                                let probe = build_mutated_ndjson_with_mode(
                                    v320,
                                    &tc.plan,
                                    &mut cur,
                                    ProbeMode::OpaqueMustNotReduce,
                                );
                                let out = verify_ndjson_soundness_and_parity(
                                    probe.as_bytes(),
                                    false,
                                    1,
                                    rate,
                                    &format!("{label}_opaque_probe"),
                                );
                                assert_eq!(
                                    out,
                                    OutcomeClass::Rejected,
                                    "opaque builtin `{label}` MUST reject `op args = native_val`"
                                );
                                opq_cnt.fetch_add(1, Ordering::Relaxed);
                            }
                            NonVacuityExpect::StructuralOrLiteral {
                                lit_probe_v310,
                                lit_probe_v320,
                                inert_in_v310,
                                inert_in_v320,
                            } => {
                                if (!v320 && inert_in_v310) || (v320 && inert_in_v320) {
                                    continue;
                                }
                                let prelude = build_mutated_ndjson_with_mode(
                                    v320,
                                    &tc.plan,
                                    &mut cur,
                                    ProbeMode::PreludeOnly,
                                );
                                let p_out = verify_ndjson_soundness_and_parity(
                                    prelude.as_bytes(),
                                    false,
                                    1,
                                    rate,
                                    &format!("{label}_struct_prelude"),
                                );
                                if p_out != OutcomeClass::Rejected {
                                    let probe_mode = if v320 {
                                        lit_probe_v320
                                    } else {
                                        lit_probe_v310
                                    }
                                    .unwrap_or_else(|| {
                                        panic!(
                                            "structural mutation `{label}` accepted at PreludeOnly with no literal probe!"
                                        )
                                    });
                                    let lit_probe = build_mutated_ndjson_with_mode(
                                        v320, &tc.plan, &mut cur, probe_mode,
                                    );
                                    let l_out = verify_ndjson_soundness_and_parity(
                                        lit_probe.as_bytes(),
                                        false,
                                        1,
                                        rate,
                                        &format!("{label}_lit_probe"),
                                    );
                                    assert_eq!(
                                        l_out,
                                        OutcomeClass::Rejected,
                                        "structural/literal mutation `{label}` MUST reject literal reflexivity probe"
                                    );
                                }
                                str_cnt.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    }
                }
            });
        }
    });

    assert_eq!(
        semantic_verified.load(Ordering::Relaxed),
        72,
        "expected all 36 semantic-forgery mutations x 2 versions (72 envs) proven non-vacuous"
    );
    assert_eq!(
        opaque_verified.load(Ordering::Relaxed),
        8,
        "expected all 4 opaque mutations x 2 versions (8 envs) proven non-vacuous"
    );
    assert_eq!(
        structural_verified.load(Ordering::Relaxed),
        115,
        "expected all 115 applicable structural/literal mutation checks (59 x 2 minus 3 format-inert version cases)"
    );
}

// ============================================================================
// 3. Deterministic Seeded Corpus (120 Seeds x {v3.1.0, v3.2.0} = 240 Environments;
//    Combined with 99 Targeted Mutations x 2 = 438 Mutated Environments)
// ============================================================================

#[test]
fn deterministic_seeded_builtin_mutation_corpus_240_envs_zero_false_accepts_and_full_parity() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    const NUM_SEEDS: usize = 120;
    let rejected_310 = AtomicUsize::new(0);
    let rejected_320 = AtomicUsize::new(0);
    let par_threads = bounded_par_threads();

    let seed_bytes = |seed_idx: u32| -> [u8; 32] {
        let mut x = (u64::from(seed_idx) + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let mut bytes = [0u8; 32];
        for word_idx in 0..4usize {
            x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            bytes[word_idx * 8..(word_idx + 1) * 8].copy_from_slice(&z.to_le_bytes());
        }
        bytes
    };

    // Phase A: `-j 1` seeds across <= 2 outer workers (zero oversubscription on 4-vCPU CI).
    let single_seeds: Vec<u32> = (0..NUM_SEEDS as u32)
        .filter(|s| !s.is_multiple_of(12))
        .collect();
    let par_seeds: Vec<u32> = (0..NUM_SEEDS as u32)
        .filter(|s| s.is_multiple_of(12))
        .collect();

    let workers = bounded_outer_workers();
    let chunk_size = single_seeds.len().div_ceil(workers);
    std::thread::scope(|scope| {
        for chunk in single_seeds.chunks(chunk_size) {
            let r310 = &rejected_310;
            let r320 = &rejected_320;
            scope.spawn(move || {
                for &seed_idx in chunk {
                    let bytes = seed_bytes(seed_idx);
                    let (o310, o320) = fuzz_one_input_with_threads(&bytes, 1);
                    assert_ne!(
                        o310,
                        OutcomeClass::Accepted,
                        "seed {seed_idx} v3.1.0 accepted axiom-free False"
                    );
                    assert_ne!(
                        o320,
                        OutcomeClass::Accepted,
                        "seed {seed_idx} v3.2.0 accepted axiom-free False"
                    );
                    if o310 == OutcomeClass::Rejected {
                        r310.fetch_add(1, Ordering::Relaxed);
                    }
                    if o320 == OutcomeClass::Rejected {
                        r320.fetch_add(1, Ordering::Relaxed);
                    }
                }
            });
        }
    });

    // Phase B: `-j 1` vs `-j par_threads` work-stealing parity subset run sequentially (`1 * par <= avail`).
    for seed_idx in par_seeds {
        let bytes = seed_bytes(seed_idx);
        let (o310, o320) = fuzz_one_input_with_threads(&bytes, par_threads);
        assert_ne!(
            o310,
            OutcomeClass::Accepted,
            "seed {seed_idx} v3.1.0 accepted axiom-free False under -j {par_threads}"
        );
        assert_ne!(
            o320,
            OutcomeClass::Accepted,
            "seed {seed_idx} v3.2.0 accepted axiom-free False under -j {par_threads}"
        );
        if o310 == OutcomeClass::Rejected {
            rejected_310.fetch_add(1, Ordering::Relaxed);
        }
        if o320 == OutcomeClass::Rejected {
            rejected_320.fetch_add(1, Ordering::Relaxed);
        }
    }

    assert_eq!(rejected_310.load(Ordering::Relaxed), NUM_SEEDS);
    assert_eq!(rejected_320.load(Ordering::Relaxed), NUM_SEEDS);
}

// ============================================================================
// 4. `verify_builtins` vs `verify_builtins_direct` Differential Audit Parity
// ============================================================================

#[cfg(feature = "builtins-audit")]
#[test]
fn verify_builtins_audit_parity_between_global_arena_and_direct_program() {
    for (label, nat_op_mut, expect_ok) in [
        ("canonical_all_9_nat_ops", NatOpMut::Canonical, true),
        ("forged_nat_add_zero", NatOpMut::AddConstZero, false),
        ("forged_nat_add_as_mul", NatOpMut::AddAsMul, false),
        ("forged_nat_sub_zero", NatOpMut::SubConstZero, false),
        ("forged_nat_mul_one", NatOpMut::MulConstOne, false),
        ("forged_nat_pow_zero", NatOpMut::PowConstZero, false),
        ("forged_nat_div_zero", NatOpMut::DivConstZero, false),
        ("forged_nat_mod_zero", NatOpMut::ModConstZero, false),
        ("forged_nat_gcd_one", NatOpMut::GcdConstOne, false),
        ("forged_nat_beq_true", NatOpMut::BeqAlwaysTrue, false),
        ("forged_nat_ble_true", NatOpMut::BleAlwaysTrue, false),
    ] {
        let plan = MutationPlan {
            nat_op: nat_op_mut,
            skip_byte_array_and_string: true,
            ..MutationPlan::default()
        };
        let mut cur = ByteCursor::new(label.as_bytes());
        let ndjson = build_mutated_ndjson(true, &plan, &mut cur, false);
        let arena = parse_ndjson(ndjson.as_bytes()).expect("parse arena");
        let direct =
            parse_ndjson_direct(ndjson.as_bytes(), CheckPolicy::StrictArena).expect("parse direct");
        let res_a = verify_builtins(&arena);
        let res_d = verify_builtins_direct(&direct);
        assert_eq!(
            res_a.is_ok(),
            expect_ok,
            "{label}: verify_builtins unexpected result {res_a:?}"
        );
        assert_eq!(
            res_d.is_ok(),
            expect_ok,
            "{label}: verify_builtins_direct unexpected result {res_d:?}"
        );
        if let (Ok(ra), Ok(rd)) = (&res_a, &res_d) {
            assert_eq!(ra, rd, "{label}: audit report mismatch");
            for expected_op in [
                "Nat.add", "Nat.sub", "Nat.mul", "Nat.pow", "Nat.div", "Nat.mod", "Nat.gcd",
                "Nat.beq", "Nat.ble",
            ] {
                assert!(
                    ra.verified_names.contains(&expected_op),
                    "{label}: expected `{expected_op}` in verified_names, got {:?}",
                    ra.verified_names
                );
            }
        }
        if let (Err(ea), Err(ed)) = (&res_a, &res_d) {
            assert_eq!(ea.code, ed.code, "{label}: audit error code mismatch");
            assert_eq!(ea.code, "BUILTIN_PIN_VIOLATION", "{label}: {ea:?}");
        }
    }

    // Also verify exact `verify_builtins` vs `verify_builtins_direct` error parity on mutated
    // ByteArray/String environments.
    for (label, ba_mut) in [
        ("ba_size_zero_audit_parity", ByteArrayMut::SizeForgedZero),
        ("ba_get_zero_audit_parity", ByteArrayMut::GetForgedZero),
        ("ba_get_nil_one_audit_parity", ByteArrayMut::GetForgedNilOne),
    ] {
        let plan = MutationPlan {
            byte_array: ba_mut,
            ..MutationPlan::default()
        };
        let mut cur = ByteCursor::new(label.as_bytes());
        let ndjson = build_mutated_ndjson(true, &plan, &mut cur, false);
        let arena = parse_ndjson(ndjson.as_bytes()).expect("parse arena");
        let direct =
            parse_ndjson_direct(ndjson.as_bytes(), CheckPolicy::StrictArena).expect("parse direct");
        let err_a = verify_builtins(&arena).expect_err("forged ByteArray prelude must fail pin");
        let err_d = verify_builtins_direct(&direct)
            .expect_err("forged ByteArray direct prelude must fail pin");
        assert_eq!(err_a.code, err_d.code, "{label}: audit error code mismatch");
    }
}

// ============================================================================
// 5. Live Ring 0 vs Ring 1 Differential Parity (`--features verify-caches`)
//    Exercises: PlanVm (DEF_PLAN + RET_PLAN), CasesVm, TelePatNode, quick_ind,
//    and Compute VM (Nat ops, StdlibOp, ByteArray/String, TemplateVm recursion)
// ============================================================================

/// Build a self-contained polymorphic Ring 1 saturation workload in `v3.1.0` or `v3.2.0`
/// NDJSON covering `quick_ind`, `CasesVm`, `PlanVm`, and `TelePatNode`:
/// - `quick_ind`: plain non-nested inductives (`MyFalse`, `Eq`, `MyColor`, `MyBox.{u}`, `MyTree`)
///   plus optional forged iota rule (`quick_ind_forged_iota`) that must fall back to Ring 0 and reject;
/// - `CasesVm`: `colorSwitch.{u}` + `boxUnwrap.{u}` called 24 times across `red`/`green`/`blue`
///   and `MyBox.mk` eta/projection paths;
/// - `PlanVm` (`DEF_PLAN` + `RET_PLAN`) & `TelePatNode`: polymorphic `PairProp.{u}` and
///   `mkPairProp.{u}` with compound nested arrow domains called 24 times across distinct predicates
///   `Pred0..Pred23` so `memo.wh` cannot deduplicate calls before hitting hot compile thresholds.
fn build_ring1_saturation_workload(v320: bool, inject_bad: Option<&str>) -> String {
    let b = NdjsonEmitter::new(v320);
    let u = b.name(&["u"]);
    let v = b.name(&["v"]);
    let lu = b.l_param(u);
    let lv = b.l_param(v);
    let l1 = b.l_succ(0);
    let l_u1 = b.l_succ(lu);
    let prop = b.sort(0);
    let type0 = b.sort(l1);
    let su = b.sort(lu);
    let type_u = b.sort(l_u1);
    let b0 = b.bvar(0);
    let b1 = b.bvar(1);
    let b2 = b.bvar(2);
    let b3 = b.bvar(3);
    let b4 = b.bvar(4);
    let b5 = b.bvar(5);

    // --- Part 5A: `quick_ind` inductives (`MyFalse`, `Eq`, `MyColor`, `MyBox.{u}`, `MyTree`) ---
    let my_false = b.name(&["MyFalse"]);
    let my_false_rec = b.name(&["MyFalse", "rec"]);
    let mfc = b.cnst(my_false, &[]);
    let mf_mot = b.forall(mfc, su);
    b.add_inductive(
        &[IndTypeSpec {
            name: my_false,
            lparams: vec![],
            ty: prop,
            num_params: 0,
            num_indices: 0,
            all: vec![my_false],
            ctors: vec![],
            num_nested: 0,
            flags: IndFlags {
                has_large_elim: true,
                ..Default::default()
            },
        }],
        &[],
        &[RecSpec {
            name: my_false_rec,
            lparams: vec![u],
            ty: b.pis(&[mf_mot, mfc], b.app(b1, b0)),
            all: vec![my_false],
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 0,
            rules: vec![],
            k: false,
        }],
    );

    // `MyEq.{u}`
    let eq = b.name(&["Eq"]);
    let refl = b.name(&["Eq", "refl"]);
    let eq_rec = b.name(&["Eq", "rec"]);
    let eq_c = b.cnst(eq, &[lu]);
    let refl_c = b.cnst(refl, &[lu]);
    let eq_ty = b.pis(&[su, b0, b1], prop);
    let refl_ty = b.pis(&[su, b0], b.apps(eq_c, &[b1, b0, b0]));
    let eq_mot = b.pis(&[b1, b.apps(eq_c, &[b2, b1, b0])], b.sort(lv));
    let eq_min = b.apps(b0, &[b1, b.apps(refl_c, &[b2, b1])]);
    let eq_rec_ty = b.pis(
        &[su, b0, eq_mot, eq_min, b3, b.apps(eq_c, &[b4, b3, b0])],
        b.apps(b3, &[b1, b0]),
    );
    b.add_inductive(
        &[IndTypeSpec {
            name: eq,
            lparams: vec![u],
            ty: eq_ty,
            num_params: 2,
            num_indices: 1,
            all: vec![eq],
            ctors: vec![refl],
            num_nested: 0,
            flags: IndFlags {
                is_k: true,
                has_large_elim: true,
                ..Default::default()
            },
        }],
        &[CtorSpec {
            name: refl,
            lparams: vec![u],
            ty: refl_ty,
            induct: eq,
            cidx: 0,
            num_params: 2,
            num_fields: 0,
        }],
        &[RecSpec {
            name: eq_rec,
            lparams: vec![v, u],
            ty: eq_rec_ty,
            all: vec![eq],
            num_params: 2,
            num_indices: 1,
            num_motives: 1,
            num_minors: 1,
            rules: vec![RecRuleSpec {
                ctor: refl,
                nfields: 0,
                rhs: b.lams(&[su, b0, eq_mot, eq_min], b0),
            }],
            k: true,
        }],
    );

    // `MyColor` (3-ctor enum -> `quick_ind` + `CasesVm` target)
    let color = b.name(&["MyColor"]);
    let red = b.name(&["MyColor", "red"]);
    let green = b.name(&["MyColor", "green"]);
    let blue = b.name(&["MyColor", "blue"]);
    let color_rec = b.name(&["MyColor", "rec"]);
    let cc = b.cnst(color, &[]);
    let rc = b.cnst(red, &[]);
    let gc = b.cnst(green, &[]);
    let bc = b.cnst(blue, &[]);
    let c_mot = b.forall(cc, su);
    let m_r = b.app(b0, rc);
    let m_g = b.app(b1, gc);
    let m_b = b.app(b2, bc);
    let c_rec_ty = b.pis(&[c_mot, m_r, m_g, m_b, cc], b.app(b4, b0));
    let rhs_b = if inject_bad == Some("quick_ind_forged_iota") {
        // Deliberately swap blue's iota rule to return green's minor!
        b.lams(&[c_mot, m_r, m_g, m_b], b1)
    } else {
        b.lams(&[c_mot, m_r, m_g, m_b], b0)
    };
    b.add_inductive(
        &[IndTypeSpec {
            name: color,
            lparams: vec![],
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: vec![color],
            ctors: vec![red, green, blue],
            num_nested: 0,
            flags: IndFlags {
                has_large_elim: true,
                ..Default::default()
            },
        }],
        &[
            CtorSpec {
                name: red,
                lparams: vec![],
                ty: cc,
                induct: color,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
            },
            CtorSpec {
                name: green,
                lparams: vec![],
                ty: cc,
                induct: color,
                cidx: 1,
                num_params: 0,
                num_fields: 0,
            },
            CtorSpec {
                name: blue,
                lparams: vec![],
                ty: cc,
                induct: color,
                cidx: 2,
                num_params: 0,
                num_fields: 0,
            },
        ],
        &[RecSpec {
            name: color_rec,
            lparams: vec![u],
            ty: c_rec_ty,
            all: vec![color],
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 3,
            rules: vec![
                RecRuleSpec {
                    ctor: red,
                    nfields: 0,
                    rhs: b.lams(&[c_mot, m_r, m_g, m_b], b2),
                },
                RecRuleSpec {
                    ctor: green,
                    nfields: 0,
                    rhs: b.lams(&[c_mot, m_r, m_g, m_b], b1),
                },
                RecRuleSpec {
                    ctor: blue,
                    nfields: 0,
                    rhs: rhs_b,
                },
            ],
            k: false,
        }],
    );

    // `MyBox.{u} (α : Type u) | mk (val : α)` (single-ctor structure with `hasEta`/`hasProjections`)
    let box_n = b.name(&["MyBox"]);
    let box_mk = b.name(&["MyBox", "mk"]);
    let box_rec = b.name(&["MyBox", "rec"]);
    let box_c = b.cnst(box_n, &[lu]);
    let box_mk_c = b.cnst(box_mk, &[lu]);
    let box_mot = b.forall(b.app(box_c, b0), b.sort(lv));
    let box_min = b.forall(b1, b.app(b1, b.apps(box_mk_c, &[b2, b0])));
    let box_rec_ty = b.pis(&[type_u, box_mot, box_min, b.app(box_c, b2)], b.app(b2, b0));
    b.add_inductive(
        &[IndTypeSpec {
            name: box_n,
            lparams: vec![u],
            ty: b.forall(type_u, type_u),
            num_params: 1,
            num_indices: 0,
            all: vec![box_n],
            ctors: vec![box_mk],
            num_nested: 0,
            flags: IndFlags {
                has_projections: true,
                has_eta: true,
                has_large_elim: true,
                ..Default::default()
            },
        }],
        &[CtorSpec {
            name: box_mk,
            lparams: vec![u],
            ty: b.pis(&[type_u, b0], b.app(box_c, b1)),
            induct: box_n,
            cidx: 0,
            num_params: 1,
            num_fields: 1,
        }],
        &[RecSpec {
            name: box_rec,
            lparams: vec![v, u],
            ty: box_rec_ty,
            all: vec![box_n],
            num_params: 1,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: vec![RecRuleSpec {
                ctor: box_mk,
                nfields: 1,
                rhs: b.lams(&[type_u, box_mot, box_min, b2], b.app(b1, b0)),
            }],
            k: false,
        }],
    );

    // `MyTree` (binary recursive inductive -> exercises `quick_ind` with 2 recursive children!)
    let tree = b.name(&["MyTree"]);
    let leaf = b.name(&["MyTree", "leaf"]);
    let node = b.name(&["MyTree", "node"]);
    let tree_rec = b.name(&["MyTree", "rec"]);
    let tc = b.cnst(tree, &[]);
    let lc = b.cnst(leaf, &[]);
    let ndc = b.cnst(node, &[]);
    let trec_c = b.cnst(tree_rec, &[lu]);
    let t_mot = b.forall(tc, su);
    let m_leaf = b.app(b0, lc);
    let m_node = b.pis(
        &[tc, tc, b.app(b3, b1), b.app(b4, b1)],
        b.app(b5, b.apps(ndc, &[b3, b2])),
    );
    let t_rec_ty = b.pis(&[t_mot, m_leaf, m_node, tc], b.app(b3, b0));
    b.add_inductive(
        &[IndTypeSpec {
            name: tree,
            lparams: vec![],
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: vec![tree],
            ctors: vec![leaf, node],
            num_nested: 0,
            flags: IndFlags {
                is_rec: true,
                has_large_elim: true,
                ..Default::default()
            },
        }],
        &[
            CtorSpec {
                name: leaf,
                lparams: vec![],
                ty: tc,
                induct: tree,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
            },
            CtorSpec {
                name: node,
                lparams: vec![],
                ty: b.pis(&[tc, tc], tc),
                induct: tree,
                cidx: 1,
                num_params: 0,
                num_fields: 2,
            },
        ],
        &[RecSpec {
            name: tree_rec,
            lparams: vec![u],
            ty: t_rec_ty,
            all: vec![tree],
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 2,
            rules: vec![
                RecRuleSpec {
                    ctor: leaf,
                    nfields: 0,
                    rhs: b.lams(&[t_mot, m_leaf, m_node], b1),
                },
                RecRuleSpec {
                    ctor: node,
                    nfields: 2,
                    rhs: b.lams(
                        &[t_mot, m_leaf, m_node, tc, tc],
                        b.apps(
                            b2,
                            &[
                                b1,
                                b0,
                                b.apps(trec_c, &[b4, b3, b2, b1]),
                                b.apps(trec_c, &[b4, b3, b2, b0]),
                            ],
                        ),
                    ),
                },
            ],
            k: false,
        }],
    );

    // --- Part 5B: `CasesVm` target (`colorSwitch.{u}` + `boxCases.{u}`) ---
    let color_sw = b.name(&["colorSwitch"]);
    let crec_u = b.cnst(color_rec, &[lu]);
    b.add_def(
        color_sw,
        &[u],
        b.pis(&[su, cc, b1, b2, b3], b4),
        b.lams(
            &[su, cc, b1, b2, b3],
            b.apps(crec_u, &[b.lam(cc, b5), b2, b1, b0, b3]),
        ),
        "\"abbrev\"",
    );
    let color_sw_1 = b.cnst(color_sw, &[l1]);

    // `boxUnwrap.{u}` (uses `MyBox.rec` -> exercises `CasesVm` struct-eta path too!)
    let box_unwrap = b.name(&["boxUnwrap"]);
    let box_rec_u1u = b.cnst(box_rec, &[l_u1, lu]);
    b.add_def(
        box_unwrap,
        &[u],
        b.pis(&[type_u, b.app(box_c, b0)], b1),
        b.lams(
            &[type_u, b.app(box_c, b0)],
            b.apps(
                box_rec_u1u,
                &[b1, b.lam(b.app(box_c, b1), b2), b.lam(b1, b0), b0],
            ),
        ),
        "\"abbrev\"",
    );
    let box_unwrap_0 = b.cnst(box_unwrap, &[0]);

    // --- Part 5C: `PlanVm` (`DEF_PLAN` + `RET_PLAN`) & `TelePatNode` ---
    // `MyNot (p : Prop) : Prop := p -> MyFalse`
    let my_not = b.name(&["MyNot"]);
    b.add_def(
        my_not,
        &[],
        b.forall(prop, prop),
        b.lam(prop, b.forall(b0, mfc)),
        "\"abbrev\"",
    );
    let my_not_c = b.cnst(my_not, &[]);

    // `PairProp.{u} (A : Sort u) (f : A -> Prop) : Prop := ∀ x : A, MyNot (f x) -> MyNot (f x)`
    let pair_prop = b.name(&["PairProp"]);
    let f_dom = b.forall(b0, prop);
    let fx = b.app(b1, b0);
    let nfx = b.app(my_not_c, fx);
    let fx_s = b.app(b2, b1);
    let nfx_s = b.app(my_not_c, fx_s);
    let outer_pi = b.forall(b1, b.forall(nfx, nfx_s));
    b.add_def(
        pair_prop,
        &[u],
        b.pis(&[su, f_dom], prop),
        b.lams(&[su, f_dom], outer_pi),
        "{\"regular\":2}",
    );
    let pair_prop_u = b.cnst(pair_prop, &[lu]);
    let pair_prop_1 = b.cnst(pair_prop, &[l1]);

    // `mkPairProp.{u}` (compound nested arrow domain + `RET_EXPR` -> triggers `TelePatNode` & `RET_PLAN`!)
    let mk_pp = b.name(&["mkPairProp"]);
    let mk_pp_ty = b.pis(&[su, f_dom, outer_pi], b.apps(pair_prop_u, &[b2, b1]));
    let mk_pp_val = b.lams(&[su, f_dom, outer_pi], b0);
    b.add_def(mk_pp, &[u], mk_pp_ty, mk_pp_val, "{\"regular\":3}");
    let mk_pp_1 = b.cnst(mk_pp, &[l1]);

    // Drive `CasesVm` (18 calls across red/green/blue + MyBox eta), `DEF_PLAN`, `RET_PLAN`,
    // and `TelePatNode` (24 distinct predicates `Pred_i : MyColor -> Prop`!)
    let eq1 = b.cnst(eq, &[l1]);
    let refl1 = b.cnst(refl, &[l1]);
    let box_mk0 = b.cnst(box_mk, &[0]);

    for i in 0..24u32 {
        // Distinct predicate `Pred_i : MyColor -> Prop` (axiom-free via `colorSwitch.{1}`)
        let pred_i = b.name(&[&format!("Pred{i}")]);
        let sw1 = b.cnst(color_sw, &[l1]);
        let p_body = b.lam(
            cc,
            b.apps(
                sw1,
                &[
                    prop,
                    b0,
                    if i.is_multiple_of(3) {
                        mfc
                    } else {
                        b.forall(mfc, mfc)
                    },
                    if i % 3 == 1 { mfc } else { b.forall(mfc, mfc) },
                    if i % 3 == 2 { mfc } else { b.forall(mfc, mfc) },
                ],
            ),
        );
        b.add_def(pred_i, &[], b.forall(cc, prop), p_body, "\"abbrev\"");
        let pred_i_c = b.cnst(pred_i, &[]);

        // Proof of `PairProp.{1} MyColor Pred_i` via `mkPairProp.{1}`
        let p_x = b.app(pred_i_c, b0);
        let np_x = b.app(my_not_c, p_x);
        let pf_h = b.lam(cc, b.lam(np_x, b0));
        let call_mk = b.apps(mk_pp_1, &[cc, pred_i_c, pf_h]);

        let p_xs = b.app(pred_i_c, b1);
        let unfolded_goal = b.forall(cc, b.forall(np_x, b.app(my_not_c, p_xs)));
        let folded_goal = b.apps(pair_prop_1, &[cc, pred_i_c]);
        let thm_ty = if inject_bad == Some("plan_vm_bad_thm") && i == 23 {
            mfc
        } else if (i & 1) == 0 {
            unfolded_goal
        } else {
            folded_goal
        };
        let thm_pp = b.name(&[&format!("thmPlanTele{i}")]);
        b.add_thm(thm_pp, &[], thm_ty, call_mk);

        // `CasesVm` test theorem (rotates red/green/blue + `boxUnwrap` projection)
        let (flag, mut expected) = match i % 3 {
            0 => (rc, gc),
            1 => (gc, bc),
            _ => (bc, rc),
        };
        if inject_bad == Some("cases_vm_bad_branch") && i == 23 {
            expected = flag;
        }
        let switched = b.apps(color_sw_1, &[cc, flag, gc, bc, rc]);
        let boxed = b.apps(box_mk0, &[cc, switched]);
        let unwrapped = b.apps(box_unwrap_0, &[cc, boxed]);
        let thm_cv = b.name(&[&format!("thmCases{i}")]);
        b.add_thm(
            thm_cv,
            &[],
            b.apps(eq1, &[cc, unwrapped, expected]),
            b.apps(refl1, &[cc, expected]),
        );
    }

    b.finish()
}

/// Build a self-contained compute-VM + `TemplateVm` self-recursion saturation workload
/// (`Eq`, `Bool`, `Nat`, `Nat.add`, `Nat.mul`, and self-recursive `sumUp`), complementing
/// the full `Nat.*` / `ite` / `List.*` / `ByteArray.*` / `String` value checks exercised in
/// `canonical_builtin_preludes_accept_across_frontends_versions_and_verify_caches`.
fn build_compute_and_template_vm_workload(v320: bool, inject_bad: bool) -> String {
    let b = NdjsonEmitter::new(v320);
    let u = b.name(&["u"]);
    let v = b.name(&["v"]);
    let lu = b.l_param(u);
    let lv = b.l_param(v);
    let l1 = b.l_succ(0);
    let prop = b.sort(0);
    let type0 = b.sort(l1);
    let su = b.sort(lu);
    let sv = b.sort(lv);
    let b0 = b.bvar(0);
    let b1 = b.bvar(1);
    let b2 = b.bvar(2);
    let b3 = b.bvar(3);
    let b4 = b.bvar(4);

    // Eq
    let eq = b.name(&["Eq"]);
    let refl = b.name(&["Eq", "refl"]);
    let eq_rec = b.name(&["Eq", "rec"]);
    let eq_c = b.cnst(eq, &[lu]);
    let refl_c = b.cnst(refl, &[lu]);
    let eq_mot = b.pis(&[b1, b.apps(eq_c, &[b2, b1, b0])], sv);
    let eq_min = b.apps(b0, &[b1, b.apps(refl_c, &[b2, b1])]);
    b.add_inductive(
        &[IndTypeSpec {
            name: eq,
            lparams: vec![u],
            ty: b.pis(&[su, b0, b1], prop),
            num_params: 2,
            num_indices: 1,
            all: vec![eq],
            ctors: vec![refl],
            num_nested: 0,
            flags: IndFlags {
                is_k: true,
                has_large_elim: true,
                ..Default::default()
            },
        }],
        &[CtorSpec {
            name: refl,
            lparams: vec![u],
            ty: b.pis(&[su, b0], b.apps(eq_c, &[b1, b0, b0])),
            induct: eq,
            cidx: 0,
            num_params: 2,
            num_fields: 0,
        }],
        &[RecSpec {
            name: eq_rec,
            lparams: vec![v, u],
            ty: b.pis(
                &[su, b0, eq_mot, eq_min, b3, b.apps(eq_c, &[b4, b3, b0])],
                b.apps(b3, &[b1, b0]),
            ),
            all: vec![eq],
            num_params: 2,
            num_indices: 1,
            num_motives: 1,
            num_minors: 1,
            rules: vec![RecRuleSpec {
                ctor: refl,
                nfields: 0,
                rhs: b.lams(&[su, b0, eq_mot, eq_min], b0),
            }],
            k: true,
        }],
    );

    // Bool
    let bool_n = b.name(&["Bool"]);
    let bf = b.name(&["Bool", "false"]);
    let bt = b.name(&["Bool", "true"]);
    let brec = b.name(&["Bool", "rec"]);
    let bc = b.cnst(bool_n, &[]);
    let bfc = b.cnst(bf, &[]);
    let btc = b.cnst(bt, &[]);
    let bmot = b.forall(bc, su);
    let bmf = b.app(b0, bfc);
    let bmt = b.app(b1, btc);
    b.add_inductive(
        &[IndTypeSpec {
            name: bool_n,
            lparams: vec![],
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: vec![bool_n],
            ctors: vec![bf, bt],
            num_nested: 0,
            flags: IndFlags {
                has_large_elim: true,
                ..Default::default()
            },
        }],
        &[
            CtorSpec {
                name: bf,
                lparams: vec![],
                ty: bc,
                induct: bool_n,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
            },
            CtorSpec {
                name: bt,
                lparams: vec![],
                ty: bc,
                induct: bool_n,
                cidx: 1,
                num_params: 0,
                num_fields: 0,
            },
        ],
        &[RecSpec {
            name: brec,
            lparams: vec![u],
            ty: b.pis(&[bmot, bmf, bmt, bc], b.app(b3, b0)),
            all: vec![bool_n],
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 2,
            rules: vec![
                RecRuleSpec {
                    ctor: bf,
                    nfields: 0,
                    rhs: b.lams(&[bmot, bmf, bmt], b1),
                },
                RecRuleSpec {
                    ctor: bt,
                    nfields: 0,
                    rhs: b.lams(&[bmot, bmf, bmt], b0),
                },
            ],
            k: false,
        }],
    );

    // Nat
    let nat = b.name(&["Nat"]);
    let zero = b.name(&["Nat", "zero"]);
    let succ = b.name(&["Nat", "succ"]);
    let nrec = b.name(&["Nat", "rec"]);
    let nc = b.cnst(nat, &[]);
    let zc = b.cnst(zero, &[]);
    let sc = b.cnst(succ, &[]);
    let nrec_u = b.cnst(nrec, &[lu]);
    let nmot = b.forall(nc, su);
    let nmz = b.app(b0, zc);
    let nms = b.pis(&[nc, b.app(b2, b0)], b.app(b3, b.app(sc, b1)));
    b.add_inductive(
        &[IndTypeSpec {
            name: nat,
            lparams: vec![],
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: vec![nat],
            ctors: vec![zero, succ],
            num_nested: 0,
            flags: IndFlags {
                is_rec: true,
                has_large_elim: true,
                ..Default::default()
            },
        }],
        &[
            CtorSpec {
                name: zero,
                lparams: vec![],
                ty: nc,
                induct: nat,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
            },
            CtorSpec {
                name: succ,
                lparams: vec![],
                ty: b.forall(nc, nc),
                induct: nat,
                cidx: 1,
                num_params: 0,
                num_fields: 1,
            },
        ],
        &[RecSpec {
            name: nrec,
            lparams: vec![u],
            ty: b.pis(&[nmot, nmz, nms, nc], b.app(b3, b0)),
            all: vec![nat],
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 2,
            rules: vec![
                RecRuleSpec {
                    ctor: zero,
                    nfields: 0,
                    rhs: b.lams(&[nmot, nmz, nms], b1),
                },
                RecRuleSpec {
                    ctor: succ,
                    nfields: 1,
                    rhs: b.lams(
                        &[nmot, nmz, nms, nc],
                        b.apps(b1, &[b0, b.apps(nrec_u, &[b3, b2, b1, b0])]),
                    ),
                },
            ],
            k: false,
        }],
    );

    // Canonical `Nat.add`, `Nat.mul`, and self-recursive `sumUp (n : Nat) : Nat := n*(n+1)/2`
    // (drives `prim_cert`, `compute` VM `NatOps`, and `TemplateVm` self-rec fusion!)
    let nrec1 = b.cnst(nrec, &[l1]);
    let nat_mot = b.lam(nc, nc);
    let nat_add = b.name(&["Nat", "add"]);
    b.add_def(
        nat_add,
        &[],
        b.pis(&[nc, nc], nc),
        b.lams(
            &[nc, nc],
            b.apps(nrec1, &[nat_mot, b1, b.lams(&[nc, nc], b.app(sc, b0)), b0]),
        ),
        "\"abbrev\"",
    );
    let add_c = b.cnst(nat_add, &[]);

    let nat_mul = b.name(&["Nat", "mul"]);
    b.add_def(
        nat_mul,
        &[],
        b.pis(&[nc, nc], nc),
        b.lams(
            &[nc, nc],
            b.apps(
                nrec1,
                &[nat_mot, zc, b.lams(&[nc, nc], b.apps(add_c, &[b0, b3])), b0],
            ),
        ),
        "\"abbrev\"",
    );
    let mul_c = b.cnst(nat_mul, &[]);

    // `sumUp n := Nat.rec (fun _ => Nat) 0 (fun k ih => Nat.add (Nat.succ k) ih) n`
    let sum_up = b.name(&["sumUp"]);
    b.add_def(
        sum_up,
        &[],
        b.forall(nc, nc),
        b.lam(
            nc,
            b.apps(
                nrec1,
                &[
                    nat_mot,
                    zc,
                    b.lams(&[nc, nc], b.apps(add_c, &[b.app(sc, b1), b0])),
                    b0,
                ],
            ),
        ),
        "\"abbrev\"",
    );
    let sum_up_c = b.cnst(sum_up, &[]);

    let eq1 = b.cnst(eq, &[l1]);
    let refl1 = b.cnst(refl, &[l1]);

    // 16 distinct theorems driving `sumUp` + `Nat.add` + `Nat.mul` through compute VM & caches
    for k in 1..=16u64 {
        let n = k * 5;
        let expected_sum = n * (n + 1) / 2;
        let expected_val = if inject_bad && k == 16 {
            expected_sum + 1
        } else {
            expected_sum
        };
        let lhs = b.app(sum_up_c, b.nat_val(&n.to_string()));
        let rhs = b.nat_val(&expected_val.to_string());
        let thm = b.name(&[&format!("thmSumUp{k}")]);
        b.add_thm(
            thm,
            &[],
            b.apps(eq1, &[nc, lhs, rhs]),
            b.apps(refl1, &[nc, rhs]),
        );

        let prod_lhs = b.apps(
            mul_c,
            &[
                b.nat_val(&(k * 100 + 7).to_string()),
                b.nat_val(&(k * 37 + 13).to_string()),
            ],
        );
        let prod_rhs = b.nat_val(&((k * 100 + 7) * (k * 37 + 13)).to_string());
        let thm_m = b.name(&[&format!("thmMul{k}")]);
        b.add_thm(
            thm_m,
            &[],
            b.apps(eq1, &[nc, prod_lhs, prod_rhs]),
            b.apps(refl1, &[nc, prod_rhs]),
        );
    }

    b.finish()
}

#[test]
fn ring0_vs_ring1_differential_parity_plan_cases_tele_quick_ind_and_compute() {
    let rate = active_verify_rate();
    let par = bounded_par_threads();

    for v320 in [false, true] {
        let ver = if v320 { "v320" } else { "v310" };

        // 1. Valid polymorphic `PlanVm` + `CasesVm` + `TelePatNode` + `quick_ind` workload
        let good_sat = build_ring1_saturation_workload(v320, None);
        let (out, detail) = verify_ndjson_soundness_and_parity_detail(
            good_sat.as_bytes(),
            false,
            par,
            rate,
            &format!("ring1_sat_good_{ver}"),
        );
        assert_eq!(
            out,
            OutcomeClass::Accepted,
            "ring1 saturation workload ({ver}, verify_rate={rate}) must be accepted with 0 mismatches: {detail:?}"
        );

        // 2. Negative Ring 1 mutation guards (forged quick_ind iota rule, wrong PlanVm goal, wrong CasesVm branch)
        for bad_kind in [
            "quick_ind_forged_iota",
            "plan_vm_bad_thm",
            "cases_vm_bad_branch",
        ] {
            let bad_sat = build_ring1_saturation_workload(v320, Some(bad_kind));
            let out_bad = verify_ndjson_soundness_and_parity(
                bad_sat.as_bytes(),
                false,
                par,
                rate,
                &format!("ring1_sat_{bad_kind}_{ver}"),
            );
            assert_eq!(
                out_bad,
                OutcomeClass::Rejected,
                "ring1 negative workload ({bad_kind}, {ver}, verify_rate={rate}) must be rejected"
            );
        }

        // 3. Valid & invalid `compute` VM + `TemplateVm` self-rec fusion workloads
        let good_comp = build_compute_and_template_vm_workload(v320, false);
        let out_c = verify_ndjson_soundness_and_parity(
            good_comp.as_bytes(),
            false,
            par,
            rate,
            &format!("compute_vm_good_{ver}"),
        );
        assert_eq!(
            out_c,
            OutcomeClass::Accepted,
            "compute VM workload ({ver}, verify_rate={rate}) must be accepted with 0 mismatches"
        );

        let bad_comp = build_compute_and_template_vm_workload(v320, true);
        let out_cb = verify_ndjson_soundness_and_parity(
            bad_comp.as_bytes(),
            false,
            par,
            rate,
            &format!("compute_vm_bad_{ver}"),
        );
        assert_eq!(
            out_cb,
            OutcomeClass::Rejected,
            "compute VM negative workload ({ver}, verify_rate={rate}) must be rejected"
        );
    }

    // 4. Verify fail-closed contract when built WITHOUT `--features verify-caches`
    if !VERIFY_CACHES_COMPILED {
        let sample = build_ring1_saturation_workload(true, None);
        let cfg = CheckConfig {
            num_threads: 1,
            policy: CheckPolicy::StrictArena,
            verify_cache_rate: 1,
            ..CheckConfig::default()
        };
        let arena = parse_ndjson(sample.as_bytes()).expect("parse sample arena");
        let (out_a, _) = check_arena_v2(&arena, cfg);
        assert!(
            matches!(out_a, KernelOutcome::Declined(ref msg) if msg.contains("verify-caches")),
            "check_arena_v2 must fail closed when verify-caches is uncompiled, got {out_a:?}"
        );
        let direct =
            parse_ndjson_direct(sample.as_bytes(), CheckPolicy::StrictArena).expect("parse direct");
        let (out_d, _) = check_direct_program(&direct, cfg);
        assert!(
            matches!(out_d, KernelOutcome::Declined(ref msg) if msg.contains("verify-caches")),
            "check_direct_program must fail closed when verify-caches is uncompiled, got {out_d:?}"
        );
    }
}
