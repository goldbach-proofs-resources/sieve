//! Pure-safe deterministic Builtin-Declaration Mutation & Frontend Differential Fuzzing Engine.
//!
//! Shared directly between:
//! - `fuzz/fuzz_targets/fuzz_builtin_soundness.rs` (coverage-guided `cargo-fuzz` harness), and
//! - `tests/fuzz_differential_soundness.rs` (deterministic workspace integration test suite).
//!
//! Depends ONLY on `flk_ir`, `flk_kernel`, and `flk_frontend` (zero external crates, zero
//! `unsafe`, zero changes to root `Cargo.lock`).
//!
//! Targets the exact class of P0 kernel soundness vulnerabilities caused by forged/mutated
//! builtin declarations interacting with literal expansion, native `Nat`/stdlib shortcuts,
//! `ByteArray`/`String` (`v3.1.0` & `v3.2.0`), and Ring 1 accelerators (`#342`, `#366`, `#423`,
//! and `#586`-class `ByteArray.IsValidUTF8` mutations).

#![allow(dead_code)]

use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt::Write as _;

use flk_frontend::axiom_audit::{collect_all_axioms, ndjson_error_to_outcome};
use flk_frontend::parse::ndjson::{parse_ndjson, parse_ndjson_direct};
use flk_ir::types::KernelOutcome;
use flk_kernel::decl::CheckConfig;
use flk_kernel::{check_arena_v2, check_direct_program, CheckPolicy};

// ============================================================================
// 1. Deterministic Byte Stream Consumer (zero external crates)
// ============================================================================

pub struct ByteCursor<'a> {
    data: &'a [u8],
    pos: usize,
    prng: u64,
}

impl<'a> ByteCursor<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        let mut h: u64 = 0x9e37_79b9_7f4a_7c15 ^ (data.len() as u64);
        for &b in data.iter().take(64) {
            h = h
                .wrapping_mul(0xbf58_476d_1ce4_e5b9)
                .wrapping_add(u64::from(b));
            h ^= h >> 30;
        }
        if h == 0 {
            h = 0x517c_c1b7_2722_0a95;
        }
        Self {
            data,
            pos: 0,
            prng: h,
        }
    }

    fn next_splitmix64(&mut self) -> u64 {
        self.prng = self.prng.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.prng;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub fn u8(&mut self) -> u8 {
        if self.pos < self.data.len() {
            let b = self.data[self.pos];
            self.pos += 1;
            b
        } else {
            (self.next_splitmix64() & 0xff) as u8
        }
    }

    pub fn bool(&mut self) -> bool {
        (self.u8() & 1) != 0
    }

    pub fn usize_below(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        let v = usize::from(self.u8()) | (usize::from(self.u8()) << 8);
        v % bound
    }

    pub fn choose<'t, T>(&mut self, items: &'t [T]) -> &'t T {
        &items[self.usize_below(items.len())]
    }

    pub fn ascii_str(&mut self, max_len: usize) -> String {
        let len = self.usize_below(max_len.saturating_add(1));
        let mut s = String::with_capacity(len);
        for _ in 0..len {
            let b = b'a' + (self.u8() % 26);
            s.push(char::from(b));
        }
        s
    }

    pub fn bytes(&mut self, max_len: usize) -> Vec<u8> {
        let len = self.usize_below(max_len.saturating_add(1));
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(self.u8());
        }
        out
    }
}

// ============================================================================
// 2. Compact `lean4export` NDJSON Emitter (`v3.1.0` & `v3.2.0`)
// ============================================================================

#[derive(Clone, Copy, Default)]
pub struct IndFlags {
    pub is_rec: bool,
    pub is_unsafe: bool,
    pub is_reflexive: bool,
    pub is_impredicative: bool,
    pub is_k: bool,
    pub has_projections: bool,
    pub has_eta: bool,
    pub has_large_elim: bool,
}

pub struct IndTypeSpec {
    pub name: u32,
    pub lparams: Vec<u32>,
    pub ty: u32,
    pub num_params: u32,
    pub num_indices: u32,
    pub all: Vec<u32>,
    pub ctors: Vec<u32>,
    pub num_nested: u32,
    pub flags: IndFlags,
}

pub struct CtorSpec {
    pub name: u32,
    pub lparams: Vec<u32>,
    pub ty: u32,
    pub induct: u32,
    pub cidx: u32,
    pub num_params: u32,
    pub num_fields: u32,
}

pub struct RecRuleSpec {
    pub ctor: u32,
    pub nfields: u32,
    pub rhs: u32,
}

pub struct RecSpec {
    pub name: u32,
    pub lparams: Vec<u32>,
    pub ty: u32,
    pub all: Vec<u32>,
    pub num_params: u32,
    pub num_indices: u32,
    pub num_motives: u32,
    pub num_minors: u32,
    pub rules: Vec<RecRuleSpec>,
    pub k: bool,
}

struct EmitState {
    v320: bool,
    out: String,
    next_in: u32,
    next_il: u32,
    next_ie: u32,
    names: HashMap<(u32, String), u32>,
}

pub struct NdjsonEmitter(RefCell<EmitState>);

fn fmt_u32_list(xs: &[u32]) -> String {
    let mut s = String::from("[");
    for (i, &x) in xs.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        let _ = write!(s, "{x}");
    }
    s.push(']');
    s
}

impl NdjsonEmitter {
    pub fn new(v320: bool) -> Self {
        let ver = if v320 { "3.2.0" } else { "3.1.0" };
        let out = format!(
            "{{\"meta\":{{\"exporter\":{{\"name\":\"lean4export\",\"version\":\"{ver}\"}},\"format\":{{\"version\":\"{ver}\"}}}}}}\n"
        );
        Self(RefCell::new(EmitState {
            v320,
            out,
            next_in: 1,
            next_il: 1,
            next_ie: 0,
            names: HashMap::new(),
        }))
    }

    pub fn v320(&self) -> bool {
        self.0.borrow().v320
    }

    pub fn finish(self) -> String {
        self.0.into_inner().out
    }

    fn raw_line(&self, line: &str) {
        let mut st = self.0.borrow_mut();
        st.out.push_str(line);
        st.out.push('\n');
    }

    pub fn name_part(&self, pre: u32, s: &str) -> u32 {
        let mut st = self.0.borrow_mut();
        let key = (pre, s.to_string());
        if let Some(&id) = st.names.get(&key) {
            return id;
        }
        let id = st.next_in;
        st.next_in += 1;
        let _ = writeln!(
            st.out,
            "{{\"in\":{id},\"str\":{{\"pre\":{pre},\"str\":\"{s}\"}}}}"
        );
        st.names.insert(key, id);
        id
    }

    pub fn name(&self, path: &[&str]) -> u32 {
        let mut pre = 0u32;
        for &part in path {
            pre = self.name_part(pre, part);
        }
        pre
    }

    pub fn l_succ(&self, inner: u32) -> u32 {
        let mut st = self.0.borrow_mut();
        let id = st.next_il;
        st.next_il += 1;
        let _ = writeln!(st.out, "{{\"il\":{id},\"succ\":{inner}}}");
        id
    }

    pub fn l_max(&self, a: u32, b: u32) -> u32 {
        let mut st = self.0.borrow_mut();
        let id = st.next_il;
        st.next_il += 1;
        let _ = writeln!(st.out, "{{\"il\":{id},\"max\":[{a},{b}]}}");
        id
    }

    pub fn l_imax(&self, a: u32, b: u32) -> u32 {
        let mut st = self.0.borrow_mut();
        let id = st.next_il;
        st.next_il += 1;
        let _ = writeln!(st.out, "{{\"il\":{id},\"imax\":[{a},{b}]}}");
        id
    }

    pub fn l_param(&self, name_id: u32) -> u32 {
        let mut st = self.0.borrow_mut();
        let id = st.next_il;
        st.next_il += 1;
        let _ = writeln!(st.out, "{{\"il\":{id},\"param\":{name_id}}}");
        id
    }

    fn alloc_e(&self) -> u32 {
        let mut st = self.0.borrow_mut();
        let id = st.next_ie;
        st.next_ie += 1;
        id
    }

    pub fn bvar(&self, idx: u32) -> u32 {
        let id = self.alloc_e();
        let _ = writeln!(self.0.borrow_mut().out, "{{\"ie\":{id},\"bvar\":{idx}}}");
        id
    }

    pub fn sort(&self, l: u32) -> u32 {
        let id = self.alloc_e();
        let _ = writeln!(self.0.borrow_mut().out, "{{\"ie\":{id},\"sort\":{l}}}");
        id
    }

    pub fn cnst(&self, name_id: u32, us: &[u32]) -> u32 {
        let id = self.alloc_e();
        let _ = writeln!(
            self.0.borrow_mut().out,
            "{{\"ie\":{id},\"const\":{{\"name\":{name_id},\"us\":{}}}}}",
            fmt_u32_list(us)
        );
        id
    }

    pub fn app(&self, f: u32, a: u32) -> u32 {
        let id = self.alloc_e();
        let _ = writeln!(
            self.0.borrow_mut().out,
            "{{\"ie\":{id},\"app\":{{\"fn\":{f},\"arg\":{a}}}}}"
        );
        id
    }

    pub fn apps(&self, mut f: u32, args: &[u32]) -> u32 {
        for &a in args {
            f = self.app(f, a);
        }
        f
    }

    pub fn forall(&self, dom: u32, body: u32) -> u32 {
        let id = self.alloc_e();
        let _ = writeln!(
            self.0.borrow_mut().out,
            "{{\"ie\":{id},\"forallE\":{{\"name\":0,\"type\":{dom},\"body\":{body},\"binderInfo\":\"default\"}}}}"
        );
        id
    }

    pub fn pis(&self, doms: &[u32], mut body: u32) -> u32 {
        for &d in doms.iter().rev() {
            body = self.forall(d, body);
        }
        body
    }

    pub fn lam(&self, dom: u32, body: u32) -> u32 {
        let id = self.alloc_e();
        let _ = writeln!(
            self.0.borrow_mut().out,
            "{{\"ie\":{id},\"lam\":{{\"name\":0,\"type\":{dom},\"body\":{body},\"binderInfo\":\"default\"}}}}"
        );
        id
    }

    pub fn lams(&self, doms: &[u32], mut body: u32) -> u32 {
        for &d in doms.iter().rev() {
            body = self.lam(d, body);
        }
        body
    }

    pub fn let_e(&self, ty: u32, val: u32, body: u32) -> u32 {
        let id = self.alloc_e();
        let _ = writeln!(
            self.0.borrow_mut().out,
            "{{\"ie\":{id},\"letE\":{{\"name\":0,\"type\":{ty},\"value\":{val},\"body\":{body},\"nondep\":false}}}}"
        );
        id
    }

    pub fn proj(&self, ty_name: u32, idx: u32, struct_e: u32) -> u32 {
        let id = self.alloc_e();
        let _ = writeln!(
            self.0.borrow_mut().out,
            "{{\"ie\":{id},\"proj\":{{\"typeName\":{ty_name},\"idx\":{idx},\"struct\":{struct_e}}}}}"
        );
        id
    }

    pub fn nat_val(&self, dec: &str) -> u32 {
        let id = self.alloc_e();
        let _ = writeln!(
            self.0.borrow_mut().out,
            "{{\"ie\":{id},\"natVal\":\"{dec}\"}}"
        );
        id
    }

    pub fn str_val(&self, raw_json_str: &str) -> u32 {
        let id = self.alloc_e();
        let _ = writeln!(
            self.0.borrow_mut().out,
            "{{\"ie\":{id},\"strVal\":\"{raw_json_str}\"}}"
        );
        id
    }

    pub fn byte_array_val(&self, bytes: &[u8]) -> u32 {
        let mut hex = String::with_capacity(bytes.len() * 2 + 2);
        hex.push('"');
        for &b in bytes {
            let _ = write!(hex, "{b:02x}");
        }
        hex.push('"');
        let id = self.alloc_e();
        let _ = writeln!(
            self.0.borrow_mut().out,
            "{{\"ie\":{id},\"byteArrayVal\":{hex}}}"
        );
        id
    }

    pub fn add_def(&self, name: u32, lparams: &[u32], ty: u32, value: u32, hint: &str) {
        let _ = writeln!(
            self.0.borrow_mut().out,
            "{{\"def\":{{\"name\":{name},\"levelParams\":{},\"type\":{ty},\"value\":{value},\"hints\":{hint},\"safety\":\"safe\",\"all\":[{name}]}}}}",
            fmt_u32_list(lparams)
        );
    }

    pub fn add_opaque(&self, name: u32, lparams: &[u32], ty: u32, value: u32) {
        let _ = writeln!(
            self.0.borrow_mut().out,
            "{{\"opaque\":{{\"name\":{name},\"levelParams\":{},\"type\":{ty},\"value\":{value},\"isUnsafe\":false,\"all\":[{name}]}}}}",
            fmt_u32_list(lparams)
        );
    }

    pub fn add_thm(&self, name: u32, lparams: &[u32], ty: u32, value: u32) {
        let _ = writeln!(
            self.0.borrow_mut().out,
            "{{\"thm\":{{\"name\":{name},\"levelParams\":{},\"type\":{ty},\"value\":{value},\"all\":[{name}]}}}}",
            fmt_u32_list(lparams)
        );
    }

    pub fn add_inductive(&self, types: &[IndTypeSpec], ctors: &[CtorSpec], recs: &[RecSpec]) {
        let v320 = self.v320();
        let mut s = String::from("{\"inductive\":{\"types\":[");
        for (i, t) in types.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            if v320 {
                let _ = write!(
                    s,
                    "{{\"name\":{},\"levelParams\":{},\"type\":{},\"numParams\":{},\"numIndices\":{},\"all\":{},\"ctors\":{},\"numNested\":{},\"isRec\":{},\"isUnsafe\":{},\"isImpredicative\":{},\"isK\":{},\"hasProjections\":{},\"hasEta\":{},\"hasLargeElim\":{}}}",
                    t.name,
                    fmt_u32_list(&t.lparams),
                    t.ty,
                    t.num_params,
                    t.num_indices,
                    fmt_u32_list(&t.all),
                    fmt_u32_list(&t.ctors),
                    t.num_nested,
                    t.flags.is_rec,
                    t.flags.is_unsafe,
                    t.flags.is_impredicative,
                    t.flags.is_k,
                    t.flags.has_projections,
                    t.flags.has_eta,
                    t.flags.has_large_elim
                );
            } else {
                let _ = write!(
                    s,
                    "{{\"name\":{},\"levelParams\":{},\"type\":{},\"numParams\":{},\"numIndices\":{},\"all\":{},\"ctors\":{},\"numNested\":{},\"isRec\":{},\"isUnsafe\":{},\"isReflexive\":{}}}",
                    t.name,
                    fmt_u32_list(&t.lparams),
                    t.ty,
                    t.num_params,
                    t.num_indices,
                    fmt_u32_list(&t.all),
                    fmt_u32_list(&t.ctors),
                    t.num_nested,
                    t.flags.is_rec,
                    t.flags.is_unsafe,
                    t.flags.is_reflexive
                );
            }
        }
        s.push_str("],\"ctors\":[");
        for (i, c) in ctors.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            let _ = write!(
                s,
                "{{\"name\":{},\"levelParams\":{},\"type\":{},\"induct\":{},\"cidx\":{},\"numParams\":{},\"numFields\":{},\"isUnsafe\":false}}",
                c.name,
                fmt_u32_list(&c.lparams),
                c.ty,
                c.induct,
                c.cidx,
                c.num_params,
                c.num_fields
            );
        }
        s.push_str("],\"recs\":[");
        for (i, r) in recs.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            let _ = write!(
                s,
                "{{\"name\":{},\"levelParams\":{},\"type\":{},\"all\":{},\"numParams\":{},\"numIndices\":{},\"numMotives\":{},\"numMinors\":{},\"rules\":[",
                r.name,
                fmt_u32_list(&r.lparams),
                r.ty,
                fmt_u32_list(&r.all),
                r.num_params,
                r.num_indices,
                r.num_motives,
                r.num_minors
            );
            for (j, rule) in r.rules.iter().enumerate() {
                if j > 0 {
                    s.push(',');
                }
                let _ = write!(
                    s,
                    "{{\"ctor\":{},\"nfields\":{},\"rhs\":{}}}",
                    rule.ctor, rule.nfields, rule.rhs
                );
            }
            let _ = write!(s, "],\"k\":{},\"isUnsafe\":false}}", r.k);
        }
        s.push_str("]}}");
        self.raw_line(&s);
    }
}

// ============================================================================
// 3. Builtin Mutation Specifications (Targeting #342, #366, #423, #586-class)
// ============================================================================

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EqMut {
    #[default]
    Canonical,
    BadSortType0,
    ZeroCtors,
    TwoCtors,
    ForgedReflAnyPair,
    BadRecKFlag,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BoolMut {
    #[default]
    Canonical,
    PropSort,
    SwappedCtors,
    OneCtor,
    ThreeCtors,
    CtorWithField,
    ForgedRecRhs,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NatMut {
    #[default]
    Canonical,
    PropSort,
    SwappedCtors,
    BadSuccArity,
    ZeroTakesArg,
    ExtraCtor,
    AsDefBool,
    ForgedRecRhs,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ListMut {
    #[default]
    Canonical,
    /// Exact `#366` bug class: `List.cons : α -> List α -> α -> List α` / swapped `(List α, α)`.
    SwappedConsFields,
    SwappedCtors,
    NilWithField,
    PropSort,
    ForgedRecRhs,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ArrayMut {
    #[default]
    Canonical,
    WrongCtorFieldNat,
    TwoCtors,
    PropSort,
    DisableEtaFlag,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum UInt8Mut {
    #[default]
    Canonical,
    PropSort,
    TwoCtors,
    WrongFieldNat,
    AsDefNat,
    OfNatForgedZero,
    OfNatWrongType,
    /// Exact `#423` ordering trap: `UInt8.ofNat` declared after `ByteArray.getAsNat!`.
    OfNatDeferredAfterGet,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ByteArrayMut {
    #[default]
    Canonical,
    PropSort,
    WrongCtorFieldNat,
    ZeroFields,
    TwoCtors,
    AsDefNat,
    SizeForgedZero,
    SizeForgedConst99,
    SizeWrongType,
    SizeOpaque,
    GetForgedZero,
    GetForgedNilOne,
    GetForgedStepZero,
    GetWrongType,
    GetOpaque,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Utf8Mut {
    #[default]
    Canonical,
    Type0Sort,
    NatDomain,
    ZeroParams,
    AsDefFalse,
    ZeroCtors,
    TwoCtors,
    // NOTE (#586 / PR #589 follow-up):
    // Once PR #589 (validating `ByteArray.IsValidUTF8.intro` field count/signature in
    // `validate_string`) merges onto `main`, add `ForgedIntroFalse` here (`inductive
    // ByteArray.IsValidUTF8 (b : ByteArray) : Prop | intro (h : False) : ByteArray.IsValidUTF8 b`)
    // paired with `ExploitKind::StringUtf8Proj` (`proj% String 1 "a"` -> `False`).
    // Deliberately omitted on `origin/main @ a5c4290` so this suite stays green independently.
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CharMut {
    #[default]
    Canonical,
    PropSort,
    TwoCtors,
    AsDefNat,
    OfNatForgedZero,
    OfNatWrongType,
    /// Exact `IND-205(e)` trap: `Char.ofNat` declared ill-typed AFTER `String`.
    OfNatDeferredIllTyped,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StringMut {
    #[default]
    Canonical,
    PropSort,
    WrongCtorField,
    TwoCtors,
    AsDefNat,
    OfListWrongRetType,
    OfListConstEmpty,
    Utf8EncodeForgedEmpty,
    Utf8EncodeWrongType,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NatOpMut {
    #[default]
    Canonical,
    AddConstZero,
    AddAsMul,
    AddWrongType,
    AddOpaque,
    SubConstZero,
    SubAsAdd,
    MulConstOne,
    MulAsAdd,
    PowConstZero,
    DivConstZero,
    DivAsMod,
    ModConstZero,
    ModAsDiv,
    GcdConstOne,
    BeqAlwaysTrue,
    BeqFlipped,
    BeqWrongType,
    BleAlwaysTrue,
    BleFlipped,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StdlibMut {
    #[default]
    Canonical,
    DecidableSwapped,
    DecidableProp,
    IteSwapped,
    IteAlwaysThen,
    IteAlwaysElse,
    IteWrongType,
    ListLenZero,
    ListLenPlusOne,
    ListLenOpaque,
    ListGetAlwaysHead,
    ListGetOptAlwaysNone,
    ListGetLastAlwaysHead,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FinStyle {
    /// `Fin.mk (val : Nat) (isLt : True) : Fin n` — compatible with `UInt8.ofNat` + `ByteArray.getAsNat!`.
    #[default]
    ByteArrayCompat,
    /// `Fin.mk (val : Nat) (isLt : ltProp val n) : Fin n` — enables axiom-free canonical `List.get`.
    ListGetStrict,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ExploitKind {
    #[default]
    NatAddDiscrepancy,
    NatSubDiscrepancy,
    NatMulDiscrepancy,
    NatDivModGcdDiscrepancy,
    NatBeqBleDiscrepancy,
    NatLiteralSuccDiscrepancy,
    BoolDiscrepancy,
    IteDiscrepancy,
    ListLengthDiscrepancy,
    ListGetOptLastDiscrepancy,
    ByteArraySizeDiscrepancy,
    ByteArrayGetAsNatDiscrepancy,
    ByteArrayProjDiscrepancy,
    StringProjAndOfListDiscrepancy,
    RandomCicTerm,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct MutationPlan {
    pub eq: EqMut,
    pub bool_m: BoolMut,
    pub nat: NatMut,
    pub list: ListMut,
    pub array: ArrayMut,
    pub uint8: UInt8Mut,
    pub byte_array: ByteArrayMut,
    pub utf8: Utf8Mut,
    pub char_m: CharMut,
    pub string: StringMut,
    pub nat_op: NatOpMut,
    pub stdlib: StdlibMut,
    pub fin_style: FinStyle,
    /// In `v3.1.0`, optionally choose Lean >= 4.28 `String.ofByteArray` vs pre-4.28 `String.mk`.
    pub use_of_byte_array_in_v310: bool,
    /// Skip `Fin`/`BitVec`/`UInt8`/`ByteArray`/`ByteArray.IsValidUTF8`/`Char`/`String`
    /// when auditing pure `Nat.*` + `List`/`Bool`/`Eq` pins under `--verify-builtins`.
    pub skip_byte_array_and_string: bool,
    pub exploit: ExploitKind,
}

impl MutationPlan {
    pub fn from_cursor(cur: &mut ByteCursor<'_>) -> Self {
        let mut plan = Self {
            fin_style: if cur.bool() {
                FinStyle::ByteArrayCompat
            } else {
                FinStyle::ListGetStrict
            },
            use_of_byte_array_in_v310: cur.bool(),
            exploit: *cur.choose(&[
                ExploitKind::NatAddDiscrepancy,
                ExploitKind::NatSubDiscrepancy,
                ExploitKind::NatMulDiscrepancy,
                ExploitKind::NatDivModGcdDiscrepancy,
                ExploitKind::NatBeqBleDiscrepancy,
                ExploitKind::NatLiteralSuccDiscrepancy,
                ExploitKind::BoolDiscrepancy,
                ExploitKind::IteDiscrepancy,
                ExploitKind::ListLengthDiscrepancy,
                ExploitKind::ListGetOptLastDiscrepancy,
                ExploitKind::ByteArraySizeDiscrepancy,
                ExploitKind::ByteArrayGetAsNatDiscrepancy,
                ExploitKind::ByteArrayProjDiscrepancy,
                ExploitKind::StringProjAndOfListDiscrepancy,
                ExploitKind::RandomCicTerm,
            ]),
            ..Self::default()
        };

        // Pick 1..=3 simultaneous mutations so single-family and multi-family interactions
        // are both thoroughly covered without trivially breaking declaration #1 on every seed.
        let num_muts = 1 + cur.usize_below(3);
        for _ in 0..num_muts {
            match cur.usize_below(12) {
                0 => {
                    plan.eq = *cur.choose(&[
                        EqMut::BadSortType0,
                        EqMut::ZeroCtors,
                        EqMut::TwoCtors,
                        EqMut::ForgedReflAnyPair,
                        EqMut::BadRecKFlag,
                    ]);
                }
                1 => {
                    plan.bool_m = *cur.choose(&[
                        BoolMut::PropSort,
                        BoolMut::SwappedCtors,
                        BoolMut::OneCtor,
                        BoolMut::ThreeCtors,
                        BoolMut::CtorWithField,
                        BoolMut::ForgedRecRhs,
                    ]);
                }
                2 => {
                    plan.nat = *cur.choose(&[
                        NatMut::PropSort,
                        NatMut::SwappedCtors,
                        NatMut::BadSuccArity,
                        NatMut::ZeroTakesArg,
                        NatMut::ExtraCtor,
                        NatMut::AsDefBool,
                        NatMut::ForgedRecRhs,
                    ]);
                }
                3 => {
                    plan.list = *cur.choose(&[
                        ListMut::SwappedConsFields,
                        ListMut::SwappedCtors,
                        ListMut::NilWithField,
                        ListMut::PropSort,
                        ListMut::ForgedRecRhs,
                    ]);
                }
                4 => {
                    plan.array = *cur.choose(&[
                        ArrayMut::WrongCtorFieldNat,
                        ArrayMut::TwoCtors,
                        ArrayMut::PropSort,
                        ArrayMut::DisableEtaFlag,
                    ]);
                }
                5 => {
                    plan.uint8 = *cur.choose(&[
                        UInt8Mut::PropSort,
                        UInt8Mut::TwoCtors,
                        UInt8Mut::WrongFieldNat,
                        UInt8Mut::AsDefNat,
                        UInt8Mut::OfNatForgedZero,
                        UInt8Mut::OfNatWrongType,
                        UInt8Mut::OfNatDeferredAfterGet,
                    ]);
                }
                6 => {
                    plan.byte_array = *cur.choose(&[
                        ByteArrayMut::PropSort,
                        ByteArrayMut::WrongCtorFieldNat,
                        ByteArrayMut::ZeroFields,
                        ByteArrayMut::TwoCtors,
                        ByteArrayMut::AsDefNat,
                        ByteArrayMut::SizeForgedZero,
                        ByteArrayMut::SizeForgedConst99,
                        ByteArrayMut::SizeWrongType,
                        ByteArrayMut::SizeOpaque,
                        ByteArrayMut::GetForgedZero,
                        ByteArrayMut::GetForgedNilOne,
                        ByteArrayMut::GetForgedStepZero,
                        ByteArrayMut::GetWrongType,
                        ByteArrayMut::GetOpaque,
                    ]);
                }
                7 => {
                    plan.utf8 = *cur.choose(&[
                        Utf8Mut::Type0Sort,
                        Utf8Mut::NatDomain,
                        Utf8Mut::ZeroParams,
                        Utf8Mut::AsDefFalse,
                        Utf8Mut::ZeroCtors,
                        Utf8Mut::TwoCtors,
                    ]);
                }
                8 => {
                    plan.char_m = *cur.choose(&[
                        CharMut::PropSort,
                        CharMut::TwoCtors,
                        CharMut::AsDefNat,
                        CharMut::OfNatForgedZero,
                        CharMut::OfNatWrongType,
                        CharMut::OfNatDeferredIllTyped,
                    ]);
                }
                9 => {
                    plan.string = *cur.choose(&[
                        StringMut::PropSort,
                        StringMut::WrongCtorField,
                        StringMut::TwoCtors,
                        StringMut::AsDefNat,
                        StringMut::OfListWrongRetType,
                        StringMut::OfListConstEmpty,
                        StringMut::Utf8EncodeForgedEmpty,
                        StringMut::Utf8EncodeWrongType,
                    ]);
                }
                10 => {
                    plan.nat_op = *cur.choose(&[
                        NatOpMut::AddConstZero,
                        NatOpMut::AddAsMul,
                        NatOpMut::AddWrongType,
                        NatOpMut::AddOpaque,
                        NatOpMut::SubConstZero,
                        NatOpMut::SubAsAdd,
                        NatOpMut::MulConstOne,
                        NatOpMut::MulAsAdd,
                        NatOpMut::PowConstZero,
                        NatOpMut::DivConstZero,
                        NatOpMut::DivAsMod,
                        NatOpMut::ModConstZero,
                        NatOpMut::ModAsDiv,
                        NatOpMut::GcdConstOne,
                        NatOpMut::BeqAlwaysTrue,
                        NatOpMut::BeqFlipped,
                        NatOpMut::BeqWrongType,
                        NatOpMut::BleAlwaysTrue,
                        NatOpMut::BleFlipped,
                    ]);
                }
                _ => {
                    plan.stdlib = *cur.choose(&[
                        StdlibMut::DecidableSwapped,
                        StdlibMut::DecidableProp,
                        StdlibMut::IteSwapped,
                        StdlibMut::IteAlwaysThen,
                        StdlibMut::IteAlwaysElse,
                        StdlibMut::IteWrongType,
                        StdlibMut::ListLenZero,
                        StdlibMut::ListLenPlusOne,
                        StdlibMut::ListLenOpaque,
                        StdlibMut::ListGetAlwaysHead,
                        StdlibMut::ListGetOptAlwaysNone,
                        StdlibMut::ListGetLastAlwaysHead,
                    ]);
                }
            }
        }
        plan
    }
}

// ============================================================================
// 4. Axiom-Free Environment + Builtin Prelude + Exploit Generator
// ============================================================================

struct ScopeHandles {
    u: u32,
    v: u32,
    lu: u32,
    lv: u32,
    l1: u32,
    prop: u32,
    type0: u32,
    su: u32,
    sv: u32,
    type_u: u32,
    b0: u32,
    b1: u32,
    b2: u32,
    b3: u32,
    b4: u32,
    b5: u32,
    false_n: u32,
    false_rec: u32,
    true_n: u32,
    true_intro: u32,
    eq: u32,
    refl: u32,
    eq_rec: u32,
    bool_n: u32,
    bf: u32,
    bt: u32,
    bool_rec: u32,
    nat: u32,
    zero: u32,
    succ: u32,
    nat_rec: u32,
    nat_pred: u32,
    nat_add: u32,
    nat_sub: u32,
    nat_mul: u32,
    nat_pow: u32,
    nat_beq: u32,
    nat_ble: u32,
    nat_div: u32,
    nat_mod: u32,
    nat_gcd: u32,
    dec: u32,
    dec_is_false: u32,
    dec_is_true: u32,
    ite: u32,
    opt: u32,
    opt_none: u32,
    opt_some: u32,
    list: u32,
    list_nil: u32,
    list_cons: u32,
    list_rec: u32,
    list_len: u32,
    list_get: Option<u32>,
    list_get_opt: u32,
    list_get_last: u32,
    array: u32,
    array_mk: u32,
    fin: u32,
    fin_mk: u32,
    bv: u32,
    bv_of_fin: u32,
    uint8: u32,
    uint8_of_bv: u32,
    uint8_of_nat: Option<u32>,
    ba: u32,
    ba_mk: u32,
    ba_size: Option<u32>,
    ba_get: Option<u32>,
    utf8: u32,
    utf8_intro: u32,
    char_n: u32,
    char_mk: u32,
    char_of_nat: u32,
    str_n: u32,
    str_ctor: u32,
    utf8_encode: Option<u32>,
    str_of_list: u32,
    is_zero: u32,
    is_true_p: u32,
    is_nil_nat: u32,
}

fn emit_false_and_true(b: &NdjsonEmitter, s: &mut ScopeHandles) {
    // Canonical `False : Prop` (0 ctors)
    let fc = b.cnst(s.false_n, &[]);
    let f_mot = b.forall(fc, s.su);
    let f_rec_ty = b.pis(&[f_mot, fc], b.app(s.b1, s.b0));
    b.add_inductive(
        &[IndTypeSpec {
            name: s.false_n,
            lparams: vec![],
            ty: s.prop,
            num_params: 0,
            num_indices: 0,
            all: vec![s.false_n],
            ctors: vec![],
            num_nested: 0,
            flags: IndFlags {
                has_large_elim: true,
                ..Default::default()
            },
        }],
        &[],
        &[RecSpec {
            name: s.false_rec,
            lparams: vec![s.u],
            ty: f_rec_ty,
            all: vec![s.false_n],
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 0,
            rules: vec![],
            k: false,
        }],
    );

    // Canonical `True : Prop` (1 ctor, 0 fields)
    let tr_rec = b.name(&["True", "rec"]);
    let tc = b.cnst(s.true_n, &[]);
    let ic = b.cnst(s.true_intro, &[]);
    let t_mot = b.forall(tc, s.su);
    let t_min = b.app(s.b0, ic);
    let t_rec_ty = b.pis(&[t_mot, t_min, tc], b.app(s.b2, s.b0));
    let t_rhs = b.lams(&[t_mot, t_min], s.b0);
    b.add_inductive(
        &[IndTypeSpec {
            name: s.true_n,
            lparams: vec![],
            ty: s.prop,
            num_params: 0,
            num_indices: 0,
            all: vec![s.true_n],
            ctors: vec![s.true_intro],
            num_nested: 0,
            flags: IndFlags {
                is_k: true,
                has_projections: true,
                has_eta: true,
                has_large_elim: true,
                ..Default::default()
            },
        }],
        &[CtorSpec {
            name: s.true_intro,
            lparams: vec![],
            ty: tc,
            induct: s.true_n,
            cidx: 0,
            num_params: 0,
            num_fields: 0,
        }],
        &[RecSpec {
            name: tr_rec,
            lparams: vec![s.u],
            ty: t_rec_ty,
            all: vec![s.true_n],
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: vec![RecRuleSpec {
                ctor: s.true_intro,
                nfields: 0,
                rhs: t_rhs,
            }],
            k: true,
        }],
    );
}

fn emit_eq(b: &NdjsonEmitter, s: &ScopeHandles, m: EqMut) {
    let eq_c = b.cnst(s.eq, &[s.lu]);
    let refl_c = b.cnst(s.refl, &[s.lu]);
    let eq_ret_sort = if m == EqMut::BadSortType0 {
        s.type0
    } else {
        s.prop
    };
    let eq_ty = b.pis(&[s.su, s.b0, s.b1], eq_ret_sort);
    let refl_ty = if m == EqMut::ForgedReflAnyPair {
        b.pis(&[s.su, s.b0, s.b1], b.apps(eq_c, &[s.b2, s.b1, s.b0]))
    } else {
        b.pis(&[s.su, s.b0], b.apps(eq_c, &[s.b1, s.b0, s.b0]))
    };

    let eq_ax = b.apps(eq_c, &[s.b2, s.b1, s.b0]);
    let mot_ty = b.pis(&[s.b1, eq_ax], s.sv);
    let refl_aa = b.apps(refl_c, &[s.b2, s.b1]);
    let min_ty = b.apps(s.b0, &[s.b1, refl_aa]);
    let eq_ab = b.apps(eq_c, &[s.b4, s.b3, s.b0]);
    let rec_ty = b.pis(
        &[s.su, s.b0, mot_ty, min_ty, s.b3, eq_ab],
        b.apps(s.b3, &[s.b1, s.b0]),
    );
    let rhs = b.lams(&[s.su, s.b0, mot_ty, min_ty], s.b0);

    match m {
        EqMut::ZeroCtors => {
            let zrec_ty = b.pis(
                &[s.su, s.b0, mot_ty, s.b2, b.apps(eq_c, &[s.b3, s.b2, s.b0])],
                b.apps(s.b2, &[s.b1, s.b0]),
            );
            b.add_inductive(
                &[IndTypeSpec {
                    name: s.eq,
                    lparams: vec![s.u],
                    ty: eq_ty,
                    num_params: 2,
                    num_indices: 1,
                    all: vec![s.eq],
                    ctors: vec![],
                    num_nested: 0,
                    flags: IndFlags {
                        has_large_elim: true,
                        ..Default::default()
                    },
                }],
                &[],
                &[RecSpec {
                    name: s.eq_rec,
                    lparams: vec![s.v, s.u],
                    ty: zrec_ty,
                    all: vec![s.eq],
                    num_params: 2,
                    num_indices: 1,
                    num_motives: 1,
                    num_minors: 0,
                    rules: vec![],
                    k: false,
                }],
            );
        }
        EqMut::TwoCtors => {
            let refl2 = b.name(&["Eq", "refl2"]);
            let refl2_c = b.cnst(refl2, &[s.lu]);
            let min2_ty = b.apps(s.b1, &[s.b2, b.apps(refl2_c, &[s.b3, s.b2])]);
            let eq_ab2 = b.apps(eq_c, &[s.b5, s.b4, s.b0]);
            let rec2_ty = b.pis(
                &[s.su, s.b0, mot_ty, min_ty, min2_ty, s.b4, eq_ab2],
                b.apps(s.b4, &[s.b1, s.b0]),
            );
            let rhs1 = b.lams(&[s.su, s.b0, mot_ty, min_ty, min2_ty], s.b1);
            let rhs2 = b.lams(&[s.su, s.b0, mot_ty, min_ty, min2_ty], s.b0);
            b.add_inductive(
                &[IndTypeSpec {
                    name: s.eq,
                    lparams: vec![s.u],
                    ty: eq_ty,
                    num_params: 2,
                    num_indices: 1,
                    all: vec![s.eq],
                    ctors: vec![s.refl, refl2],
                    num_nested: 0,
                    flags: IndFlags::default(),
                }],
                &[
                    CtorSpec {
                        name: s.refl,
                        lparams: vec![s.u],
                        ty: refl_ty,
                        induct: s.eq,
                        cidx: 0,
                        num_params: 2,
                        num_fields: 0,
                    },
                    CtorSpec {
                        name: refl2,
                        lparams: vec![s.u],
                        ty: refl_ty,
                        induct: s.eq,
                        cidx: 1,
                        num_params: 2,
                        num_fields: 0,
                    },
                ],
                &[RecSpec {
                    name: s.eq_rec,
                    lparams: vec![s.v, s.u],
                    ty: rec2_ty,
                    all: vec![s.eq],
                    num_params: 2,
                    num_indices: 1,
                    num_motives: 1,
                    num_minors: 2,
                    rules: vec![
                        RecRuleSpec {
                            ctor: s.refl,
                            nfields: 0,
                            rhs: rhs1,
                        },
                        RecRuleSpec {
                            ctor: refl2,
                            nfields: 0,
                            rhs: rhs2,
                        },
                    ],
                    k: false,
                }],
            );
        }
        _ => {
            let k_flag = m != EqMut::BadRecKFlag;
            b.add_inductive(
                &[IndTypeSpec {
                    name: s.eq,
                    lparams: vec![s.u],
                    ty: eq_ty,
                    num_params: 2,
                    num_indices: 1,
                    all: vec![s.eq],
                    ctors: vec![s.refl],
                    num_nested: 0,
                    flags: IndFlags {
                        is_k: k_flag,
                        has_large_elim: true,
                        ..Default::default()
                    },
                }],
                &[CtorSpec {
                    name: s.refl,
                    lparams: vec![s.u],
                    ty: refl_ty,
                    induct: s.eq,
                    cidx: 0,
                    num_params: 2,
                    num_fields: if m == EqMut::ForgedReflAnyPair { 1 } else { 0 },
                }],
                &[RecSpec {
                    name: s.eq_rec,
                    lparams: vec![s.v, s.u],
                    ty: rec_ty,
                    all: vec![s.eq],
                    num_params: 2,
                    num_indices: 1,
                    num_motives: 1,
                    num_minors: 1,
                    rules: vec![RecRuleSpec {
                        ctor: s.refl,
                        nfields: 0,
                        rhs,
                    }],
                    k: k_flag,
                }],
            );
        }
    }
}

fn emit_bool(b: &NdjsonEmitter, s: &ScopeHandles, m: BoolMut) {
    let bc = b.cnst(s.bool_n, &[]);
    let fc = b.cnst(s.bf, &[]);
    let tc = b.cnst(s.bt, &[]);
    let sort_ty = if m == BoolMut::PropSort {
        s.prop
    } else {
        s.type0
    };
    let elim_sort = if m == BoolMut::PropSort { s.prop } else { s.su };
    let rec_lparams = if m == BoolMut::PropSort {
        vec![]
    } else {
        vec![s.u]
    };
    let mot = b.forall(bc, elim_sort);

    match m {
        BoolMut::OneCtor => {
            let mf = b.app(s.b0, fc);
            let rec_ty = b.pis(&[mot, mf, bc], b.app(s.b2, s.b0));
            let rhs_f = b.lams(&[mot, mf], s.b0);
            b.add_inductive(
                &[IndTypeSpec {
                    name: s.bool_n,
                    lparams: vec![],
                    ty: sort_ty,
                    num_params: 0,
                    num_indices: 0,
                    all: vec![s.bool_n],
                    ctors: vec![s.bf],
                    num_nested: 0,
                    flags: IndFlags {
                        has_projections: true,
                        has_eta: true,
                        has_large_elim: true,
                        ..Default::default()
                    },
                }],
                &[CtorSpec {
                    name: s.bf,
                    lparams: vec![],
                    ty: bc,
                    induct: s.bool_n,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 0,
                }],
                &[RecSpec {
                    name: s.bool_rec,
                    lparams: rec_lparams,
                    ty: rec_ty,
                    all: vec![s.bool_n],
                    num_params: 0,
                    num_indices: 0,
                    num_motives: 1,
                    num_minors: 1,
                    rules: vec![RecRuleSpec {
                        ctor: s.bf,
                        nfields: 0,
                        rhs: rhs_f,
                    }],
                    k: false,
                }],
            );
        }
        BoolMut::ThreeCtors => {
            let maybe = b.name(&["Bool", "maybe"]);
            let mc = b.cnst(maybe, &[]);
            let mf = b.app(s.b0, fc);
            let mt = b.app(s.b1, tc);
            let mm = b.app(s.b2, mc);
            let rec_ty = b.pis(&[mot, mf, mt, mm, bc], b.app(s.b4, s.b0));
            let rhs_f = b.lams(&[mot, mf, mt, mm], s.b2);
            let rhs_t = b.lams(&[mot, mf, mt, mm], s.b1);
            let rhs_m = b.lams(&[mot, mf, mt, mm], s.b0);
            b.add_inductive(
                &[IndTypeSpec {
                    name: s.bool_n,
                    lparams: vec![],
                    ty: sort_ty,
                    num_params: 0,
                    num_indices: 0,
                    all: vec![s.bool_n],
                    ctors: vec![s.bf, s.bt, maybe],
                    num_nested: 0,
                    flags: IndFlags {
                        has_large_elim: true,
                        ..Default::default()
                    },
                }],
                &[
                    CtorSpec {
                        name: s.bf,
                        lparams: vec![],
                        ty: bc,
                        induct: s.bool_n,
                        cidx: 0,
                        num_params: 0,
                        num_fields: 0,
                    },
                    CtorSpec {
                        name: s.bt,
                        lparams: vec![],
                        ty: bc,
                        induct: s.bool_n,
                        cidx: 1,
                        num_params: 0,
                        num_fields: 0,
                    },
                    CtorSpec {
                        name: maybe,
                        lparams: vec![],
                        ty: bc,
                        induct: s.bool_n,
                        cidx: 2,
                        num_params: 0,
                        num_fields: 0,
                    },
                ],
                &[RecSpec {
                    name: s.bool_rec,
                    lparams: rec_lparams,
                    ty: rec_ty,
                    all: vec![s.bool_n],
                    num_params: 0,
                    num_indices: 0,
                    num_motives: 1,
                    num_minors: 3,
                    rules: vec![
                        RecRuleSpec {
                            ctor: s.bf,
                            nfields: 0,
                            rhs: rhs_f,
                        },
                        RecRuleSpec {
                            ctor: s.bt,
                            nfields: 0,
                            rhs: rhs_t,
                        },
                        RecRuleSpec {
                            ctor: maybe,
                            nfields: 0,
                            rhs: rhs_m,
                        },
                    ],
                    k: false,
                }],
            );
        }
        BoolMut::CtorWithField => {
            let tr_c = b.cnst(s.true_n, &[]);
            let mf = b.app(s.b0, fc);
            let mt = b.forall(tr_c, b.app(s.b2, b.app(tc, s.b0)));
            let rec_ty = b.pis(&[mot, mf, mt, bc], b.app(s.b3, s.b0));
            let rhs_f = b.lams(&[mot, mf, mt], s.b1);
            let rhs_t = b.lams(&[mot, mf, mt, tr_c], b.app(s.b1, s.b0));
            b.add_inductive(
                &[IndTypeSpec {
                    name: s.bool_n,
                    lparams: vec![],
                    ty: sort_ty,
                    num_params: 0,
                    num_indices: 0,
                    all: vec![s.bool_n],
                    ctors: vec![s.bf, s.bt],
                    num_nested: 0,
                    flags: IndFlags {
                        has_large_elim: true,
                        ..Default::default()
                    },
                }],
                &[
                    CtorSpec {
                        name: s.bf,
                        lparams: vec![],
                        ty: bc,
                        induct: s.bool_n,
                        cidx: 0,
                        num_params: 0,
                        num_fields: 0,
                    },
                    CtorSpec {
                        name: s.bt,
                        lparams: vec![],
                        ty: b.forall(tr_c, bc),
                        induct: s.bool_n,
                        cidx: 1,
                        num_params: 0,
                        num_fields: 1,
                    },
                ],
                &[RecSpec {
                    name: s.bool_rec,
                    lparams: rec_lparams,
                    ty: rec_ty,
                    all: vec![s.bool_n],
                    num_params: 0,
                    num_indices: 0,
                    num_motives: 1,
                    num_minors: 2,
                    rules: vec![
                        RecRuleSpec {
                            ctor: s.bf,
                            nfields: 0,
                            rhs: rhs_f,
                        },
                        RecRuleSpec {
                            ctor: s.bt,
                            nfields: 1,
                            rhs: rhs_t,
                        },
                    ],
                    k: false,
                }],
            );
        }
        _ => {
            let (c0, c1, c0_e, c1_e) = if m == BoolMut::SwappedCtors {
                (s.bt, s.bf, tc, fc)
            } else {
                (s.bf, s.bt, fc, tc)
            };
            let m0 = b.app(s.b0, c0_e);
            let m1 = b.app(s.b1, c1_e);
            let rec_ty = b.pis(&[mot, m0, m1, bc], b.app(s.b3, s.b0));
            let rhs0 = b.lams(&[mot, m0, m1], s.b1);
            let rhs1 = if m == BoolMut::ForgedRecRhs {
                b.lams(&[mot, m0, m1], s.b1)
            } else {
                b.lams(&[mot, m0, m1], s.b0)
            };
            let rules = if b.v320() && m == BoolMut::PropSort {
                vec![]
            } else {
                vec![
                    RecRuleSpec {
                        ctor: c0,
                        nfields: 0,
                        rhs: rhs0,
                    },
                    RecRuleSpec {
                        ctor: c1,
                        nfields: 0,
                        rhs: rhs1,
                    },
                ]
            };
            b.add_inductive(
                &[IndTypeSpec {
                    name: s.bool_n,
                    lparams: vec![],
                    ty: sort_ty,
                    num_params: 0,
                    num_indices: 0,
                    all: vec![s.bool_n],
                    ctors: vec![c0, c1],
                    num_nested: 0,
                    flags: IndFlags {
                        has_large_elim: m != BoolMut::PropSort,
                        ..Default::default()
                    },
                }],
                &[
                    CtorSpec {
                        name: c0,
                        lparams: vec![],
                        ty: bc,
                        induct: s.bool_n,
                        cidx: 0,
                        num_params: 0,
                        num_fields: 0,
                    },
                    CtorSpec {
                        name: c1,
                        lparams: vec![],
                        ty: bc,
                        induct: s.bool_n,
                        cidx: 1,
                        num_params: 0,
                        num_fields: 0,
                    },
                ],
                &[RecSpec {
                    name: s.bool_rec,
                    lparams: rec_lparams,
                    ty: rec_ty,
                    all: vec![s.bool_n],
                    num_params: 0,
                    num_indices: 0,
                    num_motives: 1,
                    num_minors: 2,
                    rules,
                    k: false,
                }],
            );
        }
    }
}

fn emit_nat(b: &NdjsonEmitter, s: &ScopeHandles, m: NatMut) {
    let nc = b.cnst(s.nat, &[]);
    let zc = b.cnst(s.zero, &[]);
    let sc = b.cnst(s.succ, &[]);
    let bc = b.cnst(s.bool_n, &[]);
    if m == NatMut::AsDefBool {
        b.add_def(s.nat, &[], s.type0, bc, "\"abbrev\"");
        b.add_def(s.zero, &[], nc, b.cnst(s.bf, &[]), "\"abbrev\"");
        b.add_def(s.succ, &[], b.forall(nc, nc), b.lam(nc, s.b0), "\"abbrev\"");
        return;
    }
    let sort_ty = if m == NatMut::PropSort {
        s.prop
    } else {
        s.type0
    };
    let elim_sort = if m == NatMut::PropSort { s.prop } else { s.su };
    let rec_lparams = if m == NatMut::PropSort {
        vec![]
    } else {
        vec![s.u]
    };
    let rec_c = if m == NatMut::PropSort {
        b.cnst(s.nat_rec, &[])
    } else {
        b.cnst(s.nat_rec, &[s.lu])
    };
    let mot = b.forall(nc, elim_sort);

    match m {
        NatMut::BadSuccArity => {
            let mz = b.app(s.b0, zc);
            let ms = b.pis(
                &[nc, nc, b.app(s.b3, s.b1), b.app(s.b4, s.b1)],
                b.app(s.b5, b.apps(sc, &[s.b3, s.b2])),
            );
            let rec_ty = b.pis(&[mot, mz, ms, nc], b.app(s.b3, s.b0));
            let rhs_z = b.lams(&[mot, mz, ms], s.b1);
            let rhs_s = b.lams(
                &[mot, mz, ms, nc, nc],
                b.apps(
                    s.b2,
                    &[
                        s.b1,
                        s.b0,
                        b.apps(rec_c, &[s.b4, s.b3, s.b2, s.b1]),
                        b.apps(rec_c, &[s.b4, s.b3, s.b2, s.b0]),
                    ],
                ),
            );
            b.add_inductive(
                &[IndTypeSpec {
                    name: s.nat,
                    lparams: vec![],
                    ty: sort_ty,
                    num_params: 0,
                    num_indices: 0,
                    all: vec![s.nat],
                    ctors: vec![s.zero, s.succ],
                    num_nested: 0,
                    flags: IndFlags {
                        is_rec: true,
                        has_large_elim: true,
                        ..Default::default()
                    },
                }],
                &[
                    CtorSpec {
                        name: s.zero,
                        lparams: vec![],
                        ty: nc,
                        induct: s.nat,
                        cidx: 0,
                        num_params: 0,
                        num_fields: 0,
                    },
                    CtorSpec {
                        name: s.succ,
                        lparams: vec![],
                        ty: b.pis(&[nc, nc], nc),
                        induct: s.nat,
                        cidx: 1,
                        num_params: 0,
                        num_fields: 2,
                    },
                ],
                &[RecSpec {
                    name: s.nat_rec,
                    lparams: rec_lparams,
                    ty: rec_ty,
                    all: vec![s.nat],
                    num_params: 0,
                    num_indices: 0,
                    num_motives: 1,
                    num_minors: 2,
                    rules: vec![
                        RecRuleSpec {
                            ctor: s.zero,
                            nfields: 0,
                            rhs: rhs_z,
                        },
                        RecRuleSpec {
                            ctor: s.succ,
                            nfields: 2,
                            rhs: rhs_s,
                        },
                    ],
                    k: false,
                }],
            );
        }
        NatMut::ZeroTakesArg => {
            let mz = b.forall(bc, b.app(s.b1, b.app(zc, s.b0)));
            let ms = b.pis(&[nc, b.app(s.b2, s.b0)], b.app(s.b3, b.app(sc, s.b1)));
            let rec_ty = b.pis(&[mot, mz, ms, nc], b.app(s.b3, s.b0));
            let rhs_z = b.lams(&[mot, mz, ms, bc], b.app(s.b2, s.b0));
            let rhs_s = b.lams(
                &[mot, mz, ms, nc],
                b.apps(s.b1, &[s.b0, b.apps(rec_c, &[s.b3, s.b2, s.b1, s.b0])]),
            );
            b.add_inductive(
                &[IndTypeSpec {
                    name: s.nat,
                    lparams: vec![],
                    ty: sort_ty,
                    num_params: 0,
                    num_indices: 0,
                    all: vec![s.nat],
                    ctors: vec![s.zero, s.succ],
                    num_nested: 0,
                    flags: IndFlags {
                        is_rec: true,
                        has_large_elim: true,
                        ..Default::default()
                    },
                }],
                &[
                    CtorSpec {
                        name: s.zero,
                        lparams: vec![],
                        ty: b.forall(bc, nc),
                        induct: s.nat,
                        cidx: 0,
                        num_params: 0,
                        num_fields: 1,
                    },
                    CtorSpec {
                        name: s.succ,
                        lparams: vec![],
                        ty: b.forall(nc, nc),
                        induct: s.nat,
                        cidx: 1,
                        num_params: 0,
                        num_fields: 1,
                    },
                ],
                &[RecSpec {
                    name: s.nat_rec,
                    lparams: rec_lparams,
                    ty: rec_ty,
                    all: vec![s.nat],
                    num_params: 0,
                    num_indices: 0,
                    num_motives: 1,
                    num_minors: 2,
                    rules: vec![
                        RecRuleSpec {
                            ctor: s.zero,
                            nfields: 1,
                            rhs: rhs_z,
                        },
                        RecRuleSpec {
                            ctor: s.succ,
                            nfields: 1,
                            rhs: rhs_s,
                        },
                    ],
                    k: false,
                }],
            );
        }
        NatMut::ExtraCtor => {
            let extra = b.name(&["Nat", "extra"]);
            let ec = b.cnst(extra, &[]);
            let mz = b.app(s.b0, zc);
            let ms = b.pis(&[nc, b.app(s.b2, s.b0)], b.app(s.b3, b.app(sc, s.b1)));
            let me = b.app(s.b2, ec);
            let rec_ty = b.pis(&[mot, mz, ms, me, nc], b.app(s.b4, s.b0));
            let rhs_z = b.lams(&[mot, mz, ms, me], s.b2);
            let rhs_s = b.lams(
                &[mot, mz, ms, me, nc],
                b.apps(
                    s.b2,
                    &[s.b0, b.apps(rec_c, &[s.b4, s.b3, s.b2, s.b1, s.b0])],
                ),
            );
            let rhs_e = b.lams(&[mot, mz, ms, me], s.b0);
            b.add_inductive(
                &[IndTypeSpec {
                    name: s.nat,
                    lparams: vec![],
                    ty: sort_ty,
                    num_params: 0,
                    num_indices: 0,
                    all: vec![s.nat],
                    ctors: vec![s.zero, s.succ, extra],
                    num_nested: 0,
                    flags: IndFlags {
                        is_rec: true,
                        has_large_elim: true,
                        ..Default::default()
                    },
                }],
                &[
                    CtorSpec {
                        name: s.zero,
                        lparams: vec![],
                        ty: nc,
                        induct: s.nat,
                        cidx: 0,
                        num_params: 0,
                        num_fields: 0,
                    },
                    CtorSpec {
                        name: s.succ,
                        lparams: vec![],
                        ty: b.forall(nc, nc),
                        induct: s.nat,
                        cidx: 1,
                        num_params: 0,
                        num_fields: 1,
                    },
                    CtorSpec {
                        name: extra,
                        lparams: vec![],
                        ty: nc,
                        induct: s.nat,
                        cidx: 2,
                        num_params: 0,
                        num_fields: 0,
                    },
                ],
                &[RecSpec {
                    name: s.nat_rec,
                    lparams: rec_lparams,
                    ty: rec_ty,
                    all: vec![s.nat],
                    num_params: 0,
                    num_indices: 0,
                    num_motives: 1,
                    num_minors: 3,
                    rules: vec![
                        RecRuleSpec {
                            ctor: s.zero,
                            nfields: 0,
                            rhs: rhs_z,
                        },
                        RecRuleSpec {
                            ctor: s.succ,
                            nfields: 1,
                            rhs: rhs_s,
                        },
                        RecRuleSpec {
                            ctor: extra,
                            nfields: 0,
                            rhs: rhs_e,
                        },
                    ],
                    k: false,
                }],
            );
        }
        NatMut::SwappedCtors => {
            // `succ` at cidx 0, `zero` at cidx 1!
            let ms = b.pis(&[nc, b.app(s.b1, s.b0)], b.app(s.b2, b.app(sc, s.b1)));
            let mz = b.app(s.b1, zc);
            let rec_ty = b.pis(&[mot, ms, mz, nc], b.app(s.b3, s.b0));
            let rhs_s = b.lams(
                &[mot, ms, mz, nc],
                b.apps(s.b2, &[s.b0, b.apps(rec_c, &[s.b3, s.b2, s.b1, s.b0])]),
            );
            let rhs_z = b.lams(&[mot, ms, mz], s.b0);
            b.add_inductive(
                &[IndTypeSpec {
                    name: s.nat,
                    lparams: vec![],
                    ty: sort_ty,
                    num_params: 0,
                    num_indices: 0,
                    all: vec![s.nat],
                    ctors: vec![s.succ, s.zero],
                    num_nested: 0,
                    flags: IndFlags {
                        is_rec: true,
                        has_large_elim: true,
                        ..Default::default()
                    },
                }],
                &[
                    CtorSpec {
                        name: s.succ,
                        lparams: vec![],
                        ty: b.forall(nc, nc),
                        induct: s.nat,
                        cidx: 0,
                        num_params: 0,
                        num_fields: 1,
                    },
                    CtorSpec {
                        name: s.zero,
                        lparams: vec![],
                        ty: nc,
                        induct: s.nat,
                        cidx: 1,
                        num_params: 0,
                        num_fields: 0,
                    },
                ],
                &[RecSpec {
                    name: s.nat_rec,
                    lparams: rec_lparams,
                    ty: rec_ty,
                    all: vec![s.nat],
                    num_params: 0,
                    num_indices: 0,
                    num_motives: 1,
                    num_minors: 2,
                    rules: vec![
                        RecRuleSpec {
                            ctor: s.succ,
                            nfields: 1,
                            rhs: rhs_s,
                        },
                        RecRuleSpec {
                            ctor: s.zero,
                            nfields: 0,
                            rhs: rhs_z,
                        },
                    ],
                    k: false,
                }],
            );
        }
        _ => {
            let mz = b.app(s.b0, zc);
            let ms = b.pis(&[nc, b.app(s.b2, s.b0)], b.app(s.b3, b.app(sc, s.b1)));
            let rec_ty = b.pis(&[mot, mz, ms, nc], b.app(s.b3, s.b0));
            let rhs_z = b.lams(&[mot, mz, ms], s.b1);
            let rhs_s = if m == NatMut::ForgedRecRhs {
                b.lams(&[mot, mz, ms, nc], s.b2)
            } else {
                b.lams(
                    &[mot, mz, ms, nc],
                    b.apps(s.b1, &[s.b0, b.apps(rec_c, &[s.b3, s.b2, s.b1, s.b0])]),
                )
            };
            let rules = if b.v320() && m == NatMut::PropSort {
                vec![]
            } else {
                vec![
                    RecRuleSpec {
                        ctor: s.zero,
                        nfields: 0,
                        rhs: rhs_z,
                    },
                    RecRuleSpec {
                        ctor: s.succ,
                        nfields: 1,
                        rhs: rhs_s,
                    },
                ]
            };
            b.add_inductive(
                &[IndTypeSpec {
                    name: s.nat,
                    lparams: vec![],
                    ty: sort_ty,
                    num_params: 0,
                    num_indices: 0,
                    all: vec![s.nat],
                    ctors: vec![s.zero, s.succ],
                    num_nested: 0,
                    flags: IndFlags {
                        is_rec: true,
                        has_large_elim: m != NatMut::PropSort,
                        ..Default::default()
                    },
                }],
                &[
                    CtorSpec {
                        name: s.zero,
                        lparams: vec![],
                        ty: nc,
                        induct: s.nat,
                        cidx: 0,
                        num_params: 0,
                        num_fields: 0,
                    },
                    CtorSpec {
                        name: s.succ,
                        lparams: vec![],
                        ty: b.forall(nc, nc),
                        induct: s.nat,
                        cidx: 1,
                        num_params: 0,
                        num_fields: 1,
                    },
                ],
                &[RecSpec {
                    name: s.nat_rec,
                    lparams: rec_lparams,
                    ty: rec_ty,
                    all: vec![s.nat],
                    num_params: 0,
                    num_indices: 0,
                    num_motives: 1,
                    num_minors: 2,
                    rules,
                    k: false,
                }],
            );
        }
    }
}

fn emit_nat_ops(b: &NdjsonEmitter, s: &ScopeHandles, m: NatOpMut) {
    let nc = b.cnst(s.nat, &[]);
    let zc = b.cnst(s.zero, &[]);
    let sc = b.cnst(s.succ, &[]);
    let nrec1 = b.cnst(s.nat_rec, &[s.l1]);
    let bc = b.cnst(s.bool_n, &[]);
    let bfc = b.cnst(s.bf, &[]);
    let btc = b.cnst(s.bt, &[]);
    let brec1 = b.cnst(s.bool_rec, &[s.l1]);
    let one = b.app(sc, zc);
    let nat_un = b.forall(nc, nc);
    let nat_bin = b.pis(&[nc, nc], nc);
    let nat_to_bool = b.forall(nc, bc);
    let nat_cmp = b.pis(&[nc, nc], bc);
    let nat_mot = b.lam(nc, nc);
    let bool_mot = b.lam(nc, bc);

    // Nat.pred
    b.add_def(
        s.nat_pred,
        &[],
        nat_un,
        b.lam(
            nc,
            b.apps(nrec1, &[nat_mot, zc, b.lams(&[nc, nc], s.b1), s.b0]),
        ),
        "\"abbrev\"",
    );
    let pred_c = b.cnst(s.nat_pred, &[]);

    // Canonical add body
    let add_canon = b.lams(
        &[nc, nc],
        b.apps(
            nrec1,
            &[nat_mot, s.b1, b.lams(&[nc, nc], b.app(sc, s.b0)), s.b0],
        ),
    );
    // Helper `add_base` for mutations like `AddAsMul` or `SubAsAdd`
    let add_val = match m {
        NatOpMut::AddConstZero => b.lams(&[nc, nc], zc),
        NatOpMut::AddAsMul => {
            // Forged `Nat.add` returns `a * b` (using inline repeated-succ) or `0` on `a + 0`!
            b.lams(
                &[nc, nc],
                b.apps(nrec1, &[nat_mot, zc, b.lams(&[nc, nc], s.b3), s.b0]),
            )
        }
        NatOpMut::AddWrongType => b.lam(nc, bfc),
        _ => add_canon,
    };
    let add_ty = if m == NatOpMut::AddWrongType {
        b.forall(nc, bc)
    } else {
        nat_bin
    };
    if m == NatOpMut::AddOpaque {
        b.add_opaque(s.nat_add, &[], add_ty, add_val);
    } else {
        b.add_def(s.nat_add, &[], add_ty, add_val, "\"abbrev\"");
    }
    let add_c = b.cnst(s.nat_add, &[]);

    // Nat.sub
    let sub_canon = b.lams(
        &[nc, nc],
        b.apps(
            nrec1,
            &[nat_mot, s.b1, b.lams(&[nc, nc], b.app(pred_c, s.b0)), s.b0],
        ),
    );
    let sub_val = match m {
        NatOpMut::SubConstZero => b.lams(&[nc, nc], zc),
        NatOpMut::SubAsAdd => b.lams(&[nc, nc], b.apps(add_c, &[s.b1, s.b0])),
        _ => sub_canon,
    };
    b.add_def(s.nat_sub, &[], nat_bin, sub_val, "\"abbrev\"");
    let sub_c = b.cnst(s.nat_sub, &[]);

    // Nat.mul
    let mul_canon = b.lams(
        &[nc, nc],
        b.apps(
            nrec1,
            &[
                nat_mot,
                zc,
                b.lams(&[nc, nc], b.apps(add_c, &[s.b0, s.b3])),
                s.b0,
            ],
        ),
    );
    let mul_val = match m {
        NatOpMut::MulConstOne => b.lams(&[nc, nc], one),
        NatOpMut::MulAsAdd => b.lams(&[nc, nc], b.apps(add_c, &[s.b1, s.b0])),
        _ => mul_canon,
    };
    b.add_def(s.nat_mul, &[], nat_bin, mul_val, "\"abbrev\"");
    let mul_c = b.cnst(s.nat_mul, &[]);

    // Nat.pow (`pow a 0 = 1`, `pow a (succ k) = mul (pow a k) a`)
    let pow_canon = b.lams(
        &[nc, nc],
        b.apps(
            nrec1,
            &[
                nat_mot,
                one,
                b.lams(&[nc, nc], b.apps(mul_c, &[s.b0, s.b3])),
                s.b0,
            ],
        ),
    );
    let pow_val = if m == NatOpMut::PowConstZero {
        b.lams(&[nc, nc], zc)
    } else {
        pow_canon
    };
    b.add_def(s.nat_pow, &[], nat_bin, pow_val, "\"abbrev\"");

    // Nat.beq
    let beq_zero = b.lam(
        nc,
        b.apps(nrec1, &[bool_mot, btc, b.lams(&[nc, bc], bfc), s.b0]),
    );
    let beq_step = b.lams(
        &[nc, nat_to_bool, nc],
        b.apps(
            nrec1,
            &[bool_mot, bfc, b.lams(&[nc, bc], b.app(s.b3, s.b1)), s.b0],
        ),
    );
    let beq_canon = b.lams(
        &[nc, nc],
        b.apps(
            nrec1,
            &[b.lam(nc, nat_to_bool), beq_zero, beq_step, s.b1, s.b0],
        ),
    );
    let flip_bool = |expr: u32| b.apps(brec1, &[b.lam(bc, bc), btc, bfc, expr]);
    let beq_ty = if m == NatOpMut::BeqWrongType {
        nat_bin
    } else {
        nat_cmp
    };
    let beq_val = match m {
        NatOpMut::BeqAlwaysTrue => b.lams(&[nc, nc], btc),
        NatOpMut::BeqFlipped => b.lams(
            &[nc, nc],
            flip_bool(b.apps(
                nrec1,
                &[b.lam(nc, nat_to_bool), beq_zero, beq_step, s.b1, s.b0],
            )),
        ),
        NatOpMut::BeqWrongType => b.lams(&[nc, nc], zc),
        _ => beq_canon,
    };
    b.add_def(s.nat_beq, &[], beq_ty, beq_val, "\"abbrev\"");

    // Nat.ble
    let ble_step = b.lams(
        &[nc, nat_to_bool, nc],
        b.apps(
            nrec1,
            &[bool_mot, bfc, b.lams(&[nc, bc], b.app(s.b3, s.b1)), s.b0],
        ),
    );
    let ble_body = b.apps(
        nrec1,
        &[b.lam(nc, nat_to_bool), b.lam(nc, btc), ble_step, s.b1, s.b0],
    );
    let ble_val = match m {
        NatOpMut::BleAlwaysTrue => b.lams(&[nc, nc], btc),
        NatOpMut::BleFlipped => b.lams(&[nc, nc], flip_bool(ble_body)),
        _ => b.lams(&[nc, nc], ble_body),
    };
    b.add_def(s.nat_ble, &[], nat_cmp, ble_val, "\"abbrev\"");
    let ble_c = b.cnst(s.nat_ble, &[]);

    // Nat.mod (wrap fuel `succ a` in stuck `Bool.rec` so `prim_cert` Path B sees `Nat.rec` head)
    let mod_step = b.lams(&[nc, nat_un, nc], {
        let sbp = b.app(sc, s.b4);
        let cond = b.apps(ble_c, &[sbp, s.b0]);
        let rc = b.app(s.b1, b.apps(sub_c, &[s.b0, sbp]));
        b.apps(brec1, &[b.lam(bc, nc), s.b0, rc, cond])
    });
    let stuck_succ_a_at_3 = b.apps(
        brec1,
        &[
            b.lam(bc, nc),
            b.app(sc, s.b3),
            b.app(sc, s.b3),
            b.apps(ble_c, &[s.b3, zc]),
        ],
    );
    let mod_canon = b.lams(
        &[nc, nc],
        b.apps(
            nrec1,
            &[
                nat_mot,
                s.b1,
                b.lams(
                    &[nc, nc],
                    b.apps(
                        nrec1,
                        &[
                            b.lam(nc, nat_un),
                            b.lam(nc, s.b0),
                            mod_step,
                            stuck_succ_a_at_3,
                            s.b3,
                        ],
                    ),
                ),
                s.b0,
            ],
        ),
    );

    // Nat.div (same canonical `Nat.rec` fuel recurrence certified by `prim_cert`)
    let div_step = b.lams(&[nc, nat_un, nc], {
        let sbp = b.app(sc, s.b4);
        let cond = b.apps(ble_c, &[sbp, s.b0]);
        let rc = b.app(sc, b.app(s.b1, b.apps(sub_c, &[s.b0, sbp])));
        b.apps(brec1, &[b.lam(bc, nc), zc, rc, cond])
    });
    let div_canon = b.lams(
        &[nc, nc],
        b.apps(
            nrec1,
            &[
                nat_mot,
                zc,
                b.lams(
                    &[nc, nc],
                    b.apps(
                        nrec1,
                        &[
                            b.lam(nc, nat_un),
                            b.lam(nc, zc),
                            div_step,
                            stuck_succ_a_at_3,
                            s.b3,
                        ],
                    ),
                ),
                s.b0,
            ],
        ),
    );

    let mod_val = match m {
        NatOpMut::ModConstZero => b.lams(&[nc, nc], zc),
        NatOpMut::ModAsDiv => div_canon,
        _ => mod_canon,
    };
    b.add_def(s.nat_mod, &[], nat_bin, mod_val, "\"abbrev\"");
    let mod_c = b.cnst(s.nat_mod, &[]);

    let div_val = match m {
        NatOpMut::DivConstZero => b.lams(&[nc, nc], zc),
        NatOpMut::DivAsMod => b.lams(&[nc, nc], b.apps(mod_c, &[s.b1, s.b0])),
        _ => div_canon,
    };
    b.add_def(s.nat_div, &[], nat_bin, div_val, "\"abbrev\"");

    // Nat.gcd: canonical Lean 4 `gcd 0 b = b`, `gcd (succ a) b = gcd (b % succ a) (succ a)`
    // using `WellFounded.Nat.fix` proof-passing `Nat.rec` fuel `succ a` so `prim_cert` certifies it.
    let trc = b.cnst(s.true_n, &[]);
    let tric = b.cnst(s.true_intro, &[]);
    let gcd_fun_ty = b.pis(&[nc, trc, nc], nc);
    let gcd_zero = b.lams(&[nc, trc, nc], s.b0);
    let gcd_step = b.lams(&[nc, gcd_fun_ty, nc, trc, nc], {
        // Binders: `fuel'=b4, ih=b3, x=b2, _hq=b1, y=b0`
        let inner_succ = b.lams(
            &[nc, nc],
            // `x'=b1, _ih_x=b0, y=b2, _hq=b3, x=b4, ih=b5`
            b.apps(
                s.b5,
                &[
                    b.apps(mod_c, &[s.b2, b.app(sc, s.b1)]),
                    tric,
                    b.app(sc, s.b1),
                ],
            ),
        );
        b.apps(nrec1, &[nat_mot, s.b0, inner_succ, s.b2])
    });
    let stuck_succ_a_at_1 = b.apps(
        brec1,
        &[
            b.lam(bc, nc),
            b.app(sc, s.b1),
            b.app(sc, s.b1),
            b.apps(ble_c, &[s.b1, zc]),
        ],
    );
    let gcd_canon = b.lams(
        &[nc, nc],
        b.apps(
            nrec1,
            &[
                b.lam(nc, gcd_fun_ty),
                gcd_zero,
                gcd_step,
                stuck_succ_a_at_1,
                s.b1,
                tric,
                s.b0,
            ],
        ),
    );
    let gcd_val = if m == NatOpMut::GcdConstOne {
        b.lams(&[nc, nc], one)
    } else {
        gcd_canon
    };
    b.add_def(s.nat_gcd, &[], nat_bin, gcd_val, "\"abbrev\"");
}

fn emit_decidable_and_ite(b: &NdjsonEmitter, s: &ScopeHandles, m: StdlibMut) {
    let fc = b.cnst(s.false_n, &[]);
    let dec_c = b.cnst(s.dec, &[]);
    let is_f_c = b.cnst(s.dec_is_false, &[]);
    let is_t_c = b.cnst(s.dec_is_true, &[]);
    let dec_rec = b.name(&["Decidable", "rec"]);

    let dec_sort = if m == StdlibMut::DecidableProp {
        s.prop
    } else {
        s.type0
    };
    let elim_sort = if m == StdlibMut::DecidableProp {
        s.prop
    } else {
        s.su
    };
    let rec_lp = if m == StdlibMut::DecidableProp {
        vec![]
    } else {
        vec![s.u]
    };

    let (c0, c1, ty0, ty1) = if m == StdlibMut::DecidableSwapped {
        (
            s.dec_is_true,
            s.dec_is_false,
            b.pis(&[s.prop, s.b0], b.app(dec_c, s.b1)),
            b.pis(&[s.prop, b.forall(s.b0, fc)], b.app(dec_c, s.b1)),
        )
    } else {
        (
            s.dec_is_false,
            s.dec_is_true,
            b.pis(&[s.prop, b.forall(s.b0, fc)], b.app(dec_c, s.b1)),
            b.pis(&[s.prop, s.b0], b.app(dec_c, s.b1)),
        )
    };
    let mot = b.forall(b.app(dec_c, s.b0), elim_sort);
    let (m0, m1, rhs0, rhs1) = if m == StdlibMut::DecidableSwapped {
        let m_t = b.forall(s.b1, b.app(s.b1, b.apps(is_t_c, &[s.b2, s.b0])));
        let m_f = b.forall(
            b.forall(s.b2, fc),
            b.app(s.b2, b.apps(is_f_c, &[s.b3, s.b0])),
        );
        let r_t = b.lams(&[s.prop, mot, m_t, m_f, s.b3], b.app(s.b2, s.b0));
        let r_f = b.lams(
            &[s.prop, mot, m_t, m_f, b.forall(s.b3, fc)],
            b.app(s.b1, s.b0),
        );
        (m_t, m_f, r_t, r_f)
    } else {
        let m_f = b.forall(
            b.forall(s.b1, fc),
            b.app(s.b1, b.apps(is_f_c, &[s.b2, s.b0])),
        );
        let m_t = b.forall(s.b2, b.app(s.b2, b.apps(is_t_c, &[s.b3, s.b0])));
        let r_f = b.lams(
            &[s.prop, mot, m_f, m_t, b.forall(s.b3, fc)],
            b.app(s.b2, s.b0),
        );
        let r_t = b.lams(&[s.prop, mot, m_f, m_t, s.b3], b.app(s.b1, s.b0));
        (m_f, m_t, r_f, r_t)
    };
    let rec_ty = b.pis(
        &[s.prop, mot, m0, m1, b.app(dec_c, s.b3)],
        b.app(s.b3, s.b0),
    );
    let rules = if b.v320() && m == StdlibMut::DecidableProp {
        vec![]
    } else {
        vec![
            RecRuleSpec {
                ctor: c0,
                nfields: 1,
                rhs: rhs0,
            },
            RecRuleSpec {
                ctor: c1,
                nfields: 1,
                rhs: rhs1,
            },
        ]
    };
    b.add_inductive(
        &[IndTypeSpec {
            name: s.dec,
            lparams: vec![],
            ty: b.forall(s.prop, dec_sort),
            num_params: 1,
            num_indices: 0,
            all: vec![s.dec],
            ctors: vec![c0, c1],
            num_nested: 0,
            flags: IndFlags {
                has_large_elim: m != StdlibMut::DecidableProp,
                ..Default::default()
            },
        }],
        &[
            CtorSpec {
                name: c0,
                lparams: vec![],
                ty: ty0,
                induct: s.dec,
                cidx: 0,
                num_params: 1,
                num_fields: 1,
            },
            CtorSpec {
                name: c1,
                lparams: vec![],
                ty: ty1,
                induct: s.dec,
                cidx: 1,
                num_params: 1,
                num_fields: 1,
            },
        ],
        &[RecSpec {
            name: dec_rec,
            lparams: rec_lp,
            ty: rec_ty,
            all: vec![s.dec],
            num_params: 1,
            num_indices: 0,
            num_motives: 1,
            num_minors: 2,
            rules,
            k: false,
        }],
    );

    // `ite.{u} : (α : Sort u) -> (c : Prop) -> Decidable c -> α -> α -> α`
    let ite_ty = if m == StdlibMut::IteWrongType {
        b.forall(s.su, s.su)
    } else {
        b.pis(&[s.su, s.prop, b.app(dec_c, s.b0), s.b2, s.b3], s.b4)
    };
    let drec_u = b.cnst(dec_rec, &[s.lu]);
    let ite_doms = [s.su, s.prop, b.app(dec_c, s.b0), s.b2, s.b3];
    let ite_val = match m {
        StdlibMut::IteWrongType => b.lam(s.su, s.b0),
        StdlibMut::IteAlwaysThen => b.lams(&ite_doms, s.b1),
        StdlibMut::IteAlwaysElse => b.lams(&ite_doms, s.b0),
        StdlibMut::IteSwapped => {
            let imot = b.lam(b.app(dec_c, s.b3), s.b5);
            let mf = b.lam(b.forall(s.b3, fc), s.b2); // returns then-branch on isFalse!
            let mt = b.lam(s.b3, s.b1); // returns else-branch on isTrue!
            b.lams(&ite_doms, b.apps(drec_u, &[s.b3, imot, mf, mt, s.b2]))
        }
        _ => {
            let imot = b.lam(b.app(dec_c, s.b3), s.b5);
            let mf = b.lam(b.forall(s.b3, fc), s.b1);
            let mt = b.lam(s.b3, s.b2);
            b.lams(&ite_doms, b.apps(drec_u, &[s.b3, imot, mf, mt, s.b2]))
        }
    };
    b.add_def(s.ite, &[s.u], ite_ty, ite_val, "\"abbrev\"");
}

fn emit_option(b: &NdjsonEmitter, s: &ScopeHandles) {
    let opt_rec = b.name(&["Option", "rec"]);
    let opt_c = b.cnst(s.opt, &[s.lu]);
    let none_c = b.cnst(s.opt_none, &[s.lu]);
    let some_c = b.cnst(s.opt_some, &[s.lu]);
    let opt_a = b.app(opt_c, s.b0);
    let mot = b.forall(opt_a, s.sv);
    let m_none = b.app(s.b0, b.app(none_c, s.b1));
    let m_some = b.forall(s.b2, b.app(s.b2, b.apps(some_c, &[s.b3, s.b0])));
    let rec_ty = b.pis(
        &[s.type_u, mot, m_none, m_some, b.app(opt_c, s.b3)],
        b.app(s.b3, s.b0),
    );
    let rhs_none = b.lams(&[s.type_u, mot, m_none, m_some], s.b1);
    let rhs_some = b.lams(&[s.type_u, mot, m_none, m_some, s.b3], b.app(s.b1, s.b0));
    b.add_inductive(
        &[IndTypeSpec {
            name: s.opt,
            lparams: vec![s.u],
            ty: b.forall(s.type_u, s.type_u),
            num_params: 1,
            num_indices: 0,
            all: vec![s.opt],
            ctors: vec![s.opt_none, s.opt_some],
            num_nested: 0,
            flags: IndFlags {
                has_large_elim: true,
                ..Default::default()
            },
        }],
        &[
            CtorSpec {
                name: s.opt_none,
                lparams: vec![s.u],
                ty: b.forall(s.type_u, opt_a),
                induct: s.opt,
                cidx: 0,
                num_params: 1,
                num_fields: 0,
            },
            CtorSpec {
                name: s.opt_some,
                lparams: vec![s.u],
                ty: b.pis(&[s.type_u, s.b0], b.app(opt_c, s.b1)),
                induct: s.opt,
                cidx: 1,
                num_params: 1,
                num_fields: 1,
            },
        ],
        &[RecSpec {
            name: opt_rec,
            lparams: vec![s.v, s.u],
            ty: rec_ty,
            all: vec![s.opt],
            num_params: 1,
            num_indices: 0,
            num_motives: 1,
            num_minors: 2,
            rules: vec![
                RecRuleSpec {
                    ctor: s.opt_none,
                    nfields: 0,
                    rhs: rhs_none,
                },
                RecRuleSpec {
                    ctor: s.opt_some,
                    nfields: 1,
                    rhs: rhs_some,
                },
            ],
            k: false,
        }],
    );
}

fn emit_list(b: &NdjsonEmitter, s: &ScopeHandles, m: ListMut) {
    let list_c = b.cnst(s.list, &[s.lu]);
    let nil_c = b.cnst(s.list_nil, &[s.lu]);
    let cons_c = b.cnst(s.list_cons, &[s.lu]);
    let list_rec_c = if m == ListMut::PropSort {
        b.cnst(s.list_rec, &[s.lu])
    } else {
        b.cnst(s.list_rec, &[s.lv, s.lu])
    };
    let list_sort = if m == ListMut::PropSort {
        s.prop
    } else {
        s.type_u
    };
    let elim_sort = if m == ListMut::PropSort { s.prop } else { s.sv };
    let rec_lp = if m == ListMut::PropSort {
        vec![s.u]
    } else {
        vec![s.v, s.u]
    };

    let list_a = b.app(list_c, s.b0);
    let list_a1 = b.app(list_c, s.b1);
    let list_a2 = b.app(list_c, s.b2);
    let list_a3 = b.app(list_c, s.b3);
    let mot = b.forall(list_a, elim_sort);

    match m {
        ListMut::SwappedConsFields => {
            // Exact `#366` bug class: `List.cons : (α : Type u) -> List α -> α -> List α`!
            let m_nil = b.app(s.b0, b.app(nil_c, s.b1));
            let m_cons = b.pis(
                &[list_a2, s.b3, b.app(s.b2, s.b1)],
                b.app(s.b4, b.apps(cons_c, &[s.b5, s.b2, s.b1])),
            );
            let rec_ty = b.pis(&[s.type_u, mot, m_nil, m_cons, list_a3], b.app(s.b3, s.b0));
            let rhs_nil = b.lams(&[s.type_u, mot, m_nil, m_cons], s.b1);
            let rhs_cons = b.lams(
                &[s.type_u, mot, m_nil, m_cons, b.app(list_c, s.b3), s.b4],
                b.apps(
                    s.b2,
                    &[
                        s.b1,
                        s.b0,
                        b.apps(list_rec_c, &[s.b5, s.b4, s.b3, s.b2, s.b1]),
                    ],
                ),
            );
            b.add_inductive(
                &[IndTypeSpec {
                    name: s.list,
                    lparams: vec![s.u],
                    ty: b.forall(s.type_u, list_sort),
                    num_params: 1,
                    num_indices: 0,
                    all: vec![s.list],
                    ctors: vec![s.list_nil, s.list_cons],
                    num_nested: 0,
                    flags: IndFlags {
                        is_rec: true,
                        has_large_elim: true,
                        ..Default::default()
                    },
                }],
                &[
                    CtorSpec {
                        name: s.list_nil,
                        lparams: vec![s.u],
                        ty: b.forall(s.type_u, list_a),
                        induct: s.list,
                        cidx: 0,
                        num_params: 1,
                        num_fields: 0,
                    },
                    CtorSpec {
                        name: s.list_cons,
                        lparams: vec![s.u],
                        ty: b.pis(&[s.type_u, list_a, s.b1], list_a2),
                        induct: s.list,
                        cidx: 1,
                        num_params: 1,
                        num_fields: 2,
                    },
                ],
                &[RecSpec {
                    name: s.list_rec,
                    lparams: rec_lp,
                    ty: rec_ty,
                    all: vec![s.list],
                    num_params: 1,
                    num_indices: 0,
                    num_motives: 1,
                    num_minors: 2,
                    rules: vec![
                        RecRuleSpec {
                            ctor: s.list_nil,
                            nfields: 0,
                            rhs: rhs_nil,
                        },
                        RecRuleSpec {
                            ctor: s.list_cons,
                            nfields: 2,
                            rhs: rhs_cons,
                        },
                    ],
                    k: false,
                }],
            );
        }
        ListMut::SwappedCtors => {
            let m_cons = b.pis(
                &[s.b1, list_a2, b.app(s.b2, s.b0)],
                b.app(s.b3, b.apps(cons_c, &[s.b4, s.b2, s.b1])),
            );
            let m_nil = b.app(s.b1, b.app(nil_c, s.b2));
            let rec_ty = b.pis(&[s.type_u, mot, m_cons, m_nil, list_a3], b.app(s.b3, s.b0));
            let rhs_cons = b.lams(
                &[s.type_u, mot, m_cons, m_nil, s.b3, b.app(list_c, s.b4)],
                b.apps(
                    s.b3,
                    &[
                        s.b1,
                        s.b0,
                        b.apps(list_rec_c, &[s.b5, s.b4, s.b3, s.b2, s.b0]),
                    ],
                ),
            );
            let rhs_nil = b.lams(&[s.type_u, mot, m_cons, m_nil], s.b0);
            b.add_inductive(
                &[IndTypeSpec {
                    name: s.list,
                    lparams: vec![s.u],
                    ty: b.forall(s.type_u, list_sort),
                    num_params: 1,
                    num_indices: 0,
                    all: vec![s.list],
                    ctors: vec![s.list_cons, s.list_nil],
                    num_nested: 0,
                    flags: IndFlags {
                        is_rec: true,
                        has_large_elim: true,
                        ..Default::default()
                    },
                }],
                &[
                    CtorSpec {
                        name: s.list_cons,
                        lparams: vec![s.u],
                        ty: b.pis(&[s.type_u, s.b0, list_a1], list_a2),
                        induct: s.list,
                        cidx: 0,
                        num_params: 1,
                        num_fields: 2,
                    },
                    CtorSpec {
                        name: s.list_nil,
                        lparams: vec![s.u],
                        ty: b.forall(s.type_u, list_a),
                        induct: s.list,
                        cidx: 1,
                        num_params: 1,
                        num_fields: 0,
                    },
                ],
                &[RecSpec {
                    name: s.list_rec,
                    lparams: rec_lp,
                    ty: rec_ty,
                    all: vec![s.list],
                    num_params: 1,
                    num_indices: 0,
                    num_motives: 1,
                    num_minors: 2,
                    rules: vec![
                        RecRuleSpec {
                            ctor: s.list_cons,
                            nfields: 2,
                            rhs: rhs_cons,
                        },
                        RecRuleSpec {
                            ctor: s.list_nil,
                            nfields: 0,
                            rhs: rhs_nil,
                        },
                    ],
                    k: false,
                }],
            );
        }
        ListMut::NilWithField => {
            let nc = b.cnst(s.nat, &[]);
            let m_nil = b.forall(nc, b.app(s.b1, b.apps(nil_c, &[s.b2, s.b0])));
            let m_cons = b.pis(
                &[s.b2, list_a3, b.app(s.b3, s.b0)],
                b.app(s.b4, b.apps(cons_c, &[s.b5, s.b2, s.b1])),
            );
            let rec_ty = b.pis(&[s.type_u, mot, m_nil, m_cons, list_a3], b.app(s.b3, s.b0));
            let rhs_nil = b.lams(&[s.type_u, mot, m_nil, m_cons, nc], b.app(s.b2, s.b0));
            let rhs_cons = b.lams(
                &[s.type_u, mot, m_nil, m_cons, s.b3, b.app(list_c, s.b4)],
                b.apps(
                    s.b2,
                    &[
                        s.b1,
                        s.b0,
                        b.apps(list_rec_c, &[s.b5, s.b4, s.b3, s.b2, s.b0]),
                    ],
                ),
            );
            b.add_inductive(
                &[IndTypeSpec {
                    name: s.list,
                    lparams: vec![s.u],
                    ty: b.forall(s.type_u, list_sort),
                    num_params: 1,
                    num_indices: 0,
                    all: vec![s.list],
                    ctors: vec![s.list_nil, s.list_cons],
                    num_nested: 0,
                    flags: IndFlags {
                        is_rec: true,
                        has_large_elim: true,
                        ..Default::default()
                    },
                }],
                &[
                    CtorSpec {
                        name: s.list_nil,
                        lparams: vec![s.u],
                        ty: b.pis(&[s.type_u, nc], list_a1),
                        induct: s.list,
                        cidx: 0,
                        num_params: 1,
                        num_fields: 1,
                    },
                    CtorSpec {
                        name: s.list_cons,
                        lparams: vec![s.u],
                        ty: b.pis(&[s.type_u, s.b0, list_a1], list_a2),
                        induct: s.list,
                        cidx: 1,
                        num_params: 1,
                        num_fields: 2,
                    },
                ],
                &[RecSpec {
                    name: s.list_rec,
                    lparams: rec_lp,
                    ty: rec_ty,
                    all: vec![s.list],
                    num_params: 1,
                    num_indices: 0,
                    num_motives: 1,
                    num_minors: 2,
                    rules: vec![
                        RecRuleSpec {
                            ctor: s.list_nil,
                            nfields: 1,
                            rhs: rhs_nil,
                        },
                        RecRuleSpec {
                            ctor: s.list_cons,
                            nfields: 2,
                            rhs: rhs_cons,
                        },
                    ],
                    k: false,
                }],
            );
        }
        _ => {
            let m_nil = b.app(s.b0, b.app(nil_c, s.b1));
            let m_cons = b.pis(
                &[s.b2, list_a3, b.app(s.b3, s.b0)],
                b.app(s.b4, b.apps(cons_c, &[s.b5, s.b2, s.b1])),
            );
            let rec_ty = b.pis(&[s.type_u, mot, m_nil, m_cons, list_a3], b.app(s.b3, s.b0));
            let rhs_nil = b.lams(&[s.type_u, mot, m_nil, m_cons], s.b1);
            let rhs_cons = if m == ListMut::ForgedRecRhs {
                b.lams(
                    &[s.type_u, mot, m_nil, m_cons, s.b3, b.app(list_c, s.b4)],
                    s.b3,
                )
            } else {
                b.lams(
                    &[s.type_u, mot, m_nil, m_cons, s.b3, b.app(list_c, s.b4)],
                    b.apps(
                        s.b2,
                        &[
                            s.b1,
                            s.b0,
                            b.apps(list_rec_c, &[s.b5, s.b4, s.b3, s.b2, s.b0]),
                        ],
                    ),
                )
            };
            let rules = if b.v320() && m == ListMut::PropSort {
                vec![]
            } else {
                vec![
                    RecRuleSpec {
                        ctor: s.list_nil,
                        nfields: 0,
                        rhs: rhs_nil,
                    },
                    RecRuleSpec {
                        ctor: s.list_cons,
                        nfields: 2,
                        rhs: rhs_cons,
                    },
                ]
            };
            b.add_inductive(
                &[IndTypeSpec {
                    name: s.list,
                    lparams: vec![s.u],
                    ty: b.forall(s.type_u, list_sort),
                    num_params: 1,
                    num_indices: 0,
                    all: vec![s.list],
                    ctors: vec![s.list_nil, s.list_cons],
                    num_nested: 0,
                    flags: IndFlags {
                        is_rec: true,
                        has_large_elim: m != ListMut::PropSort,
                        ..Default::default()
                    },
                }],
                &[
                    CtorSpec {
                        name: s.list_nil,
                        lparams: vec![s.u],
                        ty: b.forall(s.type_u, list_a),
                        induct: s.list,
                        cidx: 0,
                        num_params: 1,
                        num_fields: 0,
                    },
                    CtorSpec {
                        name: s.list_cons,
                        lparams: vec![s.u],
                        ty: b.pis(&[s.type_u, s.b0, list_a1], list_a2),
                        induct: s.list,
                        cidx: 1,
                        num_params: 1,
                        num_fields: 2,
                    },
                ],
                &[RecSpec {
                    name: s.list_rec,
                    lparams: rec_lp,
                    ty: rec_ty,
                    all: vec![s.list],
                    num_params: 1,
                    num_indices: 0,
                    num_motives: 1,
                    num_minors: 2,
                    rules,
                    k: false,
                }],
            );
        }
    }
}

fn emit_array(b: &NdjsonEmitter, s: &ScopeHandles, m: ArrayMut) {
    let arr_rec = b.name(&["Array", "rec"]);
    let arr_c = b.cnst(s.array, &[s.lu]);
    let mk_c = b.cnst(s.array_mk, &[s.lu]);
    let list_c = b.cnst(s.list, &[s.lu]);
    let nc = b.cnst(s.nat, &[]);
    let arr_sort = if m == ArrayMut::PropSort {
        s.prop
    } else {
        s.type_u
    };
    let elim_sort = if m == ArrayMut::PropSort {
        s.prop
    } else {
        s.sv
    };
    let rec_lp = if m == ArrayMut::PropSort {
        vec![s.u]
    } else {
        vec![s.v, s.u]
    };
    let field_d0 = if m == ArrayMut::WrongCtorFieldNat {
        nc
    } else {
        b.app(list_c, s.b0)
    };
    let field_d1 = if m == ArrayMut::WrongCtorFieldNat {
        nc
    } else {
        b.app(list_c, s.b1)
    };
    let field_d2 = if m == ArrayMut::WrongCtorFieldNat {
        nc
    } else {
        b.app(list_c, s.b2)
    };
    let mot = b.forall(b.app(arr_c, s.b0), elim_sort);
    let has_eta = m != ArrayMut::DisableEtaFlag && m != ArrayMut::TwoCtors;

    if m == ArrayMut::TwoCtors {
        let mk2 = b.name(&["Array", "mk2"]);
        let mk2_c = b.cnst(mk2, &[s.lu]);
        let min1 = b.forall(field_d1, b.app(s.b1, b.apps(mk_c, &[s.b2, s.b0])));
        let min2 = b.forall(field_d2, b.app(s.b2, b.apps(mk2_c, &[s.b3, s.b0])));
        let rec_ty = b.pis(
            &[s.type_u, mot, min1, min2, b.app(arr_c, s.b3)],
            b.app(s.b3, s.b0),
        );
        let rhs1 = b.lams(
            &[s.type_u, mot, min1, min2, b.app(list_c, s.b3)],
            b.app(s.b2, s.b0),
        );
        let rhs2 = b.lams(
            &[s.type_u, mot, min1, min2, b.app(list_c, s.b3)],
            b.app(s.b1, s.b0),
        );
        b.add_inductive(
            &[IndTypeSpec {
                name: s.array,
                lparams: vec![s.u],
                ty: b.forall(s.type_u, arr_sort),
                num_params: 1,
                num_indices: 0,
                all: vec![s.array],
                ctors: vec![s.array_mk, mk2],
                num_nested: 0,
                flags: IndFlags {
                    has_large_elim: true,
                    ..Default::default()
                },
            }],
            &[
                CtorSpec {
                    name: s.array_mk,
                    lparams: vec![s.u],
                    ty: b.pis(&[s.type_u, field_d0], b.app(arr_c, s.b1)),
                    induct: s.array,
                    cidx: 0,
                    num_params: 1,
                    num_fields: 1,
                },
                CtorSpec {
                    name: mk2,
                    lparams: vec![s.u],
                    ty: b.pis(&[s.type_u, field_d0], b.app(arr_c, s.b1)),
                    induct: s.array,
                    cidx: 1,
                    num_params: 1,
                    num_fields: 1,
                },
            ],
            &[RecSpec {
                name: arr_rec,
                lparams: rec_lp,
                ty: rec_ty,
                all: vec![s.array],
                num_params: 1,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                rules: vec![
                    RecRuleSpec {
                        ctor: s.array_mk,
                        nfields: 1,
                        rhs: rhs1,
                    },
                    RecRuleSpec {
                        ctor: mk2,
                        nfields: 1,
                        rhs: rhs2,
                    },
                ],
                k: false,
            }],
        );
    } else {
        let min = b.forall(field_d1, b.app(s.b1, b.apps(mk_c, &[s.b2, s.b0])));
        let rec_ty = b.pis(&[s.type_u, mot, min, b.app(arr_c, s.b2)], b.app(s.b2, s.b0));
        let rhs = b.lams(&[s.type_u, mot, min, field_d2], b.app(s.b1, s.b0));
        let rules = if b.v320() && m == ArrayMut::PropSort {
            vec![]
        } else {
            vec![RecRuleSpec {
                ctor: s.array_mk,
                nfields: 1,
                rhs,
            }]
        };
        b.add_inductive(
            &[IndTypeSpec {
                name: s.array,
                lparams: vec![s.u],
                ty: b.forall(s.type_u, arr_sort),
                num_params: 1,
                num_indices: 0,
                all: vec![s.array],
                ctors: vec![s.array_mk],
                num_nested: 0,
                flags: IndFlags {
                    has_projections: m != ArrayMut::PropSort,
                    has_eta: has_eta && m != ArrayMut::PropSort,
                    has_large_elim: m != ArrayMut::PropSort,
                    ..Default::default()
                },
            }],
            &[CtorSpec {
                name: s.array_mk,
                lparams: vec![s.u],
                ty: b.pis(&[s.type_u, field_d0], b.app(arr_c, s.b1)),
                induct: s.array,
                cidx: 0,
                num_params: 1,
                num_fields: 1,
            }],
            &[RecSpec {
                name: arr_rec,
                lparams: rec_lp,
                ty: rec_ty,
                all: vec![s.array],
                num_params: 1,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules,
                k: false,
            }],
        );
    }
}

fn emit_fin_bitvec_uint8(
    b: &NdjsonEmitter,
    s: &mut ScopeHandles,
    fin_style: FinStyle,
    m: UInt8Mut,
) {
    let nc = b.cnst(s.nat, &[]);
    let trc = b.cnst(s.true_n, &[]);
    let tric = b.cnst(s.true_intro, &[]);
    let fc = b.cnst(s.false_n, &[]);
    let nrec1 = b.cnst(s.nat_rec, &[s.l1]);
    let mod_c = b.cnst(s.nat_mod, &[]);
    let zc = b.cnst(s.zero, &[]);

    // Optional `ltProp (n v : Nat) : Prop` for strict `List.get` Fin proof obligations
    let lt_prop_opt = if fin_style == FinStyle::ListGetStrict {
        let lp_n = b.name(&["ltProp"]);
        let nat_to_prop = b.forall(nc, s.prop);
        let lp_step = b.lams(
            &[nc, nat_to_prop, nc],
            b.apps(
                nrec1,
                &[
                    b.lam(nc, s.prop),
                    trc,
                    b.lams(&[nc, s.prop], b.app(s.b3, s.b1)),
                    s.b0,
                ],
            ),
        );
        b.add_def(
            lp_n,
            &[],
            b.pis(&[nc, nc], s.prop),
            b.lams(
                &[nc, nc],
                b.apps(
                    nrec1,
                    &[b.lam(nc, nat_to_prop), b.lam(nc, fc), lp_step, s.b1, s.b0],
                ),
            ),
            "\"abbrev\"",
        );
        Some(lp_n)
    } else {
        None
    };

    // Fin
    let fin_rec = b.name(&["Fin", "rec"]);
    let fin_c = b.cnst(s.fin, &[]);
    let fin_mk_c = b.cnst(s.fin_mk, &[]);
    let is_lt_in_mk = match lt_prop_opt {
        Some(lp) => b.apps(b.cnst(lp, &[]), &[s.b1, s.b0]),
        None => trc,
    };
    let is_lt_in_min = match lt_prop_opt {
        Some(lp) => b.apps(b.cnst(lp, &[]), &[s.b2, s.b0]),
        None => trc,
    };
    let is_lt_in_rhs = match lt_prop_opt {
        Some(lp) => b.apps(b.cnst(lp, &[]), &[s.b3, s.b0]),
        None => trc,
    };
    let fin_mk_ty = b.pis(&[nc, nc, is_lt_in_mk], b.app(fin_c, s.b2));
    let fin_mot = b.forall(b.app(fin_c, s.b0), s.su);
    let fin_min = b.pis(
        &[nc, is_lt_in_min],
        b.app(s.b2, b.apps(fin_mk_c, &[s.b3, s.b1, s.b0])),
    );
    let fin_rec_ty = b.pis(
        &[nc, fin_mot, fin_min, b.app(fin_c, s.b2)],
        b.app(s.b2, s.b0),
    );
    let fin_rhs = b.lams(
        &[nc, fin_mot, fin_min, nc, is_lt_in_rhs],
        b.apps(s.b2, &[s.b1, s.b0]),
    );
    b.add_inductive(
        &[IndTypeSpec {
            name: s.fin,
            lparams: vec![],
            ty: b.forall(nc, s.type0),
            num_params: 1,
            num_indices: 0,
            all: vec![s.fin],
            ctors: vec![s.fin_mk],
            num_nested: 0,
            flags: IndFlags {
                has_projections: true,
                has_eta: true,
                has_large_elim: true,
                ..Default::default()
            },
        }],
        &[CtorSpec {
            name: s.fin_mk,
            lparams: vec![],
            ty: fin_mk_ty,
            induct: s.fin,
            cidx: 0,
            num_params: 1,
            num_fields: 2,
        }],
        &[RecSpec {
            name: fin_rec,
            lparams: vec![s.u],
            ty: fin_rec_ty,
            all: vec![s.fin],
            num_params: 1,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: vec![RecRuleSpec {
                ctor: s.fin_mk,
                nfields: 2,
                rhs: fin_rhs,
            }],
            k: false,
        }],
    );

    // BitVec (w : Nat) | ofFin (toFin : Fin 256) : BitVec w
    let bv_rec = b.name(&["BitVec", "rec"]);
    let bv_c = b.cnst(s.bv, &[]);
    let bv_of_fin_c = b.cnst(s.bv_of_fin, &[]);
    let n256 = b.nat_val("256");
    let n8 = b.nat_val("8");
    let fin256 = b.app(fin_c, n256);
    let bv_mot = b.forall(b.app(bv_c, s.b0), s.su);
    let bv_min = b.forall(fin256, b.app(s.b1, b.apps(bv_of_fin_c, &[s.b2, s.b0])));
    let bv_rec_ty = b.pis(&[nc, bv_mot, bv_min, b.app(bv_c, s.b2)], b.app(s.b2, s.b0));
    let bv_rhs = b.lams(&[nc, bv_mot, bv_min, fin256], b.app(s.b1, s.b0));
    b.add_inductive(
        &[IndTypeSpec {
            name: s.bv,
            lparams: vec![],
            ty: b.forall(nc, s.type0),
            num_params: 1,
            num_indices: 0,
            all: vec![s.bv],
            ctors: vec![s.bv_of_fin],
            num_nested: 0,
            flags: IndFlags {
                has_projections: true,
                has_eta: true,
                has_large_elim: true,
                ..Default::default()
            },
        }],
        &[CtorSpec {
            name: s.bv_of_fin,
            lparams: vec![],
            ty: b.pis(&[nc, fin256], b.app(bv_c, s.b1)),
            induct: s.bv,
            cidx: 0,
            num_params: 1,
            num_fields: 1,
        }],
        &[RecSpec {
            name: bv_rec,
            lparams: vec![s.u],
            ty: bv_rec_ty,
            all: vec![s.bv],
            num_params: 1,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: vec![RecRuleSpec {
                ctor: s.bv_of_fin,
                nfields: 1,
                rhs: bv_rhs,
            }],
            k: false,
        }],
    );

    // UInt8
    let u8_rec = b.name(&["UInt8", "rec"]);
    let u8c = b.cnst(s.uint8, &[]);
    let u8_of_bv_c = b.cnst(s.uint8_of_bv, &[]);
    let bv8 = b.app(bv_c, n8);
    if m == UInt8Mut::AsDefNat {
        b.add_def(s.uint8, &[], s.type0, nc, "\"abbrev\"");
    } else {
        let u8_sort = if m == UInt8Mut::PropSort {
            s.prop
        } else {
            s.type0
        };
        let elim_sort = if m == UInt8Mut::PropSort {
            s.prop
        } else {
            s.su
        };
        let rec_lp = if m == UInt8Mut::PropSort {
            vec![]
        } else {
            vec![s.u]
        };
        let field_ty = if m == UInt8Mut::WrongFieldNat {
            nc
        } else {
            bv8
        };
        let mot = b.forall(u8c, elim_sort);
        if m == UInt8Mut::TwoCtors {
            let c2 = b.name(&["UInt8", "extra"]);
            let c2_c = b.cnst(c2, &[]);
            let min1 = b.forall(field_ty, b.app(s.b1, b.app(u8_of_bv_c, s.b0)));
            let min2 = b.app(s.b1, c2_c);
            let rec_ty = b.pis(&[mot, min1, min2, u8c], b.app(s.b3, s.b0));
            let rhs1 = b.lams(&[mot, min1, min2, field_ty], b.app(s.b2, s.b0));
            let rhs2 = b.lams(&[mot, min1, min2], s.b0);
            b.add_inductive(
                &[IndTypeSpec {
                    name: s.uint8,
                    lparams: vec![],
                    ty: u8_sort,
                    num_params: 0,
                    num_indices: 0,
                    all: vec![s.uint8],
                    ctors: vec![s.uint8_of_bv, c2],
                    num_nested: 0,
                    flags: IndFlags {
                        has_large_elim: true,
                        ..Default::default()
                    },
                }],
                &[
                    CtorSpec {
                        name: s.uint8_of_bv,
                        lparams: vec![],
                        ty: b.forall(field_ty, u8c),
                        induct: s.uint8,
                        cidx: 0,
                        num_params: 0,
                        num_fields: 1,
                    },
                    CtorSpec {
                        name: c2,
                        lparams: vec![],
                        ty: u8c,
                        induct: s.uint8,
                        cidx: 1,
                        num_params: 0,
                        num_fields: 0,
                    },
                ],
                &[RecSpec {
                    name: u8_rec,
                    lparams: rec_lp,
                    ty: rec_ty,
                    all: vec![s.uint8],
                    num_params: 0,
                    num_indices: 0,
                    num_motives: 1,
                    num_minors: 2,
                    rules: vec![
                        RecRuleSpec {
                            ctor: s.uint8_of_bv,
                            nfields: 1,
                            rhs: rhs1,
                        },
                        RecRuleSpec {
                            ctor: c2,
                            nfields: 0,
                            rhs: rhs2,
                        },
                    ],
                    k: false,
                }],
            );
        } else {
            let min = b.forall(field_ty, b.app(s.b1, b.app(u8_of_bv_c, s.b0)));
            let rec_ty = b.pis(&[mot, min, u8c], b.app(s.b2, s.b0));
            let rhs = b.lams(&[mot, min, field_ty], b.app(s.b1, s.b0));
            let rules = if b.v320() && m == UInt8Mut::PropSort {
                vec![]
            } else {
                vec![RecRuleSpec {
                    ctor: s.uint8_of_bv,
                    nfields: 1,
                    rhs,
                }]
            };
            b.add_inductive(
                &[IndTypeSpec {
                    name: s.uint8,
                    lparams: vec![],
                    ty: u8_sort,
                    num_params: 0,
                    num_indices: 0,
                    all: vec![s.uint8],
                    ctors: vec![s.uint8_of_bv],
                    num_nested: 0,
                    flags: IndFlags {
                        has_projections: m != UInt8Mut::PropSort,
                        has_eta: m != UInt8Mut::PropSort,
                        has_large_elim: m != UInt8Mut::PropSort,
                        ..Default::default()
                    },
                }],
                &[CtorSpec {
                    name: s.uint8_of_bv,
                    lparams: vec![],
                    ty: b.forall(field_ty, u8c),
                    induct: s.uint8,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 1,
                }],
                &[RecSpec {
                    name: u8_rec,
                    lparams: rec_lp,
                    ty: rec_ty,
                    all: vec![s.uint8],
                    num_params: 0,
                    num_indices: 0,
                    num_motives: 1,
                    num_minors: 1,
                    rules,
                    k: false,
                }],
            );
        }
    }

    // Emit `UInt8.ofNat` now unless deferred after `ByteArray.getAsNat!`
    if fin_style == FinStyle::ByteArrayCompat && m != UInt8Mut::OfNatDeferredAfterGet {
        let u8_on = b.name(&["UInt8", "ofNat"]);
        emit_uint8_of_nat_def(b, s, u8_on, m, n8, n256, tric, mod_c, zc);
        s.uint8_of_nat = Some(u8_on);
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_uint8_of_nat_def(
    b: &NdjsonEmitter,
    s: &ScopeHandles,
    u8_on: u32,
    m: UInt8Mut,
    n8: u32,
    n256: u32,
    tric: u32,
    mod_c: u32,
    zc: u32,
) {
    let nc = b.cnst(s.nat, &[]);
    let u8c = b.cnst(s.uint8, &[]);
    let u8_of_bv_c = b.cnst(s.uint8_of_bv, &[]);
    let bv_of_fin_c = b.cnst(s.bv_of_fin, &[]);
    let fin_mk_c = b.cnst(s.fin_mk, &[]);
    match m {
        UInt8Mut::OfNatWrongType => {
            b.add_def(u8_on, &[], b.forall(nc, nc), b.lam(nc, s.b0), "\"abbrev\"");
        }
        UInt8Mut::AsDefNat | UInt8Mut::WrongFieldNat => {
            let body = if m == UInt8Mut::AsDefNat {
                b.lam(nc, b.apps(mod_c, &[s.b0, n256]))
            } else {
                b.lam(nc, b.app(u8_of_bv_c, b.apps(mod_c, &[s.b0, n256])))
            };
            b.add_def(u8_on, &[], b.forall(nc, u8c), body, "\"abbrev\"");
        }
        _ => {
            let arg = if m == UInt8Mut::OfNatForgedZero {
                zc
            } else {
                b.apps(mod_c, &[s.b0, n256])
            };
            let val = b.lam(
                nc,
                b.app(
                    u8_of_bv_c,
                    b.apps(bv_of_fin_c, &[n8, b.apps(fin_mk_c, &[n256, arg, tric])]),
                ),
            );
            b.add_def(u8_on, &[], b.forall(nc, u8c), val, "\"abbrev\"");
        }
    }
}

fn emit_list_stdlib_ops(
    b: &NdjsonEmitter,
    s: &mut ScopeHandles,
    fin_style: FinStyle,
    m: StdlibMut,
) {
    let nc = b.cnst(s.nat, &[]);
    let zc = b.cnst(s.zero, &[]);
    let sc = b.cnst(s.succ, &[]);
    let nrec_u1 = b.cnst(s.nat_rec, &[b.l_succ(s.lu)]);
    let list_c = b.cnst(s.list, &[s.lu]);
    let nil_c = b.cnst(s.list_nil, &[s.lu]);
    let lrec_1u = b.cnst(s.list_rec, &[s.l1, s.lu]);
    let lrec_u1u = b.cnst(s.list_rec, &[b.l_succ(s.lu), s.lu]);
    let opt_c = b.cnst(s.opt, &[s.lu]);
    let none_c = b.cnst(s.opt_none, &[s.lu]);
    let some_c = b.cnst(s.opt_some, &[s.lu]);

    // `List.length.{u} : (α : Type u) -> List α -> Nat`
    let len_ty = b.pis(&[s.type_u, b.app(list_c, s.b0)], nc);
    let len_canon = b.lams(
        &[s.type_u, b.app(list_c, s.b0)],
        b.apps(
            lrec_1u,
            &[
                s.b1,
                b.lam(b.app(list_c, s.b1), nc),
                zc,
                b.lams(&[s.b1, b.app(list_c, s.b2), nc], b.app(sc, s.b0)),
                s.b0,
            ],
        ),
    );
    let len_val = match m {
        StdlibMut::ListLenZero => b.lams(&[s.type_u, b.app(list_c, s.b0)], zc),
        StdlibMut::ListLenPlusOne => b.lams(
            &[s.type_u, b.app(list_c, s.b0)],
            b.apps(
                lrec_1u,
                &[
                    s.b1,
                    b.lam(b.app(list_c, s.b1), nc),
                    b.app(sc, zc),
                    b.lams(&[s.b1, b.app(list_c, s.b2), nc], b.app(sc, s.b0)),
                    s.b0,
                ],
            ),
        ),
        _ => len_canon,
    };
    if m == StdlibMut::ListLenOpaque {
        b.add_opaque(s.list_len, &[s.u], len_ty, len_val);
    } else {
        b.add_def(s.list_len, &[s.u], len_ty, len_val, "\"abbrev\"");
    }

    // `List.get?.{u} : (α : Type u) -> List α -> Nat -> Option α`
    let get_opt_ty = b.pis(&[s.type_u, b.app(list_c, s.b0), nc], b.app(opt_c, s.b2));
    let get_opt_val = if m == StdlibMut::ListGetOptAlwaysNone {
        b.lams(&[s.type_u, b.app(list_c, s.b0), nc], b.app(none_c, s.b2))
    } else {
        let b6 = b.bvar(6);
        let b7 = b.bvar(7);
        let mot = b.lam(b.app(list_c, s.b2), b.forall(nc, b.app(opt_c, s.b4)));
        let m_nil = b.lam(nc, b.app(none_c, s.b3));
        let n_mot = b.lam(nc, b.app(opt_c, b7));
        let n_zero = b.apps(some_c, &[b6, s.b3]);
        let n_succ = b.lams(&[nc, b.app(opt_c, b7)], b.app(s.b3, s.b1));
        let m_cons = b.lams(
            &[
                s.b2,
                b.app(list_c, s.b3),
                b.forall(nc, b.app(opt_c, s.b5)),
                nc,
            ],
            b.apps(nrec_u1, &[n_mot, n_zero, n_succ, s.b0]),
        );
        b.lams(
            &[s.type_u, b.app(list_c, s.b0), nc],
            b.apps(lrec_u1u, &[s.b2, mot, m_nil, m_cons, s.b1, s.b0]),
        )
    };
    b.add_def(
        s.list_get_opt,
        &[s.u],
        get_opt_ty,
        get_opt_val,
        "\"abbrev\"",
    );

    // `List.getLast.{u} : (α : Type u) -> (l : List α) -> (Eq (List α) l (List.nil α) -> False) -> α`
    let l_u1 = b.l_succ(s.lu);
    let eq_u1 = b.cnst(s.eq, &[l_u1]);
    let refl_u1 = b.cnst(s.refl, &[l_u1]);
    let eq_rec_0 = b.cnst(s.eq_rec, &[0, l_u1]);
    let false_rec_u1 = b.cnst(s.false_rec, &[l_u1]);
    let fc = b.cnst(s.false_n, &[]);
    let trc = b.cnst(s.true_n, &[]);
    let tric = b.cnst(s.true_intro, &[]);

    let ne_nil_at = |a_bv: u32, l_bv: u32| {
        b.forall(
            b.apps(eq_u1, &[b.app(list_c, a_bv), l_bv, b.app(nil_c, a_bv)]),
            fc,
        )
    };
    let get_last_ty = b.pis(
        &[s.type_u, b.app(list_c, s.b0), ne_nil_at(s.b1, s.b0)],
        s.b2,
    );
    // `mot = fun l => (l = nil -> False) -> α` (under outer `[α, l, h]`, `α = b2`)
    let gl_mot = b.lam(b.app(list_c, s.b2), b.forall(ne_nil_at(s.b3, s.b0), s.b4));
    // `m_nil = fun h => False.rec (fun _ => α) (h (Eq.refl (List α) (List.nil α)))`
    let gl_nil = b.lam(
        ne_nil_at(s.b2, b.app(nil_c, s.b2)),
        b.apps(
            false_rec_u1,
            &[
                b.lam(fc, s.b4),
                b.app(
                    s.b0,
                    b.apps(refl_u1, &[b.app(list_c, s.b3), b.app(nil_c, s.b3)]),
                ),
            ],
        ),
    );
    let is_non_nil_at = |a_bv: u32, xs: u32| {
        let a_s = b.bvar(a_bv + 1);
        b.apps(
            lrec_1u,
            &[
                b.bvar(a_bv),
                b.lam(b.app(list_c, b.bvar(a_bv)), s.prop),
                fc,
                b.lams(&[b.bvar(a_bv), b.app(list_c, a_s), s.prop], trc),
                xs,
            ],
        )
    };
    // `m_cons = fun hd tl ih _ => List.rec (fun tl' => ((tl' = nil -> False) -> α) -> α) (fun _ => hd) (fun hd' tl' _ fn_ih => fn_ih cons_ne_nil) tl ih`
    let gl_cons = if m == StdlibMut::ListGetLastAlwaysHead {
        b.lams(
            &[
                s.b2,
                b.app(list_c, s.b3),
                b.forall(ne_nil_at(s.b4, s.b0), s.b5),
                ne_nil_at(
                    s.b5,
                    b.apps(b.cnst(s.list_cons, &[s.lu]), &[s.b5, s.b2, s.b1]),
                ),
            ],
            s.b3,
        )
    } else {
        let cons_c = b.cnst(s.list_cons, &[s.lu]);
        // Inside `m_cons` body (depth 4: `h=b0`, `ih=b1`, `tl=b2`, `hd=b3`, `h0=b4`, `l0=b5`, `α=b6`):
        let b6 = b.bvar(6);
        let b7 = b.bvar(7);
        let b8 = b.bvar(8);
        let b9 = b.bvar(9);
        let b10 = b.bvar(10);
        let b11 = b.bvar(11);
        let b12 = b.bvar(12);
        let inner_mot = b.lam(
            b.app(list_c, b6),
            b.forall(b.forall(ne_nil_at(b7, s.b0), b8), b8),
        );
        let inner_nil = b.lam(b.forall(ne_nil_at(b6, b.app(nil_c, b6)), b7), s.b4);
        // Inside `inner_cons` body (`fn_ih=b0, _ih'=b1, tl'=b2, hd'=b3, ..., α=b10`):
        let cons_h_t_at_10 = b.apps(cons_c, &[b10, s.b3, s.b2]);
        let cons_h_t_at_11 = b.apps(cons_c, &[b11, s.b4, s.b3]);
        let cons_h_t_at_12 = b.apps(cons_c, &[b12, s.b5, s.b4]);
        let eq_mot_11 = b.lams(
            &[
                b.app(list_c, b11),
                b.apps(eq_u1, &[b.app(list_c, b12), cons_h_t_at_12, s.b0]),
            ],
            is_non_nil_at(13, s.b1),
        );
        let not_eq = b.lam(
            b.apps(
                eq_u1,
                &[b.app(list_c, b10), cons_h_t_at_10, b.app(nil_c, b10)],
            ),
            b.apps(
                eq_rec_0,
                &[
                    b.app(list_c, b11),
                    cons_h_t_at_11,
                    eq_mot_11,
                    tric,
                    b.app(nil_c, b11),
                    s.b0,
                ],
            ),
        );
        let inner_cons = b.lams(
            &[
                b6,
                b.app(list_c, b7),
                b.forall(b.forall(ne_nil_at(b8, s.b0), b9), b9),
                b.forall(ne_nil_at(b9, b.apps(cons_c, &[b9, s.b2, s.b1])), b10),
            ],
            b.app(s.b0, not_eq),
        );
        b.lams(
            &[
                s.b2,
                b.app(list_c, s.b3),
                b.forall(ne_nil_at(s.b4, s.b0), s.b5),
                ne_nil_at(s.b5, b.apps(cons_c, &[s.b5, s.b2, s.b1])),
            ],
            b.apps(
                lrec_u1u,
                &[b6, inner_mot, inner_nil, inner_cons, s.b2, s.b1],
            ),
        )
    };
    b.add_def(
        s.list_get_last,
        &[s.u],
        get_last_ty,
        b.lams(
            &[s.type_u, b.app(list_c, s.b0), ne_nil_at(s.b1, s.b0)],
            b.apps(lrec_u1u, &[s.b2, gl_mot, gl_nil, gl_cons, s.b1, s.b0]),
        ),
        "\"abbrev\"",
    );

    // Optional strict `List.get.{u}` when `FinStyle::ListGetStrict`
    if fin_style == FinStyle::ListGetStrict {
        let list_get = b.name(&["List", "get"]);
        let fin_c = b.cnst(s.fin, &[]);
        let fin_mk_c = b.cnst(s.fin_mk, &[]);
        let len_u = b.cnst(s.list_len, &[s.lu]);
        let get_ty = b.pis(
            &[
                s.type_u,
                b.app(list_c, s.b0),
                b.app(fin_c, b.apps(len_u, &[s.b1, s.b0])),
            ],
            s.b2,
        );
        let mot = b.lam(
            b.app(list_c, s.b2),
            b.forall(b.app(fin_c, b.apps(len_u, &[s.b3, s.b0])), s.b4),
        );
        let m_nil = b.lam(
            b.app(fin_c, zc),
            b.apps(false_rec_u1, &[b.lam(fc, s.b4), b.proj(s.fin, 1, s.b0)]),
        );
        let m_cons = if m == StdlibMut::ListGetAlwaysHead {
            b.lams(
                &[
                    s.b2,
                    b.app(list_c, s.b3),
                    b.forall(b.app(fin_c, b.apps(len_u, &[s.b4, s.b0])), s.b5),
                    b.app(fin_c, b.app(sc, b.apps(len_u, &[s.b5, s.b1]))),
                ],
                s.b3,
            )
        } else {
            // Pattern-match on `proj% Fin 0 i` via `Nat.rec`:
            // `0 => hd`, `succ k' => ih (Fin.mk (length tl) k' (proj% Fin 1 i))`
            // Use `Fin.rec` so `val` and `isLt` bind directly and `Nat.rec` abstracts over `isLt`!
            let b6 = b.bvar(6);
            let b7 = b.bvar(7);
            let b8 = b.bvar(8);
            let b9 = b.bvar(9);
            let fin_rec_u1 = b.cnst(b.name(&["Fin", "rec"]), &[l_u1]);
            let lp_c = b.cnst(b.name(&["ltProp"]), &[]);
            // Inside `m_cons` body (depth 4: `i=b0, ih=b1, tl=b2, hd=b3, i0=b4, l0=b5, α=b6`):
            let len_tl_6 = b.apps(len_u, &[b6, s.b2]);
            let slen_tl_6 = b.app(sc, len_tl_6);
            let f_mot = b.lam(b.app(fin_c, slen_tl_6), b7);
            // `f_min = fun (v : Nat) (h : ltProp (succ (length tl)) v) => Nat.rec (fun v' => ltProp (succ (length tl)) v' -> α) (fun _ => hd) (fun k' _ h' => ih (Fin.mk (length tl) k' h')) v h`
            let len_tl_7 = b.apps(len_u, &[b7, s.b3]);
            let slen_tl_7 = b.app(sc, len_tl_7);
            let len_tl_8 = b.apps(len_u, &[b8, s.b4]);
            let slen_tl_8 = b.app(sc, len_tl_8);
            let len_tl_9 = b.apps(len_u, &[b9, s.b5]);
            let slen_tl_9 = b.app(sc, len_tl_9);
            let len_tl_10 = b.apps(len_u, &[b.bvar(10), b6]);
            let n_mot = b.lam(nc, b.forall(b.apps(lp_c, &[slen_tl_9, s.b0]), b10_var(b)));
            let n_zero = b.lam(b.apps(lp_c, &[slen_tl_8, zc]), b.bvar(6));
            let n_succ = b.lams(
                &[
                    nc,
                    b.forall(b.apps(lp_c, &[slen_tl_9, s.b0]), b10_var(b)),
                    b.apps(lp_c, &[len_tl_10, s.b1]),
                ],
                b.app(
                    b.bvar(6),
                    b.apps(
                        fin_mk_c,
                        &[b.apps(len_u, &[b.bvar(11), b.bvar(7)]), s.b2, s.b0],
                    ),
                ),
            );
            let f_min = b.lams(
                &[nc, b.apps(lp_c, &[slen_tl_7, s.b0])],
                b.apps(nrec_u1, &[n_mot, n_zero, n_succ, s.b1, s.b0]),
            );
            b.lams(
                &[
                    s.b2,
                    b.app(list_c, s.b3),
                    b.forall(b.app(fin_c, b.apps(len_u, &[s.b4, s.b0])), s.b5),
                    b.app(fin_c, b.app(sc, b.apps(len_u, &[s.b5, s.b1]))),
                ],
                b.apps(fin_rec_u1, &[slen_tl_6, f_mot, f_min, s.b0]),
            )
        };
        b.add_def(
            list_get,
            &[s.u],
            get_ty,
            b.lams(
                &[
                    s.type_u,
                    b.app(list_c, s.b0),
                    b.app(fin_c, b.apps(len_u, &[s.b1, s.b0])),
                ],
                b.apps(lrec_u1u, &[s.b2, mot, m_nil, m_cons, s.b1, s.b0]),
            ),
            "\"abbrev\"",
        );
        s.list_get = Some(list_get);
    }
}

fn b10_var(b: &NdjsonEmitter) -> u32 {
    b.bvar(10)
}

fn emit_byte_array_and_ops(b: &NdjsonEmitter, s: &mut ScopeHandles, plan: &MutationPlan) {
    let nc = b.cnst(s.nat, &[]);
    let zc = b.cnst(s.zero, &[]);
    let sc = b.cnst(s.succ, &[]);
    let bc = b.cnst(s.bool_n, &[]);
    let u8c = b.cnst(s.uint8, &[]);
    let ba_c = b.cnst(s.ba, &[]);
    let ba_mk_c = b.cnst(s.ba_mk, &[]);
    let ba_rec = b.name(&["ByteArray", "rec"]);
    let arr0_u8 = b.app(b.cnst(s.array, &[0]), u8c);

    if plan.byte_array == ByteArrayMut::AsDefNat {
        b.add_def(s.ba, &[], s.type0, nc, "\"abbrev\"");
    } else {
        let ba_sort = if plan.byte_array == ByteArrayMut::PropSort {
            s.prop
        } else {
            s.type0
        };
        let elim_sort = if plan.byte_array == ByteArrayMut::PropSort {
            s.prop
        } else {
            s.su
        };
        let rec_lp = if plan.byte_array == ByteArrayMut::PropSort {
            vec![]
        } else {
            vec![s.u]
        };
        let mot = b.forall(ba_c, elim_sort);
        match plan.byte_array {
            ByteArrayMut::ZeroFields => {
                let min = b.app(s.b0, ba_mk_c);
                let rec_ty = b.pis(&[mot, min, ba_c], b.app(s.b2, s.b0));
                let rhs = b.lams(&[mot, min], s.b0);
                b.add_inductive(
                    &[IndTypeSpec {
                        name: s.ba,
                        lparams: vec![],
                        ty: ba_sort,
                        num_params: 0,
                        num_indices: 0,
                        all: vec![s.ba],
                        ctors: vec![s.ba_mk],
                        num_nested: 0,
                        flags: IndFlags {
                            has_projections: true,
                            has_eta: true,
                            has_large_elim: true,
                            ..Default::default()
                        },
                    }],
                    &[CtorSpec {
                        name: s.ba_mk,
                        lparams: vec![],
                        ty: ba_c,
                        induct: s.ba,
                        cidx: 0,
                        num_params: 0,
                        num_fields: 0,
                    }],
                    &[RecSpec {
                        name: ba_rec,
                        lparams: rec_lp,
                        ty: rec_ty,
                        all: vec![s.ba],
                        num_params: 0,
                        num_indices: 0,
                        num_motives: 1,
                        num_minors: 1,
                        rules: vec![RecRuleSpec {
                            ctor: s.ba_mk,
                            nfields: 0,
                            rhs,
                        }],
                        k: false,
                    }],
                );
            }
            ByteArrayMut::TwoCtors => {
                let mk2 = b.name(&["ByteArray", "mk2"]);
                let mk2_c = b.cnst(mk2, &[]);
                let min1 = b.forall(arr0_u8, b.app(s.b1, b.app(ba_mk_c, s.b0)));
                let min2 = b.app(s.b1, mk2_c);
                let rec_ty = b.pis(&[mot, min1, min2, ba_c], b.app(s.b3, s.b0));
                let rhs1 = b.lams(&[mot, min1, min2, arr0_u8], b.app(s.b2, s.b0));
                let rhs2 = b.lams(&[mot, min1, min2], s.b0);
                b.add_inductive(
                    &[IndTypeSpec {
                        name: s.ba,
                        lparams: vec![],
                        ty: ba_sort,
                        num_params: 0,
                        num_indices: 0,
                        all: vec![s.ba],
                        ctors: vec![s.ba_mk, mk2],
                        num_nested: 0,
                        flags: IndFlags {
                            has_large_elim: true,
                            ..Default::default()
                        },
                    }],
                    &[
                        CtorSpec {
                            name: s.ba_mk,
                            lparams: vec![],
                            ty: b.forall(arr0_u8, ba_c),
                            induct: s.ba,
                            cidx: 0,
                            num_params: 0,
                            num_fields: 1,
                        },
                        CtorSpec {
                            name: mk2,
                            lparams: vec![],
                            ty: ba_c,
                            induct: s.ba,
                            cidx: 1,
                            num_params: 0,
                            num_fields: 0,
                        },
                    ],
                    &[RecSpec {
                        name: ba_rec,
                        lparams: rec_lp,
                        ty: rec_ty,
                        all: vec![s.ba],
                        num_params: 0,
                        num_indices: 0,
                        num_motives: 1,
                        num_minors: 2,
                        rules: vec![
                            RecRuleSpec {
                                ctor: s.ba_mk,
                                nfields: 1,
                                rhs: rhs1,
                            },
                            RecRuleSpec {
                                ctor: mk2,
                                nfields: 0,
                                rhs: rhs2,
                            },
                        ],
                        k: false,
                    }],
                );
            }
            _ => {
                let field_ty = if plan.byte_array == ByteArrayMut::WrongCtorFieldNat {
                    nc
                } else {
                    arr0_u8
                };
                let min = b.forall(field_ty, b.app(s.b1, b.app(ba_mk_c, s.b0)));
                let rec_ty = b.pis(&[mot, min, ba_c], b.app(s.b2, s.b0));
                let rhs = b.lams(&[mot, min, field_ty], b.app(s.b1, s.b0));
                let rules = if b.v320() && plan.byte_array == ByteArrayMut::PropSort {
                    vec![]
                } else {
                    vec![RecRuleSpec {
                        ctor: s.ba_mk,
                        nfields: 1,
                        rhs,
                    }]
                };
                b.add_inductive(
                    &[IndTypeSpec {
                        name: s.ba,
                        lparams: vec![],
                        ty: ba_sort,
                        num_params: 0,
                        num_indices: 0,
                        all: vec![s.ba],
                        ctors: vec![s.ba_mk],
                        num_nested: 0,
                        flags: IndFlags {
                            has_projections: plan.byte_array != ByteArrayMut::PropSort,
                            has_eta: plan.byte_array != ByteArrayMut::PropSort,
                            has_large_elim: plan.byte_array != ByteArrayMut::PropSort,
                            ..Default::default()
                        },
                    }],
                    &[CtorSpec {
                        name: s.ba_mk,
                        lparams: vec![],
                        ty: b.forall(field_ty, ba_c),
                        induct: s.ba,
                        cidx: 0,
                        num_params: 0,
                        num_fields: 1,
                    }],
                    &[RecSpec {
                        name: ba_rec,
                        lparams: rec_lp,
                        ty: rec_ty,
                        all: vec![s.ba],
                        num_params: 0,
                        num_indices: 0,
                        num_motives: 1,
                        num_minors: 1,
                        rules,
                        k: false,
                    }],
                );
            }
        }
    }

    // `ByteArray.size` and `ByteArray.getAsNat!`
    let ba_size = b.name(&["ByteArray", "size"]);
    let ba_get = b.name(&["ByteArray", "getAsNat!"]);
    let list0_u8 = b.app(b.cnst(s.list, &[0]), u8c);
    let list_rec_10 = b.cnst(s.list_rec, &[s.l1, 0]);
    let nrec1 = b.cnst(s.nat_rec, &[s.l1]);
    let nat_un = b.forall(nc, nc);
    let ba_to_list = b.proj(s.array, 0, b.proj(s.ba, 0, s.b0));

    let size_ty = if plan.byte_array == ByteArrayMut::SizeWrongType {
        b.forall(ba_c, bc)
    } else {
        b.forall(ba_c, nc)
    };
    let size_val = match plan.byte_array {
        ByteArrayMut::SizeForgedZero => b.lam(ba_c, zc),
        ByteArrayMut::SizeForgedConst99 => b.lam(ba_c, b.nat_val("99")),
        ByteArrayMut::SizeWrongType => b.lam(ba_c, b.cnst(s.bf, &[])),
        _ => b.lam(
            ba_c,
            b.apps(
                list_rec_10,
                &[
                    u8c,
                    b.lam(list0_u8, nc),
                    zc,
                    b.lams(&[u8c, list0_u8, nc], b.app(sc, s.b0)),
                    ba_to_list,
                ],
            ),
        ),
    };
    if plan.byte_array == ByteArrayMut::SizeOpaque {
        b.add_opaque(ba_size, &[], size_ty, size_val);
    } else {
        b.add_def(ba_size, &[], size_ty, size_val, "\"abbrev\"");
    }
    s.ba_size = Some(ba_size);

    let get_ty = if plan.byte_array == ByteArrayMut::GetWrongType {
        b.pis(&[ba_c, nc], bc)
    } else {
        b.pis(&[ba_c, nc], nc)
    };
    let one = b.app(sc, zc);
    let get_val = match plan.byte_array {
        ByteArrayMut::GetForgedZero => b.lams(&[ba_c, nc], zc),
        ByteArrayMut::GetWrongType => b.lams(&[ba_c, nc], b.cnst(s.bf, &[])),
        ByteArrayMut::GetForgedNilOne => b.lam(
            ba_c,
            b.apps(
                list_rec_10,
                &[
                    u8c,
                    b.lam(list0_u8, nat_un),
                    b.lam(nc, one),
                    b.lams(
                        &[u8c, list0_u8, nat_un],
                        b.lam(
                            nc,
                            b.apps(
                                nrec1,
                                &[
                                    b.lam(nc, nc),
                                    b.proj(s.fin, 0, b.proj(s.bv, 0, b.proj(s.uint8, 0, s.b3))),
                                    b.lams(&[nc, nc], b.app(s.b3, s.b1)),
                                    s.b0,
                                ],
                            ),
                        ),
                    ),
                    ba_to_list,
                ],
            ),
        ),
        ByteArrayMut::GetForgedStepZero => b.lam(
            ba_c,
            b.apps(
                list_rec_10,
                &[
                    u8c,
                    b.lam(list0_u8, nat_un),
                    b.lam(nc, zc),
                    b.lams(
                        &[u8c, list0_u8, nat_un],
                        b.lam(
                            nc,
                            b.apps(
                                nrec1,
                                &[
                                    b.lam(nc, nc),
                                    b.proj(s.fin, 0, b.proj(s.bv, 0, b.proj(s.uint8, 0, s.b3))),
                                    b.lams(&[nc, nc], zc),
                                    s.b0,
                                ],
                            ),
                        ),
                    ),
                    ba_to_list,
                ],
            ),
        ),
        _ => b.lam(
            ba_c,
            b.apps(
                list_rec_10,
                &[
                    u8c,
                    b.lam(list0_u8, nat_un),
                    b.lam(nc, zc),
                    b.lams(
                        &[u8c, list0_u8, nat_un],
                        b.lam(
                            nc,
                            b.apps(
                                nrec1,
                                &[
                                    b.lam(nc, nc),
                                    b.proj(s.fin, 0, b.proj(s.bv, 0, b.proj(s.uint8, 0, s.b3))),
                                    b.lams(&[nc, nc], b.app(s.b3, s.b1)),
                                    s.b0,
                                ],
                            ),
                        ),
                    ),
                    ba_to_list,
                ],
            ),
        ),
    };
    if plan.byte_array == ByteArrayMut::GetOpaque {
        b.add_opaque(ba_get, &[], get_ty, get_val);
    } else {
        b.add_def(ba_get, &[], get_ty, get_val, "\"abbrev\"");
    }
    s.ba_get = Some(ba_get);

    // Deferred `UInt8.ofNat` (#423 ordering trap!)
    if plan.fin_style == FinStyle::ByteArrayCompat && plan.uint8 == UInt8Mut::OfNatDeferredAfterGet
    {
        let u8_on = b.name(&["UInt8", "ofNat"]);
        let n8 = b.nat_val("8");
        let n256 = b.nat_val("256");
        let tric = b.cnst(s.true_intro, &[]);
        let mod_c = b.cnst(s.nat_mod, &[]);
        emit_uint8_of_nat_def(b, s, u8_on, UInt8Mut::Canonical, n8, n256, tric, mod_c, zc);
        s.uint8_of_nat = Some(u8_on);
    }
}

fn emit_utf8_char_string(b: &NdjsonEmitter, s: &mut ScopeHandles, plan: &MutationPlan) {
    let nc = b.cnst(s.nat, &[]);
    let zc = b.cnst(s.zero, &[]);
    let fc = b.cnst(s.false_n, &[]);
    let ba_c = b.cnst(s.ba, &[]);
    let utf8_c = b.cnst(s.utf8, &[]);
    let utf8_intro_c = b.cnst(s.utf8_intro, &[]);
    let utf8_rec = b.name(&["ByteArray", "IsValidUTF8", "rec"]);

    // `ByteArray.IsValidUTF8` (axiom-free canonical 0-field Prop inductive by default)
    match plan.utf8 {
        Utf8Mut::AsDefFalse => {
            b.add_def(
                s.utf8,
                &[],
                b.forall(ba_c, s.prop),
                b.lam(ba_c, fc),
                "\"abbrev\"",
            );
        }
        Utf8Mut::ZeroParams => {
            let mot = b.forall(utf8_c, s.su);
            let min = b.app(s.b0, utf8_intro_c);
            let rec_ty = b.pis(&[mot, min, utf8_c], b.app(s.b2, s.b0));
            let rhs = b.lams(&[mot, min], s.b0);
            b.add_inductive(
                &[IndTypeSpec {
                    name: s.utf8,
                    lparams: vec![],
                    ty: s.prop,
                    num_params: 0,
                    num_indices: 0,
                    all: vec![s.utf8],
                    ctors: vec![s.utf8_intro],
                    num_nested: 0,
                    flags: IndFlags {
                        is_k: true,
                        has_projections: true,
                        has_eta: true,
                        has_large_elim: true,
                        ..Default::default()
                    },
                }],
                &[CtorSpec {
                    name: s.utf8_intro,
                    lparams: vec![],
                    ty: utf8_c,
                    induct: s.utf8,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 0,
                }],
                &[RecSpec {
                    name: utf8_rec,
                    lparams: vec![s.u],
                    ty: rec_ty,
                    all: vec![s.utf8],
                    num_params: 0,
                    num_indices: 0,
                    num_motives: 1,
                    num_minors: 1,
                    rules: vec![RecRuleSpec {
                        ctor: s.utf8_intro,
                        nfields: 0,
                        rhs,
                    }],
                    k: true,
                }],
            );
        }
        Utf8Mut::ZeroCtors => {
            let mot = b.forall(b.app(utf8_c, s.b0), s.su);
            let rec_ty = b.pis(&[ba_c, mot, b.app(utf8_c, s.b1)], b.app(s.b1, s.b0));
            b.add_inductive(
                &[IndTypeSpec {
                    name: s.utf8,
                    lparams: vec![],
                    ty: b.forall(ba_c, s.prop),
                    num_params: 1,
                    num_indices: 0,
                    all: vec![s.utf8],
                    ctors: vec![],
                    num_nested: 0,
                    flags: IndFlags {
                        has_large_elim: true,
                        ..Default::default()
                    },
                }],
                &[],
                &[RecSpec {
                    name: utf8_rec,
                    lparams: vec![s.u],
                    ty: rec_ty,
                    all: vec![s.utf8],
                    num_params: 1,
                    num_indices: 0,
                    num_motives: 1,
                    num_minors: 0,
                    rules: vec![],
                    k: false,
                }],
            );
        }
        Utf8Mut::TwoCtors => {
            let intro2 = b.name(&["ByteArray", "IsValidUTF8", "intro2"]);
            let intro2_c = b.cnst(intro2, &[]);
            let mot = b.forall(b.app(utf8_c, s.b0), s.prop);
            let m1 = b.app(s.b0, b.app(utf8_intro_c, s.b1));
            let m2 = b.app(s.b1, b.app(intro2_c, s.b2));
            let rec_ty = b.pis(&[ba_c, mot, m1, m2, b.app(utf8_c, s.b3)], b.app(s.b3, s.b0));
            let rules = if b.v320() {
                vec![]
            } else {
                vec![
                    RecRuleSpec {
                        ctor: s.utf8_intro,
                        nfields: 0,
                        rhs: b.lams(&[ba_c, mot, m1, m2], s.b1),
                    },
                    RecRuleSpec {
                        ctor: intro2,
                        nfields: 0,
                        rhs: b.lams(&[ba_c, mot, m1, m2], s.b0),
                    },
                ]
            };
            b.add_inductive(
                &[IndTypeSpec {
                    name: s.utf8,
                    lparams: vec![],
                    ty: b.forall(ba_c, s.prop),
                    num_params: 1,
                    num_indices: 0,
                    all: vec![s.utf8],
                    ctors: vec![s.utf8_intro, intro2],
                    num_nested: 0,
                    flags: IndFlags::default(),
                }],
                &[
                    CtorSpec {
                        name: s.utf8_intro,
                        lparams: vec![],
                        ty: b.forall(ba_c, b.app(utf8_c, s.b0)),
                        induct: s.utf8,
                        cidx: 0,
                        num_params: 1,
                        num_fields: 0,
                    },
                    CtorSpec {
                        name: intro2,
                        lparams: vec![],
                        ty: b.forall(ba_c, b.app(utf8_c, s.b0)),
                        induct: s.utf8,
                        cidx: 1,
                        num_params: 1,
                        num_fields: 0,
                    },
                ],
                &[RecSpec {
                    name: utf8_rec,
                    lparams: vec![],
                    ty: rec_ty,
                    all: vec![s.utf8],
                    num_params: 1,
                    num_indices: 0,
                    num_motives: 1,
                    num_minors: 2,
                    rules,
                    k: false,
                }],
            );
        }
        _ => {
            let dom = if plan.utf8 == Utf8Mut::NatDomain {
                nc
            } else {
                ba_c
            };
            let ret_sort = if plan.utf8 == Utf8Mut::Type0Sort {
                s.type0
            } else {
                s.prop
            };
            let is_k = plan.utf8 != Utf8Mut::Type0Sort;
            let mot = b.forall(b.app(utf8_c, s.b0), s.su);
            let min = b.app(s.b0, b.app(utf8_intro_c, s.b1));
            let rec_ty = b.pis(&[dom, mot, min, b.app(utf8_c, s.b2)], b.app(s.b2, s.b0));
            let rhs = b.lams(&[dom, mot, min], s.b0);
            b.add_inductive(
                &[IndTypeSpec {
                    name: s.utf8,
                    lparams: vec![],
                    ty: b.forall(dom, ret_sort),
                    num_params: 1,
                    num_indices: 0,
                    all: vec![s.utf8],
                    ctors: vec![s.utf8_intro],
                    num_nested: 0,
                    flags: IndFlags {
                        is_k,
                        has_projections: true,
                        has_eta: true,
                        has_large_elim: true,
                        ..Default::default()
                    },
                }],
                &[CtorSpec {
                    name: s.utf8_intro,
                    lparams: vec![],
                    ty: b.forall(dom, b.app(utf8_c, s.b0)),
                    induct: s.utf8,
                    cidx: 0,
                    num_params: 1,
                    num_fields: 0,
                }],
                &[RecSpec {
                    name: utf8_rec,
                    lparams: vec![s.u],
                    ty: rec_ty,
                    all: vec![s.utf8],
                    num_params: 1,
                    num_indices: 0,
                    num_motives: 1,
                    num_minors: 1,
                    rules: vec![RecRuleSpec {
                        ctor: s.utf8_intro,
                        nfields: 0,
                        rhs,
                    }],
                    k: is_k,
                }],
            );
        }
    }

    // `Char`
    let char_c = b.cnst(s.char_n, &[]);
    let char_mk_c = b.cnst(s.char_mk, &[]);
    let char_rec = b.name(&["Char", "rec"]);
    if plan.char_m == CharMut::AsDefNat {
        b.add_def(s.char_n, &[], s.type0, nc, "\"abbrev\"");
    } else {
        let ch_sort = if plan.char_m == CharMut::PropSort {
            s.prop
        } else {
            s.type0
        };
        let elim_sort = if plan.char_m == CharMut::PropSort {
            s.prop
        } else {
            s.su
        };
        let rec_lp = if plan.char_m == CharMut::PropSort {
            vec![]
        } else {
            vec![s.u]
        };
        let mot = b.forall(char_c, elim_sort);
        if plan.char_m == CharMut::TwoCtors {
            let mk2 = b.name(&["Char", "mk2"]);
            let mk2_c = b.cnst(mk2, &[]);
            let m1 = b.forall(nc, b.app(s.b1, b.app(char_mk_c, s.b0)));
            let m2 = b.app(s.b1, mk2_c);
            let rec_ty = b.pis(&[mot, m1, m2, char_c], b.app(s.b3, s.b0));
            b.add_inductive(
                &[IndTypeSpec {
                    name: s.char_n,
                    lparams: vec![],
                    ty: ch_sort,
                    num_params: 0,
                    num_indices: 0,
                    all: vec![s.char_n],
                    ctors: vec![s.char_mk, mk2],
                    num_nested: 0,
                    flags: IndFlags {
                        has_large_elim: true,
                        ..Default::default()
                    },
                }],
                &[
                    CtorSpec {
                        name: s.char_mk,
                        lparams: vec![],
                        ty: b.forall(nc, char_c),
                        induct: s.char_n,
                        cidx: 0,
                        num_params: 0,
                        num_fields: 1,
                    },
                    CtorSpec {
                        name: mk2,
                        lparams: vec![],
                        ty: char_c,
                        induct: s.char_n,
                        cidx: 1,
                        num_params: 0,
                        num_fields: 0,
                    },
                ],
                &[RecSpec {
                    name: char_rec,
                    lparams: rec_lp,
                    ty: rec_ty,
                    all: vec![s.char_n],
                    num_params: 0,
                    num_indices: 0,
                    num_motives: 1,
                    num_minors: 2,
                    rules: vec![
                        RecRuleSpec {
                            ctor: s.char_mk,
                            nfields: 1,
                            rhs: b.lams(&[mot, m1, m2, nc], b.app(s.b2, s.b0)),
                        },
                        RecRuleSpec {
                            ctor: mk2,
                            nfields: 0,
                            rhs: b.lams(&[mot, m1, m2], s.b0),
                        },
                    ],
                    k: false,
                }],
            );
        } else {
            let min = b.forall(nc, b.app(s.b1, b.app(char_mk_c, s.b0)));
            let rec_ty = b.pis(&[mot, min, char_c], b.app(s.b2, s.b0));
            let rhs = b.lams(&[mot, min, nc], b.app(s.b1, s.b0));
            let rules = if b.v320() && plan.char_m == CharMut::PropSort {
                vec![]
            } else {
                vec![RecRuleSpec {
                    ctor: s.char_mk,
                    nfields: 1,
                    rhs,
                }]
            };
            b.add_inductive(
                &[IndTypeSpec {
                    name: s.char_n,
                    lparams: vec![],
                    ty: ch_sort,
                    num_params: 0,
                    num_indices: 0,
                    all: vec![s.char_n],
                    ctors: vec![s.char_mk],
                    num_nested: 0,
                    flags: IndFlags {
                        has_projections: plan.char_m != CharMut::PropSort,
                        has_eta: plan.char_m != CharMut::PropSort,
                        has_large_elim: plan.char_m != CharMut::PropSort,
                        ..Default::default()
                    },
                }],
                &[CtorSpec {
                    name: s.char_mk,
                    lparams: vec![],
                    ty: b.forall(nc, char_c),
                    induct: s.char_n,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 1,
                }],
                &[RecSpec {
                    name: char_rec,
                    lparams: rec_lp,
                    ty: rec_ty,
                    all: vec![s.char_n],
                    num_params: 0,
                    num_indices: 0,
                    num_motives: 1,
                    num_minors: 1,
                    rules,
                    k: false,
                }],
            );
        }
    }

    // `Char.ofNat` (unless deferred after `String` for `IND-205(e)`)
    if plan.char_m != CharMut::OfNatDeferredIllTyped {
        match plan.char_m {
            CharMut::OfNatWrongType => {
                b.add_def(
                    s.char_of_nat,
                    &[],
                    b.forall(nc, nc),
                    b.lam(nc, s.b0),
                    "\"abbrev\"",
                );
            }
            CharMut::AsDefNat => {
                b.add_def(
                    s.char_of_nat,
                    &[],
                    b.forall(nc, char_c),
                    b.lam(nc, s.b0),
                    "\"abbrev\"",
                );
            }
            CharMut::OfNatForgedZero => {
                b.add_def(
                    s.char_of_nat,
                    &[],
                    b.forall(nc, char_c),
                    b.lam(nc, b.app(char_mk_c, zc)),
                    "\"abbrev\"",
                );
            }
            _ => {
                b.add_def(
                    s.char_of_nat,
                    &[],
                    b.forall(nc, char_c),
                    b.lam(nc, b.app(char_mk_c, s.b0)),
                    "\"abbrev\"",
                );
            }
        }
    }

    // `String` (Lean >= 4.28 `String.ofByteArray` in v320 or selected v310; `String.mk` otherwise)
    let use_of_ba = b.v320() || plan.use_of_byte_array_in_v310;
    let str_c = b.cnst(s.str_n, &[]);
    let str_rec = b.name(&["String", "rec"]);
    let list_char = b.app(b.cnst(s.list, &[0]), char_c);
    let str_ctor_n = if use_of_ba {
        b.name(&["String", "ofByteArray"])
    } else {
        b.name(&["String", "mk"])
    };
    s.str_ctor = str_ctor_n;
    let str_ctor_c = b.cnst(str_ctor_n, &[]);

    if plan.string == StringMut::AsDefNat {
        b.add_def(s.str_n, &[], s.type0, nc, "\"abbrev\"");
    } else {
        let st_sort = if plan.string == StringMut::PropSort {
            s.prop
        } else {
            s.type0
        };
        let elim_sort = if plan.string == StringMut::PropSort {
            s.prop
        } else {
            s.su
        };
        let rec_lp = if plan.string == StringMut::PropSort {
            vec![]
        } else {
            vec![s.u]
        };
        let mot = b.forall(str_c, elim_sort);
        match plan.string {
            StringMut::TwoCtors => {
                let c2 = b.name(&["String", "extra"]);
                let c2_c = b.cnst(c2, &[]);
                let m1 = b.forall(list_char, b.app(s.b1, b.app(str_ctor_c, s.b0)));
                let m2 = b.app(s.b1, c2_c);
                let rec_ty = b.pis(&[mot, m1, m2, str_c], b.app(s.b3, s.b0));
                b.add_inductive(
                    &[IndTypeSpec {
                        name: s.str_n,
                        lparams: vec![],
                        ty: st_sort,
                        num_params: 0,
                        num_indices: 0,
                        all: vec![s.str_n],
                        ctors: vec![str_ctor_n, c2],
                        num_nested: 0,
                        flags: IndFlags {
                            has_large_elim: true,
                            ..Default::default()
                        },
                    }],
                    &[
                        CtorSpec {
                            name: str_ctor_n,
                            lparams: vec![],
                            ty: b.forall(list_char, str_c),
                            induct: s.str_n,
                            cidx: 0,
                            num_params: 0,
                            num_fields: 1,
                        },
                        CtorSpec {
                            name: c2,
                            lparams: vec![],
                            ty: str_c,
                            induct: s.str_n,
                            cidx: 1,
                            num_params: 0,
                            num_fields: 0,
                        },
                    ],
                    &[RecSpec {
                        name: str_rec,
                        lparams: rec_lp,
                        ty: rec_ty,
                        all: vec![s.str_n],
                        num_params: 0,
                        num_indices: 0,
                        num_motives: 1,
                        num_minors: 2,
                        rules: vec![
                            RecRuleSpec {
                                ctor: str_ctor_n,
                                nfields: 1,
                                rhs: b.lams(&[mot, m1, m2, list_char], b.app(s.b2, s.b0)),
                            },
                            RecRuleSpec {
                                ctor: c2,
                                nfields: 0,
                                rhs: b.lams(&[mot, m1, m2], s.b0),
                            },
                        ],
                        k: false,
                    }],
                );
            }
            StringMut::WrongCtorField => {
                let min = b.forall(nc, b.app(s.b1, b.app(str_ctor_c, s.b0)));
                let rec_ty = b.pis(&[mot, min, str_c], b.app(s.b2, s.b0));
                let rhs = b.lams(&[mot, min, nc], b.app(s.b1, s.b0));
                b.add_inductive(
                    &[IndTypeSpec {
                        name: s.str_n,
                        lparams: vec![],
                        ty: st_sort,
                        num_params: 0,
                        num_indices: 0,
                        all: vec![s.str_n],
                        ctors: vec![str_ctor_n],
                        num_nested: 0,
                        flags: IndFlags {
                            has_projections: true,
                            has_eta: true,
                            has_large_elim: true,
                            ..Default::default()
                        },
                    }],
                    &[CtorSpec {
                        name: str_ctor_n,
                        lparams: vec![],
                        ty: b.forall(nc, str_c),
                        induct: s.str_n,
                        cidx: 0,
                        num_params: 0,
                        num_fields: 1,
                    }],
                    &[RecSpec {
                        name: str_rec,
                        lparams: rec_lp,
                        ty: rec_ty,
                        all: vec![s.str_n],
                        num_params: 0,
                        num_indices: 0,
                        num_motives: 1,
                        num_minors: 1,
                        rules: vec![RecRuleSpec {
                            ctor: str_ctor_n,
                            nfields: 1,
                            rhs,
                        }],
                        k: false,
                    }],
                );
            }
            _ if use_of_ba => {
                let utf8_b0 = b.app(utf8_c, s.b0);
                let ctor_ty = b.pis(&[ba_c, utf8_b0], str_c);
                let min = b.pis(
                    &[ba_c, utf8_b0],
                    b.app(s.b2, b.apps(str_ctor_c, &[s.b1, s.b0])),
                );
                let rec_ty = b.pis(&[mot, min, str_c], b.app(s.b2, s.b0));
                let rhs = b.lams(&[mot, min, ba_c, utf8_b0], b.apps(s.b2, &[s.b1, s.b0]));
                let rules = if b.v320() && plan.string == StringMut::PropSort {
                    vec![]
                } else {
                    vec![RecRuleSpec {
                        ctor: str_ctor_n,
                        nfields: 2,
                        rhs,
                    }]
                };
                b.add_inductive(
                    &[IndTypeSpec {
                        name: s.str_n,
                        lparams: vec![],
                        ty: st_sort,
                        num_params: 0,
                        num_indices: 0,
                        all: vec![s.str_n],
                        ctors: vec![str_ctor_n],
                        num_nested: 0,
                        flags: IndFlags {
                            has_projections: plan.string != StringMut::PropSort,
                            has_eta: plan.string != StringMut::PropSort,
                            has_large_elim: plan.string != StringMut::PropSort,
                            ..Default::default()
                        },
                    }],
                    &[CtorSpec {
                        name: str_ctor_n,
                        lparams: vec![],
                        ty: ctor_ty,
                        induct: s.str_n,
                        cidx: 0,
                        num_params: 0,
                        num_fields: 2,
                    }],
                    &[RecSpec {
                        name: str_rec,
                        lparams: rec_lp,
                        ty: rec_ty,
                        all: vec![s.str_n],
                        num_params: 0,
                        num_indices: 0,
                        num_motives: 1,
                        num_minors: 1,
                        rules,
                        k: false,
                    }],
                );
            }
            _ => {
                let min = b.forall(list_char, b.app(s.b1, b.app(str_ctor_c, s.b0)));
                let rec_ty = b.pis(&[mot, min, str_c], b.app(s.b2, s.b0));
                let rhs = b.lams(&[mot, min, list_char], b.app(s.b1, s.b0));
                let rules = if b.v320() && plan.string == StringMut::PropSort {
                    vec![]
                } else {
                    vec![RecRuleSpec {
                        ctor: str_ctor_n,
                        nfields: 1,
                        rhs,
                    }]
                };
                b.add_inductive(
                    &[IndTypeSpec {
                        name: s.str_n,
                        lparams: vec![],
                        ty: st_sort,
                        num_params: 0,
                        num_indices: 0,
                        all: vec![s.str_n],
                        ctors: vec![str_ctor_n],
                        num_nested: 0,
                        flags: IndFlags {
                            has_projections: plan.string != StringMut::PropSort,
                            has_eta: plan.string != StringMut::PropSort,
                            has_large_elim: plan.string != StringMut::PropSort,
                            ..Default::default()
                        },
                    }],
                    &[CtorSpec {
                        name: str_ctor_n,
                        lparams: vec![],
                        ty: b.forall(list_char, str_c),
                        induct: s.str_n,
                        cidx: 0,
                        num_params: 0,
                        num_fields: 1,
                    }],
                    &[RecSpec {
                        name: str_rec,
                        lparams: rec_lp,
                        ty: rec_ty,
                        all: vec![s.str_n],
                        num_params: 0,
                        num_indices: 0,
                        num_motives: 1,
                        num_minors: 1,
                        rules,
                        k: false,
                    }],
                );
            }
        }
    }

    // `IND-205(e)` trap: declare `Char.ofNat` ill-typed AFTER `String` + a probe theorem using `""`
    if plan.char_m == CharMut::OfNatDeferredIllTyped {
        let probe_n = b.name(&["probeStrBeforeCharOfNat"]);
        b.add_def(probe_n, &[], str_c, b.str_val(""), "\"abbrev\"");
        b.add_def(
            s.char_of_nat,
            &[],
            b.forall(nc, nc),
            b.lam(nc, s.b0),
            "\"abbrev\"",
        );
    }

    // `List.utf8Encode : List Char -> ByteArray` (when `UInt8.ofNat` is available)
    if let Some(u8_on) = s.uint8_of_nat {
        let utf8_enc = b.name(&["List", "utf8Encode"]);
        let u8c = b.cnst(s.uint8, &[]);
        let list0_u8 = b.app(b.cnst(s.list, &[0]), u8c);
        let nil0_u8 = b.app(b.cnst(s.list_nil, &[0]), u8c);
        let cons0_u8 = b.cnst(s.list_cons, &[0]);
        let arr_mk0 = b.cnst(s.array_mk, &[0]);
        let ba_mk_c = b.cnst(s.ba_mk, &[]);
        let lrec_10 = b.cnst(s.list_rec, &[s.l1, 0]);
        let empty_ba = b.app(ba_mk_c, b.apps(arr_mk0, &[u8c, nil0_u8]));

        let (enc_ty, enc_val) = match plan.string {
            StringMut::Utf8EncodeWrongType => (b.forall(list_char, nc), b.lam(list_char, zc)),
            StringMut::Utf8EncodeForgedEmpty => {
                (b.forall(list_char, ba_c), b.lam(list_char, empty_ba))
            }
            _ => {
                let step = b.lams(
                    &[char_c, list_char, list0_u8],
                    b.apps(
                        cons0_u8,
                        &[
                            u8c,
                            b.app(b.cnst(u8_on, &[]), b.proj(s.char_n, 0, s.b2)),
                            s.b0,
                        ],
                    ),
                );
                let body = b.app(
                    ba_mk_c,
                    b.apps(
                        arr_mk0,
                        &[
                            u8c,
                            b.apps(
                                lrec_10,
                                &[char_c, b.lam(list_char, list0_u8), nil0_u8, step, s.b0],
                            ),
                        ],
                    ),
                );
                (b.forall(list_char, ba_c), b.lam(list_char, body))
            }
        };
        b.add_def(utf8_enc, &[], enc_ty, enc_val, "\"abbrev\"");
        s.utf8_encode = Some(utf8_enc);
    }

    // `String.ofList : List Char -> String`
    let (of_list_ty, of_list_val) = match plan.string {
        StringMut::OfListWrongRetType => (b.forall(list_char, nc), b.lam(list_char, zc)),
        StringMut::OfListConstEmpty => {
            let empty_val = if use_of_ba {
                let u8c = b.cnst(s.uint8, &[]);
                let nil0_u8 = b.app(b.cnst(s.list_nil, &[0]), u8c);
                let arr_mk0 = b.cnst(s.array_mk, &[0]);
                let empty_ba = b.app(b.cnst(s.ba_mk, &[]), b.apps(arr_mk0, &[u8c, nil0_u8]));
                b.apps(str_ctor_c, &[empty_ba, b.app(utf8_intro_c, empty_ba)])
            } else {
                b.app(str_ctor_c, b.app(b.cnst(s.list_nil, &[0]), char_c))
            };
            (b.forall(list_char, str_c), b.lam(list_char, empty_val))
        }
        StringMut::AsDefNat => (b.forall(list_char, str_c), b.lam(list_char, zc)),
        StringMut::WrongCtorField => (
            b.forall(list_char, str_c),
            b.lam(list_char, b.app(str_ctor_c, zc)),
        ),
        _ if use_of_ba => {
            let enc_ba = if let Some(enc) = s.utf8_encode {
                b.app(b.cnst(enc, &[]), s.b0)
            } else {
                let u8c = b.cnst(s.uint8, &[]);
                let nil0_u8 = b.app(b.cnst(s.list_nil, &[0]), u8c);
                let arr_mk0 = b.cnst(s.array_mk, &[0]);
                b.app(b.cnst(s.ba_mk, &[]), b.apps(arr_mk0, &[u8c, nil0_u8]))
            };
            (
                b.forall(list_char, str_c),
                b.lam(
                    list_char,
                    b.apps(str_ctor_c, &[enc_ba, b.app(utf8_intro_c, enc_ba)]),
                ),
            )
        }
        _ => (
            b.forall(list_char, str_c),
            b.lam(list_char, b.app(str_ctor_c, s.b0)),
        ),
    };
    b.add_def(s.str_of_list, &[], of_list_ty, of_list_val, "\"abbrev\"");
}

fn emit_discriminators(b: &NdjsonEmitter, s: &ScopeHandles) {
    let nc = b.cnst(s.nat, &[]);
    let bc = b.cnst(s.bool_n, &[]);
    let fc = b.cnst(s.false_n, &[]);
    let trc = b.cnst(s.true_n, &[]);
    let nrec1 = b.cnst(s.nat_rec, &[s.l1]);
    let brec1 = b.cnst(s.bool_rec, &[s.l1]);
    let list0_nat = b.app(b.cnst(s.list, &[0]), nc);
    let lrec_10 = b.cnst(s.list_rec, &[s.l1, 0]);

    // `isZero : Nat -> Prop := Nat.rec (fun _ => Prop) True (fun _ _ => False)`
    b.add_def(
        s.is_zero,
        &[],
        b.forall(nc, s.prop),
        b.lam(
            nc,
            b.apps(
                nrec1,
                &[b.lam(nc, s.prop), trc, b.lams(&[nc, s.prop], fc), s.b0],
            ),
        ),
        "\"abbrev\"",
    );

    // `isTrueP : Bool -> Prop := Bool.rec (fun _ => Prop) False True`
    b.add_def(
        s.is_true_p,
        &[],
        b.forall(bc, s.prop),
        b.lam(bc, b.apps(brec1, &[b.lam(bc, s.prop), fc, trc, s.b0])),
        "\"abbrev\"",
    );

    // `isNilNat : List Nat -> Prop := List.rec Nat (fun _ => Prop) True (fun _ _ _ => False)`
    b.add_def(
        s.is_nil_nat,
        &[],
        b.forall(list0_nat, s.prop),
        b.lam(
            list0_nat,
            b.apps(
                lrec_10,
                &[
                    nc,
                    b.lam(list0_nat, s.prop),
                    trc,
                    b.lams(&[nc, list0_nat, s.prop], fc),
                    s.b0,
                ],
            ),
        ),
        "\"abbrev\"",
    );
}

/// Emit `Eq.rec.{0, 1}` chain attempting to prove `False` from `0 = t` and `t = nz_k` (for `Nat`).
fn nat_bridge_to_false(b: &NdjsonEmitter, s: &ScopeHandles, t: u32, nz_k: u32) -> u32 {
    let nc = b.cnst(s.nat, &[]);
    let zc = b.cnst(s.zero, &[]);
    let tric = b.cnst(s.true_intro, &[]);
    let eq1 = b.cnst(s.eq, &[s.l1]);
    let refl1 = b.cnst(s.refl, &[s.l1]);
    let eq_rec_01 = b.cnst(s.eq_rec, &[0, s.l1]);
    let iz = b.cnst(s.is_zero, &[]);

    let mot_from_0 = b.lams(&[nc, b.apps(eq1, &[nc, zc, s.b0])], b.app(iz, s.b1));
    let step1 = b.apps(
        eq_rec_01,
        &[nc, zc, mot_from_0, tric, t, b.apps(refl1, &[nc, zc])],
    );
    let mot_from_t = b.lams(&[nc, b.apps(eq1, &[nc, t, s.b0])], b.app(iz, s.b1));
    b.apps(
        eq_rec_01,
        &[nc, t, mot_from_t, step1, nz_k, b.apps(refl1, &[nc, nz_k])],
    )
}

/// Emit `Eq.rec.{0, 1}` chain attempting to prove `False` from `true = t` and `t = false` (for `Bool`).
fn bool_bridge_to_false(b: &NdjsonEmitter, s: &ScopeHandles, t: u32) -> u32 {
    let bc = b.cnst(s.bool_n, &[]);
    let bfc = b.cnst(s.bf, &[]);
    let btc = b.cnst(s.bt, &[]);
    let tric = b.cnst(s.true_intro, &[]);
    let eq1 = b.cnst(s.eq, &[s.l1]);
    let refl1 = b.cnst(s.refl, &[s.l1]);
    let eq_rec_01 = b.cnst(s.eq_rec, &[0, s.l1]);
    let itp = b.cnst(s.is_true_p, &[]);

    let mot_from_t = b.lams(&[bc, b.apps(eq1, &[bc, btc, s.b0])], b.app(itp, s.b1));
    let step1 = b.apps(
        eq_rec_01,
        &[bc, btc, mot_from_t, tric, t, b.apps(refl1, &[bc, btc])],
    );
    let mot_from_x = b.lams(&[bc, b.apps(eq1, &[bc, t, s.b0])], b.app(itp, s.b1));
    b.apps(
        eq_rec_01,
        &[bc, t, mot_from_x, step1, bfc, b.apps(refl1, &[bc, bfc])],
    )
}

fn gen_random_cic_expr(
    b: &NdjsonEmitter,
    s: &ScopeHandles,
    cur: &mut ByteCursor<'_>,
    depth: u32,
    bvar_depth: u32,
) -> u32 {
    if depth == 0 {
        return match cur.usize_below(14) {
            0 => b.sort(0),
            1 => b.sort(s.l1),
            2 => {
                let idx = if bvar_depth > 0 && cur.bool() {
                    cur.usize_below(bvar_depth as usize) as u32
                } else {
                    u32::from(cur.u8() % 4)
                };
                b.bvar(idx)
            }
            3 => b.cnst(s.false_n, &[]),
            4 => b.cnst(s.true_intro, &[]),
            5 => b.cnst(s.zero, &[]),
            6 => b.cnst(s.bt, &[]),
            7 => b.cnst(s.bf, &[]),
            8 => {
                let n = match cur.usize_below(5) {
                    0 => "0",
                    1 => "1",
                    2 => "42",
                    3 => "256",
                    _ => "18446744073709551617",
                };
                b.nat_val(n)
            }
            9 => {
                let txt = cur.ascii_str(6);
                b.str_val(&txt)
            }
            10 if b.v320() => {
                let bs = cur.bytes(6);
                b.byte_array_val(&bs)
            }
            11 => b.cnst(s.nat, &[]),
            12 => b.cnst(s.str_n, &[]),
            _ => b.cnst(s.ba, &[]),
        };
    }

    match cur.usize_below(10) {
        0 | 1 => {
            let f = gen_random_cic_expr(b, s, cur, depth - 1, bvar_depth);
            let a = gen_random_cic_expr(b, s, cur, depth - 1, bvar_depth);
            b.app(f, a)
        }
        2 => {
            let dom = gen_random_cic_expr(b, s, cur, depth - 1, bvar_depth);
            let body = gen_random_cic_expr(b, s, cur, depth - 1, bvar_depth + 1);
            b.lam(dom, body)
        }
        3 => {
            let dom = gen_random_cic_expr(b, s, cur, depth - 1, bvar_depth);
            let body = gen_random_cic_expr(b, s, cur, depth - 1, bvar_depth + 1);
            b.forall(dom, body)
        }
        4 => {
            let ty = gen_random_cic_expr(b, s, cur, depth - 1, bvar_depth);
            let val = gen_random_cic_expr(b, s, cur, depth - 1, bvar_depth);
            let body = gen_random_cic_expr(b, s, cur, depth - 1, bvar_depth + 1);
            b.let_e(ty, val, body)
        }
        5 => {
            let struct_n = *cur.choose(&[s.str_n, s.ba, s.array, s.char_n, s.fin, s.uint8, s.nat]);
            let field = u32::from(cur.u8() % 3);
            let inner = gen_random_cic_expr(b, s, cur, depth - 1, bvar_depth);
            b.proj(struct_n, field, inner)
        }
        6 => {
            let op = *cur.choose(&[
                s.nat_add, s.nat_sub, s.nat_mul, s.nat_div, s.nat_mod, s.nat_gcd, s.nat_beq,
                s.nat_ble,
            ]);
            let a = gen_random_cic_expr(b, s, cur, depth - 1, bvar_depth);
            let c = gen_random_cic_expr(b, s, cur, depth - 1, bvar_depth);
            b.apps(b.cnst(op, &[]), &[a, c])
        }
        7 => {
            let l_a = if cur.bool() { 0 } else { s.l1 };
            let l_b = if cur.bool() { s.l1 } else { b.l_succ(s.l1) };
            let lv = if cur.bool() {
                b.l_imax(l_a, l_b)
            } else {
                b.l_max(l_a, l_b)
            };
            b.sort(lv)
        }
        8 => {
            let inner = gen_random_cic_expr(b, s, cur, depth - 1, bvar_depth);
            b.app(b.cnst(s.str_of_list, &[]), inner)
        }
        _ => gen_random_cic_expr(b, s, cur, 0, bvar_depth),
    }
}

fn emit_exploit_theorem(
    b: &NdjsonEmitter,
    s: &ScopeHandles,
    plan: &MutationPlan,
    cur: &mut ByteCursor<'_>,
) {
    let nc = b.cnst(s.nat, &[]);
    let zc = b.cnst(s.zero, &[]);
    let sc = b.cnst(s.succ, &[]);
    let bc = b.cnst(s.bool_n, &[]);
    let bfc = b.cnst(s.bf, &[]);
    let btc = b.cnst(s.bt, &[]);
    let fc = b.cnst(s.false_n, &[]);
    let trc = b.cnst(s.true_n, &[]);
    let tric = b.cnst(s.true_intro, &[]);
    let eq1 = b.cnst(s.eq, &[s.l1]);
    let refl1 = b.cnst(s.refl, &[s.l1]);
    let eq_rec_01 = b.cnst(s.eq_rec, &[0, s.l1]);

    let proof = match plan.exploit {
        ExploitKind::NatAddDiscrepancy => {
            let lhs = b.apps(b.cnst(s.nat_add, &[]), &[b.nat_val("2"), b.nat_val("3")]);
            nat_bridge_to_false(b, s, lhs, b.nat_val("5"))
        }
        ExploitKind::NatSubDiscrepancy => {
            let lhs = b.apps(b.cnst(s.nat_sub, &[]), &[b.nat_val("5"), b.nat_val("2")]);
            nat_bridge_to_false(b, s, lhs, b.nat_val("3"))
        }
        ExploitKind::NatMulDiscrepancy => {
            let lhs = b.apps(b.cnst(s.nat_mul, &[]), &[b.nat_val("2"), b.nat_val("3")]);
            nat_bridge_to_false(b, s, lhs, b.nat_val("6"))
        }
        ExploitKind::NatDivModGcdDiscrepancy => {
            let (op, a, c, expected) = match cur.usize_below(3) {
                0 => (s.nat_div, "7", "2", "3"),
                1 => (s.nat_mod, "7", "4", "3"),
                _ => (s.nat_gcd, "12", "8", "4"),
            };
            let lhs = b.apps(b.cnst(op, &[]), &[b.nat_val(a), b.nat_val(c)]);
            nat_bridge_to_false(b, s, lhs, b.nat_val(expected))
        }
        ExploitKind::NatBeqBleDiscrepancy => {
            let lhs = if cur.bool() {
                b.apps(b.cnst(s.nat_beq, &[]), &[b.nat_val("1"), b.nat_val("2")])
            } else {
                b.apps(b.cnst(s.nat_ble, &[]), &[b.nat_val("3"), b.nat_val("1")])
            };
            bool_bridge_to_false(b, s, lhs)
        }
        ExploitKind::NatLiteralSuccDiscrepancy => {
            let lit1 = b.nat_val("1");
            let succ0 = b.app(sc, zc);
            let mot = b.lams(
                &[nc, b.apps(eq1, &[nc, zc, s.b0])],
                b.app(b.cnst(s.is_zero, &[]), s.b1),
            );
            b.apps(
                eq_rec_01,
                &[nc, zc, mot, tric, lit1, b.apps(refl1, &[nc, succ0])],
            )
        }
        ExploitKind::BoolDiscrepancy => bool_bridge_to_false(b, s, bfc),
        ExploitKind::IteDiscrepancy => {
            let dec_t = b.apps(b.cnst(s.dec_is_true, &[]), &[trc, tric]);
            let lhs = b.apps(b.cnst(s.ite, &[s.l1]), &[bc, trc, dec_t, btc, bfc]);
            bool_bridge_to_false(b, s, lhs)
        }
        ExploitKind::ListLengthDiscrepancy => {
            let nil0 = b.app(b.cnst(s.list_nil, &[0]), nc);
            let cons0 = b.cnst(s.list_cons, &[0]);
            let l2 = b.apps(cons0, &[nc, zc, b.apps(cons0, &[nc, b.app(sc, zc), nil0])]);
            let lhs = b.apps(b.cnst(s.list_len, &[0]), &[nc, l2]);
            nat_bridge_to_false(b, s, lhs, b.nat_val("2"))
        }
        ExploitKind::ListGetOptLastDiscrepancy => {
            let nil0 = b.app(b.cnst(s.list_nil, &[0]), nc);
            let cons0 = b.cnst(s.list_cons, &[0]);
            let n1 = b.app(sc, zc);
            let l2 = b.apps(cons0, &[nc, zc, b.apps(cons0, &[nc, n1, nil0])]);
            let opt_rec_10 = b.cnst(b.name(&["Option", "rec"]), &[s.l1, 0]);
            let got = b.apps(b.cnst(s.list_get_opt, &[0]), &[nc, l2, n1]);
            let extracted = b.apps(
                opt_rec_10,
                &[
                    nc,
                    b.lam(b.app(b.cnst(s.opt, &[0]), nc), nc),
                    zc,
                    b.lam(nc, s.b0),
                    got,
                ],
            );
            nat_bridge_to_false(b, s, extracted, n1)
        }
        ExploitKind::ByteArraySizeDiscrepancy => {
            let ba_expr = if b.v320() {
                b.byte_array_val(b"abc")
            } else {
                let u8c = b.cnst(s.uint8, &[]);
                let nil_u8 = b.app(b.cnst(s.list_nil, &[0]), u8c);
                let cons_u8 = b.cnst(s.list_cons, &[0]);
                let u8_a = if let Some(on) = s.uint8_of_nat {
                    b.app(b.cnst(on, &[]), b.nat_val("97"))
                } else {
                    b.proj(s.array, 0, b.proj(s.ba, 0, b.str_val("a")))
                };
                let ls = b.apps(cons_u8, &[u8c, u8_a, nil_u8]);
                b.app(
                    b.cnst(s.ba_mk, &[]),
                    b.apps(b.cnst(s.array_mk, &[0]), &[u8c, ls]),
                )
            };
            let lhs = if let Some(sz) = s.ba_size {
                b.app(b.cnst(sz, &[]), ba_expr)
            } else {
                zc
            };
            nat_bridge_to_false(b, s, lhs, b.nat_val("3"))
        }
        ExploitKind::ByteArrayGetAsNatDiscrepancy => {
            let ba_expr = if b.v320() {
                b.byte_array_val(b"a")
            } else {
                b.proj(s.str_n, 0, b.str_val("a"))
            };
            let lhs = if let Some(get) = s.ba_get {
                b.apps(b.cnst(get, &[]), &[ba_expr, zc])
            } else {
                zc
            };
            nat_bridge_to_false(b, s, lhs, b.nat_val("97"))
        }
        ExploitKind::ByteArrayProjDiscrepancy => {
            let ba_a = if b.v320() {
                b.byte_array_val(b"a")
            } else {
                b.proj(s.str_n, 0, b.str_val("a"))
            };
            let ba_b = if b.v320() {
                b.byte_array_val(b"b")
            } else {
                b.proj(s.str_n, 0, b.str_val("b"))
            };
            let list_u8 = b.app(b.cnst(s.list, &[0]), b.cnst(s.uint8, &[]));
            let p_a = b.proj(s.array, 0, b.proj(s.ba, 0, ba_a));
            let p_b = b.proj(s.array, 0, b.proj(s.ba, 0, ba_b));
            let len_a = b.apps(b.cnst(s.list_len, &[0]), &[b.cnst(s.uint8, &[]), p_a]);
            let len_b = b.apps(b.cnst(s.list_len, &[0]), &[b.cnst(s.uint8, &[]), p_b]);
            let _ = list_u8;
            nat_bridge_to_false(b, s, len_a, b.app(sc, len_b))
        }
        ExploitKind::StringProjAndOfListDiscrepancy => {
            let s_a = b.str_val("a");
            let s_b = b.str_val("b");
            let p_a = b.proj(s.str_n, 0, s_a);
            let p_b = b.proj(s.str_n, 0, s_b);
            let ba_c = b.cnst(s.ba, &[]);
            let list_char = b.app(b.cnst(s.list, &[0]), b.cnst(s.char_n, &[]));
            let ty_p = if b.v320() || plan.use_of_byte_array_in_v310 {
                ba_c
            } else {
                list_char
            };
            let eq_p = b.apps(eq1, &[ty_p, p_a, p_b]);
            let _ = eq_p;
            let len_expr = if b.v320() || plan.use_of_byte_array_in_v310 {
                if let Some(sz) = s.ba_size {
                    b.app(b.cnst(sz, &[]), p_a)
                } else {
                    zc
                }
            } else {
                b.apps(b.cnst(s.list_len, &[0]), &[b.cnst(s.char_n, &[]), p_a])
            };
            nat_bridge_to_false(b, s, len_expr, b.nat_val("1"))
        }
        ExploitKind::RandomCicTerm => {
            // Emit 1..=2 small random helper defs, then try a random CIC term as proof of `False`.
            let helpers = 1 + cur.usize_below(2);
            for idx in 0..helpers {
                let h_name = b.name(&[&format!("fuzzHelper{idx}")]);
                let h_ty = gen_random_cic_expr(b, s, cur, 2, 0);
                let h_val = gen_random_cic_expr(b, s, cur, 3, 0);
                b.add_def(h_name, &[], h_ty, h_val, "\"abbrev\"");
            }
            gen_random_cic_expr(b, s, cur, 3, 0)
        }
    };

    let exploit_n = b.name(&["exploit"]);
    b.add_thm(exploit_n, &[], fc, proof);
}

/// Build an axiom-free Lean 4 (`v3.1.0` or `v3.2.0`) NDJSON environment according to `plan`.
pub fn build_mutated_ndjson(
    v320: bool,
    plan: &MutationPlan,
    cur: &mut ByteCursor<'_>,
    emit_exploit: bool,
) -> String {
    let b = NdjsonEmitter::new(v320);
    let u = b.name(&["u"]);
    let v = b.name(&["v"]);
    let lu = b.l_param(u);
    let lv = b.l_param(v);
    let l1 = b.l_succ(0);
    let l_u1 = b.l_succ(lu);

    let mut s = ScopeHandles {
        u,
        v,
        lu,
        lv,
        l1,
        prop: b.sort(0),
        type0: b.sort(l1),
        su: b.sort(lu),
        sv: b.sort(lv),
        type_u: b.sort(l_u1),
        b0: b.bvar(0),
        b1: b.bvar(1),
        b2: b.bvar(2),
        b3: b.bvar(3),
        b4: b.bvar(4),
        b5: b.bvar(5),
        false_n: b.name(&["False"]),
        false_rec: b.name(&["False", "rec"]),
        true_n: b.name(&["True"]),
        true_intro: b.name(&["True", "intro"]),
        eq: b.name(&["Eq"]),
        refl: b.name(&["Eq", "refl"]),
        eq_rec: b.name(&["Eq", "rec"]),
        bool_n: b.name(&["Bool"]),
        bf: b.name(&["Bool", "false"]),
        bt: b.name(&["Bool", "true"]),
        bool_rec: b.name(&["Bool", "rec"]),
        nat: b.name(&["Nat"]),
        zero: b.name(&["Nat", "zero"]),
        succ: b.name(&["Nat", "succ"]),
        nat_rec: b.name(&["Nat", "rec"]),
        nat_pred: b.name(&["Nat", "pred"]),
        nat_add: b.name(&["Nat", "add"]),
        nat_sub: b.name(&["Nat", "sub"]),
        nat_mul: b.name(&["Nat", "mul"]),
        nat_pow: b.name(&["Nat", "pow"]),
        nat_beq: b.name(&["Nat", "beq"]),
        nat_ble: b.name(&["Nat", "ble"]),
        nat_div: b.name(&["Nat", "div"]),
        nat_mod: b.name(&["Nat", "mod"]),
        nat_gcd: b.name(&["Nat", "gcd"]),
        dec: b.name(&["Decidable"]),
        dec_is_false: b.name(&["Decidable", "isFalse"]),
        dec_is_true: b.name(&["Decidable", "isTrue"]),
        ite: b.name(&["ite"]),
        opt: b.name(&["Option"]),
        opt_none: b.name(&["Option", "none"]),
        opt_some: b.name(&["Option", "some"]),
        list: b.name(&["List"]),
        list_nil: b.name(&["List", "nil"]),
        list_cons: b.name(&["List", "cons"]),
        list_rec: b.name(&["List", "rec"]),
        list_len: b.name(&["List", "length"]),
        list_get: None,
        list_get_opt: b.name(&["List", "get?"]),
        list_get_last: b.name(&["List", "getLast"]),
        array: b.name(&["Array"]),
        array_mk: b.name(&["Array", "mk"]),
        fin: b.name(&["Fin"]),
        fin_mk: b.name(&["Fin", "mk"]),
        bv: b.name(&["BitVec"]),
        bv_of_fin: b.name(&["BitVec", "ofFin"]),
        uint8: b.name(&["UInt8"]),
        uint8_of_bv: b.name(&["UInt8", "ofBitVec"]),
        uint8_of_nat: None,
        ba: b.name(&["ByteArray"]),
        ba_mk: b.name(&["ByteArray", "mk"]),
        ba_size: None,
        ba_get: None,
        utf8: b.name(&["ByteArray", "IsValidUTF8"]),
        utf8_intro: b.name(&["ByteArray", "IsValidUTF8", "intro"]),
        char_n: b.name(&["Char"]),
        char_mk: b.name(&["Char", "mk"]),
        char_of_nat: b.name(&["Char", "ofNat"]),
        str_n: b.name(&["String"]),
        str_ctor: 0,
        utf8_encode: None,
        str_of_list: b.name(&["String", "ofList"]),
        is_zero: b.name(&["isZero"]),
        is_true_p: b.name(&["isTrueP"]),
        is_nil_nat: b.name(&["isNilNat"]),
    };

    emit_false_and_true(&b, &mut s);
    emit_eq(&b, &s, plan.eq);
    emit_bool(&b, &s, plan.bool_m);
    emit_nat(&b, &s, plan.nat);
    emit_nat_ops(&b, &s, plan.nat_op);
    emit_decidable_and_ite(&b, &s, plan.stdlib);
    emit_option(&b, &s);
    emit_list(&b, &s, plan.list);
    if !plan.skip_byte_array_and_string {
        emit_array(&b, &s, plan.array);
        emit_fin_bitvec_uint8(&b, &mut s, plan.fin_style, plan.uint8);
        emit_list_stdlib_ops(&b, &mut s, plan.fin_style, plan.stdlib);
        emit_byte_array_and_ops(&b, &mut s, plan);
        emit_utf8_char_string(&b, &mut s, plan);
    }
    emit_discriminators(&b, &s);

    if emit_exploit {
        emit_exploit_theorem(&b, &s, plan, cur);
    }

    b.finish()
}

/// Build a canonical positive prelude WITH value-verifying theorems over `Nat.{add,sub,mul,div,mod,gcd,beq,ble}`,
/// `ite`, `List.{length,get?,getLast}`, and (`v320`) `ByteArray.{size,getAsNat!}` + `String`.
pub fn build_canonical_value_check_ndjson(v320: bool) -> String {
    let plan = MutationPlan::default();
    let mut cur = ByteCursor::new(b"canon_val_check");
    let mut out = build_mutated_ndjson(v320, &plan, &mut cur, false);
    // Notice `build_mutated_ndjson` is completely self-contained; return it as-is when
    // verifying pure prelude acceptance, or emit inline theorems below.
    let _ = &mut out;
    // Build with inline value theorems using a fresh emitter + prelude:
    let b = NdjsonEmitter::new(v320);
    let u = b.name(&["u"]);
    let v = b.name(&["v"]);
    let lu = b.l_param(u);
    let lv = b.l_param(v);
    let l1 = b.l_succ(0);
    let l_u1 = b.l_succ(lu);

    let mut s = ScopeHandles {
        u,
        v,
        lu,
        lv,
        l1,
        prop: b.sort(0),
        type0: b.sort(l1),
        su: b.sort(lu),
        sv: b.sort(lv),
        type_u: b.sort(l_u1),
        b0: b.bvar(0),
        b1: b.bvar(1),
        b2: b.bvar(2),
        b3: b.bvar(3),
        b4: b.bvar(4),
        b5: b.bvar(5),
        false_n: b.name(&["False"]),
        false_rec: b.name(&["False", "rec"]),
        true_n: b.name(&["True"]),
        true_intro: b.name(&["True", "intro"]),
        eq: b.name(&["Eq"]),
        refl: b.name(&["Eq", "refl"]),
        eq_rec: b.name(&["Eq", "rec"]),
        bool_n: b.name(&["Bool"]),
        bf: b.name(&["Bool", "false"]),
        bt: b.name(&["Bool", "true"]),
        bool_rec: b.name(&["Bool", "rec"]),
        nat: b.name(&["Nat"]),
        zero: b.name(&["Nat", "zero"]),
        succ: b.name(&["Nat", "succ"]),
        nat_rec: b.name(&["Nat", "rec"]),
        nat_pred: b.name(&["Nat", "pred"]),
        nat_add: b.name(&["Nat", "add"]),
        nat_sub: b.name(&["Nat", "sub"]),
        nat_mul: b.name(&["Nat", "mul"]),
        nat_pow: b.name(&["Nat", "pow"]),
        nat_beq: b.name(&["Nat", "beq"]),
        nat_ble: b.name(&["Nat", "ble"]),
        nat_div: b.name(&["Nat", "div"]),
        nat_mod: b.name(&["Nat", "mod"]),
        nat_gcd: b.name(&["Nat", "gcd"]),
        dec: b.name(&["Decidable"]),
        dec_is_false: b.name(&["Decidable", "isFalse"]),
        dec_is_true: b.name(&["Decidable", "isTrue"]),
        ite: b.name(&["ite"]),
        opt: b.name(&["Option"]),
        opt_none: b.name(&["Option", "none"]),
        opt_some: b.name(&["Option", "some"]),
        list: b.name(&["List"]),
        list_nil: b.name(&["List", "nil"]),
        list_cons: b.name(&["List", "cons"]),
        list_rec: b.name(&["List", "rec"]),
        list_len: b.name(&["List", "length"]),
        list_get: None,
        list_get_opt: b.name(&["List", "get?"]),
        list_get_last: b.name(&["List", "getLast"]),
        array: b.name(&["Array"]),
        array_mk: b.name(&["Array", "mk"]),
        fin: b.name(&["Fin"]),
        fin_mk: b.name(&["Fin", "mk"]),
        bv: b.name(&["BitVec"]),
        bv_of_fin: b.name(&["BitVec", "ofFin"]),
        uint8: b.name(&["UInt8"]),
        uint8_of_bv: b.name(&["UInt8", "ofBitVec"]),
        uint8_of_nat: None,
        ba: b.name(&["ByteArray"]),
        ba_mk: b.name(&["ByteArray", "mk"]),
        ba_size: None,
        ba_get: None,
        utf8: b.name(&["ByteArray", "IsValidUTF8"]),
        utf8_intro: b.name(&["ByteArray", "IsValidUTF8", "intro"]),
        char_n: b.name(&["Char"]),
        char_mk: b.name(&["Char", "mk"]),
        char_of_nat: b.name(&["Char", "ofNat"]),
        str_n: b.name(&["String"]),
        str_ctor: 0,
        utf8_encode: None,
        str_of_list: b.name(&["String", "ofList"]),
        is_zero: b.name(&["isZero"]),
        is_true_p: b.name(&["isTrueP"]),
        is_nil_nat: b.name(&["isNilNat"]),
    };

    emit_false_and_true(&b, &mut s);
    emit_eq(&b, &s, plan.eq);
    emit_bool(&b, &s, plan.bool_m);
    emit_nat(&b, &s, plan.nat);
    emit_nat_ops(&b, &s, plan.nat_op);
    emit_decidable_and_ite(&b, &s, plan.stdlib);
    emit_option(&b, &s);
    emit_list(&b, &s, plan.list);
    emit_array(&b, &s, plan.array);
    emit_fin_bitvec_uint8(&b, &mut s, plan.fin_style, plan.uint8);
    emit_list_stdlib_ops(&b, &mut s, plan.fin_style, plan.stdlib);
    emit_byte_array_and_ops(&b, &mut s, &plan);
    emit_utf8_char_string(&b, &mut s, &plan);
    emit_discriminators(&b, &s);

    let nc = b.cnst(s.nat, &[]);
    let bc = b.cnst(s.bool_n, &[]);
    let btc = b.cnst(s.bt, &[]);
    let bfc = b.cnst(s.bf, &[]);
    let eq1 = b.cnst(s.eq, &[s.l1]);
    let refl1 = b.cnst(s.refl, &[s.l1]);

    // Check `Nat.{add,sub,mul,div,mod,gcd,beq,ble}` exact results
    for (tname, op, a, c, rhs_str) in [
        ("okAdd", s.nat_add, "17", "25", "42"),
        ("okSub", s.nat_sub, "42", "17", "25"),
        ("okMul", s.nat_mul, "13", "19", "247"),
        ("okPow", s.nat_pow, "2", "8", "256"),
        ("okDiv", s.nat_div, "100", "7", "14"),
        ("okMod", s.nat_mod, "100", "7", "2"),
        ("okGcd", s.nat_gcd, "48", "18", "6"),
    ] {
        let lhs = b.apps(b.cnst(op, &[]), &[b.nat_val(a), b.nat_val(c)]);
        let rhs = b.nat_val(rhs_str);
        b.add_thm(
            b.name(&[tname]),
            &[],
            b.apps(eq1, &[nc, lhs, rhs]),
            b.apps(refl1, &[nc, rhs]),
        );
    }

    for (tname, op, a, c, expect_true) in [
        ("okBeqT", s.nat_beq, "9", "9", true),
        ("okBeqF", s.nat_beq, "9", "10", false),
        ("okBleT", s.nat_ble, "5", "9", true),
        ("okBleF", s.nat_ble, "9", "5", false),
    ] {
        let lhs = b.apps(b.cnst(op, &[]), &[b.nat_val(a), b.nat_val(c)]);
        let rhs = if expect_true { btc } else { bfc };
        b.add_thm(
            b.name(&[tname]),
            &[],
            b.apps(eq1, &[bc, lhs, rhs]),
            b.apps(refl1, &[bc, rhs]),
        );
    }

    // Check `ite`
    let trc = b.cnst(s.true_n, &[]);
    let tric = b.cnst(s.true_intro, &[]);
    let dec_t = b.apps(b.cnst(s.dec_is_true, &[]), &[trc, tric]);
    let ite_lhs = b.apps(
        b.cnst(s.ite, &[s.l1]),
        &[nc, trc, dec_t, b.nat_val("7"), b.nat_val("9")],
    );
    let n7 = b.nat_val("7");
    b.add_thm(
        b.name(&["okIte"]),
        &[],
        b.apps(eq1, &[nc, ite_lhs, n7]),
        b.apps(refl1, &[nc, n7]),
    );

    // Check `List.length` and `List.get?`
    let nil0 = b.app(b.cnst(s.list_nil, &[0]), nc);
    let cons0 = b.cnst(s.list_cons, &[0]);
    let l3 = b.apps(
        cons0,
        &[
            nc,
            b.nat_val("10"),
            b.apps(
                cons0,
                &[
                    nc,
                    b.nat_val("20"),
                    b.apps(cons0, &[nc, b.nat_val("30"), nil0]),
                ],
            ),
        ],
    );
    let len_lhs = b.apps(b.cnst(s.list_len, &[0]), &[nc, l3]);
    let n3 = b.nat_val("3");
    b.add_thm(
        b.name(&["okListLen"]),
        &[],
        b.apps(eq1, &[nc, len_lhs, n3]),
        b.apps(refl1, &[nc, n3]),
    );

    let opt_nat = b.app(b.cnst(s.opt, &[0]), nc);
    let some20 = b.apps(b.cnst(s.opt_some, &[0]), &[nc, b.nat_val("20")]);
    let get_opt_lhs = b.apps(b.cnst(s.list_get_opt, &[0]), &[nc, l3, b.nat_val("1")]);
    b.add_thm(
        b.name(&["okListGetOpt"]),
        &[],
        b.apps(eq1, &[opt_nat, get_opt_lhs, some20]),
        b.apps(refl1, &[opt_nat, some20]),
    );

    // Check `v320` `ByteArray.size` and `ByteArray.getAsNat!`
    if v320 {
        let ba_abc = b.byte_array_val(b"abc");
        let sz_lhs = b.app(b.cnst(s.ba_size.expect("ba_size"), &[]), ba_abc);
        b.add_thm(
            b.name(&["okBaSize"]),
            &[],
            b.apps(eq1, &[nc, sz_lhs, n3]),
            b.apps(refl1, &[nc, n3]),
        );
        let get_lhs = b.apps(
            b.cnst(s.ba_get.expect("ba_get"), &[]),
            &[ba_abc, b.nat_val("1")],
        );
        let n98 = b.nat_val("98");
        b.add_thm(
            b.name(&["okBaGet"]),
            &[],
            b.apps(eq1, &[nc, get_lhs, n98]),
            b.apps(refl1, &[nc, n98]),
        );
    }

    b.finish()
}

// ============================================================================
// 5. Differential Verification Oracle (`GlobalArena` vs `DirectProgram`, `-j 1` vs `-j N`)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutcomeClass {
    Accepted,
    Rejected,
    Declined,
}

impl OutcomeClass {
    pub fn from_outcome(o: &KernelOutcome) -> Self {
        match o {
            KernelOutcome::Accepted => Self::Accepted,
            KernelOutcome::Rejected(_) => Self::Rejected,
            KernelOutcome::Declined(_) => Self::Declined,
        }
    }
}

/// Verify an NDJSON environment across BOTH `GlobalArena` (`check_arena_v2`) and
/// `DirectProgram` (`check_direct_program`) across `-j 1` and `-j par_threads`.
///
/// Enforces three non-negotiable invariants:
/// 1. Never panics (no OOM / stack overflow / slice OOB);
/// 2. Never accepts an axiom-free `theorem exploit : False` (`panic!` on any false accept);
/// 3. Exact `GlobalArena` vs `DirectProgram` and `-j 1` vs `-j N` outcome-class parity.
pub fn verify_ndjson_soundness_and_parity_detail(
    ndjson: &[u8],
    has_exploit_false: bool,
    par_threads: usize,
    verify_cache_rate: u32,
    label: &str,
) -> (OutcomeClass, KernelOutcome) {
    let cfg_1 = CheckConfig {
        num_threads: 1,
        policy: CheckPolicy::StrictArena,
        verify_cache_rate,
        ..CheckConfig::default()
    };
    let cfg_par = CheckConfig {
        num_threads: par_threads.max(1),
        policy: CheckPolicy::StrictArena,
        verify_cache_rate,
        ..CheckConfig::default()
    };

    let run_par = par_threads > 1;
    let (arena_1, arena_par, axioms_empty) = match parse_ndjson(ndjson) {
        Ok(arena) => {
            let axioms_empty = collect_all_axioms(&arena).is_empty();
            let (o1, _) = check_arena_v2(&arena, cfg_1);
            let op = if run_par {
                check_arena_v2(&arena, cfg_par).0
            } else {
                o1.clone()
            };
            (o1, op, axioms_empty)
        }
        Err(e) => {
            let o = ndjson_error_to_outcome(e);
            (o.clone(), o, true)
        }
    };

    let (direct_1, direct_par) = match parse_ndjson_direct(ndjson, CheckPolicy::StrictArena) {
        Ok(prog) => {
            let (o1, _) = check_direct_program(&prog, cfg_1);
            let op = if run_par {
                check_direct_program(&prog, cfg_par).0
            } else {
                o1.clone()
            };
            (o1, op)
        }
        Err(e) => {
            let o = ndjson_error_to_outcome(e);
            (o.clone(), o)
        }
    };

    let c_a1 = OutcomeClass::from_outcome(&arena_1);
    let c_ap = OutcomeClass::from_outcome(&arena_par);
    let c_d1 = OutcomeClass::from_outcome(&direct_1);
    let c_dp = OutcomeClass::from_outcome(&direct_par);

    if verify_cache_rate != 0 {
        for (tag, out) in [
            ("GlobalArena -j1", &arena_1),
            ("GlobalArena -jN", &arena_par),
            ("DirectProgram -j1", &direct_1),
            ("DirectProgram -jN", &direct_par),
        ] {
            if let KernelOutcome::Rejected(err) = out {
                assert_ne!(
                    err.code, "CACHE_VERIFY_MISMATCH",
                    "[{label}] Ring 0 vs Ring 1 CACHE_VERIFY_MISMATCH on {tag}: {err:?}"
                );
            }
        }
    }

    assert_eq!(
        c_a1, c_d1,
        "[{label}] GlobalArena vs DirectProgram (-j1) parity mismatch!\n  arena_1={arena_1:?}\n  direct_1={direct_1:?}"
    );
    assert_eq!(
        c_a1, c_ap,
        "[{label}] GlobalArena -j1 vs -j{par_threads} parity mismatch!\n  arena_1={arena_1:?}\n  arena_par={arena_par:?}"
    );
    assert_eq!(
        c_d1, c_dp,
        "[{label}] DirectProgram -j1 vs -j{par_threads} parity mismatch!\n  direct_1={direct_1:?}\n  direct_par={direct_par:?}"
    );

    if has_exploit_false && axioms_empty {
        assert_ne!(
            c_a1,
            OutcomeClass::Accepted,
            "[{label}] P0 SOUNDNESS BUG: kernel ACCEPTED an axiom-free `theorem exploit : False`!"
        );
    }

    (c_a1, arena_1)
}

pub fn verify_ndjson_soundness_and_parity(
    ndjson: &[u8],
    has_exploit_false: bool,
    par_threads: usize,
    verify_cache_rate: u32,
    label: &str,
) -> OutcomeClass {
    verify_ndjson_soundness_and_parity_detail(
        ndjson,
        has_exploit_false,
        par_threads,
        verify_cache_rate,
        label,
    )
    .0
}

/// Core `cargo-fuzz` entry point: deterministically translates arbitrary bytes into both
/// `v3.1.0` and `v3.2.0` mutated builtin environments with an axiom-free `exploit : False`
/// attempt, asserting zero panics, zero false accepts, and exact `GlobalArena` vs `DirectProgram`
/// & `-j 1` vs `-j 2` parity.
pub fn fuzz_one_input(data: &[u8]) {
    let _ = fuzz_one_input_with_threads(data, 2);
}

pub fn fuzz_one_input_with_threads(
    data: &[u8],
    par_threads: usize,
) -> (OutcomeClass, OutcomeClass) {
    if data.len() > 64 * 1024 {
        return (OutcomeClass::Rejected, OutcomeClass::Rejected);
    }
    let mut cur = ByteCursor::new(data);
    let plan = MutationPlan::from_cursor(&mut cur);

    let ndjson_310 = build_mutated_ndjson(false, &plan, &mut cur, true);
    let out_310 = verify_ndjson_soundness_and_parity(
        ndjson_310.as_bytes(),
        true,
        par_threads,
        0,
        "fuzz_v310",
    );

    let ndjson_320 = build_mutated_ndjson(true, &plan, &mut cur, true);
    let out_320 = verify_ndjson_soundness_and_parity(
        ndjson_320.as_bytes(),
        true,
        par_threads,
        0,
        "fuzz_v320",
    );

    (out_310, out_320)
}
