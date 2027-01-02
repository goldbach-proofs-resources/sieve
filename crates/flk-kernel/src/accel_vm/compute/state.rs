use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use num_bigint::BigUint;
use rustc_hash::{FxHashMap as Map, FxHashSet as Set};

use super::bignat_slab::BigNatSlab;
use crate::nat::{NatOp, Primitives};
use crate::nat_fast;
use crate::source::{Name, ProgramView, E};
use crate::{Check, Val, ABS, R, V};

pub(super) type T = u32;
pub(super) const KIND: u32 = 3 << 30;
pub(super) const ID_MASK: u32 = !KIND;
/// Immediate unevaluated constant reference (`Name < 2^30`).
pub(super) const SYM_TAG: u32 = 1 << 30;
/// Immediate small natural number (`0..2^30`).
pub(super) const NUM_TAG: u32 = 2 << 30;
/// Immediate evaluated 0-field constructor (`Name < 2^30`, e.g., `Bool.true`, `Nat.zero`, `List.nil`).
pub(super) const DATA0_TAG: u32 = 3 << 30;
/// Marker bit inside `Cell::Evacuated(_, _, id)` indicating the full slot chain was evacuated.
pub(super) const COPIED_ALL: u32 = 1 << 31;

pub(super) const INITIAL_CELL_THRESHOLD: usize = 1 << 17;
pub(super) const RAMP_CELL_THRESHOLD: usize = 1 << 20;
pub(super) const MAX_GC_GROWTH_STEP: usize = 4 << 20;
pub(super) const MAX_LIVE_CELLS: usize = 8_000_000;
pub(super) const MAX_CLOSED_CACHE: usize = 16_384;
pub(super) const MAX_CAPTURED_CACHE: usize = 16_384;
pub(super) const MAX_SHARE_YOUNG: usize = 2_048;
pub(super) const MAX_SHARE_AGED: usize = 2_048;
pub(super) const MAX_ANSWERS: usize = 65_536;
pub(super) const MAX_PENDING_ANSWERS: usize = 256;
pub(super) const CAP_PROBE_WINDOW: u32 = 4_096;
pub(super) const CAP_REPROBE_WINDOW: u32 = 512;
pub(super) const CAP_INITIAL_BACKOFF: u32 = 65_536;
pub(super) const CAP_MAX_BACKOFF: u32 = 1_048_576;
pub(super) const ANS_FN_SLOTS: usize = 256;
pub(super) const ANS_FN_PROBE_WINDOW: u16 = 128;
pub(super) const ANS_FN_INITIAL_BACKOFF: u32 = 4_096;
pub(super) const ANS_FN_MAX_BACKOFF: u32 = 262_144;

/// Per-function adaptive memoization state in a direct-mapped 256-slot table,
/// isolating 1-shot helpers so they never wipe or stall hot memoized functions.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct AnsFnStat {
    pub(super) name: Name,
    pub(super) probes: u16,
    pub(super) hits: u16,
    pub(super) cooldown: u32,
    pub(super) backoff: u32,
}
pub(super) const ERASED_CACHE_SIZE: usize = 2048;
pub(super) const BINARY_OPS_SIZE: usize = 1024;

/// Cross-worker immutable cache for large closed `Nat` constants (optional).
///
/// Uses a lock-free 1024-bit atomic Bloom filter ahead of a `RwLock` so 99.99% of
/// 0-arg constant lookups never touch any lock.
pub(crate) struct SharedNaturals {
    pub(super) active: AtomicBool,
    pub(super) bloom: [AtomicU64; 16],
    pub(super) store: RwLock<(usize, Map<Name, Arc<BigUint>>)>,
}

impl Default for SharedNaturals {
    fn default() -> Self {
        Self {
            active: AtomicBool::new(false),
            bloom: std::array::from_fn(|_| AtomicU64::new(0)),
            store: RwLock::new((0, Map::default())),
        }
    }
}

impl SharedNaturals {
    #[inline(always)]
    pub(super) fn bloom_slot(name: Name) -> (usize, u64) {
        let h = name.wrapping_mul(0x9e37_79b1);
        let word = (h & 15) as usize;
        let b1 = (h >> 4) & 63;
        let b2 = (h >> 10) & 63;
        (word, (1u64 << b1) | (1u64 << b2))
    }

    pub(super) fn rebuild_bloom(&self, map: &Map<Name, Arc<BigUint>>) {
        let mut bits = [0u64; 16];
        for &name in map.keys() {
            let (w, m) = Self::bloom_slot(name);
            bits[w] |= m;
        }
        for (slot, val) in self.bloom.iter().zip(bits) {
            slot.store(val, Ordering::Release);
        }
    }

    pub(super) fn get(&self, name: Name) -> Option<Arc<BigUint>> {
        if !self.active.load(Ordering::Relaxed) {
            return None;
        }
        let (word, mask) = Self::bloom_slot(name);
        if (self.bloom[word].load(Ordering::Acquire) & mask) != mask {
            return None;
        }
        self.store.read().ok()?.1.get(&name).cloned()
    }

    pub(super) fn save(&self, name: Name, n: BigUint) {
        let bytes = (n.bits() as usize).div_ceil(8);
        if bytes < 256 {
            return;
        }
        let mut val = Some(Arc::new(n));
        if let Ok(mut guard) = self.store.write() {
            if guard.0.saturating_add(bytes) <= (64 << 20) && !guard.1.contains_key(&name) {
                if let Some(arc) = val.take() {
                    guard.0 = guard.0.saturating_add(bytes);
                    guard.1.insert(name, arc);
                    let (word, mask) = Self::bloom_slot(name);
                    self.bloom[word].fetch_or(mask, Ordering::Release);
                    self.active.store(true, Ordering::Release);
                }
            }
        }
        // Drop any rejected large `BigUint` strictly after releasing the write lock.
        drop(val);
    }

    /// Evict cached entries for ephemeral `NameId`s `>= cutoff` on transactional rollback
    /// so a subsequent request reusing those `NameId`s cannot observe stale `BigUint`s.
    pub(crate) fn retain_names_below(&self, cutoff: u32) {
        if !self.active.load(Ordering::Relaxed) {
            return;
        }
        let Ok(mut guard) = self.store.write() else {
            return;
        };
        let mut removed_bytes = 0usize;
        guard.1.retain(|&name, val| {
            if name < cutoff {
                true
            } else {
                removed_bytes += (val.bits() as usize).div_ceil(8);
                false
            }
        });
        guard.0 = guard.0.saturating_sub(removed_bytes);
        self.rebuild_bloom(&guard.1);
        if guard.1.is_empty() {
            self.active.store(false, Ordering::Release);
        }
    }

    /// Evict a single constant name (e.g., if a base axiom was upgraded and then rolled back).
    pub(crate) fn remove_name(&self, name: Name) {
        if !self.active.load(Ordering::Relaxed) {
            return;
        }
        let Ok(mut guard) = self.store.write() else {
            return;
        };
        if let Some(val) = guard.1.remove(&name) {
            let bytes = (val.bits() as usize).div_ceil(8);
            guard.0 = guard.0.saturating_sub(bytes);
            self.rebuild_bloom(&guard.1);
            if guard.1.is_empty() {
                self.active.store(false, Ordering::Release);
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Fields {
    pub(super) start: u32,
    pub(super) len: u32,
}

impl Fields {
    #[inline]
    pub(super) fn slice(self, packed: &[T]) -> &[T] {
        &packed[self.start as usize..][..self.len as usize]
    }

    #[inline]
    pub(super) fn append(packed: &mut Vec<T>, xs: &[T]) -> Option<Self> {
        let start = u32::try_from(packed.len()).ok()?;
        let len = u32::try_from(xs.len()).ok()?;
        packed.extend_from_slice(xs);
        Some(Self { start, len })
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) enum Cell {
    Thunk(E, T),
    Lam(E, T),
    App(T, T),
    Proj(u32, T),
    /// 1-field constructor stored inline (field 0).
    Data1(Name, T),
    /// 2-field constructor stored inline in logical field order `(field_0, field_1)`.
    Data2(Name, T, T),
    /// 3+-field constructor with fields stored in reversed stack order in `packed`.
    Data(Name, Fields),
    /// `Quot.mk` constructor stored inline (`(quot_ctor_name, inner_val)`).
    Quot(Name, T),
    Family(Name, T),
    TypeConst(Name),
    Slot(T, T),
    Evacuated(T, T, T),
    Wide(u64),
    Big(u32),
    /// Lean 4.38 (`v320`) `ByteArray` literal handle (`(bi & ABS) != 0` indexes `p.strings` UTF-8 bytes;
    /// otherwise indexes `p.byte_arrays`).
    Bytes(u32),
    /// Symbolic bit-vector `base >> offset` (where `base` is `Cell::Big`).
    Shifted(T, u32),
    /// Fused symbolic bit-slice `(base >> offset) & ((1 << width) - 1)` (`width > 64`).
    MaskedShift(T, u32, u32),
    /// Symbolic exact power of two `1 << k`.
    Power(u32),
    /// Symbolic bitmask `(1 << k) - 1`.
    Ones(u32),
    /// Symbolic bitwise complement `((1 << width) - 1) ^ base`.
    Inverted(T, u32),
    /// Certified `Nat -> Nat` additive translation closure `λ a => Nat.add a delta`
    /// (where `delta` is a concrete `Nat` WHNF); folds iterated self-composition in O(n) steps.
    NatTrans(T),
    /// Lazy O(1) snoc list `List.concat xs elem` (`(xs, elem, known_len)` where `known_len > 0`
    /// certifies a finite `List.nil`-rooted spine of exact length `known_len`, and `0` means unknown).
    ListSnoc(T, T, u32),
    Alias(T),
    Moved(T),
    Busy,
    Empty,
}

const _: () = assert!(std::mem::size_of::<Cell>() == 16);

#[derive(Clone, Copy, Debug)]
pub(super) enum Control {
    Atom(T),
    Code(E, T),
}

#[derive(Clone, Copy, Debug)]
pub(super) enum Need {
    Update,
    Observe(Name),
    Succ,
    Left(NatOp),
    Right(NatOp, T),
    Project(u32),
    Rec(u32),
    Quot,
    KLeft,
    FieldLeft(T),
    KRight(T),
    TemplateSwitch(u32),
    /// Complete a memoized monomorphic call in `self.s.answers` (`pending_answers[idx]`).
    Answer(u32),
    /// Verified `ite` waiting on 2-ctor `Decidable` (`isTrue`/`isFalse`).
    StdlibIteTwoCtor,
    /// Verified `ite` waiting on 1-ctor structure `Decidable.intro`.
    StdlibIteStruct(Name),
    /// Verified `ite` waiting on `Bool` field 0 of `Decidable.intro`.
    StdlibIteBool,
    /// Verified `dite` waiting on 2-ctor `Decidable` (`isTrue`/`isFalse`).
    StdlibDiteTwoCtor,
    /// Verified `dite` waiting on 1-ctor structure `Decidable.intro`.
    StdlibDiteStruct(Name),
    /// Verified `dite` waiting on `Bool` field 0 of `Decidable.intro`.
    StdlibDiteBool,
    /// Verified `List.length` continuing after forcing a list spine thunk.
    StdlibListLen(u32),
    /// Verified `List.get?` / `List.get?Internal` waiting on `idx : Nat`.
    StdlibListGetOptIdx,
    /// Verified `List.get?` / `List.get?Internal` continuing after forcing a list spine thunk.
    StdlibListGetOptWalk(u32),
    /// Verified `List.get` waiting on `Fin.mk idx pf`.
    StdlibListGetFin,
    /// Verified `List.get` waiting on `idx : Nat` extracted from `Fin.mk`.
    StdlibListGetIdx,
    /// Verified `List.get` continuing after forcing a list spine thunk.
    StdlibListGetWalk(u32),
    /// Verified `List.getLast` continuing after forcing a list spine thunk (`prev_hd` is GC-rooted).
    StdlibListLast(T),
    /// Flattening a `Cell::ListSnoc` chain after forcing its base spine thunk (`deep_id` is GC-rooted;
    /// `orig` stays on top of `self.s.args`).
    FlattenListSnoc(T),
    /// Verified `List.set` waiting on `idx : Nat` (`v` and `l` stay on `self.s.args`).
    StdlibListSetIdx,
    /// Verified `List.set` continuing after forcing a list spine thunk (`[h_0..h_{k-1}, orig, v, NUM_TAG|k]`
    /// stay on `self.s.args`).
    StdlibListSetWalk(u32),
    /// Verified `Nat.log2` waiting on `n : Nat`.
    StdlibNatLog2,
    /// Certified Lean 4.38 (`v320`) `ByteArray.size` waiting on its `ByteArray` argument
    /// (payload stores `rhs` for fallback when argument reduces to a non-literal `ByteArray.mk`).
    ByteArraySize(E),
    /// Certified Lean 4.38 (`v320`) `ByteArray.getAsNat!` waiting on its `ByteArray` argument
    /// (index stays on `self.s.args`; payload stores `rhs` for fallback on non-literal `ByteArray`).
    ByteArrayGetArr(E),
    /// Certified Lean 4.38 (`v320`) `ByteArray.getAsNat!` with literal `Bytes(bi)` waiting on `idx : Nat`.
    ByteArrayGetIdx(u32),
    /// Scaling a base `Nat` translation delta by `mult_t = k^n` to form `Cell::NatTrans(d * mult)`.
    NatTransScale(T),
}

const _: () = assert!(std::mem::size_of::<Need>() == 8);

pub(super) struct Frame {
    pub(super) need: Need,
    pub(super) base: usize,
    pub(super) update: T,
}

pub(super) enum RecFields {
    Empty,
    One(T),
    Two(T, T),
    Packed(Fields),
}

impl RecFields {
    #[inline(always)]
    pub(super) fn len(&self) -> usize {
        match self {
            Self::Empty => 0,
            Self::One(_) => 1,
            Self::Two(_, _) => 2,
            Self::Packed(f) => f.len as usize,
        }
    }
}

pub(super) enum Scalar {
    Small(u64),
    Big(BigUint),
    Bool(bool),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DisjointStatus {
    Disjoint,
    Equal,
    Unknown,
}

#[inline(always)]
pub(super) fn encode_binop_tag(op: Option<NatOp>) -> u8 {
    match op {
        None => 1,
        Some(NatOp::Add) => 2,
        Some(NatOp::Sub) => 3,
        Some(NatOp::Mul) => 4,
        Some(NatOp::Pow) => 5,
        Some(NatOp::Div) => 6,
        Some(NatOp::Mod) => 7,
        Some(NatOp::Gcd) => 8,
        Some(NatOp::Beq) => 9,
        Some(NatOp::Ble) => 10,
        Some(NatOp::And) => 11,
        Some(NatOp::Or) => 12,
        Some(NatOp::Xor) => 13,
        Some(NatOp::Shl) => 14,
        Some(NatOp::Shr) => 15,
    }
}

#[inline(always)]
pub(super) fn decode_binop_tag(tag: u8) -> Option<Option<NatOp>> {
    match tag {
        0 => None,
        1 => Some(None),
        2 => Some(Some(NatOp::Add)),
        3 => Some(Some(NatOp::Sub)),
        4 => Some(Some(NatOp::Mul)),
        5 => Some(Some(NatOp::Pow)),
        6 => Some(Some(NatOp::Div)),
        7 => Some(Some(NatOp::Mod)),
        8 => Some(Some(NatOp::Gcd)),
        9 => Some(Some(NatOp::Beq)),
        10 => Some(Some(NatOp::Ble)),
        11 => Some(Some(NatOp::And)),
        12 => Some(Some(NatOp::Or)),
        13 => Some(Some(NatOp::Xor)),
        14 => Some(Some(NatOp::Shl)),
        15 => Some(Some(NatOp::Shr)),
        _ => None,
    }
}

/// Multi-variable body-sharing key (`1..=4` free variables, zero `OPEN_LEVELS`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct ShareKey {
    pub(super) e: E,
    pub(super) len: u8,
    pub(super) vals: [T; 4],
}

/// Bounded monomorphic call memoization key (`1..=4` ready arguments, zero `OPEN_LEVELS`).
/// `objs` encodes up to two live WHNF heap object arguments as `(arg_pos << 30) | heap_id` (`0` = none);
/// `atoms` packs immediate `NUM_TAG`/`DATA0_TAG` arguments and canonical `Fin.mk imm 0` (`SYM_TAG | imm`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct AnswerKey {
    pub(super) name: Name,
    pub(super) objs: [u32; 2],
    pub(super) atoms: [u32; 4],
    pub(super) arity: u8,
}

/// Structurally + symbolically verified stdlib shortcut (never trusts names alone).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum StdlibOp {
    IteTwoCtor,
    IteStruct(Name),
    DiteTwoCtor,
    DiteStruct(Name),
    ListLength,
    ListGet,
    ListGetBang,
    ListGetOpt,
    ListGetLast,
    ListConcat,
    ListSet,
    NatLog2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DecidableShape {
    TwoCtor,
    Struct(Name),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SymMode {
    None,
    /// `resolve_binary` symbolic probe for binary typeclass wrappers (`HAdd.hAdd`, etc.).
    BinOp,
    /// `#342`-hardened universal symbolic induction probe for stdlib primitives.
    Stdlib,
}

/// Per-worker cache of dynamically probed binary operators, `Nat`-wrapper constructors,
/// and structurally+symbolically verified stdlib primitives.
/// Never trusts names alone; every entry is verified against the actual registered definitions
/// strictly below `limit`.
#[derive(Debug)]
pub(super) struct VerifiedPrims {
    /// Direct-mapped 1024-slot self-evicting table `(expr_id, min_limit, tag)` (empty for symbolic probes).
    pub(super) binary_ops: Box<[(E, u32, u8)]>,
    /// Cached `nat_wrapper_fields` metadata per constructor `Name`:
    /// `(min_limit, Some(logical_data_field_idx) | None)`.
    pub(super) nat_wrappers: Map<Name, (u32, Option<usize>)>,
    /// Verified stdlib primitives `(min_limit, Option<StdlibOp>)` keyed by `Name`.
    pub(super) stdlib_ops: Map<Name, (u32, Option<StdlibOp>)>,
}

impl VerifiedPrims {
    pub(super) fn new_empty() -> Self {
        Self {
            binary_ops: Box::new([]),
            nat_wrappers: Map::default(),
            stdlib_ops: Map::default(),
        }
    }
}

impl Default for VerifiedPrims {
    fn default() -> Self {
        Self {
            binary_ops: vec![(0u32, 0u32, 0u8); BINARY_OPS_SIZE].into_boxed_slice(),
            nat_wrappers: Map::default(),
            stdlib_ops: Map::default(),
        }
    }
}

pub(super) const MAX_TCO_REGS: usize = 64;
pub(super) const UNUSED_REG: u16 = u16::MAX;
pub(super) const MAX_COMPILED_DEFS: usize = 2_048;
pub(super) const MAX_COMPILED_OPS: usize = 32_768;
pub(super) const MAX_COMPILED_BLOCKS: usize = 8_192;
pub(super) const MAX_COMPILED_ARMS: usize = 16_384;
pub(super) const MAX_COMPILED_SWITCHES: usize = 4_096;
pub(super) const TEMPLATE_FAST_SLOTS: usize = 2_048;
pub(super) const TEMPLATE_LAM_FAST_SLOTS: usize = 512;
pub(super) const TEMPLATE_UNCOMPILABLE: u32 = u32::MAX;

/// Compact `<= 16`-byte DAG bytecode instruction executed inside a compiled `Def` template.
///
/// Every non-tail operation preserves exact call-by-need laziness: constructors and literals
/// build WHNF cells, `Proj`/`NatBin`/`NatSucc` execute inline ONLY when operands are already
/// WHNF and allocate lazy cells otherwise, and `Lam`/`Thunk`/`App`/`AppConst` never force.
#[derive(Clone, Copy, Debug)]
pub(super) enum TemplateOp {
    /// Immediate `T` (`0`, `NUM_TAG | k`, `DATA0_TAG | ctor`, `SYM_TAG | name`).
    Imm(T),
    /// Closed source expression (`uses & BVAR_MASK == 0`): loads `TAG_NAT`/`TAG_STR` or shares via `s.closed`.
    Closed(E),
    /// 1-field constructor `Cell::Data1(ctor, regs[f0])`.
    Data1(Name, u16),
    /// 2-field constructor `Cell::Data2(ctor, regs[f0], regs[f1])`.
    Data2(Name, u16, u16),
    /// 3+-field constructor `Cell::Data(ctor, fields)` using `reg_args[start..+len]` (stored reversed).
    Data(Name, u32, u16),
    /// Lazy-or-inline projection `idx` from `regs[src]`.
    Proj(u32, u16),
    /// Lazy-or-inline binary `Nat` op on `(regs[a], regs[b])` with fallback `SYM_TAG | name`.
    NatBin(Name, NatOp, u16, u16),
    /// Lazy-or-inline `Nat.succ` on `regs[a]` with fallback `SYM_TAG | name`.
    NatSucc(Name, u16),
    /// Lazy application `Cell::App(regs[f], regs[x])`.
    App(u16, u16),
    /// Lazy multi-arg application of `SYM_TAG | name` to `reg_args[start..+len]`.
    AppConst(Name, u32, u16),
    /// Lambda closure `Cell::Lam(body_e, env)` with `env_meta = (idem_tag << 8) | env_len`.
    /// When `idem_tag != 0`, `fn_reg = idem_tag - 1` is the sole runtime-live captured function
    /// of an idempotent eta/proof-erasing wrapper: if `deref(regs[fn_reg])` is already
    /// `Cell::Lam(body_e, _)`, reuse it in O(1) without growing an O(n) closure chain.
    Lam(E, u32, u16),
    /// Lazy thunk `Cell::Thunk(e, env)` with `env` built from `reg_args[start..+len]`.
    Thunk(E, u32, u16),
    /// Let-bound thunk routed through two-generation `BodySharing` (`make_let_thunk`).
    LetThunk(E, u32, u16),
}

const _: () = assert!(std::mem::size_of::<TemplateOp>() == 12);

#[derive(Clone, Copy, Debug)]
pub(super) enum TemplateTail {
    Return(u16),
    CallReg {
        fn_reg: u16,
        args_start: u32,
        args_len: u16,
    },
    CallConst {
        name: Name,
        args_start: u32,
        args_len: u16,
    },
    TailNatBin {
        op: NatOp,
        a: u16,
        b: u16,
    },
    TailNatSucc(u16),
    TailProj {
        idx: u32,
        src: u16,
    },
    SwitchRec(u32),
    SwitchCallConst {
        switch_id: u32,
        name: Name,
        args_start: u32,
        args_len: u16,
    },
    SwitchCallReg {
        switch_id: u32,
        fn_reg: u16,
        args_start: u32,
        args_len: u16,
    },
}

#[derive(Clone, Copy, Debug)]
pub(super) struct SwitchArm {
    pub(super) ctor: Name,
    pub(super) fields: u16,
    pub(super) field_dst_reg: u16,
    pub(super) block: u32,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct TemplateSwitch {
    pub(super) major_reg: u16,
    pub(super) cap_start: u32,
    pub(super) cap_len: u16,
    pub(super) arms_start: u32,
    pub(super) arms_len: u16,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct TemplateBlock {
    pub(super) base_reg: u16,
    pub(super) ops_start: u32,
    pub(super) ops_len: u16,
    pub(super) tail: TemplateTail,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct CompiledDef {
    pub(super) arity: u16,
    pub(super) min_limit: u32,
    pub(super) entry_block: u32,
    pub(super) need_can_nat: bool,
    pub(super) need_can_bool: bool,
    pub(super) need_string_canonical: bool,
    pub(super) need_byte_array_valid: bool,
    pub(super) memoizable: bool,
}

#[derive(Clone, Copy, Debug)]
pub(super) enum TemplateLookup {
    Compiled(u32),
    Uncompilable,
    Unknown,
}

/// Per-worker lazily compiled `Def` bytecode templates for `compute.rs`.
/// Cleared in `ComputeScratch::clear_for_new_program()` and strictly guarded by `min_limit`
/// + scope flags (`can_nat`, `can_bool`, `string_canonical`).
pub(super) struct TemplateStore {
    /// Direct-mapped 2048-slot L1 index `(name, entry)` where `entry == 0` is empty,
    /// `TEMPLATE_UNCOMPILABLE` is permanently skipped, and `1..` indexes `defs[entry - 1]`.
    pub(super) fast_index: Box<[(Name, u32)]>,
    /// Direct-mapped 512-slot L1 index `((body_e << 8) | env_len, entry)` for hot `Cell::Lam` calls.
    pub(super) lam_fast_index: Box<[(u64, u32)]>,
    pub(super) by_name: Map<Name, u32>,
    /// Compiled hot anonymous `Cell::Lam(body_e, env)` closures keyed by `(body_e, env_len)`.
    pub(super) lam_by_body: Map<(E, u8), u32>,
    pub(super) lam_hits: Map<(E, u8), u8>,
    pub(super) defs: Vec<CompiledDef>,
    pub(super) blocks: Vec<TemplateBlock>,
    pub(super) ops: Vec<TemplateOp>,
    pub(super) switches: Vec<TemplateSwitch>,
    pub(super) arms: Vec<SwitchArm>,
    pub(super) reg_args: Vec<u16>,
}

impl Default for TemplateStore {
    fn default() -> Self {
        Self {
            fast_index: vec![(0u32, 0u32); TEMPLATE_FAST_SLOTS].into_boxed_slice(),
            lam_fast_index: vec![(0u64, 0u32); TEMPLATE_LAM_FAST_SLOTS].into_boxed_slice(),
            by_name: Map::default(),
            lam_by_body: Map::default(),
            lam_hits: Map::default(),
            defs: Vec::new(),
            blocks: Vec::new(),
            ops: Vec::new(),
            switches: Vec::new(),
            arms: Vec::new(),
            reg_args: Vec::new(),
        }
    }
}

impl TemplateStore {
    #[inline(always)]
    pub(super) fn fast_slot(name: Name) -> usize {
        (name.wrapping_mul(0x9e37_79b1) >> 21) as usize
    }

    #[inline(always)]
    pub(super) fn lam_fast_key(body_e: E, env_len: u8) -> u64 {
        (u64::from(body_e) << 8) | u64::from(env_len)
    }

    #[inline(always)]
    pub(super) fn lam_fast_slot(body_e: E, env_len: u8) -> usize {
        ((body_e ^ (u32::from(env_len) << 17)).wrapping_mul(0x9e37_79b1) >> 23) as usize
    }

    #[inline(always)]
    pub(super) fn lookup(&self, name: Name) -> TemplateLookup {
        let (k, v) = self.fast_index[Self::fast_slot(name)];
        if k == name && v != 0 {
            return if v == TEMPLATE_UNCOMPILABLE {
                TemplateLookup::Uncompilable
            } else {
                TemplateLookup::Compiled(v - 1)
            };
        }
        match self.by_name.get(&name).copied() {
            Some(TEMPLATE_UNCOMPILABLE) => TemplateLookup::Uncompilable,
            Some(idx) => TemplateLookup::Compiled(idx - 1),
            None => TemplateLookup::Unknown,
        }
    }

    #[inline(always)]
    pub(super) fn lookup_lam(&self, body_e: E, env_len: u8) -> TemplateLookup {
        let key = Self::lam_fast_key(body_e, env_len);
        let (k, v) = self.lam_fast_index[Self::lam_fast_slot(body_e, env_len)];
        if k == key && v != 0 {
            return if v == TEMPLATE_UNCOMPILABLE {
                TemplateLookup::Uncompilable
            } else {
                TemplateLookup::Compiled(v - 1)
            };
        }
        if self.lam_by_body.is_empty() {
            return TemplateLookup::Unknown;
        }
        match self.lam_by_body.get(&(body_e, env_len)).copied() {
            Some(TEMPLATE_UNCOMPILABLE) => TemplateLookup::Uncompilable,
            Some(idx) => TemplateLookup::Compiled(idx - 1),
            None => TemplateLookup::Unknown,
        }
    }

    pub(super) fn insert_compiled(&mut self, name: Name, def: CompiledDef) -> u32 {
        let id = self.defs.len() as u32;
        self.defs.push(def);
        let tag = id + 1;
        self.by_name.insert(name, tag);
        self.fast_index[Self::fast_slot(name)] = (name, tag);
        id
    }

    pub(super) fn insert_compiled_lam(&mut self, body_e: E, env_len: u8, def: CompiledDef) -> u32 {
        let id = self.defs.len() as u32;
        self.defs.push(def);
        let tag = id + 1;
        self.lam_by_body.insert((body_e, env_len), tag);
        self.lam_fast_index[Self::lam_fast_slot(body_e, env_len)] =
            (Self::lam_fast_key(body_e, env_len), tag);
        id
    }

    pub(super) fn mark_uncompilable(&mut self, name: Name) {
        if self.by_name.len() < MAX_COMPILED_DEFS * 4 {
            self.by_name.insert(name, TEMPLATE_UNCOMPILABLE);
            self.fast_index[Self::fast_slot(name)] = (name, TEMPLATE_UNCOMPILABLE);
        }
    }

    pub(super) fn mark_uncompilable_lam(&mut self, body_e: E, env_len: u8) {
        if self.lam_by_body.len() < MAX_COMPILED_DEFS * 2 {
            self.lam_by_body
                .insert((body_e, env_len), TEMPLATE_UNCOMPILABLE);
            self.lam_fast_index[Self::lam_fast_slot(body_e, env_len)] =
                (Self::lam_fast_key(body_e, env_len), TEMPLATE_UNCOMPILABLE);
        }
    }

    pub(super) fn clear(&mut self) {
        self.fast_index.fill((0, 0));
        self.lam_fast_index.fill((0, 0));
        self.by_name.clear();
        self.lam_by_body.clear();
        self.lam_hits.clear();
        self.defs.clear();
        self.blocks.clear();
        self.ops.clear();
        self.switches.clear();
        self.arms.clear();
        self.reg_args.clear();
    }

    #[inline]
    pub(super) fn has_capacity(&self) -> bool {
        self.defs.len() < MAX_COMPILED_DEFS
            && self.ops.len() < MAX_COMPILED_OPS
            && self.blocks.len() < MAX_COMPILED_BLOCKS
            && self.switches.len() < MAX_COMPILED_SWITCHES
            && self.arms.len() < MAX_COMPILED_ARMS
    }
}

/// Cached positive disjoint-sparse bit-position scan for a `BigNatSlab` entry (cleared on GC).
/// Only positive sparse scans (`min_gap > 0` and `!positions.is_empty()`) are inserted by
/// `find_or_scan_sparse_slab`; dense operands (`min_gap == 0`) are never cached.
#[derive(Default)]
pub(super) struct SlabSparseEntry {
    pub(super) slab_id: u32,
    pub(super) min_gap: usize,
    pub(super) exact_gap: bool,
    pub(super) positions: Vec<u32>,
}

/// Per-worker reusable buffers for `compute()` and `separated()` so repeated scalar
/// observations avoid heap alloc/free churn while releasing large spikes immediately.
pub(crate) struct ComputeScratch {
    pub(super) cells: Vec<Cell>,
    pub(super) packed: Vec<T>,
    pub(super) bigs: BigNatSlab,
    pub(super) alt_cells: Vec<Cell>,
    pub(super) alt_packed: Vec<T>,
    pub(super) alt_bigs: BigNatSlab,
    pub(super) args: Vec<T>,
    pub(super) frames: Vec<Frame>,
    pub(super) extra_roots: Vec<T>,
    pub(super) closed: Map<E, T>,
    /// Single-free-variable call-by-need cache `(expr, heap_cell_key) -> thunk`,
    /// weakly retained across non-`big_gc` cycles (entries whose key dies are evicted).
    pub(super) captured: Map<(E, T), T>,
    /// Reusable swap buffer for `gc()` weak relocation of `captured` (zero GC reallocs).
    pub(super) alt_captured: Map<(E, T), T>,
    /// Two-generation bounded body-sharing cache (`young <= 2048`, `aged <= 2048`, `< 384 KiB`).
    pub(super) share_young: Map<ShareKey, T>,
    pub(super) share_aged: Map<ShareKey, T>,
    pub(super) alt_share: Map<ShareKey, T>,
    /// Bounded monomorphic call-answer memo table (`<= 4096`).
    pub(super) answers: Map<AnswerKey, T>,
    pub(super) alt_answers: Map<AnswerKey, T>,
    pub(super) pending_answers: Vec<AnswerKey>,
    /// Per-function adaptive hit-rate gate table for `answers` (256-slot direct-mapped, empty for symbolic probes).
    pub(super) ans_fn_stats: Box<[AnsFnStat]>,
    pub(super) ans_fn_dirty: bool,
    pub(super) val_memo: Map<V, T>,
    pub(super) mask_cache: Map<E, u32>,
    pub(super) prims: VerifiedPrims,
    /// Lazily allocated compiled `Def` template store (zero allocation unless `compute()` runs).
    pub(super) templates: Option<Box<TemplateStore>>,
    /// Direct-mapped L1 cache `(expr_id, (gen << 2) | state)` for `is_erased_src_expr`:
    /// `state`: `0` = empty, `1` = not erased, `2` = erased. O(1) generation bump when `limit` changes.
    /// Sized to 512 slots (4 KiB) for normal execution, empty for symbolic probes.
    pub(super) erased_cache: Box<[(u32, u32)]>,
    pub(super) erased_limit: u32,
    pub(super) erased_gen: u32,
    /// Lightweight reusable scratch for `resolve_binary` / `resolve_stdlib` symbolic probes.
    pub(super) probe_scratch: Option<Box<ComputeScratch>>,
    /// Reusable 64-bit limb scratch buffers for zero-allocation `BigNatSlab` arithmetic.
    pub(super) limb_scratch: Vec<u64>,
    pub(super) limb_scratch2: Vec<u64>,
    /// Bounded 8-slot LRU cache of sparse bit positions per `BigNatSlab` ID (cleared on GC).
    pub(super) slab_sparse_cache: Vec<SlabSparseEntry>,
    /// Reusable `Vec<u32>` buffer for sparse bit-position extraction / LRU slot recycling.
    pub(super) sparse_pos_scratch: Vec<u32>,
    /// Pre-sized write buffer for branchless sparse-mask bit extraction (zero per-call `memset`).
    pub(super) sparse_pos_buf: Vec<u32>,
    /// Last slab ID known to be dense (`min_gap == 0`, cleared on GC) to skip repeated mask checks.
    pub(super) last_dense_slab_id: u32,
    /// Reusable scratch buffer for transient `Cell::ListSnoc` flattening (never held across GC).
    pub(super) list_scratch: Vec<T>,
    /// Direct-mapped 8-slot `(list_head, idx, cons_node)` walk cursor cache (cleared on GC).
    pub(super) list_walk_cache: [(T, u32, T); 8],
    /// Direct-mapped 8-slot `(list_head, length)` cache (cleared on GC).
    pub(super) list_len_cache: [(T, u32); 8],
    /// Session-persistence metadata for reusing `cells`/`val_memo`/`closed`/`answers` across
    /// consecutive closed `compute()` calls within the same `(limit, heap.clear_count)` scope.
    pub(super) session_valid: bool,
    pub(super) session_limit: u32,
    pub(super) session_heap_clear: u64,
    pub(super) session_string_canonical: bool,
    pub(super) session_byte_array_valid: bool,
    pub(super) session_byte_array_expand_ok: bool,
    pub(super) session_can_nat: bool,
    pub(super) session_can_bool: bool,
    pub(super) session_fin_canonical: bool,
    pub(super) session_big_bytes: usize,
    pub(super) session_threshold: usize,
}

impl ComputeScratch {
    pub(super) fn new_symbolic() -> Self {
        Self {
            cells: Vec::with_capacity(64),
            packed: Vec::new(),
            bigs: BigNatSlab::default(),
            alt_cells: Vec::new(),
            alt_packed: Vec::new(),
            alt_bigs: BigNatSlab::default(),
            args: Vec::with_capacity(32),
            frames: Vec::with_capacity(16),
            extra_roots: Vec::new(),
            closed: Map::default(),
            captured: Map::default(),
            alt_captured: Map::default(),
            share_young: Map::default(),
            share_aged: Map::default(),
            alt_share: Map::default(),
            answers: Map::default(),
            alt_answers: Map::default(),
            pending_answers: Vec::new(),
            ans_fn_stats: Box::new([]),
            ans_fn_dirty: false,
            val_memo: Map::default(),
            mask_cache: Map::default(),
            prims: VerifiedPrims::new_empty(),
            templates: None,
            erased_cache: Box::new([]),
            erased_limit: u32::MAX,
            erased_gen: 1,
            probe_scratch: None,
            limb_scratch: Vec::new(),
            limb_scratch2: Vec::new(),
            slab_sparse_cache: Vec::new(),
            sparse_pos_scratch: Vec::new(),
            sparse_pos_buf: Vec::new(),
            last_dense_slab_id: u32::MAX,
            list_scratch: Vec::new(),
            list_walk_cache: [(0, 0, 0); 8],
            list_len_cache: [(0, 0); 8],
            session_valid: false,
            session_limit: u32::MAX,
            session_heap_clear: 0,
            session_string_canonical: false,
            session_byte_array_valid: false,
            session_byte_array_expand_ok: false,
            session_can_nat: false,
            session_can_bool: false,
            session_fin_canonical: false,
            session_big_bytes: 0,
            session_threshold: INITIAL_CELL_THRESHOLD,
        }
    }
}

impl Default for ComputeScratch {
    fn default() -> Self {
        Self {
            cells: Vec::new(),
            packed: Vec::new(),
            bigs: BigNatSlab::default(),
            alt_cells: Vec::new(),
            alt_packed: Vec::new(),
            alt_bigs: BigNatSlab::default(),
            args: Vec::new(),
            frames: Vec::new(),
            extra_roots: Vec::new(),
            closed: Map::default(),
            captured: Map::default(),
            alt_captured: Map::default(),
            share_young: Map::default(),
            share_aged: Map::default(),
            alt_share: Map::default(),
            answers: Map::default(),
            alt_answers: Map::default(),
            pending_answers: Vec::new(),
            ans_fn_stats: Box::new([]),
            ans_fn_dirty: false,
            val_memo: Map::default(),
            mask_cache: Map::default(),
            prims: VerifiedPrims::default(),
            templates: None,
            erased_cache: vec![(0u32, 0u32); ERASED_CACHE_SIZE].into_boxed_slice(),
            erased_limit: u32::MAX,
            erased_gen: 1,
            probe_scratch: None,
            limb_scratch: Vec::new(),
            limb_scratch2: Vec::new(),
            slab_sparse_cache: Vec::new(),
            sparse_pos_scratch: Vec::new(),
            sparse_pos_buf: Vec::new(),
            last_dense_slab_id: u32::MAX,
            list_scratch: Vec::new(),
            list_walk_cache: [(0, 0, 0); 8],
            list_len_cache: [(0, 0); 8],
            session_valid: false,
            session_limit: u32::MAX,
            session_heap_clear: 0,
            session_string_canonical: false,
            session_byte_array_valid: false,
            session_byte_array_expand_ok: false,
            session_can_nat: false,
            session_can_bool: false,
            session_fin_canonical: false,
            session_big_bytes: 0,
            session_threshold: INITIAL_CELL_THRESHOLD,
        }
    }
}

impl ComputeScratch {
    pub(super) fn prepare(&mut self, limit: u32) {
        self.session_valid = false;
        self.session_big_bytes = 0;
        self.session_threshold = INITIAL_CELL_THRESHOLD;
        self.cells.clear();
        self.cells.push(Cell::Empty);
        self.packed.clear();
        self.bigs.clear();
        self.alt_cells.clear();
        self.alt_packed.clear();
        self.alt_bigs.clear();
        self.args.clear();
        self.frames.clear();
        self.extra_roots.clear();
        self.closed.clear();
        self.captured.clear();
        self.alt_captured.clear();
        if !self.share_young.is_empty() {
            self.share_young.clear();
        }
        if !self.share_aged.is_empty() {
            self.share_aged.clear();
        }
        if !self.alt_share.is_empty() {
            self.alt_share.clear();
        }
        if !self.answers.is_empty() {
            self.answers.clear();
        }
        if !self.alt_answers.is_empty() {
            self.alt_answers.clear();
        }
        if !self.pending_answers.is_empty() {
            self.pending_answers.clear();
        }
        if self.ans_fn_dirty {
            self.ans_fn_stats.fill(AnsFnStat::default());
            self.ans_fn_dirty = false;
        }
        self.val_memo.clear();
        self.slab_sparse_cache.clear();
        self.sparse_pos_scratch.clear();
        if self.sparse_pos_scratch.capacity() > 16_384 {
            self.sparse_pos_scratch = Vec::new();
        }
        if self.sparse_pos_buf.capacity() > 16_384 {
            self.sparse_pos_buf = Vec::new();
        }
        self.last_dense_slab_id = u32::MAX;
        self.list_scratch.clear();
        if self.list_scratch.capacity() > 16_384 {
            self.list_scratch = Vec::new();
        }
        self.list_walk_cache = [(0, 0, 0); 8];
        self.list_len_cache = [(0, 0); 8];
        if self.mask_cache.len() > 4_096 {
            self.mask_cache.clear();
        }
        if !self.erased_cache.is_empty() && self.erased_limit != limit {
            self.erased_gen = self.erased_gen.wrapping_add(1) & 0x3fff_ffff;
            if self.erased_gen == 0 {
                self.erased_cache.fill((0, 0));
                self.erased_gen = 1;
            }
            self.erased_limit = limit;
        }
    }

    /// Lightweight per-call reset when reusing a valid persistent `ComputeScratch` session
    /// across monotonic `limit >= session_limit` with unchanged `(heap.clear_count, canonical flags)`.
    pub(super) fn prepare_reuse(&mut self, limit: u32) {
        self.args.clear();
        self.frames.clear();
        self.extra_roots.clear();
        if !self.pending_answers.is_empty() {
            self.pending_answers.clear();
        }
        if !self.erased_cache.is_empty() && self.erased_limit != limit {
            self.erased_gen = self.erased_gen.wrapping_add(1) & 0x3fff_ffff;
            if self.erased_gen == 0 {
                self.erased_cache.fill((0, 0));
                self.erased_gen = 1;
            }
            self.erased_limit = limit;
        }
    }

    pub(super) fn reset_and_shrink(&mut self) {
        self.session_valid = false;
        self.session_big_bytes = 0;
        self.session_threshold = INITIAL_CELL_THRESHOLD;
        self.cells.clear();
        if self.cells.capacity() > 131_072 {
            self.cells = Vec::new();
        }
        self.packed.clear();
        if self.packed.capacity() > 65_536 {
            self.packed = Vec::new();
        }
        self.bigs.shrink_if_oversized(16_384, 4_096);
        self.alt_cells.clear();
        if self.alt_cells.capacity() > 32_768 {
            self.alt_cells = Vec::new();
        }
        self.alt_packed.clear();
        if self.alt_packed.capacity() > 32_768 {
            self.alt_packed = Vec::new();
        }
        self.alt_bigs.shrink_if_oversized(16_384, 4_096);
        self.limb_scratch.clear();
        if self.limb_scratch.capacity() > 16_384 {
            self.limb_scratch = Vec::new();
        }
        self.limb_scratch2.clear();
        if self.limb_scratch2.capacity() > 16_384 {
            self.limb_scratch2 = Vec::new();
        }
        self.slab_sparse_cache.clear();
        self.sparse_pos_scratch.clear();
        if self.sparse_pos_scratch.capacity() > 16_384 {
            self.sparse_pos_scratch = Vec::new();
        }
        if self.sparse_pos_buf.capacity() > 16_384 {
            self.sparse_pos_buf = Vec::new();
        }
        self.last_dense_slab_id = u32::MAX;
        self.list_scratch.clear();
        if self.list_scratch.capacity() > 16_384 {
            self.list_scratch = Vec::new();
        }
        self.list_walk_cache = [(0, 0, 0); 8];
        self.list_len_cache = [(0, 0); 8];
        self.args.clear();
        if self.args.capacity() > 16_384 {
            self.args = Vec::new();
        }
        self.frames.clear();
        if self.frames.capacity() > 16_384 {
            self.frames = Vec::new();
        }
        self.extra_roots.clear();
        if self.extra_roots.capacity() > 16_384 {
            self.extra_roots = Vec::new();
        }
        if self.closed.capacity() > 16_384 {
            self.closed = Map::default();
        } else {
            self.closed.clear();
        }
        if self.captured.capacity() > 8_192 {
            self.captured = Map::default();
        } else {
            self.captured.clear();
        }
        if self.alt_captured.capacity() > 8_192 {
            self.alt_captured = Map::default();
        } else {
            self.alt_captured.clear();
        }
        if self.share_young.capacity() > 4_096 {
            self.share_young = Map::default();
        } else {
            self.share_young.clear();
        }
        if self.share_aged.capacity() > 4_096 {
            self.share_aged = Map::default();
        } else {
            self.share_aged.clear();
        }
        if self.alt_share.capacity() > 4_096 {
            self.alt_share = Map::default();
        } else {
            self.alt_share.clear();
        }
        if self.answers.capacity() > 4_096 {
            self.answers = Map::default();
        } else {
            self.answers.clear();
        }
        if self.alt_answers.capacity() > 4_096 {
            self.alt_answers = Map::default();
        } else {
            self.alt_answers.clear();
        }
        self.pending_answers.clear();
        if self.pending_answers.capacity() > 512 {
            self.pending_answers = Vec::new();
        }
        if self.ans_fn_dirty {
            self.ans_fn_stats.fill(AnsFnStat::default());
            self.ans_fn_dirty = false;
        }
        if self.val_memo.capacity() > 16_384 {
            self.val_memo = Map::default();
        } else {
            self.val_memo.clear();
        }
        if self.mask_cache.capacity() > 8_192 {
            self.mask_cache = Map::default();
        }
    }

    /// Clear all `ExprId`-/`Name`-/`limit`-keyed caches while preserving warm backing capacities
    /// across waves or rolled-back arenas.
    pub(crate) fn clear_for_new_program(&mut self) {
        self.reset_and_shrink();
        self.mask_cache.clear();
        self.prims.binary_ops.fill((0, 0, 0));
        self.prims.nat_wrappers.clear();
        if self.prims.nat_wrappers.capacity() > 1_024 {
            self.prims.nat_wrappers = Map::default();
        }
        if let Some(t) = self.templates.as_mut() {
            t.clear();
        }
        self.prims.stdlib_ops.clear();
        if self.prims.stdlib_ops.capacity() > 64 {
            self.prims.stdlib_ops = Map::default();
        }
        self.erased_cache.fill((0, 0));
        self.erased_limit = u32::MAX;
        self.erased_gen = 1;
        if let Some(p) = self.probe_scratch.as_mut() {
            p.clear_for_new_program();
        }
    }
}

pub(super) struct Machine<'a> {
    pub(super) p: &'a ProgramView<'a>,
    pub(super) prim: &'a Primitives,
    pub(super) naturals: &'a SharedNaturals,
    pub(super) limit: u32,
    pub(super) s: &'a mut ComputeScratch,
    pub(super) big_bytes: usize,
    pub(super) byte_target: usize,
    pub(super) threshold: usize,
    pub(super) prev_live_cells: usize,
    pub(super) prev_live_packed: usize,
    pub(super) base: usize,
    pub(super) update: T,
    pub(super) fuel: u64,
    pub(super) fuel_limit: u64,
    pub(super) cancelled: bool,
    pub(super) short_probe: bool,
    pub(super) string_canonical: bool,
    pub(super) byte_array_valid: bool,
    pub(super) byte_array_expand_ok: bool,
    pub(super) can_nat: bool,
    pub(super) can_bool: bool,
    pub(super) fin_canonical: bool,
    pub(super) bool_true_t: T,
    pub(super) bool_false_t: T,
    pub(super) max_decl_seen: u32,
    pub(super) found_binop: Option<NatOp>,
    pub(super) sparse_factors: nat_fast::SparseFactors,
    /// Adaptive hit-rate gate state for `s.captured` / 2..=4-var `make_shared_thunk`.
    pub(super) cap_probes: u32,
    pub(super) cap_hits: u32,
    pub(super) cap_cooldown: u32,
    pub(super) cap_backoff: u32,
    pub(super) cap_window: u32,
    /// Fuel watermark below which `BodySharing` (`TAG_LET`) & `Answers` engage
    /// (`0` for short probes; `INITIAL_FUEL - 4_096` for full compute so short scalar evals pay zero overhead).
    pub(super) memo_warmup_fuel: u64,
    /// Symbolic probe controls (only accessed when `const SYMBOLIC: bool = true`).
    pub(super) sym_mode: SymMode,
    pub(super) stop_atom: T,
    pub(super) rec_intercept: Option<(Name, T, T)>,
    pub(super) captured_minors: Option<(T, T)>,
    pub(super) sym_ble_two: Option<(T, T, bool)>,
    pub(super) sym_div_two: Option<(T, T, bool)>,
    #[cfg(feature = "native-io")]
    pub(super) cancel: Option<&'a std::sync::atomic::AtomicU32>,
    #[cfg(feature = "native-io")]
    pub(super) cancel_bound: u32,
}

#[inline]
pub(super) fn is_registered(p: &ProgramView<'_>, limit: u32, name: Name) -> Option<u32> {
    if name == 0 {
        return None;
    }
    let &ix = p.by_name.get(name as usize)?;
    (ix < limit).then_some(ix)
}

// ============================================================================
// Check Entry Points (`compute` & `separated`)
// ============================================================================

impl Check<'_> {
    #[inline]
    fn has_canonical_string_for_compute(&mut self) -> bool {
        if self.p.v320 {
            let s = self.prim.string;
            let of_ba = self.prim.string_of_byte_array;
            if s == 0 || of_ba == 0 || of_ba > ID_MASK {
                return false;
            }
            if !self
                .p
                .by_name
                .get(of_ba as usize)
                .is_some_and(|&ix| ix < self.limit)
            {
                return false;
            }
            if !self
                .p
                .ind(s)
                .is_some_and(|info| info.has_eta() && info.has_projections())
            {
                return false;
            }
            return self.limit > self.string_valid_after || self.validate_string().is_ok();
        }
        if self.limit > self.string_expand_valid_after {
            return true;
        }
        let s = self.prim.string;
        let of_list = self.prim.string_of_list;
        if s == 0 || of_list == 0 {
            return false;
        }
        let Some(&ix) = self.p.by_name.get(s as usize) else {
            return false;
        };
        let Some(&of_list_ix) = self.p.by_name.get(of_list as usize) else {
            return false;
        };
        if ix >= self.limit || of_list_ix >= self.limit {
            return false;
        }
        self.validate_string_expansion().is_ok()
    }

    #[inline]
    fn has_canonical_byte_array_for_compute(&mut self) -> (bool, bool) {
        if !self.p.v320 {
            return (false, false);
        }
        let ba_valid = if self.limit > self.byte_array_valid_after {
            true
        } else {
            self.prim.byte_array != 0
                && self
                    .p
                    .by_name
                    .get(self.prim.byte_array as usize)
                    .is_some_and(|&ix| ix < self.limit)
                && self.validate_byte_array().is_ok()
        };
        if !ba_valid {
            return (false, false);
        }
        let ba_expand = if self.limit > self.byte_array_expand_valid_after {
            true
        } else {
            let in_scope = |n: Name| {
                n != 0
                    && self
                        .p
                        .by_name
                        .get(n as usize)
                        .is_some_and(|&ix| ix < self.limit)
            };
            in_scope(self.prim.uint8)
                && in_scope(self.prim.uint8_of_nat)
                && in_scope(self.prim.array)
                && in_scope(self.prim.array_mk)
                && in_scope(self.prim.list)
                && in_scope(self.prim.list_nil)
                && in_scope(self.prim.list_cons)
                && self.validate_byte_array_expansion().is_ok()
        };
        (true, ba_expand)
    }

    /// Attempt to evaluate a closed (or short-probed numeric) `Val` to a concrete
    /// scalar (`Nat` literal or `Bool` constructor). Returns `Ok(None)` if stuck or unsupported.
    pub(crate) fn compute(&mut self, root: V) -> R<Option<V>> {
        if self.transparency != crate::TransparencyMode::All {
            return Ok(None);
        }
        let short_probe = self.top(root) != 0;
        let string_canonical = self.has_canonical_string_for_compute();
        let (byte_array_valid, byte_array_expand_ok) = self.has_canonical_byte_array_for_compute();
        let heap_clear = self.h.clear_count;
        let mut scratch = self.compute.take().unwrap_or_default();
        let (
            scalar_opt,
            cancelled,
            end_big_bytes,
            end_threshold,
            end_can_nat,
            end_can_bool,
            end_fin_canonical,
        ) = {
            let mut machine = Machine::new_for_compute(
                self.p,
                &self.prim,
                self.naturals,
                self.limit,
                heap_clear,
                string_canonical,
                byte_array_valid,
                byte_array_expand_ok,
                &mut scratch,
                short_probe,
            );
            #[cfg(feature = "native-io")]
            machine.set_cancel(self.cancel, self.cancel_bound);
            // Only full, closed scalar evaluation needs long constructor chains.
            // Short probes and disjointness keep their original depth bound.
            let depth_limit = if short_probe {
                256
            } else {
                crate::MAX_SEMANTIC_DEPTH as usize
            };
            let res = machine
                .translate_bounded(self, root, None, depth_limit)
                .and_then(|entry| machine.drive::<false>(Control::Atom(entry)))
                .and_then(|final_t| machine.extract_scalar(final_t));
            (
                res,
                machine.cancelled,
                machine.big_bytes,
                machine.threshold,
                machine.can_nat,
                machine.can_bool,
                machine.fin_canonical,
            )
        };
        const MAX_SESSION_CELLS: usize = 1_048_576;
        const MAX_SESSION_BIG_BYTES: usize = 16 << 20;
        if !cancelled
            && !short_probe
            && scalar_opt.is_some()
            && scratch.cells.len() <= MAX_SESSION_CELLS
            && scratch.packed.len() <= MAX_SESSION_CELLS
            && end_big_bytes <= MAX_SESSION_BIG_BYTES
        {
            scratch.alt_bigs.shrink_if_oversized(16_384, 4_096);
            scratch.session_valid = true;
            scratch.session_limit = self.limit;
            scratch.session_heap_clear = heap_clear;
            scratch.session_string_canonical = string_canonical;
            scratch.session_byte_array_valid = byte_array_valid;
            scratch.session_byte_array_expand_ok = byte_array_expand_ok;
            scratch.session_can_nat = end_can_nat;
            scratch.session_can_bool = end_can_bool;
            scratch.session_fin_canonical = end_fin_canonical;
            scratch.session_big_bytes = end_big_bytes;
            scratch.session_threshold = end_threshold;
        } else {
            scratch.reset_and_shrink();
        }
        self.compute = Some(scratch);
        if cancelled {
            return Err(crate::V2Error::CANCELLED);
        }

        let Some(scalar) = scalar_opt else {
            return Ok(None);
        };
        let v = match scalar {
            Scalar::Small(k) => self.v(Val::Small(k)),
            Scalar::Big(b) => self.intern_big(b)?,
            Scalar::Bool(b) => self.boolean(b)?,
        };
        if !short_probe && self.h.slots[root as usize].memo.wh_raw() == 0 {
            self.h.slots[root as usize]
                .memo
                .set_wh_maybe_impure(root, v);
        }
        Ok(Some(v))
    }

    /// Collect all distinct `Val::Local`s reachable anywhere in `(a, b)`.
    /// Returns `Some(locals)` (`(local_v, is_bool)`) ONLY if EVERY reachable `Val::Local`
    /// has closed registered type `Nat` or `Bool` (zero dependent hypotheses, <= 8 locals,
    /// <= 4096 DAG nodes). Otherwise returns `None`.
    fn collect_closed_scalar_locals(&self, a: V, b: V) -> Option<Vec<(V, bool)>> {
        let nat_ok = self.prim.nat_canonical
            && is_registered(self.p, self.limit, self.prim.nat).is_some()
            && is_registered(self.p, self.limit, self.prim.zero).is_some()
            && is_registered(self.p, self.limit, self.prim.succ).is_some();
        let bool_ok = self.prim.bool_canonical
            && is_registered(self.p, self.limit, self.prim.bool_ty).is_some()
            && is_registered(self.p, self.limit, self.prim.yes).is_some()
            && is_registered(self.p, self.limit, self.prim.no).is_some();

        let mut seen: Set<V> = Set::default();
        let mut todo: Vec<V> = vec![a, b];
        let mut locals: Vec<(V, bool)> = Vec::new();

        while let Some(v) = todo.pop() {
            if !seen.insert(v) {
                continue;
            }
            if seen.len() > 4_096 {
                return None;
            }
            match self.node(v) {
                Val::Local(_, ty) => {
                    let is_bool = match self.node(ty) {
                        Val::Const(n, 0) if nat_ok && n == self.prim.nat => false,
                        Val::Const(n, 0) if bool_ok && n == self.prim.bool_ty => true,
                        Val::Sort(_)
                        | Val::Local(..)
                        | Val::Const(..)
                        | Val::App(..)
                        | Val::Pi(..)
                        | Val::Lam(..)
                        | Val::Let(..)
                        | Val::Proj(..)
                        | Val::Small(_)
                        | Val::Big(_)
                        | Val::Str(_)
                        | Val::Bytes(_) => return None,
                    };
                    if !locals.iter().any(|&(lv, _)| lv == v) {
                        if locals.len() >= 8 {
                            return None;
                        }
                        locals.push((v, is_bool));
                    }
                }
                Val::App(f, ..) => {
                    todo.push(f);
                    todo.extend_from_slice(self.slice(v));
                }
                Val::Proj(_, _, x) => todo.push(x),
                Val::Let(d, x, body) => {
                    todo.push(d);
                    todo.push(x);
                    todo.push(body);
                }
                Val::Lam(d, s) | Val::Pi(d, s) => {
                    if (s.0 & ABS) != 0 {
                        return None;
                    }
                    todo.push(d);
                    let mut env = s.1;
                    while self.h.env[env as usize].slots[0] != 0 {
                        let row = self.h.env[env as usize];
                        if row.slots[0] != 1 {
                            todo.push(row.slots[0]);
                        }
                        env = row.parent();
                    }
                }
                Val::Str(_)
                | Val::Bytes(_)
                | Val::Sort(_)
                | Val::Const(..)
                | Val::Small(_)
                | Val::Big(_) => {}
            }
        }
        Some(locals)
    }

    /// Sound structural & scalar-substitution separator in one shared GC'd machine.
    ///
    /// Returns `true` ONLY when `a` and `b` are mathematically guaranteed NOT definitionally
    /// equal in Lean 4:
    /// - For closed terms (`top(a) == 0 && top(b) == 0`): evaluates both in one shared machine
    ///   (sharing all closed subterms/definitions) and recursively compares `Nat`, `Bool`, and
    ///   non-`Prop` (`returns_type == true`) constructors until finding a witness mismatch.
    /// - For open terms whose EVERY free `Val::Local` has closed type `Nat` or `Bool`:
    ///   tests up to 2 concrete closed substitutions (small distinct values, then high-bit
    ///   symbolic `Power(65536 + i)` if Probe 1 evaluates equal), sound by CIC substitution
    ///   congruence.
    pub(crate) fn separated(&mut self, a: V, b: V) -> R<bool> {
        if self.transparency != crate::TransparencyMode::All {
            return Ok(false);
        }
        let is_closed = self.top(a) == 0 && self.top(b) == 0;
        let string_canonical = self.has_canonical_string_for_compute();
        let (byte_array_valid, byte_array_expand_ok) = self.has_canonical_byte_array_for_compute();
        let mut scratch = self.compute.take().unwrap_or_default();
        let mut cancelled = false;
        let separated = if is_closed {
            let mut m = Machine::new(
                self.p,
                &self.prim,
                self.naturals,
                self.limit,
                &mut scratch,
                false,
            );
            m.string_canonical = string_canonical;
            m.byte_array_valid = byte_array_valid;
            m.byte_array_expand_ok = byte_array_expand_ok;
            m.set_fuel(12_000_000);
            #[cfg(feature = "native-io")]
            m.set_cancel(self.cancel, self.cancel_bound);
            let out = if let (Some(ta), Some(tb)) = (
                m.translate_val(self, a, None),
                m.translate_val(self, b, None),
            ) {
                m.disjoint(ta, tb, 8_192) == DisjointStatus::Disjoint
            } else {
                false
            };
            cancelled = m.cancelled;
            out
        } else if let Some(locals) = self.collect_closed_scalar_locals(a, b) {
            if locals.is_empty() {
                false
            } else {
                let n_nat = locals.iter().filter(|&&(_, is_bool)| !is_bool).count();
                let run_probe =
                    |scratch: &mut ComputeScratch, high_bit: bool| -> (DisjointStatus, bool) {
                        let mut m = Machine::new(
                            self.p,
                            &self.prim,
                            self.naturals,
                            self.limit,
                            scratch,
                            false,
                        );
                        m.string_canonical = string_canonical;
                        m.byte_array_valid = byte_array_valid;
                        m.byte_array_expand_ok = byte_array_expand_ok;
                        m.set_fuel(30_000_000);
                        #[cfg(feature = "native-io")]
                        m.set_cancel(self.cancel, self.cancel_bound);
                        let mut subst: Vec<(V, T)> = Vec::with_capacity(locals.len());
                        let mut nat_idx = 0u32;
                        let mut bool_idx = 0usize;
                        let mut ok = true;
                        for &(lv, is_bool) in &locals {
                            let tv = if is_bool {
                                let val = if high_bit {
                                    (bool_idx & 1) == 0
                                } else {
                                    (bool_idx & 1) != 0
                                };
                                bool_idx += 1;
                                m.boolean(val)
                            } else if high_bit {
                                let tv = if n_nat >= 2 && nat_idx == 0 {
                                    m.num(0)
                                } else {
                                    m.alloc(Cell::Power(65_536 + nat_idx))
                                };
                                nat_idx += 1;
                                tv
                            } else {
                                let val = u64::from(nat_idx);
                                nat_idx += 1;
                                m.num(val)
                            };
                            if let Some(t) = tv {
                                subst.push((lv, t));
                            } else {
                                ok = false;
                                break;
                            }
                        }
                        let status = if ok {
                            if let (Some(ta), Some(tb)) = (
                                m.translate_val(self, a, Some(&subst)),
                                m.translate_val(self, b, Some(&subst)),
                            ) {
                                m.disjoint(ta, tb, 4_096)
                            } else {
                                DisjointStatus::Unknown
                            }
                        } else {
                            DisjointStatus::Unknown
                        };
                        (status, m.cancelled)
                    };
                if n_nat > 0 {
                    // Try high-bit symbolic `Power(65536 + i)` FIRST: O(1) bit arithmetic refutes
                    // finite-width bit-packing bugs in 1 probe (e.g. `short-circuit-and-bad`),
                    // while `Nat.rec` on `Power(65536)` bails out in O(1) (`Unknown`) and falls
                    // through immediately to the small-value probe `(0, 1, 2, ...)`.
                    let (status_hi, cancel_hi) = run_probe(&mut scratch, true);
                    if status_hi == DisjointStatus::Disjoint {
                        true
                    } else if cancel_hi {
                        cancelled = true;
                        false
                    } else {
                        let (status_lo, cancel_lo) = run_probe(&mut scratch, false);
                        cancelled = cancel_lo;
                        status_lo == DisjointStatus::Disjoint
                    }
                } else {
                    let (status_lo, cancel_lo) = run_probe(&mut scratch, false);
                    cancelled = cancel_lo;
                    status_lo == DisjointStatus::Disjoint
                }
            }
        } else {
            false
        };
        scratch.reset_and_shrink();
        self.compute = Some(scratch);
        if cancelled {
            return Err(crate::V2Error::CANCELLED);
        }
        Ok(separated)
    }
}
