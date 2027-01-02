use std::borrow::Cow;

use num_bigint::BigUint;
use num_traits::{One, ToPrimitive, Zero};
use rustc_hash::FxHashMap as Map;

use super::bignat_slab::{limbs_bit_len, limbs_shr, limbs_slice_bits, limbs_to_biguint, SlabNat};
use super::state::*;
use super::template::CompiledCall;
use crate::nat::{NatOp, Primitives, MAX_BITS};
use crate::nat_fast::{self, NatVal};
use crate::source::{
    DeclKind, Name, ProgramView, BVAR_MASK, E, HIGH_USE, NAT_COLD_BIG, NAT_INLINE_U32,
    NAT_TABLE_U64, OPEN_LEVELS, TAG_APP, TAG_BVAR, TAG_BYTES, TAG_CONST, TAG_LAM, TAG_LET, TAG_NAT,
    TAG_PI, TAG_PROJ, TAG_SORT, TAG_STR,
};
use crate::types::QuotKind;
use crate::{Check, Val, ABS, V};

pub(super) fn refined_mask(p: &ProgramView<'_>, cache: &mut Map<E, u32>, e: E, depth: u8) -> u32 {
    let uses = p.uses(e);
    if (uses & HIGH_USE) == 0 {
        return uses & !HIGH_USE & !OPEN_LEVELS;
    }
    if depth == 0 {
        return u32::MAX;
    }
    if let Some(&m) = cache.get(&e) {
        return m;
    }
    let node = p.expr(e);
    let bound = |m: u32| if m == u32::MAX { m } else { m >> 1 };
    let r = match node.tag() {
        TAG_BVAR => {
            if node.b() < 31 {
                1u32 << node.b()
            } else {
                u32::MAX
            }
        }
        TAG_APP => {
            refined_mask(p, cache, node.a(), depth - 1)
                | refined_mask(p, cache, node.b(), depth - 1)
        }
        TAG_PROJ => refined_mask(p, cache, node.b(), depth - 1),
        TAG_LAM | TAG_PI => {
            refined_mask(p, cache, node.a(), depth - 1)
                | bound(refined_mask(p, cache, node.b(), depth - 1))
        }
        TAG_LET => {
            let (ty, val) = p.lets[node.a() as usize];
            refined_mask(p, cache, ty, depth - 1)
                | refined_mask(p, cache, val, depth - 1)
                | bound(refined_mask(p, cache, node.b(), depth - 1))
        }
        _ => 0,
    };
    if cache.len() < 4_096 {
        cache.insert(e, r);
    }
    r
}

enum ListSnocStep {
    Continue(T),
    Yield(Option<Control>),
}

const SHORT_PROBE_FUEL: u64 = 131_072;
const FULL_COMPUTE_FUEL: u64 = 2_000_000_000;
#[cfg(feature = "native-io")]
const CANCEL_FUEL_CHUNK: u64 = 65_536;

impl<'a> Machine<'a> {
    #[inline]
    pub(super) fn compute_scope_flags(
        p: &ProgramView<'_>,
        prim: &Primitives,
        limit: u32,
    ) -> (bool, bool, bool, T, T) {
        let in_scope = |n: Name| n != 0 && p.by_name.get(n as usize).is_some_and(|&ix| ix < limit);
        let can_nat =
            prim.nat_canonical && in_scope(prim.nat) && in_scope(prim.zero) && in_scope(prim.succ);
        let yes_ok = prim.yes != 0 && prim.yes <= ID_MASK && in_scope(prim.yes);
        let no_ok = prim.no != 0 && prim.no <= ID_MASK && in_scope(prim.no);
        let can_bool = prim.bool_canonical && in_scope(prim.bool_ty) && yes_ok && no_ok;
        let bool_true_t = if yes_ok { DATA0_TAG | prim.yes } else { 0 };
        let bool_false_t = if no_ok { DATA0_TAG | prim.no } else { 0 };
        let fin_canonical =
            can_nat && prim.fin_canonical && in_scope(prim.fin) && in_scope(prim.fin_mk);
        (can_nat, can_bool, fin_canonical, bool_true_t, bool_false_t)
    }

    pub(super) fn check_syntactic_prop_type(p: &ProgramView<'_>, limit: u32, mut ty: E) -> bool {
        let mut args = 0usize;
        loop {
            let h = p.expr(ty);
            if h.tag() == TAG_APP {
                ty = h.a();
                args += 1;
                if args > 1024 {
                    return false;
                }
            } else {
                break;
            }
        }
        let head = p.expr(ty);
        if head.tag() != TAG_CONST {
            return false;
        }
        let Some(&ix) = p.by_name.get(head.a() as usize) else {
            return false;
        };
        if ix >= limit {
            return false;
        }
        let decl = &p.decls[ix as usize];
        let mut cur = decl.ty;
        for _ in 0..args {
            let h = p.expr(cur);
            if h.tag() != TAG_PI {
                return false;
            }
            cur = h.b();
        }
        let end = p.expr(cur);
        end.tag() == TAG_SORT
            && crate::level::src_level_eq_const(p.levels, p.decl_lists.get(decl.params), end.b(), 0)
    }

    /// Structurally verify canonical `Fin` (`Fin : Nat -> Type 0`, 1 ctor `Fin.mk` with `params = 1`,
    /// `fields = 2`, field 0 = `Nat`, field 1 = syntactic `Prop`). Returns max decl index seen.
    pub(super) fn check_canonical_fin_in_scope(
        p: &ProgramView<'_>,
        prim: &Primitives,
        limit: u32,
    ) -> Option<u32> {
        let fin = prim.fin;
        let fin_mk = prim.fin_mk;
        let nat = prim.nat;
        if fin == 0 || fin_mk == 0 || nat == 0 {
            return None;
        }
        let fin_ix = *p.by_name.get(fin as usize)?;
        let mk_ix = *p.by_name.get(fin_mk as usize)?;
        if fin_ix >= limit || mk_ix >= limit {
            return None;
        }
        let info = p.ind(fin)?;
        if info.params != 1
            || info.indices != 0
            || info.nested != 0
            || info.all.as_ref() != [fin]
            || info.ctors.as_ref() != [fin_mk]
        {
            return None;
        }
        let ctor = p.ctor(fin_mk)?;
        if ctor.induct != fin || ctor.params != 1 || ctor.fields != 2 {
            return None;
        }
        let mut t = p.decls[mk_ix as usize].ty;
        // 1 param (`n : Nat`)
        let p0 = p.expr(t);
        if p0.tag() != TAG_PI {
            return None;
        }
        t = p0.b();
        // field 0 (`val : Nat`)
        let f0 = p.expr(t);
        if f0.tag() != TAG_PI {
            return None;
        }
        let f0_dom = p.expr(f0.a());
        if f0_dom.tag() != TAG_CONST || f0_dom.a() != nat || !p.lists.get(f0_dom.b()).is_empty() {
            return None;
        }
        t = f0.b();
        // field 1 (`isLt : Prop`)
        let f1 = p.expr(t);
        if f1.tag() != TAG_PI || !Self::check_syntactic_prop_type(p, limit, f1.a()) {
            return None;
        }
        Some(fin_ix.max(mk_ix))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn new_for_compute(
        p: &'a ProgramView<'a>,
        prim: &'a Primitives,
        naturals: &'a SharedNaturals,
        limit: u32,
        heap_clear: u64,
        string_canonical: bool,
        byte_array_valid: bool,
        byte_array_expand_ok: bool,
        s: &'a mut ComputeScratch,
        short_probe: bool,
    ) -> Self {
        let (can_nat, can_bool, fin_canonical, bool_true_t, bool_false_t) =
            Self::compute_scope_flags(p, prim, limit);
        let reuse = !short_probe
            && s.session_valid
            && limit >= s.session_limit
            && s.session_heap_clear == heap_clear
            && s.session_string_canonical == string_canonical
            && s.session_byte_array_valid == byte_array_valid
            && s.session_byte_array_expand_ok == byte_array_expand_ok
            && s.session_can_nat == can_nat
            && s.session_can_bool == can_bool
            && s.session_fin_canonical == fin_canonical
            && !s.cells.is_empty();
        let (big_bytes, threshold) = if reuse {
            s.prepare_reuse(limit);
            (
                s.session_big_bytes,
                s.session_threshold.max(INITIAL_CELL_THRESHOLD),
            )
        } else {
            s.prepare(limit);
            (0, INITIAL_CELL_THRESHOLD)
        };
        // Open terms carrying erased proof locals (e.g., `Fin.mk` / `Nat.brecOn` proofs in
        // `Init.Data.Char`) genuinely fail in ~30 fuel when stuck on a live `Val::Local`, whereas
        // deep proof-carrying `Nat.rec` chains (~2K steps) need ~42K fuel to finish in a single
        // probe instead of falling back to slow per-step NbE unfolding.
        let fuel = if short_probe {
            SHORT_PROBE_FUEL
        } else {
            FULL_COMPUTE_FUEL
        };
        Self {
            p,
            prim,
            naturals,
            limit,
            s,
            big_bytes,
            byte_target: (big_bytes.saturating_mul(2)).max(64 << 20),
            threshold,
            prev_live_cells: 4_096,
            prev_live_packed: 1_024,
            base: 0,
            update: 0,
            fuel,
            fuel_limit: 0,
            cancelled: false,
            short_probe,
            string_canonical,
            byte_array_valid,
            byte_array_expand_ok,
            can_nat,
            can_bool,
            fin_canonical,
            bool_true_t,
            bool_false_t,
            max_decl_seen: 0,
            found_binop: None,
            sparse_factors: nat_fast::SparseFactors::default(),
            cap_probes: 0,
            cap_hits: 0,
            cap_cooldown: 0,
            cap_backoff: CAP_INITIAL_BACKOFF,
            cap_window: CAP_PROBE_WINDOW,
            memo_warmup_fuel: if short_probe {
                0
            } else if reuse {
                fuel
            } else {
                fuel - 4_096
            },
            sym_mode: SymMode::None,
            stop_atom: 0,
            rec_intercept: None,
            captured_minors: None,
            sym_ble_two: None,
            sym_div_two: None,
            #[cfg(feature = "native-io")]
            cancel: None,
            #[cfg(feature = "native-io")]
            cancel_bound: u32::MAX,
        }
    }

    pub(super) fn new(
        p: &'a ProgramView<'a>,
        prim: &'a Primitives,
        naturals: &'a SharedNaturals,
        limit: u32,
        s: &'a mut ComputeScratch,
        short_probe: bool,
    ) -> Self {
        s.prepare(limit);
        let (can_nat, can_bool, fin_canonical, bool_true_t, bool_false_t) =
            Self::compute_scope_flags(p, prim, limit);
        Self {
            p,
            prim,
            naturals,
            limit,
            s,
            big_bytes: 0,
            byte_target: 64 << 20,
            threshold: INITIAL_CELL_THRESHOLD,
            prev_live_cells: 4_096,
            prev_live_packed: 1_024,
            base: 0,
            update: 0,
            fuel: if short_probe {
                SHORT_PROBE_FUEL
            } else {
                FULL_COMPUTE_FUEL
            },
            fuel_limit: 0,
            cancelled: false,
            short_probe,
            string_canonical: false,
            byte_array_valid: false,
            byte_array_expand_ok: false,
            can_nat,
            can_bool,
            fin_canonical,
            bool_true_t,
            bool_false_t,
            max_decl_seen: 0,
            found_binop: None,
            sparse_factors: nat_fast::SparseFactors::default(),
            cap_probes: 0,
            cap_hits: 0,
            cap_cooldown: 0,
            cap_backoff: CAP_INITIAL_BACKOFF,
            cap_window: CAP_PROBE_WINDOW,
            memo_warmup_fuel: if short_probe {
                0
            } else {
                2_000_000_000 - 4_096
            },
            sym_mode: SymMode::None,
            stop_atom: 0,
            rec_intercept: None,
            captured_minors: None,
            sym_ble_two: None,
            sym_div_two: None,
            #[cfg(feature = "native-io")]
            cancel: None,
            #[cfg(feature = "native-io")]
            cancel_bound: u32::MAX,
        }
    }

    #[inline(always)]
    pub(super) fn refresh_fuel_limit(&mut self) {
        #[cfg(feature = "native-io")]
        {
            self.fuel_limit = if self.cancel.is_some() {
                self.fuel.saturating_sub(CANCEL_FUEL_CHUNK)
            } else {
                0
            };
        }
        #[cfg(not(feature = "native-io"))]
        {
            self.fuel_limit = 0;
        }
    }

    #[cfg(feature = "native-io")]
    #[inline(always)]
    pub(super) fn set_cancel(
        &mut self,
        earliest: Option<&'a std::sync::atomic::AtomicU32>,
        bound: u32,
    ) {
        self.cancel = earliest;
        self.cancel_bound = bound;
        self.refresh_fuel_limit();
    }

    #[inline(always)]
    pub(super) fn is_cancelled(&self) -> bool {
        #[cfg(feature = "native-io")]
        if let Some(earliest) = self.cancel {
            return earliest.load(std::sync::atomic::Ordering::Relaxed) <= self.cancel_bound;
        }
        false
    }

    /// Cold periodic cancellation & fuel-exhaustion check reached once every `CANCEL_FUEL_CHUNK`
    /// steps (or only at `fuel == 0` when running single-threaded) so the hot compute loops pay
    /// zero additional instructions per step.
    #[cold]
    #[inline(never)]
    pub(super) fn check_fuel_or_cancel(&mut self) -> bool {
        if self.fuel == 0 {
            return false;
        }
        if self.is_cancelled() {
            self.cancelled = true;
            return false;
        }
        self.refresh_fuel_limit();
        true
    }

    /// Update `fuel` and recompute `memo_warmup_fuel` relative to the actual budget so short
    /// scalar evaluations never pay `BodySharing`/`Answers` overhead from step 0.
    #[inline(always)]
    pub(super) fn set_fuel(&mut self, fuel: u64) {
        self.fuel = fuel;
        self.refresh_fuel_limit();
        self.memo_warmup_fuel = if self.short_probe {
            0
        } else {
            fuel.saturating_sub(4_096)
        };
    }

    pub(super) fn new_symbolic_probe(
        p: &'a ProgramView<'a>,
        prim: &'a Primitives,
        naturals: &'a SharedNaturals,
        limit: u32,
        s: &'a mut ComputeScratch,
        fuel: u64,
        sym_mode: SymMode,
    ) -> Self {
        s.prepare(limit);
        let (can_nat, can_bool, fin_canonical, bool_true_t, bool_false_t) =
            Self::compute_scope_flags(p, prim, limit);
        Self {
            p,
            prim,
            naturals,
            limit,
            s,
            big_bytes: 0,
            byte_target: 64 << 20,
            threshold: INITIAL_CELL_THRESHOLD,
            prev_live_cells: 4_096,
            prev_live_packed: 1_024,
            base: 0,
            update: 0,
            fuel,
            fuel_limit: 0,
            cancelled: false,
            short_probe: true,
            string_canonical: false,
            byte_array_valid: false,
            byte_array_expand_ok: false,
            can_nat,
            can_bool,
            fin_canonical,
            bool_true_t,
            bool_false_t,
            max_decl_seen: 0,
            found_binop: None,
            sparse_factors: nat_fast::SparseFactors::default(),
            cap_probes: 0,
            cap_hits: 0,
            cap_cooldown: 0,
            cap_backoff: CAP_INITIAL_BACKOFF,
            cap_window: CAP_PROBE_WINDOW,
            memo_warmup_fuel: 0,
            sym_mode,
            stop_atom: 0,
            rec_intercept: None,
            captured_minors: None,
            sym_ble_two: None,
            sym_div_two: None,
            #[cfg(feature = "native-io")]
            cancel: None,
            #[cfg(feature = "native-io")]
            cancel_bound: u32::MAX,
        }
    }

    #[inline(always)]
    pub(super) fn alloc(&mut self, cell: Cell) -> Option<T> {
        if self.s.cells.len() >= (ID_MASK as usize - 16) {
            return None;
        }
        let id = self.s.cells.len() as T;
        self.s.cells.push(cell);
        Some(id)
    }

    #[inline(always)]
    pub(super) fn num(&mut self, n: u64) -> Option<T> {
        if n <= u64::from(ID_MASK) {
            Some(NUM_TAG | (n as u32))
        } else {
            self.alloc(Cell::Wide(n))
        }
    }

    pub(super) fn bigint_ref(&mut self, n: &BigUint) -> Option<T> {
        if let Some(k) = n.to_u64() {
            return self.num(k);
        }
        let (sn, bytes) = self.s.bigs.push_biguint(n)?;
        self.big_bytes += bytes;
        match sn {
            SlabNat::Small(k) => self.num(k),
            SlabNat::Slab(idx) => self.alloc(Cell::Big(idx)),
        }
    }

    pub(super) fn bigint(&mut self, n: BigUint) -> Option<T> {
        self.bigint_ref(&n)
    }

    #[inline]
    pub(super) fn big_limbs(&mut self, limbs: &[u64]) -> Option<T> {
        let (sn, bytes) = self.s.bigs.push_limbs(limbs)?;
        self.big_bytes += bytes;
        match sn {
            SlabNat::Small(k) => self.num(k),
            SlabNat::Slab(idx) => self.alloc(Cell::Big(idx)),
        }
    }

    pub(super) fn nat_val_to_t(&mut self, nv: NatVal) -> Option<T> {
        match nv {
            NatVal::Small(k) => self.num(k),
            NatVal::Big(b) => self.bigint(b),
        }
    }

    #[inline(always)]
    pub(super) fn deref(&self, mut t: T) -> T {
        while (t & KIND) == 0 && t != 0 {
            if let Cell::Alias(next) = self.s.cells[t as usize] {
                t = next;
            } else {
                break;
            }
        }
        t
    }

    /// Returns `true` iff a `DeclKind::Thm` has a syntactic return head that is a
    /// single-constructor inductive with `>= 1` field (e.g. `Acc`, `WellFounded`),
    /// which may be forced by `Acc.rec` / `WellFounded.fix` in `compute`.
    /// All other theorems (`Eq`, `LT`, `LE`, `Or`, `True`, etc.) can never be demanded
    /// by non-K `Rec` elimination and are erased to `0` in O(1) without translating proofs.
    #[inline]
    pub(super) fn thm_may_be_rec_major(&self, ty: E) -> bool {
        let mut cur = ty;
        for _ in 0..32 {
            let node = self.p.expr(cur);
            match node.tag() {
                TAG_PI => cur = node.b(),
                TAG_APP => cur = node.a(),
                TAG_CONST => {
                    let Some(ind) = self.p.ind(node.a()) else {
                        return false;
                    };
                    if ind.ctors.len() != 1 {
                        return false;
                    }
                    return self.p.ctor(ind.ctors[0]).is_some_and(|c| c.fields >= 1);
                }
                _ => return false,
            }
        }
        false
    }

    #[inline(always)]
    pub(super) fn is_erased_const(&self, name: Name) -> bool {
        let Some(&ix) = self.p.by_name.get(name as usize) else {
            return false;
        };
        if ix >= self.limit {
            return false;
        }
        let d = self.p.decls[ix as usize];
        match d.kind {
            DeclKind::Opaque(_) | DeclKind::Axiom => true,
            DeclKind::Thm(_) => !self.thm_may_be_rec_major(d.ty),
            DeclKind::Def { .. }
            | DeclKind::Ind(_)
            | DeclKind::Ctor(_)
            | DeclKind::Rec(_)
            | DeclKind::Quot(_) => false,
        }
    }

    #[inline(always)]
    pub(super) fn is_syntactic_nat_type(&self, ty: E) -> bool {
        let nat = self.prim.nat;
        if nat == 0 {
            return false;
        }
        let node = self.p.expr(ty);
        node.tag() == TAG_CONST && node.a() == nat && node.b() == 0
    }

    #[inline(always)]
    pub(super) fn p_bytes_opt(&self, i: u32) -> Option<&'a [u8]> {
        if (i & ABS) != 0 {
            self.p
                .strings
                .get((i & !ABS) as usize)
                .map(|s| s.as_bytes())
        } else {
            self.p.byte_arrays.get(i as usize).map(|b| b.as_ref())
        }
    }

    /// Lower a canonical Lean 4 string literal (`Val::Str(idx)` / `TAG_STR(idx)`):
    /// - Under Lean 4.38 (`v320`): `String.ofByteArray (Cell::Bytes(idx | ABS)) 0` strictly under
    ///   verified canonical `String` (`has_eta && has_projections`) and `ByteArray`.
    /// - Pre-`v320`: `String.ofList (List.cons (Char.ofNat c_0) ... List.nil)` strictly under
    ///   verified canonical `String` / `List` / `Char` declarations.
    pub(super) fn build_string_literal(&mut self, str_idx: u32) -> Option<T> {
        if !self.string_canonical {
            return None;
        }
        if self.p.v320 {
            if !self.byte_array_valid || (str_idx & ABS) != 0 {
                return None;
            }
            if (str_idx as usize) >= self.p.strings.len() {
                return None;
            }
            let of_ba = self.prim.string_of_byte_array;
            if of_ba == 0 || of_ba > ID_MASK {
                return None;
            }
            let ix = *self.p.by_name.get(of_ba as usize)?;
            if ix >= self.limit {
                return None;
            }
            let bytes = self.alloc(Cell::Bytes(str_idx | ABS))?;
            return self.alloc(Cell::Data2(of_ba, bytes, 0));
        }
        let of_list = self.prim.string_of_list;
        let char_of_nat = self.prim.char_of_nat;
        let list_nil = self.prim.list_nil;
        let list_cons = self.prim.list_cons;
        if of_list == 0
            || char_of_nat == 0
            || list_nil == 0
            || list_cons == 0
            || of_list > ID_MASK
            || char_of_nat > ID_MASK
            || list_nil > ID_MASK
            || list_cons > ID_MASK
        {
            return None;
        }
        for name in [of_list, char_of_nat, list_nil, list_cons] {
            let ix = *self.p.by_name.get(name as usize)?;
            if ix >= self.limit {
                return None;
            }
        }
        let nil_ctor = self.p.ctor(list_nil)?;
        let cons_ctor = self.p.ctor(list_cons)?;
        if nil_ctor.induct != self.prim.list
            || nil_ctor.fields != 0
            || cons_ctor.induct != self.prim.list
            || cons_ctor.fields != 2
        {
            return None;
        }
        let text = self.p.strings.get(str_idx as usize)?.as_ref();
        if text.len() > 4096 {
            return None;
        }
        let mut list = DATA0_TAG | list_nil;
        for ch in text.chars().rev() {
            let n = self.num(u64::from(ch as u32))?;
            let c_val = self.alloc(Cell::App(SYM_TAG | char_of_nat, n))?;
            // `Cell::Data2` stores constructor fields in logical order: `(head, tail)`.
            list = self.alloc(Cell::Data2(list_cons, c_val, list))?;
        }
        self.alloc(Cell::App(SYM_TAG | of_list, list))
    }

    /// Cache closed string-literal expansions in `self.s.closed` so repeated references
    /// to the same `TAG_STR` expression share one memoized `String` cell across calls and GCs.
    #[inline]
    pub(super) fn build_string_literal_cached(&mut self, e: E, str_idx: u32) -> Option<T> {
        if let Some(&cached) = self.s.closed.get(&e) {
            return Some(cached);
        }
        let t = self.build_string_literal(str_idx)?;
        if self.s.closed.len() < MAX_CLOSED_CACHE {
            self.s.closed.insert(e, t);
        }
        Some(t)
    }

    /// Lower a canonical Lean 4.38 (`v320`) `ByteArray` literal handle (`Val::Bytes(bi)` / `TAG_BYTES(bi)`).
    #[inline]
    pub(super) fn build_bytes_literal(&mut self, bi: u32) -> Option<T> {
        if !self.p.v320 || !self.byte_array_valid {
            return None;
        }
        self.p_bytes_opt(bi)?;
        self.alloc(Cell::Bytes(bi))
    }

    #[inline]
    pub(super) fn build_bytes_literal_cached(&mut self, e: E, bi: u32) -> Option<T> {
        if let Some(&cached) = self.s.closed.get(&e) {
            return Some(cached);
        }
        let t = self.build_bytes_literal(bi)?;
        if self.s.closed.len() < MAX_CLOSED_CACHE {
            self.s.closed.insert(e, t);
        }
        Some(t)
    }

    /// Lazily expand `proj% ByteArray 0 (Cell::Bytes(bi))` to
    /// `Array.mk.{0} UInt8 [UInt8.ofNat b_0, ...]` matching `tcb_core::nat::byte_array_lit_data`.
    pub(super) fn expand_bytes_to_array(&mut self, bi: u32) -> Option<T> {
        if !self.p.v320 || !self.byte_array_expand_ok || !self.has_canonical_nat() {
            return None;
        }
        let ba_info = self.p.ind(self.prim.byte_array)?;
        if !ba_info.has_projections() {
            return None;
        }
        let array_mk = self.prim.array_mk;
        let list_nil = self.prim.list_nil;
        let list_cons = self.prim.list_cons;
        let uint8_of_nat = self.prim.uint8_of_nat;
        if array_mk == 0
            || list_nil == 0
            || list_cons == 0
            || uint8_of_nat == 0
            || array_mk > ID_MASK
            || list_nil > ID_MASK
            || list_cons > ID_MASK
            || uint8_of_nat > ID_MASK
        {
            return None;
        }
        for name in [array_mk, list_nil, list_cons, uint8_of_nat] {
            let ix = *self.p.by_name.get(name as usize)?;
            if ix >= self.limit {
                return None;
            }
        }
        let array_mk_ctor = self.p.ctor(array_mk)?;
        let nil_ctor = self.p.ctor(list_nil)?;
        let cons_ctor = self.p.ctor(list_cons)?;
        if array_mk_ctor.induct != self.prim.array
            || array_mk_ctor.fields != 1
            || nil_ctor.induct != self.prim.list
            || nil_ctor.fields != 0
            || cons_ctor.induct != self.prim.list
            || cons_ctor.fields != 2
        {
            return None;
        }
        let bytes = self.p_bytes_opt(bi)?;
        if bytes.len() > 65_536 {
            return None;
        }
        let mut list = DATA0_TAG | list_nil;
        for &b in bytes.iter().rev() {
            let n = NUM_TAG | u32::from(b);
            let val = self.alloc(Cell::App(SYM_TAG | uint8_of_nat, n))?;
            list = self.alloc(Cell::Data2(list_cons, val, list))?;
        }
        self.alloc(Cell::Data1(array_mk, list))
    }

    /// Classify a source `TAG_APP` expression into 2 cached bits inside `erased_cache`:
    /// - `1`: non-erased, NOT a small constructor candidate (skip `try_eager_ready_ctor`)
    /// - `2`: erased (proof/type -> `0`)
    /// - `3`: non-erased AND spine head is a non-`Nat.succ` constructor with `<= 6` args
    #[inline(always)]
    pub(super) fn classify_src_app_tag(&mut self, e: E) -> u8 {
        let slot = (e.wrapping_mul(0x9e37_79b1) >> 21) as usize;
        let gen_prefix = self.s.erased_gen << 2;
        let (k, tag) = self.s.erased_cache[slot];
        if k == e && (tag & !3) == gen_prefix {
            return (tag & 3) as u8;
        }
        let mut cur = e;
        let mut n_args = 0u32;
        let mut state = 1u32;
        for _ in 0..16 {
            let node = self.p.expr(cur);
            match node.tag() {
                TAG_APP => {
                    cur = node.a();
                    n_args += 1;
                }
                TAG_CONST => {
                    let cn = node.a();
                    if self.is_erased_const(cn) {
                        state = 2;
                    } else if n_args <= 6
                        && cn <= ID_MASK
                        && cn != self.prim.succ
                        && (self.p.name_flag(cn) & crate::source::NAME_FLAG_CTOR) != 0
                    {
                        state = 3;
                    }
                    break;
                }
                _ => break,
            }
        }
        self.s.erased_cache[slot] = (e, gen_prefix | state);
        state as u8
    }

    #[inline(always)]
    pub(super) fn is_erased_src_expr(&mut self, e: E) -> bool {
        self.classify_src_app_tag(e) == 2
    }

    /// Cached check for bare `TAG_CONST` nodes: fast-returns on `Def`/`Ind`/`Ctor`/`Rec`/`Quot`/`Axiom`/`Opaque`
    /// and caches `DeclKind::Thm` results in `erased_cache` to avoid repeating `thm_may_be_rec_major` walks.
    #[inline(always)]
    pub(super) fn is_erased_const_expr(&mut self, e: E, name: Name) -> bool {
        let Some(&ix) = self.p.by_name.get(name as usize) else {
            return false;
        };
        if ix >= self.limit {
            return false;
        }
        let d = self.p.decls[ix as usize];
        match d.kind {
            DeclKind::Opaque(_) | DeclKind::Axiom => true,
            DeclKind::Thm(_) => {
                let slot = (e.wrapping_mul(0x9e37_79b1) >> 21) as usize;
                let gen_prefix = self.s.erased_gen << 2;
                let (k, tag) = self.s.erased_cache[slot];
                if k == e && (tag & !3) == gen_prefix {
                    return (tag & 3) == 2;
                }
                let erased = !self.thm_may_be_rec_major(d.ty);
                self.s.erased_cache[slot] = (e, gen_prefix | if erased { 2 } else { 1 });
                erased
            }
            DeclKind::Def { .. }
            | DeclKind::Ind(_)
            | DeclKind::Ctor(_)
            | DeclKind::Rec(_)
            | DeclKind::Quot(_) => false,
        }
    }

    #[inline]
    pub(super) fn ctor_head(&self, t: T) -> Option<(Name, RecFields)> {
        let t = self.deref(t);
        let kind = t & KIND;
        if kind == DATA0_TAG {
            let n = t & ID_MASK;
            return (n != 0).then_some((n, RecFields::Empty));
        }
        if kind != 0 || t == 0 {
            return None;
        }
        match self.s.cells[t as usize] {
            Cell::Data1(n, f0) => Some((n, RecFields::One(f0))),
            Cell::Data2(n, f0, f1) => Some((n, RecFields::Two(f0, f1))),
            Cell::Data(n, f) => Some((n, RecFields::Packed(f))),
            Cell::Thunk(..)
            | Cell::Lam(..)
            | Cell::App(..)
            | Cell::Proj(..)
            | Cell::Quot(..)
            | Cell::Family(..)
            | Cell::TypeConst(_)
            | Cell::Slot(..)
            | Cell::Evacuated(..)
            | Cell::Wide(_)
            | Cell::Big(_)
            | Cell::Bytes(_)
            | Cell::Shifted(..)
            | Cell::MaskedShift(..)
            | Cell::Power(_)
            | Cell::Ones(_)
            | Cell::Inverted(..)
            | Cell::NatTrans(_)
            | Cell::ListSnoc(..)
            | Cell::Alias(_)
            | Cell::Moved(_)
            | Cell::Busy
            | Cell::Empty => None,
        }
    }

    pub(super) fn as_u64(&self, t: T) -> Option<u64> {
        let t = self.deref(t);
        let kind = t & KIND;
        if kind == NUM_TAG {
            return Some(u64::from(t & ID_MASK));
        }
        if kind == DATA0_TAG {
            let name = t & ID_MASK;
            return (name == self.prim.zero && name != 0 && self.has_canonical_nat()).then_some(0);
        }
        if kind != 0 || t == 0 {
            return None;
        }
        match self.s.cells[t as usize] {
            Cell::Wide(k) => Some(k),
            Cell::Power(k) if k < 64 => Some(1u64 << k),
            Cell::Ones(k) if k <= 64 => Some(if k == 64 { u64::MAX } else { (1u64 << k) - 1 }),
            Cell::Thunk(..)
            | Cell::Lam(..)
            | Cell::App(..)
            | Cell::Proj(..)
            | Cell::Data1(..)
            | Cell::Data2(..)
            | Cell::Data(..)
            | Cell::Quot(..)
            | Cell::Family(..)
            | Cell::TypeConst(_)
            | Cell::Slot(..)
            | Cell::Evacuated(..)
            | Cell::Big(_)
            | Cell::Bytes(_)
            | Cell::Shifted(..)
            | Cell::MaskedShift(..)
            | Cell::Power(_)
            | Cell::Ones(_)
            | Cell::Inverted(..)
            | Cell::NatTrans(_)
            | Cell::ListSnoc(..)
            | Cell::Alias(_)
            | Cell::Moved(_)
            | Cell::Busy
            | Cell::Empty => None,
        }
    }

    #[inline]
    pub(super) fn big_slab_ref(&self, t: T) -> Option<(u32, u32)> {
        let (idx, shift, max_bits) = self.big_slab_slice_ref(t)?;
        max_bits.is_none().then_some((idx, shift))
    }

    /// Resolve a `Big`, `Shifted(Big, off)`, or `MaskedShift(Big|Shifted(Big), off, width)` cell
    /// to `(slab_id, total_bit_offset, optional_max_bits)` without materializing `BigUint`.
    #[inline]
    pub(super) fn big_slab_slice_ref(&self, t: T) -> Option<(u32, u32, Option<u32>)> {
        let t = self.deref(t);
        if (t & KIND) != 0 || t == 0 {
            return None;
        }
        let (mut v, mut shift, max_bits) = match self.s.cells[t as usize] {
            Cell::Big(i) => return Some((i, 0, None)),
            Cell::Shifted(k, offset) => (self.deref(k), offset, None),
            Cell::MaskedShift(k, offset, width) => (self.deref(k), offset, Some(width)),
            Cell::Thunk(..)
            | Cell::Lam(..)
            | Cell::App(..)
            | Cell::Proj(..)
            | Cell::Data1(..)
            | Cell::Data2(..)
            | Cell::Data(..)
            | Cell::Quot(..)
            | Cell::Family(..)
            | Cell::TypeConst(_)
            | Cell::Slot(..)
            | Cell::Evacuated(..)
            | Cell::Wide(_)
            | Cell::Bytes(_)
            | Cell::Power(_)
            | Cell::Ones(_)
            | Cell::Inverted(..)
            | Cell::NatTrans(_)
            | Cell::ListSnoc(..)
            | Cell::Alias(_)
            | Cell::Moved(_)
            | Cell::Busy
            | Cell::Empty => return None,
        };
        if (v & KIND) != 0 || v == 0 {
            return None;
        }
        if let Cell::Shifted(k2, off2) = self.s.cells[v as usize] {
            shift = shift.checked_add(off2)?;
            v = self.deref(k2);
            if (v & KIND) != 0 || v == 0 {
                return None;
            }
        }
        match self.s.cells[v as usize] {
            Cell::Big(i) => Some((i, shift, max_bits)),
            Cell::Thunk(..)
            | Cell::Lam(..)
            | Cell::App(..)
            | Cell::Proj(..)
            | Cell::Data1(..)
            | Cell::Data2(..)
            | Cell::Data(..)
            | Cell::Quot(..)
            | Cell::Family(..)
            | Cell::TypeConst(_)
            | Cell::Slot(..)
            | Cell::Evacuated(..)
            | Cell::Wide(_)
            | Cell::Bytes(_)
            | Cell::Shifted(..)
            | Cell::MaskedShift(..)
            | Cell::Power(_)
            | Cell::Ones(_)
            | Cell::Inverted(..)
            | Cell::NatTrans(_)
            | Cell::ListSnoc(..)
            | Cell::Alias(_)
            | Cell::Moved(_)
            | Cell::Busy
            | Cell::Empty => None,
        }
    }

    pub(super) fn materialize_bits(&self, t: T) -> Option<BigUint> {
        let t = self.deref(t);
        if let Some(n) = self.as_u64(t) {
            return Some(BigUint::from(n));
        }
        if (t & KIND) != 0 || t == 0 {
            return None;
        }
        match self.s.cells[t as usize] {
            Cell::Big(i) => Some(self.s.bigs.to_biguint(i)),
            Cell::Shifted(k, offset) => {
                let (i, extra) = self.big_slab_ref(k)?;
                let total = u64::from(offset.checked_add(extra)?);
                Some(limbs_to_biguint(&limbs_shr(self.s.bigs.limbs(i), total)))
            }
            Cell::MaskedShift(k, offset, width) => {
                let (i, extra) = self.big_slab_ref(k)?;
                let total = u64::from(offset.checked_add(extra)?);
                let sliced = limbs_slice_bits(self.s.bigs.limbs(i), total, width)?;
                Some(limbs_to_biguint(&sliced))
            }
            Cell::Power(k) => {
                if u64::from(k) >= MAX_BITS {
                    return None;
                }
                Some(BigUint::one() << (k as usize))
            }
            Cell::Ones(k) => {
                if u64::from(k) > MAX_BITS {
                    return None;
                }
                if k == 0 {
                    Some(BigUint::zero())
                } else {
                    Some((BigUint::one() << (k as usize)) - BigUint::one())
                }
            }
            Cell::Inverted(base, width) => {
                if u64::from(width) > MAX_BITS {
                    return None;
                }
                let mask = if width == 0 {
                    BigUint::zero()
                } else {
                    (BigUint::one() << (width as usize)) - BigUint::one()
                };
                let inner = self.operand(base)?;
                Some(mask ^ inner.as_ref())
            }
            Cell::Thunk(..)
            | Cell::Lam(..)
            | Cell::App(..)
            | Cell::Proj(..)
            | Cell::Data1(..)
            | Cell::Data2(..)
            | Cell::Data(..)
            | Cell::Quot(..)
            | Cell::Family(..)
            | Cell::TypeConst(_)
            | Cell::Slot(..)
            | Cell::Evacuated(..)
            | Cell::Wide(_)
            | Cell::Bytes(_)
            | Cell::NatTrans(_)
            | Cell::ListSnoc(..)
            | Cell::Alias(_)
            | Cell::Moved(_)
            | Cell::Busy
            | Cell::Empty => None,
        }
    }

    pub(super) fn operand(&self, t: T) -> Option<Cow<'_, BigUint>> {
        if let Some(x) = self.as_u64(t) {
            return Some(Cow::Owned(BigUint::from(x)));
        }
        self.materialize_bits(t).map(Cow::Owned)
    }

    pub(super) fn as_nat_val(&self, t: T) -> Option<NatVal> {
        if let Some(k) = self.as_u64(t) {
            return Some(NatVal::Small(k));
        }
        let b = self.operand(t)?.into_owned();
        if let Some(k) = b.to_u64() {
            Some(NatVal::Small(k))
        } else {
            Some(NatVal::Big(b))
        }
    }

    /// Exact bit-length of a `Nat` WHNF (`0` for `0`, `floor(log2 n) + 1` for `n >= 1`)
    /// without materializing `BigUint` for `BigNatSlab` / `Power` / `Ones` / `Shifted`.
    pub(super) fn nat_bit_len(&self, t: T) -> Option<u64> {
        let t = self.deref(t);
        if let Some(k) = self.as_u64(t) {
            return Some(u64::from(64 - k.leading_zeros()));
        }
        if (t & KIND) != 0 || t == 0 {
            return None;
        }
        match self.s.cells[t as usize] {
            Cell::Big(i) => Some(self.s.bigs.bit_len(i)),
            Cell::Shifted(k, offset) => {
                let (i, extra) = self.big_slab_ref(k)?;
                let total = u64::from(offset).saturating_add(u64::from(extra));
                Some(self.s.bigs.bit_len(i).saturating_sub(total))
            }
            Cell::MaskedShift(k, offset, width) => {
                if let Some((i, extra)) = self.big_slab_ref(k) {
                    let total = u64::from(offset.checked_add(extra)?);
                    let sliced = limbs_slice_bits(self.s.bigs.limbs(i), total, width)?;
                    return Some(limbs_bit_len(&sliced));
                }
                let b = self.materialize_bits(t)?;
                Some(b.bits())
            }
            Cell::Power(k) => Some(u64::from(k) + 1),
            Cell::Ones(k) => Some(u64::from(k)),
            Cell::Inverted(..) => self.operand(t).map(|b| b.bits()),
            Cell::Thunk(..)
            | Cell::Lam(..)
            | Cell::App(..)
            | Cell::Proj(..)
            | Cell::Data1(..)
            | Cell::Data2(..)
            | Cell::Data(..)
            | Cell::Quot(..)
            | Cell::Family(..)
            | Cell::TypeConst(_)
            | Cell::Slot(..)
            | Cell::Evacuated(..)
            | Cell::Wide(_)
            | Cell::Bytes(_)
            | Cell::NatTrans(_)
            | Cell::ListSnoc(..)
            | Cell::Alias(_)
            | Cell::Moved(_)
            | Cell::Busy
            | Cell::Empty => None,
        }
    }

    #[inline(always)]
    pub(super) fn boolean(&self, b: bool) -> Option<T> {
        let t = if b {
            self.bool_true_t
        } else {
            self.bool_false_t
        };
        (t != 0).then_some(t)
    }

    #[inline(always)]
    pub(super) fn is_nat_whnf(&self, t: T) -> bool {
        let kind = t & KIND;
        if kind == NUM_TAG {
            return true;
        }
        if kind == DATA0_TAG {
            return self.can_nat && self.prim.zero != 0 && (t & ID_MASK) == self.prim.zero;
        }
        if kind != 0 || t == 0 {
            return false;
        }
        matches!(
            self.s.cells[t as usize],
            Cell::Wide(_)
                | Cell::Big(_)
                | Cell::Shifted(..)
                | Cell::MaskedShift(..)
                | Cell::Power(_)
                | Cell::Ones(_)
                | Cell::Inverted(..)
        )
    }

    #[inline(always)]
    pub(super) fn is_rec_major_whnf(&self, t: T) -> bool {
        let kind = t & KIND;
        if kind == NUM_TAG || kind == DATA0_TAG {
            return true;
        }
        if kind != 0 || t == 0 {
            return false;
        }
        matches!(
            self.s.cells[t as usize],
            Cell::Data1(..)
                | Cell::Data2(..)
                | Cell::Data(..)
                | Cell::Bytes(_)
                | Cell::Wide(_)
                | Cell::Big(_)
                | Cell::Shifted(..)
                | Cell::MaskedShift(..)
                | Cell::Power(_)
                | Cell::Ones(_)
                | Cell::Inverted(..)
        )
    }

    #[inline(always)]
    pub(super) fn project_data_field_mut(&mut self, v: T, idx: u32) -> Option<T> {
        if (v & KIND) != 0 || v == 0 {
            return None;
        }
        if let Cell::Bytes(bi) = self.s.cells[v as usize] {
            return (idx == 0).then(|| self.expand_bytes_to_array(bi)).flatten();
        }
        self.project_data_field(v, idx)
    }

    #[inline(always)]
    pub(super) fn project_data_field(&self, v: T, idx: u32) -> Option<T> {
        if (v & KIND) != 0 || v == 0 {
            return None;
        }
        match self.s.cells[v as usize] {
            Cell::Data1(_, f0) => (idx == 0).then_some(f0),
            Cell::Data2(_, f0, f1) => match idx {
                0 => Some(f0),
                1 => Some(f1),
                _ => None,
            },
            Cell::Data(_, fields) => {
                // Fields in `Cell::Data` are stored in reverse order (last field at offset 0).
                let fidx = (fields.len as usize).checked_sub(1 + idx as usize)?;
                Some(fields.slice(&self.s.packed)[fidx])
            }
            Cell::Thunk(..)
            | Cell::Lam(..)
            | Cell::App(..)
            | Cell::Proj(..)
            | Cell::Quot(..)
            | Cell::Family(..)
            | Cell::TypeConst(_)
            | Cell::Slot(..)
            | Cell::Evacuated(..)
            | Cell::Wide(_)
            | Cell::Big(_)
            | Cell::Bytes(_)
            | Cell::Shifted(..)
            | Cell::MaskedShift(..)
            | Cell::Power(_)
            | Cell::Ones(_)
            | Cell::Inverted(..)
            | Cell::NatTrans(_)
            | Cell::ListSnoc(..)
            | Cell::Alias(_)
            | Cell::Moved(_)
            | Cell::Busy
            | Cell::Empty => None,
        }
    }

    pub(super) fn translate_val(
        &mut self,
        c: &Check<'_>,
        root: V,
        subst: Option<&[(V, T)]>,
    ) -> Option<T> {
        self.translate_bounded(c, root, subst, 256)
    }

    pub(super) fn translate_bounded(
        &mut self,
        c: &Check<'_>,
        root: V,
        subst: Option<&[(V, T)]>,
        depth_limit: usize,
    ) -> Option<T> {
        const MAX_VALUES: usize = 250_000;
        // A constructor chain can be much deeper than the native stack.
        // Keep the same postorder as the recursive translation. Publish a
        // value only after every child has translated successfully.
        enum Pending {
            Let(V),
            Proj(V, u32),
            App(V, usize, T),
            Lam(V, E, usize, T),
        }
        let mut stack = Vec::new();
        let mut slots = Vec::new();
        let mut root = root;
        'visit: loop {
            if stack.len() >= depth_limit {
                return None;
            }
            let mut result = if let Some(&t) = self.s.val_memo.get(&root) {
                t
            } else {
                // Include unfinished parents in the existing translation budget.
                if self.s.val_memo.len() + stack.len() > MAX_VALUES {
                    return None;
                }
                if !self.s.val_memo.is_empty()
                    && (self.s.val_memo.len() & 0x3fff) == 0
                    && self.is_cancelled()
                {
                    self.cancelled = true;
                    return None;
                }
                let t = match c.node(root) {
                    Val::Small(k) => self.num(k)?,
                    Val::Big(i) => self.bigint_ref(c.big(i))?,
                    // Erased types (`Sort`/`Pi`) MUST map to sentinel `0` (never `self.num(0)`),
                    // so `same_endpoint` can never equate distinct types or confuse them with `0 : Nat`.
                    Val::Sort(_) | Val::Pi(..) => 0,
                    Val::Local(..) => {
                        if let Some(map) = subst {
                            map.iter().find(|&&(v, _)| v == root).map(|&(_, tv)| tv)?
                        } else if self.short_probe {
                            0
                        } else {
                            return None;
                        }
                    }
                    Val::Str(i) => self.build_string_literal(i)?,
                    Val::Bytes(i) => self.build_bytes_literal(i)?,
                    Val::Const(n, _) => {
                        let ix = *self.p.by_name.get(n as usize)?;
                        if ix >= self.limit || n > ID_MASK {
                            return None;
                        }
                        if self.is_erased_const(n) {
                            0
                        } else {
                            SYM_TAG | n
                        }
                    }
                    Val::Let(_, _, body) => {
                        stack.push(Pending::Let(root));
                        root = body;
                        continue;
                    }
                    Val::Proj(_, idx, x) => {
                        stack.push(Pending::Proj(root, idx));
                        root = x;
                        continue;
                    }
                    Val::Lam(_, scope) => {
                        if scope.0 & ABS != 0 {
                            return None;
                        }
                        let start = slots.len();
                        let mut cur = scope.1;
                        while c.h.env[cur as usize].slots[0] != 0 {
                            let row = c.h.env[cur as usize];
                            if slots.len() >= MAX_VALUES {
                                return None;
                            }
                            slots.push(row.slots[0]);
                            cur = row.parent();
                        }
                        let mut env = 0;
                        while slots.len() > start {
                            let slot = *slots.last()?;
                            if slot != 1 {
                                stack.push(Pending::Lam(root, scope.0, start, env));
                                root = slot;
                                continue 'visit;
                            }
                            slots.pop();
                            env = self.alloc(Cell::Slot(0, env))?;
                        }
                        self.alloc(Cell::Lam(scope.0, env))?
                    }
                    Val::App(head, _, _) => {
                        if matches!(c.node(head), Val::Const(n, _) if self.is_erased_const(n)) {
                            0
                        } else {
                            stack.push(Pending::App(root, 0, 0));
                            root = head;
                            continue;
                        }
                    }
                };
                self.s.val_memo.insert(root, t);
                t
            };
            while let Some(frame) = stack.pop() {
                match frame {
                    Pending::Let(parent) => root = parent,
                    Pending::Proj(parent, idx) => {
                        root = parent;
                        result = self.alloc(Cell::Proj(idx, result))?;
                    }
                    Pending::App(parent, next, acc) => {
                        let f = if next == 0 {
                            result
                        } else {
                            self.alloc(Cell::App(acc, result))?
                        };
                        if let Some(&arg) = c.slice(parent).get(next) {
                            stack.push(Pending::App(parent, next + 1, f));
                            root = arg;
                            continue 'visit;
                        }
                        root = parent;
                        result = f;
                    }
                    Pending::Lam(parent, body, start, mut env) => {
                        if slots.len() > start {
                            slots.pop();
                            env = self.alloc(Cell::Slot(result, env))?;
                        }
                        while slots.len() > start {
                            root = *slots.last()?;
                            if root != 1 {
                                stack.push(Pending::Lam(parent, body, start, env));
                                continue 'visit;
                            }
                            slots.pop();
                            env = self.alloc(Cell::Slot(0, env))?;
                        }
                        root = parent;
                        result = self.alloc(Cell::Lam(body, env))?;
                    }
                }
                self.s.val_memo.insert(root, result);
            }
            return Some(result);
        }
    }

    #[inline(always)]
    pub(super) fn push_frame(&mut self, need: Need) {
        self.s.frames.push(Frame {
            need,
            base: self.base,
            update: self.update,
        });
        self.base = self.s.args.len();
        self.update = 0;
    }

    #[inline(always)]
    pub(super) fn begin_value_update(&mut self, cell_id: T) {
        if self.s.args.len() != self.base {
            return;
        }
        if self.update != 0 {
            self.push_frame(Need::Update);
        }
        self.s.cells[cell_id as usize] = Cell::Busy;
        self.update = cell_id;
    }

    #[inline(always)]
    pub(super) fn finish_value(&mut self, val: T) -> Option<Control> {
        if self.update != 0 {
            let u = self.update;
            self.update = 0;
            if u == val {
                return None;
            }
            self.s.cells[u as usize] = Cell::Alias(val);
        }
        let Some(frame) = self.s.frames.pop() else {
            return Some(Control::Atom(val));
        };
        self.base = frame.base;
        self.update = frame.update;
        match frame.need {
            Need::Update => Some(Control::Atom(val)),
            Need::Observe(name) => {
                if (val & KIND) == 0 && val != 0 {
                    if let Cell::Big(i) = self.s.cells[val as usize] {
                        if self.s.bigs.limbs(i).len() >= 32 && self.s.bigs.bit_len(i) >= 2041 {
                            self.naturals.save(name, self.s.bigs.to_biguint(i));
                        }
                    }
                }
                Some(Control::Atom(val))
            }
            Need::Succ => {
                let v = self.deref(val);
                if (v & KIND) == NUM_TAG && (v & ID_MASK) < ID_MASK {
                    return Some(Control::Atom(v + 1));
                }
                let res = self.eval_nat_op(NatOp::Add, v, NUM_TAG | 1)?;
                Some(Control::Atom(res))
            }
            Need::Left(op) => {
                let raw_rhs = self.s.args.pop()?;
                let rhs = self.deref(raw_rhs);
                if self.is_nat_whnf(rhs) {
                    let res = self.eval_nat_op(op, val, rhs)?;
                    return Some(Control::Atom(res));
                }
                self.push_frame(Need::Right(op, val));
                Some(Control::Atom(rhs))
            }
            Need::Right(op, lhs) => {
                if self.sym_mode == SymMode::Stdlib {
                    if op == NatOp::Div {
                        if let Some((exp_n, div2_out, _)) = self.sym_div_two {
                            if self.deref(lhs) == exp_n && self.as_u64(val) == Some(2) {
                                self.sym_div_two = Some((exp_n, div2_out, true));
                                return Some(Control::Atom(div2_out));
                            }
                        }
                    }
                    if op == NatOp::Ble {
                        if let Some((exp_n, res_bool, _)) = self.sym_ble_two {
                            if self.as_u64(lhs) == Some(2) && self.deref(val) == exp_n {
                                self.sym_ble_two = Some((exp_n, res_bool, true));
                                return Some(Control::Atom(res_bool));
                            }
                        }
                    }
                }
                let res = self.eval_nat_op(op, lhs, val)?;
                Some(Control::Atom(res))
            }
            Need::Project(idx) => {
                let v = self.deref(val);
                let field_val = self.project_data_field_mut(v, idx)?;
                Some(Control::Atom(field_val))
            }
            Need::Rec(rec_idx) => self.reduce_rec(rec_idx, val),
            Need::Quot => {
                let v = self.deref(val);
                if (v & KIND) != 0 || v == 0 {
                    return None;
                }
                let Cell::Quot(_, inner) = self.s.cells[v as usize] else {
                    return None;
                };
                let f = self.s.args.pop()?;
                self.s.args.push(inner);
                Some(Control::Atom(f))
            }
            Need::KLeft => {
                let rhs = self.s.args.pop()?;
                self.push_frame(Need::KRight(val));
                Some(Control::Atom(rhs))
            }
            Need::FieldLeft(rhs) => {
                self.push_frame(Need::KRight(val));
                Some(Control::Atom(rhs))
            }
            Need::KRight(lhs) => {
                if !self.same_endpoint(lhs, val) {
                    let (fa, fb) = self.nat_wrapper_fields(lhs, val)?;
                    self.push_frame(Need::FieldLeft(fb));
                    return Some(Control::Atom(fa));
                }
                let minor = self.s.args.pop()?;
                Some(Control::Atom(minor))
            }
            Need::TemplateSwitch(switch_id) => self.resume_template_switch(switch_id, val),
            need @ (Need::Answer(_)
            | Need::StdlibIteTwoCtor
            | Need::StdlibIteStruct(_)
            | Need::StdlibIteBool
            | Need::StdlibDiteTwoCtor
            | Need::StdlibDiteStruct(_)
            | Need::StdlibDiteBool
            | Need::StdlibListLen(_)
            | Need::StdlibListGetOptIdx
            | Need::StdlibListGetOptWalk(_)
            | Need::StdlibListGetFin
            | Need::StdlibListGetIdx
            | Need::StdlibListGetWalk(_)
            | Need::StdlibListLast(_)
            | Need::FlattenListSnoc(_)
            | Need::StdlibListSetIdx
            | Need::StdlibListSetWalk(_)
            | Need::StdlibNatLog2
            | Need::ByteArraySize(_)
            | Need::ByteArrayGetArr(_)
            | Need::ByteArrayGetIdx(_)
            | Need::NatTransScale(_)) => self.finish_value_cold(need, val),
        }
    }

    #[cold]
    #[inline(never)]
    pub(super) fn finish_value_cold(&mut self, need: Need, val: T) -> Option<Control> {
        match need {
            Need::Answer(pid) => {
                if pid as usize + 1 == self.s.pending_answers.len() {
                    if let Some(key) = self.s.pending_answers.pop() {
                        let vd = self.deref(val);
                        if vd != 0 && self.s.answers.len() < MAX_ANSWERS {
                            self.s.answers.insert(key, vd);
                        }
                    }
                }
                Some(Control::Atom(val))
            }
            Need::StdlibIteTwoCtor => {
                let t = self.s.args.pop()?;
                let e = self.s.args.pop()?;
                let v = self.deref(val);
                if (v & KIND) != 0 || v == 0 {
                    return None;
                }
                let Cell::Data1(c, _) = self.s.cells[v as usize] else {
                    return None;
                };
                if c == self.prim.decidable_is_true {
                    Some(Control::Atom(t))
                } else if c == self.prim.decidable_is_false {
                    Some(Control::Atom(e))
                } else {
                    None
                }
            }
            Need::StdlibIteStruct(intro) => {
                let v = self.deref(val);
                if (v & KIND) != 0 || v == 0 {
                    return None;
                }
                let Cell::Data2(c, b, _) = self.s.cells[v as usize] else {
                    return None;
                };
                if c != intro {
                    return None;
                }
                let bd = self.deref(b);
                if bd == self.bool_true_t && bd != 0 {
                    let t = self.s.args.pop()?;
                    let _e = self.s.args.pop()?;
                    return Some(Control::Atom(t));
                }
                if bd == self.bool_false_t && bd != 0 {
                    let _t = self.s.args.pop()?;
                    let e = self.s.args.pop()?;
                    return Some(Control::Atom(e));
                }
                self.push_frame(Need::StdlibIteBool);
                Some(Control::Atom(bd))
            }
            Need::StdlibIteBool => {
                let t = self.s.args.pop()?;
                let e = self.s.args.pop()?;
                let v = self.deref(val);
                if v == self.bool_true_t && v != 0 {
                    Some(Control::Atom(t))
                } else if v == self.bool_false_t && v != 0 {
                    Some(Control::Atom(e))
                } else {
                    None
                }
            }
            Need::StdlibDiteTwoCtor => {
                let t = self.s.args.pop()?;
                let e = self.s.args.pop()?;
                let v = self.deref(val);
                if (v & KIND) != 0 || v == 0 {
                    return None;
                }
                let Cell::Data1(c, pf) = self.s.cells[v as usize] else {
                    return None;
                };
                if c == self.prim.decidable_is_true {
                    self.s.args.push(pf);
                    Some(Control::Atom(t))
                } else if c == self.prim.decidable_is_false {
                    self.s.args.push(pf);
                    Some(Control::Atom(e))
                } else {
                    None
                }
            }
            Need::StdlibDiteStruct(intro) => {
                let v = self.deref(val);
                if (v & KIND) != 0 || v == 0 {
                    return None;
                }
                let Cell::Data2(c, b, pf) = self.s.cells[v as usize] else {
                    return None;
                };
                if c != intro {
                    return None;
                }
                let bd = self.deref(b);
                if bd == self.bool_true_t && bd != 0 {
                    let t = self.s.args.pop()?;
                    let _e = self.s.args.pop()?;
                    self.s.args.push(pf);
                    return Some(Control::Atom(t));
                }
                if bd == self.bool_false_t && bd != 0 {
                    let _t = self.s.args.pop()?;
                    let e = self.s.args.pop()?;
                    self.s.args.push(pf);
                    return Some(Control::Atom(e));
                }
                self.s.args.push(pf);
                self.push_frame(Need::StdlibDiteBool);
                Some(Control::Atom(bd))
            }
            Need::StdlibDiteBool => {
                let pf = self.s.args.pop()?;
                let t = self.s.args.pop()?;
                let e = self.s.args.pop()?;
                let v = self.deref(val);
                if v == self.bool_true_t && v != 0 {
                    self.s.args.push(pf);
                    Some(Control::Atom(t))
                } else if v == self.bool_false_t && v != 0 {
                    self.s.args.push(pf);
                    Some(Control::Atom(e))
                } else {
                    None
                }
            }
            Need::StdlibListLen(acc) => self.step_list_length(val, acc),
            Need::StdlibListGetOptIdx => {
                let l = self.s.args.pop()?;
                let idx = u32::try_from(self.as_u64(val)?).ok()?;
                self.step_list_get_opt(l, idx)
            }
            Need::StdlibListGetOptWalk(rem) => self.step_list_get_opt(val, rem),
            Need::StdlibListGetFin => {
                let v = self.deref(val);
                if (v & KIND) != 0 || v == 0 {
                    return None;
                }
                let Cell::Data2(c, idx_t, _) = self.s.cells[v as usize] else {
                    return None;
                };
                if c != self.prim.fin_mk {
                    return None;
                }
                let idx_d = self.deref(idx_t);
                if let Some(idx64) = self.as_u64(idx_d) {
                    let idx = u32::try_from(idx64).ok()?;
                    let l = self.s.args.pop()?;
                    return self.step_list_get(l, idx);
                }
                self.push_frame(Need::StdlibListGetIdx);
                Some(Control::Atom(idx_d))
            }
            Need::StdlibListGetIdx => {
                let l = self.s.args.pop()?;
                let idx = u32::try_from(self.as_u64(val)?).ok()?;
                self.step_list_get(l, idx)
            }
            Need::StdlibListGetWalk(rem) => self.step_list_get(val, rem),
            Need::StdlibListLast(prev_hd) => self.step_list_get_last(val, prev_hd),
            Need::FlattenListSnoc(deep_id) => self.continue_flatten_list_snoc(deep_id, val),
            Need::StdlibListSetIdx => {
                let l = self.s.args.pop()?;
                let v = self.s.args.pop()?;
                let idx = u32::try_from(self.as_u64(val)?).ok()?;
                let prefix_start = self.s.args.len();
                self.step_list_set_loop(l, idx, v, l, prefix_start)
            }
            Need::StdlibListSetWalk(rem) => {
                let k_tag = self.s.args.pop()?;
                if (k_tag & KIND) != NUM_TAG {
                    return None;
                }
                let k = (k_tag & ID_MASK) as usize;
                let new_val = self.s.args.pop()?;
                let orig_list = self.s.args.pop()?;
                let prefix_start = self.s.args.len().checked_sub(k)?;
                if prefix_start < self.base {
                    return None;
                }
                let orig_list = if k == 0 { self.deref(val) } else { orig_list };
                self.step_list_set_loop(val, rem, new_val, orig_list, prefix_start)
            }
            Need::StdlibNatLog2 => {
                let bits = self.nat_bit_len(val)?;
                let res = self.num(bits.saturating_sub(1))?;
                Some(Control::Atom(res))
            }
            Need::ByteArraySize(rhs) => {
                let v = self.deref(val);
                if (v & KIND) == 0 && v != 0 {
                    if let Cell::Bytes(bi) = self.s.cells[v as usize] {
                        let sz = self.p_bytes_opt(bi)?.len() as u64;
                        return Some(Control::Atom(self.num(sz)?));
                    }
                }
                self.s.args.push(v);
                Some(Control::Code(rhs, 0))
            }
            Need::ByteArrayGetArr(rhs) => {
                let v = self.deref(val);
                if (v & KIND) == 0 && v != 0 {
                    if let Cell::Bytes(bi) = self.s.cells[v as usize] {
                        let raw_idx = self.s.args.pop()?;
                        let idx = self.deref(raw_idx);
                        if self.is_nat_whnf(idx) {
                            let out = self.byte_array_get_nat(bi, idx)?;
                            return Some(Control::Atom(self.num(u64::from(out))?));
                        }
                        self.push_frame(Need::ByteArrayGetIdx(bi));
                        return Some(Control::Atom(idx));
                    }
                }
                self.s.args.push(v);
                Some(Control::Code(rhs, 0))
            }
            Need::ByteArrayGetIdx(bi) => {
                let idx = self.deref(val);
                if !self.is_nat_whnf(idx) {
                    return None;
                }
                let out = self.byte_array_get_nat(bi, idx)?;
                Some(Control::Atom(self.num(u64::from(out))?))
            }
            Need::NatTransScale(mult_t) => {
                let vd = self.deref(val);
                if !self.is_nat_whnf(vd) {
                    return None;
                }
                let delta = self.eval_nat_op(NatOp::Mul, vd, mult_t)?;
                let nt = self.alloc(Cell::NatTrans(delta))?;
                Some(Control::Atom(nt))
            }
            Need::Update
            | Need::Observe(_)
            | Need::Succ
            | Need::Left(_)
            | Need::Right(..)
            | Need::Project(_)
            | Need::Rec(_)
            | Need::Quot
            | Need::KLeft
            | Need::FieldLeft(_)
            | Need::KRight(_)
            | Need::TemplateSwitch(_) => None,
        }
    }

    #[inline]
    pub(super) fn decompose_rec_major(&mut self, val: T) -> Option<(Name, RecFields)> {
        let v = self.deref(val);
        let kind = v & KIND;
        if kind == NUM_TAG {
            let k = u64::from(v & ID_MASK);
            return if k == 0 {
                Some((self.prim.zero, RecFields::Empty))
            } else {
                Some((self.prim.succ, RecFields::One(NUM_TAG | ((k - 1) as u32))))
            };
        }
        if kind == DATA0_TAG {
            return Some((v & ID_MASK, RecFields::Empty));
        }
        if kind != 0 || v == 0 {
            return None;
        }
        match self.s.cells[v as usize] {
            Cell::Data1(name, f0) => Some((name, RecFields::One(f0))),
            Cell::Data2(name, f0, f1) => Some((name, RecFields::Two(f0, f1))),
            Cell::Data(name, fields) => Some((name, RecFields::Packed(fields))),
            Cell::Bytes(bi) if self.p.v320 && self.byte_array_expand_ok => {
                let ba_info = self.p.ind(self.prim.byte_array)?;
                if !ba_info.has_eta() {
                    return None;
                }
                let ba_ctor = *ba_info.ctors.first()?;
                let arr = self.expand_bytes_to_array(bi)?;
                Some((ba_ctor, RecFields::One(arr)))
            }
            Cell::Bytes(_) => None,
            Cell::Wide(k) => Some((self.prim.succ, RecFields::One(self.num(k - 1)?))),
            Cell::Big(i) => {
                let (sn, bytes) = self.s.bigs.push_sub_small_id(i, 1)?;
                self.big_bytes += bytes;
                let pred = match sn {
                    SlabNat::Small(k) => self.num(k)?,
                    SlabNat::Slab(idx) => self.alloc(Cell::Big(idx))?,
                };
                Some((self.prim.succ, RecFields::One(pred)))
            }
            Cell::Power(k) => {
                if k == 0 {
                    Some((self.prim.succ, RecFields::One(NUM_TAG)))
                } else if k <= 64 {
                    let pred = self.num(if k == 64 { u64::MAX } else { (1u64 << k) - 1 })?;
                    Some((self.prim.succ, RecFields::One(pred)))
                } else {
                    let pred = self.alloc(Cell::Ones(k))?;
                    Some((self.prim.succ, RecFields::One(pred)))
                }
            }
            Cell::Ones(k) => {
                if k >= 65_536 {
                    return None;
                }
                if k == 0 {
                    Some((self.prim.zero, RecFields::Empty))
                } else if k <= 64 {
                    let n = if k == 64 { u64::MAX } else { (1u64 << k) - 1 };
                    let pred = self.num(n - 1)?;
                    Some((self.prim.succ, RecFields::One(pred)))
                } else {
                    let nv = self.as_nat_val(v)?;
                    Some((
                        self.prim.succ,
                        RecFields::One(self.nat_val_to_t(nv.pred())?),
                    ))
                }
            }
            Cell::Shifted(..) | Cell::MaskedShift(..) | Cell::Inverted(..) => {
                let nv = self.as_nat_val(v)?;
                if nv.bit_len() == 0 {
                    Some((self.prim.zero, RecFields::Empty))
                } else {
                    Some((
                        self.prim.succ,
                        RecFields::One(self.nat_val_to_t(nv.pred())?),
                    ))
                }
            }
            Cell::Thunk(..)
            | Cell::Lam(..)
            | Cell::App(..)
            | Cell::Proj(..)
            | Cell::Quot(..)
            | Cell::Family(..)
            | Cell::TypeConst(_)
            | Cell::Slot(..)
            | Cell::Evacuated(..)
            | Cell::NatTrans(_)
            | Cell::ListSnoc(..)
            | Cell::Alias(_)
            | Cell::Moved(_)
            | Cell::Busy
            | Cell::Empty => None,
        }
    }

    #[inline(always)]
    pub(super) fn is_reducible(&self, t: T) -> bool {
        let kind = t & KIND;
        if kind == SYM_TAG {
            return true;
        }
        if kind != 0 || t == 0 {
            return false;
        }
        matches!(
            self.s.cells[t as usize],
            Cell::Thunk(..) | Cell::App(..) | Cell::Proj(..) | Cell::Alias(..)
        )
    }

    /// Flatten a `Cell::ListSnoc` chain starting at `orig` into a `Cell::Data2(list_cons, ...)`
    /// spine, aliasing `orig -> cons_head` in place without mutating intermediate `ListSnoc`s
    /// and without forcing any lazy tail thunk past already-forced `cons` cells.
    ///
    /// Returns `Ok(cons_head)` immediately when the base spine is `List.nil` or `List.cons`;
    /// returns `Err((deep_id, base_thunk))` when `base_thunk` must be forced via
    /// `Need::FlattenListSnoc(deep_id)`; returns `None` when stuck or out of fuel/capacity.
    #[inline(never)]
    pub(super) fn flatten_list_snoc_step(&mut self, orig: T) -> Option<Result<T, (T, T)>> {
        let orig = self.deref(orig);
        let nil_t = DATA0_TAG | self.prim.list_nil;
        let cons_n = self.prim.list_cons;
        if (orig & KIND) != 0 || orig == 0 {
            return None;
        }
        if let Cell::Data2(c, _, _) = self.s.cells[orig as usize] {
            if c == cons_n {
                return Some(Ok(orig));
            }
        }
        let mut scratch = std::mem::take(&mut self.s.list_scratch);
        scratch.clear();
        let mut cur = orig;
        let mut deep_id = 0u32;
        while (cur & KIND) == 0 && cur != 0 {
            if let Cell::ListSnoc(xs, elem, _) = self.s.cells[cur as usize] {
                if scratch.len() >= MAX_LIVE_CELLS || (scratch.len() as u64) >= self.fuel {
                    scratch.clear();
                    self.s.list_scratch = scratch;
                    return None;
                }
                deep_id = cur;
                scratch.push(elem);
                cur = self.deref(xs);
            } else {
                break;
            }
        }
        let snoc_count = scratch.len();
        if snoc_count == 0 || snoc_count > MAX_LIVE_CELLS || self.fuel < snoc_count as u64 {
            scratch.clear();
            self.s.list_scratch = scratch;
            return None;
        }
        self.fuel -= snoc_count as u64;

        if cur == nil_t {
            let mut acc = nil_t;
            for &e in &scratch[..snoc_count] {
                let Some(c) = self.alloc(Cell::Data2(cons_n, e, acc)) else {
                    scratch.clear();
                    self.s.list_scratch = scratch;
                    return None;
                };
                acc = c;
            }
            scratch.clear();
            self.s.list_scratch = scratch;
            self.s.cells[orig as usize] = Cell::Alias(acc);
            if snoc_count >= 8 {
                if let Ok(len_u32) = u32::try_from(snoc_count) {
                    let slot = (acc.wrapping_mul(0x9e37_79b1) >> 29) as usize;
                    self.s.list_len_cache[slot] = (acc, len_u32);
                }
            }
            return Some(Ok(acc));
        }

        if (cur & KIND) == 0 && cur != 0 {
            if let Cell::Data2(c, _, _) = self.s.cells[cur as usize] {
                if c == cons_n {
                    let prefix_start = snoc_count;
                    let mut tail = cur;
                    while (tail & KIND) == 0 && tail != 0 {
                        if let Cell::Data2(tc, hd, tl) = self.s.cells[tail as usize] {
                            if tc == cons_n {
                                if scratch.len() >= MAX_LIVE_CELLS
                                    || ((scratch.len() - prefix_start) as u64) >= self.fuel
                                {
                                    scratch.clear();
                                    self.s.list_scratch = scratch;
                                    return None;
                                }
                                scratch.push(hd);
                                tail = self.deref(tl);
                                continue;
                            }
                        }
                        break;
                    }
                    let prefix_len = scratch.len() - prefix_start;
                    if snoc_count > MAX_LIVE_CELLS
                        || prefix_len > MAX_LIVE_CELLS - snoc_count
                        || self.fuel < prefix_len as u64
                    {
                        scratch.clear();
                        self.s.list_scratch = scratch;
                        return None;
                    }
                    self.fuel -= prefix_len as u64;
                    let mut acc = if tail == nil_t {
                        let mut a = nil_t;
                        for &e in &scratch[..snoc_count] {
                            let Some(cell) = self.alloc(Cell::Data2(cons_n, e, a)) else {
                                scratch.clear();
                                self.s.list_scratch = scratch;
                                return None;
                            };
                            a = cell;
                        }
                        a
                    } else {
                        let mut a = tail;
                        let mut cur_kl = if (a & KIND) == 0 && a != 0 {
                            if let Cell::ListSnoc(_, _, kl) = self.s.cells[a as usize] {
                                kl
                            } else {
                                0
                            }
                        } else {
                            0
                        };
                        for &e in scratch[..snoc_count].iter().rev() {
                            cur_kl = if cur_kl != 0 {
                                cur_kl.checked_add(1).unwrap_or(0)
                            } else {
                                0
                            };
                            let Some(cell) = self.alloc(Cell::ListSnoc(a, e, cur_kl)) else {
                                scratch.clear();
                                self.s.list_scratch = scratch;
                                return None;
                            };
                            a = cell;
                        }
                        a
                    };
                    for &h in scratch[prefix_start..].iter().rev() {
                        let Some(cell) = self.alloc(Cell::Data2(cons_n, h, acc)) else {
                            scratch.clear();
                            self.s.list_scratch = scratch;
                            return None;
                        };
                        acc = cell;
                    }
                    let total_len = prefix_len + snoc_count;
                    scratch.clear();
                    self.s.list_scratch = scratch;
                    self.s.cells[orig as usize] = Cell::Alias(acc);
                    if tail == nil_t && total_len >= 8 {
                        if let Ok(len_u32) = u32::try_from(total_len) {
                            let slot = (acc.wrapping_mul(0x9e37_79b1) >> 29) as usize;
                            self.s.list_len_cache[slot] = (acc, len_u32);
                        }
                    }
                    return Some(Ok(acc));
                }
            }
        }

        scratch.clear();
        self.s.list_scratch = scratch;
        if self.is_reducible(cur) {
            Some(Err((deep_id, cur)))
        } else {
            None
        }
    }

    #[inline(never)]
    pub(super) fn continue_flatten_list_snoc(
        &mut self,
        deep_id: T,
        base_val: T,
    ) -> Option<Control> {
        let deep_id = self.deref(deep_id);
        let base_val = self.deref(base_val);
        let nil_t = DATA0_TAG | self.prim.list_nil;
        if (deep_id & KIND) != 0 || deep_id == 0 || base_val == deep_id {
            return None;
        }
        if let Cell::ListSnoc(_, deep_elem, _) = self.s.cells[deep_id as usize] {
            let new_kl = if base_val == nil_t {
                1
            } else if (base_val & KIND) == 0 && base_val != 0 {
                if let Cell::ListSnoc(_, _, kl) = self.s.cells[base_val as usize] {
                    if kl != 0 {
                        kl.checked_add(1).unwrap_or(0)
                    } else {
                        0
                    }
                } else {
                    0
                }
            } else {
                0
            };
            self.s.cells[deep_id as usize] = Cell::ListSnoc(base_val, deep_elem, new_kl);
        }
        // If `base_val` is itself another `ListSnoc` chain whose own base is a reducible thunk,
        // walk ONLY from `base_val` (O(1) per lazy snoc!) while keeping `orig` on `self.s.args`.
        if (base_val & KIND) == 0 && base_val != 0 {
            let mut cur = base_val;
            let mut next_deep = 0u32;
            let mut steps = 0u64;
            while (cur & KIND) == 0 && cur != 0 {
                if let Cell::ListSnoc(xs, _, _) = self.s.cells[cur as usize] {
                    steps += 1;
                    if steps > self.fuel {
                        return None;
                    }
                    next_deep = cur;
                    cur = self.deref(xs);
                } else {
                    break;
                }
            }
            self.fuel -= steps;
            if next_deep != 0 && self.is_reducible(cur) {
                self.push_frame(Need::FlattenListSnoc(next_deep));
                return Some(Control::Atom(cur));
            }
        }
        let orig = self.s.args.pop()?;
        match self.flatten_list_snoc_step(orig)? {
            Ok(cons_head) => Some(Control::Atom(cons_head)),
            Err((next_deep, next_base)) => {
                self.s.args.push(orig);
                self.push_frame(Need::FlattenListSnoc(next_deep));
                Some(Control::Atom(next_base))
            }
        }
    }

    #[inline(never)]
    pub(super) fn drive_flatten_list_snoc(&mut self, orig: T) -> Option<T> {
        match self.flatten_list_snoc_step(orig)? {
            Ok(cons_head) => {
                if self.s.cells.len() >= self.threshold {
                    let Control::Atom(c) = self.gc(Control::Atom(cons_head))? else {
                        return None;
                    };
                    return Some(c);
                }
                Some(cons_head)
            }
            Err((deep_id, base_thunk)) => {
                self.s.args.push(orig);
                self.push_frame(Need::FlattenListSnoc(deep_id));
                self.drive::<false>(Control::Atom(base_thunk))
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn step_list_length_slow(&mut self, mut cur: T, mut acc: u32, orig: T) -> Option<Control> {
        let nil_t = DATA0_TAG | self.prim.list_nil;
        let cons_n = self.prim.list_cons;
        let mut steps = 0u64;
        loop {
            cur = self.deref(cur);
            if cur == nil_t {
                if self.fuel < steps {
                    return None;
                }
                self.fuel -= steps;
                if orig != 0 && (orig & KIND) == 0 && acc >= 8 {
                    let slot = (orig.wrapping_mul(0x9e37_79b1) >> 29) as usize;
                    self.s.list_len_cache[slot] = (orig, acc);
                }
                return Some(Control::Atom(self.num(u64::from(acc))?));
            }
            if (cur & KIND) == 0 && cur != 0 {
                if let Cell::ListSnoc(xs, _, kl) = self.s.cells[cur as usize] {
                    if kl != 0 {
                        if self.fuel < steps {
                            return None;
                        }
                        self.fuel -= steps;
                        let total = acc.checked_add(kl)?;
                        if orig != 0 && (orig & KIND) == 0 && total >= 8 {
                            let slot = (orig.wrapping_mul(0x9e37_79b1) >> 29) as usize;
                            self.s.list_len_cache[slot] = (orig, total);
                        }
                        return Some(Control::Atom(self.num(u64::from(total))?));
                    }
                    steps += 1;
                    if steps > self.fuel {
                        return None;
                    }
                    acc = acc.checked_add(1)?;
                    cur = xs;
                    continue;
                } else if let Cell::Data2(c, _, tl) = self.s.cells[cur as usize] {
                    if c == cons_n {
                        steps += 1;
                        if steps > self.fuel {
                            return None;
                        }
                        acc = acc.checked_add(1)?;
                        cur = tl;
                        continue;
                    }
                }
            }
            break;
        }
        if self.fuel < steps {
            return None;
        }
        self.fuel -= steps;
        if !self.is_reducible(cur) {
            return None;
        }
        self.push_frame(Need::StdlibListLen(acc));
        Some(Control::Atom(cur))
    }

    #[inline]
    pub(super) fn step_list_length(&mut self, mut cur: T, mut acc: u32) -> Option<Control> {
        let nil_t = DATA0_TAG | self.prim.list_nil;
        let cons_n = self.prim.list_cons;
        let orig = if acc == 0 { self.deref(cur) } else { 0 };
        if orig != 0 && (orig & KIND) == 0 {
            let slot = (orig.wrapping_mul(0x9e37_79b1) >> 29) as usize;
            let (h, len) = self.s.list_len_cache[slot];
            if h == orig {
                return Some(Control::Atom(self.num(u64::from(len))?));
            }
        }
        loop {
            cur = self.deref(cur);
            if cur == nil_t {
                if orig != 0 && (orig & KIND) == 0 && acc >= 8 {
                    let slot = (orig.wrapping_mul(0x9e37_79b1) >> 29) as usize;
                    self.s.list_len_cache[slot] = (orig, acc);
                }
                return Some(Control::Atom(self.num(u64::from(acc))?));
            }
            if (cur & KIND) == 0 && cur != 0 {
                if let Cell::Data2(c, _, tl) = self.s.cells[cur as usize] {
                    if c == cons_n {
                        acc = acc.checked_add(1)?;
                        cur = tl;
                        continue;
                    }
                }
            }
            return self.step_list_length_slow(cur, acc, orig);
        }
    }

    #[cold]
    #[inline(never)]
    fn step_list_get_opt_slow(&mut self, cur: T, rem: u32) -> ListSnocStep {
        if (cur & KIND) == 0 && cur != 0 {
            if let Cell::ListSnoc(_, elem, kl) = self.s.cells[cur as usize] {
                if kl != 0 && rem >= kl - 1 {
                    return if rem == kl - 1 {
                        let Some(some) = self.alloc(Cell::Data1(self.prim.option_some, elem))
                        else {
                            return ListSnocStep::Yield(None);
                        };
                        ListSnocStep::Yield(Some(Control::Atom(some)))
                    } else {
                        ListSnocStep::Yield(Some(Control::Atom(DATA0_TAG | self.prim.option_none)))
                    };
                }
                let Some(step) = self.flatten_list_snoc_step(cur) else {
                    return ListSnocStep::Yield(None);
                };
                return match step {
                    Ok(cons_head) => {
                        if self.s.cells.len() >= self.threshold {
                            self.push_frame(Need::StdlibListGetOptWalk(rem));
                            ListSnocStep::Yield(Some(Control::Atom(cons_head)))
                        } else {
                            ListSnocStep::Continue(cons_head)
                        }
                    }
                    Err((deep_id, base_thunk)) => {
                        self.push_frame(Need::StdlibListGetOptWalk(rem));
                        self.s.args.push(cur);
                        self.push_frame(Need::FlattenListSnoc(deep_id));
                        ListSnocStep::Yield(Some(Control::Atom(base_thunk)))
                    }
                };
            }
        }
        if !self.is_reducible(cur) {
            return ListSnocStep::Yield(None);
        }
        self.push_frame(Need::StdlibListGetOptWalk(rem));
        ListSnocStep::Yield(Some(Control::Atom(cur)))
    }

    #[inline]
    pub(super) fn step_list_get_opt(&mut self, mut cur: T, mut rem: u32) -> Option<Control> {
        let nil_t = DATA0_TAG | self.prim.list_nil;
        let cons_n = self.prim.list_cons;
        let orig = self.deref(cur);
        let orig_idx = rem;
        if orig != 0 && (orig & KIND) == 0 && rem >= 8 {
            let slot = (orig.wrapping_mul(0x9e37_79b1) >> 29) as usize;
            let (h, k, node) = self.s.list_walk_cache[slot];
            if h == orig && k <= rem && node != 0 {
                cur = node;
                rem -= k;
            }
        }
        loop {
            cur = self.deref(cur);
            if cur == nil_t {
                return Some(Control::Atom(DATA0_TAG | self.prim.option_none));
            }
            if (cur & KIND) == 0 && cur != 0 {
                if let Cell::Data2(c, hd, tl) = self.s.cells[cur as usize] {
                    if c == cons_n {
                        if rem == 0 {
                            if orig != 0 && (orig & KIND) == 0 && orig_idx >= 8 {
                                let slot = (orig.wrapping_mul(0x9e37_79b1) >> 29) as usize;
                                self.s.list_walk_cache[slot] = (orig, orig_idx, cur);
                            }
                            let some = self.alloc(Cell::Data1(self.prim.option_some, hd))?;
                            return Some(Control::Atom(some));
                        }
                        rem -= 1;
                        cur = tl;
                        continue;
                    }
                }
            }
            match self.step_list_get_opt_slow(cur, rem) {
                ListSnocStep::Continue(cons_head) => cur = cons_head,
                ListSnocStep::Yield(ctrl) => return ctrl,
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn step_list_get_slow(&mut self, cur: T, rem: u32) -> ListSnocStep {
        if (cur & KIND) == 0 && cur != 0 {
            if let Cell::ListSnoc(_, elem, kl) = self.s.cells[cur as usize] {
                if kl != 0 && rem >= kl - 1 {
                    return ListSnocStep::Yield((rem == kl - 1).then_some(Control::Atom(elem)));
                }
                let Some(step) = self.flatten_list_snoc_step(cur) else {
                    return ListSnocStep::Yield(None);
                };
                return match step {
                    Ok(cons_head) => {
                        if self.s.cells.len() >= self.threshold {
                            self.push_frame(Need::StdlibListGetWalk(rem));
                            ListSnocStep::Yield(Some(Control::Atom(cons_head)))
                        } else {
                            ListSnocStep::Continue(cons_head)
                        }
                    }
                    Err((deep_id, base_thunk)) => {
                        self.push_frame(Need::StdlibListGetWalk(rem));
                        self.s.args.push(cur);
                        self.push_frame(Need::FlattenListSnoc(deep_id));
                        ListSnocStep::Yield(Some(Control::Atom(base_thunk)))
                    }
                };
            }
        }
        if !self.is_reducible(cur) {
            return ListSnocStep::Yield(None);
        }
        self.push_frame(Need::StdlibListGetWalk(rem));
        ListSnocStep::Yield(Some(Control::Atom(cur)))
    }

    #[inline]
    pub(super) fn step_list_get(&mut self, mut cur: T, mut rem: u32) -> Option<Control> {
        let nil_t = DATA0_TAG | self.prim.list_nil;
        let cons_n = self.prim.list_cons;
        let orig = self.deref(cur);
        let orig_idx = rem;
        if orig != 0 && (orig & KIND) == 0 && rem >= 8 {
            let slot = (orig.wrapping_mul(0x9e37_79b1) >> 29) as usize;
            let (h, k, node) = self.s.list_walk_cache[slot];
            if h == orig && k <= rem && node != 0 {
                cur = node;
                rem -= k;
            }
        }
        loop {
            cur = self.deref(cur);
            if cur == nil_t {
                return None;
            }
            if (cur & KIND) == 0 && cur != 0 {
                if let Cell::Data2(c, hd, tl) = self.s.cells[cur as usize] {
                    if c == cons_n {
                        if rem == 0 {
                            if orig != 0 && (orig & KIND) == 0 && orig_idx >= 8 {
                                let slot = (orig.wrapping_mul(0x9e37_79b1) >> 29) as usize;
                                self.s.list_walk_cache[slot] = (orig, orig_idx, cur);
                            }
                            return Some(Control::Atom(hd));
                        }
                        rem -= 1;
                        cur = tl;
                        continue;
                    }
                }
            }
            match self.step_list_get_slow(cur, rem) {
                ListSnocStep::Continue(cons_head) => cur = cons_head,
                ListSnocStep::Yield(ctrl) => return ctrl,
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn step_list_get_last_slow(&mut self, cur: T, prev_hd: T) -> ListSnocStep {
        if (cur & KIND) == 0 && cur != 0 {
            if let Cell::ListSnoc(_, elem, kl) = self.s.cells[cur as usize] {
                if kl != 0 {
                    return ListSnocStep::Yield(Some(Control::Atom(elem)));
                }
                let Some(step) = self.flatten_list_snoc_step(cur) else {
                    return ListSnocStep::Yield(None);
                };
                return match step {
                    Ok(cons_head) => {
                        if self.s.cells.len() >= self.threshold {
                            self.push_frame(Need::StdlibListLast(prev_hd));
                            ListSnocStep::Yield(Some(Control::Atom(cons_head)))
                        } else {
                            ListSnocStep::Continue(cons_head)
                        }
                    }
                    Err((deep_id, base_thunk)) => {
                        self.push_frame(Need::StdlibListLast(prev_hd));
                        self.s.args.push(cur);
                        self.push_frame(Need::FlattenListSnoc(deep_id));
                        ListSnocStep::Yield(Some(Control::Atom(base_thunk)))
                    }
                };
            }
        }
        if !self.is_reducible(cur) {
            return ListSnocStep::Yield(None);
        }
        self.push_frame(Need::StdlibListLast(prev_hd));
        ListSnocStep::Yield(Some(Control::Atom(cur)))
    }

    #[inline]
    pub(super) fn step_list_get_last(&mut self, mut cur: T, mut prev_hd: T) -> Option<Control> {
        let nil_t = DATA0_TAG | self.prim.list_nil;
        let cons_n = self.prim.list_cons;
        loop {
            cur = self.deref(cur);
            if cur == nil_t {
                return (prev_hd != 0).then_some(Control::Atom(prev_hd));
            }
            if (cur & KIND) == 0 && cur != 0 {
                if let Cell::Data2(c, hd, tl) = self.s.cells[cur as usize] {
                    if c == cons_n {
                        prev_hd = hd;
                        cur = tl;
                        continue;
                    }
                }
            }
            match self.step_list_get_last_slow(cur, prev_hd) {
                ListSnocStep::Continue(cons_head) => cur = cons_head,
                ListSnocStep::Yield(ctrl) => return ctrl,
            }
        }
    }

    #[inline]
    pub(super) fn step_list_set_loop(
        &mut self,
        mut cur: T,
        mut rem: u32,
        new_val: T,
        orig_list: T,
        prefix_start: usize,
    ) -> Option<Control> {
        let nil_t = DATA0_TAG | self.prim.list_nil;
        let cons_n = self.prim.list_cons;
        let mut steps = 0u64;
        loop {
            cur = self.deref(cur);
            if cur == nil_t {
                if self.fuel < steps {
                    self.s.args.truncate(prefix_start);
                    return None;
                }
                self.fuel -= steps;
                self.s.args.truncate(prefix_start);
                return Some(Control::Atom(self.deref(orig_list)));
            }
            if (cur & KIND) == 0 && cur != 0 {
                if let Cell::Data2(c, hd, tl) = self.s.cells[cur as usize] {
                    if c == cons_n {
                        steps += 1;
                        if steps > self.fuel || self.s.args.len() - prefix_start >= MAX_LIVE_CELLS {
                            self.s.args.truncate(prefix_start);
                            return None;
                        }
                        if rem == 0 {
                            self.fuel -= steps;
                            let mut acc = self.alloc(Cell::Data2(cons_n, new_val, tl))?;
                            while self.s.args.len() > prefix_start {
                                let h = self.s.args.pop()?;
                                acc = self.alloc(Cell::Data2(cons_n, h, acc))?;
                            }
                            // Propagate verified list length from `orig_list` (`List.set` preserves length).
                            let od = self.deref(orig_list);
                            if od != 0 && (od & KIND) == 0 {
                                let oslot = (od.wrapping_mul(0x9e37_79b1) >> 29) as usize;
                                let (oh, olen) = self.s.list_len_cache[oslot];
                                if oh == od && olen >= 8 {
                                    let nslot = (acc.wrapping_mul(0x9e37_79b1) >> 29) as usize;
                                    self.s.list_len_cache[nslot] = (acc, olen);
                                }
                            }
                            return Some(Control::Atom(acc));
                        }
                        self.s.args.push(hd);
                        rem -= 1;
                        cur = tl;
                        continue;
                    }
                } else if let Cell::ListSnoc(_, _, kl) = self.s.cells[cur as usize] {
                    if kl != 0 && rem >= kl {
                        if self.fuel < steps {
                            self.s.args.truncate(prefix_start);
                            return None;
                        }
                        self.fuel -= steps;
                        self.s.args.truncate(prefix_start);
                        return Some(Control::Atom(self.deref(orig_list)));
                    }
                    let Some(step) = self.flatten_list_snoc_step(cur) else {
                        self.s.args.truncate(prefix_start);
                        return None;
                    };
                    match step {
                        Ok(cons_head) => {
                            if self.s.cells.len() >= self.threshold {
                                if self.fuel < steps {
                                    self.s.args.truncate(prefix_start);
                                    return None;
                                }
                                self.fuel -= steps;
                                let k = u32::try_from(self.s.args.len() - prefix_start).ok()?;
                                if k > ID_MASK || k as usize > MAX_LIVE_CELLS {
                                    self.s.args.truncate(prefix_start);
                                    return None;
                                }
                                self.s.args.push(orig_list);
                                self.s.args.push(new_val);
                                self.s.args.push(NUM_TAG | k);
                                self.push_frame(Need::StdlibListSetWalk(rem));
                                return Some(Control::Atom(cons_head));
                            }
                            cur = cons_head;
                            continue;
                        }
                        Err((deep_id, base_thunk)) => {
                            if self.fuel < steps {
                                self.s.args.truncate(prefix_start);
                                return None;
                            }
                            self.fuel -= steps;
                            let k = u32::try_from(self.s.args.len() - prefix_start).ok()?;
                            if k > ID_MASK || k as usize > MAX_LIVE_CELLS {
                                self.s.args.truncate(prefix_start);
                                return None;
                            }
                            self.s.args.push(orig_list);
                            self.s.args.push(new_val);
                            self.s.args.push(NUM_TAG | k);
                            self.push_frame(Need::StdlibListSetWalk(rem));
                            self.s.args.push(cur);
                            self.push_frame(Need::FlattenListSnoc(deep_id));
                            return Some(Control::Atom(base_thunk));
                        }
                    }
                }
            }
            if !self.is_reducible(cur) {
                self.s.args.truncate(prefix_start);
                return None;
            }
            if self.fuel < steps {
                self.s.args.truncate(prefix_start);
                return None;
            }
            self.fuel -= steps;
            let k = u32::try_from(self.s.args.len() - prefix_start).ok()?;
            if k > ID_MASK || k as usize > MAX_LIVE_CELLS {
                self.s.args.truncate(prefix_start);
                return None;
            }
            self.s.args.push(orig_list);
            self.s.args.push(new_val);
            self.s.args.push(NUM_TAG | k);
            self.push_frame(Need::StdlibListSetWalk(rem));
            return Some(Control::Atom(cur));
        }
    }

    #[cold]
    #[inline(never)]
    fn reduce_rec_snoc_slow(&mut self, rec_idx: u32, val: T) -> Option<Control> {
        let vd = self.deref(val);
        if (vd & KIND) == 0 && vd != 0 && matches!(self.s.cells[vd as usize], Cell::ListSnoc(..)) {
            match self.flatten_list_snoc_step(vd)? {
                Ok(cons_head) => return self.reduce_rec(rec_idx, cons_head),
                Err((deep_id, base_thunk)) => {
                    self.push_frame(Need::Rec(rec_idx));
                    self.s.args.push(vd);
                    self.push_frame(Need::FlattenListSnoc(deep_id));
                    return Some(Control::Atom(base_thunk));
                }
            }
        }
        None
    }

    /// Reduce a recursor elimination once its major premise `val` is in WHNF.
    /// Uses `RecRuleEntry::simple_minor` fast path when validated, falling back to full
    /// `rule.rhs` lambda peeling otherwise.
    #[inline]
    pub(super) fn reduce_rec(&mut self, rec_idx: u32, val: T) -> Option<Control> {
        let Some((ctor_name, field_vals)) = self.decompose_rec_major(val) else {
            return self.reduce_rec_snoc_slow(rec_idx, val);
        };
        let rec = &self.p.recs[rec_idx as usize];
        let rule = rec.rules.iter().find(|r| r.ctor == ctor_name)?;
        if field_vals.len() != rule.fields as usize {
            return None;
        }
        // `self.s.args` holds `[..., major, idx_{k-1}, ..., idx_0, minor_m, ..., param_0]`.
        let keep = (rec.params + rec.motives + rec.minors) as usize;
        let drop_after_keep = rec.indices as usize + 1; // indices + major
        if self.s.args.len() < self.base + keep + drop_after_keep {
            return None;
        }
        // Fast O(1) algebraic fold for iterated `Nat -> Nat` translation via `Nat.rec`:
        // `Nat.rec motive (λ a => a + d) (λ _ ih a => ih^k a) n === λ a => a + d * k^n`
        // (certified strictly below `self.limit` via `can_nat` + `prim.nat_op` / `lookup_binary`).
        if self.sym_mode == SymMode::None
            && self.can_nat
            && self.prim.nat_rec != 0
            && rec.name == self.prim.nat_rec
            && rec.params == 0
            && rec.motives == 1
            && rec.minors == 2
            && rec.indices == 0
            && rec.rules.len() == 2
            && rec.rules[0].ctor == self.prim.zero
            && rec.rules[0].fields == 0
            && rec.rules[0].simple_minor == 1
            && rec.rules[0].rec_field == u8::MAX
            && rec.rules[1].ctor == self.prim.succ
            && rec.rules[1].fields == 1
            && rec.rules[1].simple_minor == 2
            && rec.rules[1].rec_field == 0
        {
            if let Some(n) = self.as_u64(val) {
                if (2..=1024).contains(&n) {
                    let top = self.s.args.len();
                    let minor_zero = self.deref(self.s.args[top - 2]);
                    let minor_succ = self.deref(self.s.args[top - 3]);
                    if let Some(ctrl) =
                        self.try_fold_nat_rec_iterated_trans(minor_zero, minor_succ, n, top - 4)
                    {
                        return Some(ctrl);
                    }
                }
            }
        }
        // Fast path for validated `λ p_0 .. p_{P-1} f_0 .. f_{F-1} => p_m f_0 .. f_{F-1} [ih]`
        // rules (`Bool.rec`, `Decidable.rec`, `Option.rec`, `Fin.rec`, `List.rec`, `Nat.rec`, etc.):
        // skip `Cell::Slot` allocation and `rule.rhs` lambda peeling completely.
        if rule.simple_minor != u32::MAX && (rule.simple_minor as usize) < keep {
            let top = self.s.args.len();
            let minor = self.s.args[top - 1 - rule.simple_minor as usize];
            if rule.rec_field == u8::MAX {
                self.s.args.truncate(top - keep - drop_after_keep);
                match field_vals {
                    RecFields::Empty => {}
                    RecFields::One(f0) => self.s.args.push(f0),
                    RecFields::Two(f0, f1) => {
                        self.s.args.push(f1);
                        self.s.args.push(f0);
                    }
                    RecFields::Packed(f) => {
                        let st = f.start as usize;
                        let en = st + f.len as usize;
                        self.s.args.extend_from_slice(&self.s.packed[st..en]);
                    }
                }
                return Some(Control::Atom(minor));
            }
            let rf = rule.rec_field as usize;
            let rec_name = rec.name;
            if rf < field_vals.len() && rec_name <= ID_MASK {
                // Check whether `minor` is an inline `Cell::Lam` whose `(fields + 1)`-th
                // induction-hypothesis binder is unused (e.g. `Nat.casesOn`, `List.casesOn`).
                let minor_d = self.deref(minor);
                let mut ih_unused = false;
                if (minor_d & KIND) == 0 && minor_d != 0 {
                    if let Cell::Lam(mut body_e, _) = self.s.cells[minor_d as usize] {
                        let mut ok = true;
                        for _ in 1..rule.fields {
                            let n = self.p.expr(body_e);
                            if n.tag() != TAG_LAM {
                                ok = false;
                                break;
                            }
                            body_e = n.b();
                        }
                        if ok {
                            let n = self.p.expr(body_e);
                            if n.tag() == TAG_LAM && (self.p.uses(n.b()) & 1) == 0 {
                                ih_unused = true;
                            }
                        }
                    }
                }
                let ih = if ih_unused {
                    0
                } else {
                    let rec_arg = match field_vals {
                        RecFields::Empty => return None,
                        RecFields::One(f0) => f0,
                        RecFields::Two(f0, f1) => {
                            if rf == 0 {
                                f0
                            } else {
                                f1
                            }
                        }
                        RecFields::Packed(f) => {
                            let en = f.start as usize + f.len as usize;
                            self.s.packed[en - 1 - rf]
                        }
                    };
                    let mut acc = SYM_TAG | rec_name;
                    for k in 0..keep {
                        let p_arg = self.s.args[top - 1 - k];
                        acc = self.alloc(Cell::App(acc, p_arg))?;
                    }
                    self.alloc(Cell::App(acc, rec_arg))?
                };
                self.s.args.truncate(top - keep - drop_after_keep);
                self.s.args.push(ih);
                match field_vals {
                    RecFields::Empty => {}
                    RecFields::One(f0) => self.s.args.push(f0),
                    RecFields::Two(f0, f1) => {
                        self.s.args.push(f1);
                        self.s.args.push(f0);
                    }
                    RecFields::Packed(f) => {
                        let st = f.start as usize;
                        let en = st + f.len as usize;
                        self.s.args.extend_from_slice(&self.s.packed[st..en]);
                    }
                }
                return Some(Control::Atom(minor));
            }
        }
        // Peel the `keep` prefix lambdas of `rule.rhs` directly into `env`.
        let mut rhs = rule.rhs;
        let mut env = 0u32;
        let mut rem = keep;
        while rem > 0 {
            let node = self.p.expr(rhs);
            if node.tag() != TAG_LAM {
                break;
            }
            let arg = self.s.args.pop()?;
            let body = node.b();
            let mask = self.p.uses(body) & BVAR_MASK;
            env = if mask == 0 {
                0
            } else if (mask & 1) == 0 {
                self.alloc(Cell::Slot(0, env))?
            } else {
                self.alloc(Cell::Slot(arg, env))?
            };
            rhs = body;
            rem -= 1;
        }
        if rem == 0 {
            let new_len = self.s.args.len() - drop_after_keep;
            self.s.args.truncate(new_len);
            match field_vals {
                RecFields::Empty => {}
                RecFields::One(f0) => self.s.args.push(f0),
                RecFields::Two(f0, f1) => {
                    self.s.args.push(f1);
                    self.s.args.push(f0);
                }
                RecFields::Packed(f) => {
                    let st = f.start as usize;
                    let en = st + f.len as usize;
                    self.s.args.extend_from_slice(&self.s.packed[st..en]);
                }
            }
        } else {
            let prefix_start = self.s.args.len() - rem;
            let saved_prefix = crate::SmallArgs::from_slice(&self.s.args[prefix_start..]);
            let new_len = prefix_start - drop_after_keep;
            self.s.args.truncate(new_len);
            match field_vals {
                RecFields::Empty => {}
                RecFields::One(f0) => self.s.args.push(f0),
                RecFields::Two(f0, f1) => {
                    self.s.args.push(f1);
                    self.s.args.push(f0);
                }
                RecFields::Packed(f) => {
                    let st = f.start as usize;
                    let en = st + f.len as usize;
                    self.s.args.extend_from_slice(&self.s.packed[st..en]);
                }
            }
            self.s.args.extend_from_slice(&saved_prefix);
        }
        Some(Control::Code(rhs, env))
    }

    /// True iff `self.prim.nat` has canonical `Nat : Type 0` inductive shape (`Nat.zero`, `Nat.succ`)
    /// and all three declarations are already in scope (`< self.limit`).
    #[inline(always)]
    pub(super) fn has_canonical_nat(&self) -> bool {
        self.can_nat
    }

    /// True iff `self.prim.bool_ty` has canonical `Bool : Type 0` inductive shape
    /// (`Bool.false`, `Bool.true`) and all three declarations are already in scope (`< self.limit`).
    #[inline(always)]
    pub(super) fn has_canonical_bool(&self) -> bool {
        self.can_bool
    }

    /// Recognizes a fully applied constant whose registered type ends syntactically in `Sort 0` (`Prop`).
    pub(super) fn is_syntactic_prop_type(&self, mut ty: E) -> bool {
        let mut args = 0usize;
        loop {
            let h = self.p.expr(ty);
            if h.tag() == TAG_APP {
                ty = h.a();
                args += 1;
                if args > 1024 {
                    return false;
                }
            } else {
                break;
            }
        }
        let head = self.p.expr(ty);
        if head.tag() != TAG_CONST {
            return false;
        }
        let Some(&ix) = self.p.by_name.get(head.a() as usize) else {
            return false;
        };
        if ix >= self.limit {
            return false;
        }
        let decl = &self.p.decls[ix as usize];
        let mut cur = decl.ty;
        for _ in 0..args {
            let h = self.p.expr(cur);
            if h.tag() != TAG_PI {
                return false;
            }
            cur = h.b();
        }
        let end = self.p.expr(cur);
        end.tag() == TAG_SORT
            && crate::level::src_level_eq_const(
                self.p.levels,
                self.p.decl_lists.get(decl.params),
                end.b(),
                0,
            )
    }

    /// Extracts the single non-`Prop` data field pair from two equal-head wrapper constructors
    /// (e.g. `Fin.mk val isLt`, `String.ofByteArray bytes valid`, `Char.mk val valid`,
    /// `BitVec.ofFin fin`, `Subtype.mk val prop`, where the inductive has `indices == 0` and
    /// all other fields are syntactically in `Prop`) or two equal-head monomorphic
    /// `Nat -> Sort _` inductive families (e.g. `Fin n`).
    pub(super) fn nat_wrapper_fields(&mut self, x: T, y: T) -> Option<(T, T)> {
        let x = self.deref(x);
        let y = self.deref(y);
        if x == 0 || y == 0 || (x & KIND) != 0 || (y & KIND) != 0 {
            return None;
        }
        if let (Cell::Family(n, a), Cell::Family(m, b)) =
            (self.s.cells[x as usize], self.s.cells[y as usize])
        {
            return (n == m && self.has_canonical_nat()).then_some((a, b));
        }
        let (n, fa_fields) = match self.s.cells[x as usize] {
            Cell::Data1(n, f0) => (n, RecFields::One(f0)),
            Cell::Data2(n, f0, f1) => (n, RecFields::Two(f0, f1)),
            Cell::Data(n, fa) => (n, RecFields::Packed(fa)),
            Cell::Thunk(..)
            | Cell::Lam(..)
            | Cell::App(..)
            | Cell::Proj(..)
            | Cell::Quot(..)
            | Cell::Family(..)
            | Cell::TypeConst(_)
            | Cell::Slot(..)
            | Cell::Evacuated(..)
            | Cell::Wide(_)
            | Cell::Big(_)
            | Cell::Bytes(_)
            | Cell::Shifted(..)
            | Cell::MaskedShift(..)
            | Cell::Power(_)
            | Cell::Ones(_)
            | Cell::Inverted(..)
            | Cell::NatTrans(_)
            | Cell::ListSnoc(..)
            | Cell::Alias(_)
            | Cell::Moved(_)
            | Cell::Busy
            | Cell::Empty => return None,
        };
        let (m, fb_fields) = match self.s.cells[y as usize] {
            Cell::Data1(m, f0) => (m, RecFields::One(f0)),
            Cell::Data2(m, f0, f1) => (m, RecFields::Two(f0, f1)),
            Cell::Data(m, fb) => (m, RecFields::Packed(fb)),
            Cell::Thunk(..)
            | Cell::Lam(..)
            | Cell::App(..)
            | Cell::Proj(..)
            | Cell::Quot(..)
            | Cell::Family(..)
            | Cell::TypeConst(_)
            | Cell::Slot(..)
            | Cell::Evacuated(..)
            | Cell::Wide(_)
            | Cell::Big(_)
            | Cell::Bytes(_)
            | Cell::Shifted(..)
            | Cell::MaskedShift(..)
            | Cell::Power(_)
            | Cell::Ones(_)
            | Cell::Inverted(..)
            | Cell::NatTrans(_)
            | Cell::ListSnoc(..)
            | Cell::Alias(_)
            | Cell::Moved(_)
            | Cell::Busy
            | Cell::Empty => return None,
        };
        if n != m || fa_fields.len() != fb_fields.len() {
            return None;
        }
        let cached = self
            .s
            .prims
            .nat_wrappers
            .get(&n)
            .copied()
            .filter(|&(min_lim, _)| self.limit >= min_lim);
        let data_idx = if let Some((_, opt_idx)) = cached {
            opt_idx
        } else {
            let ix = *self.p.by_name.get(n as usize)?;
            if ix >= self.limit {
                return None;
            }
            let ctor = self.p.ctor(n)?;
            let ind = self.p.ind(ctor.induct)?;
            let mut t = self.p.decls[ix as usize].ty;
            let mut found: Option<usize> = None;
            let mut ok = ind.indices == 0;
            for _ in 0..ctor.params {
                if !ok {
                    break;
                }
                let h = self.p.expr(t);
                if h.tag() != TAG_PI {
                    ok = false;
                    break;
                }
                t = h.b();
            }
            if ok {
                for i in 0..ctor.fields {
                    let h = self.p.expr(t);
                    if h.tag() != TAG_PI {
                        ok = false;
                        break;
                    }
                    let dom = h.a();
                    if self.is_syntactic_prop_type(dom) {
                        // Proof-irrelevant field; skipped when comparing equal-type values in K-red.
                    } else if found.is_none() {
                        // Store logical 0-based index of the unique non-`Prop` data field.
                        found = Some(i as usize);
                    } else {
                        ok = false;
                        break;
                    }
                    t = h.b();
                }
            }
            let res = if ok { found } else { None };
            if self.s.prims.nat_wrappers.len() < 4_096 {
                self.s
                    .prims
                    .nat_wrappers
                    .insert(n, (ix.saturating_add(1), res));
            }
            res
        };
        let idx = data_idx?;
        let extract = |rf: RecFields| -> Option<T> {
            match rf {
                RecFields::Empty => None,
                RecFields::One(f0) => (idx == 0).then_some(f0),
                RecFields::Two(f0, f1) => match idx {
                    0 => Some(f0),
                    1 => Some(f1),
                    _ => None,
                },
                RecFields::Packed(f) => {
                    let rev = (f.len as usize).checked_sub(1 + idx)?;
                    f.slice(&self.s.packed).get(rev).copied()
                }
            }
        };
        Some((extract(fa_fields)?, extract(fb_fields)?))
    }

    pub(super) fn drive<const SYMBOLIC: bool>(&mut self, mut ctrl: Control) -> Option<T> {
        'run: loop {
            if self.fuel <= self.fuel_limit && !self.check_fuel_or_cancel() {
                return None;
            }
            self.fuel -= 1;
            if SYMBOLIC {
                if self.s.cells.len() > 2048 || self.big_bytes > 0 {
                    return None;
                }
            } else if self.s.cells.len() >= self.threshold
                || self.s.packed.len() >= self.threshold
                || self.big_bytes >= self.byte_target
            {
                ctrl = self.gc(ctrl)?;
            }

            match ctrl {
                Control::Atom(t) => {
                    let t = self.deref(t);
                    let kind = t & KIND;
                    if kind == NUM_TAG || kind == DATA0_TAG {
                        if self.s.args.len() != self.base {
                            return None;
                        }
                        if self.s.frames.is_empty() && self.update == 0 {
                            return Some(t);
                        }
                        ctrl = self.finish_value(t)?;
                        continue;
                    }
                    if kind == SYM_TAG {
                        ctrl = self.dispatch_const::<SYMBOLIC>(t & ID_MASK)?;
                        continue;
                    }
                    if t == 0 {
                        return None;
                    }
                    match self.s.cells[t as usize] {
                        Cell::Wide(_)
                        | Cell::Big(_)
                        | Cell::Bytes(_)
                        | Cell::Shifted(..)
                        | Cell::MaskedShift(..)
                        | Cell::Power(_)
                        | Cell::Ones(_)
                        | Cell::Inverted(..)
                        | Cell::Data1(..)
                        | Cell::Data2(..)
                        | Cell::Data(..)
                        | Cell::ListSnoc(..)
                        | Cell::Quot(..)
                        | Cell::Family(..)
                        | Cell::TypeConst(_) => {
                            if self.s.args.len() != self.base {
                                return None;
                            }
                            if self.s.frames.is_empty() && self.update == 0 {
                                return Some(t);
                            }
                            ctrl = self.finish_value(t)?;
                        }
                        Cell::Thunk(e, env) => {
                            self.begin_value_update(t);
                            ctrl = Control::Code(e, env);
                        }
                        Cell::App(f, x) => {
                            self.begin_value_update(t);
                            self.s.args.push(x);
                            ctrl = Control::Atom(f);
                        }
                        Cell::Proj(idx, x) => {
                            self.begin_value_update(t);
                            let xd = self.deref(x);
                            if (xd & KIND) == 0
                                && xd != 0
                                && matches!(
                                    self.s.cells[xd as usize],
                                    Cell::Data1(..)
                                        | Cell::Data2(..)
                                        | Cell::Data(..)
                                        | Cell::Bytes(_)
                                )
                            {
                                let fv = self.project_data_field_mut(xd, idx)?;
                                ctrl = Control::Atom(fv);
                                continue 'run;
                            }
                            self.push_frame(Need::Project(idx));
                            ctrl = Control::Atom(xd);
                        }
                        Cell::Lam(body, env) => {
                            if self.s.args.len() > self.base {
                                if !SYMBOLIC {
                                    match self.try_run_compiled_lam(body, env) {
                                        CompiledCall::Control(next_ctrl) => {
                                            ctrl = next_ctrl;
                                            continue 'run;
                                        }
                                        CompiledCall::Abort => return None,
                                        CompiledCall::Fallback => {}
                                    }
                                }
                                let arg = self.s.args.pop()?;
                                let mask = self.p.uses(body) & BVAR_MASK;
                                let next_env = if mask == 0 {
                                    0
                                } else if (mask & 1) == 0 {
                                    self.alloc(Cell::Slot(0, env))?
                                } else {
                                    self.alloc(Cell::Slot(arg, env))?
                                };
                                ctrl = Control::Code(body, next_env);
                            } else {
                                if self.s.frames.is_empty() && self.update == 0 {
                                    return Some(t);
                                }
                                ctrl = self.finish_value(t)?;
                            }
                        }
                        Cell::NatTrans(delta) => {
                            if self.s.args.len() > self.base {
                                let raw_arg = self.s.args.pop()?;
                                let arg = self.deref(raw_arg);
                                let d = self.deref(delta);
                                if self.is_nat_whnf(arg) && self.is_nat_whnf(d) {
                                    let res = self.eval_nat_op(NatOp::Add, arg, d)?;
                                    ctrl = Control::Atom(res);
                                } else {
                                    self.push_frame(Need::Right(NatOp::Add, d));
                                    ctrl = Control::Atom(arg);
                                }
                            } else {
                                if self.s.frames.is_empty() && self.update == 0 {
                                    return Some(t);
                                }
                                ctrl = self.finish_value(t)?;
                            }
                        }
                        Cell::Alias(next) => ctrl = Control::Atom(next),
                        Cell::Empty => {
                            if SYMBOLIC {
                                self.stop_atom = t;
                            }
                            return None;
                        }
                        Cell::Busy | Cell::Slot(..) | Cell::Evacuated(..) | Cell::Moved(_) => {
                            return None;
                        }
                    }
                }
                Control::Code(mut e, mut env) => {
                    let mut node = self.p.expr(e);
                    match node.tag() {
                        TAG_BVAR => {
                            let mut idx = node.b();
                            let mut cur = env;
                            while idx > 0 {
                                if cur == 0 || (cur & KIND) != 0 {
                                    return None;
                                }
                                let Cell::Slot(_, prev) = self.s.cells[cur as usize] else {
                                    return None;
                                };
                                cur = prev;
                                idx -= 1;
                            }
                            if cur == 0 || (cur & KIND) != 0 {
                                return None;
                            }
                            let Cell::Slot(val, _) = self.s.cells[cur as usize] else {
                                return None;
                            };
                            ctrl = Control::Atom(val);
                        }
                        TAG_APP => {
                            // Binary typeclass wrapper shortcut (`HAdd.hAdd`, `HMul.hMul`, `HMod.hMod`, ...).
                            if !SYMBOLIC && self.s.args.len() == self.base {
                                let lh = self.p.expr(node.a());
                                if lh.tag() == TAG_APP {
                                    let bin_fn = lh.a();
                                    if (self.p.uses(bin_fn) & (BVAR_MASK | HIGH_USE | OPEN_LEVELS))
                                        == 0
                                        && matches!(self.p.expr(bin_fn).tag(), TAG_APP | TAG_CONST)
                                    {
                                        if let Some(op) = self.lookup_binary(bin_fn) {
                                            let right = self.make_thunk::<false>(node.b(), env)?;
                                            self.s.args.push(right);
                                            self.push_frame(Need::Left(op));
                                            ctrl = Control::Code(lh.b(), env);
                                            continue 'run;
                                        }
                                    }
                                }
                            }
                            let steps = if SYMBOLIC { 1 } else { 8 };
                            for _ in 0..steps {
                                let arg = self.make_thunk::<SYMBOLIC>(node.b(), env)?;
                                self.s.args.push(arg);
                                e = node.a();
                                node = self.p.expr(e);
                                if node.tag() != TAG_APP {
                                    if !SYMBOLIC {
                                        if node.tag() == TAG_CONST {
                                            ctrl = self.dispatch_const::<false>(node.a())?;
                                            continue 'run;
                                        }
                                        if node.tag() == TAG_BVAR {
                                            let mut idx = node.b();
                                            let mut cur = env;
                                            while idx > 0 {
                                                if cur == 0 || (cur & KIND) != 0 {
                                                    return None;
                                                }
                                                let Cell::Slot(_, prev) =
                                                    self.s.cells[cur as usize]
                                                else {
                                                    return None;
                                                };
                                                cur = prev;
                                                idx -= 1;
                                            }
                                            if cur == 0 || (cur & KIND) != 0 {
                                                return None;
                                            }
                                            let Cell::Slot(val, _) = self.s.cells[cur as usize]
                                            else {
                                                return None;
                                            };
                                            ctrl = Control::Atom(val);
                                            continue 'run;
                                        }
                                    }
                                    break;
                                }
                            }
                            ctrl = Control::Code(e, env);
                        }
                        TAG_LAM => {
                            if self.s.args.len() > self.base {
                                let steps = if SYMBOLIC { 1 } else { 8 };
                                for _ in 0..steps {
                                    let arg = self.s.args.pop()?;
                                    let body = node.b();
                                    let mask = self.p.uses(body) & BVAR_MASK;
                                    env = if mask == 0 {
                                        0
                                    } else if (mask & 1) == 0 {
                                        self.alloc(Cell::Slot(0, env))?
                                    } else {
                                        self.alloc(Cell::Slot(arg, env))?
                                    };
                                    e = body;
                                    node = self.p.expr(e);
                                    if node.tag() != TAG_LAM || self.s.args.len() <= self.base {
                                        break;
                                    }
                                }
                                ctrl = Control::Code(e, env);
                            } else if SYMBOLIC && self.sym_mode != SymMode::Stdlib {
                                return None;
                            } else {
                                let lam_env = if (self.p.uses(node.b()) & BVAR_MASK) < 2 {
                                    0
                                } else {
                                    env
                                };
                                let lam = self.alloc(Cell::Lam(node.b(), lam_env))?;
                                ctrl = Control::Atom(lam);
                            }
                        }
                        TAG_LET => {
                            let mask = self.p.uses(node.b()) & BVAR_MASK;
                            let next_env = if mask == 0 {
                                0
                            } else if (mask & 1) == 0 {
                                self.alloc(Cell::Slot(0, env))?
                            } else {
                                let (_, val_e) = self.p.lets[node.a() as usize];
                                let val_t = if SYMBOLIC || self.fuel > self.memo_warmup_fuel {
                                    self.make_thunk::<SYMBOLIC>(val_e, env)?
                                } else {
                                    self.make_let_thunk(val_e, env)?
                                };
                                self.alloc(Cell::Slot(val_t, env))?
                            };
                            ctrl = Control::Code(node.b(), next_env);
                        }
                        TAG_PROJ => {
                            let (_, idx) = self.p.projs[node.a() as usize];
                            let inner_e = node.b();
                            let inner_node = self.p.expr(inner_e);
                            if inner_node.tag() == TAG_BVAR {
                                let mut bidx = inner_node.b();
                                let mut cur = env;
                                while bidx > 0 {
                                    if cur == 0 || (cur & KIND) != 0 {
                                        return None;
                                    }
                                    let Cell::Slot(_, prev) = self.s.cells[cur as usize] else {
                                        return None;
                                    };
                                    cur = prev;
                                    bidx -= 1;
                                }
                                if cur == 0 || (cur & KIND) != 0 {
                                    return None;
                                }
                                let Cell::Slot(val, _) = self.s.cells[cur as usize] else {
                                    return None;
                                };
                                let xd = self.deref(val);
                                if (xd & KIND) == 0
                                    && xd != 0
                                    && matches!(
                                        self.s.cells[xd as usize],
                                        Cell::Data1(..)
                                            | Cell::Data2(..)
                                            | Cell::Data(..)
                                            | Cell::Bytes(_)
                                    )
                                {
                                    let fv = self.project_data_field_mut(xd, idx)?;
                                    ctrl = Control::Atom(fv);
                                    continue 'run;
                                }
                                self.push_frame(Need::Project(idx));
                                ctrl = Control::Atom(xd);
                            } else {
                                self.push_frame(Need::Project(idx));
                                ctrl = Control::Code(inner_e, env);
                            }
                        }
                        TAG_NAT => {
                            let v = match node.a() {
                                NAT_INLINE_U32 => self.num(u64::from(node.b()))?,
                                NAT_TABLE_U64 => self.num(self.p.nat64s[node.b() as usize])?,
                                NAT_COLD_BIG if !SYMBOLIC => {
                                    self.bigint_ref(&self.p.big[node.b() as usize])?
                                }
                                _ => return None,
                            };
                            ctrl = Control::Atom(v);
                        }
                        TAG_STR if !SYMBOLIC => {
                            let v = self.build_string_literal_cached(e, node.b())?;
                            ctrl = Control::Atom(v);
                        }
                        TAG_BYTES if !SYMBOLIC => {
                            let v = self.build_bytes_literal_cached(e, node.b())?;
                            ctrl = Control::Atom(v);
                        }
                        TAG_SORT | TAG_PI => {
                            if SYMBOLIC {
                                return None;
                            }
                            ctrl = Control::Atom(0);
                        }
                        TAG_CONST => {
                            if SYMBOLIC {
                                let name = node.a();
                                if name > ID_MASK {
                                    return None;
                                }
                                ctrl = Control::Atom(SYM_TAG | name);
                            } else {
                                ctrl = self.dispatch_const::<false>(node.a())?;
                            }
                        }
                        _ => return None,
                    }
                }
            }
        }
    }

    #[inline]
    fn byte_array_get_nat(&self, bi: u32, idx: T) -> Option<u8> {
        let bytes = self.p_bytes_opt(bi)?;
        if let Some(k) = self.as_u64(idx) {
            return Some(
                usize::try_from(k)
                    .ok()
                    .and_then(|i| bytes.get(i).copied())
                    .unwrap_or(0),
            );
        }
        let d = self.deref(idx);
        if (d & KIND) == 0 && d != 0 {
            match self.s.cells[d as usize] {
                // `Big` always has `bit_len > 64` (strictly > u64::MAX), and `Power(k>=64)` /
                // `Ones(k>64)` are strictly > u64::MAX >= bytes.len(), so avoid allocating a
                // transient `BigUint` just to return OOB `0`.
                Cell::Big(_) => return Some(0),
                Cell::Power(k) if k >= 64 => return Some(0),
                Cell::Ones(k) if k > 64 => return Some(0),
                Cell::Power(_)
                | Cell::Ones(_)
                | Cell::Thunk(..)
                | Cell::Lam(..)
                | Cell::App(..)
                | Cell::Proj(..)
                | Cell::Data1(..)
                | Cell::Data2(..)
                | Cell::Data(..)
                | Cell::Quot(..)
                | Cell::Family(..)
                | Cell::TypeConst(_)
                | Cell::Slot(..)
                | Cell::Evacuated(..)
                | Cell::Wide(_)
                | Cell::Bytes(_)
                | Cell::Shifted(..)
                | Cell::MaskedShift(..)
                | Cell::Inverted(..)
                | Cell::NatTrans(_)
                | Cell::ListSnoc(..)
                | Cell::Alias(_)
                | Cell::Moved(_)
                | Cell::Busy
                | Cell::Empty => {}
            }
        }
        // Slow path for symbolic/shifted `Nat` cells (`Shifted`, `MaskedShift`, `Inverted`)
        // so shifted small indices never misread as OOB `0`.
        let nv = self.as_nat_val(idx)?;
        let out = nv
            .to_u64()
            .and_then(|k| usize::try_from(k).ok())
            .and_then(|i| bytes.get(i).copied())
            .unwrap_or(0);
        Some(out)
    }

    #[cold]
    #[inline(never)]
    fn dispatch_byte_array_op(&mut self, name: Name, rhs: E, arity: usize) -> Option<Control> {
        if name == self.prim.byte_array_size && arity >= 1 {
            let raw_a = self.s.args.pop()?;
            let a = self.deref(raw_a);
            if (a & KIND) == 0 && a != 0 {
                if let Cell::Bytes(bi) = self.s.cells[a as usize] {
                    let sz = self.p_bytes_opt(bi)?.len() as u64;
                    return Some(Control::Atom(self.num(sz)?));
                }
                if matches!(
                    self.s.cells[a as usize],
                    Cell::Data1(..) | Cell::Data2(..) | Cell::Data(..)
                ) {
                    self.s.args.push(a);
                    return Some(Control::Code(rhs, 0));
                }
            }
            self.push_frame(Need::ByteArraySize(rhs));
            return Some(Control::Atom(a));
        }
        if name == self.prim.byte_array_get_as_nat && arity >= 2 {
            let raw_a = self.s.args.pop()?;
            let raw_b = self.s.args.pop()?;
            let a = self.deref(raw_a);
            let b = self.deref(raw_b);
            if (a & KIND) == 0 && a != 0 {
                if let Cell::Bytes(bi) = self.s.cells[a as usize] {
                    if self.is_nat_whnf(b) {
                        let out = self.byte_array_get_nat(bi, b)?;
                        return Some(Control::Atom(self.num(u64::from(out))?));
                    }
                    self.push_frame(Need::ByteArrayGetIdx(bi));
                    return Some(Control::Atom(b));
                }
                if matches!(
                    self.s.cells[a as usize],
                    Cell::Data1(..) | Cell::Data2(..) | Cell::Data(..)
                ) {
                    self.s.args.push(b);
                    self.s.args.push(a);
                    return Some(Control::Code(rhs, 0));
                }
            }
            self.s.args.push(b);
            self.push_frame(Need::ByteArrayGetArr(rhs));
            return Some(Control::Atom(a));
        }
        Some(Control::Code(rhs, 0))
    }

    pub(super) fn dispatch_const<const SYMBOLIC: bool>(&mut self, name: Name) -> Option<Control> {
        let ix = *self.p.by_name.get(name as usize)?;
        if ix >= self.limit {
            return None;
        }
        if SYMBOLIC && ix > self.max_decl_seen {
            self.max_decl_seen = ix;
        }
        let d = self.p.decls[ix as usize];
        let arity = self.s.args.len().checked_sub(self.base)?;

        match d.kind {
            DeclKind::Def { rhs, .. } => {
                if !SYMBOLIC {
                    if let Some(cand) = self.prim.stdlib_candidate(name) {
                        if let Some(op) = self.lookup_stdlib(name, cand) {
                            if let Some(ctrl) = self.dispatch_stdlib_op(op, arity)? {
                                return Some(ctrl);
                            }
                        }
                    }
                }
                if !SYMBOLIC
                    && self.p.v320
                    && self.byte_array_valid
                    && name != 0
                    && ((name == self.prim.byte_array_size && arity >= 1)
                        || (name == self.prim.byte_array_get_as_nat && arity >= 2))
                    && self.has_canonical_nat()
                {
                    return self.dispatch_byte_array_op(name, rhs, arity);
                }
                if arity >= 2 {
                    if let Some(op) = self.prim.nat_op(name) {
                        if self.has_canonical_nat() {
                            if matches!(op, NatOp::Beq | NatOp::Ble) && !self.has_canonical_bool() {
                                return Some(Control::Code(rhs, 0));
                            }
                            if SYMBOLIC && self.sym_mode != SymMode::Stdlib {
                                if arity == 2
                                    && self.s.args == [2, 1]
                                    && self.base == 0
                                    && self.s.frames.is_empty()
                                    && self.update == 0
                                {
                                    self.found_binop = Some(op);
                                }
                                return None;
                            }
                            let raw_a = self.s.args.pop()?;
                            let raw_b = self.s.args.pop()?;
                            let a = self.deref(raw_a);
                            let b = self.deref(raw_b);
                            if SYMBOLIC {
                                if op == NatOp::Ble {
                                    if let Some((exp_n, res_bool, _)) = self.sym_ble_two {
                                        if self.as_u64(a) == Some(2) && b == exp_n {
                                            self.sym_ble_two = Some((exp_n, res_bool, true));
                                            return Some(Control::Atom(res_bool));
                                        }
                                    }
                                }
                                if op == NatOp::Div {
                                    if let Some((exp_n, div2_out, _)) = self.sym_div_two {
                                        if a == exp_n {
                                            if self.as_u64(b) == Some(2) {
                                                self.sym_div_two = Some((exp_n, div2_out, true));
                                                return Some(Control::Atom(div2_out));
                                            }
                                            self.push_frame(Need::Right(op, a));
                                            return Some(Control::Atom(b));
                                        }
                                    }
                                }
                            }
                            if self.is_nat_whnf(a) {
                                if self.is_nat_whnf(b) {
                                    let res = self.eval_nat_op(op, a, b)?;
                                    return Some(Control::Atom(res));
                                }
                                self.push_frame(Need::Right(op, a));
                                return Some(Control::Atom(b));
                            }
                            self.s.args.push(b);
                            self.push_frame(Need::Left(op));
                            return Some(Control::Atom(a));
                        }
                    }
                } else if !SYMBOLIC && arity == 0 {
                    let nat_ret = self.is_syntactic_nat_type(d.ty);
                    if (self.p.uses(rhs) & (BVAR_MASK | HIGH_USE | OPEN_LEVELS)) == 0 {
                        if let Some(&cached) = self.s.closed.get(&rhs) {
                            return Some(Control::Atom(cached));
                        }
                        if nat_ret {
                            if let Some(arc) = self.naturals.get(name) {
                                let c = self.bigint_ref(&arc)?;
                                if self.s.closed.len() < MAX_CLOSED_CACHE {
                                    self.s.closed.insert(rhs, c);
                                }
                                return Some(Control::Atom(c));
                            }
                        }
                        let t = self.alloc(Cell::Thunk(rhs, 0))?;
                        if self.s.closed.len() < MAX_CLOSED_CACHE {
                            self.s.closed.insert(rhs, t);
                        }
                        if nat_ret
                            && !self.short_probe
                            && self.p.decl_lists.get(d.params).is_empty()
                        {
                            self.push_frame(Need::Observe(name));
                        }
                        return Some(Control::Atom(t));
                    }
                    if nat_ret {
                        if let Some(arc) = self.naturals.get(name) {
                            let c = self.bigint_ref(&arc)?;
                            return Some(Control::Atom(c));
                        }
                    }
                }
                if !SYMBOLIC
                    && self.fuel <= self.memo_warmup_fuel
                    && (1..=4).contains(&arity)
                    && self.p.decl_lists.get(d.params).is_empty()
                    && (self.p.uses(rhs) & OPEN_LEVELS) == 0
                    && self.p.expr(rhs).tag() == TAG_LAM
                {
                    if let Some(hit) = self.try_answer_lookup(name, arity) {
                        return Some(hit);
                    }
                }
                if !SYMBOLIC && arity >= 1 {
                    match self.try_run_compiled_def(name, ix, rhs, arity) {
                        CompiledCall::Control(ctrl) => return Some(ctrl),
                        CompiledCall::Abort => return None,
                        CompiledCall::Fallback => {}
                    }
                }
                Some(Control::Code(rhs, 0))
            }
            DeclKind::Ctor(ci) => {
                if name == self.prim.succ && name != 0 && arity >= 1 && self.has_canonical_nat() {
                    if SYMBOLIC && self.sym_mode != SymMode::Stdlib {
                        return None;
                    }
                    let raw_a = self.s.args.pop()?;
                    let a = self.deref(raw_a);
                    if (a & KIND) == NUM_TAG && (a & ID_MASK) < ID_MASK {
                        return Some(Control::Atom(a + 1));
                    }
                    if self.is_nat_whnf(a) {
                        let res = self.eval_nat_op(NatOp::Add, a, NUM_TAG | 1)?;
                        return Some(Control::Atom(res));
                    }
                    self.push_frame(Need::Succ);
                    return Some(Control::Atom(a));
                }
                let ctor = self.p.ctors[ci as usize];
                let need_arity = (ctor.params + ctor.fields) as usize;
                if arity < need_arity {
                    return None;
                }
                let drop_top = self.s.args.len() - ctor.params as usize;
                self.s.args.truncate(drop_top);
                match ctor.fields {
                    0 => {
                        if name > ID_MASK {
                            return None;
                        }
                        Some(Control::Atom(DATA0_TAG | name))
                    }
                    1 => {
                        let f0 = self.s.args.pop()?;
                        let data = self.alloc(Cell::Data1(name, f0))?;
                        Some(Control::Atom(data))
                    }
                    2 => {
                        let f0 = self.s.args.pop()?;
                        let f1 = self.s.args.pop()?;
                        let data = self.alloc(Cell::Data2(name, f0, f1))?;
                        Some(Control::Atom(data))
                    }
                    _ => {
                        let field_start = self.s.args.len() - ctor.fields as usize;
                        let fields =
                            Fields::append(&mut self.s.packed, &self.s.args[field_start..])?;
                        self.s.args.truncate(field_start);
                        let data = self.alloc(Cell::Data(name, fields))?;
                        Some(Control::Atom(data))
                    }
                }
            }
            DeclKind::Rec(ri) => {
                let rec = &self.p.recs[ri as usize];
                let pos = rec.checked_major()?;
                if arity <= pos {
                    return None;
                }
                let major_idx = self.s.args.len() - 1 - pos;
                if !SYMBOLIC
                    && rec.k
                    && rec.rules.len() == 1
                    && rec.rules[0].ctor == self.prim.eq_refl
                    && self.prim.eq_refl != 0
                    && rec.params == 2
                    && rec.motives == 1
                    && rec.minors == 1
                    && rec.indices == 1
                {
                    let top = self.s.args.len();
                    let a = self.deref(self.s.args[top - 2]);
                    let minor = self.s.args[top - 4];
                    let b = self.deref(self.s.args[top - 5]);
                    self.s.args.truncate(top - 6);
                    if a == b && ((a & KIND) == NUM_TAG || (a & KIND) == DATA0_TAG) {
                        return Some(Control::Atom(minor));
                    }
                    self.s.args.push(minor);
                    self.s.args.push(b);
                    self.push_frame(Need::KLeft);
                    return Some(Control::Atom(a));
                }
                let major = self.deref(self.s.args[major_idx]);
                if SYMBOLIC && self.sym_mode == SymMode::Stdlib {
                    if let Some((exp_rec, exp_major, out_atom)) = self.rec_intercept {
                        if name == exp_rec && major == exp_major && rec.minors == 2 {
                            let top = self.s.args.len();
                            let minor0_pos = (rec.params + rec.motives) as usize;
                            let minor1_pos = minor0_pos + 1;
                            if top > minor1_pos && top > pos {
                                let m0 = self.s.args[top - 1 - minor0_pos];
                                let m1 = self.s.args[top - 1 - minor1_pos];
                                self.captured_minors = Some((m0, m1));
                                self.rec_intercept = None;
                                self.s.args.truncate(top - 1 - pos);
                                return Some(Control::Atom(out_atom));
                            }
                        }
                    }
                }
                if self.is_rec_major_whnf(major) {
                    return self.reduce_rec(ri, major);
                }
                self.push_frame(Need::Rec(ri));
                Some(Control::Atom(major))
            }
            DeclKind::Quot(QuotKind::Ctor) => {
                if SYMBOLIC || arity < 3 {
                    return None;
                }
                let top = self.s.args.len();
                let val = self.s.args[top - 3];
                self.s.args.truncate(top - 3);
                let data = self.alloc(Cell::Quot(name, val))?;
                Some(Control::Atom(data))
            }
            DeclKind::Quot(qk @ (QuotKind::Lift | QuotKind::Ind)) => {
                if SYMBOLIC {
                    return None;
                }
                let pos = if qk == QuotKind::Lift { 5 } else { 4 };
                if arity <= pos {
                    return None;
                }
                let top = self.s.args.len();
                let f = self.s.args[top - 4];
                let q = self.deref(self.s.args[top - 1 - pos]);
                self.s.args.truncate(top - 1 - pos);
                if (q & KIND) == 0 && q != 0 {
                    if let Cell::Quot(_, inner) = self.s.cells[q as usize] {
                        self.s.args.push(inner);
                        return Some(Control::Atom(f));
                    }
                }
                self.s.args.push(f);
                self.push_frame(Need::Quot);
                Some(Control::Atom(q))
            }
            DeclKind::Ind(_) => {
                if SYMBOLIC {
                    return None;
                }
                if arity == 1 && self.p.decl_lists.get(d.params).is_empty() {
                    let th = self.p.expr(d.ty);
                    if th.tag() == TAG_PI {
                        let dh = self.p.expr(th.a());
                        let ch = self.p.expr(th.b());
                        if dh.tag() == TAG_CONST
                            && dh.a() == self.prim.nat
                            && self.p.lists.get(dh.b()).is_empty()
                            && ch.tag() == TAG_SORT
                            && self.has_canonical_nat()
                        {
                            let arg = self.s.args.pop()?;
                            let fam = self.alloc(Cell::Family(name, arg))?;
                            return Some(Control::Atom(fam));
                        }
                    }
                }
                if arity == 0 && self.p.decl_lists.get(d.params).is_empty() {
                    let tc = self.alloc(Cell::TypeConst(name))?;
                    return Some(Control::Atom(tc));
                }
                None
            }
            DeclKind::Thm(rhs) => {
                if SYMBOLIC {
                    return None;
                }
                Some(Control::Code(rhs, 0))
            }
            DeclKind::Axiom | DeclKind::Opaque(_) | DeclKind::Quot(QuotKind::Type) => None,
        }
    }

    #[inline(always)]
    pub(super) fn make_thunk<const SYMBOLIC: bool>(&mut self, e: E, env: T) -> Option<T> {
        let node = self.p.expr(e);
        match node.tag() {
            TAG_NAT => match node.a() {
                NAT_INLINE_U32 => self.num(u64::from(node.b())),
                NAT_TABLE_U64 => self.num(self.p.nat64s[node.b() as usize]),
                NAT_COLD_BIG if !SYMBOLIC => self.bigint_ref(&self.p.big[node.b() as usize]),
                _ => None,
            },
            TAG_STR if !SYMBOLIC => self.build_string_literal_cached(e, node.b()),
            TAG_BYTES if !SYMBOLIC => self.build_bytes_literal_cached(e, node.b()),
            TAG_BVAR => {
                let mut idx = node.b();
                let mut cur = env;
                while idx > 0 {
                    if cur == 0 || (cur & KIND) != 0 {
                        return None;
                    }
                    let Cell::Slot(_, prev) = self.s.cells[cur as usize] else {
                        return None;
                    };
                    cur = prev;
                    idx -= 1;
                }
                if cur == 0 || (cur & KIND) != 0 {
                    return None;
                }
                let Cell::Slot(val, _) = self.s.cells[cur as usize] else {
                    return None;
                };
                Some(val)
            }
            TAG_SORT | TAG_PI => Some(0),
            TAG_LAM if !SYMBOLIC && (self.p.uses(e) & OPEN_LEVELS) == 0 => {
                let body = node.b();
                if (self.p.uses(body) & (BVAR_MASK | HIGH_USE)) < 2 {
                    if let Some(&cached) = self.s.closed.get(&e) {
                        return Some(cached);
                    }
                    let t = self.alloc(Cell::Lam(body, 0))?;
                    if self.s.closed.len() < MAX_CLOSED_CACHE {
                        self.s.closed.insert(e, t);
                    }
                    return Some(t);
                }
                self.alloc(Cell::Lam(body, env))
            }
            TAG_CONST => {
                let name = node.a();
                if !SYMBOLIC && self.is_erased_const_expr(e, name) {
                    return Some(0);
                }
                if name > ID_MASK {
                    return None;
                }
                Some(SYM_TAG | name)
            }
            _ => {
                if !SYMBOLIC && node.tag() == TAG_APP {
                    let app_tag = self.classify_src_app_tag(e);
                    if app_tag == 2 {
                        return Some(0);
                    }
                    if app_tag == 3 && self.fuel <= self.memo_warmup_fuel {
                        if let Some(ctor_cell) = self.try_eager_ready_ctor(e, env) {
                            return Some(ctor_cell);
                        }
                    }
                }
                let uses = self.p.uses(e) & (BVAR_MASK | HIGH_USE);
                if uses == 0 {
                    if !SYMBOLIC && (self.p.uses(e) & OPEN_LEVELS) == 0 {
                        if let Some(&cached) = self.s.closed.get(&e) {
                            return Some(cached);
                        }
                        let t = self.alloc(Cell::Thunk(e, 0))?;
                        if self.s.closed.len() < MAX_CLOSED_CACHE {
                            self.s.closed.insert(e, t);
                        }
                        return Some(t);
                    }
                    return self.alloc(Cell::Thunk(e, 0));
                }
                if !SYMBOLIC {
                    if self.cap_cooldown == 0 {
                        if (self.p.uses(e) & (HIGH_USE | OPEN_LEVELS)) == 0
                            && uses.is_power_of_two()
                        {
                            return self.make_captured_thunk(e, env, uses);
                        }
                        if (self.p.uses(e) & (HIGH_USE | OPEN_LEVELS)) == 0 {
                            let n_vars = uses.count_ones() as usize;
                            if (2..=4).contains(&n_vars) {
                                return self.make_shared_thunk(e, env, uses, n_vars);
                            }
                        }
                    } else {
                        self.cap_cooldown -= 1;
                    }
                }
                self.alloc(Cell::Thunk(e, env))
            }
        }
    }

    #[inline(always)]
    pub(super) fn is_share_whnf_cell(cell: Cell) -> bool {
        matches!(
            cell,
            Cell::Data1(..)
                | Cell::Data2(..)
                | Cell::Data(..)
                | Cell::ListSnoc(..)
                | Cell::Quot(..)
                | Cell::Lam(..)
                | Cell::NatTrans(_)
                | Cell::Big(..)
                | Cell::Wide(..)
                | Cell::Bytes(_)
                | Cell::Shifted(..)
                | Cell::MaskedShift(..)
                | Cell::Power(..)
                | Cell::Ones(..)
                | Cell::Inverted(..)
        )
    }

    /// Extract a bounded `ShareKey` (`1..=4` free variables, zero `OPEN_LEVELS`).
    /// Accepts immediate scalars (`NUM_TAG`/`DATA0_TAG`) and forced heap WHNF cells; requires
    /// at least one heap WHNF cell so tight scalar loops never thrash `BodySharing`.
    #[inline]
    pub(super) fn build_share_key(
        &self,
        e: E,
        env: T,
        uses: u32,
        n_vars: usize,
    ) -> Option<ShareKey> {
        let mut vals = [0u32; 4];
        let mut out_idx = 0usize;
        let mut cur = env;
        let mut bit = 0u32;
        let mut rem = uses;
        let mut has_heap_whnf = false;
        while rem != 0 {
            let skip = rem.trailing_zeros();
            let mut steps = skip - bit;
            while steps > 0 {
                if cur == 0 || (cur & KIND) != 0 {
                    return None;
                }
                let Cell::Slot(_, prev) = self.s.cells[cur as usize] else {
                    return None;
                };
                cur = prev;
                steps -= 1;
            }
            if cur == 0 || (cur & KIND) != 0 {
                return None;
            }
            let Cell::Slot(val, prev) = self.s.cells[cur as usize] else {
                return None;
            };
            let d = self.deref(val);
            let kind = d & KIND;
            if kind == NUM_TAG || kind == DATA0_TAG {
                vals[out_idx] = d;
            } else if kind == 0 && d != 0 && Self::is_share_whnf_cell(self.s.cells[d as usize]) {
                vals[out_idx] = d;
                has_heap_whnf = true;
            } else {
                return None;
            }
            out_idx += 1;
            cur = prev;
            bit = skip + 1;
            rem &= !(1u32 << skip);
        }
        if !has_heap_whnf || out_idx != n_vars {
            return None;
        }
        Some(ShareKey {
            e,
            len: n_vars as u8,
            vals,
        })
    }

    /// Always-active two-generation `BodySharing` lookup/insert for `TAG_LET` value bindings
    /// (bypassing `cap_cooldown` so outer `let vals := extractDigits s` bindings stay cached even
    /// when inner loops trigger `captured` cooldown).
    #[inline(never)]
    pub(super) fn make_let_thunk(&mut self, e: E, env: T) -> Option<T> {
        let node = self.p.expr(e);
        if matches!(
            node.tag(),
            TAG_NAT | TAG_STR | TAG_BYTES | TAG_BVAR | TAG_SORT | TAG_PI | TAG_CONST
        ) {
            return self.make_thunk::<false>(e, env);
        }
        if node.tag() == TAG_APP && self.is_erased_src_expr(e) {
            return Some(0);
        }
        let raw_uses = self.p.uses(e);
        let bvars = raw_uses & BVAR_MASK;
        if (raw_uses & (HIGH_USE | OPEN_LEVELS)) == 0 && bvars != 0 {
            let n_vars = bvars.count_ones() as usize;
            if (1..=4).contains(&n_vars) {
                if let Some(key) = self.build_share_key(e, env, bvars, n_vars) {
                    if let Some(&cached) = self.s.share_aged.get(&key) {
                        return Some(cached);
                    }
                    if let Some(&cached) = self.s.share_young.get(&key) {
                        if self.s.share_aged.len() < MAX_SHARE_AGED {
                            self.s.share_aged.insert(key, cached);
                        }
                        return Some(cached);
                    }
                    let t = self.alloc(Cell::Thunk(e, env))?;
                    if self.s.share_young.len() >= MAX_SHARE_YOUNG {
                        self.s.share_young.clear();
                    }
                    self.s.share_young.insert(key, t);
                    return Some(t);
                }
            }
        }
        self.make_thunk::<false>(e, env)
    }

    /// Out-of-line 2..=4-free-variable call-by-need sharing via two-generation `BodySharing`,
    /// gated by the shared `cap_cooldown` adaptive controller.
    #[inline(never)]
    pub(super) fn make_shared_thunk(
        &mut self,
        e: E,
        env: T,
        uses: u32,
        n_vars: usize,
    ) -> Option<T> {
        self.cap_probes += 1;
        let Some(key) = self.build_share_key(e, env, uses, n_vars) else {
            self.finish_cap_probe();
            return self.alloc(Cell::Thunk(e, env));
        };
        if let Some(&cached) = self.s.share_aged.get(&key) {
            self.cap_hits += 1;
            if self.cap_probes >= self.cap_window {
                self.cap_probes = 0;
                self.cap_hits = 0;
                self.cap_backoff = CAP_INITIAL_BACKOFF;
                self.cap_window = CAP_PROBE_WINDOW;
            }
            return Some(cached);
        }
        if let Some(&cached) = self.s.share_young.get(&key) {
            self.cap_hits += 1;
            if self.s.share_aged.len() < MAX_SHARE_AGED {
                self.s.share_aged.insert(key, cached);
            }
            if self.cap_probes >= self.cap_window {
                self.cap_probes = 0;
                self.cap_hits = 0;
                self.cap_backoff = CAP_INITIAL_BACKOFF;
                self.cap_window = CAP_PROBE_WINDOW;
            }
            return Some(cached);
        }
        let t = self.alloc(Cell::Thunk(e, env))?;
        if self.s.share_young.len() >= MAX_SHARE_YOUNG {
            self.s.share_young.clear();
        }
        self.s.share_young.insert(key, t);
        self.finish_cap_probe();
        Some(t)
    }

    /// Non-forcing eager constructor allocation for saturated `fields <= 2` constructors
    /// (e.g. `Fin.mk n k h`, `Option.some x`, `Prod.mk a b`) whose non-erased fields are
    /// already ready WHNFs/immediates. Never forces any thunk; unblocks `Answers` matching
    /// and O(1) projections on `Fin.mk` / `Prod.mk`.
    #[inline]
    fn try_ready_ctor_field(&mut self, fe: E, env: T) -> Option<T> {
        let node = self.p.expr(fe);
        match node.tag() {
            TAG_SORT | TAG_PI => Some(0),
            TAG_NAT => match node.a() {
                NAT_INLINE_U32 if node.b() <= ID_MASK => Some(NUM_TAG | node.b()),
                _ => None,
            },
            TAG_CONST => {
                let cn = node.a();
                if self.is_erased_const_expr(fe, cn) {
                    return Some(0);
                }
                if cn <= ID_MASK {
                    let ix = *self.p.by_name.get(cn as usize)?;
                    if ix < self.limit {
                        if let DeclKind::Ctor(ci) = self.p.decls[ix as usize].kind {
                            let c = self.p.ctors[ci as usize];
                            if c.params == 0 && c.fields == 0 {
                                return Some(if cn == self.prim.zero && self.can_nat {
                                    NUM_TAG
                                } else {
                                    DATA0_TAG | cn
                                });
                            }
                        }
                    }
                }
                None
            }
            TAG_APP => self.is_erased_src_expr(fe).then_some(0),
            TAG_BVAR => {
                let mut idx = node.b();
                let mut cur = env;
                while idx > 0 {
                    if cur == 0 || (cur & KIND) != 0 {
                        return None;
                    }
                    let Cell::Slot(_, prev) = self.s.cells[cur as usize] else {
                        return None;
                    };
                    cur = prev;
                    idx -= 1;
                }
                if cur == 0 || (cur & KIND) != 0 {
                    return None;
                }
                let Cell::Slot(val, _) = self.s.cells[cur as usize] else {
                    return None;
                };
                let d = self.deref(val);
                let kind = d & KIND;
                if d == 0
                    || kind == NUM_TAG
                    || kind == DATA0_TAG
                    || (kind == 0 && Self::is_share_whnf_cell(self.s.cells[d as usize]))
                {
                    Some(d)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    #[inline(never)]
    fn try_eager_ready_ctor(&mut self, e: E, env: T) -> Option<T> {
        let mut spine = [0u32; 6];
        let mut n_args = 0usize;
        let mut cur = e;
        while self.p.expr(cur).tag() == TAG_APP {
            if n_args >= spine.len() {
                return None;
            }
            let n = self.p.expr(cur);
            spine[n_args] = n.b();
            n_args += 1;
            cur = n.a();
        }
        let head = self.p.expr(cur);
        if head.tag() != TAG_CONST {
            return None;
        }
        let cname = head.a();
        if cname > ID_MASK || (self.p.name_flag(cname) & crate::source::NAME_FLAG_CTOR) == 0 {
            return None;
        }
        if cname == self.prim.succ && cname != 0 {
            return None;
        }
        let ix = *self.p.by_name.get(cname as usize)?;
        if ix >= self.limit {
            return None;
        }
        let DeclKind::Ctor(ci) = self.p.decls[ix as usize].kind else {
            return None;
        };
        let ctor = self.p.ctors[ci as usize];
        if ctor.fields > 2 || n_args != (ctor.params + ctor.fields) as usize {
            return None;
        }
        match ctor.fields {
            0 => Some(if cname == self.prim.zero && self.can_nat {
                NUM_TAG
            } else {
                DATA0_TAG | cname
            }),
            1 => {
                let f0 = self.try_ready_ctor_field(spine[0], env)?;
                self.alloc(Cell::Data1(cname, f0))
            }
            2 => {
                let f0 = self.try_ready_ctor_field(spine[1], env)?;
                let f1 = self.try_ready_ctor_field(spine[0], env)?;
                self.alloc(Cell::Data2(cname, f0, f1))
            }
            _ => None,
        }
    }

    /// Fast inline cooldown check before calling out-of-line `probe_answer_args`.
    #[inline(always)]
    pub(super) fn try_probe_answer_args(&mut self, name: Name, raw_args: &[T]) -> Option<T> {
        if !self.s.ans_fn_stats.is_empty() {
            let slot = (name.wrapping_mul(0x9e37_79b1) >> 24) as usize;
            let st = &mut self.s.ans_fn_stats[slot];
            if st.name == name && st.cooldown > 0 {
                st.cooldown -= 1;
                return None;
            }
        }
        self.probe_answer_args(name, raw_args)
    }

    #[inline(always)]
    fn record_ans_uncacheable_miss(&mut self, slot: usize, name: Name) {
        let st = &mut self.s.ans_fn_stats[slot];
        if st.name != name {
            *st = AnsFnStat {
                name,
                probes: 0,
                hits: 0,
                cooldown: 0,
                backoff: ANS_FN_INITIAL_BACKOFF,
            };
            self.s.ans_fn_dirty = true;
        }
        st.probes = st.probes.saturating_add(1);
        if st.probes >= ANS_FN_PROBE_WINDOW {
            if u32::from(st.hits).saturating_mul(32) < u32::from(st.probes) {
                st.cooldown = st.backoff;
                st.backoff = st.backoff.saturating_mul(2).min(ANS_FN_MAX_BACKOFF);
            } else {
                st.backoff = ANS_FN_INITIAL_BACKOFF;
            }
            st.probes = 0;
            st.hits = 0;
        }
    }

    /// Per-function adaptive `Answers` probe over ready arguments `raw_args[0..arity]`
    /// (in logical parameter order). Returns `Some(cached)` on hit; on miss, pushes
    /// `Need::Answer(pid)` onto the frame stack when the function is not on cooldown.
    #[inline(never)]
    pub(super) fn probe_answer_args(&mut self, name: Name, raw_args: &[T]) -> Option<T> {
        let arity = raw_args.len();
        if !(1..=4).contains(&arity) {
            return None;
        }
        let slot = (name.wrapping_mul(0x9e37_79b1) >> 24) as usize;
        if self.s.ans_fn_stats.is_empty() {
            self.s.ans_fn_stats = vec![AnsFnStat::default(); ANS_FN_SLOTS].into_boxed_slice();
        }
        {
            let st = &mut self.s.ans_fn_stats[slot];
            if st.name == name && st.cooldown > 0 {
                st.cooldown -= 1;
                return None;
            }
        }
        let mut atoms = [0u32; 4];
        let mut objs = [0u32; 2];
        let mut n_objs = 0usize;
        for (k, (&raw_arg, slot_out)) in raw_args.iter().zip(atoms.iter_mut()).enumerate() {
            let arg = self.deref(raw_arg);
            let kind = arg & KIND;
            if kind == NUM_TAG || kind == DATA0_TAG {
                *slot_out = arg;
            } else if kind == 0 && arg != 0 {
                let cell = self.s.cells[arg as usize];
                if self.fin_canonical {
                    if let Cell::Data2(ctor, f0, _) = cell {
                        if ctor == self.prim.fin_mk {
                            let f0d = self.deref(f0);
                            if (f0d & KIND) == NUM_TAG {
                                *slot_out = SYM_TAG | (f0d & ID_MASK);
                                continue;
                            }
                            self.record_ans_uncacheable_miss(slot, name);
                            return None;
                        }
                    }
                }
                if n_objs < 2
                    && matches!(
                        cell,
                        Cell::Data1(..)
                            | Cell::Data2(..)
                            | Cell::Data(..)
                            | Cell::ListSnoc(..)
                            | Cell::Big(..)
                            | Cell::Wide(..)
                            | Cell::Bytes(_)
                    )
                {
                    objs[n_objs] = ((k as u32) << 30) | arg;
                    n_objs += 1;
                } else {
                    self.record_ans_uncacheable_miss(slot, name);
                    return None;
                }
            } else {
                self.record_ans_uncacheable_miss(slot, name);
                return None;
            }
        }
        let st = &mut self.s.ans_fn_stats[slot];
        if st.name != name {
            *st = AnsFnStat {
                name,
                probes: 0,
                hits: 0,
                cooldown: 0,
                backoff: ANS_FN_INITIAL_BACKOFF,
            };
            self.s.ans_fn_dirty = true;
        }
        st.probes = st.probes.saturating_add(1);
        let key = AnswerKey {
            name,
            objs,
            atoms,
            arity: arity as u8,
        };
        if let Some(&cached) = self.s.answers.get(&key) {
            st.hits = st.hits.saturating_add(1);
            if st.probes >= ANS_FN_PROBE_WINDOW {
                st.probes = 0;
                st.hits = 0;
                st.backoff = ANS_FN_INITIAL_BACKOFF;
            }
            return Some(cached);
        }
        let mut allow_record = true;
        if st.probes >= ANS_FN_PROBE_WINDOW {
            if u32::from(st.hits).saturating_mul(32) < u32::from(st.probes) {
                let first_cool = st.backoff == ANS_FN_INITIAL_BACKOFF;
                st.cooldown = st.backoff;
                st.backoff = st.backoff.saturating_mul(2).min(ANS_FN_MAX_BACKOFF);
                allow_record = false;
                if first_cool && self.s.answers.len() >= MAX_ANSWERS - 256 {
                    self.s.answers.retain(|k, _| k.name != name);
                }
            } else {
                st.backoff = ANS_FN_INITIAL_BACKOFF;
            }
            st.probes = 0;
            st.hits = 0;
        }
        if allow_record
            && self.s.answers.len() < MAX_ANSWERS
            && self.s.pending_answers.len() < MAX_PENDING_ANSWERS
        {
            let pid = self.s.pending_answers.len() as u32;
            self.s.pending_answers.push(key);
            self.s.frames.push(Frame {
                need: Need::Answer(pid),
                base: self.base,
                update: self.update,
            });
            self.update = 0;
        }
        None
    }

    /// Non-forcing bounded `Answers` lookup/miss setup for strictly monomorphic (`params == 0`,
    /// zero `OPEN_LEVELS`) 1..=4-argument calls with ready scalar/`Fin.mk`/single-object arguments.
    #[inline(never)]
    pub(super) fn try_answer_lookup(&mut self, name: Name, arity: usize) -> Option<Control> {
        let top = self.s.args.len();
        let mut raw = [0u32; 4];
        for (k, slot) in raw.iter_mut().take(arity).enumerate() {
            *slot = self.s.args[top - 1 - k];
        }
        if let Some(cached) = self.probe_answer_args(name, &raw[..arity]) {
            self.s.args.truncate(top - arity);
            return Some(Control::Atom(cached));
        }
        None
    }

    #[inline(always)]
    fn lookup_env_slot(&self, mut env: T, mut idx: u32) -> Option<T> {
        while idx > 0 {
            if env == 0 || (env & KIND) != 0 {
                return None;
            }
            let Cell::Slot(_, prev) = self.s.cells[env as usize] else {
                return None;
            };
            env = prev;
            idx -= 1;
        }
        if env == 0 || (env & KIND) != 0 {
            return None;
        }
        let Cell::Slot(val, _) = self.s.cells[env as usize] else {
            return None;
        };
        Some(val)
    }

    /// Match `Nat.rec motive base step n` where:
    /// - `step` is `λ _ ih a => ih (ih (... (ih a)))` (`k`-fold self-application, `2 <= k <= 8`), and
    /// - `base` is a certified `Nat -> Nat` translation (`λ a => Nat.succ a`, `λ a => a + d`, or
    ///   `λ a => d + a` via certified `Nat.add` / `lookup_binary == Add`),
    ///
    /// folding all `k^n` compositions into a single `Cell::NatTrans(d * k^n)` in O(1).
    #[inline(never)]
    fn try_fold_nat_rec_iterated_trans(
        &mut self,
        minor_zero: T,
        minor_succ: T,
        n: u64,
        truncate_to: usize,
    ) -> Option<Control> {
        if (minor_zero & KIND) != 0
            || minor_zero == 0
            || (minor_succ & KIND) != 0
            || minor_succ == 0
        {
            return None;
        }
        let Cell::Lam(s1, _) = self.s.cells[minor_succ as usize] else {
            return None;
        };
        let s1n = self.p.expr(s1);
        if s1n.tag() != TAG_LAM {
            return None;
        }
        let s2n = self.p.expr(s1n.b());
        if s2n.tag() != TAG_LAM {
            return None;
        }
        let mut cur = s2n.b();
        let mut k = 0u64;
        while k < 8 {
            let cn = self.p.expr(cur);
            if cn.tag() != TAG_APP {
                break;
            }
            let fn_n = self.p.expr(cn.a());
            if fn_n.tag() != TAG_BVAR || fn_n.b() != 1 {
                return None;
            }
            k += 1;
            cur = cn.b();
        }
        let end_n = self.p.expr(cur);
        if k < 2 || end_n.tag() != TAG_BVAR || end_n.b() != 0 {
            return None;
        }

        // Compute scaling multiplier `mult = k^n` (enforcing `MAX_BITS` cleanly).
        let compute_mult = |this: &mut Self| -> Option<T> {
            let n_t = this.num(n)?;
            if k == 2 {
                this.eval_nat_op(NatOp::Shl, NUM_TAG | 1, n_t)
            } else {
                let k_t = this.num(k)?;
                this.eval_nat_op(NatOp::Pow, k_t, n_t)
            }
        };

        // Base case 0: `minor_zero` was already folded in-place to `Cell::NatTrans(d)`.
        if let Cell::NatTrans(d) = self.s.cells[minor_zero as usize] {
            let mult = compute_mult(self)?;
            let delta = self.eval_nat_op(NatOp::Mul, d, mult)?;
            let nt = self.alloc(Cell::NatTrans(delta))?;
            self.s.args.truncate(truncate_to);
            return Some(Control::Atom(nt));
        }

        let Cell::Lam(z_body, z_env) = self.s.cells[minor_zero as usize] else {
            return None;
        };
        let znode = self.p.expr(z_body);
        if znode.tag() != TAG_APP {
            return None;
        }
        let zfn = self.p.expr(znode.a());
        let zarg = self.p.expr(znode.b());

        // Base case A: `λ a => Nat.succ a` (`d = 1`, total delta = `k^n`).
        if zfn.tag() == TAG_CONST
            && zfn.a() == self.prim.succ
            && self.prim.succ != 0
            && zarg.tag() == TAG_BVAR
            && zarg.b() == 0
        {
            let mult = compute_mult(self)?;
            let nt = self.alloc(Cell::NatTrans(mult))?;
            self.s.args.truncate(truncate_to);
            return Some(Control::Atom(nt));
        }

        // Base case B: `λ a => bin_fn a d` or `λ a => bin_fn d a` (`bin_fn` certified `Nat.add`).
        if zfn.tag() != TAG_APP {
            return None;
        }
        let bin_fn = zfn.a();
        let lhs_e = zfn.b();
        let rhs_e = znode.b();
        let lhs_n = self.p.expr(lhs_e);
        let lhs_is_b0 = lhs_n.tag() == TAG_BVAR && lhs_n.b() == 0;
        let rhs_is_b0 = zarg.tag() == TAG_BVAR && zarg.b() == 0;
        let d_e = if lhs_is_b0 && (self.p.uses(rhs_e) & 1) == 0 {
            rhs_e
        } else if rhs_is_b0 && (self.p.uses(lhs_e) & 1) == 0 {
            lhs_e
        } else {
            return None;
        };
        if (self.p.uses(bin_fn) & (BVAR_MASK | HIGH_USE | OPEN_LEVELS)) != 0 {
            return None;
        }
        let bn = self.p.expr(bin_fn);
        let is_add = if bn.tag() == TAG_CONST && self.prim.nat_op(bn.a()) == Some(NatOp::Add) {
            self.p
                .by_name
                .get(bn.a() as usize)
                .is_some_and(|&ix| ix < self.limit)
        } else if matches!(bn.tag(), TAG_APP | TAG_CONST) {
            self.lookup_binary(bin_fn) == Some(NatOp::Add)
        } else {
            false
        };
        if !is_add {
            return None;
        }
        let mult = compute_mult(self)?;
        let d_uses = self.p.uses(d_e) & (BVAR_MASK | HIGH_USE);
        if d_uses == 0 {
            self.s.args.truncate(truncate_to);
            self.push_frame(Need::NatTransScale(mult));
            return Some(Control::Code(d_e, 0));
        }
        let dn = self.p.expr(d_e);
        if dn.tag() == TAG_BVAR && dn.b() >= 1 {
            let dt = self.deref(self.lookup_env_slot(z_env, dn.b() - 1)?);
            if self.is_nat_whnf(dt) {
                let delta = self.eval_nat_op(NatOp::Mul, dt, mult)?;
                let nt = self.alloc(Cell::NatTrans(delta))?;
                self.s.args.truncate(truncate_to);
                return Some(Control::Atom(nt));
            }
            self.s.args.truncate(truncate_to);
            self.push_frame(Need::NatTransScale(mult));
            return Some(Control::Atom(dt));
        }
        let shifted_env = self.alloc(Cell::Slot(0, z_env))?;
        self.s.args.truncate(truncate_to);
        self.push_frame(Need::NatTransScale(mult));
        Some(Control::Code(d_e, shifted_env))
    }

    #[inline(always)]
    pub(super) fn finish_cap_probe(&mut self) {
        if self.cap_probes >= self.cap_window {
            // Require >= 3.125% hit rate (`hits * 32 >= probes`) to remain active.
            if self.cap_hits.saturating_mul(32) < self.cap_probes {
                self.s.captured.clear();
                self.cap_cooldown = self.cap_backoff;
                self.cap_backoff = self.cap_backoff.saturating_mul(2).min(CAP_MAX_BACKOFF);
                self.cap_window = CAP_REPROBE_WINDOW;
            } else {
                self.cap_backoff = CAP_INITIAL_BACKOFF;
                self.cap_window = CAP_PROBE_WINDOW;
            }
            self.cap_probes = 0;
            self.cap_hits = 0;
        }
    }

    /// Out-of-line single-free-variable call-by-need thunk lookup/insertion with adaptive
    /// hit-rate gating so `drive()` stays L1 I-Cache tight and low-hit streaming workloads
    /// (e.g. BFS queues or scalar numeric loops) automatically gate off caching after a brief probe window.
    #[inline(never)]
    pub(super) fn make_captured_thunk(&mut self, e: E, env: T, uses: u32) -> Option<T> {
        self.cap_probes += 1;
        let mut idx = uses.trailing_zeros();
        let mut cur = env;
        while idx > 0 {
            if cur == 0 || (cur & KIND) != 0 {
                self.finish_cap_probe();
                return self.alloc(Cell::Thunk(e, env));
            }
            let Cell::Slot(_, prev) = self.s.cells[cur as usize] else {
                self.finish_cap_probe();
                return self.alloc(Cell::Thunk(e, env));
            };
            cur = prev;
            idx -= 1;
        }
        if cur == 0 || (cur & KIND) != 0 {
            self.finish_cap_probe();
            return self.alloc(Cell::Thunk(e, env));
        }
        let Cell::Slot(val, _) = self.s.cells[cur as usize] else {
            self.finish_cap_probe();
            return self.alloc(Cell::Thunk(e, env));
        };
        let key = self.deref(val);
        if key == 0
            || (key & KIND) != 0
            || !matches!(
                self.s.cells[key as usize],
                Cell::Data1(..)
                    | Cell::Data2(..)
                    | Cell::Data(..)
                    | Cell::ListSnoc(..)
                    | Cell::Quot(..)
                    | Cell::Lam(..)
                    | Cell::NatTrans(_)
                    | Cell::Big(..)
                    | Cell::Wide(..)
                    | Cell::Bytes(_)
            )
        {
            self.finish_cap_probe();
            return self.alloc(Cell::Thunk(e, env));
        }

        if let Some(&cached) = self.s.captured.get(&(e, key)) {
            self.cap_hits += 1;
            if self.cap_probes >= self.cap_window {
                self.cap_probes = 0;
                self.cap_hits = 0;
                self.cap_backoff = CAP_INITIAL_BACKOFF;
                self.cap_window = CAP_PROBE_WINDOW;
            }
            return Some(cached);
        }

        let t = self.alloc(Cell::Thunk(e, env))?;
        if self.s.captured.len() < MAX_CAPTURED_CACHE {
            self.s.captured.insert((e, key), t);
        }
        self.finish_cap_probe();
        Some(t)
    }
}
