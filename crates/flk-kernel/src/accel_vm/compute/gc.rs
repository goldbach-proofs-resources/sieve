use rustc_hash::FxHashMap as Map;

use super::bignat_slab::BigNatSlab;
use super::machine::refined_mask;
use super::state::*;
use crate::source::{ProgramView, E};

struct GcState<'a> {
    old_cells: &'a mut [Cell],
    old_packed: &'a [T],
    old_bigs: &'a BigNatSlab,
    new_cells: Vec<Cell>,
    new_packed: Vec<T>,
    new_bigs: BigNatSlab,
    new_big_bytes: usize,
}

impl GcState<'_> {
    #[inline]
    fn evacuate(&mut self, mut cur: T) -> Option<T> {
        while (cur & KIND) == 0 && cur != 0 {
            if let Cell::Alias(next) = self.old_cells[cur as usize] {
                cur = next;
            } else {
                break;
            }
        }
        if cur == 0 || (cur & KIND) != 0 {
            return Some(cur);
        }
        if let Cell::Moved(dst) = self.old_cells[cur as usize] {
            return Some(dst);
        }
        let dst = u32::try_from(self.new_cells.len()).ok()?;
        if dst > ID_MASK {
            return None;
        }
        let cell = self.old_cells[cur as usize];
        let copied = match cell {
            Cell::Data(name, fields) => {
                let f = Fields::append(&mut self.new_packed, fields.slice(self.old_packed))?;
                Cell::Data(name, f)
            }
            Cell::Big(i) => {
                let (ni, bytes) = self.new_bigs.copy_from(self.old_bigs, i)?;
                self.new_big_bytes += bytes;
                Cell::Big(ni)
            }
            Cell::Thunk(..)
            | Cell::Lam(..)
            | Cell::App(..)
            | Cell::Proj(..)
            | Cell::Data1(..)
            | Cell::Data2(..)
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
            | Cell::Empty => cell,
        };
        self.old_cells[cur as usize] = Cell::Moved(dst);
        self.new_cells.push(copied);
        Some(dst)
    }

    /// Evacuate a `Cell::Slot` lexical environment chain, copying ONLY slots whose bits are
    /// set in `mask` and truncating dead tails once `mask == 0`.
    fn copy_env(&mut self, mut env: T, mut mask: u32) -> Option<T> {
        let mut prev = 0u32;
        let mut head = 0u32;
        while mask != 0 && env != 0 {
            if (env & KIND) != 0 {
                return None;
            }
            let (x, p, id) = match self.old_cells[env as usize] {
                Cell::Slot(x, p) => {
                    let id = u32::try_from(self.new_cells.len()).ok()?;
                    if id > ID_MASK {
                        return None;
                    }
                    self.new_cells.push(Cell::Slot(0, 0));
                    (x, p, id)
                }
                Cell::Evacuated(x, p, id) => (x, p, id),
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
            let idx = id & !COPIED_ALL;
            if prev == 0 {
                head = idx;
            } else {
                let Cell::Slot(_, ref mut next_slot) = self.new_cells[prev as usize] else {
                    return None;
                };
                *next_slot = idx;
            }
            if (id & COPIED_ALL) != 0 {
                break;
            }
            self.old_cells[env as usize] = Cell::Evacuated(
                x,
                p,
                if mask == u32::MAX {
                    id | COPIED_ALL
                } else {
                    id
                },
            );
            if (mask & 1) != 0 {
                let nx = self.evacuate(x)?;
                let Cell::Slot(ref mut v, _) = self.new_cells[idx as usize] else {
                    return None;
                };
                *v = nx;
            }
            if mask != u32::MAX {
                mask >>= 1;
            }
            prev = idx;
            env = p;
        }
        Some(head)
    }

    fn scan_from(
        &mut self,
        scan: &mut usize,
        p: &ProgramView<'_>,
        mask_cache: &mut Map<E, u32>,
    ) -> Option<()> {
        while *scan < self.new_cells.len() {
            match self.new_cells[*scan] {
                Cell::Thunk(e, env) => {
                    let mask = refined_mask(p, mask_cache, e, 16);
                    let nenv = self.copy_env(env, mask)?;
                    self.new_cells[*scan] = Cell::Thunk(e, nenv);
                }
                Cell::Lam(e, env) => {
                    let m = refined_mask(p, mask_cache, e, 16);
                    let lm = if m == u32::MAX { u32::MAX } else { m >> 1 };
                    let nenv = self.copy_env(env, lm)?;
                    self.new_cells[*scan] = Cell::Lam(e, nenv);
                }
                Cell::App(f, x) => {
                    let nf = self.evacuate(f)?;
                    let nx = self.evacuate(x)?;
                    self.new_cells[*scan] = Cell::App(nf, nx);
                }
                Cell::Proj(idx, x) => {
                    let nx = self.evacuate(x)?;
                    self.new_cells[*scan] = Cell::Proj(idx, nx);
                }
                Cell::Shifted(k, off) => {
                    let nk = self.evacuate(k)?;
                    self.new_cells[*scan] = Cell::Shifted(nk, off);
                }
                Cell::MaskedShift(k, off, w) => {
                    let nk = self.evacuate(k)?;
                    self.new_cells[*scan] = Cell::MaskedShift(nk, off, w);
                }
                Cell::Inverted(base, w) => {
                    let nb = self.evacuate(base)?;
                    self.new_cells[*scan] = Cell::Inverted(nb, w);
                }
                Cell::NatTrans(delta) => {
                    let nd = self.evacuate(delta)?;
                    self.new_cells[*scan] = Cell::NatTrans(nd);
                }
                Cell::ListSnoc(xs, elem, known_len) => {
                    let nxs = self.evacuate(xs)?;
                    let nelem = self.evacuate(elem)?;
                    self.new_cells[*scan] = Cell::ListSnoc(nxs, nelem, known_len);
                }
                Cell::Data1(name, f0) => {
                    let nf0 = self.evacuate(f0)?;
                    self.new_cells[*scan] = Cell::Data1(name, nf0);
                }
                Cell::Data2(name, f0, f1) => {
                    let nf0 = self.evacuate(f0)?;
                    let nf1 = self.evacuate(f1)?;
                    self.new_cells[*scan] = Cell::Data2(name, nf0, nf1);
                }
                Cell::Data(_, fields) => {
                    let start = fields.start as usize;
                    let end = start + fields.len as usize;
                    for slot_idx in start..end {
                        let old_v = self.new_packed[slot_idx];
                        self.new_packed[slot_idx] = self.evacuate(old_v)?;
                    }
                }
                Cell::Quot(name, inner) => {
                    let ni = self.evacuate(inner)?;
                    self.new_cells[*scan] = Cell::Quot(name, ni);
                }
                Cell::Family(name, arg) => {
                    let narg = self.evacuate(arg)?;
                    self.new_cells[*scan] = Cell::Family(name, narg);
                }
                Cell::TypeConst(_)
                | Cell::Slot(..)
                | Cell::Evacuated(..)
                | Cell::Wide(_)
                | Cell::Big(_)
                | Cell::Bytes(_)
                | Cell::Power(_)
                | Cell::Ones(_)
                | Cell::Alias(_)
                | Cell::Moved(_)
                | Cell::Busy
                | Cell::Empty => {}
            }
            *scan += 1;
        }
        Some(())
    }
}

impl<'a> Machine<'a> {
    /// Copying garbage collector with uses-mask lexical environment trimming:
    /// evacuates only live cells reachable from `ctrl`, `args`, `frames`, `extra_roots`,
    /// `update`, and (on non-bigint GC) `closed`.
    #[cold]
    pub(super) fn gc(&mut self, ctrl: Control) -> Option<Control> {
        if self.is_cancelled() {
            self.cancelled = true;
            return None;
        }
        self.sparse_factors.invalidate();
        self.s.slab_sparse_cache.clear();
        self.s.last_dense_slab_id = u32::MAX;
        self.s.list_walk_cache = [(0, 0, 0); 8];
        self.s.list_len_cache = [(0, 0); 8];
        let big_gc = self.big_bytes >= self.byte_target;
        let mut old_cells = std::mem::take(&mut self.s.cells);
        let old_packed = std::mem::take(&mut self.s.packed);
        let old_bigs = std::mem::take(&mut self.s.bigs);

        let mut new_cells = std::mem::take(&mut self.s.alt_cells);
        new_cells.clear();
        let cell_reserve = self
            .prev_live_cells
            .saturating_mul(2)
            .max(4_096)
            .min(self.threshold);
        if new_cells.capacity() < cell_reserve {
            new_cells.reserve(cell_reserve);
        }
        new_cells.push(Cell::Empty);
        let mut new_packed = std::mem::take(&mut self.s.alt_packed);
        new_packed.clear();
        let packed_cap_max = old_packed.len().max(1_024);
        let packed_reserve = self
            .prev_live_packed
            .saturating_mul(2)
            .max(1_024)
            .min(packed_cap_max);
        if new_packed.capacity() < packed_reserve {
            new_packed.reserve(packed_reserve);
        }
        let mut new_bigs = std::mem::take(&mut self.s.alt_bigs);
        new_bigs.clear();

        let mut gc = GcState {
            old_cells: &mut old_cells,
            old_packed: &old_packed,
            old_bigs: &old_bigs,
            new_cells,
            new_packed,
            new_bigs,
            new_big_bytes: 0,
        };

        let new_ctrl = match ctrl {
            Control::Atom(t) => Control::Atom(gc.evacuate(t)?),
            Control::Code(e, env) => {
                let mask = refined_mask(self.p, &mut self.s.mask_cache, e, 16);
                let nenv = gc.copy_env(env, mask)?;
                Control::Code(e, nenv)
            }
        };
        for a in &mut self.s.args {
            *a = gc.evacuate(*a)?;
        }
        for r in &mut self.s.extra_roots {
            *r = gc.evacuate(*r)?;
        }
        self.update = gc.evacuate(self.update)?;
        for f in &mut self.s.frames {
            f.update = gc.evacuate(f.update)?;
            match &mut f.need {
                Need::Right(_, lhs)
                | Need::FieldLeft(lhs)
                | Need::KRight(lhs)
                | Need::StdlibListLast(lhs)
                | Need::FlattenListSnoc(lhs)
                | Need::NatTransScale(lhs) => {
                    *lhs = gc.evacuate(*lhs)?;
                }
                Need::Update
                | Need::Observe(_)
                | Need::Succ
                | Need::Left(_)
                | Need::Project(_)
                | Need::Rec(_)
                | Need::Quot
                | Need::KLeft
                | Need::TemplateSwitch(_)
                | Need::Answer(_)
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
                | Need::StdlibListSetIdx
                | Need::StdlibListSetWalk(_)
                | Need::StdlibNatLog2
                | Need::ByteArraySize(_)
                | Need::ByteArrayGetArr(_)
                | Need::ByteArrayGetIdx(_) => {}
            }
        }
        for key in &mut self.s.pending_answers {
            for slot in &mut key.objs {
                if *slot != 0 {
                    let pos = *slot & KIND;
                    let nc = gc.evacuate(*slot & ID_MASK)?;
                    *slot = pos | nc;
                }
            }
        }
        if big_gc {
            self.s.closed.clear();
            self.s.captured.clear();
            self.s.share_young.clear();
            self.s.share_aged.clear();
            self.s.answers.clear();
            self.s.val_memo.clear();
        } else {
            for t in self.s.closed.values_mut() {
                *t = gc.evacuate(*t)?;
            }
            if self.s.val_memo.len() <= 8_192 {
                for t in self.s.val_memo.values_mut() {
                    *t = gc.evacuate(*t)?;
                }
            } else {
                self.s.val_memo.clear();
            }
        }

        let mut scan = 1usize;
        gc.scan_from(&mut scan, self.p, &mut self.s.mask_cache)?;

        if !big_gc && !self.s.captured.is_empty() {
            let mut next_cap = std::mem::take(&mut self.s.alt_captured);
            next_cap.clear();
            for ((ce, ck), ct) in self.s.captured.drain() {
                let mut rk = ck;
                while (rk & KIND) == 0 && rk != 0 {
                    if let Cell::Alias(next) = gc.old_cells[rk as usize] {
                        rk = next;
                    } else {
                        break;
                    }
                }
                if rk == 0 || (rk & KIND) != 0 {
                    continue;
                }
                let Cell::Moved(nk) = gc.old_cells[rk as usize] else {
                    continue;
                };
                let nv = gc.evacuate(ct)?;
                next_cap.insert((ce, nk), nv);
            }
            std::mem::swap(&mut self.s.captured, &mut next_cap);
            self.s.alt_captured = next_cap;
            gc.scan_from(&mut scan, self.p, &mut self.s.mask_cache)?;
        }

        // GC `retain_flat` for two-generation `BodySharing` (`aged` and `young`).
        if !big_gc && (!self.s.share_aged.is_empty() || !self.s.share_young.is_empty()) {
            let relocate_share_key = |old_cells: &[Cell], mut k: ShareKey| -> Option<ShareKey> {
                for slot in k.vals.iter_mut().take(k.len as usize) {
                    let mut rk = *slot;
                    while (rk & KIND) == 0 && rk != 0 {
                        if let Cell::Alias(next) = old_cells[rk as usize] {
                            rk = next;
                        } else {
                            break;
                        }
                    }
                    let kind = rk & KIND;
                    if kind == NUM_TAG || kind == DATA0_TAG {
                        *slot = rk;
                    } else if kind == 0 && rk != 0 {
                        let Cell::Moved(nk) = old_cells[rk as usize] else {
                            return None;
                        };
                        *slot = nk;
                    } else {
                        return None;
                    }
                }
                Some(k)
            };
            let is_flat_or_live = |old_cells: &[Cell], mut v: T| -> bool {
                while (v & KIND) == 0 && v != 0 {
                    if let Cell::Alias(next) = old_cells[v as usize] {
                        v = next;
                    } else {
                        break;
                    }
                }
                let kind = v & KIND;
                if kind == NUM_TAG || kind == DATA0_TAG {
                    return true;
                }
                if kind != 0 || v == 0 {
                    return false;
                }
                matches!(
                    old_cells[v as usize],
                    Cell::Moved(_) | Cell::Wide(_) | Cell::Big(_) | Cell::Bytes(_)
                )
            };
            let mut next_share = std::mem::take(&mut self.s.alt_share);
            if !self.s.share_aged.is_empty() {
                next_share.clear();
                for (sk, sv) in self.s.share_aged.drain() {
                    let Some(nk) = relocate_share_key(gc.old_cells, sk) else {
                        continue;
                    };
                    if !is_flat_or_live(gc.old_cells, sv) {
                        continue;
                    }
                    let nv = gc.evacuate(sv)?;
                    next_share.insert(nk, nv);
                }
                std::mem::swap(&mut self.s.share_aged, &mut next_share);
            }
            if !self.s.share_young.is_empty() {
                next_share.clear();
                for (sk, sv) in self.s.share_young.drain() {
                    let Some(nk) = relocate_share_key(gc.old_cells, sk) else {
                        continue;
                    };
                    if !is_flat_or_live(gc.old_cells, sv) {
                        continue;
                    }
                    let nv = gc.evacuate(sv)?;
                    next_share.insert(nk, nv);
                }
                std::mem::swap(&mut self.s.share_young, &mut next_share);
            }
            next_share.clear();
            self.s.alt_share = next_share;
            gc.scan_from(&mut scan, self.p, &mut self.s.mask_cache)?;
        }

        // Weak GC relocation for bounded `Answers` (evict entries whose heap key(s) died).
        if !big_gc && !self.s.answers.is_empty() {
            let mut next_ans = std::mem::take(&mut self.s.alt_answers);
            next_ans.clear();
            'ans: for (mut ak, av) in self.s.answers.drain() {
                for slot in &mut ak.objs {
                    if *slot != 0 {
                        let pos = *slot & KIND;
                        let mut rk = *slot & ID_MASK;
                        while (rk & KIND) == 0 && rk != 0 {
                            if let Cell::Alias(next) = gc.old_cells[rk as usize] {
                                rk = next;
                            } else {
                                break;
                            }
                        }
                        if rk == 0 || (rk & KIND) != 0 {
                            continue 'ans;
                        }
                        let Cell::Moved(nk) = gc.old_cells[rk as usize] else {
                            continue 'ans;
                        };
                        *slot = pos | nk;
                    }
                }
                let nv = gc.evacuate(av)?;
                next_ans.insert(ak, nv);
            }
            std::mem::swap(&mut self.s.answers, &mut next_ans);
            self.s.alt_answers = next_ans;
            gc.scan_from(&mut scan, self.p, &mut self.s.mask_cache)?;
        }

        let live_cells = gc.new_cells.len();
        let live_packed = gc.new_packed.len();
        self.s.cells = gc.new_cells;
        self.s.packed = gc.new_packed;
        self.s.bigs = gc.new_bigs;
        self.big_bytes = gc.new_big_bytes;
        self.prev_live_cells = live_cells;
        self.prev_live_packed = live_packed;

        let max_alt_cells = live_cells.saturating_mul(4).clamp(65_536, 1 << 20);
        old_cells.clear();
        self.s.alt_cells = if old_cells.capacity() <= max_alt_cells {
            old_cells
        } else {
            Vec::new()
        };
        let max_alt_packed = live_packed.saturating_mul(4).clamp(16_384, 512_000);
        let mut old_packed = old_packed;
        old_packed.clear();
        self.s.alt_packed = if old_packed.capacity() <= max_alt_packed {
            old_packed
        } else {
            Vec::new()
        };
        let max_alt_big_limbs = (self.byte_target / 4).clamp(16_384, 16 << 20);
        let mut old_bigs = old_bigs;
        old_bigs.shrink_if_oversized(max_alt_big_limbs, 8_192);
        self.s.alt_bigs = old_bigs;

        if live_cells > MAX_LIVE_CELLS {
            return None;
        }
        let used = live_cells.max(self.s.packed.len());
        let ramped = self.threshold.saturating_mul(2).min(RAMP_CELL_THRESHOLD);
        self.threshold = (used + used.min(MAX_GC_GROWTH_STEP)).max(ramped);
        self.byte_target = (self.big_bytes * 2).max(64 << 20);
        Some(new_ctrl)
    }
}
