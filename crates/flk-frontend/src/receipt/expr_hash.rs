//! Canonical MData/binder-invariant expression and declaration type hashing.
use crate::arena::intern::GlobalArena;
use crate::arena::names::NameRef;
use crate::sha256::{bytes_to_hex, sha256_bytes, Sha256};
use crate::types::{Decl, ExprId, ExprTag, LevelId, LevelNode, NameId};
use rustc_hash::FxHashMap;

// =============================================================================
// Canonical Expression & Declaration Type Hashing (iterative, MData/binder-invariant)
// =============================================================================

pub struct CanonicalExprHasher {
    name_cache: Vec<Option<[u8; 32]>>,
    global_level_cache: FxHashMap<LevelId, [u8; 32]>,
    local_level_cache: FxHashMap<LevelId, [u8; 32]>,
    global_expr_cache: FxHashMap<ExprId, [u8; 32]>,
    local_expr_cache: FxHashMap<ExprId, [u8; 32]>,
}

impl Default for CanonicalExprHasher {
    fn default() -> Self {
        Self::new()
    }
}

impl CanonicalExprHasher {
    pub fn new() -> Self {
        Self {
            name_cache: Vec::new(),
            global_level_cache: FxHashMap::default(),
            local_level_cache: FxHashMap::default(),
            global_expr_cache: FxHashMap::default(),
            local_expr_cache: FxHashMap::default(),
        }
    }

    pub fn decl_type_sha256(&mut self, arena: &GlobalArena, decl: &Decl) -> String {
        let (level_params, ty): (&[NameId], ExprId) = match decl {
            Decl::Axiom {
                level_params, ty, ..
            }
            | Decl::Definition {
                level_params, ty, ..
            }
            | Decl::Theorem {
                level_params, ty, ..
            }
            | Decl::Opaque {
                level_params, ty, ..
            }
            | Decl::Quot {
                level_params, ty, ..
            } => (level_params.as_ref(), *ty),
            Decl::Inductive(info) => (info.level_params.as_ref(), info.ty),
            Decl::Constructor(info) => (info.level_params.as_ref(), info.ty),
            Decl::Recursor(info) => (info.level_params.as_ref(), info.ty),
        };
        self.local_level_cache.clear();
        self.local_expr_cache.clear();
        let ty_digest = self.hash_expr(arena, ty, level_params);
        let mut h = Sha256::new();
        h.update(b"FLK_DECL_TYPE_V1");
        h.update(&(level_params.len() as u64).to_le_bytes());
        h.update(&ty_digest);
        bytes_to_hex(&h.finalize())
    }

    fn hash_name(&mut self, arena: &GlobalArena, nid: NameId) -> [u8; 32] {
        if self.name_cache.len() < arena.names.len() {
            self.name_cache.resize(arena.names.len(), None);
        }
        if let Some(Some(hit)) = self.name_cache.get(nid.0 as usize) {
            return *hit;
        }
        enum NameFrame {
            Visit(NameId),
            Finish(NameId),
        }
        let mut stack = vec![NameFrame::Visit(nid)];
        let max_steps = arena.names.len().saturating_mul(4).saturating_add(16);
        let mut steps = 0usize;
        while let Some(frame) = stack.pop() {
            steps += 1;
            if steps > max_steps {
                break;
            }
            match frame {
                NameFrame::Visit(cur) => {
                    let idx = cur.0 as usize;
                    if idx >= arena.names.len() {
                        continue;
                    }
                    if self.name_cache[idx].is_some() {
                        continue;
                    }
                    match arena.names.get(cur) {
                        Some(NameRef::Anonymous) | None => {
                            self.name_cache[idx] = Some(sha256_bytes(b"FLK_NAME_ANON"));
                        }
                        Some(NameRef::Str { parent, .. }) | Some(NameRef::Num { parent, .. }) => {
                            stack.push(NameFrame::Finish(cur));
                            stack.push(NameFrame::Visit(parent));
                        }
                    }
                }
                NameFrame::Finish(cur) => {
                    let idx = cur.0 as usize;
                    if idx >= arena.names.len() || self.name_cache[idx].is_some() {
                        continue;
                    }
                    let digest = match arena.names.get(cur) {
                        Some(NameRef::Anonymous) | None => sha256_bytes(b"FLK_NAME_ANON"),
                        Some(NameRef::Str { parent, s }) => {
                            let p_dig = self
                                .name_cache
                                .get(parent.0 as usize)
                                .and_then(|x| *x)
                                .unwrap_or_else(|| sha256_bytes(b"FLK_NAME_INVALID"));
                            let mut h = Sha256::new();
                            h.update(b"FLK_NAME_STR");
                            h.update(&p_dig);
                            h.update(&(s.len() as u64).to_le_bytes());
                            h.update(s.as_bytes());
                            h.finalize()
                        }
                        Some(NameRef::Num { parent, n }) => {
                            let p_dig = self
                                .name_cache
                                .get(parent.0 as usize)
                                .and_then(|x| *x)
                                .unwrap_or_else(|| sha256_bytes(b"FLK_NAME_INVALID"));
                            let mut h = Sha256::new();
                            h.update(b"FLK_NAME_NUM");
                            h.update(&p_dig);
                            h.update(&n.to_le_bytes());
                            h.finalize()
                        }
                    };
                    self.name_cache[idx] = Some(digest);
                }
            }
        }
        self.name_cache
            .get(nid.0 as usize)
            .and_then(|x| *x)
            .unwrap_or_else(|| sha256_bytes(b"FLK_NAME_INVALID"))
    }

    fn level_lookup(&self, arena: &GlobalArena, lid: LevelId) -> Option<[u8; 32]> {
        let idx = lid.0 as usize;
        if idx >= arena.levels.len() {
            return Some(sha256_bytes(b"FLK_LVL_INVALID"));
        }
        if arena.level_has_param(lid) {
            self.local_level_cache.get(&lid).copied()
        } else {
            self.global_level_cache.get(&lid).copied()
        }
    }

    fn level_store(&mut self, arena: &GlobalArena, lid: LevelId, digest: [u8; 32]) {
        if (lid.0 as usize) >= arena.levels.len() {
            return;
        }
        if arena.level_has_param(lid) {
            self.local_level_cache.insert(lid, digest);
        } else {
            self.global_level_cache.insert(lid, digest);
        }
    }

    fn hash_level(
        &mut self,
        arena: &GlobalArena,
        lid: LevelId,
        level_params: &[NameId],
    ) -> [u8; 32] {
        if let Some(hit) = self.level_lookup(arena, lid) {
            return hit;
        }
        enum LvlFrame {
            Visit(LevelId),
            Finish(LevelId),
        }
        let mut stack = vec![LvlFrame::Visit(lid)];
        let max_steps = arena.levels.len().saturating_mul(4).saturating_add(16);
        let mut steps = 0usize;
        while let Some(frame) = stack.pop() {
            steps += 1;
            if steps > max_steps {
                break;
            }
            match frame {
                LvlFrame::Visit(cur) => {
                    if self.level_lookup(arena, cur).is_some() {
                        continue;
                    }
                    match arena.get_level(cur) {
                        LevelNode::Zero => {
                            self.level_store(arena, cur, sha256_bytes(b"FLK_LVL_ZERO"));
                        }
                        LevelNode::Param(p) => {
                            let mut h = Sha256::new();
                            if let Some(pos) = level_params.iter().position(|&lp| lp == p) {
                                h.update(b"FLK_LVL_PARAM_IDX");
                                h.update(&(pos as u64).to_le_bytes());
                            } else {
                                let p_dig = self.hash_name(arena, p);
                                h.update(b"FLK_LVL_PARAM_NAME");
                                h.update(&p_dig);
                            }
                            self.level_store(arena, cur, h.finalize());
                        }
                        LevelNode::Succ(inner) => {
                            stack.push(LvlFrame::Finish(cur));
                            stack.push(LvlFrame::Visit(inner));
                        }
                        LevelNode::Max(a, b) | LevelNode::IMax(a, b) => {
                            stack.push(LvlFrame::Finish(cur));
                            stack.push(LvlFrame::Visit(b));
                            stack.push(LvlFrame::Visit(a));
                        }
                    }
                }
                LvlFrame::Finish(cur) => {
                    if self.level_lookup(arena, cur).is_some() {
                        continue;
                    }
                    let digest = match arena.get_level(cur) {
                        LevelNode::Succ(inner) => {
                            let d = self
                                .level_lookup(arena, inner)
                                .unwrap_or_else(|| sha256_bytes(b"FLK_LVL_INVALID"));
                            let mut h = Sha256::new();
                            h.update(b"FLK_LVL_SUCC");
                            h.update(&d);
                            h.finalize()
                        }
                        LevelNode::Max(a, b) => {
                            let da = self
                                .level_lookup(arena, a)
                                .unwrap_or_else(|| sha256_bytes(b"FLK_LVL_INVALID"));
                            let db = self
                                .level_lookup(arena, b)
                                .unwrap_or_else(|| sha256_bytes(b"FLK_LVL_INVALID"));
                            let mut h = Sha256::new();
                            h.update(b"FLK_LVL_MAX");
                            h.update(&da);
                            h.update(&db);
                            h.finalize()
                        }
                        LevelNode::IMax(a, b) => {
                            let da = self
                                .level_lookup(arena, a)
                                .unwrap_or_else(|| sha256_bytes(b"FLK_LVL_INVALID"));
                            let db = self
                                .level_lookup(arena, b)
                                .unwrap_or_else(|| sha256_bytes(b"FLK_LVL_INVALID"));
                            let mut h = Sha256::new();
                            h.update(b"FLK_LVL_IMAX");
                            h.update(&da);
                            h.update(&db);
                            h.finalize()
                        }
                        LevelNode::Zero | LevelNode::Param(_) => unreachable!(),
                    };
                    self.level_store(arena, cur, digest);
                }
            }
        }
        self.level_lookup(arena, lid)
            .unwrap_or_else(|| sha256_bytes(b"FLK_LVL_INVALID"))
    }

    fn strip_mdata_bounded(arena: &GlobalArena, mut eid: ExprId) -> Option<ExprId> {
        let limit = arena.expr_packed.len().min(4096) + 1;
        for _ in 0..limit {
            let idx = eid.0 as usize;
            if idx >= arena.expr_packed.len() {
                return None;
            }
            let hot = arena.get_expr(eid);
            if hot.tag == ExprTag::MData {
                eid = ExprId(hot.a);
            } else {
                return Some(eid);
            }
        }
        None
    }

    fn expr_lookup(&self, arena: &GlobalArena, eid: ExprId) -> Option<[u8; 32]> {
        if (eid.0 as usize) >= arena.expr_packed.len() {
            return Some(sha256_bytes(b"FLK_EXPR_INVALID"));
        }
        if arena.expr_has_level_param(eid) {
            self.local_expr_cache.get(&eid).copied()
        } else {
            self.global_expr_cache.get(&eid).copied()
        }
    }

    fn expr_store(&mut self, arena: &GlobalArena, eid: ExprId, digest: [u8; 32]) {
        if (eid.0 as usize) >= arena.expr_packed.len() {
            return;
        }
        if arena.expr_has_level_param(eid) {
            self.local_expr_cache.insert(eid, digest);
        } else {
            self.global_expr_cache.insert(eid, digest);
        }
    }

    fn hash_expr(&mut self, arena: &GlobalArena, eid: ExprId, level_params: &[NameId]) -> [u8; 32] {
        let Some(root) = Self::strip_mdata_bounded(arena, eid) else {
            return sha256_bytes(b"FLK_EXPR_INVALID");
        };
        if let Some(hit) = self.expr_lookup(arena, root) {
            return hit;
        }
        enum ExprFrame {
            Visit(ExprId),
            Finish(ExprId),
        }
        let mut stack = vec![ExprFrame::Visit(root)];
        let max_steps = arena.expr_packed.len().saturating_mul(6).saturating_add(64);
        let mut steps = 0usize;
        while let Some(frame) = stack.pop() {
            steps += 1;
            if steps > max_steps {
                break;
            }
            match frame {
                ExprFrame::Visit(raw) => {
                    let Some(cur) = Self::strip_mdata_bounded(arena, raw) else {
                        continue;
                    };
                    if self.expr_lookup(arena, cur).is_some() {
                        continue;
                    }
                    let hot = arena.get_expr(cur);
                    match hot.tag {
                        ExprTag::BVar => {
                            let mut h = Sha256::new();
                            h.update(b"FLK_EXPR_BVAR");
                            h.update(&hot.a.to_le_bytes());
                            self.expr_store(arena, cur, h.finalize());
                        }
                        ExprTag::Sort => {
                            let ldig = self.hash_level(arena, LevelId(hot.a), level_params);
                            let mut h = Sha256::new();
                            h.update(b"FLK_EXPR_SORT");
                            h.update(&ldig);
                            self.expr_store(arena, cur, h.finalize());
                        }
                        ExprTag::Const => {
                            let ndig = self.hash_name(arena, NameId(hot.a));
                            let levels = arena.get_const_levels(cur);
                            let mut h = Sha256::new();
                            h.update(b"FLK_EXPR_CONST");
                            h.update(&ndig);
                            h.update(&(levels.len() as u64).to_le_bytes());
                            for &lvl in levels.iter() {
                                let ldig = self.hash_level(arena, lvl, level_params);
                                h.update(&ldig);
                            }
                            self.expr_store(arena, cur, h.finalize());
                        }
                        ExprTag::LitNat => {
                            let mut h = Sha256::new();
                            h.update(b"FLK_EXPR_LIT_NAT");
                            if let Some(u) = arena.get_lit_nat_u64(cur) {
                                h.update(&[0u8]);
                                h.update(&u.to_le_bytes());
                            } else if let Some(big) = arena.get_lit_bignat(cur) {
                                let le = big.to_bytes_le();
                                h.update(&[1u8]);
                                h.update(&(le.len() as u64).to_le_bytes());
                                h.update(&le);
                            } else {
                                h.update(&[2u8]);
                            }
                            self.expr_store(arena, cur, h.finalize());
                        }
                        ExprTag::LitStr => {
                            let s = arena.get_lit_str(cur);
                            let mut h = Sha256::new();
                            h.update(b"FLK_EXPR_LIT_STR");
                            h.update(&(s.len() as u64).to_le_bytes());
                            h.update(s.as_bytes());
                            self.expr_store(arena, cur, h.finalize());
                        }
                        ExprTag::LitBytes => {
                            let b = arena.get_lit_bytes(cur);
                            let mut h = Sha256::new();
                            h.update(b"FLK_EXPR_LIT_BYTES");
                            h.update(&(b.len() as u64).to_le_bytes());
                            h.update(b);
                            self.expr_store(arena, cur, h.finalize());
                        }
                        ExprTag::FVar => {
                            let mut h = Sha256::new();
                            h.update(b"FLK_EXPR_FVAR");
                            h.update(&hot.a.to_le_bytes());
                            self.expr_store(arena, cur, h.finalize());
                        }
                        ExprTag::App | ExprTag::Lam | ExprTag::ForallE => {
                            stack.push(ExprFrame::Finish(cur));
                            stack.push(ExprFrame::Visit(ExprId(hot.b)));
                            stack.push(ExprFrame::Visit(ExprId(hot.a)));
                        }
                        ExprTag::LetE => {
                            stack.push(ExprFrame::Finish(cur));
                            stack.push(ExprFrame::Visit(ExprId(hot.c)));
                            stack.push(ExprFrame::Visit(ExprId(hot.b)));
                            stack.push(ExprFrame::Visit(ExprId(hot.a)));
                        }
                        ExprTag::Proj => {
                            stack.push(ExprFrame::Finish(cur));
                            stack.push(ExprFrame::Visit(ExprId(hot.c)));
                        }
                        ExprTag::MData => {
                            unreachable!("strip_mdata_bounded already stripped MData");
                        }
                    }
                }
                ExprFrame::Finish(cur) => {
                    if self.expr_lookup(arena, cur).is_some() {
                        continue;
                    }
                    let hot = arena.get_expr(cur);
                    let lookup_child = |this: &Self, child: ExprId| -> [u8; 32] {
                        Self::strip_mdata_bounded(arena, child)
                            .and_then(|c| this.expr_lookup(arena, c))
                            .unwrap_or_else(|| sha256_bytes(b"FLK_EXPR_INVALID"))
                    };
                    let digest = match hot.tag {
                        ExprTag::App => {
                            let df = lookup_child(self, ExprId(hot.a));
                            let da = lookup_child(self, ExprId(hot.b));
                            let mut h = Sha256::new();
                            h.update(b"FLK_EXPR_APP");
                            h.update(&df);
                            h.update(&da);
                            h.finalize()
                        }
                        ExprTag::Lam => {
                            let dd = lookup_child(self, ExprId(hot.a));
                            let db = lookup_child(self, ExprId(hot.b));
                            let mut h = Sha256::new();
                            h.update(b"FLK_EXPR_LAM");
                            h.update(&dd);
                            h.update(&db);
                            h.finalize()
                        }
                        ExprTag::ForallE => {
                            let dd = lookup_child(self, ExprId(hot.a));
                            let db = lookup_child(self, ExprId(hot.b));
                            let mut h = Sha256::new();
                            h.update(b"FLK_EXPR_FORALL");
                            h.update(&dd);
                            h.update(&db);
                            h.finalize()
                        }
                        ExprTag::LetE => {
                            let dt = lookup_child(self, ExprId(hot.a));
                            let dv = lookup_child(self, ExprId(hot.b));
                            let db = lookup_child(self, ExprId(hot.c));
                            let mut h = Sha256::new();
                            h.update(b"FLK_EXPR_LET");
                            h.update(&dt);
                            h.update(&dv);
                            h.update(&db);
                            h.finalize()
                        }
                        ExprTag::Proj => {
                            let ndig = self.hash_name(arena, NameId(hot.a));
                            let ds = lookup_child(self, ExprId(hot.c));
                            let mut h = Sha256::new();
                            h.update(b"FLK_EXPR_PROJ");
                            h.update(&ndig);
                            h.update(&hot.b.to_le_bytes());
                            h.update(&ds);
                            h.finalize()
                        }
                        ExprTag::BVar
                        | ExprTag::Sort
                        | ExprTag::Const
                        | ExprTag::LitNat
                        | ExprTag::LitStr
                        | ExprTag::LitBytes
                        | ExprTag::FVar
                        | ExprTag::MData => unreachable!(),
                    };
                    self.expr_store(arena, cur, digest);
                }
            }
        }
        self.expr_lookup(arena, root)
            .unwrap_or_else(|| sha256_bytes(b"FLK_EXPR_INVALID"))
    }
}
