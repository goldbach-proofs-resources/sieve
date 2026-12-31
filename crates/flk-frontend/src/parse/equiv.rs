//! Structural comparison of declarations in two independently interned global arenas.
use crate::{
    arena::{intern::GlobalArena, names::NameRef},
    types::*,
};
use num_traits::ToPrimitive;
use rustc_hash::{FxHashMap, FxHashSet};
use std::fmt;

/// Compare hierarchical name components without using dotted display strings.
pub fn name_equiv(a: &GlobalArena, mut na: NameId, b: &GlobalArena, mut nb: NameId) -> bool {
    let same_arena = std::ptr::eq(a, b);
    loop {
        if same_arena && na == nb {
            return true;
        }
        match (a.get_name(na), b.get_name(nb)) {
            (NameRef::Anonymous, NameRef::Anonymous) => return true,
            (NameRef::Num { parent: x, n }, NameRef::Num { parent: y, n: m }) if n == m => {
                na = x;
                nb = y
            }
            (NameRef::Str { parent: x, s }, NameRef::Str { parent: y, s: t }) if s == t => {
                na = x;
                nb = y
            }
            _ => return false,
        }
    }
}
struct Comparison<'a> {
    a: &'a GlobalArena,
    b: &'a GlobalArena,
    levels: FxHashSet<(LevelId, LevelId)>,
    exprs: FxHashSet<(ExprId, ExprId)>,
}
impl<'a> Comparison<'a> {
    fn new(a: &'a GlobalArena, b: &'a GlobalArena) -> Self {
        Self {
            a,
            b,
            levels: Default::default(),
            exprs: Default::default(),
        }
    }
    // Only successful postorder visits enter the persistent caches.
    fn level(&mut self, l: LevelId, r: LevelId) -> bool {
        let same_arena = std::ptr::eq(self.a, self.b);
        let mut stack = vec![(l, r, false)];
        while let Some((x, y, finish)) = stack.pop() {
            if same_arena && x == y {
                continue;
            }
            if finish {
                self.levels.insert((x, y));
                continue;
            }
            if self.levels.contains(&(x, y)) {
                continue;
            }
            stack.push((x, y, true));
            match (self.a.get_level(x), self.b.get_level(y)) {
                (LevelNode::Zero, LevelNode::Zero) => {}
                (LevelNode::Param(n), LevelNode::Param(m)) if name_equiv(self.a, n, self.b, m) => {}
                (LevelNode::Succ(u), LevelNode::Succ(v)) => stack.push((u, v, false)),
                (LevelNode::Max(u, v), LevelNode::Max(i, j))
                | (LevelNode::IMax(u, v), LevelNode::IMax(i, j)) => {
                    stack.extend([(v, j, false), (u, i, false)])
                }
                _ => return false,
            }
        }
        true
    }
    fn expr(&mut self, l: ExprId, r: ExprId) -> Result<(), String> {
        let same_arena = std::ptr::eq(self.a, self.b);
        let mut stack = vec![(l, r, false)];
        while let Some((x, y, finish)) = stack.pop() {
            if same_arena && x == y {
                continue;
            }
            if finish {
                self.exprs.insert((x, y));
                continue;
            }
            if self.exprs.contains(&(x, y)) {
                continue;
            }
            let (p, q) = (self.a.get_expr(x), self.b.get_expr(y));
            let diff = |reason: &str| {
                format!(
                    "{reason} at lhs {x:?} ({:?}), rhs {y:?} ({:?})",
                    p.tag, q.tag
                )
            };
            stack.push((x, y, true));
            if p.tag == ExprTag::MData {
                stack.push((ExprId(p.a), y, false));
                continue;
            }
            if q.tag == ExprTag::MData {
                stack.push((x, ExprId(q.a), false));
                continue;
            }
            if p.tag != q.tag {
                return Err(diff("different expression tags"));
            }
            let mut child = |a, b| stack.push((ExprId(a), ExprId(b), false));
            match p.tag {
                ExprTag::FVar if p.a != q.a => {
                    return Err(diff("different free-variable identifiers"))
                }
                ExprTag::BVar if p.a != q.a => return Err(diff("different de Bruijn indices")),
                ExprTag::Sort if !self.level(LevelId(p.a), LevelId(q.a)) => {
                    return Err(diff("different sort levels"))
                }
                ExprTag::Const => {
                    if !name_equiv(self.a, NameId(p.a), self.b, NameId(q.a)) {
                        return Err(diff("different constant names"));
                    }
                    let (lv, rv) = (self.a.get_const_levels(x), self.b.get_const_levels(y));
                    if lv.len() != rv.len()
                        || !lv.iter().zip(rv.iter()).all(|(i, j)| self.level(i, j))
                    {
                        return Err(diff("different universe arguments"));
                    }
                }
                ExprTag::App | ExprTag::Lam | ExprTag::ForallE => {
                    child(p.b, q.b);
                    child(p.a, q.a);
                }
                ExprTag::LetE => {
                    if (p.flags ^ q.flags) & expr_flags::NON_DEP_LET != 0 {
                        return Err(diff(&format!(
                            "let nonDep: lhs {}, rhs {}",
                            p.flags & expr_flags::NON_DEP_LET != 0,
                            q.flags & expr_flags::NON_DEP_LET != 0
                        )));
                    }
                    child(p.c, q.c);
                    child(p.b, q.b);
                    child(p.a, q.a);
                }
                ExprTag::Proj => {
                    if p.b != q.b || !name_equiv(self.a, NameId(p.a), self.b, NameId(q.a)) {
                        return Err(diff("different projection name or index"));
                    }
                    child(p.c, q.c);
                }
                ExprTag::LitNat => {
                    let equal = match (self.a.get_lit_bignat(x), self.b.get_lit_bignat(y)) {
                        (Some(n), Some(m)) => n == m,
                        (Some(n), None) => n
                            .to_u64()
                            .is_some_and(|v| Some(v) == self.b.get_lit_nat_u64(y)),
                        (None, Some(m)) => m
                            .to_u64()
                            .is_some_and(|v| Some(v) == self.a.get_lit_nat_u64(x)),
                        (None, None) => self.a.get_lit_nat_u64(x) == self.b.get_lit_nat_u64(y),
                    };
                    if !equal {
                        return Err(diff("different natural literals"));
                    }
                }
                ExprTag::LitStr if self.a.get_lit_str(x) != self.b.get_lit_str(y) => {
                    return Err(diff("different string literals"))
                }
                ExprTag::LitBytes if self.a.get_lit_bytes(x) != self.b.get_lit_bytes(y) => {
                    return Err(diff("different byteArray literals"))
                }
                ExprTag::MData
                | ExprTag::FVar
                | ExprTag::BVar
                | ExprTag::Sort
                | ExprTag::LitStr
                | ExprTag::LitBytes => {}
            }
        }
        Ok(())
    }
}
/// Compare universe syntax structurally, without universe normalization.
pub fn level_equiv_struct(a: &GlobalArena, la: LevelId, b: &GlobalArena, lb: LevelId) -> bool {
    Comparison::new(a, b).level(la, lb)
}
/// Compare arena syntax modulo binder labels, binder info, and metadata.
/// Free variables must carry the same FVarId in both inputs.
pub fn expr_alpha_equiv(a: &GlobalArena, ea: ExprId, b: &GlobalArena, eb: ExprId) -> bool {
    Comparison::new(a, b).expr(ea, eb).is_ok()
}

/// Compare two declarations already interned into the same `GlobalArena` without allocating
/// temporary arenas or name-alignment tables.
#[cfg(feature = "native-io")]
pub(crate) fn compare_decl_in_arena(
    arena: &GlobalArena,
    lhs: &Decl,
    rhs: &Decl,
) -> Result<(), (String, String)> {
    let mut cmp = Comparison::new(arena, arena);
    cmp.name_field("name", lhs.name(), rhs.name())?;
    cmp.decl(lhs, rhs)
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct EquivReport {
    pub matched_decls: usize,
    pub matched_inductive_blocks: usize,
    pub lhs_only: usize,
    pub rhs_only: usize,
}
#[derive(Debug, PartialEq, Eq)]
pub struct EquivMismatch {
    pub declaration: String,
    pub field: String,
    pub detail: String,
}
impl fmt::Display for EquivMismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} / {}: {}", self.declaration, self.field, self.detail)
    }
}
impl std::error::Error for EquivMismatch {}
type FieldResult = Result<(), (String, String)>;
fn same<T: PartialEq + fmt::Debug>(field: &str, l: T, r: T) -> FieldResult {
    if l == r {
        Ok(())
    } else {
        Err((field.to_string(), format!("lhs {l:?}, rhs {r:?}")))
    }
}
fn common(d: &Decl) -> (&'static str, &[NameId], ExprId) {
    match d {
        Decl::Axiom {
            level_params, ty, ..
        } => ("axiom", level_params, *ty),
        Decl::Definition {
            level_params, ty, ..
        } => ("definition", level_params, *ty),
        Decl::Theorem {
            level_params, ty, ..
        } => ("theorem", level_params, *ty),
        Decl::Opaque {
            level_params, ty, ..
        } => ("opaque", level_params, *ty),
        Decl::Quot {
            level_params, ty, ..
        } => ("quot", level_params, *ty),
        Decl::Inductive(v) => ("inductive", &v.level_params, v.ty),
        Decl::Constructor(v) => ("constructor", &v.level_params, v.ty),
        Decl::Recursor(v) => ("recursor", &v.level_params, v.ty),
    }
}
impl Comparison<'_> {
    fn name_field(&self, field: &str, l: NameId, r: NameId) -> FieldResult {
        if name_equiv(self.a, l, self.b, r) {
            Ok(())
        } else {
            Err((
                field.into(),
                format!(
                    "lhs {} ({l:?}), rhs {} ({r:?})",
                    self.a.format_name(l),
                    self.b.format_name(r)
                ),
            ))
        }
    }
    fn names(&self, field: &str, l: &[NameId], r: &[NameId]) -> FieldResult {
        same(field, l.len(), r.len())?;
        for (i, (&x, &y)) in l.iter().zip(r).enumerate() {
            self.name_field(field, x, y)
                .map_err(|(_, d)| (format!("{field}[{i}]"), d))?;
        }
        Ok(())
    }
    fn expr_field(&mut self, field: &str, l: ExprId, r: ExprId) -> FieldResult {
        self.expr(l, r).map_err(|d| (field.into(), d))
    }
    fn decl(&mut self, l: &Decl, r: &Decl) -> FieldResult {
        let (lk, lp, lt) = common(l);
        let (rk, rp, rt) = common(r);
        same("kind", lk, rk)?;
        self.names("level_params", lp, rp)?;
        self.expr_field("type", lt, rt)?;
        match (l, r) {
            (Decl::Axiom { is_unsafe: a, .. }, Decl::Axiom { is_unsafe: b, .. }) => {
                same("is_unsafe", a, b)
            }
            (
                Decl::Definition {
                    val: v,
                    hints: h,
                    safety: s,
                    all,
                    ..
                },
                Decl::Definition {
                    val: w,
                    hints: i,
                    safety: t,
                    all: other,
                    ..
                },
            ) => {
                same("hints", h, i)?;
                same("safety", s, t)?;
                self.names("all", all, other)?;
                self.expr_field("value", *v, *w)
            }
            (
                Decl::Theorem { val: v, all, .. },
                Decl::Theorem {
                    val: w, all: other, ..
                },
            ) => {
                self.names("all", all, other)?;
                self.expr_field("value", *v, *w)
            }
            (
                Decl::Opaque {
                    val: v,
                    is_unsafe: a,
                    all,
                    ..
                },
                Decl::Opaque {
                    val: w,
                    is_unsafe: b,
                    all: other,
                    ..
                },
            ) => {
                same("is_unsafe", a, b)?;
                self.names("all", all, other)?;
                self.expr_field("value", *v, *w)
            }
            (Decl::Quot { kind: a, .. }, Decl::Quot { kind: b, .. }) => same("quot.kind", a, b),
            (Decl::Inductive(a), Decl::Inductive(b)) => {
                same("num_params", a.num_params, b.num_params)?;
                same("num_indices", a.num_indices, b.num_indices)?;
                same("num_nested", a.num_nested, b.num_nested)?;
                self.names("all", &a.all, &b.all)?;
                self.names("ctors", &a.ctors, &b.ctors)?;
                same("is_rec", a.is_rec, b.is_rec)?;
                same("is_unsafe", a.is_unsafe, b.is_unsafe)?;
                same(
                    "ind_v320_flags",
                    self.a.ind_v320_flags(a.name),
                    self.b.ind_v320_flags(b.name),
                )?;
                same("is_reflexive", a.is_reflexive, b.is_reflexive)
            }
            (Decl::Constructor(a), Decl::Constructor(b)) => {
                self.name_field("indep_ind", a.indep_ind, b.indep_ind)?;
                same("cidx", a.cidx, b.cidx)?;
                same("num_params", a.num_params, b.num_params)?;
                same("num_fields", a.num_fields, b.num_fields)?;
                same("is_unsafe", a.is_unsafe, b.is_unsafe)
            }
            (Decl::Recursor(a), Decl::Recursor(b)) => {
                self.names("all", &a.all, &b.all)?;
                same("num_params", a.num_params, b.num_params)?;
                same("num_indices", a.num_indices, b.num_indices)?;
                same("num_motives", a.num_motives, b.num_motives)?;
                same("num_minors", a.num_minors, b.num_minors)?;
                same("is_k", a.k, b.k)?;
                same("is_unsafe", a.is_unsafe, b.is_unsafe)?;
                same("rules.len", a.rules.len(), b.rules.len())?;
                for (i, (x, y)) in a.rules.iter().zip(&b.rules).enumerate() {
                    let mut rule = || -> FieldResult {
                        self.name_field("ctor", x.ctor, y.ctor)?;
                        same("nfields", x.nfields, y.nfields)?;
                        self.expr_field("rhs", x.rhs, y.rhs)
                    };
                    rule().map_err(|(field, d)| (format!("rules[{i}].{field}"), d))?;
                }
                Ok(())
            }
            _ => unreachable!("kind checked above"),
        }
    }
}

// Match interned name edges. Dotted display strings can conflate numeric and
// string components, or a single component containing a dot with a hierarchy.
#[derive(Hash, PartialEq, Eq)]
enum Edge<'a> {
    Str(NameId, &'a str),
    Num(NameId, u64),
}
fn align_names(a: &GlobalArena, b: &GlobalArena) -> Vec<Option<NameId>> {
    let mut edges = FxHashMap::default();
    for (i, n) in b.names.iter().enumerate() {
        let edge = match n {
            NameRef::Anonymous => continue,
            NameRef::Str { parent, s } => Edge::Str(parent, s),
            NameRef::Num { parent, n } => Edge::Num(parent, n),
        };
        edges.insert(edge, NameId(i as u32));
    }
    let mut ids: Vec<Option<NameId>> = Vec::with_capacity(a.names.len());
    for n in &a.names {
        let aligned = match n {
            NameRef::Anonymous => Some(NameId::ANONYMOUS),
            NameRef::Str { parent, s } => {
                ids[parent.0 as usize].and_then(|p| edges.get(&Edge::Str(p, s)).copied())
            }
            NameRef::Num { parent, n } => {
                ids[parent.0 as usize].and_then(|p| edges.get(&Edge::Num(p, n)).copied())
            }
        };
        ids.push(aligned)
    }
    ids
}
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Part {
    Type,
    Ctor,
    Rec,
}
type Owners = Vec<Option<(usize, Part)>>;
fn owners(a: &GlobalArena, side: &str) -> Result<Owners, EquivMismatch> {
    let mut owners = vec![None; a.num_decls()];
    for (block, s) in a.inductive_blocks.iter().enumerate() {
        let invalid = || EquivMismatch {
            declaration: format!("{side} block {block}"),
            field: "block.span".into(),
            detail: format!("{s:?}"),
        };
        if s.types_start >= s.types_end
            || s.types_end != s.ctors_start
            || s.ctors_start > s.ctors_end
            || s.ctors_end != s.recs_start
            || s.recs_start > s.recs_end
            || s.recs_end as usize > a.num_decls()
        {
            return Err(invalid());
        }
        for (range, part) in [
            (s.types_start..s.types_end, Part::Type),
            (s.ctors_start..s.ctors_end, Part::Ctor),
            (s.recs_start..s.recs_end, Part::Rec),
        ] {
            for d in range {
                if owners[d as usize].replace((block, part)).is_some()
                    || !matches!(
                        (part, a.get_decl(DeclId(d))),
                        (Part::Type, Decl::Inductive(_))
                            | (Part::Ctor, Decl::Constructor(_))
                            | (Part::Rec, Decl::Recursor(_))
                    )
                {
                    return Err(invalid());
                }
            }
        }
    }
    Ok(owners)
}
/// Compare shared declarations, returning the first semantic difference in left arena order.
pub fn compare_common_decls(
    lhs: &GlobalArena,
    rhs: &GlobalArena,
) -> Result<EquivReport, EquivMismatch> {
    inspect_common_decls(lhs, rhs, Err)
}

/// Visit each shared declaration, reporting its first differing field. Duplicate
/// declaration names, inconsistent declaration lookups, and invalid spans return errors. Only equal declarations and
/// complete corresponding block member sets contribute to the matched counts.
pub fn inspect_common_decls(
    lhs: &GlobalArena,
    rhs: &GlobalArena,
    mut difference: impl FnMut(EquivMismatch) -> Result<(), EquivMismatch>,
) -> Result<EquivReport, EquivMismatch> {
    let names = align_names(lhs, rhs);
    let (left, right) = (owners(lhs, "lhs")?, owners(rhs, "rhs")?);
    for (side, a) in [("lhs", lhs), ("rhs", rhs)] {
        for (i, d) in a.decls.iter().enumerate() {
            if a.get_decl_id(d.name()) != Some(DeclId(i as u32)) {
                return Err(EquivMismatch {
                    declaration: a.format_name(d.name()),
                    field: "name".into(),
                    detail: format!("{side}: duplicate or unindexed declaration"),
                });
            }
        }
    }
    let partners: Vec<_> = lhs
        .decls
        .iter()
        .map(|d| names[d.name().0 as usize].and_then(|n| rhs.get_decl_id(n)))
        .collect();
    // A block aligns if its members map into one right block, with matching
    // roles and cardinality. The globally unique names establish injectivity.
    let mut report = EquivReport::default();
    let aligned: Vec<_> = lhs
        .inductive_blocks
        .iter()
        .map(|span| {
            let start = span.types_start as usize;
            let Some((r, _)) = partners[start].and_then(|d| right[d.0 as usize]) else {
                return false;
            };
            let other = rhs.inductive_blocks[r];
            let matches = span.recs_end - span.types_start == other.recs_end - other.types_start
                && (start..span.recs_end as usize).all(|i| {
                    let role = left[i].expect("validated span").1;
                    partners[i].and_then(|d| right[d.0 as usize]) == Some((r, role))
                });
            report.matched_inductive_blocks += usize::from(matches);
            matches
        })
        .collect();
    let mut cmp = Comparison::new(lhs, rhs);
    let mut common = 0;
    for (i, partner) in partners.into_iter().enumerate() {
        let Some(rid) = partner else {
            report.lhs_only += 1;
            continue;
        };
        common += 1;
        let l = &lhs.decls[i];
        let rb = right[rid.0 as usize];
        let fields = cmp.decl(l, rhs.get_decl(rid));
        let block_matches = left[i].map_or(rb.is_none(), |(x, _)| aligned[x]);
        let error = match fields {
            Err(d) => Some(d),
            Ok(()) if !block_matches => Some((
                "block.members".into(),
                format!("lhs {:?}, rhs {rb:?}", left[i]),
            )),
            Ok(()) => None,
        };
        if let Some((field, detail)) = error {
            difference(EquivMismatch {
                declaration: lhs.format_name(l.name()),
                field,
                detail,
            })?
        } else {
            report.matched_decls += 1
        }
    }
    report.rhs_only = rhs.num_decls() - common;
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn free_variables_compare_by_identifier_under_metadata() {
        let mut a = GlobalArena::new();
        let mut b = GlobalArena::new();
        b.intern_bvar(3);
        let x = a.intern_fvar(FVarId(6));
        let y = b.intern_fvar(FVarId(6));
        let z = b.intern_fvar(FVarId(7));
        let wrapped = b.intern_mdata(y);
        assert!(expr_alpha_equiv(&a, x, &b, wrapped));
        assert!(!expr_alpha_equiv(&a, x, &b, z));
    }

    #[test]
    fn let_dependency_and_literal_payloads_are_semantic() {
        let mut a = GlobalArena::new();
        let mut b = GlobalArena::new();
        let x = a.intern_str("λ");
        let y = b.intern_str("λ");
        let z = b.intern_str("β");
        assert!(expr_alpha_equiv(&a, x, &b, y));
        assert!(!expr_alpha_equiv(&a, x, &b, z));
        let l = a.intern_let(NameId::ANONYMOUS, x, x, x, false);
        let r = b.intern_let(NameId::ANONYMOUS, y, y, y, true);
        assert!(!expr_alpha_equiv(&a, l, &b, r));
    }
}
