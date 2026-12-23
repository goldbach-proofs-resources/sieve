//! Three-tier receipt diff engine (Tier A trust regression, Tier B identity, Tier C info).
use super::{
    json_str_array, CheckPolicy, ReceiptInput, ReceiptTarget, ReceiptV1, VerificationTaint,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

// =============================================================================
// Three-Tier Receipt Diff Engine
// =============================================================================

#[derive(Clone, Eq, PartialEq, Debug, Default)]
pub struct ReceiptDiff {
    pub tier_a: Vec<String>,
    pub tier_b: Vec<String>,
    pub tier_c: Vec<String>,
}

impl ReceiptDiff {
    pub fn has_regressions(&self) -> bool {
        !self.tier_a.is_empty()
    }

    pub fn format_text(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "Receipt Diff: tier_a={} tier_b={} tier_c={}",
            self.tier_a.len(),
            self.tier_b.len(),
            self.tier_c.len()
        );
        for (label, items) in [
            ("TierA (Trust Regression)", &self.tier_a),
            ("TierB (Identity Change)", &self.tier_b),
            ("TierC (Informational)", &self.tier_c),
        ] {
            if !items.is_empty() {
                let _ = writeln!(out, "{label}:");
                for item in items {
                    let _ = writeln!(out, "  - {item}");
                }
            }
        }
        out
    }

    pub fn to_json(&self) -> String {
        format!(
            "{{\"ok\": {}, \"has_regressions\": {}, \"tier_a\": {}, \"tier_b\": {}, \"tier_c\": {}}}",
            !self.has_regressions(),
            self.has_regressions(),
            json_str_array(&self.tier_a, false),
            json_str_array(&self.tier_b, false),
            json_str_array(&self.tier_c, false),
        )
    }
}

fn group_targets(targets: &[ReceiptTarget]) -> BTreeMap<&str, BTreeSet<&str>> {
    let mut map: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for t in targets {
        map.entry(t.name.as_str())
            .or_default()
            .insert(t.type_sha256.as_str());
    }
    map
}

pub fn diff_receipts(base: &ReceiptV1, head: &ReceiptV1) -> ReceiptDiff {
    let mut diff = ReceiptDiff::default();

    // Verdict progression / regression
    if head.verdict.trust_rank() < base.verdict.trust_rank() {
        diff.tier_a.push(format!(
            "verdict_downgraded: {} -> {}",
            base.verdict.as_str(),
            head.verdict.as_str()
        ));
    } else if head.verdict.trust_rank() > base.verdict.trust_rank() {
        diff.tier_c.push(format!(
            "verdict_upgraded: {} -> {}",
            base.verdict.as_str(),
            head.verdict.as_str()
        ));
    }

    // Policy check
    match (base.verifier.policy, head.verifier.policy) {
        (CheckPolicy::StrictArena, CheckPolicy::OleanLibrary) => {
            diff.tier_a
                .push("policy_weakened: strict_arena -> olean_library".to_string());
        }
        (CheckPolicy::OleanLibrary, CheckPolicy::StrictArena) => {
            diff.tier_c
                .push("policy_tightened: olean_library -> strict_arena".to_string());
        }
        (CheckPolicy::StrictArena, CheckPolicy::StrictArena)
        | (CheckPolicy::OleanLibrary, CheckPolicy::OleanLibrary) => {}
    }

    // Taint reasons
    let base_taints: BTreeSet<VerificationTaint> = base.taint_reasons.iter().copied().collect();
    let head_taints: BTreeSet<VerificationTaint> = head.taint_reasons.iter().copied().collect();
    for &t in head_taints.difference(&base_taints) {
        diff.tier_a
            .push(format!("added_taint_reason: {}", t.as_str()));
    }
    for &t in base_taints.difference(&head_taints) {
        diff.tier_c
            .push(format!("removed_taint_reason: {}", t.as_str()));
    }

    // Axioms
    let base_axioms: BTreeSet<&str> = base.axioms.iter().map(String::as_str).collect();
    let head_axioms: BTreeSet<&str> = head.axioms.iter().map(String::as_str).collect();
    for &ax in head_axioms.difference(&base_axioms) {
        diff.tier_a.push(format!("added_axiom: {ax}"));
    }
    for &ax in base_axioms.difference(&head_axioms) {
        diff.tier_c.push(format!("removed_axiom: {ax}"));
    }

    // Sorry declarations
    let base_sorries: BTreeSet<&str> = base.sorry_declarations.iter().map(String::as_str).collect();
    let head_sorries: BTreeSet<&str> = head.sorry_declarations.iter().map(String::as_str).collect();
    for &s in head_sorries.difference(&base_sorries) {
        diff.tier_a.push(format!("added_sorry_declaration: {s}"));
    }
    for &s in base_sorries.difference(&head_sorries) {
        diff.tier_c.push(format!("removed_sorry_declaration: {s}"));
    }

    // Counters
    if head.unsafe_skipped > base.unsafe_skipped {
        diff.tier_a.push(format!(
            "unsafe_skipped_increased: {} -> {}",
            base.unsafe_skipped, head.unsafe_skipped
        ));
    } else if head.unsafe_skipped < base.unsafe_skipped {
        diff.tier_c.push(format!(
            "unsafe_skipped_decreased: {} -> {}",
            base.unsafe_skipped, head.unsafe_skipped
        ));
    }
    if head.trust_axioms > base.trust_axioms {
        diff.tier_a.push(format!(
            "trust_axioms_increased: {} -> {}",
            base.trust_axioms, head.trust_axioms
        ));
    } else if head.trust_axioms < base.trust_axioms {
        diff.tier_c.push(format!(
            "trust_axioms_decreased: {} -> {}",
            base.trust_axioms, head.trust_axioms
        ));
    }

    // Targets: removal or type hash change => TierA; addition => TierC
    let base_targets = group_targets(&base.targets);
    let head_targets = group_targets(&head.targets);
    for (&name, base_hashes) in &base_targets {
        match head_targets.get(name) {
            None => {
                diff.tier_a.push(format!("removed_target: {name}"));
            }
            Some(head_hashes) if head_hashes != base_hashes => {
                let bh: Vec<&str> = base_hashes.iter().copied().collect();
                let hh: Vec<&str> = head_hashes.iter().copied().collect();
                diff.tier_a.push(format!(
                    "changed_target_type: {name} ({} -> {})",
                    bh.join(","),
                    hh.join(",")
                ));
            }
            Some(_) => {}
        }
    }
    for &name in head_targets.keys() {
        if !base_targets.contains_key(name) {
            diff.tier_c.push(format!("added_target: {name}"));
        }
    }

    // TierB: Identity changes (verifier version / git_rev / inputs)
    if base.verifier.version != head.verifier.version {
        diff.tier_b.push(format!(
            "verifier_version_changed: {} -> {}",
            base.verifier.version, head.verifier.version
        ));
    }
    if base.verifier.git_rev != head.verifier.git_rev {
        diff.tier_b.push(format!(
            "verifier_git_rev_changed: {} -> {}",
            base.verifier.git_rev, head.verifier.git_rev
        ));
    }

    let base_inputs: BTreeSet<&ReceiptInput> = base.inputs.iter().collect();
    let head_inputs: BTreeSet<&ReceiptInput> = head.inputs.iter().collect();
    if base_inputs != head_inputs {
        let mut base_by_key: BTreeMap<(&str, &str), (&str, u64)> = BTreeMap::new();
        for inp in &base.inputs {
            base_by_key.insert(
                (inp.kind.as_str(), inp.path.as_str()),
                (inp.sha256.as_str(), inp.bytes),
            );
        }
        let mut head_by_key: BTreeMap<(&str, &str), (&str, u64)> = BTreeMap::new();
        for inp in &head.inputs {
            head_by_key.insert(
                (inp.kind.as_str(), inp.path.as_str()),
                (inp.sha256.as_str(), inp.bytes),
            );
        }
        for (&(kind, path), &(sha, bytes)) in &base_by_key {
            match head_by_key.get(&(kind, path)) {
                None => diff.tier_b.push(format!("removed_input: {kind}:{path}")),
                Some(&(hsha, hbytes)) if hsha != sha || hbytes != bytes => {
                    diff.tier_b
                        .push(format!("changed_input: {kind}:{path} ({sha} -> {hsha})"));
                }
                Some(_) => {}
            }
        }
        for &(kind, path) in head_by_key.keys() {
            if !base_by_key.contains_key(&(kind, path)) {
                diff.tier_b.push(format!("added_input: {kind}:{path}"));
            }
        }
    }

    // TierC: non-regressing flag changes & failure reason info
    if base.verifier.flags != head.verifier.flags {
        let base_flags: BTreeSet<&str> = base.verifier.flags.iter().map(String::as_str).collect();
        let head_flags: BTreeSet<&str> = head.verifier.flags.iter().map(String::as_str).collect();
        for &f in head_flags.difference(&base_flags) {
            diff.tier_c.push(format!("added_flag: {f}"));
        }
        for &f in base_flags.difference(&head_flags) {
            if f == "--verify-builtins" {
                diff.tier_a.push(format!("removed_flag: {f}"));
            } else {
                diff.tier_c.push(format!("removed_flag: {f}"));
            }
        }
    }

    diff
}

// =============================================================================
