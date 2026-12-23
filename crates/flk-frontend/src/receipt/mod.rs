#![forbid(unsafe_code)]
#![deny(clippy::wildcard_enum_match_arm)]

//! Deterministic verifiable execution receipts (`Receipt v1`), closed Taint Monoid,
//! canonical expression hashing, strict RFC 8259 receipt parser, and 3-tier receipt diffing.

use crate::kernel::CheckPolicy;
use std::collections::BTreeSet;
use std::fmt::{self, Write as _};
#[cfg(feature = "native-io")]
use std::fs;
#[cfg(any(feature = "native-io", test))]
use std::io::{self, Read};
#[cfg(feature = "native-io")]
use std::path::Path;

#[cfg(feature = "native-io")]
pub use crate::fs_safe::write_atomic;
pub use crate::json::json_escape;
pub use crate::sha256::{
    bytes_to_hex, hash_reader_streaming, is_valid_sha256_hex, sha256_bytes, sha256_hex, Sha256,
};
#[cfg(feature = "native-io")]
pub use crate::sha256::{hash_file_handle, hash_file_streaming};

pub const RECEIPT_SCHEMA_VERSION: u32 = 1;
pub const MAX_RECEIPT_FILE_BYTES: u64 = 64 * 1024 * 1024;
const STANDARD_LEAN_AXIOMS: [&str; 3] = ["propext", "Classical.choice", "Quot.sound"];

// =============================================================================
// Closed Taint Monoid & Receipt Enums
// =============================================================================

#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Debug)]
pub enum VerificationTaint {
    OleanLibraryUnsafeSkipped,
    PublicOnlySkippedPrivate,
    TrustCompilerAxiomsPresent,
    SorryAxiomsPresent,
    PermittedExtraAxioms,
    LazyProofsPartial,
    SnapshotLoadedBase,
}

impl VerificationTaint {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::OleanLibraryUnsafeSkipped => "olean_library_unsafe_skipped",
            Self::PublicOnlySkippedPrivate => "public_only_skipped_private",
            Self::TrustCompilerAxiomsPresent => "trust_compiler_axioms_present",
            Self::SorryAxiomsPresent => "sorry_axioms_present",
            Self::PermittedExtraAxioms => "permitted_extra_axioms",
            Self::LazyProofsPartial => "lazy_proofs_partial",
            Self::SnapshotLoadedBase => "snapshot_loaded_base",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "olean_library_unsafe_skipped" => Some(Self::OleanLibraryUnsafeSkipped),
            "public_only_skipped_private" => Some(Self::PublicOnlySkippedPrivate),
            "trust_compiler_axioms_present" => Some(Self::TrustCompilerAxiomsPresent),
            "sorry_axioms_present" => Some(Self::SorryAxiomsPresent),
            "permitted_extra_axioms" => Some(Self::PermittedExtraAxioms),
            "lazy_proofs_partial" => Some(Self::LazyProofsPartial),
            "snapshot_loaded_base" => Some(Self::SnapshotLoadedBase),
            _ => None,
        }
    }
}

/// Closed Taint Monoid: identity `empty()`, associative/commutative/idempotent `join()`.
#[derive(Clone, Eq, PartialEq, Default, Debug)]
pub struct TaintSet {
    reasons: BTreeSet<VerificationTaint>,
}

impl TaintSet {
    pub fn empty() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, taint: VerificationTaint) {
        self.reasons.insert(taint);
    }

    pub fn join(&self, other: &Self) -> Self {
        let mut out = self.clone();
        for &t in &other.reasons {
            out.reasons.insert(t);
        }
        out
    }

    pub fn is_empty(&self) -> bool {
        self.reasons.is_empty()
    }

    pub fn is_tainted(&self) -> bool {
        !self.reasons.is_empty()
    }

    pub fn to_vec(&self) -> Vec<VerificationTaint> {
        self.reasons.iter().copied().collect()
    }

    pub fn as_strs(&self) -> Vec<&'static str> {
        self.reasons.iter().map(|t| t.as_str()).collect()
    }

    pub fn verdict_for_accepted(&self) -> Verdict {
        if self.reasons.is_empty() {
            Verdict::Verified
        } else {
            Verdict::TaintedVerified
        }
    }
}

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub enum Verdict {
    Verified,
    TaintedVerified,
    Rejected,
    Declined,
    ToolError,
}

impl Verdict {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Verified => "verified",
            Self::TaintedVerified => "tainted_verified",
            Self::Rejected => "rejected",
            Self::Declined => "declined",
            Self::ToolError => "tool_error",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "verified" => Some(Self::Verified),
            "tainted_verified" => Some(Self::TaintedVerified),
            "rejected" => Some(Self::Rejected),
            "declined" => Some(Self::Declined),
            "tool_error" => Some(Self::ToolError),
            _ => None,
        }
    }

    fn trust_rank(self) -> u8 {
        match self {
            Self::Verified => 3,
            Self::TaintedVerified => 2,
            Self::Rejected | Self::Declined | Self::ToolError => 1,
        }
    }
}

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub enum FailureKind {
    TypeError,
    AxiomPolicyViolation,
    ParseError,
    UnsupportedFeature,
    IoError,
}

impl FailureKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::TypeError => "type_error",
            Self::AxiomPolicyViolation => "axiom_policy_violation",
            Self::ParseError => "parse_error",
            Self::UnsupportedFeature => "unsupported_feature",
            Self::IoError => "io_error",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "type_error" => Some(Self::TypeError),
            "axiom_policy_violation" => Some(Self::AxiomPolicyViolation),
            "parse_error" => Some(Self::ParseError),
            "unsupported_feature" => Some(Self::UnsupportedFeature),
            "io_error" => Some(Self::IoError),
            _ => None,
        }
    }
}

pub fn is_standard_lean_axiom(name: &str) -> bool {
    STANDARD_LEAN_AXIOMS.contains(&name)
}

pub fn is_compiler_trust_axiom(name: &str) -> bool {
    matches!(
        name,
        "Lean.trustCompiler" | "Lean.ofReduceBool" | "Lean.ofReduceNat"
    )
}

pub fn policy_as_str(policy: CheckPolicy) -> &'static str {
    match policy {
        CheckPolicy::OleanLibrary => "olean_library",
        CheckPolicy::StrictArena => "strict_arena",
    }
}

pub fn parse_policy(s: &str) -> Option<CheckPolicy> {
    match s {
        "olean_library" => Some(CheckPolicy::OleanLibrary),
        "strict_arena" => Some(CheckPolicy::StrictArena),
        _ => None,
    }
}

mod diff;
mod expr_hash;
#[cfg(test)]
mod tests;

pub use diff::{diff_receipts, ReceiptDiff};
pub use expr_hash::CanonicalExprHasher;

// =============================================================================
// Receipt v1 & Timing Sidecar Models
// =============================================================================

#[derive(Clone, Eq, PartialEq, Debug)]
pub struct VerifierInfo {
    pub git_rev: String,
    pub version: String,
    pub policy: CheckPolicy,
    pub flags: Vec<String>,
}

#[derive(Clone, Eq, PartialEq, Ord, PartialOrd, Debug)]
pub struct ReceiptInput {
    pub kind: String,
    pub path: String,
    pub bytes: u64,
    pub sha256: String,
}

#[derive(Clone, Eq, PartialEq, Ord, PartialOrd, Debug)]
pub struct ReceiptTarget {
    pub name: String,
    pub type_sha256: String,
}

#[derive(Clone, Eq, PartialEq, Debug)]
pub struct ReceiptV1 {
    pub schema_version: u32,
    pub verifier: VerifierInfo,
    pub inputs: Vec<ReceiptInput>,
    pub targets: Vec<ReceiptTarget>,
    pub verdict: Verdict,
    pub axioms: Vec<String>,
    pub sorry_declarations: Vec<String>,
    pub unsafe_skipped: usize,
    pub trust_axioms: usize,
    pub failure_kind: Option<FailureKind>,
    pub failure_reason: Option<String>,
    pub taint_reasons: Vec<VerificationTaint>,
}

impl ReceiptV1 {
    pub fn is_tainted(&self) -> bool {
        !self.taint_reasons.is_empty()
    }

    pub fn validate_invariants(&self) -> Result<(), String> {
        if self.schema_version != RECEIPT_SCHEMA_VERSION {
            return Err(format!(
                "unsupported schema_version {} (expected {})",
                self.schema_version, RECEIPT_SCHEMA_VERSION
            ));
        }
        if self.verifier.version.is_empty() {
            return Err("verifier.version must be non-empty".to_string());
        }
        if self.verifier.git_rev.is_empty() {
            return Err("verifier.git_rev must be non-empty".to_string());
        }
        for inp in &self.inputs {
            if inp.kind.is_empty() || inp.path.is_empty() {
                return Err("receipt input kind and path must be non-empty".to_string());
            }
            if !is_valid_sha256_hex(&inp.sha256) {
                return Err(format!("invalid input sha256 for {}", inp.path));
            }
        }
        for tgt in &self.targets {
            if tgt.name.is_empty() {
                return Err("receipt target name must be non-empty".to_string());
            }
            if !is_valid_sha256_hex(&tgt.type_sha256) {
                return Err(format!("invalid target type_sha256 for {}", tgt.name));
            }
        }
        let is_extra_axiom = |ax: &str| {
            !is_standard_lean_axiom(ax) && !is_compiler_trust_axiom(ax) && ax != "sorryAx"
        };
        let flag_permits_extra_axiom = |flag: &str| {
            flag.strip_prefix("--allowed-axioms=").is_some_and(|list| {
                list.split(',')
                    .map(str::trim)
                    .any(|ax| !ax.is_empty() && is_extra_axiom(ax))
            })
        };
        let is_tainting_flag = |flag: &str| {
            matches!(
                flag,
                "--allow-unsafe" | "--public-only" | "--lazy-proofs" | "--snapshot-in"
            ) || flag_permits_extra_axiom(flag)
        };
        match self.verdict {
            Verdict::Verified => {
                if !self.taint_reasons.is_empty() {
                    return Err("verdict=verified cannot have non-empty taint_reasons".to_string());
                }
                if self.unsafe_skipped > 0 || self.trust_axioms > 0 {
                    return Err(
                        "verdict=verified cannot have unsafe_skipped > 0 or trust_axioms > 0"
                            .to_string(),
                    );
                }
                if !self.sorry_declarations.is_empty() || self.axioms.iter().any(|a| a == "sorryAx")
                {
                    return Err("verdict=verified cannot contain sorryAx".to_string());
                }
                if let Some(ax) = self.axioms.iter().find(|a| is_compiler_trust_axiom(a)) {
                    return Err(format!(
                        "verdict=verified cannot contain compiler-trust axiom {ax:?}"
                    ));
                }
                if let Some(ax) = self.axioms.iter().find(|a| !is_standard_lean_axiom(a)) {
                    return Err(format!(
                        "verdict=verified cannot contain non-standard axiom {ax:?}"
                    ));
                }
                if self.verifier.policy == CheckPolicy::OleanLibrary {
                    return Err("verdict=verified cannot use policy=olean_library".to_string());
                }
                if let Some(flag) = self.verifier.flags.iter().find(|f| is_tainting_flag(f)) {
                    return Err(format!(
                        "verdict=verified cannot carry tainting flag {flag:?}"
                    ));
                }
                if self.failure_kind.is_some() || self.failure_reason.is_some() {
                    return Err("verdict=verified cannot carry failure metadata".to_string());
                }
            }
            Verdict::TaintedVerified => {
                if self.taint_reasons.is_empty() {
                    return Err(
                        "verdict=tainted_verified must have non-empty taint_reasons".to_string()
                    );
                }
                if self.failure_kind.is_some() || self.failure_reason.is_some() {
                    return Err(
                        "verdict=tainted_verified cannot carry failure metadata".to_string()
                    );
                }
                if (self.verifier.policy == CheckPolicy::OleanLibrary
                    || self.unsafe_skipped > 0
                    || self.verifier.flags.iter().any(|f| f == "--allow-unsafe"))
                    && !self
                        .taint_reasons
                        .contains(&VerificationTaint::OleanLibraryUnsafeSkipped)
                {
                    return Err(
                        "verdict=tainted_verified missing olean_library_unsafe_skipped taint"
                            .to_string(),
                    );
                }
                if self.verifier.flags.iter().any(|f| f == "--public-only")
                    && !self
                        .taint_reasons
                        .contains(&VerificationTaint::PublicOnlySkippedPrivate)
                {
                    return Err(
                        "verdict=tainted_verified missing public_only_skipped_private taint"
                            .to_string(),
                    );
                }
                if self.verifier.flags.iter().any(|f| f == "--lazy-proofs")
                    && !self
                        .taint_reasons
                        .contains(&VerificationTaint::LazyProofsPartial)
                {
                    return Err(
                        "verdict=tainted_verified missing lazy_proofs_partial taint".to_string()
                    );
                }
                if self.verifier.flags.iter().any(|f| f == "--snapshot-in")
                    && !self
                        .taint_reasons
                        .contains(&VerificationTaint::SnapshotLoadedBase)
                {
                    return Err(
                        "verdict=tainted_verified missing snapshot_loaded_base taint".to_string(),
                    );
                }
                if (self.trust_axioms > 0 || self.axioms.iter().any(|a| is_compiler_trust_axiom(a)))
                    && !self
                        .taint_reasons
                        .contains(&VerificationTaint::TrustCompilerAxiomsPresent)
                {
                    return Err(
                        "verdict=tainted_verified missing trust_compiler_axioms_present taint"
                            .to_string(),
                    );
                }
                if (!self.sorry_declarations.is_empty()
                    || self.axioms.iter().any(|a| a == "sorryAx"))
                    && !self
                        .taint_reasons
                        .contains(&VerificationTaint::SorryAxiomsPresent)
                {
                    return Err(
                        "verdict=tainted_verified missing sorry_axioms_present taint".to_string(),
                    );
                }
                if (self.axioms.iter().any(|a| is_extra_axiom(a))
                    || self
                        .verifier
                        .flags
                        .iter()
                        .any(|f| flag_permits_extra_axiom(f)))
                    && !self
                        .taint_reasons
                        .contains(&VerificationTaint::PermittedExtraAxioms)
                {
                    return Err(
                        "verdict=tainted_verified missing permitted_extra_axioms taint".to_string(),
                    );
                }
            }
            Verdict::Rejected | Verdict::Declined | Verdict::ToolError => {
                if self.failure_kind.is_none() {
                    return Err(format!(
                        "verdict={} must include non-null failure_kind",
                        self.verdict.as_str()
                    ));
                }
                if self.failure_reason.as_deref().is_none_or(str::is_empty) {
                    return Err(format!(
                        "verdict={} must include non-empty failure_reason",
                        self.verdict.as_str()
                    ));
                }
            }
        }
        Ok(())
    }

    pub fn to_json_compact(&self) -> String {
        let mut out = String::new();
        self.write_json(&mut out, false);
        out
    }

    pub fn to_json_pretty(&self) -> String {
        let mut out = String::new();
        self.write_json(&mut out, true);
        out.push('\n');
        out
    }

    fn write_json(&self, out: &mut String, pretty: bool) {
        let nl = if pretty { "\n" } else { "" };
        let i1 = if pretty { "  " } else { "" };
        let i2 = if pretty { "    " } else { "" };
        let sp = if pretty { " " } else { "" };

        out.push('{');
        out.push_str(nl);
        let _ = write!(
            out,
            "{i1}\"schema_version\":{sp}{},{nl}",
            self.schema_version
        );

        // verifier
        let _ = write!(out, "{i1}\"verifier\":{sp}{{{nl}");
        let _ = write!(
            out,
            "{i2}\"git_rev\":{sp}{},{nl}",
            json_escape(&self.verifier.git_rev)
        );
        let _ = write!(
            out,
            "{i2}\"version\":{sp}{},{nl}",
            json_escape(&self.verifier.version)
        );
        let _ = write!(
            out,
            "{i2}\"policy\":{sp}{},{nl}",
            json_escape(policy_as_str(self.verifier.policy))
        );
        let _ = write!(
            out,
            "{i2}\"flags\":{sp}{}{nl}",
            json_str_array(&self.verifier.flags, pretty)
        );
        let _ = write!(out, "{i1}}},{nl}");

        // inputs
        let _ = write!(out, "{i1}\"inputs\":{sp}[");
        for (idx, inp) in self.inputs.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            if pretty {
                out.push('\n');
                out.push_str(i2);
            }
            let _ = write!(
                out,
                "{{\"kind\":{sp}{},{sp}\"path\":{sp}{},{sp}\"bytes\":{sp}{},{sp}\"sha256\":{sp}{}}}",
                json_escape(&inp.kind),
                json_escape(&inp.path),
                inp.bytes,
                json_escape(&inp.sha256)
            );
        }
        if pretty && !self.inputs.is_empty() {
            out.push('\n');
            out.push_str(i1);
        }
        let _ = write!(out, "],{nl}");

        // targets
        let _ = write!(out, "{i1}\"targets\":{sp}[");
        for (idx, tgt) in self.targets.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            if pretty {
                out.push('\n');
                out.push_str(i2);
            }
            let _ = write!(
                out,
                "{{\"name\":{sp}{},{sp}\"type_sha256\":{sp}{}}}",
                json_escape(&tgt.name),
                json_escape(&tgt.type_sha256)
            );
        }
        if pretty && !self.targets.is_empty() {
            out.push('\n');
            out.push_str(i1);
        }
        let _ = write!(out, "],{nl}");

        let _ = write!(
            out,
            "{i1}\"verdict\":{sp}{},{nl}",
            json_escape(self.verdict.as_str())
        );
        let _ = write!(
            out,
            "{i1}\"axioms\":{sp}{},{nl}",
            json_str_array(&self.axioms, pretty)
        );
        let _ = write!(
            out,
            "{i1}\"sorry_declarations\":{sp}{},{nl}",
            json_str_array(&self.sorry_declarations, pretty)
        );
        let _ = write!(
            out,
            "{i1}\"unsafe_skipped\":{sp}{},{nl}",
            self.unsafe_skipped
        );
        let _ = write!(out, "{i1}\"trust_axioms\":{sp}{},{nl}", self.trust_axioms);
        let fk_json = self
            .failure_kind
            .map_or_else(|| "null".to_string(), |k| json_escape(k.as_str()));
        let _ = write!(out, "{i1}\"failure_kind\":{sp}{fk_json},{nl}");
        let fr_json = self
            .failure_reason
            .as_deref()
            .map_or_else(|| "null".to_string(), json_escape);
        let _ = write!(out, "{i1}\"failure_reason\":{sp}{fr_json},{nl}");
        let taint_strs: Vec<String> = self
            .taint_reasons
            .iter()
            .map(|t| t.as_str().to_string())
            .collect();
        let _ = write!(
            out,
            "{i1}\"taint_reasons\":{sp}{}{nl}",
            json_str_array(&taint_strs, pretty)
        );
        out.push('}');
    }

    pub fn from_json_str(input: &str) -> Result<Self, String> {
        let mut p = JsonReceiptParser {
            src: input.as_bytes(),
            pos: 0,
        };
        let receipt = p.parse_receipt_root()?;
        p.skip_ws();
        if p.pos != p.src.len() {
            return Err(format!("trailing JSON bytes at offset {}", p.pos));
        }
        receipt.validate_invariants()?;
        Ok(receipt)
    }

    #[cfg(feature = "native-io")]
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let (file, meta) = crate::fs_safe::open_regular_file_nofollow(path, "receipt_io")
            .map_err(|e| format!("cannot open receipt {}: {}", path.display(), e.detail))?;
        if meta.len() > MAX_RECEIPT_FILE_BYTES {
            return Err(format!(
                "receipt {} exceeds maximum size {} bytes",
                path.display(),
                MAX_RECEIPT_FILE_BYTES
            ));
        }
        let pre = usize::try_from(meta.len().min(MAX_RECEIPT_FILE_BYTES)).unwrap_or(0);
        let mut bytes = Vec::with_capacity(pre);
        file.take(MAX_RECEIPT_FILE_BYTES.saturating_add(1))
            .read_to_end(&mut bytes)
            .map_err(|e| format!("cannot read receipt {}: {e}", path.display()))?;
        if (bytes.len() as u64) > MAX_RECEIPT_FILE_BYTES {
            return Err(format!(
                "receipt {} exceeds maximum size {} bytes",
                path.display(),
                MAX_RECEIPT_FILE_BYTES
            ));
        }
        let text = std::str::from_utf8(&bytes)
            .map_err(|e| format!("receipt {} is not valid UTF-8: {e}", path.display()))?;
        Self::from_json_str(text)
    }
}

pub struct TimingSidecarV1 {
    pub threads: usize,
    pub wall_s: f64,
    pub elapsed_ms: f64,
    pub peak_rss_mib: f64,
    pub load_s: f64,
    pub dag_s: f64,
    pub check_s: f64,
    pub kproof_parse_ms: f64,
    pub dag_nodes: usize,
    pub dag_edges: usize,
    pub ideal_weighted_speedup: f64,
    pub cache_hits: u64,
    pub cache_misses: u64,
}

impl TimingSidecarV1 {
    pub fn to_json_pretty(&self) -> String {
        format!(
            "{{\n  \"schema_version\": 1,\n  \"threads\": {},\n  \"wall_s\": {:.6},\n  \"elapsed_ms\": {:.3},\n  \"peak_rss_mib\": {:.3},\n  \"load_s\": {:.6},\n  \"dag_s\": {:.6},\n  \"check_s\": {:.6},\n  \"kproof_parse_ms\": {:.3},\n  \"dag_nodes\": {},\n  \"dag_edges\": {},\n  \"ideal_weighted_speedup\": {:.3},\n  \"cache_hits\": {},\n  \"cache_misses\": {}\n}}\n",
            self.threads,
            safe_non_neg_f64(self.wall_s),
            safe_non_neg_f64(self.elapsed_ms),
            safe_non_neg_f64(self.peak_rss_mib),
            safe_non_neg_f64(self.load_s),
            safe_non_neg_f64(self.dag_s),
            safe_non_neg_f64(self.check_s),
            safe_non_neg_f64(self.kproof_parse_ms),
            self.dag_nodes,
            self.dag_edges,
            safe_non_neg_f64(self.ideal_weighted_speedup),
            self.cache_hits,
            self.cache_misses,
        )
    }
}

#[inline]
fn safe_non_neg_f64(v: f64) -> f64 {
    if v.is_finite() && v >= 0.0 {
        v
    } else {
        0.0
    }
}

fn json_str_array(items: &[String], pretty: bool) -> String {
    let mut out = String::new();
    crate::json::push_json_str_array(&mut out, items, if pretty { ", " } else { "," });
    out
}

// =============================================================================
// Strict RFC 8259 Receipt Parser (rejects unknown fields & duplicate keys)
// =============================================================================

struct JsonReceiptParser<'a> {
    src: &'a [u8],
    pos: usize,
}

impl<'a> JsonReceiptParser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.src.len()
            && matches!(self.src[self.pos], b' ' | b'\t' | b'\r' | b'\n')
        {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.src.get(self.pos).copied()
    }

    fn expect(&mut self, b: u8) -> Result<(), String> {
        self.skip_ws();
        match self.peek() {
            Some(c) if c == b => {
                self.pos += 1;
                Ok(())
            }
            other => Err(format!(
                "expected {:?}, got {other:?} at offset {}",
                b as char, self.pos
            )),
        }
    }

    fn consume(&mut self, b: u8) -> bool {
        self.skip_ws();
        if self.peek() == Some(b) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.expect(b'"')?;
        crate::json::parse_json_string_after_open_quote(self.src, &mut self.pos)
            .map_err(str::to_owned)
    }

    fn parse_u64(&mut self) -> Result<u64, String> {
        self.skip_ws();
        let start = self.pos;
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err("leading zero in JSON integer".to_string());
                }
            }
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            other => {
                return Err(format!(
                    "expected unsigned JSON integer, got {other:?} at offset {}",
                    self.pos
                ))
            }
        }
        if matches!(self.peek(), Some(b'.' | b'e' | b'E')) {
            return Err("expected integer, got floating-point JSON number".to_string());
        }
        let s = std::str::from_utf8(&self.src[start..self.pos]).map_err(|e| e.to_string())?;
        s.parse::<u64>()
            .map_err(|e| format!("invalid integer {s:?}: {e}"))
    }

    fn parse_opt_string(&mut self) -> Result<Option<String>, String> {
        self.skip_ws();
        if self.src[self.pos..].starts_with(b"null") {
            self.pos += 4;
            Ok(None)
        } else {
            self.parse_string().map(Some)
        }
    }

    fn parse_string_array(&mut self) -> Result<Vec<String>, String> {
        self.expect(b'[')?;
        let mut out = Vec::new();
        if self.consume(b']') {
            return Ok(out);
        }
        loop {
            out.push(self.parse_string()?);
            if self.consume(b']') {
                return Ok(out);
            }
            self.expect(b',')?;
        }
    }

    fn parse_verifier(&mut self) -> Result<VerifierInfo, String> {
        self.expect(b'{')?;
        let mut git_rev = None;
        let mut version = None;
        let mut policy = None;
        let mut flags = None;
        let mut seen = 0u8;
        if !self.consume(b'}') {
            loop {
                let key = self.parse_string()?;
                self.expect(b':')?;
                let bit = match key.as_str() {
                    "git_rev" => 1 << 0,
                    "version" => 1 << 1,
                    "policy" => 1 << 2,
                    "flags" => 1 << 3,
                    other => return Err(format!("unknown verifier field: {other:?}")),
                };
                if (seen & bit) != 0 {
                    return Err(format!("duplicate verifier field: {key:?}"));
                }
                seen |= bit;
                match key.as_str() {
                    "git_rev" => git_rev = Some(self.parse_string()?),
                    "version" => version = Some(self.parse_string()?),
                    "policy" => {
                        let raw = self.parse_string()?;
                        policy = Some(
                            parse_policy(&raw)
                                .ok_or_else(|| format!("unknown verifier.policy: {raw:?}"))?,
                        );
                    }
                    "flags" => flags = Some(self.parse_string_array()?),
                    _ => unreachable!(),
                }
                if self.consume(b'}') {
                    break;
                }
                self.expect(b',')?;
            }
        }
        if seen != 0b1111 {
            return Err("missing required field(s) in verifier object".to_string());
        }
        Ok(VerifierInfo {
            git_rev: git_rev.ok_or("missing verifier.git_rev")?,
            version: version.ok_or("missing verifier.version")?,
            policy: policy.ok_or("missing verifier.policy")?,
            flags: flags.ok_or("missing verifier.flags")?,
        })
    }

    fn parse_input(&mut self) -> Result<ReceiptInput, String> {
        self.expect(b'{')?;
        let mut kind = None;
        let mut path = None;
        let mut bytes = None;
        let mut sha256 = None;
        let mut seen = 0u8;
        if !self.consume(b'}') {
            loop {
                let key = self.parse_string()?;
                self.expect(b':')?;
                let bit = match key.as_str() {
                    "kind" => 1 << 0,
                    "path" => 1 << 1,
                    "bytes" => 1 << 2,
                    "sha256" => 1 << 3,
                    other => return Err(format!("unknown input field: {other:?}")),
                };
                if (seen & bit) != 0 {
                    return Err(format!("duplicate input field: {key:?}"));
                }
                seen |= bit;
                match key.as_str() {
                    "kind" => kind = Some(self.parse_string()?),
                    "path" => path = Some(self.parse_string()?),
                    "bytes" => bytes = Some(self.parse_u64()?),
                    "sha256" => sha256 = Some(self.parse_string()?),
                    _ => unreachable!(),
                }
                if self.consume(b'}') {
                    break;
                }
                self.expect(b',')?;
            }
        }
        if seen != 0b1111 {
            return Err("missing required field(s) in inputs[] item".to_string());
        }
        Ok(ReceiptInput {
            kind: kind.ok_or("missing input.kind")?,
            path: path.ok_or("missing input.path")?,
            bytes: bytes.ok_or("missing input.bytes")?,
            sha256: sha256.ok_or("missing input.sha256")?,
        })
    }

    fn parse_inputs(&mut self) -> Result<Vec<ReceiptInput>, String> {
        self.expect(b'[')?;
        let mut out = Vec::new();
        if self.consume(b']') {
            return Ok(out);
        }
        loop {
            out.push(self.parse_input()?);
            if self.consume(b']') {
                return Ok(out);
            }
            self.expect(b',')?;
        }
    }

    fn parse_target(&mut self) -> Result<ReceiptTarget, String> {
        self.expect(b'{')?;
        let mut name = None;
        let mut type_sha256 = None;
        let mut seen = 0u8;
        if !self.consume(b'}') {
            loop {
                let key = self.parse_string()?;
                self.expect(b':')?;
                let bit = match key.as_str() {
                    "name" => 1 << 0,
                    "type_sha256" => 1 << 1,
                    other => return Err(format!("unknown target field: {other:?}")),
                };
                if (seen & bit) != 0 {
                    return Err(format!("duplicate target field: {key:?}"));
                }
                seen |= bit;
                match key.as_str() {
                    "name" => name = Some(self.parse_string()?),
                    "type_sha256" => type_sha256 = Some(self.parse_string()?),
                    _ => unreachable!(),
                }
                if self.consume(b'}') {
                    break;
                }
                self.expect(b',')?;
            }
        }
        if seen != 0b11 {
            return Err("missing required field(s) in targets[] item".to_string());
        }
        Ok(ReceiptTarget {
            name: name.ok_or("missing target.name")?,
            type_sha256: type_sha256.ok_or("missing target.type_sha256")?,
        })
    }

    fn parse_targets(&mut self) -> Result<Vec<ReceiptTarget>, String> {
        self.expect(b'[')?;
        let mut out = Vec::new();
        if self.consume(b']') {
            return Ok(out);
        }
        loop {
            out.push(self.parse_target()?);
            if self.consume(b']') {
                return Ok(out);
            }
            self.expect(b',')?;
        }
    }

    fn parse_receipt_root(&mut self) -> Result<ReceiptV1, String> {
        self.expect(b'{')?;
        let mut schema_version = None;
        let mut verifier = None;
        let mut inputs = None;
        let mut targets = None;
        let mut verdict = None;
        let mut axioms = None;
        let mut sorry_declarations = None;
        let mut unsafe_skipped = None;
        let mut trust_axioms = None;
        let mut failure_kind = None;
        let mut failure_reason = None;
        let mut taint_reasons = None;
        let mut seen = 0u32;

        if !self.consume(b'}') {
            loop {
                let key = self.parse_string()?;
                self.expect(b':')?;
                let bit = match key.as_str() {
                    "schema_version" => 1 << 0,
                    "verifier" => 1 << 1,
                    "inputs" => 1 << 2,
                    "targets" => 1 << 3,
                    "verdict" => 1 << 4,
                    "axioms" => 1 << 5,
                    "sorry_declarations" => 1 << 6,
                    "unsafe_skipped" => 1 << 7,
                    "trust_axioms" => 1 << 8,
                    "failure_kind" => 1 << 9,
                    "failure_reason" => 1 << 10,
                    "taint_reasons" => 1 << 11,
                    other => return Err(format!("unknown receipt field: {other:?}")),
                };
                if (seen & bit) != 0 {
                    return Err(format!("duplicate receipt field: {key:?}"));
                }
                seen |= bit;
                match key.as_str() {
                    "schema_version" => {
                        let v = self.parse_u64()?;
                        schema_version =
                            Some(u32::try_from(v).map_err(|_| "schema_version out of range")?);
                    }
                    "verifier" => verifier = Some(self.parse_verifier()?),
                    "inputs" => inputs = Some(self.parse_inputs()?),
                    "targets" => targets = Some(self.parse_targets()?),
                    "verdict" => {
                        let raw = self.parse_string()?;
                        verdict = Some(
                            Verdict::parse(&raw)
                                .ok_or_else(|| format!("unknown verdict: {raw:?}"))?,
                        );
                    }
                    "axioms" => axioms = Some(self.parse_string_array()?),
                    "sorry_declarations" => sorry_declarations = Some(self.parse_string_array()?),
                    "unsafe_skipped" => {
                        let v = self.parse_u64()?;
                        unsafe_skipped =
                            Some(usize::try_from(v).map_err(|_| "unsafe_skipped out of range")?);
                    }
                    "trust_axioms" => {
                        let v = self.parse_u64()?;
                        trust_axioms =
                            Some(usize::try_from(v).map_err(|_| "trust_axioms out of range")?);
                    }
                    "failure_kind" => {
                        failure_kind = match self.parse_opt_string()? {
                            None => None,
                            Some(raw) => Some(
                                FailureKind::parse(&raw)
                                    .ok_or_else(|| format!("unknown failure_kind: {raw:?}"))?,
                            ),
                        };
                    }
                    "failure_reason" => failure_reason = self.parse_opt_string()?,
                    "taint_reasons" => {
                        let raw_list = self.parse_string_array()?;
                        let mut parsed = Vec::with_capacity(raw_list.len());
                        for raw in raw_list {
                            let t = VerificationTaint::parse(&raw)
                                .ok_or_else(|| format!("unknown taint_reason: {raw:?}"))?;
                            if !parsed.contains(&t) {
                                parsed.push(t);
                            }
                        }
                        taint_reasons = Some(parsed);
                    }
                    _ => unreachable!(),
                }
                if self.consume(b'}') {
                    break;
                }
                self.expect(b',')?;
            }
        }

        const ALL_FIELDS: u32 = (1 << 12) - 1;
        if seen != ALL_FIELDS {
            return Err("missing required field(s) in receipt object".to_string());
        }

        Ok(ReceiptV1 {
            schema_version: schema_version.ok_or("missing schema_version")?,
            verifier: verifier.ok_or("missing verifier")?,
            inputs: inputs.ok_or("missing inputs")?,
            targets: targets.ok_or("missing targets")?,
            verdict: verdict.ok_or("missing verdict")?,
            axioms: axioms.ok_or("missing axioms")?,
            sorry_declarations: sorry_declarations.ok_or("missing sorry_declarations")?,
            unsafe_skipped: unsafe_skipped.ok_or("missing unsafe_skipped")?,
            trust_axioms: trust_axioms.ok_or("missing trust_axioms")?,
            failure_kind,
            failure_reason,
            taint_reasons: taint_reasons.ok_or("missing taint_reasons")?,
        })
    }
}

// Pre-clean & Atomic File Output (never leave stale green receipt on crash/fail)
// =============================================================================

#[cfg(feature = "native-io")]
pub fn pre_clean_output_path(path: &Path) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() && !parent.is_dir() {
            return Err(format!(
                "output parent directory does not exist: {}",
                parent.display()
            ));
        }
    }
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(format!(
            "failed to pre-clean output file {}: {e}",
            path.display()
        )),
    }
}

impl fmt::Display for VerificationTaint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}
