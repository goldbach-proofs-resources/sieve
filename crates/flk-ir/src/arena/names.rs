//! Compact flat-buffer hierarchical Lean name storage (`CompactNames`).
//!
//! Stores each hierarchical `Name` node in a 12-byte [`CompactName`] record paired with a
//! single flat UTF-8 `Vec<u8>` segment buffer and a 4-byte-per-slot [`InternTable`] index,
//! eliminating per-name `Box<str>` heap allocations across `GlobalArena`, `DirectProgram`,
//! `.olean`, `.kproof`, and `.flksnap`.

use super::intern::{mix64, InternTable};
use crate::types::{KernelError, NameId, NameNode};
use rustc_hash::FxHashMap;
use std::collections::TryReserveError;

const NAME_NUM_BIT: u32 = 1 << 31;
const NAME_PARENT_MASK: u32 = !NAME_NUM_BIT;

/// Maximum 28-bit name count (`DirectProgram` / `SrcExpr` packing limit).
pub const MAX_NAME_ID_28BIT: usize = 1 << 28;
/// Maximum 31-bit name count (bit 31 of `CompactName::parent_and_tag` stores the `Num` tag).
pub const MAX_NAME_ID_31BIT: usize = 1 << 31;

/// 12-byte packed hierarchical Lean name node backed by a single flat UTF-8 buffer.
///
/// - Slot `0` is always `NameId::ANONYMOUS`.
/// - Bit 31 of `parent_and_tag` == `0`: `Str` segment `&bytes[a..a+b]`.
/// - Bit 31 of `parent_and_tag` == `1`: `Num` segment `u64::from(a) | (u64::from(b) << 32)`.
#[derive(Clone, Copy, Eq, PartialEq, Debug)]
struct CompactName {
    parent_and_tag: u32,
    a: u32,
    b: u32,
}

const _: () = assert!(std::mem::size_of::<CompactName>() == 12);

/// Zero-copy borrowed view of a hierarchical Lean name node stored in [`CompactNames`].
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub enum NameRef<'a> {
    Anonymous,
    Str { parent: NameId, s: &'a str },
    Num { parent: NameId, n: u64 },
}

impl NameRef<'_> {
    /// Materialize an owned [`NameNode`] (allocates only for `Str`).
    #[inline]
    pub fn to_node(self) -> NameNode {
        match self {
            NameRef::Anonymous => NameNode::Anonymous,
            NameRef::Str { parent, s } => NameNode::Str {
                parent,
                s: s.into(),
            },
            NameRef::Num { parent, n } => NameNode::Num { parent, n },
        }
    }
}

#[inline]
fn hash_name_str_bytes(parent: u32, bytes: &[u8]) -> u64 {
    let mut h = (u64::from(parent) << 32) ^ (bytes.len() as u64) ^ 0x517c_c1b7_2722_0a95;
    let (chunks, r) = bytes.as_chunks::<8>();
    for &chunk in chunks {
        h = (h ^ u64::from_le_bytes(chunk)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    let rlen = r.len();
    if rlen != 0 {
        let tail = if rlen >= 4 {
            let lo = u32::from_le_bytes([r[0], r[1], r[2], r[3]]);
            let hi = u32::from_le_bytes([r[rlen - 4], r[rlen - 3], r[rlen - 2], r[rlen - 1]]);
            u64::from(lo) | (u64::from(hi) << ((rlen - 4) * 8))
        } else {
            u64::from(r[0])
                | (u64::from(r[rlen >> 1]) << ((rlen >> 1) * 8))
                | (u64::from(r[rlen - 1]) << ((rlen - 1) * 8))
        };
        h = (h ^ tail).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    mix64(h)
}

#[inline]
fn hash_name_num(parent: u32, n: u64) -> u64 {
    let tag_parent = u64::from(parent | NAME_NUM_BIT);
    mix64(n ^ tag_parent.wrapping_mul(0x9e37_79b9_7f4a_7c15))
}

#[inline]
fn rehash_node(nodes: &[CompactName], bytes: &[u8], slot: u32) -> u64 {
    let node = nodes[slot as usize];
    if (node.parent_and_tag & NAME_NUM_BIT) != 0 {
        let parent = node.parent_and_tag & NAME_PARENT_MASK;
        let n = u64::from(node.a) | (u64::from(node.b) << 32);
        hash_name_num(parent, n)
    } else if slot == 0 {
        0
    } else {
        let start = node.a as usize;
        let len = node.b as usize;
        hash_name_str_bytes(node.parent_and_tag, &bytes[start..start + len])
    }
}

/// Sealed pure-safe witness that a byte slice contains exclusively 7-bit ASCII bytes
/// (`< 0x80`, hence trivially valid UTF-8) without re-running `std::str::from_utf8` / AVX-512.
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub struct AsciiNameBytes<'a>(&'a [u8]);

impl<'a> AsciiNameBytes<'a> {
    /// Borrow the underlying 7-bit ASCII bytes.
    #[inline(always)]
    pub fn as_bytes(self) -> &'a [u8] {
        self.0
    }

    /// Pure-safe 8-byte SWAR scanner for an unescaped ASCII JSON string segment ending in
    /// `"}}\n` inside a 64-byte window starting at `s_start`.
    ///
    /// Proves every returned byte lies in `0x20..=0x7F` (neither control, `"`, `\`, nor `>= 0x80`)
    /// and returns `(witness, quote_offset_in_window)` in a single pass.
    #[inline(always)]
    pub fn scan_json_str_64(w: &'a [u8; 64], s_start: usize) -> Option<(Self, usize)> {
        const HI: u64 = 0x8080_8080_8080_8080;
        const LO_SPACE: u64 = 0x2020_2020_2020_2020;
        const QUOTES: u64 = 0x2222_2222_2222_2222;
        const BSLASH: u64 = 0x5c5c_5c5c_5c5c_5c5c;
        const ONES: u64 = 0x0101_0101_0101_0101;
        const END_STR: u32 = u32::from_le_bytes(*b"\"}}\n");
        let mut j = s_start;
        while j <= 53 {
            let x = u64::from_le_bytes([
                w[j],
                w[j + 1],
                w[j + 2],
                w[j + 3],
                w[j + 4],
                w[j + 5],
                w[j + 6],
                w[j + 7],
            ]);
            let q = x ^ QUOTES;
            let s = x ^ BSLASH;
            let bad = (x & HI)
                | (x.wrapping_sub(LO_SPACE) & HI)
                | (q.wrapping_sub(ONES) & !q & HI)
                | (s.wrapping_sub(ONES) & !s & HI);
            if bad == 0 {
                j += 8;
                continue;
            }
            j += (bad.trailing_zeros() >> 3) as usize;
            let end4 = u32::from_le_bytes([w[j], w[j + 1], w[j + 2], w[j + 3]]);
            return (end4 == END_STR).then_some((Self(&w[s_start..j]), j));
        }
        while j < 61 {
            let b = w[j];
            if b == b'"' {
                let end4 = u32::from_le_bytes([w[j], w[j + 1], w[j + 2], w[j + 3]]);
                return (end4 == END_STR).then_some((Self(&w[s_start..j]), j));
            }
            if b < 0x20 || b == b'\\' || b >= 0x80 {
                return None;
            }
            j += 1;
        }
        None
    }

    /// Pure-safe 8-byte SWAR ASCII validator (zero AVX-512 / `vzeroupper` overhead).
    #[inline(always)]
    pub fn try_from_ascii(bytes: &'a [u8]) -> Option<Self> {
        const HI: u64 = 0x8080_8080_8080_8080;
        let (chunks, rem) = bytes.as_chunks::<8>();
        let mut acc = 0u64;
        for &c in chunks {
            acc |= u64::from_le_bytes(c);
        }
        if (acc & HI) != 0 {
            return None;
        }
        let mut racc = 0u8;
        for &b in rem {
            racc |= b;
        }
        ((racc & 0x80) == 0).then_some(Self(bytes))
    }
}

/// Compact flat-buffer name table with exact `(parent, segment)` hash-consing backed by
/// a 4-byte-per-slot [`InternTable`], O(delta) rollback, and optional post-parse shrinking
/// via [`Self::finalize_special_index`].
#[derive(Clone, Debug)]
pub struct CompactNames {
    nodes: Vec<CompactName>,
    /// Flat UTF-8 byte buffer (invariant: every appended segment is valid UTF-8, either from
    /// `&str` or a sealed [`AsciiNameBytes`] witness).
    bytes: Vec<u8>,
    table: InternTable,
    lean_root: Option<u32>,
    lean_of_reduce_bool: Option<u32>,
    lean_of_reduce_nat: Option<u32>,
    lean_trust_compiler: Option<u32>,
    finalized: bool,
}

impl Default for CompactNames {
    fn default() -> Self {
        Self::new()
    }
}

impl PartialEq for CompactNames {
    fn eq(&self, other: &Self) -> bool {
        if self.nodes.len() != other.nodes.len() {
            return false;
        }
        if self.nodes == other.nodes && self.bytes == other.bytes {
            return true;
        }
        self.iter().eq(other.iter())
    }
}

impl Eq for CompactNames {}

impl CompactNames {
    /// Create a new [`CompactNames`] containing only `NameId::ANONYMOUS` at slot `0`.
    pub fn new() -> Self {
        Self::with_capacity(0)
    }

    /// Create a new [`CompactNames`] with upfront capacity hints.
    pub fn with_capacity(est_names: usize) -> Self {
        let mut nodes = Vec::with_capacity(est_names.max(1));
        nodes.push(CompactName {
            parent_and_tag: 0,
            a: 0,
            b: 0,
        });
        let bytes = Vec::with_capacity(est_names.saturating_mul(6));
        let table = InternTable::with_capacity(est_names);
        Self {
            nodes,
            bytes,
            table,
            lean_root: None,
            lean_of_reduce_bool: None,
            lean_of_reduce_nat: None,
            lean_trust_compiler: None,
            finalized: false,
        }
    }

    /// Fallibly pre-allocate a [`CompactNames`] table (short-circuiting remaining reservations
    /// after the first failure so adversarial inflated size hints never abort upfront).
    pub fn try_with_capacity(est_names: usize, preallocate_index: bool) -> (Self, bool) {
        let mut prealloc_failed = false;
        let mut nodes = Vec::new();
        if est_names > 0 && nodes.try_reserve(est_names).is_err() {
            prealloc_failed = true;
        }
        nodes.push(CompactName {
            parent_and_tag: 0,
            a: 0,
            b: 0,
        });
        let mut bytes = Vec::new();
        if !prealloc_failed
            && est_names > 0
            && bytes.try_reserve(est_names.saturating_mul(6)).is_err()
        {
            prealloc_failed = true;
        }
        let table = if !prealloc_failed && preallocate_index && est_names > 0 {
            match InternTable::try_with_capacity(est_names) {
                Ok(t) => t,
                Err(_) => {
                    prealloc_failed = true;
                    InternTable::default()
                }
            }
        } else {
            InternTable::default()
        };
        (
            Self {
                nodes,
                bytes,
                table,
                lean_root: None,
                lean_of_reduce_bool: None,
                lean_of_reduce_nat: None,
                lean_trust_compiler: None,
                finalized: false,
            },
            prealloc_failed,
        )
    }

    /// Fallibly pre-allocate a [`CompactNames`] table for exact snapshot decoding (`n_names >= 1`).
    pub fn try_with_snapshot_capacity(
        n_names: usize,
        est_bytes: usize,
    ) -> Result<Self, KernelError> {
        let bad = |msg: &str| KernelError::new("SNAPSHOT_CORRUPT", msg);
        if n_names == 0 {
            return Err(bad("snapshot names table missing root Anonymous entry"));
        }
        if n_names > MAX_NAME_ID_31BIT {
            return Err(bad("snapshot table exceeds u32 index capacity"));
        }
        let mut nodes = Vec::new();
        nodes
            .try_reserve_exact(n_names)
            .map_err(|_| bad("snapshot names allocation failed"))?;
        nodes.push(CompactName {
            parent_and_tag: 0,
            a: 0,
            b: 0,
        });
        let mut bytes = Vec::new();
        if est_bytes > 0 {
            let _ = bytes.try_reserve(est_bytes);
        }
        let table = InternTable::try_with_capacity(n_names)
            .map_err(|_| bad("snapshot name_table allocation failed"))?;
        Ok(Self {
            nodes,
            bytes,
            table,
            lean_root: None,
            lean_of_reduce_bool: None,
            lean_of_reduce_nat: None,
            lean_trust_compiler: None,
            finalized: false,
        })
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    #[inline]
    pub fn bytes_len(&self) -> usize {
        self.bytes.len()
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.nodes.capacity()
    }

    #[inline]
    pub fn bytes_capacity(&self) -> usize {
        self.bytes.capacity()
    }

    #[inline]
    pub fn index_len(&self) -> usize {
        self.table.len()
    }

    #[inline]
    pub fn has_excess_capacity(&self) -> bool {
        self.nodes.capacity() > self.nodes.len().saturating_mul(4).max(4_096)
            || self.bytes.capacity() > self.bytes.len().saturating_mul(4).max(16_384)
    }

    /// Fallibly reserve space for `additional_names` extra names (and ~6 bytes/name string storage).
    pub fn try_reserve(&mut self, additional_names: usize) -> Result<(), TryReserveError> {
        self.nodes.try_reserve(additional_names)?;
        self.bytes.try_reserve(additional_names.saturating_mul(6))?;
        Ok(())
    }

    /// Reserve explicit capacity for nodes and flat UTF-8 bytes.
    pub fn reserve(&mut self, additional_names: usize, additional_bytes: usize) {
        self.nodes.reserve(additional_names);
        self.bytes.reserve(additional_bytes);
    }

    /// Reclaim excessive geometric-growth tail capacity without altering logical contents.
    pub fn shrink_excess_capacity(&mut self) {
        let node_slack = (self.nodes.len() / 8).max(1024);
        if self.nodes.capacity() > self.nodes.len().saturating_add(node_slack) {
            self.nodes.shrink_to_fit();
        }
        let byte_slack = (self.bytes.len() / 8).max(4096);
        if self.bytes.capacity() > self.bytes.len().saturating_add(byte_slack) {
            self.bytes.shrink_to_fit();
        }
    }

    #[inline]
    fn record_decline_cache(&mut self, id: u32, parent: u32, sb: &[u8]) {
        if parent == 0 && sb == b"Lean" {
            self.lean_root = Some(id);
        } else if self.lean_root == Some(parent) {
            if sb == b"ofReduceBool" {
                self.lean_of_reduce_bool = Some(id);
            } else if sb == b"ofReduceNat" {
                self.lean_of_reduce_nat = Some(id);
            } else if sb == b"trustCompiler" {
                self.lean_trust_compiler = Some(id);
            }
        }
    }

    /// Zero-copy borrowed lookup of `NameId`.
    #[inline]
    pub fn get(&self, id: NameId) -> Option<NameRef<'_>> {
        let &node = self.nodes.get(id.0 as usize)?;
        if id.0 == 0 {
            return Some(NameRef::Anonymous);
        }
        if (node.parent_and_tag & NAME_NUM_BIT) != 0 {
            let parent = NameId(node.parent_and_tag & NAME_PARENT_MASK);
            let n = u64::from(node.a) | (u64::from(node.b) << 32);
            Some(NameRef::Num { parent, n })
        } else {
            let parent = NameId(node.parent_and_tag);
            let start = node.a as usize;
            let end = start + (node.b as usize);
            let s = std::str::from_utf8(&self.bytes[start..end])
                .expect("CompactNames stores valid UTF-8 segments");
            Some(NameRef::Str { parent, s })
        }
    }

    /// Owned [`NameNode`] lookup (allocates `Box<str>` for `Str` nodes).
    #[inline]
    pub fn get_node(&self, id: NameId) -> Option<NameNode> {
        self.get(id).map(NameRef::to_node)
    }

    /// Parent `NameId` of any non-anonymous name, or `None` for `Anonymous` / out-of-bounds.
    #[inline]
    pub fn parent_of(&self, id: NameId) -> Option<NameId> {
        if id.0 == 0 {
            return None;
        }
        let &node = self.nodes.get(id.0 as usize)?;
        Some(NameId(node.parent_and_tag & NAME_PARENT_MASK))
    }

    /// Iterate over all stored names (`0..self.len()`) as zero-copy [`NameRef`]s.
    #[inline]
    pub fn iter(&self) -> CompactNamesIter<'_> {
        CompactNamesIter {
            names: self,
            idx: 0,
        }
    }

    #[inline]
    pub fn is_decline_axiom(&self, name: NameId) -> bool {
        let id = Some(name.0);
        id == self.lean_of_reduce_bool
            || id == self.lean_of_reduce_nat
            || id == self.lean_trust_compiler
    }

    #[inline]
    pub fn is_reserved_quot_name(&self, name: NameId) -> bool {
        let Some((parent, seg)) = self.str_seg_bytes(name.0) else {
            return false;
        };
        if parent == 0 {
            return seg == b"Quot";
        }
        if !matches!(seg, b"mk" | b"lift" | b"ind") {
            return false;
        }
        matches!(self.str_seg_bytes(parent), Some((0, b"Quot")))
    }

    #[inline]
    pub fn is_last_seg_str(&self, name: NameId, expected: &str) -> bool {
        let Some(&node) = self.nodes.get(name.0 as usize) else {
            return false;
        };
        if name.0 == 0 || (node.parent_and_tag & NAME_NUM_BIT) != 0 {
            return false;
        }
        let eb = expected.as_bytes();
        let bytes = self.bytes.as_slice();
        node.b as usize == eb.len()
            && &bytes[node.a as usize..node.a as usize + node.b as usize] == eb
    }

    #[inline]
    pub fn str_seg_bytes(&self, id: u32) -> Option<(u32, &[u8])> {
        let &node = self.nodes.get(id as usize)?;
        if id == 0 || (node.parent_and_tag & NAME_NUM_BIT) != 0 {
            return None;
        }
        let start = node.a as usize;
        let len = node.b as usize;
        Some((node.parent_and_tag, &self.bytes[start..start + len]))
    }

    #[inline]
    pub fn matches_str_path(&self, id: u32, path: &[&str]) -> bool {
        let mut cur = id;
        for &seg in path.iter().rev() {
            let Some((parent, bytes)) = self.str_seg_bytes(cur) else {
                return false;
            };
            if bytes != seg.as_bytes() {
                return false;
            }
            cur = parent;
        }
        cur == 0
    }

    /// Single-pass leaf-prefiltered lookup of all `paths` against `self.nodes` without requiring
    /// a full parse-time name index (works even after [`Self::finalize_special_index`]).
    pub fn find_str_paths_indexed(&self, paths: &[&[&str]]) -> Vec<(usize, u32)> {
        let mut leaf_buckets: FxHashMap<&[u8], Vec<usize>> = FxHashMap::default();
        let mut len_mask = 0u64;
        for (pi, &path) in paths.iter().enumerate() {
            if let Some(&leaf) = path.last() {
                let lb = leaf.as_bytes();
                len_mask |= 1u64 << lb.len().min(63);
                leaf_buckets.entry(lb).or_default().push(pi);
            }
        }
        let bytes = self.bytes.as_slice();
        let mut matched = Vec::with_capacity(paths.len());
        for id in 1..self.nodes.len() {
            let node = self.nodes[id];
            if (node.parent_and_tag & NAME_NUM_BIT) != 0 {
                continue;
            }
            let len = node.b as usize;
            if (len_mask & (1u64 << len.min(63))) == 0 {
                continue;
            }
            let start = node.a as usize;
            let seg = &bytes[start..start + len];
            if let Some(candidates) = leaf_buckets.get(seg) {
                for &pi in candidates {
                    if self.matches_str_path(id as u32, paths[pi]) {
                        matched.push((pi, id as u32));
                        break;
                    }
                }
            }
        }
        matched
    }

    /// Read-only O(1) lookup for a hierarchical `Str` segment child without mutating the table.
    #[inline]
    pub fn lookup_str(&self, parent: NameId, s: &str) -> Option<NameId> {
        let sb = s.as_bytes();
        let hash = hash_name_str_bytes(parent.0, sb);
        let nodes = &self.nodes;
        let bytes = self.bytes.as_slice();
        self.table
            .find(hash, |slot| {
                let n = nodes[slot as usize];
                n.parent_and_tag == parent.0
                    && n.b as usize == sb.len()
                    && &bytes[n.a as usize..n.a as usize + n.b as usize] == sb
            })
            .map(NameId)
    }

    /// Read-only hierarchical path lookup (e.g. `&["Nat", "add"]`).
    #[inline]
    pub fn lookup_path(&self, path: &[&str]) -> Option<NameId> {
        let mut cur = NameId::ANONYMOUS;
        for &seg in path {
            cur = self.lookup_str(cur, seg)?;
        }
        Some(cur)
    }

    /// Internal UTF-8-validated byte-slice interner shared by [`Self::try_intern_str`] and
    /// [`Self::try_intern_ascii`]. Callers MUST only pass valid UTF-8 byte slices.
    #[inline(always)]
    fn try_intern_utf8_bytes(
        &mut self,
        parent: NameId,
        sb: &[u8],
        max_names: usize,
    ) -> Result<NameId, KernelError> {
        debug_assert!(!self.finalized, "cannot intern into finalized CompactNames");
        let max_names = max_names.min(MAX_NAME_ID_31BIT);
        if (parent.0 as usize) >= self.nodes.len() {
            return Err(KernelError::new(
                "INVALID_NAME",
                format!("parent NameId({}) out of bounds", parent.0),
            ));
        }
        let hash = hash_name_str_bytes(parent.0, sb);
        let nodes = &self.nodes;
        let bytes = self.bytes.as_slice();
        let empty_idx = match self.table.find_or_slot(hash, |slot| {
            let n = nodes[slot as usize];
            n.parent_and_tag == parent.0
                && n.b as usize == sb.len()
                && &bytes[n.a as usize..n.a as usize + n.b as usize] == sb
        }) {
            Ok(existing) => return Ok(NameId(existing)),
            Err(idx) => idx,
        };

        let next_id = self.nodes.len();
        let can_append_bytes = self
            .bytes
            .len()
            .checked_add(sb.len())
            .is_some_and(|end| end <= u32::MAX as usize)
            && u32::try_from(sb.len()).is_ok();
        if next_id >= max_names || !can_append_bytes {
            return Err(KernelError::new(
                "DECLINED_LIMIT",
                if next_id >= max_names {
                    if max_names == MAX_NAME_ID_28BIT {
                        format!("name count {next_id} exceeds 28-bit index limit")
                    } else {
                        format!("name count {next_id} exceeds 31-bit index limit")
                    }
                } else {
                    "name string buffer exceeds 32-bit byte offset limit".to_string()
                },
            ));
        }

        let start = self.bytes.len() as u32;
        let len = sb.len() as u32;
        self.bytes.extend_from_slice(sb);
        self.nodes.push(CompactName {
            parent_and_tag: parent.0,
            a: start,
            b: len,
        });
        let id = next_id as u32;
        let nodes = &self.nodes;
        let bytes = self.bytes.as_slice();
        self.table
            .insert_at_or_grow(empty_idx, hash, id, |slot| rehash_node(nodes, bytes, slot));
        self.record_decline_cache(id, parent.0, sb);
        Ok(NameId(id))
    }

    /// Checked hash-consing for a `Str` name segment with explicit `max_names` ceiling.
    #[inline]
    pub fn try_intern_str(
        &mut self,
        parent: NameId,
        s: &str,
        max_names: usize,
    ) -> Result<NameId, KernelError> {
        self.try_intern_utf8_bytes(parent, s.as_bytes(), max_names)
    }

    /// Checked hash-consing for a sealed pure-ASCII [`AsciiNameBytes`] segment without
    /// re-running `std::str::from_utf8`.
    #[inline]
    pub fn try_intern_ascii(
        &mut self,
        parent: NameId,
        s: AsciiNameBytes<'_>,
        max_names: usize,
    ) -> Result<NameId, KernelError> {
        self.try_intern_utf8_bytes(parent, s.as_bytes(), max_names)
    }

    /// Checked hash-consing for a `Num` name segment with explicit `max_names` ceiling.
    #[inline]
    pub fn try_intern_num(
        &mut self,
        parent: NameId,
        n: u64,
        max_names: usize,
    ) -> Result<NameId, KernelError> {
        debug_assert!(!self.finalized, "cannot intern into finalized CompactNames");
        let max_names = max_names.min(MAX_NAME_ID_31BIT);
        if (parent.0 as usize) >= self.nodes.len() {
            return Err(KernelError::new(
                "INVALID_NAME",
                format!("parent NameId({}) out of bounds", parent.0),
            ));
        }
        let tagged_parent = parent.0 | NAME_NUM_BIT;
        let lo = n as u32;
        let hi = (n >> 32) as u32;
        let hash = hash_name_num(parent.0, n);
        let nodes = &self.nodes;
        let empty_idx = match self.table.find_or_slot(hash, |slot| {
            let node = nodes[slot as usize];
            node.parent_and_tag == tagged_parent && node.a == lo && node.b == hi
        }) {
            Ok(existing) => return Ok(NameId(existing)),
            Err(idx) => idx,
        };

        let next_id = self.nodes.len();
        if next_id >= max_names {
            return Err(KernelError::new(
                "DECLINED_LIMIT",
                if max_names == MAX_NAME_ID_28BIT {
                    format!("name count {next_id} exceeds 28-bit index limit")
                } else {
                    format!("name count {next_id} exceeds 31-bit index limit")
                },
            ));
        }

        self.nodes.push(CompactName {
            parent_and_tag: tagged_parent,
            a: lo,
            b: hi,
        });
        let id = next_id as u32;
        let nodes = &self.nodes;
        let bytes = self.bytes.as_slice();
        self.table
            .insert_at_or_grow(empty_idx, hash, id, |slot| rehash_node(nodes, bytes, slot));
        Ok(NameId(id))
    }

    /// Zero-allocation-on-hit interning for a `Str` name segment.
    #[inline]
    pub fn intern_str(&mut self, parent: NameId, s: &str) -> NameId {
        debug_assert!((parent.0 as usize) < self.nodes.len());
        self.try_intern_str(parent, s, MAX_NAME_ID_31BIT)
            .expect("CompactNames::intern_str capacity exceeded")
    }

    /// Zero-allocation-on-hit interning for a sealed pure-ASCII name segment.
    #[inline]
    pub fn intern_ascii(&mut self, parent: NameId, s: AsciiNameBytes<'_>) -> NameId {
        debug_assert!((parent.0 as usize) < self.nodes.len());
        self.try_intern_ascii(parent, s, MAX_NAME_ID_31BIT)
            .expect("CompactNames::intern_ascii capacity exceeded")
    }

    /// Intern a `Num` name segment.
    #[inline]
    pub fn intern_num(&mut self, parent: NameId, n: u64) -> NameId {
        debug_assert!((parent.0 as usize) < self.nodes.len());
        self.try_intern_num(parent, n, MAX_NAME_ID_31BIT)
            .expect("CompactNames::intern_num capacity exceeded")
    }

    /// Intern an owned [`NameNode`].
    #[inline]
    pub fn intern_node(&mut self, node: NameNode) -> NameId {
        match node {
            NameNode::Anonymous => NameId::ANONYMOUS,
            NameNode::Str { parent, s } => self.intern_str(parent, &s),
            NameNode::Num { parent, n } => self.intern_num(parent, n),
        }
    }

    /// Append and validate a unique `Str` entry during `.flksnap` decoding, rejecting
    /// out-of-order parents (`parent >= next_id`), duplicates, or index/offset overflow.
    pub fn push_unique_snapshot_str(
        &mut self,
        parent: NameId,
        s: &str,
    ) -> Result<NameId, KernelError> {
        let bad = |msg: &str| KernelError::new("SNAPSHOT_CORRUPT", msg);
        let next_id = self.nodes.len();
        if (parent.0 as usize) >= next_id {
            return Err(bad("out-of-order or out-of-bounds name parent in snapshot"));
        }
        let sb = s.as_bytes();
        let hash = hash_name_str_bytes(parent.0, sb);
        let nodes = &self.nodes;
        let bytes = self.bytes.as_slice();
        let empty_idx = match self.table.find_or_slot(hash, |slot| {
            let n = nodes[slot as usize];
            n.parent_and_tag == parent.0
                && n.b as usize == sb.len()
                && &bytes[n.a as usize..n.a as usize + n.b as usize] == sb
        }) {
            Ok(_) => return Err(bad("duplicate name entry in snapshot")),
            Err(idx) => idx,
        };
        let can_append_bytes = self
            .bytes
            .len()
            .checked_add(sb.len())
            .is_some_and(|end| end <= u32::MAX as usize)
            && u32::try_from(sb.len()).is_ok();
        if next_id >= MAX_NAME_ID_31BIT || !can_append_bytes {
            return Err(bad("snapshot table exceeds u32 index capacity"));
        }
        let start = self.bytes.len() as u32;
        let len = sb.len() as u32;
        self.bytes.extend_from_slice(sb);
        self.nodes.push(CompactName {
            parent_and_tag: parent.0,
            a: start,
            b: len,
        });
        let id = next_id as u32;
        let nodes = &self.nodes;
        let bytes = self.bytes.as_slice();
        self.table
            .insert_at_or_grow(empty_idx, hash, id, |slot| rehash_node(nodes, bytes, slot));
        self.record_decline_cache(id, parent.0, sb);
        Ok(NameId(id))
    }

    /// Append and validate a unique `Num` entry during `.flksnap` decoding, rejecting
    /// out-of-order parents (`parent >= next_id`), duplicates, or index overflow.
    pub fn push_unique_snapshot_num(
        &mut self,
        parent: NameId,
        n: u64,
    ) -> Result<NameId, KernelError> {
        let bad = |msg: &str| KernelError::new("SNAPSHOT_CORRUPT", msg);
        let next_id = self.nodes.len();
        if (parent.0 as usize) >= next_id {
            return Err(bad("out-of-order or out-of-bounds name parent in snapshot"));
        }
        let tagged_parent = parent.0 | NAME_NUM_BIT;
        let lo = n as u32;
        let hi = (n >> 32) as u32;
        let hash = hash_name_num(parent.0, n);
        let nodes = &self.nodes;
        let empty_idx = match self.table.find_or_slot(hash, |slot| {
            let node = nodes[slot as usize];
            node.parent_and_tag == tagged_parent && node.a == lo && node.b == hi
        }) {
            Ok(_) => return Err(bad("duplicate name entry in snapshot")),
            Err(idx) => idx,
        };
        if next_id >= MAX_NAME_ID_31BIT {
            return Err(bad("snapshot table exceeds u32 index capacity"));
        }
        self.nodes.push(CompactName {
            parent_and_tag: tagged_parent,
            a: lo,
            b: hi,
        });
        let id = next_id as u32;
        let nodes = &self.nodes;
        let bytes = self.bytes.as_slice();
        self.table
            .insert_at_or_grow(empty_idx, hash, id, |slot| rehash_node(nodes, bytes, slot));
        Ok(NameId(id))
    }

    /// Ensure the full interning index covers every stored node (no-op unless
    /// [`Self::finalize_special_index`] was previously called).
    pub fn ensure_fully_indexed(&mut self) {
        if !self.finalized {
            return;
        }
        let mut table = InternTable::with_capacity(self.nodes.len());
        let nodes = &self.nodes;
        let bytes = self.bytes.as_slice();
        for id in 1..nodes.len() as u32 {
            let h = rehash_node(nodes, bytes, id);
            table.insert_unique(h, id, |slot| rehash_node(nodes, bytes, slot));
        }
        self.table = table;
        self.finalized = false;
    }

    /// Strict O(delta) rollback back to `(names_len, bytes_len)`, removing entries `>= names_len`
    /// from the open-addressing `InternTable` via backward-shift deletion and reclaiming
    /// outlier capacity spikes without tombstones or dangling byte slices.
    pub fn rollback(&mut self, names_len: usize, bytes_len: usize) {
        debug_assert!(!self.finalized, "cannot rollback finalized CompactNames");
        assert!(
            names_len >= 1 && names_len <= self.nodes.len(),
            "CompactNames::rollback names_len ({names_len}) out of bounds (1..={})",
            self.nodes.len()
        );
        assert!(
            bytes_len <= self.bytes.len()
                && (bytes_len == self.bytes.len() || (self.bytes[bytes_len] & 0xC0) != 0x80),
            "CompactNames::rollback bytes_len ({bytes_len}) out of bounds (<= {})",
            self.bytes.len()
        );

        let old_len = self.nodes.len();
        let nodes = &self.nodes;
        let bytes = self.bytes.as_slice();
        self.table.rollback_range(
            1,
            names_len,
            old_len,
            |_| true,
            |slot| rehash_node(nodes, bytes, slot),
        );

        self.nodes.truncate(names_len);
        self.bytes.truncate(bytes_len);

        if self.lean_root.is_some_and(|id| (id as usize) >= names_len) {
            self.lean_root = None;
        }
        if self
            .lean_of_reduce_bool
            .is_some_and(|id| (id as usize) >= names_len)
        {
            self.lean_of_reduce_bool = None;
        }
        if self
            .lean_of_reduce_nat
            .is_some_and(|id| (id as usize) >= names_len)
        {
            self.lean_of_reduce_nat = None;
        }
        if self
            .lean_trust_compiler
            .is_some_and(|id| (id as usize) >= names_len)
        {
            self.lean_trust_compiler = None;
        }

        let node_max = names_len
            .saturating_add(names_len / 2)
            .saturating_add(16_384);
        if self.nodes.capacity() > node_max {
            let target = names_len
                .saturating_add(names_len / 4)
                .saturating_add(16_384);
            self.nodes.shrink_to(target);
        }
        let byte_max = bytes_len
            .saturating_add(bytes_len / 2)
            .saturating_add(98_304);
        if self.bytes.capacity() > byte_max {
            let target = bytes_len
                .saturating_add(bytes_len / 4)
                .saturating_add(98_304);
            self.bytes.shrink_to(target);
        }
    }

    /// Replace the full parse-time deduplication table with a tiny index containing only
    /// `keep_ids` (e.g., `SPECIAL_PATHS` prefixes + inductive `rec`/`rec_*` children),
    /// releasing tens of MiB before Phase-2 verification starts.
    pub fn finalize_special_index(&mut self, keep_ids: &[u32], shrink_excess: bool) {
        let mut special_table = if keep_ids.is_empty() {
            InternTable::default()
        } else {
            InternTable::with_capacity(keep_ids.len())
        };
        let nodes = &self.nodes;
        let bytes = self.bytes.as_slice();
        for &id in keep_ids {
            if let Some((parent, seg)) = self.str_seg_bytes(id) {
                let hash = hash_name_str_bytes(parent, seg);
                if let Err(empty_idx) = special_table.find_or_slot(hash, |existing| existing == id)
                {
                    special_table.insert_at_or_grow(empty_idx, hash, id, |slot| {
                        rehash_node(nodes, bytes, slot)
                    });
                }
            }
        }
        self.table = special_table;
        self.finalized = true;
        if shrink_excess {
            self.nodes.shrink_to_fit();
            self.bytes.shrink_to_fit();
        }
    }

    /// Format a `NameId` as a dot-separated Lean name string (for diagnostics).
    #[cold]
    pub fn format_name(&self, id: NameId) -> String {
        if id == NameId::ANONYMOUS {
            return "[anonymous]".to_string();
        }
        let mut parts: Vec<String> = Vec::new();
        let mut cur = id;
        let mut guard = 0usize;
        while cur != NameId::ANONYMOUS && guard < 1024 {
            guard += 1;
            match self.get(cur) {
                Some(NameRef::Anonymous) | None => break,
                Some(NameRef::Str { parent, s }) => {
                    parts.push(s.to_string());
                    cur = parent;
                }
                Some(NameRef::Num { parent, n }) => {
                    parts.push(n.to_string());
                    cur = parent;
                }
            }
        }
        if parts.is_empty() {
            return "[anonymous]".to_string();
        }
        parts.reverse();
        parts.join(".")
    }
}

/// Iterator over all entries in [`CompactNames`] yielding zero-copy [`NameRef`]s.
pub struct CompactNamesIter<'a> {
    names: &'a CompactNames,
    idx: usize,
}

impl<'a> Iterator for CompactNamesIter<'a> {
    type Item = NameRef<'a>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.idx >= self.names.nodes.len() {
            return None;
        }
        let id = NameId(self.idx as u32);
        self.idx += 1;
        self.names.get(id)
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.names.nodes.len().saturating_sub(self.idx);
        (rem, Some(rem))
    }
}

impl ExactSizeIterator for CompactNamesIter<'_> {}
impl std::iter::FusedIterator for CompactNamesIter<'_> {}

impl<'a> IntoIterator for &'a CompactNames {
    type Item = NameRef<'a>;
    type IntoIter = CompactNamesIter<'a>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_name_is_strictly_12_bytes() {
        assert_eq!(std::mem::size_of::<CompactName>(), 12);
    }

    #[test]
    fn dedup_str_and_num_roundtrip_and_queries() {
        let mut names = CompactNames::new();
        assert_eq!(names.len(), 1);
        assert!(!names.is_empty());
        assert_eq!(names.get(NameId::ANONYMOUS), Some(NameRef::Anonymous));
        assert_eq!(names.get_node(NameId::ANONYMOUS), Some(NameNode::Anonymous));
        assert_eq!(names.format_name(NameId::ANONYMOUS), "[anonymous]");

        let n_nat = names.intern_str(NameId::ANONYMOUS, "Nat");
        assert_eq!(names.intern_str(NameId::ANONYMOUS, "Nat"), n_nat);
        assert_eq!(
            names.intern_node(NameNode::Str {
                parent: NameId::ANONYMOUS,
                s: "Nat".into()
            }),
            n_nat
        );

        let n_add = names.intern_str(n_nat, "add");
        let n_42 = names.intern_num(n_add, 42);
        let n_max = names.intern_num(n_add, u64::MAX);
        assert_eq!(names.intern_num(n_add, 42), n_42);
        assert_eq!(names.intern_num(n_add, u64::MAX), n_max);
        assert_eq!(
            names.intern_node(NameNode::Num {
                parent: n_add,
                n: u64::MAX
            }),
            n_max
        );
        assert_ne!(n_42, n_max);

        assert_eq!(
            names.get(n_add),
            Some(NameRef::Str {
                parent: n_nat,
                s: "add"
            })
        );
        assert_eq!(
            names.get(n_max),
            Some(NameRef::Num {
                parent: n_add,
                n: u64::MAX
            })
        );
        assert_eq!(names.format_name(n_42), "Nat.add.42");
        assert_eq!(names.format_name(n_max), format!("Nat.add.{}", u64::MAX));
        assert_eq!(names.lookup_path(&["Nat", "add"]), Some(n_add));
        assert_eq!(names.lookup_str(n_nat, "add"), Some(n_add));
        assert_eq!(names.lookup_str(n_nat, "missing"), None);
        assert!(names.is_last_seg_str(n_add, "add"));
        assert!(!names.is_last_seg_str(n_add, "sub"));
        assert!(!names.is_last_seg_str(n_42, "42"));
        assert!(names.matches_str_path(n_add.0, &["Nat", "add"]));
        assert!(!names.matches_str_path(n_add.0, &["add"]));
        assert!(!names.matches_str_path(n_42.0, &["Nat", "add", "42"]));

        // Decline axiom + reserved Quot helpers
        let n_lean = names.intern_str(NameId::ANONYMOUS, "Lean");
        let n_tc = names.intern_str(n_lean, "trustCompiler");
        let n_rb = names.intern_str(n_lean, "ofReduceBool");
        let n_rn = names.intern_str(n_lean, "ofReduceNat");
        let n_other = names.intern_str(n_lean, "Expr");
        assert!(names.is_decline_axiom(n_tc));
        assert!(names.is_decline_axiom(n_rb));
        assert!(names.is_decline_axiom(n_rn));
        assert!(!names.is_decline_axiom(n_lean));
        assert!(!names.is_decline_axiom(n_other));

        let n_quot = names.intern_str(NameId::ANONYMOUS, "Quot");
        let n_qmk = names.intern_str(n_quot, "mk");
        let n_qlift = names.intern_str(n_quot, "lift");
        let n_qind = names.intern_str(n_quot, "ind");
        let n_qother = names.intern_str(n_quot, "sound");
        assert!(names.is_reserved_quot_name(n_quot));
        assert!(names.is_reserved_quot_name(n_qmk));
        assert!(names.is_reserved_quot_name(n_qlift));
        assert!(names.is_reserved_quot_name(n_qind));
        assert!(!names.is_reserved_quot_name(n_qother));
        assert!(!names.is_reserved_quot_name(n_nat));

        // ExactSizeIterator roundtrip
        let collected: Vec<NameRef<'_>> = names.iter().collect();
        assert_eq!(collected.len(), names.len());
        assert_eq!(collected[0], NameRef::Anonymous);
        assert_eq!(
            collected[n_add.0 as usize],
            NameRef::Str {
                parent: n_nat,
                s: "add"
            }
        );
    }

    #[test]
    fn rollback_restores_nodes_bytes_table_decline_cache_and_allows_reintern() {
        let mut names = CompactNames::new();
        let n_base = names.intern_str(NameId::ANONYMOUS, "Base");
        let n_base_child = names.intern_str(n_base, "child");
        let n_base_num = names.intern_num(n_base, 7);

        let ckpt_len = names.len();
        let ckpt_bytes = names.bytes_len();

        // Intern a burst including `Lean.trustCompiler` and unicode strings, then roll back.
        let n_lean = names.intern_str(NameId::ANONYMOUS, "Lean");
        let n_tc = names.intern_str(n_lean, "trustCompiler");
        let n_uni = names.intern_str(n_base, "α_β_🚀");
        let mut spike_ids = Vec::new();
        for i in 0..40_000u32 {
            spike_ids.push(names.intern_str(n_base, &format!("ephemeral_{i}")));
        }
        assert!(names.is_decline_axiom(n_tc));
        let peak_cap = names.capacity();
        let peak_bytes_cap = names.bytes_capacity();
        assert!(peak_cap >= 40_000);

        names.rollback(ckpt_len, ckpt_bytes);
        assert_eq!(names.len(), ckpt_len);
        assert_eq!(names.bytes_len(), ckpt_bytes);
        assert_eq!(names.index_len(), ckpt_len - 1);
        assert!(names.capacity() < peak_cap);
        assert!(names.bytes_capacity() < peak_bytes_cap);

        // Rolled-back names & decline cache must be completely purged.
        assert_eq!(names.lookup_path(&["Lean", "trustCompiler"]), None);
        assert_eq!(names.lookup_str(n_base, "α_β_🚀"), None);
        assert!(!names.is_decline_axiom(n_tc));
        assert_eq!(names.get(n_uni), None);

        // Re-interning an unrelated name at the recycled ID must NOT inherit stale decline cache.
        let n_reused1 = names.intern_str(NameId::ANONYMOUS, "SafeMod");
        let n_reused2 = names.intern_str(n_reused1, "SafeThm");
        assert_eq!(n_reused1, n_lean);
        assert_eq!(n_reused2, n_tc);
        assert!(!names.is_decline_axiom(n_reused2));

        // Base entries must remain intact and resolve to their original IDs.
        assert_eq!(names.lookup_path(&["Base", "child"]), Some(n_base_child));
        assert_eq!(names.intern_num(n_base, 7), n_base_num);

        // Re-rollback and verify exact ID reproducibility when re-interning Lean.trustCompiler.
        names.rollback(ckpt_len, ckpt_bytes);
        let n_lean_2 = names.intern_str(NameId::ANONYMOUS, "Lean");
        let n_tc_2 = names.intern_str(n_lean_2, "trustCompiler");
        assert_eq!(n_lean_2, n_lean);
        assert_eq!(n_tc_2, n_tc);
        assert!(names.is_decline_axiom(n_tc_2));
    }

    #[test]
    fn checked_bounds_reject_oob_parent_and_max_names_without_mutation() {
        let mut names = CompactNames::new();
        let n_a = names.try_intern_str(NameId::ANONYMOUS, "A", 4).unwrap();
        let n_b = names.try_intern_num(n_a, 1, 4).unwrap();
        let n_c = names.try_intern_str(n_a, "C", 4).unwrap();
        assert_eq!(names.len(), 4);

        // Out-of-bounds parent must be rejected with INVALID_NAME.
        assert_eq!(
            names.try_intern_str(NameId(99), "x", 16).unwrap_err().code,
            "INVALID_NAME"
        );
        assert_eq!(
            names.try_intern_num(NameId(99), 1, 16).unwrap_err().code,
            "INVALID_NAME"
        );

        // At ceiling `max_names = 4`, existing entries STILL deduplicate cleanly,
        // while brand-new entries return DECLINED_LIMIT without mutating state.
        assert_eq!(
            names.try_intern_str(NameId::ANONYMOUS, "A", 4).unwrap(),
            n_a
        );
        assert_eq!(names.try_intern_num(n_a, 1, 4).unwrap(), n_b);
        assert_eq!(names.try_intern_str(n_a, "C", 4).unwrap(), n_c);
        let bytes_before = names.bytes_len();
        assert_eq!(
            names.try_intern_str(n_a, "D", 4).unwrap_err().code,
            "DECLINED_LIMIT"
        );
        assert_eq!(
            names.try_intern_num(n_a, 2, 4).unwrap_err().code,
            "DECLINED_LIMIT"
        );
        assert_eq!(names.len(), 4);
        assert_eq!(names.bytes_len(), bytes_before);
    }

    #[test]
    fn finalize_special_index_retains_kept_paths_and_shrinks() {
        let mut names = CompactNames::new();
        names.reserve(16_384, 65_536);
        let n_nat = names.intern_str(NameId::ANONYMOUS, "Nat");
        let n_rec = names.intern_str(n_nat, "rec");
        let n_other = names.intern_str(n_nat, "unrelated");
        for i in 0..500u32 {
            names.intern_str(n_other, &format!("sym_{i}"));
        }

        // Pass duplicate keep IDs to verify deduplication during special-index rebuild.
        names.finalize_special_index(&[n_nat.0, n_rec.0, n_nat.0, 0, u32::MAX], true);
        assert_eq!(names.index_len(), 2);
        assert_eq!(names.lookup_path(&["Nat", "rec"]), Some(n_rec));
        assert_eq!(names.lookup_str(n_nat, "unrelated"), None);
        // Path scanning without index still finds every node.
        let found = names.find_str_paths_indexed(&[&["Nat", "unrelated"]]);
        assert_eq!(found, vec![(0, n_other.0)]);
        assert!(names.capacity() <= 1024);
        assert!(names.bytes_capacity() <= 8192);

        // `ensure_fully_indexed` restores full O(1) lookup.
        names.ensure_fully_indexed();
        assert_eq!(names.lookup_str(n_nat, "unrelated"), Some(n_other));
        assert_eq!(names.index_len(), names.len() - 1);
    }

    #[test]
    fn ascii_name_bytes_swar_scanners_and_compact_names_parity() {
        // 1. `try_from_ascii`: lengths 0..=25 (8-byte chunks + 0..7 tail) and high-bit rejection at every offset.
        for len in 0..=25usize {
            let valid: Vec<u8> = (0..len).map(|i| b'a' + (i as u8 % 26)).collect();
            let witness = AsciiNameBytes::try_from_ascii(&valid).expect("pure ASCII must succeed");
            assert_eq!(witness.as_bytes(), valid.as_slice());
            for bad_pos in 0..len {
                let mut invalid = valid.clone();
                invalid[bad_pos] = 0x80;
                assert_eq!(
                    AsciiNameBytes::try_from_ascii(&invalid),
                    None,
                    "0x80 at offset {bad_pos} (len {len}) must fail"
                );
                invalid[bad_pos] = 0xFF;
                assert_eq!(AsciiNameBytes::try_from_ascii(&invalid), None);
            }
        }

        // 2. `scan_json_str_64`: empty, short, chunk-boundary, tail-boundary, and rejection of
        //    control chars, backslash escapes, non-ASCII bytes, and wrong trailers.
        let make_win = |s_start: usize, payload: &[u8], trailer: &[u8; 4]| -> [u8; 64] {
            let mut w = [b' '; 64];
            w[s_start..s_start + payload.len()].copy_from_slice(payload);
            w[s_start + payload.len()..s_start + payload.len() + 4].copy_from_slice(trailer);
            w
        };
        for &s_start in &[0usize, 17, 25, 28] {
            for len in [
                0usize,
                1,
                7,
                8,
                9,
                15,
                16,
                24,
                60usize.saturating_sub(s_start),
            ] {
                if s_start + len + 4 > 64 {
                    continue;
                }
                let payload: Vec<u8> = (0..len).map(|i| b'A' + (i as u8 % 26)).collect();
                let w = make_win(s_start, &payload, b"\"}}\n");
                let (got, q_off) = AsciiNameBytes::scan_json_str_64(&w, s_start)
                    .expect("valid ASCII JSON string ending in \"}}\\n must succeed");
                assert_eq!(got.as_bytes(), payload.as_slice());
                assert_eq!(q_off, s_start + len);

                // Wrong trailer must fail (`\r` instead of `\n`).
                let w_bad_tr = make_win(s_start, &payload, b"\"}}\r");
                assert_eq!(AsciiNameBytes::scan_json_str_64(&w_bad_tr, s_start), None);

                // Control char (`0x1F`), backslash (`\\`), and non-ASCII (`0x80`/`0xC3`) must fail.
                if len > 0 {
                    for &bad_byte in &[0x00u8, 0x1F, b'\\', 0x80, 0xC3, 0xFF] {
                        let mut p_bad = payload.clone();
                        p_bad[len / 2] = bad_byte;
                        let wb = make_win(s_start, &p_bad, b"\"}}\n");
                        assert_eq!(
                            AsciiNameBytes::scan_json_str_64(&wb, s_start),
                            None,
                            "byte 0x{bad_byte:02x} at len={len} s_start={s_start} must bail"
                        );
                    }
                }
            }
        }

        // 3. `CompactNames::{intern_ascii, try_intern_ascii}` parity with `intern_str`,
        //    dedup, decline-axiom cache, Unicode coexistence, and rollback.
        let mut names = CompactNames::new();
        let w_lean = AsciiNameBytes::try_from_ascii(b"Lean").unwrap();
        let w_tc = AsciiNameBytes::try_from_ascii(b"trustCompiler").unwrap();
        let n_lean = names.intern_ascii(NameId::ANONYMOUS, w_lean);
        assert_eq!(names.intern_str(NameId::ANONYMOUS, "Lean"), n_lean);
        let n_uni = names.intern_str(n_lean, "αβγ");
        let ckpt_len = names.len();
        let ckpt_bytes = names.bytes_len();
        let n_tc = names.try_intern_ascii(n_lean, w_tc, 16).unwrap();
        assert!(names.is_decline_axiom(n_tc));
        assert_eq!(
            names.get(n_tc),
            Some(NameRef::Str {
                parent: n_lean,
                s: "trustCompiler"
            })
        );
        assert_eq!(
            names.get(n_uni),
            Some(NameRef::Str {
                parent: n_lean,
                s: "αβγ"
            })
        );
        names.rollback(ckpt_len, ckpt_bytes);
        assert!(!names.is_decline_axiom(n_tc));
        assert_eq!(names.lookup_str(n_lean, "αβγ"), Some(n_uni));
    }

    #[test]
    fn hash_name_str_bytes_matches_byte_loop_all_lengths() {
        fn reference_hash(parent: u32, bytes: &[u8]) -> u64 {
            let mut h = (u64::from(parent) << 32) ^ (bytes.len() as u64) ^ 0x517c_c1b7_2722_0a95;
            let (chunks, remainder) = bytes.as_chunks::<8>();
            for &chunk in chunks {
                h = (h ^ u64::from_le_bytes(chunk)).wrapping_mul(0x517c_c1b7_2722_0a95);
            }
            if !remainder.is_empty() {
                let mut tail = 0u64;
                for (i, &b) in remainder.iter().enumerate() {
                    tail |= u64::from(b) << (i * 8);
                }
                h = (h ^ tail).wrapping_mul(0x517c_c1b7_2722_0a95);
            }
            mix64(h)
        }
        let sample: Vec<u8> = (0u8..32)
            .map(|i| i.wrapping_mul(37).wrapping_add(11))
            .collect();
        for parent in [0u32, 1, 42, 1_234_567, u32::MAX] {
            for len in 0..=sample.len() {
                let slice = &sample[..len];
                assert_eq!(
                    hash_name_str_bytes(parent, slice),
                    reference_hash(parent, slice),
                    "hash mismatch for parent={parent} len={len}"
                );
            }
        }
    }
}
