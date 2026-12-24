//! Snapshot stripe SHA-256 hashing, integrity-root computation, and header/TOC parsing.
use super::*;

/// Compute 16 MiB (or custom `stripe_size`) SHA-256 digests over `payload`.
/// Parallelized via `std::thread::scope` when `native-io` is enabled and `stripes > 1 && threads > 1`.
pub(super) fn compute_stripe_digests(
    payload: &[u8],
    stripe_size: usize,
    threads: usize,
) -> Vec<[u8; 32]> {
    let stripe_count = payload.len().div_ceil(stripe_size).max(1);
    let hash_one = |idx: usize| -> [u8; 32] {
        let start = idx.saturating_mul(stripe_size).min(payload.len());
        let end = start.saturating_add(stripe_size).min(payload.len());
        let mut h = Sha256::new();
        h.update(&payload[start..end]);
        h.finalize()
    };

    #[cfg(feature = "native-io")]
    {
        let eff = threads.clamp(1, 64).min(stripe_count);
        if eff > 1 {
            let mut out = vec![[0u8; 32]; stripe_count];
            let next = AtomicUsize::new(0);
            let out_lock = Mutex::new(&mut out);
            let mut results: Vec<Vec<(usize, [u8; 32])>> = Vec::with_capacity(eff);
            std::thread::scope(|scope| {
                let mut joins = Vec::with_capacity(eff);
                for _ in 0..eff {
                    let next = &next;
                    joins.push(scope.spawn(move || {
                        let mut local = Vec::new();
                        loop {
                            let idx = next.fetch_add(1, Ordering::Relaxed);
                            if idx >= stripe_count {
                                break;
                            }
                            local.push((idx, hash_one(idx)));
                        }
                        local
                    }));
                }
                let mut panic_payload = None;
                for j in joins {
                    match j.join() {
                        Ok(part) => results.push(part),
                        Err(payload) => {
                            if panic_payload.is_none() {
                                panic_payload = Some(payload);
                            }
                        }
                    }
                }
                if let Some(payload) = panic_payload {
                    std::panic::resume_unwind(payload);
                }
            });
            let dst = out_lock.into_inner().expect("stripe lock");
            for part in results {
                for (idx, dig) in part {
                    dst[idx] = dig;
                }
            }
            return out;
        }
    }
    #[cfg(not(feature = "native-io"))]
    {
        let _ = threads;
    }

    let mut out = Vec::with_capacity(stripe_count);
    for idx in 0..stripe_count {
        out.push(hash_one(idx));
    }
    out
}

/// Single-level unkeyed SHA-256 integrity digest over header prefix, TOC, and stripe digests.
/// Detects accidental corruption/truncation (not cryptographic authentication against forgery).
pub(super) fn compute_integrity_root(
    version: u32,
    header_prefix: &[u8; 48],
    toc_bytes: &[u8],
    stripes: &[[u8; 32]],
) -> [u8; 32] {
    let domain_tag = match version {
        SNAPSHOT_FORMAT_VERSION => MERKLE_DOMAIN_TAG_V1,
        SNAPSHOT_FORMAT_VERSION_V2 => MERKLE_DOMAIN_TAG_V2,
        _ => unreachable!("validated snapshot version"),
    };
    let mut h = Sha256::new();
    h.update(header_prefix);
    h.update(domain_tag);
    h.update(toc_bytes);
    for d in stripes {
        h.update(d);
    }
    h.finalize()
}

pub(super) fn validate_encode_inputs(
    arena: &GlobalArena,
    opts: &SnapshotSaveOptions<'_>,
    stripe_size: usize,
    version: u32,
    lazy_meta: Option<&SnapshotLazyMeta>,
) -> Result<u32, KernelError> {
    if !(MIN_SNAPSHOT_STRIPE_SIZE..=MAX_SNAPSHOT_STRIPE_SIZE).contains(&stripe_size) {
        return Err(corrupt("invalid snapshot stripe size"));
    }
    if arena.expr_packed.len() != arena.expr_uses.len() {
        return Err(corrupt(
            "arena expr_packed/expr_uses mismatch during snapshot encode",
        ));
    }
    let mut flags = opts.flags & KNOWN_SNAPSHOT_FLAGS_MASK;
    if arena.is_uninterned_exprs() {
        flags |= SNAPSHOT_FLAG_UNINTERNED_EXPRS;
    }
    if version == SNAPSHOT_FORMAT_VERSION_V2 {
        if lazy_meta.is_some() {
            flags |= SNAPSHOT_FLAG_LAZY_ELIDED_PROOFS;
        } else if (flags & SNAPSHOT_FLAG_LAZY_ELIDED_PROOFS) != 0 {
            return Err(corrupt(
                "FLKSNAP v2 lazy snapshot requires SnapshotLazyMeta",
            ));
        }
    }
    Ok(flags)
}

pub(super) struct EncodedHeader {
    pub(super) toc_bytes: Vec<u8>,
    pub(super) header_prefix: [u8; 48],
    pub(super) merkle_root: [u8; 32],
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_toc_and_header(
    version: u32,
    flags: u32,
    policy: CheckPolicy,
    stripe_size: usize,
    verified_decl_len: usize,
    payload_len: u64,
    toc: &[(u32, u64, u64)],
    stripes: &[[u8; 32]],
) -> Result<EncodedHeader, KernelError> {
    let magic = match version {
        SNAPSHOT_FORMAT_VERSION => SNAPSHOT_MAGIC,
        SNAPSHOT_FORMAT_VERSION_V2 => SNAPSHOT_MAGIC_V2,
        _ => return Err(corrupt(format!("unsupported encode version {version}"))),
    };
    let stripe_count =
        u32::try_from(stripes.len()).map_err(|_| corrupt("stripe count exceeds u32"))?;
    let mut toc_bytes = Vec::with_capacity(toc.len() * TOC_ENTRY_LEN);
    for &(sec_id, off, len) in toc {
        toc_bytes.extend_from_slice(&sec_id.to_le_bytes());
        toc_bytes.extend_from_slice(&off.to_le_bytes());
        toc_bytes.extend_from_slice(&len.to_le_bytes());
    }
    let mut header_prefix = [0u8; 48];
    header_prefix[0..8].copy_from_slice(magic);
    header_prefix[8..12].copy_from_slice(&version.to_le_bytes());
    header_prefix[12..16].copy_from_slice(&flags.to_le_bytes());
    header_prefix[16..20].copy_from_slice(&policy_to_u32(policy).to_le_bytes());
    header_prefix[20..24].copy_from_slice(&(stripe_size as u32).to_le_bytes());
    header_prefix[24..32].copy_from_slice(&(verified_decl_len as u64).to_le_bytes());
    header_prefix[32..40].copy_from_slice(&payload_len.to_le_bytes());
    header_prefix[40..44].copy_from_slice(&(toc.len() as u32).to_le_bytes());
    header_prefix[44..48].copy_from_slice(&stripe_count.to_le_bytes());

    let merkle_root = compute_integrity_root(version, &header_prefix, &toc_bytes, stripes);
    Ok(EncodedHeader {
        toc_bytes,
        header_prefix,
        merkle_root,
    })
}

pub(super) struct ParsedHeader {
    pub(super) version: u32,
    pub(super) flags: u32,
    pub(super) policy: CheckPolicy,
    pub(super) stripe_size: usize,
    pub(super) verified_decl_len: u64,
    pub(super) payload_len_u64: u64,
    pub(super) payload_len: usize,
    pub(super) toc_count: usize,
    pub(super) stripe_count: usize,
    pub(super) toc_start: usize,
    pub(super) stripes_start: usize,
    pub(super) payload_start: usize,
    pub(super) expected_total: u64,
    pub(super) header_prefix: [u8; 48],
    pub(super) recorded_root: [u8; 32],
}

pub(super) fn parse_snapshot_header(
    hdr: &[u8; HEADER_LEN],
    total_len: u64,
) -> Result<ParsedHeader, KernelError> {
    if total_len > MAX_SNAPSHOT_BYTES {
        return Err(corrupt("snapshot exceeds maximum allowed byte size"));
    }
    let expected_version = if &hdr[0..8] == SNAPSHOT_MAGIC {
        SNAPSHOT_FORMAT_VERSION
    } else if &hdr[0..8] == SNAPSHOT_MAGIC_V2 {
        SNAPSHOT_FORMAT_VERSION_V2
    } else {
        return Err(corrupt(
            "invalid snapshot magic (expected FLKSNAP\\x01 or FLKSNAP\\x02)",
        ));
    };
    let version = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]);
    if version != expected_version {
        return Err(corrupt(format!(
            "unsupported snapshot format version {version} (expected {expected_version})"
        )));
    }
    let flags = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]);
    if (flags & !KNOWN_SNAPSHOT_FLAGS_MASK) != 0 {
        return Err(corrupt(format!("unknown snapshot flags 0x{flags:x}")));
    }
    let policy = u32_to_policy(u32::from_le_bytes([hdr[16], hdr[17], hdr[18], hdr[19]]))?;
    let stripe_size = u32::from_le_bytes([hdr[20], hdr[21], hdr[22], hdr[23]]) as usize;
    if !(MIN_SNAPSHOT_STRIPE_SIZE..=MAX_SNAPSHOT_STRIPE_SIZE).contains(&stripe_size) {
        return Err(corrupt(format!(
            "invalid snapshot stripe size {stripe_size} (must be in {MIN_SNAPSHOT_STRIPE_SIZE}..={MAX_SNAPSHOT_STRIPE_SIZE})"
        )));
    }
    let verified_decl_len = u64::from_le_bytes([
        hdr[24], hdr[25], hdr[26], hdr[27], hdr[28], hdr[29], hdr[30], hdr[31],
    ]);
    let payload_len_u64 = u64::from_le_bytes([
        hdr[32], hdr[33], hdr[34], hdr[35], hdr[36], hdr[37], hdr[38], hdr[39],
    ]);
    let toc_count = u32::from_le_bytes([hdr[40], hdr[41], hdr[42], hdr[43]]) as usize;
    let stripe_count = u32::from_le_bytes([hdr[44], hdr[45], hdr[46], hdr[47]]) as usize;

    if toc_count == 0 || toc_count > 32 {
        return Err(corrupt(format!("invalid snapshot TOC count {toc_count}")));
    }
    let payload_len = usize::try_from(payload_len_u64)
        .map_err(|_| corrupt("snapshot payload length overflow"))?;
    let expected_stripes = payload_len.div_ceil(stripe_size).max(1);
    if expected_stripes > MAX_SNAPSHOT_STRIPES {
        return Err(corrupt(format!(
            "snapshot stripe count {expected_stripes} exceeds maximum {MAX_SNAPSHOT_STRIPES}"
        )));
    }
    if stripe_count != expected_stripes {
        return Err(corrupt(format!(
            "snapshot stripe count {stripe_count} does not match expected {expected_stripes}"
        )));
    }
    let toc_bytes_len = toc_count
        .checked_mul(TOC_ENTRY_LEN)
        .ok_or_else(|| corrupt("snapshot TOC size overflow"))?;
    let stripes_bytes_len = stripe_count
        .checked_mul(32)
        .ok_or_else(|| corrupt("snapshot stripe table overflow"))?;
    let toc_start = HEADER_LEN;
    let stripes_start = toc_start
        .checked_add(toc_bytes_len)
        .ok_or_else(|| corrupt("snapshot offset overflow"))?;
    let payload_start = stripes_start
        .checked_add(stripes_bytes_len)
        .ok_or_else(|| corrupt("snapshot offset overflow"))?;
    let expected_total = (payload_start as u64)
        .checked_add(payload_len_u64)
        .ok_or_else(|| corrupt("snapshot total size overflow"))?;
    if total_len != expected_total {
        return Err(corrupt(format!(
            "snapshot byte length {total_len} does not match header total {expected_total}"
        )));
    }
    let mut header_prefix = [0u8; 48];
    header_prefix.copy_from_slice(&hdr[0..48]);
    let mut recorded_root = [0u8; 32];
    recorded_root.copy_from_slice(&hdr[48..80]);

    Ok(ParsedHeader {
        version,
        flags,
        policy,
        stripe_size,
        verified_decl_len,
        payload_len_u64,
        payload_len,
        toc_count,
        stripe_count,
        toc_start,
        stripes_start,
        payload_start,
        expected_total,
        header_prefix,
        recorded_root,
    })
}

pub(super) fn parse_toc_spans(
    toc_slice: &[u8],
    hdr: &ParsedHeader,
) -> Result<[Option<(usize, usize)>; MAX_SECTION_ID + 1], KernelError> {
    let mut sec_spans: [Option<(usize, usize)>; MAX_SECTION_ID + 1] = [None; MAX_SECTION_ID + 1];
    let mut toc_reader = Reader::new(toc_slice);
    for _ in 0..hdr.toc_count {
        let sec_id = toc_reader.read_u32()? as usize;
        let off_u64 = toc_reader.read_u64()?;
        let len_u64 = toc_reader.read_u64()?;
        if sec_id == 0 || sec_id > MAX_SECTION_ID {
            return Err(corrupt(format!("unknown snapshot section id {sec_id}")));
        }
        let allowed_for_version = match hdr.version {
            SNAPSHOT_FORMAT_VERSION => matches!(
                sec_id as u32,
                SEC_METADATA
                    | SEC_NAMES
                    | SEC_LEVELS
                    | SEC_EXPRS
                    | SEC_COLD
                    | SEC_DECLS
                    | SEC_IND_BLOCKS
                    | SEC_EXTRA_THEOREMS
            ),
            SNAPSHOT_FORMAT_VERSION_V2 => matches!(
                sec_id as u32,
                SEC_METADATA
                    | SEC_NAMES
                    | SEC_LEVELS
                    | SEC_COLD
                    | SEC_EXPRS_V2
                    | SEC_DECLS_V2
                    | SEC_IND_BLOCKS
                    | SEC_EXTRA_THEOREMS
                    | SEC_LAZY_META
            ),
            _ => false,
        };
        if !allowed_for_version {
            return Err(corrupt(format!(
                "section id {sec_id} not valid for snapshot version {}",
                hdr.version
            )));
        }
        if sec_spans[sec_id].is_some() {
            return Err(corrupt(format!("duplicate snapshot section id {sec_id}")));
        }
        let off = usize::try_from(off_u64).map_err(|_| corrupt("section offset overflow"))?;
        let len = usize::try_from(len_u64).map_err(|_| corrupt("section length overflow"))?;
        let end = off
            .checked_add(len)
            .ok_or_else(|| corrupt("section end overflow"))?;
        if end > hdr.payload_len {
            return Err(corrupt(format!("snapshot section {sec_id} out of bounds")));
        }
        sec_spans[sec_id] = Some((off, len));
    }
    if hdr.version == SNAPSHOT_FORMAT_VERSION_V2 {
        let has_lazy_flag = (hdr.flags & SNAPSHOT_FLAG_LAZY_ELIDED_PROOFS) != 0;
        let has_lazy_sec = sec_spans[SEC_LAZY_META as usize].is_some();
        if has_lazy_flag && !has_lazy_sec {
            return Err(corrupt(
                "FLKSNAP v2 lazy snapshot missing required SEC_LAZY_META section",
            ));
        }
        if !has_lazy_flag && has_lazy_sec {
            return Err(corrupt(
                "unexpected SEC_LAZY_META section in non-lazy FLKSNAP v2 snapshot",
            ));
        }
    }
    // Enforce non-overlapping TOC spans uniformly across both in-memory (`decode_snapshot_bytes`)
    // and single-pass streaming file (`load_snapshot_file_inner`) loaders.
    let mut spans: Vec<(usize, usize, usize)> = Vec::with_capacity(MAX_SECTION_ID);
    for (id, span) in sec_spans.iter().enumerate() {
        if let Some((off, len)) = *span {
            spans.push((off, len, id));
        }
    }
    spans.sort_by_key(|&(off, _, id)| (off, id));
    let mut prev_end = 0usize;
    for &(off, len, id) in &spans {
        if off < prev_end {
            return Err(corrupt(format!(
                "overlapping snapshot TOC span for section {id}"
            )));
        }
        prev_end = off + len;
    }
    Ok(sec_spans)
}

#[cfg(feature = "native-io")]
pub(super) fn required_sections_for_header(hdr: &ParsedHeader) -> Vec<u32> {
    match hdr.version {
        SNAPSHOT_FORMAT_VERSION => vec![
            SEC_METADATA,
            SEC_NAMES,
            SEC_LEVELS,
            SEC_EXPRS,
            SEC_COLD,
            SEC_DECLS,
            SEC_IND_BLOCKS,
            SEC_EXTRA_THEOREMS,
        ],
        SNAPSHOT_FORMAT_VERSION_V2 => {
            let mut ids = vec![
                SEC_METADATA,
                SEC_NAMES,
                SEC_LEVELS,
                SEC_COLD,
                SEC_EXPRS_V2,
                SEC_DECLS_V2,
                SEC_IND_BLOCKS,
                SEC_EXTRA_THEOREMS,
            ];
            if (hdr.flags & SNAPSHOT_FLAG_LAZY_ELIDED_PROOFS) != 0 {
                ids.push(SEC_LAZY_META);
            }
            ids
        }
        _ => unreachable!(),
    }
}
