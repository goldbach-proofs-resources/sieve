//! Shared `.olean` v1/v2/v4/v5 compact-region header parser (single source of truth
//! for both in-memory decoding and streaming import-graph discovery).
use crate::types::KernelError;

type Result<T> = std::result::Result<T, KernelError>;

pub(super) fn invalid(reason: &str) -> KernelError {
    KernelError::new("olean_format", reason)
}

pub(super) fn fixed<const N: usize>(bytes: &[u8], off: usize) -> Result<[u8; N]> {
    bytes
        .get(off..)
        .and_then(|s| s.first_chunk().copied())
        .ok_or_else(|| invalid("truncated object"))
}

pub(super) fn word(b: &[u8], off: usize) -> Result<u64> {
    Ok(u64::from_le_bytes(fixed(b, off)?))
}

fn text_field(b: &[u8]) -> Result<&str> {
    let n = b.iter().position(|v| *v == 0).unwrap_or(b.len());
    if b[n..].iter().any(|v| *v != 0) || !b[..n].iter().all(|v| v.is_ascii_graphic()) {
        return Err(invalid("invalid header text"));
    }
    std::str::from_utf8(&b[..n]).map_err(|_| invalid("invalid header text"))
}

#[derive(Debug, Clone, Copy)]
pub struct OleanHeader<'a> {
    pub format_version: u8,
    pub flags: u8,
    pub lean_version: Option<&'a str>,
    pub git_hash: &'a str,
    pub base_addr: u64,
}

impl<'a> OleanHeader<'a> {
    /// Expected number of object fields in the root `ModuleData` constructor (`5` for v1/v2,
    /// `7` for v4/v5 after `constTrie?` and `extraConstTrie?` were appended in Lean 4.37).
    #[inline(always)]
    pub(super) const fn module_fields(self) -> u8 {
        if self.format_version >= 4 {
            7
        } else {
            5
        }
    }

    /// Byte length of the compact region payload before any trailing footer (`total_len - 8`
    /// for v4/v5 where an 8-byte zero relocation/footer word follows the compact region).
    #[inline(always)]
    pub(super) fn data_len(self, total_len: usize) -> Result<usize> {
        if self.format_version >= 4 {
            total_len
                .checked_sub(8)
                .ok_or_else(|| invalid("truncated olean v4/v5 footer"))
        } else {
            Ok(total_len)
        }
    }

    /// Parse a full in-memory `.olean` compact-region header, returning `(header, header_len)`.
    pub(super) fn read(b: &'a [u8]) -> Result<(Self, usize)> {
        Self::read_prefix(b, b.len() as u64)
    }

    /// Parse an `.olean` v1/v2/v4/v5 header from a prefix slice `b` of a file/region of total
    /// length `total_len` bytes, returning `(header, header_len)`.
    ///
    /// Both the full compact-region decoder (`olean::mod`) and streaming import-graph discovery
    /// (`olean::discover`) route through this validator so magic, version, flags, ASCII text,
    /// 40-hex `git_hash`, `region_size`, and `base_addr` checks can never drift.
    pub(super) fn read_prefix(b: &'a [u8], total_len: u64) -> Result<(Self, usize)> {
        if b.get(..5) != Some(b"olean") {
            return Err(invalid("bad magic"));
        }
        let version = *b
            .get(5)
            .ok_or_else(|| invalid("unsupported or truncated header"))?;
        let (len, flags, lean_version, git_hash, base_addr) = match b.get(5).copied() {
            Some(1) if b.len() >= 56 => (56, 0, None, text_field(&b[6..48])?, word(b, 48)?),
            Some(2) if b.len() >= 88 && b[6] & !1 == 0 => (
                88,
                b[6],
                Some(text_field(&b[7..40])?),
                text_field(&b[40..80])?,
                word(b, 80)?,
            ),
            Some(2) if b.len() >= 88 => return Err(invalid("unsupported header flags")),
            Some(3) => {
                return Err(invalid(
                    "unsupported olean v3 format (closure relocation headers are rejected)",
                ));
            }
            Some(4) if b.len() >= 96 && b[6] & !1 == 0 => {
                let region_size = word(b, 88)?;
                if region_size < 8
                    || !region_size.is_multiple_of(8)
                    || 104u64.checked_add(region_size) != Some(total_len)
                {
                    return Err(invalid("invalid olean v4 region size"));
                }
                (
                    96,
                    b[6],
                    Some(text_field(&b[7..40])?),
                    text_field(&b[40..80])?,
                    word(b, 80)?,
                )
            }
            Some(5) if b.len() >= 96 && b[6] == 0 => {
                let region_size = word(b, 88)?;
                if region_size < 8
                    || !region_size.is_multiple_of(8)
                    || 104u64.checked_add(region_size) != Some(total_len)
                {
                    return Err(invalid("invalid olean v5 region size"));
                }
                (
                    96,
                    0,
                    Some(text_field(&b[7..40])?),
                    text_field(&b[40..80])?,
                    word(b, 80)?,
                )
            }
            Some(4 | 5) if b.len() >= 96 => return Err(invalid("unsupported header flags")),
            _ => return Err(invalid("unsupported or truncated header")),
        };
        if !git_hash.is_empty()
            && (git_hash.len() != 40 || !git_hash.bytes().all(|v| v.is_ascii_hexdigit()))
        {
            return Err(invalid("invalid git hash"));
        }
        if base_addr == 0
            || !base_addr.is_multiple_of(8)
            || base_addr.checked_add(total_len).is_none()
        {
            return Err(invalid("invalid base address"));
        }
        Ok((
            Self {
                format_version: version,
                flags,
                lean_version,
                git_hash,
                base_addr,
            },
            len,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_prefix_matches_read_and_enforces_git_hash_and_flags() {
        let mut buf = vec![0u8; 96];
        buf[..6].copy_from_slice(b"olean\x02");
        buf[6] = 1;
        buf[7..13].copy_from_slice(b"4.36.0");
        buf[40..80].fill(b'a');
        buf[80..88].copy_from_slice(&0x10000u64.to_le_bytes());

        let (h_full, len_full) = OleanHeader::read(&buf).unwrap();
        let (h_pref, len_pref) = OleanHeader::read_prefix(&buf[..88], 1 << 30).unwrap();
        assert_eq!((len_full, len_pref), (88, 88));
        assert_eq!(h_full.format_version, h_pref.format_version);
        assert_eq!(h_full.flags, h_pref.flags);
        assert_eq!(h_full.lean_version, h_pref.lean_version);
        assert_eq!(h_full.git_hash, h_pref.git_hash);
        assert_eq!(h_full.base_addr, h_pref.base_addr);

        let mut bad_flags = buf.clone();
        bad_flags[6] = 2;
        assert_eq!(
            OleanHeader::read_prefix(&bad_flags[..88], 96)
                .unwrap_err()
                .code,
            "olean_format"
        );

        let mut bad_hash = buf.clone();
        bad_hash[40] = b'z';
        assert_eq!(
            OleanHeader::read_prefix(&bad_hash[..88], 96)
                .unwrap_err()
                .code,
            "olean_format"
        );

        let mut v3 = buf.clone();
        v3[5] = 3;
        assert_eq!(
            OleanHeader::read_prefix(&v3[..88], 96).unwrap_err().code,
            "olean_format"
        );
    }

    #[test]
    fn v4_and_v5_headers_validate_region_size_flags_and_layout() {
        let make = |ver: u8, flags: u8, region_size: u64| {
            let total_len = 104u64.saturating_add(region_size);
            let mut buf = vec![0u8; 104];
            buf[..5].copy_from_slice(b"olean");
            buf[5] = ver;
            buf[6] = flags;
            buf[7..13].copy_from_slice(if ver == 4 { b"4.37.0" } else { b"4.38.0" });
            buf[40..80].fill(b'b');
            buf[80..88].copy_from_slice(&0x20000u64.to_le_bytes());
            buf[88..96].copy_from_slice(&region_size.to_le_bytes());
            (buf, total_len)
        };

        let (v4_buf, v4_total) = make(4, 1, 64);
        let (h4, len4) = OleanHeader::read_prefix(&v4_buf[..96], v4_total).unwrap();
        assert_eq!(
            (len4, h4.format_version, h4.flags, h4.module_fields()),
            (96, 4, 1, 7)
        );
        assert_eq!(
            h4.data_len(v4_total as usize).unwrap(),
            (v4_total - 8) as usize
        );

        let (v5_buf, v5_total) = make(5, 0, 128);
        let (h5, len5) = OleanHeader::read_prefix(&v5_buf[..96], v5_total).unwrap();
        assert_eq!(
            (len5, h5.format_version, h5.flags, h5.module_fields()),
            (96, 5, 0, 7)
        );
        assert_eq!(
            h5.data_len(v5_total as usize).unwrap(),
            (v5_total - 8) as usize
        );

        // v5 rejects nonzero flags (GMP/MPZ retired in v5).
        let (v5_bad_flags, v5_bf_tot) = make(5, 1, 64);
        assert_eq!(
            OleanHeader::read_prefix(&v5_bad_flags[..96], v5_bf_tot)
                .unwrap_err()
                .code,
            "olean_format"
        );

        // v4 rejects invalid flags > 1, unaligned region_size, and total_len mismatch.
        let (v4_bad_flags, v4_bf_tot) = make(4, 2, 64);
        assert_eq!(
            OleanHeader::read_prefix(&v4_bad_flags[..96], v4_bf_tot)
                .unwrap_err()
                .code,
            "olean_format"
        );
        let (v4_unaligned, v4_ua_tot) = make(4, 0, 12);
        assert_eq!(
            OleanHeader::read_prefix(&v4_unaligned[..96], v4_ua_tot)
                .unwrap_err()
                .code,
            "olean_format"
        );
        assert_eq!(
            OleanHeader::read_prefix(&v4_buf[..96], v4_total + 8)
                .unwrap_err()
                .code,
            "olean_format"
        );
    }
}
