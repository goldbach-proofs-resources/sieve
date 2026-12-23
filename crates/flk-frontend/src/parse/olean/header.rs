//! Shared `.olean` v1/v2 compact-region header parser (single source of truth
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
    /// Parse a full in-memory `.olean` compact-region header, returning `(header, header_len)`.
    pub(super) fn read(b: &'a [u8]) -> Result<(Self, usize)> {
        Self::read_prefix(b, b.len() as u64)
    }

    /// Parse an `.olean` v1/v2 header from a prefix slice `b` of a file/region of total
    /// length `total_len` bytes, returning `(header, header_len)`.
    ///
    /// Both the full compact-region decoder (`olean::mod`) and streaming import-graph discovery
    /// (`olean::discover`) route through this validator so magic, version, flags, ASCII text,
    /// 40-hex `git_hash`, and `base_addr` checks can never drift.
    pub(super) fn read_prefix(b: &'a [u8], total_len: u64) -> Result<(Self, usize)> {
        if b.get(..5) != Some(b"olean") {
            return Err(invalid("bad magic"));
        }
        let (len, flags, lean_version, git_hash) = match b.get(5) {
            Some(1) if b.len() >= 56 => (56, 0, None, text_field(&b[6..48])?),
            Some(2) if b.len() >= 88 && b[6] & !1 == 0 => (
                88,
                b[6],
                Some(text_field(&b[7..40])?),
                text_field(&b[40..80])?,
            ),
            Some(2) if b.len() >= 88 => return Err(invalid("unsupported header flags")),
            Some(3) => {
                return Err(invalid(
                    "unsupported olean v3 format (closure relocation headers are rejected)",
                ));
            }
            _ => return Err(invalid("unsupported or truncated header")),
        };
        if !git_hash.is_empty()
            && (git_hash.len() != 40 || !git_hash.bytes().all(|v| v.is_ascii_hexdigit()))
        {
            return Err(invalid("invalid git hash"));
        }
        let base_addr = word(b, len - 8)?;
        if base_addr == 0
            || !base_addr.is_multiple_of(8)
            || base_addr.checked_add(total_len).is_none()
        {
            return Err(invalid("invalid base address"));
        }
        Ok((
            Self {
                format_version: b[5],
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
}
