//! Pure-Rust FIPS 180-4 SHA-256 implementation (zero external deps, zero unsafe, WASM32 clean).

#[cfg(feature = "native-io")]
use std::fs::File;
#[cfg(feature = "native-io")]
use std::io::BufReader;
use std::io::{self, Read};
#[cfg(feature = "native-io")]
use std::path::Path;

const SHA256_H0: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

const SHA256_K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

#[derive(Clone)]
pub struct Sha256 {
    state: [u32; 8],
    block: [u8; 64],
    block_len: usize,
    total_bytes: u64,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    pub fn new() -> Self {
        Self {
            state: SHA256_H0,
            block: [0u8; 64],
            block_len: 0,
            total_bytes: 0,
        }
    }

    #[inline(always)]
    fn compress_block(state: &mut [u32; 8], block: &[u8; 64]) {
        Self::compress_blocks(state, std::slice::from_ref(block));
    }

    fn compress_blocks(state: &mut [u32; 8], blocks: &[[u8; 64]]) {
        let [mut h0, mut h1, mut h2, mut h3, mut h4, mut h5, mut h6, mut h7] = *state;

        macro_rules! load_word {
            ($block:expr, $i:expr) => {
                u32::from_be_bytes([
                    $block[$i * 4],
                    $block[$i * 4 + 1],
                    $block[$i * 4 + 2],
                    $block[$i * 4 + 3],
                ])
            };
        }

        macro_rules! round {
            ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $k:expr, $w:expr) => {{
                let kw = $w.wrapping_add($k);
                let s1 = $e.rotate_right(6) ^ $e.rotate_right(11) ^ $e.rotate_right(25);
                let ch = $g ^ ($e & ($f ^ $g));
                let t1 = $h.wrapping_add(kw).wrapping_add(s1).wrapping_add(ch);
                let s0 = $a.rotate_right(2) ^ $a.rotate_right(13) ^ $a.rotate_right(22);
                let maj = ($a & $b) | ($c & ($a | $b));
                $d = $d.wrapping_add(t1);
                $h = t1.wrapping_add(s0.wrapping_add(maj));
            }};
        }

        macro_rules! schedule {
            ($w:ident, $i:expr) => {{
                let w15 = $w[($i + 1) & 15];
                let w2 = $w[($i + 14) & 15];
                let s0 = w15.rotate_right(7) ^ w15.rotate_right(18) ^ (w15 >> 3);
                let s1 = w2.rotate_right(17) ^ w2.rotate_right(19) ^ (w2 >> 10);
                let next = $w[$i & 15]
                    .wrapping_add(s0)
                    .wrapping_add($w[($i + 9) & 15])
                    .wrapping_add(s1);
                $w[$i & 15] = next;
                next
            }};
        }

        macro_rules! schedule_no_store {
            ($w:ident, $i:expr) => {{
                let w15 = $w[($i + 1) & 15];
                let w2 = $w[($i + 14) & 15];
                let s0 = w15.rotate_right(7) ^ w15.rotate_right(18) ^ (w15 >> 3);
                let s1 = w2.rotate_right(17) ^ w2.rotate_right(19) ^ (w2 >> 10);
                $w[$i & 15]
                    .wrapping_add(s0)
                    .wrapping_add($w[($i + 9) & 15])
                    .wrapping_add(s1)
            }};
        }

        macro_rules! sched_round16 {
            ($w:ident, $a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $base:expr, store_tail) => {{
                let w0 = schedule!($w, 0);
                round!($a, $b, $c, $d, $e, $f, $g, $h, SHA256_K[$base], w0);
                let w1 = schedule!($w, 1);
                round!($h, $a, $b, $c, $d, $e, $f, $g, SHA256_K[$base + 1], w1);
                let w2 = schedule!($w, 2);
                round!($g, $h, $a, $b, $c, $d, $e, $f, SHA256_K[$base + 2], w2);
                let w3 = schedule!($w, 3);
                round!($f, $g, $h, $a, $b, $c, $d, $e, SHA256_K[$base + 3], w3);
                let w4 = schedule!($w, 4);
                round!($e, $f, $g, $h, $a, $b, $c, $d, SHA256_K[$base + 4], w4);
                let w5 = schedule!($w, 5);
                round!($d, $e, $f, $g, $h, $a, $b, $c, SHA256_K[$base + 5], w5);
                let w6 = schedule!($w, 6);
                round!($c, $d, $e, $f, $g, $h, $a, $b, SHA256_K[$base + 6], w6);
                let w7 = schedule!($w, 7);
                round!($b, $c, $d, $e, $f, $g, $h, $a, SHA256_K[$base + 7], w7);
                let w8 = schedule!($w, 8);
                round!($a, $b, $c, $d, $e, $f, $g, $h, SHA256_K[$base + 8], w8);
                let w9 = schedule!($w, 9);
                round!($h, $a, $b, $c, $d, $e, $f, $g, SHA256_K[$base + 9], w9);
                let w10 = schedule!($w, 10);
                round!($g, $h, $a, $b, $c, $d, $e, $f, SHA256_K[$base + 10], w10);
                let w11 = schedule!($w, 11);
                round!($f, $g, $h, $a, $b, $c, $d, $e, SHA256_K[$base + 11], w11);
                let w12 = schedule!($w, 12);
                round!($e, $f, $g, $h, $a, $b, $c, $d, SHA256_K[$base + 12], w12);
                let w13 = schedule!($w, 13);
                round!($d, $e, $f, $g, $h, $a, $b, $c, SHA256_K[$base + 13], w13);
                let w14 = schedule!($w, 14);
                round!($c, $d, $e, $f, $g, $h, $a, $b, SHA256_K[$base + 14], w14);
                let w15 = schedule!($w, 15);
                round!($b, $c, $d, $e, $f, $g, $h, $a, SHA256_K[$base + 15], w15);
            }};
            ($w:ident, $a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $base:expr, final_tail) => {{
                let w0 = schedule!($w, 0);
                round!($a, $b, $c, $d, $e, $f, $g, $h, SHA256_K[$base], w0);
                let w1 = schedule!($w, 1);
                round!($h, $a, $b, $c, $d, $e, $f, $g, SHA256_K[$base + 1], w1);
                let w2 = schedule!($w, 2);
                round!($g, $h, $a, $b, $c, $d, $e, $f, SHA256_K[$base + 2], w2);
                let w3 = schedule!($w, 3);
                round!($f, $g, $h, $a, $b, $c, $d, $e, SHA256_K[$base + 3], w3);
                let w4 = schedule!($w, 4);
                round!($e, $f, $g, $h, $a, $b, $c, $d, SHA256_K[$base + 4], w4);
                let w5 = schedule!($w, 5);
                round!($d, $e, $f, $g, $h, $a, $b, $c, SHA256_K[$base + 5], w5);
                let w6 = schedule!($w, 6);
                round!($c, $d, $e, $f, $g, $h, $a, $b, SHA256_K[$base + 6], w6);
                let w7 = schedule!($w, 7);
                round!($b, $c, $d, $e, $f, $g, $h, $a, SHA256_K[$base + 7], w7);
                let w8 = schedule!($w, 8);
                round!($a, $b, $c, $d, $e, $f, $g, $h, SHA256_K[$base + 8], w8);
                let w9 = schedule!($w, 9);
                round!($h, $a, $b, $c, $d, $e, $f, $g, SHA256_K[$base + 9], w9);
                let w10 = schedule!($w, 10);
                round!($g, $h, $a, $b, $c, $d, $e, $f, SHA256_K[$base + 10], w10);
                let w11 = schedule!($w, 11);
                round!($f, $g, $h, $a, $b, $c, $d, $e, SHA256_K[$base + 11], w11);
                let w12 = schedule!($w, 12);
                round!($e, $f, $g, $h, $a, $b, $c, $d, SHA256_K[$base + 12], w12);
                let w13 = schedule!($w, 13);
                round!($d, $e, $f, $g, $h, $a, $b, $c, SHA256_K[$base + 13], w13);
                let w14 = schedule_no_store!($w, 14);
                round!($c, $d, $e, $f, $g, $h, $a, $b, SHA256_K[$base + 14], w14);
                let w15 = schedule_no_store!($w, 15);
                round!($b, $c, $d, $e, $f, $g, $h, $a, SHA256_K[$base + 15], w15);
            }};
        }

        for block in blocks {
            let mut w = [
                load_word!(block, 0),
                load_word!(block, 1),
                load_word!(block, 2),
                load_word!(block, 3),
                load_word!(block, 4),
                load_word!(block, 5),
                load_word!(block, 6),
                load_word!(block, 7),
                load_word!(block, 8),
                load_word!(block, 9),
                load_word!(block, 10),
                load_word!(block, 11),
                load_word!(block, 12),
                load_word!(block, 13),
                load_word!(block, 14),
                load_word!(block, 15),
            ];
            let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h) =
                (h0, h1, h2, h3, h4, h5, h6, h7);

            round!(a, b, c, d, e, f, g, h, SHA256_K[0], w[0]);
            round!(h, a, b, c, d, e, f, g, SHA256_K[1], w[1]);
            round!(g, h, a, b, c, d, e, f, SHA256_K[2], w[2]);
            round!(f, g, h, a, b, c, d, e, SHA256_K[3], w[3]);
            round!(e, f, g, h, a, b, c, d, SHA256_K[4], w[4]);
            round!(d, e, f, g, h, a, b, c, SHA256_K[5], w[5]);
            round!(c, d, e, f, g, h, a, b, SHA256_K[6], w[6]);
            round!(b, c, d, e, f, g, h, a, SHA256_K[7], w[7]);
            round!(a, b, c, d, e, f, g, h, SHA256_K[8], w[8]);
            round!(h, a, b, c, d, e, f, g, SHA256_K[9], w[9]);
            round!(g, h, a, b, c, d, e, f, SHA256_K[10], w[10]);
            round!(f, g, h, a, b, c, d, e, SHA256_K[11], w[11]);
            round!(e, f, g, h, a, b, c, d, SHA256_K[12], w[12]);
            round!(d, e, f, g, h, a, b, c, SHA256_K[13], w[13]);
            round!(c, d, e, f, g, h, a, b, SHA256_K[14], w[14]);
            round!(b, c, d, e, f, g, h, a, SHA256_K[15], w[15]);

            sched_round16!(w, a, b, c, d, e, f, g, h, 16, store_tail);
            sched_round16!(w, a, b, c, d, e, f, g, h, 32, store_tail);
            sched_round16!(w, a, b, c, d, e, f, g, h, 48, final_tail);

            h0 = h0.wrapping_add(a);
            h1 = h1.wrapping_add(b);
            h2 = h2.wrapping_add(c);
            h3 = h3.wrapping_add(d);
            h4 = h4.wrapping_add(e);
            h5 = h5.wrapping_add(f);
            h6 = h6.wrapping_add(g);
            h7 = h7.wrapping_add(h);
        }
        *state = [h0, h1, h2, h3, h4, h5, h6, h7];
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bytes = self.total_bytes.saturating_add(data.len() as u64);
        if self.block_len > 0 {
            let need = 64 - self.block_len;
            let take = data.len().min(need);
            self.block[self.block_len..self.block_len + take].copy_from_slice(&data[..take]);
            self.block_len += take;
            data = &data[take..];
            if self.block_len == 64 {
                Self::compress_block(&mut self.state, &self.block);
                self.block_len = 0;
            }
        }
        let (blocks, rem) = data.as_chunks::<64>();
        if !blocks.is_empty() {
            Self::compress_blocks(&mut self.state, blocks);
        }
        data = rem;
        if !data.is_empty() {
            self.block[..data.len()].copy_from_slice(data);
            self.block_len = data.len();
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_bytes.wrapping_mul(8);
        self.block[self.block_len] = 0x80;
        self.block_len += 1;
        if self.block_len > 56 {
            self.block[self.block_len..64].fill(0);
            Self::compress_block(&mut self.state, &self.block);
            self.block_len = 0;
        }
        self.block[self.block_len..56].fill(0);
        self.block[56..64].copy_from_slice(&bit_len.to_be_bytes());
        Self::compress_block(&mut self.state, &self.block);

        let mut out = [0u8; 32];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }
}

pub fn sha256_bytes(bytes: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(bytes);
    h.finalize()
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    bytes_to_hex(&sha256_bytes(bytes))
}

pub fn bytes_to_hex(digest: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in digest {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

pub fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

pub fn hash_reader_streaming<R: Read>(mut reader: R) -> io::Result<(u64, String)> {
    let mut hasher = Sha256::new();
    let mut total = 0u64;
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = match reader.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        total = total.saturating_add(n as u64);
        hasher.update(&buf[..n]);
    }
    Ok((total, bytes_to_hex(&hasher.finalize())))
}

#[cfg(feature = "native-io")]
pub fn hash_file_handle(file: File) -> io::Result<(u64, String)> {
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "input is not a regular file",
        ));
    }
    hash_reader_streaming(BufReader::with_capacity(64 * 1024, file))
}

#[cfg(feature = "native-io")]
pub fn hash_file_streaming(path: &Path) -> io::Result<(u64, String)> {
    let (file, _meta) = crate::fs_safe::open_regular_file_follow_symlinks(path, "receipt_io")
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e.detail))?;
    hash_file_handle(file)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_fips180_4_standard_vectors_and_chunked_streaming() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        assert_eq!(
            sha256_hex(
                b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu"
            ),
            "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1"
        );
        let million_a = vec![b'a'; 1_000_000];
        assert_eq!(
            sha256_hex(&million_a),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );

        // Verify incremental multi-chunk splits match single-shot hashing identically.
        let mut h = Sha256::new();
        for chunk in million_a.chunks(137) {
            h.update(chunk);
        }
        assert_eq!(
            bytes_to_hex(&h.finalize()),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
    }
}
