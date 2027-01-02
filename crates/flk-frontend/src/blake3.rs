//! Pure-Rust, 100% safe (`#![forbid(unsafe_code)]`), zero-dependency, auto-vectorized
//! BLAKE3 cryptographic hash implementation (WASM32-clean).
//!
//! Implements the exact BLAKE3 specification (1,024-byte chunks, 64-byte blocks, 7 ChaCha
//! quarter-rounds with standard message permutation, binary Merkle tree chaining, and domain
//! flags `CHUNK_START=1`, `CHUNK_END=2`, `PARENT=4`, `ROOT=8`).
//!
//! For multi-chunk inputs, processes 16, 8, or 4 independent 1 KiB chunks in parallel using
//! Structure-of-Arrays (SoA) `[[u32; N]; 16]` state and transposed message words inside a
//! non-inlined block kernel (`compress_block_soa::<N>`). Keeping the 16-block outer loop
//! separated from the 7-round inner kernel allows LLVM's loop vectorizer to emit full-width
//! SIMD (`vpaddd`/`vpxord`/`vprold` on AVX-512, `vpaddd`/`vpxor`/`vpshufb`/`vpsrld`/`vpslld`
//! on AVX2, and 128-bit vector instructions on SSE2/NEON) with zero `unsafe`.

use std::io::{self, Read};
#[cfg(feature = "native-io")]
use std::path::Path;

const BLOCK_LEN: usize = 64;
const CHUNK_LEN: usize = 1024;

const CHUNK_START: u32 = 1 << 0;
const CHUNK_END: u32 = 1 << 1;
const PARENT: u32 = 1 << 2;
const ROOT: u32 = 1 << 3;

const IV: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

/// Precomputed 7-round message word schedules derived from iterating
/// `MSG_PERMUTATION = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8]`.
const MSG_SCHEDULE: [[usize; 16]; 7] = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8],
    [3, 4, 10, 12, 13, 2, 7, 14, 6, 5, 9, 0, 11, 15, 8, 1],
    [10, 7, 12, 9, 14, 3, 13, 15, 4, 0, 11, 2, 5, 8, 1, 6],
    [12, 13, 9, 11, 15, 10, 14, 8, 7, 2, 5, 3, 0, 1, 6, 4],
    [9, 14, 11, 5, 8, 12, 15, 1, 13, 3, 0, 10, 2, 6, 4, 7],
    [11, 15, 5, 0, 1, 9, 8, 6, 14, 10, 2, 12, 3, 4, 7, 13],
];

/// Cache-line / SIMD aligned wrapper so SoA `[u32; N]` arrays avoid split-line penalties.
#[repr(align(64))]
struct Aligned<T>(T);

#[inline(always)]
fn words_from_le_bytes_64(block: &[u8; BLOCK_LEN]) -> [u32; 16] {
    let (chunks, _) = block.as_chunks::<4>();
    [
        u32::from_le_bytes(chunks[0]),
        u32::from_le_bytes(chunks[1]),
        u32::from_le_bytes(chunks[2]),
        u32::from_le_bytes(chunks[3]),
        u32::from_le_bytes(chunks[4]),
        u32::from_le_bytes(chunks[5]),
        u32::from_le_bytes(chunks[6]),
        u32::from_le_bytes(chunks[7]),
        u32::from_le_bytes(chunks[8]),
        u32::from_le_bytes(chunks[9]),
        u32::from_le_bytes(chunks[10]),
        u32::from_le_bytes(chunks[11]),
        u32::from_le_bytes(chunks[12]),
        u32::from_le_bytes(chunks[13]),
        u32::from_le_bytes(chunks[14]),
        u32::from_le_bytes(chunks[15]),
    ]
}

#[inline(always)]
fn words_to_le_bytes_32(words: &[u32; 8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    let mut i = 0;
    while i < 8 {
        let b = words[i].to_le_bytes();
        out[i * 4] = b[0];
        out[i * 4 + 1] = b[1];
        out[i * 4 + 2] = b[2];
        out[i * 4 + 3] = b[3];
        i += 1;
    }
    out
}

macro_rules! g_scalar {
    ($a:ident, $b:ident, $c:ident, $d:ident, $mx:expr, $my:expr) => {{
        $a = $a.wrapping_add($b).wrapping_add($mx);
        $d = ($d ^ $a).rotate_right(16);
        $c = $c.wrapping_add($d);
        $b = ($b ^ $c).rotate_right(12);
        $a = $a.wrapping_add($b).wrapping_add($my);
        $d = ($d ^ $a).rotate_right(8);
        $c = $c.wrapping_add($d);
        $b = ($b ^ $c).rotate_right(7);
    }};
}

macro_rules! round_scalar {
    ($v0:ident, $v1:ident, $v2:ident, $v3:ident,
     $v4:ident, $v5:ident, $v6:ident, $v7:ident,
     $v8:ident, $v9:ident, $v10:ident, $v11:ident,
     $v12:ident, $v13:ident, $v14:ident, $v15:ident,
     $m:ident,
     [$s0:literal, $s1:literal, $s2:literal, $s3:literal,
      $s4:literal, $s5:literal, $s6:literal, $s7:literal,
      $s8:literal, $s9:literal, $s10:literal, $s11:literal,
      $s12:literal, $s13:literal, $s14:literal, $s15:literal]) => {{
        g_scalar!($v0, $v4, $v8, $v12, $m[$s0], $m[$s1]);
        g_scalar!($v1, $v5, $v9, $v13, $m[$s2], $m[$s3]);
        g_scalar!($v2, $v6, $v10, $v14, $m[$s4], $m[$s5]);
        g_scalar!($v3, $v7, $v11, $v15, $m[$s6], $m[$s7]);
        g_scalar!($v0, $v5, $v10, $v15, $m[$s8], $m[$s9]);
        g_scalar!($v1, $v6, $v11, $v12, $m[$s10], $m[$s11]);
        g_scalar!($v2, $v7, $v8, $v13, $m[$s12], $m[$s13]);
        g_scalar!($v3, $v4, $v9, $v14, $m[$s14], $m[$s15]);
    }};
}

/// Scalar 1-block BLAKE3 compression returning the first 8 output words (`v[0..8] ^ v[8..16]`),
/// which serves as both the chaining value and the 32-byte root digest when `flags | ROOT`.
#[inline(always)]
fn compress_cv(cv: &[u32; 8], m: &[u32; 16], counter: u64, block_len: u32, flags: u32) -> [u32; 8] {
    let mut v0 = cv[0];
    let mut v1 = cv[1];
    let mut v2 = cv[2];
    let mut v3 = cv[3];
    let mut v4 = cv[4];
    let mut v5 = cv[5];
    let mut v6 = cv[6];
    let mut v7 = cv[7];
    let mut v8 = IV[0];
    let mut v9 = IV[1];
    let mut v10 = IV[2];
    let mut v11 = IV[3];
    let mut v12 = counter as u32;
    let mut v13 = (counter >> 32) as u32;
    let mut v14 = block_len;
    let mut v15 = flags;

    round_scalar!(
        v0,
        v1,
        v2,
        v3,
        v4,
        v5,
        v6,
        v7,
        v8,
        v9,
        v10,
        v11,
        v12,
        v13,
        v14,
        v15,
        m,
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
    );
    round_scalar!(
        v0,
        v1,
        v2,
        v3,
        v4,
        v5,
        v6,
        v7,
        v8,
        v9,
        v10,
        v11,
        v12,
        v13,
        v14,
        v15,
        m,
        [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8]
    );
    round_scalar!(
        v0,
        v1,
        v2,
        v3,
        v4,
        v5,
        v6,
        v7,
        v8,
        v9,
        v10,
        v11,
        v12,
        v13,
        v14,
        v15,
        m,
        [3, 4, 10, 12, 13, 2, 7, 14, 6, 5, 9, 0, 11, 15, 8, 1]
    );
    round_scalar!(
        v0,
        v1,
        v2,
        v3,
        v4,
        v5,
        v6,
        v7,
        v8,
        v9,
        v10,
        v11,
        v12,
        v13,
        v14,
        v15,
        m,
        [10, 7, 12, 9, 14, 3, 13, 15, 4, 0, 11, 2, 5, 8, 1, 6]
    );
    round_scalar!(
        v0,
        v1,
        v2,
        v3,
        v4,
        v5,
        v6,
        v7,
        v8,
        v9,
        v10,
        v11,
        v12,
        v13,
        v14,
        v15,
        m,
        [12, 13, 9, 11, 15, 10, 14, 8, 7, 2, 5, 3, 0, 1, 6, 4]
    );
    round_scalar!(
        v0,
        v1,
        v2,
        v3,
        v4,
        v5,
        v6,
        v7,
        v8,
        v9,
        v10,
        v11,
        v12,
        v13,
        v14,
        v15,
        m,
        [9, 14, 11, 5, 8, 12, 15, 1, 13, 3, 0, 10, 2, 6, 4, 7]
    );
    round_scalar!(
        v0,
        v1,
        v2,
        v3,
        v4,
        v5,
        v6,
        v7,
        v8,
        v9,
        v10,
        v11,
        v12,
        v13,
        v14,
        v15,
        m,
        [11, 15, 5, 0, 1, 9, 8, 6, 14, 10, 2, 12, 3, 4, 7, 13]
    );

    [
        v0 ^ v8,
        v1 ^ v9,
        v2 ^ v10,
        v3 ^ v11,
        v4 ^ v12,
        v5 ^ v13,
        v6 ^ v14,
        v7 ^ v15,
    ]
}

/// Auto-vectorizing SoA quarter-round across `N` independent BLAKE3 chunks.
#[inline(always)]
fn g_soa<const N: usize>(
    a: &mut [u32; N],
    b: &mut [u32; N],
    c: &mut [u32; N],
    d: &mut [u32; N],
    mx: &[u32; N],
    my: &[u32; N],
) {
    for i in 0..N {
        let mut va = a[i];
        let mut vb = b[i];
        let mut vc = c[i];
        let mut vd = d[i];
        va = va.wrapping_add(vb).wrapping_add(mx[i]);
        vd = (vd ^ va).rotate_right(16);
        vc = vc.wrapping_add(vd);
        vb = (vb ^ vc).rotate_right(12);
        va = va.wrapping_add(vb).wrapping_add(my[i]);
        vd = (vd ^ va).rotate_right(8);
        vc = vc.wrapping_add(vd);
        vb = (vb ^ vc).rotate_right(7);
        a[i] = va;
        b[i] = vb;
        c[i] = vc;
        d[i] = vd;
    }
}

/// Non-inlined 7-round SoA block compression kernel over `N` parallel chunks.
///
/// Keeping `#[inline(never)]` prevents LLVM from unrolling the outer 16-block chunk loop
/// into scalarized stack spills, enabling clean loop vectorization into 512-bit AVX-512,
/// 256-bit AVX2, or 128-bit SSE2/NEON vector instructions across `N in {4, 8, 16}`.
#[inline(never)]
fn compress_block_soa<const N: usize>(
    cv: &mut [[u32; N]; 8],
    m: &[[u32; N]; 16],
    ctr_lo: &[u32; N],
    ctr_hi: &[u32; N],
    flags: u32,
) {
    let mut v0 = cv[0];
    let mut v1 = cv[1];
    let mut v2 = cv[2];
    let mut v3 = cv[3];
    let mut v4 = cv[4];
    let mut v5 = cv[5];
    let mut v6 = cv[6];
    let mut v7 = cv[7];
    let mut v8 = [IV[0]; N];
    let mut v9 = [IV[1]; N];
    let mut v10 = [IV[2]; N];
    let mut v11 = [IV[3]; N];
    let mut v12 = *ctr_lo;
    let mut v13 = *ctr_hi;
    let mut v14 = [BLOCK_LEN as u32; N];
    let mut v15 = [flags; N];

    for s in &MSG_SCHEDULE {
        g_soa(&mut v0, &mut v4, &mut v8, &mut v12, &m[s[0]], &m[s[1]]);
        g_soa(&mut v1, &mut v5, &mut v9, &mut v13, &m[s[2]], &m[s[3]]);
        g_soa(&mut v2, &mut v6, &mut v10, &mut v14, &m[s[4]], &m[s[5]]);
        g_soa(&mut v3, &mut v7, &mut v11, &mut v15, &m[s[6]], &m[s[7]]);
        g_soa(&mut v0, &mut v5, &mut v10, &mut v15, &m[s[8]], &m[s[9]]);
        g_soa(&mut v1, &mut v6, &mut v11, &mut v12, &m[s[10]], &m[s[11]]);
        g_soa(&mut v2, &mut v7, &mut v8, &mut v13, &m[s[12]], &m[s[13]]);
        g_soa(&mut v3, &mut v4, &mut v9, &mut v14, &m[s[14]], &m[s[15]]);
    }

    for i in 0..N {
        cv[0][i] = v0[i] ^ v8[i];
        cv[1][i] = v1[i] ^ v9[i];
        cv[2][i] = v2[i] ^ v10[i];
        cv[3][i] = v3[i] ^ v11[i];
        cv[4][i] = v4[i] ^ v12[i];
        cv[5][i] = v5[i] ^ v13[i];
        cv[6][i] = v6[i] ^ v14[i];
        cv[7][i] = v7[i] ^ v15[i];
    }
}

/// Compress `N` independent full 1,024-byte BLAKE3 chunks in parallel using SoA layout.
fn compress_chunks_nx<const N: usize>(
    chunks: &[[u8; CHUNK_LEN]; N],
    base_counter: u64,
) -> [[u32; 8]; N] {
    let mut cv = Aligned([
        [IV[0]; N], [IV[1]; N], [IV[2]; N], [IV[3]; N], [IV[4]; N], [IV[5]; N], [IV[6]; N],
        [IV[7]; N],
    ]);
    let mut ctr_lo = Aligned([0u32; N]);
    let mut ctr_hi = Aligned([0u32; N]);
    for lane in 0..N {
        let c = base_counter.wrapping_add(lane as u64);
        ctr_lo.0[lane] = c as u32;
        ctr_hi.0[lane] = (c >> 32) as u32;
    }

    let mut m = Aligned([[0u32; N]; 16]);
    for blk in 0..16 {
        let off = blk * BLOCK_LEN;
        for (ln, chunk) in chunks.iter().enumerate() {
            let (words, _) = chunk[off..off + BLOCK_LEN].as_chunks::<4>();
            for w in 0..16 {
                m.0[w][ln] = u32::from_le_bytes(words[w]);
            }
        }
        let flags = if blk == 0 {
            CHUNK_START
        } else if blk == 15 {
            CHUNK_END
        } else {
            0
        };
        compress_block_soa(&mut cv.0, &m.0, &ctr_lo.0, &ctr_hi.0, flags);
    }

    let mut out = [[0u32; 8]; N];
    for (ln, dst) in out.iter_mut().enumerate() {
        *dst = [
            cv.0[0][ln],
            cv.0[1][ln],
            cv.0[2][ln],
            cv.0[3][ln],
            cv.0[4][ln],
            cv.0[5][ln],
            cv.0[6][ln],
            cv.0[7][ln],
        ];
    }
    out
}

/// Compress `N` independent parent nodes (`2 * N` child chaining values) in parallel via
/// `compress_block_soa::<N>` with `PARENT` flag and `counter = 0`.
fn compress_parents_nx<const N: usize>(children: &[[u32; 8]]) -> [[u32; 8]; N] {
    debug_assert_eq!(children.len(), 2 * N);
    let mut cv = Aligned([
        [IV[0]; N], [IV[1]; N], [IV[2]; N], [IV[3]; N], [IV[4]; N], [IV[5]; N], [IV[6]; N],
        [IV[7]; N],
    ]);
    let mut m = Aligned([[0u32; N]; 16]);
    for lane in 0..N {
        let left = &children[lane * 2];
        let right = &children[lane * 2 + 1];
        for w in 0..8 {
            m.0[w][lane] = left[w];
            m.0[w + 8][lane] = right[w];
        }
    }
    let zeros = Aligned([0u32; N]);
    compress_block_soa(&mut cv.0, &m.0, &zeros.0, &zeros.0, PARENT);
    let mut out = [[0u32; 8]; N];
    for (ln, dst) in out.iter_mut().enumerate() {
        *dst = [
            cv.0[0][ln],
            cv.0[1][ln],
            cv.0[2][ln],
            cv.0[3][ln],
            cv.0[4][ln],
            cv.0[5][ln],
            cv.0[6][ln],
            cv.0[7][ln],
        ];
    }
    out
}

/// Collapse 16 contiguous leaf chunk CVs into a single 16-chunk subtree CV using SIMD parent
/// compression (`8x` + `4x` + 3 scalar merges instead of 15 scalar parent compressions).
fn merge_16_chunk_cvs(cvs: &[[u32; 8]; 16]) -> [u32; 8] {
    let lvl1 = compress_parents_nx::<8>(cvs);
    let lvl2 = compress_parents_nx::<4>(&lvl1);
    let p0 = parent_cv(&lvl2[0], &lvl2[1]);
    let p1 = parent_cv(&lvl2[2], &lvl2[3]);
    parent_cv(&p0, &p1)
}

/// Scalar 1-way full 1,024-byte chunk compression (used for `< 4 KiB` / tail chunks).
fn compress_chunk_1x(chunk: &[u8; CHUNK_LEN], chunk_counter: u64) -> [u32; 8] {
    let (blocks, _) = chunk.as_chunks::<BLOCK_LEN>();
    let mut cv = IV;
    for (blk, block) in blocks.iter().enumerate() {
        let m = words_from_le_bytes_64(block);
        let flags = if blk == 0 {
            CHUNK_START
        } else if blk == 15 {
            CHUNK_END
        } else {
            0
        };
        cv = compress_cv(&cv, &m, chunk_counter, BLOCK_LEN as u32, flags);
    }
    cv
}

/// Deferred final compression state for a chunk or parent node so the `ROOT` flag
/// can be applied strictly to the single final tree root.
#[derive(Clone, Copy)]
struct Output {
    input_cv: [u32; 8],
    block_words: [u32; 16],
    counter: u64,
    block_len: u32,
    flags: u32,
}

impl Output {
    #[inline(always)]
    fn chaining_value(&self) -> [u32; 8] {
        compress_cv(
            &self.input_cv,
            &self.block_words,
            self.counter,
            self.block_len,
            self.flags,
        )
    }

    #[inline(always)]
    fn root_32_bytes(&self) -> [u8; 32] {
        // For the first 32 bytes of BLAKE3 root output, output block counter is always 0.
        let words = compress_cv(
            &self.input_cv,
            &self.block_words,
            0,
            self.block_len,
            self.flags | ROOT,
        );
        words_to_le_bytes_32(&words)
    }
}

#[inline(always)]
fn parent_output(left_cv: &[u32; 8], right_cv: &[u32; 8]) -> Output {
    let block_words = [
        left_cv[0],
        left_cv[1],
        left_cv[2],
        left_cv[3],
        left_cv[4],
        left_cv[5],
        left_cv[6],
        left_cv[7],
        right_cv[0],
        right_cv[1],
        right_cv[2],
        right_cv[3],
        right_cv[4],
        right_cv[5],
        right_cv[6],
        right_cv[7],
    ];
    Output {
        input_cv: IV,
        block_words,
        counter: 0,
        block_len: BLOCK_LEN as u32,
        flags: PARENT,
    }
}

#[inline(always)]
fn parent_cv(left_cv: &[u32; 8], right_cv: &[u32; 8]) -> [u32; 8] {
    parent_output(left_cv, right_cv).chaining_value()
}

#[derive(Clone)]
struct ChunkState {
    cv: [u32; 8],
    chunk_counter: u64,
    block: [u8; BLOCK_LEN],
    block_len: u8,
    blocks_compressed: u8,
}

impl ChunkState {
    #[inline]
    fn new(chunk_counter: u64) -> Self {
        Self {
            cv: IV,
            chunk_counter,
            block: [0u8; BLOCK_LEN],
            block_len: 0,
            blocks_compressed: 0,
        }
    }

    #[inline]
    fn reset(&mut self, chunk_counter: u64) {
        self.cv = IV;
        self.chunk_counter = chunk_counter;
        self.block = [0u8; BLOCK_LEN];
        self.block_len = 0;
        self.blocks_compressed = 0;
    }

    #[inline]
    fn len(&self) -> usize {
        (self.blocks_compressed as usize) * BLOCK_LEN + (self.block_len as usize)
    }

    fn update(&mut self, mut input: &[u8]) {
        while !input.is_empty() {
            if self.block_len as usize == BLOCK_LEN {
                let block_words = words_from_le_bytes_64(&self.block);
                let flags = if self.blocks_compressed == 0 {
                    CHUNK_START
                } else {
                    0
                };
                self.cv = compress_cv(
                    &self.cv,
                    &block_words,
                    self.chunk_counter,
                    BLOCK_LEN as u32,
                    flags,
                );
                self.blocks_compressed += 1;
                self.block = [0u8; BLOCK_LEN];
                self.block_len = 0;
            }
            let want = BLOCK_LEN - (self.block_len as usize);
            let take = want.min(input.len());
            let start = self.block_len as usize;
            self.block[start..start + take].copy_from_slice(&input[..take]);
            self.block_len += take as u8;
            input = &input[take..];
        }
    }

    #[inline]
    fn output(&self) -> Output {
        let start_flag = if self.blocks_compressed == 0 {
            CHUNK_START
        } else {
            0
        };
        Output {
            input_cv: self.cv,
            block_words: words_from_le_bytes_64(&self.block),
            counter: self.chunk_counter,
            block_len: u32::from(self.block_len),
            flags: start_flag | CHUNK_END,
        }
    }
}

/// Incremental pure-safe BLAKE3 cryptographic hasher (256-bit default output).
#[derive(Clone)]
pub struct Blake3 {
    chunk_state: ChunkState,
    /// Pending subtree chaining values (max 54 completed subtrees + 1 lazily unmerged chunk).
    cv_stack: [[u32; 8]; 56],
    cv_stack_len: usize,
    total_chunks: u64,
}

impl Default for Blake3 {
    fn default() -> Self {
        Self::new()
    }
}

impl Blake3 {
    pub fn new() -> Self {
        Self {
            chunk_state: ChunkState::new(0),
            cv_stack: [[0u32; 8]; 56],
            cv_stack_len: 0,
            total_chunks: 0,
        }
    }

    #[inline(always)]
    fn push_cv(&mut self, cv: [u32; 8]) {
        self.cv_stack[self.cv_stack_len] = cv;
        self.cv_stack_len += 1;
    }

    #[inline(always)]
    fn pop_cv(&mut self) -> [u32; 8] {
        self.cv_stack_len -= 1;
        self.cv_stack[self.cv_stack_len]
    }

    /// Collapse completed power-of-2 subtrees on `cv_stack` down to `total_chunks.count_ones()`
    /// entries strictly BEFORE appending a subsequent chunk, preserving lazy root merging.
    #[inline(always)]
    fn merge_cv_stack(&mut self, total_chunks: u64) {
        let post_merge_len = total_chunks.count_ones() as usize;
        while self.cv_stack_len > post_merge_len {
            let right = self.pop_cv();
            let left = self.pop_cv();
            let parent = parent_cv(&left, &right);
            self.push_cv(parent);
        }
    }

    #[inline(always)]
    fn add_chunk_chaining_value(&mut self, cv: [u32; 8]) {
        self.merge_cv_stack(self.total_chunks);
        self.push_cv(cv);
        self.total_chunks += 1;
    }

    #[inline]
    fn add_chunk_cvs(&mut self, cvs: &[[u32; 8]]) {
        for &cv in cvs {
            self.add_chunk_chaining_value(cv);
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        if data.is_empty() {
            return;
        }

        // Complete an in-progress partial chunk first.
        if self.chunk_state.len() > 0 {
            let want = CHUNK_LEN - self.chunk_state.len();
            let take = want.min(data.len());
            self.chunk_state.update(&data[..take]);
            data = &data[take..];
            if data.is_empty() {
                // Keep a full 1 KiB chunk in `chunk_state` until another byte proves it is not ROOT.
                return;
            }
            debug_assert_eq!(self.chunk_state.len(), CHUNK_LEN);
            let cv = self.chunk_state.output().chaining_value();
            self.add_chunk_chaining_value(cv);
            self.chunk_state.reset(self.total_chunks);
        }

        // `chunk_state` is empty. Batch-compress full 1 KiB chunks whenever the overall message
        // is known to exceed 1 KiB (so the root is guaranteed to be a PARENT node, never chunk 0).
        if self.total_chunks > 0 || data.len() > CHUNK_LEN {
            let (full_chunks, rem) = data.as_chunks::<CHUNK_LEN>();

            // 16-way SoA batch vectorizes cleanly across AVX-512 (1×zmm), AVX2 (2×ymm), and
            // SSE2/NEON (4×xmm) via LLVM's loop vectorizer, followed by 8-way, 4-way, and 1-way.
            let (batches16, rest) = full_chunks.as_chunks::<16>();
            let tail_has_bytes = !rest.is_empty() || !rem.is_empty();
            for (bi, batch) in batches16.iter().enumerate() {
                let cvs = compress_chunks_nx::<16>(batch, self.total_chunks);
                let more_after = bi + 1 < batches16.len() || tail_has_bytes;
                if more_after && (self.total_chunks & 15) == 0 {
                    // This 16-chunk subtree is strictly non-root and 16-chunk aligned:
                    // collapse its 15 internal parent nodes in SIMD (8x + 4x + 3 scalar).
                    let subtree_cv = merge_16_chunk_cvs(&cvs);
                    self.merge_cv_stack(self.total_chunks);
                    self.push_cv(subtree_cv);
                    self.total_chunks += 16;
                } else {
                    self.add_chunk_cvs(&cvs);
                }
            }

            let (batches8, rest) = rest.as_chunks::<8>();
            for batch in batches8 {
                let cvs = compress_chunks_nx::<8>(batch, self.total_chunks);
                self.add_chunk_cvs(&cvs);
            }

            let (batches4, rest) = rest.as_chunks::<4>();
            for batch in batches4 {
                let cvs = compress_chunks_nx::<4>(batch, self.total_chunks);
                self.add_chunk_cvs(&cvs);
            }

            for chunk in rest {
                let cv = compress_chunk_1x(chunk, self.total_chunks);
                self.add_chunk_chaining_value(cv);
            }

            self.chunk_state.reset(self.total_chunks);
            data = rem;
        }

        if !data.is_empty() {
            self.chunk_state.update(data);
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        if self.total_chunks == 0 {
            return self.chunk_state.output().root_32_bytes();
        }
        let mut output = if self.chunk_state.len() > 0 {
            self.merge_cv_stack(self.total_chunks);
            self.chunk_state.output()
        } else {
            // `total_chunks >= 2` and `cv_stack_len >= 2` by invariant.
            let right = self.pop_cv();
            let left = self.pop_cv();
            parent_output(&left, &right)
        };
        while self.cv_stack_len > 0 {
            let left = self.pop_cv();
            output = parent_output(&left, &output.chaining_value());
        }
        output.root_32_bytes()
    }
}

/// Fast one-shot BLAKE3 digest over a single chunk (`<= 1,024` bytes) avoiding `cv_stack` init.
#[inline]
fn blake3_short_chunk(data: &[u8]) -> [u8; 32] {
    debug_assert!(data.len() <= CHUNK_LEN);
    let mut cv = IV;
    let mut off = 0usize;
    let mut blk = 0usize;
    while data.len() - off > BLOCK_LEN {
        let mut block = [0u8; BLOCK_LEN];
        block.copy_from_slice(&data[off..off + BLOCK_LEN]);
        let m = words_from_le_bytes_64(&block);
        let flags = if blk == 0 { CHUNK_START } else { 0 };
        cv = compress_cv(&cv, &m, 0, BLOCK_LEN as u32, flags);
        off += BLOCK_LEN;
        blk += 1;
    }
    let rem = &data[off..];
    let mut last_block = [0u8; BLOCK_LEN];
    last_block[..rem.len()].copy_from_slice(rem);
    let m = words_from_le_bytes_64(&last_block);
    let start_flag = if blk == 0 { CHUNK_START } else { 0 };
    let words = compress_cv(&cv, &m, 0, rem.len() as u32, start_flag | CHUNK_END | ROOT);
    words_to_le_bytes_32(&words)
}

/// Compute the 32-byte BLAKE3 digest of `data`.
pub fn blake3_bytes(data: &[u8]) -> [u8; 32] {
    if data.len() <= CHUNK_LEN {
        return blake3_short_chunk(data);
    }
    let mut h = Blake3::new();
    h.update(data);
    h.finalize()
}

#[cold]
#[inline(never)]
fn blake3_reader_with_fallback<R: Read>(reader: R) -> io::Result<(u64, [u8; 32])> {
    let mut fallback = [0u8; 16 * 1024];
    blake3_reader_with_buf(reader, &mut fallback)
}

/// Stream-hash any `Read` source through caller-provided `buf` (zero heap allocation).
///
/// Fills `buf` up to full capacity before feeding `Blake3::update` so short reads do not
/// fragment multi-chunk SIMD batches. Returns `(total_bytes_read, digest)`.
pub fn blake3_reader_with_buf<R: Read>(
    mut reader: R,
    buf: &mut [u8],
) -> io::Result<(u64, [u8; 32])> {
    if buf.is_empty() {
        return blake3_reader_with_fallback(reader);
    }
    let mut hasher = Blake3::new();
    let mut total = 0u64;
    loop {
        let mut filled = 0usize;
        while filled < buf.len() {
            match reader.read(&mut buf[filled..]) {
                Ok(0) => break,
                Ok(n) => filled += n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
        if filled == 0 {
            break;
        }
        total = total.saturating_add(filled as u64);
        hasher.update(&buf[..filled]);
        if filled < buf.len() {
            break;
        }
    }
    Ok((total, hasher.finalize()))
}

/// Stream-hash a regular file at `path` using a reusable caller buffer (zero per-file allocation).
#[cfg(feature = "native-io")]
pub fn blake3_file_with_buf(path: &Path, buf: &mut [u8]) -> io::Result<[u8; 32]> {
    let (file, _meta) = crate::fs_safe::open_regular_file_follow_symlinks(path, "blake3_io")
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e.detail))?;
    let (_bytes, digest) = blake3_reader_with_buf(file, buf)?;
    Ok(digest)
}

/// Stream-hash a regular file at `path` using a 64 KiB streaming buffer.
#[cfg(feature = "native-io")]
pub fn blake3_file(path: &Path) -> io::Result<[u8; 32]> {
    let mut buf = [0u8; 64 * 1024];
    blake3_file_with_buf(path, &mut buf)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sha256::bytes_to_hex;

    /// Official BLAKE3-team/BLAKE3 `test_vectors.json` digests for inputs
    /// `(0..len).map(|i| (i % 251) as u8)`.
    const OFFICIAL_VECTORS: &[(usize, &str)] = &[
        (
            0,
            "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262",
        ),
        (
            1,
            "2d3adedff11b61f14c886e35afa036736dcd87a74d27b5c1510225d0f592e213",
        ),
        (
            63,
            "e9bc37a594daad83be9470df7f7b3798297c3d834ce80ba85d6e207627b7db7b",
        ),
        (
            64,
            "4eed7141ea4a5cd4b788606bd23f46e212af9cacebacdc7d1f4c6dc7f2511b98",
        ),
        (
            65,
            "de1e5fa0be70df6d2be8fffd0e99ceaa8eb6e8c93a63f2d8d1c30ecb6b263dee",
        ),
        (
            1024,
            "42214739f095a406f3fc83deb889744ac00df831c10daa55189b5d121c855af7",
        ),
        (
            1025,
            "d00278ae47eb27b34faecf67b4fe263f82d5412916c1ffd97c8cb7fb814b8444",
        ),
        (
            2048,
            "e776b6028c7cd22a4d0ba182a8bf62205d2ef576467e838ed6f2529b85fba24a",
        ),
        (
            2049,
            "5f4d72f40d7a5f82b15ca2b2e44b1de3c2ef86c426c95c1af0b6879522563030",
        ),
        (
            4096,
            "015094013f57a5277b59d8475c0501042c0b642e531b0a1c8f58d2163229e969",
        ),
        (
            8192,
            "aae792484c8efe4f19e2ca7d371d8c467ffb10748d8a5a1ae579948f718a2a63",
        ),
        (
            16384,
            "f875d6646de28985646f34ee13be9a576fd515f76b5b0a26bb324735041ddde4",
        ),
        (
            31744,
            "62b6960e1a44bcc1eb1a611a8d6235b6b4b78f32e7abc4fb4c6cdcce94895c47",
        ),
        (
            102400,
            "bc3e3d41a1146b069abffad3c0d44860cf664390afce4d9661f7902e7943e085",
        ),
    ];

    fn make_test_input(len: usize) -> Vec<u8> {
        (0..len).map(|i| (i % 251) as u8).collect()
    }

    #[test]
    fn blake3_official_test_vectors_oneshot_and_incremental() {
        const CHUNK_SIZES: &[usize] = &[1, 7, 64, 1000, 1024, 4096, 8192, 16384];

        for &(len, expected) in OFFICIAL_VECTORS {
            let input = make_test_input(len);
            let got = bytes_to_hex(&blake3_bytes(&input));
            assert_eq!(got, expected, "one-shot mismatch for len={len}");

            for &step in CHUNK_SIZES {
                let mut h = Blake3::new();
                for slice in input.chunks(step) {
                    h.update(slice);
                }
                let inc_got = bytes_to_hex(&h.finalize());
                assert_eq!(
                    inc_got, expected,
                    "incremental mismatch for len={len}, step={step}"
                );
            }
        }
    }

    #[test]
    fn blake3_simd_kernels_match_scalar_1x_across_4x_8x_16x() {
        let input = make_test_input(16 * CHUNK_LEN);
        let (chunks, _) = input.as_chunks::<CHUNK_LEN>();
        let base_ctr = 0x0000_0001_ffff_fff9u64; // exercises 32-bit counter wraparound too!

        let scalar: Vec<[u32; 8]> = chunks
            .iter()
            .enumerate()
            .map(|(i, c)| compress_chunk_1x(c, base_ctr + i as u64))
            .collect();

        let (b4, _) = chunks.as_chunks::<4>();
        for (bi, batch) in b4.iter().enumerate() {
            let got = compress_chunks_nx::<4>(batch, base_ctr + (bi * 4) as u64);
            assert_eq!(&got[..], &scalar[bi * 4..bi * 4 + 4]);
        }

        let (b8, _) = chunks.as_chunks::<8>();
        for (bi, batch) in b8.iter().enumerate() {
            let got = compress_chunks_nx::<8>(batch, base_ctr + (bi * 8) as u64);
            assert_eq!(&got[..], &scalar[bi * 8..bi * 8 + 8]);
        }

        let (b16, _) = chunks.as_chunks::<16>();
        let got16 = compress_chunks_nx::<16>(&b16[0], base_ctr);
        assert_eq!(&got16[..], &scalar[..]);
    }

    #[test]
    fn blake3_reader_with_buf_handles_short_reads_and_empty_buf() {
        struct ShortReader<'a> {
            data: &'a [u8],
            pos: usize,
            max_step: usize,
        }
        impl Read for ShortReader<'_> {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                if self.pos >= self.data.len() {
                    return Ok(0);
                }
                let n = (self.data.len() - self.pos)
                    .min(buf.len())
                    .min(self.max_step);
                buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
                self.pos += n;
                Ok(n)
            }
        }

        let input = make_test_input(31744);
        let expected = blake3_bytes(&input);

        let mut buf = vec![0u8; 64 * 1024];
        let (n1, d1) = blake3_reader_with_buf(
            ShortReader {
                data: &input,
                pos: 0,
                max_step: 333,
            },
            &mut buf,
        )
        .unwrap();
        assert_eq!(n1 as usize, input.len());
        assert_eq!(d1, expected);

        let mut empty = [];
        let (n2, d2) = blake3_reader_with_buf(&input[..], &mut empty).unwrap();
        assert_eq!(n2 as usize, input.len());
        assert_eq!(d2, expected);
    }

    #[test]
    fn blake3_subtree_boundaries_unaligned_and_clone_midstream() {
        // Independent scalar reference: feeding <= 512 bytes per update never enters the
        // multi-chunk SIMD batch or 16-chunk subtree merge path.
        let scalar_ref = |data: &[u8]| -> [u8; 32] {
            let mut h = Blake3::new();
            for chunk in data.chunks(512) {
                h.update(chunk);
            }
            h.finalize()
        };

        // 1. Length 16385 (`more_after` triggered via `rem` alone) and exact 16-chunk multiples
        //    32768 (2 × 16 KiB) and 65536 (4 × 16 KiB).
        for &len in &[16_385usize, 32_768, 65_536] {
            let input = make_test_input(len);
            let expected = scalar_ref(&input);
            assert_eq!(
                blake3_bytes(&input),
                expected,
                "one-shot boundary mismatch for len={len}"
            );
            for &step in &[1024usize, 16_384, 16_385, 32_768] {
                let mut h = Blake3::new();
                for slice in input.chunks(step) {
                    h.update(slice);
                }
                assert_eq!(
                    h.finalize(),
                    expected,
                    "incremental boundary mismatch for len={len}, step={step}"
                );
            }
        }

        // 2. Unaligned `update(1024) + update(16384)` (and with trailing bytes) where
        //    `(total_chunks & 15) == 1 != 0` on entering the 16-chunk batch loop.
        for &tail in &[0usize, 1, 77, 1024] {
            let input = make_test_input(1024 + 16_384 + tail);
            let expected = scalar_ref(&input);
            assert_eq!(blake3_bytes(&input), expected);

            let mut h = Blake3::new();
            h.update(&input[..1024]);
            h.update(&input[1024..1024 + 16_384]);
            if tail > 0 {
                h.update(&input[1024 + 16_384..]);
            }
            assert_eq!(
                h.finalize(),
                expected,
                "unaligned 1024+16384+{tail} mismatch"
            );
        }

        // 3. Mid-stream `Blake3::clone().finalize()` matches single-shot `blake3_bytes(prefix)`
        //    while the original hasher keeps updating and matches `blake3_bytes(full)`.
        let full = make_test_input(65_536 + 777);
        let full_expected = blake3_bytes(&full);
        let checkpoints = [
            0usize,
            37,
            1024,
            1025,
            16_384,
            16_385,
            32_768,
            40_000,
            full.len(),
        ];
        let mut h = Blake3::new();
        let mut pos = 0usize;
        for &cp in &checkpoints {
            if cp > pos {
                h.update(&full[pos..cp]);
                pos = cp;
            }
            assert_eq!(
                h.clone().finalize(),
                blake3_bytes(&full[..cp]),
                "mid-stream clone finalize mismatch at cp={cp}"
            );
        }
        assert_eq!(h.finalize(), full_expected);
    }

    #[cfg(feature = "native-io")]
    #[test]
    fn blake3_file_and_with_buf_match_blake3_bytes() {
        let mut path = std::env::temp_dir();
        path.push(format!(
            "sieve_blake3_file_test_{}_{:?}.bin",
            std::process::id(),
            std::thread::current().id()
        ));
        let input = make_test_input(140_000);
        std::fs::write(&path, &input).unwrap();
        let expected = blake3_bytes(&input);
        let d_file = blake3_file(&path).unwrap();
        let mut buf = vec![0u8; 64 * 1024];
        let d_buf = blake3_file_with_buf(&path, &mut buf).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(d_file, expected);
        assert_eq!(d_buf, expected);
    }
}
