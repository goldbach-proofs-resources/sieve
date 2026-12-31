//! Streaming byte sinks, stripe pullers, and pipelined payload I/O.
#[cfg(feature = "native-io")]
use super::codec::*;
#[cfg(feature = "native-io")]
use super::integrity::*;
use super::*;

// Little-Endian Streaming Sink Helpers (Memory & Direct File I/O)
// =============================================================================

pub(super) trait SnapSink {
    fn write_bytes(&mut self, data: &[u8]) -> Result<(), KernelError>;
    fn written(&self) -> u64;
}

pub(super) struct VecSink {
    pub(super) buf: Vec<u8>,
    pub(super) start_offset: usize,
}

impl SnapSink for VecSink {
    #[inline]
    fn write_bytes(&mut self, data: &[u8]) -> Result<(), KernelError> {
        self.buf.extend_from_slice(data);
        Ok(())
    }

    #[inline]
    fn written(&self) -> u64 {
        (self.buf.len() - self.start_offset) as u64
    }
}

/// Zero-allocation byte-counting sink used to measure exact section and payload byte
/// lengths by executing the authoritative section encoders directly (zero TOC/encoder drift).
pub(super) struct CountingSink(pub(super) u64);

impl SnapSink for CountingSink {
    #[inline]
    fn write_bytes(&mut self, data: &[u8]) -> Result<(), KernelError> {
        self.0 = self
            .0
            .checked_add(data.len() as u64)
            .ok_or_else(|| corrupt("snapshot payload length overflow"))?;
        Ok(())
    }

    #[inline]
    fn written(&self) -> u64 {
        self.0
    }
}

#[cfg(feature = "native-io")]
pub(super) struct SerialStripeSink<'a> {
    out: BufWriter<&'a mut File>,
    stripe_buf: Vec<u8>,
    stripe_size: usize,
    stripes: Vec<[u8; 32]>,
    written: u64,
}

#[cfg(feature = "native-io")]
impl<'a> SerialStripeSink<'a> {
    pub(super) fn new(
        file: &'a mut File,
        stripe_size: usize,
        expected_payload: usize,
    ) -> Result<Self, KernelError> {
        let cap = stripe_size.min(expected_payload.max(64 * 1024));
        let mut stripe_buf = Vec::new();
        stripe_buf
            .try_reserve_exact(cap)
            .map_err(|_| corrupt("snapshot serial stripe buffer allocation failed"))?;
        Ok(Self {
            out: BufWriter::with_capacity(1024 * 1024, file),
            stripe_buf,
            stripe_size,
            stripes: Vec::new(),
            written: 0,
        })
    }

    fn flush_stripe(&mut self) -> Result<(), KernelError> {
        if self.stripe_buf.is_empty() {
            return Ok(());
        }
        let dig = sha256_bytes(&self.stripe_buf);
        self.stripes.push(dig);
        self.out.write_all(&self.stripe_buf).map_err(|e| {
            KernelError::new(
                "SNAPSHOT_IO",
                format!("failed to write snapshot payload: {e}"),
            )
        })?;
        self.stripe_buf.clear();
        Ok(())
    }

    pub(super) fn finish(mut self) -> Result<Vec<[u8; 32]>, KernelError> {
        self.flush_stripe()?;
        if self.stripes.is_empty() {
            self.stripes.push(Sha256::new().finalize());
        }
        self.out.flush().map_err(|e| {
            KernelError::new(
                "SNAPSHOT_IO",
                format!("failed to flush snapshot payload: {e}"),
            )
        })?;
        Ok(self.stripes)
    }
}

#[cfg(feature = "native-io")]
impl SnapSink for SerialStripeSink<'_> {
    #[inline]
    fn write_bytes(&mut self, mut data: &[u8]) -> Result<(), KernelError> {
        self.written = self
            .written
            .checked_add(data.len() as u64)
            .ok_or_else(|| corrupt("snapshot payload length overflow"))?;
        while !data.is_empty() {
            let space = self.stripe_size - self.stripe_buf.len();
            let take = data.len().min(space);
            self.stripe_buf.extend_from_slice(&data[..take]);
            data = &data[take..];
            if self.stripe_buf.len() == self.stripe_size {
                self.flush_stripe()?;
            }
        }
        Ok(())
    }

    #[inline]
    fn written(&self) -> u64 {
        self.written
    }
}

/// Pipelined multi-stripe sink: encodes into bounded 16 MiB stripe buffers on the caller thread
/// while background worker threads compute SHA-256 digests in parallel and a dedicated writer
/// thread flushes stripes sequentially to disk and recycles buffers.
#[cfg(feature = "native-io")]
pub(super) struct PipelinedStripeSink<'a> {
    cur: Vec<u8>,
    stripe_size: usize,
    stripe_idx: usize,
    raw_tx: Option<mpsc::Sender<(usize, Vec<u8>)>>,
    recycle_rx: mpsc::Receiver<Vec<u8>>,
    abort: &'a AtomicBool,
    written: u64,
}

#[cfg(feature = "native-io")]
impl<'a> PipelinedStripeSink<'a> {
    pub(super) fn new(
        first_buf: Vec<u8>,
        stripe_size: usize,
        raw_tx: mpsc::Sender<(usize, Vec<u8>)>,
        recycle_rx: mpsc::Receiver<Vec<u8>>,
        abort: &'a AtomicBool,
    ) -> Self {
        Self {
            cur: first_buf,
            stripe_size,
            stripe_idx: 0,
            raw_tx: Some(raw_tx),
            recycle_rx,
            abort,
            written: 0,
        }
    }

    fn flush_full_stripe(&mut self) -> Result<(), KernelError> {
        if self.abort.load(Ordering::Acquire) {
            return Err(KernelError::new(
                "SNAPSHOT_IO",
                "snapshot background writer aborted",
            ));
        }
        let idx = self.stripe_idx;
        self.stripe_idx += 1;
        let full = std::mem::take(&mut self.cur);
        if let Some(tx) = &self.raw_tx {
            if tx.send((idx, full)).is_err() {
                return Err(KernelError::new(
                    "SNAPSHOT_IO",
                    "snapshot background hash worker closed",
                ));
            }
        }
        let mut next = self.recycle_rx.recv().map_err(|_| {
            KernelError::new("SNAPSHOT_IO", "snapshot background writer terminated early")
        })?;
        next.clear();
        self.cur = next;
        Ok(())
    }

    pub(super) fn finish(mut self) -> Result<(), KernelError> {
        if !self.cur.is_empty() {
            if self.abort.load(Ordering::Acquire) {
                return Err(KernelError::new(
                    "SNAPSHOT_IO",
                    "snapshot background writer aborted",
                ));
            }
            let idx = self.stripe_idx;
            self.stripe_idx += 1;
            let tail = std::mem::take(&mut self.cur);
            if let Some(tx) = &self.raw_tx {
                if tx.send((idx, tail)).is_err() {
                    return Err(KernelError::new(
                        "SNAPSHOT_IO",
                        "snapshot background hash worker closed",
                    ));
                }
            }
        }
        // Drop `raw_tx` so hash workers drain and terminate cleanly.
        self.raw_tx = None;
        Ok(())
    }
}

#[cfg(feature = "native-io")]
impl SnapSink for PipelinedStripeSink<'_> {
    #[inline]
    fn write_bytes(&mut self, mut data: &[u8]) -> Result<(), KernelError> {
        self.written = self
            .written
            .checked_add(data.len() as u64)
            .ok_or_else(|| corrupt("snapshot payload length overflow"))?;
        while !data.is_empty() {
            let space = self.stripe_size - self.cur.len();
            let take = data.len().min(space);
            self.cur.extend_from_slice(&data[..take]);
            data = &data[take..];
            if self.cur.len() == self.stripe_size {
                self.flush_full_stripe()?;
            }
        }
        Ok(())
    }

    #[inline]
    fn written(&self) -> u64 {
        self.written
    }
}

// =============================================================================
// Bounds-Checked, OOM-Capped Reader Helpers (Memory & Streaming File)
// =============================================================================

pub(super) trait SnapSource {
    fn remaining(&self) -> usize;
    /// Return a non-empty contiguous verified slice of upcoming bytes (<= `remaining()`),
    /// or an empty slice iff `remaining() == 0`.
    fn peek_slice(&mut self) -> Result<&[u8], KernelError>;
    /// Advance past `n` bytes previously returned by `peek_slice()`.
    fn consume(&mut self, n: usize);
    fn read_exact_bytes(&mut self, dst: &mut [u8]) -> Result<(), KernelError>;
    fn read_byte_vec(&mut self, len: usize) -> Result<Vec<u8>, KernelError>;
}

pub(super) struct SliceSource<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> SliceSource<'a> {
    pub(super) fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
}

impl SnapSource for SliceSource<'_> {
    #[inline]
    fn remaining(&self) -> usize {
        self.data.len() - self.pos
    }

    #[inline]
    fn peek_slice(&mut self) -> Result<&[u8], KernelError> {
        Ok(&self.data[self.pos..])
    }

    #[inline]
    fn consume(&mut self, n: usize) {
        self.pos += n;
    }

    #[inline]
    fn read_exact_bytes(&mut self, dst: &mut [u8]) -> Result<(), KernelError> {
        let end = self
            .pos
            .checked_add(dst.len())
            .ok_or_else(|| corrupt("snapshot read offset overflow"))?;
        if end > self.data.len() {
            return Err(corrupt("unexpected EOF in snapshot section"));
        }
        dst.copy_from_slice(&self.data[self.pos..end]);
        self.pos = end;
        Ok(())
    }

    fn read_byte_vec(&mut self, len: usize) -> Result<Vec<u8>, KernelError> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| corrupt("snapshot read offset overflow"))?;
        if end > self.data.len() {
            return Err(corrupt("unexpected EOF in snapshot section"));
        }
        let mut out = Vec::new();
        out.try_reserve_exact(len)
            .map_err(|_| corrupt("snapshot allocation failed"))?;
        out.extend_from_slice(&self.data[self.pos..end]);
        self.pos = end;
        Ok(out)
    }
}

/// Source of SHA-256-verified 16 MiB (or custom `stripe_size`) payload stripes read in a single
/// forward pass over the snapshot file (zero seeks, zero TOCTOU).
#[cfg(feature = "native-io")]
pub(super) trait StripePuller {
    fn next_stripe(&mut self) -> Result<Option<Vec<u8>>, KernelError>;
    fn recycle_stripe(&mut self, buf: Vec<u8>);
    fn abort(&mut self);
}

#[cfg(feature = "native-io")]
pub(super) fn verify_no_trailing_bytes(file: &mut File) -> Result<(), KernelError> {
    let mut extra = [0u8; 1];
    loop {
        match file.read(&mut extra) {
            Ok(0) => return Ok(()),
            Ok(_) => {
                return Err(corrupt(
                    "snapshot file grew or has trailing bytes during verification",
                ));
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => {
                return Err(KernelError::new(
                    "SNAPSHOT_IO",
                    format!("failed checking snapshot EOF: {e}"),
                ));
            }
        }
    }
}

/// Single-threaded single-pass stripe verifier: reads each full stripe once, hashes the entire
/// stripe in one `sha256_bytes` call (eliminating per-field I/O and SHA-256 calls), and exposes
/// contiguous verified `&[u8]` slices to the decoder.
#[cfg(feature = "native-io")]
pub(super) struct SerialStripePuller {
    file: File,
    recorded_stripes: Vec<[u8; 32]>,
    stripe_size: usize,
    payload_len: usize,
    bytes_read: usize,
    stripe_idx: usize,
    full_hasher: Option<Sha256>,
    spare: Option<Vec<u8>>,
}

#[cfg(feature = "native-io")]
impl SerialStripePuller {
    pub(super) fn new(
        file: File,
        recorded_stripes: Vec<[u8; 32]>,
        stripe_size: usize,
        payload_len: usize,
        full_hasher: Option<Sha256>,
    ) -> Self {
        Self {
            file,
            recorded_stripes,
            stripe_size,
            payload_len,
            bytes_read: 0,
            stripe_idx: 0,
            full_hasher,
            spare: None,
        }
    }

    pub(super) fn finish(mut self) -> Result<Option<[u8; 32]>, KernelError> {
        if self.payload_len == 0 {
            let empty = Sha256::new().finalize();
            if self.recorded_stripes.len() != 1 || self.recorded_stripes[0] != empty {
                return Err(corrupt(
                    "snapshot payload stripe SHA-256 verification failed (corrupted or tampered payload)",
                ));
            }
            self.stripe_idx = 1;
        }
        if self.stripe_idx != self.recorded_stripes.len() {
            return Err(corrupt(
                "snapshot payload stripe count mismatch after streaming verification",
            ));
        }
        verify_no_trailing_bytes(&mut self.file)?;
        Ok(self.full_hasher.map(|h| h.finalize()))
    }
}

#[cfg(feature = "native-io")]
impl StripePuller for SerialStripePuller {
    fn next_stripe(&mut self) -> Result<Option<Vec<u8>>, KernelError> {
        if self.bytes_read >= self.payload_len {
            return Ok(None);
        }
        let take = self.stripe_size.min(self.payload_len - self.bytes_read);
        let mut buf = self.spare.take().unwrap_or_default();
        if buf.capacity() < take {
            buf.clear();
            buf.try_reserve_exact(take)
                .map_err(|_| corrupt("snapshot stripe buffer allocation failed"))?;
        }
        buf.resize(take, 0);
        self.file.read_exact(&mut buf).map_err(|e| {
            if e.kind() == io::ErrorKind::UnexpectedEof {
                corrupt("snapshot truncated during streaming verification")
            } else {
                KernelError::new(
                    "SNAPSHOT_IO",
                    format!("failed reading snapshot section: {e}"),
                )
            }
        })?;
        if let Some(fh) = &mut self.full_hasher {
            fh.update(&buf);
        }
        let actual = sha256_bytes(&buf);
        let Some(expected) = self.recorded_stripes.get(self.stripe_idx) else {
            return Err(corrupt("snapshot stripe index out of bounds"));
        };
        if actual != *expected {
            return Err(corrupt(
                "snapshot payload stripe SHA-256 verification failed (corrupted or tampered payload)",
            ));
        }
        self.bytes_read += take;
        self.stripe_idx += 1;
        Ok(Some(buf))
    }

    fn recycle_stripe(&mut self, buf: Vec<u8>) {
        self.spare = Some(buf);
    }

    fn abort(&mut self) {
        self.spare = None;
    }
}

/// Multi-threaded bounded stripe consumer receiving SHA-256-verified stripes in strict order from
/// parallel hash workers while recycling buffers back to the sequential file reader thread.
#[cfg(feature = "native-io")]
pub(super) struct ParallelStripePuller<'a> {
    verified_rx: mpsc::Receiver<Result<(usize, Vec<u8>), KernelError>>,
    recycle_tx: Option<mpsc::Sender<Vec<u8>>>,
    abort: &'a AtomicBool,
    next_expected: usize,
    stripe_count: usize,
    pending: Vec<Option<Vec<u8>>>,
}

#[cfg(feature = "native-io")]
impl<'a> ParallelStripePuller<'a> {
    pub(super) fn new(
        verified_rx: mpsc::Receiver<Result<(usize, Vec<u8>), KernelError>>,
        recycle_tx: mpsc::Sender<Vec<u8>>,
        abort: &'a AtomicBool,
        stripe_count: usize,
        num_bufs: usize,
    ) -> Self {
        Self {
            verified_rx,
            recycle_tx: Some(recycle_tx),
            abort,
            next_expected: 0,
            stripe_count,
            pending: vec![None; num_bufs + 2],
        }
    }

    pub(super) fn finish(mut self) -> Result<(), KernelError> {
        self.recycle_tx = None;
        if self.next_expected != self.stripe_count {
            return Err(corrupt(
                "snapshot payload stripe count mismatch after streaming verification",
            ));
        }
        Ok(())
    }
}

#[cfg(feature = "native-io")]
impl StripePuller for ParallelStripePuller<'_> {
    fn next_stripe(&mut self) -> Result<Option<Vec<u8>>, KernelError> {
        if self.next_expected >= self.stripe_count {
            return Ok(None);
        }
        let cap = self.pending.len();
        let slot = self.next_expected % cap;
        if let Some(buf) = self.pending[slot].take() {
            self.next_expected += 1;
            return Ok(Some(buf));
        }
        loop {
            match self.verified_rx.recv() {
                Ok(Ok((idx, buf))) => {
                    if idx == self.next_expected {
                        self.next_expected += 1;
                        return Ok(Some(buf));
                    }
                    self.pending[idx % cap] = Some(buf);
                }
                Ok(Err(err)) => {
                    self.abort();
                    return Err(err);
                }
                Err(_) => {
                    self.abort();
                    return Err(corrupt("snapshot truncated during streaming verification"));
                }
            }
        }
    }

    fn recycle_stripe(&mut self, buf: Vec<u8>) {
        if let Some(tx) = &self.recycle_tx {
            let _ = tx.send(buf);
        }
    }

    fn abort(&mut self) {
        self.abort.store(true, Ordering::Release);
        self.recycle_tx = None;
        self.pending.fill(None);
    }
}

/// Forward-only buffered cursor over verified payload stripes.
#[cfg(feature = "native-io")]
pub(super) struct BufferedStripeStream<P: StripePuller> {
    pub(super) puller: P,
    pub(super) cur: Vec<u8>,
    pub(super) pos: usize,
    pub(super) bytes_consumed: usize,
    pub(super) payload_len: usize,
}

#[cfg(feature = "native-io")]
impl<P: StripePuller> BufferedStripeStream<P> {
    pub(super) fn new(puller: P, payload_len: usize) -> Self {
        Self {
            puller,
            cur: Vec::new(),
            pos: 0,
            bytes_consumed: 0,
            payload_len,
        }
    }

    #[inline]
    fn ensure_buffered(&mut self) -> Result<(), KernelError> {
        if self.pos < self.cur.len() {
            return Ok(());
        }
        if !self.cur.is_empty() {
            let old = std::mem::take(&mut self.cur);
            self.puller.recycle_stripe(old);
            self.pos = 0;
        }
        match self.puller.next_stripe()? {
            Some(next) => {
                self.cur = next;
                self.pos = 0;
                Ok(())
            }
            None => Err(corrupt("unexpected EOF in snapshot section")),
        }
    }

    #[inline]
    fn peek_slice(&mut self, max_len: usize) -> Result<&[u8], KernelError> {
        if max_len == 0 {
            return Ok(&[]);
        }
        self.ensure_buffered()?;
        let avail = (self.cur.len() - self.pos).min(max_len);
        Ok(&self.cur[self.pos..self.pos + avail])
    }

    #[inline]
    fn consume(&mut self, n: usize) {
        self.pos += n;
        self.bytes_consumed += n;
    }

    fn read_exact_payload(&mut self, mut dst: &mut [u8]) -> Result<(), KernelError> {
        while !dst.is_empty() {
            let avail = self.peek_slice(dst.len())?;
            let n = avail.len();
            dst[..n].copy_from_slice(avail);
            self.consume(n);
            dst = &mut dst[n..];
        }
        Ok(())
    }

    pub(super) fn skip_and_verify(&mut self, mut len: usize) -> Result<(), KernelError> {
        while len > 0 {
            let n = self.peek_slice(len)?.len();
            self.consume(n);
            len -= n;
        }
        Ok(())
    }

    pub(super) fn drain_remaining(mut self) -> Result<P, KernelError> {
        if self.bytes_consumed < self.payload_len {
            let rem = self.payload_len - self.bytes_consumed;
            self.skip_and_verify(rem)?;
        }
        if !self.cur.is_empty() {
            let old = std::mem::take(&mut self.cur);
            self.puller.recycle_stripe(old);
        }
        Ok(self.puller)
    }

    pub(super) fn abort(&mut self) {
        self.cur.clear();
        self.pos = 0;
        self.puller.abort();
    }
}

#[cfg(feature = "native-io")]
pub(super) struct BufferedSectionSource<'a, P: StripePuller> {
    stream: &'a mut BufferedStripeStream<P>,
    remaining: usize,
}

#[cfg(feature = "native-io")]
impl<'a, P: StripePuller> BufferedSectionSource<'a, P> {
    pub(super) fn new(stream: &'a mut BufferedStripeStream<P>, len: usize) -> Self {
        Self {
            stream,
            remaining: len,
        }
    }
}

#[cfg(feature = "native-io")]
impl<P: StripePuller> SnapSource for BufferedSectionSource<'_, P> {
    #[inline]
    fn remaining(&self) -> usize {
        self.remaining
    }

    #[inline]
    fn peek_slice(&mut self) -> Result<&[u8], KernelError> {
        self.stream.peek_slice(self.remaining)
    }

    #[inline]
    fn consume(&mut self, n: usize) {
        self.stream.consume(n);
        self.remaining -= n;
    }

    #[inline]
    fn read_exact_bytes(&mut self, dst: &mut [u8]) -> Result<(), KernelError> {
        if dst.len() > self.remaining {
            return Err(corrupt("unexpected EOF in snapshot section"));
        }
        self.stream.read_exact_payload(dst)?;
        self.remaining -= dst.len();
        Ok(())
    }

    fn read_byte_vec(&mut self, len: usize) -> Result<Vec<u8>, KernelError> {
        if len > self.remaining {
            return Err(corrupt("unexpected EOF in snapshot section"));
        }
        let mut out = Vec::new();
        out.try_reserve_exact(len)
            .map_err(|_| corrupt("snapshot allocation failed"))?;
        out.resize(len, 0);
        self.read_exact_bytes(&mut out)?;
        Ok(out)
    }
}

#[cfg(feature = "native-io")]
#[allow(clippy::too_many_arguments)]
pub(super) fn stream_write_payload_pipelined(
    file: &mut File,
    arena: &GlobalArena,
    opts: &SnapshotSaveOptions<'_>,
    cached_bignats: &[Vec<u8>],
    version: u32,
    lazy_meta: Option<&SnapshotLazyMeta>,
    stripe_size: usize,
    expected_stripes: usize,
) -> Result<(TocList, u64, Vec<[u8; 32]>), KernelError> {
    let num_workers = opts.threads.clamp(1, 4).min(expected_stripes);
    let num_bufs = (num_workers + 1).min(expected_stripes).max(2);
    let (recycle_tx, recycle_rx) = mpsc::channel::<Vec<u8>>();
    let (raw_tx, raw_rx) = mpsc::channel::<(usize, Vec<u8>)>();
    let (hashed_tx, hashed_rx) = mpsc::channel::<(usize, Vec<u8>, [u8; 32])>();
    let raw_rx = Mutex::new(raw_rx);
    let abort = AtomicBool::new(false);

    let mut first_buf = Vec::new();
    first_buf
        .try_reserve_exact(stripe_size)
        .map_err(|_| corrupt("snapshot pipeline stripe buffer allocation failed"))?;
    for _ in 1..num_bufs {
        let mut buf = Vec::new();
        buf.try_reserve_exact(stripe_size)
            .map_err(|_| corrupt("snapshot pipeline stripe buffer allocation failed"))?;
        let _ = recycle_tx.send(buf);
    }

    let mut enc_res: Result<(TocList, u64), KernelError> =
        Err(corrupt("snapshot encoder did not run"));
    let mut writer_res: Result<Vec<[u8; 32]>, KernelError> =
        Err(corrupt("snapshot writer did not run"));

    std::thread::scope(|scope| {
        let raw_rx_ref = &raw_rx;
        let abort_ref = &abort;

        // Spawn parallel SHA-256 hash workers.
        let mut worker_joins = Vec::with_capacity(num_workers);
        for _ in 0..num_workers {
            let htx = hashed_tx.clone();
            worker_joins.push(scope.spawn(move || loop {
                let item = {
                    let guard = raw_rx_ref.lock().unwrap_or_else(|e| e.into_inner());
                    guard.recv()
                };
                let Ok((idx, buf)) = item else {
                    break;
                };
                if abort_ref.load(Ordering::Acquire) {
                    continue;
                }
                let dig = sha256_bytes(&buf);
                if htx.send((idx, buf, dig)).is_err() {
                    break;
                }
            }));
        }
        drop(hashed_tx);

        // Spawn single sequential writer thread that orders stripes, writes to disk, and recycles buffers.
        let writer_handle = scope.spawn(move || -> Result<Vec<[u8; 32]>, KernelError> {
            let mut out = BufWriter::with_capacity(1024 * 1024, file);
            let mut stripes = Vec::new();
            stripes
                .try_reserve_exact(expected_stripes)
                .map_err(|_| corrupt("snapshot stripe digest table allocation failed"))?;
            let cap = num_bufs + 2;
            let mut pending: Vec<Option<(Vec<u8>, [u8; 32])>> = vec![None; cap];
            let mut next_idx = 0usize;
            while let Ok((idx, buf, dig)) = hashed_rx.recv() {
                if abort_ref.load(Ordering::Acquire) {
                    continue;
                }
                if idx == next_idx {
                    let write_one = |out: &mut BufWriter<&mut File>,
                                     stripes: &mut Vec<[u8; 32]>,
                                     mut b: Vec<u8>,
                                     d: [u8; 32]|
                     -> Result<(), KernelError> {
                        out.write_all(&b).map_err(|e| {
                            KernelError::new(
                                "SNAPSHOT_IO",
                                format!("failed to write snapshot payload: {e}"),
                            )
                        })?;
                        stripes.push(d);
                        b.clear();
                        let _ = recycle_tx.send(b);
                        Ok(())
                    };
                    if let Err(err) = write_one(&mut out, &mut stripes, buf, dig) {
                        abort_ref.store(true, Ordering::Release);
                        return Err(err);
                    }
                    next_idx += 1;
                    while let Some((pb, pd)) = pending[next_idx % cap].take() {
                        if let Err(err) = write_one(&mut out, &mut stripes, pb, pd) {
                            abort_ref.store(true, Ordering::Release);
                            return Err(err);
                        }
                        next_idx += 1;
                    }
                } else {
                    pending[idx % cap] = Some((buf, dig));
                }
            }
            if abort_ref.load(Ordering::Acquire) {
                return Err(KernelError::new(
                    "SNAPSHOT_IO",
                    "snapshot background writer aborted",
                ));
            }
            if stripes.is_empty() {
                stripes.push(Sha256::new().finalize());
            }
            out.flush().map_err(|e| {
                KernelError::new(
                    "SNAPSHOT_IO",
                    format!("failed to flush snapshot payload: {e}"),
                )
            })?;
            Ok(stripes)
        });

        // Encode payload on caller thread into bounded 16 MiB stripes.
        enc_res = (|| {
            let mut writer = Writer::new(PipelinedStripeSink::new(
                first_buf,
                stripe_size,
                raw_tx,
                recycle_rx,
                abort_ref,
            ));
            let toc_res = match version {
                SNAPSHOT_FORMAT_VERSION => {
                    write_snapshot_sections_v1(&mut writer, arena, opts, cached_bignats)
                }
                SNAPSHOT_FORMAT_VERSION_V2 => {
                    write_snapshot_sections_v2(&mut writer, arena, opts, cached_bignats, lazy_meta)
                }
                _ => unreachable!(),
            };
            let toc = match toc_res {
                Ok(t) => t,
                Err(err) => {
                    abort_ref.store(true, Ordering::Release);
                    return Err(err);
                }
            };
            let actual_payload_len = writer.pos();
            writer.sink.finish()?;
            Ok((toc, actual_payload_len))
        })();

        let mut panic_payload = None;
        for w in worker_joins {
            if let Err(p) = w.join() {
                if panic_payload.is_none() {
                    panic_payload = Some(p);
                }
            }
        }
        match writer_handle.join() {
            Ok(res) => writer_res = res,
            Err(p) => {
                if panic_payload.is_none() {
                    panic_payload = Some(p);
                }
            }
        }
        if let Some(p) = panic_payload {
            std::panic::resume_unwind(p);
        }
    });

    match (enc_res, writer_res) {
        (Ok((toc, len)), Ok(stripes)) => Ok((toc, len, stripes)),
        (_, Err(w_err)) if w_err.code == "SNAPSHOT_IO" && !w_err.detail.contains("aborted") => {
            Err(w_err)
        }
        (Err(e_err), _) => Err(e_err),
        (_, Err(w_err)) => Err(w_err),
    }
}

#[cfg(feature = "native-io")]
pub(super) struct DecodedSnapshotParts {
    pub(super) names: CompactNames,
    pub(super) levels: Vec<LevelNode>,
    pub(super) expr_hot: Vec<ExprHot>,
    pub(super) expr_uses: Vec<u16>,
    pub(super) cold: DecodedColdTables,
}

#[cfg(feature = "native-io")]
pub(super) enum DecodedSnapshotCore {
    StreamedV2(Box<SnapshotExprStoreBuilder>),
    Parts(Box<DecodedSnapshotParts>),
}

#[cfg(feature = "native-io")]
pub(super) struct DecodedSnapshotSections {
    pub(super) modules: Vec<String>,
    pub(super) provenance: Vec<SnapshotInputProvenance>,
    pub(super) core: DecodedSnapshotCore,
    pub(super) decls: Vec<Decl>,
    pub(super) inductive_blocks: Vec<InductiveBlockSpan>,
    pub(super) extra_theorems: Vec<Decl>,
    pub(super) lazy_meta: Option<SnapshotLazyMeta>,
}

#[cfg(feature = "native-io")]
pub(super) fn decode_sections_from_stream<P: StripePuller>(
    stream: &mut BufferedStripeStream<P>,
    ordered: &[(usize, usize, u32)],
    hdr: &ParsedHeader,
) -> Result<DecodedSnapshotSections, KernelError> {
    let mut modules_and_prov: Option<(Vec<String>, Vec<SnapshotInputProvenance>)> = None;
    let mut names: Option<CompactNames> = None;
    let mut levels: Option<Vec<LevelNode>> = None;
    let mut exprs_v1: Option<(Vec<ExprHot>, Vec<u16>)> = None;
    let mut exprs_v2: Option<Vec<ExprHot>> = None;
    let mut streamed_v2: Option<SnapshotExprStoreBuilder> = None;
    let mut cold_opt: Option<DecodedColdTables> = None;
    let mut decls_v1: Option<Vec<Decl>> = None;
    let mut decls_v2: Option<Vec<Decl>> = None;
    let mut inductive_blocks: Option<Vec<InductiveBlockSpan>> = None;
    let mut extra_theorems: Option<Vec<Decl>> = None;
    let mut lazy_meta: Option<SnapshotLazyMeta> = None;

    for &(off, len, sec_id) in ordered {
        if off > stream.bytes_consumed {
            let gap = off - stream.bytes_consumed;
            stream.skip_and_verify(gap)?;
        }
        match sec_id {
            SEC_METADATA => {
                modules_and_prov = Some(decode_sec_metadata(&mut Reader::from_source(
                    BufferedSectionSource::new(stream, len),
                ))?);
            }
            SEC_NAMES => {
                names = Some(decode_sec_names(&mut Reader::from_source(
                    BufferedSectionSource::new(stream, len),
                ))?);
            }
            SEC_LEVELS => {
                levels = Some(decode_sec_levels(&mut Reader::from_source(
                    BufferedSectionSource::new(stream, len),
                ))?);
            }
            SEC_EXPRS => {
                exprs_v1 = Some(decode_sec_exprs(&mut Reader::from_source(
                    BufferedSectionSource::new(stream, len),
                ))?);
            }
            SEC_EXPRS_V2 => {
                if cold_opt.is_some() && names.is_some() && levels.is_some() {
                    if let (Some(cold), Some(nm), Some(lv)) =
                        (cold_opt.take(), names.take(), levels.take())
                    {
                        let prefix = SnapshotStreamedPrefix::new(
                            nm,
                            lv,
                            cold.binders,
                            cold.levels,
                            cold.bignats,
                            cold.strings,
                        )?;
                        streamed_v2 = Some(decode_sec_exprs_v2_streamed(
                            &mut Reader::from_source(BufferedSectionSource::new(stream, len)),
                            prefix,
                        )?);
                    }
                } else {
                    exprs_v2 = Some(decode_sec_exprs_v2(&mut Reader::from_source(
                        BufferedSectionSource::new(stream, len),
                    ))?);
                }
            }
            SEC_COLD => {
                cold_opt = Some(decode_sec_cold(&mut Reader::from_source(
                    BufferedSectionSource::new(stream, len),
                ))?);
            }
            SEC_DECLS => {
                decls_v1 = Some(decode_sec_decls(
                    &mut Reader::from_source(BufferedSectionSource::new(stream, len)),
                    hdr.verified_decl_len,
                )?);
            }
            SEC_DECLS_V2 => {
                decls_v2 = Some(decode_sec_decls_v2(
                    &mut Reader::from_source(BufferedSectionSource::new(stream, len)),
                    hdr.verified_decl_len,
                )?);
            }
            SEC_IND_BLOCKS => {
                inductive_blocks = Some(decode_sec_ind_blocks(&mut Reader::from_source(
                    BufferedSectionSource::new(stream, len),
                ))?);
            }
            SEC_EXTRA_THEOREMS => {
                extra_theorems = Some(decode_sec_extra_theorems(&mut Reader::from_source(
                    BufferedSectionSource::new(stream, len),
                ))?);
            }
            SEC_LAZY_META => {
                lazy_meta = Some(decode_sec_lazy_meta(
                    &mut Reader::from_source(BufferedSectionSource::new(stream, len)),
                    hdr.verified_decl_len,
                )?);
            }
            _ => unreachable!("validated section id"),
        }
    }

    let missing_sec = |name: &str| {
        KernelError::new(
            "SNAPSHOT_CORRUPT",
            format!("snapshot missing required section {name}"),
        )
    };
    let (modules, provenance) = modules_and_prov.ok_or_else(|| missing_sec("SEC_METADATA"))?;
    let (core, decls) = match hdr.version {
        SNAPSHOT_FORMAT_VERSION => {
            let (expr_hot, expr_uses) = exprs_v1.ok_or_else(|| missing_sec("SEC_EXPRS"))?;
            let ds = decls_v1.ok_or_else(|| missing_sec("SEC_DECLS"))?;
            (
                DecodedSnapshotCore::Parts(Box::new(DecodedSnapshotParts {
                    names: names.ok_or_else(|| missing_sec("SEC_NAMES"))?,
                    levels: levels.ok_or_else(|| missing_sec("SEC_LEVELS"))?,
                    expr_hot,
                    expr_uses,
                    cold: cold_opt.ok_or_else(|| missing_sec("SEC_COLD"))?,
                })),
                ds,
            )
        }
        SNAPSHOT_FORMAT_VERSION_V2 => {
            let ds = decls_v2.ok_or_else(|| missing_sec("SEC_DECLS_V2"))?;
            let core = if let Some(builder) = streamed_v2 {
                DecodedSnapshotCore::StreamedV2(Box::new(builder))
            } else {
                DecodedSnapshotCore::Parts(Box::new(DecodedSnapshotParts {
                    names: names.ok_or_else(|| missing_sec("SEC_NAMES"))?,
                    levels: levels.ok_or_else(|| missing_sec("SEC_LEVELS"))?,
                    expr_hot: exprs_v2.ok_or_else(|| missing_sec("SEC_EXPRS_V2"))?,
                    expr_uses: Vec::new(),
                    cold: cold_opt.ok_or_else(|| missing_sec("SEC_COLD"))?,
                }))
            };
            (core, ds)
        }
        other => {
            return Err(KernelError::new(
                "SNAPSHOT_UNSUPPORTED_VERSION",
                format!("unsupported snapshot format version {other}"),
            ));
        }
    };
    let inductive_blocks = inductive_blocks.ok_or_else(|| missing_sec("SEC_IND_BLOCKS"))?;
    let extra_theorems = extra_theorems.ok_or_else(|| missing_sec("SEC_EXTRA_THEOREMS"))?;

    Ok(DecodedSnapshotSections {
        modules,
        provenance,
        core,
        decls,
        inductive_blocks,
        extra_theorems,
        lazy_meta,
    })
}
