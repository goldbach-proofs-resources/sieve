//! Discover public .olean module imports with positioned reads, then load their closure.
use super::olean::load_olean_into_arena;
use crate::arena::intern::GlobalArena;
use crate::types::KernelError;
#[cfg(test)]
use crate::types::{Decl, DeclId, LevelId, NameId};
use rustc_hash::FxHashMap;
#[cfg(test)]
use rustc_hash::FxHashSet;
use std::collections::HashSet;
use std::env;
use std::fs::{self, File};
use std::io::{self, BufReader, Cursor, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::RwLock;
use std::time::{Duration, Instant};

type Result<T> = std::result::Result<T, KernelError>;

fn format_error(reason: &str) -> KernelError {
    KernelError::new("olean_format", reason)
}
fn io_error(e: io::Error) -> KernelError {
    KernelError::new("olean_io", e.to_string())
}
pub(super) fn context(module: &str, err: KernelError) -> KernelError {
    KernelError::new(err.code, format!("{module}: {}", err.detail))
}
fn check_component(part: &str) -> Result<()> {
    // Apply the same logical-name rules on Unix and Windows, including drive/ADS
    // syntax and Windows device names (which are devices even with an extension).
    let device = part.eq_ignore_ascii_case("con")
        || part.eq_ignore_ascii_case("aux")
        || part.eq_ignore_ascii_case("nul")
        || part.eq_ignore_ascii_case("prn")
        || part.eq_ignore_ascii_case("conin$")
        || part.eq_ignore_ascii_case("conout$")
        || part
            .get(..3)
            .is_some_and(|p| p.eq_ignore_ascii_case("com") || p.eq_ignore_ascii_case("lpt"))
            && matches!(
                part.get(3..),
                Some("1" | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9" | "¹" | "²" | "³")
            );
    if part.is_empty()
        || part.ends_with(' ')
        || device
        || part
            .chars()
            .any(|c| c.is_control() || "./\\:<>|\"?*".contains(c))
    {
        return Err(KernelError::new(
            "olean_module_name",
            format!("invalid module component {part:?}"),
        ));
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub struct OleanSearchPath {
    roots: Vec<PathBuf>,
}
impl OleanSearchPath {
    pub fn new(roots: impl IntoIterator<Item = impl Into<PathBuf>>) -> Self {
        Self {
            roots: roots.into_iter().map(Into::into).collect(),
        }
    }
    /// LEAN_PATH uses the platform path-list delimiter. The caller can supply
    /// the toolchain's lib/lean directory as a fallback after these roots.
    pub fn from_lean_path() -> Self {
        Self::from_path_list(&env::var_os("LEAN_PATH").unwrap_or_default())
    }
    fn from_path_list(value: &std::ffi::OsStr) -> Self {
        Self::new(env::split_paths(value).filter(|p| !p.as_os_str().is_empty()))
    }
    pub fn push(&mut self, root: impl Into<PathBuf>) {
        self.roots.push(root.into())
    }
    pub fn resolve(&self, module: &str) -> Result<PathBuf> {
        let (parent_rel, leaf) = split_module_path(module)?;
        let relative = if parent_rel.as_os_str().is_empty() {
            PathBuf::from(&leaf)
        } else {
            parent_rel.join(&leaf)
        };
        for root in &self.roots {
            if let Some(path) = resolve_candidate_fallback(root, &relative)? {
                return Ok(path);
            }
        }
        Err(KernelError::new(
            "olean_missing_module",
            format!("cannot find module {module} on the search path"),
        ))
    }
}

fn split_module_path(module: &str) -> Result<(PathBuf, String)> {
    let mut parts = module.split('.').peekable();
    let mut parent = PathBuf::new();
    let mut leaf = String::new();
    while let Some(part) = parts.next() {
        check_component(part)?;
        if parts.peek().is_some() {
            parent.push(part);
        } else {
            leaf.reserve(part.len() + 6);
            leaf.push_str(part);
            leaf.push_str(".olean");
        }
    }
    Ok((parent, leaf))
}

fn canonicalize_candidate(_root: &Path, candidate: &Path) -> Result<Option<PathBuf>> {
    match fs::canonicalize(candidate) {
        Ok(path) => Ok(Some(path)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            // Windows also reports PATH_NOT_FOUND for a regular file used
            // as a directory. Do not silently load from a later search root.
            #[cfg(windows)]
            if fs::metadata(_root).is_ok_and(|m| !m.is_dir()) {
                return Err(KernelError::new(
                    "olean_io",
                    format!("{} is not a directory", _root.display()),
                ));
            }
            Ok(None)
        }
        Err(e) => Err(context(&candidate.display().to_string(), io_error(e))),
    }
}

fn resolve_candidate_fallback(root: &Path, relative: &Path) -> Result<Option<PathBuf>> {
    let candidate = root.join(relative);
    let Some(path) = canonicalize_candidate(root, &candidate)? else {
        return Ok(None);
    };
    let canonical_root = fs::canonicalize(root).map_err(io_error)?;
    if !path.starts_with(&canonical_root) {
        return Err(KernelError::new(
            "olean_path_escape",
            format!(
                "{} resolves outside {}",
                candidate.display(),
                canonical_root.display()
            ),
        ));
    }
    if !fs::metadata(&path).map_err(io_error)?.is_file() {
        return Err(KernelError::new(
            "olean_io",
            format!("{} is not a regular file", path.display()),
        ));
    }
    Ok(Some(path))
}

#[cfg(unix)]
pub(super) fn unix_open_flags(nofollow: bool) -> i32 {
    #[cfg(all(
        target_os = "linux",
        any(
            target_arch = "x86_64",
            target_arch = "x86",
            target_arch = "riscv64",
            target_arch = "riscv32",
            target_arch = "s390x",
            target_arch = "loongarch64"
        )
    ))]
    let (nonblock, nf) = (0o4000, 0o400000);
    #[cfg(all(target_os = "linux", any(target_arch = "aarch64", target_arch = "arm")))]
    let (nonblock, nf) = (0o4000, 0o100000);
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "powerpc64", target_arch = "powerpc")
    ))]
    let (nonblock, nf) = (0o4000, 0o100000);
    #[cfg(any(
        target_vendor = "apple",
        target_os = "freebsd",
        target_os = "dragonfly",
        target_os = "netbsd",
        target_os = "openbsd"
    ))]
    let (nonblock, nf) = (0x0004, 0x0100);
    #[cfg(not(any(
        all(
            target_os = "linux",
            any(
                target_arch = "x86_64",
                target_arch = "x86",
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "riscv64",
                target_arch = "riscv32",
                target_arch = "powerpc64",
                target_arch = "powerpc",
                target_arch = "s390x",
                target_arch = "loongarch64"
            )
        ),
        target_vendor = "apple",
        target_os = "freebsd",
        target_os = "dragonfly",
        target_os = "netbsd",
        target_os = "openbsd"
    )))]
    let (nonblock, nf) = (0, 0);
    if nofollow {
        nonblock | nf
    } else {
        nonblock
    }
}

/// Default maximum byte length allowed when reading a single `.olean` file (1 GiB).
pub const DEFAULT_MAX_OLEAN_FILE_BYTES: u64 = 1024 * 1024 * 1024;
/// Default maximum byte length allowed when reading a single `.ndjson` file (32 GiB).
pub const DEFAULT_MAX_NDJSON_FILE_BYTES: u64 = 32 * 1024 * 1024 * 1024;
/// Upper bound on parallel loader worker threads to avoid unbounded allocation or thread storms.
pub(super) const MAX_LOADER_THREADS: usize = 256;

/// Resolve and clamp loader worker thread count to a safe host-aware range (`1..=hw.clamp(16, 256)`).
pub(super) fn clamp_loader_threads(num_threads: usize) -> usize {
    let hw = std::thread::available_parallelism().map_or(1, |n| n.get());
    let ceiling = hw.clamp(16, MAX_LOADER_THREADS);
    if num_threads == 0 {
        hw.clamp(1, ceiling)
    } else {
        num_threads.clamp(1, ceiling)
    }
}

/// Cryptographic digest of an exact `.olean` or sidecar byte buffer decoded into an arena.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LoadedInputDigest {
    pub module: String,
    pub kind: &'static str,
    pub ext: &'static str,
    pub bytes: u64,
    pub sha256: String,
}

fn open_regular_file_inner(
    path: &Path,
    io_err_code: &'static str,
    follow_symlinks: bool,
) -> Result<(File, fs::Metadata)> {
    let io_err = |e: io::Error| KernelError::new(io_err_code, format!("{}: {e}", path.display()));
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    {
        use std::os::{fd::AsRawFd, unix::fs::OpenOptionsExt};
        const O_PATH: i32 = 0o10000000;
        let flags = if follow_symlinks {
            O_PATH
        } else {
            let nofollow = unix_open_flags(true) & !unix_open_flags(false);
            O_PATH | nofollow
        };
        let handle = fs::OpenOptions::new()
            .read(true)
            .custom_flags(flags)
            .open(path)
            .map_err(io_err)?;
        let meta = handle.metadata().map_err(io_err)?;
        if !follow_symlinks && meta.file_type().is_symlink() {
            return Err(KernelError::new(
                io_err_code,
                format!("{}: symbolic link rejected", path.display()),
            ));
        }
        if !meta.is_file() {
            return Err(KernelError::new(
                io_err_code,
                format!("{}: not a regular file", path.display()),
            ));
        }
        let fd_path = format!("/proc/self/fd/{}", handle.as_raw_fd());
        match fs::OpenOptions::new()
            .read(true)
            .custom_flags(unix_open_flags(false))
            .open(fd_path)
        {
            Ok(file) => return Ok((file, meta)),
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(io_err(e)),
        }
    }
    #[cfg(unix)]
    let file = {
        use std::os::unix::fs::OpenOptionsExt;
        fs::OpenOptions::new()
            .read(true)
            .custom_flags(unix_open_flags(!follow_symlinks))
            .open(path)
            .map_err(io_err)?
    };
    #[cfg(not(unix))]
    let file = {
        let pre_meta = if follow_symlinks {
            fs::metadata(path).map_err(io_err)?
        } else {
            let sym = fs::symlink_metadata(path).map_err(io_err)?;
            if sym.file_type().is_symlink() {
                return Err(KernelError::new(
                    io_err_code,
                    format!("{}: symbolic link rejected", path.display()),
                ));
            }
            sym
        };
        if !pre_meta.is_file() {
            return Err(KernelError::new(
                io_err_code,
                format!("{}: not a regular file", path.display()),
            ));
        }
        File::open(path).map_err(io_err)?
    };
    let meta = file.metadata().map_err(io_err)?;
    if !meta.is_file() {
        return Err(KernelError::new(
            io_err_code,
            format!("{}: not a regular file", path.display()),
        ));
    }
    Ok((file, meta))
}

/// Open a regular file without following leaf symlinks (`O_NOFOLLOW`) or blocking on FIFOs
/// (`O_NONBLOCK`, or Linux `O_PATH | O_NOFOLLOW` + `fstat` + `/proc/self/fd`), verifying
/// `fstat` `is_file()`.
pub fn open_regular_file_nofollow(
    path: &Path,
    io_err_code: &'static str,
) -> Result<(File, fs::Metadata)> {
    open_regular_file_inner(path, io_err_code, false)
}

/// Open a regular file while allowing symlinks that resolve to a regular file, without
/// blocking on FIFOs (`O_NONBLOCK`, or Linux `O_PATH` + `fstat` + `/proc/self/fd`), and
/// verifying `fstat` `is_file()` (rejecting directories, FIFOs, devices, and dangling links).
pub fn open_regular_file_follow_symlinks(
    path: &Path,
    io_err_code: &'static str,
) -> Result<(File, fs::Metadata)> {
    open_regular_file_inner(path, io_err_code, true)
}

/// Read an already-opened regular file safely into memory, strictly enforcing `max_bytes` both
/// before and during read without relying on `Mmap`.
pub fn read_open_regular_file_bounded(
    file: File,
    meta: fs::Metadata,
    path: &Path,
    max_bytes: u64,
    io_err_code: &'static str,
    limit_err_code: &'static str,
) -> Result<Vec<u8>> {
    if meta.len() > max_bytes {
        return Err(KernelError::new(
            limit_err_code,
            format!(
                "{}: file size {} exceeds limit {} bytes",
                path.display(),
                meta.len(),
                max_bytes
            ),
        ));
    }
    let pre = usize::try_from(meta.len().min(max_bytes))
        .unwrap_or(0)
        .min(16 * 1024 * 1024);
    let mut bytes = Vec::with_capacity(pre);
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|e| KernelError::new(io_err_code, format!("{}: {e}", path.display())))?;
    if (bytes.len() as u64) > max_bytes {
        return Err(KernelError::new(
            limit_err_code,
            format!(
                "{}: file grew past limit {} bytes while reading",
                path.display(),
                max_bytes
            ),
        ));
    }
    Ok(bytes)
}

/// Open a regular file while pinning its inode (on Linux via `O_PATH` + `/proc/self/fd`) and
/// verifying that its resolved canonical path satisfies `is_within_roots` before opening for I/O.
/// Eliminates intermediate-directory symlink swap TOCTOU between path validation and open.
pub fn open_regular_file_within_roots(
    candidate: &Path,
    is_within_roots: impl Fn(&Path) -> bool,
    io_err_code: &'static str,
) -> Result<(PathBuf, File, fs::Metadata)> {
    let io_err =
        |e: io::Error| KernelError::new(io_err_code, format!("{}: {e}", candidate.display()));
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    {
        use std::os::{fd::AsRawFd, unix::fs::OpenOptionsExt};
        const O_PATH: i32 = 0o10000000;
        let handle = fs::OpenOptions::new()
            .read(true)
            .custom_flags(O_PATH)
            .open(candidate)
            .map_err(io_err)?;
        let fd_path = PathBuf::from(format!("/proc/self/fd/{}", handle.as_raw_fd()));
        if let Ok(resolved) = fs::read_link(&fd_path) {
            if !is_within_roots(&resolved) {
                return Err(KernelError::new(
                    io_err_code,
                    format!("{}: path escapes allowed root", candidate.display()),
                ));
            }
            let meta = handle.metadata().map_err(io_err)?;
            if !meta.is_file() {
                return Err(KernelError::new(
                    io_err_code,
                    format!("{}: not a regular file", candidate.display()),
                ));
            }
            match fs::OpenOptions::new()
                .read(true)
                .custom_flags(unix_open_flags(false))
                .open(&fd_path)
            {
                Ok(file) => return Ok((resolved, file, meta)),
                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                Err(e) => return Err(io_err(e)),
            }
        }
    }
    let resolved = fs::canonicalize(candidate).map_err(io_err)?;
    if !is_within_roots(&resolved) {
        return Err(KernelError::new(
            io_err_code,
            format!("{}: path escapes allowed root", candidate.display()),
        ));
    }
    let (file, meta) = open_regular_file_nofollow(&resolved, io_err_code)?;
    Ok((resolved, file, meta))
}

/// Read a regular file safely into memory without following leaf symlinks (`O_NOFOLLOW`),
/// without blocking on FIFOs (`O_NONBLOCK` / Linux `O_PATH | O_NOFOLLOW`), without `Mmap`
/// concurrent-truncation `SIGBUS`, and strictly enforcing `max_bytes` both before and during read.
pub fn read_regular_file_bounded(
    path: &Path,
    max_bytes: u64,
    io_err_code: &'static str,
    limit_err_code: &'static str,
) -> Result<Vec<u8>> {
    let (file, meta) = open_regular_file_nofollow(path, io_err_code)?;
    read_open_regular_file_bounded(file, meta, path, max_bytes, io_err_code, limit_err_code)
}

/// Read a regular file (following symlinks to regular files) safely into memory without
/// blocking on FIFOs, without `Mmap` concurrent-truncation `SIGBUS`, and strictly enforcing
/// `max_bytes` both before and during read.
pub fn read_regular_file_bounded_follow_symlinks(
    path: &Path,
    max_bytes: u64,
    io_err_code: &'static str,
    limit_err_code: &'static str,
) -> Result<Vec<u8>> {
    let (file, meta) = open_regular_file_follow_symlinks(path, io_err_code)?;
    read_open_regular_file_bounded(file, meta, path, max_bytes, io_err_code, limit_err_code)
}

pub(super) fn read_exact_file(mut file: File, file_len: u64, what: &str) -> Result<Vec<u8>> {
    if file_len > DEFAULT_MAX_OLEAN_FILE_BYTES {
        return Err(format_error(&format!(
            "{what} size {file_len} exceeds limit {DEFAULT_MAX_OLEAN_FILE_BYTES} bytes"
        )));
    }
    let len =
        usize::try_from(file_len).map_err(|_| format_error(&format!("{what} length overflow")))?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(len)
        .map_err(|_| format_error(&format!("{what} too large")))?;
    bytes.resize(len, 0);
    file.read_exact(&mut bytes).map_err(io_error)?;
    if file.read(&mut [0]).map_err(io_error)? != 0 {
        return Err(KernelError::new(
            "olean_io",
            format!("{what} grew during read"),
        ));
    }
    Ok(bytes)
}

fn open_verified_regular_path(resolved: &Path, display_path: &Path) -> Result<(File, u64)> {
    #[cfg(unix)]
    let file = {
        use std::os::unix::fs::OpenOptionsExt;
        fs::OpenOptions::new()
            .read(true)
            .custom_flags(unix_open_flags(true))
            .open(resolved)
            .map_err(io_error)?
    };
    #[cfg(not(unix))]
    let file = File::open(resolved).map_err(io_error)?;
    let meta = file.metadata().map_err(io_error)?;
    if !meta.is_file() {
        return Err(KernelError::new(
            "olean_io",
            format!("{} is not a regular file", display_path.display()),
        ));
    }
    Ok((file, meta.len()))
}

/// Open `path` ensuring its resolved referent stays strictly inside `canonical_root`
/// and is a regular file. Uses Linux `O_PATH` + `/proc/self/fd` inode pinning when
/// available, and Unix `O_NONBLOCK | O_NOFOLLOW` fallback elsewhere.
pub(super) fn open_regular_contained_file(
    path: &Path,
    canonical_root: &Path,
    display_candidate: &Path,
) -> Result<(PathBuf, File, u64)> {
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    {
        use std::os::{fd::AsRawFd, unix::fs::OpenOptionsExt};
        const O_PATH: i32 = 0o10000000;
        let handle = fs::OpenOptions::new()
            .read(true)
            .custom_flags(O_PATH)
            .open(path)
            .map_err(io_error)?;
        let fd = PathBuf::from(format!("/proc/self/fd/{}", handle.as_raw_fd()));
        if let Ok(resolved) = fs::read_link(&fd) {
            if !resolved.starts_with(canonical_root) {
                return Err(KernelError::new(
                    "olean_path_escape",
                    format!(
                        "{} resolves outside {}",
                        display_candidate.display(),
                        canonical_root.display()
                    ),
                ));
            }
            let meta = handle.metadata().map_err(io_error)?;
            if !meta.is_file() {
                return Err(KernelError::new(
                    "olean_io",
                    format!("{} is not a regular file", resolved.display()),
                ));
            }
            let file = File::open(fd).map_err(io_error)?;
            return Ok((resolved, file, meta.len()));
        }
    }
    let resolved = fs::canonicalize(path).map_err(io_error)?;
    if !resolved.starts_with(canonical_root) {
        return Err(KernelError::new(
            "olean_path_escape",
            format!(
                "{} resolves outside {}",
                display_candidate.display(),
                canonical_root.display()
            ),
        ));
    }
    let (file, len) = open_verified_regular_path(&resolved, &resolved)?;
    Ok((resolved, file, len))
}

fn resolve_candidate_fallback_open(
    root: &Path,
    relative: &Path,
) -> Result<Option<(PathBuf, PathBuf, File, u64)>> {
    let candidate = root.join(relative);
    let canonical_root = match fs::canonicalize(root) {
        Ok(p) => p,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(io_error(e)),
    };
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    {
        use std::os::{fd::AsRawFd, unix::fs::OpenOptionsExt};
        const O_PATH: i32 = 0o10000000;
        match fs::OpenOptions::new()
            .read(true)
            .custom_flags(O_PATH)
            .open(&candidate)
        {
            Ok(handle) => {
                let fd = PathBuf::from(format!("/proc/self/fd/{}", handle.as_raw_fd()));
                if let Ok(resolved) = fs::read_link(&fd) {
                    if !resolved.starts_with(&canonical_root) {
                        return Err(KernelError::new(
                            "olean_path_escape",
                            format!(
                                "{} resolves outside {}",
                                candidate.display(),
                                canonical_root.display()
                            ),
                        ));
                    }
                    let meta = handle.metadata().map_err(io_error)?;
                    if !meta.is_file() {
                        return Err(KernelError::new(
                            "olean_io",
                            format!("{} is not a regular file", resolved.display()),
                        ));
                    }
                    let file = File::open(fd).map_err(io_error)?;
                    return Ok(Some((canonical_root, resolved, file, meta.len())));
                }
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(context(&candidate.display().to_string(), io_error(e))),
        }
    }
    let Some(path) = canonicalize_candidate(root, &candidate)? else {
        return Ok(None);
    };
    if !path.starts_with(&canonical_root) {
        return Err(KernelError::new(
            "olean_path_escape",
            format!(
                "{} resolves outside {}",
                candidate.display(),
                canonical_root.display()
            ),
        ));
    }
    let (file, len) = open_verified_regular_path(&path, &path)?;
    Ok(Some((canonical_root, path, file, len)))
}

enum RootState {
    Canonical(PathBuf),
    Missing,
    Fallback,
}

#[derive(Clone)]
enum DirState {
    /// Verified canonical directory strictly contained within its canonical root.
    Inside(PathBuf),
    /// Directory does not exist under this search root.
    Missing,
    /// Escaping symlink, non-directory, or I/O error: defer to exact fallback canonicalize.
    Fallback,
}

/// Per-closure directory canonicalization cache.
///
/// Caches validated parent directories inside each search root while still strictly
/// validating every leaf file (using Linux `O_PATH` + `/proc/self/fd` when available,
/// or per-leaf `symlink_metadata` + `canonicalize` fallback) so symlink escapes and
/// directory-swap races are never bypassed.
pub(crate) struct ResolveCache<'a> {
    search: &'a OleanSearchPath,
    roots: Vec<RootState>,
    dirs: Vec<RwLock<FxHashMap<PathBuf, DirState>>>,
}

impl<'a> ResolveCache<'a> {
    pub(crate) fn new(search: &'a OleanSearchPath) -> Self {
        let mut roots = Vec::with_capacity(search.roots.len());
        let mut dirs = Vec::with_capacity(search.roots.len());
        for root in &search.roots {
            let state = match fs::canonicalize(root) {
                Ok(p) if fs::metadata(&p).is_ok_and(|m| m.is_dir()) => RootState::Canonical(p),
                Err(e) if e.kind() == io::ErrorKind::NotFound => RootState::Missing,
                _ => RootState::Fallback,
            };
            roots.push(state);
            dirs.push(RwLock::new(FxHashMap::default()));
        }
        Self {
            search,
            roots,
            dirs,
        }
    }

    fn cached_parent(&self, root_idx: usize, canonical_root: &Path, parent_rel: &Path) -> DirState {
        if parent_rel.as_os_str().is_empty() {
            return DirState::Inside(canonical_root.to_path_buf());
        }
        let mut cur_rel = PathBuf::new();
        let mut base_dir = canonical_root.to_path_buf();
        let mut remaining_start = 0usize;
        {
            let cache = self.dirs[root_idx].read().expect("directory cache");
            if let Some(hit) = cache.get(parent_rel) {
                return hit.clone();
            }
            for comp in parent_rel.components() {
                let std::path::Component::Normal(name) = comp else {
                    return DirState::Fallback;
                };
                cur_rel.push(name);
                match cache.get(&cur_rel) {
                    Some(DirState::Inside(dir)) => {
                        base_dir = dir.clone();
                        remaining_start += 1;
                    }
                    Some(state @ (DirState::Missing | DirState::Fallback)) => {
                        return state.clone();
                    }
                    None => {
                        cur_rel.pop();
                        break;
                    }
                }
            }
        }
        for comp in parent_rel.components().skip(remaining_start) {
            let std::path::Component::Normal(name) = comp else {
                return DirState::Fallback;
            };
            cur_rel.push(name);
            let dir_candidate = base_dir.join(name);
            let state = match fs::canonicalize(&dir_candidate) {
                Ok(canonical_dir)
                    if canonical_dir.starts_with(canonical_root)
                        && fs::metadata(&canonical_dir).is_ok_and(|m| m.is_dir()) =>
                {
                    DirState::Inside(canonical_dir)
                }
                Err(e) if e.kind() == io::ErrorKind::NotFound => DirState::Missing,
                _ => DirState::Fallback,
            };
            self.dirs[root_idx]
                .write()
                .expect("directory cache")
                .entry(cur_rel.clone())
                .or_insert_with(|| state.clone());
            match state {
                DirState::Inside(dir) => base_dir = dir,
                DirState::Missing | DirState::Fallback => return state,
            }
        }
        DirState::Inside(base_dir)
    }

    pub(crate) fn resolve_and_open(&self, module: &str) -> Result<(PathBuf, PathBuf, File, u64)> {
        let (parent_rel, leaf) = split_module_path(module)?;
        for (root_idx, root) in self.search.roots.iter().enumerate() {
            let canonical_root = match &self.roots[root_idx] {
                RootState::Missing => continue,
                RootState::Fallback => {
                    let relative = if parent_rel.as_os_str().is_empty() {
                        PathBuf::from(&leaf)
                    } else {
                        parent_rel.join(&leaf)
                    };
                    if let Some(opened) = resolve_candidate_fallback_open(root, &relative)? {
                        return Ok(opened);
                    }
                    continue;
                }
                RootState::Canonical(p) => p,
            };
            let canonical_dir = match self.cached_parent(root_idx, canonical_root, &parent_rel) {
                DirState::Missing => continue,
                DirState::Fallback => {
                    let relative = parent_rel.join(&leaf);
                    if let Some(opened) = resolve_candidate_fallback_open(root, &relative)? {
                        return Ok(opened);
                    }
                    continue;
                }
                DirState::Inside(dir) => dir,
            };
            let leaf_path = canonical_dir.join(&leaf);
            #[cfg(all(
                target_os = "linux",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            {
                use std::os::{fd::AsRawFd, unix::fs::OpenOptionsExt};
                const O_PATH: i32 = 0o10000000;
                match fs::OpenOptions::new()
                    .read(true)
                    .custom_flags(O_PATH)
                    .open(&leaf_path)
                {
                    Ok(handle) => {
                        let fd = PathBuf::from(format!("/proc/self/fd/{}", handle.as_raw_fd()));
                        if let Ok(resolved) = fs::read_link(&fd) {
                            if !resolved.starts_with(canonical_root) {
                                let candidate = root.join(&parent_rel).join(&leaf);
                                return Err(KernelError::new(
                                    "olean_path_escape",
                                    format!(
                                        "{} resolves outside {}",
                                        candidate.display(),
                                        canonical_root.display()
                                    ),
                                ));
                            }
                            let meta = handle.metadata().map_err(io_error)?;
                            if !meta.is_file() {
                                return Err(KernelError::new(
                                    "olean_io",
                                    format!("{} is not a regular file", resolved.display()),
                                ));
                            }
                            let file = File::open(fd).map_err(io_error)?;
                            return Ok((canonical_root.to_path_buf(), resolved, file, meta.len()));
                        }
                    }
                    Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                    Err(e) => {
                        let candidate = root.join(&parent_rel).join(&leaf);
                        return Err(context(&candidate.display().to_string(), io_error(e)));
                    }
                }
            }
            let meta = match fs::symlink_metadata(&leaf_path) {
                Ok(m) => m,
                Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                Err(e) => {
                    let candidate = root.join(&parent_rel).join(&leaf);
                    return Err(context(&candidate.display().to_string(), io_error(e)));
                }
            };
            if meta.file_type().is_symlink() {
                let relative = if parent_rel.as_os_str().is_empty() {
                    PathBuf::from(&leaf)
                } else {
                    parent_rel.join(&leaf)
                };
                match resolve_candidate_fallback_open(root, &relative)? {
                    Some(opened) => return Ok(opened),
                    None => continue,
                }
            }
            if !meta.file_type().is_file() {
                return Err(KernelError::new(
                    "olean_io",
                    format!("{} is not a regular file", leaf_path.display()),
                ));
            }
            #[cfg(unix)]
            let resolved = leaf_path;
            #[cfg(not(unix))]
            let resolved = {
                let p = fs::canonicalize(&leaf_path).map_err(io_error)?;
                if !p.starts_with(canonical_root) {
                    let candidate = root.join(&parent_rel).join(&leaf);
                    return Err(KernelError::new(
                        "olean_path_escape",
                        format!(
                            "{} resolves outside {}",
                            candidate.display(),
                            canonical_root.display()
                        ),
                    ));
                }
                p
            };
            let (file, len) = open_verified_regular_path(&resolved, &resolved)?;
            return Ok((canonical_root.to_path_buf(), resolved, file, len));
        }
        Err(KernelError::new(
            "olean_missing_module",
            format!("cannot find module {module} on the search path"),
        ))
    }

    pub(super) fn resolve_and_read(&self, module: &str) -> Result<(PathBuf, Vec<u8>)> {
        let (_root, path, bytes) = self.resolve_and_read_with_root(module)?;
        Ok((path, bytes))
    }

    pub(super) fn resolve_and_read_with_root(
        &self,
        module: &str,
    ) -> Result<(PathBuf, PathBuf, Vec<u8>)> {
        let (canonical_root, path, file, len) = self.resolve_and_open(module)?;
        let bytes = read_exact_file(file, len, "module")?;
        Ok((canonical_root, path, bytes))
    }
}

#[derive(Clone, Copy, Debug)]
pub struct LoadOptions {
    pub strict_toolchain: bool,
}
impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            strict_toolchain: true,
        }
    }
}

#[derive(Debug)]
pub struct ModuleClosureSummary {
    pub modules: usize,
    pub load_order: Vec<String>,
    pub total_bytes: u64,
    /// Constant entries in the module files, before re-export reconciliation.
    pub constants: usize,
    /// Distinct declaration names installed in the returned arena.
    pub unique_constants: usize,
    pub expr_nodes: usize,
    /// Number of cross-module re-export axiom-to-theorem/def upgrades that moved a later
    /// declaration into an earlier slot during merge (requiring full-closure topo sort).
    pub cross_module_upgrades: usize,
    /// True iff every individual module shard was already topologically sorted before merge.
    pub pre_sorted: bool,
    pub discovery_time: Duration,
    pub loading_time: Duration,
    pub elapsed: Duration,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct Toolchain {
    version: Option<String>,
    git_hash: String,
}
#[derive(Debug, Eq, PartialEq)]
pub(super) struct Metadata {
    pub(super) toolchain: Toolchain,
    pub(super) imports: Vec<String>,
    pub(super) is_module: bool,
    pub(super) import_flags: u8,
}

fn header_text(bytes: &[u8]) -> Result<String> {
    let end = bytes.iter().position(|&v| v == 0).unwrap_or(bytes.len());
    if bytes[end..].iter().any(|&v| v != 0) {
        return Err(format_error("invalid header padding"));
    }
    std::str::from_utf8(&bytes[..end])
        .map(str::to_owned)
        .map_err(|_| format_error("invalid header text"))
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct RegionHeader {
    format_version: u8,
    flags: u8,
    toolchain: Toolchain,
    base: u64,
    first: u64,
    len: u64,
    root_ptr: u64,
}

impl RegionHeader {
    fn overlaps(&self, other: &Self) -> bool {
        self.base < other.base.saturating_add(other.len)
            && other.base < self.base.saturating_add(self.len)
    }
}

enum RegionStream<'a, R> {
    Slice(&'a [u8]),
    Reader { input: R, pos: u64 },
}

impl<R: Read + Seek> RegionStream<'_, R> {
    fn read_exact_at(&mut self, len: u64, at: u64, buf: &mut [u8]) -> Result<()> {
        let size = u64::try_from(buf.len()).map_err(|_| format_error("metadata size overflow"))?;
        if at.checked_add(size).is_none_or(|end| end > len) {
            return Err(format_error("truncated import metadata"));
        }
        match self {
            Self::Slice(bytes) => {
                let start =
                    usize::try_from(at).map_err(|_| format_error("truncated import metadata"))?;
                let end = start
                    .checked_add(buf.len())
                    .ok_or_else(|| format_error("truncated import metadata"))?;
                let slice = bytes
                    .get(start..end)
                    .ok_or_else(|| format_error("truncated import metadata"))?;
                buf.copy_from_slice(slice);
                Ok(())
            }
            Self::Reader { input, pos } => {
                if *pos != at {
                    if let (Ok(to), Ok(from)) = (i64::try_from(at), i64::try_from(*pos)) {
                        input.seek_relative(to - from).map_err(io_error)?;
                    } else {
                        input.seek(SeekFrom::Start(at)).map_err(io_error)?;
                    }
                    *pos = at;
                }
                input.read_exact(buf).map_err(io_error)?;
                *pos += size;
                Ok(())
            }
        }
    }

    fn fixed<const N: usize>(&mut self, len: u64, at: u64) -> Result<[u8; N]> {
        let mut b = [0; N];
        self.read_exact_at(len, at, &mut b)?;
        Ok(b)
    }

    fn word(&mut self, len: u64, at: u64) -> Result<u64> {
        Ok(u64::from_le_bytes(self.fixed(len, at)?))
    }
}

fn read_region_header<R: Read + Seek>(
    stream: &mut RegionStream<'_, R>,
    len: u64,
) -> Result<RegionHeader> {
    let prefix = stream.fixed::<6>(len, 0)?;
    if &prefix[..5] != b"olean" {
        return Err(format_error("bad magic"));
    }
    let (header, flags, toolchain) = match prefix[5] {
        1 => (
            56,
            0,
            Toolchain {
                version: None,
                git_hash: header_text(&stream.fixed::<42>(len, 6)?)?,
            },
        ),
        2 => {
            let flags = stream.fixed::<1>(len, 6)?[0];
            if flags & !1 != 0 {
                return Err(format_error("unsupported header flags"));
            }
            (
                88,
                flags,
                Toolchain {
                    version: Some(header_text(&stream.fixed::<33>(len, 7)?)?),
                    git_hash: header_text(&stream.fixed::<40>(len, 40)?)?,
                },
            )
        }
        3 => {
            return Err(format_error(
                "unsupported olean v3 format (closure relocation headers are rejected)",
            ));
        }
        _ => return Err(format_error("unsupported header version")),
    };
    let base = stream.word(len, header - 8)?;
    let first = header + 8;
    if base == 0 || !base.is_multiple_of(8) || base.checked_add(len).is_none() {
        return Err(format_error("invalid compact region base"));
    }
    let root_ptr = stream.word(len, header)?;
    Ok(RegionHeader {
        format_version: prefix[5],
        flags,
        toolchain,
        base,
        first,
        len,
        root_ptr,
    })
}

struct Region<'a, R> {
    stream: RegionStream<'a, R>,
    header: RegionHeader,
}

// Only follow the root's imports field during discovery. The single-module
// reader later verifies object boundaries and the entire graph on the same snapshot.
struct ImportReader<'a, R, F> {
    regions: Vec<Region<'a, R>>,
    server_loader: Option<F>,
    budget: u64,
}
impl<'a, R: Read + Seek, F: FnMut() -> Result<Option<(R, u64)>>> ImportReader<'a, R, F> {
    fn read_exact_at(&mut self, seg: usize, at: u64, buf: &mut [u8]) -> Result<()> {
        let region = &mut self.regions[seg];
        region.stream.read_exact_at(region.header.len, at, buf)
    }
    fn check_range(&self, seg: usize, at: u64, size: u64) -> Result<()> {
        if at
            .checked_add(size)
            .is_none_or(|end| end > self.regions[seg].header.len)
        {
            return Err(format_error("truncated import metadata"));
        }
        Ok(())
    }
    fn fixed<const N: usize>(&mut self, seg: usize, at: u64) -> Result<[u8; N]> {
        let mut b = [0; N];
        self.read_exact_at(seg, at, &mut b)?;
        Ok(b)
    }
    fn word(&mut self, seg: usize, at: u64) -> Result<u64> {
        Ok(u64::from_le_bytes(self.fixed(seg, at)?))
    }
    fn find_region(&self, p: u64) -> Option<(usize, u64)> {
        for (idx, reg) in self.regions.iter().enumerate() {
            if let Some(off) = p
                .checked_sub(reg.header.base)
                .filter(|&v| v >= reg.header.first && v.is_multiple_of(8) && v < reg.header.len)
            {
                return Some((idx, off));
            }
        }
        None
    }
    fn offset(&mut self, p: u64) -> Result<(usize, u64)> {
        if let Some(found) = self.find_region(p) {
            return Ok(found);
        }
        if let Some(mut load_server) = self.server_loader.take() {
            if let Some((srv_input, srv_len)) = load_server()? {
                let mut stream = RegionStream::Reader {
                    input: srv_input,
                    pos: 0,
                };
                let header = read_region_header(&mut stream, srv_len)?;
                let primary = &self.regions[0].header;
                if (header.format_version, header.flags, &header.toolchain)
                    != (primary.format_version, primary.flags, &primary.toolchain)
                {
                    return Err(KernelError::new(
                        "olean_toolchain_mismatch",
                        "incompatible compact-region headers in one module",
                    ));
                }
                if self.regions.iter().any(|r| header.overlaps(&r.header)) {
                    return Err(format_error("overlapping compact regions"));
                }
                self.budget = self.budget.saturating_add(srv_len.saturating_mul(8));
                self.regions.push(Region { stream, header });
                if let Some(found) = self.find_region(p) {
                    return Ok(found);
                }
            }
        }
        Err(format_error("import pointer outside compact region"))
    }
    fn head(&mut self, p: u64, tag: u8, fields: u8) -> Result<(usize, u64, u16)> {
        let (seg, at) = self.offset(p)?;
        let h = self.fixed::<8>(seg, at)?;
        if h[..4] != [0; 4] || h[7] != tag || h[6] != fields {
            return Err(format_error("unexpected import object layout"));
        }
        let sz = u16::from_le_bytes([h[4], h[5]]);
        if tag <= 243 && sz < 8 + u16::from(fields) * 8 {
            return Err(format_error("undersized constructor"));
        }
        Ok((seg, at, sz))
    }
    fn charge(&mut self, n: u64) -> Result<usize> {
        self.budget = self
            .budget
            .checked_sub(n)
            .ok_or_else(|| format_error("expanded imports exceed metadata budget"))?;
        usize::try_from(n).map_err(|_| format_error("metadata size overflow"))
    }
    fn module_flags(&mut self, seg: usize, root: u64, sz: u16) -> Result<(bool, u8)> {
        self.check_range(seg, root, u64::from(sz))?;
        let scalars_len = sz - 48;
        if scalars_len == 0 {
            return Ok((false, 1));
        }
        let is_module = match self.fixed::<1>(seg, root + 48)?[0] {
            0 => false,
            1 => true,
            _ => return Err(format_error("invalid module boolean")),
        };
        Ok((is_module, 3))
    }
    fn name(&mut self, mut p: u64) -> Result<String> {
        let mut segments = Vec::new();
        let mut seen = HashSet::new();
        while p != 1 {
            if !seen.insert(p) {
                return Err(format_error("cyclic import name"));
            }
            self.charge(8)?;
            let (seg, at, _) = self.head(p, 1, 2)?;
            p = self.word(seg, at + 8)?;
            let str_ptr = self.word(seg, at + 16)?;
            let (str_seg, at, _) = self.head(str_ptr, 249, 0)?;
            let n = self.word(str_seg, at + 8)?;
            if n == 0 || self.word(str_seg, at + 16)? != n {
                return Err(format_error("invalid import string size"));
            }
            self.check_range(str_seg, at + 32, n)?;
            let mut data = vec![0; self.charge(n)?];
            self.read_exact_at(str_seg, at + 32, &mut data)?;
            if data.pop() != Some(0) {
                return Err(format_error("unterminated import name"));
            }
            let s = String::from_utf8(data)
                .map_err(|_| format_error("invalid UTF-8 in import name"))?;
            check_component(&s)?;
            segments.push(s);
        }
        if segments.is_empty() {
            return Err(format_error("anonymous module import"));
        }
        segments.reverse();
        Ok(segments.join("."))
    }
    fn decode_import_array(&mut self, array_ptr: u64, import_flags: u8) -> Result<Vec<String>> {
        let (arr_seg, array, _) = self.head(array_ptr, 246, 0)?;
        let n = self.word(arr_seg, array + 8)?;
        if self.word(arr_seg, array + 16)? != n {
            return Err(format_error("invalid import array size"));
        }
        let bytes = n
            .checked_mul(8)
            .ok_or_else(|| format_error("import array overflow"))?;
        self.check_range(arr_seg, array + 24, bytes)?;
        let prealloc = usize::try_from(n).unwrap_or(0).min(1024);
        let mut imports = Vec::with_capacity(prealloc);
        for i in 0..n {
            let ptr = self.word(arr_seg, array + 24 + 8 * i)?;
            let (imp_seg, at, imp_sz) = self.head(ptr, 0, 1)?;
            if imp_sz < 16 + u16::from(import_flags) {
                return Err(format_error("missing import flags"));
            }
            self.check_range(imp_seg, at, u64::from(imp_sz))?;
            let mut flag_buf = [0u8; 3];
            let flag_slice = &mut flag_buf[..usize::from(import_flags)];
            self.read_exact_at(imp_seg, at + 16, flag_slice)?;
            if flag_slice.iter().any(|&b| b > 1) {
                return Err(format_error("invalid import boolean"));
            }
            let name = self.word(imp_seg, at + 8)?;
            imports.push(self.name(name)?);
        }
        Ok(imports)
    }
    fn read_root_imports(&mut self, root_ptr: u64) -> Result<(bool, u8, u64, Vec<String>)> {
        let (seg, root, sz) = self.head(root_ptr, 0, 5)?;
        let (is_module, import_flags) = self.module_flags(seg, root, sz)?;
        let array_ptr = self.word(seg, root + 8)?;
        let imports = self.decode_import_array(array_ptr, import_flags)?;
        Ok((is_module, import_flags, array_ptr, imports))
    }
}
pub(super) fn metadata<R: Read + Seek>(input: R, len: u64) -> Result<Metadata> {
    let mut stream = RegionStream::Reader { input, pos: 0 };
    let header = read_region_header(&mut stream, len)?;
    let root_ptr = header.root_ptr;
    let toolchain = header.toolchain.clone();
    let mut reader = ImportReader {
        regions: vec![Region { stream, header }],
        server_loader: None::<fn() -> Result<Option<(R, u64)>>>,
        budget: len.saturating_mul(8),
    };
    let (is_module, import_flags, _, imports) = reader.read_root_imports(root_ptr)?;
    Ok(Metadata {
        toolchain,
        imports,
        is_module,
        import_flags,
    })
}

pub(super) fn merge_import_lists(public: Vec<String>, private: Vec<String>) -> Vec<String> {
    let mut merged = Vec::with_capacity(public.len() + private.len());
    let mut seen = HashSet::with_capacity(public.len() + private.len());
    for imp in public.into_iter().chain(private) {
        if seen.insert(imp.clone()) {
            merged.push(imp);
        }
    }
    merged
}

pub(super) fn metadata_with_private<R: Read + Seek>(
    public_bytes: &[u8],
    private: Option<(R, u64)>,
    load_server: impl FnMut() -> Result<Option<(R, u64)>>,
) -> Result<Metadata> {
    let pub_len = public_bytes.len() as u64;
    metadata_with_private_stream(
        RegionStream::Slice(public_bytes),
        pub_len,
        private,
        load_server,
    )
}

pub(super) fn metadata_with_private_reader<R: Read + Seek>(
    public: (R, u64),
    private: Option<(R, u64)>,
    load_server: impl FnMut() -> Result<Option<(R, u64)>>,
) -> Result<Metadata> {
    metadata_with_private_stream(
        RegionStream::Reader {
            input: public.0,
            pos: 0,
        },
        public.1,
        private,
        load_server,
    )
}

fn metadata_with_private_stream<R: Read + Seek>(
    mut pub_stream: RegionStream<'_, R>,
    pub_len: u64,
    private: Option<(R, u64)>,
    load_server: impl FnMut() -> Result<Option<(R, u64)>>,
) -> Result<Metadata> {
    let pub_header = read_region_header(&mut pub_stream, pub_len)?;
    let pub_root_ptr = pub_header.root_ptr;
    let toolchain = pub_header.toolchain.clone();

    let Some((priv_input, priv_len)) = private else {
        let mut reader = ImportReader {
            regions: vec![Region {
                stream: pub_stream,
                header: pub_header,
            }],
            server_loader: None::<fn() -> Result<Option<(R, u64)>>>,
            budget: pub_len.saturating_mul(8),
        };
        let (is_module, import_flags, _, imports) = reader.read_root_imports(pub_root_ptr)?;
        return Ok(Metadata {
            toolchain,
            imports,
            is_module,
            import_flags,
        });
    };

    let mut priv_stream = RegionStream::Reader {
        input: priv_input,
        pos: 0,
    };
    let priv_header = read_region_header(&mut priv_stream, priv_len)?;
    if (
        priv_header.format_version,
        priv_header.flags,
        &priv_header.toolchain,
    ) != (
        pub_header.format_version,
        pub_header.flags,
        &pub_header.toolchain,
    ) {
        return Err(KernelError::new(
            "olean_toolchain_mismatch",
            "incompatible compact-region headers in one module",
        ));
    }
    if priv_header.overlaps(&pub_header) {
        return Err(format_error("overlapping compact regions"));
    }
    let priv_root_ptr = priv_header.root_ptr;

    let mut reader = ImportReader {
        regions: vec![
            Region {
                stream: pub_stream,
                header: pub_header,
            },
            Region {
                stream: priv_stream,
                header: priv_header,
            },
        ],
        server_loader: Some(load_server),
        budget: pub_len.saturating_add(priv_len).saturating_mul(8),
    };
    let (is_module, import_flags, pub_array_ptr, pub_imports) =
        reader.read_root_imports(pub_root_ptr)?;
    let priv_imports = if priv_root_ptr == pub_root_ptr {
        Vec::new()
    } else {
        let (seg, root, sz) = reader.head(priv_root_ptr, 0, 5)?;
        let (_, priv_import_flags) = reader.module_flags(seg, root, sz)?;
        let priv_array_ptr = reader.word(seg, root + 8)?;
        if priv_array_ptr == pub_array_ptr && priv_import_flags == import_flags {
            Vec::new()
        } else {
            reader.decode_import_array(priv_array_ptr, priv_import_flags)?
        }
    };
    Ok(Metadata {
        toolchain,
        imports: merge_import_lists(pub_imports, priv_imports),
        is_module,
        import_flags,
    })
}
struct Module {
    name: String,
    path: PathBuf,
    meta: Metadata,
}
fn discover(name: &str, cache: &ResolveCache<'_>) -> Result<Module> {
    let (_root, path, file, len) = cache.resolve_and_open(name)?;
    Ok(Module {
        name: name.to_owned(),
        path,
        meta: metadata(BufReader::new(file), len)?,
    })
}

fn plan(
    search: &OleanSearchPath,
    entries: &[impl AsRef<str>],
    options: LoadOptions,
) -> Result<Vec<Module>> {
    let cache = ResolveCache::new(search);
    let mut entries = entries.iter();
    let mut order = Vec::new();
    let mut active = HashSet::new();
    let mut finished = HashSet::new();
    let mut stack = Vec::<(Module, usize)>::new();
    let mut identity: Option<(String, Toolchain)> = None;
    loop {
        let name = if let Some((module, next)) = stack.last_mut() {
            if let Some(child) = module.meta.imports.get(*next) {
                *next += 1;
                child.as_str()
            } else {
                let (module, _) = stack.pop().expect("active frame");
                active.remove(&module.name);
                finished.insert(module.name.clone());
                order.push(module);
                continue;
            }
        } else if let Some(entry) = entries.next() {
            entry.as_ref()
        } else {
            break;
        };
        if finished.contains(name) {
            continue;
        }
        let name = name.to_owned();
        if !active.insert(name.clone()) {
            let cycle = stack
                .iter()
                .map(|(m, _)| m.name.as_str())
                .skip_while(|&m| m != name)
                .chain(std::iter::once(name.as_str()))
                .collect::<Vec<_>>()
                .join(" -> ");
            return Err(KernelError::new("olean_import_cycle", cycle));
        }
        let module = discover(&name, &cache).map_err(|e| match stack.last() {
            Some((parent, _)) => context(&format!("{} imports {name}", parent.name), e),
            None => context(&name, e),
        })?;
        if options.strict_toolchain {
            let (first, toolchain) =
                identity.get_or_insert_with(|| (name.clone(), module.meta.toolchain.clone()));
            if *toolchain != module.meta.toolchain {
                return Err(KernelError::new(
                    "olean_toolchain_mismatch",
                    format!(
                        "{first} {toolchain:?} and {name} {:?}",
                        module.meta.toolchain
                    ),
                ));
            }
        }
        stack.push((module, 0));
    }
    Ok(order)
}

/// Load each reachable module once into one fresh arena. Returning the arena by
/// ownership keeps a failed batch from publishing a partially loaded environment.
pub fn load_module_closure(
    search: &OleanSearchPath,
    entries: &[impl AsRef<str>],
    options: LoadOptions,
) -> Result<(GlobalArena, ModuleClosureSummary)> {
    let start = Instant::now();
    let order = plan(search, entries, options)?;
    let loading = Instant::now();
    let mut arena = GlobalArena::new_uninterned();
    let mut total_bytes = 0u64;
    let mut constants = 0;
    let mut load_order = Vec::with_capacity(order.len());
    let load_cache = ResolveCache::new(search);
    for module in order {
        let name = &module.name;
        let (path, b) = load_cache.resolve_and_read(name).map_err(|e| {
            if e.code == "olean_io" {
                context(name, e)
            } else {
                e
            }
        })?;
        if path != module.path {
            return Err(KernelError::new("olean_module_changed", name));
        }
        if metadata(Cursor::new(b.as_slice()), b.len() as u64).map_err(|e| context(name, e))?
            != module.meta
        {
            return Err(KernelError::new("olean_module_changed", name));
        }
        let before = arena.num_decls();
        let first_block = arena.inductive_blocks.len();
        let added = load_olean_into_arena(&b, &mut arena).map_err(|e| context(name, e))?;
        constants += added.constants;
        merge_reexports(&mut arena, before, first_block).map_err(|e| context(name, e))?;
        total_bytes = total_bytes
            .checked_add(b.len() as u64)
            .ok_or_else(|| format_error("closure size overflow"))?;
        load_order.push(module.name);
    }
    let end = Instant::now();
    let summary = ModuleClosureSummary {
        modules: load_order.len(),
        load_order,
        total_bytes,
        constants,
        unique_constants: arena.num_decls(),
        expr_nodes: arena.num_exprs(),
        cross_module_upgrades: 0,
        pre_sorted: false,
        discovery_time: loading - start,
        loading_time: end - loading,
        elapsed: end - start,
    };
    Ok((arena, summary))
}

pub(crate) use super::reexport::merge_reexports;
pub use super::reexport::ReexportMergeDelta;
pub(super) use super::reexport::{
    check_prop_cheap, merge_reexports_range, DeferredPropCheck, PropCheck,
};
#[cfg(test)]
pub(crate) use super::reexport::{merge_reexports_daemon, merge_reexports_daemon_with_demoted};

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn platform_search_list_preserves_root_order() {
        let roots = [PathBuf::from("project libs"), PathBuf::from("toolchain")];
        let value = env::join_paths(&roots).unwrap();
        assert_eq!(OleanSearchPath::from_path_list(&value).roots, roots);
    }
    #[test]
    fn proof_reexports_upgrade_axioms_and_preserve_ids() {
        let mut a = GlobalArena::new();
        let p = a.intern_name_str(NameId::ANONYMOUS, "P");
        let th = a.intern_name_str(NameId::ANONYMOUS, "h");
        let other = a.intern_name_str(NameId::ANONYMOUS, "other");
        let sort = a.intern_sort(LevelId::ZERO);
        let pred = a.intern_const(p, &[]);
        let axiom = |name, ty| Decl::Axiom {
            name,
            ty,
            level_params: Box::default(),
            is_unsafe: false,
        };
        a.push_decl(axiom(p, sort));
        a.push_decl(axiom(th, pred));
        a.push_decl(axiom(th, pred));
        a.push_decl(axiom(other, sort));
        merge_reexports(&mut a, 2, 0).unwrap();
        assert_eq!(a.get_decl_id(other), Some(DeclId(2)));
        a.push_decl(Decl::Theorem {
            name: th,
            ty: pred,
            val: pred,
            level_params: Box::default(),
            all: vec![th].into(),
        });
        merge_reexports(&mut a, 3, 0).unwrap();
        a.push_decl(axiom(th, pred));
        merge_reexports(&mut a, 3, 0).unwrap();
        assert!(matches!(a.get_decl(DeclId(1)), Decl::Theorem { .. }));
        assert_eq!(a.num_decls(), 3);
        a.push_decl(axiom(th, sort));
        assert_eq!(
            merge_reexports(&mut a, 3, 0).unwrap_err().code,
            "olean_duplicate_constant"
        );
    }

    #[test]
    fn issue235_merge_reexports_daemon_delta_internal_distinct_theorem_val_rejected() {
        let mut a = GlobalArena::new();
        let p = a.intern_name_str(NameId::ANONYMOUS, "P");
        let th = a.intern_name_str(NameId::ANONYMOUS, "dup_thm");
        let sort = a.intern_sort(LevelId::ZERO);
        let pred = a.intern_const(p, &[]);
        // Base decl at index 0
        a.push_decl(Decl::Axiom {
            name: p,
            ty: sort,
            level_params: Box::default(),
            is_unsafe: false,
        });
        let start = a.num_decls();
        // Delta-internal duplicate theorem at indices 1 and 2 with DIFFERENT `val`
        a.push_decl(Decl::Theorem {
            name: th,
            ty: pred,
            val: sort, // bogus proof body
            level_params: Box::default(),
            all: vec![th].into(),
        });
        a.push_decl(Decl::Theorem {
            name: th,
            ty: pred,
            val: pred, // different proof body
            level_params: Box::default(),
            all: vec![th].into(),
        });
        let err = merge_reexports_daemon(&mut a, start, 0).expect_err(
            "delta-internal duplicate theorem with distinct val must not silently drop first proof",
        );
        assert_eq!(err.code, "olean_duplicate_constant");
    }
    #[test]
    fn discovery_reads_only_header_and_import_branch() {
        // Only the prefix, root and empty imports array are backed by bytes.
        // All other root fields point into a large unavailable declaration section.
        let base = 0x8000u64;
        let mut b = vec![0u8; 176];
        b[..6].copy_from_slice(b"olean\x02");
        b[80..88].copy_from_slice(&base.to_le_bytes());
        b[88..96].copy_from_slice(&(base + 120).to_le_bytes());
        b[96 + 4] = 1;
        b[96 + 7] = 246;
        b[120 + 4] = 56;
        b[120 + 6] = 5;
        b[128..136].copy_from_slice(&(base + 96).to_le_bytes());
        for field in b[136..168].as_chunks_mut::<8>().0 {
            field.copy_from_slice(&(base + 4096).to_le_bytes())
        }
        assert!(metadata(Cursor::new(b), 1 << 30)
            .unwrap()
            .imports
            .is_empty());
    }

    fn build_synthetic_olean(
        version: u8,
        base: u64,
        is_module_scalar: Option<u8>,
        imports: &[(&str, &[u8])],
    ) -> Vec<u8> {
        let header_len = if version == 1 { 56 } else { 88 };
        let mut b = vec![0u8; header_len + 8];
        b[..5].copy_from_slice(b"olean");
        b[5] = version;
        if version == 2 {
            b[6] = 1;
            b[7..13].copy_from_slice(b"4.36.0");
            b[40..80].fill(b'a');
        } else {
            b[6..46].fill(b'a');
        }
        b[header_len - 8..header_len].copy_from_slice(&base.to_le_bytes());

        let ctor = |buf: &mut Vec<u8>, tag: u8, fields: &[u64], scalars: &[u8]| -> u64 {
            let at = base + buf.len() as u64;
            let sz = (8 + fields.len() * 8 + scalars.len()).next_multiple_of(8);
            buf.extend([0, 0, 0, 0]);
            buf.extend((sz as u16).to_le_bytes());
            buf.push(fields.len() as u8);
            buf.push(tag);
            for &f in fields {
                buf.extend(f.to_le_bytes());
            }
            buf.extend(scalars);
            buf.resize(buf.len().next_multiple_of(8), 0);
            at
        };
        let string = |buf: &mut Vec<u8>, s: &str| -> u64 {
            let at = base + buf.len() as u64;
            let n = s.len() as u64 + 1;
            buf.extend([0, 0, 0, 0, 1, 0, 0, 249]);
            buf.extend(n.to_le_bytes());
            buf.extend(n.to_le_bytes());
            buf.extend((s.chars().count() as u64).to_le_bytes());
            buf.extend(s.as_bytes());
            buf.push(0);
            buf.resize(buf.len().next_multiple_of(8), 0);
            at
        };
        let name = |buf: &mut Vec<u8>, mod_name: &str| -> u64 {
            let mut p = 1u64;
            for seg in mod_name.split('.') {
                let s = string(buf, seg);
                p = ctor(buf, 1, &[p, s], &[0; 8]);
            }
            p
        };
        let array = |buf: &mut Vec<u8>, items: &[u64]| -> u64 {
            let at = base + buf.len() as u64;
            let n = items.len() as u64;
            buf.extend([0, 0, 0, 0, 1, 0, 0, 246]);
            buf.extend(n.to_le_bytes());
            buf.extend(n.to_le_bytes());
            for &it in items {
                buf.extend(it.to_le_bytes());
            }
            at
        };

        let mut imp_ptrs = Vec::with_capacity(imports.len());
        for &(imp, flags) in imports {
            let n = name(&mut b, imp);
            imp_ptrs.push(ctor(&mut b, 0, &[n], flags));
        }
        let imp_arr = array(&mut b, &imp_ptrs);
        let empty = array(&mut b, &[]);
        let root_scalars = match is_module_scalar {
            Some(v) => vec![v],
            None => Vec::new(),
        };
        let root = ctor(
            &mut b,
            0,
            &[imp_arr, empty, empty, empty, empty],
            &root_scalars,
        );
        b[header_len..header_len + 8].copy_from_slice(&root.to_le_bytes());
        b
    }

    #[test]
    fn metadata_handles_is_module_and_import_flags() {
        // Legacy format without isModule scalar -> import_flags = 1
        let legacy =
            build_synthetic_olean(1, 0x10000, None, &[("Init.Prelude", &[0]), ("Core", &[1])]);
        let m_legacy = metadata(Cursor::new(&legacy), legacy.len() as u64).unwrap();
        assert!(!m_legacy.is_module);
        assert_eq!(m_legacy.import_flags, 1);
        assert_eq!(m_legacy.imports, ["Init.Prelude", "Core"]);

        // Lean 4.36 non-module (isModule = false, scalar = 0) still uses import_flags = 3
        let non_mod = build_synthetic_olean(
            2,
            0x10000,
            Some(0),
            &[("Init", &[0, 1, 0]), ("Lean.Core", &[0, 1, 1])],
        );
        let m_non_mod = metadata(Cursor::new(&non_mod), non_mod.len() as u64).unwrap();
        assert!(!m_non_mod.is_module);
        assert_eq!(m_non_mod.import_flags, 3);
        assert_eq!(m_non_mod.imports, ["Init", "Lean.Core"]);

        // Lean 4.36 module (isModule = true, scalar = 1) with mixed public/private/meta imports
        let mod_file = build_synthetic_olean(
            2,
            0x10000,
            Some(1),
            &[
                ("PubMod", &[0, 1, 0]),
                ("PrivMod", &[0, 0, 0]),
                ("MetaAll", &[1, 0, 1]),
            ],
        );
        let m_mod = metadata(Cursor::new(&mod_file), mod_file.len() as u64).unwrap();
        assert!(m_mod.is_module);
        assert_eq!(m_mod.import_flags, 3);
        assert_eq!(m_mod.imports, ["PubMod", "PrivMod", "MetaAll"]);

        // Invalid isModule boolean (2) must be rejected
        let bad_is_mod = build_synthetic_olean(2, 0x10000, Some(2), &[]);
        assert_eq!(
            metadata(Cursor::new(&bad_is_mod), bad_is_mod.len() as u64)
                .unwrap_err()
                .code,
            "olean_format"
        );

        // Invalid Import boolean flag in 3rd scalar byte must be rejected when import_flags = 3
        let bad_imp_flag = build_synthetic_olean(2, 0x10000, Some(1), &[("PubMod", &[0, 1, 2])]);
        assert_eq!(
            metadata(Cursor::new(&bad_imp_flag), bad_imp_flag.len() as u64)
                .unwrap_err()
                .code,
            "olean_format"
        );

        // Invalid v2 header flags must be rejected
        let mut bad_hdr = mod_file.clone();
        bad_hdr[6] = 2;
        assert_eq!(
            metadata(Cursor::new(&bad_hdr), bad_hdr.len() as u64)
                .unwrap_err()
                .code,
            "olean_format"
        );
    }

    #[test]
    fn metadata_with_private_merges_and_deduplicates_across_regions() {
        let pub_bytes = build_synthetic_olean(
            2,
            0x10000,
            Some(1),
            &[
                ("PubA", &[0, 1, 0]),
                ("Shared", &[0, 1, 0]),
                ("PubA", &[0, 1, 1]),
            ],
        );
        let priv_bytes = build_synthetic_olean(
            2,
            0x40000,
            Some(1),
            &[
                ("Shared", &[0, 0, 0]),
                ("PrivB", &[0, 0, 0]),
                ("PubA", &[0, 0, 0]),
                ("PrivC", &[1, 0, 1]),
                ("PrivB", &[0, 0, 0]),
            ],
        );

        // Absent .olean.private: public imports preserved (no extra error)
        let meta_absent =
            metadata_with_private::<Cursor<&[u8]>>(&pub_bytes, None, || Ok(None)).unwrap();
        assert_eq!(meta_absent.imports, ["PubA", "Shared", "PubA"]);

        // Present .olean.private: merged & deduplicated in deterministic order
        let priv_len = priv_bytes.len() as u64;
        let meta_merged = metadata_with_private(
            &pub_bytes,
            Some((Cursor::new(priv_bytes.as_slice()), priv_len)),
            || Ok(None),
        )
        .unwrap();
        assert!(meta_merged.is_module);
        assert_eq!(meta_merged.import_flags, 3);
        assert_eq!(meta_merged.imports, ["PubA", "Shared", "PrivB", "PrivC"]);

        // Overlapping regions rejected
        let overlap_priv = build_synthetic_olean(2, 0x10050, Some(1), &[("PrivB", &[0, 0, 0])]);
        let overlap_len = overlap_priv.len() as u64;
        assert_eq!(
            metadata_with_private(
                &pub_bytes,
                Some((Cursor::new(overlap_priv.as_slice()), overlap_len)),
                || Ok(None),
            )
            .unwrap_err()
            .code,
            "olean_format"
        );

        // Sidecar toolchain mismatch rejected
        let mut mismatch_priv = priv_bytes.clone();
        mismatch_priv[7] = b'5';
        let mismatch_len = mismatch_priv.len() as u64;
        assert_eq!(
            metadata_with_private(
                &pub_bytes,
                Some((Cursor::new(mismatch_priv.as_slice()), mismatch_len)),
                || Ok(None),
            )
            .unwrap_err()
            .code,
            "olean_toolchain_mismatch"
        );

        // Cross-region import array residing in `.olean.server` resolved lazily
        let srv_bytes = build_synthetic_olean(2, 0x20000, Some(1), &[("ServerDep", &[0, 0, 0])]);
        let srv_root_ptr = u64::from_le_bytes(srv_bytes[88..96].try_into().unwrap());
        let mut cross_priv = vec![0u8; 96];
        cross_priv[..88].copy_from_slice(&priv_bytes[..88]);
        cross_priv[80..88].copy_from_slice(&0x80000u64.to_le_bytes());
        cross_priv[88..96].copy_from_slice(&srv_root_ptr.to_le_bytes());
        let cross_len = cross_priv.len() as u64;
        let srv_len = srv_bytes.len() as u64;
        let mut srv_opt = Some((Cursor::new(srv_bytes.as_slice()), srv_len));
        let meta_srv = metadata_with_private(
            &pub_bytes,
            Some((Cursor::new(cross_priv.as_slice()), cross_len)),
            || Ok(srv_opt.take()),
        )
        .unwrap();
        assert_eq!(meta_srv.imports, ["PubA", "Shared", "ServerDep"]);
    }

    #[test]
    fn issue300_merge_reexports_daemon_with_demoted_preserves_base_and_mutual_nonprop_parity() {
        use crate::types::BinderInfo;
        let mut a = GlobalArena::new();
        let prop = a.intern_sort(LevelId::ZERO);
        let b0 = a.intern_bvar(0);
        // `∀ P : Prop, P → P` — not syntactically `is_prop_cheap` (body ends in BVar, not Sort 0).
        let p_imp_p = a.intern_forall(NameId::ANONYMOUS, b0, b0, BinderInfo::Default);
        let non_cheap_prop = a.intern_forall(NameId::ANONYMOUS, prop, p_imp_p, BinderInfo::Default);
        let inner_lam = a.intern_lam(NameId::ANONYMOUS, b0, b0, BinderInfo::Default);
        let proof_body = a.intern_lam(NameId::ANONYMOUS, prop, inner_lam, BinderInfo::Default);

        let n_t = a.intern_name_str(NameId::ANONYMOUS, "BaseThm");
        let n_u = a.intern_name_str(NameId::ANONYMOUS, "BaseMutualPeer");
        // Base slot 0: demoted base theorem represented as a Decl::Axiom stub.
        a.push_decl(Decl::Axiom {
            name: n_t,
            level_params: Box::default(),
            ty: non_cheap_prop,
            is_unsafe: false,
        });
        let mut demoted = FxHashSet::default();
        demoted.insert(0usize);

        // 1. Overlay re-exports `Theorem BaseThm` with mutual `all = [BaseThm, BaseMutualPeer]`.
        let start = a.num_decls();
        a.push_decl(Decl::Theorem {
            name: n_t,
            level_params: Box::default(),
            ty: non_cheap_prop,
            val: proof_body,
            all: Box::new([n_t, n_u]),
        });
        let delta = merge_reexports_daemon_with_demoted(&mut a, start, 0, Some(&demoted))
            .expect("demoted base theorem must accept mutual overlay theorem via extra_theorems");
        assert!(
            delta.upgraded_base_undo.is_empty(),
            "must not overwrite demoted base theorem slot"
        );
        assert_eq!(delta.extra_theorems.len(), 1);
        assert!(matches!(a.decls[0], Decl::Axiom { .. }));

        // 2. Overlay re-exports `Axiom BaseThm` with non-is_prop_cheap type.
        let start2 = a.num_decls();
        a.push_decl(Decl::Axiom {
            name: n_t,
            level_params: Box::default(),
            ty: non_cheap_prop,
            is_unsafe: false,
        });
        let delta2 = merge_reexports_daemon_with_demoted(&mut a, start2, 0, Some(&demoted))
            .expect("demoted base theorem must subsume matching safe Axiom stub");
        assert!(delta2.extra_theorems.is_empty());
        assert!(delta2.upgraded_base_undo.is_empty());
        assert_eq!(a.num_decls(), start2);
    }
}
