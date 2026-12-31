//! TOCTOU-hardened regular-file opening, bounded reads, and atomic file writes (`native-io`).
//!
//! Centralizes Linux `O_PATH` + `/proc/self/fd` inode pinning (preventing FIFO blocking and
//! directory-swap TOCTOU races without `unsafe` or `memmap2`) and atomic temporary-file creation
//! shared by `.olean`, `.kproof`, NDJSON, `.flksnap`, and `ReceiptV1`.

use crate::types::KernelError;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

type Result<T> = std::result::Result<T, KernelError>;

#[cfg(unix)]
pub fn unix_open_flags(nofollow: bool) -> i32 {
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

/// Outcome of attempting a Linux `O_PATH` + `/proc/self/fd` pinned regular-file open.
#[allow(clippy::large_enum_variant)]
#[cfg_attr(
    not(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    )),
    allow(dead_code)
)]
pub(crate) enum LinuxPinnedOpen {
    /// Successfully pinned, validated, and opened for read via `/proc/self/fd`.
    Opened(PathBuf, File, fs::Metadata),
    /// Target path did not exist (`ErrorKind::NotFound`).
    NotFound,
    /// Platform does not support `O_PATH` or `/proc/self/fd` is unavailable; caller should fall back.
    Fallback,
}

/// Attempt to open `path` on Linux via `O_PATH` + `/proc/self/fd` inode pinning, validating the
/// resolved path and metadata BEFORE opening the regular file for reading.
///
/// - When `path` is missing (`ErrorKind::NotFound`), returns `Ok(LinuxPinnedOpen::NotFound)`.
/// - When `validate_resolved_and_meta(&resolved, &meta)` returns `Err(e)`, returns `Err(e)`.
/// - On non-Linux hosts or when `/proc/self/fd` is unavailable, returns `Ok(LinuxPinnedOpen::Fallback)`.
pub(crate) fn try_open_linux_opath(
    path: &Path,
    map_open_err: impl FnOnce(io::Error) -> KernelError,
    map_io_err: impl Fn(io::Error) -> KernelError,
    validate_resolved_and_meta: impl FnOnce(&Path, &fs::Metadata) -> Result<()>,
) -> Result<LinuxPinnedOpen> {
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    {
        use std::os::{fd::AsRawFd, unix::fs::OpenOptionsExt};
        const O_PATH: i32 = 0o10000000;
        let handle = match fs::OpenOptions::new()
            .read(true)
            .custom_flags(O_PATH)
            .open(path)
        {
            Ok(h) => h,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(LinuxPinnedOpen::NotFound),
            Err(e) => return Err(map_open_err(e)),
        };
        let fd_path = PathBuf::from(format!("/proc/self/fd/{}", handle.as_raw_fd()));
        if let Ok(resolved) = fs::read_link(&fd_path) {
            let meta = handle.metadata().map_err(&map_io_err)?;
            validate_resolved_and_meta(&resolved, &meta)?;
            match fs::OpenOptions::new()
                .read(true)
                .custom_flags(unix_open_flags(false))
                .open(&fd_path)
            {
                Ok(file) => return Ok(LinuxPinnedOpen::Opened(resolved, file, meta)),
                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                Err(e) => return Err(map_io_err(e)),
            }
        }
    }
    #[cfg(not(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    )))]
    let _ = (path, map_open_err, map_io_err, validate_resolved_and_meta);
    Ok(LinuxPinnedOpen::Fallback)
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
    match try_open_linux_opath(candidate, io_err, io_err, |resolved, meta| {
        if !is_within_roots(resolved) {
            return Err(KernelError::new(
                io_err_code,
                format!("{}: path escapes allowed root", candidate.display()),
            ));
        }
        if !meta.is_file() {
            return Err(KernelError::new(
                io_err_code,
                format!("{}: not a regular file", candidate.display()),
            ));
        }
        Ok(())
    })? {
        LinuxPinnedOpen::Opened(resolved, file, meta) => return Ok((resolved, file, meta)),
        LinuxPinnedOpen::NotFound => {
            return Err(io_err(io::Error::new(
                io::ErrorKind::NotFound,
                "No such file or directory",
            )));
        }
        LinuxPinnedOpen::Fallback => {}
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

/// Create a unique sibling temporary file in `path`'s parent directory using `O_CREAT | O_EXCL`
/// (`create_new(true)`), ready for atomic write + `sync_all` + `rename`.
pub fn create_atomic_temp_file(
    path: &Path,
    io_err_code: &'static str,
    label: &str,
) -> Result<(PathBuf, File)> {
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    if !parent.is_dir() {
        return Err(KernelError::new(
            io_err_code,
            format!(
                "output parent directory does not exist: {}",
                parent.display()
            ),
        ));
    }
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            KernelError::new(
                io_err_code,
                format!("invalid {label} path: {}", path.display()),
            )
        })?;
    loop {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_path = parent.join(format!(".{file_name}.tmp.{}.{seq}", std::process::id()));
        match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
        {
            Ok(f) => return Ok((tmp_path, f)),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(KernelError::new(
                    io_err_code,
                    format!(
                        "failed to create temporary {label} {}: {e}",
                        tmp_path.display()
                    ),
                ));
            }
        }
    }
}

/// Atomically write `bytes` to `path` via a unique sibling temp file, `sync_all`, and `rename`.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> std::result::Result<(), String> {
    let (tmp_path, mut file) =
        create_atomic_temp_file(path, "ATOMIC_IO", "output file").map_err(|e| e.detail)?;
    let write_res = (|| -> io::Result<()> {
        file.write_all(bytes)?;
        file.sync_all()?;
        Ok(())
    })();
    drop(file);
    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!(
            "failed to write temporary output {}: {e}",
            tmp_path.display()
        ));
    }
    if let Err(e) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!(
            "failed to rename temporary output {} -> {}: {e}",
            tmp_path.display(),
            path.display()
        ));
    }
    Ok(())
}
