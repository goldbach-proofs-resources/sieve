//! Linux PureKernel containment for `--serve-kproof --sandbox-dir <DIR>`.
//!
//! Enforces defense-in-depth after base `.olean` preloading and before entering `serve_stdio`:
//! 1. Single-threaded process assertion (`/proc/self/status` `Threads: 1`) so no pre-existing
//!    background thread can escape Landlock confinement.
//! 2. `RLIMIT_CORE = 0` (disable core dumps).
//! 3. `PR_SET_NO_NEW_PRIVS = 1`.
//! 4. Landlock LSM read-only directory confinement (ABI v1–v6, including `IOCTL_DEV` on v5+
//!    and abstract UNIX socket / signal scoping on v6+) to the inode-pinned `--sandbox-dir`.
//! 5. seccomp-BPF syscall filter installed atomically via `seccomp(SECCOMP_SET_MODE_FILTER,
//!    SECCOMP_FILTER_FLAG_TSYNC, ...)` denying process execution, `fork`/`vfork`, networking,
//!    filesystem/metadata mutation, non-thread `clone`, and `PROT_EXEC` on `mmap`/`mprotect`,
//!    while permitting read-only file opens, non-exec `mmap`/`mprotect`, `brk`/`madvise`,
//!    `futex`/`clone(CLONE_THREAD)` for multi-threaded `std::thread::scope` checking,
//!    stdio/pipe `read`/`write`, `fstat`/`newfstatat`/`statx`/`close`, `clock_gettime`/
//!    `getrandom`, and `exit`/`exit_group`/`rt_sigreturn`.

/// A validated, inode-pinned `--sandbox-dir` opened before `.olean` preloading so swapping the
/// directory path for a symlink during preload cannot redirect Landlock confinement.
pub struct PinnedSandboxDir {
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    dir_fd: linux_impl::FdGuard,
}

/// Validate and inode-pin `--sandbox-dir` before `.olean` preloading without following symlinks.
///
/// Preserves valid leading/trailing whitespace in existing directory names while rejecting
/// empty, whitespace-only, NUL-containing, missing, parent-traversal (`..`), symlinked
/// (including trailing-slash and intermediate symlink components), or non-directory paths.
///
/// Only supported on Linux `x86_64` and `aarch64`; non-Linux targets and other architectures
/// return an error, and Landlock enforcement requires Linux >= 5.13 with Landlock enabled.
pub fn pin_sandbox_dir(raw: &str) -> Result<PinnedSandboxDir, String> {
    if raw.is_empty() || raw.trim().is_empty() || raw.as_bytes().contains(&0) {
        return Err("--sandbox-dir requires a non-empty directory path".to_string());
    }
    #[cfg(not(target_os = "linux"))]
    {
        Err("--sandbox-dir is only supported on Linux".to_string())
    }
    #[cfg(all(
        target_os = "linux",
        not(any(target_arch = "x86_64", target_arch = "aarch64"))
    ))]
    {
        Err("--sandbox-dir is only supported on Linux x86_64 and aarch64".to_string())
    }
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    {
        let dir_fd = linux_impl::pin_sandbox_dir_inner(raw)?;
        Ok(PinnedSandboxDir { dir_fd })
    }
}

#[cfg(not(target_os = "linux"))]
pub fn apply_sandbox(_sandbox_dir: PinnedSandboxDir) -> Result<(), String> {
    Err("--sandbox-dir is only supported on Linux".to_string())
}

#[cfg(all(
    target_os = "linux",
    not(any(target_arch = "x86_64", target_arch = "aarch64"))
))]
pub fn apply_sandbox(_sandbox_dir: PinnedSandboxDir) -> Result<(), String> {
    Err("--sandbox-dir is only supported on Linux x86_64 and aarch64".to_string())
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub fn apply_sandbox(sandbox_dir: PinnedSandboxDir) -> Result<(), String> {
    linux_impl::apply_sandbox_inner(Some(sandbox_dir.dir_fd), true)
}

/// Apply strict zero-filesystem sandbox (`--sandbox-strict`): enforces single-threaded check,
/// `RLIMIT_CORE=0`, `PR_SET_DUMPABLE=0`, `PR_SET_NO_NEW_PRIVS=1`, zero-path Landlock confinement,
/// and a seccomp-BPF filter that denies all `open`/`openat`/`openat2` and write-side `prlimit64`.
#[cfg(not(target_os = "linux"))]
pub fn apply_strict_sandbox() -> Result<(), String> {
    Err("--sandbox-strict is only supported on Linux".to_string())
}

#[cfg(all(
    target_os = "linux",
    not(any(target_arch = "x86_64", target_arch = "aarch64"))
))]
pub fn apply_strict_sandbox() -> Result<(), String> {
    Err("--sandbox-strict is only supported on Linux x86_64 and aarch64".to_string())
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub fn apply_strict_sandbox() -> Result<(), String> {
    linux_impl::apply_sandbox_inner(None, false)
}

/// Query process peak resident set size (`ru_maxrss`, in KiB) via `getrusage(RUSAGE_SELF)`.
/// Works even inside `--sandbox-dir` and `--sandbox-strict` where `/proc/self/status` is blocked.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub fn peak_rss_kib_getrusage() -> Option<u64> {
    linux_impl::peak_rss_kib_getrusage_inner()
}

#[cfg(not(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
)))]
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub fn peak_rss_kib_getrusage() -> Option<u64> {
    None
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod linux_impl {
    use std::ffi::{CStr, CString};
    use std::io;
    use std::os::unix::ffi::OsStrExt;
    use std::path::{Component, Path, PathBuf};
    use std::time::{Duration, Instant};

    // Linux UAPI constants (<linux/prctl.h>, <linux/seccomp.h>, <linux/landlock.h>, <linux/filter.h>)
    const PR_SET_DUMPABLE: usize = 4;
    const PR_SET_NO_NEW_PRIVS: usize = 38;
    const SECCOMP_SET_MODE_FILTER: usize = 1;
    const SECCOMP_FILTER_FLAG_TSYNC: usize = 1;

    const RLIMIT_CORE: usize = 4;
    const RUSAGE_SELF: usize = 0;

    const AT_FDCWD: usize = (-100_isize) as usize;
    const O_CLOEXEC: i32 = 0o02000000;
    const O_PATH: i32 = 0o10000000;
    const OPEN_WRITE_MASK: u32 = 0o3 | 0o100 | 0o1000 | 0o2000; // WRONLY|RDWR|ACCMODE|CREAT|TRUNC|APPEND
    const CLONE_THREAD: u32 = 0x0001_0000;
    const PROT_EXEC: u32 = 0x4;

    const LANDLOCK_CREATE_RULESET_VERSION: usize = 1 << 0;
    const LANDLOCK_RULE_PATH_BENEATH: usize = 1;
    const LANDLOCK_ACCESS_FS_READ_FILE: u64 = 1 << 2;
    const LANDLOCK_ACCESS_FS_READ_DIR: u64 = 1 << 3;
    const LANDLOCK_ACCESS_FS_ABI1_MASK: u64 = (1 << 13) - 1;
    const LANDLOCK_ACCESS_FS_REFER: u64 = 1 << 13;
    const LANDLOCK_ACCESS_FS_TRUNCATE: u64 = 1 << 14;
    const LANDLOCK_ACCESS_FS_IOCTL_DEV: u64 = 1 << 15;
    const LANDLOCK_ACCESS_NET_BIND_TCP: u64 = 1 << 0;
    const LANDLOCK_ACCESS_NET_CONNECT_TCP: u64 = 1 << 1;
    const LANDLOCK_SCOPE_ABSTRACT_UNIX_SOCKET: u64 = 1 << 0;
    const LANDLOCK_SCOPE_SIGNAL: u64 = 1 << 1;

    const SYS_LANDLOCK_CREATE_RULESET: usize = 444;
    const SYS_LANDLOCK_ADD_RULE: usize = 445;
    const SYS_LANDLOCK_RESTRICT_SELF: usize = 446;

    const EPERM: u32 = 1;
    const ENOTDIR: i32 = 20;
    const ENOSYS: u32 = 38;
    const ELOOP: i32 = 40;
    const MAX_KERNEL_ERRNO: isize = 4095;
    const SINGLE_THREAD_WAIT_BUDGET: Duration = Duration::from_millis(300);
    const SINGLE_THREAD_BACKOFF_MS: &[u64] = &[1, 2, 5, 10];

    // Classic BPF instructions
    const BPF_LD_W_ABS: u16 = 0x20; // BPF_LD | BPF_W | BPF_ABS
    const BPF_JMP_JA: u16 = 0x05; // BPF_JMP | BPF_JA | BPF_K
    const BPF_JMP_JEQ_K: u16 = 0x15; // BPF_JMP | BPF_JEQ | BPF_K
    const BPF_JMP_JSET_K: u16 = 0x45; // BPF_JMP | BPF_JSET | BPF_K
    const BPF_RET_K: u16 = 0x06; // BPF_RET | BPF_K

    const SECCOMP_RET_KILL_PROCESS: u32 = 0x8000_0000;
    const SECCOMP_RET_ERRNO: u32 = 0x0005_0000;
    const SECCOMP_RET_ALLOW: u32 = 0x7fff_0000;

    const SECCOMP_DATA_NR_OFFSET: u32 = 0;
    const SECCOMP_DATA_ARCH_OFFSET: u32 = 4;
    const SECCOMP_DATA_ARG0_LO_OFFSET: u32 = 16;
    const SECCOMP_DATA_ARG0_HI_OFFSET: u32 = 20;
    #[cfg(target_arch = "x86_64")]
    const SECCOMP_DATA_ARG1_LO_OFFSET: u32 = 24;
    const SECCOMP_DATA_ARG2_LO_OFFSET: u32 = 32;
    const SECCOMP_DATA_ARG2_HI_OFFSET: u32 = 36;

    #[cfg(target_arch = "x86_64")]
    mod arch {
        pub const AUDIT_ARCH: u32 = 0xC000_003E; // EM_X86_64 (62) | 64BIT | LE
        pub const O_DIRECTORY: i32 = 0o0200000;
        pub const O_NOFOLLOW: i32 = 0o0400000;
        pub const SYS_CLOSE: usize = 3;
        pub const SYS_GETRUSAGE: usize = 98;
        pub const SYS_PRCTL: usize = 157;
        pub const SYS_SETRLIMIT: usize = 160;
        pub const SYS_PRLIMIT64: usize = 302;
        pub const SYS_SECCOMP: usize = 317;

        pub const SYS_OPEN: Option<u32> = Some(2);
        pub const SYS_OPENAT: u32 = 257;
        pub const SYS_MMAP: u32 = 9;
        pub const SYS_MPROTECT: u32 = 10;
        pub const SYS_CLONE: u32 = 56;
        pub const SYS_CLONE3: u32 = 435;
        pub const SYS_PRLIMIT64_U32: u32 = 302;

        pub const ALLOWED_SYSCALLS: &[u32] = &[
            0,   // read
            1,   // write
            3,   // close
            4,   // stat
            5,   // fstat
            6,   // lstat
            8,   // lseek
            11,  // munmap
            12,  // brk
            13,  // rt_sigaction
            14,  // rt_sigprocmask
            15,  // rt_sigreturn
            17,  // pread64
            19,  // readv
            20,  // writev
            21,  // access
            24,  // sched_yield
            25,  // mremap
            28,  // madvise
            32,  // dup
            33,  // dup2
            35,  // nanosleep
            39,  // getpid
            60,  // exit
            72,  // fcntl
            79,  // getcwd
            89,  // readlink
            96,  // gettimeofday
            98,  // getrusage
            102, // getuid
            104, // getgid
            107, // geteuid
            108, // getegid
            110, // getppid
            131, // sigaltstack
            186, // gettid
            202, // futex
            204, // sched_getaffinity
            217, // getdents64
            218, // set_tid_address
            219, // restart_syscall
            228, // clock_gettime
            229, // clock_getres
            230, // clock_nanosleep
            231, // exit_group
            234, // tgkill
            262, // newfstatat
            267, // readlinkat
            269, // faccessat
            273, // set_robust_list
            274, // get_robust_list
            292, // dup3
            318, // getrandom
            332, // statx
            334, // rseq
            436, // close_range
            439, // faccessat2
            449, // futex_waitv
        ];
    }

    #[cfg(target_arch = "aarch64")]
    mod arch {
        pub const AUDIT_ARCH: u32 = 0xC000_00B7; // EM_AARCH64 (183) | 64BIT | LE
        pub const O_DIRECTORY: i32 = 0o0040000;
        pub const O_NOFOLLOW: i32 = 0o0100000;
        pub const SYS_CLOSE: usize = 57;
        pub const SYS_GETRUSAGE: usize = 165;
        pub const SYS_PRCTL: usize = 167;
        pub const SYS_SETRLIMIT: usize = 164;
        pub const SYS_PRLIMIT64: usize = 261;
        pub const SYS_SECCOMP: usize = 277;

        pub const SYS_OPEN: Option<u32> = None;
        pub const SYS_OPENAT: u32 = 56;
        pub const SYS_MMAP: u32 = 222;
        pub const SYS_MPROTECT: u32 = 226;
        pub const SYS_CLONE: u32 = 220;
        pub const SYS_CLONE3: u32 = 435;
        pub const SYS_PRLIMIT64_U32: u32 = 261;

        pub const ALLOWED_SYSCALLS: &[u32] = &[
            17,  // getcwd
            23,  // dup
            24,  // dup3
            25,  // fcntl
            48,  // faccessat
            57,  // close
            61,  // getdents64
            62,  // lseek
            63,  // read
            64,  // write
            65,  // readv
            66,  // writev
            67,  // pread64
            78,  // readlinkat
            79,  // newfstatat
            80,  // fstat
            93,  // exit
            94,  // exit_group
            96,  // set_tid_address
            98,  // futex
            99,  // set_robust_list
            100, // get_robust_list
            101, // nanosleep
            113, // clock_gettime
            114, // clock_getres
            115, // clock_nanosleep
            123, // sched_getaffinity
            124, // sched_yield
            128, // restart_syscall
            131, // tgkill
            132, // sigaltstack
            134, // rt_sigaction
            135, // rt_sigprocmask
            139, // rt_sigreturn
            165, // getrusage
            169, // gettimeofday
            172, // getpid
            173, // getppid
            174, // getuid
            175, // geteuid
            176, // getgid
            177, // getegid
            178, // gettid
            214, // brk
            215, // munmap
            216, // mremap
            233, // madvise
            278, // getrandom
            291, // statx
            293, // rseq
            436, // close_range
            439, // faccessat2
            449, // futex_waitv
        ];
    }

    #[repr(C)]
    struct RUsage {
        ru_utime: [i64; 2],
        ru_stime: [i64; 2],
        ru_maxrss: i64,
        _rest: [i64; 13],
    }

    pub(super) fn peak_rss_kib_getrusage_inner() -> Option<u64> {
        let mut usage = RUsage {
            ru_utime: [0; 2],
            ru_stime: [0; 2],
            ru_maxrss: 0,
            _rest: [0; 13],
        };
        let ptr = (&mut usage as *mut RUsage) as usize;
        syscall(arch::SYS_GETRUSAGE, [RUSAGE_SELF, ptr, 0, 0, 0, 0]).ok()?;
        u64::try_from(usage.ru_maxrss).ok()
    }

    #[repr(C)]
    struct RLimit64 {
        rlim_cur: u64,
        rlim_max: u64,
    }

    #[repr(C)]
    struct LandlockRulesetAttr {
        handled_access_fs: u64,
        handled_access_net: u64,
        scoped: u64,
    }

    #[repr(C, packed)]
    struct LandlockPathBeneathAttr {
        allowed_access: u64,
        parent_fd: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SockFilter {
        code: u16,
        jt: u8,
        jf: u8,
        k: u32,
    }

    #[repr(C)]
    struct SockFprog {
        len: u16,
        filter: *const SockFilter,
    }

    #[derive(Debug)]
    pub(super) struct FdGuard(usize);

    impl Drop for FdGuard {
        fn drop(&mut self) {
            let _ = syscall(arch::SYS_CLOSE, [self.0, 0, 0, 0, 0, 0]);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[allow(unsafe_code)]
    // SAFETY: Caller supplies a valid Linux x86_64 syscall number and register-sized arguments;
    // kernel errors (-4095..=-1) are converted to `io::Error` by `syscall()`.
    unsafe fn raw_syscall6(
        nr: usize,
        a1: usize,
        a2: usize,
        a3: usize,
        a4: usize,
        a5: usize,
        a6: usize,
    ) -> isize {
        let ret: isize;
        core::arch::asm!(
            "syscall",
            inlateout("rax") nr => ret,
            in("rdi") a1,
            in("rsi") a2,
            in("rdx") a3,
            in("r10") a4,
            in("r8") a5,
            in("r9") a6,
            out("rcx") _,
            out("r11") _,
            options(nostack),
        );
        ret
    }

    #[cfg(target_arch = "aarch64")]
    #[allow(unsafe_code)]
    // SAFETY: Caller supplies a valid Linux aarch64 syscall number and register-sized arguments;
    // kernel errors (-4095..=-1) are converted to `io::Error` by `syscall()`.
    unsafe fn raw_syscall6(
        nr: usize,
        a1: usize,
        a2: usize,
        a3: usize,
        a4: usize,
        a5: usize,
        a6: usize,
    ) -> isize {
        let ret: isize;
        core::arch::asm!(
            "svc #0",
            in("x8") nr,
            inlateout("x0") a1 => ret,
            in("x1") a2,
            in("x2") a3,
            in("x3") a4,
            in("x4") a5,
            in("x5") a6,
            options(nostack),
        );
        ret
    }

    fn syscall(nr: usize, args: [usize; 6]) -> io::Result<usize> {
        // SAFETY: `raw_syscall6` executes an OS syscall; all callers in this module pass
        // stack-pinned `#[repr(C)]` structs, NUL-terminated C strings, or scalar descriptors
        // valid for the call duration.
        #[allow(unsafe_code)]
        let ret = unsafe { raw_syscall6(nr, args[0], args[1], args[2], args[3], args[4], args[5]) };
        if (-MAX_KERNEL_ERRNO..0).contains(&ret) {
            Err(io::Error::from_raw_os_error((-ret) as i32))
        } else {
            Ok(ret as usize)
        }
    }

    fn set_core_dump_limit_zero() -> Result<(), String> {
        let lim = RLimit64 {
            rlim_cur: 0,
            rlim_max: 0,
        };
        let lim_ptr = (&lim as *const RLimit64) as usize;
        match syscall(arch::SYS_PRLIMIT64, [0, RLIMIT_CORE, lim_ptr, 0, 0, 0]) {
            Ok(_) => Ok(()),
            Err(e) if e.raw_os_error() == Some(ENOSYS as i32) => {
                syscall(arch::SYS_SETRLIMIT, [RLIMIT_CORE, lim_ptr, 0, 0, 0, 0])
                    .map(|_| ())
                    .map_err(|err| format!("failed to set RLIMIT_CORE=0: {err}"))
            }
            Err(e) => Err(format!("failed to set RLIMIT_CORE=0: {e}")),
        }
    }

    fn set_non_dumpable() -> Result<(), String> {
        syscall(arch::SYS_PRCTL, [PR_SET_DUMPABLE, 0, 0, 0, 0, 0])
            .map(|_| ())
            .map_err(|e| format!("failed to disable PR_SET_DUMPABLE: {e}"))
    }

    fn set_no_new_privs() -> Result<(), String> {
        syscall(arch::SYS_PRCTL, [PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0, 0])
            .map(|_| ())
            .map_err(|e| format!("failed to enable PR_SET_NO_NEW_PRIVS: {e}"))
    }

    fn parse_proc_status_threads(status: &str) -> Result<u32, String> {
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("Threads:") {
                let count: u32 = rest
                    .trim()
                    .parse()
                    .map_err(|_| format!("unparseable /proc/self/status Threads line: {line:?}"))?;
                return Ok(count);
            }
        }
        Err("missing `Threads:` field in /proc/self/status".to_string())
    }

    fn read_proc_thread_count() -> Result<u32, String> {
        let status = std::fs::read_to_string("/proc/self/status").map_err(|e| {
            format!("failed to read /proc/self/status for single-thread check: {e}")
        })?;
        parse_proc_status_threads(&status)
    }

    fn wait_for_single_thread(
        budget: Duration,
        mut read_threads: impl FnMut() -> Result<u32, String>,
    ) -> Result<(), String> {
        let mut threads = read_threads()?;
        if threads == 1 {
            return Ok(());
        }
        // On Linux/glibc, `pthread_join` returns as soon as the kernel clears `clear_child_tid`
        // in `mm_release()`, slightly before `release_task()` decrements `signal->nr_threads`
        // (reported by `/proc/self/status` `Threads:`). Poll with bounded backoff and fail closed
        // with the exact last thread count if the process does not settle to one thread in time.
        let deadline = Instant::now() + budget;
        let mut step = 0usize;
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                break;
            }
            if step == 0 {
                std::thread::yield_now();
            } else {
                let idx = (step - 1).min(SINGLE_THREAD_BACKOFF_MS.len() - 1);
                let sleep_for = Duration::from_millis(SINGLE_THREAD_BACKOFF_MS[idx]).min(remaining);
                std::thread::sleep(sleep_for);
            }
            step = step.saturating_add(1);
            threads = read_threads()?;
            if threads == 1 {
                return Ok(());
            }
        }
        Err(format!(
            "refusing to apply sandbox while process has {threads} active threads (must be single-threaded)"
        ))
    }

    fn verify_single_threaded() -> Result<(), String> {
        wait_for_single_thread(SINGLE_THREAD_WAIT_BUDGET, read_proc_thread_count)
    }

    fn openat_dir_nofollow(dirfd: usize, name: &CStr) -> io::Result<FdGuard> {
        let flags = (O_PATH | O_CLOEXEC | arch::O_NOFOLLOW | arch::O_DIRECTORY) as u32 as usize;
        syscall(
            arch::SYS_OPENAT as usize,
            [dirfd, name.as_ptr() as usize, flags, 0, 0, 0],
        )
        .map(FdGuard)
    }

    pub(super) fn pin_sandbox_dir_inner(raw: &str) -> Result<FdGuard, String> {
        if raw.is_empty() || raw.trim().is_empty() || raw.as_bytes().contains(&0) {
            return Err("--sandbox-dir requires a non-empty directory path".to_string());
        }
        // Walk each path component via `openat(..., O_PATH | O_CLOEXEC | O_NOFOLLOW | O_DIRECTORY)`
        // without calling `canonicalize()`. Stripping trailing slashes via `Path::components()`
        // closes the `open(2)` `/path/to/link/` trailing-slash bypass and rejects intermediate
        // directory symlinks atomically with zero TOCTOU window between traversal and pinning.
        let mut cur: Option<FdGuard> = None;
        let mut prefix = PathBuf::new();
        for component in Path::new(raw).components() {
            let dirfd = cur.as_ref().map_or(AT_FDCWD, |guard| guard.0);
            match component {
                Component::RootDir => {
                    prefix.push(component.as_os_str());
                    cur = Some(
                        openat_dir_nofollow(AT_FDCWD, c"/")
                            .map_err(|e| format!("invalid --sandbox-dir {raw:?}: {e}"))?,
                    );
                }
                Component::CurDir => {}
                Component::ParentDir => {
                    return Err(format!(
                        "--sandbox-dir cannot contain parent directory component '..': {raw:?}"
                    ));
                }
                Component::Prefix(_) => {
                    return Err(format!(
                        "invalid --sandbox-dir {raw:?}: unsupported path prefix"
                    ));
                }
                Component::Normal(seg) => {
                    let bytes = seg.as_bytes();
                    if bytes.is_empty() || bytes.contains(&b'/') {
                        return Err(format!(
                            "invalid --sandbox-dir {raw:?}: invalid path component"
                        ));
                    }
                    let c_seg = CString::new(bytes).map_err(|_| {
                        "--sandbox-dir requires a non-empty directory path".to_string()
                    })?;
                    prefix.push(seg);
                    let next =
                        openat_dir_nofollow(dirfd, &c_seg).map_err(|e| match e.raw_os_error() {
                            Some(ELOOP) => {
                                format!("--sandbox-dir cannot be or traverse a symlink: {raw:?}")
                            }
                            Some(ENOTDIR) => {
                                if std::fs::symlink_metadata(&prefix)
                                    .is_ok_and(|m| m.file_type().is_symlink())
                                {
                                    format!(
                                        "--sandbox-dir cannot be or traverse a symlink: {raw:?}"
                                    )
                                } else {
                                    format!("--sandbox-dir is not a directory: {raw:?}")
                                }
                            }
                            Some(_) | None => format!("invalid --sandbox-dir {raw:?}: {e}"),
                        })?;
                    cur = Some(next);
                }
            }
        }
        match cur {
            Some(fd) => Ok(fd),
            None => openat_dir_nofollow(AT_FDCWD, c".")
                .map_err(|e| format!("invalid --sandbox-dir {raw:?}: {e}")),
        }
    }

    fn apply_landlock(dir_fd: Option<FdGuard>) -> Result<(), String> {
        let abi = syscall(
            SYS_LANDLOCK_CREATE_RULESET,
            [0, 0, LANDLOCK_CREATE_RULESET_VERSION, 0, 0, 0],
        )
        .map_err(|e| {
            format!("Landlock is unavailable on this kernel ({e}); cannot enforce sandbox")
        })?;

        let mut handled_fs = LANDLOCK_ACCESS_FS_ABI1_MASK;
        if abi >= 2 {
            handled_fs |= LANDLOCK_ACCESS_FS_REFER;
        }
        if abi >= 3 {
            handled_fs |= LANDLOCK_ACCESS_FS_TRUNCATE;
        }
        if abi >= 5 {
            handled_fs |= LANDLOCK_ACCESS_FS_IOCTL_DEV;
        }
        let handled_net = if abi >= 4 {
            LANDLOCK_ACCESS_NET_BIND_TCP | LANDLOCK_ACCESS_NET_CONNECT_TCP
        } else {
            0
        };
        let scoped = if abi >= 6 {
            LANDLOCK_SCOPE_ABSTRACT_UNIX_SOCKET | LANDLOCK_SCOPE_SIGNAL
        } else {
            0
        };
        let attr_size = if abi >= 6 {
            std::mem::size_of::<LandlockRulesetAttr>()
        } else if abi >= 4 {
            2 * std::mem::size_of::<u64>()
        } else {
            std::mem::size_of::<u64>()
        };
        let attr = LandlockRulesetAttr {
            handled_access_fs: handled_fs,
            handled_access_net: handled_net,
            scoped,
        };
        let ruleset_fd = syscall(
            SYS_LANDLOCK_CREATE_RULESET,
            [
                (&attr as *const LandlockRulesetAttr) as usize,
                attr_size,
                0,
                0,
                0,
                0,
            ],
        )
        .map_err(|e| format!("landlock_create_ruleset failed: {e}"))?;
        let ruleset_guard = FdGuard(ruleset_fd);

        if let Some(dir_fd) = dir_fd {
            let parent_fd = i32::try_from(dir_fd.0)
                .map_err(|_| "pinned --sandbox-dir descriptor out of i32 range".to_string())?;
            let path_beneath = LandlockPathBeneathAttr {
                allowed_access: LANDLOCK_ACCESS_FS_READ_FILE | LANDLOCK_ACCESS_FS_READ_DIR,
                parent_fd,
            };
            syscall(
                SYS_LANDLOCK_ADD_RULE,
                [
                    ruleset_guard.0,
                    LANDLOCK_RULE_PATH_BENEATH,
                    (&path_beneath as *const LandlockPathBeneathAttr) as usize,
                    0,
                    0,
                    0,
                ],
            )
            .map_err(|e| format!("landlock_add_rule failed: {e}"))?;
            drop(dir_fd);
        }

        syscall(SYS_LANDLOCK_RESTRICT_SELF, [ruleset_guard.0, 0, 0, 0, 0, 0])
            .map_err(|e| format!("landlock_restrict_self failed: {e}"))?;
        drop(ruleset_guard);
        Ok(())
    }

    const fn bpf_stmt(code: u16, k: u32) -> SockFilter {
        SockFilter {
            code,
            jt: 0,
            jf: 0,
            k,
        }
    }

    const fn bpf_jump(code: u16, k: u32, jt: u8, jf: u8) -> SockFilter {
        SockFilter { code, jt, jf, k }
    }

    fn rel_jump(from_idx: usize, target_idx: usize) -> Result<u8, String> {
        let dist = target_idx
            .checked_sub(from_idx + 1)
            .ok_or_else(|| "invalid backward BPF jump".to_string())?;
        u8::try_from(dist).map_err(|_| format!("BPF jump offset overflow: {dist}"))
    }

    fn build_seccomp_program(allow_readonly_open: bool) -> Result<Vec<SockFilter>, String> {
        // Layout:
        // [0..2]: validate AUDIT_ARCH, else KILL_PROCESS
        // [3]: load syscall nr
        // [4..]: conditional dispatch (clone3, clone, optional openat/open, mmap, mprotect, prlimit64)
        // [..]: allowlist JEQ jumps to RET_ALLOW
        // [..]: default jump/fallthrough to RET_EPERM
        // conditional handlers -> tail RET_ALLOW / RET_ENOSYS / RET_EPERM
        let mut insns = Vec::with_capacity(112);

        // 0..3: verify architecture
        insns.push(bpf_stmt(BPF_LD_W_ABS, SECCOMP_DATA_ARCH_OFFSET)); // 0
        insns.push(bpf_jump(BPF_JMP_JEQ_K, arch::AUDIT_ARCH, 1, 0)); // 1
        insns.push(bpf_stmt(BPF_RET_K, SECCOMP_RET_KILL_PROCESS)); // 2
        insns.push(bpf_stmt(BPF_LD_W_ABS, SECCOMP_DATA_NR_OFFSET)); // 3

        let clone3_idx = insns.len();
        insns.push(bpf_stmt(BPF_JMP_JA, 0)); // placeholder clone3 -> RET_ENOSYS
        let clone_idx = insns.len();
        insns.push(bpf_stmt(BPF_JMP_JA, 0)); // placeholder clone -> check_clone
        let openat_idx = allow_readonly_open.then(|| {
            let idx = insns.len();
            insns.push(bpf_stmt(BPF_JMP_JA, 0)); // placeholder openat -> check_openat
            idx
        });
        let open_idx = if allow_readonly_open {
            arch::SYS_OPEN.map(|_| {
                let idx = insns.len();
                insns.push(bpf_stmt(BPF_JMP_JA, 0));
                idx
            })
        } else {
            None
        };
        let mmap_idx = insns.len();
        insns.push(bpf_stmt(BPF_JMP_JA, 0)); // placeholder mmap -> check_prot_exec
        let mprotect_idx = insns.len();
        insns.push(bpf_stmt(BPF_JMP_JA, 0)); // placeholder mprotect -> check_prot_exec
        let prlimit64_idx = insns.len();
        insns.push(bpf_stmt(BPF_JMP_JA, 0)); // placeholder prlimit64 -> check_prlimit64

        let mut allow_patch_indices = Vec::with_capacity(arch::ALLOWED_SYSCALLS.len());
        for &nr in arch::ALLOWED_SYSCALLS {
            allow_patch_indices.push(insns.len());
            insns.push(bpf_jump(BPF_JMP_JEQ_K, nr, 0, 0));
        }

        // Default deny for unlisted/blocked syscalls (`execve`, `fork`, `socket`, `unlink`, etc.).
        let default_deny_idx = insns.len();
        insns.push(bpf_stmt(BPF_JMP_JA, 0));

        // Conditional handlers
        let check_clone_idx = insns.len();
        insns.push(bpf_stmt(BPF_LD_W_ABS, SECCOMP_DATA_ARG0_LO_OFFSET));
        let clone_jset_idx = insns.len();
        insns.push(bpf_jump(BPF_JMP_JSET_K, CLONE_THREAD, 0, 0));

        let check_openat_pair = allow_readonly_open.then(|| {
            let start = insns.len();
            insns.push(bpf_stmt(BPF_LD_W_ABS, SECCOMP_DATA_ARG2_LO_OFFSET));
            let jset = insns.len();
            insns.push(bpf_jump(BPF_JMP_JSET_K, OPEN_WRITE_MASK, 0, 0));
            (start, jset)
        });

        #[cfg(target_arch = "x86_64")]
        let check_open_pair = allow_readonly_open.then(|| {
            let start = insns.len();
            insns.push(bpf_stmt(BPF_LD_W_ABS, SECCOMP_DATA_ARG1_LO_OFFSET));
            let jset = insns.len();
            insns.push(bpf_jump(BPF_JMP_JSET_K, OPEN_WRITE_MASK, 0, 0));
            (start, jset)
        });
        #[cfg(not(target_arch = "x86_64"))]
        let check_open_pair: Option<(usize, usize)> = None;

        // Both `mmap` and `mprotect` pass protection flags in arg2; forbid `PROT_EXEC`.
        let check_prot_exec_idx = insns.len();
        insns.push(bpf_stmt(BPF_LD_W_ABS, SECCOMP_DATA_ARG2_LO_OFFSET));
        let prot_exec_jset_idx = insns.len();
        insns.push(bpf_jump(BPF_JMP_JSET_K, PROT_EXEC, 0, 0));

        // `prlimit64(pid [arg0], resource [arg1], new_limit [arg2], old_limit [arg3])`:
        // allow read-only self-queries (`pid == 0 && new_limit == NULL`), deny any modification
        // (`new_limit != NULL` or `pid != 0`) with `EPERM` so `RLIMIT_CORE=0` cannot be raised.
        let check_prlimit_idx = insns.len();
        insns.push(bpf_stmt(BPF_LD_W_ABS, SECCOMP_DATA_ARG0_LO_OFFSET));
        let prlim_pid_lo_jeq = insns.len();
        insns.push(bpf_jump(BPF_JMP_JEQ_K, 0, 0, 0));
        insns.push(bpf_stmt(BPF_LD_W_ABS, SECCOMP_DATA_ARG0_HI_OFFSET));
        let prlim_pid_hi_jeq = insns.len();
        insns.push(bpf_jump(BPF_JMP_JEQ_K, 0, 0, 0));
        insns.push(bpf_stmt(BPF_LD_W_ABS, SECCOMP_DATA_ARG2_LO_OFFSET));
        let prlim_new_lo_jeq = insns.len();
        insns.push(bpf_jump(BPF_JMP_JEQ_K, 0, 0, 0));
        insns.push(bpf_stmt(BPF_LD_W_ABS, SECCOMP_DATA_ARG2_HI_OFFSET));
        let prlim_new_hi_jeq = insns.len();
        insns.push(bpf_jump(BPF_JMP_JEQ_K, 0, 0, 0));

        // Shared return tails
        let ret_allow_idx = insns.len();
        insns.push(bpf_stmt(BPF_RET_K, SECCOMP_RET_ALLOW));
        let ret_enosys_idx = insns.len();
        insns.push(bpf_stmt(BPF_RET_K, SECCOMP_RET_ERRNO | ENOSYS));
        let ret_eperm_idx = insns.len();
        insns.push(bpf_stmt(BPF_RET_K, SECCOMP_RET_ERRNO | EPERM));

        // Patch conditional dispatch
        insns[clone3_idx] = bpf_jump(
            BPF_JMP_JEQ_K,
            arch::SYS_CLONE3,
            rel_jump(clone3_idx, ret_enosys_idx)?,
            0,
        );
        insns[clone_idx] = bpf_jump(
            BPF_JMP_JEQ_K,
            arch::SYS_CLONE,
            rel_jump(clone_idx, check_clone_idx)?,
            0,
        );
        if let (Some(idx), Some((openat_start, openat_jset))) = (openat_idx, check_openat_pair) {
            insns[idx] = bpf_jump(
                BPF_JMP_JEQ_K,
                arch::SYS_OPENAT,
                rel_jump(idx, openat_start)?,
                0,
            );
            insns[openat_jset] = bpf_jump(
                BPF_JMP_JSET_K,
                OPEN_WRITE_MASK,
                rel_jump(openat_jset, ret_eperm_idx)?,
                rel_jump(openat_jset, ret_allow_idx)?,
            );
        }
        if let (Some(idx), Some(open_nr), Some((open_start, open_jset))) =
            (open_idx, arch::SYS_OPEN, check_open_pair)
        {
            insns[idx] = bpf_jump(BPF_JMP_JEQ_K, open_nr, rel_jump(idx, open_start)?, 0);
            insns[open_jset] = bpf_jump(
                BPF_JMP_JSET_K,
                OPEN_WRITE_MASK,
                rel_jump(open_jset, ret_eperm_idx)?,
                rel_jump(open_jset, ret_allow_idx)?,
            );
        }
        insns[mmap_idx] = bpf_jump(
            BPF_JMP_JEQ_K,
            arch::SYS_MMAP,
            rel_jump(mmap_idx, check_prot_exec_idx)?,
            0,
        );
        insns[mprotect_idx] = bpf_jump(
            BPF_JMP_JEQ_K,
            arch::SYS_MPROTECT,
            rel_jump(mprotect_idx, check_prot_exec_idx)?,
            0,
        );
        insns[prlimit64_idx] = bpf_jump(
            BPF_JMP_JEQ_K,
            arch::SYS_PRLIMIT64_U32,
            rel_jump(prlimit64_idx, check_prlimit_idx)?,
            0,
        );

        for idx in allow_patch_indices {
            insns[idx].jt = rel_jump(idx, ret_allow_idx)?;
        }
        insns[default_deny_idx] = bpf_stmt(
            BPF_JMP_JA,
            rel_jump(default_deny_idx, ret_eperm_idx)? as u32,
        );
        insns[clone_jset_idx] = bpf_jump(
            BPF_JMP_JSET_K,
            CLONE_THREAD,
            rel_jump(clone_jset_idx, ret_allow_idx)?,
            rel_jump(clone_jset_idx, ret_eperm_idx)?,
        );
        insns[prot_exec_jset_idx] = bpf_jump(
            BPF_JMP_JSET_K,
            PROT_EXEC,
            rel_jump(prot_exec_jset_idx, ret_eperm_idx)?,
            rel_jump(prot_exec_jset_idx, ret_allow_idx)?,
        );
        insns[prlim_pid_lo_jeq] = bpf_jump(
            BPF_JMP_JEQ_K,
            0,
            0,
            rel_jump(prlim_pid_lo_jeq, ret_eperm_idx)?,
        );
        insns[prlim_pid_hi_jeq] = bpf_jump(
            BPF_JMP_JEQ_K,
            0,
            0,
            rel_jump(prlim_pid_hi_jeq, ret_eperm_idx)?,
        );
        insns[prlim_new_lo_jeq] = bpf_jump(
            BPF_JMP_JEQ_K,
            0,
            0,
            rel_jump(prlim_new_lo_jeq, ret_eperm_idx)?,
        );
        insns[prlim_new_hi_jeq] = bpf_jump(
            BPF_JMP_JEQ_K,
            0,
            rel_jump(prlim_new_hi_jeq, ret_allow_idx)?,
            rel_jump(prlim_new_hi_jeq, ret_eperm_idx)?,
        );

        Ok(insns)
    }

    fn check_seccomp_tsync_result(ret: usize) -> Result<(), String> {
        // Per `seccomp(2)`, `SECCOMP_FILTER_FLAG_TSYNC` returns 0 on success, `-errno` on error,
        // or the positive TID of a thread that could not be synchronized (leaving the filter
        // uninstalled on all threads).
        if ret == 0 {
            Ok(())
        } else {
            Err(format!(
                "seccomp(SECCOMP_SET_MODE_FILTER, TSYNC) failed to sync thread {ret}"
            ))
        }
    }

    fn apply_seccomp_filter(allow_readonly_open: bool) -> Result<(), String> {
        let filter = build_seccomp_program(allow_readonly_open)?;
        let len = u16::try_from(filter.len())
            .map_err(|_| "seccomp BPF filter length exceeds u16::MAX".to_string())?;
        let prog = SockFprog {
            len,
            filter: filter.as_ptr(),
        };
        let ret = syscall(
            arch::SYS_SECCOMP,
            [
                SECCOMP_SET_MODE_FILTER,
                SECCOMP_FILTER_FLAG_TSYNC,
                (&prog as *const SockFprog) as usize,
                0,
                0,
                0,
            ],
        )
        .map_err(|e| format!("seccomp(SECCOMP_SET_MODE_FILTER, TSYNC) failed: {e}"))?;
        check_seccomp_tsync_result(ret)
    }

    pub(super) fn apply_sandbox_inner(
        dir_fd: Option<FdGuard>,
        allow_readonly_open: bool,
    ) -> Result<(), String> {
        verify_single_threaded()?;
        set_core_dump_limit_zero()?;
        set_non_dumpable()?;
        set_no_new_privs()?;
        apply_landlock(dir_fd)?;
        apply_seccomp_filter(allow_readonly_open)?;
        Ok(())
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn eval_seccomp_bpf(prog: &[SockFilter], arch_val: u32, nr: u32, args: [u64; 6]) -> u32 {
            let mut pkt = [0u8; 64];
            pkt[0..4].copy_from_slice(&nr.to_le_bytes());
            pkt[4..8].copy_from_slice(&arch_val.to_le_bytes());
            for (i, arg) in args.iter().enumerate() {
                let off = 16 + i * 8;
                pkt[off..off + 8].copy_from_slice(&arg.to_le_bytes());
            }

            let mut acc: u32 = 0;
            let mut pc: usize = 0;
            while pc < prog.len() {
                let insn = prog[pc];
                match insn.code {
                    BPF_LD_W_ABS => {
                        let off = insn.k as usize;
                        acc = u32::from_le_bytes(pkt[off..off + 4].try_into().unwrap());
                        pc += 1;
                    }
                    BPF_JMP_JA => {
                        pc += 1 + insn.k as usize;
                    }
                    BPF_JMP_JEQ_K => {
                        let jump = if acc == insn.k { insn.jt } else { insn.jf };
                        pc += 1 + jump as usize;
                    }
                    BPF_JMP_JSET_K => {
                        let jump = if (acc & insn.k) != 0 {
                            insn.jt
                        } else {
                            insn.jf
                        };
                        pc += 1 + jump as usize;
                    }
                    BPF_RET_K => return insn.k,
                    other => panic!("unexpected BPF opcode {other:#x}"),
                }
            }
            panic!("BPF program fell off the end");
        }

        #[test]
        fn seccomp_program_enforces_exact_syscall_policy() {
            let prog = build_seccomp_program(true).expect("seccomp BPF program must build cleanly");
            assert!(
                prog.len() < 128,
                "unexpectedly large BPF program: {}",
                prog.len()
            );
            assert_eq!(
                eval_seccomp_bpf(&prog, 0x1234_5678, 0, [0; 6]),
                SECCOMP_RET_KILL_PROCESS
            );

            let eperm = SECCOMP_RET_ERRNO | EPERM;
            let enosys = SECCOMP_RET_ERRNO | ENOSYS;

            // Allowed core syscalls
            for &nr in arch::ALLOWED_SYSCALLS {
                assert_eq!(
                    eval_seccomp_bpf(&prog, arch::AUDIT_ARCH, nr, [0; 6]),
                    SECCOMP_RET_ALLOW,
                    "allowed syscall {nr} was denied"
                );
            }

            // clone3 -> ENOSYS (forces glibc fallback to clone), clone requires CLONE_THREAD
            assert_eq!(
                eval_seccomp_bpf(&prog, arch::AUDIT_ARCH, arch::SYS_CLONE3, [0; 6]),
                enosys
            );
            assert_eq!(
                eval_seccomp_bpf(
                    &prog,
                    arch::AUDIT_ARCH,
                    arch::SYS_CLONE,
                    [17, 0, 0, 0, 0, 0]
                ),
                eperm
            );
            assert_eq!(
                eval_seccomp_bpf(
                    &prog,
                    arch::AUDIT_ARCH,
                    arch::SYS_CLONE,
                    [CLONE_THREAD as u64 | 0x100, 0, 0, 0, 0, 0]
                ),
                SECCOMP_RET_ALLOW
            );

            // openat read-only vs writable flags
            assert_eq!(
                eval_seccomp_bpf(
                    &prog,
                    arch::AUDIT_ARCH,
                    arch::SYS_OPENAT,
                    [0, 0, 0, 0, 0, 0]
                ),
                SECCOMP_RET_ALLOW
            );
            assert_eq!(
                eval_seccomp_bpf(
                    &prog,
                    arch::AUDIT_ARCH,
                    arch::SYS_OPENAT,
                    [0, 0, O_PATH as u64, 0, 0, 0]
                ),
                SECCOMP_RET_ALLOW
            );
            for bad_flag in [1u64, 2, 3, 0o100, 0o1000, 0o2000, 0o101] {
                assert_eq!(
                    eval_seccomp_bpf(
                        &prog,
                        arch::AUDIT_ARCH,
                        arch::SYS_OPENAT,
                        [0, 0, bad_flag, 0, 0, 0]
                    ),
                    eperm,
                    "writable openat flag {bad_flag:#o} must be denied"
                );
            }

            #[cfg(target_arch = "x86_64")]
            let denied: &[u32] = &[
                18,  // pwrite64
                41,  // socket
                42,  // connect
                43,  // accept
                44,  // sendto
                49,  // bind
                50,  // listen
                57,  // fork
                58,  // vfork
                59,  // execve
                76,  // truncate
                77,  // ftruncate
                82,  // rename
                83,  // mkdir
                84,  // rmdir
                86,  // link
                87,  // unlink
                88,  // symlink
                90,  // chmod
                92,  // chown
                258, // mkdirat
                260, // fchownat
                263, // unlinkat
                264, // renameat
                265, // linkat
                266, // symlinkat
                268, // fchmodat
                288, // accept4
                316, // renameat2
                322, // execveat
            ];
            #[cfg(target_arch = "aarch64")]
            let denied: &[u32] = &[
                34,  // mkdirat
                35,  // unlinkat
                36,  // symlinkat
                37,  // linkat
                38,  // renameat
                45,  // truncate
                46,  // ftruncate
                53,  // fchmodat
                54,  // fchownat
                68,  // pwrite64
                198, // socket
                200, // bind
                201, // listen
                202, // accept
                203, // connect
                206, // sendto
                221, // execve
                242, // accept4
                276, // renameat2
                281, // execveat
            ];
            // mmap / mprotect allow non-exec RW and deny PROT_EXEC
            for nr in [arch::SYS_MMAP, arch::SYS_MPROTECT] {
                for ok_prot in [0u64, 0x1, 0x2, 0x3] {
                    assert_eq!(
                        eval_seccomp_bpf(&prog, arch::AUDIT_ARCH, nr, [0, 4096, ok_prot, 0, 0, 0]),
                        SECCOMP_RET_ALLOW,
                        "non-exec prot {ok_prot:#x} on syscall {nr} must be allowed"
                    );
                }
                for bad_prot in [0x4u64, 0x5, 0x6, 0x7] {
                    assert_eq!(
                        eval_seccomp_bpf(&prog, arch::AUDIT_ARCH, nr, [0, 4096, bad_prot, 0, 0, 0]),
                        eperm,
                        "PROT_EXEC ({bad_prot:#x}) on syscall {nr} must be denied with EPERM"
                    );
                }
            }

            for &nr in denied {
                assert_eq!(
                    eval_seccomp_bpf(&prog, arch::AUDIT_ARCH, nr, [0; 6]),
                    eperm,
                    "dangerous syscall {nr} must be denied with EPERM"
                );
            }
        }

        #[test]
        fn parse_proc_status_threads_enforces_exact_single_thread() {
            assert_eq!(
                parse_proc_status_threads("Name:\tsieve\nThreads:\t1\n").unwrap(),
                1
            );
            assert_eq!(
                parse_proc_status_threads("Name:\tsieve\nThreads:\t4\n").unwrap(),
                4
            );
            assert!(parse_proc_status_threads("Name:\tsieve\n").is_err());
        }

        #[test]
        fn check_seccomp_tsync_result_requires_strict_zero() {
            assert!(check_seccomp_tsync_result(0).is_ok());
            for tid in [1234usize, 4242usize] {
                let err = check_seccomp_tsync_result(tid)
                    .expect_err("positive TSYNC TID return must be rejected");
                assert!(
                    err.contains(&tid.to_string()),
                    "expected TID {tid} in error, got: {err}"
                );
            }
        }

        #[test]
        fn wait_for_single_thread_polls_until_settled_or_fails_closed() {
            let mut immediate_calls = 0usize;
            wait_for_single_thread(Duration::from_millis(50), || {
                immediate_calls += 1;
                Ok(1)
            })
            .expect("single thread should succeed immediately");
            assert_eq!(immediate_calls, 1);

            let samples = [3u32, 2, 1];
            let mut idx = 0usize;
            wait_for_single_thread(Duration::from_millis(200), || {
                let val = samples[idx];
                idx += 1;
                Ok(val)
            })
            .expect("transient extra threads should settle");
            assert_eq!(idx, 3);

            let mut stuck_calls = 0usize;
            let err = wait_for_single_thread(Duration::from_millis(25), || {
                stuck_calls += 1;
                Ok(if stuck_calls == 1 { 4 } else { 2 })
            })
            .expect_err("persistent extra threads must fail closed");
            assert!(stuck_calls >= 2, "expected polling retry before failing");
            assert!(
                err.contains("2 active threads"),
                "expected exact last thread count (2), got: {err}"
            );

            let read_err = wait_for_single_thread(Duration::from_millis(25), || {
                Err("proc read failed".to_string())
            })
            .expect_err("read error must propagate");
            assert_eq!(read_err, "proc read failed");
        }

        #[test]
        fn pin_sandbox_dir_rejects_trailing_slash_and_intermediate_symlinks() {
            use std::os::unix::fs::symlink;

            let base = std::env::temp_dir().join(format!(
                "flk-sandbox-pin-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_nanos()
            ));
            let real_dir = base.join("real");
            let real_sub = real_dir.join("subdir");
            let reg_file = base.join("regular");
            let link_dir = base.join("link");
            let dangling_link = base.join("dangling");
            std::fs::create_dir_all(&real_sub).unwrap();
            std::fs::write(&reg_file, b"x").unwrap();
            symlink(&real_dir, &link_dir).unwrap();
            symlink(base.join("missing_target"), &dangling_link).unwrap();

            let real_str = real_dir.to_str().unwrap();
            let link_str = link_dir.to_str().unwrap();
            let dangling_str = dangling_link.to_str().unwrap();
            let file_str = reg_file.to_str().unwrap();

            for ok_path in [
                real_str.to_string(),
                format!("{real_str}/"),
                format!("{real_str}///"),
                format!("{real_str}/./"),
                "/".to_string(),
                ".".to_string(),
            ] {
                pin_sandbox_dir_inner(&ok_path)
                    .unwrap_or_else(|e| panic!("expected {ok_path:?} to succeed, got: {e}"));
            }

            for bad_sym in [
                link_str.to_string(),
                format!("{link_str}/"),
                format!("{link_str}///"),
                format!("{link_str}/subdir"),
                format!("{link_str}/subdir/"),
                format!("{dangling_str}/"),
            ] {
                let err = pin_sandbox_dir_inner(&bad_sym)
                    .err()
                    .unwrap_or_else(|| panic!("expected symlink path {bad_sym:?} to be rejected"));
                assert!(
                    err.contains("symlink"),
                    "expected symlink error for {bad_sym:?}, got: {err}"
                );
            }

            for bad_file in [file_str.to_string(), format!("{file_str}/")] {
                let err = pin_sandbox_dir_inner(&bad_file)
                    .err()
                    .unwrap_or_else(|| panic!("expected file path {bad_file:?} to be rejected"));
                assert!(
                    err.contains("not a directory") && !err.contains("symlink"),
                    "expected non-directory error for {bad_file:?}, got: {err}"
                );
            }

            let parent_err = pin_sandbox_dir_inner(&format!("{real_str}/.."))
                .expect_err("parent traversal must be rejected");
            assert!(
                parent_err.contains(".."),
                "expected parent traversal error, got: {parent_err}"
            );

            for bad_empty in ["", "   ", "/tmp/a\0b"] {
                assert!(
                    pin_sandbox_dir_inner(bad_empty).is_err(),
                    "expected {bad_empty:?} to be rejected"
                );
            }

            let _ = std::fs::remove_dir_all(&base);
        }

        #[test]
        fn apply_sandbox_fails_closed_when_multithreaded_and_pin_rejects_symlink() {
            use std::os::unix::fs::symlink;
            use std::sync::{Arc, Barrier};

            let base = std::env::temp_dir().join(format!(
                "flk-sandbox-unit-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_nanos()
            ));
            let real_dir = base.join("real");
            let link_dir = base.join("link");
            std::fs::create_dir_all(&real_dir).unwrap();
            symlink(&real_dir, &link_dir).unwrap();

            // Symlinked --sandbox-dir must be rejected atomically without canonicalize().
            let sym_err = pin_sandbox_dir_inner(link_dir.to_str().unwrap())
                .expect_err("symlinked sandbox dir must be rejected");
            assert!(
                sym_err.contains("symlink"),
                "expected symlink error, got: {sym_err}"
            );

            // Multi-threaded process must fail closed before touching Landlock/seccomp.
            let pinned = pin_sandbox_dir_inner(real_dir.to_str().unwrap())
                .expect("real sandbox dir must pin cleanly");
            let b1 = Arc::new(Barrier::new(2));
            let b2 = Arc::new(Barrier::new(2));
            let t_b1 = Arc::clone(&b1);
            let t_b2 = Arc::clone(&b2);
            let handle = std::thread::spawn(move || {
                t_b1.wait();
                t_b2.wait();
            });
            b1.wait();
            let mt_err = apply_sandbox_inner(Some(pinned), true)
                .expect_err("apply_sandbox must refuse when >1 thread is active");
            assert!(
                mt_err.contains("single-threaded") || mt_err.contains("active threads"),
                "unexpected multithreaded error: {mt_err}"
            );
            b2.wait();
            handle.join().unwrap();

            let _ = std::fs::remove_dir_all(&base);
        }

        #[test]
        fn issue391_prlimit64_bpf_filter_strict_zero_open_and_getrusage_rss() {
            let eperm = SECCOMP_RET_ERRNO | EPERM;

            // 1. Both `--sandbox-dir` and `--sandbox-strict` filters allow read-only self
            //    `prlimit64(0, res, NULL, old_limit)` and block any `new_limit != NULL` or `pid != 0`.
            for allow_open in [true, false] {
                let prog = build_seccomp_program(allow_open).expect("build seccomp");
                assert_eq!(
                    eval_seccomp_bpf(
                        &prog,
                        arch::AUDIT_ARCH,
                        arch::SYS_PRLIMIT64_U32,
                        [0, RLIMIT_CORE as u64, 0, 0x7fff_1000, 0, 0]
                    ),
                    SECCOMP_RET_ALLOW,
                    "read-only self prlimit64 must be allowed"
                );
                // Non-null `new_limit` in low 32 bits or high 32 bits must return EPERM!
                for bad_new_lim in [1u64, 0x7fff_0000, 1u64 << 32, 0x0001_0000_0000_0000] {
                    assert_eq!(
                        eval_seccomp_bpf(
                            &prog,
                            arch::AUDIT_ARCH,
                            arch::SYS_PRLIMIT64_U32,
                            [0, RLIMIT_CORE as u64, bad_new_lim, 0, 0, 0]
                        ),
                        eperm,
                        "prlimit64 with new_limit={bad_new_lim:#x} must return EPERM"
                    );
                }
                // Non-zero `pid` in low 32 bits or high 32 bits must return EPERM!
                for bad_pid in [1u64, 1234, 1u64 << 32] {
                    assert_eq!(
                        eval_seccomp_bpf(
                            &prog,
                            arch::AUDIT_ARCH,
                            arch::SYS_PRLIMIT64_U32,
                            [bad_pid, RLIMIT_CORE as u64, 0, 0x7fff_1000, 0, 0]
                        ),
                        eperm,
                        "prlimit64 with pid={bad_pid:#x} must return EPERM"
                    );
                }
                // `getrusage` must remain allowed in both sandbox modes for peak RSS accounting.
                assert_eq!(
                    eval_seccomp_bpf(
                        &prog,
                        arch::AUDIT_ARCH,
                        arch::SYS_GETRUSAGE as u32,
                        [RUSAGE_SELF as u64, 0, 0, 0, 0, 0]
                    ),
                    SECCOMP_RET_ALLOW,
                    "getrusage must be allowed"
                );
            }

            // 2. `--sandbox-strict` (`allow_readonly_open = false`) blocks ALL `open` / `openat`,
            //    even with `O_RDONLY` / `O_PATH`!
            let strict_prog = build_seccomp_program(false).expect("build strict seccomp");
            assert_eq!(
                eval_seccomp_bpf(&strict_prog, arch::AUDIT_ARCH, arch::SYS_OPENAT, [0; 6]),
                eperm,
                "strict sandbox must deny even O_RDONLY openat"
            );
            if let Some(open_nr) = arch::SYS_OPEN {
                assert_eq!(
                    eval_seccomp_bpf(&strict_prog, arch::AUDIT_ARCH, open_nr, [0; 6]),
                    eperm,
                    "strict sandbox must deny even O_RDONLY open"
                );
            }

            // 3. `peak_rss_kib_getrusage_inner()` returns a positive KiB value on Linux.
            let rss_kib = peak_rss_kib_getrusage_inner().expect("getrusage must succeed on Linux");
            assert!(rss_kib > 0, "expected positive ru_maxrss, got {rss_kib}");
        }
    }
}
