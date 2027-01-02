//! Input provenance re-hashing and confined `.olean`/`.kproof` verification.
use super::*;

#[cfg(feature = "native-io")]
fn stream_verify_file_hash(
    mut file: File,
    expected_bytes: u64,
    expected_sha256: &str,
    module: &str,
    ext: &str,
    max_file_bytes: u64,
    buf: &mut [u8],
) -> Result<(), KernelError> {
    let meta = file.metadata().map_err(|e| {
        KernelError::new(
            "SNAPSHOT_INPUT_MISSING",
            format!("failed stat on {module}.{ext}: {e}"),
        )
    })?;
    if !meta.is_file() {
        return Err(KernelError::new(
            "SNAPSHOT_INPUT_MISSING",
            format!("snapshot input {module} ({ext}) is not a regular file"),
        ));
    }
    let file_len = meta.len();
    if file_len > max_file_bytes {
        return Err(KernelError::new(
            "SNAPSHOT_INPUT_DRIFT",
            format!("snapshot input {module} ({ext}) exceeds size limit"),
        ));
    }
    if file_len != expected_bytes {
        return Err(KernelError::new(
            "SNAPSHOT_INPUT_DRIFT",
            format!(
                "snapshot input {module} ({ext}) size mismatch (expected {expected_bytes} bytes)"
            ),
        ));
    }
    let mut hasher = Sha256::new();
    let mut total: u64 = 0;
    loop {
        match file.read(buf) {
            Ok(0) => break,
            Ok(n) => {
                total = total.saturating_add(n as u64);
                if total > expected_bytes {
                    return Err(KernelError::new(
                        "SNAPSHOT_INPUT_DRIFT",
                        format!(
                            "snapshot input {module} ({ext}) grew during verification (> {expected_bytes} bytes)"
                        ),
                    ));
                }
                hasher.update(&buf[..n]);
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => {
                return Err(KernelError::new(
                    "SNAPSHOT_INPUT_MISSING",
                    format!("failed reading snapshot input {module} ({ext}): {e}"),
                ));
            }
        }
    }
    if total != expected_bytes {
        return Err(KernelError::new(
            "SNAPSHOT_INPUT_DRIFT",
            format!(
                "snapshot input {module} ({ext}) size mismatch (expected {expected_bytes} bytes)"
            ),
        ));
    }
    let actual_sha = digest_to_hex(&hasher.finalize());
    if actual_sha != expected_sha256 {
        return Err(KernelError::new(
            "SNAPSHOT_INPUT_DRIFT",
            format!("snapshot input {module} ({ext}) SHA-256 digest mismatch"),
        ));
    }
    Ok(())
}

#[cfg(all(feature = "native-io", windows))]
fn windows_prefixes_equal(a: std::path::Prefix<'_>, b: std::path::Prefix<'_>) -> bool {
    use std::path::Prefix;
    match (a, b) {
        (
            Prefix::Disk(d1) | Prefix::VerbatimDisk(d1),
            Prefix::Disk(d2) | Prefix::VerbatimDisk(d2),
        ) => d1.eq_ignore_ascii_case(&d2),
        (
            Prefix::UNC(s1, sh1) | Prefix::VerbatimUNC(s1, sh1),
            Prefix::UNC(s2, sh2) | Prefix::VerbatimUNC(s2, sh2),
        ) => {
            s1.to_string_lossy()
                .eq_ignore_ascii_case(&s2.to_string_lossy())
                && sh1
                    .to_string_lossy()
                    .eq_ignore_ascii_case(&sh2.to_string_lossy())
        }
        _ => a == b,
    }
}

#[cfg(feature = "native-io")]
fn canonical_path_within_root(canon_path: &Path, canon_root: &Path) -> bool {
    #[cfg(windows)]
    {
        let mut p_it = canon_path.components();
        let mut r_it = canon_root.components();
        for r_comp in r_it.by_ref() {
            let Some(p_comp) = p_it.next() else {
                return false;
            };
            let matched = match (p_comp, r_comp) {
                (Component::Prefix(p1), Component::Prefix(p2)) => {
                    windows_prefixes_equal(p1.kind(), p2.kind())
                }
                _ => p_comp == r_comp,
            };
            if !matched {
                return false;
            }
        }
        p_it.next().is_some()
    }
    #[cfg(not(windows))]
    {
        canon_path.starts_with(canon_root) && canon_path != canon_root
    }
}

#[cfg(feature = "native-io")]
fn open_confined_kproof_provenance(
    raw: &str,
    canonical_roots: &[PathBuf],
) -> Result<File, KernelError> {
    let unconfined = || {
        KernelError::new(
            "SNAPSHOT_INPUT_UNCONFINED",
            "snapshot .kproof provenance input is missing or outside allowed --kproof-root",
        )
    };
    if canonical_roots.is_empty() || raw.is_empty() || raw.as_bytes().contains(&0) {
        return Err(unconfined());
    }
    let req_path = Path::new(raw);
    let mut has_prefix_or_root = false;
    for comp in req_path.components() {
        match comp {
            Component::ParentDir => return Err(unconfined()),
            Component::Prefix(_) | Component::RootDir => has_prefix_or_root = true,
            Component::CurDir | Component::Normal(_) => {}
        }
    }
    let in_any_root = |resolved: &Path| {
        canonical_roots
            .iter()
            .any(|root| canonical_path_within_root(resolved, root))
    };
    if req_path.is_absolute() {
        let (_resolved, file, _meta) =
            open_regular_file_within_roots(req_path, in_any_root, "SNAPSHOT_INPUT_UNCONFINED")
                .map_err(|_| unconfined())?;
        return Ok(file);
    }
    if has_prefix_or_root {
        return Err(unconfined());
    }
    for root in canonical_roots {
        let candidate = root.join(req_path);
        if let Ok((_resolved, file, _meta)) = open_regular_file_within_roots(
            &candidate,
            |resolved| canonical_path_within_root(resolved, root),
            "SNAPSHOT_INPUT_UNCONFINED",
        ) {
            return Ok(file);
        }
    }
    Err(unconfined())
}

/// Re-hash every `.olean` / `.olean.private` / `.olean.server` file recorded in snapshot
/// provenance against the active `OleanSearchPath`. Any `.kproof` provenance record fails
/// closed because no trusted `--kproof-root` confinement directory was supplied (use
/// `verify_snapshot_inputs_with_roots` to verify snapshots containing `.kproof` provenance).
#[cfg(feature = "native-io")]
pub fn verify_snapshot_inputs(
    provenance: &[SnapshotInputProvenance],
    search: &OleanSearchPath,
    threads: usize,
) -> Result<usize, KernelError> {
    verify_snapshot_inputs_with_roots(provenance, search, &[], threads)
}

/// Re-hash every `.olean` / `.olean.private` / `.olean.server` / `.kproof` file recorded in
/// snapshot provenance against the active `OleanSearchPath` and explicit trusted `kproof_roots`
/// using a shared `ResolveCache` and bounded 64 KiB streaming SHA-256 buffers, failing closed on
/// empty provenance, unconfined `.kproof` paths, mismatched `(kind, ext)` tags, missing files,
/// or digest/size drift.
#[cfg(feature = "native-io")]
pub fn verify_snapshot_inputs_with_roots(
    provenance: &[SnapshotInputProvenance],
    search: &OleanSearchPath,
    kproof_roots: &[PathBuf],
    threads: usize,
) -> Result<usize, KernelError> {
    if provenance.is_empty() {
        return Err(KernelError::new(
            "SNAPSHOT_PROVENANCE_EMPTY",
            "snapshot contains no input provenance records to verify",
        ));
    }

    let mut canonical_kproof_roots = Vec::with_capacity(kproof_roots.len());
    for root in kproof_roots {
        let canon = fs::canonicalize(root).map_err(|e| {
            KernelError::new(
                "SNAPSHOT_INPUT_UNCONFINED",
                format!("invalid --kproof-root {}: {e}", root.display()),
            )
        })?;
        if !canon.is_dir() {
            return Err(KernelError::new(
                "SNAPSHOT_INPUT_UNCONFINED",
                format!("--kproof-root is not a directory: {}", root.display()),
            ));
        }
        canonical_kproof_roots.push(canon);
    }

    let resolve_cache = ResolveCache::new(search);
    let check_one = |p: &SnapshotInputProvenance, buf: &mut [u8]| -> Result<(), KernelError> {
        match (p.kind.as_str(), p.ext.as_str()) {
            ("kproof", "kproof") => {
                let file = open_confined_kproof_provenance(&p.module, &canonical_kproof_roots)?;
                stream_verify_file_hash(
                    file,
                    p.bytes,
                    &p.sha256,
                    "<kproof>",
                    "kproof",
                    DEFAULT_MAX_KPROOF_FILE_BYTES,
                    buf,
                )
            }
            ("olean", "olean") => {
                let (_root, _public_path, pub_file, _pub_len) =
                    resolve_cache.resolve_and_open(&p.module).map_err(|e| {
                        KernelError::new(
                            "SNAPSHOT_INPUT_MISSING",
                            format!(
                                "snapshot input module {} ({}) not found on search path: {e}",
                                p.module, p.ext
                            ),
                        )
                    })?;
                stream_verify_file_hash(
                    pub_file,
                    p.bytes,
                    &p.sha256,
                    &p.module,
                    &p.ext,
                    DEFAULT_MAX_OLEAN_FILE_BYTES,
                    buf,
                )
            }
            ("olean_private", "olean.private") | ("olean_server", "olean.server") => {
                let (_root, public_path, pub_file, _pub_len) =
                    resolve_cache.resolve_and_open(&p.module).map_err(|e| {
                        KernelError::new(
                            "SNAPSHOT_INPUT_MISSING",
                            format!(
                                "snapshot input module {} ({}) not found on search path: {e}",
                                p.module, p.ext
                            ),
                        )
                    })?;
                drop(pub_file);
                let Some((file, _)) = open_sibling(&public_path, &p.ext).map_err(|e| {
                    KernelError::new(
                        "SNAPSHOT_INPUT_MISSING",
                        format!("failed opening {} for {}: {e}", p.ext, p.module),
                    )
                })?
                else {
                    return Err(KernelError::new(
                        "SNAPSHOT_INPUT_MISSING",
                        format!(
                            "snapshot input sidecar {}.{} missing on disk",
                            p.module, p.ext
                        ),
                    ));
                };
                stream_verify_file_hash(
                    file,
                    p.bytes,
                    &p.sha256,
                    &p.module,
                    &p.ext,
                    DEFAULT_MAX_OLEAN_FILE_BYTES,
                    buf,
                )
            }
            (kind, ext) => Err(KernelError::new(
                "SNAPSHOT_INPUT_DRIFT",
                format!("unsupported snapshot provenance ({kind:?}, {ext:?})"),
            )),
        }
    };

    let eff = threads.clamp(1, 64).min(provenance.len());
    if eff <= 1 {
        let mut buf = vec![0u8; 64 * 1024];
        for p in provenance {
            check_one(p, &mut buf)?;
        }
        return Ok(provenance.len());
    }

    let next = AtomicUsize::new(0);
    let first_err: Mutex<Option<(usize, KernelError)>> = Mutex::new(None);
    let worker_panicked = std::thread::scope(|scope| {
        let mut joins = Vec::with_capacity(eff);
        for _ in 0..eff {
            let next = &next;
            let first_err = &first_err;
            let check_one = &check_one;
            joins.push(scope.spawn(move || {
                let mut buf = vec![0u8; 64 * 1024];
                loop {
                    let idx = next.fetch_add(1, Ordering::Relaxed);
                    if idx >= provenance.len() {
                        break;
                    }
                    if first_err
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .is_some()
                    {
                        break;
                    }
                    if let Err(err) = check_one(&provenance[idx], &mut buf) {
                        let mut guard = first_err.lock().unwrap_or_else(|e| e.into_inner());
                        if guard.as_ref().is_none_or(|(prev, _)| idx < *prev) {
                            *guard = Some((idx, err));
                        }
                        break;
                    }
                }
            }));
        }
        let mut panicked = false;
        for j in joins {
            if j.join().is_err() {
                panicked = true;
            }
        }
        panicked
    });
    if let Some((_, err)) = first_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
        return Err(err);
    }
    if worker_panicked {
        return Err(KernelError::new(
            "SNAPSHOT_IO",
            "snapshot provenance verification worker panicked",
        ));
    }
    Ok(provenance.len())
}
