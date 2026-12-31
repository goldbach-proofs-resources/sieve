//! Lean 4 Lake project & toolchain auto-discovery for `sieve lake` / `lean4checker`-compatible CLI UX.

use std::collections::HashSet;
use std::env;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Component, Path, PathBuf};

const MAX_TOOLCHAIN_FILE_BYTES: u64 = 64 * 1024;

/// Resolved Lake project search paths, toolchain library directory, and target modules.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ResolvedLakeProject {
    pub(crate) project_root: PathBuf,
    pub(crate) search_paths: Vec<String>,
    pub(crate) modules: Vec<String>,
    pub(crate) toolchain_dir: Option<PathBuf>,
}

/// Convert a Lean 4 `lean-toolchain` specification (e.g. `leanprover/lean4:v4.38.0-rc1` or
/// shorthand `v4.38.0-rc1`) into Elan's on-disk toolchain directory name
/// (`leanprover--lean4---v4.38.0-rc1`), rejecting path traversal or invalid path components.
pub(crate) fn elan_toolchain_dir_name(spec: &str) -> Option<String> {
    let trimmed = spec.trim();
    if trimmed.is_empty()
        || trimmed.contains('\0')
        || trimmed.contains('\\')
        || trimmed.contains("..")
    {
        return None;
    }
    // Preserve exact Elan normalization: `/` -> `--`, `:` -> `---`.
    // Shorthand specs without `/` or `:` (e.g. `v4.38.0-rc1`) default to `leanprover/lean4`.
    let dir_name = if !trimmed.contains('/') && !trimmed.contains(':') {
        format!("leanprover--lean4---{trimmed}")
    } else {
        trimmed.replace('/', "--").replace(':', "---")
    };
    if dir_name.is_empty() || dir_name.contains('/') || dir_name.contains('\\') {
        return None;
    }
    let mut comps = Path::new(&dir_name).components();
    match (comps.next(), comps.next()) {
        (Some(Component::Normal(_)), None) => Some(dir_name),
        _ => None,
    }
}

fn read_bounded_utf8(path: &Path, max_bytes: u64) -> Option<String> {
    let file = File::open(path).ok()?;
    let mut buf = Vec::new();
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut buf)
        .ok()?;
    if (buf.len() as u64) > max_bytes {
        return None;
    }
    String::from_utf8(buf).ok()
}

/// Walk upward from `start` (bounded to 64 ancestors) to locate a Lake project root
/// containing `lakefile.toml`, `lakefile.lean`, or a `.lake` directory.
pub(crate) fn find_lake_project_root(start: &Path) -> PathBuf {
    let mut cur = start;
    for _ in 0..64 {
        if cur.join("lakefile.toml").is_file()
            || cur.join("lakefile.lean").is_file()
            || cur.join(".lake").is_dir()
        {
            return cur.to_path_buf();
        }
        let Some(parent) = cur.parent() else {
            break;
        };
        if parent == cur {
            break;
        }
        cur = parent;
    }
    start.to_path_buf()
}

fn read_first_non_empty_line(path: &Path) -> Option<String> {
    let text = read_bounded_utf8(path, MAX_TOOLCHAIN_FILE_BYTES)?;
    for line in text.lines() {
        let trimmed = line.trim();
        if !trimmed.is_empty() && !trimmed.starts_with('#') {
            return Some(trimmed.to_string());
        }
    }
    None
}

fn find_lean_toolchain_spec(project_root: &Path) -> Option<String> {
    let mut cur = project_root;
    for _ in 0..64 {
        let tc = cur.join("lean-toolchain");
        if tc.is_file() {
            if let Some(spec) = read_first_non_empty_line(&tc) {
                return Some(spec);
            }
        }
        let Some(parent) = cur.parent() else {
            break;
        };
        if parent == cur {
            break;
        }
        cur = parent;
    }
    None
}

fn elan_home_dir() -> Option<PathBuf> {
    if let Some(val) = env::var_os("ELAN_HOME") {
        if !val.is_empty() {
            return Some(PathBuf::from(val));
        }
    }
    if let Some(home) = env::var_os("HOME").or_else(|| env::var_os("USERPROFILE")) {
        if !home.is_empty() {
            return Some(PathBuf::from(home).join(".elan"));
        }
    }
    None
}

fn parse_elan_default_toolchain(settings_toml: &str) -> Option<String> {
    for line in settings_toml.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("default_toolchain") {
            let rest = rest.trim_start();
            if let Some(rhs) = rest.strip_prefix('=') {
                let val = rhs.trim().trim_matches('"').trim_matches('\'');
                if !val.is_empty() {
                    return Some(val.to_string());
                }
            }
        }
    }
    None
}

/// Discover the Lean 4 toolchain `lib/lean` directory for `project_root`.
///
/// Lookup order:
/// 1. `lean_sysroot/lib/lean` (production passes `$LEAN_SYSROOT`)
/// 2. `<project_root>/lean-toolchain` (or ancestor) mapped into `$ELAN_HOME/toolchains/<name>/lib/lean`
/// 3. `$ELAN_HOME/settings.toml` `default_toolchain` mapped into `$ELAN_HOME/toolchains/<name>/lib/lean`
pub(crate) fn discover_toolchain_lib_dir_with_env(
    project_root: &Path,
    elan_home: Option<&Path>,
    lean_sysroot: Option<&std::ffi::OsStr>,
) -> Option<PathBuf> {
    if let Some(sysroot) = lean_sysroot {
        if !sysroot.is_empty() {
            let lib = PathBuf::from(sysroot).join("lib").join("lean");
            if lib.is_dir() {
                return Some(fs::canonicalize(&lib).unwrap_or(lib));
            }
        }
    }
    let elan = elan_home?;
    if let Some(spec) = find_lean_toolchain_spec(project_root) {
        if let Some(dir_name) = elan_toolchain_dir_name(&spec) {
            let candidate = elan
                .join("toolchains")
                .join(dir_name)
                .join("lib")
                .join("lean");
            if candidate.is_dir() {
                return Some(fs::canonicalize(&candidate).unwrap_or(candidate));
            }
        }
    }
    let settings = elan.join("settings.toml");
    if let Some(content) = read_bounded_utf8(&settings, MAX_TOOLCHAIN_FILE_BYTES) {
        if let Some(spec) = parse_elan_default_toolchain(&content) {
            if let Some(dir_name) = elan_toolchain_dir_name(&spec) {
                let candidate = elan
                    .join("toolchains")
                    .join(dir_name)
                    .join("lib")
                    .join("lean");
                if candidate.is_dir() {
                    return Some(fs::canonicalize(&candidate).unwrap_or(candidate));
                }
            }
        }
    }
    None
}

/// Iteratively discover all top-level Lean module names from `*.olean` files under `root`.
/// Skips `.olean.server`, `.olean.private`, `.ilean`, symlinks, and hidden directories.
pub(crate) fn discover_olean_modules_in_dir(root: &Path) -> Vec<String> {
    let mut modules = Vec::new();
    let mut stack: Vec<(PathBuf, Vec<String>)> = vec![(root.to_path_buf(), Vec::new())];
    while let Some((dir, prefix)) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        let mut children: Vec<PathBuf> = entries
            .filter_map(|e| e.ok().map(|ent| ent.path()))
            .collect();
        children.sort();
        for path in children {
            let Ok(meta) = fs::symlink_metadata(&path) else {
                continue;
            };
            if meta.file_type().is_symlink() {
                continue;
            }
            let Some(file_name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if file_name.starts_with('.') {
                continue;
            }
            if meta.is_dir() {
                if prefix.len() < 64 {
                    let mut next_prefix = prefix.clone();
                    next_prefix.push(file_name.to_string());
                    stack.push((path, next_prefix));
                }
            } else if meta.is_file() {
                if let Some(stem) = file_name.strip_suffix(".olean") {
                    if !stem.is_empty() && !stem.contains('.') {
                        let mut parts = prefix.clone();
                        parts.push(stem.to_string());
                        modules.push(parts.join("."));
                    }
                }
            }
        }
    }
    modules.sort();
    modules.dedup();
    modules
}

fn push_unique_dir(out: &mut Vec<String>, seen: &mut HashSet<PathBuf>, dir: PathBuf) {
    if dir.is_dir() && seen.insert(dir.clone()) {
        out.push(dir.to_string_lossy().into_owned());
    }
}

/// Resolve a Lake project's `.olean` search paths, toolchain `lib/lean`, and target modules.
pub(crate) fn resolve_lake_project(
    project_dir: Option<&str>,
    explicit_modules: &[String],
    cli_lean_paths: &[String],
) -> Result<ResolvedLakeProject, String> {
    let sysroot = env::var_os("LEAN_SYSROOT");
    resolve_lake_project_with_env(
        project_dir,
        explicit_modules,
        cli_lean_paths,
        elan_home_dir().as_deref(),
        sysroot.as_deref(),
    )
}

pub(crate) fn resolve_lake_project_with_env(
    project_dir: Option<&str>,
    explicit_modules: &[String],
    cli_lean_paths: &[String],
    elan_home: Option<&Path>,
    lean_sysroot: Option<&std::ffi::OsStr>,
) -> Result<ResolvedLakeProject, String> {
    let raw_start = match project_dir {
        Some(dir) => PathBuf::from(dir),
        None => env::current_dir()
            .map_err(|e| format!("failed to determine current directory for lake mode: {e}"))?,
    };
    let abs_start = if raw_start.is_relative() {
        env::current_dir()
            .map_err(|e| format!("failed to resolve relative --project-dir: {e}"))?
            .join(&raw_start)
    } else {
        raw_start
    };
    if !abs_start.is_dir() {
        return Err(format!(
            "lake project directory does not exist or is not a directory: {}",
            abs_start.display()
        ));
    }
    let start = fs::canonicalize(&abs_start).unwrap_or(abs_start);
    let project_root = find_lake_project_root(&start);

    let mut search_paths: Vec<String> = Vec::new();
    let mut seen: HashSet<PathBuf> = HashSet::new();

    // 1. Project's own Lake build outputs (Lean 4.11+ `.lake/build/lib/lean`, legacy `.lake/build/lib`,
    //    and pre-`.lake` `build/lib/lean` / `build/lib`).
    let own_lib_candidates = [
        project_root
            .join(".lake")
            .join("build")
            .join("lib")
            .join("lean"),
        project_root.join(".lake").join("build").join("lib"),
        project_root.join("build").join("lib").join("lean"),
        project_root.join("build").join("lib"),
    ];
    let mut primary_own_lib: Option<PathBuf> = None;
    for cand in own_lib_candidates {
        if cand.is_dir() {
            if primary_own_lib.is_none() {
                primary_own_lib = Some(cand.clone());
            }
            push_unique_dir(&mut search_paths, &mut seen, cand);
        }
    }

    // 2. Lake dependency packages under `.lake/packages/*/.lake/build/lib/{lean,}` (deterministic order).
    let packages_dir = project_root.join(".lake").join("packages");
    if let Ok(entries) = fs::read_dir(&packages_dir) {
        let mut pkgs: Vec<PathBuf> = entries
            .filter_map(|e| e.ok().map(|ent| ent.path()))
            .collect();
        pkgs.sort();
        for pkg in pkgs {
            if !pkg.is_dir() {
                continue;
            }
            for rel in [
                PathBuf::from(".lake")
                    .join("build")
                    .join("lib")
                    .join("lean"),
                PathBuf::from(".lake").join("build").join("lib"),
                PathBuf::from("build").join("lib").join("lean"),
                PathBuf::from("build").join("lib"),
            ] {
                push_unique_dir(&mut search_paths, &mut seen, pkg.join(rel));
            }
        }
    }

    // 3. Explicit CLI `--lean-path` entries take precedence before toolchain fallback.
    for p in cli_lean_paths {
        if !p.is_empty() {
            search_paths.push(p.clone());
        }
    }

    // 4. Discovered Lean 4 toolchain `lib/lean` directory.
    let toolchain_dir = discover_toolchain_lib_dir_with_env(&project_root, elan_home, lean_sysroot);
    if let Some(tc_lib) = toolchain_dir.as_ref() {
        push_unique_dir(&mut search_paths, &mut seen, tc_lib.clone());
    }

    // 5. Target module list: explicit CLI modules, or auto-discovered `.olean` modules from project build dir.
    let modules = if !explicit_modules.is_empty() {
        explicit_modules.to_vec()
    } else if let Some(own_lib) = primary_own_lib.as_ref() {
        let found = discover_olean_modules_in_dir(own_lib);
        if found.is_empty() {
            return Err(format!(
                "no compiled .olean modules found under {}; run `lake build` first or pass explicit module names",
                own_lib.display()
            ));
        }
        found
    } else {
        return Err(format!(
            "no Lake build library found under {} (.lake/build/lib/lean or .lake/build/lib); run `lake build` first or pass explicit module names",
            project_root.display()
        ));
    };

    Ok(ResolvedLakeProject {
        project_root,
        search_paths,
        modules,
        toolchain_dir,
    })
}
