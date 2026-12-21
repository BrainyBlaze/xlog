//! Build identity shared by the CPU and CUDA Python extensions.

use std::{env, path::Path, process::Command};

const ROOT: &str = "../..";

fn git(args: &[&str]) -> String {
    let output = Command::new("git")
        .current_dir(ROOT)
        .arg("--no-optional-locks")
        .args(args)
        .output()
        .expect("Git is required to identify an XLOG checkout");
    assert!(
        output.status.success(),
        "git {args:?} failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout)
        .expect("Git output must be UTF-8")
        .trim_end()
        .to_owned()
}

fn revision() -> Option<String> {
    println!("cargo:rerun-if-env-changed=XLOG_GIT_SHA");
    let supplied = env::var_os("XLOG_GIT_SHA").map(|value| {
        let value = value.to_str().expect("XLOG_GIT_SHA must be hexadecimal");
        assert!(
            matches!(value.len(), 40 | 64) && value.bytes().all(|b| b.is_ascii_hexdigit()),
            "XLOG_GIT_SHA must be a full Git object ID (40 or 64 hexadecimal digits)"
        );
        value.to_ascii_lowercase()
    });
    // An unpacked source distribution may itself be inside an unrelated repository.
    let root = Path::new(ROOT);
    if !root.join(".git").exists() {
        return supplied;
    }

    // Resolve Git's own paths so linked worktrees and detached checkouts work too.
    let head = git(&["rev-parse", "--symbolic-full-name", "HEAD"]);
    let paths = git(&[
        "rev-parse",
        "--git-path",
        "HEAD",
        "--git-path",
        "index",
        "--git-path",
        &head,
    ]);
    for path in paths
        .lines()
        .chain(git(&["ls-tree", "--name-only", "HEAD"]).lines())
    {
        println!("cargo:rerun-if-changed={}", root.join(path).display());
    }
    let mut sha = git(&["rev-parse", "HEAD"]);
    if let Some(expected) = supplied {
        assert_eq!(expected, sha, "XLOG_GIT_SHA disagrees with the checkout");
    }
    if !git(&["status", "--porcelain", "--untracked-files=normal"]).is_empty() {
        sha.push_str("-dirty");
    }
    Some(sha)
}

/// Capture the source revision and enabled features of the calling Python crate.
pub fn emit_build_info() {
    // Maturin moves the Python project to the archive root. Track the relative
    // path so a shared Cargo target cannot reuse the other layout's build data.
    let project = [".", ROOT]
        .into_iter()
        .find(|dir| Path::new(dir).join("pyproject.toml").is_file())
        .expect("Python bindings require pyproject.toml");
    println!("cargo:rerun-if-changed={project}/pyproject.toml");
    println!("cargo:rustc-env=PYXLOG_PROJECT_DIR={project}");

    if let Some(sha) = revision() {
        println!("cargo:rustc-env=XLOG_PYTHON_GIT_SHA={sha}");
    }
    let mut features: Vec<_> = env::vars_os()
        .filter_map(|(key, _)| {
            let name = key.to_str()?.strip_prefix("CARGO_FEATURE_")?;
            Some(name.to_ascii_lowercase().replace('_', "-"))
        })
        .collect();
    features.sort_unstable();
    println!(
        "cargo:rustc-env=XLOG_PYTHON_FEATURES={}",
        features.join(" ")
    );
}
