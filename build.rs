//! Stamps the binary with the commit it was compiled from and whether the
//! working tree held changes at compile time. A report records these, so it
//! names the code that ran, not whatever is checked out when it runs.

use std::path::Path;
use std::process::Command;

fn git(args: &[&str]) -> Option<String> {
    let output = Command::new("git").args(args).output().ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

fn main() {
    let commit = git(&["rev-parse", "HEAD"])
        .filter(|hash| !hash.is_empty())
        .unwrap_or_else(|| "unknown".to_owned());
    // An unreadable status is a build whose cleanliness is unknown: dirty.
    let dirty = git(&["status", "--porcelain"]).is_none_or(|status| !status.is_empty());
    println!("cargo:rustc-env=BRAIN_EVAL_BUILD_COMMIT={commit}");
    println!("cargo:rustc-env=BRAIN_EVAL_BUILD_DIRTY={dirty}");

    // A commit, checkout or stage moves HEAD, its ref or the index; an edit
    // to the compiled sources changes them.
    for path in ["src", "build.rs", "Cargo.toml", "Cargo.lock"] {
        println!("cargo:rerun-if-changed={path}");
    }
    if let Some(git_dir) = git(&["rev-parse", "--git-dir"]) {
        let git_dir = Path::new(&git_dir);
        for file in ["HEAD", "index"] {
            println!("cargo:rerun-if-changed={}", git_dir.join(file).display());
        }
        if let Some(head_ref) = git(&["symbolic-ref", "-q", "HEAD"]) {
            let loose = git_dir.join(head_ref);
            // A packed ref has no file of its own; packed-refs holds it.
            let watched = if loose.exists() {
                loose
            } else {
                git_dir.join("packed-refs")
            };
            if watched.exists() {
                println!("cargo:rerun-if-changed={}", watched.display());
            }
        }
    }
}
