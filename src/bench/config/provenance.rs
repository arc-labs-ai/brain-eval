//! Git identity of the working tree a report was produced from.

use std::process::Command;

use serde::{Deserialize, Serialize};

/// Git identity of the code that produced a report.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct PipelineCodeProvenance {
    /// Commit checked out when the run started, or an explicit unknown value.
    pub git_commit: String,
    /// Whether tracked or untracked working-tree changes were present.
    pub dirty: bool,
}

/// Read the repository identity without making the run depend on build-time
/// environment variables.
#[must_use]
pub fn pipeline_code_provenance() -> PipelineCodeProvenance {
    let commit = Command::new("git")
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|output| output.status.success())
        .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_owned())
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| "unknown".to_owned());
    let status = Command::new("git")
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .args(["status", "--porcelain"])
        .output()
        .ok()
        .map_or_else(
            || None,
            |output| {
                if output.status.success() {
                    Some(output.stdout)
                } else {
                    None
                }
            },
        );
    pipeline_code_provenance_from_status(commit, status.as_deref())
}

fn pipeline_code_provenance_from_status(
    commit: String,
    status: Option<&[u8]>,
) -> PipelineCodeProvenance {
    PipelineCodeProvenance {
        git_commit: commit,
        dirty: status.is_none_or(|bytes| !bytes.is_empty()),
    }
}

#[cfg(test)]
mod provenance_tests {
    use super::pipeline_code_provenance_from_status;

    #[test]
    fn dirty_working_tree_is_recorded_as_dirty() {
        let provenance =
            pipeline_code_provenance_from_status("abc".to_owned(), Some(b" M src/lib.rs"));
        assert!(provenance.dirty);
    }
}
