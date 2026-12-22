//! Git identity of the build a report was produced by.

use serde::{Deserialize, Serialize};

/// Git identity of the binary that produced a report: the commit it was
/// compiled from, and whether the working tree held changes when it was
/// compiled. The checkout at run time says nothing about the code that ran.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct PipelineCodeProvenance {
    /// Commit the binary was compiled from, or `unknown`.
    pub build_commit: String,
    /// Whether the binary was compiled from a working tree with tracked or
    /// untracked changes, or from one whose state could not be read.
    pub dirty_build: bool,
}

/// The build identity stamped into this binary at compile time.
#[must_use]
pub fn pipeline_code_provenance() -> PipelineCodeProvenance {
    PipelineCodeProvenance {
        build_commit: env!("BRAIN_EVAL_BUILD_COMMIT").to_owned(),
        dirty_build: env!("BRAIN_EVAL_BUILD_DIRTY") == "true",
    }
}

#[cfg(test)]
mod provenance_tests {
    use super::pipeline_code_provenance;

    #[test]
    fn the_report_names_the_commit_the_binary_was_built_from() {
        let provenance = pipeline_code_provenance();
        assert_eq!(provenance.build_commit, env!("BRAIN_EVAL_BUILD_COMMIT"));
        assert!(
            provenance.build_commit == "unknown"
                || (provenance.build_commit.len() == 40
                    && provenance
                        .build_commit
                        .bytes()
                        .all(|b| b.is_ascii_hexdigit())),
            "{}",
            provenance.build_commit
        );
        assert_eq!(
            provenance.dirty_build,
            env!("BRAIN_EVAL_BUILD_DIRTY") == "true"
        );
    }
}
