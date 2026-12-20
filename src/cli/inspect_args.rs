//! Flags of the verbs that read recorded runs and local files: `resume`,
//! `runs`, `status`, `watch`, `cancel`, `compare`, `report` and `datasets`.
//! None of them connects to Brain.

use std::path::{Path, PathBuf};

use crate::config::{CliLayer, ConfigError};
use crate::run::RunId;

/// Where the recorded runs live.
#[derive(Debug, Clone, clap::Args)]
pub struct RunsDirArgs {
    /// Durable run folders [env: BRAIN_EVAL_OUTPUT_RUNS_DIR] [default: runs, or output.runs_dir in the settings file]
    #[arg(long, value_name = "DIR")]
    runs_dir: Option<PathBuf>,
    /// TOML file of settings read for output.runs_dir [env: BRAIN_EVAL_CONFIG] (default ./brain-eval.toml when present)
    #[arg(long, value_name = "CONFIG")]
    config: Option<PathBuf>,
}

impl RunsDirArgs {
    /// The command-line layer of the runs-dir lookup.
    ///
    /// # Errors
    /// Refuses a value no setting accepts.
    pub fn cli_layer(&self) -> Result<CliLayer, ConfigError> {
        let text = |path: &Path| path.display().to_string();
        CliLayer::new(
            self.runs_dir
                .iter()
                .map(|dir| ("output.runs_dir", text(dir)))
                .chain(self.config.iter().map(|file| ("config", text(file)))),
        )
    }
}

/// One run, named by its id.
#[derive(Debug, Clone, clap::Args)]
pub struct RunIdArgs {
    /// The run's UUIDv7 id.
    #[arg(value_name = "RUN_ID")]
    id: RunId,
    #[command(flatten)]
    root: RunsDirArgs,
}

impl RunIdArgs {
    /// The run.
    #[must_use]
    pub const fn id(&self) -> RunId {
        self.id
    }

    /// Where it lives.
    #[must_use]
    pub const fn root(&self) -> &RunsDirArgs {
        &self.root
    }
}

/// One run, the latest when no id is given.
#[derive(Debug, Clone, clap::Args)]
pub struct RunRefArgs {
    /// The run's UUIDv7 id (default the latest run).
    #[arg(value_name = "RUN_ID")]
    id: Option<RunId>,
    #[command(flatten)]
    root: RunsDirArgs,
}

impl RunRefArgs {
    /// The run named, if any.
    #[must_use]
    pub const fn id(&self) -> Option<RunId> {
        self.id
    }

    /// Where it lives.
    #[must_use]
    pub const fn root(&self) -> &RunsDirArgs {
        &self.root
    }
}

/// `watch`: one run and the output form.
#[derive(Debug, Clone, clap::Args)]
pub struct WatchArgs {
    #[command(flatten)]
    run: RunRefArgs,
    /// Print each journal record as one JSON line instead of the live summary.
    #[arg(long)]
    json: bool,
}

impl WatchArgs {
    /// The run followed.
    #[must_use]
    pub const fn run(&self) -> &RunRefArgs {
        &self.run
    }

    /// Whether records print as JSON lines.
    #[must_use]
    pub const fn json(&self) -> bool {
        self.json
    }
}

/// `runs`: the listing filter.
#[derive(Debug, Clone, clap::Args)]
pub struct RunsArgs {
    /// List only runs of this suite.
    #[arg(long, value_name = "SUITE")]
    suite: Option<String>,
    #[command(flatten)]
    root: RunsDirArgs,
}

impl RunsArgs {
    /// The suite filter.
    #[must_use]
    pub fn suite(&self) -> Option<&str> {
        self.suite.as_deref()
    }

    /// Where the runs live.
    #[must_use]
    pub const fn root(&self) -> &RunsDirArgs {
        &self.root
    }
}

/// `compare`: a candidate and its baseline.
#[derive(Debug, Clone, clap::Args)]
pub struct CompareArgs {
    /// The candidate run.
    #[arg(value_name = "RUN_ID")]
    candidate: RunId,
    /// The baseline run.
    #[arg(value_name = "BASELINE")]
    baseline: RunId,
    /// Compare even when the profile SHA-256 differs.
    #[arg(long)]
    allow_profile_drift: bool,
    #[command(flatten)]
    root: RunsDirArgs,
}

impl CompareArgs {
    /// The candidate and the baseline.
    #[must_use]
    pub const fn runs(&self) -> (RunId, RunId) {
        (self.candidate, self.baseline)
    }

    /// Whether a profile difference is accepted.
    #[must_use]
    pub const fn allow_profile_drift(&self) -> bool {
        self.allow_profile_drift
    }

    /// Where the runs live.
    #[must_use]
    pub const fn root(&self) -> &RunsDirArgs {
        &self.root
    }
}

/// `report`: the streamed results file.
#[derive(Debug, Clone, clap::Args)]
pub struct ReportArgs {
    /// A run's `<id>-<ts>.partial.jsonl` per-question results.
    #[arg(value_name = "PARTIAL_JSONL")]
    partial: PathBuf,
}

impl ReportArgs {
    /// The results file.
    #[must_use]
    pub fn partial(&self) -> &Path {
        &self.partial
    }
}

/// `datasets`: where the datasets live.
#[derive(Debug, Clone, clap::Args)]
pub struct DatasetsArgs {
    /// Dataset directory (the `data.dir` setting: default
    /// $BRAIN_EVAL_DATA_DIR, else $HOME/brain-eval-datasets).
    #[arg(long, value_name = "DIR")]
    datasets_dir: Option<PathBuf>,
}

impl DatasetsArgs {
    /// The dataset directory named, if any.
    #[must_use]
    pub fn datasets_dir(&self) -> Option<&Path> {
        self.datasets_dir.as_deref()
    }
}
