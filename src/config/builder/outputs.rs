//! The steps for where a run reads and writes files and which retrieval
//! arms it runs.

use std::path::PathBuf;

use ::toml::Value;

use super::{Builder, Files};
use crate::bench::config::{EvalArm, ReporterKind};
use crate::config::settings::ConfigError;

impl Builder<'_> {
    pub fn files(&mut self, needs_datasets: bool) -> Result<Files, ConfigError> {
        let datasets_dir = match self.parse("data.dir", |text| Ok::<_, &str>(text.into()))? {
            Some(dir) => Some(dir),
            None if needs_datasets => {
                let home = self
                    .env
                    .variable("HOME")
                    .map(PathBuf::from)
                    .filter(|path| path.is_absolute())
                    .ok_or_else(|| {
                        ConfigError::new("data.dir", "is required when HOME is unavailable")
                    })?;
                let dir = home.join("brain-eval-datasets");
                self.derived("data.dir", Value::String(dir.display().to_string()));
                Some(dir)
            }
            None => None,
        };
        let path = |text: &str| Ok::<PathBuf, &str>(text.into());
        Ok(Files {
            datasets_dir,
            output_dir: self.required("output.dir", path)?,
            runs_dir: self.required("output.runs_dir", path)?,
            formats: self.formats()?,
        })
    }

    /// Each named report format once, in the order given.
    fn formats(&mut self) -> Result<Vec<ReporterKind>, ConfigError> {
        let names = self.list("output.formats")?.unwrap_or_default();
        let mut formats = Vec::with_capacity(names.len());
        for name in names {
            let format = match name.as_str() {
                "json" => ReporterKind::Json,
                "text" => ReporterKind::Text,
                "html" => ReporterKind::Html,
                _ => {
                    return Err(ConfigError::new(
                        "output.formats",
                        "accepts json, text and html",
                    ))
                }
            };
            if !formats.contains(&format) {
                formats.push(format);
            }
        }
        Ok(formats)
    }

    /// The measured arm, then each named control arm once.
    pub fn arms(&mut self) -> Result<Vec<EvalArm>, ConfigError> {
        let mut arms = vec![EvalArm::Measured];
        for name in self.list("run.arms")?.unwrap_or_default() {
            let arm = match name.as_str() {
                "none" => EvalArm::None,
                "oracle" => EvalArm::Oracle,
                "shuffled" => EvalArm::Shuffled,
                _ => {
                    return Err(ConfigError::new(
                        "run.arms",
                        "accepts none, oracle and shuffled",
                    ))
                }
            };
            if !arms.contains(&arm) {
                arms.push(arm);
            }
        }
        Ok(arms)
    }
}
