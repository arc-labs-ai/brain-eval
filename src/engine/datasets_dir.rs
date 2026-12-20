//! The datasets directory a run reads, and how it was chosen.

use std::path::PathBuf;

use crate::bench::core::benchmark::EvalError;
use crate::client::Environment;

/// The one environment variable that selects the datasets directory. Every
/// entry point resolves it through [`datasets_dir`]; nothing else in the crate
/// reads it, which `exactly_one_place_reads_the_datasets_dir_variable` pins.
pub const DATASETS_DIR_VAR: &str = "BRAIN_EVAL_DATASETS_DIR";

/// The directory a run reads its datasets from, and how it was chosen.
///
/// Carried rather than reduced to a path because the choice is reportable: a
/// benchmark number means nothing without the corpus behind it, and an
/// operator who mistyped the variable, or never set it, has no other way to
/// see which directory answered. Every entry point prints this value.
#[derive(Debug, Clone)]
pub struct DatasetsDir {
    path: PathBuf,
    from_env: bool,
}

impl DatasetsDir {
    /// The directory each loader joins its dataset path onto.
    #[must_use]
    pub fn path(&self) -> &std::path::Path {
        &self.path
    }
}

impl std::fmt::Display for DatasetsDir {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.from_env {
            write!(f, "{} (from {DATASETS_DIR_VAR})", self.path.display())
        } else {
            write!(
                f,
                "{} (default; {DATASETS_DIR_VAR} unset)",
                self.path.display()
            )
        }
    }
}

/// Resolve the datasets directory from `env`: `BRAIN_EVAL_DATASETS_DIR` when it
/// is set to a non-empty value, else `$HOME/brain-eval-datasets`.
///
/// There is one resolution and every entry point uses it. There were four, and
/// two of them disagreed on the same machine: with the variable unset
/// `brain-eval datasets` found a dataset under `$HOME/brain-eval-datasets` while
/// `brain-eval beam` refused outright, and `brain-eval diag probe <benchmark>`
/// defaulted the directory to the empty string and so looked in the working
/// directory. Refusing protects nothing a default does not: an operator who
/// points the variable at the wrong corpus is never refused either, which is
/// why the resolved directory is printed and its files are hashed into
/// `meta.dataset_bundles` and the corpus fingerprint.
///
/// # Errors
///
/// [`EvalError::DatasetsDirNotSet`] when the variable is unset and no absolute
/// home directory exists to default from — the only case left with no
/// directory to name.
pub fn datasets_dir(env: &Environment) -> Result<DatasetsDir, EvalError> {
    resolve_datasets_dir(
        env.var_os(DATASETS_DIR_VAR),
        env.var_os("HOME").map(PathBuf::from),
    )
}

/// The resolution itself, over values rather than the process environment, so
/// a test can prove two callers given the same environment resolve the same
/// directory without mutating it for every other test in the binary.
fn resolve_datasets_dir(
    configured: Option<std::ffi::OsString>,
    home: Option<PathBuf>,
) -> Result<DatasetsDir, EvalError> {
    // An empty value is not a directory: it resolves relative to the working
    // directory, which is how `probe` came to read a different corpus than a
    // benchmark run. It reads as unset.
    if let Some(configured) = configured.filter(|value| !value.is_empty()) {
        return Ok(DatasetsDir {
            path: PathBuf::from(configured),
            from_env: true,
        });
    }
    match home {
        Some(home) if home.is_absolute() => Ok(DatasetsDir {
            path: home.join("brain-eval-datasets"),
            from_env: false,
        }),
        _ => Err(EvalError::DatasetsDirNotSet),
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::OsString;
    use std::path::{Path, PathBuf};

    use super::{resolve_datasets_dir, DATASETS_DIR_VAR};
    use crate::bench::core::benchmark::EvalError;

    /// With the variable unset, a dataset benchmark refused with
    /// `DatasetsDirNotSet` while `brain-eval datasets` read
    /// `$HOME/brain-eval-datasets` and `brain-eval diag probe <benchmark>` read the
    /// working directory — three answers on one machine, in one shell, against
    /// one set of files.
    ///
    /// There is one resolution now, so proving the entry points agree is
    /// proving they hand it the same environment and get the same directory
    /// back. `exactly_one_place_reads_the_datasets_dir_variable` holds the
    /// other half: that no entry point resolves it anywhere else.
    #[test]
    fn unset_resolves_to_the_home_default_instead_of_refusing() {
        let home = PathBuf::from("/home/operator");
        let resolved = resolve_datasets_dir(None, Some(home.clone()))
            .expect("an absolute home directory yields a default");
        assert_eq!(resolved.path(), home.join("brain-eval-datasets"));
        assert!(resolved.path().is_absolute());
        assert!(!resolved
            .path()
            .components()
            .any(|component| component == std::path::Component::Normal("~".as_ref())));
        // The operator can see which directory answered, and that nothing
        // selected it.
        let shown = resolved.to_string();
        assert!(
            shown.contains("/home/operator/brain-eval-datasets")
                && shown.contains(DATASETS_DIR_VAR)
                && shown.contains("unset"),
            "the resolved directory and its provenance must both be printable, got {shown:?}",
        );
    }

    #[test]
    fn an_explicit_value_wins_and_is_reported_as_explicit() {
        let resolved = resolve_datasets_dir(
            Some(OsString::from("/srv/corpora")),
            Some(PathBuf::from("/home/operator")),
        )
        .expect("an explicit value always resolves");
        assert_eq!(resolved.path(), Path::new("/srv/corpora"));
        let shown = resolved.to_string();
        assert!(
            shown.contains("/srv/corpora") && shown.contains(&format!("from {DATASETS_DIR_VAR}")),
            "an explicit directory must be reported as explicit, got {shown:?}",
        );
    }

    /// An empty value resolved relative to the working directory, which is
    /// what made `probe` read a different corpus than a benchmark run against
    /// the same files. It reads as unset.
    #[test]
    fn an_empty_value_reads_as_unset() {
        let resolved =
            resolve_datasets_dir(Some(OsString::new()), Some(PathBuf::from("/home/operator")))
                .expect("an empty value falls back to the default");
        assert_eq!(
            resolved.path(),
            Path::new("/home/operator/brain-eval-datasets")
        );
    }

    /// The one case left with no directory to name: nothing configured and no
    /// absolute home to default from.
    #[test]
    fn no_value_and_no_absolute_home_refuses() {
        for home in [None, Some(PathBuf::from("relative/home"))] {
            let error =
                resolve_datasets_dir(None, home.clone()).expect_err("no directory can be resolved");
            assert!(
                matches!(error, EvalError::DatasetsDirNotSet),
                "home {home:?} must refuse with DatasetsDirNotSet, got {error:?}",
            );
        }
    }

    /// Every entry point — `EvalRunner::run`, `brain-eval datasets`,
    /// `brain-eval diag probe <benchmark>` and each dataset benchmark — must reach
    /// the datasets directory through [`super::datasets_dir`]. Four separate
    /// readers of the variable is what let two of them disagree, and a fifth
    /// added later would not show up in any behavioural test, because each
    /// reader is correct in isolation. So this asserts the variable is named in
    /// exactly one place in the crate: the constant the resolver reads.
    #[test]
    fn exactly_one_place_reads_the_datasets_dir_variable() {
        let quoted = format!("\"{DATASETS_DIR_VAR}\"");
        let mut found: Vec<String> = Vec::new();
        let mut stack = vec![PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src")];
        while let Some(dir) = stack.pop() {
            for entry in std::fs::read_dir(&dir).expect("the crate's src tree is readable") {
                let path = entry.expect("a readable directory entry").path();
                if path.is_dir() {
                    stack.push(path);
                } else if path.extension().is_some_and(|ext| ext == "rs") {
                    let text = std::fs::read_to_string(&path).expect("a readable source file");
                    for _ in text.matches(quoted.as_str()) {
                        found.push(path.display().to_string());
                    }
                }
            }
        }
        found.sort();
        assert_eq!(
            found.len(),
            1,
            "{DATASETS_DIR_VAR} must be named once, by the constant the single resolver reads; \
             a second reader is a second resolution that can disagree with this one. Found in: \
             {found:?}",
        );
        assert!(
            found[0].ends_with(
                Path::new("engine")
                    .join("datasets_dir.rs")
                    .to_str()
                    .expect("a utf-8 path")
            ),
            "the single reader must be the resolver in engine::datasets_dir, found {found:?}",
        );
    }
}
