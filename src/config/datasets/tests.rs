use std::path::Path;

use super::datasets_dir;
use crate::client::Environment;

const HOME: (&str, &str) = ("HOME", "/home/operator");

#[test]
fn the_directory_is_the_data_dir_setting_variable() {
    let env = Environment::from_pairs(&[("BRAIN_EVAL_DATA_DIR", "/srv/corpora"), HOME]);
    let resolved = datasets_dir(&env).expect("an explicit value resolves");
    assert_eq!(resolved.path(), Path::new("/srv/corpora"));
    assert_eq!(
        resolved.to_string(),
        "/srv/corpora (from BRAIN_EVAL_DATA_DIR)"
    );
}

#[test]
fn unset_defaults_under_home_and_says_so() {
    let resolved = datasets_dir(&Environment::from_pairs(&[HOME])).expect("home default");
    assert_eq!(
        resolved.path(),
        Path::new("/home/operator/brain-eval-datasets")
    );
    assert_eq!(
        resolved.to_string(),
        "/home/operator/brain-eval-datasets (default; BRAIN_EVAL_DATA_DIR unset)"
    );
}

/// A run refuses an empty `data.dir`; the diagnostic verbs refuse it too
/// rather than reading a different directory than a run would.
#[test]
fn an_empty_value_is_refused_as_a_run_refuses_it() {
    let env = Environment::from_pairs(&[("BRAIN_EVAL_DATA_DIR", ""), HOME]);
    let error = datasets_dir(&env).expect_err("empty is refused");
    assert!(error.to_string().starts_with("data.dir "), "{error}");
}

#[test]
fn no_value_and_no_absolute_home_refuses() {
    for env in [
        Environment::empty(),
        Environment::from_pairs(&[("HOME", "relative/home")]),
    ] {
        let error = datasets_dir(&env).expect_err("nothing to resolve");
        assert_eq!(
            error.to_string(),
            "data.dir is required when HOME is unavailable"
        );
    }
}
