use super::*;

#[test]
fn a_key_env_is_a_portable_variable_name() {
    for name in ["OPENAI_API_KEY", "_PRIVATE", "key2", "A"] {
        let key: KeyEnv = name.parse().expect("portable variable name");
        assert_eq!(key.as_str(), name);
        assert_eq!(key.to_string(), name);
    }
}

#[test]
fn a_key_env_refuses_anything_but_a_variable_name() {
    for name in [
        "",
        "2KEY",
        "OPENAI-KEY",
        "MY KEY",
        "KEY=1",
        "sk-live-abc",
        "KÉY",
    ] {
        assert_eq!(name.parse::<KeyEnv>(), Err(NameError::KeyEnv), "{name:?}");
    }
}

#[test]
fn a_namespace_is_lowercase_and_at_most_64_bytes() {
    for name in ["eval", "0run", "eval_run-1", &"a".repeat(64)] {
        let namespace: Namespace = name.parse().expect("delegated namespace");
        assert_eq!(namespace.as_str(), name);
    }
}

#[test]
fn a_namespace_refuses_uppercase_a_leading_separator_and_overlength() {
    let too_long = "a".repeat(65);
    for name in [
        "", "Eval", "-eval", "_eval", "eval/run", "eval run", "eval.run", &too_long,
    ] {
        assert_eq!(
            name.parse::<Namespace>(),
            Err(NameError::Namespace),
            "{name:?}"
        );
    }
}

#[test]
fn a_space_name_is_any_text_without_slash_whitespace_or_control() {
    for name in ["conv-42", "Space_1", "0b1f2c3d-uuid", "écrit"] {
        let space: SpaceName = name.parse().expect("space name");
        assert_eq!(space.as_str(), name);
    }
}

#[test]
fn a_space_name_refuses_empty_slash_whitespace_and_control() {
    for name in ["", "a/b", "a b", "tab\there", "nl\n", "bell\u{7}"] {
        assert_eq!(name.parse::<SpaceName>(), Err(NameError::Space), "{name:?}");
    }
}

#[test]
fn a_manifest_path_ends_in_a_file_name() {
    for path in [
        "manifest.json",
        "runs/conv-42.json",
        "/abs/dir/m.json",
        "./m.json",
    ] {
        let manifest: ManifestPath = path.parse().expect("file path");
        assert_eq!(manifest.as_path(), Path::new(path));
    }
}

#[test]
fn a_manifest_path_refuses_a_directory_or_a_relative_step() {
    for path in ["", "/", "runs/", ".", "..", "runs/.", "runs/.."] {
        assert_eq!(
            path.parse::<ManifestPath>(),
            Err(NameError::ManifestPath),
            "{path:?}"
        );
    }
}
