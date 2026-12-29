//! Temporary embedding-key env file for Docker startup, with owner-only
//! permissions and validation before any file is created.

/// A temp env-file holding one `KEY=VALUE` line per secret, created with owner-only
/// permissions and removed on drop. Used to forward a real secret (e.g.
/// an embedding endpoint key) into `docker run` via `--env-file` instead of
/// `-e KEY=VALUE` — `-e` bakes the value into the process's argv, which
/// `ps aux` reveals to *every* user on the host, not just those with
/// docker-socket access. This does **not** hide the value from `docker
/// inspect` afterward: Docker always records resolved env vars in the
/// container's own `Config.Env`, regardless of how they were supplied.
/// Closing that residual exposure needs Docker secrets (swarm-only) or a
/// vault-backed `_FILE` config convention in brain-server itself — out of
/// scope for this harness.
pub struct SecretEnvFile {
    path: std::path::PathBuf,
}

impl SecretEnvFile {
    /// Write every `(key, value)` pair as its own line, so however many
    /// secrets a boot forwards they share one 0600 lifetime rather than
    /// needing a path cleaned up each. Today that is the broker service key
    /// alone: a provider key is per-namespace and never enters the
    /// container.
    pub fn write_many(pairs: &[(String, String)]) -> Result<Self, super::ServerError> {
        use std::io::Write;

        for (key, value) in pairs {
            if value.contains(['\n', '\r', '\0']) {
                return Err(super::ServerError::InvalidEnvFileValue(key.clone()));
            }
        }

        let path = std::env::temp_dir().join(format!(
            "brain-eval-env-{}-{}.env",
            std::process::id(),
            uuid::Uuid::now_v7()
        ));
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut file = opts.open(&path)?;
        let env_file = Self { path };
        for (key, value) in pairs {
            writeln!(file, "{key}={value}")?;
        }
        Ok(env_file)
    }

    pub fn path_str(&self) -> &str {
        self.path
            .to_str()
            .expect("invariant: temp_dir()-derived path is valid UTF-8 on this host")
    }
}

impl Drop for SecretEnvFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

#[cfg(test)]
mod tests {
    use super::SecretEnvFile;
    use crate::client::server::ServerError;

    fn refuses_value(value: &str) {
        let error = match SecretEnvFile::write_many(&[("TEST_KEY".to_owned(), value.to_owned())]) {
            Ok(_) => panic!("invalid env-file value was accepted"),
            Err(error) => error,
        };
        assert!(matches!(&error, ServerError::InvalidEnvFileValue(key) if key == "TEST_KEY"));
        assert!(!error.to_string().contains("private-provider-key"));
    }

    #[test]
    fn env_file_refuses_a_value_with_a_newline() {
        refuses_value("private-provider-key\nINJECTED=value");
    }

    #[test]
    fn env_file_refuses_a_value_with_a_carriage_return() {
        refuses_value("private-provider-key\rINJECTED=value");
    }

    #[test]
    fn env_file_refuses_a_value_with_a_nul() {
        refuses_value("private-provider-key\0INJECTED=value");
    }

    #[test]
    fn env_file_writes_valid_pairs_and_removes_the_file_on_drop() {
        let env_file = SecretEnvFile::write_many(&[
            ("TEST_ONE".to_owned(), "synthetic-value".to_owned()),
            ("TEST_TWO".to_owned(), "second-value".to_owned()),
        ])
        .expect("valid synthetic pairs");
        let path = std::path::PathBuf::from(env_file.path_str());
        assert_eq!(
            std::fs::read_to_string(&path).expect("read synthetic file"),
            "TEST_ONE=synthetic-value\nTEST_TWO=second-value\n"
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                std::fs::metadata(&path)
                    .expect("file metadata")
                    .permissions()
                    .mode()
                    & 0o777,
                0o600
            );
        }
        drop(env_file);
        assert!(!path.exists(), "env-file must be removed on drop");
    }
}
