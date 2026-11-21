//! Forwarding a real secret into `docker run` without putting it in this
//! process's argv.

/// A temp env-file holding one `KEY=VALUE` line per secret, created with owner-only
/// permissions and removed on drop. Used to forward a real secret (e.g.
/// an LLM provider key) into `docker run` via `--env-file` instead of
/// `-e KEY=VALUE` — `-e` bakes the value into the process's argv, which
/// `ps aux` reveals to *every* user on the host, not just those with
/// docker-socket access. This does **not** hide the value from `docker
/// inspect` afterward: Docker always records resolved env vars in the
/// container's own `Config.Env`, regardless of how they were supplied.
/// Closing that residual exposure needs Docker secrets (swarm-only) or a
/// vault-backed `_FILE` config convention in brain-server itself — out of
/// scope for this harness.
pub(super) struct SecretEnvFile {
    path: std::path::PathBuf,
}

impl SecretEnvFile {
    /// Write every `(key, value)` pair as its own line, so however many
    /// secrets a boot forwards they share one 0600 lifetime rather than
    /// needing a path cleaned up each. Today that is the broker service key
    /// alone: a provider key is per-namespace and never enters the
    /// container.
    pub(super) fn write_many(pairs: &[(String, String)]) -> std::io::Result<Self> {
        use std::io::Write;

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
        for (key, value) in pairs {
            writeln!(file, "{key}={value}")?;
        }
        Ok(Self { path })
    }

    pub(super) fn path_str(&self) -> &str {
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
