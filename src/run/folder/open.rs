//! Creating, discovering and reading run folders on disk.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

use uuid::Uuid;

use super::{
    atomic_json, atomic_write, now_ms, read_json, valid_digest, valid_suite, RunFolder, RunId,
    RunIdentity, RunSpec, Tenant, VERSION,
};
use crate::bench::datasets::ContentDigest;
use crate::run::Snapshot;

impl RunFolder {
    /// Create a fresh folder with its immutable inputs and initial checkpoint.
    pub fn create(root: &Path, spec: RunSpec, config_toml: &str) -> io::Result<Self> {
        if !valid_suite(&spec.suite) || !valid_digest(&spec.profile_sha256) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid suite or profile hash",
            ));
        }
        let id = RunId(Uuid::now_v7());
        let suite_dir = root.join(&spec.suite);
        fs::create_dir_all(&suite_dir)?;
        let path = suite_dir.join(id.to_string());
        fs::create_dir(&path)?;
        let identity = RunIdentity {
            version: VERSION,
            id,
            suite: spec.suite,
            started_unix_ms: now_ms(),
            profile_sha256: spec.profile_sha256,
            config_sha256: ContentDigest::from_bytes(config_toml.as_bytes()).into_hex(),
            tenant: Tenant {
                namespace: spec.tenant.0,
                service_space_id: spec.tenant.1,
            },
            datasets: spec.datasets,
            builds: spec.builds,
        };
        let folder = Self { path, identity };
        let initial_record = crate::run::JournalRecord::new(
            1,
            folder.identity.started_unix_ms,
            crate::run::Event::PhaseChanged {
                phase: crate::run::Phase::Preparing,
            },
        );
        let mut state = crate::run::RunState::default();
        state.apply(&initial_record)?;
        atomic_write(&folder.path.join("config.resolved.toml"), |file| {
            file.write_all(config_toml.as_bytes())
        })?;
        let mut events = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(folder.journal_path())?;
        serde_json::to_writer(&mut events, &initial_record)?;
        events.write_all(b"\n")?;
        events.sync_all()?;
        folder.publish_snapshot(&state.snapshot(folder.identity.started_unix_ms))?;
        // The folder is discoverable once its initial artifacts are durable.
        atomic_json(&folder.path.join("run.json"), &folder.identity)?;
        File::open(&suite_dir)?.sync_all()?;
        File::open(root)?.sync_all()?;
        let parent = root
            .parent()
            .filter(|path| !path.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        File::open(parent)?.sync_all()?;
        Ok(folder)
    }

    /// Visit run folders that have published an identity, optionally for one suite.
    pub fn visit(
        root: &Path,
        suite: Option<&str>,
        mut visit: impl FnMut(Self) -> io::Result<()>,
    ) -> io::Result<()> {
        if suite.is_some_and(|value| !valid_suite(value)) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid suite ID",
            ));
        }
        let suites = match fs::read_dir(root) {
            Ok(suites) => suites,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
            Err(error) => return Err(error),
        };
        for entry in suites {
            let entry = entry?;
            let name = entry.file_name();
            let Some(name) = name.to_str().filter(|name| valid_suite(name)) else {
                continue;
            };
            if suite.is_some_and(|suite| suite != name) || !entry.file_type()?.is_dir() {
                continue;
            }
            for entry in fs::read_dir(entry.path())? {
                let entry = entry?;
                let Some(id) = entry
                    .file_name()
                    .to_str()
                    .and_then(|id| id.parse::<RunId>().ok())
                else {
                    continue;
                };
                if !entry.file_type()?.is_dir() {
                    continue;
                }
                let path = entry.path();
                let identity: RunIdentity = match read_json(&path.join("run.json"), 1024 * 1024) {
                    Ok(identity) => identity,
                    Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
                    Err(error) => return Err(error),
                };
                if identity.id != id
                    || identity.suite != name
                    || identity.version != VERSION
                    || !valid_digest(&identity.profile_sha256)
                    || !valid_digest(&identity.config_sha256)
                {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "invalid run identity",
                    ));
                }
                visit(Self { path, identity })?;
            }
        }
        Ok(())
    }

    /// Open the selected run, or the latest published UUIDv7 across suites.
    pub fn find(root: &Path, id: Option<RunId>) -> io::Result<Self> {
        let mut found: Option<Self> = None;
        Self::visit(root, None, |folder| {
            let candidate = folder.identity.id;
            if id.is_some_and(|wanted| wanted == candidate) && found.is_some() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "run ID is ambiguous",
                ));
            }
            if id.map_or_else(
                || found.as_ref().is_none_or(|run| run.identity.id < candidate),
                |wanted| wanted == candidate,
            ) {
                found = Some(folder);
            }
            Ok(())
        })?;
        found.ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "run not found"))
    }

    /// Read the original frozen config and verify its content hash.
    pub fn resolved_config(&self) -> io::Result<String> {
        let file = File::open(self.path.join("config.resolved.toml"))?;
        let mut contents = String::new();
        file.take(1024 * 1024).read_to_string(&mut contents)?;
        if ContentDigest::from_bytes(contents.as_bytes()).into_hex() != self.identity.config_sha256
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "resolved run config digest mismatch",
            ));
        }
        Ok(contents)
    }

    /// Ask this run's active process to stop and checkpoint.
    pub fn request_cancel(&self) -> io::Result<()> {
        crate::run::control::RunControl::request(&self.path)
    }

    /// The immutable run identity.
    pub fn identity(&self) -> &RunIdentity {
        &self.identity
    }

    /// Directory containing the run's artifacts.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Path of the append-only event journal.
    pub fn journal_path(&self) -> PathBuf {
        self.path.join("events.jsonl")
    }

    /// Load the last synced projection without contacting a live process.
    pub fn snapshot(&self) -> io::Result<Snapshot> {
        read_json(&self.path.join("state.json"), 96 * 1024 * 1024)
    }

    /// Timestamp of the first run event.
    pub fn started_at(&self) -> u64 {
        self.identity.started_unix_ms
    }

    /// Atomically replace the status projection after syncing the journal.
    pub fn publish_snapshot(&self, snapshot: &Snapshot) -> io::Result<()> {
        atomic_json(&self.path.join("state.json"), snapshot)
    }
}
