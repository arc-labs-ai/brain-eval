use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{de::DeserializeOwned, Deserialize, Serialize};
use uuid::Uuid;

use super::Snapshot;
use crate::bench::datasets::ContentDigest;
use crate::bench::report::shape::DatasetBundle;

const VERSION: u32 = 1;

/// Wall-clock time for persisted run observations, in Unix milliseconds.
pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| {
            elapsed.as_millis().try_into().unwrap_or(u64::MAX)
        })
}

/// An ordered run identifier, rendered as a canonical UUIDv7.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct RunId(Uuid);

impl FromStr for RunId {
    type Err = io::Error;

    fn from_str(value: &str) -> io::Result<Self> {
        let id = Uuid::parse_str(value)
            .ok()
            .filter(|id| id.get_version_num() == 7 && id.to_string() == value)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "expected a canonical UUIDv7 run ID",
                )
            })?;
        Ok(Self(id))
    }
}

impl TryFrom<String> for RunId {
    type Error = io::Error;

    fn try_from(value: String) -> io::Result<Self> {
        value.parse()
    }
}

impl From<RunId> for String {
    fn from(id: RunId) -> Self {
        id.to_string()
    }
}

impl fmt::Display for RunId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.0, f)
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
/// Build provenance supplied by the build or run operator.
pub struct BuildIdentity {
    brain_commit: Option<String>,
    brain_image_id: Option<String>,
    brain_source_sha256: Option<String>,
    eval_commit: Option<String>,
    sdk_commit: Option<String>,
}

impl BuildIdentity {
    /// Read optional, validated provenance from the caller.
    pub fn from_env() -> io::Result<Self> {
        fn hex(
            name: &str,
            minimum: usize,
            maximum: usize,
            prefix: bool,
        ) -> io::Result<Option<String>> {
            std::env::var_os(name)
                .map(|value| {
                    let invalid = || {
                        io::Error::new(
                            io::ErrorKind::InvalidInput,
                            format!("{name} requires a hex build identifier"),
                        )
                    };
                    let value = value.into_string().map_err(|_| invalid())?;
                    let digits = if prefix {
                        value.strip_prefix("sha256:").unwrap_or(&value)
                    } else {
                        &value
                    };
                    if (minimum..=maximum).contains(&digits.len())
                        && digits.bytes().all(|b| b.is_ascii_hexdigit())
                    {
                        Ok(value.to_ascii_lowercase())
                    } else {
                        Err(invalid())
                    }
                })
                .transpose()
        }
        Ok(Self {
            brain_commit: hex("BRAIN_EVAL_BRAIN_COMMIT", 7, 64, false)?,
            brain_image_id: hex("BRAIN_EVAL_BRAIN_IMAGE_ID", 12, 64, true)?,
            brain_source_sha256: hex("BRAIN_EVAL_BRAIN_SOURCE_SHA256", 64, 64, false)?,
            eval_commit: hex("BRAIN_EVAL_EVAL_COMMIT", 7, 64, false)?
                .or_else(|| git_commit(Path::new(env!("CARGO_MANIFEST_DIR")))),
            sdk_commit: hex("BRAIN_EVAL_SDK_COMMIT", 7, 64, false)?.or_else(|| {
                git_commit(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../brain-sdk/rust"))
            }),
        })
    }

    /// Display recorded commit identifiers for the Brain, eval and SDK builds.
    pub fn commits(&self) -> (&str, &str, &str) {
        (
            self.brain_commit.as_deref().unwrap_or("unknown"),
            self.eval_commit.as_deref().unwrap_or("unknown"),
            self.sdk_commit.as_deref().unwrap_or("unknown"),
        )
    }
}

fn git_commit(path: &Path) -> Option<String> {
    let output = std::process::Command::new("git")
        .current_dir(path)
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let hash = std::str::from_utf8(&output.stdout).ok()?.trim();
    ((hash.len() == 40 || hash.len() == 64) && hash.bytes().all(|byte| byte.is_ascii_hexdigit()))
        .then(|| hash.to_owned())
}

/// Immutable input to run-folder creation.
pub struct RunSpec {
    /// Canonical benchmark identifier.
    pub suite: String,
    /// Hash of the effective profile.
    pub profile_sha256: String,
    /// Redacted namespace and checked service selector.
    pub tenant: (String, Uuid),
    /// Digests of the actual dataset bundles consumed.
    pub datasets: Vec<DatasetBundle>,
    /// Optional build provenance.
    pub builds: BuildIdentity,
}

/// The immutable identity and input provenance recorded in `run.json`.
#[derive(Debug, Serialize, Deserialize)]
pub struct RunIdentity {
    version: u32,
    id: RunId,
    suite: String,
    started_unix_ms: u64,
    profile_sha256: String,
    config_sha256: String,
    tenant: Tenant,
    datasets: Vec<DatasetBundle>,
    builds: BuildIdentity,
}

#[derive(Debug, Serialize, Deserialize)]
struct Tenant {
    namespace: String,
    service_space_id: Uuid,
}

impl RunIdentity {
    /// Unique run identifier.
    pub fn id(&self) -> RunId {
        self.id
    }
    /// Canonical benchmark identifier.
    pub fn suite(&self) -> &str {
        &self.suite
    }
    /// Namespace the run's spaces live in.
    pub fn namespace(&self) -> &str {
        &self.tenant.namespace
    }
    /// SHA-256 of the effective profile.
    pub fn profile_hash(&self) -> &str {
        &self.profile_sha256
    }
    /// Whether both runs consumed the same sequence of digest-pinned bundles.
    pub fn same_dataset(&self, other: &Self) -> bool {
        self.datasets.len() == other.datasets.len()
            && self
                .datasets
                .iter()
                .zip(&other.datasets)
                .all(|(a, b)| a.size_bytes == b.size_bytes && a.sha256 == b.sha256)
    }

    /// Verify the resumed input digests before opening the write graph.
    pub fn matches_dataset(&self, bundles: &[DatasetBundle]) -> bool {
        self.datasets.len() == bundles.len()
            && self.datasets.iter().zip(bundles).all(|(left, right)| {
                left.sha256 == right.sha256 && left.size_bytes == right.size_bytes
            })
    }

    /// Build provenance recorded for this run.
    pub fn builds(&self) -> &BuildIdentity {
        &self.builds
    }
}

/// One durable evaluation run on disk.
pub struct RunFolder {
    path: PathBuf,
    identity: RunIdentity,
}

fn valid_suite(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 64
        && value
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

fn valid_digest(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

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
        let initial_record = super::JournalRecord::new(
            1,
            folder.identity.started_unix_ms,
            super::Event::PhaseChanged {
                phase: super::Phase::Preparing,
            },
        );
        let mut state = super::RunState::default();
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
        super::control::RunControl::request(&self.path)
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

fn read_json<T: DeserializeOwned>(path: &Path, max_bytes: u64) -> io::Result<T> {
    let file = File::open(path)?;
    if file.metadata()?.len() > max_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "run artifact exceeds its size limit",
        ));
    }
    serde_json::from_reader(BufReader::new(file)).map_err(io::Error::from)
}

pub fn atomic_json(path: &Path, payload: &impl Serialize) -> io::Result<()> {
    atomic_write(path, |file| {
        serde_json::to_writer(&mut *file, payload)?;
        file.write_all(b"\n")
    })
}

pub fn atomic_write(
    path: &Path,
    write: impl FnOnce(&mut File) -> io::Result<()>,
) -> io::Result<()> {
    let parent = path.parent().expect("artifact has a parent");
    let temporary = parent.join(format!(".publish-{}", Uuid::now_v7()));
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)?;
    let result = (|| {
        write(&mut file)?;
        file.sync_all()?;
        fs::rename(&temporary, path)?;
        File::open(parent)?.sync_all()
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atomic_snapshot_never_exposes_a_partial_replacement() {
        let scratch = crate::run::test_fixture::Scratch::new();
        let destination = scratch.path().join("state.json");
        atomic_write(&destination, |file| file.write_all(br#"{"seq":1}"#)).unwrap();

        let result = atomic_write(&destination, |file| {
            file.write_all(br#"{"seq":"#)?;
            assert_eq!(fs::read(&destination)?, br#"{"seq":1}"#);
            Err(io::Error::other("interrupted write"))
        });
        assert_eq!(result.unwrap_err().kind(), io::ErrorKind::Other);
        assert_eq!(fs::read(&destination).unwrap(), br#"{"seq":1}"#);
        assert_eq!(fs::read_dir(scratch.path()).unwrap().count(), 1);

        atomic_write(&destination, |file| {
            file.write_all(br#"{"seq":"#)?;
            assert_eq!(fs::read(&destination)?, br#"{"seq":1}"#);
            file.write_all(b"2}")
        })
        .unwrap();
        assert_eq!(fs::read(destination).unwrap(), br#"{"seq":2}"#);
    }
}
