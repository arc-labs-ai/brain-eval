mod control;
mod event;
mod folder;
mod journal;
mod state;
mod writer;

pub use event::{CreatedSpace, Event, Failure, Phase, SpaceKey, Unit, UnitState};
pub use folder::{BuildIdentity, RunFolder, RunId, RunIdentity, RunSpec};
pub use journal::{replay, JournalReader, JournalRecord};
pub use state::{RunState, Snapshot};
pub use writer::{Journal, RunWriter, SpaceJournal, NATIVE_SELECTOR};

pub use folder::now_ms;

#[cfg(test)]
/// Local fixtures for offline durability and inspection tests.
pub mod test_fixture {
    use std::fs;
    use std::path::{Path, PathBuf};

    use super::{BuildIdentity, RunSpec};
    use uuid::Uuid;

    /// Disposable run root inside the worktree.
    pub struct Scratch(PathBuf);

    impl Default for Scratch {
        fn default() -> Self {
            Self::new()
        }
    }

    impl Scratch {
        /// Allocate an isolated root for one fixture.
        pub fn new() -> Self {
            let path = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("scratch")
                .join(format!("wave-one-{}", Uuid::now_v7()));
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }

        /// Return the fixture directory.
        pub fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    /// Supply deterministic, nonsecret run provenance for a fixture.
    pub fn spec(hash_byte: char) -> RunSpec {
        RunSpec {
            suite: "locomo".into(),
            profile_sha256: hash_byte.to_string().repeat(64),
            builds: BuildIdentity::default(),
            tenant: ("fixture".into(), Uuid::now_v7()),
            datasets: Vec::new(),
        }
    }
}
