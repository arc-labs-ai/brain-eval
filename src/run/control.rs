use std::fs::{File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use uuid::Uuid;

use super::folder::atomic_write;

const LOCK: &str = "active.lock";
const COORDINATE: &str = "attempt.lock";
const ATTEMPT: &str = "attempt";

pub struct RunControl {
    _lock: File,
    cancel: PathBuf,
}

impl RunControl {
    pub fn acquire(folder: &Path) -> io::Result<Self> {
        let coordinator = open_lock(folder, COORDINATE)?;
        coordinator.lock()?;
        let lock = open_lock(folder, LOCK)?;
        match lock.try_lock() {
            Ok(()) => {}
            Err(std::fs::TryLockError::WouldBlock) => {
                return Err(io::Error::new(
                    io::ErrorKind::WouldBlock,
                    "run already has an active writer",
                ));
            }
            Err(std::fs::TryLockError::Error(error)) => return Err(error),
        }
        let attempt = Uuid::now_v7();
        atomic_write(&folder.join(ATTEMPT), |file| writeln!(file, "{attempt}"))?;
        Ok(Self {
            _lock: lock,
            cancel: cancel_path(folder, attempt),
        })
    }

    pub async fn cancelled(&self) -> io::Result<()> {
        let mut checks = tokio::time::interval(Duration::from_millis(250));
        loop {
            checks.tick().await;
            match tokio::fs::metadata(&self.cancel).await {
                Ok(_) => return Ok(()),
                Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                Err(error) => return Err(error),
            }
        }
    }

    pub fn request(folder: &Path) -> io::Result<()> {
        let coordinator = open_lock(folder, COORDINATE)?;
        coordinator.lock()?;
        let lock = open_lock(folder, LOCK)?;
        match lock.try_lock() {
            Ok(()) => Err(io::Error::new(
                io::ErrorKind::NotFound,
                "run has no active writer",
            )),
            Err(std::fs::TryLockError::Error(error)) => Err(error),
            Err(std::fs::TryLockError::WouldBlock) => {
                let attempt = std::fs::read_to_string(folder.join(ATTEMPT))?;
                let attempt = attempt.trim().parse::<Uuid>().map_err(io::Error::other)?;
                atomic_write(&cancel_path(folder, attempt), |_| Ok(()))
            }
        }
    }
}

impl Drop for RunControl {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.cancel);
    }
}

fn open_lock(folder: &Path, name: &str) -> io::Result<File> {
    OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(folder.join(name))
}

fn cancel_path(folder: &Path, attempt: Uuid) -> PathBuf {
    folder.join(format!("cancel-{attempt}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::run::test_fixture::Scratch;

    #[tokio::test(start_paused = true)]
    async fn cancellation_targets_the_active_attempt_and_allows_a_new_writer() {
        let scratch = Scratch::new();
        let folder = scratch.path();
        let first = RunControl::acquire(folder).unwrap();
        assert_eq!(
            RunControl::acquire(folder).err().unwrap().kind(),
            io::ErrorKind::WouldBlock
        );
        RunControl::request(folder).unwrap();
        tokio::time::timeout(Duration::from_secs(1), first.cancelled())
            .await
            .unwrap()
            .unwrap();
        drop(first);
        assert_eq!(
            RunControl::request(folder).unwrap_err().kind(),
            io::ErrorKind::NotFound
        );
        let second = RunControl::acquire(folder).unwrap();
        assert!(
            tokio::time::timeout(Duration::from_millis(1), second.cancelled())
                .await
                .is_err()
        );
    }
}
