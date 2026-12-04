//! Exclusive, same-directory publication of a manifest snapshot.

use std::ffi::{OsStr, OsString};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

pub fn publish(
    path: &Path,
    bytes: &[u8],
    check_existing: impl FnOnce(&Path) -> io::Result<()>,
) -> io::Result<()> {
    publish_with(path, bytes, check_existing, &SystemIo)
}

fn sibling(parent: &Path, filename: &OsStr, suffix: &str) -> PathBuf {
    let mut name = OsString::from(".");
    name.push(filename);
    name.push(suffix);
    parent.join(name)
}

/// Persist every newly created directory entry before publishing beneath it.
fn prepare_parent(parent: &Path) -> io::Result<()> {
    let mut missing = Vec::new();
    let mut cursor = parent.to_path_buf();
    loop {
        match fs::metadata(&cursor) {
            Ok(metadata) if metadata.is_dir() => break,
            Ok(_) => {
                return Err(io::Error::new(
                    io::ErrorKind::NotADirectory,
                    "manifest parent is not a directory",
                ))
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                missing.push(cursor.clone());
                cursor = cursor
                    .parent()
                    .filter(|p| !p.as_os_str().is_empty())
                    .unwrap_or(Path::new("."))
                    .to_path_buf();
            }
            Err(error) => return Err(error),
        }
    }
    fs::create_dir_all(parent)?;
    for directory in missing.iter().rev() {
        let ancestor = directory
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        File::open(ancestor)?.sync_all()?;
    }
    Ok(())
}

struct PendingFile {
    path: PathBuf,
    file: File,
}

impl PendingFile {
    fn create(parent: &Path, filename: &OsStr, ops: &impl PublicationIo) -> io::Result<Self> {
        let mut remaining = 8;
        loop {
            let path = sibling(parent, filename, &format!(".tmp.{}", uuid::Uuid::now_v7()));
            match ops.create(&path) {
                Ok(file) => return Ok(Self { path, file }),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists && remaining > 1 => {
                    remaining -= 1
                }
                Err(error) => return Err(error),
            }
        }
    }
}

impl Drop for PendingFile {
    fn drop(&mut self) {
        // After rename this path is absent; never remove the published target.
        let _ = fs::remove_file(&self.path);
    }
}

fn publish_with(
    path: &Path,
    bytes: &[u8],
    check_existing: impl FnOnce(&Path) -> io::Result<()>,
    ops: &impl PublicationIo,
) -> io::Result<()> {
    let filename = path.file_name().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "manifest path needs a filename",
        )
    })?;
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    prepare_parent(parent)?;
    let parent = fs::canonicalize(parent)?;
    let directory = File::open(&parent)?;
    let target = parent.join(filename);
    // This inode persists across publications, including failed ones. Removing
    // it could let another writer acquire a different lock for the same target.
    let lock = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(sibling(&parent, filename, ".lock"))?;
    match lock.try_lock() {
        Ok(()) => {}
        Err(error @ fs::TryLockError::WouldBlock) => {
            return Err(io::Error::new(io::ErrorKind::WouldBlock, error))
        }
        Err(fs::TryLockError::Error(error)) => return Err(error),
    }
    check_existing(&target)?;
    let mut pending = PendingFile::create(&parent, filename, ops)?;
    ops.write(&mut pending.file, bytes)?;
    ops.sync_file(&pending.file)?;
    ops.rename(&pending.path, &target)?;
    // An error here can leave the complete new manifest visible. It must not
    // trigger a rollback or be reported as a durable successful publication.
    ops.sync_parent(&directory)?;
    Ok(())
}

trait PublicationIo {
    fn create(&self, path: &Path) -> io::Result<File>;
    fn write(&self, file: &mut File, bytes: &[u8]) -> io::Result<()>;
    fn sync_file(&self, file: &File) -> io::Result<()>;
    fn rename(&self, source: &Path, target: &Path) -> io::Result<()>;
    fn sync_parent(&self, directory: &File) -> io::Result<()>;
}

struct SystemIo;

impl PublicationIo for SystemIo {
    fn create(&self, path: &Path) -> io::Result<File> {
        OpenOptions::new().write(true).create_new(true).open(path)
    }
    fn write(&self, file: &mut File, bytes: &[u8]) -> io::Result<()> {
        file.write_all(bytes)
    }
    fn sync_file(&self, file: &File) -> io::Result<()> {
        file.sync_all()
    }
    fn rename(&self, source: &Path, target: &Path) -> io::Result<()> {
        fs::rename(source, target)
    }
    fn sync_parent(&self, directory: &File) -> io::Result<()> {
        directory.sync_all()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench::space_manifest::fixtures::temp_path;
    use std::cell::RefCell;

    fn lock_file(path: &Path) -> File {
        OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(sibling(
                path.parent().unwrap(),
                path.file_name().unwrap(),
                ".lock",
            ))
            .unwrap()
    }

    fn assert_no_temp(path: &Path) {
        assert!(fs::read_dir(path.parent().unwrap())
            .unwrap()
            .all(|entry| !entry
                .unwrap()
                .file_name()
                .to_string_lossy()
                .contains(".tmp.")));
    }

    #[test]
    fn contention_is_typed_and_preserves_target_without_running_check() {
        let path = temp_path("busy");
        fs::write(&path, b"old").unwrap();
        let held = lock_file(&path);
        held.try_lock().unwrap();
        let error = publish(&path, b"new", |_| {
            panic!("check must run under acquired lock")
        })
        .unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::WouldBlock);
        assert!(error.get_ref().unwrap().is::<fs::TryLockError>());
        assert_eq!(fs::read(&path).unwrap(), b"old");
        assert_no_temp(&path);
        drop(held);
        publish(&path, b"new", |_| Ok(())).unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"new");
    }

    #[test]
    fn equivalent_parent_paths_contend_on_the_same_inode() {
        let path = temp_path("parent_alias");
        let held = lock_file(&path);
        held.try_lock().unwrap();
        let alias = path
            .parent()
            .unwrap()
            .join(".")
            .join(path.file_name().unwrap());
        assert_eq!(
            publish(&alias, b"new", |_| Ok(())).unwrap_err().kind(),
            io::ErrorKind::WouldBlock
        );
        assert!(!path.exists());
    }

    #[test]
    fn unique_owned_temporaries_do_not_collide_in_one_process() {
        let path = temp_path("temp_unique");
        let first =
            PendingFile::create(path.parent().unwrap(), path.file_name().unwrap(), &SystemIo)
                .unwrap();
        let second =
            PendingFile::create(path.parent().unwrap(), path.file_name().unwrap(), &SystemIo)
                .unwrap();
        assert_ne!(first.path, second.path);
        assert!(first.path.exists() && second.path.exists());
        drop(first);
        drop(second);
        assert_no_temp(&path);
    }

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum Failure {
        None,
        Create,
        Write,
        FileSync,
        Rename,
        ParentSync,
    }

    struct FaultIo<'a> {
        failure: Failure,
        target: &'a Path,
        calls: RefCell<Vec<&'static str>>,
    }

    impl FaultIo<'_> {
        fn step(&self, label: &'static str, failure: Failure) -> io::Result<()> {
            let other = lock_file(self.target);
            assert!(matches!(
                other.try_lock(),
                Err(fs::TryLockError::WouldBlock)
            ));
            self.calls.borrow_mut().push(label);
            if self.failure == failure {
                Err(io::Error::other(format!("injected {label}")))
            } else {
                Ok(())
            }
        }
    }

    impl PublicationIo for FaultIo<'_> {
        fn create(&self, path: &Path) -> io::Result<File> {
            self.step("create", Failure::Create)?;
            SystemIo.create(path)
        }
        fn write(&self, file: &mut File, bytes: &[u8]) -> io::Result<()> {
            if self.failure == Failure::Write {
                file.write_all(&bytes[..bytes.len() / 2])?;
            }
            self.step("write", Failure::Write)?;
            SystemIo.write(file, bytes)
        }
        fn sync_file(&self, file: &File) -> io::Result<()> {
            self.step("file_sync", Failure::FileSync)?;
            SystemIo.sync_file(file)
        }
        fn rename(&self, source: &Path, target: &Path) -> io::Result<()> {
            self.step("rename", Failure::Rename)?;
            SystemIo.rename(source, target)
        }
        fn sync_parent(&self, file: &File) -> io::Result<()> {
            self.step("parent_sync", Failure::ParentSync)?;
            SystemIo.sync_parent(file)
        }
    }

    #[test]
    fn pre_rename_failures_preserve_old_or_absent_targets_and_cleanup() {
        for existing in [false, true] {
            for failure in [
                Failure::Create,
                Failure::Write,
                Failure::FileSync,
                Failure::Rename,
            ] {
                let path = temp_path("failure");
                if existing {
                    fs::write(&path, b"old").unwrap();
                }
                let ops = FaultIo {
                    failure,
                    target: &path,
                    calls: RefCell::default(),
                };
                let error =
                    publish_with(&path, b"complete new bytes", |_| Ok(()), &ops).unwrap_err();
                assert!(error.to_string().starts_with("injected"));
                if existing {
                    assert_eq!(fs::read(&path).unwrap(), b"old");
                } else {
                    assert!(!path.exists());
                }
                assert_no_temp(&path);
                lock_file(&path).try_lock().unwrap();
            }
        }
    }

    #[test]
    fn parent_sync_failure_keeps_complete_published_bytes_and_returns_error() {
        let path = temp_path("parent_sync_failure");
        fs::write(&path, b"old").unwrap();
        let ops = FaultIo {
            failure: Failure::ParentSync,
            target: &path,
            calls: RefCell::default(),
        };
        let error = publish_with(&path, b"complete new bytes", |_| Ok(()), &ops).unwrap_err();
        assert!(error.to_string().contains("parent_sync"));
        assert_eq!(fs::read(&path).unwrap(), b"complete new bytes");
        assert_eq!(
            *ops.calls.borrow(),
            ["create", "write", "file_sync", "rename", "parent_sync"]
        );
        assert_no_temp(&path);
        lock_file(&path).try_lock().unwrap();
    }

    #[test]
    fn success_holds_lock_through_file_and_directory_sync() {
        let path = temp_path("ordered_success");
        let ops = FaultIo {
            failure: Failure::None,
            target: &path,
            calls: RefCell::default(),
        };
        publish_with(&path, b"complete", |_| Ok(()), &ops).unwrap();
        assert_eq!(
            *ops.calls.borrow(),
            ["create", "write", "file_sync", "rename", "parent_sync"]
        );
        assert_no_temp(&path);
        lock_file(&path).try_lock().unwrap();
    }

    #[test]
    fn new_nested_parent_can_be_published_durably() {
        let root = temp_path("nested_parent");
        let path = root.parent().unwrap().join("new/nested/manifest.json");
        publish(&path, b"complete", |_| Ok(())).unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"complete");
        assert_no_temp(&path);
    }

    #[cfg(unix)]
    #[test]
    fn destination_lock_inode_is_permanent_across_publications() {
        use std::os::unix::fs::MetadataExt;
        let path = temp_path("stable_lock");
        publish(&path, b"one", |_| Ok(())).unwrap();
        let inode = lock_file(&path).metadata().unwrap().ino();
        publish(&path, b"two", |_| Ok(())).unwrap();
        assert_eq!(lock_file(&path).metadata().unwrap().ino(), inode);
    }
}
