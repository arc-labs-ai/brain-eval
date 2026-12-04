//! Exclusive, same-directory publication of a manifest snapshot.

use std::ffi::{OsStr, OsString};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

pub fn read_snapshot(path: &Path) -> io::Result<Vec<u8>> {
    validate_namespace(path)?;
    let resolved = fs::canonicalize(path)?;
    validate_namespace(&resolved)?;
    fs::read(resolved)
}

pub fn publish(
    path: &Path,
    bytes: &[u8],
    check_existing: impl FnOnce(&Path) -> io::Result<()>,
) -> io::Result<()> {
    publish_with(path, bytes, check_existing, &SystemIo)
}

const RESERVED_PREFIX: &[u8] = b".brn0-pub-";

fn lock_path(parent: &Path, filename: &OsStr) -> PathBuf {
    let mut name = OsString::from(".brn0-pub-lock-");
    // No suffix: the directory's filename-equivalence rules apply to the raw name.
    name.push(filename);
    parent.join(name)
}

fn validate_namespace(path: &Path) -> io::Result<()> {
    for component in path.components() {
        let bytes = component.as_os_str().as_encoded_bytes();
        if bytes
            .get(..RESERVED_PREFIX.len())
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case(RESERVED_PREFIX))
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "manifest path uses reserved publication namespace",
            ));
        }
    }
    Ok(())
}

fn refuse_symlink(path: &Path) -> io::Result<()> {
    match fs::symlink_metadata(path) {
        Ok(metadata) if metadata.file_type().is_symlink() => Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "manifest destination or control path is a symlink",
        )),
        Ok(_) => Ok(()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error),
    }
}

// Resolve existing parent aliases before creating any directories or artifacts.
fn validate_resolved_parent(parent: &Path, filename: &OsStr) -> io::Result<()> {
    let mut existing = parent;
    let mut missing = Vec::new();
    loop {
        match fs::canonicalize(existing) {
            Ok(mut resolved) => {
                for name in missing.iter().rev() {
                    resolved.push(name);
                }
                return validate_namespace(&resolved.join(filename));
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                let name = existing.file_name().ok_or(error)?;
                missing.push(name);
                existing = existing
                    .parent()
                    .filter(|p| !p.as_os_str().is_empty())
                    .unwrap_or(Path::new("."));
            }
            Err(error) => return Err(error),
        }
    }
}

/// Persist ancestor entries even when another writer created them or a prior
/// attempt failed. A different filesystem's containing mount is not synced.
fn sync_ancestry(parent: &Path, ops: &impl PublicationIo) -> io::Result<()> {
    let device = ops.device(parent)?;
    let mut cursor = parent;
    loop {
        if ops.device(cursor)? != device {
            return Ok(());
        }
        ops.sync_ancestor(cursor)?;
        match cursor.parent() {
            Some(ancestor) => cursor = ancestor,
            None => return Ok(()),
        }
    }
}

struct PendingFile {
    path: PathBuf,
    file: File,
}

impl PendingFile {
    fn create(parent: &Path, ops: &impl PublicationIo) -> io::Result<Self> {
        let mut remaining = 8;
        loop {
            let path = parent.join(format!(".brn0-pub-tmp-{}", uuid::Uuid::now_v7()));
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
    validate_namespace(path)?;
    refuse_symlink(path)?;
    validate_resolved_parent(parent, filename)?;
    ops.prepare_parent(parent)?;
    let parent = fs::canonicalize(parent)?;
    validate_namespace(&parent.join(filename))?;
    refuse_symlink(&parent.join(filename))?;
    let control = lock_path(&parent, filename);
    refuse_symlink(&control)?;
    let directory = File::open(&parent)?;
    let target = parent.join(filename);
    // This inode persists across publications, including failed ones. Removing
    // it could let another writer acquire a different lock for the same target.
    let lock = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(control)?;
    match lock.try_lock() {
        Ok(()) => {}
        Err(error @ fs::TryLockError::WouldBlock) => {
            return Err(io::Error::new(io::ErrorKind::WouldBlock, error))
        }
        Err(fs::TryLockError::Error(error)) => return Err(error),
    }
    check_existing(&target)?;
    sync_ancestry(&parent, ops)?;
    let mut pending = PendingFile::create(&parent, ops)?;
    ops.write(&mut pending.file, bytes)?;
    ops.sync_file(&pending.file)?;
    ops.rename(&pending.path, &target)?;
    // An error here can leave the complete new manifest visible. It must not
    // trigger a rollback or be reported as a durable successful publication.
    ops.sync_parent(&directory)?;
    Ok(())
}

trait PublicationIo {
    fn prepare_parent(&self, parent: &Path) -> io::Result<()> {
        fs::create_dir_all(parent)
    }
    fn device(&self, path: &Path) -> io::Result<u64> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            Ok(fs::metadata(path)?.dev())
        }
        #[cfg(not(unix))]
        {
            let _ = path;
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "durable manifest publication requires Unix filesystem device identity",
            ))
        }
    }
    fn sync_ancestor(&self, path: &Path) -> io::Result<()> {
        File::open(path)?.sync_all()
    }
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

struct SystemIo;
impl PublicationIo for SystemIo {}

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
            .open(lock_path(path.parent().unwrap(), path.file_name().unwrap()))
            .unwrap()
    }

    fn assert_no_temp(path: &Path) {
        assert!(fs::read_dir(path.parent().unwrap())
            .unwrap()
            .all(|entry| !entry
                .unwrap()
                .file_name()
                .to_string_lossy()
                .starts_with(".brn0-pub-tmp-")));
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
        let first = PendingFile::create(path.parent().unwrap(), &SystemIo).unwrap();
        let second = PendingFile::create(path.parent().unwrap(), &SystemIo).unwrap();
        assert_ne!(first.path, second.path);
        assert!(first.path.exists() && second.path.exists());
        drop(first);
        drop(second);
        assert_no_temp(&path);
    }

    #[test]
    fn reserved_targets_never_replace_locks_or_owned_temporaries() {
        let path = temp_path("reserved");
        let control = lock_path(path.parent().unwrap(), path.file_name().unwrap());
        for existing in [false, true] {
            if existing {
                fs::write(&control, b"valid prior artifact").unwrap();
            }
            assert_eq!(
                publish(&control, b"replace", |_| panic!("reserved target checked"))
                    .unwrap_err()
                    .kind(),
                io::ErrorKind::InvalidInput
            );
            if existing {
                assert_eq!(fs::read(&control).unwrap(), b"valid prior artifact");
            } else {
                assert!(!control.exists());
            }
        }
        let held = lock_file(&path);
        held.try_lock().unwrap();
        assert_eq!(
            publish(&control, b"replace", |_| Ok(()))
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidInput
        );
        assert_eq!(
            publish(&path, b"data", |_| Ok(())).unwrap_err().kind(),
            io::ErrorKind::WouldBlock
        );
        let pending = PendingFile::create(path.parent().unwrap(), &SystemIo).unwrap();
        assert_eq!(
            publish(&pending.path, b"replace", |_| Ok(()))
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidInput
        );
        assert!(pending.path.exists());
        drop(pending);
        drop(held);
        publish(&path, b"data", |_| Ok(())).unwrap();
        assert_eq!(
            publish(&control, b"replace", |_| Ok(()))
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidInput
        );
        assert_eq!(fs::read(&path).unwrap(), b"data");
        let upper = path.parent().unwrap().join(".BRN0-PUB-TMP-case");
        assert_eq!(
            publish(&upper, b"bad", |_| Ok(())).unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
        assert!(!upper.exists());
    }

    #[cfg(unix)]
    #[test]
    fn symlink_destinations_controls_and_reserved_parent_aliases_are_refused() {
        use std::os::unix::fs::symlink;
        let path = temp_path("symlinks");
        let root = path.parent().unwrap();
        let data = root.join("data");
        fs::write(&data, b"old").unwrap();
        symlink(&data, &path).unwrap();
        assert_eq!(
            publish(&path, b"new", |_| Ok(())).unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
        fs::remove_file(&path).unwrap();
        symlink(&data, lock_path(root, path.file_name().unwrap())).unwrap();
        assert_eq!(
            publish(&path, b"new", |_| Ok(())).unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
        let reserved = root.join(".brn0-pub-tmp-directory");
        fs::create_dir(&reserved).unwrap();
        let alias = root.join("alias");
        symlink(&reserved, &alias).unwrap();
        assert_eq!(
            publish(&alias.join("missing/data"), b"new", |_| Ok(()))
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidInput
        );
        assert!(!reserved.join("missing").exists());
        assert_eq!(fs::read(data).unwrap(), b"old");
    }

    #[test]
    fn long_artifact_name_failure_preserves_existing_target() {
        let path = temp_path("long_name");
        let target = path.parent().unwrap().join("x".repeat(250));
        fs::write(&target, b"old").unwrap();
        assert!(publish(&target, b"new", |_| Ok(())).is_err());
        assert_eq!(fs::read(target).unwrap(), b"old");
        assert_no_temp(&path);
    }

    #[cfg(unix)]
    #[test]
    fn native_equivalent_names_share_control_inode_when_supported() {
        use std::os::unix::fs::MetadataExt;
        let path = temp_path("native_alias");
        let parent = path.parent().unwrap();
        for (first, second) in [("CaseAlias", "casealias"), ("caf\u{e9}", "cafe\u{301}")] {
            let first = parent.join(first);
            let second = parent.join(second);
            fs::write(&first, b"data").unwrap();
            if second.exists()
                && fs::metadata(&first).unwrap().ino() == fs::metadata(&second).unwrap().ino()
            {
                let held = lock_file(&first);
                held.try_lock().unwrap();
                assert_eq!(
                    publish(&second, b"new", |_| Ok(())).unwrap_err().kind(),
                    io::ErrorKind::WouldBlock
                );
            }
        }
    }

    struct DirectoryIo<'a> {
        stop_before: Option<&'a Path>,
        failure: Option<&'a Path>,
        device_error: bool,
        calls: RefCell<Vec<PathBuf>>,
    }

    impl PublicationIo for DirectoryIo<'_> {
        fn device(&self, path: &Path) -> io::Result<u64> {
            if self.device_error {
                return Err(io::Error::other("injected device lookup"));
            }
            Ok(if self.stop_before == Some(path) { 2 } else { 1 })
        }
        fn sync_ancestor(&self, path: &Path) -> io::Result<()> {
            self.calls.borrow_mut().push(path.to_owned());
            if self.failure == Some(path) {
                return Err(io::Error::other("injected ancestor sync"));
            }
            Ok(())
        }
        fn create(&self, path: &Path) -> io::Result<File> {
            assert!(
                !self.calls.borrow().is_empty(),
                "ancestry must precede tempfile"
            );
            SystemIo.create(path)
        }
    }

    #[test]
    fn existing_parents_retry_the_complete_ancestor_chain_after_failure() {
        let path = temp_path("ancestor_retry");
        let path = path.parent().unwrap().join("new/nested/data");
        let parent = path.parent().unwrap();
        let stop = parent.parent().unwrap().parent().unwrap().to_owned();
        let failure = parent.parent().unwrap().to_owned();
        let first = DirectoryIo {
            stop_before: Some(&stop),
            failure: Some(&failure),
            device_error: false,
            calls: RefCell::default(),
        };
        assert!(publish_with(&path, b"new", |_| Ok(()), &first).is_err());
        assert!(!path.exists());
        assert_no_temp(&path);
        assert_eq!(*first.calls.borrow(), [parent.to_owned(), failure.clone()]);
        fs::write(&path, b"old").unwrap();
        assert!(publish_with(&path, b"new", |_| Ok(()), &first).is_err());
        assert_eq!(fs::read(&path).unwrap(), b"old");
        let retry = DirectoryIo {
            failure: None,
            calls: RefCell::default(),
            ..first
        };
        publish_with(&path, b"new", |_| Ok(()), &retry).unwrap();
        assert_eq!(*retry.calls.borrow(), [parent.to_owned(), failure]);
        assert_eq!(fs::read(&path).unwrap(), b"new");
    }

    #[test]
    fn ancestor_walk_stops_at_device_boundary_or_root_and_propagates_lookup_failure() {
        let calls = DirectoryIo {
            stop_before: Some(Path::new("/a")),
            failure: None,
            device_error: false,
            calls: RefCell::default(),
        };
        sync_ancestry(Path::new("/a/b/c"), &calls).unwrap();
        assert_eq!(
            *calls.calls.borrow(),
            [PathBuf::from("/a/b/c"), PathBuf::from("/a/b")]
        );
        let root = DirectoryIo {
            stop_before: None,
            calls: RefCell::default(),
            ..calls
        };
        sync_ancestry(Path::new("/a"), &root).unwrap();
        assert_eq!(
            *root.calls.borrow(),
            [PathBuf::from("/a"), PathBuf::from("/")]
        );
        let failing = DirectoryIo {
            device_error: true,
            calls: RefCell::default(),
            ..root
        };
        assert!(sync_ancestry(Path::new("/a"), &failing).is_err());
        assert!(failing.calls.borrow().is_empty());
    }

    #[test]
    fn another_creator_paused_after_mkdir_cannot_skip_ancestor_durability() {
        use std::sync::mpsc;
        struct PausedCreator {
            ready: mpsc::Sender<()>,
            resume: mpsc::Receiver<()>,
        }
        impl PublicationIo for PausedCreator {
            fn prepare_parent(&self, parent: &Path) -> io::Result<()> {
                fs::create_dir_all(parent)?;
                self.ready.send(()).unwrap();
                self.resume.recv().unwrap();
                Ok(())
            }
        }
        let path = temp_path("paused_creator");
        let path = path.parent().unwrap().join("new/nested/data");
        let first_path = path.clone();
        let (ready_tx, ready_rx) = mpsc::channel();
        let (resume_tx, resume_rx) = mpsc::channel();
        let creator = std::thread::spawn(move || {
            publish_with(
                &first_path,
                b"first",
                |_| Ok(()),
                &PausedCreator {
                    ready: ready_tx,
                    resume: resume_rx,
                },
            )
        });
        ready_rx.recv().unwrap();
        let parent = path.parent().unwrap();
        let stop = parent.parent().unwrap().parent().unwrap();
        let second = DirectoryIo {
            stop_before: Some(stop),
            failure: None,
            device_error: false,
            calls: RefCell::default(),
        };
        let result = publish_with(&path, b"second", |_| Ok(()), &second);
        // Always release and join the creator before assertions can panic.
        resume_tx.send(()).unwrap();
        let first_result = creator.join().unwrap();
        result.unwrap();
        first_result.unwrap();
        assert_eq!(
            *second.calls.borrow(),
            [parent.to_owned(), parent.parent().unwrap().to_owned()]
        );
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
