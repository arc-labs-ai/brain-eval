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
