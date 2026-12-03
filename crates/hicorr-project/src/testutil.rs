//! Helpers the tests in this crate share.
//!
//! Only compiled for tests. There is exactly one of these because there were
//! five: every module's test block had grown its own copy of "a directory under
//! the system temp dir, named after this crate, this test and this thread, with
//! any leftovers from a previous run removed first". The copies differed in
//! whether they created the directory, which is the kind of difference that
//! turns into a test that passes alone and fails in a full run.
//!
//! # Why the name carries the thread id
//!
//! `cargo test` runs the tests in one process across several threads, and two
//! tests in the same module that both ask for `"round-trip"` would otherwise
//! share a directory and delete each other's files. The thread id makes the
//! name unique without requiring the caller to think about it, and the process
//! id keeps two `cargo test` runs on the same machine apart.
//!
//! # Why the leftovers are removed
//!
//! A test that failed halfway leaves its directory behind. Reusing that
//! directory would let a stale file make the next run pass or fail for a reason
//! that has nothing to do with the code, so it is deleted on the way in. The
//! directory is then created, so that a caller can write into it immediately.

use std::path::PathBuf;

/// A clean scratch directory for one test.
///
/// `prefix` groups the directories by module (`hicorr-seq`, `hicorr-io`, ...);
/// `tag` names the individual test. The directory is created, and anything left
/// under the same name by an earlier run is removed first.
pub(crate) fn scratch_dir(prefix: &str, tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "{prefix}-{tag}-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create the scratch directory");
    dir
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_scratch_directory_exists_and_is_empty() {
        let dir = scratch_dir("hicorr-testutil", "empty");
        assert!(dir.is_dir(), "{} was not created", dir.display());
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);

        std::fs::write(dir.join("leftover"), b"x").unwrap();
        let again = scratch_dir("hicorr-testutil", "empty");
        assert_eq!(again, dir, "the same tag must name the same directory");
        assert_eq!(
            std::fs::read_dir(&dir).unwrap().count(),
            0,
            "a leftover from the previous run survived"
        );

        std::fs::remove_dir_all(&dir).expect("clean up");
    }

    #[test]
    fn different_tags_do_not_collide() {
        let one = scratch_dir("hicorr-testutil", "one");
        let two = scratch_dir("hicorr-testutil", "two");
        assert_ne!(one, two);

        std::fs::remove_dir_all(&one).expect("clean up");
        std::fs::remove_dir_all(&two).expect("clean up");
    }
}
