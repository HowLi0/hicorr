//! Writing a file without ever leaving a half-written one behind.
//!
//! `project.json`, `ui_layout.json` and `calculation.json` are all saved the same
//! way: write a sibling temporary file, then `rename` it over the target. The
//! rename is atomic within a directory on both Windows and Unix, so a reader
//! sees either the whole old file or the whole new one -- never a truncated
//! mixture, which is what a plain `fs::write` over an existing file gives you
//! when the process dies halfway.
//!
//! This lives in one place because there were two copies of it and a third was
//! about to be written. The copies had already drifted: one of them built the
//! temporary name with `Path::with_extension`, which silently does the wrong
//! thing for a path that has no extension, and the other handled that case. A
//! save path is the last place to find out which copy you called.
//!
//! # Why the failure names the path
//!
//! The caller has a different error variant for "could not write the temporary
//! file" and "could not rename it into place", because the two mean different
//! things to whoever reads the message: the first says the directory is not
//! writable, the second says something is holding the target open. So the
//! helper hands back the path that failed along with the OS error, and the
//! caller wraps it.
//!
//! # What is deliberately *not* cleaned up
//!
//! A failed rename leaves the temporary file behind. That is on purpose: at that
//! point it holds the only copy of whatever the user just edited, and deleting
//! it to tidy up would be throwing away their work to keep a directory listing
//! short. Every caller's test asserts the file is left alone.

use std::fs;
use std::path::{Path, PathBuf};

/// Suffix of the temporary file a save goes through.
///
/// Not a dotfile: on Windows a leading dot means nothing, and the temporary
/// name has to be recognisable as ours by a human looking at the directory.
pub(crate) const TEMP_SUFFIX: &str = ".tmp";

/// The temporary path a save to `path` goes through.
///
/// `project.json` becomes `project.json.tmp`. A path with no extension --
/// `.hicorr` and the like -- becomes `.hicorr.tmp` rather than the `.tmp` that
/// `Path::with_extension` would produce, because that would put every
/// extension-less file in the directory in line for the same temporary name.
fn temp_path(path: &Path) -> PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(TEMP_SUFFIX);
    path.with_file_name(name)
}

/// Write `text` to `path` atomically, replacing whatever is there.
///
/// The parent directory must exist. Returns the path that failed, and why.
pub(crate) fn write(path: &Path, text: &str) -> Result<(), (PathBuf, std::io::Error)> {
    let temp = temp_path(path);

    if let Err(source) = fs::write(&temp, text.as_bytes()) {
        return Err((temp, source));
    }

    if let Err(source) = fs::rename(&temp, path) {
        return Err((path.to_path_buf(), source));
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_temporary_name_keeps_the_extension() {
        assert_eq!(
            temp_path(Path::new("C:/p/project.json")),
            PathBuf::from("C:/p/project.json.tmp")
        );
        assert_eq!(
            temp_path(Path::new("C:/p/calculation.json")),
            PathBuf::from("C:/p/calculation.json.tmp")
        );
    }

    #[test]
    fn an_extension_less_name_still_gets_a_distinct_temporary() {
        // `with_extension` would turn `.hicorr` into `.tmp`, which collides with
        // every other extension-less file in the directory.
        assert_eq!(
            temp_path(Path::new("C:/p/.hicorr")),
            PathBuf::from("C:/p/.hicorr.tmp")
        );
        assert_eq!(
            temp_path(Path::new("C:/p/notes")),
            PathBuf::from("C:/p/notes.tmp")
        );
    }

    #[test]
    fn a_write_replaces_the_target_and_leaves_no_temporary() {
        let dir = crate::testutil::scratch_dir("hicorr-atomic", "replace");
        let path = dir.join("thing.json");

        write(&path, "{\"first\":1}").expect("first write");
        assert_eq!(fs::read_to_string(&path).unwrap(), "{\"first\":1}");

        write(&path, "{\"second\":2}").expect("second write");
        assert_eq!(fs::read_to_string(&path).unwrap(), "{\"second\":2}");
        assert!(
            !dir.join("thing.json.tmp").exists(),
            "the temporary file was left behind"
        );

        fs::remove_dir_all(&dir).expect("clean up");
    }

    #[test]
    fn a_write_into_a_missing_directory_names_the_temporary_file() {
        let dir = crate::testutil::scratch_dir("hicorr-atomic", "missing").join("nope");
        let path = dir.join("thing.json");

        let (failed, source) = write(&path, "{}").expect_err("no such directory");
        assert_eq!(failed, dir.join("thing.json.tmp"));
        assert_eq!(source.kind(), std::io::ErrorKind::NotFound);
    }
}
