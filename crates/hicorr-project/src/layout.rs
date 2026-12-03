//! Where a project's files live.
//!
//! Every path a project owns is derived from one root directory, and every
//! derivation goes through [`ProjectLayout`]. Nothing else in the workspace is
//! allowed to `join("results")` by hand: a stray `PathBuf::join` somewhere in
//! the export code is how a project ends up writing half its output next to the
//! images and half of it into `results/`, and then failing to find it again.
//!
//! The layout D-001 creates when "创建目录结构" is ticked:
//!
//! ```text
//! <root>/
//! ├── project.json      the manifest -- see `crate::io`
//! ├── calculation.json  the correlation parameters -- see `crate::calculation`
//! ├── ui_layout.json    the window arrangement -- see `crate::ui_layout`
//! ├── images/           imported sequences and acquired frames
//! ├── calib/            calibration files and detected-target caches
//! ├── results/          CSV tables, maps, point clouds
//! ├── reports/          generated HTML/PDF reports
//! └── logs/             per-run logs
//! ```

use std::path::{Path, PathBuf};

/// The name of the subdirectory holding imported and acquired frames.
pub const IMAGES_DIR: &str = "images";

/// The name of the subdirectory holding calibration files.
pub const CALIB_DIR: &str = "calib";

/// The name of the subdirectory holding result tables and maps.
pub const RESULTS_DIR: &str = "results";

/// The name of the subdirectory holding generated reports.
pub const REPORTS_DIR: &str = "reports";

/// The name of the subdirectory holding per-run logs.
pub const LOGS_DIR: &str = "logs";

/// Every subdirectory [`ProjectLayout::create_dirs`] makes, in creation order.
pub const SUBDIRS: [&str; 5] = [IMAGES_DIR, CALIB_DIR, RESULTS_DIR, REPORTS_DIR, LOGS_DIR];

/// Path resolution for one project root.
///
/// Cheap to clone and holds no state beyond the root, so it is passed by value
/// into tasks rather than shared behind a lock.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ProjectLayout {
    root: PathBuf,
}

impl ProjectLayout {
    /// Wrap an existing directory.
    ///
    /// Does not touch the file system -- constructing a layout for a project
    /// that is only being *described* (a recent-files entry, a path typed into
    /// D-002 that does not exist yet) must not fail or create anything. Call
    /// [`ProjectLayout::create_dirs`] when you actually mean to write.
    pub fn new(root: impl Into<PathBuf>) -> Self {
        ProjectLayout { root: root.into() }
    }

    /// The project root.
    #[inline]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// `project.json`.
    #[inline]
    pub fn manifest(&self) -> PathBuf {
        self.root.join(crate::MANIFEST_NAME)
    }

    /// `ui_layout.json` -- the window arrangement, see [`crate::ui_layout`].
    #[inline]
    pub fn ui_layout(&self) -> PathBuf {
        self.root.join(crate::ui_layout::LAYOUT_NAME)
    }

    /// `calculation.json` -- the correlation parameters, see
    /// [`crate::calculation`].
    #[inline]
    pub fn calculation(&self) -> PathBuf {
        self.root.join(crate::calculation::CALCULATION_NAME)
    }

    /// `images/`.
    #[inline]
    pub fn images_dir(&self) -> PathBuf {
        self.root.join(IMAGES_DIR)
    }

    /// `calib/`.
    #[inline]
    pub fn calibration_dir(&self) -> PathBuf {
        self.root.join(CALIB_DIR)
    }

    /// `results/`.
    #[inline]
    pub fn results_dir(&self) -> PathBuf {
        self.root.join(RESULTS_DIR)
    }

    /// `reports/`.
    #[inline]
    pub fn reports_dir(&self) -> PathBuf {
        self.root.join(REPORTS_DIR)
    }

    /// `logs/`.
    #[inline]
    pub fn logs_dir(&self) -> PathBuf {
        self.root.join(LOGS_DIR)
    }

    /// A subdirectory by name, without validating that it is one of [`SUBDIRS`].
    ///
    /// The escape hatch for paths the user picked themselves (an external image
    /// directory referenced by a sequence, say) while still keeping them
    /// relative to the project when that is possible.
    #[inline]
    pub fn join(&self, rel: impl AsRef<Path>) -> PathBuf {
        self.root.join(rel)
    }

    /// Create the root and every subdirectory, idempotently.
    ///
    /// Succeeds if they already exist, so re-running "create directory
    /// structure" on an existing project is a no-op rather than an error.
    pub fn create_dirs(&self) -> std::io::Result<()> {
        std::fs::create_dir_all(&self.root)?;
        for sub in SUBDIRS {
            std::fs::create_dir_all(self.root.join(sub))?;
        }
        Ok(())
    }

    /// `true` when `project.json` exists under the root.
    ///
    /// A directory with images but no manifest is not a project -- it is a
    /// directory that happens to contain images, and opening it should offer to
    /// create a project rather than silently invent one.
    pub fn is_initialised(&self) -> bool {
        self.manifest().is_file()
    }

    /// Express `path` relative to the root, when it is inside it.
    ///
    /// Project files store paths **relative** wherever they can, so a project
    /// directory can be moved, copied or checked in without breaking. `None`
    /// means the path is outside the root and has to be stored absolute.
    pub fn relativise(&self, path: impl AsRef<Path>) -> Option<PathBuf> {
        path.as_ref()
            .strip_prefix(&self.root)
            .ok()
            .map(Path::to_path_buf)
    }

    /// Resolve a stored path against the root.
    ///
    /// Absolute paths are returned unchanged, which is how an external image
    /// directory survives a round trip. This is the inverse of
    /// [`ProjectLayout::relativise`] and the two are tested together.
    pub fn resolve(&self, stored: impl AsRef<Path>) -> PathBuf {
        let stored = stored.as_ref();
        if stored.is_absolute() {
            stored.to_path_buf()
        } else {
            self.root.join(stored)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subdirectories_match_dialog_d001() {
        let layout = ProjectLayout::new("C:/tmp/proj");
        assert_eq!(layout.manifest(), PathBuf::from("C:/tmp/proj/project.json"));
        assert_eq!(
            layout.calculation(),
            PathBuf::from("C:/tmp/proj/calculation.json")
        );
        assert_eq!(
            layout.ui_layout(),
            PathBuf::from("C:/tmp/proj/ui_layout.json")
        );
        assert_eq!(layout.images_dir(), PathBuf::from("C:/tmp/proj/images"));
        assert_eq!(layout.calibration_dir(), PathBuf::from("C:/tmp/proj/calib"));
        assert_eq!(layout.results_dir(), PathBuf::from("C:/tmp/proj/results"));
        assert_eq!(layout.reports_dir(), PathBuf::from("C:/tmp/proj/reports"));
        assert_eq!(layout.logs_dir(), PathBuf::from("C:/tmp/proj/logs"));
    }

    #[test]
    fn relativise_and_resolve_are_inverses() {
        let layout = ProjectLayout::new("C:/tmp/proj");
        let inside = layout.results_dir().join("frame_0001.csv");
        let rel = layout.relativise(&inside).expect("path is inside the root");
        assert_eq!(rel, PathBuf::from("results/frame_0001.csv"));
        assert_eq!(layout.resolve(&rel), inside);
    }

    #[test]
    fn paths_outside_the_root_stay_absolute() {
        let layout = ProjectLayout::new("C:/tmp/proj");
        let outside = PathBuf::from("D:/data/left");
        assert!(layout.relativise(&outside).is_none());
        assert_eq!(layout.resolve(&outside), outside);
    }

    #[test]
    fn creating_directories_is_idempotent() {
        let dir = crate::testutil::scratch_dir("hicorr-layout", "idempotent");
        let layout = ProjectLayout::new(&dir);

        assert!(!layout.is_initialised());
        layout.create_dirs().expect("first create");
        for sub in SUBDIRS {
            assert!(dir.join(sub).is_dir(), "{sub} was not created");
        }
        // Second call must not fail on the already-present directories.
        layout.create_dirs().expect("second create");
        assert!(!layout.is_initialised(), "no manifest was written");

        std::fs::write(layout.manifest(), b"{}").expect("write manifest");
        assert!(layout.is_initialised());

        std::fs::remove_dir_all(&dir).expect("clean up");
    }
}
