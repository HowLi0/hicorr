//! `ui_layout.json` -- where the panels were the last time the project was open.
//!
//! D-068 lists "随项目保存布局" as a checkbox, and the design stores the result
//! next to `project.json` rather than in the user's global config. That is the
//! right place for it: a project set up for stereo reconstruction wants the
//! stereo viewports, and the same person's 2D project does not. Putting the
//! layout in the project means switching projects switches arrangements, and
//! handing someone a project hands them a window that is already set up.
//!
//! # Why `docks` is an opaque [`serde_json::Value`]
//!
//! The dock tree belongs to `egui_dock`, and this crate is deliberately free of
//! GUI dependencies -- see the crate docs. So the tree is stored as-is, and the
//! meaning of the bytes belongs to whoever wrote them.
//!
//! That sounds like a fudge, and it would be if this crate ever tried to *read*
//! the tree. It does not: it stores, returns and deletes. The one thing it does
//! insist on is the `schema` field, so that a layout written by a newer build is
//! recognised as such instead of being half-understood.
//!
//! # Why a broken layout must never stop a project from opening
//!
//! A window arrangement is the least valuable thing in a project directory. If
//! `ui_layout.json` is truncated, hand-edited into nonsense, or written by a
//! build that named a tab differently, the correct outcome is a default window
//! and a line in the log -- never a refusal to open the project. Callers get
//! [`UiLayout::load`] returning a `Result` precisely so they can log the reason
//! and fall back, and [`UiLayout::load_or_default`] for when they cannot be
//! bothered. Nothing here ever writes a partial file: the save is atomic, for
//! the same reason `project.json`'s is.

use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::layout::ProjectLayout;

/// The file name a project's window arrangement is stored under.
pub const LAYOUT_NAME: &str = "ui_layout.json";

/// Version of the `ui_layout.json` schema this build reads and writes.
///
/// Separate from [`crate::SCHEMA_VERSION`] on purpose. The two files change for
/// different reasons -- a new correlation parameter moves `project.json`, a new
/// viewport moves this -- and tying them together would force a migration of one
/// every time the other changed.
pub const LAYOUT_SCHEMA_VERSION: u32 = 1;

/// The arrangement of the main window.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UiLayout {
    /// Version of the schema this file was written with.
    ///
    /// First field, for the same reason as in `project.json`.
    pub schema: u32,
    /// Which D-068 preset the arrangement came from, if it came from one.
    ///
    /// `None` means the user has rearranged things by hand since. Kept as a
    /// string rather than an enum so that a layout naming a preset this build
    /// does not have is a *stale label*, not a parse failure -- the tree below
    /// still describes a perfectly good window.
    pub preset: Option<String>,
    /// Whether the bottom dock is showing.
    ///
    /// Not derivable from `docks`: closing the last tab in the bottom dock and
    /// hiding the dock entirely are different states, and the second one has to
    /// survive a restart or the log panel reappears every time.
    #[serde(default)]
    pub bottom_dock_visible: bool,
    /// The dock trees, as written by the GUI.
    ///
    /// Opaque to this crate -- see the module docs.
    pub docks: serde_json::Value,
}

impl UiLayout {
    /// A layout at the current schema version.
    pub fn new(docks: serde_json::Value) -> Self {
        UiLayout {
            schema: LAYOUT_SCHEMA_VERSION,
            preset: None,
            bottom_dock_visible: false,
            docks,
        }
    }

    /// Load `<root>/ui_layout.json`.
    ///
    /// Returns [`LayoutError::Missing`] when the file is not there, which is the
    /// ordinary state of a project nobody has opened yet and should not be
    /// reported as a problem.
    pub fn load(root: impl AsRef<Path>) -> Result<Self, LayoutError> {
        let path = ProjectLayout::new(root.as_ref()).ui_layout();

        // Matched rather than `map_err`-ed, for the same reason as in `io`: the
        // `NotFound` arm moves `path` into the error.
        let text = match fs::read_to_string(&path) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Err(LayoutError::Missing { path });
            }
            Err(source) => return Err(LayoutError::Read { path, source }),
        };

        Self::from_json(&text, &path)
    }

    /// Load the layout, falling back to the caller's default on any failure.
    ///
    /// The `on_error` callback exists so that "we ignored your layout file" can
    /// still reach the log. A silent fallback here is how a user ends up
    /// rearranging the same panels every morning without ever learning why.
    pub fn load_or_default(
        root: impl AsRef<Path>,
        default: impl FnOnce() -> serde_json::Value,
        on_error: impl FnOnce(&LayoutError),
    ) -> Self {
        match Self::load(root) {
            Ok(layout) => layout,
            Err(e) => {
                on_error(&e);
                Self::new(default())
            }
        }
    }

    /// Parse a layout from text.
    ///
    /// Split out from [`UiLayout::load`] so it can be tested without touching
    /// the file system, and so the GUI can read a layout out of `eframe`'s
    /// storage, which is not a path on disk.
    pub fn from_json(text: &str, path: &Path) -> Result<Self, LayoutError> {
        let value: serde_json::Value =
            serde_json::from_str(text).map_err(|e| LayoutError::Parse {
                path: path.to_path_buf(),
                source: e,
            })?;

        // `schema` read as a number, so a missing or non-numeric one is reported
        // as a malformed file rather than as a version mismatch.
        let found = value
            .get("schema")
            .and_then(serde_json::Value::as_u64)
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| LayoutError::MissingSchema {
                path: path.to_path_buf(),
            })?;

        if found > LAYOUT_SCHEMA_VERSION {
            return Err(LayoutError::SchemaTooNew {
                path: path.to_path_buf(),
                found,
                supported: LAYOUT_SCHEMA_VERSION,
            });
        }

        // No migration chain yet. There is one version, so there is nothing to
        // bridge; the check above is what matters, and it is the one that stops
        // a future file from being silently misread. When version 2 lands, this
        // is where the chain goes -- modelled on `io::migrate`.
        serde_json::from_value(value).map_err(|e| LayoutError::Parse {
            path: path.to_path_buf(),
            source: e,
        })
    }

    /// Serialise to text.
    pub fn to_json(&self) -> Result<String, LayoutError> {
        serde_json::to_string_pretty(self).map_err(|e| LayoutError::Serialise(Box::new(e)))
    }

    /// Write `<root>/ui_layout.json`, creating the root if needed.
    ///
    /// Atomic, like `project.json`: a half-written layout is at best an
    /// annoyance and at worst, if it replaced a good file, an annoyance the user
    /// cannot undo.
    pub fn save(&self, root: impl AsRef<Path>) -> Result<(), LayoutError> {
        let layout = ProjectLayout::new(root.as_ref());
        fs::create_dir_all(layout.root()).map_err(|e| LayoutError::Write {
            path: layout.root().to_path_buf(),
            source: e,
        })?;

        let text = self.to_json()?;
        let path = layout.ui_layout();
        // The temporary file, the rename and the "leave it behind on failure"
        // rule all live in `crate::atomic` -- see its module docs for why.
        crate::atomic::write(&path, &text)
            .map_err(|(path, source)| LayoutError::Write { path, source })
    }

    /// Delete `<root>/ui_layout.json`, if it is there.
    ///
    /// What "恢复默认布局" does when the layout is saved with the project: the
    /// file has to go, or the next open would restore the arrangement the user
    /// just asked to be rid of.
    pub fn remove(root: impl AsRef<Path>) -> Result<(), LayoutError> {
        let path = ProjectLayout::new(root.as_ref()).ui_layout();
        match fs::remove_file(&path) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(source) => Err(LayoutError::Write { path, source }),
        }
    }
}

/// Everything that can go wrong reading or writing a window arrangement.
#[derive(Debug, thiserror::Error)]
pub enum LayoutError {
    /// There is no `ui_layout.json`. The ordinary state of a new project.
    #[error("`{}` has no saved layout", .path.display())]
    Missing {
        /// The file that was probed.
        path: PathBuf,
    },
    /// The file could not be read.
    #[error("cannot read `{}`: {source}", path.display())]
    Read {
        /// The file being read.
        path: PathBuf,
        /// The underlying OS error.
        #[source]
        source: std::io::Error,
    },
    /// The file is not valid JSON, or does not match the schema.
    #[error("`{}` is not a valid layout file: {source}", path.display())]
    Parse {
        /// The file being parsed.
        path: PathBuf,
        /// The serde error, which carries the line and column.
        #[source]
        source: serde_json::Error,
    },
    /// The file has no usable `schema` field.
    #[error("`{}` has no `schema` field, so it is not a layout file", .path.display())]
    MissingSchema {
        /// The file being parsed.
        path: PathBuf,
    },
    /// The file was written by a newer build.
    #[error(
        "`{path}` was written by a newer hicorr (layout schema {found}); this build understands up to {supported}",
        path = .path.display()
    )]
    SchemaTooNew {
        /// The file being parsed.
        path: PathBuf,
        /// The version the file declares.
        found: u32,
        /// The version this build writes.
        supported: u32,
    },
    /// The layout could not be turned back into text.
    ///
    /// Boxed because `serde_json::Error` is large and this variant is rare.
    #[error("cannot serialise the layout: {0}")]
    Serialise(Box<serde_json::Error>),
    /// The file could not be written or removed.
    #[error("cannot write `{}`: {source}", path.display())]
    Write {
        /// The file being written.
        path: PathBuf,
        /// The underlying OS error.
        #[source]
        source: std::io::Error,
    },
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// A clean directory for one test of this module.
    ///
    /// The implementation is [`crate::testutil`]'s; this only fixes the prefix.
    fn scratch_dir(tag: &str) -> PathBuf {
        crate::testutil::scratch_dir("hicorr-uilayout", tag)
    }

    /// Stands in for an `egui_dock` tree without depending on `egui_dock`.
    fn tree() -> serde_json::Value {
        json!({
            "left": { "tabs": ["project_tree", "params"] },
            "centre": { "split": "vertical", "fraction": 0.55 },
        })
    }

    fn sample() -> UiLayout {
        let mut layout = UiLayout::new(tree());
        layout.preset = Some("standard".to_owned());
        layout.bottom_dock_visible = true;
        layout
    }

    #[test]
    fn round_trips_through_a_file() {
        let dir = scratch_dir("roundtrip");
        let layout = sample();
        layout.save(&dir).expect("save");

        assert!(ProjectLayout::new(&dir).ui_layout().is_file());
        let loaded = UiLayout::load(&dir).expect("load");
        assert_eq!(loaded, layout);

        fs::remove_dir_all(&dir).expect("clean up");
    }

    #[test]
    fn round_trips_through_text() {
        let layout = sample();
        let text = layout.to_json().expect("serialise");
        let loaded = UiLayout::from_json(&text, Path::new("memory")).expect("parse");
        assert_eq!(loaded, layout);
    }

    #[test]
    fn schema_is_the_first_field_on_disk() {
        let text = sample().to_json().expect("serialise");
        let first_key = text
            .lines()
            .nth(1)
            .and_then(|l| l.trim().trim_matches('"').split('"').next())
            .unwrap_or_default();
        assert_eq!(first_key, "schema");
    }

    #[test]
    fn a_missing_file_is_not_an_error_worth_shouting_about() {
        let dir = scratch_dir("missing");
        fs::create_dir_all(&dir).expect("mkdir");
        let err = UiLayout::load(&dir).expect_err("must fail");
        assert!(matches!(err, LayoutError::Missing { .. }), "{err:?}");
        fs::remove_dir_all(&dir).expect("clean up");
    }

    #[test]
    fn a_newer_schema_is_refused_by_name() {
        let text = r#"{ "schema": 999, "docks": {} }"#;
        let err = UiLayout::from_json(text, Path::new("future.json")).expect_err("must fail");
        match err {
            LayoutError::SchemaTooNew {
                found, supported, ..
            } => {
                assert_eq!(found, 999);
                assert_eq!(supported, LAYOUT_SCHEMA_VERSION);
            }
            other => panic!("wrong error: {other:?}"),
        }
    }

    #[test]
    fn a_missing_schema_field_is_reported_as_such() {
        let text = r#"{ "docks": {} }"#;
        let err = UiLayout::from_json(text, Path::new("noschema.json")).expect_err("must fail");
        assert!(matches!(err, LayoutError::MissingSchema { .. }), "{err:?}");
    }

    #[test]
    fn malformed_json_reports_the_parse_error() {
        let err = UiLayout::from_json("{ not json", Path::new("bad.json")).expect_err("must fail");
        assert!(matches!(err, LayoutError::Parse { .. }), "{err:?}");
    }

    #[test]
    fn an_unknown_preset_name_is_kept_rather_than_rejected() {
        // A preset this build does not know about is a stale *label*. The tree
        // still describes a window, so refusing the whole file over the label
        // would throw away the part that matters.
        let text = r#"{
            "schema": 1,
            "preset": "preset_from_the_future",
            "docks": { "left": {} }
        }"#;
        let layout = UiLayout::from_json(text, Path::new("stale.json")).expect("parses");
        assert_eq!(layout.preset.as_deref(), Some("preset_from_the_future"));
    }

    #[test]
    fn a_layout_without_the_optional_fields_still_opens() {
        // `bottom_dock_visible` and `preset` are both `default`-ed, so a layout
        // written before either existed is readable.
        let text = r#"{ "schema": 1, "docks": { "left": {} } }"#;
        let layout = UiLayout::from_json(text, Path::new("minimal.json")).expect("parses");
        assert_eq!(layout.preset, None);
        assert!(!layout.bottom_dock_visible);
    }

    #[test]
    fn load_or_default_reports_why_it_fell_back() {
        let dir = scratch_dir("fallback");
        fs::create_dir_all(&dir).expect("mkdir");
        fs::write(ProjectLayout::new(&dir).ui_layout(), b"{ broken").expect("write");

        let mut reason = None;
        let layout = UiLayout::load_or_default(
            &dir,
            || json!({ "fallback": true }),
            |e| reason = Some(e.to_string()),
        );

        assert_eq!(layout.docks, json!({ "fallback": true }));
        assert_eq!(layout.schema, LAYOUT_SCHEMA_VERSION);
        assert!(
            reason
                .as_ref()
                .is_some_and(|r| r.contains("not a valid layout file")),
            "the fallback must say why: {reason:?}"
        );
        fs::remove_dir_all(&dir).expect("clean up");
    }

    #[test]
    fn removing_is_idempotent() {
        let dir = scratch_dir("remove");
        sample().save(&dir).expect("save");
        let path = ProjectLayout::new(&dir).ui_layout();
        assert!(path.is_file());

        UiLayout::remove(&dir).expect("first remove");
        assert!(!path.exists());
        // Removing again is what "restore defaults" does on a project that has
        // never saved a layout, and it must not be an error.
        UiLayout::remove(&dir).expect("second remove");

        fs::remove_dir_all(&dir).expect("clean up");
    }

    #[test]
    fn no_temp_file_survives_a_successful_save() {
        let dir = scratch_dir("temp");
        sample().save(&dir).expect("save");
        let leftovers: Vec<_> = fs::read_dir(&dir)
            .expect("read dir")
            .filter_map(Result::ok)
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.ends_with(crate::atomic::TEMP_SUFFIX))
            .collect();
        assert!(leftovers.is_empty(), "left behind: {leftovers:?}");
        fs::remove_dir_all(&dir).expect("clean up");
    }

    #[test]
    fn saving_does_not_disturb_the_manifest() {
        // The two files are written by different code paths, and a layout save
        // that clobbered `project.json` would destroy the project.
        let dir = scratch_dir("coexist");
        let manifest = ProjectLayout::new(&dir).manifest();
        fs::create_dir_all(&dir).expect("mkdir");
        fs::write(&manifest, br#"{"schema":1}"#).expect("write manifest");

        sample().save(&dir).expect("save layout");

        assert_eq!(
            fs::read(&manifest).expect("read manifest"),
            br#"{"schema":1}"#
        );
        fs::remove_dir_all(&dir).expect("clean up");
    }
}
