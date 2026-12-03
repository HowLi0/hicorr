//! Reading and writing `project.json`.
//!
//! # Why the schema is checked before the body is parsed
//!
//! The obvious implementation is `serde_json::from_str::<Project>(&text)` and
//! let serde complain. The problem is *what* it complains about: open a file
//! written by a newer build and the error is `missing field "stereo_search_step"`
//! or `unknown variant "icgn3"`, which tells the user nothing about the actual
//! problem and, worse, invites them to "fix" the file by hand.
//!
//! So the manifest is parsed twice: once as a [`serde_json::Value`] to read
//! `schema`, and only then into the typed [`Project`]. Two passes over a file
//! that is a few kilobytes is free, and it turns the single most likely failure
//! -- version skew between two people sharing a project -- into a sentence that
//! names both versions.
//!
//! # Why the write is atomic
//!
//! Saving writes `project.json.tmp` and renames it over `project.json`. A
//! project file is the *only* record of the parameters that produced a result;
//! truncating it and then crashing or losing power leaves the user with an empty
//! file and no way back. `rename` within one directory is atomic on every
//! platform this runs on, so a reader either sees the whole old file or the
//! whole new one.

use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::images::Sequence;
use crate::layout::ProjectLayout;
use crate::meta::{MetaError, ProjectMeta};
use crate::SCHEMA_VERSION;

/// A hicorr project: the manifest plus, eventually, everything it references.
///
/// The manifest grows by adding fields here rather than by adding files, so that
/// the schema version stays a single number to compare.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Project {
    /// Version of the schema this file was written with.
    ///
    /// First field on purpose: a human opening the file sees the version before
    /// anything else, and `serde_json` preserves declaration order.
    pub schema: u32,
    /// Project identity -- see [`crate::meta`].
    pub meta: ProjectMeta,
    /// Imported image sequences, in the order the user added them -- see
    /// [`crate::images`].
    ///
    /// A `Vec` and not a `Map`: the project tree shows them in import order, and
    /// a map would reorder them by name the moment someone imported
    /// `z_stack.tif` after `a_stack.tif`.
    #[serde(default)]
    pub sequences: Vec<Sequence>,
}

impl Project {
    /// A brand-new project at the current schema version.
    pub fn new(meta: ProjectMeta) -> Self {
        Project {
            schema: SCHEMA_VERSION,
            meta,
            sequences: Vec::new(),
        }
    }

    /// The sequence called `name`, if there is one.
    pub fn sequence(&self, name: &str) -> Option<&Sequence> {
        self.sequences.iter().find(|s| s.name == name)
    }

    /// Add a sequence, refusing a name that is already taken.
    ///
    /// Names are how the project tree and the result tables refer to a
    /// sequence, so a duplicate would make "which `left` did this come from"
    /// unanswerable. Refused here rather than renamed silently, because the
    /// caller -- the import dialog -- is the only place that can ask the user.
    pub fn add_sequence(&mut self, sequence: Sequence) -> Result<(), ProjectError> {
        if sequence.name.trim().is_empty() {
            return Err(ProjectError::UnnamedSequence);
        }
        if self.sequence(&sequence.name).is_some() {
            return Err(ProjectError::DuplicateSequence {
                name: sequence.name,
            });
        }
        self.sequences.push(sequence);
        Ok(())
    }

    /// Remove the sequence called `name`. `true` if there was one.
    pub fn remove_sequence(&mut self, name: &str) -> bool {
        let before = self.sequences.len();
        self.sequences.retain(|s| s.name != name);
        self.sequences.len() != before
    }

    /// Every sequence whose recipe no longer matches its resolved file list.
    ///
    /// What the UI offers a "rescan all" for, and what the log warns about on
    /// open. Needs the layout because a stored path is relative.
    pub fn stale_sequences(&self, layout: &ProjectLayout) -> Vec<&str> {
        self.sequences
            .iter()
            .filter(|s| s.needs_rescan(layout))
            .map(|s| s.name.as_str())
            .collect()
    }

    /// Load `<root>/project.json`.
    ///
    /// Returns [`ProjectError::NotAProject`] when the manifest is absent, which
    /// the caller should treat as "offer to create one" rather than "corrupt".
    pub fn load(root: impl AsRef<Path>) -> Result<Self, ProjectError> {
        let layout = ProjectLayout::new(root.as_ref());
        let path = layout.manifest();

        // Matched rather than `map_err`-ed: the `NotFound` arm needs to *move*
        // `path` into the error, and a closure that captures it by move cannot
        // then be followed by a borrow of `path` for the success path.
        let text = match fs::read_to_string(&path) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Err(ProjectError::NotAProject { path });
            }
            Err(source) => return Err(ProjectError::Read { path, source }),
        };

        Self::from_json(&text, &path)
    }

    /// Parse a manifest from text, applying any needed migration.
    ///
    /// Split out from [`Project::load`] so it can be tested without touching the
    /// file system, and so the CLI can read a manifest it was handed on stdin.
    pub fn from_json(text: &str, path: &Path) -> Result<Self, ProjectError> {
        let value: serde_json::Value =
            serde_json::from_str(text).map_err(|e| ProjectError::Parse {
                path: path.to_path_buf(),
                source: e,
            })?;

        // Read `schema` as a number rather than as a typed field: if the field
        // is missing or is a string, that is a *malformed* file and deserves a
        // different message than a version mismatch.
        let found = value
            .get("schema")
            .and_then(serde_json::Value::as_u64)
            .ok_or_else(|| ProjectError::MissingSchema {
                path: path.to_path_buf(),
            })?;

        let found = u32::try_from(found).map_err(|_| ProjectError::MissingSchema {
            path: path.to_path_buf(),
        })?;

        if found > SCHEMA_VERSION {
            return Err(ProjectError::SchemaTooNew {
                path: path.to_path_buf(),
                found,
                supported: SCHEMA_VERSION,
            });
        }

        let value = migrate(value, found, path)?;

        serde_json::from_value(value).map_err(|e| ProjectError::Parse {
            path: path.to_path_buf(),
            source: e,
        })
    }

    /// Serialise to text, validating first.
    ///
    /// Validation is here rather than in [`Project::save`] so that a caller who
    /// only wants the string (the CLI's `--print-params`, a test) gets the same
    /// guarantees as one writing to disk.
    pub fn to_json(&mut self) -> Result<String, ProjectError> {
        self.validate()?;
        self.meta.touch();
        // `to_string_pretty` because this file is meant to be read, diffed and
        // occasionally hand-edited; a single 40 kB line would defeat all three.
        serde_json::to_string_pretty(self).map_err(|e| ProjectError::Serialise(Box::new(e)))
    }

    /// Check everything a save must refuse to write out.
    ///
    /// The `meta` rules come from D-001. The sequence rules exist because the
    /// project tree and every result table key on the sequence *name*, so a
    /// duplicate makes a result unattributable -- and a project file is text, so
    /// the rules have to hold for one that was hand-edited too, not just for one
    /// built through [`Project::add_sequence`].
    pub fn validate(&self) -> Result<(), ProjectError> {
        self.meta.validate().map_err(ProjectError::Invalid)?;

        let mut seen = std::collections::HashSet::new();
        for sequence in &self.sequences {
            if sequence.name.trim().is_empty() {
                return Err(ProjectError::UnnamedSequence);
            }
            if !seen.insert(sequence.name.as_str()) {
                return Err(ProjectError::DuplicateSequence {
                    name: sequence.name.clone(),
                });
            }
        }
        Ok(())
    }

    /// Write `<root>/project.json`, creating the root if needed.
    ///
    /// Takes `&mut self` because a successful save updates
    /// [`ProjectMeta::modified`] -- a save that did not would leave the file
    /// claiming it was last written whenever it was last edited.
    pub fn save(&mut self, root: impl AsRef<Path>) -> Result<(), ProjectError> {
        let layout = ProjectLayout::new(root.as_ref());
        fs::create_dir_all(layout.root()).map_err(|e| ProjectError::Write {
            path: layout.root().to_path_buf(),
            source: e,
        })?;

        let text = self.to_json()?;
        let path = layout.manifest();
        // The temporary file, the rename and the "leave it behind on failure"
        // rule all live in `crate::atomic` -- see its module docs for why.
        crate::atomic::write(&path, &text)
            .map_err(|(path, source)| ProjectError::Write { path, source })
    }
}

/// Apply the migration steps that take a manifest from `from` to
/// [`SCHEMA_VERSION`].
///
/// A `match` on the *source* version, so each step is one arm and the chain is
/// walked in order. Adding a version means adding an arm here and bumping
/// [`SCHEMA_VERSION`]; nothing else changes.
fn migrate(
    value: serde_json::Value,
    from: u32,
    path: &Path,
) -> Result<serde_json::Value, ProjectError> {
    let mut value = value;
    let mut version = from;

    while version < SCHEMA_VERSION {
        value = match version {
            // 0 -> 1: the pre-release format. Its only difference was the
            // absence of `notes`, which `#[serde(default)]` already covers, so
            // the step is the identity. It exists as an arm rather than being
            // skipped so that the migration chain is visibly complete.
            0 => value,
            // 1 -> 2: image sequences arrived, so the list has to exist.
            1 => add_sequences(value),
            other => {
                return Err(ProjectError::NoMigrationPath {
                    path: path.to_path_buf(),
                    from: other,
                    to: SCHEMA_VERSION,
                })
            }
        };
        version += 1;
    }

    // Stamp the file with the version whose *shape* it now has.
    //
    // Without this, opening a schema-0 project and saving it would leave the file
    // claiming schema 0 while it actually carried `sequences` -- and a build that
    // supports up to 1 would then happily open it, ignore the field it does not
    // know, and write it away on its next save. Refusing to open is the lesser
    // evil; see the crate docs.
    if let Some(object) = value.as_object_mut() {
        object.insert("schema".to_owned(), serde_json::Value::from(SCHEMA_VERSION));
    }

    Ok(value)
}

/// The 1 -> 2 step: an empty `sequences` list.
///
/// Empty rather than inferred. A schema-1 project had no way to record a
/// sequence, so there is nothing to recover -- and inventing one from whatever
/// happens to be sitting in `images/` would attach frames the user never
/// imported, which is precisely the "the inputs must be pinned" rule
/// [`crate::images`] exists to enforce.
fn add_sequences(mut value: serde_json::Value) -> serde_json::Value {
    if let Some(object) = value.as_object_mut() {
        object
            .entry("sequences".to_owned())
            .or_insert_with(|| serde_json::Value::Array(Vec::new()));
    }
    value
}

/// Everything that can go wrong reading or writing a project.
#[derive(Debug, thiserror::Error)]
pub enum ProjectError {
    /// The directory holds no `project.json`.
    #[error("`{}` is not a hicorr project: no {} was found", .path.display(), crate::MANIFEST_NAME)]
    NotAProject {
        /// The directory that was probed.
        path: std::path::PathBuf,
    },
    /// The manifest could not be read.
    #[error("cannot read `{}`: {source}", path.display())]
    Read {
        /// The file being read.
        path: std::path::PathBuf,
        /// The underlying OS error.
        #[source]
        source: std::io::Error,
    },
    /// The manifest is not valid JSON, or does not match the schema.
    #[error("`{}` is not a valid project file: {source}", path.display())]
    Parse {
        /// The file being parsed.
        path: std::path::PathBuf,
        /// The serde error, which carries the line and column.
        #[source]
        source: serde_json::Error,
    },
    /// The manifest has no usable `schema` field.
    #[error("`{}` has no `schema` field, so it is not a hicorr project file", .path.display())]
    MissingSchema {
        /// The file being parsed.
        path: std::path::PathBuf,
    },
    /// The manifest was written by a newer build.
    #[error(
        "`{path}` was written by a newer hicorr (schema {found}); this build understands up to {supported}",
        path = .path.display()
    )]
    SchemaTooNew {
        /// The file being parsed.
        path: std::path::PathBuf,
        /// The version the file declares.
        found: u32,
        /// The version this build writes.
        supported: u32,
    },
    /// The file is old enough that no migration step bridges the gap.
    #[error("no migration path from schema {from} to {to} for `{}`", .path.display())]
    NoMigrationPath {
        /// The file being parsed.
        path: std::path::PathBuf,
        /// The version the file declares.
        from: u32,
        /// The version this build writes.
        to: u32,
    },
    /// A field failed the rules D-001 states.
    #[error("the project is not valid: {}", format_meta_errors(.0))]
    Invalid(Vec<MetaError>),
    /// A sequence has no name, so nothing could refer to it.
    #[error("every image sequence needs a name")]
    UnnamedSequence,
    /// Two sequences share a name, so a result could not be attributed.
    #[error("a sequence called `{name}` is already in this project")]
    DuplicateSequence {
        /// The name that was used twice.
        name: String,
    },
    /// The manifest could not be turned back into text.
    ///
    /// Boxed because `serde_json::Error` is large and this variant is rare.
    #[error("cannot serialise the project: {0}")]
    Serialise(Box<serde_json::Error>),
    /// The manifest could not be written.
    #[error("cannot write `{}`: {source}", path.display())]
    Write {
        /// The file being written.
        path: std::path::PathBuf,
        /// The underlying OS error.
        #[source]
        source: std::io::Error,
    },
}

/// Join every validation message into one line for the `Display` impl.
fn format_meta_errors(errors: &[MetaError]) -> String {
    errors
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("; ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::images::{Sequence, SequenceSource};
    use crate::meta::{ImageSize, ProjectKind};

    /// A clean directory for one test of this module.
    ///
    /// The implementation is [`crate::testutil`]'s; this only fixes the prefix,
    /// so that a directory left behind by a failed run says which module made
    /// it.
    fn scratch_dir(tag: &str) -> std::path::PathBuf {
        crate::testutil::scratch_dir("hicorr-io", tag)
    }

    fn sample() -> Project {
        let mut meta = ProjectMeta::new("round trip", ProjectKind::Stereo);
        meta.image_size = Some(ImageSize {
            width: 1280,
            height: 1024,
        });
        meta.notes = "写一遍再读回来".into();
        Project::new(meta)
    }

    /// A complete `meta` object, so a fixture only varies what it is testing.
    ///
    /// Spelled out rather than built from [`ProjectMeta`], because the point of
    /// these fixtures is to be *text* -- a file on disk written by some other
    /// build, which is the only way to test a migration.
    fn meta_json() -> &'static str {
        r#"{
            "name": "x",
            "kind": "dic2d",
            "units": { "length": "mm" },
            "image_size": null,
            "pixel_size": 1.0,
            "output": { "precision": 8, "delimiter": "comma" },
            "created": 0,
            "modified": 0
        }"#
    }

    /// A manifest at `schema`, carrying [`meta_json`] and whatever else is given.
    ///
    /// `extra` is a fragment of object body, so an empty one must not leave a
    /// trailing comma behind -- JSON has no tolerance for that, which is the
    /// whole reason the parse is strict.
    fn manifest_json(schema: u32, extra: &str) -> String {
        let tail = if extra.trim().is_empty() {
            String::new()
        } else {
            format!(", {extra}")
        };
        format!(r#"{{ "schema": {schema}, "meta": {}{tail} }}"#, meta_json())
    }

    #[test]
    fn round_trips_through_a_file() {
        let dir = scratch_dir("roundtrip");
        let mut project = sample();
        project.save(&dir).expect("save");

        assert!(ProjectLayout::new(&dir).manifest().is_file());
        let loaded = Project::load(&dir).expect("load");
        assert_eq!(loaded, project);

        std::fs::remove_dir_all(&dir).expect("clean up");
    }

    #[test]
    fn round_trips_through_text() {
        let mut project = sample();
        let text = project.to_json().expect("serialise");
        let loaded = Project::from_json(&text, Path::new("memory")).expect("parse");
        assert_eq!(loaded, project);
    }

    #[test]
    fn schema_is_the_first_field_on_disk() {
        let mut project = sample();
        let text = project.to_json().expect("serialise");
        let first_key = text
            .lines()
            .nth(1)
            .and_then(|l| l.trim().trim_matches('"').split('"').next())
            .unwrap_or_default();
        assert_eq!(first_key, "schema");
    }

    #[test]
    fn a_missing_manifest_is_not_a_project() {
        let dir = scratch_dir("missing");
        std::fs::create_dir_all(&dir).expect("mkdir");
        let err = Project::load(&dir).expect_err("must fail");
        assert!(matches!(err, ProjectError::NotAProject { .. }), "{err:?}");
        std::fs::remove_dir_all(&dir).expect("clean up");
    }

    #[test]
    fn a_newer_schema_is_refused_by_name() {
        let text = r#"{ "schema": 999, "meta": {} }"#;
        let err = Project::from_json(text, Path::new("future.json")).expect_err("must fail");
        match err {
            ProjectError::SchemaTooNew {
                found, supported, ..
            } => {
                assert_eq!(found, 999);
                assert_eq!(supported, SCHEMA_VERSION);
            }
            other => panic!("wrong error: {other:?}"),
        }
    }

    #[test]
    fn a_missing_schema_field_is_reported_as_such() {
        let text = r#"{ "meta": {} }"#;
        let err = Project::from_json(text, Path::new("noschema.json")).expect_err("must fail");
        assert!(matches!(err, ProjectError::MissingSchema { .. }), "{err:?}");
    }

    #[test]
    fn malformed_json_reports_the_parse_error() {
        let err = Project::from_json("{ not json", Path::new("bad.json")).expect_err("must fail");
        assert!(matches!(err, ProjectError::Parse { .. }), "{err:?}");
    }

    #[test]
    fn the_pre_release_schema_still_opens() {
        // Schema 0 is the same shape as 1; the migration step is the identity,
        // and the missing `notes` is covered by `#[serde(default)]`.
        let text = r#"{
            "schema": 0,
            "meta": {
                "name": "legacy",
                "kind": "dic2d",
                "units": { "length": "mm" },
                "image_size": null,
                "pixel_size": 1.0,
                "output": { "precision": 8, "delimiter": "comma" },
                "created": 0,
                "modified": 0
            }
        }"#;
        let project = Project::from_json(text, Path::new("legacy.json")).expect("migrates");
        assert_eq!(project.meta.name, "legacy");
        assert_eq!(project.meta.notes, "");
        assert!(project.sequences.is_empty(), "0 -> 2 leaves no sequences");
    }

    #[test]
    fn a_migrated_project_is_stamped_with_the_version_it_now_is() {
        // The stamp matters: a file left claiming schema 0 while carrying
        // `sequences` would be opened by a build that supports 0..1, which would
        // ignore the field and then write it away on its next save.
        for from in [0u32, 1] {
            let text = manifest_json(from, r#""sequences": []"#);
            let project = Project::from_json(&text, Path::new("old.json")).expect("migrates");
            assert_eq!(
                project.schema, SCHEMA_VERSION,
                "a schema-{from} file must come back stamped at the current version"
            );
        }
    }

    #[test]
    fn a_schema_one_project_gains_an_empty_sequence_list_rather_than_a_guess() {
        // There is no way to recover what a schema-1 project had -- and
        // inventing sequences from whatever is in `images/` would attach frames
        // the user never imported.
        let text = manifest_json(1, r#""images": "images""#);
        let project = Project::from_json(text.as_str(), Path::new("one.json")).expect("migrates");
        assert!(project.sequences.is_empty());
    }

    #[test]
    fn a_sequence_list_written_before_the_field_existed_still_opens() {
        let text = manifest_json(2, "");
        let project = Project::from_json(text.as_str(), Path::new("x.json")).expect("parses");
        assert!(project.sequences.is_empty());
    }

    #[test]
    fn sequences_survive_a_save_and_load() {
        let dir = scratch_dir("seq-roundtrip");
        let mut project = sample();

        let mut left = Sequence::new("left", SequenceSource::Folder, "images/L");
        left.pattern = "*.tif".to_owned();
        left.files = vec![
            std::path::PathBuf::from("images/L/a.tif"),
            std::path::PathBuf::from("images/L/b.tif"),
        ];
        left.image_size = Some(ImageSize {
            width: 2448,
            height: 2048,
        });
        project.add_sequence(left).expect("add");

        project.save(&dir).expect("save");
        let loaded = Project::load(&dir).expect("load");

        assert_eq!(loaded.sequences.len(), 1);
        assert_eq!(loaded.sequences[0].name, "left");
        assert_eq!(loaded.sequences[0].files.len(), 2);
        assert_eq!(loaded, project);

        std::fs::remove_dir_all(&dir).expect("clean up");
    }

    #[test]
    fn import_order_is_the_file_order() {
        // A `Map` keyed on the name would reorder these; the tree must not.
        let mut project = sample();
        for name in ["z_stack", "a_stack", "middle"] {
            project
                .add_sequence(Sequence::new(name, SequenceSource::Folder, "images"))
                .expect("add");
        }
        let names: Vec<&str> = project.sequences.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(names, ["z_stack", "a_stack", "middle"]);
    }

    #[test]
    fn a_duplicate_sequence_name_is_refused_with_the_name_in_the_message() {
        let mut project = sample();
        project
            .add_sequence(Sequence::new("left", SequenceSource::Folder, "a"))
            .expect("first");

        let err = project
            .add_sequence(Sequence::new("left", SequenceSource::Folder, "b"))
            .expect_err("must refuse");
        assert_eq!(
            err.to_string(),
            "a sequence called `left` is already in this project"
        );
        assert_eq!(project.sequences.len(), 1, "the refused one was not added");
    }

    #[test]
    fn an_unnamed_sequence_is_refused() {
        let mut project = sample();
        let err = project
            .add_sequence(Sequence::new("   ", SequenceSource::Folder, "a"))
            .expect_err("must refuse");
        assert!(matches!(err, ProjectError::UnnamedSequence), "{err:?}");
    }

    #[test]
    fn a_hand_edited_file_with_duplicate_names_is_refused_on_save() {
        // `add_sequence` is not the only way a project comes into being.
        let mut project = sample();
        let seq = Sequence::new("left", SequenceSource::Folder, "a");
        project.sequences.push(seq.clone());
        project.sequences.push(seq);

        let err = project.to_json().expect_err("must refuse");
        assert!(
            matches!(err, ProjectError::DuplicateSequence { .. }),
            "{err:?}"
        );
    }

    #[test]
    fn removing_a_sequence_reports_whether_there_was_one() {
        let mut project = sample();
        project
            .add_sequence(Sequence::new("left", SequenceSource::Folder, "a"))
            .expect("add");
        assert!(project.remove_sequence("left"));
        assert!(!project.remove_sequence("left"));
        assert!(project.sequences.is_empty());
    }

    #[test]
    fn staleness_is_reported_per_sequence() {
        let dir = scratch_dir("stale");
        std::fs::create_dir_all(dir.join("images")).expect("mkdir");
        std::fs::write(dir.join("images/a.png"), b"x").expect("write");

        let mut project = sample();
        let mut seq = Sequence::new("frames", SequenceSource::Folder, "images");
        seq.pattern = "*.png".to_owned();
        project.add_sequence(seq).expect("add");

        let layout = ProjectLayout::new(&dir);
        // Never scanned, so the recipe and the (empty) list disagree.
        assert_eq!(project.stale_sequences(&layout), ["frames"]);

        project.sequences[0].rescan(&layout).expect("scan");
        assert!(project.stale_sequences(&layout).is_empty());

        std::fs::remove_dir_all(&dir).expect("clean up");
    }

    #[test]
    fn an_invalid_name_stops_the_save() {
        let dir = scratch_dir("invalid");
        let mut meta = ProjectMeta::new("bad/name", ProjectKind::Dic2D);
        meta.touch();
        let mut project = Project::new(meta);

        let err = project.save(&dir).expect_err("must refuse");
        assert!(matches!(err, ProjectError::Invalid(_)), "{err:?}");
        assert!(
            !ProjectLayout::new(&dir).manifest().exists(),
            "a rejected project must not leave a manifest behind"
        );
        std::fs::remove_dir_all(&dir).expect("clean up");
    }

    #[test]
    fn saving_bumps_modified() {
        let dir = scratch_dir("touch");
        let mut project = sample();
        let before = project.meta.modified;
        project.meta.created = crate::Timestamp::from_unix_secs(1_000_000);
        project.meta.modified = crate::Timestamp::from_unix_secs(1_000_000);
        project.save(&dir).expect("save");
        assert!(
            project.meta.modified >= before,
            "modified must move forward (or stand still within one second)"
        );
        assert_eq!(
            project.meta.created,
            crate::Timestamp::from_unix_secs(1_000_000),
            "created must not be rewritten by a save"
        );
        std::fs::remove_dir_all(&dir).expect("clean up");
    }

    #[test]
    fn no_temp_file_survives_a_successful_save() {
        let dir = scratch_dir("temp");
        let mut project = sample();
        project.save(&dir).expect("save");
        let leftovers: Vec<_> = std::fs::read_dir(&dir)
            .expect("read dir")
            .filter_map(Result::ok)
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.ends_with(crate::atomic::TEMP_SUFFIX))
            .collect();
        assert!(leftovers.is_empty(), "left behind: {leftovers:?}");
        std::fs::remove_dir_all(&dir).expect("clean up");
    }
}
