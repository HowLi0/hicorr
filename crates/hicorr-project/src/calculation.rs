//! `calculation.json` -- the correlation parameters a project was computed with.
//!
//! D-050's six tabs edit a `Dic2DPlan` / `Dic2DSPlan` / `Dvc3DPlan`, and the
//! gate for that dialog is "change a parameter, save, reopen the project, get
//! the parameter back". So the parameters have to live in the project directory,
//! next to `project.json` and `ui_layout.json`, rather than in the user's global
//! settings: two projects on the same machine are two different experiments, and
//! a subset radius that suits a 2440 px camera is wrong for a 5 MP one.
//!
//! # Why the parameters are an opaque [`serde_json::Value`]
//!
//! This is the same trade as [`crate::ui_layout`]'s `docks`, for the same
//! reason, and it is worth stating separately because the consequence is bigger.
//!
//! The types that have to be stored -- `hicorr::pipeline::Dic2DPlan` and friends
//! -- live in the correlation stack. This crate is deliberately free of GUI
//! dependencies (see the crate docs), and it is equally deliberately free of the
//! *algorithm* dependencies: `hicorr-project` is the data layer, and a data
//! layer that pulls in FFT and IC-GN to describe a file is a data layer nothing
//! can depend on cheaply. So the payload crosses the boundary as JSON.
//!
//! The alternative was a struct of primitives declared here, with the GUI
//! converting to and from the plans. That was rejected because it is a second
//! definition of every parameter, and a second definition is a definition that
//! drifts: add a field to `Dic2DPlan` and the copy here silently stops carrying
//! it, which is precisely the failure the gate is meant to catch. With an opaque
//! payload, the only way a parameter can fail to round-trip is a serde attribute
//! on the plan itself, which the plan's own tests cover.
//!
//! # What that costs
//!
//! This crate cannot check that the parameters are *valid*, only that they are
//! the right shape of file. That check happens where the values are understood:
//! `Dic2DPlan::validate()` returns a `CorrError`, and the dialog maps it onto
//! the field it names. A hand-edited `calculation.json` naming a nonexistent
//! refinement is therefore caught when the project is opened and the dialog is
//! built, not here -- and the failure mode is "the dialog shows an error", not
//! "the project will not open", which is the right ordering of importance.
//!
//! # Why the schema version is separate again
//!
//! Same argument as [`crate::ui_layout::LAYOUT_SCHEMA_VERSION`]: this file
//! changes when a correlation parameter is added, `project.json` changes when
//! the project model changes, and `ui_layout.json` changes when a panel does.
//! Three reasons, three numbers.

use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::layout::ProjectLayout;

/// The file name a project's calculation parameters are stored under.
pub const CALCULATION_NAME: &str = "calculation.json";

/// Version of the `calculation.json` schema this build reads and writes.
///
/// Bump when a *new* field is added that an older build would have to refuse
/// rather than ignore. Adding a field with a serde default is not a bump: an
/// older build reads the file, drops the field, and the user loses one setting
/// rather than the whole parameter set.
pub const CALCULATION_SCHEMA_VERSION: u32 = 1;

/// The correlation parameters of one project.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalculationDocument {
    /// Version of the schema this file was written with.
    ///
    /// First field, for the same reason as in `project.json`.
    pub schema: u32,
    /// The parameter set, as written by the GUI.
    ///
    /// Opaque to this crate -- see the module docs. In practice this is the
    /// front end's calculation parameters: the plan for the project's kind
    /// plus the engine and device settings that were not part of the plan.
    pub params: serde_json::Value,
}

impl CalculationDocument {
    /// A document at the current schema version.
    pub fn new(params: serde_json::Value) -> Self {
        CalculationDocument {
            schema: CALCULATION_SCHEMA_VERSION,
            params,
        }
    }

    /// Load `<root>/calculation.json`.
    ///
    /// Returns [`CalculationError::Missing`] when the file is not there, which
    /// is the ordinary state of a project whose parameters are still the
    /// defaults, and is not a problem to report.
    pub fn load(root: impl AsRef<Path>) -> Result<Self, CalculationError> {
        let path = ProjectLayout::new(root.as_ref()).calculation();

        // Matched rather than `map_err`-ed, for the same reason as in `io`: the
        // `NotFound` arm moves `path` into the error.
        let text = match fs::read_to_string(&path) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Err(CalculationError::Missing { path });
            }
            Err(source) => return Err(CalculationError::Read { path, source }),
        };

        Self::from_json(&text, &path)
    }

    /// Load the parameters, falling back to the caller's default on any failure.
    ///
    /// The `on_error` callback exists so that "we ignored your parameters" can
    /// still reach the log. That matters more here than for the layout: silently
    /// falling back to default parameters means the next run computes with
    /// settings the user did not choose, and the results are wrong in a way that
    /// looks like a bug in the correlator.
    pub fn load_or_default(
        root: impl AsRef<Path>,
        default: impl FnOnce() -> serde_json::Value,
        on_error: impl FnOnce(&CalculationError),
    ) -> Self {
        match Self::load(root) {
            Ok(document) => document,
            Err(e) => {
                on_error(&e);
                Self::new(default())
            }
        }
    }

    /// Parse a document from text.
    ///
    /// Split out from [`CalculationDocument::load`] so it can be tested without
    /// touching the file system.
    pub fn from_json(text: &str, path: &Path) -> Result<Self, CalculationError> {
        let value: serde_json::Value =
            serde_json::from_str(text).map_err(|e| CalculationError::Parse {
                path: path.to_path_buf(),
                source: e,
            })?;

        // `schema` read as a number, so a missing or non-numeric one is reported
        // as a malformed file rather than as a version mismatch.
        let found = value
            .get("schema")
            .and_then(serde_json::Value::as_u64)
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| CalculationError::MissingSchema {
                path: path.to_path_buf(),
            })?;

        if found > CALCULATION_SCHEMA_VERSION {
            return Err(CalculationError::SchemaTooNew {
                path: path.to_path_buf(),
                found,
                supported: CALCULATION_SCHEMA_VERSION,
            });
        }

        // No migration chain yet -- see the constant's documentation. When a
        // version lands that needs one, this is where it goes, modelled on
        // `io::migrate`.
        serde_json::from_value(value).map_err(|e| CalculationError::Parse {
            path: path.to_path_buf(),
            source: e,
        })
    }

    /// Serialise to text.
    pub fn to_json(&self) -> Result<String, CalculationError> {
        serde_json::to_string_pretty(self).map_err(|e| CalculationError::Serialise(Box::new(e)))
    }

    /// Write `<root>/calculation.json`, creating the root if needed.
    pub fn save(&self, root: impl AsRef<Path>) -> Result<(), CalculationError> {
        let layout = ProjectLayout::new(root.as_ref());
        fs::create_dir_all(layout.root()).map_err(|e| CalculationError::Write {
            path: layout.root().to_path_buf(),
            source: e,
        })?;

        let text = self.to_json()?;
        let path = layout.calculation();
        crate::atomic::write(&path, &text)
            .map_err(|(path, source)| CalculationError::Write { path, source })
    }

    /// Delete `<root>/calculation.json`, if it is there.
    ///
    /// What "恢复默认" does when the parameters are saved with the project: the
    /// file has to go, or the next open would restore the settings the user just
    /// asked to be rid of.
    pub fn remove(root: impl AsRef<Path>) -> Result<(), CalculationError> {
        let path = ProjectLayout::new(root.as_ref()).calculation();
        match fs::remove_file(&path) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(source) => Err(CalculationError::Write { path, source }),
        }
    }
}

/// Everything that can go wrong reading or writing calculation parameters.
#[derive(Debug, thiserror::Error)]
pub enum CalculationError {
    /// There is no `calculation.json`. The ordinary state of a new project.
    #[error("`{}` has no saved calculation parameters", .path.display())]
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
    #[error("`{}` is not a valid parameter file: {source}", path.display())]
    Parse {
        /// The file being parsed.
        path: PathBuf,
        /// The serde error, which carries the line and column.
        #[source]
        source: serde_json::Error,
    },
    /// The file has no usable `schema` field.
    #[error("`{}` has no `schema` field, so it is not a parameter file", .path.display())]
    MissingSchema {
        /// The file being parsed.
        path: PathBuf,
    },
    /// The file was written by a newer build.
    #[error(
        "`{path}` was written by a newer hicorr (parameter schema {found}); this build understands up to {supported}",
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
    /// The parameters could not be turned back into text.
    ///
    /// Boxed because `serde_json::Error` is large and this variant is rare.
    #[error("cannot serialise the calculation parameters: {0}")]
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

    /// A parameter set that is not the default, so a dropped field shows up.
    fn params() -> serde_json::Value {
        json!({
            "kind": "dic2d",
            "plan": { "TwoD": { "subset_radius": [17, 23], "max_iterations": 41 } },
            "engine": { "temporal": false, "cold": { "Pyramid": { "levels": 3 } } },
            "device": { "choice": "cpu", "threads": 6, "parallel": false }
        })
    }

    #[test]
    fn a_new_document_is_at_the_current_version() {
        let document = CalculationDocument::new(params());
        assert_eq!(document.schema, CALCULATION_SCHEMA_VERSION);
        assert_eq!(document.params, params());
    }

    #[test]
    fn the_parameters_survive_a_round_trip_through_text() {
        let document = CalculationDocument::new(params());
        let text = document.to_json().expect("serialise");
        let back =
            CalculationDocument::from_json(&text, Path::new("calculation.json")).expect("parse");
        assert_eq!(back, document, "a field did not survive:\n{text}");
    }

    #[test]
    fn the_parameters_survive_a_round_trip_through_a_file() {
        let dir = crate::testutil::scratch_dir("hicorr-calculation", "round-trip");
        let document = CalculationDocument::new(params());

        document.save(&dir).expect("save");
        assert_eq!(CalculationDocument::load(&dir).expect("load"), document);

        // And the file is where D-050's gate says it is, not somewhere else.
        assert!(dir.join(CALCULATION_NAME).is_file());

        fs::remove_dir_all(&dir).expect("clean up");
    }

    #[test]
    fn a_missing_file_is_missing_not_an_error() {
        let dir = crate::testutil::scratch_dir("hicorr-calculation", "missing");
        match CalculationDocument::load(&dir) {
            Err(CalculationError::Missing { path }) => {
                assert_eq!(path, dir.join(CALCULATION_NAME));
            }
            other => panic!("expected Missing, got {other:?}"),
        }
        fs::remove_dir_all(&dir).expect("clean up");
    }

    #[test]
    fn a_corrupt_file_falls_back_and_says_why() {
        let dir = crate::testutil::scratch_dir("hicorr-calculation", "corrupt");
        fs::write(dir.join(CALCULATION_NAME), b"{ not json").expect("write");

        let mut reported = None;
        let document = CalculationDocument::load_or_default(
            &dir,
            || json!({"fallback": true}),
            |e| reported = Some(e.to_string()),
        );

        assert_eq!(document.params, json!({"fallback": true}));
        assert!(
            reported
                .as_ref()
                .is_some_and(|m| m.contains("calculation.json")),
            "the reason must name the file: {reported:?}"
        );

        fs::remove_dir_all(&dir).expect("clean up");
    }

    #[test]
    fn a_file_with_no_schema_is_not_a_parameter_file() {
        let error = CalculationDocument::from_json(
            &json!({"params": {}}).to_string(),
            Path::new("calculation.json"),
        )
        .expect_err("no schema");
        assert!(matches!(error, CalculationError::MissingSchema { .. }));
    }

    #[test]
    fn a_newer_schema_is_refused_rather_than_half_read() {
        let text = json!({"schema": CALCULATION_SCHEMA_VERSION + 1, "params": {}}).to_string();
        let error = CalculationDocument::from_json(&text, Path::new("calculation.json"))
            .expect_err("too new");
        assert!(
            matches!(
                error,
                CalculationError::SchemaTooNew { found, supported, .. }
                    if found == CALCULATION_SCHEMA_VERSION + 1
                        && supported == CALCULATION_SCHEMA_VERSION
            ),
            "got {error:?}"
        );
    }

    #[test]
    fn removing_parameters_is_idempotent() {
        let dir = crate::testutil::scratch_dir("hicorr-calculation", "remove");
        CalculationDocument::new(params()).save(&dir).expect("save");
        assert!(dir.join(CALCULATION_NAME).is_file());

        CalculationDocument::remove(&dir).expect("first remove");
        assert!(!dir.join(CALCULATION_NAME).exists());
        // The second call is what "恢复默认" does twice, and it must not fail.
        CalculationDocument::remove(&dir).expect("second remove");

        fs::remove_dir_all(&dir).expect("clean up");
    }

    #[test]
    fn a_save_leaves_no_temporary_file_behind() {
        let dir = crate::testutil::scratch_dir("hicorr-calculation", "no-temp");
        CalculationDocument::new(params()).save(&dir).expect("save");

        let leftovers: Vec<_> = fs::read_dir(&dir)
            .expect("read the directory")
            .filter_map(Result::ok)
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|name| name.ends_with(crate::atomic::TEMP_SUFFIX))
            .collect();
        assert!(leftovers.is_empty(), "left behind: {leftovers:?}");

        fs::remove_dir_all(&dir).expect("clean up");
    }
}
