//! The on-disk project model for hicorr.
//!
//! A *project* is the unit a user opens, works in, saves and hands to someone
//! else: the image sequences, the calibration, the correlation parameters and
//! the results, all living in one directory with a `project.json` at its root.
//!
//! # Why this crate exists
//!
//! Before it, both front ends would have had to invent their own parameter
//! structs and their own file format, and the two would drift. Everything that
//! the GUI can edit, the CLI must be able to read and vice versa -- that is the
//! whole point of a project file. Keeping the model in a crate that depends on
//! neither `egui` nor `clap` is what makes that enforceable rather than a
//! convention someone has to remember.
//!
//! # Layering
//!
//! This crate is *pure data*: no GUI, no threads, no I/O beyond reading and
//! writing its own file. It may depend on the compute crates (to reuse their
//! parameter types instead of duplicating them) but not the other way round.
//!
//! ```text
//!   hicorr-app (GUI)  ───┐
//!                         ├──> hicorr-project ──> hicorr / hicorr-engine / ...
//!   hicorr-cli (CLI)   ───┘
//! ```
//!
//! # On the file format
//!
//! `project.json` carries a `"schema"` field. It is the *first* thing read and
//! the last thing written, and [`io`] refuses to open a file from a future
//! schema rather than silently dropping fields it does not understand -- a
//! project that loses its calibration because someone opened it with an older
//! build is worse than one that refuses to open.

#![deny(missing_docs)]
#![forbid(unsafe_code)]

pub mod calculation;
pub mod images;
pub mod io;
pub mod layout;
pub mod meta;
pub mod time;
pub mod ui_layout;

/// Writing a file atomically. Crate-internal: callers go through a document
/// type's `save`, which knows which error variant the failure belongs in.
pub(crate) mod atomic;

/// Shared by this crate's tests only, so it is not part of the public API.
#[cfg(test)]
mod testutil;

pub use calculation::{CalculationDocument, CalculationError};
pub use images::{Sequence, SequenceError, SequenceSource, Side, SortOrder};
pub use io::{Project, ProjectError};
pub use layout::ProjectLayout;
pub use meta::{LengthUnit, ProjectKind, ProjectMeta, Units};
pub use time::Timestamp;
pub use ui_layout::{LayoutError, UiLayout};

/// Version of the `project.json` schema this build reads and writes.
///
/// Bump this whenever the shape of [`meta::ProjectMeta`] or any of its nested
/// parameter structs changes in a way an older build could not read. [`io`]
/// keeps a migration step per version, so the number is the contract between
/// the two.
///
/// * `1` -- the initial manifest: `meta` only.
/// * `2` -- adds `sequences`, the list D-004 fills in.
pub const SCHEMA_VERSION: u32 = 2;

/// The file name a project's root manifest is always stored under.
pub const MANIFEST_NAME: &str = "project.json";
