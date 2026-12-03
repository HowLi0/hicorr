//! `hicorr` -- the command line front-end, as a library.
//!
//! The binary is a ten-line wrapper around this. The split exists so that the
//! front end can be driven *in process*, which is what lets the studio's D-020
//! export gate compare its own output against the command line's rather than
//! against a second copy of the same logic. A test that shelled out to the
//! binary would need the binary to have been built first, and would silently
//! pass when it had not; calling [`commands::run`] cannot skip.
//!
//! Everything the front end does goes through the facade crate, so a bug that
//! shows up here is a missing or awkward API in `hicorr` rather than something
//! to work around locally.

// The grammar is written with clap's derive, which generates code the
// `pedantic` lints dislike but a human did not write.
#![allow(clippy::struct_excessive_bools)]

pub mod args;
pub mod commands;
