//! Real-time orchestration for hicorr.
//!
//! # What this crate is for
//!
//! `hicorr` correlates a pair of images.  `hicorr-acq` gets frames off a camera
//! without allocating.  Neither of them knows how to run a *sequence*: which
//! POIs to measure, whether the previous answer can be trusted, how long a frame
//! is allowed to take, or what to do when one is late.  That is this crate.
//!
//! The split is deliberate, and it is the same split that lets the rest of the
//! workspace be tested without a camera: everything here is a pure function of
//! the frames it is given, so a whole sequence can be driven from synthetic
//! images with known displacements.
//!
//! # The loop
//!
//! ```text
//!   reference ──┐
//!               ▼
//!   target ──► region ──► acquire ──► correlate ──► judge ──► field
//!                 │           │           │           │
//!                 │           │           │           └─ did it work?
//!                 │           │           └─ CPU or device
//!                 │           └─ reuse the seed, or a pyramid cascade
//!                 └─ which POIs, from `hicorr-acq`'s frame
//! ```
//!
//! Four decisions, each in its own module, each with its own reason for
//! existing:
//!
//! | module | decision | what it buys |
//! |---|---|---|
//! | [`roi`] | which POIs to measure | cost scales with the POI count, so this is the only lever on the dominant cost |
//! | [`seed`] | where the refinement starts | removing the guess stage from the steady state, and reaching displacements a single pass cannot |
//! | [`reference`] | which frame the field is measured from | keeping the target inside the seed's basin over a long run, and putting the field back on the original reference afterwards |
//! | [`budget`] | how long a frame may take | a tail latency that is visible rather than averaged away |
//! | [`engine`] | how it all fits together | the sequence, and the decision to re-acquire |
//!
//! # The one invariant
//!
//! Every optimisation here is allowed to change *how long* a frame takes and
//! *which* frames can be measured.  None of them is allowed to change the
//! numbers.  Temporal seeding, the pyramid, the region and the device all have
//! to produce the same field as a plain cold CPU run over the whole grid --
//! and the tests check exactly that, because an optimisation that "only" moves
//! a displacement by a hundredth of a pixel is invisible in a timing table and
//! decisive in a strain field.
//!
//! # Example
//!
//! ```no_run
//! use hicorr_engine::{DeviceChoice, Engine, EnginePolicy, RoiPolicy};
//! use hicorr::pipeline::Dic2DPlan;
//! use hicorr_core::poi::grid_poi_2d;
//! use std::sync::Arc;
//!
//! # fn main() -> hicorr_engine::Result<()> {
//! let plan = Dic2DPlan::with_subset(16, 16);
//! let pois = grid_poi_2d(30.0, 970.0, 20.0, 30.0, 970.0, 20.0);
//! let policy = EnginePolicy {
//!     roi: RoiPolicy::Tracked { margin: 16 },
//!     ..EnginePolicy::default()
//! };
//!
//! let mut engine = Engine::open(plan, policy, pois, DeviceChoice::Auto)?;
//! // `reference` and `target` are `Arc<Image2D>` from a camera or a file.
//! # let reference = Arc::new(hicorr_core::image::Image2D::new(64, 64));
//! # let target = Arc::new(hicorr_core::image::Image2D::new(64, 64));
//! engine.set_reference(reference)?;
//!
//! let summary = engine.process(target)?;
//! println!(
//!     "frame {}: {} POIs, mean ZNCC {:.4}, {:.1?}",
//!     summary.index, summary.measured, summary.mean_zncc, summary.latency
//! );
//! for poi in engine.pois().iter().filter(|p| p.is_valid()) {
//!     let _ = (poi.deformation.u, poi.deformation.v);
//! }
//! # Ok(())
//! # }
//! ```

pub mod budget;
pub mod engine;
pub mod error;
pub mod reference;
pub mod roi;
pub mod seed;

pub use budget::{FrameBudget, LatencyStats, Overrun};
pub use engine::{Acquisition, DeviceChoice, Engine, EnginePolicy, EngineStats, FrameSummary};
pub use error::{EngineError, Result};
pub use reference::{Accumulation, Offset, ReferencePolicy};
pub use roi::{Roi, RoiPolicy};
pub use seed::{SeedOutcome, Seeding};
