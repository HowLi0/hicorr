//! # hicorr
//!
//! A high-performance Rust implementation of digital image correlation: 2D, stereo and
//! volumetric digital image correlation, plus strain estimation.
//!
//! ```text
//!   reference image(s) ──┐
//!                        ├──►  integer-pixel guess  ──►  sub-pixel refinement  ──►  strain
//!   target image(s)    ──┘     (FFT-CC / features)      (IC-GN / IC-LM / NR)      (plane fit)
//! ```
//!
//! # Getting started
//!
//! ```no_run
//! use hicorr::prelude::*;
//! use std::sync::Arc;
//!
//! # fn main() -> hicorr::hicorr_core::error::Result<()> {
//! // Two images, and a grid of points of interest.
//! let reference = Arc::new(load_image_2d("ref.png")?);
//! let target = Arc::new(load_image_2d("tar.png")?);
//! let pois = grid_poi_2d(40.0, 440.0, 8.0, 40.0, 440.0, 8.0);
//!
//! // One value describing the whole run.
//! let plan = Dic2DPlan::with_subset(20, 20).with_strain(40.0, 5);
//! let report = correlate_2d(reference, target, pois, &plan)?;
//!
//! for stage in &report.stages {
//!     println!(
//!         "{:>6}  {}/{} valid  mean ZNCC {:.4}  {:?}",
//!         stage.stage, stage.valid, stage.pois, stage.mean_zncc, stage.elapsed
//!     );
//! }
//!
//!
//! // Write the result table and a dense map of the horizontal displacement.
//! let mut io = IO2D::new();
//! io.set_size(480, 480);
//! io.save_table_2d("result.csv", &report.pois)?;
//! io.save_map_2d("u.csv", &report.pois, OutputVariable::U)?;
//! # Ok(())
//! # }
//! ```
//!
//! ## The refinement stage on a GPU
//!
//! With the `gpu` feature, `correlate_2d_on_device` runs the same pipeline
//! with IC-GN on a CUDA device. Everything else -- the guess and the strain fit
//! -- stays on the CPU, so the reported speedup is the pipeline's, not the
//! stage's: **2.5x** on a measured 30 000-POI run (115 ms to 46 ms), agreeing
//! with the CPU to 0.0002 px.
//!
//! The device is the caller's to own and reuse, because opening one and
//! compiling the kernels costs tens of milliseconds:
//!
//! ```no_run
//! # #[cfg(feature = "gpu")]
//! # fn main() -> hicorr::hicorr_core::error::Result<()> {
//! use hicorr::prelude::*;
//! # use std::sync::Arc;
//! # let reference = Arc::new(Image2D::new(64, 64));
//! # let target = Arc::new(Image2D::new(64, 64));
//! # let pois = grid_poi_2d(30.0, 34.0, 4.0, 30.0, 34.0, 4.0);
//! let mut device = match GpuPipeline2D::new() {
//!     Ok(d) => d,
//!     // No device is an expected outcome, not a fault: fall back to the CPU.
//!     Err(e) if e.is_unavailable() => {
//!         let report = correlate_2d(reference, target, pois, &Dic2DPlan::with_subset(20, 20))?;
//!         # let _ = report;
//!         return Ok(());
//!     }
//!     Err(e) => return Err(e.into()),
//! };
//! let plan = Dic2DPlan::with_subset(20, 20);
//! let report = correlate_2d_on_device(reference, target, pois, &plan, &mut device)?;
//! # let _ = report;
//! # Ok(())
//! # }
//! # #[cfg(not(feature = "gpu"))]
//! # fn main() {}
//! ```
//!
//! That entry point is built for a *pair*: every call sends the reference's
//! image, its two gradient planes and the target's control net. For a time
//! series the reference is the one frame everything is measured against, so
//! `DeviceSeries2D` takes it once and each frame sends only the target's side
//! -- about **1.5x** on the correlation call, agreeing with the pair entry
//! point exactly (0.000e0 px on a measured 40-frame run):
//!
//! ```no_run
//! # #[cfg(feature = "gpu")]
//! # fn main() -> hicorr::hicorr_core::error::Result<()> {
//! use hicorr::prelude::*;
//! # use std::sync::Arc;
//! # let reference = Arc::new(Image2D::new(64, 64));
//! # let target = Arc::new(Image2D::new(64, 64));
//! # let pois = grid_poi_2d(30.0, 34.0, 4.0, 30.0, 34.0, 4.0);
//! let plan = Dic2DPlan::with_subset(20, 20);
//! let mut series = match DeviceSeries2D::open() {
//!     Ok(s) => s,
//!     // The same graceful fallback, and it is matchable rather than a string:
//!     // `CorrError::Unavailable` is the one failure a caller can route around.
//!     Err(e) if e.is_unavailable() => {
//!         let report = correlate_2d(reference, target, pois, &plan)?;
//!         # let _ = report;
//!         return Ok(());
//!     }
//!     Err(e) => return Err(e),
//! };
//! series.set_reference(reference)?;          // sent once, for the whole series
//! let report = series.correlate(target, pois, &plan)?;
//! # let _ = report;
//! # Ok(())
//! # }
//! # #[cfg(not(feature = "gpu"))]
//! # fn main() {}
//! ```
//!
//! # The six layers
//!
//! This crate is a thin facade over six crates, each of which can be used on
//! its own:
//!
//! | Crate | Responsibility | Why you would use it directly |
//! |---|---|---|
//! | [`hicorr_core`] | images, volumes, POIs, interpolation, SIMD kernels | you are writing a new algorithm |
//! | [`hicorr_dic`] | IC-GN, IC-LM, Newton-Raphson, FFT-CC, feature affine, region fit, strain | you want a stage, not a pipeline |
//! | [`hicorr_io`] | CSV, image and volume loading, map export | you are post-processing someone else's data |
//! | `hicorr_stereo` | calibration, triangulation, epipolar search (`stereo` feature) | you are doing stereo DIC |
//! | `hicorr_sift` | SIFT keypoints, descriptors and matching, 2D and 3D (`sift` feature) | you need an initial guess for a large deformation |
//! | `hicorr_gpu` | CUDA IC-GN, batched on a device (`gpu` feature) | you want the refinement stage on a GPU |
//!
//! Those last three rows are written without a link, unlike the first three:
//! each is behind a feature that a `--no-default-features` build does not
//! enable, so a link would not resolve there and `cargo doc` would warn.
//! Documenting a feature does not require depending on it -- a browser build of
//! the 2D pipeline drops the calibration and SIFT stacks and still has this
//! page.
//!
//! The dependency graph is acyclic and one-directional: `io`, `dic` and `sift`
//! depend on `core`, `io` optionally on `stereo`, and nothing depends on this
//! crate. That is deliberate -- a CLI, a web service or a GUI can depend on
//! exactly the layers it needs.
//!
//! # The three modes
//!
//! **2D DIC** ([`pipeline::correlate_2d`]) matches a subset around each POI
//! between two images of the same surface. The output is a per-POI `(u, v)`
//! displacement field, from which the same call can go on to derive surface
//! strain.
//!
//! **Volumetric DVC** ([`pipeline::correlate_3d`]) does the same with a cube of
//! voxels instead of a square of pixels, producing `(u, v, w)`. The sequence is
//! fixed: FFT-CC then IC-GN.
//!
//! **Stereo DIC** combines two synchronised 2D runs from a calibrated camera
//! pair. Each run is an ordinary [`pipeline::correlate_2d`]; then
//! `hicorr_stereo::stereovision::Stereovision` triangulates the matched
//! points into 3D. The calibration file is read by
//! [`hicorr_io::IO2D::load_calibration`]. Needs the `stereo` feature.
//!
//! # Design notes
//!
//! ## Performance
//!
//! Performance is the reason this port exists, so the choices that matter are
//! worth stating:
//!
//! * **The inner loop allocates nothing.** Every algorithm splits its state
//!   into an immutable configuration and a per-thread workspace. `rayon`'s
//!   `for_each_init` builds one workspace per worker thread, so the correlation
//!   loop contains no locks, no atomics and no `malloc`.
//! * **The reference subset is prepared once per POI, not per iteration.**
//!   IC-GN and IC-LM are inverse-compositional: the Hessian and the
//!   steepest-descent image depend only on the reference, so they are built and
//!   inverted once and reused by every iteration. That is what makes them
//!   several times faster than the forward-additive Newton-Raphson scheme the
//!   library also provides.
//! * **SIMD is selected at runtime.** [`hicorr_core`] dispatches to an
//!   AVX2+FMA path on x86-64 and falls back to scalar code elsewhere, so one
//!   binary is fast on every machine and no build flag is required to get a
//!   correct answer.
//! * **Build settings.** The workspace release profile uses fat LTO and a
//!   single codegen unit, which is what recovers cross-crate inlining for the
//!   kernels. `.cargo/config.toml` additionally sets `-C target-cpu=native`.
//!
//! ## Extensibility
//!
//! [`hicorr_dic::config::Dic2D`] and [`hicorr_dic::config::Dvc3D`] are the two
//! traits a new algorithm implements. A stage is any type that can consume a
//! `&mut [Poi2D]`, so a new initial guess, a new shape function or a new
//! reliability-guided strategy drops into [`pipeline`] without touching
//! anything else.
//!
//! [`hicorr_io`] is split the same way: [`hicorr_io::csv`] is the mechanism and
//! [`hicorr_io::IO2D`] is the policy, so a caller who needs a different column
//! layout writes their own policy rather than forking the crate.
//!
//! ## Embedding
//!
//! The workspace holds no global mutable state apart from a write-once cache of
//! the CPU feature probe that [`hicorr_core`]'s SIMD dispatch uses, reads no
//! environment variables, and never spawns a thread of its own. All parallelism
//! goes through `rayon`, which a host can steer with its own thread pool. That
//! combination is what makes this usable from a long-running service, from a
//! GUI, and from the CLI.
//!
//! On `unsafe`: [`hicorr_io`] and `hicorr_stereo` are
//! `#![forbid(unsafe_code)]`, and [`hicorr_dic`] contains none at all.
//! [`hicorr_core`] is the exception, and deliberately so -- its `unsafe` is
//! confined to three things, each with a `SAFETY` comment:
//!
//! * the AVX2+FMA intrinsics behind the runtime dispatch, guarded by a CPU
//!   probe;
//! * `#[repr(C)]` casts from the POD POI vectors to `[f32; N]`, which is what
//!   lets the SIMD kernels and the shape-function parameters share one layout;
//! * unchecked indexing in the interpolation and image-access inner loops,
//!   where the bound has already been established.
//!
//! No `unsafe` is reachable from a caller who does not ask for it.
//!
//! # Compatibility, and where the numbers differ
//!
//! The sentinel ZNCC values, the CSV column layouts and the map geometry follow
//! The original implementation, so a project measured with it can be compared against one measured
//! here without a translation step. That is a deliberate, narrow commitment:
//! file formats and failure codes, not algorithms.
//!
//! **The numbers are not meant to match.** Where the original implementation
//! has a choice that costs accuracy, this one makes the other choice, and each
//! is documented on the function that makes it:
//!
//! * the surface strain is fitted in the surface's own tangent plane, not in
//!   three world coordinates -- a plane is a two-dimensional manifold, and the
//!   third coordinate is determined only by triangulation noise;
//! * triangulation minimises the reprojection error in pixels rather than an
//!   algebraic one, so it is not biased by lens distortion;
//! * calibration down-weights an observation that disagrees with the rest,
//!   instead of letting one bad pose move twenty parameters;
//! * where the reference reads past the end of a vector on a malformed row,
//!   truncates a negative coordinate onto column zero, or discards 16-bit
//!   precision before correlating, this crate returns an error or keeps the
//!   precision.
//!
//! `docs/3d-dic-pipeline.md` states the reasoning and the measured effect of
//! each. The rule is: a file that a reference tool wrote must load, and a
//! number this tool reports must be defensible on its own.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

// Re-exported under their own names so that one dependency is enough.
// (`pub use hicorr_core as core;` would shadow the `core` crate inside this
// crate, which is more trouble than the shorter path is worth.)
pub use hicorr_core;
pub use hicorr_dic;
pub use hicorr_global;
#[cfg(feature = "gpu")]
pub use hicorr_gpu;
pub use hicorr_io;
#[cfg(feature = "sift")]
pub use hicorr_sift;
#[cfg(feature = "stereo")]
pub use hicorr_stereo;

pub mod pipeline;

/// Stereo DIC: the plan, the parallax field, and the one stereo search.
///
/// Gated on `stereo` rather than merely gated inside, because the module needs
/// a calibrated camera pair and a 2D-only build has none -- and because a
/// 2D-only build should not carry the epipolar and triangulation code at all.
#[cfg(feature = "stereo")]
pub mod stereo_pipeline;

/// Stereo DIC over a *sequence*, with the stereo match solved once.
///
/// The correspondence between the two cameras is fixed by the reference, so
/// each frame is two independent 2D tracks and a triangulation -- no per-frame
/// epipolar search. See the module documentation for the cost argument and for
/// the epipolar residual that replaces the consistency check a per-frame stereo
/// match used to provide.
#[cfg(feature = "stereo")]
pub mod stereo_sequence;

pub use crate::pipeline::{
    correlate_2d, correlate_2d_cached, correlate_2d_files, correlate_3d, Dic2DPlan, Dic2DReport,
    Dvc3DPlan, Dvc3DReport, InitialGuess, ReferenceCache, Refinement, StageReport, StrainConfig,
};
#[cfg(feature = "gpu")]
pub use crate::pipeline::{correlate_2d_on_device, DeviceSeries2D};
#[cfg(feature = "stereo")]
pub use crate::stereo_pipeline::{
    major_in_plane, measure_parallax, parallax_at, parallax_plane_at, planarity, strain_range,
    Dic2DSPlan, Planarity, StrainRange,
};
#[cfg(feature = "stereo")]
pub use crate::stereo_sequence::{
    SequenceState, StereoFrameReport, StereoReference, StereoSequence, TrackSeed,
};

/// The crate version.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Everything you normally want in scope.
///
/// The five sub-crates' preludes do not collide, so this is a plain union of
/// them plus [`pipeline`]. Glob-importing it alongside one sub-crate's prelude
/// is therefore safe.
///
/// ```no_run
/// use hicorr::prelude::*;
/// use std::sync::Arc;
///
/// # fn main() -> hicorr::hicorr_core::error::Result<()> {
/// # let reference = Arc::new(Image2D::new(64, 64));
/// # let target = Arc::new(Image2D::new(64, 64));
/// // `Image2D`, `grid_poi_2d`, `Dic2DPlan` and `Refinement` all come from the
/// // one import above.
/// let plan = Dic2DPlan {
///     refinement: Refinement::Iclm1,
///     ..Dic2DPlan::with_subset(20, 20)
/// };
/// let pois = grid_poi_2d(30.0, 34.0, 4.0, 30.0, 34.0, 4.0);
/// let report = correlate_2d(reference, target, pois, &plan)?;
/// # let _ = report;
/// # Ok(())
/// # }
/// ```
pub mod prelude {
    pub use hicorr_core::prelude::*;
    pub use hicorr_dic::prelude::*;
    pub use hicorr_global::{
        compare, Element, FieldComparison, GlobalDic, GlobalPlan, GlobalReport, Mesh,
        StrainComparison,
    };
    #[cfg(feature = "gpu")]
    pub use hicorr_gpu::prelude::*;
    pub use hicorr_io::prelude::*;
    #[cfg(feature = "sift")]
    pub use hicorr_sift::prelude::*;
    #[cfg(feature = "stereo")]
    pub use hicorr_stereo::prelude::*;

    pub use crate::pipeline::{
        correlate_2d, correlate_2d_files, correlate_3d, Dic2DPlan, Dic2DReport, Dvc3DPlan,
        Dvc3DReport, InitialGuess, Refinement, StageReport, StrainConfig,
    };
    #[cfg(feature = "gpu")]
    pub use crate::pipeline::{correlate_2d_on_device, DeviceSeries2D};
    #[cfg(feature = "stereo")]
    pub use crate::stereo_pipeline::{
        major_in_plane, measure_parallax, parallax_at, parallax_plane_at, planarity, strain_range,
        Dic2DSPlan, Planarity, StrainRange,
    };
    #[cfg(feature = "stereo")]
    pub use crate::stereo_sequence::{
        SequenceState, StereoFrameReport, StereoReference, StereoSequence, TrackSeed,
    };
}
