//! Optional CUDA acceleration for `hicorr`.
//!
//! # What this crate is for
//!
//! The CPU path is already vectorised: an IC-GN iteration spends 94.7% of its
//! time in one AVX2+FMA resampling loop, and that loop runs at 8.45 ns per
//! sample. There is not much left to win by rearranging it. A GPU wins by doing
//! a *different* thing -- running tens of thousands of subsets at once -- and
//! that changes the shape of the caller as much as the kernel.
//!
//! # The one rule
//!
//! **Turning the accelerator on must not change the answer.** Every kernel here
//! has a CPU counterpart, and the tests compare them sample by sample. A GPU
//! path that produces even slightly different numbers would make every
//! reference comparison in the workspace meaningless, because you could no
//! longer tell a real regression from a change of back end.
//!
//! That rule is also why this is a separate crate rather than a feature of
//! `hicorr-dic`: the DIC crate stays pure, dependency-free and identical on
//! every machine, and the accelerator is something you opt into.
//!
//! # Batching is a requirement, not a preference
//!
//! A 33x33 subset is 1089 samples. A kernel launch costs about five
//! microseconds, so one launch per subset would spend 4.6 ns per sample on
//! overhead alone -- over half the CPU's entire budget. Accelerating a single
//! POI at a time is *slower* than not accelerating. Everything in this crate
//! therefore takes a batch, and the smallest useful batch is thousands of POIs.
//!
//! # Falling back
//!
//! [`GpuResampler::new`] returns [`GpuError::Unavailable`] on a machine with no
//! device, and that is a normal outcome rather than a fault. The crate also
//! builds without the `cuda` feature, in which case every entry point reports
//! the same thing -- so a caller needs no `cfg` of its own:
//!
//! ```no_run
//! use hicorr_gpu::GpuResampler;
//!
//! fn open() -> Result<Option<GpuResampler>, hicorr_gpu::GpuError> {
//!     match GpuResampler::new() {
//!         Ok(r) => Ok(Some(r)),
//!         // No device on this machine: the CPU path is the answer, not an error.
//!         Err(e) if e.is_unavailable() => Ok(None),
//!         Err(e) => Err(e),
//!     }
//! }
//! ```
//!
//! # Where the acceleration is worth having
//!
//! In descending order of measured CPU cost, which is the order they were
//! implemented:
//!
//! | Stage | Share of a CPU iteration | Status |
//! |---|---|---|
//! | Affine-lattice resample | 94.7% | [`GpuResampler`] |
//! | The six steepest-descent dot products | ~3% | [`GpuIcgn2D1`] |
//! | Zero-mean, scaled difference, sum of squares | ~2% | [`GpuIcgn2D1`] |
//! | FFT-CC initial guess | separate stage | [`GpuFftcc2D`] |
//! | SIFT pyramid and matching | separate pipeline | not yet |
//!
//! [`GpuPipeline2D`] owns the first four at once, so a DIC run can put both of
//! its correlation stages on the device with a single image upload.
//!
//! The first three share one property that makes them easy: the inverse-
//! compositional formulation means the reference subset, the steepest-descent
//! images and the inverse Hessian are computed **once** per POI and reused for
//! every iteration. They can be uploaded once and never touched again.

#![deny(missing_docs)]

pub mod device;
pub mod epipolar;
pub mod error;
pub(crate) mod fft;
pub mod fftcc;
pub mod icgn;
pub mod kernels;
pub mod linalg;
pub mod pipeline;
pub mod prefilter;
pub mod resample;
pub mod resample3d;

pub use device::{DeviceInfo, GpuDevice};
pub use error::{GpuError, Result};
pub use epipolar::{score_trials, GpuEpipolar};
pub use fftcc::{correlate_into, GpuFftcc2D, GpuFftccOutcome};
pub use icgn::{GpuIcgn2D1, GpuIcgnConfig, GpuPoiResult};
pub use pipeline::{GpuPair2D, GpuPipeline2D, GpuPipelineReport};
pub use linalg::GpuLinAlg;
pub use resample::GpuResampler;
pub use resample3d::{resample_cpu, GpuResampler3D, Lattice3D};

/// Everything you normally want in scope.
pub mod prelude {
    pub use crate::device::DeviceInfo;
    pub use crate::error::GpuError;
    pub use crate::epipolar::{score_trials, GpuEpipolar};
    pub use crate::fftcc::{correlate_into, GpuFftcc2D, GpuFftccOutcome};
    pub use crate::icgn::{GpuIcgn2D1, GpuIcgnConfig, GpuPoiResult};
    pub use crate::pipeline::{GpuPair2D, GpuPipeline2D, GpuPipelineReport};
    pub use crate::linalg::GpuLinAlg;
    pub use crate::resample::GpuResampler;
    pub use crate::resample3d::{resample_cpu, GpuResampler3D, Lattice3D};
}
