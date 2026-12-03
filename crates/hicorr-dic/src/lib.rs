//! # hicorr-dic
//!
//! Digital image correlation algorithms: the per-subset stages that turn a pair
//! of images into a displacement field, and a field into a strain tensor.
//!
//! Each algorithm is a pure function of its configuration and its inputs,
//! behind one trait, so the pipeline in the `hicorr` crate can order them
//! without knowing which ones they are. Nothing here owns a thread pool, a
//! global, or a lock.
//!
//! ## Algorithms
//!
//! | Module | Provides | Reference |
//! |--------|----------|-----------|
//! | [`icgn`] | `Icgn2D1`, `Icgn2D2`, `Icgn3D1` | Jiang 2015, Gao 2015, Yang 2021 |
//! | [`nr`] | `Nr2D1` (forward-additive Gauss-Newton) | Bruck 1989 |
//! | [`iclm`] | `Iclm2D1`, `Iclm2D2` (Levenberg-Marquardt) | Chen & Jungstedt 2022 |
//! | [`fftcc`] | `Fftcc2D`, `Fftcc3D` (FFT cross-correlation) | Jiang 2015, Wang 2016 |
//! | [`rgdic`] | `Rgdic2D` (reliability-guided seeding, tiled) | Pan 2009 |
//! | [`feature`] | `FeatureAffine` (feature-guided affine estimate) | Yang 2020, 2021 |
//! | [`strain`] | `Strain` (2D / stereo / volumetric) | Pan 2007 |
//!
//! Stereo matching (`EpipolarSearch`) and camera calibration live in
//! `hicorr-stereo`, because they need a calibrated camera pair rather than a
//! single image.
//!
//! ## Design
//!
//! Every algorithm implements [`Dic2D`](crate::config::Dic2D) or
//! [`Dvc3D`](crate::config::Dvc3D), which splits state into an immutable
//! configuration plus a per-thread
//! [`Workspace`](crate::config::Dic2D::Workspace).  That means
//!
//! * no locks, no atomics and no `omp_get_thread_num()` bookkeeping;
//! * no allocation inside the correlation loop -- workspaces are created once
//!   per worker thread by `rayon`;
//! * algorithms stay composable: a stage is any type that can consume a
//!   `&mut [Poi2D]`, so `hicorr::pipeline` can order them without knowing which
//!   ones they are.
//!
//! ```no_run
//! use hicorr_core::prelude::*;
//! use hicorr_dic::prelude::*;
//! use std::sync::Arc;
//!
//! # fn main() -> hicorr_core::error::Result<()> {
//! let ref_img = Arc::new(Image2D::new(512, 512));
//! let tar_img = Arc::new(Image2D::new(512, 512));
//!
//! // 1. Integer-pixel initial guess.
//! let mut fftcc = Fftcc2D::new(ref_img.clone(), tar_img.clone(), 16, 16)?;
//! fftcc.prepare()?;
//!
//! // 2. Sub-pixel refinement.  IC-GN is the default; swap in Iclm2D1 when the
//! //    initial guess may be poor and robustness matters more than speed.
//! let mut icgn = Icgn2D1::new(ref_img, tar_img, 16, 16, 1e-4, 20)?;
//! icgn.prepare()?;
//!
//! let mut pois = grid_poi_2d(30.0, 480.0, 8.0, 30.0, 480.0, 8.0);
//! fftcc.compute_all(&mut pois);
//! icgn.compute_all(&mut pois);
//! # Ok(())
//! # }
//! ```

pub mod config;
pub mod feature;
pub mod fft;
pub mod fftcc;
pub mod icgn;
pub mod iclm;
pub mod contour;
pub mod extensometer;
pub mod neighbor;
pub mod outlier;
pub mod nr;
pub mod region_fit;
pub mod rgdic;
pub(crate) mod rng;
pub(crate) mod sd;
pub mod strain;
#[cfg(any(test, feature = "testutil"))]
pub mod testutil;

/// Everything you normally want in scope.
pub mod prelude {
    pub use crate::config::{
        check_pair_2d, check_pair_3d, subset_centre, subset_centre_3d, Dic2D, Dic2DConfig,
        Dic3DConfig, Dvc3D, SubsetSizing,
    };
    pub use crate::feature::{FeatureAffine2D, FeatureAffine3D, RansacConfig, RansacStopping};
    pub use crate::fftcc::{Fftcc2D, Fftcc3D};
    pub use crate::icgn::{Icgn2D1, Icgn2D2, Icgn3D1};
    pub use crate::iclm::{DampingParameter, Iclm2D1, Iclm2D2};
    pub use crate::contour::{rasterize, ScalarGrid};
    pub use crate::extensometer::{Extensometer, ExtensometerReading};
    pub use crate::neighbor::NearestNeighbor;
    pub use crate::outlier::{reject_2d, OutlierConfig, OutlierReport};
    pub use crate::nr::Nr2D1;
    pub use crate::region_fit::{RegionFit2D, RegionFit3D, RegionFitWorkspace};
    pub use crate::strain::{Strain, StrainApproximation, StrainDescription, StrainMode};
}

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
