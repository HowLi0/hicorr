//! Stereo and 3D reconstruction for [`hicorr`](https://docs.rs/hicorr).
//!
//! This crate covers the parts of the original implementation that need a *calibrated pair* of
//! cameras rather than a single image:
//!
//! * [`calibration`] -- camera intrinsics, extrinsics and lens distortion;
//! * [`solve`] -- recovering a camera from views of a planar calibration target;
//! * [`target`] -- finding that target's features in an image;
//! * [`calib_file`] -- reading and writing the result, in OpenCV's own format;
//! * [`refine`] -- the non-linear least-squares step both solvers share;
//! * [`stereo_solve`] -- where the second camera is, and whether the pair agrees;
//! * [`stereovision`] -- triangulating a 3D point from two 2D observations;
//! * [`epipolar`] -- matching a point across the pair by searching along the
//!   epipolar line.
//!
//! Together these turn two 2D displacement fields into one 3D displacement
//! field, which is what "3D/stereo DIC" means.
//!
//! # Coordinates
//!
//! A recurring source of error in stereo code is mixing up the two coordinate
//! systems involved, so they are named consistently throughout:
//!
//! * **sensor** (also *pixel*) coordinates are what a detector produces --
//!   `(0, 0)` is the centre of the top-left pixel.  A [`Poi2D`] holds these.
//! * **image** (also *retina*) coordinates are sensor coordinates with the
//!   intrinsic matrix undone.  Lens distortion is defined here.
//! * **world** coordinates are millimetres in the calibration target's frame;
//!   the [`Point3D`] values produced by triangulation are in this frame.
//!
//! [`Poi2D`]: hicorr_core::poi::Poi2D
//! [`Point3D`]: hicorr_core::point::Point3D

pub mod board;
pub mod dots;
pub mod calib_file;
pub mod calibration;
pub mod circlesgrid;
pub mod epipolar;
pub mod refine;
pub mod solve;
pub mod stereo_solve;
pub mod stereovision;
pub mod target;

/// Synthetic scenes for the tests: a speckled surface and the two views of it.
///
/// Behind a feature rather than `#[cfg(test)]` because the crate that *drives*
/// this one -- the stereo pipeline in `hicorr` -- is the crate whose tests need
/// a fixture, and a fixture it kept to itself would be a second one.
#[cfg(any(test, feature = "testutil"))]
pub mod testutil;

/// Everything a typical caller needs.
pub mod prelude {
    pub use crate::board::{assemble, lattice, Board, Lattice, Placed, PlacedView};
    pub use crate::dots::{detect as detect_dots, Dot};
    pub use crate::calib_file::{CalibrationDocument, CameraRecord, Quality, RelativePose};
    pub use crate::calibration::{Calibration, CameraExtrinsics, CameraIntrinsics};
    pub use crate::circlesgrid::{
        find_circles_grid, find_circles_grid_sized, CirclesGrid, CirclesGridFinderParameters,
    };
    pub use crate::epipolar::{EpipolarSearch, EpipolarSearchWorkspace};
    pub use crate::solve::{planar_grid, solve, CalibrationReport, Solution, View};
    pub use crate::stereo_solve::{
        solve_rig, solve_rig_mono_first, FrameCandidate, MonoCalibration, MonoFirstReport, Rig,
        StereoReport, StereoView, ViewResiduals,
    };
    pub use crate::stereovision::{MultiView, Stereovision};
    pub use crate::target::{
        detect, dot_candidates, dot_centres, lattice_diagnosis, lattice_extent, Detected,
        TargetKind, TargetSpec,
    };
}

/// Crate version, re-exported so a host can report it.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
