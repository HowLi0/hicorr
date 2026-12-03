//! # hicorr-core
//!
//! Data structures, interpolation and numerical kernels shared by every other
//! `hicorr` crate.  Nothing in here knows about a specific DIC algorithm, which
//! is what makes the algorithm crates in `hicorr-dic` easy to extend.
//!
//! ## Layout
//!
//! | Module | Contents |
//! |--------|----------|
//! | [`point`] | `Point2D` / `Point3D` and the geometry a kernel needs |
//! | [`poi`] | points of interest, shape vectors, ZNCC sentinels |
//! | [`image`] | `Image2D` / `Image3D` / `ColorfulImage2D` containers |
//! | [`subset`] | correlation subsets |
//! | [`defaults`] | solver defaults shared by every implementation |
//! | [`deformation`] | 1st/2nd-order 2D and 1st-order 3D shape functions |
//! | [`gradient`] | 4th-order central-difference gradient maps |
//! | [`interp`] | bilinear and B-spline interpolation |
//! | [`linalg`] | fixed-size matrix inverse / least squares |
//! | [`simd`] | portable vectorised reductions |
//!
//! ## Performance notes
//!
//! * Images are one contiguous `Vec<f32>`; index arithmetic is a single
//!   multiply-add and the row-wise kernels are prefetch-friendly.
//! * [`interp::Interpolation2D::sample_affine_grid`] exists because the IC-GN
//!   loop needs an entire warped subset at once; batching lets an
//!   implementation hoist bounds checks, use a branch-free interior loop and
//!   exploit the fact that the sample locations form a lattice.
//! * [`simd`] dispatches to AVX2 + FMA at runtime, so the crate is fast on any
//!   Haswell-or-newer CPU without requiring `-C target-cpu=native`.

pub mod defaults;
pub mod deformation;
pub mod error;
pub mod gradient;
pub mod image;
pub mod interp;
pub mod linalg;
pub mod poi;
pub mod point;
pub mod simd;
pub mod subset;

/// Everything you normally want in scope.
pub mod prelude {
    pub use crate::deformation::{AffineWarp2D, QuadraticWarp2D, AffineWarp3D};
    pub use crate::error::{CorrError, Result};
    pub use crate::gradient::{Gradient2D, Gradient3D};
    pub use crate::image::{ColorfulImage2D, Image2D, Image3D};
    pub use crate::interp::{
        AffineGrid, Bilinear2D, Bilinear3D, Bspline2D, Interpolation2D, Interpolation3D,
        LocalBspline2D, TricubicBspline,
    };
    pub use crate::poi::{
        grid_poi_2d, grid_poi_3d, sort_by_zncc_desc, DisplacementVector3D, Poi2D, StereoPoi, Poi3D,
        Result2D, Result2DS, Result3D, ShapeVector2D, ShapeVector3D, StrainQuality,
        StrainUncertainty,
        StrainVector2D, StrainVector3D,
    };
    pub use crate::point::{Point2D, Point3D};
    pub use crate::subset::{root_weights, weight_sum, Subset2D, Subset3D, SubsetShape};
}

/// Crate version, re-exported so the CLI can report it.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
