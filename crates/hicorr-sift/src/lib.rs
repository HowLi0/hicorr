//! SIFT feature detection and matching, for 2D images and 3D volumes.
//!
//! Two independent implementations live here, because the literature has two:
//!
//! | Type | Method | Descriptor |
//! |------|--------|-----------|
//! | [`Sift2D`] | Lowe, *IJCV* 60(2), 2004 | 128 = 4x4 cells x 8 orientations |
//! | [`Sift3D`] | Rister et al., *IEEE TIP* 26(10), 2017 | 768 = 4x4x4 cells x 12 bins |
//!
//! They share only the scale-space machinery in [`gaussian`]; the 2D and 3D
//! orientation and descriptor schemes have nothing in common, and pretending
//! otherwise would make both harder to read.
//!
//! # Where this sits in a DIC pipeline
//!
//! Feature matching is not a correlation method -- it produces a handful of
//! correspondences, not a displacement field.  What it buys is an *initial
//! guess*: run SIFT, hand the matched pairs to
//! [`FeatureAffine2D`](https://docs.rs/hicorr-dic/latest/hicorr_dic/feature/struct.FeatureAffine2D.html)
//! (or `RegionFit2D`) to spread them over the POI grid, and IC-GN then starts
//! from a few pixels out instead of from zero.  That matters whenever the
//! deformation is too large for FFT-CC to bridge on its own.

pub mod gaussian;
pub mod sift2d;
pub mod sift3d;

pub use sift2d::{
    match_features, Features2D, Keypoint2D, MatchedKeypoints2D, Sift2D, Sift2DConfig,
    DESCRIPTOR_LEN,
};
pub use sift3d::{
    monodirectional_match, ExtremumNeighbourhood, Features3D, Keypoint3D, MatchedKeypoints3D,
    Sift3D, Sift3DConfig, DESC3D_LEN,
};

/// Everything you normally want in scope.
///
/// The sub-modules' names do not collide with the other crates' preludes, so
/// glob-importing this alongside them is safe.
///
/// ```no_run
/// use hicorr_sift::prelude::*;
/// use hicorr_core::image::Image2D;
///
/// let sift = Sift2D::new();
/// let features = sift.detect(&Image2D::new(256, 256));
/// println!("{} keypoints", features.len());
/// ```
pub mod prelude {
    pub use crate::sift2d::{
        match_features, Features2D, Keypoint2D, MatchedKeypoints2D, Sift2D, Sift2DConfig,
        DESCRIPTOR_LEN,
    };
    pub use crate::sift3d::{
        monodirectional_match, ExtremumNeighbourhood, Features3D, Keypoint3D, MatchedKeypoints3D,
        Sift3D, Sift3DConfig, DESC3D_LEN,
    };
}
