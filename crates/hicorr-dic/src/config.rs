//! Shared configuration and the algorithm traits.

use hicorr_core::error::{CorrError, Result};
use hicorr_core::image::{Image2D, Image3D};
use hicorr_core::poi::{Poi2D, Poi3D};
use hicorr_core::point::{Point2D, Point3D};
use rayon::prelude::*;
use std::sync::Arc;

/// The integer pixel a reference subset is cut around.
///
/// A reference subset is an exact integer slice of the reference image --
/// which is what lets its steepest-descent planes be built once from integer
/// gradients -- so a POI whose `location` is fractional is served by the slice
/// centred on `floor(location)`.  The target lattice has to be anchored on
/// that same pixel, and this function is the single definition of which pixel
/// that is, shared by every solver and by the device path.
///
/// Anchoring the target on the fractional `location` instead measures
/// `displacement - frac(location)`.  That is not a rounding difference: it is
/// a different number for every POI, it leaves the ZNCC at 0.998 so nothing
/// looks broken, and in a strain field -- where neighbouring POIs'
/// displacements are differenced -- it is a fake gradient of up to one pixel
/// per POI spacing.
///
/// The displacement of a pattern is invariant to which pixel the lattice is
/// anchored on, so moving the target onto this pixel changes no answer except
/// the one that was wrong.
///
/// It is `floor` and not a cast on purpose.  A POI a fraction of a pixel
/// outside the image would truncate toward zero and the subset would jump a
/// whole pixel; the callers' own bounds checks make that unreachable today,
/// but a rule that depends on a check three functions away is a rule that
/// breaks quietly when the check moves.
#[inline]
pub fn subset_centre(location: Point2D) -> Point2D {
    Point2D::new(location.x.floor(), location.y.floor())
}

/// The 3D counterpart of [`subset_centre`], for the volumetric solvers.
#[inline]
pub fn subset_centre_3d(location: Point3D) -> Point3D {
    Point3D::new(location.x.floor(), location.y.floor(), location.z.floor())
}

/// How the subset radius is chosen.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum SubsetSizing {
    /// Use the configured radius for every POI.
    Fixed { rx: i32, ry: i32 },
    /// Use the radius stored on each POI (`Poi2D::subset_radius`), which is
    /// what the self-adaptive / speckle-size-driven workflows produce.
    PerPoi,
    /// Recompute the radius per POI from the local speckle size.
    Auto { min: i32, max: i32 },
}

impl SubsetSizing {
    /// The radius to use for a given POI.
    #[inline]
    pub fn resolve_2d(&self, poi: &Poi2D, speckle_radius: f32) -> (i32, i32) {
        match *self {
            SubsetSizing::Fixed { rx, ry } => (rx, ry),
            SubsetSizing::PerPoi => {
                let (rx, ry) = poi.subset_radius_int();
                if rx >= 1 && ry >= 1 {
                    (rx, ry)
                } else {
                    (16, 16)
                }
            }
            SubsetSizing::Auto { min, max } => {
                let r = (speckle_radius * 2.0).round() as i32;
                (r.clamp(min, max), r.clamp(min, max))
            }
        }
    }
}

/// Common 2D DIC configuration.
#[derive(Debug, Clone)]
pub struct Dic2DConfig {
    pub sizing: SubsetSizing,
    /// Use all available cores when correlating a queue of POIs.
    pub parallel: bool,
}

impl Default for Dic2DConfig {
    fn default() -> Self {
        Dic2DConfig {
            sizing: SubsetSizing::Fixed { rx: 16, ry: 16 },
            parallel: true,
        }
    }
}

/// Common 3D DVC configuration.
#[derive(Debug, Clone)]
pub struct Dic3DConfig {
    pub rx: i32,
    pub ry: i32,
    pub rz: i32,
    pub parallel: bool,
}

impl Default for Dic3DConfig {
    fn default() -> Self {
        Dic3DConfig {
            rx: 16,
            ry: 16,
            rz: 16,
            parallel: true,
        }
    }
}

/// A 2D DIC algorithm.
///
/// `Workspace` holds the scratch buffers a single worker needs; the default
/// [`Dic2D::compute_all`] creates one per rayon worker so no allocation happens
/// inside the hot loop.
pub trait Dic2D: Send + Sync {
    /// Per-worker scratch space.
    type Workspace: Send;

    /// Allocate a fresh workspace.
    fn workspace(&self) -> Self::Workspace;

    /// Correlate one POI, updating it in place.
    fn compute(&self, poi: &mut Poi2D, ws: &mut Self::Workspace);

    /// Human-readable algorithm name.
    fn name(&self) -> &'static str;

    /// Correlate a single POI, allocating a throw-away workspace.
    fn compute_one(&self, poi: &mut Poi2D) {
        let mut ws = self.workspace();
        self.compute(poi, &mut ws);
    }

    /// Correlate a queue of POIs in parallel.
    fn compute_all(&self, pois: &mut [Poi2D]) {
        pois.par_iter_mut()
            .for_each_init(|| self.workspace(), |ws, poi| self.compute(poi, ws));
    }

    /// Correlate a queue sequentially (useful for deterministic profiling).
    fn compute_all_serial(&self, pois: &mut [Poi2D]) {
        let mut ws = self.workspace();
        for poi in pois.iter_mut() {
            self.compute(poi, &mut ws);
        }
    }
}

/// A volumetric (DVC) algorithm.
pub trait Dvc3D: Send + Sync {
    type Workspace: Send;

    fn workspace(&self) -> Self::Workspace;
    fn compute(&self, poi: &mut Poi3D, ws: &mut Self::Workspace);
    fn name(&self) -> &'static str;

    fn compute_one(&self, poi: &mut Poi3D) {
        let mut ws = self.workspace();
        self.compute(poi, &mut ws);
    }

    fn compute_all(&self, pois: &mut [Poi3D]) {
        pois.par_iter_mut()
            .for_each_init(|| self.workspace(), |ws, poi| self.compute(poi, ws));
    }

    /// Correlate a queue sequentially (useful for deterministic profiling).
    ///
    /// The counterpart of [`Dic2D::compute_all_serial`], and it exists for the
    /// same reason: DVC's per-voxel cost varies with how much of the volume is
    /// inside the bounds, so a run that has to be replayed voxel by voxel is the
    /// one where a profiler is worth attaching.
    fn compute_all_serial(&self, pois: &mut [Poi3D]) {
        let mut ws = self.workspace();
        for poi in pois.iter_mut() {
            self.compute(poi, &mut ws);
        }
    }
}

/// Validate that two images can be correlated with each other.
pub fn check_pair_2d(ref_img: &Image2D, tar_img: &Image2D) -> Result<()> {
    if ref_img.width() == 0 || ref_img.height() == 0 {
        return Err(CorrError::MissingReference);
    }
    if tar_img.width() == 0 || tar_img.height() == 0 {
        return Err(CorrError::MissingTarget);
    }
    if ref_img.dims() != tar_img.dims() {
        return Err(CorrError::ImageSizeMismatch {
            ref_dims: ref_img.dims(),
            tar_dims: tar_img.dims(),
        });
    }
    Ok(())
}

/// Validate a pair of volumes.
pub fn check_pair_3d(ref_img: &Image3D, tar_img: &Image3D) -> Result<()> {
    if ref_img.dims() != tar_img.dims() {
        return Err(CorrError::Other(format!(
            "reference volume {:?} and target volume {:?} differ",
            ref_img.dims(),
            tar_img.dims()
        )));
    }
    Ok(())
}

/// The default interpolation used by the iterative algorithms.
pub type DefaultInterp = hicorr_core::interp::Bspline2D;

/// Convenience alias for a shared image handle.
pub type SharedImage2D = Arc<Image2D>;
/// Convenience alias for a shared volume handle.
pub type SharedImage3D = Arc<Image3D>;

#[cfg(test)]
mod tests {
    use super::*;
    use hicorr_core::point::Point2D;

    /// The anchor is the pixel *below* the location, not the one nearest zero.
    ///
    /// The two differ only for a negative coordinate, which the solvers'
    /// bounds checks make unreachable -- but a subset that jumps a whole pixel
    /// because a check moved is the kind of thing that is found a year later
    /// from a strain map.
    #[test]
    fn subset_centre_is_a_floor_not_a_cast() {
        assert_eq!(
            subset_centre(Point2D::new(10.0, 10.0)),
            Point2D::new(10.0, 10.0)
        );
        let f = subset_centre(Point2D::new(10.75, 10.25));
        assert_eq!((f.x, f.y), (10.0, 10.0));
        let n = subset_centre(Point2D::new(-0.5, -1.5));
        assert_eq!((n.x, n.y), (-1.0, -2.0));
        let n3 = subset_centre_3d(hicorr_core::point::Point3D::new(4.5, -0.5, 2.0));
        assert_eq!((n3.x, n3.y, n3.z), (4.0, -1.0, 2.0));
    }

    #[test]
    fn subset_sizing_fixed() {
        let s = SubsetSizing::Fixed { rx: 20, ry: 15 };
        let mut p = Poi2D::new(10.0, 10.0);
        p.subset_radius = Point2D::new(3.0, 3.0);
        assert_eq!(s.resolve_2d(&p, 4.0), (20, 15));
    }

    #[test]
    fn subset_sizing_per_poi_falls_back() {
        let s = SubsetSizing::PerPoi;
        let mut p = Poi2D::new(10.0, 10.0);
        assert_eq!(s.resolve_2d(&p, 4.0), (16, 16));
        p.subset_radius = Point2D::new(7.0, 9.0);
        assert_eq!(s.resolve_2d(&p, 4.0), (7, 9));
    }

    #[test]
    fn subset_sizing_auto_clamps() {
        let s = SubsetSizing::Auto { min: 8, max: 24 };
        let p = Poi2D::new(0.0, 0.0);
        assert_eq!(s.resolve_2d(&p, 4.0), (8, 8));
        assert_eq!(s.resolve_2d(&p, 40.0), (24, 24));
        assert_eq!(s.resolve_2d(&p, 9.0), (18, 18));
    }

    #[test]
    fn pair_check_detects_mismatch() {
        let a = Image2D::new(32, 32);
        let b = Image2D::new(32, 16);
        assert!(check_pair_2d(&a, &b).is_err());
        assert!(check_pair_2d(&a, &Image2D::new(32, 32)).is_ok());
    }
}
