//! Region of interest.
//!
//! # What an ROI buys
//!
//! Two different things, which is why the type and the policy are separate:
//!
//! - **A compute bound.**  Correlation cost is linear in the number of POIs, so
//!   measuring a tenth of the field costs a tenth of the time.  This is the
//!   only lever in the whole engine that scales the dominant cost, IC-GN.
//! - **A moving specimen.**  In a tensile test the grips translate, so a grid
//!   fixed in camera coordinates walks off the specimen.  Tracking the region
//!   the POIs actually occupy keeps the measurement on the material.
//!
//! The second is the one that bites in practice: a sequence does not fail by
//! being slow, it fails by the grid quietly leaving the sample.

use hicorr_core::poi::Poi2D;

/// A half-open pixel rectangle: `x0 <= x < x1`, `y0 <= y < y1`.
///
/// Half-open rather than inclusive because it composes.  `width()` is a
/// subtraction rather than a subtraction plus one, two adjacent regions share a
/// boundary without overlapping, and an empty region is expressible
/// (`x0 == x1`) -- which an inclusive rectangle cannot say without a sentinel.
///
/// The coordinates are `i32` and may be negative, because a tracked region is
/// routinely built by expanding past an image edge and only clamped afterwards.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Roi {
    /// Left edge, inclusive.
    pub x0: i32,
    /// Top edge, inclusive.
    pub y0: i32,
    /// Right edge, exclusive.
    pub x1: i32,
    /// Bottom edge, exclusive.
    pub y1: i32,
}

impl Roi {
    /// Build a rectangle, swapping the corners if they are given the other way
    /// round.
    ///
    /// Normalising here rather than rejecting means a caller that computes
    /// corners from a dragged rectangle, or from a union of points, cannot
    /// produce a negative-width region by accident.  A negative width would
    /// otherwise sail through every arithmetic check and show up as an empty
    /// measurement much later.
    pub fn new(x0: i32, y0: i32, x1: i32, y1: i32) -> Self {
        Roi {
            x0: x0.min(x1),
            y0: y0.min(y1),
            x1: x0.max(x1),
            y1: y0.max(y1),
        }
    }

    /// The whole image.
    pub fn full(width: usize, height: usize) -> Self {
        Roi {
            x0: 0,
            y0: 0,
            x1: width as i32,
            y1: height as i32,
        }
    }

    /// Width in pixels.  Never negative -- [`Roi::new`] guarantees `x0 <= x1`.
    pub fn width(&self) -> i32 {
        self.x1 - self.x0
    }

    /// Height in pixels.
    pub fn height(&self) -> i32 {
        self.y1 - self.y0
    }

    /// Pixels covered.
    pub fn area(&self) -> i64 {
        self.width() as i64 * self.height() as i64
    }

    /// Whether the region covers no pixels.
    pub fn is_empty(&self) -> bool {
        self.width() <= 0 || self.height() <= 0
    }

    /// Whether a point lies inside, with the right and bottom edges excluded.
    pub fn contains(&self, x: f32, y: f32) -> bool {
        x >= self.x0 as f32 && x < self.x1 as f32 && y >= self.y0 as f32 && y < self.y1 as f32
    }

    /// Grow the region by `margin` pixels on every side.
    ///
    /// Not clamped: the caller decides when to clamp, because a margin is
    /// usually applied *before* the image bounds are known -- the whole point
    /// of a margin is that the region may need to reach past where it started.
    pub fn expand(&self, margin: i32) -> Self {
        Roi {
            x0: self.x0 - margin,
            y0: self.y0 - margin,
            x1: self.x1 + margin,
            y1: self.y1 + margin,
        }
    }

    /// Clip to an image of this size.
    ///
    /// A region entirely outside the image becomes empty rather than being
    /// pulled inside it: reporting zero pixels is the honest answer, and the
    /// policies above treat an empty result as a reason to widen rather than as
    /// a reason to measure a region the user did not ask for.
    pub fn clamp(&self, width: usize, height: usize) -> Self {
        let (w, h) = (width as i32, height as i32);
        Roi {
            x0: self.x0.clamp(0, w),
            y0: self.y0.clamp(0, h),
            x1: self.x1.clamp(0, w),
            y1: self.y1.clamp(0, h),
        }
    }

    /// The smallest region covering both.
    pub fn union(&self, other: &Roi) -> Self {
        Roi {
            x0: self.x0.min(other.x0),
            y0: self.y0.min(other.y0),
            x1: self.x1.max(other.x1),
            y1: self.y1.max(other.y1),
        }
    }

    /// The overlap, which is empty when they do not touch.
    pub fn intersect(&self, other: &Roi) -> Self {
        Roi {
            x0: self.x0.max(other.x0),
            y0: self.y0.max(other.y0),
            x1: self.x1.min(other.x1),
            y1: self.y1.min(other.y1),
        }
    }

    /// Whether every POI in `pois` is inside.
    ///
    /// The engine uses this to recognise the common case -- a full-frame region
    /// over a grid that fits -- and take a path with no per-frame allocation.
    pub fn contains_all(&self, pois: &[Poi2D]) -> bool {
        pois.iter()
            .all(|p| self.contains(p.location.x, p.location.y))
    }
}

/// How the region for the next frame is chosen.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RoiPolicy {
    /// The whole image.  No filtering, no allocation, no surprises.
    Full,
    /// A region the user drew, held fixed in camera coordinates.
    ///
    /// Right when the camera is fixed and the feature of interest is fixed --
    /// a notch, a weld toe, a crack tip being watched.
    Fixed(Roi),
    /// Follow the POIs: the region is the union of where every valid POI is and
    /// where it was measured to have gone, expanded by `margin`.
    ///
    /// # Why the *measured destination* and not just the positions
    ///
    /// A region around where the POIs currently are would exclude the material
    /// that is about to be measured, because the material moves between the
    /// two frames.  The region has to contain both ends of the motion, which is
    /// exactly `location` and `location + displacement`.  Using the mean
    /// displacement instead of the extremes is the same mistake one step
    /// further on: a rotating or bending specimen has a displacement field, and
    /// the extremes are what decide the bounding box.
    Tracked {
        /// Pixels of slack on each side, on top of the measured motion.
        margin: i32,
    },
}

impl RoiPolicy {
    /// The region to measure this frame.
    ///
    /// # The fallback is not a detail
    ///
    /// When no POI is valid there is nothing to track from, and the region
    /// collapses to nothing.  Returning an empty region there would be a
    /// one-way door: no POIs are measured, so the next frame has no valid POIs
    /// either, and the measurement never comes back.  The engine would be
    /// silent and permanently blind rather than briefly wrong.
    ///
    /// So a `Tracked` policy that cannot track falls back to the whole image.
    /// That is the conservative direction -- it costs time rather than data --
    /// and it makes recovery automatic: the frame after a loss re-acquires over
    /// the full field and tracking resumes.
    pub fn resolve(&self, pois: &[Poi2D], image: (usize, usize)) -> Roi {
        let full = Roi::full(image.0, image.1);
        match *self {
            RoiPolicy::Full => full,
            RoiPolicy::Fixed(r) => r.clamp(image.0, image.1),
            RoiPolicy::Tracked { margin } => {
                let mut acc: Option<Roi> = None;
                for p in pois.iter().filter(|p| p.is_valid()) {
                    let d = p.deformation.displacement();
                    let (x, y) = (p.location.x, p.location.y);
                    // Both ends of this POI's motion, as a one-pixel region.
                    let (ax, ay) = (x.round() as i32, y.round() as i32);
                    let (bx, by) = ((x + d.x).round() as i32, (y + d.y).round() as i32);
                    let cell = Roi::new(ax.min(bx), ay.min(by), ax.max(bx) + 1, ay.max(by) + 1);
                    acc = Some(match acc {
                        Some(a) => a.union(&cell),
                        None => cell,
                    });
                }
                match acc {
                    Some(r) => r.expand(margin).clamp(image.0, image.1),
                    None => full,
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn poi_at(x: f32, y: f32) -> Poi2D {
        Poi2D::new(x, y)
    }

    /// A POI with a result good enough to count as valid, displaced by `(u, v)`.
    fn tracked_poi(x: f32, y: f32, u: f32, v: f32) -> Poi2D {
        let mut p = Poi2D::new(x, y);
        p.deformation.u = u;
        p.deformation.v = v;
        // `zncc_is_valid` is `zncc > 0.0`, and the default is the negative
        // out-of-bounds sentinel, so this is what makes the POI count.
        p.result.zncc = 0.99;
        p
    }

    #[test]
    fn a_rectangle_given_backwards_is_normalised() {
        let r = Roi::new(30, 40, 10, 20);
        assert_eq!(r, Roi::new(10, 20, 30, 40));
        assert_eq!(r.width(), 20);
        assert_eq!(r.height(), 20);
        assert_eq!(r.area(), 400);
    }

    #[test]
    fn the_right_and_bottom_edges_are_excluded() {
        let r = Roi::new(0, 0, 10, 10);
        assert!(r.contains(0.0, 0.0));
        assert!(r.contains(9.9, 9.9));
        assert!(!r.contains(10.0, 5.0), "x1 is the first column outside");
        assert!(!r.contains(5.0, 10.0), "y1 is the first row outside");
        assert!(!r.contains(-0.1, 5.0));
    }

    #[test]
    fn clamping_keeps_an_off_image_region_empty() {
        let r = Roi::new(500, 500, 600, 600).clamp(100, 100);
        assert!(r.is_empty(), "a region past the edge covers nothing");
        assert_eq!(r, Roi::new(100, 100, 100, 100));
    }

    #[test]
    fn clamping_is_monotonic_so_corners_cannot_invert() {
        // x0 clamps up and x1 clamps down; because both are clamped to the same
        // range the ordering survives, which is what `width()` relies on.
        let r = Roi::new(-50, -50, 150, 150).clamp(100, 100);
        assert_eq!(r, Roi::new(0, 0, 100, 100));
        assert!(r.width() > 0);
    }

    #[test]
    fn a_full_region_contains_every_poi_of_a_grid() {
        let pois: Vec<_> = (0..5)
            .flat_map(|i| (0..5).map(move |j| poi_at(i as f32 * 10.0, j as f32 * 10.0)))
            .collect();
        assert!(Roi::full(100, 100).contains_all(&pois));
        // The grid runs to x = 40, so a region ending at 35 excludes its last
        // column and must be recognised as not covering everything.
        assert!(!Roi::new(0, 0, 35, 100).contains_all(&pois));
        // Ending at 45 does cover it -- x1 is exclusive, so 40 is inside.
        assert!(Roi::new(0, 0, 45, 100).contains_all(&pois));
    }

    #[test]
    fn tracked_covers_both_ends_of_the_motion() {
        // Every POI sits at y = 100 and has moved down by 10 px, so the region
        // has to span y = 100 to y = 110 -- not just one of the two.
        let pois = vec![
            tracked_poi(10.0, 100.0, 0.0, 10.0),
            tracked_poi(20.0, 100.0, 0.0, 10.0),
        ];
        let r = RoiPolicy::Tracked { margin: 0 }.resolve(&pois, (200, 200));
        assert!(r.y0 <= 100, "the region must include where the POIs were");
        assert!(r.y1 >= 111, "and where they went: got {r:?}");
    }

    #[test]
    fn tracked_spans_the_displacement_field_not_its_mean() {
        // Two POIs that both move 10 px, one up and one down.  The mean
        // displacement is zero, so a region built from the mean would be a thin
        // band around y = 100 and would lose both extremes.
        let pois = vec![
            tracked_poi(10.0, 100.0, 0.0, -10.0),
            tracked_poi(20.0, 100.0, 0.0, 10.0),
        ];
        let r = RoiPolicy::Tracked { margin: 0 }.resolve(&pois, (200, 200));
        assert!(r.y0 <= 90, "the upward-moving POI is missing: {r:?}");
        assert!(r.y1 >= 111, "the downward-moving POI is missing: {r:?}");
    }

    #[test]
    fn tracked_ignores_pois_whose_result_is_not_valid() {
        let mut bad = poi_at(0.0, 0.0);
        // Left at the default: `zncc` is the out-of-bounds sentinel, so this
        // POI has no trustworthy displacement and must not shape the region.
        bad.deformation.u = 1000.0;
        bad.deformation.v = 1000.0;
        let pois = vec![bad, tracked_poi(50.0, 50.0, 0.0, 0.0)];

        let r = RoiPolicy::Tracked { margin: 0 }.resolve(&pois, (200, 200));
        assert!(
            r.x0 >= 49 && r.x1 <= 51 && r.y0 >= 49 && r.y1 <= 51,
            "the invalid POI's nonsense displacement leaked into the region: {r:?}"
        );
    }

    #[test]
    fn a_tracked_policy_with_nothing_to_track_falls_back_to_the_whole_image() {
        // The one-way door: an empty region here would blind the engine
        // permanently, because the next frame would have nothing valid either.
        let pois = vec![poi_at(50.0, 50.0)];
        let r = RoiPolicy::Tracked { margin: 8 }.resolve(&pois, (200, 300));
        assert_eq!(r, Roi::full(200, 300));
    }

    #[test]
    fn tracked_clamps_to_the_image_after_expanding() {
        // POIs at the very corner with a large margin: the expansion runs off
        // the image and must come back clamped.
        let pois = vec![tracked_poi(0.0, 0.0, 0.0, 0.0)];
        let r = RoiPolicy::Tracked { margin: 64 }.resolve(&pois, (100, 100));
        assert_eq!(r, Roi::new(0, 0, 65, 65));
    }

    #[test]
    fn a_fixed_region_is_clamped_but_not_tracked() {
        let pois = vec![tracked_poi(10.0, 10.0, 0.0, 0.0)];
        let policy = RoiPolicy::Fixed(Roi::new(-10, -10, 500, 500));
        let r = policy.resolve(&pois, (100, 80));
        assert_eq!(r, Roi::new(0, 0, 100, 80));
    }

    #[test]
    fn union_and_intersection_are_consistent() {
        let a = Roi::new(0, 0, 10, 10);
        let b = Roi::new(5, 5, 20, 20);
        assert_eq!(a.union(&b), Roi::new(0, 0, 20, 20));
        assert_eq!(a.intersect(&b), Roi::new(5, 5, 10, 10));

        let disjoint = Roi::new(100, 100, 110, 110);
        assert!(a.intersect(&disjoint).is_empty());
        // A union of disjoint boxes is their *bounding* box, not their combined
        // area -- which is why `RoiPolicy::Tracked` can use `union` to build the
        // extent of a POI set but nothing can use it to add up areas.
        assert_eq!(a.union(&disjoint), Roi::new(0, 0, 110, 110));
        assert_eq!(a.union(&disjoint).area(), 110 * 110);
    }
}
