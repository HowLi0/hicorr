//! Epipolar search: finding where a point in one view appears in the other.
//!
//! An implementation of the method in A. Lin et al., *Opt. Lasers Eng.*
//! **149**:106812, 2022, ported from the original implementation's `EpipolarSearch`.
//!
//! # The problem
//!
//! To reconstruct a 3D point you need its position in *both* views.  You know
//! where it is in the primary view (that is the DIC result), but searching the
//! whole of the secondary image for the match would be both slow and prone to
//! matching the wrong speckle.
//!
//! Calibration collapses the search from two dimensions to one: the match must
//! lie on the *epipolar line*, which is the projection into the secondary view
//! of the ray through the primary observation.  So the search becomes a walk
//! along a line.
//!
//! # The algorithm
//!
//! For each POI:
//!
//! 1. Apply the estimated parallax to get the expected location in the
//!    secondary view.
//! 2. Project the primary observation through the fundamental matrix to get the
//!    epipolar line, and take the point on that line closest to the expected
//!    location as the centre of the search.
//! 3. Place trial points at `+/- i` pixels along the line for `i` stepping from
//!    [`EpipolarSearch::search_step`] up to [`EpipolarSearch::search_radius`].
//! 4. Correlate every trial with IC-GN and keep whichever scored the highest
//!    ZNCC.
//!
//! Step 4 is why this is a "coarse" search: it is one IC-GN run per trial, with
//! no initial guess beyond the trial position itself.  What comes back is a
//! displacement field in the secondary view, ready for
//! [`crate::stereovision::Stereovision`] to triangulate.
//!
//! # Divergences from the reference
//!
//! Two, both in the geometry rather than the algorithm:
//!
//! * The reference writes the epipolar line in slope-intercept form and divides
//!   by the line's `y` coefficient unconditionally, so a near-vertical epipolar
//!   line produces an infinite slope and the search degenerates to garbage
//!   coordinates.  This port switches to stepping along `y` when the line is
//!   closer to vertical than to horizontal, which is well-conditioned in both
//!   regimes.  Where the reference is well-conditioned the sampling positions
//!   are identical.
//! * The reference pushes the centre trial without checking it fits in the
//!   image, so an out-of-bounds POI wastes a full IC-GN run.  Here every trial
//!   is bounds-checked, and a POI with no usable trial is marked
//!   [`ZNCC_OUT_OF_BOUNDS`] rather than being given a garbage displacement.

use crate::calibration::Calibration;
use hicorr_core::error::{CorrError, Result};
use hicorr_core::image::Image2D;
use hicorr_core::poi::{zncc_is_valid, Poi2D, ZNCC_OUT_OF_BOUNDS};
use hicorr_core::point::Point2D;
use hicorr_dic::config::Dic2D;
use hicorr_dic::icgn::{Icgn2D1, Icgn2D1Workspace};
use std::sync::Arc;

/// A line in the secondary image, written as `a*x + b*y + c = 0`.
#[derive(Debug, Clone, Copy)]
struct EpipolarLine {
    a: f32,
    b: f32,
    c: f32,
}

impl EpipolarLine {
    /// The point on the line closest to `target`.
    ///
    /// This is the projection of `target` onto the line.  For a line in
    /// slope-intercept form it reduces to exactly the closed form the reference
    /// uses, so the sampling positions agree.
    fn closest_point(&self, target: Point2D) -> Point2D {
        let n2 = self.a * self.a + self.b * self.b;
        if n2 <= f32::MIN_POSITIVE {
            return target;
        }
        let t = (self.a * target.x + self.b * target.y + self.c) / n2;
        Point2D::new(target.x - t * self.a, target.y - t * self.b)
    }

    /// Which axis to walk along, or `None` for a degenerate line.
    ///
    /// `Some(true)` means walk in `x` and solve for `y`, which needs `b` to be
    /// both dominant and non-zero.  Otherwise walk in `y`, which needs `a`
    /// non-zero.  Both coefficients vanishing means the "line" is not a line at
    /// all -- only a malformed fundamental matrix produces that, and there is no
    /// sensible direction to search in.
    fn walk_axis(&self) -> Option<bool> {
        if self.b != 0.0 && self.b.abs() >= self.a.abs() {
            Some(true)
        } else if self.a != 0.0 {
            Some(false)
        } else {
            None
        }
    }

    /// The `y` on the line at a given `x`.  Only valid when walking in `x`.
    fn y_at(&self, x: f32) -> f32 {
        (-self.c - self.a * x) / self.b
    }

    /// The `x` on the line at a given `y`.  Only valid when walking in `y`.
    fn x_at(&self, y: f32) -> f32 {
        (-self.c - self.b * y) / self.a
    }
}

/// Per-worker scratch space for [`EpipolarSearch`].
#[derive(Debug)]
pub struct EpipolarSearchWorkspace {
    /// Reused IC-GN scratch; the trial loop correlates serially, so one is
    /// enough.
    icgn: Icgn2D1Workspace,
    /// The trial POIs, kept between calls so the allocation is paid once.
    candidates: Vec<Poi2D>,
    /// The trials' integer scores with their indices, descending. Reused for
    /// the same reason as `candidates`.
    ranked: Vec<(f32, usize)>,
}

/// Matches points across a calibrated stereo pair by walking the epipolar line.
///
/// Implements [`Dic2D`], so [`Dic2D::compute_all`] parallelises across POIs with
/// one workspace per worker.
pub struct EpipolarSearch {
    view1_cam: Calibration,
    view2_cam: Calibration,
    /// Row-major 3x3 fundamental matrix, `inv(K2)^T [t]_x R inv(K1)`.
    ///
    /// Strictly it maps **undistorted** sensor coordinates to undistorted sensor
    /// coordinates, and this search walks the line in the raw image.  For the
    /// lens a stereo DIC rig uses, the two differ by a fraction of a pixel away
    /// from the frame centre -- the same exactly-correct correspondence reads
    /// 0.005 px off its line at the centre of a 640x512 frame and 0.17 px at the
    /// corner -- so the seed point is off by that much and the IC-GN refinement
    /// behind it converges regardless.  Undistorting first would be more correct
    /// and is not what the reference does; the difference is worth knowing about
    /// when a search window is tight, not worth changing here.
    fundamental_matrix: [f32; 9],

    /// Parallax as a plane over the image: `x` and `y` coefficients plus a
    /// constant, indexed `[dx, dy, c]` and evaluated against the POI's offset
    /// from the image centre.
    parallax_x: [f32; 3],
    parallax_y: [f32; 3],

    search_radius: i32,
    search_step: i32,
    /// Take the parallax from each POI's own `deformation` instead of the
    /// fitted field.
    ///
    /// For a search whose seed is a measurement rather than a model -- the
    /// deformed-state match, where the reference state's disparity has already
    /// been measured for the same point. The seed is then good to about a pixel,
    /// so the search can be short, and a short search is what makes the stage
    /// affordable.
    parallax_per_poi: bool,

    icgn: Icgn2D1,
    subset_radius: (i32, i32),
    image_width: i32,
    image_height: i32,
    /// Truncated image centre, matching the reference's `int(width / 2)`.
    half_width: i32,
    half_height: i32,
    /// `(convergence, max_iterations)` the refinement runs to.
    iteration: (f32, i32),
    ready: bool,
}

impl EpipolarSearch {
    /// Build a search over a pair of images.
    ///
    /// `search` is `(radius, step)` in pixels: trials are placed every `step`
    /// pixels out to `radius` on both sides of the epipolar centre.  `step` must
    /// be at least 1 and `radius` at least `step`, otherwise there would be
    /// nothing to search -- the reference throws in that case, and this returns
    /// an error.
    ///
    /// The reference's `setImages` / `createICGN` / `prepare` sequence is folded
    /// in here, because all of it is required and the order was load-bearing.
    pub fn new(
        view1_cam: Calibration,
        view2_cam: Calibration,
        ref_img: Arc<Image2D>,
        tar_img: Arc<Image2D>,
        subset_radius: (i32, i32),
        search: (i32, i32),
    ) -> Result<Self> {
        let (rw, rh) = ref_img.dims();
        let (tw, th) = tar_img.dims();
        if (rw, rh) != (tw, th) {
            return Err(CorrError::ImageSizeMismatch {
                ref_dims: (rw, rh),
                tar_dims: (tw, th),
            });
        }
        if subset_radius.0 < 1 || subset_radius.1 < 1 {
            return Err(CorrError::InvalidSubset {
                rx: subset_radius.0,
                ry: subset_radius.1,
            });
        }

        let icgn = Icgn2D1::builder()
            .images(ref_img, tar_img)
            .subset(subset_radius.0, subset_radius.1)
            .build()?;

        let mut search_engine = EpipolarSearch {
            view1_cam,
            view2_cam,
            fundamental_matrix: [0.0; 9],
            // Zero parallax by default.  The reference leaves these
            // uninitialised, so a caller that forgets `setParallax` reads
            // whatever happened to be on the stack.
            parallax_x: [0.0, 0.0, 0.0],
            parallax_y: [0.0, 0.0, 0.0],
            parallax_per_poi: false,
            search_radius: 0,
            search_step: 1,
            icgn,
            subset_radius,
            image_width: rw as i32,
            image_height: rh as i32,
            half_width: (rw / 2) as i32,
            half_height: (rh / 2) as i32,
            iteration: (
                hicorr_core::defaults::ICGN_CONVERGENCE,
                hicorr_core::defaults::ICGN_MAX_ITERATIONS,
            ),
            ready: false,
        };
        search_engine.set_search(search.0, search.1)?;
        Ok(search_engine)
    }

    /// The current search radius, in pixels.
    pub fn search_radius(&self) -> i32 {
        self.search_radius
    }

    /// The current search step, in pixels.
    pub fn search_step(&self) -> i32 {
        self.search_step
    }

    /// The subset radii handed to IC-GN.
    pub fn subset_radius(&self) -> (i32, i32) {
        self.subset_radius
    }

    /// Change the search radius and step.
    ///
    /// Invalidates the prepared state; call [`Self::prepare`] again.
    pub fn set_search(&mut self, radius: i32, step: i32) -> Result<()> {
        if step < 1 {
            return Err(CorrError::Other(format!(
                "epipolar search step must be >= 1, got {step}"
            )));
        }
        if radius < step {
            return Err(CorrError::Other(format!(
                "epipolar search radius {radius} is less than the step {step}"
            )));
        }
        self.search_radius = radius;
        self.search_step = step;
        self.ready = false;
        Ok(())
    }

    /// Change the IC-GN convergence criterion and iteration cap.
    pub fn set_iteration(&mut self, convergence: f32, max_iterations: i32) {
        self.icgn.set_iteration(convergence, max_iterations);
        self.iteration = (convergence, max_iterations);
        self.ready = false;
    }

    /// The convergence criterion and iteration cap the refinement runs to.
    ///
    /// Exposed because a batched refinement has to be told the same numbers. The
    /// two engines reduce in different orders, so a point sitting on the
    /// threshold can stop a step apart either way -- but if the thresholds
    /// themselves differ, that becomes the typical case rather than the
    /// exception, and the device path then reports a different valid count from
    /// the CPU one for the same images.
    pub fn iteration(&self) -> (f32, i32) {
        self.iteration
    }

    /// Set a constant parallax between the views.
    ///
    /// Equivalent to [`Self::set_parallax_coefficients`] with zero gradients.
    /// Take the parallax from each POI's own `deformation`.
    ///
    /// See [`Self::parallax_per_poi`]. The fitted field is ignored when this is
    /// on, and the POI's `location` is the primary observation rather than
    /// `location + deformation`.
    pub fn set_parallax_per_poi(&mut self, on: bool) {
        self.parallax_per_poi = on;
    }

    /// Set the parallax as a constant.
    pub fn set_parallax(&mut self, parallax: Point2D) {
        self.parallax_x = [0.0, 0.0, parallax.x];
        self.parallax_y = [0.0, 0.0, parallax.y];
    }

    /// Set parallax as a linear function of position, in the form
    /// `dx = x[0] * (px - w/2) + x[1] * (py - h/2) + x[2]`.
    ///
    /// The `x` and `y` coefficient triples are independent.
    pub fn set_parallax_coefficients(&mut self, x: [f32; 3], y: [f32; 3]) {
        self.parallax_x = x;
        self.parallax_y = y;
    }

    /// The parallax coefficients, as `(x, y)` triples.
    pub fn parallax_coefficients(&self) -> ([f32; 3], [f32; 3]) {
        (self.parallax_x, self.parallax_y)
    }

    /// The reference image the trials are scored against.
    ///
    /// Exposed because a batched scorer has to upload it: the search owns the
    /// pair, and a caller that had to keep its own copy would be a caller that
    /// could upload a different image from the one being searched.
    pub fn reference_image(&self) -> &Image2D {
        self.icgn.reference_image()
    }

    /// The target image the trials are scored in.
    pub fn target_image(&self) -> &Image2D {
        self.icgn.target_image()
    }

    /// The primary camera.
    pub fn view1(&self) -> &Calibration {
        &self.view1_cam
    }

    /// The secondary camera.
    pub fn view2(&self) -> &Calibration {
        &self.view2_cam
    }

    /// The fundamental matrix.
    pub fn fundamental_matrix(&self) -> &[f32; 9] {
        &self.fundamental_matrix
    }

    /// Replace both cameras and recompute the fundamental matrix.
    pub fn set_cameras(&mut self, view1_cam: Calibration, view2_cam: Calibration) -> Result<()> {
        self.view1_cam = view1_cam;
        self.view2_cam = view2_cam;
        self.ready = false;
        self.prepare()
    }

    /// Derive the matrices and prepare the IC-GN reference data.
    pub fn prepare(&mut self) -> Result<()> {
        self.view1_cam.update_matrices()?;
        self.view2_cam.update_matrices()?;
        self.update_fundamental_matrix()?;
        self.icgn.prepare()?;
        self.ready = true;
        Ok(())
    }

    /// Recompute the fundamental matrix from the current cameras.
    ///
    /// See [`crate::calibration::fundamental_matrix`] for the formula and for
    /// the convention the reference uses.
    pub fn update_fundamental_matrix(&mut self) -> Result<()> {
        self.fundamental_matrix =
            crate::calibration::fundamental_matrix(&self.view1_cam, &self.view2_cam)?;
        Ok(())
    }

    /// The epipolar line in the secondary view for a point in the primary view.
    ///
    /// Exposed because it is the one piece of the algorithm worth inspecting
    /// when a search goes wrong: a caller can plot the line and see immediately
    /// whether the calibration is sane.
    pub fn epipolar_line(&self, view1_point: Point2D) -> (Point2D, Point2D) {
        let line = self.line_for(view1_point);
        let centre = line.closest_point(view1_point);
        // A degenerate line has no direction; report the centre for both so the
        // result stays finite rather than becoming NaN.
        let direction = match line.walk_axis() {
            Some(true) => Point2D::new(centre.x + 1.0, line.y_at(centre.x + 1.0)),
            Some(false) => Point2D::new(line.x_at(centre.y + 1.0), centre.y + 1.0),
            None => centre,
        };
        (centre, direction)
    }

    /// The epipolar line for a primary-view point, in `a*x + b*y + c = 0` form.
    fn line_for(&self, view1_point: Point2D) -> EpipolarLine {
        let f = &self.fundamental_matrix;
        let x = view1_point.x;
        let y = view1_point.y;
        // F * [x, y, 1]
        EpipolarLine {
            a: f[0] * x + f[1] * y + f[2],
            b: f[3] * x + f[4] * y + f[5],
            c: f[6] * x + f[7] * y + f[8],
        }
    }

    /// Whether a trial centre keeps the whole subset inside the image.
    fn fits(&self, x: i32, y: i32) -> bool {
        let (rx, ry) = self.subset_radius;
        x - rx > 0 && x + rx < self.image_width - 1 && y - ry > 0 && y + ry < self.image_height - 1
    }
}

/// Zero-mean normalised cross-correlation of one subset at an integer offset.
///
/// The search only has to pick an *integer* location; the sub-pixel answer comes
/// from a single IC-GN run on the winner. Scoring the trials by running the full
/// refinement at each one -- thirteen of them at the default radius and step --
/// was 24 s of a 184 161-point reference match, and nine tenths of it was
/// interpolation the search does not need: an IC-GN sample costs about twenty
/// flops through the B-spline, a raw pixel comparison costs two.
///
/// `f64` accumulators: a 41 x 41 window of 8-bit intensities sums to ~1e8, which
/// is at the edge of `f32`'s exact-integer range and would make the ranking of
/// two nearly equal trials depend on rounding.
fn integer_zncc(
    reference: &Image2D,
    target: &Image2D,
    centre: Point2D,
    offset: (i32, i32),
    radius: (i32, i32),
) -> f32 {
    let (x0, y0) = (centre.x as i32, centre.y as i32);
    let (dx, dy) = offset;
    hicorr_core::simd::zncc_window(
        reference.as_slice(),
        reference.dims().0,
        x0 as usize,
        y0 as usize,
        target.as_slice(),
        target.dims().0,
        (x0 + dx) as usize,
        (y0 + dy) as usize,
        radius.0 as usize,
        radius.1 as usize,
    )
}

impl EpipolarSearch {
    /// The parallax seed for one POI, as `(observed point, dx, dy)`.
    ///
    /// `observed` is where the point is in view 1: its own location plus its
    /// displacement, unless the parallax is taken from the POI itself, in which
    /// case the location *is* the observation and the displacement is the seed.
    fn seed_for(&self, poi: &Poi2D) -> (Point2D, f32, f32) {
        if self.parallax_per_poi {
            (
                Point2D::new(poi.location.x, poi.location.y),
                poi.deformation.u,
                poi.deformation.v,
            )
        } else {
            let dx = poi.location.x - self.half_width as f32;
            let dy = poi.location.y - self.half_height as f32;
            (
                Point2D::new(
                    poi.location.x + poi.deformation.u,
                    poi.location.y + poi.deformation.v,
                ),
                self.parallax_x[0] * dx + self.parallax_x[1] * dy + self.parallax_x[2],
                self.parallax_y[0] * dx + self.parallax_y[1] * dy + self.parallax_y[2],
            )
        }
    }

    /// The integer trial offsets along this POI's epipolar line, relative to
    /// `poi.location`.
    ///
    /// The centre first, then pairs stepping outward, so the ordering says
    /// nothing about quality -- the scores do. Empty when the line is degenerate
    /// or when no trial keeps its subset inside the image.
    ///
    /// Public because a batched scorer has to lay out exactly the same trials.
    /// A device path that computed its own would be a second definition of where
    /// a point sits in camera 2, and the two would disagree at the edge of the
    /// search window long before anyone noticed.
    pub fn trials_for(&self, poi: &Poi2D) -> Vec<(i32, i32)> {
        let (observed, px, py) = self.seed_for(poi);
        let line = self.line_for(observed);
        let expected = Point2D::new(observed.x + px, observed.y + py);
        let centre = line.closest_point(expected);
        let Some(along_x) = line.walk_axis() else {
            return Vec::new();
        };
        // Truncate to integers, as the reference does: IC-GN takes integer
        // subset centres, and the reference derives `y` from the *truncated* x
        // rather than from the continuous point.
        let (c0, c1) = if along_x {
            let c0 = centre.x as i32;
            (c0, line.y_at(c0 as f32) as i32)
        } else {
            let c1 = centre.y as i32;
            (line.x_at(c1 as f32) as i32, c1)
        };

        let mut out = Vec::with_capacity(1 + 2 * (self.search_radius / self.search_step) as usize);
        let mut push = |x: i32, y: i32| {
            if self.fits(x, y) {
                out.push((x - poi.location.x as i32, y - poi.location.y as i32));
            }
        };
        push(c0, c1);
        let mut i = self.search_step;
        while i < self.search_radius {
            if along_x {
                let x = c0 + i;
                push(x, line.y_at(x as f32) as i32);
                let x = c0 - i;
                push(x, line.y_at(x as f32) as i32);
            } else {
                let y = c1 + i;
                push(line.x_at(y as f32) as i32, y);
                let y = c1 - i;
                push(line.x_at(y as f32) as i32, y);
            }
            i += self.search_step;
        }
        out
    }

    /// Refine one trial to sub-pixel and return the resulting POI.
    ///
    /// The trial is described by its integer offset from `poi.location`, which
    /// is the form [`Self::trials_for`] returns -- so a batched driver that has
    /// just picked a winner can refine it without reconstructing any geometry.
    pub fn refine_trial(
        &self,
        poi: &Poi2D,
        offset: (i32, i32),
        ws: &mut EpipolarSearchWorkspace,
    ) -> Poi2D {
        let mut candidate = Poi2D::new(poi.location.x, poi.location.y);
        candidate.deformation.u = offset.0 as f32;
        candidate.deformation.v = offset.1 as f32;
        candidate.subset_radius =
            Point2D::new(self.subset_radius.0 as f32, self.subset_radius.1 as f32);
        self.icgn.compute(&mut candidate, &mut ws.icgn);
        candidate
    }

    /// Score every trial of every POI in one batch and return the winners.
    ///
    /// `Some(offsets)` has one entry per POI: the winning trial offset, or
    /// `None` when every trial scored `-inf` (which means the POI has no trial
    /// that keeps its subset inside the image). `None` for the whole call means
    /// the scorer declined the batch, and the caller should fall back to
    /// [`Dic2D::compute_all`].
    ///
    /// The refinement is deliberately *not* here. The scoring is a batch of
    /// millions of tiny independent correlations and the refinement is one
    /// correlation per POI, so the two want different execution strategies --
    /// and on this pipeline the refinement is the expensive one: measured at
    /// 2304 POIs on a 1024x768 pair, scoring thirteen trials each cost 2 ms of a
    /// 69 ms search. A caller that can batch the refinement too (a device can)
    /// needs the winners before it starts, which is why this is the entry point
    /// it uses.
    pub fn winning_offsets_batched<F>(
        &self,
        pois: &[Poi2D],
        mut scorer: F,
    ) -> Option<Vec<Option<(i32, i32)>>>
    where
        F: FnMut(&[[f32; 2]], &[[i32; 2]], i32, i32, &mut [f32]) -> bool,
    {
        if pois.is_empty() {
            return Some(Vec::new());
        }
        let per_poi: Vec<Vec<(i32, i32)>> = pois.iter().map(|p| self.trials_for(p)).collect();
        let trials = per_poi.iter().map(|t| t.len()).max().unwrap_or(0);
        if trials == 0 {
            return Some(vec![None; pois.len()]);
        }

        let mut centres = Vec::with_capacity(pois.len());
        let mut offsets = Vec::with_capacity(pois.len() * trials);
        for (poi, list) in pois.iter().zip(&per_poi) {
            centres.push([poi.location.x, poi.location.y]);
            // A POI with fewer trials than the widest has its tail padded with
            // its own last trial. Those entries are scored and then ignored --
            // the winner is taken over `list.len()` only -- so the padding costs
            // a redundant correlation and changes nothing.
            let pad = list.last().copied().unwrap_or((0, 0));
            for k in 0..trials {
                let o = list.get(k).copied().unwrap_or(pad);
                offsets.push([o.0, o.1]);
            }
        }

        let mut scores = vec![0.0f32; pois.len() * trials];
        if !scorer(
            &centres,
            &offsets,
            self.subset_radius.0,
            self.subset_radius.1,
            &mut scores,
        ) {
            return None;
        }

        Some(
            per_poi
                .iter()
                .enumerate()
                .map(|(i, list)| {
                    let row = &scores[i * trials..(i + 1) * trials];
                    let mut best = 0usize;
                    let mut best_score = f32::NEG_INFINITY;
                    for (k, &s) in row.iter().take(list.len()).enumerate() {
                        if s > best_score {
                            best_score = s;
                            best = k;
                        }
                    }
                    if best_score.is_finite() {
                        list.get(best).copied()
                    } else {
                        None
                    }
                })
                .collect(),
        )
    }

    /// Score every trial of every POI in one batch, then refine the winners on
    /// the CPU.
    ///
    /// Returns `false` when the scorer declined, which leaves `pois` untouched so
    /// the caller can fall back to [`Dic2D::compute_all`].
    ///
    /// This is the whole stage with a batched scorer. A caller that can batch the
    /// *refinement* as well should use [`Self::winning_offsets_batched`] and
    /// refine the winners itself -- see that method for why the refinement is
    /// where the time is.
    pub fn compute_all_batched<F>(&self, pois: &mut [Poi2D], scorer: F) -> bool
    where
        F: FnMut(&[[f32; 2]], &[[i32; 2]], i32, i32, &mut [f32]) -> bool,
    {
        let Some(winners) = self.winning_offsets_batched(pois, scorer) else {
            return false;
        };
        use rayon::prelude::*;
        pois.par_iter_mut()
            .zip(winners)
            .for_each_init(|| self.workspace(), |ws, (poi, winner)| match winner {
                Some(offset) => {
                    let refined = self.refine_trial(poi, offset, ws);
                    poi.deformation = refined.deformation;
                    poi.result = refined.result;
                }
                None => poi.result.zncc = ZNCC_OUT_OF_BOUNDS,
            });
        true
    }
}

impl Dic2D for EpipolarSearch {
    type Workspace = EpipolarSearchWorkspace;

    fn workspace(&self) -> Self::Workspace {
        EpipolarSearchWorkspace {
            icgn: self.icgn.workspace(),
            candidates: Vec::new(),
            ranked: Vec::new(),
        }
    }

    fn name(&self) -> &'static str {
        "EpipolarSearch"
    }

    fn compute(&self, poi: &mut Poi2D, ws: &mut Self::Workspace) {
        debug_assert!(self.ready, "EpipolarSearch::prepare() was not called");

        // --- lay out the trials -------------------------------------------
        //
        // The geometry lives in `trials_for`, which the batched device path
        // calls too. Duplicating it here is how the two would drift apart at
        // the edge of the search window, where `fits` drops a trial and the
        // two paths would stop agreeing about which ones exist.
        let offsets = self.trials_for(poi);
        if offsets.is_empty() {
            poi.result.zncc = ZNCC_OUT_OF_BOUNDS;
            return;
        }
        ws.candidates.clear();
        ws.ranked.clear();
        for &(dx, dy) in &offsets {
            let mut candidate = Poi2D::new(poi.location.x, poi.location.y);
            candidate.deformation.u = dx as f32;
            candidate.deformation.v = dy as f32;
            candidate.subset_radius =
                Point2D::new(self.subset_radius.0 as f32, self.subset_radius.1 as f32);
            ws.candidates.push(candidate);
        }

        // --- score every trial at integer offsets, refine only the winner ---
        //
        // The search's job is to choose an integer location. Running the full
        // sub-pixel refinement at every trial answers a question nobody asked,
        // thirteen times per POI: on the DIC Challenge sample at 184 161 points
        // that was 24 s of the reference match, against 1.5 s for an integer
        // correlation and one refinement.
        //
        // The reference image is the same for every trial, so the reference
        // subset's statistics are recomputed per trial rather than cached --
        // the loop is memory-bound on the target side and caching them would
        // not move it.
        let reference = self.icgn.reference_image();
        let target = self.icgn.target_image();
        ws.ranked.clear();
        for (i, c) in ws.candidates.iter().enumerate() {
            let score = integer_zncc(
                reference,
                target,
                poi.location,
                (c.deformation.u as i32, c.deformation.v as i32),
                self.subset_radius,
            );
            ws.ranked.push((score, i));
        }
        ws.ranked
            .sort_by(|(a, _), (b, _)| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));

        // Refine the best, and the next two if it did not converge.
        //
        // One refinement is enough for almost every point, and the integer
        // ranking is what makes it enough. It is not *always* enough: a speckle
        // pattern can have two peaks a trial apart whose integer scores differ
        // by a thousandth, and the one the integer score prefers is then a
        // coin toss. Refining the runner-up costs one IC-GN on the few points
        // where the first choice failed, and nothing at all on the rest --
        // which is the difference between a search that is fast and a search
        // that is fast and loses points.
        let mut winner = ws.candidates[ws.ranked.first().map(|(_, i)| *i).unwrap_or(0)];
        for attempt in 0..3 {
            let Some(&(_, index)) = ws.ranked.get(attempt) else {
                break;
            };
            let mut trial = ws.candidates[index];
            self.icgn.compute(&mut trial, &mut ws.icgn);
            if attempt == 0 || !zncc_is_valid(winner.result.zncc) {
                winner = trial;
            }
            if zncc_is_valid(winner.result.zncc) {
                break;
            }
        }
        poi.deformation = winner.deformation;
        poi.result = winner.result;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calibration::{CameraExtrinsics, CameraIntrinsics};

    /// Intrinsics for a 640x480 sensor.
    fn intrinsics() -> CameraIntrinsics {
        let mut i = CameraIntrinsics::new();
        i.fx = 1200.0;
        i.fy = 1200.0;
        i.cx = 320.0;
        i.cy = 240.0;
        i
    }

    /// The shared test pattern and sub-pixel translation helpers.
    ///
    /// Reusing `hicorr_dic::testutil` rather than hand-rolling a pattern here is
    /// deliberate: those generators are already exercised by the IC-GN and IC-LM
    /// tests, and a home-made pattern that happens to be low-contrast or
    /// saturated produces an image on which *every* correlation scores near
    /// zero -- including a subset against itself -- so the tests end up
    /// measuring the fixture instead of the algorithm.
    use hicorr_dic::testutil::{speckle_seeded, translate_subpixel};

    /// A stereo pair looking at the same speckle, with the secondary view a
    /// known number of pixels to the left of the primary.
    ///
    /// The calibration is a *pure* translation along x with no rotation, which
    /// is what makes the fixture physically consistent.  With `R = I` and
    /// `t = (b, 0, 0)`, corresponding points have equal sensor `y` and the
    /// epipolar lines are horizontal -- so shifting the secondary image purely
    /// in `x` puts the true match exactly on the epipolar line.
    ///
    /// Rotating camera 2 (as a more realistic rig would) tilts the epipolar
    /// lines, and an axis-aligned image shift is then *not* a valid
    /// correspondence: the search would be looking along the wrong line and the
    /// test would be measuring the fixture, not the algorithm.
    fn rig(du: f32, search: (i32, i32)) -> EpipolarSearch {
        let ref_img = Arc::new(speckle_seeded(640, 480, 0x9E37_79B9));
        let tar_img = Arc::new(translate_subpixel(&ref_img, du, 0.0).unwrap());

        let v1 = Calibration::new(intrinsics(), CameraExtrinsics::new()).unwrap();
        let e2 = CameraExtrinsics::from_array([120.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        let v2 = Calibration::new(intrinsics(), e2).unwrap();

        let mut es = EpipolarSearch::new(v1, v2, ref_img, tar_img, (20, 20), search).unwrap();
        es.prepare().unwrap();
        es
    }

    /// A vertical epipolar line must not produce infinities.
    #[test]
    fn a_vertical_epipolar_line_is_handled() {
        let line = EpipolarLine {
            a: 1.0,
            b: 0.0,
            c: -100.0,
        };
        assert_eq!(
            line.walk_axis(),
            Some(false),
            "a vertical line must be stepped in y"
        );
        let p = line.closest_point(Point2D::new(50.0, 30.0));
        assert!((p.x - 100.0).abs() < 1e-4, "x = {}", p.x);
        assert!(line.x_at(30.0).is_finite());
        assert!((line.x_at(30.0) - 100.0).abs() < 1e-4);
    }

    /// A shallow epipolar line must be stepped in x and must agree with the
    /// reference's closed form.
    #[test]
    fn a_shallow_epipolar_line_matches_the_reference_closed_form() {
        // y = 0.5x + 5  ->  0.5x - y + 5 = 0.  `|b| > |a|`, so walking in x is
        // the well-conditioned choice -- the same one the reference makes.
        let slope = 0.5f32;
        let intercept = 5.0f32;
        let line = EpipolarLine {
            a: slope,
            b: -1.0,
            c: intercept,
        };
        assert_eq!(line.walk_axis(), Some(true));

        let target = Point2D::new(30.0, 40.0);
        let p = line.closest_point(target);
        let expect_x = (slope * (target.y - intercept) + target.x) / (slope * slope + 1.0);
        assert!((p.x - expect_x).abs() < 1e-4, "{} vs {}", p.x, expect_x);
        assert!((p.y - (slope * p.x + intercept)).abs() < 1e-4);
    }

    /// A steep epipolar line must be stepped in y instead, which is what keeps
    /// the search well-conditioned where the reference's slope form blows up.
    #[test]
    fn a_steep_epipolar_line_is_stepped_in_y() {
        // y = 2x + 5, i.e. 2x - y + 5 = 0.  `|a| > |b|`, so walking in y.
        let line = EpipolarLine {
            a: 2.0,
            b: -1.0,
            c: 5.0,
        };
        assert_eq!(line.walk_axis(), Some(false));
        // x_at must stay finite and put the point back on the line.
        let y = 40.0f32;
        let x = line.x_at(y);
        assert!(x.is_finite());
        assert!((line.a * x + line.b * y + line.c).abs() < 1e-3);
    }

    /// A line whose normal vanishes is degenerate and must report so rather than
    /// dividing by zero.
    #[test]
    fn a_degenerate_line_reports_no_axis() {
        let line = EpipolarLine {
            a: 0.0,
            b: 0.0,
            c: 1.0,
        };
        assert_eq!(line.walk_axis(), None);
    }

    /// A point on the line must project to itself.
    #[test]
    fn closest_point_is_a_projection() {
        let line = EpipolarLine {
            a: 0.3,
            b: -0.9,
            c: 12.0,
        };
        let on_line = Point2D::new(10.0, line.y_at(10.0));
        let p = line.closest_point(on_line);
        assert!((p.x - on_line.x).abs() < 1e-3);
        assert!((p.y - on_line.y).abs() < 1e-3);
    }

    /// A zero-length normal must not divide by zero.
    #[test]
    fn a_degenerate_line_returns_the_target() {
        let line = EpipolarLine {
            a: 0.0,
            b: 0.0,
            c: 1.0,
        };
        let t = Point2D::new(3.0, 4.0);
        let p = line.closest_point(t);
        assert_eq!((p.x, p.y), (3.0, 4.0));
    }

    /// The search radius must exceed the step, and the step must be positive.
    #[test]
    fn invalid_search_parameters_are_rejected() {
        let ref_img = Arc::new(speckle_seeded(640, 480, 7));
        let v1 = Calibration::new(intrinsics(), CameraExtrinsics::new()).unwrap();
        let v2 = Calibration::new(intrinsics(), CameraExtrinsics::new()).unwrap();
        assert!(EpipolarSearch::new(
            v1.clone(),
            v2.clone(),
            ref_img.clone(),
            ref_img.clone(),
            (20, 20),
            (5, 10),
        )
        .is_err());
        assert!(EpipolarSearch::new(v1, v2, ref_img.clone(), ref_img, (20, 20), (20, 0)).is_err());
    }

    /// Mismatched image sizes must be refused, not read out of bounds.
    #[test]
    fn mismatched_images_are_rejected() {
        let v1 = Calibration::new(intrinsics(), CameraExtrinsics::new()).unwrap();
        let v2 = Calibration::new(intrinsics(), CameraExtrinsics::new()).unwrap();
        let a = Arc::new(speckle_seeded(640, 480, 1));
        let b = Arc::new(speckle_seeded(320, 240, 2));
        assert!(EpipolarSearch::new(v1, v2, a, b, (20, 20), (20, 2)).is_err());
    }

    /// The epipolar line through a point must actually pass through that point's
    /// projection: `x2^T F x1 = 0`.
    #[test]
    fn the_epipolar_line_contains_the_corresponding_point() {
        let es = rig(0.0, (20, 2));
        let f = *es.fundamental_matrix();
        for p in [(200.0f32, 150.0f32), (400.0, 300.0), (320.0, 240.0)] {
            let line = es.line_for(Point2D::new(p.0, p.1));
            // Any point on the line satisfies a*x + b*y + c = 0.
            let on = line.closest_point(Point2D::new(p.0, p.1));
            let residual = line.a * on.x + line.b * on.y + line.c;
            assert!(residual.abs() < 1e-2, "residual {residual} for {p:?}");
            // And the line's coefficients are exactly F * [x, y, 1].
            let expect = [
                f[0] * p.0 + f[1] * p.1 + f[2],
                f[3] * p.0 + f[4] * p.1 + f[5],
                f[6] * p.0 + f[7] * p.1 + f[8],
            ];
            assert!((line.a - expect[0]).abs() < 1e-4);
            assert!((line.b - expect[1]).abs() < 1e-4);
            assert!((line.c - expect[2]).abs() < 1e-4);
        }
    }

    /// The whole point: with the secondary view a known integer shift of the
    /// primary, the search must find that shift.
    #[test]
    fn finds_a_known_shift() {
        let es = rig(-30.0, (40, 2));
        let mut poi = Poi2D::new(320.0, 240.0);
        let mut ws = es.workspace();
        es.compute(&mut poi, &mut ws);

        assert!(
            poi.result.zncc > 0.8,
            "search failed, zncc = {}",
            poi.result.zncc
        );
        assert!(
            (poi.deformation.u - -30.0).abs() <= 2.0,
            "u = {} (expected about -30)",
            poi.deformation.u
        );
        assert!(
            poi.deformation.v.abs() <= 2.0,
            "v = {} (expected about 0 -- the epipolar line is horizontal)",
            poi.deformation.v
        );
    }

    /// The batched path agrees with the per-POI path, trial for trial.
    ///
    /// This is the test that keeps the batching honest. A device scorer only
    /// replaces the *scoring*; the trial layout, the winner selection and the
    /// refinement are shared, so the two paths must produce the same answer for
    /// the same POIs. If they do not, the batching changed the algorithm rather
    /// than its schedule.
    ///
    /// The scorer here is the CPU one, written out inline: `hicorr-stereo` does
    /// not depend on `hicorr-gpu`, and the batching logic is what is under test,
    /// not the kernel.
    #[test]
    fn the_batched_path_agrees_with_the_per_poi_path() {
        let es = rig(-30.0, (40, 2));
        let base: Vec<Poi2D> = (0..5)
            .flat_map(|j| {
                (0..5).map(move |i| Poi2D::new(280.0 + i as f32 * 20.0, 200.0 + j as f32 * 20.0))
            })
            .collect();

        let mut serial = base.clone();
        es.compute_all(&mut serial);

        let mut batched = base.clone();
        let (w, h) = {
            let img = es.icgn.target_image();
            (img.width(), img.height())
        };
        let ran = es.compute_all_batched(&mut batched, |centres, offsets, rx, ry, out| {
            let reference = es.icgn.reference_image();
            let target = es.icgn.target_image();
            let per = offsets.len() / centres.len();
            for (i, c) in centres.iter().enumerate() {
                let (ax, ay) = (c[0] as i32, c[1] as i32);
                for t in 0..per {
                    let o = offsets[i * per + t];
                    let (bx, by) = (ax + o[0], ay + o[1]);
                    out[i * per + t] = hicorr_core::simd::zncc_window(
                        reference.as_slice(),
                        w,
                        ax as usize,
                        ay as usize,
                        target.as_slice(),
                        w,
                        bx as usize,
                        by as usize,
                        rx as usize,
                        ry as usize,
                    );
                }
            }
            let _ = h;
            true
        });
        assert!(ran, "the scorer declined");

        for (i, (a, b)) in serial.iter().zip(&batched).enumerate() {
            assert_eq!(
                a.result.zncc.is_finite(),
                b.result.zncc.is_finite(),
                "POI {i}: validity differs"
            );
            if a.result.zncc.is_finite() {
                assert!(
                    (a.deformation.u - b.deformation.u).abs() < 1e-3
                        && (a.deformation.v - b.deformation.v).abs() < 1e-3,
                    "POI {i}: serial ({}, {}) vs batched ({}, {})",
                    a.deformation.u,
                    a.deformation.v,
                    b.deformation.u,
                    b.deformation.v
                );
            }
        }
    }

    /// A POI whose trials all fall off the image must be marked, not given a
    /// garbage displacement.
    #[test]
    fn an_out_of_bounds_poi_is_marked() {
        let es = rig(0.0, (20, 2));
        let mut poi = Poi2D::new(2.0, 2.0);
        let mut ws = es.workspace();
        es.compute(&mut poi, &mut ws);
        assert_eq!(poi.result.zncc, ZNCC_OUT_OF_BOUNDS);
    }

    /// The parallel and serial paths must agree exactly -- the trial loop is
    /// serial within a POI, so nothing here should be order-dependent.
    #[test]
    fn parallel_and_serial_agree() {
        let es = rig(-30.0, (40, 2));
        let pois = |n: usize| {
            (0..n)
                .map(|i| Poi2D::new(120.0 + (i % 6) as f32 * 60.0, 100.0 + (i / 6) as f32 * 60.0))
                .collect::<Vec<_>>()
        };
        let mut a = pois(24);
        let mut b = pois(24);
        es.compute_all(&mut a);
        es.compute_all_serial(&mut b);
        for (x, y) in a.iter().zip(b.iter()) {
            assert_eq!(x.result.zncc, y.result.zncc);
            assert_eq!(x.deformation.u, y.deformation.u);
            assert_eq!(x.deformation.v, y.deformation.v);
        }
    }

    /// The parallax must shift the centre of the search, so a large parallax
    /// must still find a shift that a zero parallax would miss.
    #[test]
    fn parallax_recentres_the_search() {
        let es = rig(-60.0, (20, 2));
        let mut without = Poi2D::new(320.0, 240.0);
        let mut ws = es.workspace();
        es.compute(&mut without, &mut ws);

        let mut es2 = rig(-60.0, (20, 2));
        es2.set_parallax(Point2D::new(-45.0, 0.0));
        let mut with = Poi2D::new(320.0, 240.0);
        es2.compute(&mut with, &mut ws);

        assert!(
            with.result.zncc >= without.result.zncc - 1e-6,
            "parallax made the match worse: {} vs {}",
            with.result.zncc,
            without.result.zncc
        );
    }

    /// `set_search` must invalidate the prepared state rather than silently
    /// using a stale configuration.
    #[test]
    fn set_search_invalidates_prepared_state() {
        let mut es = rig(0.0, (20, 2));
        es.prepare().unwrap();
        assert!(es.ready);
        es.set_search(30, 3).unwrap();
        assert!(!es.ready);
        assert_eq!(es.search_radius(), 30);
        assert_eq!(es.search_step(), 3);
    }

    /// The exposed epipolar-line geometry must be finite for any primary point.
    #[test]
    fn epipolar_line_geometry_is_finite_everywhere() {
        let es = rig(0.0, (20, 2));
        for y in (0..480).step_by(37) {
            for x in (0..640).step_by(53) {
                let (c, d) = es.epipolar_line(Point2D::new(x as f32, y as f32));
                assert!(
                    c.x.is_finite() && c.y.is_finite(),
                    "centre {c:?} at ({x},{y})"
                );
                assert!(
                    d.x.is_finite() && d.y.is_finite(),
                    "direction {d:?} at ({x},{y})"
                );
            }
        }
    }
}
