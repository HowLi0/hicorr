//! Stereo DIC: the plan, the parallax field, and the one stereo search.
//!
//! # What this module holds, and what it does not
//!
//! [`crate::pipeline::correlate_2d`] answers "how did this surface move in the
//! image".  Stereo answers "how did it move in space", which needs the same
//! surface seen twice at once.  The *frame loop* for that is
//! [`crate::stereo_sequence`]: two 2D tracks and a triangulation, with the
//! correspondence between the cameras measured once per epoch.
//!
//! This module is what that loop is built out of:
//!
//! - [`Dic2DSPlan`], the configuration -- two subset sizes, two refinement
//!   schemes, the epipolar search window, the tolerances.
//! - [`measure_reference`], the one stereo search an epoch performs.
//! - [`measure_parallax`] / [`parallax_at`] / [`parallax_plane_at`], which
//!   decide where that search looks.
//! - [`strain_range`] / [`planarity`], the validity and geometry summaries a
//!   reconstructed surface is reported with.
//!
//! # Why there is exactly one search
//!
//! A stereo pair needs two correspondences per point: where it is in camera 2
//! before the deformation, and where it is in camera 2 after.  The second is
//! not a search.  Point *i* is one material point, and camera 2 sees it in
//! every frame of its own sequence -- so once its reference position is known,
//! its deformed position is a *track*, not a match to be re-derived from
//! scratch.
//!
//! ```text
//!   r1 --(1) stereo, reference state--> r2        the point's 3D position before
//!   r1 --(2) temporal, camera 1-------> t1
//!   r2 --(3) temporal, camera 2-------> t2        the same point, other view
//! ```
//!
//! This is a change of architecture, not an optimisation: an epipolar search
//! per frame at 184 161 points costs 5.3 s of a 9.7 s frame, and match (3) as a
//! *track* costs a subset correlation with a temporal seed, which converges in
//! one iteration.  What it gives up is the cross-check the removed
//! `r1 -> t2` match used to provide; [`crate::stereo_sequence`] puts it back as
//! an epipolar residual, which is twelve flops and a geometric statement rather
//! than a texture-similarity one.
//!
//! # The parallax is not optional
//!
//! The epipolar search does not sweep the whole epipolar line.  It centres its
//! trials on `view1_point + parallax` and walks [`Dic2DSPlan::search`] either
//! way, so the parallax is the difference between finding the match and finding
//! nothing -- and it is a property of the rig and the working distance, not of
//! the specimen.  [`parallax_at`] computes it from a rig and a nominal
//! distance, [`measure_parallax`] measures it from the pair when the specimen
//! is not where the calibration target was, and a run that reports almost
//! nothing valid in `r1_to_r2` is usually one of those being off by more than
//! the search radius.
//!
//! # What it does not do
//!
//! No bundle adjustment across views.  The calibration is taken as given, and
//! the reconstruction is the triangulation it implies.

use std::sync::Arc;

use hicorr_core::error::{CorrError, Result};
use hicorr_core::gradient::Gradient2D;
use hicorr_core::image::Image2D;
use hicorr_core::poi::{Poi2D, StereoPoi};
use hicorr_core::point::{Point2D, Point3D};
// The trait, not a name used in the body: `compute_all` is `Dic2D`'s method on
// `EpipolarSearch`.
use hicorr_dic::config::Dic2D;
use hicorr_stereo::calibration::{Calibration, CameraExtrinsics};
use hicorr_stereo::epipolar::EpipolarSearch;
use hicorr_stereo::solve;

use crate::pipeline::{
    run_refinement, InitialGuess, Interpolant, Refine, Refinement, StageReport, StrainConfig,
};

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// Everything needed to run a stereo DIC correlation.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Dic2DSPlan {
    /// Subset radii `(rx, ry)` for the temporal match, in pixels.
    ///
    /// See [`crate::pipeline::Dic2DPlan::subset_radius`] for how to choose it.
    pub subset_radius: (i32, i32),
    /// Subset radii for the two stereo matches, in pixels.
    ///
    /// Separate from the temporal subset because the two matches fail for
    /// different reasons.  A stereo subset has to absorb the perspective
    /// difference between the cameras, so it usually wants to be larger; and
    /// the epipolar search pays for it, since every trial correlates a whole
    /// subset and there can be a dozen trials per POI.
    pub stereo_subset_radius: (i32, i32),
    /// How to produce the temporal match's integer-pixel guess.
    pub initial_guess: InitialGuess,
    /// Which scheme refines the temporal match.
    pub refinement: Refinement,
    /// Which scheme refines the two stereo matches.
    ///
    /// [`Refinement::Icgn2`] by default, and not for consistency with the
    /// temporal stage: the warp between two cameras looking at a surface from
    /// different angles is quadratic over a subset, so a first-order shape
    /// function leaves a systematic error that grows with the subset size and
    /// with the angle.  The reference uses the second-order scheme for exactly
    /// these two matches and the first-order one for the temporal match.
    pub stereo_refinement: Refinement,
    /// Which interpolant the refinements resample with.
    pub interpolant: Interpolant,
    /// Convergence criterion for the temporal refinement.
    pub convergence: f32,
    /// Iteration cap for the temporal refinement.
    pub max_iterations: usize,
    /// Convergence criterion for the stereo refinement and the epipolar search.
    pub stereo_convergence: f32,
    /// Iteration cap for the stereo refinement and the epipolar search.
    pub stereo_max_iterations: usize,
    /// Epipolar search `(radius, step)`, in pixels.
    ///
    /// Trials are placed every `step` pixels out to `radius` either side of the
    /// epipolar centre.  `radius` has to cover the *error* in
    /// [`Self::parallax`], not the disparity itself -- see [`parallax_at`].
    pub search: (i32, i32),
    /// The expected offset from a view-1 point to its match in view 2.
    ///
    /// The disparity at the centre of the field, in pixels, for the working
    /// distance the run is set up for.  [`parallax_at`] computes it; the
    /// default is `(0, 0)`, which is only right for a rig with no baseline.
    pub parallax: (f32, f32),
    /// The parallax as an affine field, `(x, y)` coefficient triples.
    ///
    /// Overrides [`Self::parallax`] when set. [`parallax_plane_at`] fits it for
    /// a plane at a known distance, and it is the difference between a search
    /// that finds the match across the whole frame and one that finds it only
    /// near the image centre: the disparity of a plane is not constant over a
    /// frame whose width subtends a sizeable angle from the baseline.
    pub parallax_coefficients: Option<([f32; 3], [f32; 3])>,
    /// Retry a frame with SIFT when FFT-CC's match rate collapses.
    ///
    /// The 自适应 policy, and the reason it is not an [`InitialGuess`] variant:
    /// it is not a way of guessing, it is a rule for choosing between two of
    /// them per frame. SIFT costs 240 ms a frame on a 2448 x 2048 pair against
    /// 5 ms for FFT-CC, so running it everywhere to rescue the frames that need
    /// it is the wrong trade -- and running it nowhere loses those frames
    /// entirely.
    #[cfg_attr(feature = "serde", serde(default = "default_true"))]
    pub auto_guess: bool,
    /// Re-reference the sequence every `n` frames, or never when `None`.
    ///
    /// The 3D twin of [`Dic2DPlan::refresh_every`], and needed for the same
    /// reason: a temporal match against one reference stops working once the
    /// specimen has moved further than a subset can search, and it does not
    /// degrade -- it stops. The increments are summed back onto frame zero, so a
    /// POI is still a displacement from the start of the test.
    #[cfg_attr(feature = "serde", serde(default))]
    pub refresh_every: Option<usize>,
    /// Measure accumulated drift every `n` frames, or never when `None`.
    ///
    /// The diagnostic for the thing `refresh_every` cannot fix: re-referencing
    /// re-anchors the geometry, but the *answer* is a sum of increments and
    /// every increment carries an error. A bias of a thousandth of a pixel per
    /// frame is three pixels after three thousand frames, and it looks exactly
    /// like the specimen moving.
    ///
    /// Every `n` frames the current camera-1 image is matched directly against
    /// the frame the sequence started at, and the difference from the chain's
    /// own answer is reported in [`StereoFrameReport::drift`]. One IC-GN pass
    /// over the lattice, so `n = 100` costs about a hundredth of the tracking.
    ///
    /// **`None` by default.** It is a diagnostic, not a correction: the report
    /// says how far the chain has drifted and leaves the decision to the caller,
    /// because subtracting a measured drift from a live answer is right for a
    /// rigid test and wrong for one where the specimen really did move.
    #[cfg_attr(feature = "serde", serde(default))]
    pub drift_every: Option<usize>,
    /// ZNCC at or above which a POI counts as valid in the report.
    ///
    /// Never discards anything: every POI keeps what the refinement found.  It
    /// decides the `valid` columns of the reports and which POIs a strain fit
    /// may use as neighbours.
    pub zncc_threshold: f32,
    /// Largest epipolar residual, in pixels, a reconstructed point may have.
    ///
    /// This is the geometric half of the validity test, and it exists because
    /// the stereo match now happens once, at the reference: the deformed state's
    /// correspondence comes from tracking each camera's own image sequence, so
    /// nothing else checks that the two tracked positions still describe the
    /// same material point.  The epipolar residual does, for twelve flops.
    ///
    /// **1.5 px** by default.  A correct correspondence lands within a few
    /// tenths of a pixel -- the residual carries the calibration's error and the
    /// fraction-of-a-pixel distortion approximation the fundamental matrix is
    /// used with -- while a point that locked onto the wrong speckle peak is
    /// several pixels off.  Anything between is genuinely ambiguous, and
    /// reporting it as a point would be a guess dressed as a measurement.
    ///
    /// See [`Self::strain`] for the other half.
    #[cfg_attr(feature = "serde", serde(default = "default_epipolar_tolerance"))]
    pub epipolar_tolerance: f32,
    /// How many robust sigmas a point may deviate from its neighbours before it
    /// is discarded, or zero to keep every point.
    ///
    /// # Why the epipolar test is not enough on its own
    ///
    /// The epipolar residual measures the error *perpendicular* to the epipolar
    /// line. A correspondence that locked onto the wrong speckle peak *along*
    /// the line satisfies the constraint exactly -- it is a perfectly valid ray
    /// intersection, of a different physical point -- and it shows up only as a
    /// wrong depth, with a ZNCC that can still be 0.99.
    ///
    /// The original implementation caught that with a third match, `r1 -> t2`,
    /// whose ZNCC collapsed when the two views disagreed. That match is gone,
    /// and no per-point score can replace it: the failure is a *disagreement
    /// between neighbours*, and only the neighbourhood can see it.
    ///
    /// # What it does
    ///
    /// For each POI, the `u`, `v` and `w` of the points within two and a half
    /// lattice steps are collected, and their median and median absolute
    /// deviation are taken. A point further than `outlier_sigma` robust sigmas
    /// from the median in *any* component is dropped from this frame: it gets no
    /// position, so the cloud, the series and the strain fit all skip it, and
    /// the count of what was dropped is reported rather than hidden.
    ///
    /// **4.0** by default. The deviation is floored at 0.01 mm before it is
    /// turned into a threshold, because a field with no noise has a deviation of
    /// zero and every rounding difference would then be an outlier. 0.01 mm is
    /// 0.003 px of disparity on a 70 mm baseline at 700 mm -- below any real
    /// measurement's noise -- so the filter only removes gross blunders and
    /// leaves the noise alone.
    ///
    /// # What it cannot do
    ///
    /// A discontinuity in the specimen -- a crack, a tear, the edge of a hole --
    /// is a disagreement between neighbours by definition, and the points along
    /// it are rejected. That is the same trade every package makes, and it is
    /// why the threshold is a setting rather than a constant: set it to zero for
    /// a test whose answer *is* the discontinuity.
    #[cfg_attr(feature = "serde", serde(default = "default_outlier_sigma"))]
    pub outlier_sigma: f32,
    /// Assumed sub-pixel noise of one camera's tracked position, in pixels.
    ///
    /// The input to every point's position uncertainty. The triangulation's
    /// covariance is `sigma^2 (J^T J)^-1`, and `J` is a property of the rig and
    /// the point, so `sigma` is the only free number -- and it is not a property
    /// of the rig, it is a property of the correlation. `subpixel_bias` in the
    /// CLI crate measures it: 4.7e-4 px at one grey level of sensor noise on a
    /// 41 x 41 subset with a cubic spline.
    ///
    /// **0.01 px** by default, which is a conservative figure for a real camera
    /// at a usable exposure -- an order above the synthetic floor, because a
    /// real one has vibration, lighting drift and a specimen that is not a
    /// mathematical function. It is an *assumption*, and the report prints it
    /// next to the sigmas it produced so the two are never separated.
    ///
    /// Set it to what the field itself measures if the outlier stage ran: its
    /// robust sigma is exactly this quantity, taken from the data rather than
    /// from a table.
    #[cfg_attr(feature = "serde", serde(default = "default_sigma_u"))]
    pub sigma_u: f32,
    /// Score the epipolar search's trials on the device when there is one.
    ///
    /// The search scores `POIs x trials` integer-offset windows and refines only
    /// the winner, so the scoring is a batch of millions of tiny independent
    /// correlations -- the shape a GPU is good at. At 184 161 points that stage
    /// was 24 s of a reference match on the CPU.
    ///
    /// **A request, not a requirement.** With no device, or with a subset too
    /// large for the kernel's shared-memory budget, the CPU path runs and the
    /// answer is the same one -- the two scorers are compared score for score in
    /// `hicorr-gpu`'s tests. So this is safe to leave on for a build that might
    /// be deployed to a machine without a GPU.
    ///
    /// Off by default: it needs the `gpu` feature, and a caller who has not
    /// asked for device code should not have it used.
    #[cfg_attr(feature = "serde", serde(default))]
    pub device: bool,
    /// Strain estimation on the reconstructed surface, or `None` to skip it.
    ///
    /// [`StrainConfig::neighbor_min`] has a floor of **four** here, not the
    /// three a 2D plane fit needs.  This fit is `[1, dx, dy, dz]` against the
    /// *reconstructed* coordinates -- a four-column design -- and a system with
    /// three rows cannot be solved from it.  See [`Dic2DSPlan::validate`].
    ///
    /// The three out-of-plane components it produces (`ezz`, `eyz`, `ezx`) are
    /// only meaningful when a neighbourhood spans real depth.  On a flat
    /// specimen the `z` differences between neighbours are reconstruction noise
    /// -- at 700 mm with a 70 mm baseline and a 2400-pixel focal, a hundredth of
    /// a pixel of disparity error is 0.03 mm of depth -- so those three come
    /// back as the ratio of one noise to another, of order one.  The in-plane
    /// components are unaffected, because `dx` and `dy` span the neighbourhood
    /// radius, four orders of magnitude larger than the `z` spread.  A caller
    /// showing a 3D strain field should say so rather than let an operator read
    /// a `ezz` map of noise as a measurement.
    pub strain: Option<StrainConfig>,
    /// Reference/target keypoint pairs for the feature-guided guess.
    ///
    /// Set with [`Dic2DSPlan::with_feature_keypoints`], which also selects
    /// [`InitialGuess::Feature`] -- the pairs do nothing on their own.
    pub feature_keypoints: Option<(Vec<Point2D>, Vec<Point2D>)>,
    /// Whether the correlation stages may use every core.
    ///
    /// See [`crate::pipeline::Dic2DPlan::parallel`] -- one switch covers the
    /// whole application, and this is the stereo plan's copy of it. A stereo
    /// run makes four matches per POI rather than one, so a serial replay is
    /// slower here by the same factor, which is the price of the reproducibility
    /// it buys.
    pub parallel: bool,
}

impl Default for Dic2DSPlan {
    fn default() -> Self {
        Dic2DSPlan {
            subset_radius: (16, 16),
            stereo_subset_radius: (16, 16),
            // FFT-CC here, not SIFT. A plan cannot carry SIFT keypoints -- they
            // are a property of a *pair* of frames, not of a plan -- so a default
            // of `Feature` would hand every caller a plan that fails validation.
            // The 3D commands choose SIFT at the call site instead, where the
            // keypoints for the frame pair are in hand. See `run_sequence`.
            initial_guess: InitialGuess::default(),
            refinement: Refinement::default(),
            // Not `Refinement::default()`.  See the field's documentation: the
            // across-camera warp is quadratic, and a first-order fit of it
            // leaves an error that grows with the subset.
            stereo_refinement: Refinement::Icgn2,
            interpolant: Interpolant::default(),
            convergence: 1e-3,
            max_iterations: 10,
            stereo_convergence: 1e-3,
            stereo_max_iterations: 10,
            search: (30, 5),
            auto_guess: true,
            refresh_every: Some(5),
            drift_every: None,
            parallax: (0.0, 0.0),
            parallax_coefficients: None,
            zncc_threshold: 0.9,
            epipolar_tolerance: default_epipolar_tolerance(),
            outlier_sigma: default_outlier_sigma(),
            sigma_u: default_sigma_u(),
            device: false,
            strain: None,
            feature_keypoints: None,
            parallel: true,
        }
    }
}

impl Dic2DSPlan {
    /// A plan with the given subsets.
    pub fn with_subset(temporal: (i32, i32), stereo: (i32, i32)) -> Self {
        Dic2DSPlan {
            subset_radius: temporal,
            stereo_subset_radius: stereo,
            ..Dic2DSPlan::default()
        }
    }

    /// Set the parallax from the rig and the working distance.
    ///
    /// The builder form of [`parallax_at`], so a caller cannot forget to derive
    /// it: the one parameter of this plan with no defensible default is also
    /// the one whose absence looks like a broken correlator.
    pub fn with_parallax_from(
        mut self,
        first_camera: &Calibration,
        second_camera: &Calibration,
        distance: f32,
    ) -> Result<Self> {
        self.parallax = parallax_at(first_camera, second_camera, distance)?;
        Ok(self)
    }

    /// Set the parallax as the affine field of a plane at `distance`.
    ///
    /// The builder form of [`parallax_plane_at`], and what a stereo run wants:
    /// the constant only holds at the image centre.
    pub fn with_parallax_plane_from(
        mut self,
        first_camera: &Calibration,
        second_camera: &Calibration,
        distance: f32,
        dims: (usize, usize),
    ) -> Result<Self> {
        let (x, y) = parallax_plane_at(first_camera, second_camera, distance, dims)?;
        self.parallax = (x[2], y[2]);
        self.parallax_coefficients = Some((x, y));
        Ok(self)
    }

    /// Set the strain stage.
    pub fn with_strain(mut self, subregion_radius: f32, neighbor_min: usize) -> Self {
        self.strain = Some(StrainConfig {
            subregion_radius,
            neighbor_min,
            ..StrainConfig::default()
        });
        self
    }

    /// Supply the keypoint pairs the feature-guided guess needs.
    ///
    /// Also selects [`InitialGuess::Feature`], because pairs with the guess set
    /// to something else are silently ignored -- and a caller who has just gone
    /// to the trouble of matching features has earned the right not to have
    /// them dropped.
    pub fn with_feature_keypoints(mut self, reference: Vec<Point2D>, target: Vec<Point2D>) -> Self {
        self.initial_guess = InitialGuess::Feature;
        self.feature_keypoints = Some((reference, target));
        self
    }

    /// How far inside the frame a POI has to be, per axis.
    ///
    /// # Why this is not `Dic2DPlan`'s answer
    ///
    /// Because a stereo POI is correlated twice with two different subsets: the
    /// temporal match uses [`Dic2DSPlan::subset_radius`] and the across-camera
    /// match uses [`Dic2DSPlan::stereo_subset_radius`]. Both have to fit inside
    /// the same frame, so the inset is the **larger** of the two. Taking the
    /// temporal one -- which is what delegating to a `Dic2DPlan` built from this
    /// plan would do -- puts POIs near the edge of the frame that the stereo
    /// stage then has to read outside of.
    ///
    /// The two are usually equal, which is exactly why the wrong answer would
    /// survive testing and fail on the one project that sets them differently.
    pub fn edge_margin(&self, max_shift: f32) -> (i32, i32) {
        let slack = if max_shift.is_finite() && max_shift > 0.0 {
            max_shift.ceil() as i32
        } else {
            0
        };
        let border = hicorr_core::interp::DEFAULT_BORDER as i32;
        let (trx, try_) = self.subset_radius;
        let (srx, sry) = self.stereo_subset_radius;
        (
            trx.max(srx) + slack + border,
            try_.max(sry) + slack + border,
        )
    }

    /// The largest grid a frame of `dims` can hold, as inclusive bounds
    /// `(x0, x1, y0, y1)`; `None` when no position can hold both subsets.
    ///
    /// The stereo twin of [`crate::pipeline::Dic2DPlan::auto_grid_bounds`], and
    /// the same shape: the inset is the largest shift the POIs are expected to
    /// make, which for a grid is one subset radius.
    pub fn auto_grid_bounds(&self, dims: (usize, usize)) -> Option<(f32, f32, f32, f32)> {
        let (rx, ry) = (
            self.subset_radius.0.max(self.stereo_subset_radius.0),
            self.subset_radius.1.max(self.stereo_subset_radius.1),
        );
        let (mx, _) = self.edge_margin(rx as f32);
        let (_, my) = self.edge_margin(ry as f32);
        let (w, h) = (dims.0 as i32, dims.1 as i32);
        let (x0, x1) = (mx, w - 1 - mx);
        let (y0, y1) = (my, h - 1 - my);
        if x1 < x0 || y1 < y0 {
            return None;
        }
        Some((x0 as f32, x1 as f32, y0 as f32, y1 as f32))
    }

    /// Reject combinations that cannot work.
    pub fn validate(&self) -> Result<()> {
        for (name, (rx, ry)) in [
            ("subset_radius", self.subset_radius),
            ("stereo_subset_radius", self.stereo_subset_radius),
        ] {
            if rx < 1 || ry < 1 {
                return Err(CorrError::Other(format!(
                    "{name} must be at least 1 pixel, got ({rx}, {ry})"
                )));
            }
        }
        if self.convergence <= 0.0 || !self.convergence.is_finite() {
            return Err(CorrError::Other(format!(
                "convergence criterion must be finite and positive, got {}",
                self.convergence
            )));
        }
        if self.stereo_convergence <= 0.0 || !self.stereo_convergence.is_finite() {
            return Err(CorrError::Other(format!(
                "stereo convergence criterion must be finite and positive, got {}",
                self.stereo_convergence
            )));
        }
        if self.max_iterations == 0 || self.stereo_max_iterations == 0 {
            return Err(CorrError::Other("max_iterations must be at least 1".into()));
        }
        // Not a range check. A tolerance of zero would reject every point -- no
        // residual is exactly zero once the two views are tracked independently
        // -- and the failure would read as "the calibration is broken".
        if !self.epipolar_tolerance.is_finite() || self.epipolar_tolerance <= 0.0 {
            return Err(CorrError::Other(format!(
                "epipolar tolerance must be finite and positive, got {}",
                self.epipolar_tolerance
            )));
        }
        // Zero is the documented way to switch the filter off, so the check is
        // on the negative and the non-finite, not on zero.
        if !self.outlier_sigma.is_finite() || self.outlier_sigma < 0.0 {
            return Err(CorrError::Other(format!(
                "outlier threshold must be finite and non-negative, got {}",
                self.outlier_sigma
            )));
        }
        let (radius, step) = self.search;
        if step < 1 {
            return Err(CorrError::Other(format!(
                "epipolar search step must be at least 1 pixel, got {step}"
            )));
        }
        if radius < step {
            return Err(CorrError::Other(format!(
                "epipolar search radius {radius} is less than its step {step}, so there \
                 is nothing to search"
            )));
        }
        if !self.parallax.0.is_finite() || !self.parallax.1.is_finite() {
            return Err(CorrError::Other(format!(
                "parallax must be finite, got ({}, {})",
                self.parallax.0, self.parallax.1
            )));
        }
        if let Some((x, y)) = self.parallax_coefficients {
            if !x.iter().chain(y.iter()).all(|v| v.is_finite()) {
                return Err(CorrError::Other(format!(
                    "parallax coefficients must be finite, got {x:?} / {y:?}"
                )));
            }
        }
        if self.initial_guess == InitialGuess::Feature && self.feature_keypoints.is_none() {
            return Err(CorrError::Other(
                "initial_guess is Feature but no feature_keypoints were supplied".into(),
            ));
        }
        if let Some((r, t)) = &self.feature_keypoints {
            if r.len() != t.len() {
                return Err(CorrError::Other(format!(
                    "{} reference keypoints but {} target keypoints",
                    r.len(),
                    t.len()
                )));
            }
        }
        if let Some(s) = &self.strain {
            if !(s.subregion_radius.is_finite() && s.subregion_radius > 0.0) {
                return Err(CorrError::Other(format!(
                    "strain subregion_radius must be finite and positive, got {}",
                    s.subregion_radius
                )));
            }
            // Four, not the three a 2D plane fit needs.  `Strain::compute_2ds`
            // fits `[1, dx, dy, dz]` against the reconstructed coordinates, so
            // the design matrix has four columns and `lstsq_qr` returns `None`
            // for a system with fewer rows than that.  A `neighbor_min` of
            // three therefore passed a check that promised a fit and then had
            // every three-neighbour POI dropped by the fit itself -- the count
            // came back lower with nothing on screen to say why.  The
            // volumetric path already required four, for the same reason.
            if s.neighbor_min < 4 {
                return Err(CorrError::Other(format!(
                    "strain neighbor_min must be at least 4 for a 3D fit, got {}",
                    s.neighbor_min
                )));
            }
        }
        Ok(())
    }
}

/// The parallax a rig produces for a specimen `distance` millimetres away.
///
/// # What the number is
///
/// The offset between where a point on camera 1's optical axis at `distance`
/// projects in the two views -- the disparity at the centre of the field.  It
/// is the seed the epipolar search needs, and the search only walks
/// `search.0` pixels either side of it, so an error larger than the radius
/// finds nothing at all.
///
/// # What it is not
///
/// It is a constant, as the reference's `setParallax` is, so it is exactly
/// right only at the image centre.  Across the field the true disparity changes
/// because the working distance does: a specimen tilted or converging by `a`
/// across the field shifts the disparity by roughly `disparity * a`.  That is
/// what [`Dic2DSPlan::search`]'s radius has to cover, and it is why the radius
/// is not simply a couple of pixels.
pub fn parallax_at(
    first_camera: &Calibration,
    second_camera: &Calibration,
    distance: f32,
) -> Result<(f32, f32)> {
    if !distance.is_finite() || distance <= 0.0 {
        return Err(CorrError::Other(format!(
            "a working distance must be finite and positive, got {distance} mm"
        )));
    }
    let eye = first_camera.centre();
    let axis = first_camera.optical_axis();
    let target = Point3D::new(
        eye.x + distance * axis[0],
        eye.y + distance * axis[1],
        eye.z + distance * axis[2],
    );
    let a = solve::project(&first_camera.intrinsics, &first_camera.extrinsics, target);
    let b = solve::project(&second_camera.intrinsics, &second_camera.extrinsics, target);
    Ok((b.x - a.x, b.y - a.y))
}

/// The disparity of a plane at `distance`, as an affine field over the frame.
///
/// Returns the coefficient triples `EpipolarSearch::set_parallax_coefficients`
/// takes: `dx = x[0]*(px - w/2) + x[1]*(py - h/2) + x[2]`, and the same for `dy`.
///
/// # Why the constant is not enough
///
/// [`parallax_at`] is exact at one point -- the projection of camera 1's
/// optical centre -- and the disparity of a plane drifts away from it. The
/// drift is not small: on the DIC Challenge rig (188 mm working distance, 90 mm
/// baseline, 12586 px focal) the disparity runs from 96 px at the centre to
/// over 200 px at the edge of the frame, because the plane is seen at an angle
/// of `atan(x/f)` and the baseline is a sizeable fraction of the working
/// distance. An epipolar search with a 30 px radius seeded from the centre
/// value finds nothing anywhere outside a narrow band, and reports every point
/// as unconverged -- which is exactly what a wrong seed looks like from the
/// outside.
///
/// The plane's disparity field is a homography, and over one frame an affine
/// fit of it leaves well under a pixel. Fitting it costs one projection per
/// sample and removes the need for a wide search radius: the radius then only
/// has to cover the specimen's departure from the assumed plane, which is what
/// [`Dic2DSPlan::search`] documents it as covering.
pub fn parallax_plane_at(
    first_camera: &Calibration,
    second_camera: &Calibration,
    distance: f32,
    dims: (usize, usize),
) -> Result<([f32; 3], [f32; 3])> {
    if !distance.is_finite() || distance <= 0.0 {
        return Err(CorrError::Other(format!(
            "a working distance must be finite and positive, got {distance} mm"
        )));
    }
    let (width, height) = dims;
    if width == 0 || height == 0 {
        return Err(CorrError::Other(
            "a plane's parallax needs an image size".into(),
        ));
    }

    // Camera 1 is the origin of its own frame, so the plane is `z = distance`
    // there and a world point is `R1^T (X - t1)`.
    let identity = CameraExtrinsics::new();
    let r1 = first_camera.rotation_matrix;
    let t1 = first_camera.translation_vector;
    let to_world = |x: f32, y: f32, z: f32| -> Point3D {
        let (dx, dy, dz) = (x - t1[0], y - t1[1], z - t1[2]);
        Point3D::new(
            r1[0] * dx + r1[3] * dy + r1[6] * dz,
            r1[1] * dx + r1[4] * dy + r1[7] * dz,
            r1[2] * dx + r1[5] * dy + r1[8] * dz,
        )
    };

    // Sample the plane over the field. The extent is taken from the image
    // corners pushed back through `K^-1`, so the samples cover what the frame
    // actually sees rather than a rectangle in millimetres.
    let corner = |x: f32, y: f32| first_camera.sensor_to_image(Point2D::new(x, y));
    let (p0, p1) = (corner(0.0, 0.0), corner(width as f32, height as f32));
    let (u_lo, u_hi) = (p0.x.min(p1.x) * 1.05, p0.x.max(p1.x) * 1.05);
    let (v_lo, v_hi) = (p0.y.min(p1.y) * 1.05, p0.y.max(p1.y) * 1.05);

    // Normal equations for `[a b c]` in `d = a*u + b*v + c`, accumulated for x
    // and y at once. Three parameters, five samples per axis.
    const N: usize = 5;
    let mut ata = [[0.0f64; 3]; 3];
    let mut atb_x = [0.0f64; 3];
    let mut atb_y = [0.0f64; 3];
    for i in 0..N {
        for j in 0..N {
            let ix = u_lo + (u_hi - u_lo) * i as f32 / (N - 1) as f32;
            let iy = v_lo + (v_hi - v_lo) * j as f32 / (N - 1) as f32;
            let world = to_world(ix * distance, iy * distance, distance);
            let a = solve::project(&first_camera.intrinsics, &identity, world);
            let b = solve::project(&second_camera.intrinsics, &second_camera.extrinsics, world);
            // The basis is the *sensor* position in camera 1, because that is
            // what the search will be handed.
            let row = [
                (a.x - width as f32 * 0.5) as f64,
                (a.y - height as f32 * 0.5) as f64,
                1.0,
            ];
            for p in 0..3 {
                for q in 0..3 {
                    ata[p][q] += row[p] * row[q];
                }
                atb_x[p] += row[p] * (b.x - a.x) as f64;
                atb_y[p] += row[p] * (b.y - a.y) as f64;
            }
        }
    }

    let solve3 = |m: [[f64; 3]; 3], rhs: [f64; 3]| -> Option<[f64; 3]> {
        let mut m = m;
        let mut b = rhs;
        for col in 0..3 {
            let mut pivot = col;
            for row in (col + 1)..3 {
                if m[row][col].abs() > m[pivot][col].abs() {
                    pivot = row;
                }
            }
            if m[pivot][col].abs() < 1e-12 {
                return None;
            }
            m.swap(col, pivot);
            b.swap(col, pivot);
            for row in (col + 1)..3 {
                let f = m[row][col] / m[col][col];
                for k in col..3 {
                    m[row][k] -= f * m[col][k];
                }
                b[row] -= f * b[col];
            }
        }
        let mut out = [0.0f64; 3];
        for row in (0..3).rev() {
            let mut acc = b[row];
            for k in (row + 1)..3 {
                acc -= m[row][k] * out[k];
            }
            out[row] = acc / m[row][row];
        }
        Some(out)
    };
    let x = solve3(ata, atb_x)
        .ok_or_else(|| CorrError::Degenerate("the disparity plane has no fit"))?;
    let y = solve3(ata, atb_y)
        .ok_or_else(|| CorrError::Degenerate("the disparity plane has no fit"))?;
    Ok((
        [x[0] as f32, x[1] as f32, x[2] as f32],
        [y[0] as f32, y[1] as f32, y[2] as f32],
    ))
}

// ---------------------------------------------------------------------------
// Acceptance: is the surface the shape of the thing that was photographed?
// ---------------------------------------------------------------------------

/// How well a reconstructed surface agrees with a plane.
///
/// A 3D run has one failure mode that the ZNCC cannot see: a correspondence
/// that is epipolar-consistent but at the wrong position *along* its epipolar
/// line. It scores, it reconstructs, and it puts the point somewhere else --
/// bending the surface. A flat specimen is the one case where that is directly
/// visible, and it is the cheapest check a user can be given: fit a plane and
/// report what is left.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct Planarity {
    /// RMS distance from the best-fit plane, in millimetres.
    pub rms: f32,
    /// Largest distance from it.
    pub worst: f32,
    /// Points the fit used.
    pub used: usize,
    /// Points dropped as gross failures before the fit.
    pub dropped: usize,
    /// Plane normal, unit length, in the reconstruction's frame.
    pub normal: [f32; 3],
}

/// The in-plane principal strain over a reconstructed surface.
///
/// Percentiles, not min and max. A point whose neighbourhood was too small to
/// fit is left at zero by the strain stage, and zero is also a perfectly good
/// strain -- so a range's lower end would be an artefact of the unfitted points
/// rather than a measurement. The 5th and 95th percentiles are not moved by
/// them.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct StrainRange {
    /// 5th percentile of the major in-plane principal strain, dimensionless.
    pub p05: f32,
    /// The median, which is the number a report quotes when it quotes one.
    pub median: f32,
    /// 95th percentile.
    pub p95: f32,
    /// Points the percentiles were taken over.
    pub points: usize,
}

/// Major in-plane principal strain, from the three in-plane components.
///
/// The specimen is a surface, so the in-plane part of the tensor is what a user
/// reads; `ezz` and the two out-of-plane shears stay in the result.
///
/// Public because the window colours a cloud by it: [`strain_range`] answers
/// "how much strain is in this frame", and the same number per point is what
/// answers "where". Two definitions of the quantity would be two different
/// pictures of one measurement.
pub fn major_in_plane(strain: &hicorr_core::poi::StrainVector3D) -> f32 {
    let mean = 0.5 * (strain.exx + strain.eyy);
    let half = 0.5 * (strain.exx - strain.eyy);
    mean + (half * half + strain.exy * strain.exy).sqrt()
}

/// Summarise the strain field of a reconstructed surface.
///
/// Only points that matched in all three images are counted: the strain stage
/// skips the rest, and a point it skipped holds a zero that is not a
/// measurement.
pub fn strain_range(pois: &[StereoPoi], threshold: f32) -> Option<StrainRange> {
    let mut values: Vec<f32> = pois
        .iter()
        .filter(|p| {
            // The three ZNCCs say the *matches* were good. They do not say the
            // point was measured: a pair that tracked confidently in both views
            // and then fell outside the epipolar tolerance -- or disagreed with
            // its neighbours -- has no position, and the strain fit skipped it,
            // so its `strain` is still the zero it was constructed with. A zero
            // admitted here drags the 5th percentile to zero on every run that
            // rejects anything, and the reported spread becomes a spread of
            // "measured" against "not measured".
            p.result.r1r2_zncc >= threshold
                && p.result.r1t1_zncc >= threshold
                && p.result.r1t2_zncc >= threshold
                && p.ref_coor.x.is_finite()
                && p.ref_coor.y.is_finite()
                && p.ref_coor.z.is_finite()
        })
        .map(|p| major_in_plane(&p.strain))
        .filter(|v| v.is_finite())
        .collect();
    if values.len() < 8 {
        return None;
    }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let at = |q: f32| values[((values.len() - 1) as f32 * q) as usize];
    Some(StrainRange {
        p05: at(0.05),
        median: at(0.5),
        p95: at(0.95),
        points: values.len(),
    })
}

/// Fit a plane to a point cloud and report the residual.
///
/// # Why a robust band
///
/// A point can pass every ZNCC threshold and still triangulate to nothing: a
/// disparity near zero puts it at the camera, and on a specimen 189 mm away that
/// is a 189 mm error, not a noisy sample. Fitting a plane through those reports
/// them as a bent surface -- measured on the DIC Challenge tensile coupon, the
/// RMS went from 0.028 mm to 5.6 mm on two such points out of 2253.
///
/// So the fit is done in two passes: a median and a median absolute deviation,
/// then everything outside `median ± 3·1.4826·MAD` is dropped and the plane is
/// fitted to what is left. The band has a floor so that a perfectly flat surface,
/// whose MAD is a few micrometres, does not start rejecting its own noise.
///
/// Generic over the row length: the cloud carries `x y z zncc u v w` and the
/// diagnostic writers carry `x y z zncc`, and the fit only ever reads the first
/// three columns.
pub fn planarity<const N: usize>(points: &[[f32; N]]) -> Option<Planarity> {
    if points.len() < 8 {
        return None;
    }
    let mut z: Vec<f32> = points.iter().map(|p| p[2]).collect();
    z.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median = z[z.len() / 2];
    let mut deviation: Vec<f32> = z.iter().map(|v| (v - median).abs()).collect();
    deviation.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mad = deviation[deviation.len() / 2];
    let band = (3.0 * 1.4826 * mad).max(1.0);

    let kept: Vec<[f32; N]> = points
        .iter()
        .copied()
        .filter(|p| (p[2] - median).abs() <= band)
        .collect();
    let dropped = points.len() - kept.len();
    if kept.len() < 8 {
        return None;
    }

    // z = a x + b y + c, by normal equations in f64.
    let mut ata = [[0.0f64; 3]; 3];
    let mut atb = [0.0f64; 3];
    for p in &kept {
        let row = [p[0] as f64, p[1] as f64, 1.0];
        for i in 0..3 {
            for j in 0..3 {
                ata[i][j] += row[i] * row[j];
            }
            atb[i] += row[i] * p[2] as f64;
        }
    }
    let det = |m: [[f64; 3]; 3]| {
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    };
    let d = det(ata);
    if d.abs() < 1e-12 {
        return None;
    }
    let solve = |rhs: [f64; 3]| -> [f64; 3] {
        let mut out = [0.0f64; 3];
        for k in 0..3 {
            let mut m = ata;
            for r in 0..3 {
                m[r][k] = rhs[r];
            }
            out[k] = det(m) / d;
        }
        out
    };
    let c = solve(atb);

    let mut acc = 0.0f64;
    let mut worst = 0.0f32;
    for p in &kept {
        let e = p[2] as f64 - (c[0] * p[0] as f64 + c[1] * p[1] as f64 + c[2]);
        acc += e * e;
        worst = worst.max(e.abs() as f32);
    }
    // Normal of z - a x - b y - c = 0 is (-a, -b, 1), normalised.
    let n = [-c[0], -c[1], 1.0f64];
    let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    Some(Planarity {
        rms: (acc / kept.len() as f64).sqrt() as f32,
        worst,
        used: kept.len(),
        dropped,
        normal: [
            (n[0] / len) as f32,
            (n[1] / len) as f32,
            (n[2] / len) as f32,
        ],
    })
}

// ---------------------------------------------------------------------------
// The reference measurement
// ---------------------------------------------------------------------------

/// `true`, for serde's `default` on a field that is on unless asked otherwise.
///
/// Dead without the `serde` feature, because nothing else in the crate calls a
/// serde attribute's target.
#[cfg_attr(not(feature = "serde"), allow(dead_code))]
fn default_true() -> bool {
    true
}

/// The default epipolar residual tolerance, in pixels.
///
/// A free function rather than a literal in two places: the struct default and
/// the serde default have to agree, and a plan read from a file written before
/// this field existed has to come back with the same number as a fresh one.
fn default_epipolar_tolerance() -> f32 {
    1.5
}

/// The default robust-sigma threshold for the neighbourhood outlier filter.
///
/// Four sigmas of a normal distribution is 1 in 15 000, which is the order of a
/// gross blunder rather than of noise. Zero would disable the filter, and a plan
/// read from a file written before this field existed must come back with the
/// same number as a fresh one -- hence a function rather than a literal.
fn default_outlier_sigma() -> f32 {
    4.0
}

/// See [`Dic2DSPlan::sigma_u`].
fn default_sigma_u() -> f32 {
    0.01
}

/// The correspondence between the two cameras, measured once per epoch.
///
/// This is the one stereo search a sequence performs. Every frame after it is
/// two 2D tracks and a triangulation; see [`crate::stereo_sequence`] for why the
/// deformed state needs no search at all, and for the epipolar residual that
/// replaces the consistency check the removed cross match used to provide.
pub(crate) struct MeasuredReference {
    /// `(x, y, zncc)` of each POI's match in the second camera.
    pub matches: Vec<[f32; 3]>,
    /// The disparity field the search was seeded with, if one was measured.
    pub field: Option<([f32; 3], [f32; 3])>,
    /// Camera 1's reference gradient, which every track against it reuses.
    pub gradient: Arc<Gradient2D>,
}

/// Measure the reference pair: the disparity field, then every POI's match.
///
/// The field is measured from the pair itself rather than predicted from the
/// calibration, because a specimen is not required to sit in the plane the
/// target did -- see [`measure_parallax`].
pub(crate) fn measure_reference(
    first_reference: &Arc<Image2D>,
    second_reference: &Arc<Image2D>,
    first_camera: &Calibration,
    second_camera: &Calibration,
    pois: &[Poi2D],
    plan: &Dic2DSPlan,
) -> Result<MeasuredReference> {
    let threshold = plan.zncc_threshold;
    let field = measure_parallax(
        first_camera,
        second_camera,
        first_reference.clone(),
        second_reference.clone(),
        plan.stereo_subset_radius,
        (250, 10),
        threshold,
        (plan.stereo_convergence, plan.stereo_max_iterations as i32),
    )
    .ok()
    .flatten()
    .map(|(field, _)| field);
    let mut with_field = plan.clone();
    if let Some(f) = field {
        with_field.parallax_coefficients = Some(f);
        with_field.parallax = (f.0[2], f.1[2]);
    }
    let matches = reference_matches(
        first_camera,
        second_camera,
        first_reference,
        second_reference,
        pois,
        &with_field,
    )?;
    let gradient = Arc::new(Gradient2D::compute(first_reference));
    Ok(MeasuredReference {
        matches,
        field,
        gradient,
    })
}

/// The reference pair's match for every POI.
///
/// Two stages and no report table: the search files its own stage under
/// `r1_to_r2` for the caller that asks, but a sequence's reference is measured
/// once per epoch and its timing is a single number
/// (`StereoBatch::reference_ms`), not a per-frame breakdown.
fn reference_matches(
    first_camera: &Calibration,
    second_camera: &Calibration,
    first_reference: &Arc<Image2D>,
    second_reference: &Arc<Image2D>,
    pois: &[Poi2D],
    plan: &Dic2DSPlan,
) -> Result<Vec<[f32; 3]>> {
    let mut work: Vec<Poi2D> = pois.to_vec();

    let search = epipolar(
        first_camera,
        second_camera,
        first_reference.clone(),
        second_reference.clone(),
        plan,
    )?;
    // The device scores every trial of every POI in one launch and leaves the
    // winner selection and the refinement to the shared path. `false` means it
    // declined -- no device, or a subset too large for its shared-memory budget
    // -- and the CPU path then runs the same trials in the same order.
    #[cfg(feature = "gpu")]
    let batched = plan.device && device_search(&search, &mut work);
    #[cfg(not(feature = "gpu"))]
    let batched = false;
    if !batched {
        search.compute_all(&mut work);
    }

    // The refinement that follows the search, on the same pair. Nothing reads
    // the stage table, so one is allocated for it and dropped -- the
    // alternative is a second code path through `run_refinement`, which is the
    // kind of duplication that lets two stages of the same run drift apart.
    let mut stages: Vec<StageReport> = Vec::new();
    run_refinement(
        first_reference,
        second_reference,
        &mut work,
        Refine {
            label: "r1_to_r2_refine",
            kind: plan.stereo_refinement,
            subset_radius: plan.stereo_subset_radius,
            convergence: plan.stereo_convergence,
            max_iterations: plan.stereo_max_iterations,
            interpolant: plan.interpolant,
            // The stereo plan does not expose a masked subset yet: every stereo
            // stage correlates a square, which is what the reference matches.
            subset_shape: hicorr_core::subset::SubsetShape::Rect,
            parallel: plan.parallel,
            // The search has just correlated this pair, but it does not leave a
            // gradient map behind -- it interpolates through its own tables --
            // so the refinement computes one. 5.2 ms on a 2448 x 2048 image,
            // once per epoch.
            reference_gradient: None,
        },
        plan.zncc_threshold,
        &mut stages,
    )?;

    Ok(work
        .iter()
        .map(|p| {
            [
                p.location.x + p.deformation.u,
                p.location.y + p.deformation.v,
                p.result.zncc,
            ]
        })
        .collect())
}

/// Measure the disparity field of a stereo pair, from the pair itself.
///
/// # Why this exists
///
/// The seed an epipolar search needs is the offset from a point in view 1 to
/// its match in view 2, and it is not a constant: on the DIC Challenge rig the
/// measured field runs from 79 px at the left edge to 134 px at the right, and
/// the *plane model* fitted from the calibration predicts a swing of 220 px in
/// the opposite direction -- because the specimen is a tensile coupon held in a
/// load frame, tilted by ten degrees against the plane the calibration board sat
/// in. A search seeded from the calibration alone therefore misses on four
/// points in five, and reports them as unconverged.
///
/// # What it does
///
/// A coarse grid of points is searched over a wide radius along the epipolar
/// line, the matches that clear `zncc_threshold` are kept, and an affine field
/// is fitted to them with one round of outlier rejection. The fit is returned in
/// the form [`EpipolarSearch::set_parallax_coefficients`] takes.
///
/// The wide search is the expensive part, which is why it runs on a coarse grid
/// rather than on the POIs: the field is smooth over hundreds of pixels, so a
/// hundred samples describe it as well as a hundred thousand would.
pub fn measure_parallax(
    first_camera: &Calibration,
    second_camera: &Calibration,
    primary: Arc<Image2D>,
    secondary: Arc<Image2D>,
    subset_radius: (i32, i32),
    coarse: (i32, i32),
    zncc_threshold: f32,
    iterations: (f32, i32),
) -> Result<Option<(([f32; 3], [f32; 3]), usize)>> {
    let (width, height) = primary.dims();
    let margin = 2 * subset_radius.0.max(subset_radius.1) + 8;
    if (width as i32) <= 3 * margin || (height as i32) <= 3 * margin {
        return Ok(None);
    }

    // A grid of roughly a hundred points, spaced evenly inside the margin.
    let columns = 10usize;
    let rows = 8usize;
    let mut pois = Vec::with_capacity(columns * rows);
    for row in 0..rows {
        for column in 0..columns {
            let x = margin as f32
                + (width as f32 - 2.0 * margin as f32) * column as f32 / (columns - 1) as f32;
            let y = margin as f32
                + (height as f32 - 2.0 * margin as f32) * row as f32 / (rows - 1) as f32;
            pois.push(Poi2D::new(x, y));
        }
    }

    let mut search = EpipolarSearch::new(
        first_camera.clone(),
        second_camera.clone(),
        primary,
        secondary,
        subset_radius,
        coarse,
    )?;
    // Zero, not the calibration's: the whole point is to measure the field
    // rather than confirm a prediction, and a seed that is wrong by a hundred
    // pixels would bias every sample it is close enough to.
    search.set_parallax(Point2D::new(0.0, 0.0));
    search.set_iteration(iterations.0, iterations.1);
    search.prepare()?;
    search.compute_all(&mut pois);

    let samples: Vec<(f32, f32, f32, f32)> = pois
        .iter()
        .filter(|p| p.result.zncc >= zncc_threshold)
        .map(|p| (p.location.x, p.location.y, p.deformation.u, p.deformation.v))
        .collect();
    if samples.len() < 8 {
        return Ok(None);
    }

    // One round of outlier rejection: a coarse search over a wide radius can
    // lock onto the wrong speckle, and a single such sample drags a
    // least-squares fit a long way. The rejection is on the residual to the
    // first fit, at three times the median absolute residual -- median, because
    // the outliers are exactly what would inflate a standard deviation.
    let fit = |samples: &[(f32, f32, f32, f32)]| -> Option<(([f32; 3], [f32; 3]), f32)> {
        let (x, y) = fit_affine_field(samples, width as f32, height as f32)?;
        let mut residuals: Vec<f32> = samples
            .iter()
            .map(|(px, py, u, v)| {
                let (dx, dy) = (px - width as f32 * 0.5, py - height as f32 * 0.5);
                let eu = x[0] * dx + x[1] * dy + x[2] - u;
                let ev = y[0] * dx + y[1] * dy + y[2] - v;
                (eu * eu + ev * ev).sqrt()
            })
            .collect();
        residuals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        Some(((x, y), residuals[residuals.len() / 2]))
    };

    let Some(((x, y), median)) = fit(&samples) else {
        return Ok(None);
    };
    let limit = (3.0 * median).max(2.0);
    let kept: Vec<(f32, f32, f32, f32)> = samples
        .iter()
        .copied()
        .filter(|(px, py, u, v)| {
            let (dx, dy) = (px - width as f32 * 0.5, py - height as f32 * 0.5);
            let eu = x[0] * dx + x[1] * dy + x[2] - u;
            let ev = y[0] * dx + y[1] * dy + y[2] - v;
            (eu * eu + ev * ev).sqrt() <= limit
        })
        .collect();
    let used = kept.len();
    let field = if used >= 8 {
        fit(&kept).map(|(f, _)| f).unwrap_or((x, y))
    } else {
        (x, y)
    };
    Ok(Some((field, used)))
}

/// Least squares for `d = a*(px - w/2) + b*(py - h/2) + c`, for both axes.
fn fit_affine_field(
    samples: &[(f32, f32, f32, f32)],
    width: f32,
    height: f32,
) -> Option<([f32; 3], [f32; 3])> {
    let mut ata = [[0.0f64; 3]; 3];
    let mut atb = [[0.0f64; 3]; 2];
    for &(px, py, u, v) in samples {
        let row = [(px - width * 0.5) as f64, (py - height * 0.5) as f64, 1.0];
        for p in 0..3 {
            for q in 0..3 {
                ata[p][q] += row[p] * row[q];
            }
            atb[0][p] += row[p] * u as f64;
            atb[1][p] += row[p] * v as f64;
        }
    }
    let solve = |rhs: [f64; 3]| -> Option<[f32; 3]> {
        let mut m = ata;
        let mut b = rhs;
        for col in 0..3 {
            let mut pivot = col;
            for row in (col + 1)..3 {
                if m[row][col].abs() > m[pivot][col].abs() {
                    pivot = row;
                }
            }
            if m[pivot][col].abs() < 1e-12 {
                return None;
            }
            m.swap(col, pivot);
            b.swap(col, pivot);
            for row in (col + 1)..3 {
                let f = m[row][col] / m[col][col];
                for k in col..3 {
                    m[row][k] -= f * m[col][k];
                }
                b[row] -= f * b[col];
            }
        }
        let mut out = [0.0f64; 3];
        for row in (0..3).rev() {
            let mut acc = b[row];
            for k in (row + 1)..3 {
                acc -= m[row][k] * out[k];
            }
            out[row] = acc / m[row][row];
        }
        Some([out[0] as f32, out[1] as f32, out[2] as f32])
    };
    Some((solve(atb[0])?, solve(atb[1])?))
}

/// An epipolar search configured from the plan, over one image pair.
///
/// Extracted so the two searches cannot drift apart: they share every
/// parameter, and the only thing that differs is which images they look at.
fn epipolar(
    first_camera: &Calibration,
    second_camera: &Calibration,
    primary: Arc<Image2D>,
    secondary: Arc<Image2D>,
    plan: &Dic2DSPlan,
) -> Result<EpipolarSearch> {
    epipolar_window(first_camera, second_camera, primary, secondary, plan, plan.search)
}

/// Score the search's trials on the device, or report that it declined.
///
/// # What this accelerates, and what it deliberately does not
///
/// Only the scoring. The refinement stays on the CPU.
///
/// Measured at 40 000 POIs on a 2048x1536 pair with a 13-trial search: the
/// integer scoring costs 31 ms of a 540 ms search, so batching it is worth about
/// six percent at best and nothing measurable in practice. The other 94 % is the
/// single IC-GN refinement per POI, and *that* is what would have to move.
///
/// # Why the refinement is not batched here
///
/// It was tried, and it works, and it is 1.3x faster -- but it reports **four
/// percent fewer valid points** on the same images. The cause was found and
/// fixed for the first half of it: NVRTC contracts `acc + b * (x + y)` into a
/// fused multiply-add while Rust does not, so the device's control net differed
/// from the host's by about `1e-6` of the image range. The kernels are now
/// compiled with `--fmad=false` and the control net is bit-identical
/// (`the_device_control_net_is_the_host_one_bit_for_bit`).
///
/// What remains is the resampler's *reduction order*: the host's AVX2 path
/// accumulates sixteen taps eight columns at a time and the device accumulates
/// them in a different order, so an interpolated intensity differs in the last
/// bit. That is enough to flip a point whose ZNCC sits on `zncc_threshold`, and
/// at 40 000 points that is 1 292 of them.
///
/// This crate's rule is that turning the accelerator on must not change the
/// answer. A 1.3x that silently loses four points in a hundred is a different
/// measurement, so the device refinement is not wired in until the two
/// reductions agree -- which means either a device resampler that reproduces the
/// host's reassociation (a serial sixteen-tap sum, slower) or a validity rule
/// that is stable across a one-ulp perturbation of the image.
///
/// The scoring, by contrast, is exactly identical: the kernel and its CPU twin
/// are compared score for score and rank for rank, and the search that uses it
/// finds the same correspondences to 0.0000 px with zero validity mismatches.
#[cfg(feature = "gpu")]
fn device_search(search: &EpipolarSearch, pois: &mut [Poi2D]) -> bool {
    let mut gpu = match hicorr_gpu::GpuEpipolar::new() {
        Ok(g) => g,
        Err(_) => return false,
    };
    let reference = search.reference_image();
    let target = search.target_image();
    let (w, h) = reference.dims();
    if gpu
        .set_images(reference.as_slice(), target.as_slice(), w, h)
        .is_err()
    {
        return false;
    }
    search.compute_all_batched(pois, |centres, offsets, rx, ry, out| {
        gpu.score(centres, offsets, rx, ry, out).unwrap_or(false)
    })
}

/// [`epipolar`] with the search window named.
///
/// The deformed-state search needs a much narrower window than the reference
/// one -- its seed is a measured disparity rather than a fitted plane -- and
/// narrowing it *after* `prepare` is not an option: [`EpipolarSearch::set_search`]
/// invalidates the prepared state on purpose, because a caller that changes the
/// geometry has to say so before the search is used. Building the search with
/// the right window is both cheaper and the only order that is allowed.
fn epipolar_window(
    first_camera: &Calibration,
    second_camera: &Calibration,
    primary: Arc<Image2D>,
    secondary: Arc<Image2D>,
    plan: &Dic2DSPlan,
    search: (i32, i32),
) -> Result<EpipolarSearch> {
    let mut search = EpipolarSearch::new(
        first_camera.clone(),
        second_camera.clone(),
        primary,
        secondary,
        plan.stereo_subset_radius,
        search,
    )?;
    search.set_parallax(Point2D::new(plan.parallax.0, plan.parallax.1));
    if let Some((x, y)) = plan.parallax_coefficients {
        search.set_parallax_coefficients(x, y);
    }
    search.set_iteration(plan.stereo_convergence, plan.stereo_max_iterations as i32);
    search.prepare()?;
    Ok(search)
}

#[cfg(test)]
mod strain_tests {
    use super::strain_range;
    use hicorr_core::point::{Point2D, Point3D};
    use hicorr_core::poi::{DisplacementVector3D, StereoPoi, Result2DS, StrainVector3D};

    fn poi(exx: f32, eyy: f32, exy: f32, zncc: f32) -> StereoPoi {
        StereoPoi {
            location: Point2D::default(),
            deformation: DisplacementVector3D::default(),
            result: Result2DS {
                r1r2_zncc: zncc,
                r1t1_zncc: zncc,
                r1t2_zncc: zncc,
                ..Result2DS::default()
            },
            ref_coor: Point3D::default(),
            tar_coor: Point3D::default(),
            strain: StrainVector3D {
                exx,
                eyy,
                exy,
                ..StrainVector3D::default()
            },
            strain_quality: hicorr_core::poi::StrainQuality::UNFITTED,
            position_sigma: [f32::NAN; 3],
            subset_radius: Point2D::default(),
        }
    }

    /// A uniform field reports its own value, whatever the noise model thinks.
    #[test]
    fn a_uniform_field_reports_its_value() {
        let pois: Vec<StereoPoi> = (0..50).map(|_| poi(1e-4, 0.0, 0.0, 0.99)).collect();
        let r = strain_range(&pois, 0.9).expect("a range");
        assert!((r.median - 1e-4).abs() < 1e-9, "median {}", r.median);
        assert!((r.p05 - 1e-4).abs() < 1e-9);
        assert!((r.p95 - 1e-4).abs() < 1e-9);
        assert_eq!(r.points, 50);
    }

    /// The major principal strain is `mean + sqrt(...)`, so a pure shear of
    /// +-s reads as +s, not as zero. Getting this wrong would report a shear
    /// field as unstrained.
    #[test]
    fn pure_shear_reads_as_its_magnitude() {
        let pois: Vec<StereoPoi> = (0..50).map(|_| poi(0.0, 0.0, 3e-4, 0.99)).collect();
        let r = strain_range(&pois, 0.9).expect("a range");
        assert!((r.median - 3e-4).abs() < 1e-9, "median {}", r.median);
    }

    /// A point that missed a match is not part of the strain field: the strain
    /// stage skips it, so its zero is not a measurement and must not be counted.
    #[test]
    fn points_that_missed_a_match_are_not_counted() {
        let mut pois: Vec<StereoPoi> = (0..50).map(|_| poi(1e-4, 0.0, 0.0, 0.99)).collect();
        for _ in 0..50 {
            pois.push(poi(0.0, 0.0, 0.0, 0.5));
        }
        let r = strain_range(&pois, 0.9).expect("a range");
        assert_eq!(r.points, 50, "the unmatched points were counted");
        assert!((r.p05 - 1e-4).abs() < 1e-9, "p05 {} dragged by zeros", r.p05);
    }
}

#[cfg(test)]
mod planarity_tests {
    use super::planarity;

    /// A tilted plane comes back with the tilt in its normal and no residual.
    #[test]
    fn a_plane_fits_a_plane() {
        // z = 0.05 x - 0.02 y + 12
        let mut points = Vec::new();
        for i in 0..20 {
            for j in 0..20 {
                let (x, y) = (i as f32 * 2.0, j as f32 * 2.0);
                points.push([x, y, 0.05 * x - 0.02 * y + 12.0, 0.99]);
            }
        }
        let p = planarity(&points).expect("a plane");
        assert!(p.rms < 1e-3, "rms {} on an exact plane", p.rms);
        assert_eq!(p.dropped, 0);
        // (-a, -b, 1) normalised.
        let len = (0.05f32 * 0.05 + 0.02 * 0.02 + 1.0).sqrt();
        assert!((p.normal[0] + 0.05 / len).abs() < 1e-4, "normal {:?}", p.normal);
        // b is -0.02, and the normal is (-a, -b, 1), so the second component is
        // *positive*.
        assert!((p.normal[1] - 0.02 / len).abs() < 1e-4, "normal {:?}", p.normal);
    }

    /// A handful of points that triangulated to nothing must be dropped, not
    /// averaged in.
    ///
    /// This is the failure the ZNCC cannot see: a disparity near zero puts the
    /// point at the camera, and on a specimen 189 mm away that is a 189 mm
    /// error. Fitting through them reports a bent surface.
    #[test]
    fn gross_failures_are_dropped_not_averaged_in() {
        let mut points = Vec::new();
        for i in 0..20 {
            for j in 0..20 {
                points.push([i as f32 * 2.0, j as f32 * 2.0, 189.0, 0.99]);
            }
        }
        // Two points at the camera, which is what a degenerate triangulation
        // returns.
        points.push([10.0, 10.0, 0.0, 0.98]);
        points.push([30.0, 30.0, 0.0, 0.97]);

        let p = planarity(&points).expect("a plane");
        assert_eq!(p.dropped, 2, "gross failures survived the band");
        assert_eq!(p.used, 400);
        assert!(p.rms < 1e-3, "rms {} after dropping them", p.rms);
    }

    /// A surface that really is bent is reported as bent.
    #[test]
    fn a_bowl_is_not_a_plane() {
        let mut points = Vec::new();
        for i in 0..20 {
            for j in 0..20 {
                let (x, y) = (i as f32 - 10.0, j as f32 - 10.0);
                points.push([x, y, 189.0 + 0.01 * (x * x + y * y), 0.99]);
            }
        }
        let p = planarity(&points).expect("a fit");
        assert!(p.rms > 0.2, "rms {} on a bowl", p.rms);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stereo_sequence::{StereoReference, StereoSequence, TrackSeed};
    use hicorr_core::point::Point3D;
    use hicorr_stereo::calibration::{CameraExtrinsics, CameraIntrinsics};
    use hicorr_stereo::testutil::{grid_on, render, rig, Specimen};

    /// The rig the tests use: 640x480, a 50 mm lens, 70 mm apart, converging on
    /// a specimen 700 mm away, with mild barrel distortion.
    ///
    /// Distortion is on deliberately.  The epipolar search walks its line in
    /// the *distorted* image while the fundamental matrix is written for
    /// undistorted coordinates, and the difference is the error this fixture
    /// has to be able to expose -- a rig with a perfect lens would agree with
    /// itself and hide it.
    fn scene() -> (Calibration, Calibration, Specimen) {
        let mut i = CameraIntrinsics::new();
        i.fx = 2400.0;
        i.fy = 2400.0;
        i.fs = 0.0;
        i.cx = 320.0;
        i.cy = 240.0;
        i.k1 = -0.12;
        i.k2 = 0.02;

        let (first, second) = rig((640, 480), i, 70.0, 700.0).unwrap();
        let specimen = Specimen::speckled(
            Point3D::new(0.0, 0.0, 700.0),
            [0.0, 0.0, -1.0],
            [80.0, 60.0],
            0.25,
            0x5EED,
        )
        .unwrap();
        (first, second, specimen)
    }

    /// One frame of a stereo sequence: both cameras, reference and target.
    ///
    /// The four images used to be a `StereoFrames` value that checked its own
    /// dimensions.  That guard now lives in [`StereoSequence::track`], where it
    /// is the call that actually consumes a target pair and therefore the only
    /// place it cannot be bypassed.
    struct Quad {
        first_reference: Arc<Image2D>,
        first_target: Arc<Image2D>,
        second_reference: Arc<Image2D>,
        second_target: Arc<Image2D>,
    }

    /// Render a specimen before and after a deformation.
    fn frames_of(
        first: &Calibration,
        second: &Calibration,
        specimen: &Specimen,
        moved: &Specimen,
    ) -> Quad {
        Quad {
            first_reference: Arc::new(render(first, specimen).unwrap()),
            first_target: Arc::new(render(first, moved).unwrap()),
            second_reference: Arc::new(render(second, specimen).unwrap()),
            second_target: Arc::new(render(second, moved).unwrap()),
        }
    }

    /// The POI lattice: the specimen's own grid, projected into camera 1.
    ///
    /// `grid_on` answers in surface points projected into camera 1 -- the image
    /// coordinates of the specimen's own grid.  A POI's `x`/`y` *are* that
    /// image coordinate; there is no third piece of state to carry over.
    fn lattice(first: &Calibration, specimen: &Specimen, step: f32) -> Vec<Poi2D> {
        grid_on(first, specimen, step, 20.0)
            .unwrap()
            .into_iter()
            .map(|p| Poi2D::new(p.x, p.y))
            .collect()
    }

    /// Measure a reference and track one frame against it.
    ///
    /// The whole 3D path, in the order a caller runs it: one stereo search for
    /// the epoch, then two tracks and a triangulation for the frame.  Every
    /// end-to-end test below is this function plus assertions, so a change in
    /// the order shows up in all of them at once rather than in one that
    /// happened to spell it out differently.
    fn measure_and_track(
        quad: &Quad,
        first: &Calibration,
        second: &Calibration,
        pois: &[Poi2D],
        plan: &Dic2DSPlan,
    ) -> (crate::stereo_sequence::StereoFrameReport, usize) {
        let reference = StereoReference::measure(
            &quad.first_reference,
            &quad.second_reference,
            first,
            second,
            pois,
            plan,
        )
        .unwrap();
        let locations: Vec<Point2D> = pois.iter().map(|p| p.location).collect();
        let mut sequence = StereoSequence::new(reference, locations, 0);
        let report = sequence
            .track(
                &quad.first_target,
                &quad.second_target,
                plan,
                TrackSeed::Previous,
            )
            .unwrap();
        (report, sequence.reference().reconstructed())
    }

    /// The acceptance test: a rigid translation of the specimen by a known 3D
    /// vector has to come back as that vector, at every point.
    ///
    /// A rigid translation is the only ground truth that needs no model: every
    /// material point moves by the same vector, so the pipeline's answer has
    /// one right value everywhere and any spread across the field is the
    /// pipeline's error rather than the specimen's.
    ///
    /// This is also the test that would catch the one thing the two-track
    /// architecture risks: if the deformed state's correspondence were the
    /// wrong material point in camera 2, the error would land in `w` -- on this
    /// rig one pixel of disparity is 2.9 mm of depth -- and a translation with
    /// an 8 mm `w` is exactly the fixture that shows it.
    #[test]
    fn a_rigid_3d_translation_comes_back_as_the_3d_displacement() {
        let (first, second, specimen) = scene();
        // A few pixels of image motion, with a depth component large enough to
        // be a real test of `w` rather than of the noise floor: 8 mm at 700 mm
        // changes the magnification by 1.1%, which moves an off-axis point by
        // about 1.5 px.
        let truth = [0.6f32, -0.4, -8.0];
        let moved = specimen.translated(truth);
        let quad = frames_of(&first, &second, &specimen, &moved);
        let pois = lattice(&first, &specimen, 8.0);
        assert!(pois.len() > 100, "only {} POIs", pois.len());

        let plan = Dic2DSPlan::with_subset((16, 16), (16, 16))
            .with_parallax_from(&first, &second, 700.0)
            .unwrap();
        let (report, ref_points) = measure_and_track(&quad, &first, &second, &pois, &plan);
        let (mut worst, mut worst_at, mut total, mut valid) = (0.0f32, [0.0f32; 3], 0.0f32, 0usize);
        for poi in &report.pois {
            if !poi.is_valid(plan.zncc_threshold) {
                continue;
            }
            valid += 1;
            let error = [
                poi.deformation.u - truth[0],
                poi.deformation.v - truth[1],
                poi.deformation.w - truth[2],
            ];
            let miss = (error[0].powi(2) + error[1].powi(2) + error[2].powi(2)).sqrt();
            total += miss;
            if miss > worst {
                worst = miss;
                worst_at = error;
            }
        }
        let mean = total / valid.max(1) as f32;
        println!(
            "reference {ref_points}/{} reconstructed; valid {valid}/{}; \
             mean error {mean:.4} mm; worst {worst:.4} mm at {worst_at:?}; \
             epipolar rms {:.4} px",
            pois.len(),
            report.pois.len(),
            report.epipolar_rms
        );
        for stage in &report.stages {
            println!(
                "  {:<16} {:>5}/{:<5} valid  mean zncc {:.4}  {:?}",
                stage.stage, stage.valid, stage.pois, stage.mean_zncc, stage.elapsed
            );
        }

        // One pixel of disparity is `Z^2 / (f B)` = 2.92 mm of depth for this
        // rig, so the 0.079 mm measured here is 0.027 px of disparity -- about
        // what a second-order IC-GN converges to on a 33x33 subset.  The bound
        // is set with headroom rather than at the measurement.
        //
        // The *mean* is the assertion that catches a systematic shift.  A bound
        // on the worst case alone would let one bad POI hide a bias that every
        // other POI shares, and the bias this test was written to find was
        // exactly that shape: 2.95 mm on every POI, from a target lattice
        // anchored half a pixel away from the reference subset's centre.
        assert_eq!(valid, report.pois.len(), "not every POI matched");
        assert!(mean < 0.05, "mean error {mean} mm over {valid} POIs");
        assert!(worst < 0.15, "worst error {worst} mm at {worst_at:?}");
        // The geometry, not the texture: a correspondence that tracked
        // confidently onto the wrong speckle would still reconstruct, and this
        // is the only number that would say so.
        assert!(
            report.epipolar_rms < 0.5,
            "epipolar rms {} px on a synthetic scene that should be near zero",
            report.epipolar_rms
        );
    }

    /// The second frame of an epoch must not run a guess stage.
    ///
    /// This is the steady state the whole design exists for: once a frame has
    /// been tracked, the next one is seeded from it, and IC-GN converges from a
    /// seed inside its basin in a step or two instead of being handed an
    /// integer-pixel starting point by an FFT per POI. The stage table is the
    /// only place that difference is visible, so the table is what is asserted.
    ///
    /// The two calls correlate the *same* target, so they must also agree: a
    /// seed that made the answer worse would show up here as a shift, not as a
    /// missing stage.
    #[test]
    fn the_second_frame_of_an_epoch_skips_the_guess_stage() {
        let (first, second, specimen) = scene();
        let moved = specimen.translated([0.6f32, -0.4, -8.0]);
        let quad = frames_of(&first, &second, &specimen, &moved);
        let pois = lattice(&first, &specimen, 8.0);
        let plan = Dic2DSPlan::with_subset((16, 16), (16, 16))
            .with_parallax_from(&first, &second, 700.0)
            .unwrap();
        let reference = StereoReference::measure(
            &quad.first_reference,
            &quad.second_reference,
            &first,
            &second,
            &pois,
            &plan,
        )
        .unwrap();
        let locations: Vec<Point2D> = pois.iter().map(|p| p.location).collect();
        let mut sequence = StereoSequence::new(reference, locations, 0);

        let seeded = sequence
            .track(
                &quad.first_target,
                &quad.second_target,
                &plan,
                TrackSeed::Previous,
            )
            .unwrap();
        assert!(
            seeded.stages.iter().any(|s| s.stage == "fftcc"),
            "an epoch's first frame has no history, so it must guess: {:?}",
            seeded.stages.iter().map(|s| s.stage).collect::<Vec<_>>()
        );
        assert_eq!(seeded.frames_in_epoch, 1);

        let warmed = sequence
            .track(
                &quad.first_target,
                &quad.second_target,
                &plan,
                TrackSeed::Previous,
            )
            .unwrap();
        let names: Vec<&str> = warmed.stages.iter().map(|s| s.stage).collect();
        assert!(
            !names.contains(&"fftcc"),
            "the second frame must be seeded from the first: {names:?}"
        );
        assert!(names.contains(&"left_track") && names.contains(&"right_track"));
        assert_eq!(warmed.frames_in_epoch, 2);

        // Same images, so the answer must not move.
        let mut worst = 0.0f32;
        for (a, b) in seeded.pois.iter().zip(&warmed.pois) {
            if !a.is_valid(plan.zncc_threshold) || !b.is_valid(plan.zncc_threshold) {
                continue;
            }
            worst = worst.max((a.deformation.u - b.deformation.u).abs());
            worst = worst.max((a.deformation.v - b.deformation.v).abs());
            worst = worst.max((a.deformation.w - b.deformation.w).abs());
        }
        println!("seed vs warm: worst {worst:.5} mm");
        assert!(
            worst < 0.02,
            "the temporal seed moved the answer by {worst} mm"
        );
    }

    /// A chain that has not drifted reports no drift.
    ///
    /// The probe's job is to be zero when there is nothing to find. Two frames
    /// of a rigid translation is the shortest run that has an accumulated answer
    /// at all, so it is the first case: the direct match and the chain must
    /// agree to well inside a pixel, or the probe is measuring its own seed.
    #[test]
    fn the_drift_probe_reports_nothing_on_a_short_chain() {
        let (first, second, specimen) = scene();
        let moved = specimen.translated([0.6f32, -0.4, -8.0]);
        let quad = frames_of(&first, &second, &specimen, &moved);
        let pois = lattice(&first, &specimen, 8.0);
        let mut plan = Dic2DSPlan::with_subset((16, 16), (16, 16))
            .with_parallax_from(&first, &second, 700.0)
            .unwrap();
        plan.drift_every = Some(1);
        let reference = StereoReference::measure(
            &quad.first_reference,
            &quad.second_reference,
            &first,
            &second,
            &pois,
            &plan,
        )
        .unwrap();
        let locations: Vec<Point2D> = pois.iter().map(|p| p.location).collect();
        let mut sequence = StereoSequence::new(reference, locations, 0);

        let report = sequence
            .track(
                &quad.first_target,
                &quad.second_target,
                &plan,
                TrackSeed::Previous,
            )
            .unwrap();
        let drift = report.drift.expect("a probe on frame 0");
        assert_eq!(drift.frame, 0);
        assert!(
            drift.points > pois.len() / 2,
            "only {} of {} points matched directly",
            drift.points,
            pois.len()
        );
        println!(
            "drift on a one-frame chain: median {:?}, rms {:.4} px, max {:.4} px",
            drift.median, drift.rms, drift.max
        );
        assert!(
            drift.median[0].abs() < 0.05 && drift.median[1].abs() < 0.05,
            "a chain one frame long has not drifted: median {:?}",
            drift.median
        );
        assert!(
            drift.rms < 0.1,
            "the probe disagrees with the chain by {:.4} px rms",
            drift.rms
        );
        assert_eq!(sequence.last_drift(), Some(drift));
    }

    /// The probe finds a drift when there is one.
    ///
    /// A measurement that cannot fail is not a measurement. The chain is told it
    /// has measured one displacement and is then shown an image of a *different*
    /// one; the probe must report exactly the difference between what the chain
    /// claims and what the image says. Both sides are measured independently, so
    /// the assertion is against a number the test did not have to guess.
    #[test]
    fn the_drift_probe_finds_an_injected_drift() {
        let (first, second, specimen) = scene();
        let plan = Dic2DSPlan::with_subset((16, 16), (16, 16))
            .with_parallax_from(&first, &second, 700.0)
            .unwrap();
        let pois = lattice(&first, &specimen, 8.0);
        let locations: Vec<Point2D> = pois.iter().map(|p| p.location).collect();

        // One run per state: the sequence for state 0 is kept, because that is
        // the chain that will be lied to.
        let mut median_left = |quad: &Quad, pois: &[Poi2D]| -> (f32, f32) {
            let reference = StereoReference::measure(
                &quad.first_reference,
                &quad.second_reference,
                &first,
                &second,
                pois,
                &plan,
            )
            .unwrap();
            let mut seq = StereoSequence::new(reference, locations.clone(), 0);
            let report = seq
                .track(
                    &quad.first_target,
                    &quad.second_target,
                    &plan,
                    TrackSeed::Previous,
                )
                .unwrap();
            let mut du: Vec<f32> = Vec::new();
            let mut dv: Vec<f32> = Vec::new();
            for p in report.pois.iter().filter(|p| p.is_valid(plan.zncc_threshold)) {
                du.push(p.result.t1_x - p.location.x);
                dv.push(p.result.t1_y - p.location.y);
            }
            du.sort_by(f32::total_cmp);
            dv.sort_by(f32::total_cmp);
            (du[du.len() / 2], dv[dv.len() / 2])
        };

        let state0 = frames_of(&first, &second, &specimen, &specimen.translated([0.6f32, -0.4, -8.0]));
        let state1 = frames_of(&first, &second, &specimen, &specimen.translated([1.9f32, 0.7, -14.0]));
        let d0 = median_left(&state0, &pois);
        let d1 = median_left(&state1, &pois);
        let expected = [d1.0 - d0.0, d1.1 - d0.1];
        assert!(
            expected[0].abs() > 0.5,
            "the two states are too close to distinguish: {expected:?}"
        );

        // A chain that believes state 0, shown state 1's image.
        let reference = StereoReference::measure(
            &state0.first_reference,
            &state0.second_reference,
            &first,
            &second,
            &pois,
            &plan,
        )
        .unwrap();
        let mut chain = StereoSequence::new(reference, locations.clone(), 0);
        chain
            .track(
                &state0.first_target,
                &state0.second_target,
                &plan,
                TrackSeed::Previous,
            )
            .unwrap();

        // A direct match with no seed at all, for comparison: if this finds
        // points and the probe does not, the seed is the problem.
        let mut fresh: Vec<Poi2D> = pois
            .iter()
            .map(|p| {
                let mut q = Poi2D::new(p.location.x, p.location.y);
                q.deformation.u = d1.0;
                q.deformation.v = d1.1;
                q
            })
            .collect();
        let mut stages = Vec::new();
        run_refinement(
            &state0.first_reference,
            &state1.first_target,
            &mut fresh,
            Refine {
                label: "probe-debug",
                kind: plan.refinement,
                subset_radius: plan.subset_radius,
                convergence: plan.convergence,
                max_iterations: plan.max_iterations,
                interpolant: plan.interpolant,
                subset_shape: hicorr_core::subset::SubsetShape::Rect,
                parallel: plan.parallel,
                reference_gradient: None,
            },
            plan.zncc_threshold,
            &mut stages,
        )
        .unwrap();
        let valid = fresh.iter().filter(|p| p.is_valid()).count();
        println!("debug: {valid}/{} valid from a correct seed", fresh.len());

        let drift = chain
            .probe_drift(&state1.first_target, &plan, 1)
            .expect("a probe");
        println!(
            "chain claims {d0:?}, image says {d1:?}; probe reports {:?} (rms {:.4})",
            drift.median, drift.rms
        );
        assert!(
            (drift.median[0] - expected[0]).abs() < 0.05,
            "probe reported {:?}, expected {expected:?}",
            drift.median
        );
    }

    /// The device search finds the same correspondences the CPU search does.
    ///
    /// This is the crate's one rule applied to the stereo front end: turning the
    /// accelerator on must not change the answer. The trials, the winner and the
    /// refinement are shared code; only the scoring moves, and it is scored with
    /// the same formula in the same order of magnitude of accumulation.
    #[cfg(feature = "gpu")]
    #[test]
    fn the_device_search_agrees_with_the_cpu_search() {
        if !hicorr_gpu::GpuDevice::is_available() {
            eprintln!("skipping: no device");
            return;
        }
        let (first, second, specimen) = scene();
        let quad = frames_of(&first, &second, &specimen, &specimen);
        let pois = lattice(&first, &specimen, 8.0);
        let plan = Dic2DSPlan::with_subset((16, 16), (16, 16))
            .with_parallax_from(&first, &second, 700.0)
            .unwrap();

        let mut cpu_plan = plan.clone();
        cpu_plan.device = false;
        let mut gpu_plan = plan.clone();
        gpu_plan.device = true;

        let cpu = StereoReference::measure(
            &quad.first_reference,
            &quad.second_reference,
            &first,
            &second,
            &pois,
            &cpu_plan,
        )
        .unwrap();
        let t0 = std::time::Instant::now();
        let gpu = StereoReference::measure(
            &quad.first_reference,
            &quad.second_reference,
            &first,
            &second,
            &pois,
            &gpu_plan,
        )
        .unwrap();
        let elapsed = t0.elapsed();
        println!("device reference match: {} points in {elapsed:?}", pois.len());

        let (a, b) = (cpu.matches(), gpu.matches());
        assert_eq!(a.len(), b.len());
        let mut worst = 0.0f32;
        let mut disagreed = 0usize;
        let mut validity_mismatch = 0usize;
        let mut worst_mismatch_band = 0.0f32;
        for (x, y) in a.iter().zip(b) {
            let valid = x[2].is_finite() && x[2] > 0.0;
            let valid_b = y[2].is_finite() && y[2] > 0.0;
            if valid != valid_b {
                validity_mismatch += 1;
                // How far from the decision boundary is the point that
                // disagreed? A mismatch at a ZNCC of 0.95 would be a solver
                // difference; one at 0.9001 is the threshold being a knife edge.
                let score = if valid { x[2] } else { y[2] };
                worst_mismatch_band = worst_mismatch_band.max((score - 0.9).abs());
            }
            if !valid {
                continue;
            }
            let d = ((x[0] - y[0]).powi(2) + (x[1] - y[1]).powi(2)).sqrt();
            if d > 0.05 {
                disagreed += 1;
            }
            worst = worst.max(d);
        }
        println!(
            "worst difference {worst:.4} px, {disagreed} points over 0.05 px; \
             {validity_mismatch} validity mismatches, furthest from the threshold {worst_mismatch_band:.4}"
        );
        assert!(
            worst < 0.25,
            "the two searches disagree by {worst} px ({disagreed} points over 0.05)"
        );
        assert!(
            disagreed * 20 < pois.len(),
            "{disagreed} of {} points disagreed",
            pois.len()
        );
        assert!(
            worst_mismatch_band < 0.02,
            "a point {worst_mismatch_band:.3} from the ZNCC threshold was classified \
             differently by the two engines, which is a solver difference rather than \
             a knife edge"
        );
    }

    /// Each camera must guess for itself on an epoch's first frame.
    ///
    /// The tempting shortcut is to copy camera 1's displacement onto camera 2:
    /// the two views see the same material point move, so their answers are
    /// *nearly* the same. Nearly is not enough. The difference between them is
    /// the change in disparity, which on a converging rig for an 8 mm
    /// out-of-plane move is a pixel or two, and a seed a pixel or two wrong is
    /// a seed IC-GN's basin cannot always absorb on a fine speckle.
    ///
    /// Measured on this fixture: the inherited seed lost six points to the
    /// iteration cap -- always the same six, reported as `-4.0` and therefore as
    /// unmeasured, which is honest but is six points of a 176-point lattice
    /// thrown away for a 0.4 ms saving. This test pins the count, and the
    /// stage table pins that camera 2 actually ran a guess rather than
    /// inheriting.
    #[test]
    fn each_camera_guesses_for_itself_on_an_epochs_first_frame() {
        let (first, second, specimen) = scene();
        let moved = specimen.translated([0.6f32, -0.4, -8.0]);
        let quad = frames_of(&first, &second, &specimen, &moved);
        let pois = lattice(&first, &specimen, 8.0);
        let plan = Dic2DSPlan::with_subset((16, 16), (16, 16))
            .with_parallax_from(&first, &second, 700.0)
            .unwrap();

        let (report, _) = measure_and_track(&quad, &first, &second, &pois, &plan);

        let guesses = report
            .stages
            .iter()
            .filter(|s| s.stage == "fftcc")
            .count();
        assert_eq!(
            guesses, 2,
            "both cameras have to guess: {:?}",
            report
                .stages
                .iter()
                .map(|s| s.stage)
                .collect::<Vec<_>>()
        );
        let valid = report
            .pois
            .iter()
            .filter(|p| p.is_valid(plan.zncc_threshold))
            .count();
        assert_eq!(
            valid,
            pois.len(),
            "a shared seed loses points to the iteration cap"
        );
    }

    /// A parallel rig: no convergence, so the disparity at the centre of the
    /// field has a closed form.
    ///
    /// [`scene`] converges camera 2 on the specimen, which puts the on-axis
    /// point at the principal point of *both* views and makes the parallax
    /// zero.  Zero is the one value a broken helper is most likely to return by
    /// accident, so the helper is tested against a rig whose answer is known
    /// and is not zero.
    fn parallel_rig(baseline: f32) -> (Calibration, Calibration) {
        let mut i = CameraIntrinsics::new();
        i.fx = 2400.0;
        i.fy = 2400.0;
        i.cx = 320.0;
        i.cy = 240.0;
        let mut first = Calibration::new(i, CameraExtrinsics::new()).unwrap();
        first.prepare(480, 640).unwrap();
        let pose = CameraExtrinsics::from_array([baseline, 0.0, 0.0, 0.0, 0.0, 0.0]);
        let mut second = Calibration::new(i, pose).unwrap();
        second.prepare(480, 640).unwrap();
        (first, second)
    }

    /// The parallax is the disparity of the working distance, and it has to
    /// scale with it.
    #[test]
    fn the_parallax_helper_is_the_disparity_of_the_working_distance() {
        let (first, second) = parallel_rig(70.0);

        // `f * B / Z` = 2400 * 70 / 700 = 240 px, positive because the
        // convention is `view2 - view1` and camera 2 sits at `t = (B, 0, 0)`:
        // with `p_cam = R p + t` the same world point lands *further right* in
        // its image, which is also the direction the epipolar search has to
        // walk from a view-1 point to reach its match.
        let (dx, dy) = parallax_at(&first, &second, 700.0).unwrap();
        assert!((dx - 240.0).abs() < 0.01, "dx = {dx}");
        assert!(dy.abs() < 1e-4, "dy = {dy}");

        // Halving the distance doubles it.  This is why the distance is an
        // argument and not a constant: a run set up for a different working
        // distance has a different disparity, and a parallax wrong by more than
        // the search radius finds nothing at all.
        let (near, _) = parallax_at(&first, &second, 350.0).unwrap();
        assert!((near - 480.0).abs() < 0.02, "at 350 mm: {near}");

        // A distance it cannot answer for is refused, not answered with zero.
        assert!(parallax_at(&first, &second, 0.0).is_err());
        assert!(parallax_at(&first, &second, -700.0).is_err());
        assert!(parallax_at(&first, &second, f32::NAN).is_err());
    }

    /// A POI that cannot be matched must not disturb the others.
    ///
    /// The failure this guards is the one a shared POI buffer invites: a stage
    /// that wrote a sentinel coordinate into a point it failed on would carry
    /// that sentinel into the next stage's seed and from there into every POI
    /// downstream.  The check is therefore not "the bad POI is invalid" -- that
    /// much is easy -- but "the good POIs come back with the answers they get
    /// without it".
    #[test]
    fn a_poi_that_cannot_be_matched_does_not_disturb_the_others() {
        let (first, second, specimen) = scene();
        let moved = specimen.translated([0.6f32, -0.4, -8.0]);
        let quad = frames_of(&first, &second, &specimen, &moved);

        let good: Vec<Poi2D> = grid_on(&first, &specimen, 12.0, 24.0)
            .unwrap()
            .into_iter()
            .map(|p| Poi2D::new(p.x, p.y))
            .collect();
        assert!(good.len() > 40, "only {} POIs", good.len());

        let plan = Dic2DSPlan::with_subset((16, 16), (16, 16))
            .with_parallax_from(&first, &second, 700.0)
            .unwrap();

        // (25, 240) clears the bounds check -- 25 - 16 = 9 >= 0 -- but the
        // specimen's left edge projects to x = 45, so its subset is the uniform
        // background and has no gradient to solve along.
        let bad = Poi2D::new(25.0, 240.0);
        let mut with_bad = good.clone();
        with_bad.insert(0, bad);

        let (alone, _) = measure_and_track(&quad, &first, &second, &good, &plan);
        let (mixed, _) = measure_and_track(&quad, &first, &second, &with_bad, &plan);

        assert!(
            !mixed.pois[0].is_valid(plan.zncc_threshold),
            "a subset of the uniform background reported valid"
        );
        let count = |r: &crate::stereo_sequence::StereoFrameReport| {
            r.pois
                .iter()
                .filter(|p| p.is_valid(plan.zncc_threshold))
                .count()
        };
        assert_eq!(
            count(&mixed),
            count(&alone),
            "the failing POI changed how many of the others were valid"
        );

        for (a, b) in alone.pois.iter().zip(mixed.pois[1..].iter()) {
            assert_eq!(
                (a.deformation.u, a.deformation.v, a.deformation.w),
                (b.deformation.u, b.deformation.v, b.deformation.w),
                "the failing POI moved the answer at ({}, {})",
                a.location.x,
                a.location.y
            );
        }
    }

    /// A plan that cannot work is refused before an image is touched, a target
    /// pair that does not match the reference is refused, and an empty POI list
    /// is not a failure.
    #[test]
    fn degenerate_inputs_are_refused_and_an_empty_list_is_not() {
        let (first, second, specimen) = scene();
        let quad = frames_of(&first, &second, &specimen, &specimen);
        let pois = vec![Poi2D::new(320.0, 240.0)];
        let base = || {
            Dic2DSPlan::with_subset((16, 16), (16, 16))
                .with_parallax_from(&first, &second, 700.0)
                .unwrap()
        };

        let reference = StereoReference::measure(
            &quad.first_reference,
            &quad.second_reference,
            &first,
            &second,
            &pois,
            &base(),
        )
        .unwrap();
        let mut sequence = StereoSequence::new(reference, vec![Point2D::new(320.0, 240.0)], 0);

        // A radius smaller than the step leaves the search with nothing to walk
        // along, and the message has to say which of the two is wrong. It is
        // caught by `track`'s validation, before either camera is correlated.
        let mut plan = base();
        plan.search = (2, 5);
        let e = sequence
            .track(
                &quad.first_target,
                &quad.second_target,
                &plan,
                TrackSeed::Previous,
            )
            .unwrap_err();
        assert!(format!("{e}").contains("radius"), "{e}");

        // A subset radius of zero has no subset to correlate.
        let mut plan = base();
        plan.stereo_subset_radius = (0, 16);
        assert!(sequence
            .track(
                &quad.first_target,
                &quad.second_target,
                &plan,
                TrackSeed::Previous,
            )
            .is_err());

        // A working distance of zero is not a rig.
        assert!(parallax_at(&first, &second, 0.0).is_err());

        // A target whose size disagrees with the reference is a wrong file
        // loaded, not a correlation that failed, and it is caught when the
        // frame is handed to the sequence rather than by a border read three
        // stages later that reports every POI as unconverged.
        let half = Arc::new(Image2D::new(320, 240));
        let e = sequence
            .track(&half, &quad.second_target, &base(), TrackSeed::Previous)
            .unwrap_err();
        assert!(format!("{e}").contains("size"), "{e}");

        // An empty POI list is a legitimate request with a legitimate answer.
        // The 2D pipeline made the same choice and the two must not differ.
        let empty = StereoReference::measure(
            &quad.first_reference,
            &quad.second_reference,
            &first,
            &second,
            &[],
            &base(),
        )
        .unwrap();
        let mut sequence = StereoSequence::new(empty, vec![], 0);
        let report = sequence
            .track(
                &quad.first_target,
                &quad.second_target,
                &base(),
                TrackSeed::Previous,
            )
            .unwrap();
        assert!(report.pois.is_empty());
        assert_eq!(report.reconstructed, 0);
        assert!(!report.stages.is_empty());
    }

    /// The strain stage's `neighbor_min` floor is four, not the three a 2D
    /// plane fit needs, and the plan has to say so rather than accept a number
    /// its own design matrix cannot use.
    ///
    /// `Strain::compute_2ds` fits `[1, dx, dy, dz]` against the reconstructed
    /// coordinates -- four columns -- and `lstsq_qr` returns `None` when the row
    /// count is below the column count.  A `neighbor_min` of three therefore
    /// used to pass validation and then have every three-neighbour POI dropped
    /// by the fit itself, which surfaces only as a fitted count below the point
    /// count, with nothing anywhere to say why.  The volumetric path already
    /// required four; this is the same floor for the same reason.
    #[test]
    fn a_strain_fit_needs_four_neighbours_not_three() {
        let (first, second, _) = scene();
        let base = || {
            Dic2DSPlan::with_subset((16, 16), (16, 16))
                .with_parallax_from(&first, &second, 700.0)
                .unwrap()
        };

        let err = base()
            .with_strain(40.0, 3)
            .validate()
            .expect_err("three neighbours cannot solve a four-column fit");
        assert!(format!("{err}").contains("neighbor_min"), "{err}");

        assert!(base().with_strain(40.0, 4).validate().is_ok());

        // And the radius is still a radius, finite and positive.
        assert!(base().with_strain(0.0, 5).validate().is_err());
        assert!(base().with_strain(f32::NAN, 5).validate().is_err());
    }

    /// A specimen stretched by a known amount has to come back with that
    /// strain, component by component.
    ///
    /// The companion of the rigid-translation acceptance test, and the reason it
    /// exists is that a rigid translation has *no* strain: a fit that ran and
    /// correctly found zero is indistinguishable from one that never ran at all.
    /// This fixture has a non-zero answer, and each way of getting it wrong
    /// points somewhere specific.  `exx` and `eyy` swapped is the two surface
    /// axes taken in the wrong order; both scaled by `Z / f` -- 700 / 2400 for
    /// this rig -- is the fit running in image coordinates instead of on the
    /// reconstructed surface, which is the whole reason `compute_2ds` indexes
    /// neighbours by image position but fits against `ref_coor`.
    #[test]
    fn a_stretched_specimen_is_measured_as_the_strain_it_was_given() {
        let (first, second, specimen) = scene();
        // An extension on one surface axis and a contraction on the other, of
        // different magnitudes, so a swap and a sign error are both visible.
        let (along_s, along_t) = (0.010f32, -0.006f32);
        let deformed = specimen.stretched(along_s, along_t);
        let quad = frames_of(&first, &second, &specimen, &deformed);

        let pois = lattice(&first, &specimen, 8.0);
        assert!(pois.len() > 100, "only {} POIs", pois.len());

        // --- the fixture's own truth, measured rather than assumed ----------
        //
        // The deformation is exactly linear, so its displacement gradient is a
        // *finite* difference: no limit, no interpolation, and nothing from the
        // software under test.  What this establishes is which world components
        // `along_s` and `along_t` become.  That is `frame`'s choice and not this
        // test's, and a test that assumed it would one day fail for the wrong
        // reason -- which is exactly the class of mistake `Specimen::stretched`
        // documents.
        let h = 1.0f32;
        let (s0, t0) = (10.0f32, 10.0f32);
        let displacement = |s: f32, t: f32| deformed.point(s, t) - specimen.point(s, t);
        let step = |ds: f32, dt: f32| {
            let d = displacement(s0 + ds, t0 + dt) - displacement(s0, t0);
            [d.x / h, d.y / h, d.z / h]
        };
        let gs = step(h, 0.0);
        let gt = step(0.0, h);

        // For this fixture's normal of `(0, 0, -1)` the `s` axis is world `+Y`
        // and the `t` axis is world `+X`, so the two non-zero world components
        // are `eyy = along_s` and `exx = along_t`.
        assert!(
            (gs[1] - along_s).abs() < 1e-5 && gs[0].abs() < 1e-5 && gs[2].abs() < 1e-5,
            "the s axis is not world Y: {gs:?}"
        );
        assert!(
            (gt[0] - along_t).abs() < 1e-5 && gt[1].abs() < 1e-5 && gt[2].abs() < 1e-5,
            "the t axis is not world X: {gt:?}"
        );

        // --- the pipeline's answer ------------------------------------------
        let plan = Dic2DSPlan::with_subset((16, 16), (16, 16))
            .with_parallax_from(&first, &second, 700.0)
            .unwrap()
            .with_strain(30.0, 5);
        let (report, _) = measure_and_track(&quad, &first, &second, &pois, &plan);

        // The count is what proves the stage ran and answered.  Without it the
        // strain assertions below would pass on a field nothing ever fitted,
        // because the correct answer here is small and a skipped POI reads zero.
        let stage = report
            .stages
            .iter()
            .find(|s| s.stage == "strain")
            .expect("the strain stage ran");
        assert!(
            stage.valid > 100,
            "the fit answered for only {} of {} POIs",
            stage.valid,
            stage.pois
        );

        // The truth is a *constant* field, so the statistic is the median and
        // not the mean.  A POI the fit skipped keeps a zero, and zero is the
        // right answer for four of the six components -- so a mean would read a
        // handful of unanswered POIs at the grid's edge as a real gradient.
        // Taken over the POIs that passed the ZNCC test, so that "the fit
        // answered for most of them" is what the median rests on.
        let fitted: Vec<&StereoPoi> = report
            .pois
            .iter()
            .filter(|p| p.is_valid(plan.zncc_threshold))
            .collect();
        assert!(fitted.len() > 100, "only {} valid POIs", fitted.len());

        let median = |f: fn(&StereoPoi) -> f32| {
            let mut v: Vec<f32> = fitted.iter().map(|p| f(p)).collect();
            v.sort_by(f32::total_cmp);
            v[v.len() / 2]
        };

        // The in-plane components, against the truth.
        //
        // The bound comes from a measurement and is set against the failure
        // modes rather than against the noise.  Measured on this fixture: exx
        // -6.000e-3 against a truth of -6.000e-3 -- exact to the precision
        // printed -- eyy 1.002e-2 against 1.000e-2, and exy -4.5e-8 against 0.
        // So the fit's own error here is 2e-5, and 2e-4 is ten times that and
        // still twenty times below the smallest structural error there is: the
        // `Z / f` scale slip of 4.2e-3 that a fit running in image coordinates
        // instead of on the reconstructed surface would produce.
        for (name, got, want) in [
            ("exx", median(|p| p.strain.exx), along_t),
            ("eyy", median(|p| p.strain.eyy), along_s),
        ] {
            assert!(
                (got - want).abs() < 2e-4,
                "{name} came back {got}, expected {want}"
            );
        }
        // The shear is the third in-plane component and this deformation has
        // none -- and unlike the three below, a zero here *is* measurable.
        let exy = median(|p| p.strain.exy);
        assert!(exy.abs() < 2e-4, "exy came back {exy}, expected 0");

        // `ezz`, `eyz` and `ezx` are deliberately not asserted, and the reason is
        // worth more than the assertion would be.
        //
        // Every one of the three differentiates with respect to `z`, so the fit
        // divides by the spread of `ref_coor.z` within a neighbourhood -- and a
        // flat specimen has no such spread.  The depth of a reconstructed point
        // is uncertain by `Z^2 / (f * B)` per pixel of disparity error, which for
        // this rig is 2.9 mm per pixel; a few hundredths of a pixel of
        // reconstruction error therefore leaves a `z` spread of a few hundredths
        // of a millimetre of *noise* across a 30 mm neighbourhood.  The fit then
        // divides one noise by another and returns of order one: measured here,
        // `ezz` comes back at -0.52 against a truth of 0.  That is the pipeline
        // doing the right arithmetic on a fixture that cannot support those
        // three components.  A test that asserted them would be asserting a
        // property of the fixture, not of the code; a curved or thick specimen
        // is what would test them, and that is a fixture this workspace does not
        // have.
    }

    /// A stereo POI has to fit **both** subsets, so the margin is the larger.
    ///
    /// The property that would be wrong if this delegated to a `Dic2DPlan` built
    /// from the temporal radius. The two radii are equal by default, which is
    /// exactly why the mistake would survive every other test: it only shows on
    /// a project that sets them differently, and the failure there is a POI near
    /// the frame edge whose across-camera subset reads outside the image.
    #[test]
    fn the_stereo_margin_takes_the_larger_of_the_two_subsets() {
        let mut plan = Dic2DSPlan::with_subset((16, 16), (40, 24));
        let (mx, my) = plan.edge_margin(0.0);
        let border = hicorr_core::interp::DEFAULT_BORDER as i32;

        assert_eq!(mx, 40 + border, "the temporal radius won");
        assert_eq!(my, 24 + border, "the temporal radius won");

        // And the temporal radius alone would have given a smaller inset, so
        // this is testing the choice rather than arithmetic that agrees either
        // way.
        plan.subset_radius = (48, 48);
        let (mx, my) = plan.edge_margin(0.0);
        assert_eq!(mx, 48 + border, "the stereo radius won when it was larger");
        assert_eq!(my, 48 + border);
    }

    /// A frame too small for both subsets has no lattice at all.
    #[test]
    fn a_stereo_grid_needs_room_for_both_subsets() {
        let plan = Dic2DSPlan::with_subset((16, 16), (64, 64));
        // The inset `auto_grid_bounds` uses, taken from the plan rather than
        // re-derived here: the point of this test is the boundary, not the
        // arithmetic, and the arithmetic has its own test above.
        let (margin, _) = plan.edge_margin(64.0);
        let needed = (2 * margin + 1) as usize;

        assert!(
            plan.auto_grid_bounds((needed, needed)).is_some(),
            "a frame exactly large enough was refused"
        );
        assert!(
            plan.auto_grid_bounds((needed - 1, needed)).is_none(),
            "a frame one pixel too small was accepted"
        );
    }
}
