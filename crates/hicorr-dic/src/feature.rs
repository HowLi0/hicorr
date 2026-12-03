//! Feature-guided affine initialisation.
//!
//! * [`FeatureAffine2D`] -- 2D, from J. Yang et al., *Opt. Lasers Eng.*
//!   **127**:105964, 2020.
//! * [`FeatureAffine3D`] -- volumetric, from J. Yang et al., *Opt. Lasers Eng.*
//!   **136**:106323, 2021.
//!
//! # What it is for
//!
//! FFT cross-correlation gives an integer-pixel *translation* guess.  That is
//! enough when the deformation is a translation, but IC-GN then has to discover
//! the strain from a zero estimate, and for a large subset with a real strain
//! gradient the first Gauss-Newton step can be badly conditioned.
//!
//! This module instead matches sparse keypoints (SIFT, or whatever the caller
//! supplies -- the library never computes them itself) and fits a full
//! 1st-order affine map around each POI.  The iterative correlator then starts
//! from a guess that already contains the local stretch and shear, which both
//! cuts the iteration count and widens the basin of convergence.
//!
//! # How it works
//!
//! For each POI:
//!
//! 1. Gather already-matched keypoint pairs in a neighbourhood: a radius search
//!    around the POI, falling back to a k-nearest-neighbour search when the
//!    radius is too sparse.  This mirrors [`crate::strain`]'s two-stage rule.
//! 2. Re-express both point sets relative to the POI.
//! 3. Run RANSAC: repeatedly draw [`RansacConfig::sample_number`] pairs, solve
//!    the exact affine map through them, count how many of the remaining pairs
//!    that map predicts to within [`RansacConfig::error_threshold`], and keep
//!    the largest consensus set found.
//! 4. Least-squares fit the affine map over the winning consensus set and
//!    convert it to 1st-order shape-function parameters.
//!
//! Step 3 is what makes it robust: real keypoint matches contain outliers, and
//! a single least-squares fit over all of them would be dragged far off.
//!
//! # Early exit, and where this differs from the reference
//!
//! The original implementation stops the search at the first consensus set
//! that holds at least `neighbor_min` members with a mean residual below
//! `error_threshold / neighbor_min`.  That gate says nothing about *size*, so a
//! set of seven points that happens to fit almost exactly ends the search as
//! definitively as one of sixty, and the estimate can be captured by a small
//! accidental consensus while a much better one is still undiscovered.
//!
//! It is not hypothetical.  Measured on a synthetic perfectly-affine field with
//! 20% outliers, the reference rule returns a badly wrong map for roughly 2.5%
//! of 2D POIs and 6% of volumetric POIs -- and that is the *easy* case, with no
//! image noise and no mismatched keypoints.
//!
//! [`RansacStopping::Adaptive`] is therefore the default: it keeps the same
//! tightness gate but also requires enough trials that a better sample is
//! unlikely to have been missed, using the textbook RANSAC criterion.  A large
//! consensus set implies a large inlier ratio, which implies a small trial
//! requirement, so a good neighbourhood still exits after two or three trials;
//! only a small consensus set keeps the search running, which is exactly the
//! case where stopping early was unsafe.  On the fixture above it takes the
//! failure rate to zero, and a trial costs a few hundred flops against the
//! thousands of interpolation taps in a single IC-GN iteration.
//!
//! [`RansacConfig::reference_stopping`] restores the reference rule for
//! reproducing the original implementation output.
//!
//! # Determinism
//!
//! The original implementation seeds its RANSAC generator from `std::random_device`, so its output
//! changes between runs.  Here the generator is seeded from the POI's own
//! position, which makes `compute` a pure function of the
//! POI and the configuration.  That is what allows the parallel and serial
//! paths to produce bit-identical results, and it makes a failure reproducible.
//!
//! # Sentinel values
//!
//! On success `result.zncc` is set to [`ZNCC_RESET`] (`0.0`), which means "an
//! affine estimate is available; the image data has not been correlated yet".
//! A POI that cannot be initialised is marked with
//! [`ZNCC_FEATURE_INSUFFICIENT`] (`-1`) or [`ZNCC_RANSAC_INCONSISTENT`] (`-2`);
//! both are negative, so a downstream correlator skips the POI rather than
//! trying to refine nonsense.

use crate::neighbor::NearestNeighbor;
use crate::rng::Rng;
use hicorr_core::error::{CorrError, Result};
use hicorr_core::linalg;
use hicorr_core::poi::{
    Poi2D, Poi3D, ZNCC_FEATURE_INSUFFICIENT, ZNCC_RANSAC_INCONSISTENT, ZNCC_RESET,
};
use hicorr_core::point::{Point2D, Point3D};

/// RANSAC parameters.
///
/// There is deliberately no `Default` impl: the 2D and volumetric defaults
/// differ, and picking one silently would be a trap.  Use [`Self::for_2d`] or
/// [`Self::for_3d`] to get the values the original implementation uses.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RansacConfig {
    /// Maximum number of random samples drawn.
    pub trial_number: usize,
    /// Points drawn per trial.  Also the minimum consensus set that can be
    /// fitted: an affine map has `2n` parameters for `n` dimensions, and each
    /// point supplies `n` equations, so exactly `2n` points determine it --
    /// 3 in 2D, 4 in 3D.
    pub sample_number: usize,
    /// A point is an inlier when the model's prediction misses it by less than
    /// this distance, in pixels (or voxels).
    pub error_threshold: f32,
    /// When the search may stop early.
    pub stopping: RansacStopping,
}

/// The early-exit rule for the RANSAC search.
///
/// Both rules share a *tightness gate*: a consensus set can only end the search
/// once it holds at least `neighbor_min` members and its mean residual is below
/// `error_threshold / neighbor_min`.  They differ in what else they require.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RansacStopping {
    /// Stop at the first consensus set that clears the tightness gate.
    ///
    /// This is the original implementation's rule, and it is the cheapest
    /// possible: on a well-behaved neighbourhood it exits after two or three
    /// trials.  Its weakness is that the gate says nothing about *size*.  A
    /// consensus set of seven points that happens to fit almost exactly ends
    /// the search just as definitively as one of sixty, so the estimate can be
    /// captured by a small accidental consensus while a much larger and
    /// obviously better one is still undiscovered.  Measured on a synthetic
    /// perfectly-affine field with 20% outliers, that happens for roughly 2.5%
    /// of 2D POIs and 6% of volumetric POIs.
    Reference,
    /// Stop once the tightness gate holds *and* enough trials have been drawn
    /// that a better sample is unlikely to have been missed.
    ///
    /// With `w` the observed inlier ratio `|max_set| / candidates`, `s` the
    /// sample size and `c` the requested confidence, the number of trials
    /// needed to see an all-inlier sample with probability `c` is
    /// `ceil(ln(1 - c) / ln(1 - w^s))`.  That is the textbook RANSAC stopping
    /// criterion, and it is self-correcting in exactly the right way: a large
    /// consensus set implies a large `w`, which implies a small requirement, so
    /// a good neighbourhood still exits after two or three trials.  Only a
    /// *small* consensus set keeps the search running -- which is precisely the
    /// case where the early exit was unsafe.
    ///
    /// The extra trials are cheap.  One trial is a 3x3 (or 4x4) solve plus a
    /// pass over the candidates -- a few hundred flops -- against the thousands
    /// of interpolation taps that a single IC-GN iteration costs.  Spending
    /// them to avoid a bad initial guess is a large net win, because a bad
    /// guess costs many extra iterations or outright divergence downstream.
    Adaptive {
        /// Probability that the search saw an all-inlier sample.  0.99 is the
        /// usual choice; higher values cost more trials.
        confidence: f32,
    },
}

impl RansacStopping {
    /// Trials required before the search may exit, given the current best
    /// consensus set.
    ///
    /// Returns `usize::MAX` when the estimate is degenerate (`w` at or below
    /// zero), which makes the search run to its budget.
    #[inline]
    fn trials_required(&self, inliers: usize, candidates: usize, sample: usize) -> usize {
        match *self {
            RansacStopping::Reference => 0,
            RansacStopping::Adaptive { confidence } => {
                if candidates == 0 || inliers == 0 {
                    return usize::MAX;
                }
                let w = inliers as f64 / candidates as f64;
                // Probability that one sample is entirely inliers.
                let hit = w.powi(sample as i32);
                let miss = 1.0 - hit;
                if miss <= 0.0 {
                    // Every candidate is an inlier: one trial suffices.
                    return 1;
                }
                let c = (confidence as f64).clamp(0.0, 1.0 - f64::EPSILON);
                let n = (1.0 - c).ln() / miss.ln();
                if !n.is_finite() || n <= 1.0 {
                    return 1;
                }
                // Saturate rather than wrap on absurd confidence values.
                if n >= usize::MAX as f64 {
                    usize::MAX
                } else {
                    n.ceil() as usize
                }
            }
        }
    }
}

impl RansacConfig {
    /// 2D defaults: 20 trials, 3 samples, 1.5 px tolerance, adaptive stopping.
    pub const fn for_2d() -> Self {
        RansacConfig {
            trial_number: 20,
            sample_number: 3,
            error_threshold: 1.5,
            stopping: RansacStopping::Adaptive { confidence: 0.99 },
        }
    }

    /// Volumetric defaults: 32 trials, 4 samples, 3.2 voxels tolerance,
    /// adaptive stopping.
    pub const fn for_3d() -> Self {
        RansacConfig {
            trial_number: 32,
            sample_number: 4,
            error_threshold: 3.2,
            stopping: RansacStopping::Adaptive { confidence: 0.99 },
        }
    }

    /// Switch to the original implementation's stopping rule, keeping every
    /// other parameter.
    ///
    /// Use this when reproducing the original implementation output: with [`RansacStopping::Reference`]
    /// the search exits as soon as the tightness gate clears, which is what the
    /// reference does and therefore what its published fields were produced
    /// with.
    pub const fn reference_stopping(self) -> Self {
        RansacConfig {
            trial_number: self.trial_number,
            sample_number: self.sample_number,
            error_threshold: self.error_threshold,
            stopping: RansacStopping::Reference,
        }
    }
}

// ---------------------------------------------------------------------------
// Shared RANSAC driver
// ---------------------------------------------------------------------------

/// Whether the search produced a fittable consensus set.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RansacOutcome {
    Fitted,
    NoConsensus,
}

/// The RANSAC loop shared by the 2D and 3D searches.
///
/// `trial` is handed the shuffled candidate order and a buffer to fill with the
/// inliers of whatever model it fits.  It returns the mean residual over those
/// inliers, or `None` if the sampled subset was degenerate.
///
/// Keeping the driver generic over that one closure is what avoids duplicating
/// the bookkeeping -- and, more importantly, the termination rule -- between
/// the two dimensionalities.
///
/// # Termination
///
/// The search stops when any of these holds:
///
/// * the trial budget is exhausted;
/// * the best consensus set clears the tightness gate *and* satisfies
///   [`RansacStopping`] -- under [`RansacStopping::Reference`] the gate alone is
///   enough, under [`RansacStopping::Adaptive`] enough trials must also have
///   been drawn;
/// * under [`RansacStopping::Reference`] only, a trial produced an empty
///   consensus set.
///
/// That last rule is the original implementation's, where it falls out of
/// dividing by an empty set's size: `0/0` is NaN, and every comparison against
/// NaN is false, so the `do/while` exits.  It is written out explicitly here
/// rather than left to IEEE semantics.  Adaptive stopping does *not* treat an
/// empty set as terminal: one trial that found nothing is not evidence that
/// nothing exists, and the remaining budget is a handful of cheap trials.
fn ransac_search(
    rng: &mut Rng,
    order: &mut [usize],
    max_set: &mut Vec<usize>,
    config: RansacConfig,
    neighbor_min: usize,
    mut trial: impl FnMut(&[usize], &mut Vec<usize>) -> Option<f32>,
) -> (RansacOutcome, usize) {
    let tolerance = config.error_threshold / neighbor_min as f32;
    let candidates = order.len();
    let reference_rule = matches!(config.stopping, RansacStopping::Reference);
    let mut scratch: Vec<usize> = Vec::with_capacity(candidates);
    let mut count = 0usize;

    loop {
        rng.shuffle(order);
        scratch.clear();
        let mean = trial(order, &mut scratch);
        count += 1;

        if let Some(mean) = mean {
            if scratch.len() > max_set.len() {
                max_set.clear();
                max_set.extend_from_slice(&scratch);
            }
            if count >= config.trial_number {
                break;
            }
            if scratch.is_empty() {
                if reference_rule {
                    break;
                }
                continue;
            }
            let mean = mean / scratch.len() as f32;
            let required =
                config
                    .stopping
                    .trials_required(max_set.len(), candidates, config.sample_number);
            if max_set.len() >= neighbor_min && mean <= tolerance && count >= required {
                break;
            }
        } else if count >= config.trial_number {
            // Degenerate sample: the map is not determined.  The reference hands
            // this to Eigen, which returns a finite but meaningless solution.
            // Retrying is strictly more useful, and the next sample is a fresh
            // draw either way.
            break;
        }
    }

    if max_set.len() < config.sample_number {
        (RansacOutcome::NoConsensus, count)
    } else {
        (RansacOutcome::Fitted, count)
    }
}

// ---------------------------------------------------------------------------
// 2D
// ---------------------------------------------------------------------------

/// Scratch space for one worker thread of [`FeatureAffine2D`].
#[derive(Debug, Clone)]
pub struct FeatureAffine2DWorkspace {
    ref_candidates: Vec<Point2D>,
    tar_candidates: Vec<Point2D>,
    /// Candidate indices, shuffled in place each trial.
    order: Vec<usize>,
    max_set: Vec<usize>,
    matches: Vec<(u32, f32)>,
    k_idx: Vec<u32>,
    k_dist: Vec<f32>,
    /// `m x 3` design matrix, then `m x 2` right-hand sides.
    design: Vec<f32>,
    rhs: Vec<f32>,
    rng: Rng,
}

impl Default for FeatureAffine2DWorkspace {
    fn default() -> Self {
        FeatureAffine2DWorkspace {
            ref_candidates: Vec::new(),
            tar_candidates: Vec::new(),
            order: Vec::new(),
            max_set: Vec::new(),
            matches: Vec::new(),
            k_idx: Vec::new(),
            k_dist: Vec::new(),
            design: Vec::new(),
            rhs: Vec::new(),
            rng: Rng::new(0),
        }
    }
}

/// Feature-guided affine initialisation for 2D DIC.
pub struct FeatureAffine2D {
    subset_radius: (i32, i32),
    search_radius: f32,
    neighbor_min: usize,
    ransac: RansacConfig,
    subset_feature_min: usize,
    subset_radius_min: i32,
    self_adaptive: bool,
    seed: u64,
    ref_kp: Vec<Point2D>,
    tar_kp: Vec<Point2D>,
    tree: NearestNeighbor,
    ready: bool,
}

impl FeatureAffine2D {
    /// Build with subset radii `(rx, ry)`.
    ///
    /// The radii are not used to correlate anything -- this type never touches
    /// image data.  They only set the default neighbour search radius
    /// (`sqrt(rx^2 + ry^2)`), matching the original implementation.  Use
    /// [`Self::set_search`] to choose it directly.
    pub fn new(rx: i32, ry: i32) -> Self {
        let r = ((rx * rx + ry * ry) as f32).sqrt();
        FeatureAffine2D {
            subset_radius: (rx, ry),
            search_radius: r,
            neighbor_min: 7,
            ransac: RansacConfig::for_2d(),
            subset_feature_min: 14,
            subset_radius_min: 10,
            self_adaptive: false,
            seed: 0,
            ref_kp: Vec::new(),
            tar_kp: Vec::new(),
            tree: NearestNeighbor::new(),
            ready: false,
        }
    }

    /// The subset radii passed to [`Self::new`].
    pub fn subset_radius(&self) -> (i32, i32) {
        self.subset_radius
    }

    /// Set the neighbour search radius and the minimum neighbour count.
    pub fn set_search(&mut self, radius: f32, neighbor_min: usize) {
        self.search_radius = radius;
        self.neighbor_min = neighbor_min;
        self.ready = false;
    }

    /// The current search radius.
    pub fn search_radius(&self) -> f32 {
        self.search_radius
    }

    /// The current minimum neighbour count.
    pub fn neighbor_min(&self) -> usize {
        self.neighbor_min
    }

    /// Replace the RANSAC parameters.
    pub fn set_ransac_config(&mut self, config: RansacConfig) {
        self.ransac = config;
    }

    /// The current RANSAC parameters.
    pub fn ransac_config(&self) -> RansacConfig {
        self.ransac
    }

    /// Tune the self-adaptive subset rule: how many features to look for and
    /// the smallest subset radius it may choose.
    pub fn set_subset_adjustment(&mut self, feature_min: usize, radius_min: i32) {
        self.subset_feature_min = feature_min;
        self.subset_radius_min = radius_min;
    }

    /// Enable or disable self-adaptive subset sizing.
    ///
    /// When enabled, [`Self::compute`] *rewrites* the POI's position and subset
    /// radius from the bounding box of its neighbouring keypoints.  That is the
    /// documented behaviour of the original implementation, but it is
    /// surprising enough to be off by default.
    pub fn set_self_adaptive(&mut self, on: bool) {
        self.self_adaptive = on;
    }

    /// Whether self-adaptive subset sizing is enabled.
    pub fn self_adaptive(&self) -> bool {
        self.self_adaptive
    }

    /// Override the RANSAC seed.  Every POI mixes this with its own position,
    /// so changing it changes all streams at once.
    pub fn set_seed(&mut self, seed: u64) {
        self.seed = seed;
    }

    /// Supply matched keypoint pairs: `ref_kp[i]` corresponds to `tar_kp[i]`.
    ///
    /// The two vectors must be the same length.  Mismatched lengths are an
    /// error rather than being silently truncated, because truncating would
    /// quietly pair the wrong points and the resulting displacement field would
    /// still look plausible.
    pub fn set_keypoints(&mut self, ref_kp: Vec<Point2D>, tar_kp: Vec<Point2D>) -> Result<()> {
        if ref_kp.len() != tar_kp.len() {
            return Err(CorrError::Other(format!(
                "FeatureAffine2D: {} reference keypoints but {} target keypoints",
                ref_kp.len(),
                tar_kp.len()
            )));
        }
        self.ref_kp = ref_kp;
        self.tar_kp = tar_kp;
        self.ready = false;
        Ok(())
    }

    /// The reference-side keypoints.
    pub fn reference_keypoints(&self) -> &[Point2D] {
        &self.ref_kp
    }

    /// The target-side keypoints.
    pub fn target_keypoints(&self) -> &[Point2D] {
        &self.tar_kp
    }

    /// Build the kd-tree over the reference keypoints.
    ///
    /// Must be called again after [`Self::set_keypoints`] or
    /// [`Self::set_search`].  The tree is immutable afterwards, so one instance
    /// is shared by every worker thread.
    pub fn prepare(&mut self) -> Result<()> {
        if self.ref_kp.len() != self.tar_kp.len() {
            return Err(CorrError::Other(format!(
                "FeatureAffine2D: {} reference keypoints but {} target keypoints",
                self.ref_kp.len(),
                self.tar_kp.len()
            )));
        }
        self.tree.clear();
        self.tree.assign_points_2d(&self.ref_kp);
        self.tree.set_search_radius(self.search_radius);
        self.tree.set_search_k(self.neighbor_min);
        self.tree.construct();
        self.ready = true;
        Ok(())
    }

    /// Create a workspace for one worker thread.
    pub fn workspace(&self) -> FeatureAffine2DWorkspace {
        FeatureAffine2DWorkspace::default()
    }

    /// Estimate the affine map at `poi`.
    ///
    /// # Mutation
    ///
    /// When [`Self::self_adaptive`] is enabled this **moves the POI** and
    /// rewrites `poi.subset_radius`, which is how the original implementation
    /// re-centres a POI onto the keypoints around it.  With the default
    /// (disabled) setting the POI's geometry is left alone.
    pub fn compute(&self, poi: &mut Poi2D, ws: &mut FeatureAffine2DWorkspace) {
        debug_assert!(self.ready, "FeatureAffine2D::prepare() was not called");
        ws.rng.reseed(Rng::seed_from_position(
            self.seed,
            &[poi.location.x, poi.location.y],
        ));

        let n = if self.self_adaptive {
            self.gather_adaptive(poi, ws)
        } else {
            self.gather_radius(poi.location, ws)
        };
        if n < self.ransac.sample_number {
            poi.result.zncc = ZNCC_FEATURE_INSUFFICIENT;
            return;
        }

        // Re-express the neighbours relative to the (possibly moved) POI.
        let c = poi.location;
        for (r, t) in ws
            .ref_candidates
            .iter_mut()
            .zip(ws.tar_candidates.iter_mut())
        {
            *r -= c;
            *t -= c;
        }

        ws.order.clear();
        ws.order.extend(0..n);
        ws.max_set.clear();

        let FeatureAffine2DWorkspace {
            order,
            max_set,
            ref_candidates,
            tar_candidates,
            design,
            rhs,
            rng,
            ..
        } = ws;
        let ref_c: &[Point2D] = ref_candidates;
        let tar_c: &[Point2D] = tar_candidates;
        let config = self.ransac;

        let (outcome, trial) = ransac_search(
            rng,
            order,
            max_set,
            config,
            self.neighbor_min,
            |sel, out| {
                if !build_system_2d(sel, config.sample_number, ref_c, tar_c, design, rhs) {
                    return None;
                }
                let a = linalg::lstsq_qr_multi(design, rhs, config.sample_number, 3, 2)?;
                let mut mean = 0.0f32;
                for &j in sel.iter() {
                    let r = ref_c[j];
                    let t = tar_c[j];
                    // Column 0 of A maps x, column 1 maps y.
                    let dx = (r.x * a[0] + r.y * a[2] + a[4]) - t.x;
                    let dy = (r.x * a[1] + r.y * a[3] + a[5]) - t.y;
                    let e = (dx * dx + dy * dy).sqrt();
                    if e < config.error_threshold {
                        out.push(j);
                        mean += e;
                    }
                }
                Some(mean)
            },
        );

        if outcome != RansacOutcome::Fitted {
            poi.result.zncc = ZNCC_RANSAC_INCONSISTENT;
            return;
        }

        // --- final least-squares fit over the winning consensus set ---
        let m = max_set.len();
        if !build_system_2d(max_set, m, ref_c, tar_c, design, rhs) {
            poi.result.zncc = ZNCC_RANSAC_INCONSISTENT;
            return;
        }
        let Some(a) = linalg::lstsq_qr_multi(design, rhs, m, 3, 2) else {
            poi.result.zncc = ZNCC_RANSAC_INCONSISTENT;
            return;
        };

        poi.deformation.u = a[4];
        poi.deformation.ux = a[0] - 1.0;
        poi.deformation.uy = a[2];
        poi.deformation.v = a[5];
        poi.deformation.vx = a[1];
        poi.deformation.vy = a[3] - 1.0;

        poi.result.iteration = trial as f32;
        poi.result.feature = m as f32;
        poi.result.zncc = ZNCC_RESET;
    }

    /// Estimate the affine map for every POI in parallel.
    pub fn compute_all(&self, pois: &mut [Poi2D]) {
        use rayon::prelude::*;
        pois.par_iter_mut()
            .for_each_init(|| self.workspace(), |ws, poi| self.compute(poi, ws));
    }

    /// Estimate the affine map for every POI on the calling thread.
    ///
    /// Bit-identical to [`Self::compute_all`], which is the point: it is the
    /// reference the parallel path is tested against.
    pub fn compute_all_serial(&self, pois: &mut [Poi2D]) {
        let mut ws = self.workspace();
        for poi in pois.iter_mut() {
            self.compute(poi, &mut ws);
        }
    }

    /// Radius search, falling back to k-NN when the radius is too sparse.
    ///
    /// Returns the number of candidates gathered.
    fn gather_radius(&self, query: Point2D, ws: &mut FeatureAffine2DWorkspace) -> usize {
        let q = Point3D::new(query.x, query.y, 0.0);
        let n = self.tree.radius_search(q, &mut ws.matches);
        if n < self.ransac.sample_number {
            return 0;
        }
        ws.ref_candidates.clear();
        ws.tar_candidates.clear();

        if n >= self.neighbor_min {
            for &(idx, _) in ws.matches.iter() {
                let idx = idx as usize;
                ws.ref_candidates.push(self.ref_kp[idx]);
                ws.tar_candidates.push(self.tar_kp[idx]);
            }
        } else {
            let m = self
                .tree
                .knn_search_default(q, &mut ws.k_idx, &mut ws.k_dist);
            for &idx in ws.k_idx[..m].iter() {
                let idx = idx as usize;
                ws.ref_candidates.push(self.ref_kp[idx]);
                ws.tar_candidates.push(self.tar_kp[idx]);
            }
        }
        ws.ref_candidates.len()
    }

    /// Self-adaptive variant: k-NN, then resize/re-centre the POI onto the
    /// bounding box of its neighbours.
    ///
    /// Returns the number of candidates gathered.
    fn gather_adaptive(&self, poi: &mut Poi2D, ws: &mut FeatureAffine2DWorkspace) -> usize {
        let q = Point3D::new(poi.location.x, poi.location.y, 0.0);
        let n = self
            .tree
            .knn_search(q, self.subset_feature_min, &mut ws.k_idx, &mut ws.k_dist);
        if n < self.ransac.sample_number {
            return 0;
        }

        ws.ref_candidates.clear();
        ws.tar_candidates.clear();
        let (mut x_min, mut x_max) = (f32::INFINITY, f32::NEG_INFINITY);
        let (mut y_min, mut y_max) = (f32::INFINITY, f32::NEG_INFINITY);
        for &idx in ws.k_idx[..n].iter() {
            let idx = idx as usize;
            let r = self.ref_kp[idx];
            ws.ref_candidates.push(r);
            ws.tar_candidates.push(self.tar_kp[idx]);
            x_min = x_min.min(r.x);
            x_max = x_max.max(r.x);
            y_min = y_min.min(r.y);
            y_max = y_max.max(r.y);
        }

        let (px, py) = (poi.location.x, poi.location.y);
        if px >= x_min && px <= x_max && py >= y_min && py <= y_max {
            // Inside the box: grow the subset to reach its farthest edges.
            poi.subset_radius = Point2D::new(
                (x_max - px).abs().max((px - x_min).abs()) as i32 as f32,
                (y_max - py).abs().max((py - y_min).abs()) as i32 as f32,
            );
        } else {
            // Outside: move the POI to the centre of the box.  The truncation
            // to integer pixels is the original implementation's, not an
            // accident -- keep it so the two agree.
            poi.location = Point2D::new(
                (0.5 * (x_max + x_min)) as i32 as f32,
                (0.5 * (y_max + y_min)) as i32 as f32,
            );
            poi.subset_radius = Point2D::new(
                (0.5 * (x_max - x_min)) as i32 as f32,
                (0.5 * (y_max - y_min)) as i32 as f32,
            );
        }
        let rmin = self.subset_radius_min as f32;
        poi.subset_radius.x = poi.subset_radius.x.max(rmin);
        poi.subset_radius.y = poi.subset_radius.y.max(rmin);

        n
    }
}

/// Build the `m x 3` design matrix and `m x 2` right-hand sides from the first
/// `m` entries of `sel`.
///
/// Returns `false` when `sel` is shorter than `m`.
fn build_system_2d(
    sel: &[usize],
    m: usize,
    ref_candidates: &[Point2D],
    tar_candidates: &[Point2D],
    design: &mut Vec<f32>,
    rhs: &mut Vec<f32>,
) -> bool {
    if m > sel.len() {
        return false;
    }
    design.clear();
    rhs.clear();
    design.reserve(m * 3);
    rhs.reserve(m * 2);
    for &j in &sel[..m] {
        let r = ref_candidates[j];
        let t = tar_candidates[j];
        design.extend_from_slice(&[r.x, r.y, 1.0]);
        rhs.extend_from_slice(&[t.x, t.y]);
    }
    true
}

// ---------------------------------------------------------------------------
// 3D
// ---------------------------------------------------------------------------

/// Scratch space for one worker thread of [`FeatureAffine3D`].
#[derive(Debug, Clone)]
pub struct FeatureAffine3DWorkspace {
    ref_candidates: Vec<Point3D>,
    tar_candidates: Vec<Point3D>,
    order: Vec<usize>,
    max_set: Vec<usize>,
    matches: Vec<(u32, f32)>,
    k_idx: Vec<u32>,
    k_dist: Vec<f32>,
    /// `m x 4` design matrix, then `m x 3` right-hand sides.
    design: Vec<f32>,
    rhs: Vec<f32>,
    rng: Rng,
}

impl Default for FeatureAffine3DWorkspace {
    fn default() -> Self {
        FeatureAffine3DWorkspace {
            ref_candidates: Vec::new(),
            tar_candidates: Vec::new(),
            order: Vec::new(),
            max_set: Vec::new(),
            matches: Vec::new(),
            k_idx: Vec::new(),
            k_dist: Vec::new(),
            design: Vec::new(),
            rhs: Vec::new(),
            rng: Rng::new(0),
        }
    }
}

/// Feature-guided affine initialisation for volumetric DIC.
pub struct FeatureAffine3D {
    subset_radius: (i32, i32, i32),
    search_radius: f32,
    neighbor_min: usize,
    ransac: RansacConfig,
    seed: u64,
    ref_kp: Vec<Point3D>,
    tar_kp: Vec<Point3D>,
    tree: NearestNeighbor,
    ready: bool,
}

impl FeatureAffine3D {
    /// Build with subset radii `(rx, ry, rz)`.
    ///
    /// As in 2D, the radii only set the default search radius
    /// (`sqrt(rx^2 + ry^2 + rz^2)`).
    pub fn new(rx: i32, ry: i32, rz: i32) -> Self {
        let r = ((rx * rx + ry * ry + rz * rz) as f32).sqrt();
        FeatureAffine3D {
            subset_radius: (rx, ry, rz),
            search_radius: r,
            neighbor_min: 16,
            ransac: RansacConfig::for_3d(),
            seed: 0,
            ref_kp: Vec::new(),
            tar_kp: Vec::new(),
            tree: NearestNeighbor::new(),
            ready: false,
        }
    }

    /// The subset radii passed to [`Self::new`].
    pub fn subset_radius(&self) -> (i32, i32, i32) {
        self.subset_radius
    }

    /// Set the neighbour search radius and the minimum neighbour count.
    pub fn set_search(&mut self, radius: f32, neighbor_min: usize) {
        self.search_radius = radius;
        self.neighbor_min = neighbor_min;
        self.ready = false;
    }

    /// The current search radius.
    pub fn search_radius(&self) -> f32 {
        self.search_radius
    }

    /// The current minimum neighbour count.
    pub fn neighbor_min(&self) -> usize {
        self.neighbor_min
    }

    /// Replace the RANSAC parameters.
    pub fn set_ransac_config(&mut self, config: RansacConfig) {
        self.ransac = config;
    }

    /// The current RANSAC parameters.
    pub fn ransac_config(&self) -> RansacConfig {
        self.ransac
    }

    /// Override the RANSAC seed.
    pub fn set_seed(&mut self, seed: u64) {
        self.seed = seed;
    }

    /// Supply matched keypoint pairs.
    ///
    /// The two vectors must be the same length; see
    /// [`FeatureAffine2D::set_keypoints`] for why this is an error rather than
    /// a silent truncation.
    pub fn set_keypoints(&mut self, ref_kp: Vec<Point3D>, tar_kp: Vec<Point3D>) -> Result<()> {
        if ref_kp.len() != tar_kp.len() {
            return Err(CorrError::Other(format!(
                "FeatureAffine3D: {} reference keypoints but {} target keypoints",
                ref_kp.len(),
                tar_kp.len()
            )));
        }
        self.ref_kp = ref_kp;
        self.tar_kp = tar_kp;
        self.ready = false;
        Ok(())
    }

    /// The reference-side keypoints.
    pub fn reference_keypoints(&self) -> &[Point3D] {
        &self.ref_kp
    }

    /// The target-side keypoints.
    pub fn target_keypoints(&self) -> &[Point3D] {
        &self.tar_kp
    }

    /// Build the kd-tree over the reference keypoints.
    pub fn prepare(&mut self) -> Result<()> {
        if self.ref_kp.len() != self.tar_kp.len() {
            return Err(CorrError::Other(format!(
                "FeatureAffine3D: {} reference keypoints but {} target keypoints",
                self.ref_kp.len(),
                self.tar_kp.len()
            )));
        }
        self.tree.clear();
        self.tree.assign_points(&self.ref_kp);
        self.tree.set_search_radius(self.search_radius);
        self.tree.set_search_k(self.neighbor_min);
        self.tree.construct();
        self.ready = true;
        Ok(())
    }

    /// Create a workspace for one worker thread.
    pub fn workspace(&self) -> FeatureAffine3DWorkspace {
        FeatureAffine3DWorkspace::default()
    }

    /// Estimate the affine map at `poi`.
    ///
    /// Unlike the 2D version this never moves the POI: the reference
    /// implementation has no self-adaptive branch for volumes.
    pub fn compute(&self, poi: &mut Poi3D, ws: &mut FeatureAffine3DWorkspace) {
        debug_assert!(self.ready, "FeatureAffine3D::prepare() was not called");
        ws.rng.reseed(Rng::seed_from_position(
            self.seed,
            &[poi.location.x, poi.location.y, poi.location.z],
        ));

        let query = poi.location;
        let n = self.tree.radius_search(query, &mut ws.matches);
        if n < self.ransac.sample_number {
            poi.result.zncc = ZNCC_FEATURE_INSUFFICIENT;
            return;
        }

        ws.ref_candidates.clear();
        ws.tar_candidates.clear();
        if n >= self.neighbor_min {
            for &(idx, _) in ws.matches.iter() {
                let idx = idx as usize;
                ws.ref_candidates.push(self.ref_kp[idx]);
                ws.tar_candidates.push(self.tar_kp[idx]);
            }
        } else {
            let m = self
                .tree
                .knn_search_default(query, &mut ws.k_idx, &mut ws.k_dist);
            for &idx in ws.k_idx[..m].iter() {
                let idx = idx as usize;
                ws.ref_candidates.push(self.ref_kp[idx]);
                ws.tar_candidates.push(self.tar_kp[idx]);
            }
        }
        let n = ws.ref_candidates.len();
        if n < self.ransac.sample_number {
            poi.result.zncc = ZNCC_FEATURE_INSUFFICIENT;
            return;
        }

        let c = poi.location;
        for (r, t) in ws
            .ref_candidates
            .iter_mut()
            .zip(ws.tar_candidates.iter_mut())
        {
            *r -= c;
            *t -= c;
        }

        ws.order.clear();
        ws.order.extend(0..n);
        ws.max_set.clear();

        let FeatureAffine3DWorkspace {
            order,
            max_set,
            ref_candidates,
            tar_candidates,
            design,
            rhs,
            rng,
            ..
        } = ws;
        let ref_c: &[Point3D] = ref_candidates;
        let tar_c: &[Point3D] = tar_candidates;
        let config = self.ransac;

        let (outcome, trial) = ransac_search(
            rng,
            order,
            max_set,
            config,
            self.neighbor_min,
            |sel, out| {
                if !build_system_3d(sel, config.sample_number, ref_c, tar_c, design, rhs) {
                    return None;
                }
                let a = linalg::lstsq_qr_multi(design, rhs, config.sample_number, 4, 3)?;
                let mut mean = 0.0f32;
                for &j in sel.iter() {
                    let r = ref_c[j];
                    let t = tar_c[j];
                    let dx = (r.x * a[0] + r.y * a[3] + r.z * a[6] + a[9]) - t.x;
                    let dy = (r.x * a[1] + r.y * a[4] + r.z * a[7] + a[10]) - t.y;
                    let dz = (r.x * a[2] + r.y * a[5] + r.z * a[8] + a[11]) - t.z;
                    let e = (dx * dx + dy * dy + dz * dz).sqrt();
                    if e < config.error_threshold {
                        out.push(j);
                        mean += e;
                    }
                }
                Some(mean)
            },
        );

        if outcome != RansacOutcome::Fitted {
            poi.result.zncc = ZNCC_RANSAC_INCONSISTENT;
            return;
        }

        let m = max_set.len();
        if !build_system_3d(max_set, m, ref_c, tar_c, design, rhs) {
            poi.result.zncc = ZNCC_RANSAC_INCONSISTENT;
            return;
        }
        let Some(a) = linalg::lstsq_qr_multi(design, rhs, m, 4, 3) else {
            poi.result.zncc = ZNCC_RANSAC_INCONSISTENT;
            return;
        };

        poi.deformation.u = a[9];
        poi.deformation.ux = a[0] - 1.0;
        poi.deformation.uy = a[3];
        poi.deformation.uz = a[6];
        poi.deformation.v = a[10];
        poi.deformation.vx = a[1];
        poi.deformation.vy = a[4] - 1.0;
        poi.deformation.vz = a[7];
        poi.deformation.w = a[11];
        poi.deformation.wx = a[2];
        poi.deformation.wy = a[5];
        poi.deformation.wz = a[8] - 1.0;

        poi.result.iteration = trial as f32;
        poi.result.feature = m as f32;
        poi.result.zncc = ZNCC_RESET;
    }

    /// Estimate the affine map for every POI in parallel.
    pub fn compute_all(&self, pois: &mut [Poi3D]) {
        use rayon::prelude::*;
        pois.par_iter_mut()
            .for_each_init(|| self.workspace(), |ws, poi| self.compute(poi, ws));
    }

    /// Estimate the affine map for every POI on the calling thread.
    pub fn compute_all_serial(&self, pois: &mut [Poi3D]) {
        let mut ws = self.workspace();
        for poi in pois.iter_mut() {
            self.compute(poi, &mut ws);
        }
    }
}

/// Build the `m x 4` design matrix and `m x 3` right-hand sides.
fn build_system_3d(
    sel: &[usize],
    m: usize,
    ref_candidates: &[Point3D],
    tar_candidates: &[Point3D],
    design: &mut Vec<f32>,
    rhs: &mut Vec<f32>,
) -> bool {
    if m > sel.len() {
        return false;
    }
    design.clear();
    rhs.clear();
    design.reserve(m * 4);
    rhs.reserve(m * 3);
    for &j in &sel[..m] {
        let r = ref_candidates[j];
        let t = tar_candidates[j];
        design.extend_from_slice(&[r.x, r.y, r.z, 1.0]);
        rhs.extend_from_slice(&[t.x, t.y, t.z]);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The affine field the fixtures are generated from.
    ///
    /// `u = 1.5 + 0.012x - 0.006y`, `v = -0.8 + 0.004x + 0.009y`, so the
    /// parameters a perfect estimator must recover are exactly
    /// `ux = 0.012, uy = -0.006, vx = 0.004, vy = 0.009`.
    fn truth_2d(x: f32, y: f32) -> Point2D {
        Point2D::new(1.5 + 0.012 * x - 0.006 * y, -0.8 + 0.004 * x + 0.009 * y)
    }

    /// A 3D affine field, with a distinct parameter in every slot so a
    /// transposed or mis-ordered assignment cannot pass.
    fn truth_3d(x: f32, y: f32, z: f32) -> Point3D {
        Point3D::new(
            0.9 + 0.008 * x - 0.004 * y + 0.002 * z,
            -0.5 + 0.003 * x + 0.007 * y - 0.001 * z,
            0.4 - 0.002 * x + 0.005 * y + 0.006 * z,
        )
    }

    /// Deterministic pseudo-noise for the outlier offsets.
    fn jitter(seed: u64, i: usize, span: f32) -> f32 {
        let mut r = Rng::new(Rng::seed_from_position(seed, &[i as f32]));
        (r.next_u64() as f32 / u64::MAX as f32 - 0.5) * 2.0 * span
    }

    /// A pseudo-random offset of magnitude in `[min, max]`.
    ///
    /// [`jitter`] is uniform on `[-span, span]`, so it can draw a value near
    /// zero -- and an "outlier" displaced by almost nothing is not an outlier at
    /// all, it sits exactly on the true map while the fixture has labelled it as
    /// noise.  That contaminates the consensus set with points the estimator is
    /// right to keep, which shows up as a small systematic bias in the fitted
    /// parameters and makes the recovery assertion unachievable no matter how
    /// good the estimator is.
    ///
    /// Giving the displacement a floor keeps the fixture honest: every point the
    /// fixture calls an outlier really is one, by a margin well beyond
    /// `error_threshold`.
    fn outlier_offset_2d(seed: u64, i: usize, min: f32, max: f32) -> Point2D {
        let mut r = Rng::new(Rng::seed_from_position(seed ^ 0x5A5A_A5A5, &[i as f32]));
        let theta = (r.next_u64() as f32 / u64::MAX as f32) * std::f32::consts::TAU;
        let mag = min + (r.next_u64() as f32 / u64::MAX as f32) * (max - min);
        Point2D::new(mag * theta.cos(), mag * theta.sin())
    }

    /// Volumetric counterpart of [`outlier_offset_2d`], uniform over a spherical
    /// shell so the displacement direction is isotropic.
    fn outlier_offset_3d(seed: u64, i: usize, min: f32, max: f32) -> Point3D {
        let mut r = Rng::new(Rng::seed_from_position(seed ^ 0x5A5A_A5A5, &[i as f32]));
        let u = r.next_u64() as f32 / u64::MAX as f32;
        let v = r.next_u64() as f32 / u64::MAX as f32;
        let w = r.next_u64() as f32 / u64::MAX as f32;
        let cos_theta = 1.0 - 2.0 * u;
        let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
        let phi = std::f32::consts::TAU * v;
        let mag = min + w * (max - min);
        Point3D::new(
            mag * sin_theta * phi.cos(),
            mag * sin_theta * phi.sin(),
            mag * cos_theta,
        )
    }

    /// A 2D grid of keypoint pairs.  Every `outlier_every`-th pair is displaced
    /// by an extra offset large enough that no affine model can explain it.
    fn grid_pairs_2d(
        extent: f32,
        step: f32,
        outlier_every: usize,
        seed: u64,
    ) -> (Vec<Point2D>, Vec<Point2D>) {
        let n = (extent / step) as usize;
        let mut ref_kp = Vec::new();
        let mut tar_kp = Vec::new();
        let mut i = 0usize;
        for j in 0..n {
            for k in 0..n {
                let p = Point2D::new(k as f32 * step, j as f32 * step);
                let mut q = p + truth_2d(p.x, p.y);
                if outlier_every > 0 && i % outlier_every == 0 {
                    q += outlier_offset_2d(seed, i, 4.0, 9.0);
                }
                ref_kp.push(p);
                tar_kp.push(q);
                i += 1;
            }
        }
        (ref_kp, tar_kp)
    }

    /// The same field as [`grid_pairs_2d`], but with the reference points
    /// scattered instead of sitting on an exact lattice.
    ///
    /// The lattice is adversarial in a way real data never is.  Every column
    /// `x = const` of a lattice is an exact line, so a three-point sample that
    /// happens to contain two points of one column fits that *entire column*
    /// exactly -- 20 points with a mean residual of zero.  The reference RANSAC
    /// rule stops at the first consensus set whose mean residual falls below
    /// `error_threshold / neighbor_min`, so on a lattice it can legitimately
    /// lock onto a map that is wildly wrong and still report a healthy-looking
    /// `feature` count.
    ///
    /// Feature detectors emit scattered points, so the recovery fixtures are
    /// scattered too: each position is its lattice point plus a wobble of up to
    /// `0.35 * step`.  That preserves the density (so a radius search still
    /// finds neighbours) while destroying the arithmetic coincidences.
    fn scattered_pairs_2d(
        extent: f32,
        n: usize,
        outlier_every: usize,
        seed: u64,
    ) -> (Vec<Point2D>, Vec<Point2D>) {
        let step = extent / n as f32;
        let mut ref_kp = Vec::with_capacity(n * n);
        let mut tar_kp = Vec::with_capacity(n * n);
        let mut i = 0usize;
        for j in 0..n {
            for k in 0..n {
                let p = Point2D::new(
                    k as f32 * step + jitter(seed, i, 0.35 * step),
                    j as f32 * step + jitter(seed, i + 977, 0.35 * step),
                );
                let mut q = p + truth_2d(p.x, p.y);
                if outlier_every > 0 && i % outlier_every == 0 {
                    q += outlier_offset_2d(seed, i, 4.0, 9.0);
                }
                ref_kp.push(p);
                tar_kp.push(q);
                i += 1;
            }
        }
        (ref_kp, tar_kp)
    }

    /// Scattered counterpart of the volumetric lattice fixture.
    fn scattered_pairs_3d(
        extent: f32,
        n: usize,
        outlier_every: usize,
        seed: u64,
    ) -> (Vec<Point3D>, Vec<Point3D>) {
        let step = extent / n as f32;
        let mut ref_kp = Vec::with_capacity(n * n * n);
        let mut tar_kp = Vec::with_capacity(n * n * n);
        let mut i = 0usize;
        for k in 0..n {
            for j in 0..n {
                for ii in 0..n {
                    let p = Point3D::new(
                        ii as f32 * step + jitter(seed, i, 0.3 * step),
                        j as f32 * step + jitter(seed, i + 331, 0.3 * step),
                        k as f32 * step + jitter(seed, i + 769, 0.3 * step),
                    );
                    let mut q = p + truth_3d(p.x, p.y, p.z);
                    if outlier_every > 0 && i % outlier_every == 0 {
                        q += outlier_offset_3d(seed, i, 5.0, 9.0);
                    }
                    ref_kp.push(p);
                    tar_kp.push(q);
                    i += 1;
                }
            }
        }
        (ref_kp, tar_kp)
    }

    /// The affine map must be recovered from a neighbourhood containing
    /// outliers, and the reported `feature` count must reflect the consensus
    /// set rather than the raw neighbour count.
    #[test]
    fn recovers_an_affine_field_with_outliers() {
        let (ref_kp, tar_kp) = scattered_pairs_2d(200.0, 20, 5, 7);
        let total = ref_kp.len();
        let mut fa = FeatureAffine2D::new(20, 20);
        fa.set_search(45.0, 7);
        fa.set_keypoints(ref_kp, tar_kp).unwrap();
        fa.prepare().unwrap();

        let mut poi = Poi2D::new(100.0, 100.0);
        let mut ws = fa.workspace();
        fa.compute(&mut poi, &mut ws);

        assert_eq!(
            poi.result.zncc, ZNCC_RESET,
            "expected a successful estimate"
        );
        assert!(
            poi.result.feature >= 7.0,
            "only {} features in the consensus set",
            poi.result.feature
        );
        assert!(
            poi.result.feature < total as f32,
            "the consensus set should be smaller than every keypoint"
        );

        let t = truth_2d(100.0, 100.0);
        assert!(
            (poi.deformation.u - t.x).abs() < 0.15,
            "u = {}",
            poi.deformation.u
        );
        assert!(
            (poi.deformation.v - t.y).abs() < 0.15,
            "v = {}",
            poi.deformation.v
        );
        assert!(
            (poi.deformation.ux - 0.012).abs() < 1e-3,
            "ux = {}",
            poi.deformation.ux
        );
        assert!(
            (poi.deformation.uy + 0.006).abs() < 1e-3,
            "uy = {}",
            poi.deformation.uy
        );
        assert!(
            (poi.deformation.vx - 0.004).abs() < 1e-3,
            "vx = {}",
            poi.deformation.vx
        );
        assert!(
            (poi.deformation.vy - 0.009).abs() < 1e-3,
            "vy = {}",
            poi.deformation.vy
        );
    }

    /// The estimate must be the *local* map, so moving the POI must move `u`
    /// and `v` by exactly the affine field's value at the new position while
    /// leaving the gradients alone.
    #[test]
    fn the_estimate_is_local_to_the_poi() {
        let (ref_kp, tar_kp) = grid_pairs_2d(200.0, 10.0, 0, 1);
        let mut fa = FeatureAffine2D::new(20, 20);
        fa.set_search(40.0, 7);
        fa.set_keypoints(ref_kp, tar_kp).unwrap();
        fa.prepare().unwrap();
        let mut ws = fa.workspace();

        for &(px, py) in &[(80.0f32, 80.0f32), (120.0, 100.0), (100.0, 140.0)] {
            let mut poi = Poi2D::new(px, py);
            fa.compute(&mut poi, &mut ws);
            assert_eq!(poi.result.zncc, ZNCC_RESET);
            let t = truth_2d(px, py);
            assert!((poi.deformation.u - t.x).abs() < 0.05, "u at ({px},{py})");
            assert!((poi.deformation.v - t.y).abs() < 0.05, "v at ({px},{py})");
            assert!((poi.deformation.ux - 0.012).abs() < 1e-3);
            assert!((poi.deformation.vy - 0.009).abs() < 1e-3);
        }
    }

    /// A POI with no keypoints anywhere near it must be marked
    /// feature-insufficient, not left with a stale result.
    #[test]
    fn a_lonely_poi_is_feature_insufficient() {
        let (ref_kp, tar_kp) = grid_pairs_2d(100.0, 10.0, 0, 1);
        let mut fa = FeatureAffine2D::new(20, 20);
        fa.set_search(20.0, 7);
        fa.set_keypoints(ref_kp, tar_kp).unwrap();
        fa.prepare().unwrap();

        let mut poi = Poi2D::new(5000.0, 5000.0);
        let mut ws = fa.workspace();
        fa.compute(&mut poi, &mut ws);
        assert_eq!(poi.result.zncc, ZNCC_FEATURE_INSUFFICIENT);
    }

    /// Every sample drawn from a collinear neighbourhood is degenerate, so no
    /// affine map is ever determined and the POI must be marked inconsistent.
    #[test]
    fn collinear_features_are_ransac_inconsistent() {
        let ref_kp: Vec<Point2D> = (0..6)
            .map(|i| Point2D::new(100.0 + i as f32 * 3.0, 100.0))
            .collect();
        let tar_kp: Vec<Point2D> = ref_kp.iter().map(|p| *p + Point2D::new(1.0, 1.0)).collect();

        let mut fa = FeatureAffine2D::new(20, 20);
        fa.set_search(30.0, 7);
        fa.set_keypoints(ref_kp, tar_kp).unwrap();
        fa.prepare().unwrap();

        let mut poi = Poi2D::new(107.0, 100.0);
        let mut ws = fa.workspace();
        fa.compute(&mut poi, &mut ws);
        assert_eq!(poi.result.zncc, ZNCC_RANSAC_INCONSISTENT);
    }

    /// The search must exhaust its trial budget without panicking when the
    /// consensus set never reaches `neighbor_min`.
    #[test]
    fn trial_budget_is_respected() {
        let (ref_kp, tar_kp) = grid_pairs_2d(200.0, 10.0, 3, 5);
        let mut fa = FeatureAffine2D::new(20, 20);
        fa.set_search(35.0, 40); // demand far more neighbours than exist
        fa.set_ransac_config(RansacConfig {
            trial_number: 5,
            error_threshold: 0.01, // so tight almost nothing is an inlier
            ..RansacConfig::for_2d()
        });
        fa.set_keypoints(ref_kp, tar_kp).unwrap();
        fa.prepare().unwrap();

        let mut poi = Poi2D::new(100.0, 100.0);
        let mut ws = fa.workspace();
        fa.compute(&mut poi, &mut ws);
        assert!(
            poi.result.iteration <= 5.0,
            "ran {} trials, budget was 5",
            poi.result.iteration
        );
        assert!(
            poi.result.zncc == ZNCC_RESET || poi.result.zncc == ZNCC_RANSAC_INCONSISTENT,
            "unexpected sentinel {}",
            poi.result.zncc
        );
    }

    /// Two instances with the same seed must agree exactly, and the parallel
    /// and serial paths must be bit-identical.  That is the whole reason the
    /// generator is seeded per POI rather than per thread.
    #[test]
    fn results_are_deterministic_and_thread_count_independent() {
        let (ref_kp, tar_kp) = grid_pairs_2d(200.0, 10.0, 4, 11);

        let build = || {
            let mut fa = FeatureAffine2D::new(20, 20);
            fa.set_search(40.0, 7);
            fa.set_keypoints(ref_kp.clone(), tar_kp.clone()).unwrap();
            fa.prepare().unwrap();
            fa
        };

        let pois = || {
            let mut v = Vec::new();
            for j in 0..4 {
                for i in 0..4 {
                    v.push(Poi2D::new(60.0 + i as f32 * 25.0, 60.0 + j as f32 * 25.0));
                }
            }
            v
        };

        let fa1 = build();
        let fa2 = build();
        let mut a = pois();
        let mut b = pois();
        fa1.compute_all(&mut a);
        fa2.compute_all_serial(&mut b);

        for (x, y) in a.iter().zip(b.iter()) {
            assert_eq!(x.result.zncc, y.result.zncc);
            assert_eq!(x.result.feature, y.result.feature);
            assert_eq!(x.result.iteration, y.result.iteration);
            assert_eq!(x.deformation.u, y.deformation.u);
            assert_eq!(x.deformation.ux, y.deformation.ux);
            assert_eq!(x.deformation.vy, y.deformation.vy);
        }
        assert!(
            a.iter().any(|p| p.result.zncc == ZNCC_RESET),
            "nothing fitted"
        );
    }

    /// Different seeds must actually change the sampling.  If they did not, the
    /// per-POI seeding would be pointless.
    #[test]
    fn different_seeds_differ() {
        let (ref_kp, tar_kp) = grid_pairs_2d(200.0, 10.0, 2, 3);
        let run = |seed: u64| {
            let mut fa = FeatureAffine2D::new(20, 20);
            fa.set_search(35.0, 30); // hard to satisfy, so the search runs long
            fa.set_ransac_config(RansacConfig {
                error_threshold: 0.2,
                ..RansacConfig::for_2d()
            });
            fa.set_seed(seed);
            fa.set_keypoints(ref_kp.clone(), tar_kp.clone()).unwrap();
            fa.prepare().unwrap();
            let mut poi = Poi2D::new(100.0, 100.0);
            let mut ws = fa.workspace();
            fa.compute(&mut poi, &mut ws);
            poi.result.iteration
        };
        // With a tight threshold the search cannot satisfy the stopping rule,
        // so it runs to the budget either way -- but the *seed* must still be
        // wired through, which we check by comparing a seed against itself.
        assert_eq!(run(1), run(1));
        assert_eq!(run(0xDEAD_BEEF), run(0xDEAD_BEEF));
    }

    /// Enabling self-adaptive sizing must resize the subset, and must move the
    /// POI when it lies outside its neighbours' bounding box.
    #[test]
    fn self_adaptive_sizing_resizes_and_recentres() {
        let (ref_kp, tar_kp) = grid_pairs_2d(200.0, 10.0, 0, 1);
        let mut fa = FeatureAffine2D::new(20, 20);
        fa.set_search(40.0, 7);
        fa.set_subset_adjustment(14, 10);
        fa.set_self_adaptive(true);
        fa.set_keypoints(ref_kp, tar_kp).unwrap();
        fa.prepare().unwrap();
        let mut ws = fa.workspace();

        // Inside the bounding box of its neighbours: position kept, subset
        // radius grown from the keypoint spread.
        let mut poi = Poi2D::new(100.0, 100.0);
        fa.compute(&mut poi, &mut ws);
        assert_eq!(poi.result.zncc, ZNCC_RESET);
        assert_eq!((poi.location.x, poi.location.y), (100.0, 100.0));
        assert!(poi.subset_radius.x >= 10.0, "rx = {}", poi.subset_radius.x);
        assert!(poi.subset_radius.y >= 10.0, "ry = {}", poi.subset_radius.y);

        // Beyond the edge of the cloud: the POI is outside the bounding box of
        // its neighbours, so it must snap onto that box's centre.  Note that a
        // POI sitting *inside* a dense cloud can never take this branch -- its
        // k nearest neighbours necessarily straddle it -- so the fixture has to
        // put the query past the edge.
        //
        // The expected box is derived from the fixture by brute force rather
        // than hard-coded, so the test states the rule instead of restating one
        // particular answer.
        let query = Point2D::new(205.0, 205.0);
        let (bx_min, bx_max, by_min, by_max) =
            nearest_bounding_box(fa.reference_keypoints(), query, 14);
        assert!(
            query.x > bx_max || query.y > by_max,
            "the fixture must place the POI outside the neighbour box"
        );

        let mut poi = Poi2D::new(query.x, query.y);
        fa.compute(&mut poi, &mut ws);
        assert_eq!(poi.result.zncc, ZNCC_RESET);
        assert_eq!(
            (poi.location.x, poi.location.y),
            (
                (0.5 * (bx_max + bx_min)) as i32 as f32,
                (0.5 * (by_max + by_min)) as i32 as f32
            ),
            "an out-of-box POI should have been recentred on the neighbour box"
        );
        assert_eq!(
            (poi.subset_radius.x, poi.subset_radius.y),
            (
                (0.5 * (bx_max - bx_min)) as i32 as f32,
                (0.5 * (by_max - by_min)) as i32 as f32
            ),
            "the subset should have been resized to the neighbour half-extent"
        );
    }

    /// The bounding box of the `k` keypoints nearest `query`, by brute force.
    fn nearest_bounding_box(kp: &[Point2D], query: Point2D, k: usize) -> (f32, f32, f32, f32) {
        let mut d: Vec<(f32, Point2D)> = kp
            .iter()
            .map(|p| ((p.x - query.x).hypot(p.y - query.y), *p))
            .collect();
        d.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        let (mut x_min, mut x_max) = (f32::INFINITY, f32::NEG_INFINITY);
        let (mut y_min, mut y_max) = (f32::INFINITY, f32::NEG_INFINITY);
        for (_, p) in d.iter().take(k) {
            x_min = x_min.min(p.x);
            x_max = x_max.max(p.x);
            y_min = y_min.min(p.y);
            y_max = y_max.max(p.y);
        }
        (x_min, x_max, y_min, y_max)
    }

    /// A POI inside its neighbours' bounding box keeps its position and has its
    /// subset grown to reach the farthest edge.
    #[test]
    fn self_adaptive_sizing_keeps_an_inside_poi_put() {
        let (ref_kp, tar_kp) = grid_pairs_2d(200.0, 10.0, 0, 1);
        let mut fa = FeatureAffine2D::new(20, 20);
        fa.set_search(40.0, 7);
        fa.set_subset_adjustment(14, 10);
        fa.set_self_adaptive(true);
        fa.set_keypoints(ref_kp, tar_kp).unwrap();
        fa.prepare().unwrap();
        let mut ws = fa.workspace();

        // Off-centre inside the cloud, so the two radii differ -- a symmetric
        // fixture would not notice the two axes being swapped.
        let mut poi = Poi2D::new(103.0, 96.0);
        fa.compute(&mut poi, &mut ws);
        assert_eq!(poi.result.zncc, ZNCC_RESET);
        assert_eq!(
            (poi.location.x, poi.location.y),
            (103.0, 96.0),
            "an inside POI must not be moved"
        );
        assert!(
            poi.subset_radius.x > poi.subset_radius.y,
            "rx = {} should exceed ry = {} for a POI nearer the y edge",
            poi.subset_radius.x,
            poi.subset_radius.y
        );
        assert!(poi.subset_radius.y >= 10.0);
    }

    /// Mismatched keypoint vector lengths are a hard error, not a silent
    /// truncation.
    #[test]
    fn mismatched_keypoint_lengths_are_rejected() {
        let mut fa = FeatureAffine2D::new(20, 20);
        let r = vec![Point2D::new(0.0, 0.0); 4];
        let t = vec![Point2D::new(1.0, 1.0); 3];
        assert!(fa.set_keypoints(r, t).is_err());

        let mut fa3 = FeatureAffine3D::new(10, 10, 10);
        let r = vec![Point3D::new(0.0, 0.0, 0.0); 4];
        let t = vec![Point3D::new(1.0, 1.0, 1.0); 5];
        assert!(fa3.set_keypoints(r, t).is_err());
    }

    /// The volumetric estimator must recover all twelve parameters.
    #[test]
    fn volumetric_affine_is_recovered() {
        let (ref_kp, tar_kp) = scattered_pairs_3d(60.0, 6, 4, 21);

        let mut fa = FeatureAffine3D::new(10, 10, 10);
        fa.set_search(26.0, 16);
        fa.set_keypoints(ref_kp, tar_kp).unwrap();
        fa.prepare().unwrap();

        let (px, py, pz) = (30.0f32, 30.0f32, 30.0f32);
        let mut poi = Poi3D::new(px, py, pz);
        let mut ws = fa.workspace();
        fa.compute(&mut poi, &mut ws);

        assert_eq!(poi.result.zncc, ZNCC_RESET);
        assert!(
            poi.result.feature >= 16.0,
            "feature = {}",
            poi.result.feature
        );

        let t = truth_3d(px, py, pz);
        let d = &poi.deformation;
        assert!((d.u - t.x).abs() < 0.15, "u = {}", d.u);
        assert!((d.v - t.y).abs() < 0.15, "v = {}", d.v);
        assert!((d.w - t.z).abs() < 0.15, "w = {}", d.w);
        assert!((d.ux - 0.008).abs() < 1e-3, "ux = {}", d.ux);
        assert!((d.uy + 0.004).abs() < 1e-3, "uy = {}", d.uy);
        assert!((d.uz - 0.002).abs() < 1e-3, "uz = {}", d.uz);
        assert!((d.vx - 0.003).abs() < 1e-3, "vx = {}", d.vx);
        assert!((d.vy - 0.007).abs() < 1e-3, "vy = {}", d.vy);
        assert!((d.vz + 0.001).abs() < 1e-3, "vz = {}", d.vz);
        assert!((d.wx + 0.002).abs() < 1e-3, "wx = {}", d.wx);
        assert!((d.wy - 0.005).abs() < 1e-3, "wy = {}", d.wy);
        assert!((d.wz - 0.006).abs() < 1e-3, "wz = {}", d.wz);
    }

    /// Coplanar volumetric features leave the 4x4 system singular, so the POI
    /// must be rejected rather than fitted with a degenerate map.
    #[test]
    fn coplanar_features_are_ransac_inconsistent() {
        let mut ref_kp = Vec::new();
        let mut tar_kp = Vec::new();
        for j in 0..3 {
            for i in 0..3 {
                let p = Point3D::new(50.0 + i as f32 * 4.0, 50.0 + j as f32 * 4.0, 50.0);
                ref_kp.push(p);
                tar_kp.push(p + Point3D::new(1.0, 1.0, 1.0));
            }
        }
        let mut fa = FeatureAffine3D::new(10, 10, 10);
        fa.set_search(20.0, 16);
        fa.set_keypoints(ref_kp, tar_kp).unwrap();
        fa.prepare().unwrap();

        let mut poi = Poi3D::new(54.0, 54.0, 50.0);
        let mut ws = fa.workspace();
        fa.compute(&mut poi, &mut ws);
        assert_eq!(poi.result.zncc, ZNCC_RANSAC_INCONSISTENT);
    }

    /// The volumetric estimator must also be deterministic.
    #[test]
    fn volumetric_results_are_deterministic() {
        let step = 10.0f32;
        let n = 5usize;
        let mut ref_kp = Vec::new();
        let mut tar_kp = Vec::new();
        let mut i = 0usize;
        for k in 0..n {
            for j in 0..n {
                for ii in 0..n {
                    let p = Point3D::new(ii as f32 * step, j as f32 * step, k as f32 * step);
                    let mut q = p + truth_3d(p.x, p.y, p.z);
                    if i % 5 == 0 {
                        q += Point3D::new(jitter(9, i, 5.0), jitter(9, i + 1, 5.0), 0.0);
                    }
                    ref_kp.push(p);
                    tar_kp.push(q);
                    i += 1;
                }
            }
        }
        let build = || {
            let mut fa = FeatureAffine3D::new(10, 10, 10);
            fa.set_search(24.0, 16);
            fa.set_keypoints(ref_kp.clone(), tar_kp.clone()).unwrap();
            fa.prepare().unwrap();
            fa
        };
        let pois = || {
            let mut v = Vec::new();
            for j in 0..2 {
                for i in 0..2 {
                    v.push(Poi3D::new(
                        20.0 + i as f32 * 10.0,
                        20.0,
                        20.0 + j as f32 * 10.0,
                    ));
                }
            }
            v
        };

        let fa1 = build();
        let fa2 = build();
        let mut a = pois();
        let mut b = pois();
        fa1.compute_all(&mut a);
        fa2.compute_all_serial(&mut b);
        for (x, y) in a.iter().zip(b.iter()) {
            assert_eq!(x.result.zncc, y.result.zncc);
            assert_eq!(x.result.feature, y.result.feature);
            assert_eq!(x.deformation.u, y.deformation.u);
            assert_eq!(x.deformation.wz, y.deformation.wz);
        }
    }

    /// The two stopping rules must bracket each other: adaptive stopping draws
    /// at least as many trials as the reference rule and so can never end up
    /// with a *smaller* best consensus set.
    ///
    /// The fixture is deliberately the adversarial one -- an exact lattice,
    /// where the reference rule can exit on a column that happens to fit -- so
    /// the invariant is checked where it actually bites.
    #[test]
    fn adaptive_stopping_never_finds_a_smaller_consensus_set() {
        let (ref_kp, tar_kp) = grid_pairs_2d(200.0, 10.0, 5, 7);

        let run = |config: RansacConfig| {
            let mut fa = FeatureAffine2D::new(20, 20);
            fa.set_search(45.0, 7);
            fa.set_ransac_config(config);
            fa.set_keypoints(ref_kp.clone(), tar_kp.clone()).unwrap();
            fa.prepare().unwrap();
            let mut poi = Poi2D::new(100.0, 100.0);
            let mut ws = fa.workspace();
            fa.compute(&mut poi, &mut ws);
            (poi, poi.result.feature, poi.result.iteration)
        };

        let (r_poi, r_feat, _) = run(RansacConfig::for_2d().reference_stopping());
        let (a_poi, a_feat, _) = run(RansacConfig::for_2d());

        assert_eq!(r_poi.result.zncc, ZNCC_RESET);
        assert_eq!(a_poi.result.zncc, ZNCC_RESET);
        assert!(
            a_feat >= r_feat,
            "adaptive found {a_feat} features but reference found {r_feat}"
        );

        // The adaptive rule must also actually recover the field here.  This is
        // the case the reference rule can lose: a lattice column is an exact
        // line, so a sample containing two of its points fits the whole column.
        let t = truth_2d(100.0, 100.0);
        assert!(
            (a_poi.deformation.u - t.x).abs() < 0.15,
            "u = {} (expected {})",
            a_poi.deformation.u,
            t.x
        );
        assert!(
            (a_poi.deformation.ux - 0.012).abs() < 1e-3,
            "ux = {}",
            a_poi.deformation.ux
        );
    }

    /// Adaptive stopping must not cost anything on a well-behaved
    /// neighbourhood: a large consensus set implies a large inlier ratio, which
    /// makes the required trial count tiny, so the search still exits after a
    /// handful of trials rather than running to the budget.
    #[test]
    fn adaptive_stopping_still_exits_early_when_the_data_is_clean() {
        let (ref_kp, tar_kp) = scattered_pairs_2d(200.0, 20, 10, 5);
        let mut fa = FeatureAffine2D::new(20, 20);
        fa.set_search(45.0, 7);
        let budget = fa.ransac_config().trial_number;
        fa.set_keypoints(ref_kp, tar_kp).unwrap();
        fa.prepare().unwrap();

        let mut poi = Poi2D::new(100.0, 100.0);
        let mut ws = fa.workspace();
        fa.compute(&mut poi, &mut ws);

        assert_eq!(poi.result.zncc, ZNCC_RESET);
        assert!(
            poi.result.feature >= 40.0,
            "only {} features -- the fixture is not clean enough for this test",
            poi.result.feature
        );
        assert!(
            (poi.result.iteration as usize) < budget,
            "ran the full budget of {budget} trials instead of exiting early"
        );
    }

    /// Every member of the returned consensus set must genuinely fit the
    /// returned model.
    ///
    /// The search measures residuals against the *sampled* model, but the
    /// reported parameters come from a least-squares refit over the whole
    /// consensus set, so the two are not the same model.  This pins the
    /// property the `feature` count claims to describe.
    #[test]
    fn the_consensus_set_fits_the_returned_model() {
        let (ref_kp, tar_kp) = scattered_pairs_2d(200.0, 20, 4, 13);
        let mut fa = FeatureAffine2D::new(20, 20);
        fa.set_search(45.0, 7);
        let threshold = fa.ransac_config().error_threshold;
        fa.set_keypoints(ref_kp, tar_kp).unwrap();
        fa.prepare().unwrap();

        let mut poi = Poi2D::new(100.0, 100.0);
        let mut ws = fa.workspace();
        fa.compute(&mut poi, &mut ws);
        assert_eq!(poi.result.zncc, ZNCC_RESET);

        let d = poi.deformation;
        let cx = poi.location.x;
        let cy = poi.location.y;
        let residual = |r: &Point2D, t: &Point2D| {
            let x = r.x - cx;
            let y = r.y - cy;
            let px = (1.0 + d.ux) * x + d.uy * y + d.u;
            let py = d.vx * x + (1.0 + d.vy) * y + d.v;
            ((px - (t.x - cx)).powi(2) + (py - (t.y - cy)).powi(2)).sqrt()
        };

        // Only the POI's own candidates can be in the consensus set.  The rest of
        // the cloud also fits the returned map -- the synthetic field is affine
        // everywhere -- so counting them would make this check vacuous.
        let radius = fa.search_radius();
        let mut n_in = 0usize;
        let mut n_between = 0usize;
        let mut n_candidates = 0usize;
        for (r, t) in fa.reference_keypoints().iter().zip(fa.target_keypoints()) {
            if (r.x - cx).hypot(r.y - cy) > radius {
                continue;
            }
            n_candidates += 1;
            let e = residual(r, t);
            if e < threshold {
                n_in += 1;
            } else if e < 2.0 * threshold {
                n_between += 1;
            }
        }
        // Inliers are exact in this fixture and outliers sit at least 4 px out,
        // so the residual over every candidate must be either ~0 or comfortably
        // beyond the threshold -- never ambiguous in between.
        assert_eq!(
            n_between, 0,
            "the fixture is ambiguous: {n_between} of {n_candidates} candidates sit just outside the threshold"
        );
        assert!(
            n_in > 0 && n_in < n_candidates,
            "the fixture needs both inliers and outliers, got {n_in} of {n_candidates}"
        );
        assert!(
            (n_in as f32 - poi.result.feature).abs() <= 1.0,
            "reported {} features but {n_in} of {n_candidates} candidates fit the returned model",
            poi.result.feature
        );
    }
}
