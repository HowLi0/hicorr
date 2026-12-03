//! Stereo DIC over a sequence, with the stereo match solved **once**.
//!
//! # The problem this module exists to solve
//!
//! The obvious way to answer one stereo pair is three matches per point:
//!
//! ```text
//!   r1 --(1) stereo----> r2     the point's 3D position before
//!   r1 --(2) temporal--> t1
//!   t1 --(3) stereo----> t2     the point's 3D position after
//! ```
//!
//! Match (3) is the expensive one.  It is an epipolar search: for every POI it
//! lays trials along the epipolar line in the second camera and correlates a
//! subset at each, and on the DIC Challenge pair that is 5.3 s of a 9.7 s frame
//! at 184 161 points -- more than the refinement it feeds.  This crate used to
//! do exactly that, once per frame; this module is what replaced it.
//!
//! # What a sequence actually needs
//!
//! A sequence does not need it at all, because matches (1) and (3) are the same
//! correspondence measured twice.  Point *i* is one material point; the
//! reference state says where it sits in camera 2, and the deformed state says
//! where it sits in camera 2.  Both are answers to "which pixel in camera 2 is
//! point *i*", and once the first is known the second is not a search but a
//! *track*: the same point, in the second camera's own image sequence.
//!
//! ```text
//!   reference epoch (once)          every frame
//!   ──────────────────────          ───────────────────────────────────
//!   r1 --stereo--> r2               r1 --track--> t1     (camera 1)
//!   (epipolar search + IC-GN)       r2 --track--> t2     (camera 2)
//!   triangulate r1,r2 -> ref_coor   triangulate t1,t2 -> tar_coor
//! ```
//!
//! Two independent 2D tracks replace a 2D track plus a stereo search.  The cost
//! of a frame stops depending on the disparity at all: it is two IC-GN passes
//! over the same POI list, and with a temporal seed each of them converges in
//! one or two iterations.
//!
//! # What that gives up, and what replaces it
//!
//! Match (3) was also the only *check* that the two tracked positions still
//! describe the same physical point: correlating `r1` against `t2` and reading
//! the ZNCC is a test that survives a wrong track in either view.  Tracking each
//! camera separately has no such test -- two confident but mutually inconsistent
//! tracks would triangulate to a plausible-looking point somewhere off the
//! specimen.
//!
//! [`epipolar_residual`] puts the check back, and does it better.  The
//! correspondence `(t1, t2)` must satisfy `t2ᵀ F t1 = 0`; a correct pair lands
//! within a few tenths of a pixel of the line, and a pair where either view
//! locked onto the wrong speckle peak is several pixels off.  It costs twelve
//! flops per point instead of a subset correlation, it is a *geometric*
//! statement rather than a texture-similarity one, and it catches exactly the
//! failure mode that removing match (3) introduces.
//!
//! # Reference epochs
//!
//! The correspondence is only valid while the reference pair is fixed, so
//! changing the reference is not a per-frame decision -- it is an epoch
//! boundary, and it costs a full stereo re-measurement.  That is the trade this
//! design makes, and it is why [`StereoSequence::re_reference`] is a separate,
//! explicit call rather than something the frame loop does when it feels like
//! it: an operator who re-references every frame has paid for a per-frame
//! stereo search and got the architecture they were trying to leave behind.
//!
//! Displacement accumulates across epochs so a POI still reports how far it has
//! moved since the first frame.  The bookkeeping is two vectors, and the
//! invariant they maintain is:
//!
//! ```text
//!   tar_coor - ref_coor == deformation        (for every reconstructed point)
//! ```
//!
//! which is what makes the strain fit correct after a reference change.  Without
//! it, `ref_coor` would be the epoch's reference and `deformation` the total,
//! and the fit would take the gradient of a total field over an incremental
//! geometry.

use std::cmp::Ordering;
use std::sync::Arc;

use web_time::Instant;

use hicorr_core::error::{CorrError, Result};
use hicorr_core::gradient::Gradient2D;
use hicorr_core::image::Image2D;
use hicorr_core::poi::{zncc_is_valid, DisplacementVector3D, Poi2D, StereoPoi, ShapeVector2D};
use hicorr_core::point::{Point2D, Point3D};
use hicorr_dic::strain::Strain;
use hicorr_stereo::calibration::Calibration;
use hicorr_stereo::stereovision::Stereovision;

use crate::pipeline::{run_guess, run_refinement, Guess, InitialGuess, Refine, StageReport};
use crate::stereo_pipeline::{measure_reference, Dic2DSPlan};

// ---------------------------------------------------------------------------
// The reference: one stereo match, reused for a whole epoch
// ---------------------------------------------------------------------------

/// The correspondence between the two cameras, measured once.
///
/// Everything in here depends only on the reference pair `(r1, r2)` and the
/// lattice, so it is constant for every frame of an epoch.  That is the whole
/// point: it is what a frame no longer has to compute.
///
/// Built by [`Self::measure`] (an epoch boundary, which pays for the epipolar
/// search) or by [`Self::from_tracked`] (a re-reference, which does not, because
/// the previous frame has already tracked both cameras and its answer *is* the
/// new correspondence).
pub struct StereoReference {
    /// Camera 1's reference image. Every camera-1 track refines against it.
    left: Arc<Image2D>,
    /// Camera 2's reference image, likewise.
    right: Arc<Image2D>,
    /// Where each POI sits in camera 2's reference image: `(x, y, zncc)`.
    ///
    /// This is the correspondence table, and the reason a frame needs no stereo
    /// search.  Index *i* of this vector and index *i* of the sequence's
    /// locations are the same material point, by construction, for as long as
    /// the epoch lasts.
    matches: Vec<[f32; 3]>,
    /// Triangulated reference position of each POI, in the reference state's
    /// world frame.
    ///
    /// `[NaN; 3]` where the pair did not triangulate.  Precomputed because it
    /// never changes within an epoch: a frame triangulates only the deformed
    /// state, which halves the reconstruction cost for free.
    ref_coor: Vec<[f32; 3]>,
    /// Per-axis position uncertainty *per pixel of image noise* for each POI.
    ///
    /// The square root of `(J^T J)^-1`'s diagonal: a geometry factor, in world
    /// units per pixel, that depends on the rig and on where in the field the
    /// point sits but not on how well the camera measured it. Multiplying by
    /// the run's `sigma_u` gives the actual standard deviation, and keeping the
    /// two apart means a caller can ask "how much of this error is my
    /// correlation and how much is my geometry" without re-triangulating.
    ///
    /// `[NaN; 3]` where the pair did not triangulate.
    ref_sigma: Vec<[f32; 3]>,
    /// The disparity field measured from the reference pair, if one was found.
    ///
    /// Carried so a re-reference can reuse it, and so a caller can report the
    /// working distance the run was seeded for.
    field: Option<([f32; 3], [f32; 3])>,
    /// Camera 1's reference gradient. Constant per epoch, and shared by every
    /// camera-1 track in it.
    left_gradient: Arc<Gradient2D>,
    /// Camera 2's reference gradient, the same argument.
    right_gradient: Arc<Gradient2D>,
    /// The prepared camera pair. Triangulation needs the undistortion tables,
    /// and building them is a per-image-size cost, not a per-point one.
    stereo: Stereovision,
    /// Row-major fundamental matrix, for [`epipolar_residual`].
    fundamental: [f32; 9],
}

impl StereoReference {
    /// Measure the correspondence between the two cameras, from the pair itself.
    ///
    /// This is the expensive call -- the epipolar search, the disparity field,
    /// and a refinement per POI -- and it happens once per epoch.
    pub fn measure(
        first_reference: &Arc<Image2D>,
        second_reference: &Arc<Image2D>,
        first_camera: &Calibration,
        second_camera: &Calibration,
        pois: &[Poi2D],
        plan: &Dic2DSPlan,
    ) -> Result<Self> {
        // The search, the parallax field and the refinement are
        // [`measure_reference`]'s. A second implementation here would be a
        // second definition of where a point sits in camera 2, and the
        // difference would show up as a small disagreement in the 3D answer
        // rather than as a bug.
        let measured = measure_reference(
            first_reference,
            second_reference,
            first_camera,
            second_camera,
            pois,
            plan,
        )?;
        let locations: Vec<Point2D> = pois.iter().map(|p| p.location).collect();
        Self::assemble(
            first_reference.clone(),
            second_reference.clone(),
            measured.matches,
            measured.field,
            measured.gradient,
            &locations,
            first_camera,
            second_camera,
        )
    }

    /// Build a reference from a correspondence that is already known.
    ///
    /// A re-reference is not a re-measurement: the frame that becomes the new
    /// reference has just tracked every point in *both* cameras, so `(t1, t2)`
    /// of that frame is the new `(r1, r2)` correspondence.  Re-searching for it
    /// would be paying the epipolar search to rediscover an answer the previous
    /// frame already produced -- and it would rediscover it slightly
    /// differently, which is how a re-reference becomes a visible jump in the
    /// displacement field.
    pub fn from_tracked(
        first_reference: Arc<Image2D>,
        second_reference: Arc<Image2D>,
        matches: Vec<[f32; 3]>,
        field: Option<([f32; 3], [f32; 3])>,
        locations: &[Point2D],
        first_camera: &Calibration,
        second_camera: &Calibration,
    ) -> Result<Self> {
        if matches.len() != locations.len() {
            return Err(CorrError::Other(format!(
                "stereo reference: {} correspondences for {} locations",
                matches.len(),
                locations.len()
            )));
        }
        let left_gradient = Arc::new(Gradient2D::compute(&first_reference));
        Self::assemble(
            first_reference,
            second_reference,
            matches,
            field,
            left_gradient,
            locations,
            first_camera,
            second_camera,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn assemble(
        left: Arc<Image2D>,
        right: Arc<Image2D>,
        matches: Vec<[f32; 3]>,
        field: Option<([f32; 3], [f32; 3])>,
        left_gradient: Arc<Gradient2D>,
        locations: &[Point2D],
        first_camera: &Calibration,
        second_camera: &Calibration,
    ) -> Result<Self> {
        if matches.len() != locations.len() {
            return Err(CorrError::Other(format!(
                "stereo reference: {} correspondences for {} locations",
                matches.len(),
                locations.len()
            )));
        }
        let right_gradient = Arc::new(Gradient2D::compute(&right));

        // Triangulation is the one stage that needs each camera's undistortion
        // table. Nothing before it builds one -- the search works in sensor
        // coordinates and the refinement never leaves them -- and without it
        // every point fails with "outside view 1's calibrated image", an error
        // that reads like bad geometry and is a missing table. The two cameras
        // may differ in size; each is prepared for its own.
        let mut first = first_camera.clone();
        let mut second = second_camera.clone();
        let (w1, h1) = left.dims();
        let (w2, h2) = right.dims();
        first.prepare(h1, w1)?;
        second.prepare(h2, w2)?;
        let stereo = Stereovision::new(first, second)?;
        let fundamental = *stereo.fundamental_matrix();

        // Constrain each correspondence to its epipolar line before anything
        // reads it. See `project_onto_epipolar`: the perpendicular component of
        // a stereo match is not information, and storing it would feed it into
        // the depth through the line's tilt.
        let mut matches = matches;
        for (i, m) in matches.iter_mut().enumerate() {
            if !zncc_is_valid(m[2]) {
                continue;
            }
            if let Some((q, _)) =
                project_onto_epipolar(&fundamental, locations[i], Point2D::new(m[0], m[1]))
            {
                m[0] = q.x;
                m[1] = q.y;
            }
        }

        let mut ref_coor = vec![[f32::NAN; 3]; locations.len()];
        let mut ref_sigma = vec![[f32::NAN; 3]; locations.len()];
        for i in 0..locations.len() {
            let location = locations[i];
            let m = matches[i];
            if !zncc_is_valid(m[2]) {
                continue;
            }
            // `sigma_px = 1` on purpose: what is stored is the geometry factor.
            // The run's noise level is applied at assembly, where the plan is in
            // scope -- and where a caller can change it without rebuilding the
            // reference.
            if let Ok((p, cov)) =
                stereo.reconstruct_with_covariance(location, Point2D::new(m[0], m[1]), 1.0)
            {
                ref_coor[i] = [p.x, p.y, p.z];
                ref_sigma[i] = [
                    cov[0][0].max(0.0).sqrt(),
                    cov[1][1].max(0.0).sqrt(),
                    cov[2][2].max(0.0).sqrt(),
                ];
            }
        }

        Ok(StereoReference {
            left,
            right,
            matches,
            ref_coor,
            ref_sigma,
            field,
            left_gradient,
            right_gradient,
            stereo,
            fundamental,
        })
    }

    /// The correspondence table: camera 2's reference position per POI.
    pub fn matches(&self) -> &[[f32; 3]] {
        &self.matches
    }

    /// Per-axis position uncertainty per pixel of image noise, or `[NaN; 3]`.
    ///
    /// See the field's doc: multiply by `sigma_u` for a standard deviation.
    pub fn ref_sigma(&self) -> &[[f32; 3]] {
        &self.ref_sigma
    }

    /// The triangulated reference position per POI, or `[NaN; 3]`.
    pub fn ref_coor(&self) -> &[[f32; 3]] {
        &self.ref_coor
    }

    /// The disparity field measured from the reference pair, if one was found.
    pub fn field(&self) -> Option<([f32; 3], [f32; 3])> {
        self.field
    }

    /// Camera 1's reference image.
    pub fn left(&self) -> &Arc<Image2D> {
        &self.left
    }

    /// Camera 2's reference image.
    pub fn right(&self) -> &Arc<Image2D> {
        &self.right
    }

    /// How many POIs have a triangulated reference position.
    pub fn reconstructed(&self) -> usize {
        self.ref_coor
            .iter()
            .filter(|p| p.iter().all(|v| v.is_finite()))
            .count()
    }
}

// ---------------------------------------------------------------------------
// The seed
// ---------------------------------------------------------------------------

/// Where a frame's tracking starts.
///
/// The steady state is [`Self::Previous`], and it is the one that makes the
/// pipeline cheap: an IC-GN iteration converges from a seed inside its basin in
/// one or two steps, and a frame's displacement increment is usually well
/// inside that basin.  The other two exist for the frames where it is not --
/// a large increment, a lost lock, or the first frame after a re-reference.
#[derive(Debug, Clone, Copy)]
pub enum TrackSeed<'a> {
    /// Extrapolate each camera's previous shape (first-order: `2p₁ − p₂`).
    ///
    /// The default, and the reason a steady-state frame needs no guess stage at
    /// all.
    Previous,
    /// No dependence on the previous frame: an FFT-CC guess from zero.
    ///
    /// The re-acquisition path. Costs one FFT-CC pass over the lattice, which
    /// is milliseconds, but only where it is asked for.
    Scratch,
    /// Feature-guided affine from supplied keypoint pairs, for camera 1.
    ///
    /// The 自适应 policy's fallback. SIFT's window is the whole image, so it
    /// survives an increment larger than half a subset -- which is exactly the
    /// case where FFT-CC loses every point at once. Camera 2 is seeded from
    /// camera 1's answer rather than given its own SIFT pass: the two views see
    /// the same material point at the same instant, so their displacements
    /// differ only by the change in disparity, which is sub-pixel for an
    /// increment this pipeline is designed around.
    Feature(&'a (Vec<Point2D>, Vec<Point2D>)),
}

// ---------------------------------------------------------------------------
// The sequence
// ---------------------------------------------------------------------------

/// How far the incremental chain has drifted from a direct match to frame 0.
///
/// # The failure this measures
///
/// A sequence answers "how far has this point moved since the first frame" by
/// summing increments, and every increment carries an error. The errors do not
/// cancel: a bias of a thousandth of a pixel per frame is three pixels after
/// three thousand frames, and it looks exactly like the specimen moving. A
/// re-reference does not help -- it re-anchors the *geometry*, not the
/// accumulated answer, and the accumulated answer is what gets reported.
///
/// So the only way to know is to measure it: every `drift_every` frames, match
/// the current image directly against frame 0's and compare. The difference is
/// the accumulated error of the chain, and there is no other way to see it.
///
/// # Reading it
///
/// `median` is the systematic part -- the bias -- and is what a correction
/// would subtract. `rms` is the root-mean-square difference *about zero*, so it
/// carries the bias as well as the scatter: it is the total error of the chain's
/// answer, which is the number that matters when the answer is quoted. A run
/// whose rms grows while its median stays put is a run whose scatter grew -- a
/// lost lock, or speckle that is decorrelating -- rather than one that drifted.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DriftProbe {
    /// The frame the probe ran on.
    pub frame: usize,
    /// Points that matched directly and therefore contributed.
    pub points: usize,
    /// Median `(u, v)` difference between the direct match and the chain, in
    /// pixels. Positive means the chain under-reported the displacement.
    pub median: [f32; 2],
    /// RMS of the difference about zero, in pixels.
    pub rms: f32,
    /// Largest single-point difference, in pixels.
    pub max: f32,
}

/// One frame's result, plus the diagnostics that say whether to believe it.
#[derive(Debug, Clone)]
pub struct StereoFrameReport {
    /// The POIs, in lattice order, with the total 3D displacement since frame 0.
    pub pois: Vec<StereoPoi>,
    /// One entry per stage that ran, in execution order.
    pub stages: Vec<StageReport>,
    /// How many POIs were triangulated.
    pub reconstructed: usize,
    /// Root-mean-square epipolar residual over the reconstructed points, in
    /// pixels.
    ///
    /// The single number to watch on a live run: it is the calibration's error
    /// plus the tracking's, and it does not care how good the speckle looks.  A
    /// run whose residual drifts up is a run whose correspondence is drifting
    /// away from the geometry, which is what a bad calibration or a specimen
    /// that left the calibrated volume looks like before the point count
    /// collapses.
    pub epipolar_rms: f32,
    /// The disparity field the epoch's stereo match was seeded with.
    pub parallax: Option<([f32; 3], [f32; 3])>,
    /// Which frame the current reference was taken at.
    pub reference_frame: usize,
    /// How many points the neighbourhood filter discarded this frame.
    ///
    /// Reported rather than silently subtracted from `reconstructed`, because a
    /// run that drops a fifth of its field every frame is telling the operator
    /// something -- a bad calibration, a specimen that left the volume, or a
    /// threshold set tighter than the noise -- and the point count alone cannot
    /// say which.
    pub outliers: usize,
    /// How many frames the current reference has served, this one included.
    ///
    /// One on the frame a reference was taken at. It is the number that says
    /// whether `refresh_every` is doing what the caller asked: a run configured
    /// for five and reporting one everywhere is re-referencing every frame, and
    /// paying for a stereo match it does not need.
    pub frames_in_epoch: usize,
    /// The accumulated-drift measurement, when one ran this frame.
    pub drift: Option<DriftProbe>,
}

impl StereoFrameReport {
    /// The surface strain's uncertainty, or `None` if no point has one.
    ///
    /// See [`crate::pipeline::Dic2DReport::strain_uncertainty`].
    pub fn strain_uncertainty(&self) -> Option<hicorr_core::poi::StrainUncertainty> {
        hicorr_core::poi::StrainUncertainty::of(self.pois.iter().map(|p| &p.strain_quality))
    }

    /// Median and worst per-axis position standard deviation, in world units.
    ///
    /// The `z` figure is the one to watch: a stereo pair resolves depth through
    /// the disparity, so it is routinely an order of magnitude worse than the
    /// other two, and it is what limits an out-of-plane measurement.
    ///
    /// `None` when no point carries a finite sigma -- a frame that did not
    /// triangulate anything, or a plan whose `sigma_u` is unset.
    pub fn position_uncertainty(&self) -> Option<([f32; 3], [f32; 3])> {
        let mut cols: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for p in &self.pois {
            if p.position_sigma.iter().all(|v| v.is_finite()) {
                for (c, v) in cols.iter_mut().zip(p.position_sigma) {
                    c.push(v);
                }
            }
        }
        if cols[0].is_empty() {
            return None;
        }
        let mut median = [0.0f32; 3];
        let mut worst = [0.0f32; 3];
        for i in 0..3 {
            cols[i].sort_by(f32::total_cmp);
            median[i] = cols[i][cols[i].len() / 2];
            worst[i] = *cols[i].last().unwrap();
        }
        Some((median, worst))
    }
}

/// A stereo sequence: one correspondence, many frames.
pub struct StereoSequence {
    /// The current epoch's stereo match.
    reference: StereoReference,
    /// Where each POI sits in camera 1's reference image.
    ///
    /// Not the lattice the caller supplied: after a re-reference these are the
    /// tracked positions in the new reference frame, which is what keeps the
    /// subset centred on the material point instead of on where it used to be.
    locations: Vec<Point2D>,
    /// Each camera's shape vector as of the previous frame.
    left_shape: Vec<ShapeVector2D>,
    right_shape: Vec<ShapeVector2D>,
    /// Each camera's shape vector as of the frame before that, for the
    /// first-order extrapolation.
    left_previous: Vec<ShapeVector2D>,
    right_previous: Vec<ShapeVector2D>,
    /// Total 3D displacement of each POI since frame 0.
    accumulated: Vec<[f32; 3]>,
    /// `accumulated` at the moment the current epoch began.
    ///
    /// The offset between the epoch's world frame and frame 0's. It is what
    /// keeps `tar_coor - ref_coor == deformation` true across a re-reference.
    epoch_offset: Vec<[f32; 3]>,
    /// Which frame the reference was taken at.
    reference_frame: usize,
    /// How many frames this epoch has served, including the reference frame.
    frames_in_epoch: usize,
    /// The lattice's own spacing, in pixels.
    ///
    /// Estimated from the POI positions rather than taken from the run settings,
    /// because after a re-reference the positions are where the material moved
    /// to and the settings no longer describe them. It sets the neighbourhood
    /// radius of the outlier filter, so it has to describe the lattice that
    /// exists, not the one that was asked for.
    lattice_step: f32,
    /// The neighbour grid the outlier filter queries, rebuilt whenever the
    /// locations change.
    neighbourhood: Option<Neighbourhood>,
    /// Camera 1's image as of the frame this sequence was created at.
    ///
    /// Kept for the drift probe and for nothing else. It is one image per
    /// sequence, not per frame, so the cost is bounded -- and a resumed run
    /// measures drift from where it resumed, which is the only origin it has.
    origin_left: Arc<Image2D>,
    /// Each POI's camera-1 position at that frame.
    origin_locations: Vec<Point2D>,
    /// Total camera-1 in-plane displacement of each POI since that frame.
    ///
    /// The 2D twin of `accumulated`, and needed separately because the drift
    /// probe compares an image-plane quantity: `accumulated` is a 3D
    /// displacement from a triangulation, and subtracting one from the other
    /// would compare a projection with a position.
    left_accumulated: Vec<[f32; 2]>,
    /// `left_accumulated` at the moment the current epoch began.
    left_epoch_offset: Vec<[f32; 2]>,
    /// The most recent drift probe, so a caller that does not ask for one every
    /// frame still has the last answer.
    last_drift: Option<DriftProbe>,
}

impl StereoSequence {
    /// Start an epoch at a measured reference.
    pub fn new(reference: StereoReference, locations: Vec<Point2D>, reference_frame: usize) -> Self {
        let n = locations.len();
        let lattice_step = lattice_step(&locations);
        let neighbourhood = Neighbourhood::build(&locations, lattice_step);
        let origin_left = reference.left.clone();
        let origin_locations = locations.clone();
        StereoSequence {
            reference,
            locations,
            left_shape: vec![ShapeVector2D::ZERO; n],
            right_shape: vec![ShapeVector2D::ZERO; n],
            left_previous: vec![ShapeVector2D::ZERO; n],
            right_previous: vec![ShapeVector2D::ZERO; n],
            accumulated: vec![[0.0; 3]; n],
            epoch_offset: vec![[0.0; 3]; n],
            reference_frame,
            frames_in_epoch: 0,
            lattice_step,
            neighbourhood,
            origin_left,
            origin_locations,
            left_accumulated: vec![[0.0; 2]; n],
            left_epoch_offset: vec![[0.0; 2]; n],
            last_drift: None,
        }
    }

    /// The POIs' positions in the current reference frame, camera 1.
    pub fn locations(&self) -> &[Point2D] {
        &self.locations
    }

    /// Total 3D displacement since frame 0, per POI.
    pub fn accumulated(&self) -> &[[f32; 3]] {
        &self.accumulated
    }

    /// Which frame the reference was taken at.
    pub fn reference_frame(&self) -> usize {
        self.reference_frame
    }

    /// The current epoch's stereo match.
    pub fn reference(&self) -> &StereoReference {
        &self.reference
    }

    /// Correlate one frame.
    ///
    /// Two IC-GN passes and a triangulation. There is no epipolar search here,
    /// and no cross match: the correspondence is the reference's, and both
    /// cameras track it through their own image sequences.
    pub fn track(
        &mut self,
        left_target: &Arc<Image2D>,
        right_target: &Arc<Image2D>,
        plan: &Dic2DSPlan,
        seed: TrackSeed<'_>,
    ) -> Result<StereoFrameReport> {
        plan.validate()?;
        let n = self.locations.len();
        let threshold = plan.zncc_threshold;
        let mut stages = Vec::with_capacity(8);

        // --- the frames have to be the frames this reference was measured on --
        //
        // A target whose size differs from its reference is the wrong file
        // loaded, not a correlation that failed. Without this the refinement
        // would read the border and report every POI as unconverged, which is
        // indistinguishable from bad speckle -- and it would happen once per
        // frame instead of once, here, with the two sizes named.
        let (left_size, right_size) = (self.reference.left.dims(), self.reference.right.dims());
        if left_target.dims() != left_size {
            return Err(CorrError::Other(format!(
                "stereo sequence: camera 1 target size {:?} does not match its reference size {left_size:?}",
                left_target.dims()
            )));
        }
        if right_target.dims() != right_size {
            return Err(CorrError::Other(format!(
                "stereo sequence: camera 2 target size {:?} does not match its reference size {right_size:?}",
                right_target.dims()
            )));
        }

        // --- seeds -------------------------------------------------------
        //
        // Each camera is seeded from *its own* history, not from a shared
        // displacement: the same material point moves by slightly different
        // amounts in the two images, and that difference is the change in
        // disparity -- sub-pixel per frame, but it accumulates if every frame
        // inherits it as an error rather than as a measurement.
        let mut left: Vec<Poi2D> = Vec::with_capacity(n);
        let mut right: Vec<Poi2D> = Vec::with_capacity(n);
        // There is nothing to extrapolate on an epoch's first frame: the shape
        // vectors are zero because no frame has been tracked against *this*
        // reference yet, and a zero seed is not a prediction, it is the absence
        // of one. Measured on a synthetic 176-point scene, a 0.6 px shift with
        // no history lost 71 points to the iteration cap; the same frame with an
        // FFT-CC guess lost none. So the first frame of an epoch takes the guess
        // stage, and only the frames that have a predecessor skip it.
        let extrapolate = matches!(seed, TrackSeed::Previous) && self.frames_in_epoch > 0;
        for i in 0..n {
            let mut l = Poi2D::new(self.locations[i].x, self.locations[i].y);
            let mut r = Poi2D::new(self.reference.matches[i][0], self.reference.matches[i][1]);
            if extrapolate {
                l.deformation = extrapolate_shape(self.left_shape[i], self.left_previous[i]);
                r.deformation = extrapolate_shape(self.right_shape[i], self.right_previous[i]);
            }
            left.push(l);
            right.push(r);
        }

        // --- the guess stage, only when the previous frame cannot supply it --
        if !extrapolate {
            let (kind, keypoints) = match seed {
                TrackSeed::Scratch => (InitialGuess::Fftcc, None),
                TrackSeed::Feature(kp) => (InitialGuess::Feature, Some(kp)),
                // `Previous` with no history: an FFT-CC guess from zero, which
                // is what the first frame of an epoch gets.
                TrackSeed::Previous => (InitialGuess::Fftcc, None),
            };
            run_guess(
                &self.reference.left,
                left_target,
                &mut left,
                Guess {
                    kind,
                    subset_radius: plan.subset_radius,
                    feature_keypoints: keypoints,
                    parallel: plan.parallel,
                },
                &mut stages,
            )?;
            // Camera 2's guess, and it is its own rather than camera 1's.
            //
            // Copying camera 1's answer across looks free and is not: the two
            // views see the same material point move by amounts that differ by
            // the *change in disparity*, which on a converging rig for an 8 mm
            // out-of-plane move is a pixel or two -- and a seed a pixel or two
            // wrong is exactly the seed IC-GN's basin cannot absorb on a fine
            // speckle. Measured on the synthetic 176-point scene below, the
            // inherited seed lost six points to the iteration cap on every
            // frame; each camera guessing for itself lost none.
            //
            // The cost is one FFT-CC pass over camera 2's lattice, and only on
            // the first frame of an epoch -- the steady state seeds from the
            // previous frame and runs no guess at all.
            match keypoints {
                // SIFT keypoints are a property of the pair `(r1, t1)`. There
                // are none for `(r2, t2)` -- computing them is a second SIFT
                // pass, which is 240 ms on a 2448 x 2048 pair -- so camera 2
                // inherits the answer camera 1's SIFT pass found.
                Some(_) => {
                    for (i, l) in left.iter().enumerate() {
                        if zncc_is_valid(l.result.zncc) {
                            right[i].deformation.u = l.deformation.u;
                            right[i].deformation.v = l.deformation.v;
                        }
                    }
                }
                // FFT-CC is per-image and needs nothing from the other camera.
                None => {
                    run_guess(
                        &self.reference.right,
                        right_target,
                        &mut right,
                        Guess {
                            kind: InitialGuess::Fftcc,
                            subset_radius: plan.subset_radius,
                            feature_keypoints: None,
                            parallel: plan.parallel,
                        },
                        &mut stages,
                    )?;
                }
            }
        }

        // --- the two tracks ----------------------------------------------
        run_refinement(
            &self.reference.left,
            left_target,
            &mut left,
            track_refine(plan, "left_track", &self.reference.left_gradient),
            threshold,
            &mut stages,
        )?;
        run_refinement(
            &self.reference.right,
            right_target,
            &mut right,
            track_refine(plan, "right_track", &self.reference.right_gradient),
            threshold,
            &mut stages,
        )?;

        // --- assembly ----------------------------------------------------
        let mut out: Vec<StereoPoi> = Vec::with_capacity(n);
        let mut reconstructed = 0usize;
        let mut residual_sq = 0.0f64;
        let mut residual_count = 0usize;
        let assembly_started = Instant::now();

        for i in 0..n {
            let (l, r) = (&left[i], &right[i]);
            let t1 = Point2D::new(l.location.x + l.deformation.u, l.location.y + l.deformation.v);
            let t2 = Point2D::new(r.location.x + r.deformation.u, r.location.y + r.deformation.v);

            let mut poi = StereoPoi::new(self.locations[i].x, self.locations[i].y);
            // `NaN`, not the origin, until the point is actually triangulated.
            //
            // `StereoPoi::new` zeroes the two coordinate triples, and a zero is a
            // *position*: a point that failed reads as one sitting on the
            // calibration target's origin, which is inside the field of view and
            // therefore looks like a measurement. Nothing downstream can tell
            // the two apart afterwards -- the cloud would plot it, the depth
            // range would include it, and the export would write it.
            //
            // The same argument as `epipolar_residual`'s: "not measured" needs
            // a value that cannot be mistaken for a number, and `NaN` is the one
            // the rest of the workspace already uses for it.
            poi.ref_coor = Point3D::new(f32::NAN, f32::NAN, f32::NAN);
            poi.tar_coor = Point3D::new(f32::NAN, f32::NAN, f32::NAN);
            // The displacement is `NaN` for the same reason, and it is not
            // redundant: the neighbourhood filter and the strain fit both read
            // `deformation`, and a zero there is a measurement of "did not move"
            // -- the most plausible wrong answer there is, because it is what a
            // perfectly good reference frame reports.
            poi.deformation = DisplacementVector3D {
                u: f32::NAN,
                v: f32::NAN,
                w: f32::NAN,
            };
            poi.result.r1r2_zncc = self.reference.matches[i][2];
            poi.result.r1t1_zncc = l.result.zncc;
            poi.result.r2t2_zncc = r.result.zncc;
            // The weaker view. A 3D point is only as good as its worse camera,
            // and this is the figure the rest of the workspace gates on.
            poi.result.r1t2_zncc = l.result.zncc.min(r.result.zncc);
            poi.result.r2_x = self.reference.matches[i][0];
            poi.result.r2_y = self.reference.matches[i][1];
            poi.result.t1_x = t1.x;
            poi.result.t1_y = t1.y;
            poi.result.t2_x = t2.x;
            poi.result.t2_y = t2.y;
            poi.result.epipolar_residual = f32::NAN;

            // The geometric half of the validity test. See the module docs for
            // why it is here: nothing else checks that the two tracks describe
            // the same material point.
            let residual = epipolar_residual(&self.reference.fundamental, t1, t2);
            let quality = poi.result.r1t2_zncc;
            let usable = quality >= threshold
                && residual.is_finite()
                && residual <= plan.epipolar_tolerance;

            let mut advanced = false;
            if usable {
                poi.result.epipolar_residual = residual;
                // The residual above is measured on the *raw* match, which is
                // the diagnostic. The triangulation uses the constrained one:
                // see `project_onto_epipolar`. A match that passed the
                // tolerance moves by less than that tolerance here, so this is
                // a small correction -- and it is exactly the correction that
                // removes the degree of freedom the geometry never had.
                let constrained = project_onto_epipolar(&self.reference.fundamental, t1, t2)
                    .map(|(q, _)| q)
                    .unwrap_or(t2);
                if let Ok(target) = self.reference.stereo.reconstruct(t1, constrained) {
                    let epoch = self.reference.ref_coor[i];
                    if epoch.iter().all(|v| v.is_finite()) {
                        let offset = self.epoch_offset[i];
                        poi.ref_coor = Point3D::new(
                            epoch[0] - offset[0],
                            epoch[1] - offset[1],
                            epoch[2] - offset[2],
                        );
                        poi.tar_coor = target;
                        // Total displacement, not the epoch's increment: the
                        // caller asked for "how far since the first frame", and
                        // the epoch is an implementation detail of how that is
                        // measured.
                        poi.deformation = DisplacementVector3D {
                            u: target.x - epoch[0] + offset[0],
                            v: target.y - epoch[1] + offset[1],
                            w: target.z - epoch[2] + offset[2],
                        };
                        // The reference position's uncertainty, scaled by the
                        // run's assumed per-view noise. It is the *reference*
                        // triangulation that `ref_coor` came from, so it is the
                        // one that describes it -- the target's own covariance
                        // would answer a different question.
                        let g = self.reference.ref_sigma[i];
                        poi.position_sigma = [
                            g[0] * plan.sigma_u,
                            g[1] * plan.sigma_u,
                            g[2] * plan.sigma_u,
                        ];
                        self.accumulated[i] = [
                            poi.deformation.u,
                            poi.deformation.v,
                            poi.deformation.w,
                        ];
                        // The same sum in the image plane, for the drift probe.
                        // It is `l.deformation` -- the left camera's own
                        // tracked offset from the current reference -- plus
                        // whatever the epoch began with, exactly as the 3D
                        // figure is built.
                        self.left_accumulated[i] = [
                            self.left_epoch_offset[i][0] + l.deformation.u,
                            self.left_epoch_offset[i][1] + l.deformation.v,
                        ];
                        reconstructed += 1;
                        residual_sq += (residual as f64) * (residual as f64);
                        residual_count += 1;
                        advanced = true;
                    }
                }
            }

            // The shape advances only where it was measured, and a point that did
            // not advance has its velocity zeroed.  Both halves matter: a
            // rejected answer must not seed the next frame, and a stale trend
            // must not be extrapolated across a gap in the track -- the seed is
            // two frames deep, so one bad frame would otherwise be doubled into
            // the next one's starting point.
            if advanced {
                self.left_previous[i] = self.left_shape[i];
                self.left_shape[i] = l.deformation;
                self.right_previous[i] = self.right_shape[i];
                self.right_shape[i] = r.deformation;
            } else {
                self.left_previous[i] = self.left_shape[i];
                self.right_previous[i] = self.right_shape[i];
            }

            out.push(poi);
        }

        // --- spatial consistency ------------------------------------------
        //
        // The epipolar residual tests the error perpendicular to the epipolar
        // line. A correspondence that locked onto the wrong speckle peak *along*
        // the line passes that test exactly -- it is a valid ray intersection of
        // a different point -- and shows up only as a wrong depth with a
        // ZNCC that can still be 0.99. Nothing per-point can catch it; only the
        // neighbourhood can. See `Dic2DSPlan::outlier_sigma`.
        let before_filter = reconstructed;
        let mut filter_elapsed = std::time::Duration::ZERO;
        let mut outliers: Vec<u32> = Vec::new();
        if plan.outlier_sigma > 0.0 {
            let started = Instant::now();
            outliers = self.outliers(&out, plan.outlier_sigma);
            for &index in &outliers {
                let i = index as usize;
                // The same representation the epipolar test uses for "no
                // position": `NaN` in both coordinate triples. The cloud, the
                // series and the strain fit already skip such a point, so
                // nothing has to learn a second notion of missing.
                out[i].ref_coor = Point3D::new(f32::NAN, f32::NAN, f32::NAN);
                out[i].tar_coor = Point3D::new(f32::NAN, f32::NAN, f32::NAN);
                out[i].deformation = DisplacementVector3D {
                    u: f32::NAN,
                    v: f32::NAN,
                    w: f32::NAN,
                };
                // The shape this frame produced is what the filter just called
                // wrong. Leaving it in place would seed the next frame with a
                // number that was rejected -- and the seed is two frames deep,
                // so the error would be doubled into the frame after.
                self.left_shape[i] = self.left_previous[i];
                self.right_shape[i] = self.right_previous[i];
            }
            reconstructed = reconstructed.saturating_sub(outliers.len());
            filter_elapsed = started.elapsed();
        }

        // The two rows are pushed after the filter so the table adds up: the
        // triangulation row is what the frame ended with, and the outlier row
        // says how many of those the neighbourhood removed. Pushing the
        // triangulation row first left it claiming a count the frame did not
        // report, and an operator adding the rows would find they did not sum to
        // the lattice.
        stages.push(StageReport::for_count(
            "triangulation",
            n,
            reconstructed,
            assembly_started.elapsed(),
        ));
        if plan.outlier_sigma > 0.0 {
            stages.push(StageReport::for_count(
                "outliers",
                before_filter,
                reconstructed,
                filter_elapsed,
            ));
        }

        // --- strain ------------------------------------------------------
        if let Some(s) = &plan.strain {
            let mut strain = Strain::new(s.subregion_radius, s.neighbor_min);
            strain.set_description(s.description);
            strain.set_approximation(s.approximation);
            strain.set_zncc_threshold(threshold);
            strain.prepare_2ds(&out);
            let t0 = Instant::now();
            let fitted = strain.compute_2ds(&mut out);
            stages.push(StageReport::for_strain(out.len(), fitted, t0.elapsed()));
        }

        // The drift probe, before the frame counter moves: the number it is
        // scheduled on is the absolute frame index, and the report's own
        // `frames_in_epoch` has to describe the frame that was just measured.
        let frame = self.reference_frame + self.frames_in_epoch;
        let drift = match plan.drift_every {
            Some(n) if n > 0 && frame % n == 0 => self.probe_drift(left_target, plan, frame),
            _ => None,
        };
        if drift.is_some() {
            self.last_drift = drift;
        }

        self.frames_in_epoch += 1;
        let epipolar_rms = if residual_count == 0 {
            f32::NAN
        } else {
            (residual_sq / residual_count as f64).sqrt() as f32
        };

        Ok(StereoFrameReport {
            pois: out,
            stages,
            reconstructed,
            epipolar_rms,
            parallax: self.reference.field,
            reference_frame: self.reference_frame,
            outliers: outliers.len(),
            frames_in_epoch: self.frames_in_epoch,
            drift,
        })
    }

    /// Match the current camera-1 image directly against the origin's and
    /// report how far the incremental chain has drifted.
    ///
    /// See [`DriftProbe`] for what it measures and why nothing else can.
    ///
    /// # Why this is cheap
    ///
    /// One IC-GN pass over the lattice, seeded from the chain's own answer. The
    /// seed is what makes it cheap: a direct FFT-CC search from zero would cost
    /// a full-image transform, and the chain's answer is already within a few
    /// pixels of the truth -- if it were not, the drift would be the least of
    /// the run's problems. Seeding from it also means the probe converges to the
    /// *nearest* minimum, which is the one that corresponds to the material
    /// point rather than to a neighbouring speckle.
    ///
    /// A seed drawn from the quantity being measured would be circular if the
    /// measurement were a single point. It is not: the probe's answer is a
    /// refinement of the seed against an image the chain never saw, so a biased
    /// chain still converges to an unbiased answer as long as the bias is inside
    /// the basin -- which is the regime where a drift measurement is useful.
    pub fn probe_drift(
        &self,
        left_now: &Arc<Image2D>,
        plan: &Dic2DSPlan,
        frame: usize,
    ) -> Option<DriftProbe> {
        if left_now.dims() != self.origin_left.dims() {
            return None;
        }
        let mut pois: Vec<Poi2D> = self
            .origin_locations
            .iter()
            .zip(&self.left_accumulated)
            .map(|(p, d)| {
                let mut poi = Poi2D::new(p.x, p.y);
                poi.deformation.u = d[0];
                poi.deformation.v = d[1];
                poi
            })
            .collect();

        let mut stages: Vec<StageReport> = Vec::new();
        let (rx, ry) = plan.subset_radius;
        run_refinement(
            &self.origin_left,
            left_now,
            &mut pois,
            Refine {
                label: "drift",
                kind: plan.refinement,
                subset_radius: (rx, ry),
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
        .ok()?;

        // A drift large enough to leave IC-GN's basin is exactly the drift this
        // exists to find, and a probe that reports "nothing" for it would be
        // worse than useless. So when the chain's own answer fails to converge
        // on most of the field, the probe re-seeds from an integer-pixel search:
        // an independent measurement, which is what the comparison needs anyway.
        let converged = pois.iter().filter(|p| p.is_valid()).count();
        if converged * 2 < pois.len() {
            for (poi, d) in pois.iter_mut().zip(&self.left_accumulated) {
                poi.deformation = hicorr_core::poi::ShapeVector2D::ZERO;
                poi.result = Default::default();
                let _ = d;
            }
            run_guess(
                &self.origin_left,
                left_now,
                &mut pois,
                Guess {
                    kind: InitialGuess::Fftcc,
                    subset_radius: (rx, ry),
                    feature_keypoints: None,
                    parallel: plan.parallel,
                },
                &mut stages,
            )
            .ok()?;
            run_refinement(
                &self.origin_left,
                left_now,
                &mut pois,
                Refine {
                    label: "drift_refine",
                    kind: plan.refinement,
                    subset_radius: (rx, ry),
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
            .ok()?;
        }

        let mut du: Vec<f32> = Vec::new();
        let mut dv: Vec<f32> = Vec::new();
        for (poi, chain) in pois.iter().zip(&self.left_accumulated) {
            if !poi.is_valid() {
                continue;
            }
            du.push(poi.deformation.u - chain[0]);
            dv.push(poi.deformation.v - chain[1]);
        }
        if du.is_empty() {
            return None;
        }
        let median = |v: &mut Vec<f32>| {
            v.sort_by(f32::total_cmp);
            v[v.len() / 2]
        };
        let rms = (du
            .iter()
            .chain(dv.iter())
            .map(|v| (v * v) as f64)
            .sum::<f64>()
            / (2 * du.len()) as f64)
            .sqrt() as f32;
        let max = du
            .iter()
            .chain(dv.iter())
            .fold(0.0f32, |a, v| a.max(v.abs()));
        let m = [median(&mut du), median(&mut dv)];
        Some(DriftProbe {
            frame,
            points: du.len(),
            median: m,
            rms,
            max,
        })
    }

    /// The most recent drift probe, if one has run.
    pub fn last_drift(&self) -> Option<DriftProbe> {
        self.last_drift
    }

    /// Move the reference to the frame that was just measured.
    ///
    /// Costs a triangulation pass and two gradient maps -- not an epipolar
    /// search, because the correspondence is the one this frame just produced.
    /// The displacement accumulated so far is preserved, and the new epoch's
    /// world frame is offset from frame 0's by exactly that, so
    /// `tar_coor - ref_coor == deformation` still holds.
    ///
    /// A point that did not reconstruct keeps its previous location and
    /// correspondence. Teleporting it to wherever a failed match landed would
    /// break the lattice's monotonicity, and every neighbour fit after it would
    /// read a hole as a gradient.
    pub fn re_reference(
        &mut self,
        report: &StereoFrameReport,
        left_reference: Arc<Image2D>,
        right_reference: Arc<Image2D>,
        first_camera: &Calibration,
        second_camera: &Calibration,
        threshold: f32,
        frame: usize,
    ) -> Result<()> {
        let n = self.locations.len();
        if report.pois.len() != n {
            return Err(CorrError::Other(format!(
                "stereo sequence: re-reference given {} points for a {n}-point lattice",
                report.pois.len()
            )));
        }
        let mut locations = Vec::with_capacity(n);
        let mut matches = Vec::with_capacity(n);
        for (i, poi) in report.pois.iter().enumerate() {
            // "Tracked" is not enough: a point the outlier filter dropped has
            // good scores and no position, and moving the epoch's origin for it
            // would put its `ref_coor` on a frame it was never measured in.
            let tracked = poi.result.r1t1_zncc >= threshold
                && poi.result.r2t2_zncc >= threshold
                && poi.ref_coor.x.is_finite()
                && poi.ref_coor.z.is_finite();
            if tracked {
                locations.push(Point2D::new(poi.result.t1_x, poi.result.t1_y));
                matches.push([poi.result.t2_x, poi.result.t2_y, poi.result.r2t2_zncc]);
            } else {
                locations.push(self.locations[i]);
                matches.push(self.reference.matches[i]);
            }
        }

        self.reference = StereoReference::from_tracked(
            left_reference,
            right_reference,
            matches,
            self.reference.field,
            &locations,
            first_camera,
            second_camera,
        )?;
        self.locations = locations;
        // The lattice moved with the specimen, so the neighbourhood has to move
        // with it: a grid built from the old positions would query the wrong
        // cells for a field that translated by more than a cell.
        self.lattice_step = lattice_step(&self.locations);
        self.neighbourhood = Neighbourhood::build(&self.locations, self.lattice_step);
        // The new epoch's world frame is where the specimen is now, which is
        // `accumulated` away from frame 0's -- but only for the points that were
        // actually measured this frame. A point that failed kept the previous
        // epoch's location and correspondence, so its reference position is
        // still expressed in the old frame and its offset must stay with it.
        // Advancing it would move a point that did not move, and the error would
        // land in the strain fit as a fake gradient.
        for (i, poi) in report.pois.iter().enumerate() {
            if poi.result.r1t1_zncc >= threshold && poi.result.r2t2_zncc >= threshold {
                self.epoch_offset[i] = self.accumulated[i];
                self.left_epoch_offset[i] = self.left_accumulated[i];
            }
        }
        // A new reference means the shape vectors are measured against a new
        // image; carrying them over would apply the old epoch's offset twice.
        self.left_shape.fill(ShapeVector2D::ZERO);
        self.right_shape.fill(ShapeVector2D::ZERO);
        self.left_previous.fill(ShapeVector2D::ZERO);
        self.right_previous.fill(ShapeVector2D::ZERO);
        self.reference_frame = frame;
        self.frames_in_epoch = 0;
        Ok(())
    }

    /// How many frames the current reference has served.
    pub fn frames_in_epoch(&self) -> usize {
        self.frames_in_epoch
    }
}

/// A copy of the state a frame's tracking advances.
///
/// Exposed because a caller that tries a second seed for the same frame -- the
/// 自适应 SIFT fallback does exactly that -- has to be able to put the sequence
/// back if it prefers the first answer.  Without it, the retry would leave the
/// sequence seeded from a frame it decided not to use, and the damage would
/// surface two frames later as an unexplained lost lock: the temporal seed is
/// two frames deep, so a corrupted shape vector does not show up in the frame
/// that corrupted it.
///
/// Cheap to clone -- four shape vectors and one displacement per POI -- and
/// taken once per frame only when the fallback is enabled.
#[derive(Clone)]
pub struct SequenceState {
    left_shape: Vec<ShapeVector2D>,
    right_shape: Vec<ShapeVector2D>,
    left_previous: Vec<ShapeVector2D>,
    right_previous: Vec<ShapeVector2D>,
    accumulated: Vec<[f32; 3]>,
}

impl StereoSequence {
    /// Capture the state a [`Self::track`] call would advance.
    pub fn snapshot(&self) -> SequenceState {
        SequenceState {
            left_shape: self.left_shape.clone(),
            right_shape: self.right_shape.clone(),
            left_previous: self.left_previous.clone(),
            right_previous: self.right_previous.clone(),
            accumulated: self.accumulated.clone(),
        }
    }

    /// Put the state back to a snapshot.
    ///
    /// The reference and the locations are not part of it: a snapshot is taken
    /// and restored around one frame's tracking, and neither changes inside
    /// one. [`Self::re_reference`] is the operation that changes them, and it is
    /// never undone.
    pub fn restore(&mut self, state: SequenceState) {
        self.left_shape = state.left_shape;
        self.right_shape = state.right_shape;
        self.left_previous = state.left_previous;
        self.right_previous = state.right_previous;
        self.accumulated = state.accumulated;
    }
}

// ---------------------------------------------------------------------------
// Pieces
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Spatial consistency
// ---------------------------------------------------------------------------

/// The floor under the robust deviation, in millimetres.
///
/// A field with no noise has a median absolute deviation of zero, and every
/// rounding difference would then be an outlier. 0.01 mm is 0.003 px of
/// disparity on a 70 mm baseline at 700 mm -- below any real measurement's
/// noise -- so the filter removes gross blunders and leaves the noise alone.
const OUTLIER_FLOOR_MM: f32 = 0.01;

/// How many lattice steps out the neighbourhood reaches.
///
/// Two and a half steps is a 5x5 block of POIs at the centre, which is enough
/// for a median to mean something and small enough that a strain gradient across
/// it stays under the floor above.
const NEIGHBOURHOOD_STEPS: f32 = 2.5;

/// A uniform grid over the lattice, for neighbour queries.
///
/// Built once per epoch rather than per frame: the locations only change when
/// the reference does, and rebuilding a 12 000-cell grid every frame would be
/// paying for the search on every frame of a run whose lattice has not moved.
struct Neighbourhood {
    /// Cell size, which is also the query radius.
    cell: f32,
    min_x: f32,
    min_y: f32,
    cols: usize,
    rows: usize,
    cells: Vec<Vec<u32>>,
}

impl Neighbourhood {
    fn build(locations: &[Point2D], step: f32) -> Option<Self> {
        // Below eight points there is no neighbourhood to speak of, and a
        // non-positive step means the lattice was not a lattice.
        if locations.len() < 8 || !(step > 0.0) {
            return None;
        }
        let cell = (NEIGHBOURHOOD_STEPS * step).max(1.0);
        let (mut min_x, mut min_y) = (f32::INFINITY, f32::INFINITY);
        let (mut max_x, mut max_y) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
        for p in locations {
            min_x = min_x.min(p.x);
            min_y = min_y.min(p.y);
            max_x = max_x.max(p.x);
            max_y = max_y.max(p.y);
        }
        if !min_x.is_finite() || !min_y.is_finite() {
            return None;
        }
        let cols = ((max_x - min_x) / cell).floor() as usize + 1;
        let rows = ((max_y - min_y) / cell).floor() as usize + 1;
        // A lattice whose positions are not where they were claimed would
        // otherwise allocate a grid larger than the image that produced it.
        if cols.saturating_mul(rows) > 4_000_000 {
            return None;
        }
        let mut cells = vec![Vec::new(); cols * rows];
        for (i, p) in locations.iter().enumerate() {
            let cx = (((p.x - min_x) / cell) as usize).min(cols - 1);
            let cy = (((p.y - min_y) / cell) as usize).min(rows - 1);
            cells[cy * cols + cx].push(i as u32);
        }
        Some(Neighbourhood {
            cell,
            min_x,
            min_y,
            cols,
            rows,
            cells,
        })
    }

    /// Every lattice point within one cell of `at`, excluding nothing.
    ///
    /// The distance test is what makes the result a disc rather than the square
    /// of nine cells: a corner point of the 3x3 block is 2.1 cells away, which
    /// would put a neighbour from three lattice steps out into a two-and-a-half
    /// step neighbourhood.
    fn gather(&self, locations: &[Point2D], at: Point2D, out: &mut Vec<u32>) {
        let cx = ((at.x - self.min_x) / self.cell) as isize;
        let cy = ((at.y - self.min_y) / self.cell) as isize;
        let radius_sq = self.cell * self.cell;
        for dy in -1..=1isize {
            let y = cy + dy;
            if y < 0 || y >= self.rows as isize {
                continue;
            }
            for dx in -1..=1isize {
                let x = cx + dx;
                if x < 0 || x >= self.cols as isize {
                    continue;
                }
                for &i in &self.cells[y as usize * self.cols + x as usize] {
                    let p = locations[i as usize];
                    let (ddx, ddy) = (p.x - at.x, p.y - at.y);
                    if ddx * ddx + ddy * ddy <= radius_sq {
                        out.push(i);
                    }
                }
            }
        }
    }
}

/// Whether `value` sits more than `sigma` robust sigmas from the median of
/// `values`.
///
/// Destroys `values`: it is partially sorted to find the median, then turned
/// into deviations to find the median absolute deviation. Both are `O(k)` with
/// `select_nth_unstable`, which matters at 184 161 points: a full sort of every
/// neighbourhood three times over is 128 million comparisons, and this is the
/// difference between a filter that costs 30 ms and one that costs 150.
fn deviates(values: &mut [f32], value: f32, sigma: f32) -> bool {
    let cmp = |a: &f32, b: &f32| a.partial_cmp(b).unwrap_or(Ordering::Equal);
    let mid = values.len() / 2;
    let median = *values.select_nth_unstable_by(mid, cmp).1;
    for v in values.iter_mut() {
        *v = (*v - median).abs();
    }
    let mad = *values.select_nth_unstable_by(mid, cmp).1;
    // 1.4826 makes the median absolute deviation an unbiased estimate of the
    // standard deviation for normally distributed data. The floor is what keeps
    // a noise-free field from rejecting every rounding difference.
    let spread = (1.4826 * mad).max(OUTLIER_FLOOR_MM);
    (value - median).abs() > sigma * spread
}

/// The lattice's own spacing, estimated from the POI positions.
///
/// The median of the positive differences between consecutive sorted `x`
/// coordinates, which for a regular grid is exactly the step and for a grid that
/// has been re-referenced (so its points have moved by a strain field) is still
/// the step, because the median ignores the outliers a displacement introduces.
fn lattice_step(locations: &[Point2D]) -> f32 {
    if locations.len() < 2 {
        return 8.0;
    }
    let mut xs: Vec<f32> = locations.iter().map(|p| p.x).collect();
    xs.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    let mut diffs: Vec<f32> = xs
        .windows(2)
        .map(|w| w[1] - w[0])
        .filter(|d| *d > 1e-3)
        .collect();
    if diffs.is_empty() {
        return 8.0;
    }
    diffs.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    diffs[diffs.len() / 2]
}

impl StereoSequence {
    /// The points whose displacement disagrees with their neighbours.
    ///
    /// See [`Dic2DSPlan::outlier_sigma`] for why this exists at all. The
    /// comparison is on `u`, `v` and `w` rather than on the depth alone: a wrong
    /// correspondence moves the point along the epipolar line, which changes
    /// both the in-plane position and the depth, and the in-plane component is
    /// the larger of the two on a rig with a wide baseline.
    fn outliers(&self, out: &[StereoPoi], sigma: f32) -> Vec<u32> {
        let Some(grid) = &self.neighbourhood else {
            return Vec::new();
        };
        let mut rejected = Vec::new();
        let mut candidates: Vec<u32> = Vec::with_capacity(64);
        let mut u: Vec<f32> = Vec::with_capacity(48);
        let mut v: Vec<f32> = Vec::with_capacity(48);
        let mut w: Vec<f32> = Vec::with_capacity(48);
        for (i, poi) in out.iter().enumerate() {
            // A point with no position was already rejected by the epipolar
            // test. The test is on the *position*, not on the displacement: a
            // point that was never triangulated still carries whatever its
            // construction put there, and judging it by neighbours would both
            // reject a point that is already gone and -- worse -- let it sit in
            // someone else's neighbourhood as a zero.
            if !poi.ref_coor.x.is_finite() {
                continue;
            }
            candidates.clear();
            grid.gather(&self.locations, self.locations[i], &mut candidates);
            u.clear();
            v.clear();
            w.clear();
            for &j in &candidates {
                let j = j as usize;
                if j == i {
                    continue;
                }
                // Same test as above: a neighbour has to have a position to
                // contribute one.
                if !out[j].ref_coor.x.is_finite() {
                    continue;
                }
                let d = out[j].deformation;
                u.push(d.u);
                v.push(d.v);
                w.push(d.w);
            }
            // Fewer than four neighbours is not a neighbourhood: a median of
            // three numbers is the middle one, and a single blunder next door
            // would decide it.
            if u.len() < 4 {
                continue;
            }
            if deviates(&mut u, poi.deformation.u, sigma)
                || deviates(&mut v, poi.deformation.v, sigma)
                || deviates(&mut w, poi.deformation.w, sigma)
            {
                rejected.push(i as u32);
            }
        }
        rejected
    }
}

/// The refinement settings for one camera's track.
fn track_refine(plan: &Dic2DSPlan, label: &'static str, gradient: &Arc<Gradient2D>) -> Refine {
    Refine {
        kind: plan.refinement,
        subset_radius: plan.subset_radius,
        convergence: plan.convergence,
        max_iterations: plan.max_iterations,
        interpolant: plan.interpolant,
        // The stereo plan does not expose a masked subset yet: every stereo
        // stage correlates a square, which is what the reference matches.
        subset_shape: hicorr_core::subset::SubsetShape::Rect,
        parallel: plan.parallel,
        // The reference gradient is constant for the whole epoch, and every
        // track against it reuses it. Computing it per frame was 5.2 ms of a
        // 62 ms frame on a 2448 x 2048 image, twice over now that both cameras
        // track.
        reference_gradient: Some(gradient.clone()),
        label,
    }
}

/// First-order temporal prediction: `2 p₁ − p₂`, with the velocity clamped.
///
/// The extrapolation is worth a third of the iteration count on a smooth ramp
/// and is *harmful* on a frame where the previous answer was noise: doubling a
/// noisy velocity puts the seed outside IC-GN's basin and the point is lost.
/// Four pixels is the clamp -- larger than any increment this pipeline is meant
/// to track, and small enough that a wild extrapolation still lands somewhere
/// the solver can recover from.
fn extrapolate_shape(last: ShapeVector2D, previous: ShapeVector2D) -> ShapeVector2D {
    let step = |a: f32, b: f32| (a - b).clamp(-4.0, 4.0);
    ShapeVector2D {
        u: last.u + step(last.u, previous.u),
        v: last.v + step(last.v, previous.v),
        ux: last.ux + step(last.ux, previous.ux),
        uy: last.uy + step(last.uy, previous.uy),
        vx: last.vx + step(last.vx, previous.vx),
        vy: last.vy + step(last.vy, previous.vy),
        uxx: last.uxx + step(last.uxx, previous.uxx),
        uxy: last.uxy + step(last.uxy, previous.uxy),
        uyy: last.uyy + step(last.uyy, previous.uyy),
        vxx: last.vxx + step(last.vxx, previous.vxx),
        vxy: last.vxy + step(last.vxy, previous.vxy),
        vyy: last.vyy + step(last.vyy, previous.vyy),
    }
}

/// Distance, in pixels, from `p2` to the epipolar line of `p1`.
///
/// The line is `F · [p1, 1]ᵀ = (a, b, c)`, and the distance from a point is
/// `|a·x + b·y + c| / √(a² + b²)`.
///
/// # The distortion caveat, inherited
///
/// `F` is strictly defined on *undistorted* coordinates and this applies it to
/// raw image coordinates, exactly as [`hicorr_stereo::epipolar::EpipolarSearch`]
/// does -- see the note on its fundamental matrix.  The difference is a
/// fraction of a pixel away from the frame centre (0.005 px at the centre of a
/// 640x512 frame, 0.17 px at the corner), which is small against the tolerance
/// this feeds.  Undistorting first would be more correct and would cost a table
/// lookup per point per frame; the tolerance absorbs the difference, and the
/// residual is reported so a caller can see it rather than trust it.
///
/// Returns `NaN` for a degenerate line, which is what a point on a camera's
/// optical axis produces. A caller must treat that as "not measured", not as
/// "measured zero".
fn epipolar_residual(f: &[f32; 9], p1: Point2D, p2: Point2D) -> f32 {
    let a = f[0] * p1.x + f[1] * p1.y + f[2];
    let b = f[3] * p1.x + f[4] * p1.y + f[5];
    let c = f[6] * p1.x + f[7] * p1.y + f[8];
    let norm = (a * a + b * b).sqrt();
    if !norm.is_finite() || norm <= f32::EPSILON {
        return f32::NAN;
    }
    let distance = (a * p2.x + b * p2.y + c).abs() / norm;
    if distance.is_finite() {
        distance
    } else {
        f32::NAN
    }
}

/// Project a view-2 point onto the epipolar line its view-1 partner defines.
///
/// Returns the projected point and the signed distance it moved, in pixels.
/// `None` for a degenerate line, which a point on the camera's optical axis
/// produces.
///
/// # Why a match should be projected rather than trusted
///
/// A stereo correspondence is measured with two degrees of freedom, but the
/// geometry only admits one: given `p1`, its partner must lie on a line. The
/// component perpendicular to that line is therefore not information about the
/// point -- it is the calibration's error, the lens model's approximation, and
/// the tracker's noise, and it is precisely the direction in which the disparity
/// is *not* measured. Keeping it does not make the reconstruction more accurate;
/// it feeds noise into the depth through whatever the epipolar line's tilt
/// allows.
///
/// Projecting is the constrained maximum-likelihood estimate: minimise the
/// distance to the observation subject to lying on the constraint. That it also
/// removes a degree of freedom -- and with it the variance that goes with it --
/// is the same statement counted differently.
///
/// The distance it returns is the diagnostic. A projection that moves a point
/// more than a fraction of a pixel is saying the match was wrong, and the caller
/// should reject rather than project; that decision belongs to the caller,
/// because the threshold is a property of the calibration.
fn project_onto_epipolar(f: &[f32; 9], p1: Point2D, p2: Point2D) -> Option<(Point2D, f32)> {
    let a = f[0] * p1.x + f[1] * p1.y + f[2];
    let b = f[3] * p1.x + f[4] * p1.y + f[5];
    let c = f[6] * p1.x + f[7] * p1.y + f[8];
    let norm2 = a * a + b * b;
    if !norm2.is_finite() || norm2 <= f32::EPSILON {
        return None;
    }
    // `d` is the signed distance: positive on one side of the line, negative on
    // the other, and the sign is what makes "which way did it move" answerable.
    let d = (a * p2.x + b * p2.y + c) / norm2;
    if !d.is_finite() {
        return None;
    }
    let q = Point2D::new(p2.x - a * d, p2.y - b * d);
    let moved = d * norm2.sqrt();
    Some((q, moved))
}

#[cfg(test)]
mod tests {
    use super::*;
    use hicorr_stereo::calibration::{CameraExtrinsics, CameraIntrinsics};

    /// Two cameras with a 70 mm baseline, both looking down +Z.
    ///
    /// The same rig `hicorr-stereo`'s own tests use, so a failure here and a
    /// failure there are the same failure.
    fn rig() -> (Calibration, Calibration) {
        let mut i = CameraIntrinsics::new();
        i.fx = 2400.0;
        i.fy = 2400.0;
        i.fs = 0.0;
        i.cx = 640.0;
        i.cy = 512.0;

        let mut left = CameraExtrinsics::new();
        left.tx = 0.0;
        let mut right = CameraExtrinsics::new();
        right.tx = -70.0;

        let mut c1 = Calibration::new(i, left).expect("camera 1");
        let mut c2 = Calibration::new(i, right).expect("camera 2");
        c1.prepare(1024, 1280).expect("prepare 1");
        c2.prepare(1024, 1280).expect("prepare 2");
        (c1, c2)
    }

    /// A point that lies exactly on its epipolar line has a zero residual.
    ///
    /// Built by triangulating a pair, projecting the result back through both
    /// cameras with their projection matrices, and asking the residual about
    /// the projected pair -- which is a correspondence the geometry itself
    /// produced, so the answer must be zero to within float error.
    #[test]
    fn a_true_correspondence_sits_on_its_epipolar_line() {
        let (c1, c2) = rig();
        let stereo = Stereovision::new(c1.clone(), c2.clone()).expect("stereovision");
        let f = *stereo.fundamental_matrix();

        let a = Point2D::new(600.0, 500.0);
        let b = Point2D::new(520.0, 505.0);
        let world = stereo.reconstruct(a, b).expect("triangulate");

        // The projection matrices are `K [R | t]` with the translation folded
        // in, so the fourth column is what makes the homogeneous divide work.
        let p1 = &c1.projection_matrix;
        let p2 = &c2.projection_matrix;
        let homog = |p: &[f32; 12], x: Point3D| {
            let h = [
                p[0] * x.x + p[1] * x.y + p[2] * x.z + p[3],
                p[4] * x.x + p[5] * x.y + p[6] * x.z + p[7],
                p[8] * x.x + p[9] * x.y + p[10] * x.z + p[11],
            ];
            Point2D::new(h[0] / h[2], h[1] / h[2])
        };
        let u1 = homog(p1, world);
        let u2 = homog(p2, world);

        let residual = epipolar_residual(&f, u1, u2);
        assert!(
            residual.is_finite() && residual < 0.05,
            "a geometric correspondence should sit on its line, got {residual} px"
        );
    }

    /// The position uncertainty is a geometry factor, and depth is the axis it
    /// is worst on.
    ///
    /// This is the number the pipeline multiplies by `sigma_u` to fill
    /// `StereoPoi::position_sigma`, so what it has to be is: finite, positive,
    /// and much larger along `z` than in the image plane. A rig whose depth
    /// factor were comparable to its in-plane factor would be one with an
    /// enormous baseline, and the assertion would be wrong rather than the code
    /// -- but this rig is a normal one, and the ratio is the whole reason a
    /// stereo measurement's out-of-plane strain is worse than its in-plane.
    #[test]
    fn the_position_uncertainty_is_a_geometry_factor_worst_in_depth() {
        let (c1, c2) = rig();
        let stereo = Stereovision::new(c1, c2).expect("stereovision");
        let (_, cov) = stereo
            .reconstruct_with_covariance(
                Point2D::new(600.0, 500.0),
                Point2D::new(520.0, 505.0),
                1.0,
            )
            .expect("triangulate");
        let sigma = [
            cov[0][0].max(0.0).sqrt(),
            cov[1][1].max(0.0).sqrt(),
            cov[2][2].max(0.0).sqrt(),
        ];
        assert!(
            sigma.iter().all(|v| v.is_finite() && *v > 0.0),
            "geometry factors must be finite and positive: {sigma:?}"
        );
        assert!(
            sigma[2] > 5.0 * sigma[0].max(sigma[1]),
            "depth should be much worse than the plane: {sigma:?}"
        );

        // Linear in the assumed noise, which is what lets the pipeline keep the
        // factor and apply `sigma_u` later.
        let (_, cov2) = stereo
            .reconstruct_with_covariance(
                Point2D::new(600.0, 500.0),
                Point2D::new(520.0, 505.0),
                3.0,
            )
            .expect("triangulate");
        let ratio = cov2[2][2].max(0.0).sqrt() / sigma[2];
        assert!(
            (ratio - 3.0).abs() < 1e-3,
            "tripling sigma_u should triple the sigma, got {ratio:.4}"
        );
    }

    /// Projection is idempotent on the line and exact off it.
    #[test]
    fn projection_lands_on_the_epipolar_line() {
        let (c1, c2) = rig();
        let stereo = Stereovision::new(c1, c2).expect("stereovision");
        let f = *stereo.fundamental_matrix();
        let p1 = Point2D::new(600.0, 500.0);

        // A point already on the line does not move. The line is obtained by
        // projecting one, because an arbitrary coordinate is not on it.
        let anywhere = Point2D::new(520.0, 505.0);
        let (on, first) = project_onto_epipolar(&f, p1, anywhere).expect("a line");
        let (same, moved) = project_onto_epipolar(&f, p1, on).expect("a line");
        assert!(moved.abs() < 1e-3, "a point on the line moved {moved} px");
        assert!((same.x - on.x).abs() < 1e-3 && (same.y - on.y).abs() < 1e-3);

        // The distance the first projection moved is the point's distance to
        // the line, which is what `epipolar_residual` reports.
        let before = epipolar_residual(&f, p1, anywhere);
        assert!(
            (before - first.abs()).abs() < 1e-3,
            "the residual {before} and the projection {first} must agree"
        );

        // Displacing by a known amount perpendicular to the line moves the
        // projection by exactly that amount.
        let a = f[0] * p1.x + f[1] * p1.y + f[2];
        let b = f[3] * p1.x + f[4] * p1.y + f[5];
        let n = (a * a + b * b).sqrt();
        let three_off = Point2D::new(on.x + 3.0 * a / n, on.y + 3.0 * b / n);
        let (back, moved) = project_onto_epipolar(&f, p1, three_off).expect("a line");
        assert!(
            (moved.abs() - 3.0).abs() < 0.02,
            "three pixels off moved {moved}"
        );
        assert!((back.x - on.x).abs() < 0.02 && (back.y - on.y).abs() < 0.02);
    }

    /// The perpendicular component of a correspondence carries no depth, and
    /// projecting removes it from the position.
    ///
    /// Two claims, and they are the whole case for the projection:
    ///
    /// 1. Perturbing a correspondence *perpendicular* to the epipolar line does
    ///    not change the reconstructed depth. This rig's epipolar lines are
    ///    horizontal, so the perpendicular direction is vertical, and vertical
    ///    image motion is not disparity. The unconstrained triangulation
    ///    therefore cannot extract depth from that error -- and it should not be
    ///    given the chance to extract anything else from it either.
    ///
    /// 2. It *does* move the reconstructed point in the plane, which is an error
    ///    with no information behind it. Projecting removes it: the projected
    ///    reconstruction is closer to the truth in 3D than the raw one.
    #[test]
    fn projecting_the_correspondence_removes_a_noise_only_component() {
        let (c1, c2) = rig();
        let stereo = Stereovision::new(c1.clone(), c2.clone()).expect("stereovision");
        let f = *stereo.fundamental_matrix();

        let truth = Point3D::new(0.0, 0.0, 700.0);
        let project = |calib: &Calibration, x: Point3D| -> Point2D {
            let p = &calib.projection_matrix;
            let h = [
                p[0] * x.x + p[1] * x.y + p[2] * x.z + p[3],
                p[4] * x.x + p[5] * x.y + p[6] * x.z + p[7],
                p[8] * x.x + p[9] * x.y + p[10] * x.z + p[11],
            ];
            Point2D::new(h[0] / h[2], h[1] / h[2])
        };
        let p1 = project(&c1, truth);
        let p2 = project(&c2, truth);

        // One pixel along the line's normal -- the direction that is not
        // disparity on this rig.
        let a = f[0] * p1.x + f[1] * p1.y + f[2];
        let b = f[3] * p1.x + f[4] * p1.y + f[5];
        let norm = (a * a + b * b).sqrt();
        let perturbed = Point2D::new(p2.x + a / norm, p2.y + b / norm);

        let raw = stereo.reconstruct(p1, perturbed).expect("triangulate");
        let (q, _) = project_onto_epipolar(&f, p1, perturbed).expect("a line");
        let snapped = stereo.reconstruct(p1, q).expect("triangulate");

        let dist = |p: Point3D| {
            ((p.x - truth.x).powi(2) + (p.y - truth.y).powi(2) + (p.z - truth.z).powi(2)).sqrt()
        };
        let raw_err = dist(raw);
        let snapped_err = dist(snapped);
        assert!(
            snapped_err < raw_err * 0.2,
            "projection should remove the noise-only part: raw {raw_err:.4} mm, snapped {snapped_err:.4} mm"
        );
        // Claim 1: the depth was never affected, which is why the projection is
        // safe. If this ever fails the rig has changed and the argument above
        // needs re-deriving, not the assertion relaxing.
        assert!(
            (raw.z - truth.z).abs() < 0.01,
            "perpendicular error moved the depth to {} (truth {})",
            raw.z,
            truth.z
        );
    }

    /// A point several pixels off the line is reported as several pixels off.
    #[test]
    fn a_wrong_correspondence_is_measured_not_hidden() {
        let (c1, c2) = rig();
        let stereo = Stereovision::new(c1, c2).expect("stereovision");
        let f = *stereo.fundamental_matrix();
        let p1 = Point2D::new(600.0, 500.0);
        // Two pixels of vertical error on a line that is nearly horizontal.
        let residual = epipolar_residual(&f, p1, Point2D::new(520.0, 507.0));
        assert!(
            residual.is_finite() && residual > 1.0,
            "a two-pixel miss must read as more than a pixel, got {residual}"
        );
    }

    /// The extrapolation never moves the seed further than its clamp.
    #[test]
    fn extrapolation_is_clamped() {
        let last = ShapeVector2D {
            u: 10.0,
            ..ShapeVector2D::ZERO
        };
        let previous = ShapeVector2D {
            u: 0.0,
            ..ShapeVector2D::ZERO
        };
        let seed = extrapolate_shape(last, previous);
        assert!(
            (seed.u - 14.0).abs() < 1e-6,
            "a 10 px step must be clamped to 4, got {}",
            seed.u
        );
    }

    /// The neighbourhood is a disc of two and a half lattice steps, and it
    /// includes the point it is asked about.
    ///
    /// The grid is the filter's only data structure, and an off-by-one in the
    /// cell indexing would either drop a row of neighbours or query the wrong
    /// block entirely -- both of which still produce a plausible-looking answer
    /// and a filter that quietly stops working.
    #[test]
    fn the_neighbourhood_is_a_disc_of_two_and_a_half_steps() {
        let mut locations = Vec::new();
        for j in 0..5 {
            for i in 0..5 {
                locations.push(Point2D::new(i as f32 * 10.0, j as f32 * 10.0));
            }
        }
        let grid = Neighbourhood::build(&locations, 10.0).expect("a 5x5 lattice");

        // Centre (20, 20) on a 10 px lattice, with a 25 px radius: the 3x3 block
        // (9 points, the furthest at 14.1 px), the four axial points at 20 px,
        // and the eight "knight" points at 22.4 px. That is 21. The four
        // corners at 28.3 px are outside, which is the difference between a disc
        // and the square of nine cells.
        let mut out = Vec::new();
        grid.gather(&locations, locations[12], &mut out);
        assert_eq!(out.len(), 21, "centre neighbourhood: {out:?}");
        assert!(out.contains(&12), "the query must include the point itself");
        // The corners are the only four the radius excludes.
        for corner in [0u32, 4, 20, 24] {
            assert!(
                !out.contains(&corner),
                "corner {corner} is 28.3 px away and must be outside a 25 px disc"
            );
        }

        // A corner sees its own quadrant only.
        out.clear();
        grid.gather(&locations, locations[0], &mut out);
        assert_eq!(out.len(), 8, "corner neighbourhood: {out:?}");
    }

    /// A gross blunder is flagged; noise is not.
    ///
    /// The floor is what makes this test meaningful: a field with a spread of
    /// 0.002 mm has a robust sigma of 0.003 mm, and a threshold at four of those
    /// would flag every rounding difference. The 0.01 mm floor is what keeps the
    /// filter from eating a good measurement.
    #[test]
    fn a_gross_blunder_is_flagged_and_noise_is_not() {
        let spread = [0.0f32, 0.001, -0.001, 0.002, -0.002, 0.0];
        let mut noise = spread.to_vec();
        assert!(
            !deviates(&mut noise, 0.0015, 4.0),
            "1.5 um against a 1 um spread is noise, not a blunder"
        );
        let mut blunder = spread.to_vec();
        assert!(
            deviates(&mut blunder, 0.5, 4.0),
            "0.5 mm against a 1 um spread must be flagged"
        );
    }

    /// A field with no spread at all rejects nothing.
    ///
    /// This is the case a naive implementation gets wrong: the median absolute
    /// deviation is zero, so the threshold is zero and every point whose value
    /// differs in the last bit is an outlier. The floor exists for this.
    #[test]
    fn a_uniform_field_rejects_nothing() {
        let mut flat = vec![0.25f32; 9];
        assert!(!deviates(&mut flat, 0.25, 4.0));
        let mut almost = vec![0.25f32; 9];
        assert!(
            !deviates(&mut almost, 0.250_001, 4.0),
            "a rounding difference is not an outlier"
        );
    }

    /// The step estimate is the median gap between sorted coordinates.
    #[test]
    fn the_lattice_step_is_the_median_gap() {
        let mut locations = Vec::new();
        for j in 0..4 {
            for i in 0..4 {
                locations.push(Point2D::new(i as f32 * 8.0, j as f32 * 8.0));
            }
        }
        assert!((lattice_step(&locations) - 8.0).abs() < 1e-4);
        // A displacement that moved the points keeps the step: the median
        // ignores what a strain field does to the differences.
        for p in locations.iter_mut() {
            p.x += 0.3;
        }
        assert!((lattice_step(&locations) - 8.0).abs() < 1e-4);
    }

    /// A shape that did not change extrapolates to itself.
    #[test]
    fn a_stationary_point_keeps_its_seed() {
        let shape = ShapeVector2D {
            u: 3.0,
            v: -2.0,
            ..ShapeVector2D::ZERO
        };
        let seed = extrapolate_shape(shape, shape);
        assert!((seed.u - 3.0).abs() < 1e-6 && (seed.v + 2.0).abs() < 1e-6);
    }
}
