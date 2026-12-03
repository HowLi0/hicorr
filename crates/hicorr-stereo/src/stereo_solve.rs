//! Solving a stereo rig: where the second camera is, and whether the pair agrees.
//!
//! # The shape of the problem
//!
//! A single camera's calibration gives ten numbers that describe the lens and
//! one pose per view that describes where the *target* was.  A rig needs three
//! more things, and they are not simply the two cameras' answers concatenated:
//!
//! * where camera 2 is relative to camera 1 -- six numbers, not two poses;
//! * the two cameras' intrinsics, which are *better* constrained together than
//!   apart, because the same 3D target must project into both consistently;
//! * a number that says whether the pair agrees, which neither camera's own
//!   report can produce.
//!
//! That last one is the point of the module.  Two cameras can each fit their own
//! views to a hundredth of a pixel and still disagree about where the rays are,
//! because each is free to explain its own images with its own intrinsics.  Only
//! the epipolar residual -- how far the correspondence in camera 2 is from the
//! line camera 1's ray predicts -- measures the disagreement, and only
//! triangulating a point back into space proves the rig is right.
//!
//! # Conventions
//!
//! Camera 1 sits at the origin with no rotation, so camera 2's pose *is* the
//! relative pose.  That is not an arbitrary choice: it is the convention
//! [`crate::calibration::fundamental_matrix`] and
//! [`crate::stereovision::Stereovision`] already use, and it means a solved rig
//! goes into the triangulation code without a conversion in between.
//!
//! # Scale comes from the target
//!
//! The relative pose is fully determined by the target's *known* dimensions: a
//! target whose spacing is 26 mm is 26 mm, and the baseline that makes the two
//! images consistent with that is a length in millimetres.  Get the spacing
//! wrong and the rig is wrong by the same factor -- which is why the target's
//! dimensions are a calibration input and not a detail.

use hicorr_core::error::{CorrError, Result};
use hicorr_core::linalg::mat_mul;
use hicorr_core::point::{Point2D, Point3D};

use crate::calibration::{
    fundamental_matrix, rotation_matrix_f64, rotation_matrix_from_vector, undistort_point,
    Calibration, CameraExtrinsics, CameraIntrinsics,
};
use crate::refine::{refine_least_squares, CalibOptions, RefineOptions};
use crate::solve::{
    project_f64, rotation_vector, solve, solve_with, CalibrationReport, Solution, View, MIN_POINTS,
    MIN_VIEWS,
};

/// Ten refined intrinsics per camera: `fx fy fs cx cy k1 k2 k3 p1 p2`.
/// One camera's refined intrinsics: `[fx, fy, cx, cy, k1, k2, p1, p2, k3, fs]`.
///
/// The first nine are `cv::calibrateCamera`'s set in OpenCV's order -- `k1 k2 p1
/// p2 k3`, not `k1 k2 k3 p1 p2`. The tenth is the skew, which OpenCV holds at
/// zero and this solver does not; see `solve::INTRINSICS` for why.
const INTRINSICS: usize = 10;
/// Six pose parameters: `tx ty tz rx ry rz`.
const POSE: usize = 6;
/// Where the relative rotation starts in the parameter vector.
const ROTATION_AT: usize = 2 * INTRINSICS;
/// Where the per-view poses start.
const POSES_AT: usize = ROTATION_AT + 6;

/// One moment in time: the target, seen by both cameras at once.
///
/// The three slices are parallel, so `first[i]` and `second[i]` are the two
/// observations of `object[i]`.  Keeping them in one type is what makes it
/// impossible to pair the wrong two points by reordering one slice and not the
/// other -- and a mispaired stereo correspondence is not a small error, it is a
/// different point in space.
#[derive(Debug, Clone, PartialEq)]
pub struct StereoView {
    object: Vec<Point3D>,
    first: Vec<Point2D>,
    second: Vec<Point2D>,
}

impl StereoView {
    /// Pair one view's observations.
    pub fn new(object: Vec<Point3D>, first: Vec<Point2D>, second: Vec<Point2D>) -> Result<Self> {
        if first.len() != object.len() || second.len() != object.len() {
            return Err(CorrError::Other(format!(
                "a stereo view needs one observation per target point in each camera: {} points, {} in camera 1, {} in camera 2",
                object.len(),
                first.len(),
                second.len()
            )));
        }
        if object.len() < MIN_POINTS {
            return Err(CorrError::InsufficientPoints {
                found: object.len(),
                required: MIN_POINTS,
            });
        }
        Ok(StereoView {
            object,
            first,
            second,
        })
    }

    /// The target points, in millimetres.
    pub fn object(&self) -> &[Point3D] {
        &self.object
    }

    /// Where camera 1 saw them.
    pub fn first(&self) -> &[Point2D] {
        &self.first
    }

    /// Where camera 2 saw them.
    pub fn second(&self) -> &[Point2D] {
        &self.second
    }

    /// Correspondences in this view.
    pub fn len(&self) -> usize {
        self.object.len()
    }

    /// True when there is nothing to solve.
    pub fn is_empty(&self) -> bool {
        self.object.is_empty()
    }

    /// The target as camera 1 saw it, ready for [`crate::solve::solve`].
    pub fn first_view(&self) -> Result<View> {
        View::new(self.object.clone(), self.first.clone())
    }

    /// The target as camera 2 saw it.
    pub fn second_view(&self) -> Result<View> {
        View::new(self.object.clone(), self.second.clone())
    }
}

/// How well the rig explains the observations it came from.
///
/// Both halves matter and neither implies the other: a rig can fit each camera
/// beautifully and still place the two cameras wrongly relative to each other,
/// and the epipolar number is the only one of these that notices.
#[derive(Debug, Clone, PartialEq)]
pub struct StereoReport {
    /// Root-mean-square reprojection error over every observation in both
    /// cameras, in pixels: the root mean square of the per-point distance
    /// `sqrt(dx^2 + dy^2)`, which is the definition OpenCV reports.
    pub rms: f32,
    /// The same per camera, `[camera 1, camera 2]`.
    pub per_camera_rms: [f32; 2],
    /// Per view, `[camera 1, camera 2]`, in the order the views were given.
    pub per_view_rms: Vec<[f32; 2]>,
    /// The largest distance, in camera 2's pixels, between a correspondence and
    /// the epipolar line its partner in camera 1 predicts.
    ///
    /// This is the number the per-camera reports cannot give.  It is a distance
    /// rather than the algebraic `x2^T F x1`, which has no units and changes
    /// with where in the frame the point is, and it is measured after
    /// undistorting both observations, which is what the constraint is written
    /// for.
    pub worst_epipolar: f32,
    /// Views solved.
    pub views: usize,
    /// Correspondences used, counted once per view.
    pub points: usize,
    /// Views whose reprojection error stands out from the rest, by the same
    /// relative test as [`crate::solve::CalibrationReport::suspect_views`].
    ///
    /// A view is judged by the *worse* of its two cameras: a frame that is bad
    /// in one camera still needs re-shooting, and averaging would let the good
    /// camera hide it.
    pub suspect_views: Vec<usize>,
}

/// How far each observation of one view is from where the rig puts it.
///
/// The three lists are parallel and as long as the view, so `first[j]`,
/// `second[j]` and `epipolar[j]` are all statements about correspondence `j`.
/// [`StereoReport`] is these numbers summarised.
///
/// This is the diagnostic a rig is *judged* by rather than merely scored: two
/// views can share a root-mean-square error and be wrong in completely
/// different ways -- one bent systematically across the frame and one with a
/// single point off by a millimetre -- and only the list tells them apart.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ViewResiduals {
    /// Camera 1: the distance from each observation to where the rig projects
    /// the target point, in pixels.
    pub first: Vec<f32>,
    /// Camera 2, likewise.
    pub second: Vec<f32>,
    /// Camera 2: the distance from each observation to the epipolar line its
    /// partner in camera 1 predicts, in pixels.
    pub epipolar: Vec<f32>,
}

impl ViewResiduals {
    /// Correspondences in this view.
    pub fn len(&self) -> usize {
        self.first.len()
    }

    /// True when the view held nothing.
    pub fn is_empty(&self) -> bool {
        self.first.is_empty()
    }
}

/// A solved stereo rig.
///
/// Camera 1 is at the origin, so [`Self::second`] carries the relative pose.
#[derive(Debug, Clone)]
pub struct Rig {
    /// The primary camera, at the origin.
    pub first: Calibration,
    /// The secondary camera, at the relative pose.
    pub second: Calibration,
    /// Each camera calibrated on its own, before the two were tied together.
    ///
    /// The stereo refinement moves both cameras' intrinsics, so the numbers in
    /// `first`/`second` are not "what camera 1 measures" -- they are what the
    /// pair measures together. An operator checking a lens against its
    /// specification, or asking whether one camera's frames are the bad ones,
    /// needs the single-camera answer, and it exists at exactly one point in
    /// this function: between the two `solve` calls below and the joint
    /// refinement. Kept rather than discarded because the window shows it.
    pub mono: [MonoCalibration; 2],
    /// The target's pose in each view, in camera 1's frame.
    ///
    /// These describe where the *target* was, not where a camera is, so they are
    /// not part of the rig -- but a per-view diagnostic is impossible without
    /// them, and recomputing them from the report would be guesswork.
    pub poses: Vec<CameraExtrinsics>,
    /// How well the rig explains its observations.
    pub report: StereoReport,
    /// Point by point, per view, in view order -- the numbers [`Self::report`]
    /// summarises.
    ///
    /// Carried out of the solve rather than recomputed by a caller because
    /// recomputing it means rebuilding camera 2's pose from the relative pose,
    /// and a second copy of that composition is a second chance to get the
    /// frame wrong.  It is measured once, by the solver's own residual pass,
    /// and the report is derived from that same measurement.
    pub residuals: Vec<ViewResiduals>,
}

/// One camera calibrated from its own frames alone.
///
/// The intrinsics are the ones the single-camera solve found; the report is its
/// reprojection error, overall and per view. This is the "单目标定" step every
/// stereo calibration starts from, made visible instead of being an internal
/// initial guess.
#[derive(Debug, Clone)]
pub struct MonoCalibration {
    pub intrinsics: CameraIntrinsics,
    pub report: CalibrationReport,
}

impl Rig {
    /// The relative pose, as a row-major rotation and a translation.
    ///
    /// The rotation takes a point in camera-1 coordinates to camera-2
    /// coordinates, which is the direction OpenCV's `R` and `T` are defined in.
    pub fn relative(&self) -> ([f32; 9], [f32; 3]) {
        (self.second.rotation_matrix, self.second.translation_vector)
    }

    /// The baseline: the distance between the two optical centres, in
    /// millimetres.
    ///
    /// The number an operator measures with a ruler, and therefore the one worth
    /// showing them next to the solve.
    pub fn baseline(&self) -> f32 {
        let t = &self.second.translation_vector;
        (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt()
    }
}

/// Solve a rig from views of a target that both cameras saw.
pub fn solve_rig(views: &[StereoView]) -> Result<Rig> {
    solve_rig_with(views, RefineOptions::default(), CalibOptions::default())
}

/// One frame's candidate extrinsics, and how well they explain that frame.
#[derive(Debug, Clone)]
pub struct FrameCandidate {
    /// Index into the views the solve was given.
    pub view: usize,
    /// Camera 1 to camera 2, row-major.
    pub rotation: [f32; 9],
    pub translation: [f32; 3],
    /// Stereo reprojection RMS of this frame alone, in pixels.
    pub rms: f32,
    /// Each camera's own reprojection RMS on this frame, in pixels.
    pub left_rms: f32,
    pub right_rms: f32,
}

/// What the two-step solve decided, for the window to show.
#[derive(Debug, Clone)]
pub struct MonoFirstReport {
    /// Per input view: did it survive the threshold?
    pub kept: Vec<bool>,
    /// One entry per surviving view, in view order.
    pub candidates: Vec<FrameCandidate>,
    /// Which candidate the rig's extrinsics came from.
    pub chosen: usize,
    /// The per-camera reprojection error a frame had to stay under.
    pub threshold: f32,
}

impl MonoFirstReport {
    /// The view index the rig's extrinsics were taken from.
    pub fn chosen_view(&self) -> Option<usize> {
        self.candidates.get(self.chosen).map(|c| c.view)
    }
}

/// The two-step rig: each camera alone, bad frames dropped, one frame's
/// extrinsics kept.
///
/// # The pipeline, and why it is this one
///
/// 1. Each camera is calibrated from its own frames (`solve_with`), giving that
///    lens's intrinsics and one target pose per frame.
/// 2. A frame whose reprojection error exceeds `threshold` in *either* camera is
///    dropped, and the two cameras are re-solved on what is left. A frame is a
///    pair here: a stereo correspondence needs both sides, so one bad side
///    disqualifies it.
/// 3. With the intrinsics now fixed, every surviving frame yields a relative
///    pose on its own: `R = R2 R1ᵀ`, `t = t2 - R t1`. No averaging -- a frame
///    either saw the rig correctly or it did not.
/// 4. The frame whose two cameras reproject the target best *is* the answer.
///
/// This is a different estimator from OpenCV's joint `stereoCalibrate`, not a
/// variation on it. The joint refinement pools every frame into one
/// optimisation, so a single badly-placed frame pulls the intrinsics as well as
/// the extrinsics; here the intrinsics never see the extrinsics, and the
/// extrinsics come from the one frame that needs no defending. What it gives up
/// is averaging: the noise of one frame is the noise of the answer.
pub fn solve_rig_mono_first(
    views: &[StereoView],
    threshold: f32,
    options: RefineOptions,
    calib: CalibOptions,
) -> Result<(Rig, MonoFirstReport)> {
    if views.len() < MIN_VIEWS {
        return Err(CorrError::InsufficientPoints {
            found: views.len(),
            required: MIN_VIEWS,
        });
    }
    if !(threshold.is_finite() && threshold > 0.0) {
        return Err(CorrError::Other(format!(
            "the reprojection threshold must be a positive number of pixels, got {threshold}"
        )));
    }

    let mut keep = vec![true; views.len()];
    let mut alive: Vec<usize> = (0..views.len()).collect();
    let mut first_solution: Option<Solution> = None;
    let mut second_solution: Option<Solution> = None;
    // Four rounds is three chances to drop a frame that only looked good before
    // its neighbours were removed. Past that the set is stable or the folder is
    // not a calibration.
    for _round in 0..4 {
        alive = (0..views.len()).filter(|i| keep[*i]).collect();
        let first_views: Vec<View> = alive
            .iter()
            .map(|i| views[*i].first_view())
            .collect::<Result<_>>()?;
        let second_views: Vec<View> = alive
            .iter()
            .map(|i| views[*i].second_view())
            .collect::<Result<_>>()?;
        let first_round = solve_with(&first_views, options, calib)?;
        let second_round = solve_with(&second_views, options, calib)?;

        let mut dropped = 0;
        for (k, &i) in alive.iter().enumerate() {
            // A view the solver could not report on is a view it did not use.
            let e1 = first_round
                .report
                .per_view_rms
                .get(k)
                .copied()
                .unwrap_or(f32::INFINITY);
            let e2 = second_round
                .report
                .per_view_rms
                .get(k)
                .copied()
                .unwrap_or(f32::INFINITY);
            if e1 > threshold || e2 > threshold {
                keep[i] = false;
                dropped += 1;
            }
        }
        first_solution = Some(first_round);
        second_solution = Some(second_round);
        if dropped == 0 {
            break;
        }
        if alive.len() - dropped < MIN_VIEWS {
            return Err(CorrError::Other(format!(
                "重投影误差超过 {threshold:.3} px 的帧太多：只剩 {} 对，至少需要 {MIN_VIEWS} 对。\
                 阈值放宽一点，或者重新拍标定板。",
                alive.len() - dropped
            )));
        }
    }
    let first_solution =
        first_solution.ok_or_else(|| CorrError::Other("单目标定没有结果".to_string()))?;
    let second_solution =
        second_solution.ok_or_else(|| CorrError::Other("单目标定没有结果".to_string()))?;

    // Every surviving frame proposes its own relative pose.
    let mut candidates = Vec::with_capacity(alive.len());
    for (k, &i) in alive.iter().enumerate() {
        let p1 = *first_solution
            .poses
            .get(k)
            .ok_or_else(|| CorrError::Other(format!("第 {i} 对没有位姿")))?;
        let p2 = *second_solution
            .poses
            .get(k)
            .ok_or_else(|| CorrError::Other(format!("第 {i} 对没有位姿")))?;
        let (rotation, translation) = relative_pose(&p1, &p2);
        let params = rig_parameters(
            &first_solution.intrinsics,
            &second_solution.intrinsics,
            rotation,
            translation,
            std::slice::from_ref(&p1),
        );
        let residuals = measure(std::slice::from_ref(&views[i]), &split_rig(&params, 1))?;
        let report = summarise(&residuals);
        candidates.push(FrameCandidate {
            view: i,
            rotation,
            translation,
            rms: report.rms,
            left_rms: first_solution
                .report
                .per_view_rms
                .get(k)
                .copied()
                .unwrap_or(f32::NAN),
            right_rms: second_solution
                .report
                .per_view_rms
                .get(k)
                .copied()
                .unwrap_or(f32::NAN),
        });
    }
    let chosen = candidates
        .iter()
        .enumerate()
        .min_by(|a, b| {
            a.1.rms
                .partial_cmp(&b.1.rms)
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .map(|(i, _)| i)
        .ok_or_else(|| CorrError::Other("没有可用的图像对".to_string()))?;

    // The rig is the winner's extrinsics and the two cameras' own intrinsics.
    let best = &candidates[chosen];
    let pose = first_solution.poses[chosen];
    let params = rig_parameters(
        &first_solution.intrinsics,
        &second_solution.intrinsics,
        best.rotation,
        best.translation,
        std::slice::from_ref(&pose),
    );
    let residuals = measure(std::slice::from_ref(&views[best.view]), &split_rig(&params, 1))?;
    let report = summarise(&residuals);

    let first = Calibration::new(first_solution.intrinsics, CameraExtrinsics::new())?;
    let second = Calibration::new(
        second_solution.intrinsics,
        extrinsics_of(&best.rotation, &best.translation),
    )?;
    let mono = [
        MonoCalibration {
            intrinsics: first_solution.intrinsics,
            report: first_solution.report.clone(),
        },
        MonoCalibration {
            intrinsics: second_solution.intrinsics,
            report: second_solution.report.clone(),
        },
    ];
    let rig = Rig {
        first,
        second,
        mono,
        poses: vec![pose],
        report,
        residuals,
    };
    Ok((
        rig,
        MonoFirstReport {
            kept: keep,
            candidates,
            chosen,
            threshold,
        },
    ))
}

/// [`solve_rig`] with explicit refinement settings and held parameters.
pub fn solve_rig_with(
    views: &[StereoView],
    options: RefineOptions,
    calib: CalibOptions,
) -> Result<Rig> {
    if views.len() < MIN_VIEWS {
        return Err(CorrError::InsufficientPoints {
            found: views.len(),
            required: MIN_VIEWS,
        });
    }

    // Each camera on its own, to place the target against each of them.  This is
    // only a starting point -- the joint refinement below is what produces the
    // answer -- but nothing in a set of two-camera views says where one camera
    // is relative to the other until each has been placed against the target.
    let first_views: Vec<View> = views
        .iter()
        .map(StereoView::first_view)
        .collect::<Result<_>>()?;
    let second_views: Vec<View> = views
        .iter()
        .map(StereoView::second_view)
        .collect::<Result<_>>()?;
    let first_solution = solve(&first_views)?;
    let second_solution = solve(&second_views)?;

    let (rotation, translation) =
        average_relative_pose(&first_solution.poses, &second_solution.poses)?;

    let start = rig_parameters(
        &first_solution.intrinsics,
        &second_solution.intrinsics,
        rotation,
        translation,
        &first_solution.poses,
    );
    // Both cameras share one flag set, which is what OpenCV's stereoCalibrate
    // does: the two lenses are usually the same model, and a flag that held only
    // one camera's principal point would be a statement about the *solver* rather
    // than about the hardware.
    let fixed = {
        let mut mask = calib.fixed(2);
        mask.resize(start.len(), false);
        mask
    };
    let fitted = refine_least_squares(start, |p| rig_residuals(p, views), options, &fixed)?;

    let rig = split_rig(&fitted, views.len());
    let first = Calibration::new(rig.first, CameraExtrinsics::new())?;
    let second = Calibration::new(
        rig.second,
        extrinsics_of(&narrow3x3(&rig.rotation), &narrow3(&rig.translation)),
    )?;
    // Measured once; the report is derived from the measurement rather than
    // computed beside it, so the summary and the per-point lists cannot be
    // answers to slightly different questions.
    let residuals = measure(views, &rig)?;
    let report = summarise(&residuals);

    Ok(Rig {
        first,
        second,
        mono: [
            MonoCalibration {
                intrinsics: first_solution.intrinsics,
                report: first_solution.report,
            },
            MonoCalibration {
                intrinsics: second_solution.intrinsics,
                report: second_solution.report,
            },
        ],
        poses: rig.poses,
        report,
        residuals,
    })
}

/// Where camera 2 is, given both cameras' poses against the same target.
///
/// # The derivation, because the sign is easy to get wrong
///
/// A target point `X` lands at `X1 = R1 X + t1` in camera 1 and `X2 = R2 X + t2`
/// in camera 2.  Eliminating `X`:
///
/// ```text
/// X2 = R2 R1^T (X1 - t1) + t2 = (R2 R1^T) X1 + (t2 - R2 R1^T t1)
/// ```
///
/// so `R = R2 R1^T` and `t = t2 - R t1`.  Note that `t` is *not* `t2 - t1`:
/// the translation lives in camera 2's rotated frame, and using the difference
/// of the two target translations gives a baseline whose direction is right
/// only when the cameras are parallel.
pub fn relative_pose(first: &CameraExtrinsics, second: &CameraExtrinsics) -> ([f32; 9], [f32; 3]) {
    let r1 = rotation_matrix_from_vector([first.rx, first.ry, first.rz]);
    let r2 = rotation_matrix_from_vector([second.rx, second.ry, second.rz]);
    let rotation = mat_mul(&r2, &transpose3(&r1));
    let t1 = [first.tx, first.ty, first.tz];
    let rotated = mat_vec3(&rotation, &t1);
    (
        rotation,
        [
            second.tx - rotated[0],
            second.ty - rotated[1],
            second.tz - rotated[2],
        ],
    )
}

/// The average of several estimates of the same rotation.
///
/// # Why the matrices are not simply averaged
///
/// The elementwise mean of two rotation matrices is not a rotation.  It is the
/// midpoint of the chord rather than of the arc, its determinant is less than
/// one, and it is not orthogonal -- feeding it on as though it were a rotation
/// produces a rig that is slightly non-rigid, which is exactly the kind of error
/// a reprojection RMS cannot see.
///
/// The mean is therefore taken in the tangent space, which is the standard
/// construction: map every estimate into the tangent space at the current guess
/// with `log(R^T R_i)`, average those vectors, step by `exp` of the mean, and
/// repeat.  Three or four iterations converge for estimates within tens of
/// degrees of each other, which is what per-view estimates of one rig are.  It
/// is not a global mean for estimates spread over more than a half turn, and no
/// per-view rig estimate ever is.
pub fn average_rotations(rotations: &[[f32; 9]]) -> Result<[f32; 9]> {
    let Some(&first) = rotations.first() else {
        return Err(CorrError::Other("no rotations to average".to_string()));
    };

    let mut mean = first;
    for _ in 0..20 {
        let mut sum = [0.0f32; 3];
        for r in rotations {
            let offset = rotation_vector(&mat_mul(&transpose3(&mean), r));
            sum[0] += offset[0];
            sum[1] += offset[1];
            sum[2] += offset[2];
        }
        let n = rotations.len() as f32;
        let step = [sum[0] / n, sum[1] / n, sum[2] / n];
        if (step[0] * step[0] + step[1] * step[1] + step[2] * step[2]).sqrt() < 1e-7 {
            break;
        }
        mean = mat_mul(&mean, &rotation_matrix_from_vector(step));
    }

    // The result has to be a rotation and not merely close to one: repeated
    // `f32` matrix products drift, and this value is about to be written to a
    // file that validates orthonormality.  Round-tripping through the
    // axis-angle form rebuilds it exactly.
    Ok(rotation_matrix_from_vector(rotation_vector(&mean)))
}

// -- the joint refinement ---------------------------------------------------

/// The relative pose from two sets of per-view poses.
fn average_relative_pose(
    first: &[CameraExtrinsics],
    second: &[CameraExtrinsics],
) -> Result<([f32; 9], [f32; 3])> {
    if first.len() != second.len() || first.is_empty() {
        return Err(CorrError::Other(format!(
            "{} poses in camera 1 against {} in camera 2",
            first.len(),
            second.len()
        )));
    }

    let rotations: Vec<[f32; 9]> = first
        .iter()
        .zip(second)
        .map(|(a, b)| relative_pose(a, b).0)
        .collect();
    let rotation = average_rotations(&rotations)?;

    // With the rotation fixed, every view gives the same translation, so the
    // mean over views is the estimate -- and using the *averaged* rotation here
    // rather than each view's own is what keeps the two consistent.
    let mut sum = [0.0f32; 3];
    for (a, b) in first.iter().zip(second) {
        let rotated = mat_vec3(&rotation, &[a.tx, a.ty, a.tz]);
        sum[0] += b.tx - rotated[0];
        sum[1] += b.ty - rotated[1];
        sum[2] += b.tz - rotated[2];
    }
    let n = first.len() as f32;
    Ok((rotation, [sum[0] / n, sum[1] / n, sum[2] / n]))
}

/// The refinement's parameters, at the width the refinement works in.
///
/// The rig's rotation and translation are `f64`, and that is load-bearing
/// rather than tidy.  Camera 2's pose is composed as `R t1 + t`, where both
/// terms are of order the working distance and their sum is what the projection
/// divides by; composing that in `f32` rounds the finite-difference step away --
/// `5.6e-6` on `t_z` disappears into the `6.1e-5` resolution of a sum near 693
/// -- and the parameter then looks *exactly* unobservable, which is how this
/// was found: the refinement refused every rig with "a flat direction in the
/// normal equations".  The narrowed copies are made once, at the end, for the
/// caller.
///
/// The two `CameraIntrinsics` stay `f32` because their steps survive it: a
/// focal length of 1600 is perturbed by `1.6e-3` and `f32` resolves it to
/// `1.2e-4`, and a distortion coefficient of `-0.12` is perturbed by `1.1e-7`
/// against a resolution of `1.5e-8`.
struct RigParams {
    first: CameraIntrinsics,
    second: CameraIntrinsics,
    /// Camera 1 to camera 2, row-major.
    rotation: [f64; 9],
    /// The same in camera 2's rotated frame.
    translation: [f64; 3],
    /// The target's pose in each view, in camera 1's frame.
    poses: Vec<CameraExtrinsics>,
}

/// Where camera 2 sits, given camera 1's pose and the rig.
///
/// `X2 = R X1 + t` with `X1 = R1 X + t1` gives `R R1` and `R t1 + t`.
fn compose(
    rotation: &[f64; 9],
    translation: &[f64; 3],
    r1: &[f64; 9],
    t1: &[f64; 3],
) -> ([f64; 9], [f64; 3]) {
    let rotated = mat_vec3_f64(rotation, t1);
    (
        mat_mul_f64(rotation, r1),
        [
            rotated[0] + translation[0],
            rotated[1] + translation[1],
            rotated[2] + translation[2],
        ],
    )
}

fn rig_parameters(
    first: &CameraIntrinsics,
    second: &CameraIntrinsics,
    rotation: [f32; 9],
    translation: [f32; 3],
    poses: &[CameraExtrinsics],
) -> Vec<f64> {
    let mut p = Vec::with_capacity(POSES_AT + poses.len() * POSE);
    for intrinsics in [first, second] {
        p.extend_from_slice(&[
            intrinsics.fx as f64,
            intrinsics.fy as f64,
            intrinsics.cx as f64,
            intrinsics.cy as f64,
            intrinsics.k1 as f64,
            intrinsics.k2 as f64,
            intrinsics.p1 as f64,
            intrinsics.p2 as f64,
            intrinsics.k3 as f64,
            intrinsics.fs as f64,
        ]);
    }
    let axis_angle = rotation_vector(&rotation);
    p.extend_from_slice(&[
        axis_angle[0] as f64,
        axis_angle[1] as f64,
        axis_angle[2] as f64,
    ]);
    p.extend_from_slice(&[
        translation[0] as f64,
        translation[1] as f64,
        translation[2] as f64,
    ]);
    for pose in poses {
        p.extend_from_slice(&[
            pose.tx as f64,
            pose.ty as f64,
            pose.tz as f64,
            pose.rx as f64,
            pose.ry as f64,
            pose.rz as f64,
        ]);
    }
    p
}

fn split_rig(p: &[f64], views: usize) -> RigParams {
    let intrinsics = |at: usize| CameraIntrinsics {
        fx: p[at] as f32,
        fy: p[at + 1] as f32,
        cx: p[at + 2] as f32,
        cy: p[at + 3] as f32,
        k1: p[at + 4] as f32,
        k2: p[at + 5] as f32,
        p1: p[at + 6] as f32,
        p2: p[at + 7] as f32,
        k3: p[at + 8] as f32,
        fs: p[at + 9] as f32,
        // Not refined: only ultra-wide lenses make the rational denominator
        // identifiable, and adding it elsewhere trades real signal for noise.
        k4: 0.0,
        k5: 0.0,
        k6: 0.0,
        // Not refined either: the solver fits a pinhole, and a Scheimpflug
        // adapter or a telecentric lens has to be characterised separately.
        scheimpflug: [0.0, 0.0],
        telecentric: false,
    };
    let rotation = rotation_matrix_f64([p[ROTATION_AT], p[ROTATION_AT + 1], p[ROTATION_AT + 2]]);
    let translation = [p[ROTATION_AT + 3], p[ROTATION_AT + 4], p[ROTATION_AT + 5]];
    let poses = (0..views)
        .map(|i| {
            let at = POSES_AT + i * POSE;
            CameraExtrinsics {
                tx: p[at] as f32,
                ty: p[at + 1] as f32,
                tz: p[at + 2] as f32,
                rx: p[at + 3] as f32,
                ry: p[at + 4] as f32,
                rz: p[at + 5] as f32,
            }
        })
        .collect();
    RigParams {
        first: intrinsics(0),
        second: intrinsics(INTRINSICS),
        rotation,
        translation,
        poses,
    }
}

/// Every observation's reprojection error, in the order the refinement wants it.
///
/// Camera 2's pose is *derived* from camera 1's and the rig rather than carried
/// as its own parameters.  That is the whole difference between fitting a rig
/// and fitting two cameras: with a pose per camera per view, the relative pose
/// is unconstrained and the two cameras drift apart, each explaining its own
/// images perfectly.
fn rig_residuals(p: &[f64], views: &[StereoView]) -> Vec<f64> {
    let rig = split_rig(p, views.len());
    let mut out = Vec::with_capacity(views.len() * MIN_POINTS * 4);

    for (index, view) in views.iter().enumerate() {
        let pose = rig.poses[index];
        let r1 = rotation_matrix_f64([pose.rx as f64, pose.ry as f64, pose.rz as f64]);
        let t1 = [pose.tx as f64, pose.ty as f64, pose.tz as f64];
        let (r2, t2) = compose(&rig.rotation, &rig.translation, &r1, &t1);

        for ((object, a), b) in view.object().iter().zip(view.first()).zip(view.second()) {
            let (qx, qy) = project_f64(&rig.first, &r1, &t1, *object);
            out.push(qx - a.x as f64);
            out.push(qy - a.y as f64);
            let (qx, qy) = project_f64(&rig.second, &r2, &t2, *object);
            out.push(qx - b.x as f64);
            out.push(qy - b.y as f64);
        }
    }
    out
}

// -- measuring --------------------------------------------------------------

/// Measure a rig against the observations it came from, point by point.
///
/// The one place the residual of a rig is computed.  [`summarise`] is defined
/// over this, so the RMS in the report and the lists a caller plots are the
/// same measurement -- and the two things that are easy to get wrong here (the
/// composition of camera 2's pose, and undistorting before measuring the
/// epipolar constraint) are written once.
fn measure(views: &[StereoView], rig: &RigParams) -> Result<Vec<ViewResiduals>> {
    if views.len() != rig.poses.len() {
        return Err(CorrError::Other(format!(
            "{} views but {} poses",
            views.len(),
            rig.poses.len()
        )));
    }
    let first_camera = Calibration::new(rig.first, CameraExtrinsics::new())?;
    let second_camera = Calibration::new(
        rig.second,
        extrinsics_of(&narrow3x3(&rig.rotation), &narrow3(&rig.translation)),
    )?;
    // Camera 1 is at the origin, which is the convention this expression needs.
    let f = fundamental_matrix(&first_camera, &second_camera)?;

    let mut out = Vec::with_capacity(views.len());
    for (view, pose) in views.iter().zip(&rig.poses) {
        let r1 = rotation_matrix_f64([pose.rx as f64, pose.ry as f64, pose.rz as f64]);
        let t1 = [pose.tx as f64, pose.ty as f64, pose.tz as f64];
        let (r2, t2) = compose(&rig.rotation, &rig.translation, &r1, &t1);

        let mut row = ViewResiduals {
            first: Vec::with_capacity(view.len()),
            second: Vec::with_capacity(view.len()),
            epipolar: Vec::with_capacity(view.len()),
        };
        for ((object, a), b) in view.object().iter().zip(view.first()).zip(view.second()) {
            let (qx, qy) = project_f64(&rig.first, &r1, &t1, *object);
            row.first.push(hypot(qx - a.x as f64, qy - a.y as f64));

            let (qx, qy) = project_f64(&rig.second, &r2, &t2, *object);
            row.second.push(hypot(qx - b.x as f64, qy - b.y as f64));

            // The constraint is written for undistorted coordinates.  Measuring
            // it on the raw observations would charge the rig for the lens: a
            // target that fills the frame is bent by about half a pixel at its
            // corners, and a rig that is exactly right would come back reporting
            // that much disagreement between the cameras.
            row.epipolar.push(epipolar_distance(
                &f,
                undistort_point(&rig.first, *a),
                undistort_point(&rig.second, *b),
            ));
        }
        out.push(row);
    }
    Ok(out)
}

/// Summarise per-point residuals into the report a caller reads.
///
/// The RMS is the root mean square of the per-point distance, which is what
/// OpenCV reports -- see [`crate::solve`]'s `summarise`, which carries the same
/// definition and the note about what it used to be.
fn summarise(residuals: &[ViewResiduals]) -> StereoReport {
    let mut per_view = Vec::with_capacity(residuals.len());
    let mut per_camera = [0.0f64; 2];
    let mut total = 0.0f64;
    let mut terms = 0usize;
    let mut points = 0usize;
    let mut worst_epipolar = 0.0f32;

    for row in residuals {
        let mut acc = [0.0f64; 2];
        for r in &row.first {
            acc[0] += squared(*r as f64);
        }
        for r in &row.second {
            acc[1] += squared(*r as f64);
        }
        for e in &row.epipolar {
            worst_epipolar = worst_epipolar.max(*e);
        }

        let n = row.len() as f64;
        let rms = |acc: f64| {
            if n > 0.0 {
                (acc / n).sqrt() as f32
            } else {
                0.0
            }
        };
        per_view.push([rms(acc[0]), rms(acc[1])]);
        per_camera[0] += acc[0];
        per_camera[1] += acc[1];
        total += acc[0] + acc[1];
        terms += row.len() * 2;
        points += row.len();
    }

    // `terms` counts one squared error per camera per correspondence, so one
    // camera holds half of them.  Dividing by the square root of that instead
    // of by the count itself gives the RMS of the RMS, which is a smaller
    // number that looks like a better calibration.
    let per_camera_terms = terms as f64 / 2.0;
    let overall = |acc: f64, n: f64| {
        if n > 0.0 {
            (acc / n).sqrt() as f32
        } else {
            0.0
        }
    };
    let worst_per_view: Vec<f32> = per_view.iter().map(|v| v[0].max(v[1])).collect();
    StereoReport {
        rms: overall(total, terms as f64),
        per_camera_rms: [
            overall(per_camera[0], per_camera_terms),
            overall(per_camera[1], per_camera_terms),
        ],
        per_view_rms: per_view,
        worst_epipolar,
        views: residuals.len(),
        points,
        suspect_views: crate::solve::suspect_views(&worst_per_view),
    }
}

/// The length of a 2-D residual, in `f64`.
fn hypot(dx: f64, dy: f64) -> f32 {
    (dx * dx + dy * dy).sqrt() as f32
}

/// The distance, in camera 2's pixels, from `b` to the epipolar line `F a`.
///
/// Both points are **undistorted** sensor coordinates, which is what the
/// constraint `x2^T F x1 = 0` is written for; [`fundamental_matrix`] is
/// `inv(K2)^T [t]_x R inv(K1)`, so a line it produces is already in camera 2's
/// sensor frame.
///
/// Dividing by the line's norm is what makes this a distance.  The algebraic
/// residual `b^T F a` is scaled by the line's own normalisation, so the same
/// geometric error reads as a different number depending on where in the frame
/// it happens -- which makes it useless as a threshold.
fn epipolar_distance(f: &[f32; 9], a: Point2D, b: Point2D) -> f32 {
    let lx = f[0] * a.x + f[1] * a.y + f[2];
    let ly = f[3] * a.x + f[4] * a.y + f[5];
    let lc = f[6] * a.x + f[7] * a.y + f[8];
    let norm = (lx * lx + ly * ly).sqrt();
    if norm < 1e-12 {
        return 0.0;
    }
    ((b.x * lx + b.y * ly + lc) / norm).abs()
}

fn extrinsics_of(rotation: &[f32; 9], translation: &[f32; 3]) -> CameraExtrinsics {
    let r = rotation_vector(rotation);
    CameraExtrinsics {
        tx: translation[0],
        ty: translation[1],
        tz: translation[2],
        rx: r[0],
        ry: r[1],
        rz: r[2],
    }
}

fn squared(v: f64) -> f64 {
    v * v
}

/// Narrow a rotation to the width [`Calibration`] carries.
fn narrow3x3(m: &[f64; 9]) -> [f32; 9] {
    let mut out = [0.0f32; 9];
    for (o, v) in out.iter_mut().zip(m) {
        *o = *v as f32;
    }
    out
}

/// Narrow a translation to the width [`Calibration`] carries.
fn narrow3(v: &[f64; 3]) -> [f32; 3] {
    [v[0] as f32, v[1] as f32, v[2] as f32]
}

/// `a * b` for row-major 3x3s, in `f64`.
fn mat_mul_f64(a: &[f64; 9], b: &[f64; 9]) -> [f64; 9] {
    let mut out = [0.0f64; 9];
    for r in 0..3 {
        for c in 0..3 {
            out[r * 3 + c] = a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c];
        }
    }
    out
}

/// `m * v` for a row-major 3x3, in `f64`.
fn mat_vec3_f64(m: &[f64; 9], v: &[f64; 3]) -> [f64; 3] {
    [
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
        m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
        m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
    ]
}

/// `m * v` for a row-major 3x3.
fn mat_vec3(m: &[f32; 9], v: &[f32; 3]) -> [f32; 3] {
    [
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
        m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
        m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
    ]
}

/// The transpose of a row-major 3x3, which for a rotation is its inverse.
fn transpose3(m: &[f32; 9]) -> [f32; 9] {
    [m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calibration::CameraIntrinsics;
    use crate::solve::planar_grid;
    use crate::stereovision::Stereovision;

    const ROWS: usize = 5;
    const COLS: usize = 6;
    const SPACING: f32 = 26.0;
    const WIDTH: usize = 640;
    const HEIGHT: usize = 512;
    const VIEWS: usize = 6;

    /// Where the second camera is relative to the first.
    ///
    /// Camera 1 sits at the origin looking along `+z`, so this is the rig
    /// exactly as [`solve_rig`] reports it: `R` takes camera-1 coordinates to
    /// camera-2 coordinates and `t` is the offset expressed in camera 2's own
    /// rotated frame.  Camera 2's optical centre is therefore at `-R^T t`, about
    /// 80 mm along `+x` with a few degrees of toe-in -- the geometry of a real
    /// pair on a bar, not two cameras looking the same way.
    ///
    /// The baseline is 80 mm against a 700 mm working distance, a ratio near
    /// 1:9.  Closer pairs see more of the target in both frames; wider ones
    /// triangulate depth better.  This one is set by what the fixture can keep
    /// inside *both* images, and the fixture asserts that rather than trusting
    /// it.
    const BASELINE: f32 = 80.0;
    const DISTANCE: f32 = 700.0;
    /// Half the baseline over the distance: the angle that puts the target's
    /// centre on camera 2's optical axis.
    const TOE_IN: f32 = 0.0571;
    const RIG_ROTATION: [f32; 3] = [0.008, TOE_IN, 0.012];
    /// `-R * (BASELINE, 0, 0)`, which is where `t` comes from.
    const RIG_TRANSLATION: [f32; 3] = [-79.87, -1.0, 4.57];

    /// The primary camera: 1600 px focal length on a 640x512 sensor, with the
    /// mild barrel distortion of a real short lens.
    fn first_camera() -> CameraIntrinsics {
        CameraIntrinsics {
            fx: 1600.0,
            fy: 1600.0,
            fs: 0.0,
            cx: 320.0,
            cy: 256.0,
            k1: -0.12,
            k2: 0.03,
            p1: 1.0e-3,
            p2: -1.2e-3,
            ..CameraIntrinsics::new()
        }
    }

    /// The secondary camera is a *different* camera.
    ///
    /// Two identical lenses in a rig is a coincidence, and a solver that quietly
    /// assumed it would pass every test written with one camera's parameters.
    fn second_camera() -> CameraIntrinsics {
        CameraIntrinsics {
            fx: 1584.0,
            fy: 1590.0,
            fs: 0.6,
            cx: 312.0,
            cy: 262.0,
            k1: -0.105,
            k2: 0.026,
            p1: -0.8e-3,
            p2: 0.9e-3,
            ..CameraIntrinsics::new()
        }
    }

    /// Both cameras, with their undistortion maps built so the fixture can
    /// refuse to place a point outside either image.
    fn cameras() -> (Calibration, Calibration) {
        let mut first = Calibration::new(first_camera(), CameraExtrinsics::new()).unwrap();
        let mut second = Calibration::new(
            second_camera(),
            extrinsics_of(&rotation_matrix_from_vector(RIG_ROTATION), &RIG_TRANSLATION),
        )
        .unwrap();
        first.prepare(HEIGHT, WIDTH).unwrap();
        second.prepare(HEIGHT, WIDTH).unwrap();
        (first, second)
    }

    /// Project a world point the way [`Calibration`] does, with the pose given
    /// per view.
    ///
    /// Deliberately *not* routed through [`crate::solve::project`], the model
    /// the solver itself uses: a fixture that renders with the same code it is
    /// testing can only ever agree with itself.  This is the chain
    /// [`Stereovision::reconstruct`] will have to undo, and the assertion is
    /// what keeps the fixture honest about the two cameras' much smaller shared
    /// field of view.
    fn render(cam: &Calibration, r: &[f32; 9], t: &[f32; 3], p: Point3D) -> Point2D {
        let z = r[6] * p.x + r[7] * p.y + r[8] * p.z + t[2];
        assert!(z > 0.0, "world point {p:?} is behind the camera");
        let x = (r[0] * p.x + r[1] * p.y + r[2] * p.z + t[0]) / z;
        let y = (r[3] * p.x + r[4] * p.y + r[5] * p.z + t[1]) / z;
        let sensor = cam.image_to_sensor(cam.distort(Point2D::new(x, y)));
        assert!(
            cam.is_inside_map(sensor),
            "world point {p:?} projects to ({}, {}), outside the {WIDTH}x{HEIGHT} image -- \
             the fixture has to keep every target point inside both cameras",
            sensor.x,
            sensor.y
        );
        sensor
    }

    /// The target's pose in each view, in camera 1's frame.
    ///
    /// Every pose tilts about *both* in-plane axes.  A fronto-parallel target
    /// gives homographies that are pure similarities, and the intrinsics then
    /// stop being separable -- `fx` and `fy` trade off against each other and
    /// against the target's distance, and the solve is accurate on paper and
    /// useless on data.  The translations are chosen so the target stays inside
    /// the overlap of the two fields of view, which is a much smaller volume
    /// than either one on its own.
    fn target_poses() -> Vec<CameraExtrinsics> {
        let spec = [
            (-0.28, 0.22, -0.16, 32.0, -14.0, 690.0),
            (0.26, -0.20, 0.12, 48.0, 16.0, 720.0),
            (-0.18, -0.26, 0.30, 36.0, 20.0, 670.0),
            (0.30, 0.16, -0.24, 46.0, -18.0, 740.0),
            (-0.32, 0.24, 0.18, 30.0, -22.0, 660.0),
            (0.20, 0.30, 0.40, 52.0, 12.0, 730.0),
        ];
        assert_eq!(spec.len(), VIEWS, "the fixture and VIEWS disagree");
        let poses: Vec<CameraExtrinsics> = spec
            .iter()
            .map(|&(rx, ry, rz, tx, ty, tz)| CameraExtrinsics {
                rx,
                ry,
                rz,
                tx,
                ty,
                tz,
            })
            .collect();
        // The working distance is a claim about the geometry; the translations
        // above are what actually place the target.  If they drift apart the
        // doc comments become decoration, so they are checked rather than
        // trusted.
        for pose in &poses {
            assert!(
                (pose.tz - DISTANCE).abs() < 0.1 * DISTANCE,
                "the target is at {} mm, not near the {DISTANCE} mm this fixture documents",
                pose.tz
            );
        }
        poses
    }

    /// The fixture claims a baseline and a working distance.  This is where
    /// those numbers are checked against the rig that actually renders the
    /// views.
    ///
    /// Camera 2's optical centre is `-R^T t` in camera 1's frame, and its
    /// optical axis is `R^T (0, 0, 1)`; both are worth deriving here, because
    /// the translation the rig is *stored* as is not either of them.
    #[test]
    fn the_fixture_puts_camera_two_where_it_says() {
        let rotation = rotation_matrix_from_vector(RIG_ROTATION);
        let inverse = transpose3(&rotation);
        // `X2 = R X1 + t`, so the camera's own centre is where `X2 = 0`, i.e.
        // `-R^T t` -- and *not* `-t`, which is where a rig of parallel cameras
        // would put it.
        let stored = mat_vec3(&inverse, &RIG_TRANSLATION);
        let centre = [-stored[0], -stored[1], -stored[2]];
        assert!(
            (centre[0] - BASELINE).abs() < 1.0,
            "camera 2's centre is at {centre:?}, not {BASELINE} mm along +x"
        );
        assert!(
            centre[1].abs() < 2.0 && centre[2].abs() < 5.0,
            "camera 2's centre is at {centre:?}, off the bar"
        );

        let axis = mat_vec3(&inverse, &[0.0, 0.0, 1.0]);
        let to_target = [BASELINE * 0.5 - centre[0], -centre[1], DISTANCE - centre[2]];
        let dot = axis[0] * to_target[0] + axis[1] * to_target[1] + axis[2] * to_target[2];
        let norm = |v: [f32; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        let cos = dot / (norm(axis) * norm(to_target));
        assert!(
            cos > 0.99,
            "camera 2 is not pointing at the target: cosine {cos}"
        );
    }

    /// The target pose of the *second* camera in a view, given the first's.
    ///
    /// `X2 = R X1 + t` with `X1 = R1 X + t1` gives `R R1` and `R t1 + t`.  This
    /// is the same composition [`rig_residuals`] uses, and writing it out here
    /// again is the point: if the solver's version ever drifts, the fixture
    /// stops matching it and the tests fail.
    fn second_pose(pose: &CameraExtrinsics, rotation: &[f32; 9], t: &[f32; 3]) -> CameraExtrinsics {
        let r1 = rotation_matrix_from_vector([pose.rx, pose.ry, pose.rz]);
        let rotated = mat_vec3(rotation, &[pose.tx, pose.ty, pose.tz]);
        extrinsics_of(
            &mat_mul(rotation, &r1),
            &[rotated[0] + t[0], rotated[1] + t[1], rotated[2] + t[2]],
        )
    }

    /// Views of one target, seen by both cameras at once.
    fn synthetic() -> Vec<StereoView> {
        let (first_cam, second_cam) = cameras();
        let rotation = rotation_matrix_from_vector(RIG_ROTATION);
        let object = planar_grid(ROWS, COLS, SPACING);

        target_poses()
            .iter()
            .map(|pose| {
                let other = second_pose(pose, &rotation, &RIG_TRANSLATION);
                let r1 = rotation_matrix_from_vector([pose.rx, pose.ry, pose.rz]);
                let t1 = [pose.tx, pose.ty, pose.tz];
                let r2 = rotation_matrix_from_vector([other.rx, other.ry, other.rz]);
                let t2 = [other.tx, other.ty, other.tz];
                let a = object
                    .iter()
                    .map(|p| render(&first_cam, &r1, &t1, *p))
                    .collect();
                let b = object
                    .iter()
                    .map(|p| render(&second_cam, &r2, &t2, *p))
                    .collect();
                StereoView::new(object.clone(), a, b).unwrap()
            })
            .collect()
    }

    /// The rig the joint refinement starts from -- which is also the pairing of
    /// the two independent solves, the thing the module exists to improve on.
    fn starting_rig(views: &[StereoView]) -> RigParams {
        let first: Vec<View> = views
            .iter()
            .map(StereoView::first_view)
            .collect::<Result<_>>()
            .unwrap();
        let second: Vec<View> = views
            .iter()
            .map(StereoView::second_view)
            .collect::<Result<_>>()
            .unwrap();
        let a = solve(&first).unwrap();
        let b = solve(&second).unwrap();
        let (rotation, translation) = average_relative_pose(&a.poses, &b.poses).unwrap();
        let p = rig_parameters(
            &a.intrinsics,
            &b.intrinsics,
            rotation,
            translation,
            &a.poses,
        );
        split_rig(&p, views.len())
    }

    fn determinant3(m: &[f32; 9]) -> f32 {
        m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6])
            + m[2] * (m[3] * m[7] - m[4] * m[6])
    }

    // -- the shape of a view -------------------------------------------------

    #[test]
    fn a_stereo_view_needs_one_observation_per_point_in_each_camera() {
        let object = planar_grid(2, 3, 5.0);
        let one = vec![Point2D::new(0.0, 0.0); 6];
        assert!(
            StereoView::new(object.clone(), one.clone(), vec![Point2D::new(0.0, 0.0); 5]).is_err()
        );
        assert!(
            StereoView::new(object.clone(), vec![Point2D::new(0.0, 0.0); 5], one.clone()).is_err()
        );
        assert!(StereoView::new(object.clone(), one.clone(), one).is_ok());
    }

    #[test]
    fn a_view_with_fewer_than_four_points_is_refused() {
        let object = planar_grid(1, 3, 5.0);
        assert!(StereoView::new(
            object,
            vec![Point2D::new(0.0, 0.0); 3],
            vec![Point2D::new(0.0, 0.0); 3]
        )
        .is_err());
    }

    #[test]
    fn two_views_are_not_a_rig() {
        let views = synthetic();
        assert!(solve_rig(&views[..2]).is_err());
        assert!(solve_rig(&views[..MIN_VIEWS]).is_ok());
    }

    // -- the fixture itself --------------------------------------------------

    /// The fixture renders through [`Calibration`]; the solver projects through
    /// its own model.  If those two ever disagree, every other test here is
    /// measuring the fixture rather than the solver.
    #[test]
    fn the_fixture_and_the_solver_project_the_same_point() {
        let rotation = rotation_matrix_from_vector(RIG_ROTATION);
        for pose in target_poses() {
            let other = second_pose(&pose, &rotation, &RIG_TRANSLATION);
            let r1 = rotation_matrix_f64([pose.rx as f64, pose.ry as f64, pose.rz as f64]);
            let r2 = rotation_matrix_f64([other.rx as f64, other.ry as f64, other.rz as f64]);
            for p in planar_grid(ROWS, COLS, SPACING) {
                let through_calibration = crate::solve::project(&first_camera(), &pose, p);
                let (sx, sy) = project_f64(
                    &first_camera(),
                    &r1,
                    &[pose.tx as f64, pose.ty as f64, pose.tz as f64],
                    p,
                );
                assert!(
                    (through_calibration.x as f64 - sx).abs() < 1e-3
                        && (through_calibration.y as f64 - sy).abs() < 1e-3,
                    "({}, {}) vs ({sx}, {sy})",
                    through_calibration.x,
                    through_calibration.y
                );
                let (bx, by) = project_f64(
                    &second_camera(),
                    &r2,
                    &[other.tx as f64, other.ty as f64, other.tz as f64],
                    p,
                );
                assert!(bx.is_finite() && by.is_finite());
            }
        }
    }

    // -- the solve -----------------------------------------------------------

    #[test]
    fn the_relative_pose_comes_back_from_noiseless_views() {
        let rig = solve_rig(&synthetic()).unwrap();
        let (r, t) = rig.relative();
        let want = rotation_matrix_from_vector(RIG_ROTATION);
        for i in 0..9 {
            assert!(
                (r[i] - want[i]).abs() < 1e-3,
                "R[{i}] {} vs {}",
                r[i],
                want[i]
            );
        }
        for i in 0..3 {
            assert!(
                (t[i] - RIG_TRANSLATION[i]).abs() < 0.5,
                "t[{i}] {} vs {}",
                t[i],
                RIG_TRANSLATION[i]
            );
        }
        let want_baseline = (RIG_TRANSLATION[0] * RIG_TRANSLATION[0]
            + RIG_TRANSLATION[1] * RIG_TRANSLATION[1]
            + RIG_TRANSLATION[2] * RIG_TRANSLATION[2])
            .sqrt();
        assert!(
            (rig.baseline() - want_baseline).abs() < 0.5,
            "baseline {} vs {want_baseline}",
            rig.baseline()
        );
        assert!(
            (rig.baseline() - BASELINE).abs() < 1.0,
            "the fixture claims an {BASELINE} mm baseline but gives {}",
            rig.baseline()
        );
    }

    #[test]
    fn both_cameras_intrinsics_come_back() {
        let rig = solve_rig(&synthetic()).unwrap();
        for (got, want) in [
            (rig.first.intrinsics, first_camera()),
            (rig.second.intrinsics, second_camera()),
        ] {
            assert!(
                (got.fx - want.fx).abs() < 2.0 && (got.fy - want.fy).abs() < 2.0,
                "focal length {} x {} vs {} x {}",
                got.fx,
                got.fy,
                want.fx,
                want.fy
            );
            assert!(
                (got.cx - want.cx).abs() < 3.0 && (got.cy - want.cy).abs() < 3.0,
                "principal point ({}, {}) vs ({}, {})",
                got.cx,
                got.cy,
                want.cx,
                want.cy
            );
            assert!(
                (got.k1 - want.k1).abs() < 0.02,
                "k1 {} vs {}",
                got.k1,
                want.k1
            );
        }
    }

    #[test]
    fn a_noiseless_rig_reports_essentially_no_error() {
        let views = synthetic();
        let rig = solve_rig(&views).unwrap();
        assert!(rig.report.rms < 0.05, "rms {}", rig.report.rms);
        assert!(
            rig.report.worst_epipolar < 0.05,
            "worst epipolar {}",
            rig.report.worst_epipolar
        );
        for (i, [a, b]) in rig.report.per_view_rms.iter().enumerate() {
            assert!(*a < 0.05 && *b < 0.05, "view {i} rms ({a}, {b})");
        }
        assert_eq!(rig.report.views, VIEWS);
        assert_eq!(rig.report.points, VIEWS * ROWS * COLS);
        assert_eq!(rig.report.per_view_rms.len(), VIEWS);
        assert_eq!(rig.poses.len(), VIEWS);
        // Both cameras see the same target, so neither can be much worse.
        let [a, b] = rig.report.per_camera_rms;
        assert!(
            (a - b).abs() < 0.02,
            "the two cameras disagree about the fit: {a} vs {b}"
        );
    }

    /// The acceptance test for the phase: a rig solved from target views has to
    /// put a point that *no view contained* back where it actually is, through
    /// the same triangulation the DIC pipeline will call.
    ///
    /// A reprojection RMS cannot show this.  Two cameras can each fit their own
    /// images to a hundredth of a pixel and still disagree about where the rays
    /// are, because each is free to explain its own images with its own
    /// intrinsics -- and a rig that is wrong by a fraction of a millimetre in
    /// the baseline reprojects almost perfectly.
    #[test]
    fn a_solved_rig_reconstructs_a_point_where_it_actually_is() {
        let rig = solve_rig(&synthetic()).unwrap();

        let mut first = rig.first.clone();
        let mut second = rig.second.clone();
        first.prepare(HEIGHT, WIDTH).unwrap();
        second.prepare(HEIGHT, WIDTH).unwrap();
        let stereo = Stereovision::new(first, second).unwrap();

        let (truth_first, truth_second) = cameras();
        let identity = rotation_matrix_from_vector([0.0, 0.0, 0.0]);
        let rotation = rotation_matrix_from_vector(RIG_ROTATION);
        let origin = [0.0f32; 3];

        let probes = [
            Point3D::new(40.0, 0.0, 700.0),
            Point3D::new(10.0, 40.0, 640.0),
            Point3D::new(75.0, -35.0, 780.0),
            Point3D::new(-5.0, 20.0, 660.0),
            Point3D::new(60.0, 0.0, 850.0),
        ];
        for p in probes {
            let a = render(&truth_first, &identity, &origin, p);
            let b = render(&truth_second, &rotation, &RIG_TRANSLATION, p);
            let got = stereo.reconstruct(a, b).unwrap();
            let error =
                ((got.x - p.x).powi(2) + (got.y - p.y).powi(2) + (got.z - p.z).powi(2)).sqrt();
            assert!(error < 0.5, "expected {p:?}, got {got:?} ({error} mm out)");
        }
    }

    /// The rig's scale comes from the target's known dimensions, not from the
    /// images.
    ///
    /// Doubling the spacing while keeping the same images describes a scene
    /// twice as large, so the baseline doubles with it.  Nothing in an image
    /// says how big the target was, which is why the spacing is a calibration
    /// input an operator has to get right -- and why getting it wrong produces a
    /// rig that fits every image perfectly and is wrong by that factor.
    #[test]
    fn the_rig_scale_comes_from_the_target_not_the_images() {
        let views = synthetic();
        let doubled: Vec<StereoView> = views
            .iter()
            .map(|v| {
                StereoView::new(
                    planar_grid(ROWS, COLS, SPACING * 2.0),
                    v.first().to_vec(),
                    v.second().to_vec(),
                )
                .unwrap()
            })
            .collect();

        let one = solve_rig(&views).unwrap();
        let two = solve_rig(&doubled).unwrap();
        assert!(
            (two.baseline() / one.baseline() - 2.0).abs() < 0.01,
            "{} vs {}",
            two.baseline(),
            one.baseline()
        );
        // The images are unchanged, so the fit is just as good.
        assert!(two.report.rms < 0.05, "rms {}", two.report.rms);
    }

    // -- the algebra ---------------------------------------------------------

    /// `t` is not `t2 - t1`.
    ///
    /// Both cameras are placed against the *same* target, so their poses differ
    /// by the rig.  The translation lives in camera 2's rotated frame, and the
    /// naive difference of the two target translations has the right direction
    /// only when the cameras are parallel -- which no useful rig is.
    #[test]
    fn the_relative_pose_of_two_poses_against_one_target_is_the_rig() {
        let rotation = rotation_matrix_from_vector(RIG_ROTATION);
        let mut off_axis = 0.0f32;
        for pose in target_poses() {
            let other = second_pose(&pose, &rotation, &RIG_TRANSLATION);
            let (r, t) = relative_pose(&pose, &other);
            for i in 0..9 {
                assert!(
                    (r[i] - rotation[i]).abs() < 1e-4,
                    "R[{i}] {} vs {}",
                    r[i],
                    rotation[i]
                );
            }
            for i in 0..3 {
                assert!(
                    (t[i] - RIG_TRANSLATION[i]).abs() < 1e-3,
                    "t[{i}] {} vs {}",
                    t[i],
                    RIG_TRANSLATION[i]
                );
            }
            // ... and the naive difference is measurably wrong, so this test
            // would fail if someone replaced the derivation with it.
            let naive = [other.tx - pose.tx, other.ty - pose.ty, other.tz - pose.tz];
            let error =
                ((naive[0] - t[0]).powi(2) + (naive[1] - t[1]).powi(2) + (naive[2] - t[2]).powi(2))
                    .sqrt();
            off_axis = off_axis.max(error);
        }
        assert!(
            off_axis > 1.0,
            "the naive difference is only {off_axis} mm out"
        );
    }

    #[test]
    fn averaging_rotations_stays_on_the_rotation_group() {
        let identity = rotation_matrix_from_vector([0.0, 0.0, 0.0]);
        let quarter = rotation_matrix_from_vector([0.0, std::f32::consts::FRAC_PI_2, 0.0]);
        let mean = average_rotations(&[identity, quarter]).unwrap();

        // The geodesic midpoint of 0 and 90 degrees is 45 degrees.
        let want = rotation_matrix_from_vector([0.0, std::f32::consts::FRAC_PI_4, 0.0]);
        for i in 0..9 {
            assert!(
                (mean[i] - want[i]).abs() < 1e-4,
                "R[{i}] {} vs {}",
                mean[i],
                want[i]
            );
        }

        // The elementwise mean of the same two is not a rotation at all: its
        // determinant is 0.5, it is not orthogonal, and feeding it on as though
        // it were produces a rig that is slightly non-rigid -- which no
        // reprojection RMS can see.
        let mut chord = [0.0f32; 9];
        for i in 0..9 {
            chord[i] = 0.5 * (identity[i] + quarter[i]);
        }
        let chord_det = determinant3(&chord);
        assert!(
            (chord_det - 0.5).abs() < 1e-3,
            "the chord midpoint has determinant {chord_det}"
        );
        let mean_det = determinant3(&mean);
        assert!(
            (mean_det - 1.0).abs() < 1e-5,
            "the geodesic mean has determinant {mean_det}"
        );
    }

    #[test]
    fn averaging_one_rotation_returns_it_and_none_is_an_error() {
        let r = rotation_matrix_from_vector([0.2, -0.4, 0.1]);
        let got = average_rotations(&[r]).unwrap();
        for i in 0..9 {
            assert!(
                (got[i] - r[i]).abs() < 1e-5,
                "R[{i}] {} vs {}",
                got[i],
                r[i]
            );
        }
        assert!(average_rotations(&[]).is_err());
    }

    // -- what the epipolar residual actually measures ------------------------

    /// The residual has to be a *distance in pixels*, measured on undistorted
    /// coordinates.  Neither is optional, and both are measurable here.
    ///
    /// Three points spread across the frame, each on its epipolar line exactly:
    ///
    /// | point (sensor) | raw residual | undistorted |
    /// |----------------|--------------|-------------|
    /// | (411, 256)     | 0.005 px     | < 1e-3 px   |
    /// | (526, 370)     | 0.173 px     | < 1e-3 px   |
    /// | (411, 370)     | 0.043 px     | < 1e-3 px   |
    ///
    /// The raw column is the lens, not the rig: the same exactly-correct
    /// correspondence reads thirty times worse at one corner than at the centre,
    /// so a threshold set on it would have to be re-derived for every position
    /// in the frame.  The undistorted column is the constraint.
    ///
    /// And the algebraic `b^T F a` is not a pixel count either: moving a
    /// correspondence 0.25 px along the line's normal reads 0.0126, because the
    /// algebraic value is the distance times the norm of the epipolar line --
    /// 0.0503 for this lens.  That factor is a property of the rig, so a
    /// threshold on the algebraic value is a threshold on a different quantity
    /// in every setup.
    #[test]
    fn the_epipolar_residual_is_a_distance_in_pixels() {
        let (first, second) = cameras();
        let f = fundamental_matrix(&first, &second).unwrap();
        let rotation = rotation_matrix_from_vector(RIG_ROTATION);
        let identity = rotation_matrix_from_vector([0.0, 0.0, 0.0]);
        let origin = [0.0f32; 3];

        let mut raw = Vec::new();
        for p in [
            Point3D::new(40.0, 0.0, 700.0),
            Point3D::new(90.0, 50.0, 700.0),
            Point3D::new(40.0, 50.0, 700.0),
        ] {
            let observed_first = render(&first, &identity, &origin, p);
            let observed_second = render(&second, &rotation, &RIG_TRANSLATION, p);
            raw.push(epipolar_distance(&f, observed_first, observed_second));

            let a = undistort_point(&first_camera(), observed_first);
            let b = undistort_point(&second_camera(), observed_second);
            let residual = epipolar_distance(&f, a, b);
            assert!(
                residual < 1e-3,
                "a true correspondence is {residual} px off its own epipolar line"
            );

            // Move the correspondence exactly `d` pixels along the line's
            // normal.  That is the definition of a distance, so the residual
            // must read back `d` -- wherever in the frame the point is.
            let lx = f[0] * a.x + f[1] * a.y + f[2];
            let ly = f[3] * a.x + f[4] * a.y + f[5];
            let norm = (lx * lx + ly * ly).sqrt();
            let d = 0.25f32;
            let moved = Point2D::new(b.x + d * lx / norm, b.y + d * ly / norm);
            let got = epipolar_distance(&f, a, moved);
            assert!(
                (got - d).abs() < 1e-3,
                "({}, {}) read {got} for {d}",
                a.x,
                a.y
            );

            // The algebraic value for the same error is `d * |l|`, which is an
            // order of magnitude away from `d` and moves with the rig.
            let lc = f[6] * a.x + f[7] * a.y + f[8];
            let algebraic = (moved.x * lx + moved.y * ly + lc).abs();
            assert!(
                algebraic < 0.2 * d,
                "the algebraic residual {algebraic} is too close to {d} to make the point"
            );
        }

        let low = raw.iter().cloned().fold(f32::MAX, f32::min);
        let high = raw.iter().cloned().fold(0.0f32, f32::max);
        assert!(
            high / low > 10.0,
            "the raw residuals {raw:?} do not show how much the lens moves this"
        );
    }

    /// The epipolar residual is about the *pair*, not about the fit.
    ///
    /// Wreck the per-view poses and nothing else: the reprojection error
    /// explodes, because that is what the poses are for, while the epipolar
    /// number does not move at all -- it is computed from the two intrinsics and
    /// the relative pose, and it never looks at where the target was.
    #[test]
    fn the_epipolar_residual_ignores_where_the_target_was() {
        let views = synthetic();
        let mut rig = starting_rig(&views);
        for (i, pose) in rig.poses.iter_mut().enumerate() {
            *pose = CameraExtrinsics {
                tx: 200.0 * i as f32,
                ty: -50.0,
                tz: 300.0,
                rx: 0.4,
                ry: -0.3,
                rz: 0.2,
            };
        }

        let r = report(&views, &rig).unwrap();
        assert!(
            r.rms > 10.0,
            "the wrecked poses barely moved rms: {}",
            r.rms
        );
        assert!(
            r.worst_epipolar < 0.1,
            "the epipolar residual moved with the poses: {}",
            r.worst_epipolar
        );
    }

    /// The summary for a rig, which is what the tests below read.
    ///
    /// [`solve_rig`] measures the residuals once and derives the report from
    /// them; a test that only wants the summary would otherwise repeat that
    /// composition at every call site, which is how the two definitions this
    /// module just collapsed back into one would grow apart again.
    fn report(views: &[StereoView], rig: &RigParams) -> Result<StereoReport> {
        Ok(summarise(&measure(views, rig)?))
    }

    /// ... and it is not blind either.  Its sensitivity is worth knowing, so
    /// here it is measured: on this rig, 0.5 mm of baseline error reads as
    /// 0.023 px, 2 mm as 0.095 px and 10 mm as 0.53 px -- linear, about
    /// 0.047 px per millimetre, against a starting residual of 0.00011 px.
    #[test]
    fn the_epipolar_residual_notices_a_baseline_that_is_wrong() {
        let views = synthetic();
        let before = report(&views, &starting_rig(&views)).unwrap();

        let mut offsets = Vec::new();
        for millimetres in [0.5f64, 1.0, 2.0, 10.0] {
            let mut rig = starting_rig(&views);
            rig.translation[0] += millimetres;
            offsets.push((millimetres, report(&views, &rig).unwrap().worst_epipolar));
        }

        assert!(
            before.worst_epipolar < 1e-3,
            "the starting rig is already {} px out",
            before.worst_epipolar
        );
        for (millimetres, got) in &offsets {
            assert!(
                *got > before.worst_epipolar * 100.0,
                "{millimetres} mm of baseline reads only {got} against a floor of {}",
                before.worst_epipolar
            );
        }
        // And it grows with the error rather than saturating: a number that
        // stopped responding would look the same as a rig that had converged.
        let (first_mm, first) = offsets[0];
        let (last_mm, last) = offsets[offsets.len() - 1];
        assert!(
            last / first > 0.5 * (last_mm / first_mm) as f32,
            "{first_mm} mm reads {first} and {last_mm} mm reads {last}, which is not proportional"
        );
    }

    #[test]
    fn the_joint_refinement_improves_on_pairing_the_two_solves() {
        let views = synthetic();
        let start = starting_rig(&views);
        let before = report(&views, &start).unwrap();

        let rig = solve_rig(&views).unwrap();

        assert!(
            rig.report.rms <= before.rms,
            "the joint fit is worse than the starting point: {} -> {}",
            before.rms,
            rig.report.rms
        );
        assert!(
            rig.report.worst_epipolar <= before.worst_epipolar + 1e-4,
            "the joint fit has a worse epipolar residual: {} -> {}",
            before.worst_epipolar,
            rig.report.worst_epipolar
        );
    }

    // -- and out to a file ---------------------------------------------------

    /// The whole phase end to end: target views in, a rig out, and a file that
    /// still says the same thing when it is read back.
    ///
    /// Worth a test of its own because the relative pose goes into the file
    /// twice -- as camera 2's axis-angle extrinsics and as the `R`/`T` matrix
    /// pair -- and a reader that trusts one while a writer filled the other is a
    /// class of bug that only shows up as a rig that is subtly wrong.
    #[test]
    fn a_solved_rig_survives_a_round_trip_through_a_calibration_file() {
        use crate::calib_file::CalibrationDocument;

        let rig = solve_rig(&synthetic()).unwrap();
        let document = CalibrationDocument::from_rig(&rig, (WIDTH, HEIGHT));
        let text = document.to_opencv().unwrap();
        let reloaded = CalibrationDocument::from_opencv(&text).unwrap();

        assert_eq!(reloaded.image_size, (WIDTH, HEIGHT));
        assert!(reloaded.second.is_some());

        let (rotation, translation) = rig.relative();
        let relative = reloaded.relative.as_ref().unwrap();
        relative.validate().unwrap();
        for (i, (got, want)) in relative.rotation.iter().zip(&rotation).enumerate() {
            assert!((got - want).abs() < 1e-6, "R[{i}] {got} vs {want}");
        }
        for (i, (got, want)) in relative.translation.iter().zip(&translation).enumerate() {
            assert!((got - want).abs() < 1e-6, "T[{i}] {got} vs {want}");
        }

        // The second camera comes back carrying the same pose, which is the
        // other half of that duplication.
        let second = reloaded.second_calibration().unwrap().unwrap();
        for i in 0..9 {
            assert!(
                (second.rotation_matrix[i] - rig.second.rotation_matrix[i]).abs() < 1e-5,
                "camera 2 R[{i}] {} vs {}",
                second.rotation_matrix[i],
                rig.second.rotation_matrix[i]
            );
        }
        let first = reloaded.first_calibration().unwrap();
        assert!((first.intrinsics.fx - rig.first.intrinsics.fx).abs() < 1e-3);

        // And the numbers that say whether to trust any of it.
        let quality = reloaded.quality.as_ref().unwrap();
        assert!((quality.rms - rig.report.rms).abs() < 1e-6);
        assert!(
            (quality.epipolar.unwrap() - rig.report.worst_epipolar).abs() < 1e-6,
            "the epipolar residual did not survive the file"
        );
        assert_eq!(quality.views, VIEWS);
        assert_eq!(quality.points, VIEWS * ROWS * COLS);
        for (got, [a, b]) in quality.per_view_rms.iter().zip(&rig.report.per_view_rms) {
            assert_eq!(*got, a.max(*b));
        }

        let described = reloaded.describe();
        assert!(described.contains("baseline"), "{described}");
    }

    #[test]
    fn a_rig_that_has_to_be_solved_without_a_baseline_is_refused() {
        // Two identical calibrations are no baseline at all, so the fundamental
        // matrix is zero and the epipolar residual has no direction to measure.
        let camera = Calibration::new(first_camera(), CameraExtrinsics::new()).unwrap();
        assert!(fundamental_matrix(&camera, &camera).is_err());
    }
}
