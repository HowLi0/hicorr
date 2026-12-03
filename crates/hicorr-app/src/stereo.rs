//! 3D-DIC: the calibration, the stereo pipeline, and what comes out of it.
//!
//! This is the layer between `hicorr-stereo` (cameras, rigs, stereovision) and
//! `hicorr` (the correlators). It exists so the window has one place to ask for
//! "the calibration of this folder" and "the 3D points of this pair", rather than
//! assembling either from four crates at the call site.
//!
//! # The chain
//!
//! ```text
//! calibration folder  ->  pairs_in  ->  detect (per camera, per pose)
//!                     ->  StereoView (one object list, two image lists)
//!                     ->  solve_rig  ->  calibration.json
//!
//! calibration.json + four images  ->  StereoReference + StereoSequence  ->  StereoPoi
//! ```
//!
//! The first half is [`crate::calib`]; this module is the second half and the
//! join between them.

use std::path::{Path, PathBuf};

use hicorr::stereo_pipeline::{major_in_plane, strain_range, StrainRange};
use hicorr::hicorr_stereo::prelude::*;
pub use hicorr::hicorr_stereo::solve::CalibOptions;
use hicorr::hicorr_stereo::solve::RefineOptions;
use hicorr::{Dic2DSPlan, InitialGuess};
use hicorr_core::image::Image2D;
use hicorr_core::poi::{Poi2D, StereoPoi};
use hicorr_core::point::Point2D;
use crate::run::MAP_RAMP;
use hicorr_io::image::{colorize_map, load_image_2d, MapRange};

use crate::calib;

/// The DIC Challenge stereo sample's dot pitch, in millimetres.
///
/// The only thing about that board this build still declares. Its size is
/// measured from the images -- the board runs off the frame in every pose, so
/// any row and column count written here would be a sub-rectangle someone
/// measured by hand, and the calibration would inherit the mistake.
///
/// Read by the sample-based end-to-end test only, so a release build that
/// never sees the sample would otherwise warn about it.
#[cfg_attr(not(test), allow(dead_code))]
pub const CHALLENGE_SPACING: f32 = 3.5;

/// A solved rig, with everything the window needs to show it.
pub struct SolvedRig {
    pub rig: Rig,
    /// What the images turned out to contain, and how each pose fared.
    pub detection: calib::BoardDetection,
    /// Which frames survived the threshold, and which one the extrinsics came
    /// from.
    pub mono_first: MonoFirstReport,
    /// The stem of the frame the extrinsics were taken from.
    pub chosen_stem: Option<String>,
}

/// Solve a calibration folder.
///
/// `board` says what the target is. Left on `auto`, rows, columns and marks are
/// measured from the images (`calib::detect_board`); given numbers, the classic
/// path forces every view onto the target they describe. Either way the pitch in
/// millimetres has to be declared: no image can say how big a millimetre is.
///
/// `flags` are OpenCV's `CALIB_*` choices: which intrinsics the refinement may
/// move. They are applied to each camera's own solve.
///
/// `threshold` is the per-camera reprojection error, in pixels, above which a
/// frame is dropped before the extrinsics are estimated. The pipeline is
/// [`solve_rig_mono_first`]: two single-camera calibrations, the frames that
/// disagree with them removed, and the relative pose taken from the frame whose
/// two cameras reproject the target best.
pub fn calibrate(
    pairs: &[calib::Pair],
    board: &calib::BoardSpec,
    flags: CalibOptions,
    threshold: f32,
) -> Result<SolvedRig, String> {
    let mut detection = calib::detect_board(pairs, board)?;

    // Which view belongs to which pose. `detection.views` holds only the poses
    // that made it this far, so the two lists are not the same length and a
    // straight index would attribute one pose's error to another.
    let mut view_of_pose: Vec<Option<usize>> = vec![None; detection.poses.len()];
    {
        let mut next = 0usize;
        for (i, pose) in detection.poses.iter().enumerate() {
            if pose.used {
                view_of_pose[i] = Some(next);
                next += 1;
            }
        }
    }

    let (rig, mono_first) = solve_rig_mono_first(
        &detection.views,
        threshold,
        RefineOptions::default(),
        flags,
    )
    .map_err(|e| {
        // A fixed board whose views placed almost nothing fails before the
        // cameras are solved: two dots per pose is a homography that cannot be
        // fitted, and "too few points to fit" says nothing about the cause. The
        // cause is usually a target that runs off the frame -- no image holds
        // the whole 行×列 grid, so forcing every view onto it leaves a handful
        // of cells.
        let mut hint = if board.auto {
            String::new()
        } else {
            "\n如果靶面在画面里出框，把「自动检测板面」勾上再求解；行列数填错也会这样。".to_string()
        };
        // What each pose said, because "too few points" is the end of the story
        // and the reason is the start of it. Without this a folder of 47 poses
        // that produced 2 views reports only that 2 is not enough.
        let mut reasons: Vec<String> = detection
            .poses
            .iter()
            .filter(|p| !p.used)
            .filter_map(|p| p.reason.as_ref().map(|r| format!("{}：{r}", p.stem)))
            .take(3)
            .collect();
        if !reasons.is_empty() {
            reasons.insert(
                0,
                format!(
                    "\n{} 个位姿里只有 {} 个装配成功。前几个失败原因：",
                    detection.poses.len(),
                    detection.views.len()
                ),
            );
            hint = format!("{hint}{}", reasons.join("\n  "));
        }
        format!("求解失败：{e}{hint}")
    })?;

    // The frames the threshold dropped are out of the solve, and the ones that
    // stayed carry the reprojection error of *their own* extrinsics -- there is
    // no pooled fit to quote any more.
    //
    // The chosen frame is named before anything is marked, while `used` still
    // matches the view order the solve was given.
    let chosen_stem = mono_first.chosen_view().and_then(|view| {
        detection
            .poses
            .iter()
            .filter(|p| p.used)
            .nth(view)
            .map(|p| p.stem.clone())
    });
    let mut rank_of_view = vec![usize::MAX; detection.views.len()];
    let mut rank = 0usize;
    for (view, kept) in mono_first.kept.iter().enumerate() {
        if *kept {
            rank_of_view[view] = rank;
            rank += 1;
        }
    }
    for (i, pose) in detection.poses.iter_mut().enumerate() {
        let Some(view) = view_of_pose[i] else {
            continue;
        };
        if !mono_first.kept[view] {
            pose.used = false;
            pose.reason = Some(format!("单目重投影超过 {threshold:.3} px，已剔除"));
            continue;
        }
        if let Some(c) = mono_first.candidates.get(rank_of_view[view]) {
            pose.rms = Some(c.rms);
        }
    }

    Ok(SolvedRig {
        rig,
        detection,
        mono_first,
        chosen_stem,
    })
}

/// Write a rig as `calibration.json`.
pub fn save_calibration(path: &Path, rig: &Rig, image_size: (usize, usize)) -> Result<(), String> {
    let document = CalibrationDocument::from_rig(rig, image_size);
    document.save(path).map_err(|e| e.to_string())
}

/// Read `calibration.json` back into two cameras.
///
/// The rig's second camera is placed by the document's relative pose, which is
/// the one entry a file from another program may spell differently -- see the
/// module docs of `calib_file` about which of the two it stores.
pub fn load_calibration(path: &Path) -> Result<(Calibration, Calibration, Option<f32>), String> {
    let document = CalibrationDocument::load(path).map_err(|e| e.to_string())?;
    let distance = document.target_distance;
    let first = Calibration::new(document.first.intrinsics, document.first.extrinsics)
        .map_err(|e| e.to_string())?;
    let second = match &document.second {
        Some(record) => {
            Calibration::new(record.intrinsics, record.extrinsics).map_err(|e| e.to_string())?
        }
        None => return Err("这份标定只有一个相机，不能做立体匹配".to_string()),
    };
    Ok((first, second, distance))
}

/// A stereo run's settings.
#[derive(Debug, Clone, Copy)]
pub struct StereoRun {
    /// Subset radius for all three matches, in pixels.
    pub subset_radius: i32,
    /// POI spacing, in pixels.
    pub grid_step: f32,
    /// ZNCC below which a point is reported as unmatched.
    pub zncc_threshold: f32,
    /// Strain fit: neighbourhood radius in **pixels** and the fewest valid
    /// neighbours it may use, or `None` for no strain stage.
    ///
    /// Pixels, not millimetres: the neighbourhood tree is built from each POI's
    /// image coordinates, so the radius is compared against those. The caller in
    /// `main.rs` multiplies the POI spacing by four, which is the intended
    /// meaning and is why this said millimetres for a while without anything
    /// breaking.
    pub strain: Option<(f32, usize)>,
    /// Working distance in millimetres, or `None` to take the calibration's own.
    ///
    /// The calibration's is the distance the target was photographed at, which
    /// is the distance the specimen sits at for any rig that was not moved
    /// between the two -- and every rig is meant to be. A run whose specimen is
    /// visibly nearer or further has to say so, because the disparity is
    /// `f * baseline / distance` and a 10 % error in the distance is a 10 %
    /// error in the seed, which is tens of pixels.
    pub distance: Option<f32>,
    /// Retry a frame with SIFT when FFT-CC's match rate collapses.
    ///
    /// The 自适应 option. FFT-CC costs 5 ms and SIFT 240 ms a frame at 2448 x
    /// 2048, so running SIFT on every frame to rescue the few that need it is the
    /// wrong trade. A frame that kept less than half its points is a frame whose
    /// guess was wrong, and that is measured rather than predicted.
    pub fallback_to_sift: bool,
    /// Largest epipolar residual, in pixels, a 3D point may have.
    ///
    /// The only geometric check left in the pipeline, now that the deformed
    /// state's stereo match comes from tracking rather than searching. A correct
    /// correspondence sits within a few tenths of a pixel of its epipolar line;
    /// a point that locked onto the wrong speckle peak sits several pixels off.
    /// Raising this admits more points and more wrong ones, and the count that
    /// comes back is the only way to tell which.
    pub epipolar_tolerance: f32,
    /// Robust sigmas a point may deviate from its neighbours, or zero to keep
    /// every point.
    ///
    /// The epipolar test constrains only the error *perpendicular* to the
    /// epipolar line; a correspondence that locked onto the wrong speckle peak
    /// along it is geometrically perfect and wrong in depth. No per-point score
    /// can see that, so the neighbourhood does.
    pub outlier_sigma: f32,
    /// How the temporal match gets its integer guess.
    ///
    /// `Fftcc` costs one FFT per POI and always produces a number, which is why
    /// it is the default. `Feature` -- SIFT -- costs a full detection per frame
    /// and matches keypoints across the whole image, so it is the one that
    /// survives a displacement big enough to put the true match outside the
    /// FFT window: a test paused and resumed, a frame dropped, a specimen that
    /// jumped. The two stereo stages are unaffected -- those are epipolar, and
    /// their seed comes from the measured disparity field either way.
    pub initial_guess: InitialGuess,
}

// No `Default`. Three of the four fields have an obvious value and the fourth
// does not: `distance` has to come from the calibration, and a default that
// meant "none" would make `run` fail on a plan nobody chose. A default that
// always errors is a trap, not a convenience.

/// The POI lattice a stereo run measures on.
///
/// Split out of [`plan_and_lattice`] because the plan needs a calibration and
/// this needs only the frame size, the subset radius, the step and the region --
/// and the region is the one input here a user draws.
///
/// The margin is the stereo match's, not the temporal one's: a point has to be
/// far enough from every edge for *both* subsets, and the stereo subset is the
/// larger of the two.
fn lattice_inside(
    dims: (usize, usize),
    radius: i32,
    step: f32,
    roi: Option<&crate::roi::Roi>,
) -> Vec<Poi2D> {
    let (width, height) = (dims.0 as f32, dims.1 as f32);
    let margin = (2 * radius + 8) as f32;
    let mut pois = Vec::new();
    let mut y = margin;
    while y + margin < height {
        let mut x = margin;
        while x + margin < width {
            // The ROI is drawn on view 1 and the lattice is in view 1's image
            // coordinates, so the test is the one the 2D batch makes. It was
            // missing: a 3D run measured the whole frame whatever the ROI said,
            // which is both slow -- a coupon occupies a third of the frame --
            // and wrong, because the background reconstructs too and its motion
            // is not the specimen's.
            if match roi {
                Some(r) => r.contains(x, y),
                None => true,
            } {
                pois.push(Poi2D::new(x, y));
            }
            x += step;
        }
        y += step;
    }
    pois
}

/// The plan and the POI lattice a stereo run measures on: everything fixed by
/// the rig, the settings and the image size, none of it by the frames.
///
/// The parallax plane needs the working distance, which is why a [`StereoRun`]
/// whose `distance` is `None` fails here rather than deep in the correlator.
fn plan_and_lattice(
    first_reference: &Image2D,
    first_camera: &Calibration,
    second_camera: &Calibration,
    shared: &hicorr::Dic2DPlan,
    settings: &StereoRun,
    roi: Option<&crate::roi::Roi>,
) -> Result<(Dic2DSPlan, Vec<Poi2D>), String> {
    let (width, height) = first_reference.dims();

    // The lattice, with the margin the stereo match needs: a point has to be far
    // enough from every edge for *both* subsets, and the stereo subset is the
    // larger of the two.
    let radius = settings.subset_radius.max(1);
    let step = settings.grid_step.max(1.0);
    let pois = lattice_inside((width, height), radius, step, roi);
    if pois.is_empty() {
        return Err(match roi {
            Some(_) => format!(
                "ROI 里没有一个点：网格步长 {step:.0} px、子区半径 {radius} px，\
                 形状画大一点或者把步长调小"
            ),
            None => "图像放不下一个子区".to_string(),
        });
    }

    let mut plan = Dic2DSPlan {
        subset_radius: (radius, radius),
        stereo_subset_radius: (radius, radius),
        // FFT-CC, always, whatever the run asks for. This plan is a container
        // for the rig, the radii and the parallax field; the guess is decided per
        // frame -- by `feature_pairs` for a single pair, by the seed a batch
        // chooses -- because SIFT keypoints are a property of a *pair* of frames
        // and cannot live in a plan built before either frame is read. Putting
        // `Feature` here produced a seed that fails `Dic2DSPlan::validate` --
        // "SIFT 但没给关键点" -- before any frame ran.
        initial_guess: hicorr::InitialGuess::Fftcc,
        // Everything below comes from the plan the user installed through
        // 计算设置. It used to be written out here, which made the dialog a
        // control that did nothing: changing 细化方案, 插值方法, 收敛阈值 or
        // 有效 ZNCC 阈值 in the window left a 3D run running the values below.
        // Only the two radii come from the toolbar, because they are the same
        // physical quantity the 2D run uses and the toolbar is where it is set.
        refinement: shared.refinement,
        // First order for the two stereo matches.
        //
        // It was second order, on the argument that the warp between two cameras
        // looking at a surface from different angles is quadratic over a subset.
        // That is true and it is tiny: over a 41 px subset at a 200 mm working
        // distance the quadratic term is of order 1e-3 of the affine one. What
        // it costs is not tiny. `Icgn2D2` cannot use the affine lattice walk --
        // a quadratic warp is not affine -- so it samples all 1681 pixels
        // scalar, one at a time, with no SIMD. Measured on the DIC Challenge
        // sample at 184 161 points: 3521 ms for the second-order stage against
        // 308 ms for the first-order temporal stage, and it reconstructed
        // *fewer* points (141 906 against 144 365) because six extra parameters
        // give the iteration somewhere else to wander.
        stereo_refinement: shared.refinement,
        interpolant: shared.interpolant,
        convergence: shared.convergence,
        max_iterations: shared.max_iterations,
        // The stereo matches converge to a hundredth of a pixel, as the 2D
        // match does, and get thirty iterations to do it in.
        //
        // Measured on the DIC Challenge sample at 184 161 points: 1e-4 with 30
        // iterations reconstructs 140 776 points in 60 s; 1e-3 with 10
        // reconstructs 133 627 in 36 s; 1e-4 with 10 reconstructs 122 031,
        // because the cap binds before the criterion is met. The criterion is
        // what decides how many points clear the ZNCC threshold, so it is not a
        // place to save time.
        stereo_convergence: shared.convergence,
        stereo_max_iterations: shared.max_iterations,
        zncc_threshold: shared.zncc_threshold,
        auto_guess: shared.auto_guess,
        refresh_every: shared.refresh_every,
        parallel: shared.parallel,
        // The epipolar search window, derived from the one length the user
        // sets instead of a magic pair.
        //
        // The search does not have to cover the *disparity* -- the parallax
        // plane predicts that -- only the plane's own error, which is a few
        // pixels for a specimen at the distance the calibration was solved at.
        // A radius of one subset is generous for that, and a step of an eighth
        // of it lands inside IC-GN's basin, which is what the trials are for.
        //
        // It used to be `(30, 5)`: a window 50 % wider than needed and five
        // times coarser than the basin it was trying to hit, so it took
        // thirteen trials to do what ten now do, and landed them further apart.
        search: (radius.max(10), (radius / 8).max(1)),
        ..Dic2DSPlan::default()
    }
    // The seed every across-camera search depends on. Without it the search
    // walks ±30 px around zero while the true disparity is ~100 px, and every
    // POI comes back `ZNCC_NOT_CONVERGED` -- which reads like a broken
    // correlator and is a missing number.
    .with_parallax_plane_from(
        first_camera,
        second_camera,
        settings
            .distance
            .ok_or_else(|| "这份标定没有记录工作距离，请在 3D 面板填写".to_string())?,
        (width, height),
    )
    .map_err(|e| format!("视差估计失败：{e}"))?;
    if let Some((neighbourhood, neighbours)) = settings.strain {
        plan = plan.with_strain(neighbourhood, neighbours);
    }
    Ok((plan, pois))
}

/// The SIFT detector a stereo run configures.
///
/// No doubling of the input. Lowe doubles it to reach scales finer than a pixel,
/// which is real for a small image and is interpolation for a 2448 x 2048 one --
/// at four times the cost of every octave below. The pyramid and the descriptors
/// are unchanged; only the base octave's resolution is.
///
/// The feature cap is not a preference either. Unbounded, a 2448 x 2048 speckle
/// frame yields about 41 600 keypoints and the ratio test is 220 GFLOP -- 1.6 s
/// a frame for a guess fitted over a few dozen neighbours. Four thousand,
/// spread over the frame by the detector's own grid, is more than an affine
/// guess can use and makes the match three orders of magnitude cheaper.
fn sift_detector(reference: &Image2D) -> hicorr::hicorr_sift::Sift2D {
    let (w, h) = reference.dims();
    let mut config = hicorr::hicorr_sift::Sift2DConfig::default();
    config.upsample = w < 1024 && h < 1024;
    config.n_features = 4000;
    hicorr::hicorr_sift::Sift2D::with_config(config)
}

/// Match two feature sets into the pair lists a guess wants.
///
/// A match that finds nothing is an error rather than a silent fall-through to
/// zero displacement: a user who asked for feature guidance and got
/// "everywhere stayed still" has been told something false about the test.
fn match_to_pairs(
    detector: &hicorr::hicorr_sift::Sift2D,
    reference: &hicorr::hicorr_sift::Features2D,
    target: &hicorr::hicorr_sift::Features2D,
) -> Result<(Vec<Point2D>, Vec<Point2D>), String> {
    let pairs = hicorr::hicorr_sift::match_features(
        &reference.descriptors,
        &target.descriptors,
        detector.matching_ratio(),
    );
    if pairs.is_empty() {
        return Err("SIFT 在这两帧之间没有找到一对可靠的关键点".to_string());
    }
    let from = pairs
        .iter()
        .map(|&(i, _)| {
            let k = reference.keypoints[i];
            Point2D::new(k.x, k.y)
        })
        .collect();
    let to = pairs
        .iter()
        .map(|&(_, j)| {
            let k = target.keypoints[j];
            Point2D::new(k.x, k.y)
        })
        .collect();
    Ok((from, to))
}

/// SIFT keypoint pairs between the epoch's reference and one target frame.
///
/// Detected per frame pair rather than stored in the plan, because the keypoints
/// are a property of *this* pair -- the same reason the 2D batch rebuilds its
/// plan per frame.
fn feature_pairs(
    reference: &Image2D,
    target: &Image2D,
) -> Result<(Vec<Point2D>, Vec<Point2D>), String> {
    let detector = sift_detector(reference);
    let reference_features = detector.detect(reference);
    let target_features = detector.detect(target);
    match_to_pairs(&detector, &reference_features, &target_features)
}

/// [`feature_pairs`] for a sequence, with the epoch's reference cached.
///
/// A sequence asks the same question of the same reference frame once per
/// target, so detecting the reference every time doubles the cost of the one
/// mode that is already the expensive one. The cache is keyed by the reference's
/// frame index, which is exactly what changes at an epoch boundary.
///
/// This exists because 纯 SIFT used to do nothing at all in a 3D run: the batch
/// ignored `StereoRun::initial_guess`, seeded every frame from the previous one
/// and reached SIFT only through `fallback_to_sift`. Choosing SIFT in the window
/// therefore produced a run with no SIFT in it, which is worse than a slow run --
/// it is a preference that is silently not honoured.
struct FeatureSeed {
    detector: hicorr::hicorr_sift::Sift2D,
    cached: Option<(usize, hicorr::hicorr_sift::Features2D)>,
}

impl FeatureSeed {
    fn new(reference: &Image2D) -> Self {
        FeatureSeed {
            detector: sift_detector(reference),
            cached: None,
        }
    }

    /// Keypoint pairs between `reference` (taken at `frame`) and `target`.
    fn pairs(
        &mut self,
        frame: usize,
        reference: &Image2D,
        target: &Image2D,
    ) -> Result<(Vec<Point2D>, Vec<Point2D>), String> {
        if self.cached.as_ref().is_none_or(|(at, _)| *at != frame) {
            self.cached = Some((frame, self.detector.detect(reference)));
        }
        let reference_features = &self.cached.as_ref().expect("just filled").1;
        let target_features = self.detector.detect(target);
        match_to_pairs(&self.detector, reference_features, &target_features)
    }
}

/// One frame of a stereo sequence: where the surface was, relative to the
/// reference frame.
pub struct StereoFrame {
    pub target: usize,
    /// Per reconstructed point: reference x, y, z in millimetres, the 3D
    /// displacement u, v, w in millimetres, and the final match's ZNCC. Points
    /// that missed any of the three matches are absent -- a shell of zeros
    /// would lie about the surface.
    pub points: Vec<[f32; 8]>,
    /// Where each point landed in view 1's image, parallel to `points`.
    pub left: Vec<[f32; 2]>,
    /// Where each point landed in view 2's image, parallel to `points`.
    pub right: Vec<[f32; 2]>,
    /// The lattice index of each point, in the same order as `points`. The
    /// points themselves are filtered, so their position in `points` is *not*
    /// their identity across frames; this is. A time series for point *i* walks
    /// every frame's `indices` looking for *i*.
    pub indices: Vec<u32>,
    pub reconstructed: usize,
    /// The strain field's spread for this frame, when the batch asked for one.
    pub strain: Option<StrainRange>,
    pub unmatched: usize,
    pub total_ms: f64,
    pub parallax: Option<(f32, f32)>,
    /// RMS epipolar residual over this frame's reconstructed points, in pixels.
    ///
    /// The live health number: it does not care how good the speckle looks, so a
    /// value that drifts up is the correspondence leaving the calibrated volume
    /// before the point count shows it.
    pub epipolar_rms: f32,
    /// How many points the neighbourhood filter discarded.
    ///
    /// A run that drops a fifth of its field every frame is saying something
    /// about the calibration or the specimen, and the point count alone cannot
    /// distinguish "few points because the speckle is poor" from "few points
    /// because they disagree with their neighbours".
    pub outliers: usize,
    /// Which frame this frame was measured against.
    ///
    /// Not the run's reference frame: after a re-reference it is the later one,
    /// and a series that plotted the displacement without knowing which epoch a
    /// frame belonged to would show a step at every re-reference.
    pub reference_frame: usize,
    /// The stages this frame ran, with their wall-clock times in milliseconds.
    ///
    /// `left_track`, `right_track`, `triangulation` and the strain fit -- the
    /// table that shows what the pipeline actually spends its time on. It is
    /// three rows where the old per-frame stereo search had six, and that is the
    /// point of the architecture rather than a cosmetic difference.
    pub stages: Vec<(String, f64)>,
}

/// One stored point record, in the order [`CloudVariable`] reads it.
///
/// # Two orders, and the bug they caused
///
/// [`StereoFrame::points`] stores `[x, y, z, u, v, w, zncc, e1]` -- position,
/// then displacement, then the quality figure. That is the order the PLY
/// writer, the results table and the time series all read, and it is the order
/// a person reading a data file expects.
///
/// [`Cloud::points`] stores `[x, y, z, zncc, u, v, w, e1]`, because the
/// viewport wants the colour value next to the position and the displacement
/// vectors are an optional overlay. [`CloudVariable::value_of`] reads *that*
/// order, as does the front end's vector and profile code.
///
/// Two orders for one record is one too many, and the price was paid: the 3D
/// 云图 was painted with `v` when the picker said `u`, with `w` when it said
/// `v`, and with `zncc` when it said `w`, because `value_of` was handed a
/// record in the other order. Nothing failed -- the picture was simply of a
/// different quantity than its legend, which is the kind of error a screenshot
/// cannot show.
///
/// So there is exactly one conversion, here, and both consumers call it.
#[inline]
fn viewport_record(p: &[f32; 8]) -> [f32; 8] {
    [p[0], p[1], p[2], p[6], p[3], p[4], p[5], p[7]]
}

/// What a stereo frame's cloud and its per-camera map can be coloured by.
///
/// Not [`hicorr_io::OutputVariable`]: that enum is the original implementation's table of per-POI
/// outputs, and a stereo frame carries a subset of them *plus* the major
/// in-plane principal strain, which is a different quantity from `exx`. Two
/// lists would be two definitions of "the strain the map shows"; this is the
/// one, and the picker's keys are its names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CloudVariable {
    U,
    V,
    W,
    /// `sqrt(u² + v² + w²)`, in millimetres.
    Magnitude,
    /// Major in-plane principal strain, or `NaN` when the run had no strain
    /// stage.
    Strain,
    Zncc,
}

impl CloudVariable {
    /// The key the front end's picker uses.
    pub const fn name(self) -> &'static str {
        match self {
            CloudVariable::U => "u",
            CloudVariable::V => "v",
            CloudVariable::W => "w",
            CloudVariable::Magnitude => "magnitude",
            CloudVariable::Strain => "e1",
            CloudVariable::Zncc => "zncc",
        }
    }

    /// Parse the picker's key, or a name a person would type.
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name.trim().to_ascii_lowercase().as_str() {
            "u" => CloudVariable::U,
            "v" => CloudVariable::V,
            "w" => CloudVariable::W,
            "magnitude" | "|d|" | "d" | "total" | "disp" => CloudVariable::Magnitude,
            "e1" | "strain" | "principal" => CloudVariable::Strain,
            "zncc" => CloudVariable::Zncc,
            _ => return None,
        })
    }

    /// This variable's value in one stored point record.
    ///
    /// The record is `[x, y, z, zncc, u, v, w, e1]` -- the *viewport* order,
    /// which is what [`Cloud::points`] holds. It is not the batch's order
    /// (`[x, y, z, u, v, w, zncc, e1]`, see [`StereoFrame::points`]); a record
    /// in that order has to go through `viewport_record` first.
    ///
    /// It is also not [`OutputVariable`]'s order, because the viewport reads
    /// the first four without knowing about displacement. This is the one place
    /// the difference is written down.
    pub fn value_of(self, point: &[f32; 8]) -> Option<f32> {
        Some(match self {
            CloudVariable::U => point[4],
            CloudVariable::V => point[5],
            CloudVariable::W => point[6],
            CloudVariable::Magnitude => point[4].hypot(point[5]).hypot(point[6]),
            CloudVariable::Strain => point[7],
            CloudVariable::Zncc => point[3],
        })
    }
}

/// A sequence of stereo frames, every one measured against the same reference.
pub struct StereoBatch {
    pub reference: usize,
    /// The cameras' image size, which is the coordinate system a per-camera map
    /// is drawn in.
    pub image_size: (usize, usize),
    /// Camera-1 image coordinates of the lattice, one row per point: index i of
    /// a frame's `points` is this lattice point, in every frame.
    pub lattice: Vec<[f32; 2]>,
    pub frames: Vec<StereoFrame>,
    pub cancelled: bool,
    pub total_ms: f64,
    /// What the run's *one* stereo match cost, in milliseconds.
    ///
    /// Reported separately from `total_ms` because it is the number the
    /// architecture is about: it used to be paid per frame, and now it is paid
    /// once. On a long run it is the difference between a constant and a slope.
    pub reference_ms: f64,
    /// How many of the lattice points the stereo match reconstructed.
    ///
    /// The ceiling on every frame that follows: a point with no reference
    /// position has nothing to be displaced from, so no amount of tracking
    /// recovers it. A run whose frames keep a third of the lattice because the
    /// reference pair kept a third is a run that needs a better calibration, not
    /// a better tracker.
    pub reference_reconstructed: usize,
}

/// Per-frame progress of a sequence run.
#[derive(Clone, serde::Serialize)]
pub struct StereoProgress {
    pub done: usize,
    pub total: usize,
    pub target: usize,
    pub reconstructed: usize,
    pub unmatched: usize,
    pub points: usize,
    pub mean_zncc: f32,
    pub elapsed_ms: f64,
    /// RMS epipolar residual of the frame just finished, in pixels.
    pub epipolar_rms: f32,
    /// Points the neighbourhood filter discarded this frame.
    pub outliers: usize,
    /// Which frame the current epoch is measured against.
    pub reference_frame: usize,
}

/// The displacement field of one frame: pick out the reconstructed points.
///
/// Returns the points, their lattice indices (parallel to the points), the
/// mean ZNCC, and the count.
fn frame_points(
    pois: &[StereoPoi],
    has_strain: bool,
) -> (Vec<[f32; 8]>, Vec<[f32; 2]>, Vec<[f32; 2]>, Vec<u32>, f32, usize) {
    let mut points = Vec::with_capacity(pois.len());
    // Where each point landed in each camera's own image, parallel to `points`.
    // `t1_x/t1_y` is the point in view 1 after tracking, `t2_x/t2_y` the same
    // material point in view 2, so a map in a camera's own pixels needs no
    // projection at all -- only the coordinates that were already measured and
    // used to be thrown away.
    let mut left = Vec::with_capacity(pois.len());
    let mut right = Vec::with_capacity(pois.len());
    let mut indices = Vec::with_capacity(pois.len());
    let (mut sum, mut n) = (0.0f32, 0usize);
    for (i, p) in pois.iter().enumerate() {
        let z = p.result.r1t2_zncc;
        // Reconstructed, not merely scored. The sequence leaves `NaN` in both
        // coordinate triples when it could not triangulate, and a point can
        // track confidently in both views yet fall outside the epipolar
        // tolerance -- it then has no position, and a `NaN` in the cloud would
        // take the frame's depth range with it.
        if p.ref_coor.z.is_finite() && p.tar_coor.z.is_finite() {
            points.push([
                p.ref_coor.x,
                p.ref_coor.y,
                p.ref_coor.z,
                p.deformation.u,
                p.deformation.v,
                p.deformation.w,
                z,
                if has_strain {
                    major_in_plane(&p.strain)
                } else {
                    f32::NAN
                },
            ]);
            left.push([p.result.t1_x, p.result.t1_y]);
            right.push([p.result.t2_x, p.result.t2_y]);
            indices.push(i as u32);
            sum += z;
            n += 1;
        }
    }
    let count = points.len();
    (points, left, right, indices, sum / n.max(1) as f32, count)
}

/// A coloured map of one frame's field, in one camera's own image pixels.
///
/// `view` is 0 for the left camera and 1 for the right. The raster is the image
/// that camera saw, so a point's colour sits where that point was *measured* --
/// there is no projection to do, because the three matches already produced the
/// coordinate in each camera's frame and the batch stores both. Before this
/// existed the 云图 tab in a stereo session was empty: it read the 2D batch,
/// which a 3D run never fills.
///
/// `step` is the lattice spacing in pixels, used as the size of the square each
/// point paints. One pixel per point would be a field of dots; the spacing is
/// what makes it a field.
pub fn frame_map(
    frame: &StereoFrame,
    variable: CloudVariable,
    view: usize,
    image_size: (usize, usize),
    step: f32,
) -> Result<crate::run::MapImage, String> {
    let (width, height) = image_size;
    if width == 0 || height == 0 {
        return Err("图像尺寸未知".to_string());
    }
    let coords = match view {
        0 => &frame.left,
        1 => &frame.right,
        other => return Err(format!("只有左右两台相机，没有第 {other} 台")),
    };
    if coords.len() != frame.points.len() {
        return Err(format!(
            "这一帧的两相机坐标有 {} 个、点云有 {} 个，对不上",
            coords.len(),
            frame.points.len()
        ));
    }

    // Through `viewport_record`: `frame.points` is in the batch's order, and
    // `value_of` reads the viewport's. See `viewport_record` for what happened
    // the last time these two were confused.
    let values: Vec<f32> = frame
        .points
        .iter()
        .map(|p| variable.value_of(&viewport_record(p)).unwrap_or(f32::NAN))
        .collect();
    let (min, max) = map_range(&values);
    let rgb = colorize_map(&values, MapRange::Fixed(min, max), MAP_RAMP);

    let mut rgba = vec![0u8; width * height * 4];
    let side = (step.round() as i32 + 1).max(2);
    let half = side / 2;
    for (i, xy) in coords.iter().enumerate() {
        if !values[i].is_finite() || !xy[0].is_finite() || !xy[1].is_finite() {
            continue;
        }
        let (cx, cy) = (xy[0].round() as i32, xy[1].round() as i32);
        let c = &rgb[i * 3..i * 3 + 3];
        for dy in -half..=half {
            let y = cy + dy;
            if y < 0 || y >= height as i32 {
                continue;
            }
            for dx in -half..=half {
                let x = cx + dx;
                if x < 0 || x >= width as i32 {
                    continue;
                }
                let o = (y as usize * width + x as usize) * 4;
                rgba[o] = c[0];
                rgba[o + 1] = c[1];
                rgba[o + 2] = c[2];
                rgba[o + 3] = 255;
            }
        }
    }

    let data = crate::run::encode_rgba_png(&rgba, width, height)?;
    Ok(crate::run::MapImage {
        data,
        width,
        height,
        min,
        max,
        variable: variable.name().to_string(),
    })
}

/// The colour range for a sparse field: p1..p99, or the full span when there
/// are too few values for a percentile to mean anything.
fn map_range(values: &[f32]) -> (f32, f32) {
    let mut finite: Vec<f32> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.is_empty() {
        return (0.0, 1.0);
    }
    if finite.len() < 1000 {
        let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
        for v in &finite {
            lo = lo.min(*v);
            hi = hi.max(*v);
        }
        return (lo, if hi > lo { hi } else { lo + 1e-6 });
    }
    finite.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let at = |q: f32| finite[((finite.len() - 1) as f32 * q) as usize];
    let (lo, hi) = (at(0.01), at(0.99));
    (lo, if hi > lo { hi } else { lo + 1e-6 })
}

/// Run the stereo pipeline over a frame range against one reference frame.
///
/// The reference images are decoded once for the whole sequence; the same two
/// files would otherwise be decoded once per frame, which is half the I/O
/// spent on nothing. Frames run from 0 through `end` -- the reference frame
/// itself measures zero displacement, and frames before it measure negative
/// displacement, same as the 2D batch.
pub fn run_sequence(
    first_frames: &[PathBuf],
    second_frames: &[PathBuf],
    reference: usize,
    end: usize,
    first_camera: &Calibration,
    second_camera: &Calibration,
    shared: &hicorr::Dic2DPlan,
    roi: Option<&crate::roi::Roi>,
    settings: StereoRun,
    cancel: &std::sync::atomic::AtomicBool,
    mut progress: impl FnMut(StereoProgress),
) -> Result<StereoBatch, String> {
    if first_frames.len() != second_frames.len() {
        return Err(format!(
            "两台帧数不同：{} vs {}",
            first_frames.len(),
            second_frames.len()
        ));
    }
    let count = first_frames.len();
    if reference >= count {
        return Err(format!("参考帧 {reference} 不在序列里（共 {count} 帧）"));
    }
    if end >= count {
        return Err(format!("结束帧 {end} 不在序列里（共 {count} 帧）"));
    }
    let load = |frames: &[PathBuf], index: usize| -> Result<Arc<Image2D>, String> {
        let path = frames
            .get(index)
            .ok_or_else(|| format!("第 {index} 帧超出范围（共 {}）", frames.len()))?;
        load_image_2d(path)
            .map(Arc::new)
            .map_err(|e| format!("{}：{e}", path.display()))
    };
    let first_reference = load(first_frames, reference)?;
    let second_reference = load(second_frames, reference)?;
    let image_size = first_reference.dims();
    let (mut plan_seed, pois) =
        plan_and_lattice(&first_reference, first_camera, second_camera, shared, &settings, roi)?;
    plan_seed.epipolar_tolerance = settings.epipolar_tolerance.max(0.05);
    plan_seed.outlier_sigma = settings.outlier_sigma.max(0.0);

    // ------------------------------------------------------------------
    // The stereo match of the whole run. There is exactly one.
    // ------------------------------------------------------------------
    //
    // This used to happen per frame, three times over: `r1->r2` (here), `t1->t2`
    // (an epipolar search against the deformed pair, 5.3 s of a 9.7 s frame at
    // 184 161 points) and a cross `r1->t2` refinement. Only the first is a
    // measurement of something that does not change: the correspondence between
    // the cameras. The other two are that same correspondence, re-derived every
    // frame from images that have moved.
    //
    // Fixing it here turns every frame into two 2D tracks and a triangulation.
    // See `hicorr::stereo_sequence` for the cost argument and for the epipolar
    // residual that replaces the cross match's job as a consistency check.
    let stereo_started = std::time::Instant::now();
    let reference_state = hicorr::StereoReference::measure(
        &first_reference,
        &second_reference,
        first_camera,
        second_camera,
        &pois,
        &plan_seed,
    )
    .map_err(|e| format!("参考态立体匹配失败：{e}"))?;
    let reference_ms = stereo_started.elapsed().as_secs_f64() * 1e3;
    let reference_reconstructed = reference_state.reconstructed();

    let lattice: Vec<[f32; 2]> = pois.iter().map(|p| [p.location.x, p.location.y]).collect();
    let mut sequence = hicorr::StereoSequence::new(
        reference_state,
        pois.iter().map(|p| p.location).collect(),
        reference,
    );

    // Re-referencing is an epoch boundary now, not a per-frame decision: it
    // costs a triangulation pass and two gradient maps, and it resets the
    // correspondence the whole epoch is built on. The policy is unchanged -- the
    // same `refresh_every` -- but what it triggers is cheaper, because the
    // previous frame has already tracked both cameras and its answer *is* the
    // new correspondence.
    let refresh = plan_seed.refresh_every;
    // What the last frame kept, for the adaptive guess's trigger. Zero, not the
    // POI count: the first frame has no predecessor to fall from.
    let mut previous_kept = 0usize;
    // 纯 SIFT, if that is what the run asked for. Every frame's seed is then a
    // keypoint match against the epoch's reference, with the reference's own
    // features cached for the epoch. See `FeatureSeed` for why this is a policy
    // the batch has to honour rather than a hint it may ignore.
    let forced_feature = settings.initial_guess == InitialGuess::Feature;
    let mut features = if forced_feature {
        Some(FeatureSeed::new(sequence.reference().left()))
    } else {
        None
    };

    progress(StereoProgress {
        done: 0,
        total: end + 1,
        target: 0,
        reconstructed: 0,
        unmatched: 0,
        points: pois.len(),
        mean_zncc: 0.0,
        epipolar_rms: f32::NAN,
        outliers: 0,
        reference_frame: reference,
        elapsed_ms: 0.0,
    });

    let total = end + 1;
    let mut frames_out = Vec::with_capacity(total);
    let mut cancelled = false;
    let started = std::time::Instant::now();
    for target in 0..=end {
        if cancel.load(std::sync::atomic::Ordering::Relaxed) {
            cancelled = true;
            break;
        }
        let first_target = load(first_frames, target)?;
        let second_target = load(second_frames, target)?;
        let frame_started = std::time::Instant::now();
        let forced = match features.as_mut() {
            Some(seed) => Some(seed.pairs(
                sequence.reference_frame(),
                sequence.reference().left(),
                &first_target,
            )?),
            None => None,
        };
        let first_seed = match &forced {
            Some(pairs) => hicorr::TrackSeed::Feature(pairs),
            // 帧间种子 is a real choice in 3D too, not a 2D-only leftover: off
            // means every frame re-acquires its own displacement with an FFT-CC
            // guess instead of extrapolating the last one. It is several times
            // slower and it is the right answer for a test whose frames are not
            // a sequence in time -- a paused and resumed load, or a set of
            // images acquired out of order.
            None if shared.temporal_seed => hicorr::TrackSeed::Previous,
            None => hicorr::TrackSeed::Scratch,
        };
        let mut report = sequence
            .track(&first_target, &second_target, &plan_seed, first_seed)
            .map_err(|e| format!("第 {target} 帧跟踪失败：{e}"))?;

        // SIFT, but only where it earns its cost.
        //
        // The temporal seed is two frames deep, so a frame whose increment is
        // larger than the seed can absorb loses the lock for every point at
        // once -- and a corrupted seed would then be carried into the next
        // frame. SIFT's keypoint match has no such limit and costs 1.6 s a frame
        // on a 2448 x 2048 pair, so running it on every frame to rescue the few
        // that need it is the wrong trade.
        //
        // "Failed" is measured against the *previous* frame rather than against
        // the POI count: a coupon has background around it, so a healthy frame
        // keeps a third of its points and a fixed fraction would fire on every
        // frame.
        // The retry is for the 自适应 policy. A run that asked for SIFT on every
        // frame has already had it, and retrying would pay for a second
        // detection to reach the same answer.
        if settings.fallback_to_sift && !forced_feature {
            let kept = report
                .pois
                .iter()
                .filter(|p| p.result.r1t2_zncc >= settings.zncc_threshold)
                .count();
            if previous_kept > 0 && kept * 2 < previous_kept {
                let epoch_reference = sequence.reference().left().clone();
                if let Ok(pairs) = feature_pairs(&epoch_reference, &first_target) {
                    // The retry advances the sequence's temporal state, so a
                    // retry that turns out worse has to be rolled back -- and
                    // rolled back *before* the next frame reads it.
                    let before = sequence.snapshot();
                    if let Ok(better) = sequence.track(
                        &first_target,
                        &second_target,
                        &plan_seed,
                        hicorr::TrackSeed::Feature(&pairs),
                    ) {
                        let better_kept = better
                            .pois
                            .iter()
                            .filter(|p| p.result.r1t2_zncc >= settings.zncc_threshold)
                            .count();
                        if better_kept > kept {
                            report = better;
                        } else {
                            sequence.restore(before);
                        }
                    } else {
                        sequence.restore(before);
                    }
                }
            }
        }

        previous_kept = report
            .pois
            .iter()
            .filter(|p| p.result.r1t2_zncc >= settings.zncc_threshold)
            .count();

        // The displacement in `report` is already the total since frame 0: the
        // sequence owns the accumulation now, because it is the only thing that
        // knows where the epoch boundaries were. The app used to add it here,
        // and had to be right about a vector that the reference swap also
        // rewrote.
        let frame_ms = frame_started.elapsed().as_secs_f64() * 1e3;
        let (points, left, right, indices, mean_zncc, reconstructed) =
            frame_points(&report.pois, settings.strain.is_some());
        // Not reconstructed, which is not the same as "not tracked": a point
        // can track confidently in both views and still be rejected by the
        // epipolar test, and it then has no position. Counting only the
        // tracking failures made `reconstructed + unmatched` fall short of the
        // lattice, and the window's "重建 X/Y" read a Y that was smaller than
        // the number of points it asked the pipeline for.
        let unmatched = report.pois.len().saturating_sub(report.reconstructed);
        let parallax = report.parallax.map(|(x, y)| (x[2], y[2]));
        let stages: Vec<(String, f64)> = report
            .stages
            .iter()
            .map(|s| (s.stage.to_string(), s.elapsed.as_secs_f64() * 1e3))
            .collect();
        progress(StereoProgress {
            done: target + 1,
            total,
            target,
            reconstructed,
            unmatched,
            points: report.pois.len(),
            mean_zncc,
            epipolar_rms: report.epipolar_rms,
            outliers: report.outliers,
            reference_frame: report.reference_frame,
            elapsed_ms: started.elapsed().as_secs_f64() * 1e3,
        });

        // Re-reference, if the policy says so and there is another frame to
        // measure against it. The count comes from the sequence rather than
        // from a counter here: `frames_in_epoch` is the same number, it is
        // reset by the operation it is counting towards, and two counters for
        // one policy is how a run configured for five frames starts refreshing
        // on the sixth.
        if let Some(every) = refresh {
            if sequence.frames_in_epoch() >= every.max(1) && target < end {
                sequence
                    .re_reference(
                        &report,
                        first_target.clone(),
                        second_target.clone(),
                        first_camera,
                        second_camera,
                        settings.zncc_threshold,
                        target,
                    )
                    .map_err(|e| format!("第 {target} 帧换参考失败：{e}"))?;
            }
        }

        let strain = strain_range(&report.pois, settings.zncc_threshold);
        frames_out.push(StereoFrame {
            target,
            points,
            left,
            right,
            indices,
            reconstructed,
            unmatched,
            strain,
            total_ms: frame_ms,
            parallax,
            epipolar_rms: report.epipolar_rms,
            outliers: report.outliers,
            reference_frame: report.reference_frame,
            stages,
        });
    }
    Ok(StereoBatch {
        reference,
        image_size,
        lattice,
        frames: frames_out,
        cancelled,
        total_ms: started.elapsed().as_secs_f64() * 1e3,
        reference_ms,
        reference_reconstructed,
    })
}

impl StereoFrame {
    /// The cloud this frame makes, shaped like `StereoResult::cloud`: the
    /// viewport reads only x, y, z and the ZNCC, so the displacement columns
    /// stay in the batch's own record until a view needs them.
    pub fn cloud(&self) -> Cloud {
        let mut z_min = f32::INFINITY;
        let mut z_max = f32::NEG_INFINITY;
        let mut points = Vec::with_capacity(self.points.len());
        for p in &self.points {
            z_min = z_min.min(p[2]);
            z_max = z_max.max(p[2]);
            points.push(viewport_record(p));
        }
        if points.is_empty() {
            z_min = 0.0;
            z_max = 0.0;
        }
        let planarity = hicorr::stereo_pipeline::planarity(&points);
        Cloud {
            points,
            indices: self.indices.clone(),
            z_min,
            z_max,
            parallax: self.parallax,
            planarity,
            strain: self.strain,
            total_ms: self.total_ms,
        }
    }
}

/// One lattice point's history across every frame of a batch.
///
/// The 3D twin of the 2D `poi_series`: the 曲线 view plots displacement against
/// frame number for the point the user picked. Frames where this point did not
/// measure report NaN rather than being skipped -- the x axis stays the whole
/// sequence, so a gap reads as a gap and not as a renumbered timeline.
#[derive(Debug, Clone, serde::Serialize)]
pub struct StereoSeries {
    /// The point's position in camera 1's image, in pixels.
    pub x: f32,
    pub y: f32,
    /// The frame index of every sample, ascending.
    pub frames: Vec<usize>,
    /// Displacement in millimetres; NaN where the point missed that frame.
    pub u: Vec<f32>,
    pub v: Vec<f32>,
    pub w: Vec<f32>,
    /// Depth in millimetres; NaN where the point missed that frame.
    pub z: Vec<f32>,
}

/// The time history of one lattice point across a stored batch.
///
/// `index` is a lattice position (a row of [`StereoBatch::lattice`]), which is
/// what the front end's selection names -- not a position in any frame's
/// filtered `points`.
pub fn series(batch: &StereoBatch, index: usize) -> Option<StereoSeries> {
    let [x, y] = *batch.lattice.get(index)?;
    let mut out = StereoSeries {
        x,
        y,
        frames: Vec::with_capacity(batch.frames.len()),
        u: Vec::with_capacity(batch.frames.len()),
        v: Vec::with_capacity(batch.frames.len()),
        w: Vec::with_capacity(batch.frames.len()),
        z: Vec::with_capacity(batch.frames.len()),
    };
    for frame in &batch.frames {
        // `indices` is ascending (the lattice is walked in order), so a moving
        // cursor finds each frame's match without rescanning from the front.
        let found = frame
            .indices
            .binary_search(&(index as u32))
            .ok()
            .map(|pos| frame.points[pos]);
        let nan = [f32::NAN; 8];
        let p = found.unwrap_or(nan);
        out.frames.push(frame.target);
        out.u.push(p[3]);
        out.v.push(p[4]);
        out.w.push(p[5]);
        out.z.push(p[2]);
    }
    Some(out)
}

use std::sync::Arc;

#[cfg(test)]
mod tests {
    /// The decodable frames of one camera folder, in order.
    fn frames_in(dir: &Path) -> Result<Vec<PathBuf>, String> {
        let paths = hicorr_io::image::slice_paths(dir, "").map_err(|e| e.to_string())?;
        if paths.is_empty() {
            return Err(format!("{} 里没有能解码的图像", dir.display()));
        }
        Ok(paths)
    }

    use super::*;

    /// A series is the point's history across the *whole* sequence: frames the
    /// point missed read NaN, at their own frame index, rather than shrinking
    /// the x axis. And the lattice index is the identity, not the position in
    /// the filtered `points` -- the two diverge the first time any point fails.
    #[test]
    fn a_series_spans_every_frame_and_names_its_gaps() {
        let batch = StereoBatch {
            reference: 0,
            image_size: (64, 64),
            lattice: vec![[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]],
            frames: vec![
                StereoFrame {
                    target: 0,
                    // Point 1 missing, points 0 and 2 present.
                    points: vec![
                        [0., 0., 100., 1., 2., 3., 0.95, 1e-4],
                        [0., 0., 110., 4., 5., 6., 0.93, 2e-4],
                    ],
                    left: vec![[0.0, 0.0]; 2],
                    right: vec![[0.0, 0.0]; 2],
                    indices: vec![0, 2],
                    reconstructed: 2,
                    strain: None,
                    unmatched: 1,
                    total_ms: 1.0,
                    parallax: None,
                    epipolar_rms: 0.2,
                    outliers: 0,
                    reference_frame: 0,
                    stages: vec![("left_track".to_string(), 1.0)],
                },
                StereoFrame {
                    target: 1,
                    points: vec![[0., 0., 100., -1., -2., -3., 0.9, 3e-4]],
                    left: vec![[0.0, 0.0]; 1],
                    right: vec![[0.0, 0.0]; 1],
                    indices: vec![1],
                    reconstructed: 1,
                    strain: None,
                    unmatched: 2,
                    total_ms: 1.0,
                    parallax: None,
                    epipolar_rms: 0.2,
                    outliers: 0,
                    reference_frame: 0,
                    stages: vec![("left_track".to_string(), 1.0)],
                },
            ],
            cancelled: false,
            total_ms: 2.0,
            reference_ms: 500.0,
            reference_reconstructed: 3,
        };
        let s = series(&batch, 1).expect("the point exists in the lattice");
        assert_eq!((s.x, s.y), (30.0, 40.0));
        assert_eq!(s.frames, vec![0, 1]);
        assert!(s.u[0].is_nan() && s.z[0].is_nan(), "frame 0 missed this point");
        assert_eq!(s.u[1], -1.0);
        assert_eq!(s.w[1], -3.0);
        // An index beyond the lattice is nobody's point.
        assert!(series(&batch, 3).is_none());
    }

    /// The DIC Challenge stereo sample, when it has been downloaded.
    fn sample() -> Option<PathBuf> {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../data/StereoSample5 - Experimental Tension");
        dir.is_dir().then_some(dir)
    }

    /// A frame's map is drawn in each camera's own pixels.
    ///
    /// The three matches already measured where every point landed in both
    /// cameras, so the map is a raster of those coordinates -- no projection.
    /// The two cameras see the same field at different pixel positions, and a
    /// map that put both at the same place would be drawing view 1 twice.
    #[test]
    fn the_frame_map_paints_each_camera_where_the_match_put_it() {
        use base64::Engine;

        let frame = StereoFrame {
            target: 0,
            points: vec![[0.0, 0.0, 200.0, 0.99, 1.0, 2.0, 3.0, 1e-4]],
            left: vec![[10.0, 12.0]],
            right: vec![[90.0, 14.0]],
            indices: vec![0],
            reconstructed: 1,
            unmatched: 0,
            strain: None,
            total_ms: 0.0,
            parallax: None,
            epipolar_rms: 0.1,
            outliers: 0,
            reference_frame: 0,
            stages: Vec::new(),
        };

        for (view, at) in [(0usize, (10u32, 12u32)), (1usize, (90u32, 14u32))] {
            let map =
                frame_map(&frame, CloudVariable::U, view, (128, 64), 4.0).expect("a map");
            assert_eq!((map.width, map.height), (128, 64));
            let bytes = base64::engine::general_purpose::STANDARD
                .decode(&map.data)
                .expect("base64");
            let decoded = image::load_from_memory(&bytes).expect("a PNG").to_rgba8();
            assert_eq!(decoded.dimensions(), (128, 64));
            let pixel = decoded.get_pixel(at.0, at.1);
            assert_eq!(pixel[3], 255, "view {view}: nothing painted at {at:?}");
            // A corner is outside the painted square, so it stays transparent --
            // which is what makes the ROI visible as a region.
            assert_eq!(decoded.get_pixel(0, 0)[3], 0, "view {view}: painted the corner");
        }

        // A third camera does not exist.
        assert!(frame_map(&frame, CloudVariable::U, 2, (128, 64), 4.0).is_err());
    }

    /// The map paints the variable the picker names, not its neighbour.
    ///
    /// This is the layout bug, pinned. `StereoFrame::points` stores
    /// `[x, y, z, u, v, w, zncc, e1]` and `CloudVariable::value_of` reads
    /// `[x, y, z, zncc, u, v, w, e1]`; the map used to hand it the first and
    /// read `v` for `u`, `w` for `v` and `zncc` for `w`. Nothing failed --
    /// the 云图 tab painted a real field, just not the one its legend named,
    /// which is precisely the kind of error a picture cannot expose.
    ///
    /// The assertion is on the colour range rather than on a pixel: `min` and
    /// `max` are the extremes of the values that were painted, so they name the
    /// quantity exactly. Each of the four columns gets a distinct pair, so
    /// reading the wrong one cannot pass.
    #[test]
    fn the_frame_map_paints_the_variable_the_picker_names() {
        let frame = StereoFrame {
            target: 0,
            // x, y, z, u, v, w, zncc, e1 -- the batch's order.
            points: vec![
                [0.0, 0.0, 200.0, 1.0, 10.0, 100.0, 0.75, 0.0],
                [1.0, 0.0, 200.0, 3.0, 30.0, 300.0, 0.95, 0.0],
            ],
            left: vec![[10.0, 12.0], [14.0, 12.0]],
            right: vec![[90.0, 14.0], [94.0, 14.0]],
            indices: vec![0, 1],
            reconstructed: 2,
            unmatched: 0,
            strain: None,
            total_ms: 0.0,
            parallax: None,
            epipolar_rms: 0.1,
            outliers: 0,
            reference_frame: 0,
            stages: Vec::new(),
        };

        for (variable, lo, hi) in [
            (CloudVariable::U, 1.0f32, 3.0f32),
            (CloudVariable::V, 10.0, 30.0),
            (CloudVariable::W, 100.0, 300.0),
            (CloudVariable::Zncc, 0.75, 0.95),
        ] {
            let map = frame_map(&frame, variable, 0, (64, 64), 4.0).expect("a map");
            assert!(
                (map.min - lo).abs() < 1e-6 && (map.max - hi).abs() < 1e-6,
                "{:?} painted {}..{}, expected {lo}..{hi}",
                variable,
                map.min,
                map.max
            );
        }
    }

    /// The lattice honours the ROI.
    ///
    /// A 3D run measured the whole frame whatever the ROI said. That is both
    /// slow -- a coupon occupies a third of a 2448 x 2048 frame -- and wrong,
    /// because the background reconstructs with it and its motion is not the
    /// specimen's.
    #[test]
    fn the_lattice_stays_inside_the_roi() {
        use crate::roi::{Roi, RoiShape};

        let dims = (200usize, 160usize);
        let all = lattice_inside(dims, 10, 10.0, None);
        assert!(all.len() > 20, "{} points over the whole frame", all.len());

        let roi = Roi::new(RoiShape::Rect {
            x0: 60.0,
            y0: 40.0,
            x1: 130.0,
            y1: 110.0,
        });
        let inside = lattice_inside(dims, 10, 10.0, Some(&roi));
        assert!(!inside.is_empty());
        assert!(
            inside.len() < all.len(),
            "the ROI did not narrow the lattice: {} vs {}",
            inside.len(),
            all.len()
        );
        for p in &inside {
            assert!(
                roi.contains(p.location.x, p.location.y),
                "({}, {}) is outside the ROI",
                p.location.x,
                p.location.y
            );
        }

        // A region the stereo margin excludes gives an empty lattice, not a
        // frame-wide one: the caller turns that into "ROI 里没有一个点".
        let corner = Roi::new(RoiShape::Rect {
            x0: 0.0,
            y0: 0.0,
            x1: 20.0,
            y1: 20.0,
        });
        assert!(lattice_inside(dims, 10, 10.0, Some(&corner)).is_empty());
    }

    /// The whole chain: calibrate, save, load, correlate a pair, and check that
    /// the surface comes out where the calibration says it is.
    ///
    /// The check is not "the numbers look plausible". A flat plate's depth is
    /// nearly constant, so a wrong baseline or focal length shows up as a tilt or
    /// a bow; and the temporal displacement between two consecutive frames of a
    /// tensile test is small and uniform, so a wrong match shows up as a spread.
    #[test]
    fn the_stereo_chain_runs_end_to_end() {
        let Some(root) = sample() else {
            return;
        };
        let calibration_dir = root.join("Cal12x9-3.5mm");
        let pairs = calib::pairs_in(&calibration_dir).expect("pairs");
        let solved = calibrate(
            &pairs,
            &calib::BoardSpec {
                spacing: CHALLENGE_SPACING,
                ..Default::default()
            },
            CalibOptions::default(),
            // This folder's mono fits are around 0.8 px, so the production
            // default of 0.1 would reject every frame. The end-to-end test is
            // about the chain running, not about the threshold.
            1.5,
        )
        .expect("calibrates");
        let (rig, used, failed) = (
            solved.rig,
            solved.detection.views.len(),
            solved.detection.poses.len() - solved.detection.views.len(),
        );
        eprintln!(
            "calibrated from {used} poses ({failed} failed); board {} x {} with {} marks at {:?}, {} views placed / {} rejected",
            solved.detection.board.rows,
            solved.detection.board.cols,
            solved.detection.board.marks.len(),
            solved.detection.board.marks,
            solved.detection.board.placed,
            solved.detection.board.rejected
        );
        for pose in solved.detection.poses.iter().filter(|p| !p.used).take(8) {
            eprintln!(
                "  {}: left {} right {} shared {} -- {}",
                pose.stem,
                pose.left_dots,
                pose.right_dots,
                pose.shared,
                pose.reason.as_deref().unwrap_or("?")
            );
        }

        eprintln!(
            "  rms {:.4} px (per camera {:.4} / {:.4}), fx {:.1}, cx {:.1}, k1 {:.4} k2 {:.3} k3 {:.3}, baseline {:.2} mm",
            rig.report.rms,
            rig.report.per_camera_rms[0],
            rig.report.per_camera_rms[1],
            rig.first.intrinsics.fx,
            rig.first.intrinsics.cx,
            rig.first.intrinsics.k1,
            rig.first.intrinsics.k2,
            rig.first.intrinsics.k3,
            (rig.second.extrinsics.tx.powi(2)
                + rig.second.extrinsics.ty.powi(2)
                + rig.second.extrinsics.tz.powi(2))
            .sqrt()
        );
        // The detection picture the window shows is the frame itself, with the
        // dots drawn over it by the viewport -- there is no second preview to
        // check any more, so nothing to assert here.

        let out = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/calibration.json");
        save_calibration(&out, &rig, (2448, 2048)).expect("saves");
        let (first, second, distance) = load_calibration(&out).expect("loads");
        let distance = distance.expect("the file records where the target was");
        assert!(
            (distance - 188.0).abs() < 40.0,
            "the recorded target distance is {distance:.1} mm"
        );
        assert!(
            (first.intrinsics.fx - rig.first.intrinsics.fx).abs() < 1.0,
            "the file did not round-trip the focal length"
        );

        let left = frames_in(&root.join("StereoTensile-LR/L")).expect("left frames");
        let right = frames_in(&root.join("StereoTensile-LR/R")).expect("right frames");
        // The run the window makes: a sequence from frame 0 to frame 1, with
        // frame 0 as its own reference. That is also the smallest possible
        // sequence, which is why there is no separate single-pair entry point
        // any more -- one code path, and this test drives it.
        let run = |guess: hicorr::InitialGuess| -> StereoBatch {
            run_sequence(
                &left,
                &right,
                0,
                1,
                &first,
                &second,
                &hicorr::Dic2DPlan::default(),
                None,
                StereoRun {
                    subset_radius: 24,
                    grid_step: 40.0,
                    zncc_threshold: 0.9,
                    strain: None,
                    distance: Some(distance),
                    fallback_to_sift: false,
                    initial_guess: guess,
                    epipolar_tolerance: 1.5,
                    // The filter the sequence runs by default. Off would be the
                    // wrong thing to pin here: the end-to-end test exists to
                    // drive the chain the window drives.
                    outlier_sigma: 4.0,
                },
                &std::sync::atomic::AtomicBool::new(false),
                |_| {},
            )
            .expect("correlates")
        };

        let batch = run(hicorr::InitialGuess::Fftcc);
        let frame = batch
            .frames
            .iter()
            .find(|f| f.target == 1)
            .expect("frame 1");
        let matched = frame
            .points
            .iter()
            .filter(|p| p[6] >= 0.9)
            .count();
        eprintln!(
            "{} POIs, {} reconstructed, {} unmatched, {:.0} ms, {matched} above 0.9, \
             epi rms {:.3} px",
            batch.lattice.len(),
            frame.reconstructed,
            frame.unmatched,
            frame.total_ms,
            frame.epipolar_rms
        );
        for stage in &frame.stages {
            eprintln!("  {:<16} {:6.1} ms", stage.0, stage.1);
        }

        // The cloud is what the 3D tab draws, so it has to agree with the
        // measurement: one point per reconstructed POI, no point left at the
        // origin, and a depth range that brackets the plate.
        let cloud = frame.cloud();
        assert_eq!(
            cloud.points.len(),
            frame.reconstructed,
            "the cloud has {} points for {} reconstructed",
            cloud.points.len(),
            frame.reconstructed
        );
        assert!(
            cloud.points.iter().all(|p| p[2] != 0.0),
            "a point that was never reconstructed reached the cloud"
        );
        assert!(
            cloud.z_min < cloud.z_max && cloud.z_min > 100.0 && cloud.z_max < 3000.0,
            "the cloud spans {} .. {} mm",
            cloud.z_min,
            cloud.z_max
        );
        // Every point accounted for: a lattice point is either reconstructed or
        // counted as unmatched, never neither. The window's "重建 X/Y" divides
        // one by the other and would quietly under-report Y otherwise.
        assert_eq!(
            frame.reconstructed + frame.unmatched,
            batch.lattice.len(),
            "the frame's counts do not add up to the lattice"
        );

        // The other guess on the same pair. SIFT is the option a user picks
        // when the temporal displacement is too big for an FFT window, and it
        // is only honest if it produces the same answer where both work -- the
        // displacement here is a few hundredths of a millimetre, so the two
        // should agree to a small fraction of that.
        let sifted = run(hicorr::InitialGuess::Feature);
        let sifted_frame = sifted
            .frames
            .iter()
            .find(|f| f.target == 1)
            .expect("frame 1");
        // A *count* equality is the wrong assertion: SIFT fits one affine to the
        // whole pair, FFT-CC finds a peak per POI, and the two are not obliged to
        // converge the same set. On this pair SIFT reaches about half of them --
        // which is still worth having, because the batch only falls back to it on
        // frames where FFT-CC kept *less* than half. What has to hold is that
        // where both converge, they converged to the same place; that is checked
        // below and it is the property a user actually relies on.
        assert!(
            sifted_frame.reconstructed * 3 > frame.reconstructed,
            "SIFT reconstructed {} points where FFT-CC found {} -- a fallback that \
             loses two thirds of the field is not a fallback",
            sifted_frame.reconstructed,
            frame.reconstructed
        );
        // Both runs have to have *reconstructed* the point. Comparing records by
        // lattice index is what makes that checkable: a point that was not
        // reconstructed is simply absent from `indices`, and zipping the two
        // frames' point lists directly would compare different points.
        let by_index = |f: &StereoFrame| -> std::collections::HashMap<u32, [f32; 8]> {
            f.indices
                .iter()
                .copied()
                .zip(f.points.iter().copied())
                .collect()
        };
        let (plain, sift) = (by_index(frame), by_index(sifted_frame));
        let mut worst = 0.0f32;
        let mut compared = 0usize;
        for (i, a) in &plain {
            let Some(b) = sift.get(i) else { continue };
            let d = ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt();
            worst = worst.max(d);
            compared += 1;
        }
        eprintln!("  {compared} points in both; worst 3D disagreement {worst:.4} mm");
        assert!(compared > 100, "only {compared} points in both runs");
        assert!(
            worst < 0.05,
            "the two guesses disagree by {worst} mm in the reconstruction"
        );

        let z: Vec<f32> = cloud.points.iter().map(|p| p[2]).collect();
        let mean_z = z.iter().sum::<f32>() / z.len() as f32;
        let spread_z = z.iter().cloned().fold(f32::NEG_INFINITY, f32::max)
            - z.iter().cloned().fold(f32::INFINITY, f32::min);
        assert!(
            frame.unmatched * 4 < batch.lattice.len(),
            "{} of {} points did not reconstruct",
            frame.unmatched,
            batch.lattice.len()
        );
        // A plate at a few hundred millimetres, flat to a millimetre or two.
        assert!(
            mean_z > 100.0 && mean_z < 3000.0,
            "depth {mean_z:.1} mm is not a working distance"
        );
        assert!(
            spread_z < 20.0,
            "a flat plate came out {spread_z:.2} mm deep"
        );
    }
}

// ---------------------------------------------------------------------------
// The window's view of all this
// ---------------------------------------------------------------------------

/// The 3D half of the window's state.
///
/// One struct rather than two fields in `AppState` because the cloud is
/// meaningless without the rig that produced it: a run started against one
/// calibration and read back against another would plot depths from a different
/// camera pair, and nothing in the picture would say so.
#[derive(Default)]
pub struct Side {
    /// Every rig solved this session, oldest first. The window's tree shows
    /// one node per rig ("不同标定不同节点"), and switching between them must
    /// not re-solve either, so they are all kept; commands act on the active
    /// one.
    pub rigs: Vec<Rig3D>,
    /// Which of `rigs` the window is looking at.
    pub active: Option<usize>,
    /// The sequence batch, when one has run. Frames are indexed from 0; a
    /// frame the run did not reach (cancelled early) is simply absent.
    pub batch: Option<StereoBatch>,
}

impl Side {
    /// The rig the window is looking at, if any.
    pub fn rig(&self) -> Option<&Rig3D> {
        self.active.and_then(|i| self.rigs.get(i))
    }
}

/// The standard calibration flags, as the window sends them.
///
/// Field names are camelCase because that is what a JavaScript caller produces
/// without a second mapping; the conversion to the solver's own
/// [`CalibOptions`] is the one place the two spellings meet.
#[derive(Debug, Clone, Copy, Default, serde::Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct CalibFlags {
    pub fix_principal_point: bool,
    /// Hold the principal point at the sensor centre.
    ///
    /// Resolved into [`CalibOptions::principal_point`] by the command that knows
    /// the image size; it is a different statement from `fix_principal_point`,
    /// which freezes whatever the fit produced.
    pub pin_principal_point: bool,
    pub fix_focal_length: bool,
    pub fix_skew: bool,
    pub fix_k1: bool,
    pub fix_k2: bool,
    pub fix_k3: bool,
    pub zero_tangential_dist: bool,
}

impl From<CalibFlags> for CalibOptions {
    fn from(f: CalibFlags) -> Self {
        CalibOptions {
            fix_principal_point: f.fix_principal_point,
            // Resolved by the command, which is the only place that knows the
            // sensor size; `pin_principal_point` is a request, not a coordinate.
            principal_point: None,
            fix_focal_length: f.fix_focal_length,
            fix_skew: f.fix_skew,
            fix_k1: f.fix_k1,
            fix_k2: f.fix_k2,
            fix_k3: f.fix_k3,
            zero_tangential_dist: f.zero_tangential_dist,
        }
    }
}

/// A solved rig, as the window holds it.
pub struct Rig3D {
    pub first: Calibration,
    pub second: Calibration,
    /// Where the calibration target was, in millimetres, when the file records
    /// it.
    pub distance: Option<f32>,
    /// The numbers the window shows, including where the file is.
    pub summary: Summary,
    /// What the images contained, per pose. Kept so the window can show the
    /// detection it is standing on rather than only its summary.
    pub detection: calib::BoardDetection,
    /// Each camera calibrated on its own, when this session solved the folder.
    ///
    /// `None` for a rig read back from `calibration.json`: the file records the
    /// pair's answer, and the single-camera step is an intermediate the solve
    /// used to get there.
    pub mono: Option<[MonoCalibration; 2]>,
    /// The per-camera reprojection threshold this rig was solved with, in
    /// pixels, and the frame its extrinsics came from.
    ///
    /// Both are `None` for a rig read back from a file, which records neither.
    pub threshold: Option<f32>,
    pub chosen_stem: Option<String>,
}

/// The numbers a person checks before trusting a calibration.
#[derive(Debug, Clone, serde::Serialize)]
pub struct Summary {
    pub path: String,
    pub used: usize,
    pub failed: usize,
    pub rms: f32,
    pub worst_epipolar: f32,
    pub fx: f32,
    pub fy: f32,
    pub cx: f32,
    pub cy: f32,
    pub baseline: f32,
    pub distance: Option<f32>,
    /// The challenge's published answer for this rig, when it is that rig.
    pub reference_fx: Option<f32>,
    /// Every pose and what became of it, worst first.
    pub poses: Vec<PoseRow>,
}

impl Rig3D {
    /// Solve a folder of poses and keep the rig.
    ///
    /// The file is written beside the poses rather than into the project: the
    /// calibration belongs to the *camera pair*, not to the specimen, and a
    /// project that copied it would go stale the moment the rig was re-solved.
    pub fn solve(
        dir: &Path,
        pairs: &[calib::Pair],
        board: &calib::BoardSpec,
        flags: CalibOptions,
        threshold: f32,
    ) -> Result<Self, String> {
        let solved = calibrate(pairs, board, flags, threshold)?;
        let path = dir.join("calibration.json");
        // From the images, not from the window: a calibration solved while
        // nothing is open still has to record the sensor it was solved for.
        let size = calib::image_size(pairs)?;
        save_calibration(&path, &solved.rig, size)?;
        let (first, second, distance) = load_calibration(&path)?;
        // After rejection, not before: a window that says "46 poses" over a
        // solve that used 33 is telling the user the wrong number about the
        // thing it is asking them to trust.
        let used = solved.detection.poses.iter().filter(|p| p.used).count();
        let failed = solved.detection.poses.len() - used;
        let mut summary = summarise(&solved.rig, &path, used, failed, distance);
        summary.poses = solved
            .detection
            .poses
            .iter()
            .map(|p| PoseRow {
                stem: p.stem.clone(),
                rms: p.rms,
                reason: p.reason.clone(),
            })
            .collect();
        // Worst first, so a user reading the top of the list sees the frames
        // that nearly failed rather than the ones that sailed through.
        summary.poses.sort_by(|a, b| {
            b.rms
                .unwrap_or(f32::INFINITY)
                .partial_cmp(&a.rms.unwrap_or(f32::INFINITY))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        Ok(Rig3D {
            first,
            second,
            distance,
            summary,
            // Kept from the solve, not from the file: `calibration.json` records
            // the pair's answer, and the single-camera step is what produced the
            // initial guess the pair refined. A file reopened tomorrow cannot
            // have it, which is why the field is an `Option`.
            mono: Some(solved.rig.mono),
            threshold: Some(solved.mono_first.threshold),
            chosen_stem: solved.chosen_stem,
            detection: solved.detection,
        })
    }

    /// Read a rig back from a file.
    ///
    /// The file records how many poses the solve used and how well it fitted
    /// them, so a window reopened on a saved calibration can report the same
    /// numbers as the session that produced it. Reporting zeros instead would
    /// read as "solved from nothing, with no error", which is the opposite of
    /// what the file says.
    pub fn load(path: &Path) -> Result<Self, String> {
        let document = CalibrationDocument::load(path).map_err(|e| e.to_string())?;
        let quality = document.quality.clone();
        let (first, second, distance) = load_calibration(path)?;
        let summary = Summary {
            path: path.display().to_string(),
            used: quality.as_ref().map_or(0, |q| q.views),
            failed: 0,
            rms: quality.as_ref().map_or(0.0, |q| q.rms),
            worst_epipolar: quality.as_ref().and_then(|q| q.epipolar).unwrap_or(0.0),
            fx: first.intrinsics.fx,
            fy: first.intrinsics.fy,
            cx: first.intrinsics.cx,
            cy: first.intrinsics.cy,
            baseline: {
                let t = &second.extrinsics;
                (t.tx * t.tx + t.ty * t.ty + t.tz * t.tz).sqrt()
            },
            distance,
            reference_fx: None,
            // A file does not carry the per-pose report -- it records the
            // answer, not the solve. Reopening a project therefore shows the
            // quality numbers and not the frames behind them.
            poses: Vec::new(),
        };
        Ok(Rig3D {
            first,
            second,
            distance,
            summary,
            // The file does not carry the single-camera step.
            mono: None,
            threshold: None,
            chosen_stem: None,
            // A rig read back from a file has no detections: the file records the
            // camera, not the poses. An empty board is the honest answer, and the
            // window shows "no detection to show" rather than a stale one.
            detection: calib::BoardDetection {
                views: Vec::new(),
                poses: Vec::new(),
                dots: Vec::new(),
                board: Board {
                    rows: 0,
                    cols: 0,
                    marks: Vec::new(),
                    placed: 0,
                    rejected: 0,
                },
            },
        })
    }

    /// The working distance to seed the disparity with.
    pub fn working_distance(&self) -> Result<f32, String> {
        self.distance
            .ok_or_else(|| "这份标定没有记录工作距离，3D 面板里填一个再运行".to_string())
    }
}

fn summarise(rig: &Rig, path: &Path, used: usize, failed: usize, distance: Option<f32>) -> Summary {
    let t = &rig.second.extrinsics;
    Summary {
        path: path.display().to_string(),
        used,
        failed,
        rms: rig.report.rms,
        worst_epipolar: rig.report.worst_epipolar,
        fx: rig.first.intrinsics.fx,
        fy: rig.first.intrinsics.fy,
        cx: rig.first.intrinsics.cx,
        cy: rig.first.intrinsics.cy,
        baseline: (t.tx * t.tx + t.ty * t.ty + t.tz * t.tz).sqrt(),
        distance,
        reference_fx: None,
        poses: Vec::new(),
    }
}

/// One pose's fate in a calibration.
///
/// A calibration that reports "34 of 47 poses" and stops is asking to be trusted
/// rather than read. The rejected poses are the ones that decide whether the
/// result is a camera or an average: thirteen frames dropped for a reprojection
/// of 0.2 px is a still target, and thirteen dropped for 20 px is a folder that
/// was photographed while something moved. The number of rejected poses does not
/// tell them apart; the reasons do.
#[derive(Debug, Clone, serde::Serialize)]
pub struct PoseRow {
    pub stem: String,
    /// Reprojection RMS for this pose, or `None` when it was never solved.
    pub rms: Option<f32>,
    /// Why it was left out, or `None` when it was used.
    pub reason: Option<String>,
}

/// A point cloud, in the calibration target's frame.
#[derive(Debug, Clone, serde::Serialize)]
pub struct Cloud {
    /// `[x, y, z, zncc, u, v, w, e1]` per matched point.
    ///
    /// The first four are what the viewport has always taken: the position in
    /// millimetres and the match quality. The displacement is appended rather
    /// than interleaved so the old layout still reads, and it is here because a
    /// 3D result that can only be coloured by depth throws away the measurement:
    /// `u`, `v` and `w` are what the test was run for.
    ///
    /// `e1` is the major in-plane principal strain, or `NaN` when the run had no
    /// strain stage. One component and not six: the specimen is a surface, so
    /// the in-plane major axis is what a map of strain means, and it is the same
    /// number [`strain_range`] summarises for the header.
    pub points: Vec<[f32; 8]>,
    /// The lattice index of each point, in the same order as `points`: a click
    /// on the cloud has to name the same physical point the timeline's series
    /// commands name, and the cloud carries only the points that measured.
    pub indices: Vec<u32>,
    pub z_min: f32,
    pub z_max: f32,
    /// The disparity field the run measured, as `(dx, dy)` at the frame centre.
    pub parallax: Option<(f32, f32)>,
    /// How flat the surface is, which is the only check a 3D run gives on
    /// itself: a correspondence that is epipolar-consistent but at the wrong
    /// place along its epipolar line scores, reconstructs, and bends the
    /// surface. See [`hicorr::stereo_pipeline::planarity`].
    pub planarity: Option<hicorr::stereo_pipeline::Planarity>,
    /// The strain field's spread, when the run asked for one.
    pub strain: Option<StrainRange>,
    pub total_ms: f64,
}
