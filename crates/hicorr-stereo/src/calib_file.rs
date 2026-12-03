//! Calibration files: one camera, or a stereo pair, in OpenCV's own format.
//!
//! # Why OpenCV's format rather than a new one
//!
//! Every laboratory that has ever calibrated a camera has a `cv2.calibrateCamera`
//! or `cv2.stereoCalibrate` result somewhere, and OpenCV's `FileStorage` YAML is
//! what those results are written as.  A calibration tool that can only read its
//! own files makes the operator redo work that is already done and already
//! trustworthy, which in an industrial setting is the difference between a tool
//! that gets used and one that does not.
//!
//! # Why this module is here and not in `hicorr-io`
//!
//! `hicorr-io` already reads and writes the original implementation's
//! calibration layout, and it is the obvious home for file formats -- except
//! that it *depends on this crate* (feature `stereo`) to turn those arrays into
//! [`Calibration`] values, so an OpenCV reader there would need the dependency to
//! run both ways.  A file format is defined by the model it stores, and this one
//! stores [`CameraIntrinsics`] and [`CameraExtrinsics`], so it lives beside them.
//!
//! # The three things that make this harder than it looks
//!
//! **The distortion coefficients are in a different order.**  OpenCV stores
//! `k1 k2 p1 p2 k3 k4 k5 k6`; [`CameraIntrinsics`] stores
//! `k1 k2 k3 k4 k5 k6 p1 p2`.  A reader that copies the array across produces a
//! camera that is *nearly* right -- the two radial terms that dominate are
//! correct, and every other slot holds the wrong quantity -- which is far worse
//! than one that fails outright, because it calibrates and reconstructs and is
//! simply wrong away from the frame centre.  The reordering happens in exactly
//! one place per direction and is pinned by a test.
//!
//! **The keys are not standardised.**  OpenCV's samples and language bindings
//! have shipped at least four spellings for the same field (`camera_matrix`,
//! `cameraMatrix1`, `M1`, `camera_matrix_1`), and a file found in the wild may be
//! any of them.  The reader accepts all of them; the writer emits one.
//!
//! **`R` and `T` are a matrix, not a pose.**  [`CameraExtrinsics`] holds a
//! rotation as an axis-angle vector, and converting on read would be lossy at a
//! half turn and would mean a file read and written back contains different
//! numbers than it started with.  [`RelativePose`] keeps what the file holds, and
//! the conversion happens where the pose is used.
//!
//! # Known gap
//!
//! The original implementation's layout and this one are not interconvertible
//! here yet: `hicorr_io::CalibrationFile` holds per-camera extrinsics and no
//! image size, this holds an image size and an optional relative pose.  The
//! conversion belongs in `hicorr-io` (which may depend on this crate) and is
//! needed when the studio's calibration panel starts reading files this module
//! wrote.

use std::path::Path;

use hicorr_core::error::{CorrError, Result};
use hicorr_core::linalg::mat_mul;

use crate::calibration::{Calibration, CameraExtrinsics, CameraIntrinsics};
use crate::solve::{CalibrationReport, Solution};
use crate::stereo_solve::{Rig, StereoReport};

/// What the error says when the reader itself raised it, before any caller knew
/// the path.
const FILE: &str = "calibration file";

/// How far `R^T R` may be from the identity and `det R` from 1.
///
/// A rotation that came out of a solver, or that was written to nine significant
/// digits, is orthonormal to about `1e-7`.  The bar is set at `1e-3` so that a
/// rotation someone typed out by hand -- `0.7071` for `1/sqrt(2)`, say -- is
/// accepted, while a matrix pasted in from somewhere else (a homography, a
/// projection matrix, a transpose of the wrong thing) is not.
const ROTATION_TOLERANCE: f32 = 1e-3;

// -- the data ---------------------------------------------------------------

/// How well a calibration explained the observations it was fitted to.
///
/// Carried in the file because a set of coefficients without it is a set of
/// coefficients of unknown quality, and in an industrial setting that is
/// indistinguishable from a wrong one.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Quality {
    /// RMS reprojection error over every observation, in pixels.
    pub rms: f32,
    /// The same per view, in the order the views were given.  Empty when the
    /// file did not record it.
    pub per_view_rms: Vec<f32>,
    /// Views the calibration was fitted to.  Zero when the file did not say.
    pub views: usize,
    /// Point correspondences used.  Zero when the file did not say.
    pub points: usize,
    /// The largest epipolar residual over the correspondences, in pixels.
    ///
    /// Only a stereo document has one.  It is the distance between a
    /// correspondence and the epipolar line its partner predicts, and it is the
    /// only number in the file that measures the *pair* rather than either
    /// camera: two cameras can each reproject to a hundredth of a pixel and
    /// still disagree about where the rays are.  `None` for a single-camera
    /// document, which is not the same as zero.
    pub epipolar: Option<f32>,
}

impl Quality {
    /// The quality of a single-camera solve.
    pub fn from_report(report: &CalibrationReport) -> Self {
        Quality {
            rms: report.rms,
            per_view_rms: report.per_view_rms.clone(),
            views: report.views,
            points: report.points,
            epipolar: None,
        }
    }

    /// The quality of a stereo solve.
    ///
    /// `per_view_rms` carries the *worse* of the two cameras in each view.
    /// [`Self::worst_view`] is asked "which view should be re-shot", and a view
    /// that is bad in one camera still needs re-shooting -- so averaging the two
    /// would let a good camera hide a bad one.
    pub fn from_stereo(report: &StereoReport) -> Self {
        Quality {
            rms: report.rms,
            per_view_rms: report.per_view_rms.iter().map(|[a, b]| a.max(*b)).collect(),
            views: report.views,
            points: report.points,
            epipolar: Some(report.worst_epipolar),
        }
    }

    /// The largest single-view RMS and its index: the view most worth
    /// re-shooting.
    ///
    /// `None` when the file did not record a per-view breakdown, which is not
    /// the same answer as "no view is worse than any other".
    pub fn worst_view(&self) -> Option<(usize, f32)> {
        let mut worst: Option<(usize, f32)> = None;
        for (index, rms) in self.per_view_rms.iter().enumerate() {
            match worst {
                Some((_, best)) if *rms <= best => {}
                _ => worst = Some((index, *rms)),
            }
        }
        worst
    }
}

/// One camera's coefficients as they appear in a file.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraRecord {
    /// Intrinsics, in this crate's field order -- see the module docs about the
    /// distortion ordering.
    pub intrinsics: CameraIntrinsics,
    /// Where the camera is in the rig frame.
    ///
    /// Identity for the camera the rig frame is anchored on, and for a camera
    /// whose rig pose is not known.  The second case is the normal one when the
    /// calibration came from a single camera looking at a target: then the
    /// *target* moves and the camera does not, so the per-view poses describe
    /// the target and there is no single camera pose to record.
    pub extrinsics: CameraExtrinsics,
}

impl CameraRecord {
    /// The coefficients of a built calibration.
    pub fn from_calibration(calibration: &Calibration) -> Self {
        CameraRecord {
            intrinsics: calibration.intrinsics,
            extrinsics: calibration.extrinsics,
        }
    }

    /// Build a camera from the record.
    ///
    /// Fails on the same checks [`Calibration::new`] applies, so a file with a
    /// singular intrinsic matrix is reported here rather than producing a camera
    /// that maps every point in the scene to the same pixel.
    pub fn into_calibration(self) -> Result<Calibration> {
        Calibration::new(self.intrinsics, self.extrinsics)
    }
}

/// Where camera 2 is relative to camera 1.
///
/// OpenCV's `R` and `T`: `rotation` is row-major and takes a point in camera-1
/// coordinates to camera-2 coordinates, and `translation` is in the same units
/// as the target.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RelativePose {
    /// Row-major 3x3 rotation.
    pub rotation: [f32; 9],
    /// Translation, in camera-1 coordinates.
    pub translation: [f32; 3],
}

impl RelativePose {
    /// Check that this really is a rigid transform.
    ///
    /// A matrix that is not a rotation -- a homography, a projection matrix,
    /// something transposed -- produces a rig that triangulates to
    /// plausible-looking but wrong points, and nothing downstream can tell.  The
    /// file boundary is the only place it is cheap to notice.
    ///
    /// What this cannot catch is a *transposed* rotation: that is a perfectly
    /// good rotation, just of the other camera.  Only reprojecting real
    /// observations separates those, which is why the calibration report exists.
    pub fn validate(&self) -> Result<()> {
        if !self.rotation.iter().all(|v| v.is_finite())
            || !self.translation.iter().all(|v| v.is_finite())
        {
            return Err(malformed(
                "the relative pose contains a value that is not finite".to_string(),
            ));
        }

        let mut transposed = [0.0f32; 9];
        for row in 0..3 {
            for col in 0..3 {
                transposed[row * 3 + col] = self.rotation[col * 3 + row];
            }
        }
        let product = mat_mul(&transposed, &self.rotation);
        let mut worst = 0.0f32;
        for row in 0..3 {
            for col in 0..3 {
                let expected = if row == col { 1.0 } else { 0.0 };
                worst = worst.max((product[row * 3 + col] - expected).abs());
            }
        }
        if worst > ROTATION_TOLERANCE {
            return Err(malformed(format!(
                "the relative rotation is not orthonormal: `R^T R` differs from the identity by {worst}"
            )));
        }

        // Orthonormal is not enough: a reflection is orthonormal too, and its
        // determinant is -1.  A reflected rig mirrors the whole reconstruction,
        // which is the kind of error that survives every visual check because a
        // mirrored scene still looks like a scene.
        let m = &self.rotation;
        let determinant = m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6])
            + m[2] * (m[3] * m[7] - m[4] * m[6]);
        if (determinant - 1.0).abs() > ROTATION_TOLERANCE {
            return Err(malformed(format!(
                "the relative rotation has determinant {determinant}, so it is a reflection rather than a rotation"
            )));
        }
        Ok(())
    }
}

/// A calibration as it is stored on disk.
#[derive(Debug, Clone, PartialEq)]
pub struct CalibrationDocument {
    /// The image size the calibration was solved for, in pixels.
    pub image_size: (usize, usize),
    /// Camera 1, or the only camera.
    pub first: CameraRecord,
    /// Camera 2, for a stereo pair.
    pub second: Option<CameraRecord>,
    /// Where camera 2 sits relative to camera 1.
    ///
    /// Redundant with [`CameraRecord::extrinsics`] in principle and kept
    /// anyway, because the two file formats disagree about which one they store:
    /// the reference layout has per-camera poses, OpenCV has `R` and `T`, and a
    /// document that round-trips both has to hold both.  When it is present it is
    /// the authoritative statement of the rig, because it is the one a stereo
    /// solver produces.
    pub relative: Option<RelativePose>,
    /// How well the calibration explained its observations, when that was
    /// recorded.
    pub quality: Option<Quality>,
    /// How far the target was from camera 1, in millimetres.
    ///
    /// Not in OpenCV's format, and needed anyway: a stereo run's epipolar search
    /// is seeded from the disparity, which is `f * baseline / distance`, so a
    /// calibration that does not say where its target was cannot seed one. The
    /// number is the median of the per-view `t_z`, which is what the solver
    /// measured -- not an estimate from the image content.
    pub target_distance: Option<f32>,
}

impl CalibrationDocument {
    /// A one-camera document from a solve.
    ///
    /// The per-view poses are deliberately dropped: they say where the target
    /// was, not where the camera is, and OpenCV's own files do not carry them
    /// either.  What is kept is the intrinsics and the quality report -- the two
    /// things a later run needs.
    pub fn from_solution(solution: &Solution, image_size: (usize, usize)) -> Self {
        CalibrationDocument {
            image_size,
            first: CameraRecord {
                intrinsics: solution.intrinsics,
                extrinsics: CameraExtrinsics::new(),
            },
            second: None,
            relative: None,
            quality: Some(Quality::from_report(&solution.report)),
            // A single camera has no rig and so no disparity to seed: nothing
            // reads this, and a number here would be a claim the solve did not
            // make.
            target_distance: None,
        }
    }

    /// A solved stereo rig, ready to write.
    ///
    /// The relative pose goes into the file twice, in the two forms a reader
    /// might want: as camera 2's own extrinsics (axis-angle, which is what
    /// [`crate::calibration::Calibration`] carries) and as the `R`/`T` matrix
    /// pair OpenCV's stereo readers expect.  They are derived from the same
    /// numbers here, so they cannot disagree -- which is exactly what happens
    /// when the two forms are written by hand from different sources.
    pub fn from_rig(rig: &Rig, image_size: (usize, usize)) -> Self {
        let (rotation, translation) = rig.relative();
        CalibrationDocument {
            image_size,
            first: CameraRecord {
                intrinsics: rig.first.intrinsics,
                extrinsics: rig.first.extrinsics,
            },
            second: Some(CameraRecord {
                intrinsics: rig.second.intrinsics,
                extrinsics: rig.second.extrinsics,
            }),
            relative: Some(RelativePose {
                rotation,
                translation,
            }),
            quality: Some(Quality::from_stereo(&rig.report)),
            target_distance: median_distance(&rig.poses),
        }
    }

    /// The first camera, ready to use.
    pub fn first_calibration(&self) -> Result<Calibration> {
        self.first.into_calibration()
    }

    /// The second camera, ready to use, or `None` for a one-camera document.
    pub fn second_calibration(&self) -> Result<Option<Calibration>> {
        match self.second {
            Some(record) => Ok(Some(record.into_calibration()?)),
            None => Ok(None),
        }
    }

    /// A human-readable summary: what the camera is, and how good the solve was.
    ///
    /// The numbers a person checks before trusting a calibration, in the order
    /// they check them -- what it was solved for, where the optical axis is, how
    /// the lens bends, and then the reprojection error, which is the only one of
    /// them that says whether the thing works.
    pub fn describe(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "calibration for {} x {}\n",
            self.image_size.0, self.image_size.1
        ));
        describe_camera(&mut out, "camera 1", &self.first);
        if let Some(second) = &self.second {
            describe_camera(&mut out, "camera 2", second);
        }
        if let Some(relative) = &self.relative {
            let r = &relative.rotation;
            let t = &relative.translation;
            // `T` is the offset in camera 2's *rotated* frame, so camera 2's
            // optical centre is `-R^T T` in camera 1's frame -- not `T`, which
            // is what a line reading "camera 2 at ..." would otherwise be taken
            // to mean.
            let centre = [
                -(r[0] * t[0] + r[3] * t[1] + r[6] * t[2]),
                -(r[1] * t[0] + r[4] * t[1] + r[7] * t[2]),
                -(r[2] * t[0] + r[5] * t[1] + r[8] * t[2]),
            ];
            let baseline = (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt();
            out.push_str(&format!(
                "  relative   baseline {baseline:.3} mm, camera 2 at ({:.3}, {:.3}, {:.3}) in camera 1\n",
                centre[0], centre[1], centre[2]
            ));
        }
        match &self.quality {
            Some(quality) => {
                out.push_str(&format!("  quality    rms {:.4} px", quality.rms));
                if quality.views > 0 {
                    out.push_str(&format!(" over {} views", quality.views));
                }
                if quality.points > 0 {
                    out.push_str(&format!(", {} points", quality.points));
                }
                if let Some(epipolar) = quality.epipolar {
                    out.push_str(&format!(", epipolar {epipolar:.4} px"));
                }
                out.push('\n');
                if let Some((view, rms)) = quality.worst_view() {
                    out.push_str(&format!("             worst view {view} at {rms:.4} px\n"));
                }
            }
            None => out.push_str("  quality    not recorded\n"),
        }
        out
    }

    /// Read a calibration file.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path)?;
        Self::from_opencv(&text).map_err(|error| named(error, path))
    }

    /// Write a calibration file.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let text = self.to_opencv()?;
        std::fs::write(path, text)?;
        Ok(())
    }

    /// Parse OpenCV's `FileStorage` YAML.
    ///
    /// # What is required
    ///
    /// `camera_matrix` and `distortion_coefficients` (with their `_2` forms for a
    /// second camera) and an image size, as `image_width`/`image_height` or as
    /// an `imageSize` matrix.  A file without them is not self-describing: a
    /// camera matrix alone does not say which sensor it was solved for, and a
    /// focal length in pixels means nothing without that.
    pub fn from_opencv(text: &str) -> Result<Self> {
        if text.trim_start().starts_with('<') {
            return Err(malformed(
                "this is an OpenCV XML file; only the YAML form is read (OpenCV writes YAML when the \
                 name ends in .yml or .yaml)"
                    .to_string(),
            ));
        }

        let sections = sections(text);

        let first = camera_of(
            &sections,
            FIRST_MATRIX_KEYS,
            FIRST_DISTORTION_KEYS,
            "camera_matrix",
            "distortion_coefficients",
        )?;
        let second = if find_matrix(&sections, SECOND_MATRIX_KEYS)?.is_some() {
            Some(camera_of(
                &sections,
                SECOND_MATRIX_KEYS,
                SECOND_DISTORTION_KEYS,
                "camera_matrix_2",
                "distortion_coefficients_2",
            )?)
        } else {
            None
        };

        let relative = match (
            find_matrix(&sections, ROTATION_KEYS)?,
            find_matrix(&sections, TRANSLATION_KEYS)?,
        ) {
            (Some(rotation), Some(translation)) => {
                let rotation = array_of(rotation, "R")?;
                let translation = array_of(translation, "T")?;
                let pose = RelativePose {
                    rotation,
                    translation,
                };
                pose.validate()?;
                Some(pose)
            }
            // One without the other is a file that lost a field, not a rig that
            // does not rotate.
            (Some(_), None) => return Err(missing("T")),
            (None, Some(_)) => return Err(missing("R")),
            (None, None) => None,
        };

        // Camera 2's pose lives in `R`/`T`, which is where OpenCV's format puts
        // it, so it is derived here rather than read out of the camera block --
        // there is no place in that block for it.  Deriving it once, here, is
        // what keeps the printed summary, the `R`/`T` pair and the camera handed
        // to the triangulator from disagreeing about where camera 2 is.
        let mut second = second;
        if let (Some(record), Some(relative)) = (second.as_mut(), relative.as_ref()) {
            record.extrinsics =
                extrinsics_from_rotation(&relative.rotation, &relative.translation)?;
        }

        Ok(CalibrationDocument {
            image_size: image_size_of(&sections)?,
            first,
            second,
            relative,
            quality: quality_of(&sections)?,
            target_distance: target_distance_of(&sections)?,
        })
    }

    /// Render OpenCV's `FileStorage` YAML.
    ///
    /// The shape is OpenCV's own, and every key that is not one OpenCV knows
    /// (`per_view_rms`, `views`, `points`) is an extra one it ignores, so a file
    /// written here reads back in OpenCV without change.  Fails rather than
    /// writing a file another tool would misread: a non-finite coefficient, a
    /// zero image size, and a relative pose that is not a rigid transform are all
    /// refused.
    pub fn to_opencv(&self) -> Result<String> {
        if self.image_size.0 == 0 || self.image_size.1 == 0 {
            return Err(malformed(
                "a calibration file needs a non-zero image size".to_string(),
            ));
        }

        let mut out = String::from("%YAML:1.0\n---\n");
        out.push_str(&format!("image_width: {}\n", self.image_size.0));
        out.push_str(&format!("image_height: {}\n", self.image_size.1));
        if let Some(distance) = self.target_distance {
            if !distance.is_finite() || distance <= 0.0 {
                return Err(malformed(format!(
                    "target_distance must be a positive number of millimetres, got {distance}"
                )));
            }
            out.push_str("target_distance: ");
            push_float(&mut out, distance)?;
            out.push('\n');
        }
        write_camera(
            &mut out,
            &self.first,
            "camera_matrix",
            "distortion_coefficients",
        )?;
        if let Some(second) = &self.second {
            write_camera(
                &mut out,
                second,
                "camera_matrix_2",
                "distortion_coefficients_2",
            )?;
        }
        if let Some(relative) = &self.relative {
            relative.validate()?;
            write_matrix(&mut out, "R", 3, 3, &relative.rotation)?;
            write_matrix(&mut out, "T", 3, 1, &relative.translation)?;
        }
        if let Some(quality) = &self.quality {
            out.push_str("rms: ");
            push_float(&mut out, quality.rms)?;
            out.push('\n');
            if !quality.per_view_rms.is_empty() {
                write_matrix(
                    &mut out,
                    "per_view_rms",
                    1,
                    quality.per_view_rms.len(),
                    &quality.per_view_rms,
                )?;
            }
            if let Some(epipolar) = quality.epipolar {
                out.push_str("worst_epipolar: ");
                push_float(&mut out, epipolar)?;
                out.push('\n');
            }
            out.push_str(&format!("views: {}\n", quality.views));
            out.push_str(&format!("points: {}\n", quality.points));
        }
        Ok(out)
    }
}

// -- the key names, as they appear in the wild ------------------------------

/// OpenCV's own writer, and what `cv2.calibrateCamera` results usually carry.
const FIRST_MATRIX_KEYS: &[&str] = &["camera_matrix", "cameraMatrix1", "camera_matrix_1", "M1"];
const FIRST_DISTORTION_KEYS: &[&str] = &[
    "distortion_coefficients",
    "distCoeffs1",
    "distortion_coefficients_1",
    "D1",
];
/// What `cv2.stereoCalibrate` examples and the C++ samples write.
const SECOND_MATRIX_KEYS: &[&str] = &["camera_matrix_2", "cameraMatrix2", "camera_matrix2", "M2"];
const SECOND_DISTORTION_KEYS: &[&str] = &[
    "distortion_coefficients_2",
    "distCoeffs2",
    "distortion_coefficients2",
    "D2",
];
const ROTATION_KEYS: &[&str] = &["R", "rotation_matrix"];
const TRANSLATION_KEYS: &[&str] = &["T", "translation_vector"];
const RMS_KEYS: &[&str] = &[
    "rms",
    "avgErr",
    "avg_reprojection_error",
    "avg_reprojection_error_px",
];
const IMAGE_WIDTH_KEYS: &[&str] = &["image_width", "imageWidth"];
const IMAGE_HEIGHT_KEYS: &[&str] = &["image_height", "imageHeight"];
const IMAGE_SIZE_KEYS: &[&str] = &["imageSize", "image_size"];
/// This crate's own key. `targetDistance` as well, so a file written by a
/// sibling tool that spells it that way is not silently ignored.
const TARGET_DISTANCE_KEYS: &[&str] = &["target_distance", "targetDistance"];
const PER_VIEW_KEYS: &[&str] = &["per_view_rms"];
/// This crate's own key, not OpenCV's: the file format has no field for a
/// stereo consistency check, and leaving the number out of the file would mean
/// the only record of whether a rig is trustworthy is lost the moment the
/// window closes.
const EPIPOLAR_KEYS: &[&str] = &["worst_epipolar", "epipolar_rms"];

// -- parsing ----------------------------------------------------------------

/// Split a document into its top-level keys and the text under each.
///
/// OpenCV writes top-level keys at column zero and indents everything that
/// belongs to them, so "starts at column zero and contains a colon" is the rule.
/// It is a rule about *OpenCV's* writer, not about YAML in general -- a
/// general YAML parser is a dependency this crate does not have and does not
/// need, because the subset is fixed by the writer at the other end.
///
/// Comments are removed here rather than later, so that a `#` in a hand-edited
/// file cannot reach the number parser.
fn sections(text: &str) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    let mut depth = 0i32;
    for raw in text.lines() {
        let line = strip_comment(raw, &mut depth);
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('%') || trimmed.starts_with("---") {
            continue;
        }
        let top_level = !line.starts_with(' ') && !line.starts_with('\t');
        if top_level {
            if let Some((key, rest)) = line.split_once(':') {
                out.push((key.trim().to_string(), format!("{rest}\n")));
                continue;
            }
        }
        if let Some(last) = out.last_mut() {
            last.1.push_str(line);
            last.1.push('\n');
        }
    }
    out
}

/// Drop a trailing `#` comment, but not one inside a `[...]` list.
///
/// `depth` carries the bracket nesting across lines, because OpenCV wraps a long
/// `data:` list over several of them and a `#` on the first of those is still
/// inside the list.
fn strip_comment<'a>(line: &'a str, depth: &mut i32) -> &'a str {
    for (index, ch) in line.char_indices() {
        match ch {
            '[' => *depth += 1,
            ']' => *depth -= 1,
            '#' if *depth <= 0 => return &line[..index],
            _ => {}
        }
    }
    line
}

/// The text between the `[` and `]` of this section's `data:` list.
fn data_block(body: &str) -> Option<&str> {
    let at = body.find("data:")?;
    // `metadata:` contains `data:` and is not one.
    if at > 0 && body.as_bytes()[at - 1].is_ascii_alphanumeric() {
        return None;
    }
    let rest = &body[at + "data:".len()..];
    let open = rest.find('[')?;
    let close = open + rest[open..].find(']')?;
    Some(&rest[open + 1..close])
}

/// The integer written after `key:` in a section body.
fn int_after(body: &str, key: &str) -> Option<usize> {
    let needle = format!("{key}:");
    let at = body.find(&needle)?;
    if at > 0 && body.as_bytes()[at - 1].is_ascii_alphanumeric() {
        return None;
    }
    let rest = body[at + needle.len()..].trim_start();
    let end = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    rest[..end].parse().ok()
}

/// The values under the first of `keys` that is present, if any is.
fn find_matrix(sections: &[(String, String)], keys: &[&str]) -> Result<Option<Vec<f32>>> {
    for key in keys {
        let Some((_, body)) = sections.iter().find(|(k, _)| k.as_str() == *key) else {
            continue;
        };
        let Some(text) = data_block(body) else {
            return Err(malformed(format!("`{key}` has no `data: [...]` list")));
        };
        let values = parse_floats(text, key)?;
        if values.is_empty() {
            return Err(malformed(format!("`{key}` has an empty `data` list")));
        }
        // `rows` and `cols` are not needed -- the length says everything the
        // reader wants -- but when the file states them and they disagree with
        // what is there, the file was truncated and that is worth saying.
        if let (Some(rows), Some(cols)) = (int_after(body, "rows"), int_after(body, "cols")) {
            if rows * cols != values.len() {
                return Err(malformed(format!(
                    "`{key}` says {rows} x {cols} but lists {} values",
                    values.len()
                )));
            }
        }
        return Ok(Some(values));
    }
    Ok(None)
}

/// The values under the first of `keys` that is present, or a missing-field
/// error naming `field`.
fn require_matrix(
    sections: &[(String, String)],
    keys: &[&str],
    field: &'static str,
) -> Result<Vec<f32>> {
    find_matrix(sections, keys)?.ok_or_else(|| missing(field))
}

/// The value of the first of `keys` that is present, if any is.
///
/// A scalar is the rest of its own line, which `sections` has already put first
/// in the body.
fn find_scalar(sections: &[(String, String)], keys: &[&str]) -> Result<Option<String>> {
    for key in keys {
        let Some((_, body)) = sections.iter().find(|(k, _)| k.as_str() == *key) else {
            continue;
        };
        let value = body.lines().next().unwrap_or("").trim();
        let value = value.trim_matches(|c| c == '"' || c == '\'').trim();
        if value.is_empty() {
            return Err(malformed(format!("`{key}` has no value")));
        }
        return Ok(Some(value.to_string()));
    }
    Ok(None)
}

/// Read a comma- or whitespace-separated list of finite numbers.
fn parse_floats(text: &str, key: &str) -> Result<Vec<f32>> {
    let mut out = Vec::new();
    for token in text.split(|c: char| c == ',' || c.is_whitespace()) {
        if token.is_empty() {
            continue;
        }
        let value: f32 = token
            .parse()
            .map_err(|_| malformed(format!("`{key}` contains `{token}`, which is not a number")))?;
        // `nan` and `inf` parse.  Neither is a coefficient, and a camera built
        // from one silently poisons every point it touches, so they stop here.
        if !value.is_finite() {
            return Err(malformed(format!(
                "`{key}` contains `{token}`, which is not finite"
            )));
        }
        out.push(value);
    }
    Ok(out)
}

/// A fixed-length array from a list of values.
fn array_of<const N: usize>(values: Vec<f32>, key: &str) -> Result<[f32; N]> {
    let length = values.len();
    values.try_into().map_err(|_| {
        malformed(format!(
            "`{key}` has {length} values where {N} were expected"
        ))
    })
}

/// One camera from its two matrices.
fn camera_of(
    sections: &[(String, String)],
    matrix_keys: &[&str],
    distortion_keys: &[&str],
    matrix_field: &'static str,
    distortion_field: &'static str,
) -> Result<CameraRecord> {
    let matrix = require_matrix(sections, matrix_keys, matrix_field)?;
    if matrix.len() != 9 {
        return Err(malformed(format!(
            "`{matrix_field}` has {} values; a camera matrix is 3 x 3",
            matrix.len()
        )));
    }
    // `K[2][2]` is 1 for every pinhole camera.  Dividing through by it costs
    // nothing and accepts a file that scaled the matrix.
    if matrix[8] == 0.0 {
        return Err(malformed(format!(
            "`{matrix_field}` has a zero in its bottom-right corner, so it is not a pinhole camera matrix"
        )));
    }
    let scale = 1.0 / matrix[8];

    let distortion = require_matrix(sections, distortion_keys, distortion_field)?;
    let d = distortion_from_opencv(&distortion, distortion_field)?;

    Ok(CameraRecord {
        intrinsics: CameraIntrinsics {
            fx: matrix[0] * scale,
            fs: matrix[1] * scale,
            cx: matrix[2] * scale,
            fy: matrix[4] * scale,
            cy: matrix[5] * scale,
            k1: d[0],
            k2: d[1],
            k3: d[2],
            k4: d[3],
            k5: d[4],
            k6: d[5],
            p1: d[6],
            p2: d[7],
            // The file format has no column for a Scheimpflug tilt or a
            // telecentric flag, so a file describes a pinhole. A caller that has
            // characterised a tilted sensor sets the fields after loading.
            scheimpflug: [0.0, 0.0],
            telecentric: false,
        },
        extrinsics: CameraExtrinsics::new(),
    })
}

/// The image size, from either of the two ways OpenCV writes it.
fn image_size_of(sections: &[(String, String)]) -> Result<(usize, usize)> {
    let width = find_scalar(sections, IMAGE_WIDTH_KEYS)?;
    let height = find_scalar(sections, IMAGE_HEIGHT_KEYS)?;
    if let (Some(width), Some(height)) = (width, height) {
        return Ok((
            parse_size(&width, "image_width")?,
            parse_size(&height, "image_height")?,
        ));
    }

    // The C++ samples write a `Size` instead: one matrix, width first.
    if let Some(values) = find_matrix(sections, IMAGE_SIZE_KEYS)? {
        if values.len() != 2 {
            return Err(malformed(format!(
                "`imageSize` has {} values; an image size is two",
                values.len()
            )));
        }
        return Ok((
            whole(values[0], "imageSize")?,
            whole(values[1], "imageSize")?,
        ));
    }

    Err(missing("image_width"))
}

/// A scalar as a pixel count.
fn parse_size(text: &str, key: &str) -> Result<usize> {
    let value: f32 = text
        .parse()
        .map_err(|_| malformed(format!("`{key}` is `{text}`, which is not a number")))?;
    whole(value, key)
}

/// A number as a pixel count.
fn whole(value: f32, key: &str) -> Result<usize> {
    if !value.is_finite() || value <= 0.0 || value.fract() != 0.0 {
        return Err(malformed(format!(
            "`{key}` is {value}, which is not a whole number of pixels"
        )));
    }
    Ok(value as usize)
}

/// The quality block, when the file has one.
/// `R` and `T` as a pose.
///
/// The rotation goes through the axis-angle form because that is what
/// [`CameraExtrinsics`] carries, and back through Rodrigues because
/// [`Calibration::new`] rebuilds the matrix from it -- so what comes out is
/// exactly a rotation rather than one that has drifted from repeated `f32`
/// products.
fn extrinsics_from_rotation(
    rotation: &[f32; 9],
    translation: &[f32; 3],
) -> Result<CameraExtrinsics> {
    let r = crate::solve::rotation_vector(rotation);
    Ok(CameraExtrinsics {
        tx: translation[0],
        ty: translation[1],
        tz: translation[2],
        rx: r[0],
        ry: r[1],
        rz: r[2],
    })
}

/// The target distance, when the file has one.
///
/// Absent is not an error: a file from OpenCV, or one written before this field
/// existed, simply does not say where the target was, and a caller that needs
/// the number has to ask for it rather than be handed a guess.
fn target_distance_of(sections: &[(String, String)]) -> Result<Option<f32>> {
    let Some(text) = find_scalar(sections, TARGET_DISTANCE_KEYS)? else {
        return Ok(None);
    };
    let value: f32 = text.parse().map_err(|_| {
        malformed(format!(
            "`target_distance` is `{text}`, which is not a number"
        ))
    })?;
    if !value.is_finite() || value <= 0.0 {
        return Err(malformed(format!(
            "`target_distance` is {value}, which is not a positive number of millimetres"
        )));
    }
    Ok(Some(value))
}

/// The median `|t_z|` of a set of poses: how far the target was.
///
/// The median rather than the mean because a folder of calibration poses usually
/// holds a few outliers -- a board photographed at an angle, or one the solve
/// placed badly -- and the seed only has to be within the search radius.
fn median_distance(poses: &[CameraExtrinsics]) -> Option<f32> {
    if poses.is_empty() {
        return None;
    }
    let mut z: Vec<f32> = poses.iter().map(|p| p.tz.abs()).collect();
    z.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median = z[z.len() / 2];
    (median.is_finite() && median > 0.0).then_some(median)
}

fn quality_of(sections: &[(String, String)]) -> Result<Option<Quality>> {
    let Some(rms) = find_scalar(sections, RMS_KEYS)? else {
        return Ok(None);
    };
    let rms: f32 = rms
        .parse()
        .map_err(|_| malformed(format!("`rms` is `{rms}`, which is not a number")))?;
    if !rms.is_finite() {
        return Err(malformed(format!("`rms` is `{rms}`, which is not finite")));
    }

    let per_view_rms = find_matrix(sections, PER_VIEW_KEYS)?.unwrap_or_default();
    let views = find_scalar(sections, &["views"])?
        .and_then(|v| v.parse().ok())
        .unwrap_or(per_view_rms.len());
    let points = find_scalar(sections, &["points"])?
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    // Absent is `None`, not zero: a single-camera file has no epipolar residual
    // at all, and recording zero would say the pair was perfect.
    let epipolar = match find_scalar(sections, EPIPOLAR_KEYS)? {
        Some(text) => {
            let value: f32 = text.parse().map_err(|_| {
                malformed(format!(
                    "`worst_epipolar` is `{text}`, which is not a number"
                ))
            })?;
            if !value.is_finite() {
                return Err(malformed(format!(
                    "`worst_epipolar` is `{text}`, which is not finite"
                )));
            }
            Some(value)
        }
        None => None,
    };
    Ok(Some(Quality {
        rms,
        per_view_rms,
        views,
        points,
        epipolar,
    }))
}

/// The distortion coefficients in this crate's order.
///
/// Accepts the 4-, 5- and 8-coefficient forms OpenCV writes and rejects the
/// rest.  The 12- and 14-coefficient forms add a thin-prism and a tilt model
/// that this crate does not apply, and reading one as though it were the 8 would
/// silently drop the terms that matter most on a wide lens -- which is a wrong
/// camera, not a missing feature.
fn distortion_from_opencv(values: &[f32], key: &str) -> Result<[f32; 8]> {
    // `k1 k2 k3 k4 k5 k6 p1 p2`, this crate's order.
    let mut k = [0.0f32; 8];
    match values.len() {
        4 => {
            k[0] = values[0];
            k[1] = values[1];
            k[6] = values[2];
            k[7] = values[3];
        }
        5 => {
            k[0] = values[0];
            k[1] = values[1];
            k[6] = values[2];
            k[7] = values[3];
            k[2] = values[4];
        }
        8 => {
            k[0] = values[0];
            k[1] = values[1];
            k[6] = values[2];
            k[7] = values[3];
            k[2] = values[4];
            k[3] = values[5];
            k[4] = values[6];
            k[5] = values[7];
        }
        length => {
            return Err(malformed(format!(
                "`{key}` has {length} coefficients; 4, 5 and 8 are supported (the 12- and 14-coefficient forms add a thin-prism and a tilt model that this crate does not apply)"
            )));
        }
    }
    Ok(k)
}

/// The distortion coefficients in OpenCV's order, trimmed to the shortest form
/// that is exact.
///
/// Four when only `k1 k2 p1 p2` are set, five when `k3` joins them, eight
/// otherwise.  The short forms are not a compression: they are what OpenCV's own
/// writer emits, and a file that says "plumb-bob" is read by every tool as
/// plumb-bob rather than as a rational model that happens to have zero
/// coefficients.
fn distortion_to_opencv(intrinsics: &CameraIntrinsics) -> Vec<f32> {
    let mut values = vec![intrinsics.k1, intrinsics.k2, intrinsics.p1, intrinsics.p2];
    if intrinsics.k3 != 0.0 || intrinsics.k4 != 0.0 || intrinsics.k5 != 0.0 || intrinsics.k6 != 0.0
    {
        values.push(intrinsics.k3);
        if intrinsics.k4 != 0.0 || intrinsics.k5 != 0.0 || intrinsics.k6 != 0.0 {
            values.extend_from_slice(&[intrinsics.k4, intrinsics.k5, intrinsics.k6]);
        }
    }
    values
}

// -- writing ----------------------------------------------------------------

/// Append a float, refusing one that cannot be represented in a text file.
///
/// `{}` on an `f32` writes the shortest decimal that reads back bit for bit,
/// which is exactly what a calibration file needs: no precision invented and
/// none lost.  What it also writes is `inf` and `NaN`, which no reader should be
/// asked to interpret, so those are refused here rather than discovered later as
/// a camera that produces garbage.
fn push_float(out: &mut String, value: f32) -> Result<()> {
    if !value.is_finite() {
        return Err(malformed(format!(
            "`{value}` cannot be written to a calibration file"
        )));
    }
    out.push_str(&value.to_string());
    Ok(())
}

/// Append one `!!opencv-matrix` block.
fn write_matrix(
    out: &mut String,
    key: &str,
    rows: usize,
    cols: usize,
    values: &[f32],
) -> Result<()> {
    out.push_str(key);
    out.push_str(": !!opencv-matrix\n");
    out.push_str(&format!("   rows: {rows}\n"));
    out.push_str(&format!("   cols: {cols}\n"));
    out.push_str("   dt: d\n");
    out.push_str("   data: [ ");
    for (index, value) in values.iter().enumerate() {
        if index > 0 {
            out.push_str(", ");
        }
        push_float(out, *value)?;
    }
    out.push_str(" ]\n");
    Ok(())
}

/// Append a camera matrix and its distortion coefficients.
fn write_camera(
    out: &mut String,
    camera: &CameraRecord,
    matrix_key: &str,
    distortion_key: &str,
) -> Result<()> {
    let i = &camera.intrinsics;
    write_matrix(
        out,
        matrix_key,
        3,
        3,
        &[i.fx, i.fs, i.cx, 0.0, i.fy, i.cy, 0.0, 0.0, 1.0],
    )?;
    let distortion = distortion_to_opencv(i);
    write_matrix(out, distortion_key, 1, distortion.len(), &distortion)
}

// -- errors -----------------------------------------------------------------

/// A malformed-file error raised by the reader itself.
fn malformed(message: String) -> CorrError {
    CorrError::Malformed {
        file: FILE.to_string(),
        message,
    }
}

/// A missing-field error raised by the reader itself.
fn missing(field: &'static str) -> CorrError {
    CorrError::MissingField {
        file: FILE.to_string(),
        field,
    }
}

/// Put the path into an error raised before the caller knew it.
///
/// The parser names the field and the kind of file; only the caller knows where
/// the bytes came from, and "missing `camera_matrix`" is not actionable when a
/// tool has just read forty of them.
fn named(error: CorrError, path: &Path) -> CorrError {
    let path = path.display().to_string();
    match error {
        CorrError::MissingField { field, .. } => CorrError::MissingField { file: path, field },
        CorrError::Malformed { message, .. } => CorrError::Malformed {
            file: path,
            message,
        },
        other => other,
    }
}

/// One camera's line in [`CalibrationDocument::describe`].
fn describe_camera(out: &mut String, label: &str, camera: &CameraRecord) {
    let i = &camera.intrinsics;
    out.push_str(&format!(
        "  {label:<10} fx {:.2}  fy {:.2}  cx {:.2}  cy {:.2}  skew {:.4}\n",
        i.fx, i.fy, i.cx, i.cy, i.fs
    ));
    out.push_str(&format!(
        "             k1 {:.6}  k2 {:.6}  k3 {:.6}  p1 {:.6}  p2 {:.6}\n",
        i.k1, i.k2, i.k3, i.p1, i.p2
    ));
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A scratch file that deletes itself.
    ///
    /// The name carries the process id and a counter for the same reason
    /// `hicorr-io`'s does: two test binaries running at once must not be able to
    /// pick the same name, and a test that leaves its file behind is a test that
    /// fails the next run for the wrong reason.
    struct TempFile(std::path::PathBuf);

    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

    impl TempFile {
        fn new(name: &str) -> Self {
            let mut path = std::env::temp_dir();
            path.push(format!(
                "hicorr-stereo-{}-{}-{name}",
                std::process::id(),
                NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            ));
            TempFile(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    /// Every field set to something distinguishable, so that a reader which puts
    /// one value in the wrong slot cannot pass by coincidence.
    fn sample() -> CalibrationDocument {
        CalibrationDocument {
            image_size: (1280, 720),
            first: CameraRecord {
                intrinsics: CameraIntrinsics {
                    fx: 1024.5,
                    fy: 1024.25,
                    fs: 0.5,
                    cx: 640.5,
                    cy: 360.25,
                    k1: -0.1,
                    k2: 0.02,
                    k3: 0.001,
                    k4: 0.0,
                    k5: 0.0,
                    k6: 0.0,
                    p1: 0.0005,
                    p2: -0.0007,
                    scheimpflug: [0.0, 0.0],
                    telecentric: false,
                },
                extrinsics: CameraExtrinsics::new(),
            },
            second: None,
            relative: None,
            quality: Some(Quality {
                rms: 0.0731,
                per_view_rms: vec![0.05, 0.12, 0.04],
                views: 3,
                points: 108,
                epipolar: None,
            }),
            target_distance: Some(742.5),
        }
    }

    /// The smallest file the reader accepts, so that a test about a *missing*
    /// field can remove exactly one thing and nothing else.
    ///
    /// The matrix dimensions are derived from the values rather than written by
    /// hand, because an earlier version of these tests built the file and then
    /// patched it with `str::replace`.  The pattern missed, the file kept the
    /// dimensions it started with, and two tests went green against a file that
    /// was not the one they described -- one of them because the mismatched
    /// dimensions raised the same error variant it was asserting on.  A fixture
    /// that cannot disagree with itself is worth more than a shorter call site.
    ///
    /// `size` is passed through verbatim so that a test about a missing image
    /// size can leave it empty.
    fn minimal(matrix: &[f32], distortion: &[f32], size: &str) -> String {
        let list = |values: &[f32]| {
            values
                .iter()
                .map(|v| v.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        };
        format!(
            "%YAML:1.0\n---\n{size}\
             camera_matrix: !!opencv-matrix\n   rows: 1\n   cols: {}\n   dt: d\n   data: [ {} ]\n\
             distortion_coefficients: !!opencv-matrix\n   rows: 1\n   cols: {}\n   dt: d\n   data: [ {} ]\n",
            matrix.len(),
            list(matrix),
            distortion.len(),
            list(distortion)
        )
    }

    /// A camera matrix with `fx fy fs cx cy` set and the rest of the 3 x 3 as a
    /// pinhole camera has it.
    fn camera(fx: f32, cx: f32, cy: f32) -> Vec<f32> {
        vec![fx, 0.0, cx, 0.0, fx, cy, 0.0, 0.0, 1.0]
    }

    fn size_lines() -> &'static str {
        "image_width: 640\nimage_height: 480\n"
    }

    #[test]
    fn a_document_survives_a_round_trip() {
        let original = sample();
        let text = original.to_opencv().unwrap();
        let back = CalibrationDocument::from_opencv(&text).unwrap();
        // Field by field, not just "equal": a failure here should say which
        // coefficient moved.
        assert_eq!(back.image_size, original.image_size);
        assert_eq!(back.first.intrinsics, original.first.intrinsics);
        assert_eq!(back.first.extrinsics, original.first.extrinsics);
        assert_eq!(back.second, original.second);
        assert_eq!(back.relative, original.relative);
        assert_eq!(back.quality, original.quality);
    }

    #[test]
    fn a_document_survives_a_trip_through_a_file() {
        let original = sample();
        let file = TempFile::new("round-trip.yaml");
        original.save(file.path()).unwrap();
        let back = CalibrationDocument::load(file.path()).unwrap();
        assert_eq!(back, original);
    }

    /// The shape `cv2.FileStorage` writes, including the parts that trip up a
    /// parser written against a cleaned-up example: the `%YAML:1.0` directive,
    /// the `!!opencv-matrix` tag, a `data` list wrapped over two lines, and `0.`
    /// for zero.
    #[test]
    fn a_file_written_by_opencv_is_read() {
        let text = "\
%YAML:1.0
---
image_width: 1280
image_height: 720
camera_matrix: !!opencv-matrix
   rows: 3
   cols: 3
   dt: d
   data: [ 1.0245000000000000e+03, 5.0000000000000000e-01, 6.4050000000000000e+02,
       0., 1.0242500000000000e+03, 3.6025000000000000e+02, 0., 0., 1. ]
distortion_coefficients: !!opencv-matrix
   rows: 1
   cols: 5
   dt: d
   data: [ -1.0000000000000001e-01, 2.0000000000000001e-02,
       5.0000000000000001e-04, -7.0000000000000004e-04, 1.0000000000000000e-03 ]
";
        let document = CalibrationDocument::from_opencv(text).unwrap();
        assert_eq!(document.image_size, (1280, 720));
        assert_eq!(document.first.intrinsics.fx, 1024.5);
        assert_eq!(document.first.intrinsics.fs, 0.5);
        assert_eq!(document.first.intrinsics.cx, 640.5);
        assert_eq!(document.first.intrinsics.cy, 360.25);
        assert_eq!(document.first.intrinsics.k3, 0.001);
        // A single-camera file has no second camera and no quality block.
        assert!(document.second.is_none());
        assert!(document.relative.is_none());
        assert!(document.quality.is_none());
    }

    /// OpenCV's order is `k1 k2 p1 p2 k3`; this crate's is `k1 k2 k3 ... p1 p2`.
    /// The two agree in the first two slots, which is exactly the trap: a reader
    /// that copies the list produces a camera that is right at the frame centre
    /// and wrong everywhere else, so the slots are asserted one at a time with
    /// five different values rather than as a whole array.
    #[test]
    fn the_distortion_coefficients_are_reordered_not_copied() {
        let text = minimal(
            &camera(500.0, 320.0, 240.0),
            &[-0.11, -0.22, -0.33, -0.44, -0.55],
            size_lines(),
        );

        let i = CalibrationDocument::from_opencv(&text)
            .unwrap()
            .first
            .intrinsics;
        assert_eq!(i.k1, -0.11);
        assert_eq!(i.k2, -0.22);
        assert_eq!(
            i.p1, -0.33,
            "the third OpenCV coefficient is the first tangential one"
        );
        assert_eq!(i.p2, -0.44);
        assert_eq!(i.k3, -0.55, "the fifth is k3, not p1");
        assert_eq!(i.k4, 0.0);
    }

    /// And the other direction: what is written must be in OpenCV's order too,
    /// or a file this crate writes is misread by every other tool.
    #[test]
    fn the_written_order_is_opencvs() {
        let mut document = sample();
        document.first.intrinsics = CameraIntrinsics {
            fx: 500.0,
            fy: 500.0,
            cx: 320.0,
            cy: 240.0,
            k1: -0.11,
            k2: -0.22,
            k3: -0.55,
            p1: -0.33,
            p2: -0.44,
            ..CameraIntrinsics::new()
        };
        let text = document.to_opencv().unwrap();
        let block: Vec<&str> = text
            .lines()
            .skip_while(|l| !l.starts_with("distortion_coefficients"))
            .take(5)
            .collect();
        // Five coefficients, not eight: `k3` is set and the rational terms are
        // not, and OpenCV's own writer emits the shortest form that is exact.
        // Writing eight here would still be correct, but it would claim a
        // rational model this camera does not have.
        assert!(block[2].contains("cols: 5"), "{block:?}");
        assert!(
            block[4].contains("-0.11, -0.22, -0.33, -0.44, -0.55"),
            "k1 k2 then p1 p2 then k3: {block:?}"
        );
    }

    /// The shortest form is not the only thing that has to be right: with the
    /// rational terms set, all eight have to appear, in OpenCV's order.
    #[test]
    fn all_eight_coefficients_are_written_when_they_are_set() {
        let mut document = sample();
        document.first.intrinsics = CameraIntrinsics {
            fx: 500.0,
            fy: 500.0,
            cx: 320.0,
            cy: 240.0,
            k1: -0.11,
            k2: -0.22,
            k3: -0.33,
            k4: -0.44,
            k5: -0.55,
            k6: -0.66,
            p1: -0.77,
            p2: -0.88,
            ..CameraIntrinsics::new()
        };
        let text = document.to_opencv().unwrap();
        assert!(text.contains("cols: 8"), "{text}");
        assert!(
            text.contains("-0.11, -0.22, -0.77, -0.88, -0.33, -0.44, -0.55, -0.66"),
            "k1 k2 p1 p2 k3 k4 k5 k6: {text}"
        );
        assert_eq!(
            CalibrationDocument::from_opencv(&text)
                .unwrap()
                .first
                .intrinsics,
            document.first.intrinsics
        );
    }

    #[test]
    fn a_distortion_model_we_cannot_apply_is_rejected() {
        let text = minimal(
            &camera(500.0, 320.0, 240.0),
            &[
                -0.11, -0.22, -0.33, -0.44, -0.55, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            size_lines(),
        );
        let error = CalibrationDocument::from_opencv(&text).unwrap_err();
        assert!(matches!(error, CorrError::Malformed { .. }), "{error}");
    }

    #[test]
    fn a_file_without_a_camera_matrix_is_rejected() {
        let text = format!(
            "{}distortion_coefficients: !!opencv-matrix\n   rows: 1\n   cols: 4\n   dt: d\n   data: [ 0., 0., 0., 0. ]\n",
            size_lines()
        );
        match CalibrationDocument::from_opencv(&text).unwrap_err() {
            CorrError::MissingField { field, .. } => assert_eq!(field, "camera_matrix"),
            other => panic!("expected a missing-field error, got {other}"),
        }
    }

    #[test]
    fn a_file_without_a_distortion_model_is_rejected() {
        let text = format!(
            "{}camera_matrix: !!opencv-matrix\n   rows: 3\n   cols: 3\n   dt: d\n   data: [ 500., 0., 320., 0., 500., 240., 0., 0., 1. ]\n",
            size_lines()
        );
        match CalibrationDocument::from_opencv(&text).unwrap_err() {
            CorrError::MissingField { field, .. } => assert_eq!(field, "distortion_coefficients"),
            other => panic!("expected a missing-field error, got {other}"),
        }
    }

    #[test]
    fn a_file_without_an_image_size_is_rejected() {
        let text = minimal(&camera(500.0, 320.0, 240.0), &[0.0; 4], "");
        match CalibrationDocument::from_opencv(&text).unwrap_err() {
            CorrError::MissingField { field, .. } => assert_eq!(field, "image_width"),
            other => panic!("expected a missing-field error, got {other}"),
        }
    }

    /// An XML file is not a YAML file that failed to parse, and saying so is the
    /// difference between an operator converting it and an operator filing a bug.
    #[test]
    fn an_xml_calibration_file_is_named_as_such() {
        let text = "<?xml version=\"1.0\"?>\n<opencv_storage>\n</opencv_storage>\n";
        let error = CalibrationDocument::from_opencv(text).unwrap_err();
        assert!(matches!(error, CorrError::Malformed { .. }), "{error}");
    }

    #[test]
    fn an_image_size_written_as_a_matrix_is_read() {
        let text = format!(
            "imageSize: !!opencv-matrix\n   rows: 2\n   cols: 1\n   dt: i\n   data: [ 1920, 1080 ]\n{}",
            minimal(&camera(500.0, 320.0, 240.0), &[0.0; 4], "")
        );
        let document = CalibrationDocument::from_opencv(&text).unwrap();
        assert_eq!(document.image_size, (1920, 1080));
    }

    #[test]
    fn a_fractional_image_size_is_rejected() {
        let text = minimal(
            &camera(500.0, 320.0, 240.0),
            &[0.0; 4],
            "image_width: 640.5\nimage_height: 480\n",
        );
        let error = CalibrationDocument::from_opencv(&text).unwrap_err();
        assert!(matches!(error, CorrError::Malformed { .. }), "{error}");
    }

    #[test]
    fn a_camera_matrix_that_is_not_three_by_three_is_rejected() {
        // One value too many: a camera matrix is nine.
        let mut matrix = camera(500.0, 320.0, 240.0);
        matrix.push(9.0);
        let text = minimal(&matrix, &[0.0; 4], size_lines());
        let error = CalibrationDocument::from_opencv(&text).unwrap_err();
        assert!(matches!(error, CorrError::Malformed { .. }), "{error}");
    }

    #[test]
    fn a_non_finite_coefficient_is_rejected() {
        let text = minimal(
            &camera(500.0, 320.0, 240.0),
            &[f32::NAN, 0.0, 0.0, 0.0],
            size_lines(),
        );
        let error = CalibrationDocument::from_opencv(&text).unwrap_err();
        assert!(matches!(error, CorrError::Malformed { .. }), "{error}");
    }

    #[test]
    fn a_non_finite_coefficient_cannot_be_written() {
        let mut document = sample();
        document.first.intrinsics.k1 = f32::NAN;
        let error = document.to_opencv().unwrap_err();
        assert!(matches!(error, CorrError::Malformed { .. }), "{error}");
    }

    #[test]
    fn a_document_with_no_image_size_cannot_be_written() {
        let mut document = sample();
        document.image_size = (0, 0);
        let error = document.to_opencv().unwrap_err();
        assert!(matches!(error, CorrError::Malformed { .. }), "{error}");
    }

    #[test]
    fn a_stereo_pair_round_trips() {
        let mut document = sample();
        // A quarter turn about z: orthonormal, determinant one, and not the
        // identity, so a writer that dropped R or transposed it would show up.
        let rotation = [0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        let translation = [-120.0, 0.5, 1.25];
        document.second = Some(CameraRecord {
            intrinsics: CameraIntrinsics {
                fx: 900.0,
                fy: 900.0,
                cx: 300.0,
                cy: 250.0,
                k1: -0.09,
                ..CameraIntrinsics::new()
            },
            // Camera 2's pose is *derived* from `R` and `T` on read, so a
            // document that holds them has to hold them consistently -- which
            // means the record's extrinsics here are the quarter turn, not the
            // identity the format's camera block would carry.
            extrinsics: extrinsics_from_rotation(&rotation, &translation).unwrap(),
        });
        document.relative = Some(RelativePose {
            rotation,
            translation,
        });

        let text = document.to_opencv().unwrap();
        let back = CalibrationDocument::from_opencv(&text).unwrap();
        assert_eq!(back, document);
        assert_eq!(back.second.unwrap().intrinsics.fx, 900.0);
    }

    /// Camera 2's pose has to come out of `R`/`T`, which is the only place the
    /// format keeps it.
    ///
    /// A reader that left the camera block's extrinsics alone would hand the
    /// triangulator a second camera sitting *on top of* the first, and every
    /// point would reconstruct at infinity -- which reads as a broken solver
    /// rather than a broken reader.
    #[test]
    fn camera_two_gets_its_pose_from_r_and_t() {
        // The second camera's block is written out rather than produced by
        // renaming keys in `minimal`'s output: a `str::replace` that misses is
        // silent, and the test then passes while checking the wrong thing.
        let text = format!(
            "{}\
             camera_matrix_2: !!opencv-matrix\n   rows: 3\n   cols: 3\n   dt: d\n   data: [ 480., 0., 300., 0., 480., 250., 0., 0., 1. ]\n\
             distortion_coefficients_2: !!opencv-matrix\n   rows: 1\n   cols: 4\n   dt: d\n   data: [ 0., 0., 0., 0. ]\n\
             R: !!opencv-matrix\n   rows: 3\n   cols: 3\n   dt: d\n   data: [ 0., -1., 0., 1., 0., 0., 0., 0., 1. ]\n\
             T: !!opencv-matrix\n   rows: 3\n   cols: 1\n   dt: d\n   data: [ -120., 0.5, 1.25 ]\n",
            minimal(&camera(500.0, 320.0, 240.0), &[0.0; 4], size_lines())
        );
        let back = CalibrationDocument::from_opencv(&text).unwrap();
        let second = back.second.unwrap();
        assert!(
            (second.extrinsics.rz - std::f32::consts::FRAC_PI_2).abs() < 1e-4,
            "camera 2's pose is {:?}",
            second.extrinsics
        );
        assert!((second.extrinsics.tx + 120.0).abs() < 1e-6);

        let calibration = back.second_calibration().unwrap().unwrap();
        assert!((calibration.rotation_matrix[1] + 1.0).abs() < 1e-5);
    }

    #[test]
    fn a_relative_pose_that_is_not_a_rotation_is_rejected() {
        let text = format!(
            "{}R: !!opencv-matrix\n   rows: 3\n   cols: 3\n   dt: d\n   data: [ 1., 2., 3., 4., 5., 6., 7., 8., 9. ]\nT: !!opencv-matrix\n   rows: 3\n   cols: 1\n   dt: d\n   data: [ 0., 0., 0. ]\n",
            minimal(&camera(500.0, 320.0, 240.0), &[0.0; 4], size_lines())
        );
        let error = CalibrationDocument::from_opencv(&text).unwrap_err();
        assert!(matches!(error, CorrError::Malformed { .. }), "{error}");
    }

    /// Orthonormal is not enough: a reflection is orthonormal too, and a
    /// mirrored rig reconstructs a mirrored scene, which passes every visual
    /// check because a mirrored scene still looks like a scene.
    #[test]
    fn a_relative_pose_that_is_a_reflection_is_rejected() {
        let text = format!(
            "{}R: !!opencv-matrix\n   rows: 3\n   cols: 3\n   dt: d\n   data: [ 1., 0., 0., 0., 1., 0., 0., 0., -1. ]\nT: !!opencv-matrix\n   rows: 3\n   cols: 1\n   dt: d\n   data: [ 0., 0., 0. ]\n",
            minimal(&camera(500.0, 320.0, 240.0), &[0.0; 4], size_lines())
        );
        let error = CalibrationDocument::from_opencv(&text).unwrap_err();
        assert!(matches!(error, CorrError::Malformed { .. }), "{error}");
    }

    #[test]
    fn a_rotation_without_a_translation_is_rejected() {
        let text = format!(
            "{}R: !!opencv-matrix\n   rows: 3\n   cols: 3\n   dt: d\n   data: [ 1., 0., 0., 0., 1., 0., 0., 0., 1. ]\n",
            minimal(&camera(500.0, 320.0, 240.0), &[0.0; 4], size_lines())
        );
        match CalibrationDocument::from_opencv(&text).unwrap_err() {
            CorrError::MissingField { field, .. } => assert_eq!(field, "T"),
            other => panic!("expected a missing-field error, got {other}"),
        }
    }

    #[test]
    fn comments_and_blank_lines_are_ignored() {
        let text = "\
%YAML:1.0
---
# solved on the 2026-09-20 rig
image_width: 640   # pixels
image_height: 480

camera_matrix: !!opencv-matrix
   rows: 3
   cols: 3
   dt: d
   # the principal point came out near the centre
   data: [ 500., 0., 320., 0., 500., 240., 0., 0., 1. ]
distortion_coefficients: !!opencv-matrix
   rows: 1
   cols: 4
   dt: d
   data: [ -0.11, 0.01, 0., 0. ]
";
        let document = CalibrationDocument::from_opencv(text).unwrap();
        assert_eq!(document.image_size, (640, 480));
        assert_eq!(document.first.intrinsics.fx, 500.0);
        assert_eq!(document.first.intrinsics.k1, -0.11);
    }

    #[test]
    fn loading_a_file_names_it_in_the_error() {
        let file = TempFile::new("missing-field.yaml");
        std::fs::write(file.path(), size_lines()).unwrap();
        match CalibrationDocument::load(file.path()).unwrap_err() {
            CorrError::MissingField { file, field } => {
                assert_eq!(field, "camera_matrix");
                assert!(file.contains("missing-field.yaml"), "{file}");
            }
            other => panic!("expected a missing-field error, got {other}"),
        }
    }

    /// The whole point of the module: a camera that was solved can be written
    /// down and read back, with the number that says whether to trust it.
    #[test]
    fn a_solution_becomes_a_document_that_keeps_its_quality() {
        let intrinsics = sample().first.intrinsics;
        let solution = Solution {
            intrinsics,
            poses: vec![CameraExtrinsics::new(); 3],
            report: CalibrationReport {
                rms: 0.0731,
                per_view_rms: vec![0.05, 0.12, 0.04],
                worst_view_rms: 0.12,
                views: 3,
                points: 108,
                suspect_views: Vec::new(),
            },
            // Not read by `from_solution`, which keeps the intrinsics and the
            // quality report and drops the per-point detail -- OpenCV's files
            // do not carry it either.
            residuals: Vec::new(),
        };

        let document = CalibrationDocument::from_solution(&solution, (1280, 720));
        assert_eq!(document.first.intrinsics, intrinsics);
        let quality = document.quality.as_ref().unwrap();
        assert_eq!(quality.rms, 0.0731);
        assert_eq!(quality.worst_view(), Some((1, 0.12)));

        let back = CalibrationDocument::from_opencv(&document.to_opencv().unwrap()).unwrap();
        assert_eq!(back, document);
        // And the camera that comes out is the camera that went in.
        assert_eq!(back.first_calibration().unwrap().intrinsics, intrinsics);
    }

    /// A camera that cannot be built must not be written down as though it
    /// could: `Calibration::new` rejects a singular intrinsic matrix, and the
    /// record has to route through it rather than around it.
    #[test]
    fn a_singular_camera_cannot_be_built_from_a_record() {
        let mut document = sample();
        document.first.intrinsics = CameraIntrinsics::new();
        assert!(document.first_calibration().is_err());
    }

    #[test]
    fn a_document_with_one_camera_has_no_second() {
        assert!(sample().second_calibration().unwrap().is_none());
    }

    #[test]
    fn the_summary_names_the_numbers_that_matter() {
        let text = sample().describe();
        assert!(text.contains("1280 x 720"), "{text}");
        assert!(text.contains("1024.50"), "{text}");
        assert!(text.contains("0.0731"), "{text}");
        assert!(text.contains("worst view 1"), "{text}");
    }

    #[test]
    fn a_document_without_a_quality_block_says_so() {
        let mut document = sample();
        document.quality = None;
        let text = document.describe();
        assert!(text.contains("not recorded"), "{text}");
        // And it must survive the file: a missing `rms` is not an error.
        let back = CalibrationDocument::from_opencv(&document.to_opencv().unwrap()).unwrap();
        assert!(back.quality.is_none());
    }
}
