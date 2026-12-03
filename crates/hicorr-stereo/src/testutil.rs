//! Synthetic scenes for the stereo tests: a speckled surface and the two views
//! of it.
//!
//! # Why this exists
//!
//! A stereo pipeline's answer is a 3D displacement in millimetres, and no
//! photograph can say whether that number is right -- a stereo pair carries the
//! answer but not the question.  So the tests render the scene instead: a
//! surface whose position is known exactly, seen by two cameras whose
//! parameters are known exactly.  Every number the pipeline produces then has
//! something to be compared against, at every point, with no model in between.
//!
//! # Inverse mapping, not splatting
//!
//! Each output pixel is turned into a ray and intersected with the surface, so
//! every pixel is written exactly once and there are no holes.  Splatting the
//! surface's points forward into the image would leave the gaps between them
//! unfilled, and the gap size would depend on the projection -- which is the
//! thing under test.
//!
//! The ray comes out of the camera's undistortion table.
//! [`Calibration::prepare`] stores, for every integer pixel, the *undistorted*
//! image coordinate that lands on it, and that coordinate with a `1` appended
//! is exactly the ray direction in camera coordinates.  Reading the table
//! rather than inverting the distortion per pixel is what makes a rendering
//! cost one lookup instead of a fixed-point solve.
//!
//! # What it does not model
//!
//! No illumination gradient, no sensor noise, no blur beyond the pattern's own.
//! A real correlation has to survive all three and none of them changes the
//! *answer*, so adding them here would only make a failing test harder to
//! attribute.  What is modelled is everything the geometry depends on: the two
//! poses, the two intrinsic matrices, the lens distortion, and the perspective
//! of a surface that is not parallel to either sensor.

use hicorr_core::error::{CorrError, Result};
use hicorr_core::image::Image2D;
use hicorr_core::point::{Point2D, Point3D};

use hicorr_dic::testutil::speckle_seeded;

use crate::calibration::{
    rotation_matrix_from_vector, Calibration, CameraExtrinsics, CameraIntrinsics,
};

/// What a ray that misses the specimen reads.
///
/// Mid-grey rather than black.  A black background puts a full-contrast step at
/// the specimen's edge, and a subset straddling that edge correlates partly on
/// the edge instead of on the pattern -- so a boundary POI would look like a
/// matching failure.  Mid-grey is the least committed value, and it is where
/// the pattern's own mean already sits.
pub const BACKGROUND: f32 = 127.5;

// ---------------------------------------------------------------------------
// The specimen
// ---------------------------------------------------------------------------

/// A flat, speckled surface in world coordinates.
///
/// The surface is the rectangle `centre + s * axes[0] + t * axes[1]` over
/// `|s| <= extent[0]`, `|t| <= extent[1]`, carrying a speckle pattern at
/// `scale` millimetres per texture pixel.  Texture pixel `(i, j)` is the
/// pattern's value at surface coordinates
/// `s = (i + 0.5) * scale - extent[0]`, `t = (j + 0.5) * scale - extent[1]`.
///
/// `axes` are the material's in-plane basis vectors and are **not** necessarily
/// unit: [`Specimen::stretched`] lengthens them to deform the specimen, and the
/// texture stays in surface coordinates so the pattern travels with the
/// material.  Anything that projects a world point back onto the surface
/// therefore has to divide by the axis's squared length rather than assume
/// `1.0`; [`Specimen::surface`] is the one place that does.
#[derive(Debug, Clone)]
pub struct Specimen {
    centre: [f32; 3],
    axes: [[f32; 3]; 2],
    normal: [f32; 3],
    extent: [f32; 2],
    texture: Image2D,
    scale: f32,
}

impl Specimen {
    /// A speckled rectangle `2 * extent` millimetres across, facing `normal`.
    ///
    /// `scale` is millimetres of specimen per texture pixel, so it fixes the
    /// speckle size in *world* units and therefore how many speckles a subset
    /// of a given millimetre size contains.  It is the one parameter that has
    /// to be chosen against the subset size rather than against the image, and
    /// it is deliberately not derived from the camera: a pattern defined in
    /// image pixels would silently rescale whenever the working distance
    /// changed, and the speckle size is a property of the specimen.
    pub fn speckled(
        centre: Point3D,
        normal: [f32; 3],
        extent: [f32; 2],
        scale: f32,
        seed: u32,
    ) -> Result<Self> {
        if !scale.is_finite() || scale <= 0.0 {
            return Err(CorrError::Other(format!(
                "specimen scale must be positive and finite, got {scale}"
            )));
        }
        if extent[0] <= 0.0 || extent[1] <= 0.0 {
            return Err(CorrError::Other(format!(
                "specimen extent must be positive, got {extent:?}"
            )));
        }
        let (axes, normal) = frame(normal)?;
        let w = ((2.0 * extent[0]) / scale).round().max(1.0) as usize;
        let h = ((2.0 * extent[1]) / scale).round().max(1.0) as usize;
        Ok(Specimen {
            centre: [centre.x, centre.y, centre.z],
            axes,
            normal,
            extent,
            texture: speckle_seeded(w, h, seed),
            scale,
        })
    }

    /// The surface normal, as a unit vector.
    pub fn normal(&self) -> [f32; 3] {
        self.normal
    }

    /// The half-extents along the surface's own axes, in millimetres.
    pub fn extent(&self) -> [f32; 2] {
        self.extent
    }

    /// The same specimen, moved by `d` millimetres.
    ///
    /// A rigid translation is the fixture's ground truth.  It moves every
    /// material point by the same 3D vector, so a pipeline that recovers
    /// `(u, v, w)` from the four rendered views has one right answer to be
    /// compared against at every POI -- not an average, and not one that varies
    /// across the field in a way the test would then have to model.
    pub fn translated(&self, d: [f32; 3]) -> Self {
        let mut moved = self.clone();
        for (c, delta) in moved.centre.iter_mut().zip(d) {
            *c += delta;
        }
        moved
    }

    /// The same specimen, stretched along its own two surface axes.
    ///
    /// `along_s` and `along_t` are engineering strains: the material point at
    /// surface coordinates `(s, t)` moves to `(s * (1 + along_s), t * (1 +
    /// along_t))`.  The texture is in surface coordinates and is untouched,
    /// which is what makes this a *deformation of the specimen* rather than a
    /// rescaling of the pattern: the material keeps its speckles and the
    /// speckles occupy more world space.  The displacement field is exactly
    /// linear, so the strain it realises is exactly the two numbers given, with
    /// every other component zero.
    ///
    /// Which *world* components those are is [`frame`]'s business and not this
    /// function's.  For the usual normal of `(0, 0, -1)` the surface `s` axis is
    /// world `+Y` and the `t` axis world `+X`, so `along_s` appears as `eyy` and
    /// `along_t` as `exx` -- but a test should read that off [`Specimen::point`]
    /// rather than take it on trust, because it is a property of a frame choice
    /// that is free to change.
    ///
    /// This and [`Specimen::translated`] are complementary ground truths, and
    /// the difference matters for a strain test: a rigid translation has *no*
    /// strain, so it cannot tell a fit that ran and correctly found zero from a
    /// fit that never ran at all.  This one has a non-zero answer to be wrong
    /// about.
    pub fn stretched(&self, along_s: f32, along_t: f32) -> Self {
        let mut deformed = self.clone();
        for c in deformed.axes[0].iter_mut() {
            *c *= 1.0 + along_s;
        }
        for c in deformed.axes[1].iter_mut() {
            *c *= 1.0 + along_t;
        }
        deformed
    }

    /// The world point at surface coordinates `(s, t)`.
    pub fn point(&self, s: f32, t: f32) -> Point3D {
        let mut p = self.centre;
        for (i, c) in p.iter_mut().enumerate() {
            *c += s * self.axes[0][i] + t * self.axes[1][i];
        }
        Point3D::new(p[0], p[1], p[2])
    }

    /// The surface coordinates of a world point, or `None` if it is not on the
    /// specimen.
    ///
    /// The plane test is a tolerance rather than an equality: a caller arrives
    /// here from a ray intersection computed in `f32` at coordinates of order a
    /// metre, where the rounding is a few `1e-5` mm.
    ///
    /// The projection divides by the axis's own squared length rather than
    /// assuming it is a unit vector, because [`Specimen::stretched`] changes
    /// that length and the axes are the material's basis.  Without the division
    /// a stretch of 1% would be read back as a stretch of 2% -- `dot` against a
    /// lengthened axis counts the axis twice -- and the pattern would be
    /// *rescaled* around the specimen's centre instead of carried with the
    /// material, which is a different deformation that happens to look similar.
    /// For an unstretched specimen the divisor is `1.0` and this is a no-op.
    pub fn surface(&self, p: Point3D) -> Option<(f32, f32)> {
        let d = [
            p.x - self.centre[0],
            p.y - self.centre[1],
            p.z - self.centre[2],
        ];
        if dot(d, self.normal).abs() > 1e-3 {
            return None;
        }
        let (s, t) = (
            dot(d, self.axes[0]) / dot(self.axes[0], self.axes[0]),
            dot(d, self.axes[1]) / dot(self.axes[1], self.axes[1]),
        );
        if s.abs() > self.extent[0] || t.abs() > self.extent[1] {
            return None;
        }
        Some((s, t))
    }

    /// Bilinear read of the pattern at surface coordinates `(s, t)`.
    pub fn sample(&self, s: f32, t: f32) -> Option<f32> {
        let (w, h) = self.texture.dims();
        // The half-pixel offset is the difference between "which pixel covers
        // this point" and "where is the centre of this pixel": texture index
        // `i` is centred at `(i + 0.5) * scale - extent`.
        let u = (s + self.extent[0]) / self.scale - 0.5;
        let v = (t + self.extent[1]) / self.scale - 0.5;
        if u < 0.0 || v < 0.0 || u > (w - 1) as f32 || v > (h - 1) as f32 {
            return None;
        }
        let (x0, y0) = (u.floor() as usize, v.floor() as usize);
        let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
        let (fx, fy) = (u - x0 as f32, v - y0 as f32);
        let top = self.texture.at(y0, x0) * (1.0 - fx) + self.texture.at(y0, x1) * fx;
        let bottom = self.texture.at(y1, x0) * (1.0 - fx) + self.texture.at(y1, x1) * fx;
        Some(top * (1.0 - fy) + bottom * fy)
    }
}

// ---------------------------------------------------------------------------
// The rig
// ---------------------------------------------------------------------------

/// Two cameras looking at the same point down camera 1's optical axis.
///
/// Camera 1 is at the origin looking along `+z`; camera 2 sits `baseline`
/// millimetres to its right and is rotated to converge on the point
/// `(0, 0, distance)`.  Both are prepared for `dims`, so they can go straight
/// into [`render`] and into [`crate::epipolar::EpipolarSearch`].
///
/// Converging rather than parallel is the point.  Two parallel cameras have a
/// constant disparity and an epipolar line that is exactly horizontal, so a
/// matching bug that only shows up when the line is tilted -- which is every
/// real rig -- would not appear.
pub fn rig(
    dims: (usize, usize),
    intrinsics: CameraIntrinsics,
    baseline: f32,
    distance: f32,
) -> Result<(Calibration, Calibration)> {
    let (w, h) = dims;
    if baseline <= 0.0 || distance <= 0.0 {
        return Err(CorrError::Other(format!(
            "a rig needs a positive baseline and distance, got {baseline} mm and {distance} mm"
        )));
    }
    let mut first = Calibration::new(intrinsics, CameraExtrinsics::new())?;
    first.prepare(h, w)?;

    // Rotating by `atan2(baseline, distance)` about `y` turns camera 2's optical
    // axis onto the point camera 1 is aimed at.  The rotation is world ->
    // camera, so the direction the camera looks along is the vector `v` with
    // `R v = (0, 0, 1)`, i.e. `R^T (0, 0, 1)` -- the third *row* of `R`, which
    // for a rotation about `y` is `(-sin, 0, cos)`.
    let angle = baseline.atan2(distance);
    let r = rotation_matrix_from_vector([0.0, angle, 0.0]);
    // The camera sits at `(baseline, 0, 0)` in world coordinates, and the
    // translation is `t = -R C` -- not `-C`, which would be right only for an
    // unrotated camera and is the mistake that makes a converging rig look
    // like a parallel one with a mysterious vertical disparity.
    let centre = [baseline, 0.0, 0.0];
    let t = [
        -(r[0] * centre[0] + r[1] * centre[1] + r[2] * centre[2]),
        -(r[3] * centre[0] + r[4] * centre[1] + r[5] * centre[2]),
        -(r[6] * centre[0] + r[7] * centre[1] + r[8] * centre[2]),
    ];
    let mut second = Calibration::new(
        intrinsics,
        CameraExtrinsics::from_array([t[0], t[1], t[2], 0.0, angle, 0.0]),
    )?;
    second.prepare(h, w)?;
    Ok((first, second))
}

/// The point where the ray through `pixel` meets the specimen, if it does.
///
/// This is the whole of the renderer's geometry, exposed so a test can hold it
/// against the projection rather than against a second copy of itself: a pixel
/// turned into a surface point and projected back must be the pixel it started
/// from.
pub fn ray_hit(
    camera: &Calibration,
    specimen: &Specimen,
    pixel: (usize, usize),
) -> Option<Point3D> {
    let (w, _) = camera.map_dimensions()?;
    let (mx, my) = camera.map();
    let (col, row) = pixel;
    let i = row * w + col;
    if i >= mx.len() {
        return None;
    }
    let r = camera.rotation_matrix;
    let eye = camera.centre();
    let eye = [eye.x, eye.y, eye.z];
    // The table holds the undistorted image coordinate that lands on this
    // pixel, and `(x, y, 1)` is the ray that reaches it.
    let d_cam = [mx[i], my[i], 1.0];
    let d = [
        r[0] * d_cam[0] + r[3] * d_cam[1] + r[6] * d_cam[2],
        r[1] * d_cam[0] + r[4] * d_cam[1] + r[7] * d_cam[2],
        r[2] * d_cam[0] + r[5] * d_cam[1] + r[8] * d_cam[2],
    ];
    let denom = dot(d, specimen.normal);
    // A ray parallel to the specimen never meets it, and a grazing one meets it
    // so far away that the answer is noise.  Both are a miss.
    if denom.abs() < 1e-9 {
        return None;
    }
    let s = dot(sub(specimen.centre, eye), specimen.normal) / denom;
    if s <= 0.0 {
        return None;
    }
    Some(Point3D::new(
        eye[0] + s * d[0],
        eye[1] + s * d[1],
        eye[2] + s * d[2],
    ))
}

/// Render `specimen` as `camera` sees it.
///
/// The camera must have been [`Calibration::prepare`]d for the size the
/// rendering is to have: the undistortion table *is* the pixel grid, so a
/// rendering is exactly as large as the table and there is no size argument to
/// disagree with it.
pub fn render(camera: &Calibration, specimen: &Specimen) -> Result<Image2D> {
    let (w, h) = camera.map_dimensions().ok_or(CorrError::NotPrepared {
        required: "calibration map",
        available: "no map; call Calibration::prepare()",
    })?;
    Ok(Image2D::from_fn(w, h, |row, col| {
        match ray_hit(camera, specimen, (col, row)) {
            Some(p) => specimen
                .surface(p)
                .and_then(|(s, t)| specimen.sample(s, t))
                .unwrap_or(BACKGROUND),
            None => BACKGROUND,
        }
    }))
}

/// A grid of points on the specimen, projected into `camera`.
///
/// Every POI starts *on* the specimen rather than on whatever happens to lie at
/// a given pixel, so a test that fails is about the pipeline and not about a
/// POI that began in the background.  Points whose projection falls outside the
/// image are dropped: a POI the camera cannot see has no ground truth.
pub fn grid_on(
    camera: &Calibration,
    specimen: &Specimen,
    spacing: f32,
    margin: f32,
) -> Result<Vec<Point2D>> {
    let extent = specimen.extent();
    let mut out = Vec::new();
    let mut t = -extent[1] + margin;
    while t <= extent[1] - margin {
        let mut s = -extent[0] + margin;
        while s <= extent[0] - margin {
            let pixel = project(camera, specimen.point(s, t));
            if camera.is_inside_map(pixel) {
                out.push(pixel);
            }
            s += spacing;
        }
        t += spacing;
    }
    Ok(out)
}

/// Project a world point into a camera's pixels.
///
/// Routed through [`crate::solve::project`], which is the expression the
/// solvers and the rig use, so the fixture and the software under test cannot
/// agree with each other and disagree with the calibration: a fixture with its
/// own copy of this is a fixture that can be wrong in the same direction.
pub fn project(camera: &Calibration, p: Point3D) -> Point2D {
    crate::solve::project(&camera.intrinsics, &camera.extrinsics, p)
}

// ---------------------------------------------------------------------------
// Small vector helpers
// ---------------------------------------------------------------------------

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn unit(v: [f32; 3]) -> Result<[f32; 3]> {
    let n = dot(v, v).sqrt();
    if !n.is_finite() || n <= 0.0 {
        return Err(CorrError::Other(format!(
            "cannot normalise {v:?}: it has no direction"
        )));
    }
    Ok([v[0] / n, v[1] / n, v[2] / n])
}

/// An orthonormal frame with `normal` as its third axis.
///
/// Which in-plane direction becomes the first axis fixes the pattern's rotation
/// about the normal.  That choice is arbitrary, but it must be *deterministic*:
/// a fixture that oriented itself differently between runs would make a
/// tolerance tuned to one run wrong on the next.
fn frame(normal: [f32; 3]) -> Result<([[f32; 3]; 2], [f32; 3])> {
    let n = unit(normal)?;
    // Any vector that is not parallel to `n` gives a valid frame.
    let helper = if n[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let a0 = unit(cross(helper, n))?;
    let a1 = cross(n, a0);
    Ok(([a0, a1], n))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stereovision::Stereovision;

    /// A plausible stereo DIC rig: 640x480, a 50 mm lens, 70 mm apart, looking
    /// at a specimen 700 mm away with mild barrel distortion.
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

    /// The renderer's geometry is the inverse of the projection's.
    ///
    /// A pixel is turned into a ray, the ray is met with the specimen, and the
    /// surface point is projected back.  If the ray direction, the rotation
    /// transpose or the camera centre were wrong, this is where it shows --
    /// and it shows as a number, not as a slightly worse correlation score
    /// three stages later.
    #[test]
    fn a_pixel_and_its_surface_point_are_the_same_ray() {
        let (first, second, specimen) = scene();
        let mut worst = 0.0f32;
        let mut counted = 0usize;

        for (camera, name) in [(&first, "view 1"), (&second, "view 2")] {
            let (w, h) = camera.map_dimensions().unwrap();
            for row in (40..h - 40).step_by(37) {
                for col in (40..w - 40).step_by(41) {
                    let Some(p) = ray_hit(camera, &specimen, (col, row)) else {
                        continue;
                    };
                    // The specimen is 160x120 mm at 700 mm, so it covers about
                    // 550x410 of the 640x480 frame and the corners of the frame
                    // legitimately see the background.  Only a hit *on* the
                    // specimen has a surface point to come back from.
                    if specimen.surface(p).is_none() {
                        continue;
                    }
                    let back = project(camera, p);
                    let miss =
                        ((back.x - col as f32).powi(2) + (back.y - row as f32).powi(2)).sqrt();
                    assert!(
                        miss < 0.05,
                        "{name}: the ray through ({col}, {row}) met the specimen at {p:?}, \
                         which projects back to ({}, {}), {miss} px away",
                        back.x,
                        back.y
                    );
                    worst = worst.max(miss);
                    counted += 1;
                }
            }
        }

        assert!(counted > 100, "only {counted} pixels were checked");
        // The undistortion table converges to `DEFAULT_CONVERGENCE`, 0.001 px,
        // so the round trip is limited by the table and not by the geometry.
        assert!(
            worst < 0.05,
            "a pixel and its surface point disagreed by {worst} px; the renderer \
             and the projection are not inverses of each other"
        );
    }

    /// A rendered pair has to be a real stereo pair: triangulating the same
    /// material point out of both views must give the point back.
    ///
    /// This is the check that the two renderings are of *one* scene.  Two
    /// images that each look plausible but disagree about where the specimen is
    /// would still pass every test of the renderer alone.
    #[test]
    fn the_two_views_see_one_scene() {
        let (first, second, specimen) = scene();
        let stereo = Stereovision::new(first, second).unwrap();

        let mut worst = 0.0f32;
        for (s, t) in [
            (-60.0f32, -40.0f32),
            (0.0, 0.0),
            (55.0, 35.0),
            (-30.0, 45.0),
        ] {
            let world = specimen.point(s, t);
            let got = stereo
                .reconstruct(
                    project(stereo.view1(), world),
                    project(stereo.view2(), world),
                )
                .expect("a point in front of both cameras");
            let miss =
                ((got.x - world.x).powi(2) + (got.y - world.y).powi(2) + (got.z - world.z).powi(2))
                    .sqrt();
            worst = worst.max(miss);
        }
        assert!(
            worst < 0.5,
            "triangulating a rendered correspondence missed the point by {worst} mm"
        );
    }

    /// The rendering has to contain the pattern, not a uniform field.
    ///
    /// A renderer that returned the background everywhere would satisfy every
    /// geometric test above and leave the pipeline with nothing to correlate.
    #[test]
    fn the_rendering_carries_the_pattern() {
        let (first, _, specimen) = scene();
        let image = render(&first, &specimen).unwrap();

        let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
        for row in 100..380 {
            for col in 120..520 {
                let v = image.at(row, col);
                lo = lo.min(v);
                hi = hi.max(v);
            }
        }
        assert!(
            hi - lo > 150.0,
            "the middle of the rendering only spans {lo} to {hi}; that is not a \
             speckle pattern"
        );
    }

    /// A specimen moved by a known 3D vector must project to where the
    /// perspective says it does.
    ///
    /// This is the fixture's own ground truth, checked before anything
    /// correlates: the pipeline's expected answer is this difference and
    /// nothing else.
    #[test]
    fn moving_the_specimen_moves_the_projection_by_the_projection_of_the_move() {
        let (first, _, specimen) = scene();
        // Away from the camera, so the specimen is magnified less.
        let moved = specimen.translated([0.0, 0.0, 25.0]);

        // The on-axis point must not move.  A fixture that shifted it would put
        // a spurious displacement into every measurement, and it is the one
        // point whose projection this can be predicted for in closed form.
        let before = project(&first, specimen.point(0.0, 0.0));
        let after = project(&first, moved.point(0.0, 0.0));
        assert!(
            (after.x - before.x).abs() < 1e-3 && (after.y - before.y).abs() < 1e-3,
            "the specimen's centre moved from ({}, {}) to ({}, {}) when the \
             specimen slid along the optical axis",
            before.x,
            before.y,
            after.x,
            after.y
        );
        assert!(
            (before.x - 320.0).abs() < 1e-3 && (before.y - 240.0).abs() < 1e-3,
            "the specimen is not on the optical axis: it projects to ({}, {})",
            before.x,
            before.y
        );

        // An off-axis point moves *toward* the principal point, by the ratio of
        // the two working distances.  At this field position the lens
        // contributes about 4e-4 of a factor, far below the 0.2 px tolerance.
        let a = project(&first, specimen.point(60.0, 40.0));
        let b = project(&first, moved.point(60.0, 40.0));
        let predicted = (a.x - 320.0) * (700.0 / 725.0);
        assert!(
            (b.x - 320.0 - predicted).abs() < 0.2,
            "the receding specimen should have put the point at {}, but it is at {}",
            320.0 + predicted,
            b.x
        );
        assert!(b.y < a.y, "y should have moved toward the centre too");
    }
}
