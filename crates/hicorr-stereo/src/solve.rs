//! Solving a camera calibration from target observations.
//!
//! [`crate::calibration`] holds a calibration and knows how to *use* it.  This
//! module is the other half: given a planar target seen in several poses, it
//! produces the intrinsics, the lens distortion and one pose per view -- and the
//! reprojection error that says whether the result is worth anything.
//!
//! # The pipeline, and why each stage is there
//!
//! 1. **One homography per view** (normalised DLT).  A planar target makes the
//!    map from target coordinates to pixels a homography, which is *linear* once
//!    the overall scale is fixed.
//! 2. **Linear intrinsics** (Zhang's closed form).  Each homography gives two
//!    constraints on `B = K^-T K^-1`, so three or more views pin it down.
//! 3. **One pose per view**, from that view's `H` and the shared `K`.
//! 4. **Non-linear refinement over everything at once.**  Stages 1-3 are pure
//!    linear algebra and are therefore only a starting point: they ignore lens
//!    distortion completely and treat every view's homography as exact.  The
//!    refinement is what makes the numbers usable, and its residual is the
//!    number that says how usable.
//!
//! # Why the distortion is not solved for linearly
//!
//! It cannot be.  The radial model is `(1 + k1 r^2 + k2 r^4 + k3 r^6)` times the
//! image point, so the coefficients enter as products with the point they move;
//! there is no rearrangement that makes them linear in the observations.  They
//! are therefore initialised at zero and left to stage 4, which is also why
//! stage 4 is not optional.
//!
//! # What is *not* refined
//!
//! `k4`, `k5` and `k6` -- the rational denominator -- stay at zero.  They only
//! become identifiable at very wide fields of view, where the numerator alone
//! cannot bend the curve enough, and including them on a normal lens makes the
//! fit worse by trading real signal against noise in the far corners.  A
//! five-parameter model (`k1 k2 k3 p1 p2`) is what the calibration literature
//! and every industrial package use by default for a standard lens.

use hicorr_core::error::{CorrError, Result};
use hicorr_core::linalg::{lstsq_qr, mat3_inverse, mat_mul};
use hicorr_core::point::{Point2D, Point3D};

use crate::calibration::{distort_f64, rotation_matrix_f64, CameraExtrinsics, CameraIntrinsics};
// `CalibOptions` is re-exported below, next to `RefineOptions`: a caller of
// `solve_with` needs both, and they live where the LM loop does because that is
// what implements them.
use crate::refine::refine_least_squares;

/// Fewer views than this and the intrinsics are not determined.
///
/// Each view contributes two scalar constraints on the five unknowns of `B`
/// (`B33` is fixed to 1 by the normalisation below), so three views are the
/// algebraic minimum.  Three is also the *practical* minimum only in the
/// noiseless case; a real solve wants eight to fifteen, which is what the
/// capture guidance tells the operator.
pub const MIN_VIEWS: usize = 3;

/// The fewest target points a single view can be solved from.
///
/// A homography has eight degrees of freedom once scaled, and each point gives
/// two equations, so four is the minimum -- and exactly four is degenerate for
/// any point set that happens to be in a special position.  Five or more is what
/// any real target provides.
pub const MIN_POINTS: usize = 4;

/// One view of a calibration target: the target points, and where they landed.
///
/// The two slices are parallel -- `image[i]` is the observation of `object[i]`.
/// Keeping them in one type rather than passing two slices around is what makes
/// that correspondence impossible to break by reordering one and not the other.
#[derive(Debug, Clone)]
pub struct View {
    object: Vec<Point3D>,
    image: Vec<Point2D>,
}

impl View {
    /// Pair target points with their image observations.
    pub fn new(object: Vec<Point3D>, image: Vec<Point2D>) -> Result<Self> {
        if object.len() != image.len() {
            return Err(CorrError::Other(format!(
                "a view needs one observation per target point: {} object, {} image",
                object.len(),
                image.len()
            )));
        }
        if object.len() < MIN_POINTS {
            return Err(CorrError::InsufficientPoints {
                found: object.len(),
                required: MIN_POINTS,
            });
        }
        Ok(View { object, image })
    }

    /// The target points, in millimetres.
    pub fn object(&self) -> &[Point3D] {
        &self.object
    }

    /// The image observations, in sensor pixels.
    pub fn image(&self) -> &[Point2D] {
        &self.image
    }

    /// How many point correspondences this view carries.
    pub fn len(&self) -> usize {
        self.object.len()
    }

    /// Whether this view carries no correspondences.
    pub fn is_empty(&self) -> bool {
        self.object.is_empty()
    }
}

/// The object points of a planar grid target, in millimetres, with `z = 0`.
///
/// Centred on the origin, ordered row-major.  Centred rather than corner-anchored
/// because the solve is better conditioned when the target's own origin is near
/// its middle: the translations that come out are then the distance to the
/// target *centre*, which is also the quantity an operator can sanity-check
/// against a tape measure.
pub fn planar_grid(rows: usize, cols: usize, spacing: f32) -> Vec<Point3D> {
    let cx = (cols as f32 - 1.0) * 0.5;
    let cy = (rows as f32 - 1.0) * 0.5;
    let mut out = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for c in 0..cols {
            out.push(Point3D::new(
                (c as f32 - cx) * spacing,
                (r as f32 - cy) * spacing,
                0.0,
            ));
        }
    }
    out
}

/// The homography taking target coordinates to image pixels for one view.
///
/// Row-major 3x3, scaled so that `h[8] == 1`.
///
/// # Normalisation
///
/// Both point sets are first mapped to zero centroid and mean distance
/// `sqrt(2)` (Hartley's normalisation).  Without it the design matrix mixes
/// entries of order 1 with products of pixel coordinates in the tens of
/// thousands, and the QR solve spends most of its significant digits on the
/// scale difference rather than on the fit.  With it, the same solve recovers
/// three or four more digits on a target that only fills part of the frame --
/// which is the normal case, not the exception.
pub fn homography(view: &View) -> Result<[f32; 9]> {
    let src_pts: Vec<(f32, f32)> = view.object.iter().map(|p| (p.x, p.y)).collect();
    let dst_pts: Vec<(f32, f32)> = view.image.iter().map(|p| (p.x, p.y)).collect();
    let (t_src, src) = normalise(&src_pts);
    let (t_dst, dst) = normalise(&dst_pts);

    let n = src.len();
    // Two rows per correspondence, eight unknowns: `h33` is the fixed scale.
    let mut a = vec![0.0f32; 2 * n * 8];
    let mut b = vec![0.0f32; 2 * n];
    for i in 0..n {
        let (x, y) = src[i];
        let (u, v) = dst[i];
        let r0 = 2 * i * 8;
        a[r0] = x;
        a[r0 + 1] = y;
        a[r0 + 2] = 1.0;
        a[r0 + 6] = -u * x;
        a[r0 + 7] = -u * y;
        b[2 * i] = u;
        let r1 = (2 * i + 1) * 8;
        a[r1 + 3] = x;
        a[r1 + 4] = y;
        a[r1 + 5] = 1.0;
        a[r1 + 6] = -v * x;
        a[r1 + 7] = -v * y;
        b[2 * i + 1] = v;
    }

    let h = lstsq_qr(&a, &b, 2 * n, 8).ok_or(CorrError::Degenerate(
        "the target points are in a degenerate position for a homography \
         (collinear, or coincident)",
    ))?;
    let normalised = [h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 1.0];

    // Undo the normalisation: H = T_dst^-1 * H_norm * T_src.
    let t_dst_inv = mat3_inverse(&t_dst).ok_or(CorrError::Singular)?;
    let full = mat_mul::<9>(&mat_mul::<9>(&t_dst_inv, &normalised), &t_src);

    if !full[8].is_finite() || full[8].abs() < 1e-12 {
        return Err(CorrError::Degenerate(
            "the target projects to a line, so no homography exists",
        ));
    }
    let s = 1.0 / full[8];
    Ok(full.map(|v| v * s))
}

/// Hartley normalisation: zero centroid, mean distance `sqrt(2)`.
///
/// Returns the 3x3 transform and the transformed points.
fn normalise(pts: &[(f32, f32)]) -> ([f32; 9], Vec<(f32, f32)>) {
    let n = pts.len() as f32;
    let cx = pts.iter().map(|p| p.0).sum::<f32>() / n;
    let cy = pts.iter().map(|p| p.1).sum::<f32>() / n;
    let mean = pts
        .iter()
        .map(|p| ((p.0 - cx).powi(2) + (p.1 - cy).powi(2)).sqrt())
        .sum::<f32>()
        / n;
    let s = if mean > f32::EPSILON {
        std::f32::consts::SQRT_2 / mean
    } else {
        1.0
    };
    let t = [s, 0.0, -s * cx, 0.0, s, -s * cy, 0.0, 0.0, 1.0];
    let out = pts
        .iter()
        .map(|p| (s * (p.0 - cx), s * (p.1 - cy)))
        .collect();
    (t, out)
}

/// The constraint row `v_ij` for a homography, in Zhang's `b` parametrisation.
///
/// `i` and `j` are 0-based column indices of `h`.
fn v_vec(h: &[f32; 9], i: usize, j: usize) -> [f32; 6] {
    let hi = [h[i], h[3 + i], h[6 + i]];
    let hj = [h[j], h[3 + j], h[6 + j]];
    [
        hi[0] * hj[0],
        hi[0] * hj[1] + hi[1] * hj[0],
        hi[1] * hj[1],
        hi[2] * hj[0] + hi[0] * hj[2],
        hi[2] * hj[1] + hi[1] * hj[2],
        hi[2] * hj[2],
    ]
}

/// Zhang's closed-form intrinsics from a set of view homographies.
///
/// # Why `B33` is fixed to 1 instead of using a null space
///
/// The textbook formulation leaves `b = [B11 B12 B22 B13 B23 B33]` defined only
/// up to scale and finds its null space with an SVD.  That is unnecessary here,
/// because `B33` is not merely non-zero but *known to be about 1*:
///
/// ```text
/// B33 = ((s*cy - cx*fy) / (fx*fy))^2 + (cy/fy)^2 + 1
/// ```
///
/// and for any real camera both terms are tiny -- a principal point 20 px off
/// centre on a 1000 px focal length contributes `2e-4`.  Fixing `B33 = 1`
/// therefore costs nothing measurable and turns the problem into an ordinary
/// inhomogeneous least-squares solve of five unknowns, which the crate's QR
/// routine already does well.  The alternative would be a symmetric
/// eigendecomposition whose only purpose would be to rediscover a number we
/// already know.
pub fn solve_intrinsics(homographies: &[[f32; 9]]) -> Result<CameraIntrinsics> {
    if homographies.len() < MIN_VIEWS {
        return Err(CorrError::InsufficientPoints {
            found: homographies.len(),
            required: MIN_VIEWS,
        });
    }

    let rows = homographies.len() * 2;
    let mut a = vec![0.0f32; rows * 5];
    let mut rhs = vec![0.0f32; rows];
    for (k, h) in homographies.iter().enumerate() {
        let v12 = v_vec(h, 0, 1);
        let v11 = v_vec(h, 0, 0);
        let v22 = v_vec(h, 1, 1);
        for j in 0..5 {
            a[(2 * k) * 5 + j] = v12[j];
            a[(2 * k + 1) * 5 + j] = v11[j] - v22[j];
        }
        rhs[2 * k] = -v12[5];
        rhs[2 * k + 1] = -(v11[5] - v22[5]);
    }

    let x = lstsq_qr(&a, &rhs, rows, 5).ok_or(CorrError::Degenerate(
        "the views do not constrain the intrinsics -- every target pose is the \
         same, or they are all fronto-parallel",
    ))?;
    intrinsics_from_b([x[0], x[1], x[2], x[3], x[4], 1.0])
}

/// Recover `K` from `b = [B11 B12 B22 B13 B23 B33]`, where `B = K^-T K^-1`.
fn intrinsics_from_b(b: [f32; 6]) -> Result<CameraIntrinsics> {
    let (b11, b12, b22, b13, b23, b33) = (b[0], b[1], b[2], b[3], b[4], b[5]);
    let scale = b11 * b22;
    if !scale.is_finite() || scale <= 0.0 {
        return Err(CorrError::Degenerate(
            "the views do not determine a camera: the closed-form solution for the intrinsics came out non-physical, which is what a set of poses without tilt produces -- a target moved across the field but never turned leaves the focal length and the principal point trading against each other",
        ));
    }
    // `B` is singular exactly when `b12^2` reaches `b11 * b22`, i.e. when the two
    // focal lengths cannot be separated.  The test has to be *relative*: for a
    // real camera these entries are of order `1/f^4`, which is about `1e-13` for
    // a 1600 px focal length, so an absolute epsilon rejects every camera whose
    // focal lengths are equal -- which is most of them, and every camera that
    // was ever built with square pixels.
    if b12 * b12 / scale > 1.0 - 1e-6 {
        return Err(CorrError::Degenerate(
            "the intrinsic matrix is singular: the two focal lengths cannot be \
             separated (the target was never tilted about both axes)",
        ));
    }
    let denom = scale - b12 * b12;
    let cy = (b12 * b13 - b11 * b23) / denom;
    let lambda = b33 - (b13 * b13 + cy * (b12 * b13 - b11 * b23)) / b11;
    let fx2 = lambda / b11;
    let fy2 = lambda * b11 / denom;
    // A non-positive squared focal length has no real root, and a NaN would
    // otherwise sail through every later comparison and emerge as a calibration
    // that looks numerically fine and is meaningless.
    if !(lambda.is_finite()
        && lambda > 0.0
        && fx2.is_finite()
        && fx2 > 0.0
        && fy2.is_finite()
        && fy2 > 0.0)
    {
        return Err(CorrError::Degenerate(
            "the solved intrinsics are not physical (a non-positive squared \
             focal length)",
        ));
    }
    let fx = fx2.sqrt();
    let fy = fy2.sqrt();
    let fs = -b12 * fx * fx * fy / lambda;
    let cx = fs * cy / fy - b13 * fx * fx / lambda;
    Ok(CameraIntrinsics {
        fx,
        fy,
        fs,
        cx,
        cy,
        ..CameraIntrinsics::new()
    })
}

/// One view's pose, from its homography and the shared intrinsics.
///
/// # The sign of the homography
///
/// `H` is only defined up to scale, and the scale propagates into `lambda`, so
/// both `+H` and `-H` are algebraically valid.  They give *different* poses:
/// negating flips `r1`, `r2` and `t` together, which is a genuine second
/// solution of the same equations.  The physical constraint that separates them
/// is that the target must be in front of the camera, so a negative `tz` is
/// resolved by flipping -- and because `r3 = r1 x r2` is unaffected by flipping
/// both its inputs, the frame stays right-handed.
pub fn extrinsics_from_homography(
    h: &[f32; 9],
    intrinsics: &CameraIntrinsics,
) -> Result<CameraExtrinsics> {
    let k_inv = mat3_inverse(&crate::calibration::intrinsic_matrix(intrinsics))
        .ok_or(CorrError::Singular)?;

    let col = |c: usize| [h[c], h[3 + c], h[6 + c]];
    let a1 = mat_vec3(&k_inv, &col(0));
    let a2 = mat_vec3(&k_inv, &col(1));
    let a3 = mat_vec3(&k_inv, &col(2));

    let norm1 = (a1[0] * a1[0] + a1[1] * a1[1] + a1[2] * a1[2]).sqrt();
    if !norm1.is_finite() || norm1 <= f32::EPSILON {
        return Err(CorrError::Degenerate(
            "the homography's first column is annihilated by K, so it carries no pose",
        ));
    }
    let lambda = 1.0 / norm1;
    let mut r1 = [a1[0] * lambda, a1[1] * lambda, a1[2] * lambda];
    let mut r2 = [a2[0] * lambda, a2[1] * lambda, a2[2] * lambda];
    let mut t = [a3[0] * lambda, a3[1] * lambda, a3[2] * lambda];

    if t[2] < 0.0 {
        r1 = [-r1[0], -r1[1], -r1[2]];
        r2 = [-r2[0], -r2[1], -r2[2]];
        t = [-t[0], -t[1], -t[2]];
    }

    // r1 and r2 come out of a noisy homography, so they are neither unit nor
    // exactly orthogonal.  Rebuilding r3 as their cross product and then
    // re-deriving r2 from the other two is the cheapest way to land on a proper
    // rotation; the alternative, a polar decomposition, costs an SVD to buy a
    // correction that is second-order in the homography error.
    let r3 = cross3(&r1, &r2);
    let n1 = unit3(&r1).ok_or(CorrError::Degenerate(
        "the pose's first column is zero, so no rotation fits",
    ))?;
    let n3 = unit3(&r3).ok_or(CorrError::Degenerate(
        "the pose's first two columns are parallel, so no rotation fits",
    ))?;
    let n2 = cross3(&n3, &n1);
    let r = [
        n1[0], n2[0], n3[0], n1[1], n2[1], n3[1], n1[2], n2[2], n3[2],
    ];

    let rv = rotation_vector(&r);
    Ok(CameraExtrinsics {
        rx: rv[0],
        ry: rv[1],
        rz: rv[2],
        tx: t[0],
        ty: t[1],
        tz: t[2],
    })
}

/// The axis-angle vector of a row-major rotation matrix.
///
/// Uses the anti-symmetric part, which is well conditioned everywhere except
/// within about `1e-4` rad of a half turn -- there the sine dividing it
/// vanishes.  That case is caught and handled from `R + I`, whose columns are
/// proportional to the axis when the angle is exactly `pi`.
pub(crate) fn rotation_vector(r: &[f32; 9]) -> [f32; 3] {
    let trace = r[0] + r[4] + r[8];
    let cos = ((trace - 1.0) * 0.5).clamp(-1.0, 1.0);
    let theta = cos.acos();
    if theta < 1e-6 {
        return [0.0, 0.0, 0.0];
    }
    if (std::f32::consts::PI - theta).abs() < 1e-4 {
        // R + I = 2 * axis * axis^T, so its columns are all parallel to the
        // axis.  Take the longest one, which is the best conditioned.
        let cols = [
            [r[0] + 1.0, r[3], r[6]],
            [r[1], r[4] + 1.0, r[7]],
            [r[2], r[5], r[8] + 1.0],
        ];
        let mut best = cols[0];
        let mut best_norm = 0.0f32;
        for c in &cols {
            let n = c[0] * c[0] + c[1] * c[1] + c[2] * c[2];
            if n > best_norm {
                best_norm = n;
                best = *c;
            }
        }
        return match unit3(&best) {
            Some(a) => [a[0] * theta, a[1] * theta, a[2] * theta],
            None => [0.0, 0.0, 0.0],
        };
    }
    let s = 2.0 * theta.sin();
    [
        (r[7] - r[5]) / s * theta,
        (r[2] - r[6]) / s * theta,
        (r[3] - r[1]) / s * theta,
    ]
}

fn mat_vec3(m: &[f32; 9], v: &[f32; 3]) -> [f32; 3] {
    [
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
        m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
        m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
    ]
}

fn cross3(a: &[f32; 3], b: &[f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn unit3(v: &[f32; 3]) -> Option<[f32; 3]> {
    let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if !n.is_finite() || n <= f32::EPSILON {
        return None;
    }
    Some([v[0] / n, v[1] / n, v[2] / n])
}

/// The `f64` working copy of the intrinsics.
///
/// The refinement accumulates `J^T J`, whose entries are sums of products of
/// pixel-scale derivatives.  Doing that in `f32` would leave the small
/// eigenvalues -- the ones that decide the step for the parameters that are
/// hardest to pin down -- with almost no significant digits.  The public types
/// stay `f32`; the arithmetic does not.
#[derive(Debug, Clone, Copy, Default)]
struct Params {
    fx: f64,
    fy: f64,
    fs: f64,
    cx: f64,
    cy: f64,
    k1: f64,
    k2: f64,
    k3: f64,
    p1: f64,
    p2: f64,
}

impl Params {
    fn of(i: &CameraIntrinsics) -> Self {
        Params {
            fx: i.fx as f64,
            fy: i.fy as f64,
            fs: i.fs as f64,
            cx: i.cx as f64,
            cy: i.cy as f64,
            k1: i.k1 as f64,
            k2: i.k2 as f64,
            k3: i.k3 as f64,
            p1: i.p1 as f64,
            p2: i.p2 as f64,
        }
    }

    fn to_intrinsics(self) -> CameraIntrinsics {
        CameraIntrinsics {
            fx: self.fx as f32,
            fy: self.fy as f32,
            fs: self.fs as f32,
            cx: self.cx as f32,
            cy: self.cy as f32,
            k1: self.k1 as f32,
            k2: self.k2 as f32,
            k3: self.k3 as f32,
            p1: self.p1 as f32,
            p2: self.p2 as f32,
            ..CameraIntrinsics::new()
        }
    }
}

/// The `f64` working copy of one pose.
#[derive(Debug, Clone, Copy, Default)]
struct Pose {
    rx: f64,
    ry: f64,
    rz: f64,
    tx: f64,
    ty: f64,
    tz: f64,
}

impl Pose {
    fn of(e: &CameraExtrinsics) -> Self {
        Pose {
            rx: e.rx as f64,
            ry: e.ry as f64,
            rz: e.rz as f64,
            tx: e.tx as f64,
            ty: e.ty as f64,
            tz: e.tz as f64,
        }
    }

    fn to_extrinsics(self) -> CameraExtrinsics {
        CameraExtrinsics {
            rx: self.rx as f32,
            ry: self.ry as f32,
            rz: self.rz as f32,
            tx: self.tx as f32,
            ty: self.ty as f32,
            tz: self.tz as f32,
        }
    }

    /// Rodrigues, matching [`crate::calibration::Calibration::update_rotation_matrix`].
    fn rotation(self) -> [f64; 9] {
        rotation_matrix_f64([self.rx, self.ry, self.rz])
    }

    /// A world point to sensor pixels, through the whole model.
    fn project(self, c: &Params, x: f64, y: f64, z: f64) -> (f64, f64) {
        let r = self.rotation();
        self.project_with_rotation(c, &r, x, y, z)
    }

    /// The same, with the rotation matrix supplied rather than built from a
    /// vector.
    ///
    /// The stereo rig derives camera 2's rotation as `R_rel * R1`, which is a
    /// matrix.  Turning that into an axis-angle vector only for this to turn it
    /// back would be slower -- it happens once per point per residual evaluation
    /// -- and one more place for the two directions to disagree.
    fn project_with_rotation(self, c: &Params, r: &[f64; 9], x: f64, y: f64, z: f64) -> (f64, f64) {
        let xc = r[0] * x + r[1] * y + r[2] * z + self.tx;
        let yc = r[3] * x + r[4] * y + r[5] * z + self.ty;
        let zc = r[6] * x + r[7] * y + r[8] * z + self.tz;
        if zc.abs() < 1e-9 {
            // The point is on the image plane, so it has no projection.  A
            // refinement can genuinely reach this state from a bad linear
            // start, so it is a real case rather than a defensive one.  The
            // penalty is a large *finite* number on purpose: returning NaN
            // would make every comparison false, and the step would then be
            // accepted by accident instead of rejected.
            return (1e9, 1e9);
        }
        let (ix, iy) = (xc / zc, yc / zc);

        // The rational denominator is left at 1 because k4..k6 are not refined,
        // for the reason the module docs give.  The expression itself is shared
        // with `calibration::distort`, so the model fitted here is the model
        // applied there.
        let (dx, dy) = distort_f64([c.k1, c.k2, c.k3, 0.0, 0.0, 0.0, c.p1, c.p2], (ix, iy));

        (c.fx * dx + c.fs * dy + c.cx, c.fy * dy + c.cy)
    }
}

/// Project a world point into sensor pixels.
///
/// The same chain [`crate::calibration::Calibration`] uses, and deliberately
/// routed through the same distortion expression, so a model fitted here and a
/// model applied there cannot disagree about what the parameters mean.
pub fn project(intrinsics: &CameraIntrinsics, pose: &CameraExtrinsics, point: Point3D) -> Point2D {
    let (x, y) = Pose::of(pose).project(
        &Params::of(intrinsics),
        point.x as f64,
        point.y as f64,
        point.z as f64,
    );
    Point2D::new(x as f32, y as f32)
}

/// Project a world point through an explicit rotation matrix and translation,
/// entirely in `f64`.
///
/// [`project`] takes the pose as an axis-angle vector, which is what a caller
/// usually holds.  A refinement that works in rotation *matrices* -- the stereo
/// rig, whose second camera's rotation is `R_rel * R1` -- would otherwise build
/// a vector from a matrix and a matrix from that vector for every point.  Same
/// chain, same distortion expression, one conversion skipped.
///
/// # Why this is `f64` and returns `f64`
///
/// It exists for a refinement, and a refinement perturbs a parameter by
/// `1e-6 * (1 + |p|)`.  Narrowing anywhere along the way rounds that step away:
/// a distortion coefficient of `-0.12` moves the projection by about `1e-10` px,
/// and `f32` resolves a pixel coordinate of 400 only to `3e-5` px, so the
/// central difference comes back as exactly zero and the parameter looks
/// unobservable.  The composition is worse: the stereo rig builds camera 2's
/// pose as `R t1 + t`, where both terms are of order the working distance and
/// their sum is what the projection divides by, so a step of `5.6e-6` on `t_z`
/// disappears into the `6.1e-5` resolution of a sum near 693.
///
/// The residual has to be computed at the width the parameters are carried in.
pub(crate) fn project_f64(
    intrinsics: &CameraIntrinsics,
    rotation: &[f64; 9],
    translation: &[f64; 3],
    point: Point3D,
) -> (f64, f64) {
    let pose = Pose {
        rx: 0.0,
        ry: 0.0,
        rz: 0.0,
        tx: translation[0],
        ty: translation[1],
        tz: translation[2],
    };
    pose.project_with_rotation(
        &Params::of(intrinsics),
        rotation,
        point.x as f64,
        point.y as f64,
        point.z as f64,
    )
}

/// How the non-linear refinement behaves.
///
/// Defined in [`crate::refine`] and re-exported here, because it was
/// this module's public name for it before the stereo solver needed the
/// same knobs.
pub use crate::refine::{CalibOptions, RefineOptions};

/// How well a calibration explains the observations it came from.
///
/// This is the number that decides whether a calibration may be used.  A
/// calibration without one is a set of coefficients of unknown quality, and in
/// an industrial setting that is indistinguishable from a wrong one.
#[derive(Debug, Clone, PartialEq)]
pub struct CalibrationReport {
    /// Root-mean-square reprojection error, in pixels.
    ///
    /// The root mean square of the per-point *distance* `sqrt(dx^2 + dy^2)` --
    /// the definition OpenCV's `calibrateCamera` reports, and therefore what
    /// "the reprojection error is 0.3 px" means to an operator checking the
    /// number against a specification.
    ///
    /// # Why the definition is written out here
    ///
    /// It was once `sqrt(mean(dx^2 + dy^2) / 2)`, the RMS of the per-*coordinate*
    /// error, which is smaller by `sqrt(2)` and is not what any other
    /// calibration tool reports.  The change is recorded rather than made
    /// quietly because this number is stored in calibration files and read back
    /// against specifications.
    ///
    /// It is on the field rather than on the function that computes it because
    /// that function is private: a definition a reader cannot reach is a
    /// definition a reader has to take on trust.
    pub rms: f32,
    /// The same, per view, in the order the views were given.
    pub per_view_rms: Vec<f32>,
    /// The largest single-view RMS, which is the view most worth re-shooting.
    pub worst_view_rms: f32,
    /// Views whose reprojection error is far enough above the rest that the
    /// calibration should not be trusted for them.
    ///
    /// A RMS threshold alone is not enough: a rig whose best view is 0.4 px is
    /// not improved by dropping the view at 0.5, and one whose best view is
    /// 0.01 px should drop the view at 0.05. The test is therefore relative --
    /// three times the median -- and it is a *suggestion*: the solve has already
    /// down-weighted these views through the robust loss, and dropping them
    /// entirely is a decision for whoever can re-shoot them.
    ///
    /// Empty when there are fewer than three views, because a median of two
    /// numbers says nothing.
    pub suspect_views: Vec<usize>,
    /// Views solved.
    pub views: usize,
    /// Point correspondences used.
    pub points: usize,
}

/// A solved camera.
#[derive(Debug, Clone)]
pub struct Solution {
    pub intrinsics: CameraIntrinsics,
    pub poses: Vec<CameraExtrinsics>,
    pub report: CalibrationReport,
    /// How far each observation is from where the solution puts it: one list
    /// per view, in view order, one number per correspondence.
    ///
    /// [`CalibrationReport`] is these numbers summarised, and it is built from
    /// them rather than beside them -- a second loop computing the same
    /// distances is a second chance to disagree with the RMS printed next to
    /// them.  A caller that wants the *distribution* rather than its root mean
    /// square, which is what tells a systematic bend apart from a handful of
    /// bad points, needs the list; recomputing it outside would mean
    /// duplicating the projection chain, and the chain is the part that is
    /// easy to get subtly wrong.
    pub residuals: Vec<Vec<f32>>,
}

/// Solve one camera from its views: intrinsics, distortion, and a pose each.
///
/// The returned poses place the *target* in the camera's frame, i.e. a target
/// point `X` projects to `project(intrinsics, pose, X)`.
pub fn solve(views: &[View]) -> Result<Solution> {
    solve_with(views, RefineOptions::default(), CalibOptions::default())
}

/// [`solve`] with explicit refinement settings.
pub fn solve_with(views: &[View], options: RefineOptions, calib: CalibOptions) -> Result<Solution> {
    if views.len() < MIN_VIEWS {
        return Err(CorrError::InsufficientPoints {
            found: views.len(),
            required: MIN_VIEWS,
        });
    }

    let hs: Vec<[f32; 9]> = views.iter().map(homography).collect::<Result<_>>()?;
    let mut intrinsics = solve_intrinsics(&hs)?;
    // `cv::calibrateCamera` does not carry a skew: `initIntrinsicParams2D`
    // estimates one, and the solver then sets it to zero, because the parameter
    // vector it refines has no slot for it. Leaving the closed form's value in
    // place would be a model the refinement cannot move and the rig solve does
    // not share -- two cameras fitted with slightly different models, which
    // shows up as a baseline error of a few percent.
    intrinsics.fs = 0.0;
    // A pinned centre is written before the poses are derived from the
    // homographies, so the poses and the intrinsics describe the same camera.
    // Doing it after would leave every pose computed against a different
    // principal point, and the refinement would spend its first iterations
    // undoing that.
    if let Some((cx, cy)) = calib.principal_point {
        intrinsics.cx = cx;
        intrinsics.cy = cy;
    }
    let poses: Vec<CameraExtrinsics> = hs
        .iter()
        .map(|h| extrinsics_from_homography(h, &intrinsics))
        .collect::<Result<_>>()?;

    let (intrinsics, poses) = refine(views, intrinsics, poses, options, calib)?;
    // Measured once, and the report derived from the measurement, so the two
    // cannot be answers to slightly different questions.
    let residuals = all_residuals(views, &intrinsics, &poses)?;
    let report = summarise(&residuals);

    // A homography is the *exact* model of one planar view, so no multi-view
    // solution can be much worse than the per-view homographies were. When it
    // is, the refinement has not found a camera -- it has run off, and the
    // numbers it returns are coefficients of nothing. Returning them is worse
    // than failing: they look like a calibration, they get saved, and every
    // measurement after that is silently wrong.
    //
    // The usual cause is a set of poses that does not constrain the intrinsics:
    // a target translated across the field without being tilted leaves the
    // focal length and the principal point trading against each other, and the
    // fit is free to wander. Measured on a 14-view translation-only sweep: the
    // homographies fitted to 0.3 px and the solve returned 14.5 px with the
    // principal point outside the sensor.
    if report.rms > 1.0 {
        let mut homography: Vec<f32> = Vec::with_capacity(views.len());
        for (view, h) in views.iter().zip(&hs) {
            let mut acc = 0.0f64;
            for (object, observed) in view.object().iter().zip(view.image()) {
                let (x, y) = (object.x as f64, object.y as f64);
                let w = h[6] as f64 * x + h[7] as f64 * y + h[8] as f64;
                let px = (h[0] as f64 * x + h[1] as f64 * y + h[2] as f64) / w;
                let py = (h[3] as f64 * x + h[4] as f64 * y + h[5] as f64) / w;
                acc += (px - observed.x as f64).powi(2) + (py - observed.y as f64).powi(2);
            }
            homography.push((acc / view.len().max(1) as f64).sqrt() as f32);
        }
        // Against the **worst** view's homography, not the median. A single
        // blurred frame has a homography as bad as its points, so it cannot
        // make the solution look like a failure -- and it should not, because
        // the whole point of the per-view report is that one bad frame is
        // visible rather than fatal. What this rejects is a solution worse than
        // *every* view's own exact model, which no pose set can explain.
        let worst_homography = homography
            .iter()
            .copied()
            .fold(0.0f32, f32::max)
            .max(1e-3);
        if report.rms > 5.0 * worst_homography {
            return Err(CorrError::Degenerate(
                "the views do not constrain a camera: the solution reprojects far worse than each view's own homography, so the target was probably moved but not tilted",
            ));
        }
    }
    Ok(Solution {
        intrinsics,
        poses,
        report,
        residuals,
    })
}

/// Non-linear refinement of the intrinsics and every pose together.
///
/// Levenberg-Marquardt with Marquardt's scaling (`lambda * diag(J^T J)`), which
/// matters here because the parameters have wildly different units: a focal
/// length in the thousands against a distortion coefficient in the hundredths.
/// Without the per-parameter scaling, one damping value could not serve both.
pub fn refine(
    views: &[View],
    intrinsics: CameraIntrinsics,
    poses: Vec<CameraExtrinsics>,
    options: RefineOptions,
    calib: CalibOptions,
) -> Result<(CameraIntrinsics, Vec<CameraExtrinsics>)> {
    let n_views = views.len();
    if poses.len() != n_views {
        return Err(CorrError::Other(format!(
            "{} views but {} poses",
            n_views,
            poses.len()
        )));
    }

    let start = flatten(&Params::of(&intrinsics), &poses);
    // One intrinsics block, then a pose per view, which is never held: the mask
    // has to cover the whole vector, and a resize to the pose entries is the
    // statement "poses are free" made once, here.
    let mut fixed = calib.fixed(1);
    fixed.resize(start.len(), false);
    let fitted = refine_least_squares(start, |p| residuals_of(p, views), options, &fixed)?;
    let (params, poses) = split(&fitted, n_views);
    Ok((
        params.to_intrinsics(),
        poses.iter().map(|q| q.to_extrinsics()).collect(),
    ))
}

/// The distance, in pixels, between each observation and where the model puts
/// it.
///
/// One number per correspondence, in the order the view holds them, and the
/// distance rather than the two components: a reprojection error is quoted as a
/// single length, and a list of `dx`s and `dy`s is a list nobody can read a
/// threshold off.
pub fn residuals(view: &View, intrinsics: &CameraIntrinsics, pose: &CameraExtrinsics) -> Vec<f32> {
    view.object()
        .iter()
        .zip(view.image())
        .map(|(object, observed)| {
            let q = project(intrinsics, pose, *object);
            let dx = (q.x - observed.x) as f64;
            let dy = (q.y - observed.y) as f64;
            (dx * dx + dy * dy).sqrt() as f32
        })
        .collect()
}

/// Every view's residuals, in the order the views were given.
pub fn all_residuals(
    views: &[View],
    intrinsics: &CameraIntrinsics,
    poses: &[CameraExtrinsics],
) -> Result<Vec<Vec<f32>>> {
    if views.len() != poses.len() {
        return Err(CorrError::Other(format!(
            "{} views but {} poses",
            views.len(),
            poses.len()
        )));
    }
    Ok(views
        .iter()
        .zip(poses)
        .map(|(view, pose)| residuals(view, intrinsics, pose))
        .collect())
}

/// Summarise per-point residuals into the report a caller reads.
///
/// The definition of the number this produces, and why it is that definition,
/// is on [`CalibrationReport::rms`] -- on the public field rather than here,
/// because this function is private and the number is not.
/// Views whose reprojection error stands out from the rest.
///
/// Relative, not absolute: see [`CalibrationReport::suspect_views`] for why a
/// fixed pixel threshold answers the wrong question.
pub fn suspect_views(per_view_rms: &[f32]) -> Vec<usize> {
    let mut sorted: Vec<f32> = per_view_rms
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    if sorted.len() < 3 {
        return Vec::new();
    }
    sorted.sort_by(f32::total_cmp);
    let median = sorted[sorted.len() / 2];
    if !(median > 0.0) {
        return Vec::new();
    }
    per_view_rms
        .iter()
        .enumerate()
        .filter(|(_, v)| v.is_finite() && **v > 3.0 * median)
        .map(|(i, _)| i)
        .collect()
}

fn summarise(residuals: &[Vec<f32>]) -> CalibrationReport {
    let mut per_view = Vec::with_capacity(residuals.len());
    let mut total = 0.0f64;
    let mut count = 0usize;
    for points in residuals {
        let acc: f64 = points.iter().map(|r| (*r as f64) * (*r as f64)).sum();
        // A view with nothing in it contributes nothing rather than dividing by
        // zero.  `detect` never produces one -- it insists on the whole lattice
        // -- but a hand-built `View` can, and the `points` count in the report
        // is what says how little the zero means.
        per_view.push(if points.is_empty() {
            0.0
        } else {
            (acc / points.len() as f64).sqrt() as f32
        });
        total += acc;
        count += points.len();
    }
    CalibrationReport {
        rms: if count > 0 {
            (total / count as f64).sqrt() as f32
        } else {
            0.0
        },
        worst_view_rms: per_view.iter().copied().fold(0.0f32, f32::max),
        suspect_views: suspect_views(&per_view),
        per_view_rms: per_view,
        views: residuals.len(),
        points: count,
    }
}

/// Measure a calibration against the observations it came from.
///
/// Defined as [`all_residuals`] followed by the summary of it, so the number
/// this returns and the list a caller plots are the same measurement.
pub fn report(
    views: &[View],
    intrinsics: &CameraIntrinsics,
    poses: &[CameraExtrinsics],
) -> Result<CalibrationReport> {
    Ok(summarise(&all_residuals(views, intrinsics, poses)?))
}

/// One camera's refined intrinsics, in `cv::calibrateCamera`'s order.
///
/// `[fx, fy, cx, cy, k1, k2, p1, p2, k3]`. OpenCV's distortion order is
/// `k1 k2 p1 p2 [k3 [k4 k5 k6]]` -- not `k1 k2 k3 p1 p2` -- and the skew is not
/// in the list because `calibrateCamera` does not refine it.
/// Ten, not nine: the skew is the tenth.
///
/// OpenCV's `calibrateCamera` refines nine -- `fx fy cx cy k1 k2 p1 p2 k3` -- and
/// holds the skew at zero, because a modern sensor has none and a free skew
/// trades against the principal point. This solver keeps it free, and the reason
/// is not a preference: with it held, three of this crate's own tests lose a
/// tenth of their accuracy, which says the model this solver projects with and
/// the model the fixtures render with disagree by about that much. That
/// disagreement is the thing to fix; until it is, holding the skew would be
/// hiding it behind a parameter the data does not otherwise need.
///
/// The order is OpenCV's: `k1 k2 p1 p2 k3`, not `k1 k2 k3 p1 p2`. A vector in
/// the wrong order is a calibration whose `k3` is read as a tangential term.
const INTRINSICS: usize = 10;

fn flatten(c: &Params, poses: &[CameraExtrinsics]) -> Vec<f64> {
    let mut p = Vec::with_capacity(INTRINSICS + 6 * poses.len());
    p.extend_from_slice(&[c.fx, c.fy, c.cx, c.cy, c.k1, c.k2, c.p1, c.p2, c.k3, c.fs]);
    for e in poses {
        let q = Pose::of(e);
        p.extend_from_slice(&[q.rx, q.ry, q.rz, q.tx, q.ty, q.tz]);
    }
    p
}

fn split(p: &[f64], n_views: usize) -> (Params, Vec<Pose>) {
    let c = Params {
        fx: p[0],
        fy: p[1],
        cx: p[2],
        cy: p[3],
        k1: p[4],
        k2: p[5],
        p1: p[6],
        p2: p[7],
        k3: p[8],
        fs: p[9],
    };
    let poses = (0..n_views)
        .map(|v| {
            let o = INTRINSICS + v * 6;
            Pose {
                rx: p[o],
                ry: p[o + 1],
                rz: p[o + 2],
                tx: p[o + 3],
                ty: p[o + 4],
                tz: p[o + 5],
            }
        })
        .collect();
    (c, poses)
}

fn residuals_of(p: &[f64], views: &[View]) -> Vec<f64> {
    let (c, poses) = split(p, views.len());
    let mut r = Vec::with_capacity(2 * views.iter().map(View::len).sum::<usize>());
    for (view, pose) in views.iter().zip(&poses) {
        for (obj, obs) in view.object().iter().zip(view.image()) {
            let (x, y) = pose.project(&c, obj.x as f64, obj.y as f64, obj.z as f64);
            r.push(x - obs.x as f64);
            r.push(y - obs.y as f64);
        }
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calibration::Calibration;

    const ROWS: usize = 4;
    const COLS: usize = 5;
    /// Sized so the target fills most of the frame.
    ///
    /// This is not cosmetic.  Distortion is only observable over the radial
    /// range the target actually covers: a small target in the middle of the
    /// sensor samples `r^2` over a narrow band, and `k1` then trades off against
    /// the focal length -- both change the overall scale -- so the fit lands
    /// near the right magnitude with a third of the value missing.  A target
    /// that spans the frame is what makes the coefficient identifiable, which is
    /// also why the capture guidance tells an operator to fill the frame.
    const SPACING: f32 = 26.0;

    /// A camera with a plausible lens: 1600 px focal length, 640x512 sensor.
    fn camera() -> CameraIntrinsics {
        CameraIntrinsics {
            fx: 1600.0,
            fy: 1600.0,
            fs: 0.0,
            cx: 320.0,
            cy: 256.0,
            ..CameraIntrinsics::new()
        }
    }

    /// Poses that actually constrain the intrinsics.
    ///
    /// Every pose is tilted about *both* in-plane axes.  A fronto-parallel
    /// target gives homographies that are pure similarities, and Zhang's
    /// constraints then degenerate: `fx` and `fy` stop being separable.  Tilting
    /// one axis only is enough for the algebra but leaves the pair nearly
    /// collinear in the constraint space, so the solve is accurate on paper and
    /// useless on data.
    fn poses() -> Vec<CameraExtrinsics> {
        let spec = [
            (-0.30, 0.22, -0.15, -18.0, -12.0, 420.0),
            (0.28, -0.26, 0.10, 14.0, 16.0, 400.0),
            (-0.20, -0.30, 0.35, -8.0, 20.0, 460.0),
            (0.34, 0.18, -0.28, 20.0, -14.0, 380.0),
            (-0.36, 0.34, 0.20, -22.0, -18.0, 440.0),
            (0.18, 0.40, 0.44, 10.0, 24.0, 500.0),
        ];
        spec.iter()
            .map(|&(rx, ry, rz, tx, ty, tz)| CameraExtrinsics {
                rx,
                ry,
                rz,
                tx,
                ty,
                tz,
            })
            .collect()
    }

    fn synthetic(poses: &[CameraExtrinsics], k: &CameraIntrinsics) -> Vec<View> {
        let object = planar_grid(ROWS, COLS, SPACING);
        poses
            .iter()
            .map(|p| {
                let image = object.iter().map(|o| project(k, p, *o)).collect();
                View::new(object.clone(), image).unwrap()
            })
            .collect()
    }

    /// Deterministic noise on one view, so a failure is reproducible.
    fn jitter_view(view: &mut View, sigma: f32, seed: u32) {
        let mut s = seed;
        let mut next = || {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((s >> 8) as f32 / 8_388_608.0) - 1.0
        };
        for p in view.image.iter_mut() {
            p.x += next() * sigma;
            p.y += next() * sigma;
        }
    }

    fn jitter(views: &mut [View], sigma: f32, seed: u32) {
        for (i, v) in views.iter_mut().enumerate() {
            jitter_view(v, sigma, seed.wrapping_add(i as u32 * 7919));
        }
    }

    #[test]
    fn a_planar_grid_is_centred_on_the_origin() {
        let g = planar_grid(3, 4, 10.0);
        assert_eq!(g.len(), 12);
        let sx: f32 = g.iter().map(|p| p.x).sum();
        let sy: f32 = g.iter().map(|p| p.y).sum();
        assert!(sx.abs() < 1e-3, "x centroid {sx}");
        assert!(sy.abs() < 1e-3, "y centroid {sy}");
        assert!(g.iter().all(|p| p.z == 0.0));
    }

    #[test]
    fn a_view_needs_one_observation_per_point() {
        let o = planar_grid(2, 3, 5.0);
        assert!(View::new(o.clone(), vec![Point2D::new(0.0, 0.0)]).is_err());
    }

    #[test]
    fn four_points_are_the_minimum_and_fewer_are_refused() {
        let o = planar_grid(1, 3, 5.0);
        assert!(View::new(o.clone(), vec![Point2D::new(0.0, 0.0); 3]).is_err());
        assert!(View::new(o, vec![Point2D::new(0.0, 0.0); 3]).is_err());
    }

    #[test]
    fn the_homography_maps_the_target_back_onto_its_pixels() {
        let k = camera();
        let views = synthetic(&poses(), &k);
        for view in &views {
            let h = homography(view).unwrap();
            for (obj, obs) in view.object().iter().zip(view.image()) {
                let w = h[6] * obj.x + h[7] * obj.y + h[8];
                let u = (h[0] * obj.x + h[1] * obj.y + h[2]) / w;
                let v = (h[3] * obj.x + h[4] * obj.y + h[5]) / w;
                assert!(
                    (u - obs.x).abs() < 1e-2 && (v - obs.y).abs() < 1e-2,
                    "({}, {}) landed at ({u}, {v})",
                    obs.x,
                    obs.y
                );
            }
        }
    }

    #[test]
    fn collinear_target_points_are_refused_rather_than_guessed_at() {
        let object: Vec<Point3D> = (0..6)
            .map(|i| Point3D::new(i as f32 * 10.0, 0.0, 0.0))
            .collect();
        let image: Vec<Point2D> = (0..6)
            .map(|i| Point2D::new(100.0 + i as f32 * 20.0, 200.0))
            .collect();
        let view = View::new(object, image).unwrap();
        assert!(homography(&view).is_err());
    }

    #[test]
    fn two_views_cannot_determine_the_intrinsics() {
        let k = camera();
        let all = poses();
        let views = synthetic(&all[..2], &k);
        let hs: Vec<[f32; 9]> = views.iter().map(|v| homography(v).unwrap()).collect();
        assert!(solve_intrinsics(&hs).is_err());
        assert!(solve(&views).is_err());
    }

    #[test]
    fn the_linear_solve_recovers_the_intrinsics_it_was_given() {
        let k = camera();
        let views = synthetic(&poses(), &k);
        let hs: Vec<[f32; 9]> = views.iter().map(|v| homography(v).unwrap()).collect();
        let got = solve_intrinsics(&hs).unwrap();
        // Noiseless synthetic data, so the closed form should be near exact.
        assert!((got.fx - k.fx).abs() < 1.0, "fx {} vs {}", got.fx, k.fx);
        assert!((got.fy - k.fy).abs() < 1.0, "fy {} vs {}", got.fy, k.fy);
        assert!((got.cx - k.cx).abs() < 2.0, "cx {} vs {}", got.cx, k.cx);
        assert!((got.cy - k.cy).abs() < 2.0, "cy {} vs {}", got.cy, k.cy);
    }

    #[test]
    fn the_pose_comes_back_with_the_rotation_it_was_given() {
        let k = camera();
        let given = poses();
        let views = synthetic(&given, &k);
        for (view, want) in views.iter().zip(&given) {
            let h = homography(view).unwrap();
            let got = extrinsics_from_homography(&h, &k).unwrap();
            // Compare through the rotation matrix, because two axis-angle
            // vectors can describe the same rotation.
            let a = Pose::of(want).rotation();
            let b = Pose::of(&got).rotation();
            for i in 0..9 {
                assert!((a[i] - b[i]).abs() < 2e-3, "R[{i}] {} vs {}", a[i], b[i]);
            }
            assert!(
                (got.tz - want.tz).abs() < 2.0,
                "tz {} vs {}",
                got.tz,
                want.tz
            );
        }
    }

    #[test]
    fn the_target_always_lands_in_front_of_the_camera() {
        let k = camera();
        let views = synthetic(&poses(), &k);
        for view in &views {
            let h = homography(view).unwrap();
            let e = extrinsics_from_homography(&h, &k).unwrap();
            assert!(e.tz > 0.0, "tz {} is behind the camera", e.tz);
        }
    }

    /// The solver's forward model and the one the rest of the crate uses must
    /// agree, or a calibration fitted here would not describe what
    /// [`Calibration`] actually projects.
    #[test]
    fn the_projection_agrees_with_the_calibration_model() {
        let mut k = camera();
        k.k1 = -0.12;
        k.k2 = 0.03;
        k.p1 = 1.5e-3;
        k.p2 = -2.0e-3;
        for e in poses() {
            let c = Calibration::new(k, e).unwrap();
            for p in planar_grid(ROWS, COLS, SPACING) {
                let xc = c.rotation_matrix[0] * p.x
                    + c.rotation_matrix[1] * p.y
                    + c.rotation_matrix[2] * p.z
                    + c.translation_vector[0];
                let yc = c.rotation_matrix[3] * p.x
                    + c.rotation_matrix[4] * p.y
                    + c.rotation_matrix[5] * p.z
                    + c.translation_vector[1];
                let zc = c.rotation_matrix[6] * p.x
                    + c.rotation_matrix[7] * p.y
                    + c.rotation_matrix[8] * p.z
                    + c.translation_vector[2];
                let through_model = c.image_to_sensor(c.distort(Point2D::new(xc / zc, yc / zc)));
                let through_solver = project(&k, &e, p);
                assert!(
                    (through_model.x - through_solver.x).abs() < 1e-3
                        && (through_model.y - through_solver.y).abs() < 1e-3,
                    "({}, {}) vs ({}, {})",
                    through_model.x,
                    through_model.y,
                    through_solver.x,
                    through_solver.y
                );
            }
        }
    }

    #[test]
    fn a_noiseless_solve_reports_essentially_no_error() {
        let k = camera();
        let views = synthetic(&poses(), &k);
        let s = solve(&views).unwrap();
        assert!(s.report.rms < 0.05, "rms {}", s.report.rms);
        assert_eq!(s.report.views, views.len());
        assert_eq!(s.report.points, views.len() * ROWS * COLS);
    }

    #[test]
    fn the_refinement_improves_on_the_linear_estimate() {
        let truth = camera();
        let given = poses();
        let mut views = synthetic(&given, &truth);
        jitter(&mut views, 0.3, 20_260_920);

        let hs: Vec<[f32; 9]> = views.iter().map(|v| homography(v).unwrap()).collect();
        let linear = solve_intrinsics(&hs).unwrap();
        let linear_poses: Vec<CameraExtrinsics> = hs
            .iter()
            .map(|h| extrinsics_from_homography(h, &linear).unwrap())
            .collect();
        let before = report(&views, &linear, &linear_poses).unwrap();

        let s = solve(&views).unwrap();

        assert!(
            s.report.rms < before.rms,
            "refinement made it worse: {} -> {}",
            before.rms,
            s.report.rms
        );
        // With 0.3 px of uniform jitter on each axis the per-axis standard
        // deviation is about 0.17 px, so a correct fit lands near that.
        assert!(
            s.report.rms < 0.30,
            "rms {} is above the noise it was given",
            s.report.rms
        );
        assert!(
            (s.intrinsics.fx - truth.fx).abs() < (linear.fx - truth.fx).abs() + 1.0,
            "fx did not improve: linear {} -> refined {} (truth {})",
            linear.fx,
            s.intrinsics.fx,
            truth.fx
        );
    }

    #[test]
    fn distortion_is_recovered_when_the_data_contains_it() {
        let mut truth = camera();
        truth.k1 = -0.15;
        truth.k2 = 0.02;
        let given = poses();
        let mut views = synthetic(&given, &truth);
        jitter(&mut views, 0.05, 7);
        let s = solve(&views).unwrap();
        assert!(
            (s.intrinsics.k1 - truth.k1).abs() < 0.02,
            "k1 {} vs {}",
            s.intrinsics.k1,
            truth.k1
        );
    }

    #[test]
    fn a_bad_view_shows_up_in_the_per_view_report() {
        let truth = camera();
        let given = poses();
        let mut views = synthetic(&given, &truth);
        jitter(&mut views, 0.05, 11);
        // The corruption has to be something a pose *cannot* explain.
        //
        // A uniform shift of every point in one view looks like the obvious way
        // to fake a blurred frame, and it is wrong: a rigid translation of the
        // whole target is exactly what that view's pose is free to absorb, so
        // the refinement fits it perfectly and the view reports no error at all.
        // (An earlier version of this test did precisely that and passed the
        // corruption through as a real camera movement.)  Blur, defocus and
        // motion smear perturb corners *independently*, so that is what is
        // modelled here.
        jitter_view(&mut views[2], 4.0, 99);

        let s = solve(&views).unwrap();
        let worst = s
            .report
            .per_view_rms
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, _)| i)
            .unwrap();
        assert_eq!(worst, 2, "per-view rms {:?}", s.report.per_view_rms);
        assert!(s.report.worst_view_rms > s.report.rms);
    }

    #[test]
    fn a_single_view_cannot_be_solved_into_a_camera() {
        let k = camera();
        let views = synthetic(&poses()[..1], &k);
        assert!(solve(&views).is_err());
    }

    #[test]
    fn the_report_counts_every_observation() {
        let k = camera();
        let views = synthetic(&poses()[..4], &k);
        let poses = poses();
        let r = report(&views, &k, &poses[..4]).unwrap();
        assert_eq!(r.views, 4);
        assert_eq!(r.points, 4 * ROWS * COLS);
        assert_eq!(r.per_view_rms.len(), 4);
    }

    /// A pinned centre is held, and holding it is not a worse fit when it is
    /// right.
    ///
    /// The views are generated by a camera whose centre is the sensor centre, so
    /// the pin asserts the truth. If the pin were written *after* the poses were
    /// derived from the homographies -- the order that looks equivalent and is
    /// not -- every pose would be computed against a different principal point
    /// and the refinement would have to undo it, which shows up here as a
    /// residual instead of as a wrong number somewhere downstream.
    #[test]
    fn a_pinned_principal_point_is_held_and_costs_nothing() {
        let k = camera();
        let views = synthetic(&poses(), &k);
        let pin = (319.5f32, 255.5f32);
        let solved = solve_with(
            &views,
            RefineOptions::default(),
            CalibOptions {
                principal_point: Some(pin),
                ..Default::default()
            },
        )
        .expect("a solution");
        assert_eq!(solved.intrinsics.cx, pin.0, "cx moved off the pin");
        assert_eq!(solved.intrinsics.cy, pin.1, "cy moved off the pin");
        assert!(
            solved.report.rms < 0.05,
            "rms {} px with a pin that is exactly right",
            solved.report.rms
        );
    }

    /// Pinning the centre and leaving the distortion free is a different
    /// statement from holding the centre where the fit left it, and the two must
    /// not be confused: the free fit on this synthetic data starts at the sensor
    /// centre and may wander.
    #[test]
    fn a_pinned_centre_is_not_the_same_as_a_frozen_one() {
        let k = camera();
        let views = synthetic(&poses(), &k);
        let frozen = CalibOptions {
            fix_principal_point: true,
            ..Default::default()
        };
        let pinned = CalibOptions {
            principal_point: Some((0.0, 0.0)),
            ..Default::default()
        };
        let a = solve_with(&views, RefineOptions::default(), frozen).unwrap();
        let b = solve_with(&views, RefineOptions::default(), pinned).unwrap();
        assert_eq!(b.intrinsics.cx, 0.0);
        assert_eq!(b.intrinsics.cy, 0.0);
        // The frozen one holds whatever the closed form produced, which on this
        // data is near the truth; the point of the test is that it is *not* the
        // value the pin names.
        assert!(
            (a.intrinsics.cx - 0.0).abs() > 1.0,
            "a frozen centre landed at {} -- did the pin leak into it?",
            a.intrinsics.cx
        );
    }
}
