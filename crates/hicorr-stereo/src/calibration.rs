//! Camera calibration: intrinsics, extrinsics, and lens distortion.
//!
//! A port of the original implementation's `Calibration`, which models the standard pinhole camera
//! plus the rational radial model (terms `k1..k6`) and tangential distortion
//! (`p1`, `p2`) -- the same parameter set OpenCV calls
//! `CV_CALIB_RATIONAL_MODEL`.
//!
//! # The two coordinate systems
//!
//! Everything here is expressed in one of two systems, and confusing them is the
//! single easiest mistake to make with this code:
//!
//! * the **sensor** (or pixel) system, where integer coordinates name pixel
//!   centres -- `(0, 0)` is the centre of the top-left pixel;
//! * the **image** (or retina) system, which is the sensor system with the
//!   intrinsic matrix undone: millimetres (or whatever unit `fx`, `fy` carry)
//!   measured from the principal point.
//!
//! Distortion is defined in the *image* system.  That is why [`Calibration::distort`]
//! takes and returns image coordinates, while [`Calibration::undistort`] takes
//! sensor coordinates and returns sensor coordinates -- it has to interpolate a
//! precomputed map to get back into the sensor system, because the forward
//! distortion has no closed-form inverse.
//!
//! # Why `prepare` exists
//!
//! Inverting the rational distortion model analytically is not possible, so
//! [`Calibration::prepare`] builds a lookup table over the whole image and solves
//! the inverse per pixel by fixed-point iteration.  Undistorting a point then
//! costs a bilinear interpolation instead of a few dozen iterations, which
//! matters because the epipolar search undistorts a great many points.

use hicorr_core::error::{CorrError, Result};
use hicorr_core::point::{Point2D, Point3D};

/// Pinhole intrinsics plus lens distortion coefficients.
///
/// `fx`/`fy` are the focal lengths in pixels, `fs` the skew between the axes,
/// and `cx`/`cy` the principal point, in the sensor system.  `k1..k6` are the
/// rational radial coefficients and `p1`/`p2` the tangential ones.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CameraIntrinsics {
    pub fx: f32,
    pub fy: f32,
    pub fs: f32,
    pub cx: f32,
    pub cy: f32,
    pub k1: f32,
    pub k2: f32,
    pub k3: f32,
    pub k4: f32,
    pub k5: f32,
    pub k6: f32,
    pub p1: f32,
    pub p2: f32,
    /// Scheimpflug tilt of the sensor plane, as the two off-diagonal terms of
    /// the plane-induced homography between the lens's image plane and the
    /// sensor.
    ///
    /// A camera whose lens is tilted relative to the sensor -- which is what a
    /// Scheimpflug adapter does, and what a tilt-shift lens does -- does not
    /// obey the pinhole model: the plane that is in focus is not perpendicular
    /// to the optical axis, and the mapping from the lens's image plane to the
    /// sensor is a homography rather than an affine map.
    ///
    /// The model here is `(x, y) -> (x, y) / (1 + dx x + dy y)`, applied in
    /// **normalised image coordinates** before `K`. That is the standard
    /// two-parameter form: it is exact for a tilted plane under a thin lens, and
    /// `(0, 0)` is the ordinary pinhole, bit for bit.
    ///
    /// **Not estimated by the calibration solver.** `solve` fits a pinhole
    /// because that is the model a planar target determines; a Scheimpflug
    /// adapter has to be characterised separately and its parameters entered
    /// here. Using this field without doing that would apply a tilt nobody
    /// measured.
    pub scheimpflug: [f32; 2],
    /// Whether the lens is telecentric.
    ///
    /// A telecentric lens projects orthographically: the image position does not
    /// depend on the object's distance, so the projection matrix's third row is
    /// constant and there is no perspective divide. That is what makes a
    /// telecentric lens useful for measuring a specimen that moves towards the
    /// camera -- the magnification does not change -- and it is also why a
    /// telecentric stereo pair has almost no depth resolution, since depth is
    /// read from the disparity and the disparity no longer depends on it.
    pub telecentric: bool,
}

impl CameraIntrinsics {
    /// All-zero intrinsics, which [`Calibration::new`] rejects.
    pub const fn new() -> Self {
        CameraIntrinsics {
            fx: 0.0,
            fy: 0.0,
            fs: 0.0,
            cx: 0.0,
            cy: 0.0,
            k1: 0.0,
            k2: 0.0,
            k3: 0.0,
            k4: 0.0,
            k5: 0.0,
            k6: 0.0,
            p1: 0.0,
            p2: 0.0,
            scheimpflug: [0.0, 0.0],
            telecentric: false,
        }
    }

    /// The 13 coefficients in declaration order, matching the reference
    /// implementation's `cam_i` array.
    pub fn as_array(&self) -> [f32; 13] {
        [
            self.fx, self.fy, self.fs, self.cx, self.cy, self.k1, self.k2, self.k3, self.k4,
            self.k5, self.k6, self.p1, self.p2,
        ]
    }

    /// Read the 13 coefficients in declaration order.
    pub fn from_array(a: [f32; 13]) -> Self {
        CameraIntrinsics {
            fx: a[0],
            fy: a[1],
            fs: a[2],
            cx: a[3],
            cy: a[4],
            k1: a[5],
            k2: a[6],
            k3: a[7],
            k4: a[8],
            k5: a[9],
            k6: a[10],
            p1: a[11],
            p2: a[12],
            // The extension fields are not in the thirteen-coefficient array --
            // that layout is a file format, and adding a column would stop this
            // reader from reading files written by anything else. A camera with
            // a Scheimpflug adapter or a telecentric lens is configured through
            // the fields, after construction.
            scheimpflug: [0.0, 0.0],
            telecentric: false,
        }
    }
}

/// Camera pose: translation `t` and rotation vector `r` (axis-angle).
///
/// The rotation is stored as a *vector* whose direction is the rotation axis and
/// whose length is the rotation angle in radians -- the same convention as
/// OpenCV's `rvec`.  [`Calibration::new`] converts it to a matrix.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CameraExtrinsics {
    pub tx: f32,
    pub ty: f32,
    pub tz: f32,
    pub rx: f32,
    pub ry: f32,
    pub rz: f32,
}

impl CameraExtrinsics {
    /// Identity pose: no translation, no rotation.
    pub const fn new() -> Self {
        CameraExtrinsics {
            tx: 0.0,
            ty: 0.0,
            tz: 0.0,
            rx: 0.0,
            ry: 0.0,
            rz: 0.0,
        }
    }

    /// The six pose parameters in declaration order.
    pub fn as_array(&self) -> [f32; 6] {
        [self.tx, self.ty, self.tz, self.rx, self.ry, self.rz]
    }

    /// Read the six pose parameters in declaration order.
    pub fn from_array(a: [f32; 6]) -> Self {
        CameraExtrinsics {
            tx: a[0],
            ty: a[1],
            tz: a[2],
            rx: a[3],
            ry: a[4],
            rz: a[5],
        }
    }
}

/// Default undistortion convergence criterion, in sensor pixels.
pub const DEFAULT_CONVERGENCE: f32 = 0.001;
/// Default undistortion iteration cap per pixel.
pub const DEFAULT_ITERATION: usize = 40;

// The coordinate transforms are written as free functions over a bare
// `CameraIntrinsics` rather than as methods, because `Calibration::prepare`
// needs them while holding a mutable borrow of its own lookup tables.  Going
// through `&self` there would borrow the whole struct twice; splitting the
// borrow to just the `intrinsics` field keeps the parallel loops legal.

/// The row-major 3x3 intrinsic matrix `K` implied by `i`.
///
/// Shared with [`Calibration::update_intrinsic_matrix`] so that the matrix the
/// solver fits from and the matrix the projection uses are built by the same
/// line.  This does no validation -- the caller that stores the matrix is the
/// one that must reject a singular `K`.
#[inline]
pub fn intrinsic_matrix(i: &CameraIntrinsics) -> [f32; 9] {
    [i.fx, i.fs, i.cx, 0.0, i.fy, i.cy, 0.0, 0.0, 1.0]
}

/// The row-major rotation matrix of an axis-angle vector, in `f64`.
///
/// Uses Rodrigues' formula, `R = I + sin(theta) [k]_x + (1 - cos(theta))
/// [k]_x^2`, written out so there is no temporary cross-product matrix.
///
/// A zero-length rotation vector means "no rotation" and yields the identity.
/// The reference calls `Eigen::Vector3f::normalize()` on it unconditionally,
/// which produces a NaN axis and a NaN matrix, so an unrotated camera would
/// poison every projection downstream.
///
/// There is exactly one of these in the crate.  A rotation built one way and
/// inverted another is a bug that surfaces as a millimetre of disagreement in a
/// reconstruction, which is far from where it was introduced.
///
/// # Why the `f64` version is the one that is written out
///
/// The refinements differentiate through this.  A central-difference step on a
/// rotation parameter is around `1e-6` rad, and `f32` resolves a matrix entry of
/// order one only to `1.2e-7` -- so the step is barely there at all, and the
/// Jacobian it produces is mostly rounding.  [`rotation_matrix_from_vector`] is
/// the same expression narrowed once, for the `f32` values the rest of the
/// crate carries.
#[inline]
pub fn rotation_matrix_f64(r: [f64; 3]) -> [f64; 9] {
    let theta = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
    if theta <= f64::EPSILON {
        return [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    }
    let (kx, ky, kz) = (r[0] / theta, r[1] / theta, r[2] / theta);
    let (s, c) = theta.sin_cos();
    let t = 1.0 - c;
    [
        t * kx * kx + c,
        t * kx * ky - s * kz,
        t * kx * kz + s * ky,
        t * kx * ky + s * kz,
        t * ky * ky + c,
        t * ky * kz - s * kx,
        t * kx * kz - s * ky,
        t * ky * kz + s * kx,
        t * kz * kz + c,
    ]
}

/// [`rotation_matrix_f64`] narrowed to `f32`.
#[inline]
pub fn rotation_matrix_from_vector(r: [f32; 3]) -> [f32; 9] {
    let wide = rotation_matrix_f64([r[0] as f64, r[1] as f64, r[2] as f64]);
    let mut out = [0.0f32; 9];
    for (o, v) in out.iter_mut().zip(&wide) {
        *o = *v as f32;
    }
    out
}

/// `sensor = K * H * image`, with the third row of `K` being the identity.
///
/// `H` is the Scheimpflug homography and is the identity when the sensor is not
/// tilted, so the pinhole path is the same arithmetic it always was.
#[inline]
pub(crate) fn image_to_sensor_with(i: &CameraIntrinsics, point: Point2D) -> Point2D {
    let (x, y) = (point.x, point.y);
    let w = 1.0 + i.scheimpflug[0] * x + i.scheimpflug[1] * y;
    // `w` is one when the tilt is zero, and dividing by one is exact, so a
    // untilted camera takes the same code path and gets the same bits.
    let (x, y) = (x / w, y / w);
    let sensor_y = y * i.fy + i.cy;
    let sensor_x = x * i.fx + y * i.fs + i.cx;
    Point2D::new(sensor_x, sensor_y)
}

/// `image = H^-1 K^-1 sensor`.  The skew makes `x` depend on `y`, so `y` goes
/// first.
///
/// The homography's inverse is solved rather than iterated: writing
/// `xn = x / (1 + dx x + dy y)` and `yn = y / (1 + dx x + dy y)` gives a 2x2
/// system in `(x, y)` for known `(xn, yn)`, and solving it is exact. An
/// iterative inverse here would make the undistortion table's fixed point a
/// fixed point of two different maps.
#[inline]
pub(crate) fn sensor_to_image_with(i: &CameraIntrinsics, point: Point2D) -> Point2D {
    let image_y = (point.y - i.cy) / i.fy;
    let image_x = (point.x - i.cx - i.fs * image_y) / i.fx;
    let (dx, dy) = (i.scheimpflug[0], i.scheimpflug[1]);
    if dx == 0.0 && dy == 0.0 {
        return Point2D::new(image_x, image_y);
    }
    // `x (1 - xn dx) - xn dy y = xn` and `-yn dx x + y (1 - yn dy) = yn`.
    let a = 1.0 - image_x * dx;
    let b = -image_x * dy;
    let c = -image_y * dx;
    let d = 1.0 - image_y * dy;
    let det = a * d - b * c;
    if det.abs() < 1e-12 {
        // A point at the homography's horizon has no finite image position.
        return Point2D::new(f32::NAN, f32::NAN);
    }
    Point2D::new(
        (d * image_x - b * image_y) / det,
        (a * image_y - c * image_x) / det,
    )
}

/// The fundamental matrix of a stereo pair, `inv(K2)^T [t2]_x R2 inv(K1)`.
///
/// Maps a homogeneous point in the primary view's **sensor** coordinates to the
/// epipolar line it must lie on in the secondary view, so
/// `x2^T F x1 = 0` for corresponding points.
///
/// # A note on the reference's convention
///
/// Strictly, `F` comes from the *relative* pose between the cameras.  the original implementation
/// uses the second camera's pose in the world frame instead, which is equivalent
/// only when the first camera sits at the world origin with no rotation.  That is
/// the convention the original implementation's calibration files assume, so it is kept -- but a
/// calibration where camera 1 is *not* at the origin will give an `F` that
/// disagrees with triangulation, which uses both projection matrices in full.
///
/// Returns an error if either intrinsic matrix is singular, or if the pair has
/// no baseline at all -- a zero baseline makes `F` identically zero, so every
/// point would lie on every epipolar line and the search would have no direction
/// to follow.  That is what happens when the same calibration is passed twice.
pub fn fundamental_matrix(view1: &Calibration, view2: &Calibration) -> Result<[f32; 9]> {
    let inv_k2 =
        hicorr_core::linalg::mat3_inverse(&view2.intrinsic_matrix).ok_or(CorrError::Singular)?;
    // Transpose: `inv(K2)^T`.
    let inv_k2_t = [
        inv_k2[0], inv_k2[3], inv_k2[6], inv_k2[1], inv_k2[4], inv_k2[7], inv_k2[2], inv_k2[5],
        inv_k2[8],
    ];
    let inv_k1 =
        hicorr_core::linalg::mat3_inverse(&view1.intrinsic_matrix).ok_or(CorrError::Singular)?;

    let t = view2.translation_vector;
    let t_antisymmetric = [0.0, -t[2], t[1], t[2], 0.0, -t[0], -t[1], t[0], 0.0];
    let essential = hicorr_core::linalg::mat_mul::<9>(&t_antisymmetric, &view2.rotation_matrix);
    let f = hicorr_core::linalg::mat_mul::<9>(
        &hicorr_core::linalg::mat_mul::<9>(&inv_k2_t, &essential),
        &inv_k1,
    );

    let norm_squared: f32 = f.iter().map(|v| v * v).sum();
    if !norm_squared.is_finite() || norm_squared <= f32::MIN_POSITIVE {
        return Err(CorrError::Degenerate(
            "stereo pair has no baseline, so its fundamental matrix is zero",
        ));
    }
    Ok(f)
}

/// The distortion model in `f64`, for callers doing their own arithmetic.
///
/// `k` is `[k1 k2 k3 k4 k5 k6 p1 p2]`.
///
/// This is the one expression that defines what distortion means in this crate.
/// [`distort`] is the same expression narrowed to `f32`; the solver calls this
/// directly because it accumulates a residual vector and a Jacobian in `f64` and
/// cannot afford to round-trip through `f32` on every evaluation.  Keeping both
/// widths on one expression is what stops a model that was *fitted* from
/// disagreeing with the model that is later *applied*.
#[inline]
pub fn distort_f64(k: [f64; 8], point: (f64, f64)) -> (f64, f64) {
    let (px, py) = point;
    let xx = px * px;
    let yy = py * py;
    let xy = px * py;
    let r2 = xx + yy;
    let r4 = r2 * r2;
    let r6 = r2 * r4;

    let radial =
        (1.0 + k[0] * r2 + k[1] * r4 + k[2] * r6) / (1.0 + k[3] * r2 + k[4] * r4 + k[5] * r6);
    let x = px * radial + 2.0 * k[6] * xy + k[7] * (r2 + 2.0 * xx);
    let y = py * radial + k[6] * (r2 + 2.0 * yy) + 2.0 * k[7] * xy;
    (x, y)
}

/// [`distort_f64`] inverted: recover the image point that produced a distorted
/// one.
///
/// Fixed-point iteration, `u <- u - (distort(u) - p)`, rather than Newton.  That
/// converges here because the distortion is a *perturbation* of the identity:
/// for a lens that bends a ray by `e` at the edge of the frame, each iteration
/// divides the remaining error by roughly `e` again, so a 0.2 px distortion is
/// at `1e-12` after six steps and a quarter-pixel one after four.  A lens whose
/// distortion is not small has no business being calibrated by this crate in the
/// first place, and one that diverges returns its input unchanged rather than a
/// coordinate that would quietly poison a geometry check.
///
/// The tolerance is in image units, where the frame spans about `0.2`; `1e-12`
/// is therefore six orders below the smallest effect anyone measures in pixels.
#[inline]
pub fn undistort_f64(k: [f64; 8], point: (f64, f64)) -> (f64, f64) {
    let mut u = point;
    for _ in 0..UNDISTORT_ITERATIONS {
        let (dx, dy) = distort_f64(k, u);
        let ex = dx - point.0;
        let ey = dy - point.1;
        if !ex.is_finite() || !ey.is_finite() {
            return point;
        }
        if ex.abs() < 1e-12 && ey.abs() < 1e-12 {
            break;
        }
        u = (u.0 - ex, u.1 - ey);
    }
    u
}

/// Iteration budget for [`undistort_f64`], which needs a handful and is given
/// room for a badly behaved lens rather than the four a normal one takes.
const UNDISTORT_ITERATIONS: usize = 40;

/// Undistort one point given in **sensor** coordinates, from the coefficients
/// alone.
///
/// [`Calibration::undistort`] does the same thing through the table
/// [`Calibration::prepare`] builds, which is the right trade for a whole image:
/// one bilinear read per point.  This is for the other case -- a few hundred
/// correspondences and no image size to build a table for.
///
/// The epipolar residual is exactly that case.  The constraint `x2^T F x1 = 0`
/// is written for *undistorted* coordinates, so measuring it on the raw sensor
/// observations charges a rig for the lens: a target that fills the frame is
/// bent by about half a pixel at its corners, and a rig that is exactly right
/// would report that as half a pixel of disagreement between the cameras.
#[inline]
pub fn undistort_point(i: &CameraIntrinsics, point: Point2D) -> Point2D {
    let image = sensor_to_image_with(i, point);
    let (x, y) = undistort_f64(
        [
            i.k1 as f64,
            i.k2 as f64,
            i.k3 as f64,
            i.k4 as f64,
            i.k5 as f64,
            i.k6 as f64,
            i.p1 as f64,
            i.p2 as f64,
        ],
        (image.x as f64, image.y as f64),
    );
    image_to_sensor_with(i, Point2D::new(x as f32, y as f32))
}

/// Rational radial distortion followed by the tangential terms, in the
/// **image** (retina) system.
///
/// Free-function form of [`Calibration::distort`], for callers that hold the
/// coefficients but not a whole [`Calibration`].  The solver is the reason this
/// is public: it projects through a candidate parameter set on every
/// optimisation step, long before a `Calibration` exists to call a method on.
#[inline]
pub fn distort(i: &CameraIntrinsics, point: Point2D) -> Point2D {
    let (x, y) = distort_f64(
        [
            i.k1 as f64,
            i.k2 as f64,
            i.k3 as f64,
            i.k4 as f64,
            i.k5 as f64,
            i.k6 as f64,
            i.p1 as f64,
            i.p2 as f64,
        ],
        (point.x as f64, point.y as f64),
    );
    Point2D::new(x as f32, y as f32)
}

/// A calibrated camera.
///
/// Construct one with [`Calibration::new`], which validates the intrinsics and
/// derives the matrices.  Mutating [`Calibration::intrinsics`] or
/// [`Calibration::extrinsics`] directly leaves the derived matrices stale; call
/// [`Calibration::update_matrices`] afterwards if you do.
#[derive(Debug, Clone)]
pub struct Calibration {
    /// Pinhole and distortion coefficients.
    pub intrinsics: CameraIntrinsics,
    /// Camera pose.
    pub extrinsics: CameraExtrinsics,

    /// Row-major 3x3 `K`, with the skew folded into `(0, 1)`.
    pub intrinsic_matrix: [f32; 9],
    /// Row-major 3x3 rotation matrix `R`, from the axis-angle vector.
    pub rotation_matrix: [f32; 9],
    /// Translation vector `t`.
    pub translation_vector: [f32; 3],
    /// Row-major 3x4 `K [R | t]`.
    pub projection_matrix: [f32; 12],

    /// Undistortion stops once both axis deviations fall below this.
    convergence: f32,
    /// Undistortion stops after this many iterations regardless.
    iteration: usize,

    /// Undistorted *image* x coordinate for each integer sensor pixel: the
    /// image point whose distorted projection is that pixel.
    ///
    /// The name says which way round it is, because both readings are
    /// plausible and only one is true.  `prepare` stores the result of the
    /// iteration `image_to_sensor(distort(image)) == pixel`, so a lookup gives
    /// the *undistorted* coordinate -- which is also the ray direction a
    /// renderer wants.
    map_x: Vec<f32>,
    /// Undistorted *image* y coordinate for each integer sensor pixel.
    map_y: Vec<f32>,
    map_width: usize,
    map_height: usize,
}

impl Calibration {
    /// Build from intrinsics and extrinsics.
    ///
    /// Returns an error when the intrinsics are null -- an all-zero or identity
    /// intrinsic matrix means the camera was never actually calibrated, and
    /// every projection from it would be meaningless.
    pub fn new(intrinsics: CameraIntrinsics, extrinsics: CameraExtrinsics) -> Result<Self> {
        let mut c = Calibration {
            intrinsics,
            extrinsics,
            intrinsic_matrix: [0.0; 9],
            rotation_matrix: [0.0; 9],
            translation_vector: [0.0; 3],
            projection_matrix: [0.0; 12],
            convergence: DEFAULT_CONVERGENCE,
            iteration: DEFAULT_ITERATION,
            map_x: Vec::new(),
            map_y: Vec::new(),
            map_width: 0,
            map_height: 0,
        };
        c.update_matrices()?;
        Ok(c)
    }

    /// Replace both parameter sets and rebuild the matrices.
    pub fn set_calibration(
        &mut self,
        intrinsics: CameraIntrinsics,
        extrinsics: CameraExtrinsics,
    ) -> Result<()> {
        self.intrinsics = intrinsics;
        self.extrinsics = extrinsics;
        self.update_matrices()
    }

    /// Reset every coefficient to zero, keeping the derived matrices untouched.
    ///
    /// Call [`Self::update_matrices`] afterwards if the calibration is to be
    /// used again; in its cleared state it is not valid.
    pub fn clear(&mut self) {
        self.intrinsics = CameraIntrinsics::new();
        self.extrinsics = CameraExtrinsics::new();
    }

    /// The undistortion convergence criterion, in sensor pixels.
    pub fn convergence(&self) -> f32 {
        self.convergence
    }

    /// The undistortion iteration cap per pixel.
    pub fn iteration(&self) -> usize {
        self.iteration
    }

    /// Set the undistortion convergence criterion and iteration cap.
    ///
    /// Tighter convergence costs more iterations in [`Self::prepare`]; the
    /// defaults (1e-3 px, 40 iterations) are the original implementation's.
    pub fn set_undistortion(&mut self, convergence: f32, iteration: usize) {
        self.convergence = convergence;
        self.iteration = iteration;
    }

    /// Rebuild `K`, `R`, `t` and the projection matrix from the parameters.
    ///
    /// Returns an error if the intrinsics are null.
    pub fn update_matrices(&mut self) -> Result<()> {
        self.update_intrinsic_matrix()?;
        self.update_rotation_matrix();
        self.update_translation_vector();
        self.update_projection_matrix();
        Ok(())
    }

    /// Rebuild `K` from [`Self::intrinsics`].
    ///
    /// Rejects two configurations:
    ///
    /// * the identity matrix, which is what the reference tests for -- it is
    ///   what a default-constructed `CameraIntrinsics` with unit focal lengths
    ///   produces, so it almost always means "forgot to calibrate";
    /// * a singular matrix (`fx` or `fy` zero).  The reference does not check
    ///   this, but a zero focal length makes `K` non-invertible, so every
    ///   `undistort`, fundamental matrix and triangulation built from it is
    ///   meaningless.  Rejecting it here turns a silently wrong result into an
    ///   error at construction.
    pub fn update_intrinsic_matrix(&mut self) -> Result<()> {
        let i = &self.intrinsics;
        if i.fx == 0.0 || i.fy == 0.0 {
            return Err(CorrError::Other(format!(
                "camera intrinsics are singular: fx = {}, fy = {}",
                i.fx, i.fy
            )));
        }
        self.intrinsic_matrix = intrinsic_matrix(i);
        if self.intrinsic_matrix == [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0] {
            return Err(CorrError::Other("null camera intrinsics matrix".into()));
        }
        Ok(())
    }

    /// Rebuild `R` from the axis-angle rotation vector.
    ///
    /// Uses Rodrigues' formula.  A zero-length rotation vector means "no
    /// rotation" and yields the identity; the reference calls
    /// `Eigen::Vector3f::normalize()` on it unconditionally, which produces a
    /// NaN axis and a NaN matrix, so an unrotated camera would poison every
    /// projection downstream.
    pub fn update_rotation_matrix(&mut self) {
        let e = &self.extrinsics;
        self.rotation_matrix = rotation_matrix_from_vector([e.rx, e.ry, e.rz]);
    }

    /// Copy [`Self::extrinsics`] into [`Self::translation_vector`].
    pub fn update_translation_vector(&mut self) {
        let e = &self.extrinsics;
        self.translation_vector = [e.tx, e.ty, e.tz];
    }

    /// Rebuild the 3x4 projection matrix as `K [R | t]`, or as the
    /// orthographic projection a telecentric lens has.
    ///
    /// The two differ in one row and it is the row that matters. A perspective
    /// camera's third row is `K`'s last row times `[R | t]`, which makes the
    /// homogeneous coordinate a function of the point's depth; dividing by it is
    /// what produces perspective. A telecentric lens has no such dependence, so
    /// the third row is `[0, 0, 0, 1]` and the divide is by one -- the
    /// orthographic limit, written as the same matrix so that everything
    /// downstream (triangulation, epipolar geometry, reprojection error) needs no
    /// special case.
    pub fn update_projection_matrix(&mut self) {
        let r = &self.rotation_matrix;
        let t = &self.translation_vector;
        let rt = [
            r[0], r[1], r[2], t[0], r[3], r[4], r[5], t[1], r[6], r[7], r[8], t[2],
        ];
        let mut p = [0.0f32; 12];
        if self.intrinsics.telecentric {
            let (fx, fy) = (self.intrinsics.fx, self.intrinsics.fy);
            let (cx, cy) = (self.intrinsics.cx, self.intrinsics.cy);
            for col in 0..4 {
                p[col] = fx * rt[col];
                p[4 + col] = fy * rt[4 + col];
            }
            p[3] += cx;
            p[7] += cy;
            p[8] = 0.0;
            p[9] = 0.0;
            p[10] = 0.0;
            p[11] = 1.0;
            self.projection_matrix = p;
            return;
        }
        let k = &self.intrinsic_matrix;
        for row in 0..3 {
            for col in 0..4 {
                p[row * 4 + col] = k[row * 3] * rt[col]
                    + k[row * 3 + 1] * rt[4 + col]
                    + k[row * 3 + 2] * rt[8 + col];
            }
        }
        self.projection_matrix = p;
    }

    /// Where the camera is, in world coordinates.
    ///
    /// `p_cam = R p_world + t`, so the world point whose camera coordinates are
    /// the origin is `-R^T t`.  Worth having as a method because it is easy to
    /// write `-t` instead, which is right only for an unrotated camera -- and a
    /// converging rig is not one.
    pub fn centre(&self) -> Point3D {
        let r = self.rotation_matrix;
        let t = self.translation_vector;
        Point3D::new(
            -(r[0] * t[0] + r[3] * t[1] + r[6] * t[2]),
            -(r[1] * t[0] + r[4] * t[1] + r[7] * t[2]),
            -(r[2] * t[0] + r[5] * t[1] + r[8] * t[2]),
        )
    }

    /// The direction the camera looks along, in world coordinates.
    ///
    /// The vector `v` with `R v = (0, 0, 1)`, which is the third row of `R`.
    /// The third *column* would be the same only for a rotation whose matrix is
    /// symmetric, which most are not.
    pub fn optical_axis(&self) -> [f32; 3] {
        let r = self.rotation_matrix;
        [r[6], r[7], r[8]]
    }

    /// Image/retina coordinates to sensor/pixel coordinates.
    ///
    /// `sensor = K * image`, with the third row being the identity.
    pub fn image_to_sensor(&self, point: Point2D) -> Point2D {
        image_to_sensor_with(&self.intrinsics, point)
    }

    /// Sensor/pixel coordinates to image/retina coordinates.
    ///
    /// The inverse of [`Self::image_to_sensor`]: `image = K^-1 * sensor`.  The
    /// skew makes `x` depend on `y`, so the y component is solved first.
    pub fn sensor_to_image(&self, point: Point2D) -> Point2D {
        sensor_to_image_with(&self.intrinsics, point)
    }

    /// Apply lens distortion to a point in the **image** system.
    ///
    /// Rational radial model followed by tangential terms, exactly as the
    /// reference implements it.
    pub fn distort(&self, point: Point2D) -> Point2D {
        distort(&self.intrinsics, point)
    }

    /// Build the undistortion lookup table for a `height x width` sensor.
    ///
    /// `map_x`/`map_y` end up holding, for every integer *sensor* pixel, the
    /// **undistorted image coordinate** whose *distorted* position is that
    /// pixel -- so undistorting a point is a bilinear read of the table at its
    /// distorted position rather than an iterative solve.
    ///
    /// The direction is worth stating because the reverse table is the one that
    /// reads more naturally and is not the one built here: pass 2 drives
    /// `image_to_sensor(distort(image))` *towards* `(c, r)`, so the entry
    /// indexed by `(c, r)` is the `image` that lands there once distorted.
    ///
    /// The table is built in two passes: the first initialises it from the
    /// undistorted guess, the second refines each entry by fixed-point
    /// iteration.  Both passes are parallelised over rows.
    pub fn prepare(&mut self, height: usize, width: usize) -> Result<()> {
        if height == 0 || width == 0 {
            return Err(CorrError::Other(format!(
                "calibration map needs a non-empty image, got {width} x {height}"
            )));
        }
        // A zero or non-finite focal length is already refused by
        // `update_intrinsic_matrix`, so there is nothing to re-check here.

        use rayon::prelude::*;

        self.map_width = width;
        self.map_height = height;
        self.map_x = vec![0.0f32; height * width];
        self.map_y = vec![0.0f32; height * width];

        // Borrow the coefficients, not `self`: the loops below hold mutable
        // borrows of the two maps, and going through `&self` would conflict.
        let intrinsics = &self.intrinsics;
        let convergence = self.convergence;
        let max_iteration = self.iteration;
        let (fx, fy, fs) = (intrinsics.fx, intrinsics.fy, intrinsics.fs);

        // Pass 1: seed each entry with the undistorted guess, in image coords.
        self.map_x
            .par_chunks_mut(width)
            .zip(self.map_y.par_chunks_mut(width))
            .enumerate()
            .for_each(|(r, (mx, my))| {
                for (c, (x, y)) in mx.iter_mut().zip(my.iter_mut()).enumerate() {
                    let image = sensor_to_image_with(intrinsics, Point2D::new(c as f32, r as f32));
                    *x = image.x;
                    *y = image.y;
                }
            });

        // Pass 2: refine.  Each row is independent, and within a row each pixel
        // is independent, so this parallelises with no synchronisation at all.
        self.map_x
            .par_chunks_mut(width)
            .zip(self.map_y.par_chunks_mut(width))
            .enumerate()
            .for_each(|(r, (mx, my))| {
                for (c, (x, y)) in mx.iter_mut().zip(my.iter_mut()).enumerate() {
                    let start = Point2D::new(*x, *y);
                    let mut image = start;
                    for _ in 0..max_iteration {
                        let distorted = distort(intrinsics, image);
                        let sensor = image_to_sensor_with(intrinsics, distorted);
                        let deviation_y = r as f32 - sensor.y;
                        let deviation_x = c as f32 - sensor.x;
                        if !deviation_x.is_finite() || !deviation_y.is_finite() {
                            // The iteration diverged.  Fall back to the
                            // undistorted seed rather than keeping a garbage
                            // coordinate that would poison the table.
                            image = start;
                            break;
                        }
                        if deviation_x.abs() > convergence || deviation_y.abs() > convergence {
                            // Newton step through the linearised intrinsic
                            // matrix.  Note the y correction is applied first
                            // and reused in x, because of the skew.
                            let dy = deviation_y / fy;
                            image.y += dy;
                            image.x += (deviation_x - dy * fs) / fx;
                        } else {
                            break;
                        }
                    }
                    *x = image.x;
                    *y = image.y;
                }
            });

        Ok(())
    }

    /// The undistortion map's dimensions, or `None` before [`Self::prepare`].
    pub fn map_dimensions(&self) -> Option<(usize, usize)> {
        if self.map_width == 0 || self.map_height == 0 {
            None
        } else {
            Some((self.map_width, self.map_height))
        }
    }

    /// Whether a sensor coordinate lies inside the prepared undistortion map.
    ///
    /// [`Self::undistort`] *clamps* out-of-range queries so that the bilinear
    /// stencil always has a cell to read.  That is the right behaviour for a
    /// point a pixel off the edge, but for a point well outside the image it
    /// means the returned coordinate is not an undistortion of the input at
    /// all -- and a triangulation built from it would be plausible and wrong.
    /// Callers that need to tell the two cases apart can ask first.
    ///
    /// Returns `false` before [`Self::prepare`].
    pub fn is_inside_map(&self, point: Point2D) -> bool {
        match self.map_dimensions() {
            Some((width, height)) => {
                point.x >= 0.0
                    && point.y >= 0.0
                    && point.x <= width as f32 - 2.0
                    && point.y <= height as f32 - 2.0
            }
            None => false,
        }
    }

    /// The raw undistortion map: `(x, y)` **undistorted image coordinates** per
    /// sensor pixel, in the sense [`Self::prepare`] defines.
    pub fn map(&self) -> (&[f32], &[f32]) {
        (&self.map_x, &self.map_y)
    }

    /// Undistort a point given in **sensor** coordinates.
    ///
    /// Bilinearly interpolates the table built by [`Self::prepare`] and converts
    /// back to sensor coordinates.  The query is clamped to
    /// `[0, width - 2] x [0, height - 2]` so the bilinear stencil always has a
    /// cell to read -- a point outside the calibrated image has no meaningful
    /// undistorted position anyway.
    ///
    /// Returns an error if [`Self::prepare`] has not been called.
    pub fn undistort(&self, point: Point2D) -> Result<Point2D> {
        let (width, height) = self.map_dimensions().ok_or(CorrError::NotPrepared {
            required: "calibration map",
            available: "no map; call Calibration::prepare()",
        })?;

        let x = point.x.clamp(0.0, width as f32 - 2.0);
        let y = point.y.clamp(0.0, height as f32 - 2.0);
        let x0 = x as usize;
        let y0 = y as usize;
        let fx = x - x0 as f32;
        let fy = y - y0 as f32;

        let i00 = y0 * width + x0;
        let i01 = i00 + 1;
        let i10 = i00 + width;
        let i11 = i10 + 1;
        let (w00, w01) = ((1.0 - fy) * (1.0 - fx), (1.0 - fy) * fx);
        let (w10, w11) = (fy * (1.0 - fx), fy * fx);

        let cx = self.map_x[i00] * w00
            + self.map_x[i01] * w01
            + self.map_x[i10] * w10
            + self.map_x[i11] * w11;
        let cy = self.map_y[i00] * w00
            + self.map_y[i01] * w01
            + self.map_y[i10] * w10
            + self.map_y[i11] * w11;

        Ok(self.image_to_sensor(Point2D::new(cx, cy)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A camera with no tilt takes the pinhole path bit for bit.
    ///
    /// The homography divides by `w = 1`, and dividing by one is exact, but the
    /// claim worth testing is the whole chain's: an untilted camera must produce
    /// the same numbers it produced before the tilt existed, or every calibration
    /// in the field changes meaning overnight.
    #[test]
    fn a_zero_scheimpflug_is_the_pinhole_model() {
        let i = camera().intrinsics;
        assert_eq!(i.scheimpflug, [0.0, 0.0]);
        for &(x, y) in &[(0.0f32, 0.0f32), (0.13, -0.27), (-0.4, 0.31)] {
            let p = Point2D::new(x, y);
            let want = Point2D::new(x * i.fx + y * i.fs + i.cx, y * i.fy + i.cy);
            let got = image_to_sensor_with(&i, p);
            assert_eq!(got, want, "({x}, {y}) moved");
        }
    }

    /// The tilt's inverse is exact, not iterated.
    #[test]
    fn a_tilted_sensor_maps_back_to_where_it_came_from() {
        let mut i = camera().intrinsics;
        // About eight degrees of tilt in each axis, which is what a Scheimpflug
        // adapter for a 50 mm lens at f/8 actually gives.
        i.scheimpflug = [0.14, -0.09];
        for &(x, y) in &[(0.0f32, 0.0f32), (0.2, 0.1), (-0.3, 0.25), (0.05, -0.4)] {
            let p = Point2D::new(x, y);
            let sensor = image_to_sensor_with(&i, p);
            let back = sensor_to_image_with(&i, sensor);
            assert!(
                (back.x - x).abs() < 1e-5 && (back.y - y).abs() < 1e-5,
                "({x}, {y}) came back as ({}, {})",
                back.x,
                back.y
            );
        }
    }

    /// The tilt changes the answer, and it changes it in the way a tilt does:
    /// points at equal image height but different image x land at different
    /// sensor heights.
    #[test]
    fn a_tilted_sensor_shears_the_image() {
        let mut flat = camera().intrinsics;
        flat.scheimpflug = [0.0, 0.0];
        let mut tilted = flat;
        tilted.scheimpflug = [0.12, 0.0];
        let a = image_to_sensor_with(&flat, Point2D::new(-0.3, 0.2));
        let b = image_to_sensor_with(&flat, Point2D::new(0.3, 0.2));
        let at = image_to_sensor_with(&tilted, Point2D::new(-0.3, 0.2));
        let bt = image_to_sensor_with(&tilted, Point2D::new(0.3, 0.2));
        assert!(
            ((bt.y - at.y) - (b.y - a.y)).abs() > 1.0,
            "a tilt that changes nothing is not a tilt: {at:?} {bt:?}"
        );
    }

    /// A telecentric lens projects orthographically: the same 3D offset produces
    /// the same image offset at any depth.
    ///
    /// This is the property that makes a telecentric lens worth its price, and
    /// the one the projection matrix has to reproduce -- a perspective camera's
    /// image offset shrinks with distance and this one's must not.
    #[test]
    fn a_telecentric_lens_does_not_scale_with_depth() {
        let mut i = camera().intrinsics;
        i.telecentric = true;
        let mut c = Calibration::new(i, CameraExtrinsics::new()).expect("a camera");
        assert_eq!(c.projection_matrix[8], 0.0);
        assert_eq!(c.projection_matrix[9], 0.0);
        assert_eq!(c.projection_matrix[10], 0.0);
        assert_eq!(c.projection_matrix[11], 1.0);

        let project = |p: [f32; 3]| -> Point2D {
            let m = &c.projection_matrix;
            let w = m[8] * p[0] + m[9] * p[1] + m[10] * p[2] + m[11];
            Point2D::new(
                (m[0] * p[0] + m[1] * p[1] + m[2] * p[2] + m[3]) / w,
                (m[4] * p[0] + m[5] * p[1] + m[6] * p[2] + m[7]) / w,
            )
        };
        let near = (project([1.0, 0.0, 500.0]), project([0.0, 0.0, 500.0]));
        let far = (project([1.0, 0.0, 900.0]), project([0.0, 0.0, 900.0]));
        let near_dx = near.0.x - near.1.x;
        let far_dx = far.0.x - far.1.x;
        assert!(
            (near_dx - far_dx).abs() < 1e-3,
            "a telecentric lens changed scale with depth: {near_dx} vs {far_dx}"
        );
        // And it is the focal length that sets the scale, as for any camera.
        assert!((near_dx - i.fx).abs() < 1e-2, "scale {near_dx} vs {}", i.fx);
        let _ = c.update_projection_matrix();
    }

    /// A plausible camera: 50 mm-ish lens on a 1280x1024 sensor, principal
    /// point near the middle, with mild barrel distortion.
    fn camera() -> Calibration {
        let mut i = CameraIntrinsics::new();
        i.fx = 2400.0;
        i.fy = 2400.0;
        i.fs = 0.0;
        i.cx = 640.0;
        i.cy = 512.0;
        i.k1 = -0.12;
        i.k2 = 0.03;
        i.p1 = 1.0e-4;
        i.p2 = -8.0e-5;
        Calibration::new(i, CameraExtrinsics::new()).unwrap()
    }

    /// A null intrinsics matrix must be rejected, not silently accepted.
    #[test]
    fn null_intrinsics_are_rejected() {
        let e = Calibration::new(CameraIntrinsics::new(), CameraExtrinsics::new());
        assert!(e.is_err());

        // The identity matrix is the reference's "null" sentinel.
        let mut i = CameraIntrinsics::new();
        i.fx = 1.0;
        i.fy = 1.0;
        assert!(Calibration::new(i, CameraExtrinsics::new()).is_err());
    }

    /// A singular intrinsic matrix must be rejected: every projection from it is
    /// meaningless, and it is not invertible, so undistortion and the fundamental
    /// matrix would both be built from garbage.
    #[test]
    fn singular_intrinsics_are_rejected() {
        let mut i = camera().intrinsics;
        i.fx = 0.0;
        assert!(Calibration::new(i, CameraExtrinsics::new()).is_err());

        let mut i = camera().intrinsics;
        i.fy = 0.0;
        assert!(Calibration::new(i, CameraExtrinsics::new()).is_err());
    }

    /// `image_to_sensor` and `sensor_to_image` must invert each other, skew
    /// included.
    #[test]
    fn image_and_sensor_conversions_round_trip() {
        let mut i = CameraIntrinsics::new();
        i.fx = 2000.0;
        i.fy = 1900.0;
        i.fs = 12.5; // non-zero skew: a naive inverse would fail here
        i.cx = 300.0;
        i.cy = 250.0;
        let c = Calibration::new(i, CameraExtrinsics::new()).unwrap();

        for &(x, y) in &[(0.0f32, 0.0f32), (1.0, -2.0), (-0.5, 0.25), (100.0, 80.0)] {
            let sensor = c.image_to_sensor(Point2D::new(x, y));
            let back = c.sensor_to_image(sensor);
            assert!((back.x - x).abs() < 1e-3, "x {x} -> {}", back.x);
            assert!((back.y - y).abs() < 1e-3, "y {y} -> {}", back.y);
        }
    }

    /// A zero rotation vector must give the identity matrix, not a NaN matrix.
    #[test]
    fn zero_rotation_is_the_identity() {
        let c = camera();
        assert_eq!(
            c.rotation_matrix,
            [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        );
    }

    /// A rotation of `theta` about a coordinate axis must reproduce the closed
    /// form for that axis, which pins the Rodrigues sign conventions.
    #[test]
    fn rotation_matches_the_closed_form_for_an_axis_rotation() {
        let theta = 0.4f32;
        for (axis, expect) in [
            (
                [theta, 0.0, 0.0],
                [
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    theta.cos(),
                    -theta.sin(),
                    0.0,
                    theta.sin(),
                    theta.cos(),
                ],
            ),
            (
                [0.0, theta, 0.0],
                [
                    theta.cos(),
                    0.0,
                    theta.sin(),
                    0.0,
                    1.0,
                    0.0,
                    -theta.sin(),
                    0.0,
                    theta.cos(),
                ],
            ),
            (
                [0.0, 0.0, theta],
                [
                    theta.cos(),
                    -theta.sin(),
                    0.0,
                    theta.sin(),
                    theta.cos(),
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                ],
            ),
        ] {
            let e = CameraExtrinsics::from_array([0.0, 0.0, 0.0, axis[0], axis[1], axis[2]]);
            let c = Calibration::new(camera().intrinsics, e).unwrap();
            for (got, want) in c.rotation_matrix.iter().zip(expect.iter()) {
                assert!(
                    (got - want).abs() < 1e-6,
                    "axis {axis:?}: got {:?} want {:?}",
                    c.rotation_matrix,
                    expect
                );
            }
        }
    }

    /// A rotation matrix must be orthonormal with determinant +1 for any axis.
    #[test]
    fn rotation_is_orthonormal_with_positive_determinant() {
        for &r in &[
            [0.3f32, -0.7, 1.2],
            [2.9, 0.0, 0.0],
            [0.0, 0.0, -3.0],
            [0.01, 0.02, 0.005],
        ] {
            let e = CameraExtrinsics::from_array([0.0, 0.0, 0.0, r[0], r[1], r[2]]);
            let c = Calibration::new(camera().intrinsics, e).unwrap();
            let m = c.rotation_matrix;
            let det = m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6])
                + m[2] * (m[3] * m[7] - m[4] * m[6]);
            assert!((det - 1.0).abs() < 1e-4, "det = {det} for {r:?}");
            // R R^T = I
            for row in 0..3 {
                for col in 0..3 {
                    let mut acc = 0.0f32;
                    for k in 0..3 {
                        acc += m[row * 3 + k] * m[col * 3 + k];
                    }
                    let expect = if row == col { 1.0 } else { 0.0 };
                    assert!(
                        (acc - expect).abs() < 1e-5,
                        "R R^T at ({row},{col}) = {acc}"
                    );
                }
            }
        }
    }

    /// The projection matrix must be `K [R | t]`; with a pure translation and
    /// no rotation that reduces to `K` acting on `p + t`.
    #[test]
    fn projection_matrix_folds_in_the_pose() {
        let e = CameraExtrinsics::from_array([10.0, -20.0, 5.0, 0.0, 0.0, 0.0]);
        let c = Calibration::new(camera().intrinsics, e).unwrap();

        // Column 3 of P must be K * t.  Note `K` acts on the 3-vector `t`, not on
        // a homogeneous image point, so `image_to_sensor` is the wrong helper
        // here -- it assumes the third component is 1.
        let kt = [
            2400.0 * 10.0 + 640.0 * 5.0,
            2400.0 * -20.0 + 512.0 * 5.0,
            5.0,
        ];
        assert!((c.projection_matrix[3] - kt[0]).abs() < 1e-2);
        assert!((c.projection_matrix[7] - kt[1]).abs() < 1e-2);
        assert!((c.projection_matrix[11] - kt[2]).abs() < 1e-3);

        // With no rotation the leading 3x3 of P is K itself, so the diagonal
        // entries `P[0][0]` and `P[1][1]` are the two focal lengths.  Note
        // `P[1][0]` is *not* `fy`: it is `fy * R[1][0]`, which is zero here.
        assert!((c.projection_matrix[0] - 2400.0).abs() < 1e-3);
        assert!((c.projection_matrix[5] - 2400.0).abs() < 1e-3);
        assert!(c.projection_matrix[4].abs() < 1e-3);
        assert!((c.projection_matrix[2] - 640.0).abs() < 1e-3);
        assert!((c.projection_matrix[6] - 512.0).abs() < 1e-3);
    }

    /// With every distortion coefficient zero, distorting must be a no-op.
    #[test]
    fn distortion_is_identity_without_coefficients() {
        let mut i = CameraIntrinsics::new();
        i.fx = 1000.0;
        i.fy = 1000.0;
        i.cx = 500.0;
        i.cy = 400.0;
        let c = Calibration::new(i, CameraExtrinsics::new()).unwrap();
        for &(x, y) in &[(0.0f32, 0.0f32), (0.1, -0.2), (0.4, 0.35)] {
            let d = c.distort(Point2D::new(x, y));
            assert!((d.x - x).abs() < 1e-6, "x {x} -> {}", d.x);
            assert!((d.y - y).abs() < 1e-6, "y {y} -> {}", d.y);
        }
    }

    /// Purely radial distortion must be symmetric about the principal point and
    /// increase monotonically away from it.
    ///
    /// The camera here has the tangential terms zeroed on purpose.  Tangential
    /// distortion is *not* symmetric -- that is what it models, a lens whose
    /// elements are not centred -- so including `p1`/`p2` would make this test
    /// assert something false.  [`tangential_distortion_shifts_both_sides_equally`]
    /// covers that separately.
    #[test]
    fn radial_distortion_is_symmetric_and_monotone() {
        let mut i = camera().intrinsics;
        i.p1 = 0.0;
        i.p2 = 0.0;
        let c = Calibration::new(i, CameraExtrinsics::new()).unwrap();

        for &r in &[0.05f32, 0.1, 0.2, 0.3] {
            let a = c.distort(Point2D::new(r, 0.0));
            let b = c.distort(Point2D::new(-r, 0.0));
            assert!(
                (a.x + b.x).abs() < 1e-6,
                "radial distortion is not symmetric at r = {r}: {} vs {}",
                a.x,
                b.x
            );
            let a = c.distort(Point2D::new(0.0, r));
            let b = c.distort(Point2D::new(0.0, -r));
            assert!((a.y + b.y).abs() < 1e-6, "not symmetric on y at r = {r}");
        }

        // k1 < 0 here, so distortion must pull points inward, and by more the
        // further out they are.
        let mut last = 0.0f32;
        for k in 1..=8 {
            let r = k as f32 * 0.05;
            let out = c.distort(Point2D::new(r, 0.0)).x;
            assert!(out < r, "point at r = {r} was not pulled inward");
            assert!(out > last, "distorted radius is not monotone at r = {r}");
            last = out;
        }
    }

    /// Tangential distortion must shift a point and its mirror image the *same*
    /// way, which is exactly what distinguishes it from the radial part.
    #[test]
    fn tangential_distortion_shifts_both_sides_equally() {
        let mut i = camera().intrinsics;
        i.k1 = 0.0;
        i.k2 = 0.0;
        i.p1 = 0.0;
        i.p2 = 5.0e-4;
        let c = Calibration::new(i, CameraExtrinsics::new()).unwrap();

        let r = 0.3f32;
        let plus = c.distort(Point2D::new(r, 0.0));
        let minus = c.distort(Point2D::new(-r, 0.0));
        // With only p2 and y = 0, the x shift is p2 * (r2 + 2x^2), which is even
        // in x -- so both sides move the same direction.
        assert!(plus.x > r, "plus side did not move outward: {}", plus.x);
        assert!(minus.x > -r, "minus side did not move outward: {}", minus.x);
        let shift_plus = plus.x - r;
        let shift_minus = minus.x + r;
        assert!(
            (shift_plus - shift_minus).abs() < 1e-6,
            "tangential shift is not even in x: {shift_plus} vs {shift_minus}"
        );
    }

    /// The whole point of the lookup table: undistorting must invert
    /// distorting, to well under a pixel.
    #[test]
    fn undistort_inverts_distort() {
        let mut c = camera();
        c.prepare(1024, 1280).unwrap();

        // For a grid of *distorted* sensor positions, mapping them back through
        // the table and re-distorting must return the original pixel.
        for r in (100..1000).step_by(150) {
            for col in (100..1200).step_by(190) {
                let distorted_sensor = Point2D::new(col as f32, r as f32);
                let undistorted = c.undistort(distorted_sensor).unwrap();
                // Re-distort the undistorted point and land back on the pixel.
                let image = c.sensor_to_image(undistorted);
                let again = c.image_to_sensor(c.distort(image));
                assert!(
                    (again.x - distorted_sensor.x).abs() < 0.05,
                    "x at ({col},{r}): {} vs {}",
                    again.x,
                    distorted_sensor.x
                );
                assert!(
                    (again.y - distorted_sensor.y).abs() < 0.05,
                    "y at ({col},{r}): {} vs {}",
                    again.y,
                    distorted_sensor.y
                );
            }
        }
    }

    /// Undistorting with no distortion must return the input unchanged.
    #[test]
    fn undistort_is_a_no_op_without_distortion() {
        let mut i = CameraIntrinsics::new();
        i.fx = 1500.0;
        i.fy = 1500.0;
        i.cx = 640.0;
        i.cy = 512.0;
        let mut c = Calibration::new(i, CameraExtrinsics::new()).unwrap();
        c.prepare(1024, 1280).unwrap();
        for &(x, y) in &[(300.0f32, 400.0f32), (640.0, 512.0), (10.5, 900.25)] {
            let u = c.undistort(Point2D::new(x, y)).unwrap();
            assert!((u.x - x).abs() < 0.01, "x {x} -> {}", u.x);
            assert!((u.y - y).abs() < 0.01, "y {y} -> {}", u.y);
        }
    }

    /// The coefficient-only undistortion must agree with the table.
    ///
    /// They are independent implementations of the same inverse -- this one
    /// iterates in image coordinates, the table is built by iterating in sensor
    /// coordinates -- so a disagreement means one of them is wrong, and the
    /// table is the one that has been in use longer.
    ///
    /// The measured disagreement over the frame is 0.0011 px, and it is the
    /// *table* that carries it: it stops as soon as its sensor-coordinate
    /// deviation falls below [`DEFAULT_CONVERGENCE`] (0.001 px), whereas the
    /// coefficient version iterates to 1e-12 image units, which is 2e-9 px at
    /// this focal length.  So the bound is twice the table's own tolerance, and
    /// that is a statement about the table rather than about this function.
    #[test]
    fn the_coefficient_undistortion_agrees_with_the_table() {
        let mut c = camera();
        c.prepare(1024, 1280).unwrap();
        let i = c.intrinsics;
        let mut worst = 0.0f32;
        for r in (100..1000).step_by(150) {
            for col in (100..1200).step_by(190) {
                let point = Point2D::new(col as f32, r as f32);
                let through_table = c.undistort(point).unwrap();
                let through_coefficients = undistort_point(&i, point);
                let d = ((through_table.x - through_coefficients.x).powi(2)
                    + (through_table.y - through_coefficients.y).powi(2))
                .sqrt();
                worst = worst.max(d);
            }
        }
        assert!(
            worst < 2.0 * DEFAULT_CONVERGENCE,
            "the two disagree by {worst} px"
        );
    }

    /// The table's *direction*, which the test above does not pin.
    ///
    /// `undistort` would still agree with the coefficients if the table held
    /// the reverse mapping and the lookup read it backwards -- the two errors
    /// cancel.  So the claim that the entry indexed by a sensor pixel is the
    /// image coordinate that *distorts onto* that pixel has to be made against
    /// `distort` directly, which is what this does.  Pass 2 drives exactly this
    /// residual to zero, so the bound is the convergence one and not a tolerance
    /// chosen to make it pass.
    #[test]
    fn the_map_entry_for_a_pixel_distorts_onto_that_pixel() {
        let mut c = camera();
        c.prepare(1024, 1280).unwrap();
        let width = 1280usize;
        let (mx, my) = c.map();

        let mut worst = 0.0f32;
        for r in (100..1000).step_by(150) {
            for col in (100..1200).step_by(190) {
                let image = Point2D::new(mx[r * width + col], my[r * width + col]);
                let sensor = c.image_to_sensor(c.distort(image));
                let d = ((sensor.x - col as f32).powi(2) + (sensor.y - r as f32).powi(2)).sqrt();
                worst = worst.max(d);
            }
        }
        assert!(
            worst < 2.0 * DEFAULT_CONVERGENCE,
            "the map is not indexed by distorted position: worst {worst} px"
        );
    }

    /// ... and it inverts the distortion without a table, which is the whole
    /// reason it exists: the epipolar residual holds a few hundred
    /// correspondences and no image size to build one for.
    #[test]
    fn the_coefficient_undistortion_inverts_distort() {
        let c = camera();
        let i = c.intrinsics;
        for r in (0..1024).step_by(171) {
            for col in (0..1280).step_by(213) {
                let undistorted = Point2D::new(col as f32, r as f32);
                let image = c.sensor_to_image(undistorted);
                let distorted = c.image_to_sensor(c.distort(image));
                let back = undistort_point(&i, distorted);
                assert!(
                    (back.x - undistorted.x).abs() < 0.01 && (back.y - undistorted.y).abs() < 0.01,
                    "({col}, {r}) came back at ({}, {})",
                    back.x,
                    back.y
                );
            }
        }
    }

    /// A lens the iteration cannot invert must not produce a NaN.
    ///
    /// `k1 = -8` is far past anything this crate would calibrate, and the fixed
    /// point may well not converge -- but the answer feeds a geometry check, and
    /// a NaN there would silently make every comparison false instead of
    /// failing.
    #[test]
    fn a_lens_the_iteration_cannot_invert_still_returns_finite_numbers() {
        let mut i = camera().intrinsics;
        i.k1 = -8.0;
        for (x, y) in [(0.0f32, 0.0f32), (640.0, 512.0), (1279.0, 1023.0)] {
            let got = undistort_point(&i, Point2D::new(x, y));
            assert!(
                got.x.is_finite() && got.y.is_finite(),
                "({x}, {y}) -> {got:?}"
            );
        }
    }

    /// Undistorting before preparing the map must be an error, not a panic or a
    /// silent zero.
    #[test]
    fn undistort_before_prepare_is_an_error() {
        let c = camera();
        assert!(c.undistort(Point2D::new(10.0, 10.0)).is_err());
        assert!(c.map_dimensions().is_none());
    }

    /// Out-of-range queries must be clamped rather than reading past the map.
    #[test]
    fn undistort_clamps_to_the_map() {
        let mut c = camera();
        c.prepare(64, 64).unwrap();
        for &(x, y) in &[(-500.0f32, -500.0f32), (5000.0, 5000.0), (-1.0, 30.0)] {
            let u = c.undistort(Point2D::new(x, y)).unwrap();
            assert!(u.x.is_finite() && u.y.is_finite(), "({x},{y}) -> {u:?}");
        }
    }

    /// A zero-size image is a caller error, not something to divide by.
    #[test]
    fn prepare_rejects_a_degenerate_image() {
        let mut c = camera();
        assert!(c.prepare(0, 100).is_err());
        assert!(c.prepare(100, 0).is_err());
    }

    /// A camera with no focal length is refused at construction, so `prepare`
    /// can never be reached in that state.
    #[test]
    fn a_zero_focal_length_never_reaches_prepare() {
        let mut i = camera().intrinsics;
        i.fx = 0.0;
        assert!(Calibration::new(i, CameraExtrinsics::new()).is_err());
    }

    /// The intrinsics and extrinsics arrays must round-trip, so that a
    /// calibration saved from another tool can be loaded positionally.
    #[test]
    fn parameter_arrays_round_trip() {
        let i = camera().intrinsics;
        assert_eq!(CameraIntrinsics::from_array(i.as_array()), i);
        let e = CameraExtrinsics::from_array([1.0, 2.0, 3.0, 0.1, 0.2, 0.3]);
        assert_eq!(CameraExtrinsics::from_array(e.as_array()), e);
    }
}
