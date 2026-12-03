//! Triangulation: recovering a 3D point from its projection in two views.
//!
//! A port of the original implementation's `Stereovision`.
//!
//! # The linear method
//!
//! Each camera gives two projective equations.  Writing the projection matrix
//! `P` row-wise as `p0`, `p1`, `p2`, a world point `X = (X, Y, Z, 1)` projects to
//! sensor coordinates `(u, v)` with
//!
//! ```text
//! u = (p0 . X) / (p2 . X)
//! v = (p1 . X) / (p2 . X)
//! ```
//!
//! Multiplying out gives two *linear* equations in the unknown `(X, Y, Z)`:
//!
//! ```text
//! (u * p2 - p0) . X = 0
//! (v * p2 - p1) . X = 0
//! ```
//!
//! Two cameras therefore give four equations for three unknowns, which is
//! solved in the least-squares sense by [`hicorr_core::linalg::lstsq_qr`] --
//! the same column-pivoted QR the reference reaches for via Eigen.  With exact
//! correspondences all four equations are consistent and the fit is exact; the
//! least-squares form is what makes it degrade gracefully when they are not.
//!
//! # Camera frame
//!
//! The reference builds the fundamental matrix from the *second* camera's
//! absolute pose alone, which is only the relative pose between the cameras if
//! the first camera sits at the world origin with no rotation.  That convention
//! is documented on [`Stereovision::update_fundamental_matrix`] rather than
//! silently changed, so that calibrations written for the original implementation keep working.

use crate::calibration::Calibration;
use hicorr_core::error::{CorrError, Result};
use hicorr_core::linalg;
use hicorr_core::point::{Point2D, Point3D};

/// Triangulates points seen by a calibrated pair of cameras.
#[derive(Debug, Clone)]
pub struct Stereovision {
    view1_cam: Calibration,
    view2_cam: Calibration,
    /// Row-major 3x3 fundamental matrix, `inv(K2)^T [t2]_x R2 inv(K1)`.
    fundamental_matrix: [f32; 9],
}

impl Stereovision {
    /// Pair two calibrated cameras.
    ///
    /// Both calibrations are re-derived and the fundamental matrix is computed,
    /// so the result is ready to [`Self::reconstruct`] immediately.
    pub fn new(view1_cam: Calibration, view2_cam: Calibration) -> Result<Self> {
        let mut s = Stereovision {
            view1_cam,
            view2_cam,
            fundamental_matrix: [0.0; 9],
        };
        s.prepare()?;
        Ok(s)
    }

    /// The primary camera.
    pub fn view1(&self) -> &Calibration {
        &self.view1_cam
    }

    /// The secondary camera.
    pub fn view2(&self) -> &Calibration {
        &self.view2_cam
    }

    /// Replace both cameras and recompute the fundamental matrix.
    pub fn set_cameras(&mut self, view1_cam: Calibration, view2_cam: Calibration) -> Result<()> {
        self.view1_cam = view1_cam;
        self.view2_cam = view2_cam;
        self.prepare()
    }

    /// The fundamental matrix.
    pub fn fundamental_matrix(&self) -> &[f32; 9] {
        &self.fundamental_matrix
    }

    /// Re-derive both cameras' matrices and the fundamental matrix.
    pub fn prepare(&mut self) -> Result<()> {
        self.view1_cam.update_matrices()?;
        self.view2_cam.update_matrices()?;
        self.update_fundamental_matrix()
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

    /// Triangulate one world point from its sensor coordinates in both views.
    ///
    /// Both inputs are undistorted first.  Returns an error when
    ///
    /// * either input is non-finite -- a rejected POI routinely carries NaN, and
    ///   propagating that into the normal equations would produce a
    ///   plausible-looking but meaningless point;
    /// * either input falls outside the calibrated image.  Undistortion clamps
    ///   such a point, so the coordinate it returns is not an undistortion of
    ///   the input, and the triangulation built from it would be quietly wrong.
    ///   See [`Calibration::is_inside_map`];
    /// * the four equations are rank-deficient, which is what a point on either
    ///   camera's optical axis degenerates to.
    ///
    /// Note that this needs the calibration maps, so both cameras must have had
    /// [`Calibration::prepare`] called.
    pub fn reconstruct(&self, view1: Point2D, view2: Point2D) -> Result<Point3D> {
        Ok(self.reconstruct_with_covariance(view1, view2, 1.0)?.0)
    }

    /// Triangulate and report the position's covariance.
    ///
    /// # Why this is not the linear solve
    ///
    /// The linear method -- two rows per camera, four equations, three
    /// unknowns, solved by QR -- minimises an *algebraic* error. That error is
    /// not the distance the projected point lands from the observation, and the
    /// difference is second order in the lens distortion and in the point's
    /// angle off the optical axis. On a wide-angle rig at the edge of the frame
    /// it is a real bias, not a rounding difference, and it is the one part of
    /// the stereo chain that is systematically wrong rather than noisy.
    ///
    /// So the linear answer is used as the starting point and then refined by
    /// Gauss-Newton on the reprojection error in **sensor pixels** -- the same
    /// quantity a calibration reports and the same one a user can check. Three
    /// or four iterations take it to the noise floor; the loop is capped and
    /// the capped answer is still returned, because a point slightly off its
    /// optimum is more useful than no point.
    ///
    /// # The covariance
    ///
    /// `sigma_px` is the per-coordinate noise of the two image observations --
    /// for a DIC point, the sub-pixel displacement noise `sigma_u` that
    /// `subpixel_bias` measures. The returned matrix is
    /// `sigma_px^2 * (J^T J)^-1`, in millimetres squared, with the world axes
    /// as rows. Its `[2][2]` entry is the depth variance, and it is the term
    /// that dominates: a stereo pair sees depth an order of magnitude worse
    /// than the plane, by a factor of about `Z / b`.
    ///
    /// Pass `sigma_px = 1.0` for a matrix that is a pure geometry factor.
    pub fn reconstruct_with_covariance(
        &self,
        view1: Point2D,
        view2: Point2D,
        sigma_px: f32,
    ) -> Result<(Point3D, [[f32; 3]; 3])> {
        if !view1.x.is_finite()
            || !view1.y.is_finite()
            || !view2.x.is_finite()
            || !view2.y.is_finite()
        {
            return Err(CorrError::Degenerate(
                "stereo reconstruction of a non-finite image point",
            ));
        }
        if !self.view1_cam.is_inside_map(view1) {
            return Err(CorrError::Other(format!(
                "stereo reconstruction: ({}, {}) is outside view 1's calibrated image",
                view1.x, view1.y
            )));
        }
        if !self.view2_cam.is_inside_map(view2) {
            return Err(CorrError::Other(format!(
                "stereo reconstruction: ({}, {}) is outside view 2's calibrated image",
                view2.x, view2.y
            )));
        }

        let c1 = self.view1_cam.undistort(view1)?;
        let c2 = self.view2_cam.undistort(view2)?;
        let p1 = &self.view1_cam.projection_matrix;
        let p2 = &self.view2_cam.projection_matrix;

        // Four equations, three unknowns. The row order is view 1's u and v,
        // then view 2's, which is the order the design below is assembled in.
        let row = |p: &[f32; 12], u: f32, v: f32| {
            [
                u * p[8] - p[0],
                u * p[9] - p[1],
                u * p[10] - p[2],
                u * p[11] - p[3],
                v * p[8] - p[4],
                v * p[9] - p[5],
                v * p[10] - p[6],
                v * p[11] - p[7],
            ]
        };
        let r1 = row(p1, c1.x, c1.y);
        let r2 = row(p2, c2.x, c2.y);
        let design = [
            r1[0], r1[1], r1[2], r1[4], r1[5], r1[6], r2[0], r2[1], r2[2], r2[4], r2[5], r2[6],
        ];
        // The right-hand side is the negation of the translation column.
        let rhs = [-r1[3], -r1[7], -r2[3], -r2[7]];

        let x0 = linalg::lstsq_qr(&design, &rhs, 4, 3).ok_or(CorrError::Singular)?;
        let mut x = [x0[0] as f64, x0[1] as f64, x0[2] as f64];

        let obs = [
            (view1.x as f64, view1.y as f64),
            (view2.x as f64, view2.y as f64),
        ];

        // Gauss-Newton on the reprojection error. `jtj` is kept from the last
        // iteration so the covariance is taken at the returned point.
        let mut jtj = [0.0f64; 9];
        for _ in 0..8 {
            let (r, j) = self.residual_and_jacobian(&x, &obs);
            jtj = [0.0f64; 9];
            let mut jtr = [0.0f64; 3];
            for k in 0..4 {
                for a in 0..3 {
                    jtr[a] += j[k][a] * r[k];
                    for b in 0..3 {
                        jtj[a * 3 + b] += j[k][a] * j[k][b];
                    }
                }
            }
            let Some(step) = linalg::sym_solve_f64(&jtj, &jtr, 3) else {
                break;
            };
            let mut moved = 0.0f64;
            for a in 0..3 {
                x[a] -= step[a];
                moved = moved.max(step[a].abs());
            }
            if moved < 1e-10 {
                break;
            }
        }

        let point = Point3D::new(x[0] as f32, x[1] as f32, x[2] as f32);
        if !point.x.is_finite() || !point.y.is_finite() || !point.z.is_finite() {
            return Err(CorrError::Degenerate(
                "stereo reconstruction produced a non-finite point",
            ));
        }

        // `Sigma = sigma^2 (J^T J)^-1`, one solved column at a time.
        let s2 = (sigma_px as f64) * (sigma_px as f64);
        let mut cov = [[0.0f32; 3]; 3];
        for a in 0..3 {
            let mut e = [0.0f64; 3];
            e[a] = 1.0;
            if let Some(col) = linalg::sym_solve_f64(&jtj, &e, 3) {
                for b in 0..3 {
                    cov[b][a] = (col[b] * s2) as f32;
                }
            }
        }
        Ok((point, cov))
    }

    /// The four reprojection residuals and their Jacobian, in sensor pixels.
    ///
    /// Everything is `f64`: the Jacobian is a difference of projections, and at
    /// a step of a ten-thousandth of a millimetre the two differ by a few
    /// thousandths of a pixel. `f32` would put the rounding error of a
    /// thousand-pixel coordinate -- six hundredths of a pixel -- on top of that.
    fn residual_and_jacobian(
        &self,
        x: &[f64; 3],
        obs: &[(f64, f64); 2],
    ) -> ([f64; 4], [[f64; 3]; 4]) {
        let mut r = [0.0f64; 4];
        let mut j = [[0.0f64; 3]; 4];
        for v in 0..2 {
            let (u0, v0) = self.reproject(v, x);
            r[2 * v] = u0 - obs[v].0;
            r[2 * v + 1] = v0 - obs[v].1;
            for a in 0..3 {
                let h = 1e-4 * x[a].abs().max(1.0);
                let mut xp = *x;
                xp[a] += h;
                let mut xm = *x;
                xm[a] -= h;
                let (up, vp) = self.reproject(v, &xp);
                let (um, vm) = self.reproject(v, &xm);
                j[2 * v][a] = (up - um) / (2.0 * h);
                j[2 * v + 1][a] = (vp - vm) / (2.0 * h);
            }
        }
        (r, j)
    }

    /// Project a world point into a view's sensor pixels, through the full
    /// model: projection matrix, then distortion, then the intrinsic matrix.
    fn reproject(&self, view: usize, x: &[f64; 3]) -> (f64, f64) {
        let calib = if view == 0 {
            &self.view1_cam
        } else {
            &self.view2_cam
        };
        reproject_into(calib, x)
    }
}

/// Project a world point into one camera's sensor pixels, through the full
/// model: projection matrix, then distortion, then the intrinsic matrix.
///
/// Free rather than a method because an N-view rig needs it for every camera and
/// there is no reason for the two-view case to be the one that owns it.
fn reproject_into(calib: &Calibration, x: &[f64; 3]) -> (f64, f64) {
    {
        let p = &calib.projection_matrix;
        let (x0, x1, x2) = (x[0], x[1], x[2]);
        let u = p[0] as f64 * x0 + p[1] as f64 * x1 + p[2] as f64 * x2 + p[3] as f64;
        let v = p[4] as f64 * x0 + p[5] as f64 * x1 + p[6] as f64 * x2 + p[7] as f64;
        let w = p[8] as f64 * x0 + p[9] as f64 * x1 + p[10] as f64 * x2 + p[11] as f64;
        if w.abs() < 1e-12 {
            return (f64::NAN, f64::NAN);
        }
        // `P` already carries `K`, so `(u/w, v/w)` is in sensor pixels. The
        // distortion model is defined in the *image* (retina) system, so the
        // point has to be normalised before it is distorted and re-projected --
        // exactly the chain `Calibration::undistort` inverts.
        let i = &calib.intrinsics;
        let (sx, sy) = (u / w, v / w);
        let iy = (sy - i.cy as f64) / i.fy as f64;
        let ix = (sx - i.cx as f64 - i.fs as f64 * iy) / i.fx as f64;
        let (dx, dy) = crate::calibration::distort_f64(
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
            (ix, iy),
        );
        // `image_to_sensor`, in f64.
        (
            dx * i.fx as f64 + dy * i.fs as f64 + i.cx as f64,
            dy * i.fy as f64 + i.cy as f64,
        )
    }
}

impl Stereovision {
    /// Triangulate a batch in parallel, writing into `out`.
    ///
    /// `out` must be at least as long as the inputs.  Points that fail to
    /// reconstruct are left at [`Point3D::default`] (the origin), and the
    /// returned count says how many succeeded -- a caller that needs to know
    /// *which* failed should use [`Self::reconstruct`] directly.
    ///
    /// Returning the count rather than a `Result` is deliberate: a batch where
    /// some POIs carry NaN is the normal case, not an error, and aborting the
    /// whole batch on the first one would be unhelpful.
    pub fn reconstruct_all(
        &self,
        view1: &[Point2D],
        view2: &[Point2D],
        out: &mut [Point3D],
    ) -> Result<usize> {
        if view1.len() != view2.len() {
            return Err(CorrError::Other(format!(
                "stereovision: {} points in view 1 but {} in view 2",
                view1.len(),
                view2.len()
            )));
        }
        if out.len() < view1.len() {
            return Err(CorrError::Other(format!(
                "stereovision: output has room for {} points but {} were supplied",
                out.len(),
                view1.len()
            )));
        }

        use rayon::prelude::*;
        let results: Vec<Option<Point3D>> = view1
            .par_iter()
            .zip(view2.par_iter())
            .map(|(a, b)| self.reconstruct(*a, *b).ok())
            .collect();

        let mut ok = 0usize;
        for (slot, r) in out.iter_mut().zip(results) {
            match r {
                Some(p) => {
                    *slot = p;
                    ok += 1;
                }
                None => *slot = Point3D::default(),
            }
        }
        Ok(ok)
    }
}

// ---------------------------------------------------------------------------
// N views
// ---------------------------------------------------------------------------

/// A rig of three or more calibrated cameras looking at the same point.
///
/// # Why more than two
///
/// A stereo pair reconstructs a point from two rays, and the depth comes from the
/// angle between them. Everything that can go wrong goes wrong in that angle: a
/// correspondence that locked onto the wrong speckle peak is a perfectly valid
/// intersection of two rays and reports a wrong depth with a good score, and
/// nothing in a two-view reconstruction can tell. A third view turns that from
/// undetectable into a residual -- the point that three rays agree on is a point,
/// and the one that two agree on and the third misses by four pixels is not.
///
/// It also simply averages: `N` views reduce the position's variance by roughly
/// `N` against a pair's, and the reduction is in the *depth*, which is the axis
/// that needs it.
///
/// # What this is not
///
/// Not a bundle adjustment. A bundle adjustment refines the camera poses and the
/// point together, which is what you do when the calibration is uncertain; here
/// the calibration is a separate, once-per-rig measurement
/// ([`crate::stereo_solve`]) and the poses are treated as exact. That is the
/// right model for a fixed rig -- refining the poses per frame would let the
/// geometry absorb the specimen's motion -- and it makes the reconstruction a
/// three-parameter problem rather than a `6N + 3` one, which is why it is fast
/// enough to run per point per frame.
///
/// The place a bundle adjustment would earn its keep is a rig that moves between
/// calibrations, or a set of cameras whose relative poses were never measured
/// beyond a rough hand-eye estimate. Neither is this crate's case, and pretending
/// otherwise would add an optimiser that nothing here needs.
#[derive(Debug, Clone)]
pub struct MultiView {
    cameras: Vec<Calibration>,
}

impl MultiView {
    /// A rig from two or more prepared cameras.
    ///
    /// Two is allowed -- a stereo pair is a degenerate multi-view rig and this
    /// should agree with [`Stereovision`] on it -- but the reason to reach for
    /// this type is the third camera.
    pub fn new(cameras: Vec<Calibration>) -> Result<Self> {
        if cameras.len() < 2 {
            return Err(CorrError::Other(format!(
                "a multi-view rig needs at least two cameras, got {}",
                cameras.len()
            )));
        }
        Ok(MultiView { cameras })
    }

    /// The cameras, in the order their observations are expected.
    pub fn cameras(&self) -> &[Calibration] {
        &self.cameras
    }

    /// How many views.
    pub fn views(&self) -> usize {
        self.cameras.len()
    }

    /// Triangulate one point from one observation per camera.
    pub fn reconstruct(&self, observations: &[Point2D]) -> Result<Point3D> {
        self.reconstruct_with_covariance(observations, 1.0).map(|(p, _)| p)
    }

    /// Triangulate and report the position's covariance.
    ///
    /// `sigma_px` is the per-coordinate noise of one observation, as for
    /// [`Stereovision::reconstruct_with_covariance`]; the returned matrix is
    /// `sigma_px^2 (J^T J)^-1` with `J` the stacked reprojection Jacobian of
    /// every view.
    pub fn reconstruct_with_covariance(
        &self,
        observations: &[Point2D],
        sigma_px: f32,
    ) -> Result<(Point3D, [[f32; 3]; 3])> {
        if observations.len() != self.cameras.len() {
            return Err(CorrError::Other(format!(
                "multi-view: {} observations for {} cameras",
                observations.len(),
                self.cameras.len()
            )));
        }
        for (view, p) in observations.iter().enumerate() {
            if !p.x.is_finite() || !p.y.is_finite() {
                return Err(CorrError::Degenerate(
                    "multi-view reconstruction of a non-finite image point",
                ));
            }
            if !self.cameras[view].is_inside_map(*p) {
                return Err(CorrError::Other(format!(
                    "multi-view: ({}, {}) is outside view {view}'s calibrated image",
                    p.x, p.y
                )));
            }
        }

        // Linear initialisation from undistorted sensor coordinates: two rows per
        // view, `u P2 - P0` and `v P2 - P1`, all stacked. The algebraic error it
        // minimises is not the reprojection error, which is why it is only a
        // starting point.
        let n = self.cameras.len();
        let mut design = Vec::with_capacity(2 * n * 3);
        let mut rhs = Vec::with_capacity(2 * n);
        for (view, obs) in observations.iter().enumerate() {
            let i = &self.cameras[view].intrinsics;
            let image = crate::calibration::sensor_to_image_with(i, *obs);
            let undistorted = crate::calibration::undistort_point(i, image);
            let sensor = crate::calibration::image_to_sensor_with(i, undistorted);
            let (u, v) = (sensor.x, sensor.y);
            let p = &self.cameras[view].projection_matrix;
            for (row, w) in [(0usize, u), (1usize, v)] {
                let base = row * 4;
                design.extend_from_slice(&[
                    w * p[8] - p[base],
                    w * p[9] - p[base + 1],
                    w * p[10] - p[base + 2],
                ]);
                rhs.push(-(w * p[11] - p[base + 3]));
            }
        }
        let x0 = linalg::lstsq_qr(&design, &rhs, 2 * n, 3).ok_or(CorrError::Singular)?;
        let mut x = [x0[0] as f64, x0[1] as f64, x0[2] as f64];

        // Gauss-Newton on the reprojection error of every view, in f64.
        let obs: Vec<(f64, f64)> = observations.iter().map(|p| (p.x as f64, p.y as f64)).collect();
        let mut jtj = [0.0f64; 9];
        for _ in 0..10 {
            let (r, j) = self.residual_and_jacobian(&x, &obs);
            jtj = [0.0f64; 9];
            let mut jtr = [0.0f64; 3];
            for k in 0..2 * n {
                for a in 0..3 {
                    jtr[a] += j[k][a] * r[k];
                    for b in 0..3 {
                        jtj[a * 3 + b] += j[k][a] * j[k][b];
                    }
                }
            }
            let Some(step) = linalg::sym_solve_f64(&jtj, &jtr, 3) else {
                break;
            };
            let mut moved = 0.0f64;
            for a in 0..3 {
                x[a] -= step[a];
                moved = moved.max(step[a].abs());
            }
            if moved < 1e-10 {
                break;
            }
        }

        let point = Point3D::new(x[0] as f32, x[1] as f32, x[2] as f32);
        if !point.x.is_finite() || !point.y.is_finite() || !point.z.is_finite() {
            return Err(CorrError::Degenerate(
                "multi-view reconstruction produced a non-finite point",
            ));
        }

        let s2 = (sigma_px as f64) * (sigma_px as f64);
        let mut cov = [[0.0f32; 3]; 3];
        for a in 0..3 {
            let mut e = [0.0f64; 3];
            e[a] = 1.0;
            if let Some(col) = linalg::sym_solve_f64(&jtj, &e, 3) {
                for b in 0..3 {
                    cov[b][a] = (col[b] * s2) as f32;
                }
            }
        }
        Ok((point, cov))
    }

    /// The reprojection residuals and their Jacobian over every view.
    fn residual_and_jacobian(
        &self,
        x: &[f64; 3],
        obs: &[(f64, f64)],
    ) -> (Vec<f64>, Vec<[f64; 3]>) {
        let n = self.cameras.len();
        let mut r = vec![0.0f64; 2 * n];
        let mut j = vec![[0.0f64; 3]; 2 * n];
        for view in 0..n {
            let (u0, v0) = reproject_into(&self.cameras[view], x);
            r[2 * view] = u0 - obs[view].0;
            r[2 * view + 1] = v0 - obs[view].1;
            for a in 0..3 {
                let h = 1e-4 * x[a].abs().max(1.0);
                let mut xp = *x;
                xp[a] += h;
                let mut xm = *x;
                xm[a] -= h;
                let (up, vp) = reproject_into(&self.cameras[view], &xp);
                let (um, vm) = reproject_into(&self.cameras[view], &xm);
                j[2 * view][a] = (up - um) / (2.0 * h);
                j[2 * view + 1][a] = (vp - vm) / (2.0 * h);
            }
        }
        (r, j)
    }

    /// How far each view's ray misses the reconstructed point, in pixels.
    ///
    /// The residual a two-view reconstruction cannot compute and a three-view one
    /// must: a correspondence that locked onto the wrong speckle peak satisfies
    /// its own pair exactly, and the disagreement shows up only here.
    pub fn residuals(&self, point: Point3D, observations: &[Point2D]) -> Vec<f32> {
        let x = [point.x as f64, point.y as f64, point.z as f64];
        self.cameras
            .iter()
            .zip(observations)
            .map(|(c, o)| {
                let (u, v) = reproject_into(c, &x);
                (((u - o.x as f64).powi(2) + (v - o.y as f64).powi(2)).sqrt()) as f32
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calibration::{CameraExtrinsics, CameraIntrinsics};

    /// Two cameras looking at the same scene, with a known baseline.
    ///
    /// Camera 1 sits at the world origin with no rotation, which is the
    /// convention the reference's fundamental matrix assumes.  Camera 2 is
    /// displaced along +x by `baseline` and rotated about y to converge on the
    /// scene.
    fn rig(baseline: f32) -> Stereovision {
        let mut i = CameraIntrinsics::new();
        i.fx = 1200.0;
        i.fy = 1200.0;
        i.cx = 320.0;
        i.cy = 240.0;

        let mut v1 = Calibration::new(i, CameraExtrinsics::new()).unwrap();
        v1.prepare(480, 640).unwrap();

        let e2 = CameraExtrinsics::from_array([baseline, 0.0, 0.0, 0.0, 0.02, 0.0]);
        let mut v2 = Calibration::new(i, e2).unwrap();
        v2.prepare(480, 640).unwrap();

        Stereovision::new(v1, v2).unwrap()
    }

    /// World points that are comfortably inside the field of view of *both*
    /// cameras at the [`rig`] geometry.
    ///
    /// The usable volume is much smaller than it looks: camera 2 is translated
    /// 60 mm along x and rotated 0.02 rad about y, which shifts its field of
    /// view far enough that points more than about 60 mm off axis leave it.
    const WORLD_POINTS: [Point3D; 4] = [
        Point3D::new(0.0, 0.0, 600.0),
        Point3D::new(40.0, -25.0, 700.0),
        Point3D::new(-30.0, 20.0, 550.0),
        Point3D::new(10.0, 10.0, 900.0),
    ];

    /// Project a world point into a camera, applying distortion, so that the
    /// reconstruction has to undo it.
    ///
    /// Panics if the projection lands outside the calibrated image, because
    /// `undistort` clamps such a point and the resulting triangulation would be
    /// quietly wrong.  Catching that here means a bad fixture fails loudly
    /// instead of looking like an algorithm bug.
    fn project(cam: &Calibration, p: Point3D) -> Point2D {
        let m = &cam.projection_matrix;
        let w = m[8] * p.x + m[9] * p.y + m[10] * p.z + m[11];
        assert!(w > 0.0, "world point {p:?} is behind the camera");
        let u = (m[0] * p.x + m[1] * p.y + m[2] * p.z + m[3]) / w;
        let v = (m[4] * p.x + m[5] * p.y + m[6] * p.z + m[7]) / w;
        let sensor = cam.image_to_sensor(cam.distort(cam.sensor_to_image(Point2D::new(u, v))));
        assert!(
            cam.is_inside_map(sensor),
            "world point {p:?} projects to ({}, {}) which is outside the image -- \
             the fixture must keep every point inside both views",
            sensor.x,
            sensor.y
        );
        sensor
    }

    /// A third camera, looking down from above the pair.
    fn third(baseline: f32) -> Calibration {
        let mut i = CameraIntrinsics::new();
        i.fx = 1200.0;
        i.fy = 1200.0;
        i.cx = 320.0;
        i.cy = 240.0;
        // Displaced along y as well as x, and pitched, so the third ray is not
        // coplanar with the pair -- a third view in the same plane adds nothing
        // to the depth.
        let e = CameraExtrinsics::from_array([baseline * 0.5, -baseline * 0.8, 0.0, -0.22, 0.03, 0.0]);
        let mut c = Calibration::new(i, e).unwrap();
        c.prepare(480, 640).unwrap();
        c
    }

    /// Three views recover a known point, and do it better than two.
    #[test]
    fn three_views_beat_two_on_depth() {
        let stereo = rig(60.0);
        let pair = MultiView::new(vec![
            stereo.view1().clone(),
            stereo.view2().clone(),
        ])
        .unwrap();
        let triple = MultiView::new(vec![
            stereo.view1().clone(),
            stereo.view2().clone(),
            third(60.0),
        ])
        .unwrap();

        let p = Point3D::new(0.0, 0.0, 600.0);
        let a = project(stereo.view1(), p);
        let b = project(stereo.view2(), p);
        let c = project(&triple.cameras()[2], p);

        let (from_two, cov_two) = pair
            .reconstruct_with_covariance(&[a, b], 0.05)
            .expect("two views");
        let (from_three, cov_three) = triple
            .reconstruct_with_covariance(&[a, b, c], 0.05)
            .expect("three views");

        let err = |q: Point3D| {
            ((q.x - p.x).powi(2) + (q.y - p.y).powi(2) + (q.z - p.z).powi(2)).sqrt()
        };
        assert!(err(from_two) < 0.01, "two views: {} mm", err(from_two));
        assert!(err(from_three) < 0.01, "three views: {} mm", err(from_three));
        assert!(
            cov_three[2][2] < cov_two[2][2],
            "a third view must reduce the depth variance: {} vs {}",
            cov_three[2][2],
            cov_two[2][2]
        );
    }

    /// A view that disagrees shows up in the residuals, and the two-view
    /// reconstruction has no residual to show.
    ///
    /// This is the reason to own a third camera: a correspondence that locked
    /// onto the wrong speckle peak is a valid ray intersection for its own pair,
    /// and only a view that was not part of that pair can say so.
    #[test]
    fn a_disagreeing_view_shows_up_in_the_residuals() {
        let stereo = rig(60.0);
        let third_cam = third(60.0);
        let rig3 = MultiView::new(vec![
            stereo.view1().clone(),
            stereo.view2().clone(),
            third_cam.clone(),
        ])
        .unwrap();

        let p = Point3D::new(0.0, 0.0, 600.0);
        let a = project(stereo.view1(), p);
        let b = project(stereo.view2(), p);
        let c = project(&third_cam, p);

        // Four pixels of error in the third view only.
        let wrong = Point2D::new(c.x + 4.0, c.y);
        let point = rig3.reconstruct(&[a, b, wrong]).expect("a point");
        let residuals = rig3.residuals(point, &[a, b, wrong]);
        assert_eq!(residuals.len(), 3);
        assert!(
            residuals[2] > 1.0,
            "the wrong view's residual is {}, which is not a diagnosis",
            residuals[2]
        );
        // The other two are pulled off their own answer, but by much less.
        assert!(
            residuals[0] < residuals[2] && residuals[1] < residuals[2],
            "the honest views should be the closer ones: {residuals:?}"
        );
    }

    /// A two-view rig through this type agrees with the dedicated stereo one.
    #[test]
    fn two_views_agree_with_the_stereo_pair() {
        let stereo = rig(60.0);
        let pair = MultiView::new(vec![
            stereo.view1().clone(),
            stereo.view2().clone(),
        ])
        .unwrap();
        for p in WORLD_POINTS {
            let a = project(stereo.view1(), p);
            let b = project(stereo.view2(), p);
            let one = stereo.reconstruct(a, b).expect("stereo");
            let two = pair.reconstruct(&[a, b]).expect("multi-view");
            let d = ((one.x - two.x).powi(2) + (one.y - two.y).powi(2) + (one.z - two.z).powi(2))
                .sqrt();
            assert!(d < 0.01, "the two paths disagree by {d} mm at {p:?}");
        }
    }

    /// A rig with one camera is refused.
    #[test]
    fn a_single_camera_is_not_a_rig() {
        let stereo = rig(60.0);
        let err = MultiView::new(vec![stereo.view1().clone()]).expect_err("one camera");
        assert!(err.to_string().contains("at least two"), "{err}");
    }

    /// Triangulating the projections of a known point must return it.
    #[test]
    fn reconstructs_a_known_point() {
        let s = rig(60.0);
        for p in WORLD_POINTS {
            let a = project(s.view1(), p);
            let b = project(s.view2(), p);
            let got = s.reconstruct(a, b).unwrap();
            assert!(
                (got.x - p.x).abs() < 0.5 && (got.y - p.y).abs() < 0.5 && (got.z - p.z).abs() < 1.5,
                "expected {p:?}, got {got:?}"
            );
        }
    }

    /// Lens distortion must actually be undone: the rig above has none, so add
    /// some and confirm the round trip still closes.
    #[test]
    fn reconstructs_through_lens_distortion() {
        let mut i = CameraIntrinsics::new();
        i.fx = 1200.0;
        i.fy = 1200.0;
        i.cx = 320.0;
        i.cy = 240.0;
        i.k1 = -0.15;
        i.k2 = 0.04;

        let mut v1 = Calibration::new(i, CameraExtrinsics::new()).unwrap();
        v1.prepare(480, 640).unwrap();
        let e2 = CameraExtrinsics::from_array([60.0, 0.0, 0.0, 0.0, 0.02, 0.0]);
        let mut v2 = Calibration::new(i, e2).unwrap();
        v2.prepare(480, 640).unwrap();
        let s = Stereovision::new(v1, v2).unwrap();

        let p = Point3D::new(20.0, -15.0, 650.0);
        let got = s
            .reconstruct(project(s.view1(), p), project(s.view2(), p))
            .unwrap();
        assert!(
            (got.x - p.x).abs() < 1.0 && (got.y - p.y).abs() < 1.0 && (got.z - p.z).abs() < 3.0,
            "expected {p:?}, got {got:?}"
        );
    }

    /// The refined triangulation must be exact to the projection's own
    /// precision, not merely "within a millimetre".
    ///
    /// The linear solve lands a fraction of a millimetre off on this rig; the
    /// reprojection optimum is at the noise of the projection itself. The gap
    /// between the two is the bias the Gauss-Newton step removes.
    #[test]
    fn the_reprojection_optimum_is_reached() {
        let mut i = CameraIntrinsics::new();
        i.fx = 2400.0;
        i.fy = 2400.0;
        i.cx = 640.0;
        i.cy = 480.0;
        i.k1 = -0.18;
        i.k2 = 0.06;
        i.p1 = 0.0008;
        i.p2 = -0.0006;

        let mut v1 = Calibration::new(i, CameraExtrinsics::new()).unwrap();
        v1.prepare(960, 1280).unwrap();
        let e2 = CameraExtrinsics::from_array([80.0, 0.0, 0.0, 0.0, 0.03, 0.0]);
        let mut v2 = Calibration::new(i, e2).unwrap();
        v2.prepare(960, 1280).unwrap();
        let s = Stereovision::new(v1, v2).unwrap();

        let p = Point3D::new(25.0, -18.0, 620.0);
        let a = project(s.view1(), p);
        let b = project(s.view2(), p);
        let (got, cov) = s.reconstruct_with_covariance(a, b, 0.01).unwrap();

        assert!(
            (got.x - p.x).abs() < 2e-3 && (got.y - p.y).abs() < 2e-3 && (got.z - p.z).abs() < 1e-2,
            "expected {p:?}, got {got:?}"
        );

        // Depth is the poorly conditioned direction: with an 80 mm baseline at
        // 620 mm the variance ratio is about `(Z / b)^2`, so depth must be the
        // largest term by a wide margin.
        assert!(
            cov[2][2] > 10.0 * cov[0][0],
            "depth variance {} is not dominant over lateral {}",
            cov[2][2],
            cov[0][0]
        );
        assert!(cov[0][0] > 0.0 && cov[1][1] > 0.0 && cov[2][2] > 0.0);
        assert!((cov[0][1] - cov[1][0]).abs() < 1e-12);
        assert!((cov[0][2] - cov[2][0]).abs() < 1e-12);
    }

    /// A NaN in either view must be an error, not a NaN point.
    #[test]
    fn non_finite_input_is_rejected() {
        let s = rig(60.0);
        let good = Point2D::new(320.0, 240.0);
        let nan = Point2D::new(f32::NAN, 240.0);
        assert!(s.reconstruct(nan, good).is_err());
        assert!(s.reconstruct(good, nan).is_err());
        assert!(s
            .reconstruct(Point2D::new(320.0, f32::INFINITY), good)
            .is_err());
    }

    /// The fundamental matrix must annihilate corresponding points:
    /// `x2^T F x1 = 0` for any point visible in both views.
    #[test]
    fn fundamental_matrix_satisfies_the_epipolar_constraint() {
        let s = rig(60.0);
        let f = *s.fundamental_matrix();
        for p in WORLD_POINTS {
            let a = project(s.view1(), p);
            let b = project(s.view2(), p);
            let x1 = [a.x, a.y, 1.0];
            let x2 = [b.x, b.y, 1.0];
            // F * x1
            let mut fx = [0.0f32; 3];
            for r in 0..3 {
                fx[r] = f[r * 3] * x1[0] + f[r * 3 + 1] * x1[1] + f[r * 3 + 2] * x1[2];
            }
            let dot = x2[0] * fx[0] + x2[1] * fx[1] + x2[2] * fx[2];
            // Scale-invariant, so compare against the magnitude of the terms.
            let scale =
                fx[0].abs() * x2[0].abs() + fx[1].abs() * x2[1].abs() + fx[2].abs() * x2[2].abs();
            assert!(
                dot.abs() <= 1e-3 * scale.max(1.0),
                "x2^T F x1 = {dot} (scale {scale}) for {p:?}"
            );
        }
    }

    /// Two cameras at the same pose have no baseline, so the fundamental matrix
    /// is identically zero and every point lies on every epipolar line.  That is
    /// almost always the same calibration passed twice, and it must be refused
    /// rather than silently producing zero vectors.
    #[test]
    fn a_rig_with_no_baseline_is_refused() {
        let mut i = CameraIntrinsics::new();
        i.fx = 1200.0;
        i.fy = 1200.0;
        i.cx = 320.0;
        i.cy = 240.0;
        let pose = CameraExtrinsics::from_array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        let v1 = Calibration::new(i, pose).unwrap();
        let v2 = Calibration::new(i, pose).unwrap();
        assert!(Stereovision::new(v1, v2).is_err());
    }

    /// The batch API must reconstruct every point and report the count.
    #[test]
    fn batch_reconstruction_reports_the_success_count() {
        let s = rig(60.0);
        let world = &WORLD_POINTS[..3];
        let a: Vec<Point2D> = world.iter().map(|p| project(s.view1(), *p)).collect();
        let b: Vec<Point2D> = world.iter().map(|p| project(s.view2(), *p)).collect();
        let mut out = vec![Point3D::default(); 3];

        let ok = s.reconstruct_all(&a, &b, &mut out).unwrap();
        assert_eq!(ok, 3);
        for (got, want) in out.iter().zip(world.iter()) {
            assert!((got.z - want.z).abs() < 1.5, "got {got:?}, want {want:?}");
        }
    }

    /// One bad point in a batch must not lose the good ones.
    #[test]
    fn a_bad_point_does_not_poison_a_batch() {
        let s = rig(60.0);
        let world = &WORLD_POINTS[..2];
        let mut a: Vec<Point2D> = world.iter().map(|p| project(s.view1(), *p)).collect();
        let b: Vec<Point2D> = world.iter().map(|p| project(s.view2(), *p)).collect();
        a[0] = Point2D::new(f32::NAN, f32::NAN);

        let mut out = vec![Point3D::default(); 2];
        let ok = s.reconstruct_all(&a, &b, &mut out).unwrap();
        assert_eq!(ok, 1);
        assert_eq!(
            out[0],
            Point3D::default(),
            "the failed point must be zeroed"
        );
        assert!((out[1].z - 700.0).abs() < 1.5, "the good point was lost");
    }

    /// Mismatched or short buffers are caller errors.
    #[test]
    fn batch_length_mismatches_are_errors() {
        let s = rig(60.0);
        let a = vec![Point2D::new(320.0, 240.0); 3];
        let b = vec![Point2D::new(320.0, 240.0); 2];
        let mut out = vec![Point3D::default(); 3];
        assert!(s.reconstruct_all(&a, &b, &mut out).is_err());
        let b = vec![Point2D::new(320.0, 240.0); 3];
        let mut small = vec![Point3D::default(); 1];
        assert!(s.reconstruct_all(&a, &b, &mut small).is_err());
    }

    /// `set_cameras` must refresh the fundamental matrix.
    ///
    /// Note the comparison is over the whole matrix, not one element: for a
    /// baseline along x the first row of `F` is identically zero whatever the
    /// baseline, so checking `F[0]` alone would pass even if nothing changed.
    #[test]
    fn set_cameras_refreshes_the_fundamental_matrix() {
        let s = rig(60.0);
        let before = *s.fundamental_matrix();

        let mut other = rig(240.0);
        let f_other = *other.fundamental_matrix();
        assert_ne!(
            f_other, before,
            "the fixture must distinguish the baselines"
        );

        other
            .set_cameras(s.view1().clone(), s.view2().clone())
            .unwrap();
        assert_eq!(*other.fundamental_matrix(), before);
    }
}
