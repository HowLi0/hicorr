//! Shape functions and their warp matrices.
//!
//! * [`AffineWarp2D`] -- 1st-order 2D, six parameters, 3x3 affine warp.
//! * [`QuadraticWarp2D`] -- 2nd-order 2D, twelve parameters, 6x6 quadratic warp.
//! * [`AffineWarp3D`] -- 1st-order 3D, twelve parameters, 4x4 affine warp.
//!
//! # The warp-matrix form
//!
//! Each type carries both the parameters a solver iterates on and the matrix
//! that applies them, and the two are kept in step by construction. That is what
//! lets the inverse-compositional update be written as a matrix product
//! (`W <- W * dW^-1`) rather than as a per-term algebra that has to be redone
//! for every order.
//!
//! The parameters are ordered so that the 1st-order set is a prefix of the
//! 2nd-order set, which is what makes the batch kernels able to read either
//! through one slice.

use crate::linalg;
use crate::point::{Point2D, Point3D};

// ---------------------------------------------------------------------------
// 1st-order 2D
// ---------------------------------------------------------------------------

/// 1st-order 2D shape function: `u = u0 + ux*x + uy*y`, `v = v0 + vx*x + vy*y`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct AffineWarp2D {
    pub u: f32,
    pub ux: f32,
    pub uy: f32,
    pub v: f32,
    pub vx: f32,
    pub vy: f32,
    /// Row-major 3x3 warp matrix.
    pub warp: [f32; 9],
}

impl Default for AffineWarp2D {
    fn default() -> Self {
        AffineWarp2D::from_params([0.0; 6])
    }
}

impl AffineWarp2D {
    /// Identity deformation.
    #[inline]
    pub const fn identity() -> Self {
        AffineWarp2D {
            u: 0.0,
            ux: 0.0,
            uy: 0.0,
            v: 0.0,
            vx: 0.0,
            vy: 0.0,
            warp: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        }
    }

    /// Build from `[u, ux, uy, v, vx, vy]`.
    #[inline]
    pub fn from_params(p: [f32; 6]) -> Self {
        let mut d = AffineWarp2D {
            u: p[0],
            ux: p[1],
            uy: p[2],
            v: p[3],
            vx: p[4],
            vy: p[5],
            warp: [0.0; 9],
        };
        d.set_warp();
        d
    }

    /// The six parameters as an array.
    #[inline(always)]
    pub fn params(&self) -> [f32; 6] {
        [self.u, self.ux, self.uy, self.v, self.vx, self.vy]
    }

    /// Recompute the warp matrix from the parameters.
    #[inline]
    pub fn set_warp(&mut self) {
        self.warp = [
            1.0 + self.ux,
            self.uy,
            self.u,
            self.vx,
            1.0 + self.vy,
            self.v,
            0.0,
            0.0,
            1.0,
        ];
    }

    /// Recompute the parameters from the warp matrix.
    #[inline]
    pub fn set_deformation_from_warp(&mut self) {
        let w = &self.warp;
        self.u = w[2];
        self.ux = w[0] - 1.0;
        self.uy = w[1];
        self.v = w[5];
        self.vx = w[3];
        self.vy = w[4] - 1.0;
    }

    /// Overwrite the parameters and refresh the warp matrix.
    #[inline]
    pub fn set_deformation(&mut self, p: [f32; 6]) {
        self.u = p[0];
        self.ux = p[1];
        self.uy = p[2];
        self.v = p[3];
        self.vx = p[4];
        self.vy = p[5];
        self.set_warp();
    }

    /// Apply the warp to a local (subset-centred) coordinate.
    #[inline(always)]
    pub fn warp_point(&self, x: f32, y: f32) -> Point2D {
        let w = &self.warp;
        Point2D::new((w[0] * x + w[1] * y) + w[2], (w[3] * x + w[4] * y) + w[5])
    }

    /// Inverse-compositional update: `W <- W * dW^-1`, then refresh parameters.
    ///
    /// For an affine warp this is closed form, which avoids a 3x3 inversion per
    /// iteration.
    #[inline]
    pub fn compose_inverse(&mut self, d: &AffineWarp2D) -> bool {
        // dW is affine: [A | t].  dW^-1 = [A^-1 | -A^-1 t].
        let det = d.warp[0] * d.warp[4] - d.warp[1] * d.warp[3];
        if det.abs() < 1e-20 || !det.is_finite() {
            return false;
        }
        let id = 1.0 / det;
        let (ia, ib, ic, ie) = (
            d.warp[4] * id,
            -d.warp[1] * id,
            -d.warp[3] * id,
            d.warp[0] * id,
        );
        let (itx, ity) = (
            -(ia * d.warp[2] + ib * d.warp[5]),
            -(ic * d.warp[2] + ie * d.warp[5]),
        );

        let w = self.warp;
        let na = w[0] * ia + w[1] * ic;
        let nb = w[0] * ib + w[1] * ie;
        let nc = w[3] * ia + w[4] * ic;
        let nd = w[3] * ib + w[4] * ie;
        self.warp = [
            na,
            nb,
            w[0] * itx + w[1] * ity + w[2],
            nc,
            nd,
            w[3] * itx + w[4] * ity + w[5],
            0.0,
            0.0,
            1.0,
        ];
        self.set_deformation_from_warp();
        true
    }

    /// Scale of the deformation gradient (Jacobian determinant).
    #[inline]
    pub fn jacobian(&self) -> f32 {
        self.warp[0] * self.warp[4] - self.warp[1] * self.warp[3]
    }
}

// ---------------------------------------------------------------------------
// 2nd-order 2D
// ---------------------------------------------------------------------------

/// 2nd-order 2D shape function (Gao et al., 2015).
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct QuadraticWarp2D {
    pub u: f32,
    pub ux: f32,
    pub uy: f32,
    pub uxx: f32,
    pub uxy: f32,
    pub uyy: f32,
    pub v: f32,
    pub vx: f32,
    pub vy: f32,
    pub vxx: f32,
    pub vxy: f32,
    pub vyy: f32,
    /// Row-major 6x6 warp matrix (only rows 3 and 4 are used for warping).
    pub warp: [f32; 36],
}

impl Default for QuadraticWarp2D {
    fn default() -> Self {
        QuadraticWarp2D::from_params([0.0; 12])
    }
}

impl QuadraticWarp2D {
    /// Build from `[u ux uy uxx uxy uyy v vx vy vxx vxy vyy]`.
    pub fn from_params(p: [f32; 12]) -> Self {
        let mut d = QuadraticWarp2D {
            u: p[0],
            ux: p[1],
            uy: p[2],
            uxx: p[3],
            uxy: p[4],
            uyy: p[5],
            v: p[6],
            vx: p[7],
            vy: p[8],
            vxx: p[9],
            vxy: p[10],
            vyy: p[11],
            warp: [0.0; 36],
        };
        d.set_warp();
        d
    }

    /// Promote a 1st-order shape function to 2nd order.
    pub fn from_first_order(d: &AffineWarp2D) -> Self {
        QuadraticWarp2D::from_params([
            d.u, d.ux, d.uy, 0.0, 0.0, 0.0, d.v, d.vx, d.vy, 0.0, 0.0, 0.0,
        ])
    }

    #[inline(always)]
    pub fn params(&self) -> [f32; 12] {
        [
            self.u, self.ux, self.uy, self.uxx, self.uxy, self.uyy, self.v, self.vx, self.vy,
            self.vxx, self.vxy, self.vyy,
        ]
    }

    /// Rebuild the 6x6 warp matrix from the twelve parameters.
    pub fn set_warp(&mut self) {
        let (u, ux, uy, uxx, uxy, uyy) = (self.u, self.ux, self.uy, self.uxx, self.uxy, self.uyy);
        let (v, vx, vy, vxx, vxy, vyy) = (self.v, self.vx, self.vy, self.vxx, self.vxy, self.vyy);
        let mut w = [0.0f32; 36];

        // row 0
        w[0] = 1.0 + 2.0 * ux + ux * ux + u * uxx;
        w[1] = 2.0 * u * uxy + 2.0 * (1.0 + ux) * uy;
        w[2] = uy * uy + u * uyy;
        w[3] = 2.0 * u * (1.0 + ux);
        w[4] = 2.0 * u * uy;
        w[5] = u * u;
        // row 1
        w[6] = 0.5 * (v * uxx + 2.0 * (1.0 + ux) * vx + u * vxx);
        w[7] = 1.0 + uy * vx + ux * vy + v * uxy + u * vxy + vy + ux;
        w[8] = 0.5 * (v * uyy + 2.0 * uy * (1.0 + vy) + u * vyy);
        w[9] = v + v * ux + u * vx;
        w[10] = u + v * uy + u * vy;
        w[11] = u * v;
        // row 2
        w[12] = vx * vx + v * vxx;
        w[13] = 2.0 * v * vxy + 2.0 * vx * (1.0 + vy);
        w[14] = 1.0 + 2.0 * vy + vy * vy + v * vyy;
        w[15] = 2.0 * v * vx;
        w[16] = 2.0 * v * (1.0 + vy);
        w[17] = v * v;
        // row 3 -- the only row used to evaluate the warp along x
        w[18] = 0.5 * uxx;
        w[19] = uxy;
        w[20] = 0.5 * uyy;
        w[21] = 1.0 + ux;
        w[22] = uy;
        w[23] = u;
        // row 4 -- the only row used to evaluate the warp along y
        w[24] = 0.5 * vxx;
        w[25] = vxy;
        w[26] = 0.5 * vyy;
        w[27] = vx;
        w[28] = 1.0 + vy;
        w[29] = v;
        // row 5
        w[35] = 1.0;

        self.warp = w;
    }

    /// Recover the twelve parameters from rows 3 and 4 of the warp matrix.
    pub fn set_deformation_from_warp(&mut self) {
        let w = &self.warp;
        self.u = w[23];
        self.ux = w[21] - 1.0;
        self.uy = w[22];
        self.uxx = w[18] * 2.0;
        self.uxy = w[19];
        self.uyy = w[20] * 2.0;

        self.v = w[29];
        self.vx = w[27];
        self.vy = w[28] - 1.0;
        self.vxx = w[24] * 2.0;
        self.vxy = w[25];
        self.vyy = w[26] * 2.0;
    }

    /// Overwrite the parameters and refresh the warp matrix.
    pub fn set_deformation(&mut self, p: [f32; 12]) {
        self.u = p[0];
        self.ux = p[1];
        self.uy = p[2];
        self.uxx = p[3];
        self.uxy = p[4];
        self.uyy = p[5];
        self.v = p[6];
        self.vx = p[7];
        self.vy = p[8];
        self.vxx = p[9];
        self.vxy = p[10];
        self.vyy = p[11];
        self.set_warp();
    }

    /// Evaluate the quadratic warp at a local coordinate.
    ///
    /// Only rows 3 and 4 of the warp matrix participate, so this is much
    /// cheaper than the full 6x6 product.
    #[inline(always)]
    pub fn warp_point(&self, x: f32, y: f32) -> Point2D {
        let w = &self.warp;
        let xx = x * x;
        let xy = x * y;
        let yy = y * y;
        let nx = w[18] * xx + w[19] * xy + w[20] * yy + w[21] * x + w[22] * y + w[23];
        let ny = w[24] * xx + w[25] * xy + w[26] * yy + w[27] * x + w[28] * y + w[29];
        Point2D::new(nx, ny)
    }

    /// Inverse-compositional update `W <- W * dW^-1`.
    pub fn compose_inverse(&mut self, d: &QuadraticWarp2D) -> bool {
        let inv = match linalg::mat_inverse_general(&d.warp, 6) {
            Some(v) => v,
            None => return false,
        };
        let mut prod = [0.0f32; 36];
        for i in 0..6 {
            for k in 0..6 {
                let a = self.warp[i * 6 + k];
                if a == 0.0 {
                    continue;
                }
                for j in 0..6 {
                    prod[i * 6 + j] = a.mul_add(inv[k * 6 + j], prod[i * 6 + j]);
                }
            }
        }
        self.warp = prod;
        self.set_deformation_from_warp();
        true
    }
}

// ---------------------------------------------------------------------------
// 1st-order 3D
// ---------------------------------------------------------------------------

/// 1st-order 3D shape function for DVC.
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct AffineWarp3D {
    pub u: f32,
    pub ux: f32,
    pub uy: f32,
    pub uz: f32,
    pub v: f32,
    pub vx: f32,
    pub vy: f32,
    pub vz: f32,
    pub w: f32,
    pub wx: f32,
    pub wy: f32,
    pub wz: f32,
    /// Row-major 4x4 affine warp matrix.
    pub warp: [f32; 16],
}

impl Default for AffineWarp3D {
    fn default() -> Self {
        AffineWarp3D::from_params([0.0; 12])
    }
}

impl AffineWarp3D {
    /// Build from `[u ux uy uz v vx vy vz w wx wy wz]`.
    pub fn from_params(p: [f32; 12]) -> Self {
        let mut d = AffineWarp3D {
            u: p[0],
            ux: p[1],
            uy: p[2],
            uz: p[3],
            v: p[4],
            vx: p[5],
            vy: p[6],
            vz: p[7],
            w: p[8],
            wx: p[9],
            wy: p[10],
            wz: p[11],
            warp: [0.0; 16],
        };
        d.set_warp();
        d
    }

    #[inline(always)]
    pub fn params(&self) -> [f32; 12] {
        [
            self.u, self.ux, self.uy, self.uz, self.v, self.vx, self.vy, self.vz, self.w, self.wx,
            self.wy, self.wz,
        ]
    }

    /// Rebuild the 4x4 warp matrix from the twelve parameters.
    pub fn set_warp(&mut self) {
        self.warp = [
            1.0 + self.ux,
            self.uy,
            self.uz,
            self.u,
            self.vx,
            1.0 + self.vy,
            self.vz,
            self.v,
            self.wx,
            self.wy,
            1.0 + self.wz,
            self.w,
            0.0,
            0.0,
            0.0,
            1.0,
        ];
    }

    /// Recover the parameters from the warp matrix.
    pub fn set_deformation_from_warp(&mut self) {
        let w = &self.warp;
        self.u = w[3];
        self.ux = w[0] - 1.0;
        self.uy = w[1];
        self.uz = w[2];
        self.v = w[7];
        self.vx = w[4];
        self.vy = w[5] - 1.0;
        self.vz = w[6];
        self.w = w[11];
        self.wx = w[8];
        self.wy = w[9];
        self.wz = w[10] - 1.0;
    }

    /// Overwrite the parameters and refresh the warp matrix.
    pub fn set_deformation(&mut self, p: [f32; 12]) {
        self.u = p[0];
        self.ux = p[1];
        self.uy = p[2];
        self.uz = p[3];
        self.v = p[4];
        self.vx = p[5];
        self.vy = p[6];
        self.vz = p[7];
        self.w = p[8];
        self.wx = p[9];
        self.wy = p[10];
        self.wz = p[11];
        self.set_warp();
    }

    /// Apply the affine warp to a local coordinate.
    #[inline(always)]
    pub fn warp_point(&self, x: f32, y: f32, z: f32) -> Point3D {
        let w = &self.warp;
        Point3D::new(
            (w[0] * x + w[1] * y + w[2] * z) + w[3],
            (w[4] * x + w[5] * y + w[6] * z) + w[7],
            (w[8] * x + w[9] * y + w[10] * z) + w[11],
        )
    }

    /// Inverse-compositional update `W <- W * dW^-1` for the affine case.
    #[inline]
    pub fn compose_inverse(&mut self, d: &AffineWarp3D) -> bool {
        let inv = match linalg::affine4_inverse(&d.warp) {
            Some(v) => v,
            None => return false,
        };
        let mut prod = [0.0f32; 16];
        for i in 0..4 {
            for k in 0..4 {
                let a = self.warp[i * 4 + k];
                if a == 0.0 {
                    continue;
                }
                for j in 0..4 {
                    prod[i * 4 + j] = a.mul_add(inv[k * 4 + j], prod[i * 4 + j]);
                }
            }
        }
        self.warp = prod;
        self.set_deformation_from_warp();
        true
    }
}

// ---------------------------------------------------------------------------
// Former names
// ---------------------------------------------------------------------------

/// Former name of [`AffineWarp2D`].
///
/// "Deformation, 2D, order 1" encoded three facts, one of which (`1` as a bare
/// suffix) is not a word. `AffineWarp2D` says what the map is.
#[deprecated(since = "0.1.0", note = "renamed to `AffineWarp2D`")]
pub type Deformation2D1 = AffineWarp2D;

/// Former name of [`QuadraticWarp2D`].
#[deprecated(since = "0.1.0", note = "renamed to `QuadraticWarp2D`")]
pub type Deformation2D2 = QuadraticWarp2D;

/// Former name of [`AffineWarp3D`].
#[deprecated(since = "0.1.0", note = "renamed to `AffineWarp3D`")]
pub type Deformation3D1 = AffineWarp3D;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn warp_matches_matrix_form() {
        let d = AffineWarp2D::from_params([1.0, 0.01, 0.002, -2.0, -0.003, 0.005]);
        let p = d.warp_point(3.0, -4.0);
        let v = linalg::mat_vec::<9>(&d.warp, &[3.0, -4.0, 1.0]);
        assert!((p.x - v[0]).abs() < 1e-5);
        assert!((p.y - v[1]).abs() < 1e-5);
    }

    #[test]
    fn compose_inverse_is_identity_for_identity_increment() {
        let mut a = AffineWarp2D::from_params([2.0, 0.05, -0.01, -1.0, 0.02, 0.03]);
        let before = a;
        assert!(a.compose_inverse(&AffineWarp2D::identity()));
        assert!((a.u - before.u).abs() < 1e-6);
        assert!((a.ux - before.ux).abs() < 1e-6);
        assert!((a.vy - before.vy).abs() < 1e-6);
    }

    #[test]
    fn compose_inverse_applies_increment() {
        // (W * dW^-1) o dW == W
        let w = AffineWarp2D::from_params([1.0, 0.02, 0.01, 0.5, -0.01, 0.03]);
        let dw = AffineWarp2D::from_params([0.1, 0.005, 0.0, -0.2, 0.0, -0.004]);
        let mut composed = w;
        assert!(composed.compose_inverse(&dw));

        let (x, y) = (5.0f32, -3.0f32);
        let warped = dw.warp_point(x, y);
        let lhs = composed.warp_point(warped.x, warped.y);
        let rhs = w.warp_point(x, y);
        assert!((lhs.x - rhs.x).abs() < 1e-4, "{} vs {}", lhs.x, rhs.x);
        assert!((lhs.y - rhs.y).abs() < 1e-4, "{} vs {}", lhs.y, rhs.y);
    }

    #[test]
    fn quadratic_warp_roundtrip() {
        let p = [
            0.5, 0.01, 0.002, 0.0003, 0.0001, -0.0002, -0.4, -0.003, 0.004, 0.0001, 0.0002, 0.0003,
        ];
        let d = QuadraticWarp2D::from_params(p);
        let recovered = QuadraticWarp2D {
            warp: d.warp,
            ..Default::default()
        };
        let mut r = recovered;
        r.set_deformation_from_warp();
        for (a, b) in p.iter().zip(r.params().iter()) {
            assert!((a - b).abs() < 1e-6, "{a} vs {b}");
        }
        // The quadratic warp must reproduce `p + shape(p)`.
        let (x, y) = (2.0f32, -1.5f32);
        let got = d.warp_point(x, y);
        let expect_x = x
            + 0.5
            + 0.01 * x
            + 0.002 * y
            + 0.5 * 0.0003 * x * x
            + 0.0001 * x * y
            + 0.5 * (-0.0002) * y * y;
        assert!((got.x - expect_x).abs() < 1e-5, "{} vs {}", got.x, expect_x);
    }

    #[test]
    fn affine_3d_roundtrip() {
        let p = [
            1.0, 0.01, 0.002, 0.003, -2.0, -0.004, 0.005, 0.001, 0.7, 0.002, -0.003, 0.006,
        ];
        let d = AffineWarp3D::from_params(p);
        let mut r = AffineWarp3D {
            warp: d.warp,
            ..Default::default()
        };
        r.set_deformation_from_warp();
        for (a, b) in p.iter().zip(r.params().iter()) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    #[test]
    fn affine_3d_compose_inverse() {
        let w = AffineWarp3D::from_params([
            1.0, 0.02, 0.0, 0.01, -0.5, 0.0, 0.03, 0.0, 0.2, 0.0, 0.0, -0.02,
        ]);
        let dw = AffineWarp3D::from_params([
            0.1, 0.001, 0.0, 0.0, 0.2, 0.0, -0.002, 0.0, -0.3, 0.0, 0.001, 0.0,
        ]);
        let mut composed = w;
        assert!(composed.compose_inverse(&dw));
        let (x, y, z) = (3.0f32, -2.0, 1.5);
        let warped = dw.warp_point(x, y, z);
        let lhs = composed.warp_point(warped.x, warped.y, warped.z);
        let rhs = w.warp_point(x, y, z);
        assert!((lhs.x - rhs.x).abs() < 1e-4);
        assert!((lhs.z - rhs.z).abs() < 1e-4);
    }
}
