//! Interpolation of image intensities at sub-pixel locations.
//!
//! Sub-pixel interpolation dominates the runtime of iterative DIC, so the trait
//! is designed around *batched* sampling: the IC-GN loop always needs a whole
//! warped subset at once, and the warp of a 1st-order shape function is affine,
//! which means the sample locations form a lattice that can be walked
//! incrementally.
//!
//! Two families of implementation are provided:
//!
//! | Type | Memory | Accuracy | Notes |
//! |------|--------|----------|-------|
//! | [`Bilinear2D`] | 4 B/px | low | fast initial guess / FFTCC refinement |
//! | [`Bspline2D`] | 4 B/px | exact cubic B-spline | **default**; separable global prefilter |
//! | [`LocalBspline2D`] | 64 B/px | compatible with published results | local `BC` inversion, for reproducing the original implementation numbers |
//!
//! The cubic B-spline is the interpolant of choice for DIC (Pan et al.,
//! *Theor. Appl. Mech. Lett.* 6(3), 2016).  Both B-spline variants are C2
//! continuous, which is what keeps the Gauss-Newton iteration well behaved.

pub mod affine_simd;
pub mod bilinear;
pub mod bspline;
pub mod local_bspline;
pub mod quintic;

pub use bilinear::{Bilinear2D, Bilinear3D};
pub use bspline::{Bspline2D, TricubicBspline};
pub use local_bspline::LocalBspline2D;
pub use quintic::QuinticBspline2D;

/// Half-width of the band at an image border where sub-pixel sampling is
/// refused.
///
/// A cubic B-spline evaluated at `x` reads control points `floor(x) - 1`
/// through `floor(x) + 2`, so the outermost two samples on each axis have no
/// complete stencil.  Every interpolator here refuses those locations and
/// returns a negative sentinel -- but the sentinel is not a reliable *test*,
/// because a valid sample can be negative too: the cubic B-spline undershoots
/// below zero on hard-edged 8-bit speckle.  A caller that needs to know whether
/// a location is sampleable must ask [`Interpolation2D::in_bounds`].
///
/// The consequence for a caller is easy to get wrong, so it is worth stating:
/// **a POI needs `subset_radius + |shift| + DEFAULT_BORDER` of margin from
/// every edge, not `subset_radius + |shift|`.**  A grid that ignores the extra
/// two pixels does not fail loudly -- the affected POIs simply come back with
/// `ZNCC = -3`.
///
/// [`Dic2DPlan::edge_margin`]: https://docs.rs/hicorr/latest/hicorr/pipeline/struct.Dic2DPlan.html#method.edge_margin
pub const DEFAULT_BORDER: usize = 2;

/// A lattice of sample locations produced by an affine warp.
///
/// ```text
/// x(r, c) = x0 + c * du.x + r * dv.x
/// y(r, c) = y0 + c * du.y + r * dv.y
/// ```
///
/// For a 1st-order shape function with warp matrix `W` and subset centre `C`:
///
/// ```text
/// x0 = C.x - rx*W[0] - ry*W[1] + W[2]     du = (W[0], W[3])
/// y0 = C.y - rx*W[3] - ry*W[4] + W[5]     dv = (W[1], W[4])
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AffineGrid {
    pub x0: f32,
    pub y0: f32,
    /// Step applied per column.
    pub du: (f32, f32),
    /// Step applied per row.
    pub dv: (f32, f32),
    pub nx: usize,
    pub ny: usize,
}

impl AffineGrid {
    /// Build the lattice that the 1st-order 2D warp `warp` traces over a subset
    /// of `nx` x `ny` samples centred at `center`.
    #[inline]
    pub fn from_warp_2d1(center: (f32, f32), warp: &[f32; 9], nx: usize, ny: usize) -> Self {
        let rx = ((nx - 1) / 2) as f32;
        let ry = ((ny - 1) / 2) as f32;
        AffineGrid {
            x0: center.0 - rx * warp[0] - ry * warp[1] + warp[2],
            y0: center.1 - rx * warp[3] - ry * warp[4] + warp[5],
            du: (warp[0], warp[3]),
            dv: (warp[1], warp[4]),
            nx,
            ny,
        }
    }

    /// The four corner samples, used for a cheap bounding-box test.
    #[inline]
    pub fn bounds(&self) -> (f32, f32, f32, f32) {
        let (mut min_x, mut max_x) = (f32::INFINITY, f32::NEG_INFINITY);
        let (mut min_y, mut max_y) = (f32::INFINITY, f32::NEG_INFINITY);
        let w = (self.nx.saturating_sub(1)) as f32;
        let h = (self.ny.saturating_sub(1)) as f32;
        for &(c, r) in &[(0.0f32, 0.0f32), (w, 0.0), (0.0, h), (w, h)] {
            let x = self.x0 + c * self.du.0 + r * self.dv.0;
            let y = self.y0 + c * self.du.1 + r * self.dv.1;
            min_x = min_x.min(x);
            max_x = max_x.max(x);
            min_y = min_y.min(y);
            max_y = max_y.max(y);
        }
        (min_x, max_x, min_y, max_y)
    }

    /// Total number of samples.
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.nx * self.ny
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Sampling of a 2D image at arbitrary sub-pixel coordinates.
pub trait Interpolation2D: Send + Sync {
    /// Precompute whatever lookup structure the implementation needs.
    fn prepare(&mut self);

    /// Interpolate the intensity at `(x, y)`.
    ///
    /// Returns a negative value when the location cannot be interpolated
    /// (outside the valid region, or non-finite), exactly like the original implementation.
    ///
    /// # The sentinel is ambiguous
    ///
    /// A negative *value* is not the same thing as a refused *location*. A
    /// cubic B-spline of hard-edged 8-bit speckle undershoots below zero in the
    /// dark fringes, so a sample that is perfectly valid can come back negative.
    /// A caller that has to tell "this subset left the image" from "this pixel
    /// is dark" must ask [`Interpolation2D::in_bounds`] first and treat the
    /// value as a value; the sign test is only safe where a negative intensity
    /// cannot occur, which is not a property this trait can promise.
    fn sample(&self, x: f32, y: f32) -> f32;

    /// Whether `(x, y)` lies inside the region this interpolant can sample.
    ///
    /// The predicate is exactly the one [`Interpolation2D::sample`] uses to
    /// decide whether to return its sentinel, exposed separately so that a
    /// negative interpolated intensity cannot be mistaken for an out-of-bounds
    /// coordinate.
    fn in_bounds(&self, x: f32, y: f32) -> bool;

    /// Sample eight arbitrary locations at once.
    ///
    /// [`Interpolation2D::sample_affine_grid`] exploits the fact that a
    /// first-order warp traces a *lattice*: eight consecutive columns share one
    /// `floor(y)` and their four taps are four adjacent coefficients, so the
    /// resample vectorises into gathers. A **quadratic** warp does not trace a
    /// lattice, so the second-order solvers call [`Interpolation2D::sample`]
    /// once per pixel and are otherwise entirely scalar -- which is why
    /// `Icgn2D2` measured 3.5 s where the first-order stage took 0.3 s on the
    /// same points.
    ///
    /// The stencil still vectorises: the four taps of one stencil row are four
    /// *adjacent* coefficients, so eight lanes cost four gathers per row and
    /// sixteen in total, against sixteen scalar loads and two basis evaluations
    /// per sample on the scalar path.
    ///
    /// Returns `false` if any of the eight is outside the interpolatable
    /// region, in which case the entries hold the usual negative sentinel and
    /// the caller must reject the point. The default implementation is eight
    /// calls to [`Interpolation2D::sample`]; implementations with a vector path
    /// override it.
    fn sample_batch8(&self, xs: &[f32; 8], ys: &[f32; 8], out: &mut [f32; 8]) -> bool {
        let mut ok = true;
        for i in 0..8 {
            if !self.in_bounds(xs[i], ys[i]) {
                ok = false;
            }
            out[i] = self.sample(xs[i], ys[i]);
        }
        ok
    }

    /// Sample a whole affine lattice.
    ///
    /// `out[r * grid.nx + c]` receives the value at `grid` position `(r, c)`.
    /// Returns `false` if any sample was out of range, in which case those
    /// entries hold a negative sentinel.
    fn sample_affine_grid(&self, grid: &AffineGrid, out: &mut [f32]) -> bool;

    /// Human-readable name, used in diagnostics and the CLI.
    fn name(&self) -> &'static str;

    /// True once [`Interpolation2D::prepare`] has run.
    fn is_ready(&self) -> bool;

    /// Half-width of the band at the image border where sampling is refused.
    fn border(&self) -> usize {
        DEFAULT_BORDER
    }
}

/// Sampling of a 3D volume at arbitrary sub-voxel coordinates.
pub trait Interpolation3D: Send + Sync {
    fn prepare(&mut self);
    fn sample(&self, x: f32, y: f32, z: f32) -> f32;

    /// Whether `(x, y, z)` lies inside the region this interpolant can sample.
    ///
    /// See [`Interpolation2D::in_bounds`] for why the sign of [`sample`] is not
    /// a bounds test.
    ///
    /// [`sample`]: Interpolation3D::sample
    fn in_bounds(&self, x: f32, y: f32, z: f32) -> bool;

    fn name(&self) -> &'static str;
    fn is_ready(&self) -> bool;
    fn border(&self) -> usize {
        DEFAULT_BORDER
    }
}

/// The four cubic B-spline basis weights for a fractional coordinate in `[0, 1)`.
///
/// `w[0..4]` multiply the samples at `floor(x) - 1 .. floor(x) + 2`.
#[inline(always)]
pub fn cubic_bspline_basis(t: f32) -> [f32; 4] {
    const SIXTH: f32 = 1.0 / 6.0;
    let t2 = t * t;
    let t3 = t2 * t;
    [
        SIXTH * (1.0 - t * (3.0 - t * (3.0 - t))),
        SIXTH * (4.0 - t2 * (6.0 - 3.0 * t)),
        SIXTH * (1.0 + t * (3.0 + t * (3.0 - 3.0 * t))),
        SIXTH * t3,
    ]
}

/// Derivatives of the four cubic B-spline basis functions, `d/dt`.
#[inline(always)]
pub fn cubic_bspline_basis_derivative(t: f32) -> [f32; 4] {
    const SIXTH: f32 = 1.0 / 6.0;
    let t2 = t * t;
    [
        SIXTH * (-3.0 + t * (6.0 - 3.0 * t)),
        SIXTH * (-12.0 * t + 9.0 * t2),
        SIXTH * (3.0 + t * (6.0 - 9.0 * t)),
        SIXTH * (3.0 * t2),
    ]
}

/// The six quintic B-spline basis weights for a fractional coordinate in
/// `[0, 1)`.
///
/// `w[0..6]` multiply the samples at `floor(x) - 2 .. floor(x) + 3`.
///
/// Degree 5, so the interpolant has four continuous derivatives and reproduces
/// quadratics exactly -- which is the property the cubic does not have. The
/// polynomials are the truncated-power expansion of `beta5` on `[0, 1)`, and
/// `w[0] = (1-t)^5/120`, `w[5] = t^5/120` fall out of it.
#[inline(always)]
pub fn quintic_bspline_basis(t: f32) -> [f32; 6] {
    let c = QUINTIC_COEFFICIENTS;
    let mut out = [0.0f32; 6];
    for (o, row) in out.iter_mut().zip(c.iter()) {
        *o = row[5]
            .mul_add(t, row[4])
            .mul_add(t, row[3])
            .mul_add(t, row[2])
            .mul_add(t, row[1])
            .mul_add(t, row[0]);
    }
    out
}

/// Derivatives of the six quintic B-spline basis functions, `d/dt`.
///
/// Needed to build a steepest-descent image from the *interpolant's own*
/// gradient rather than from a finite difference of the image, so that the
/// reference and target sides of IC-GN use the same basis.
#[inline(always)]
pub fn quintic_bspline_basis_derivative(t: f32) -> [f32; 6] {
    let c = QUINTIC_COEFFICIENTS;
    let mut out = [0.0f32; 6];
    for (o, row) in out.iter_mut().zip(c.iter()) {
        *o = (5.0 * row[5])
            .mul_add(t, 4.0 * row[4])
            .mul_add(t, 3.0 * row[3])
            .mul_add(t, 2.0 * row[2])
            .mul_add(t, row[1]);
    }
    out
}

/// Polynomial coefficients of the six quintic basis weights, `t^0 .. t^5`.
///
/// Derived once from `beta5(x) = (1/120) sum_k (-1)^k C(6,k) (x + 3 - k)_+^5`
/// by expanding `beta5(t + 2 - j)` on `[0, 1)`. Kept as data rather than as
/// piecewise branches so that the two functions above cannot disagree about
/// which branch a coordinate falls in.
const QUINTIC_COEFFICIENTS: [[f32; 6]; 6] = [
    [
        1.0 / 120.0,
        -1.0 / 24.0,
        1.0 / 12.0,
        -1.0 / 12.0,
        1.0 / 24.0,
        -1.0 / 120.0,
    ],
    [
        13.0 / 60.0,
        -5.0 / 12.0,
        1.0 / 6.0,
        1.0 / 6.0,
        -1.0 / 6.0,
        1.0 / 24.0,
    ],
    [11.0 / 20.0, 0.0, -0.5, 0.0, 0.25, -1.0 / 12.0],
    [
        13.0 / 60.0,
        5.0 / 12.0,
        1.0 / 6.0,
        -1.0 / 6.0,
        -1.0 / 6.0,
        1.0 / 12.0,
    ],
    [
        1.0 / 120.0,
        1.0 / 24.0,
        1.0 / 12.0,
        1.0 / 12.0,
        1.0 / 24.0,
        -1.0 / 24.0,
    ],
    [0.0, 0.0, 0.0, 0.0, 0.0, 1.0 / 120.0],
];

/// Whole-sample-symmetric ("mirror") index wrap used at the image border.
///
/// `-1 -> 1`, `n -> n-2`, and so on -- the boundary condition under which the
/// cubic B-spline prefilter is exact.
#[inline(always)]
pub fn mirror_index(i: i64, n: i64) -> i64 {
    if n <= 1 {
        return 0;
    }
    let period = 2 * n - 2;
    let mut k = i % period;
    if k < 0 {
        k += period;
    }
    if k >= n {
        k = period - k;
    }
    k
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basis_partition_of_unity() {
        for i in 0..=100 {
            let t = i as f32 / 100.0;
            let w = cubic_bspline_basis(t);
            let s: f32 = w.iter().sum();
            assert!((s - 1.0).abs() < 1e-6, "t = {t}, sum = {s}");
        }
    }

    #[test]
    fn basis_reproduces_samples_at_integers() {
        let w = cubic_bspline_basis(0.0);
        assert!((w[0] - 1.0 / 6.0).abs() < 1e-7);
        assert!((w[1] - 4.0 / 6.0).abs() < 1e-7);
        assert!((w[2] - 1.0 / 6.0).abs() < 1e-7);
        assert!(w[3].abs() < 1e-7);
    }

    #[test]
    fn basis_derivative_matches_finite_difference() {
        let h = 1e-4f32;
        for i in 0..=99 {
            let t = i as f32 / 100.0;
            let d = cubic_bspline_basis_derivative(t);
            let a = cubic_bspline_basis(t + h);
            let b = cubic_bspline_basis(t - h);
            for j in 0..4 {
                let fd = (a[j] - b[j]) / (2.0 * h);
                assert!((d[j] - fd).abs() < 1e-2, "t={t} j={j} {} vs {}", d[j], fd);
            }
        }
    }

    #[test]
    fn mirror_index_wraps_symmetrically() {
        assert_eq!(mirror_index(-1, 5), 1);
        assert_eq!(mirror_index(-2, 5), 2);
        assert_eq!(mirror_index(5, 5), 3);
        assert_eq!(mirror_index(6, 5), 2);
        assert_eq!(mirror_index(4, 5), 4);
        assert_eq!(mirror_index(0, 5), 0);
        assert_eq!(mirror_index(9, 5), 1);
        assert_eq!(mirror_index(-9, 5), 1);
        assert_eq!(mirror_index(3, 1), 0);
    }

    #[test]
    fn affine_grid_from_warp_matches_manual_warp() {
        use crate::deformation::AffineWarp2D;
        let d = AffineWarp2D::from_params([1.5, 0.02, -0.01, -2.5, 0.03, 0.005]);
        let (rx, ry) = (3i32, 2i32);
        let grid = AffineGrid::from_warp_2d1(
            (10.0, 20.0),
            &d.warp,
            (2 * rx + 1) as usize,
            (2 * ry + 1) as usize,
        );
        for r in 0..grid.ny {
            for c in 0..grid.nx {
                let xl = c as f32 - rx as f32;
                let yl = r as f32 - ry as f32;
                let expect = d.warp_point(xl, yl);
                let got_x = grid.x0 + c as f32 * grid.du.0 + r as f32 * grid.dv.0;
                let got_y = grid.y0 + c as f32 * grid.du.1 + r as f32 * grid.dv.1;
                assert!((got_x - (10.0 + expect.x)).abs() < 1e-3, "x {got_x}");
                assert!((got_y - (20.0 + expect.y)).abs() < 1e-3, "y {got_y}");
            }
        }
    }
}
