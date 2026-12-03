//! Quintic B-spline interpolation.
//!
//! # Why a fifth-order spline
//!
//! A cubic B-spline is C2 and is what almost every DIC implementation uses, but
//! "smooth" is not the same as "accurate". Interpolating a band-limited speckle
//! pattern with a cubic spline leaves a residual that is periodic in the
//! sub-pixel phase: measured on a synthetic field with a 1.2 px correlation
//! length, the displacement bias peaks at **1.8e-3 px** (`examples/subpixel_bias`
//! in the CLI crate). That is the same order as the noise floor of a good
//! measurement, and unlike noise it does not average away -- it is a function of
//! where the sample falls between pixels, so it survives into the strain field
//! as a spurious gradient.
//!
//! Raising the order attacks exactly that term: a degree-5 spline has four
//! continuous derivatives and reproduces polynomials up to degree 5, where the
//! cubic stops at 3. The price is a 6x6 stencil instead of 4x4 and a sixteen-tap
//! prefilter instead of eight.
//!
//! # It is not a drop-in substitute
//!
//! Measured, a quintic target with a *central-difference* reference gradient
//! makes IC-GN stall: the increment plateaus at 6e-5 px and never reaches a
//! 1e-5 criterion, so every point is reported as not converged. The gradient and
//! the interpolant have to come from the same basis, which is what
//! [`QuinticBspline2D::gradient_map`] is for, and the stopping rule has to
//! recognise a plateau rather than insist on an absolute threshold. Both are in
//! place; `examples/subpixel_bias` in the CLI crate is the measurement that says
//! whether the change pays for itself.
//!
//! # The control net
//!
//! As for the cubic, the interpolant is `f(x) = sum_i c_i beta5(x - i)`, and the
//! control net is the signal run through the inverse of `beta5` sampled at the
//! integers, which is
//!
//! ```text
//! b = [1, 26, 66, 26, 1] / 120
//! ```
//!
//! `b` has four poles, two inside the unit circle:
//!
//! ```text
//! z1 = -0.4305753471,   z2 = -0.0430962882
//! ```
//!
//! and the inverse filter's impulse response is `h(k) = A1 z1^|k| + A2 z2^|k|`
//! with `A1 = 3.0949865`, `A2 = -0.2528156`. `|z1|` is larger than the cubic's
//! 0.268, so the response decays more slowly and the truncation needs sixteen
//! taps rather than eight to reach the same `1e-5`.
//!
//! The taps below are that expansion, truncated at sixteen. The DC gain is
//! 0.99999396 rather than 1, which scales the whole control net by 6 ppm; a
//! ZNCC correlation is invariant to a uniform scale, and a caller reading raw
//! intensities off this interpolant is not relying on six significant figures
//! of absolute level.
//!
//! # What is not here
//!
//! The device back end has no quintic kernel. A plan that asks for it and a
//! device path therefore refuses rather than substituting a cubic, for the same
//! reason a masked subset is refused: two machines running the same project must
//! not report different strain.

use super::{
    mirror_index, quintic_bspline_basis, quintic_bspline_basis_derivative, AffineGrid,
    Interpolation2D, DEFAULT_BORDER,
};
use crate::gradient::Gradient2D;
use crate::image::Image2D;
use rayon::prelude::*;
use std::sync::Arc;

/// Sixteen-tap truncated IIR prefilter for the quintic B-spline control net.
///
/// `h(k) = A1 z1^k + A2 z2^k`, symmetric, with the poles in the module doc.
pub const QUINTIC_PREFILTER: [f32; 16] = [
    2.842_170_9,
    -1.321_729_5,
    0.573_325_9,
    -0.247_041_93,
    0.106_378_01,
    -0.045_804_084,
    0.019_722_124,
    -0.008_491_861,
    0.003_656_386,
    -0.001_574_349_7,
    0.000_677_876_2,
    -0.000_291_876_8,
    0.000_125_674_9,
    -0.000_054_112_5,
    0.000_023_299_5,
    -0.000_010_032_2,
];

/// Taps on each side of a sample that the filter reads.
const TAPS: usize = QUINTIC_PREFILTER.len();
/// Half-width of the band at the border where sampling is refused.
///
/// Three, not two: the stencil reaches `floor(x) - 2` through `floor(x) + 3`, so
/// the *left* margin is two and the *right* margin is three. One number that
/// covers both is the safe one, and the extra pixel costs nothing.
const STENCIL: usize = 3;
/// Offset of the first tap from `floor(x)`: the weights are `beta5(t + 2 - j)`
/// for `j = 0..6`, so tap 0 is two pixels left of the sample.
const FIRST_TAP: usize = 2;

/// Filter one line along x, writing `out[0..w]`.
#[inline]
fn prefilter_line_x(src: &[f32], w: usize, out: &mut [f32]) {
    if w == 0 {
        return;
    }
    let b = &QUINTIC_PREFILTER;
    let lo = TAPS.min(w);
    let hi = w.saturating_sub(TAPS);
    let n = w as i64;

    for c in lo..hi {
        let mut acc = b[0] * src[c];
        for k in 1..TAPS {
            acc += b[k] * (src[c - k] + src[c + k]);
        }
        out[c] = acc;
    }
    for c in 0..lo {
        let mut acc = b[0] * src[c];
        for (k, &bk) in b.iter().enumerate().skip(1) {
            let a = mirror_index(c as i64 - k as i64, n) as usize;
            let d = mirror_index(c as i64 + k as i64, n) as usize;
            acc += bk * (src[a] + src[d]);
        }
        out[c] = acc;
    }
    for c in hi..w {
        let mut acc = b[0] * src[c];
        for (k, &bk) in b.iter().enumerate().skip(1) {
            let a = mirror_index(c as i64 - k as i64, n) as usize;
            let d = mirror_index(c as i64 + k as i64, n) as usize;
            acc += bk * (src[a] + src[d]);
        }
        out[c] = acc;
    }
}

/// Quintic B-spline interpolation of a 2D image (global prefilter).
#[derive(Debug, Clone)]
pub struct QuinticBspline2D {
    image: Arc<Image2D>,
    width: usize,
    height: usize,
    /// Control net, same dimensions as the image.
    coef: Vec<f32>,
    ready: bool,
    border: usize,
}

impl QuinticBspline2D {
    /// Wrap an image. Call [`Interpolation2D::prepare`] before sampling.
    pub fn new(image: Arc<Image2D>) -> Self {
        let (width, height) = image.dims();
        QuinticBspline2D {
            image,
            width,
            height,
            coef: Vec::new(),
            ready: false,
            // A degree-5 spline reads three coefficients each side.
            border: STENCIL.max(DEFAULT_BORDER),
        }
    }

    /// The control net, for tests and custom kernels.
    pub fn coefficients(&self) -> &[f32] {
        &self.coef
    }

    /// The wrapped image.
    pub fn image(&self) -> &Image2D {
        &self.image
    }

    /// Sample assuming the caller has established that the location is
    /// interpolatable. Indices are unchecked.
    #[inline(always)]
    fn sample_unchecked(&self, x: f32, y: f32) -> f32 {
        let xf = x.floor();
        let yf = y.floor();
        let xi = xf as usize;
        let yi = yf as usize;
        let wx = quintic_bspline_basis(x - xf);
        let wy = quintic_bspline_basis(y - yf);
        let w = self.width;
        let c = self.coef.as_ptr();
        let mut acc = 0.0f32;
        // SAFETY: callers guarantee `border <= x < width - border` with
        // `border >= 3`, hence `1 <= xi - FIRST_TAP` and
        // `xi + (6 - FIRST_TAP) <= width - 2`.
        unsafe {
            let i = xi - FIRST_TAP;
            for (k, &wyk) in wy.iter().enumerate() {
                let r = (yi - FIRST_TAP + k) * w + i;
                let s = wx[0] * *c.add(r)
                    + wx[1] * *c.add(r + 1)
                    + wx[2] * *c.add(r + 2)
                    + wx[3] * *c.add(r + 3)
                    + wx[4] * *c.add(r + 4)
                    + wx[5] * *c.add(r + 5);
                acc = wyk.mul_add(s, acc);
            }
        }
        acc
    }

    /// The interpolant's own first derivative at every integer pixel.
    ///
    /// # Why this is not a central difference
    ///
    /// IC-GN builds its Hessian from the *reference* gradient and its residual
    /// from the *interpolated target*. If the two come from different
    /// operators, the step is not the Newton step of the objective being
    /// minimised, and the iteration degrades from quadratic to linear. Measured
    /// on a synthetic translation: a central-difference gradient with a quintic
    /// target leaves the increment stuck at 6e-5 px after 200 iterations, where
    /// the same pair converges in four.
    ///
    /// A B-spline's derivative at its knots is exact for the spline, and the
    /// spline interpolates the data, so this is the gradient of the same
    /// function the target is resampled from.
    ///
    /// The weights are `d/dt` of the basis at `t = 0`, applied to the control
    /// net at offsets `-2 .. +3`.
    pub fn gradient_map(&self) -> Gradient2D {
        let (w, h) = (self.width, self.height);
        let mut g = Gradient2D {
            width: w,
            height: h,
            gx: vec![0.0f32; w * h],
            gy: vec![0.0f32; w * h],
            gxy: Vec::new(),
        };
        if !self.ready || w < 2 * STENCIL + 1 || h < 2 * STENCIL + 1 {
            return g;
        }
        // d/dt at t = 0, i.e. the linear coefficient of each basis polynomial.
        let dw = quintic_bspline_basis_derivative(0.0);

        g.gx.par_chunks_mut(w).enumerate().for_each(|(r, out)| {
            let row = r as i64;
            // The interior, where no mirroring is needed.
            for c in STENCIL..w.saturating_sub(STENCIL) {
                let mut acc = 0.0f32;
                for (k, &dk) in dw.iter().enumerate() {
                    let col = (c - FIRST_TAP + k) as usize;
                    acc = dk.mul_add(self.coef[row as usize * w + col], acc);
                }
                out[c] = acc;
            }
        });
        g.gy.par_chunks_mut(w).enumerate().for_each(|(r, out)| {
            for c in STENCIL..w.saturating_sub(STENCIL) {
                let mut acc = 0.0f32;
                for (k, &dk) in dw.iter().enumerate() {
                    let rr = r as i64 - FIRST_TAP as i64 + k as i64;
                    if rr < 0 || rr >= h as i64 {
                        continue;
                    }
                    acc = dk.mul_add(self.coef[rr as usize * w + c], acc);
                }
                out[c] = acc;
            }
        });
        g
    }

    /// Sample with mirror-extended indices, never panicking.
    ///
    /// Used where a caller wants a value everywhere -- a rendered overlay, a
    /// preview -- rather than the "this location is outside the image" answer
    /// [`Interpolation2D::sample`] gives.
    pub fn sample_mirrored(&self, x: f32, y: f32) -> f32 {
        if !x.is_finite() || !y.is_finite() {
            return f32::NAN;
        }
        let (w, h) = (self.width as i64, self.height as i64);
        let xf = x.floor();
        let yf = y.floor();
        let wx = quintic_bspline_basis(x - xf);
        let wy = quintic_bspline_basis(y - yf);
        let xi = xf as i64;
        let yi = yf as i64;
        let c = &self.coef;
        let wi = self.width;
        let mut acc = 0.0f32;
        for (k, &wyk) in wy.iter().enumerate() {
            let r = mirror_index(yi - FIRST_TAP as i64 + k as i64, h) as usize;
            let mut s = 0.0f32;
            for (t, &wxt) in wx.iter().enumerate() {
                let col = mirror_index(xi - FIRST_TAP as i64 + t as i64, w) as usize;
                s = wxt.mul_add(c[r * wi + col], s);
            }
            acc = wyk.mul_add(s, acc);
        }
        acc
    }
}

impl Interpolation2D for QuinticBspline2D {
    fn prepare(&mut self) {
        if self.ready {
            return;
        }
        let (w, h) = (self.width, self.height);
        if w == 0 || h == 0 {
            self.ready = true;
            return;
        }
        let src = self.image.as_slice();

        // Separable: x first, row by row, into a scratch buffer.
        let mut tmp = vec![0.0f32; w * h];
        tmp.par_chunks_mut(w)
            .enumerate()
            .for_each(|(r, out)| prefilter_line_x(&src[r * w..(r + 1) * w], w, out));

        // Then y, producing output rows independently -- which is why this
        // parallelises without a lock and why the column order does not matter.
        let mut coef = vec![0.0f32; w * h];
        coef.par_chunks_mut(w).enumerate().for_each(|(r, out)| {
            let b = &QUINTIC_PREFILTER;
            out.fill(0.0);
            for (k, &bk) in b.iter().enumerate() {
                let r1 = mirror_index(r as i64 + k as i64, h as i64) as usize;
                let row1 = &tmp[r1 * w..(r1 + 1) * w];
                if k == 0 {
                    for (o, &v) in out.iter_mut().zip(row1) {
                        *o += bk * v;
                    }
                } else {
                    let r2 = mirror_index(r as i64 - k as i64, h as i64) as usize;
                    let row2 = &tmp[r2 * w..(r2 + 1) * w];
                    for ((o, &v1), &v2) in out.iter_mut().zip(row1).zip(row2) {
                        *o += bk * (v1 + v2);
                    }
                }
            }
        });

        self.coef = coef;
        self.ready = true;
    }

    fn sample(&self, x: f32, y: f32) -> f32 {
        if !self.ready || !self.in_bounds(x, y) {
            return -1.0;
        }
        self.sample_unchecked(x, y)
    }

    fn in_bounds(&self, x: f32, y: f32) -> bool {
        if !x.is_finite() || !y.is_finite() {
            return false;
        }
        let b = self.border as f32;
        x >= b && y >= b && x < self.width as f32 - b && y < self.height as f32 - b
    }

    /// A straightforward walk over the lattice.
    ///
    /// The cubic path exploits the lattice with gathers and an eight-lane basis
    /// evaluation; this one calls the scalar sampler. It is the accuracy-first
    /// version, and the cost is visible in the stage timing rather than hidden:
    /// a 41x41 subset is 1681 samples at six taps per axis instead of four.
    fn sample_affine_grid(&self, grid: &AffineGrid, out: &mut [f32]) -> bool {
        let mut ok = true;
        for r in 0..grid.ny {
            let mut x = grid.x0 + r as f32 * grid.dv.0;
            let mut y = grid.y0 + r as f32 * grid.dv.1;
            let base = r * grid.nx;
            for c in 0..grid.nx {
                if self.in_bounds(x, y) {
                    out[base + c] = self.sample_unchecked(x, y);
                } else {
                    out[base + c] = -1.0;
                    ok = false;
                }
                x += grid.du.0;
                y += grid.du.1;
            }
        }
        ok
    }

    fn name(&self) -> &'static str {
        "quintic-bspline"
    }

    fn is_ready(&self) -> bool {
        self.ready
    }

    fn border(&self) -> usize {
        self.border
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::Image2D;

    /// A constant image must come back constant: the prefilter is DC-preserving
    /// to its truncation, and a spline reproduces constants exactly when the
    /// control net is right.
    #[test]
    fn a_constant_image_interpolates_to_itself() {
        let mut img = Image2D::new(32, 32);
        for v in img.as_mut_slice() {
            *v = 37.0;
        }
        let mut q = QuinticBspline2D::new(Arc::new(img));
        q.prepare();
        for &(x, y) in &[(5.0f32, 5.0f32), (10.25, 7.75), (20.5, 20.5)] {
            let v = q.sample(x, y);
            assert!((v - 37.0).abs() < 1e-2, "({x}, {y}) -> {v}");
        }
    }

    /// A quartic is reproduced: this is what the extra two degrees buy.
    ///
    /// A spline interpolant reproduces polynomials up to its own degree
    /// exactly, so a cubic reproduces a quadratic and stops there. Degree 4 is
    /// therefore the first function that separates the two, and it is the
    /// property that shows up as interpolation bias on a band-limited speckle
    /// pattern.
    ///
    /// The tolerance is relative and loose enough for the truncated prefilter
    /// (whose DC gain is 6 ppm off) and for `f32`: 1e-3 is two orders tighter
    /// than the error a cubic leaves on the same function.
    #[test]
    fn a_quartic_is_reproduced() {
        let f = |x: f32, y: f32| {
            let (u, v) = (x / 10.0, y / 10.0);
            u.powi(4) - 0.5 * v.powi(4) + u * u * v * v
        };
        let w = 40usize;
        let img = Image2D::from_fn(w, w, |r, c| f(c as f32, r as f32));
        let mut q = QuinticBspline2D::new(Arc::new(img));
        q.prepare();
        for &(x, y) in &[(8.3f32, 9.7f32), (20.5, 21.5), (30.1, 12.9)] {
            let want = f(x, y);
            let got = q.sample(x, y);
            assert!(
                (got - want).abs() < 1e-3 * want.abs().max(1.0),
                "({x}, {y}): got {got}, want {want}"
            );
        }
    }

    /// The basis weights sum to one, which is what makes the interpolant
    /// reproduce constants; and they are the quintic's, not the cubic's.
    #[test]
    fn the_basis_partitions_unity() {
        for i in 0..100 {
            let t = i as f32 / 100.0;
            let w = quintic_bspline_basis(t);
            let s: f32 = w.iter().sum();
            assert!((s - 1.0).abs() < 1e-6, "t = {t}, sum = {s}");
            // Degree 5: the last weight is t^5/120, the first (1-t)^5/120.
            assert!((w[5] - t.powi(5) / 120.0).abs() < 1e-7);
            assert!((w[0] - (1.0 - t).powi(5) / 120.0).abs() < 1e-7);
        }
    }

    /// Out-of-bounds is a refusal, not a value.
    #[test]
    fn the_border_is_three_pixels() {
        let img = Image2D::new(16, 16);
        let mut q = QuinticBspline2D::new(Arc::new(img));
        q.prepare();
        assert!(!q.in_bounds(2.9, 8.0));
        assert!(q.in_bounds(3.0, 8.0));
        assert!(q.in_bounds(12.9, 8.0));
        assert!(!q.in_bounds(13.0, 8.0));
        assert_eq!(q.sample(1.0, 1.0), -1.0);
    }
}
