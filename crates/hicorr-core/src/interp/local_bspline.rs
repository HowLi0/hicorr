//! Local bicubic B-spline interpolation, for reproducing published results.
//!
//! For every 4x4 pixel
//! neighbourhood the control net is obtained by inverting the B-spline
//! collocation matrix under a local mirror assumption, giving a 4x4 polynomial
//! coefficient block per pixel (`BC = B * C` in Pan et al. 2016).
//!
//! Cost: **64 bytes per pixel** of coefficients (a 5 MP camera needs 320 MB)
//! and 128 multiply-adds per pixel to build them, versus 4 bytes/px and ~30
//! flops for [`Bspline2D`](super::Bspline2D).  It is provided so that published
//! The original implementation results can be reproduced bit-for-bit; prefer `Bspline2D` for new
//! work.
//!
//! Two micro-optimisations over the original implementation, both exact:
//!
//! * the 64 multiply-adds of `BC * Q * BC^T` are evaluated as two 4x4 passes
//!   (128 ops) instead of the naive quadruple loop (256 ops);
//! * the coefficient block is stored contiguously per pixel, so evaluation
//!   touches a single cache line.

use super::{AffineGrid, Interpolation2D};
use crate::image::Image2D;
use rayon::prelude::*;
use std::sync::Arc;

/// `BC = B * C`, the 4x4 matrix that maps image samples to polynomial
/// coefficients (the original implementation's `BC_MATRIX`, scaled by 1/336).
const BC: [[f32; 4]; 4] = [
    [-144.0 / 336.0, 384.0 / 336.0, -384.0 / 336.0, 144.0 / 336.0],
    [342.0 / 336.0, -702.0 / 336.0, 450.0 / 336.0, -90.0 / 336.0],
    [-198.0 / 336.0, -18.0 / 336.0, 270.0 / 336.0, -54.0 / 336.0],
    [0.0, 1.0, 0.0, 0.0],
];

/// Bicubic B-spline interpolation using the original implementation's local coefficient scheme.
#[derive(Debug, Clone)]
pub struct LocalBspline2D {
    image: Arc<Image2D>,
    width: usize,
    height: usize,
    /// 16 coefficients per pixel, `coef[pixel * 16 + k * 4 + l]`.
    coef: Vec<f32>,
    ready: bool,
}

impl LocalBspline2D {
    pub fn new(image: Arc<Image2D>) -> Self {
        let (width, height) = image.dims();
        LocalBspline2D {
            image,
            width,
            height,
            coef: Vec::new(),
            ready: false,
        }
    }

    /// The raw 4x4 coefficient blocks.
    pub fn coefficients(&self) -> &[f32] {
        &self.coef
    }

    /// Build the coefficient block for a single pixel `(r, c)`.
    #[inline]
    fn build_block(src: &[f32], w: usize, r: usize, c: usize) -> [f32; 16] {
        // Gather the 4x4 neighbourhood.
        let mut q = [[0.0f32; 4]; 4];
        for (n, qn) in q.iter_mut().enumerate() {
            let base = (r - 1 + n) * w + c - 1;
            qn.copy_from_slice(&src[base..base + 4]);
        }

        // t[l][n] = sum_m BC[l][m] * q[n][m]
        let mut t = [[0.0f32; 4]; 4];
        for (l, tl) in t.iter_mut().enumerate() {
            let bc = &BC[l];
            for (n, qn) in q.iter().enumerate() {
                tl[n] = bc[0] * qn[0] + bc[1] * qn[1] + bc[2] * qn[2] + bc[3] * qn[3];
            }
        }

        // p[k][l] = sum_n BC[k][n] * t[l][n]; store as coefficient[k][l] = p[3-k][3-l]
        let mut out = [0.0f32; 16];
        for k in 0..4 {
            let bc = &BC[k];
            for l in 0..4 {
                let tl = &t[l];
                let p = bc[0] * tl[0] + bc[1] * tl[1] + bc[2] * tl[2] + bc[3] * tl[3];
                out[(3 - k) * 4 + (3 - l)] = p;
            }
        }
        out
    }

    /// Evaluate the polynomial block at fractional offsets in `[0, 1)`.
    #[inline(always)]
    fn eval_block(block: &[f32], xd: f32, yd: f32) -> f32 {
        // Horner in x for each of the four y-powers, then Horner in y.
        let mut rows = [0.0f32; 4];
        for (k, row) in rows.iter_mut().enumerate() {
            let b = &block[k * 4..k * 4 + 4];
            *row = ((b[3] * xd + b[2]) * xd + b[1]) * xd + b[0];
        }
        ((rows[3] * yd + rows[2]) * yd + rows[1]) * yd + rows[0]
    }
}

impl Interpolation2D for LocalBspline2D {
    fn prepare(&mut self) {
        let (w, h) = (self.width, self.height);
        if w < 5 || h < 5 {
            self.ready = false;
            return;
        }
        let src = self.image.as_slice();
        self.coef.resize(w * h * 16, 0.0);
        // Only rows 1..h-2 need coefficients; the rest stay zero and are never
        // read because `sample` rejects locations outside that band.
        let coef = &mut self.coef;
        coef.par_chunks_mut(w * 16)
            .enumerate()
            .for_each(|(r, row_out)| {
                if r == 0 || r + 2 >= h {
                    return;
                }
                for c in 1..w - 2 {
                    let block = Self::build_block(src, w, r, c);
                    row_out[c * 16..c * 16 + 16].copy_from_slice(&block);
                }
            });
        self.ready = true;
    }

    #[inline]
    fn sample(&self, x: f32, y: f32) -> f32 {
        if !self.in_bounds(x, y) {
            return -1.0;
        }
        let xf = x.floor();
        let yf = y.floor();
        let xi = xf as usize;
        let yi = yf as usize;
        let base = (yi * self.width + xi) * 16;
        Self::eval_block(&self.coef[base..base + 16], x - xf, y - yf)
    }

    #[inline]
    fn in_bounds(&self, x: f32, y: f32) -> bool {
        self.ready
            && x.is_finite()
            && y.is_finite()
            && x >= 1.0
            && y >= 1.0
            && x < self.width as f32 - 2.0
            && y < self.height as f32 - 2.0
    }

    fn sample_affine_grid(&self, grid: &AffineGrid, out: &mut [f32]) -> bool {
        debug_assert!(out.len() >= grid.len());
        if !self.ready {
            out[..grid.len()].fill(-1.0);
            return false;
        }
        let (min_x, max_x, min_y, max_y) = grid.bounds();
        let inside = min_x >= 1.0
            && min_y >= 1.0
            && max_x < self.width as f32 - 2.0
            && max_y < self.height as f32 - 2.0;

        let w = self.width;
        let coef = &self.coef;
        let mut ok = true;
        for r in 0..grid.ny {
            let ys = grid.y0 + r as f32 * grid.dv.1;
            let xs = grid.x0 + r as f32 * grid.dv.0;
            let dst = &mut out[r * grid.nx..(r + 1) * grid.nx];
            if inside {
                for (ci, slot) in dst.iter_mut().enumerate() {
                    let x = xs + ci as f32 * grid.du.0;
                    let y = ys + ci as f32 * grid.du.1;
                    let xf = x.floor();
                    let yf = y.floor();
                    let base = (yf as usize * w + xf as usize) * 16;
                    *slot = Self::eval_block(&coef[base..base + 16], x - xf, y - yf);
                }
            } else {
                for (ci, slot) in dst.iter_mut().enumerate() {
                    let x = xs + ci as f32 * grid.du.0;
                    let y = ys + ci as f32 * grid.du.1;
                    let v = self.sample(x, y);
                    if v < 0.0 {
                        ok = false;
                    }
                    *slot = v;
                }
            }
        }
        ok
    }

    fn name(&self) -> &'static str {
        "bicubic-bspline-local"
    }

    fn is_ready(&self) -> bool {
        self.ready
    }

    fn border(&self) -> usize {
        super::DEFAULT_BORDER
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn smooth_image(w: usize, h: usize) -> Image2D {
        Image2D::from_fn(w, h, |r, c| {
            let x = c as f32;
            let y = r as f32;
            (0.13 * x).sin() * (0.17 * y).cos() * 100.0 + 128.0 + 0.2 * x * y
        })
    }

    #[test]
    fn reproduces_pixel_values_at_integers() {
        // The local scheme is constructed so that the interpolant passes through
        // the sample points it was built from.
        let img = Arc::new(smooth_image(64, 64));
        let mut interp = LocalBspline2D::new(img.clone());
        interp.prepare();
        let mut worst = 0.0f32;
        for r in 3..60 {
            for c in 3..60 {
                let v = interp.sample(c as f32, r as f32);
                worst = worst.max((v - img.at(r, c)).abs());
            }
        }
        assert!(worst < 0.02, "max error at integers = {worst}");
    }

    #[test]
    fn agrees_with_global_prefilter_on_smooth_data() {
        // On a band-limited signal the local and global control nets converge,
        // so the two interpolants must agree closely.
        let img = Arc::new(smooth_image(96, 96));
        let mut local = LocalBspline2D::new(img.clone());
        local.prepare();
        let mut global = super::super::Bspline2D::new(img);
        global.prepare();
        let mut worst = 0.0f32;
        for i in 0..500 {
            let x = 8.0 + (i % 25) as f32 * 3.1 + 0.37;
            let y = 8.0 + ((i * 7) % 25) as f32 * 3.1 + 0.61;
            if x > 80.0 || y > 80.0 {
                continue;
            }
            let a = local.sample(x, y);
            let b = global.sample(x, y);
            worst = worst.max((a - b).abs());
        }
        assert!(worst < 1.5, "local vs global max difference = {worst}");
    }

    #[test]
    fn out_of_range_is_rejected() {
        let img = Arc::new(smooth_image(32, 32));
        let mut interp = LocalBspline2D::new(img);
        interp.prepare();
        assert!(interp.sample(0.5, 5.0) < 0.0);
        assert!(interp.sample(5.0, 31.5) < 0.0);
        assert!(interp.sample(f32::NAN, 5.0) < 0.0);
    }

    #[test]
    fn grid_matches_pointwise() {
        let img = Arc::new(smooth_image(64, 64));
        let mut interp = LocalBspline2D::new(img);
        interp.prepare();
        let grid = AffineGrid {
            x0: 20.25,
            y0: 18.75,
            du: (1.01, 0.015),
            dv: (-0.01, 0.995),
            nx: 13,
            ny: 13,
        };
        let mut out = vec![0.0f32; grid.len()];
        assert!(interp.sample_affine_grid(&grid, &mut out));
        for r in 0..grid.ny {
            for c in 0..grid.nx {
                let x = grid.x0 + c as f32 * grid.du.0 + r as f32 * grid.dv.0;
                let y = grid.y0 + c as f32 * grid.du.1 + r as f32 * grid.dv.1;
                assert!((out[r * grid.nx + c] - interp.sample(x, y)).abs() < 1e-3);
            }
        }
    }
}
