//! Cubic / tricubic B-spline interpolation.
//!
//! # Why a global prefilter
//!
//! A cubic B-spline interpolant is written as
//!
//! ```text
//! f(x) = sum_i c_i * beta3(x - i)
//! ```
//!
//! where `beta3` is the (normalised) cubic B-spline and `c` is the *control
//! net*.  The control net is obtained by running the signal through the inverse
//! of the B-spline autocorrelation sequence `[1/6, 2/3, 1/6]`, which has a
//! single real pole `z = sqrt(3) - 2 = -0.2679`.  Because `|z|` is small the
//! inverse filter decays fast, so a symmetric 8-tap FIR truncation is exact to
//! `~1e-5` -- this is the same filter the original implementation uses for its 3D module.
//!
//! The alternative (used by the original implementation's 2D module) is to invert the local 4x4
//! B-spline collocation matrix on every 4x4 pixel neighbourhood.  That is
//! *approximately* the same interpolant but needs 16 coefficients per pixel
//! (64 bytes/px) instead of one (4 bytes/px).  For a 5-megapixel camera that is
//! 320 MB versus 20 MB, and the prefilter version is also the mathematically
//! exact interpolant rather than a local approximation.
//!
//! If you need to reproduce the original implementation's numbers bit-for-bit, use
//! [`LocalBspline2D`](super::LocalBspline2D).
//!
//! Reference: Pan et al., *Theor. Appl. Mech. Lett.* **6**(3):126-130 (2016);
//! Yang et al., *Opt. Lasers Eng.* **136**:106323 (2021).

use super::{
    cubic_bspline_basis, mirror_index, AffineGrid, Interpolation2D, Interpolation3D, DEFAULT_BORDER,
};
use crate::image::{Image2D, Image3D};
use rayon::prelude::*;
use std::sync::Arc;

/// Truncated IIR prefilter for the cubic B-spline control net.
///
/// `b[k] = b[0] * z^k` with `z = sqrt(3) - 2`; the DC gain is 1 to within 1e-5.
pub const BSPLINE_PREFILTER: [f32; 8] = [
    1.732_176_6,
    -0.464_135_3,
    0.124_364_68,
    -0.033_323_416,
    0.008_928_982,
    -0.002_392_513_6,
    0.000_641_072_1,
    -0.000_171_774_75,
];

/// Filter one line along x, writing `out[0..w]`.
///
/// The interior (where no mirroring is needed) is handled by a branch-free loop;
/// only the first and last seven samples pay for index wrapping.
#[inline]
fn prefilter_axis_x(src: &[f32], w: usize, out: &mut [f32]) {
    if w == 0 {
        return;
    }
    let b = &BSPLINE_PREFILTER;
    let lo = 7.min(w);
    let hi = w.saturating_sub(7);
    let n = w as i64;

    for c in lo..hi {
        let mut acc = b[0] * src[c];
        for k in 1..8 {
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

/// Filter a whole buffer along y, in place-safe fashion (`src` -> `dst`).
///
/// Output rows are produced independently, which makes this trivially
/// parallel. Columns are processed in cache-sized blocks so that the fifteen
/// contributing source rows stay resident in L1.
fn prefilter_axis_y(src: &[f32], w: usize, h: usize, dst: &mut [f32]) {
    const BLOCK: usize = 512;
    let b = &BSPLINE_PREFILTER;
    dst.par_chunks_mut(w).enumerate().for_each(|(r, out)| {
        let ri = r as i64;
        let ni = h as i64;
        let mut c0 = 0;
        while c0 < w {
            let c1 = (c0 + BLOCK).min(w);
            let dst_blk = &mut out[c0..c1];
            dst_blk.fill(0.0);
            for (k, &bk) in b.iter().enumerate() {
                let r1 = mirror_index(ri + k as i64, ni) as usize;
                let row1 = &src[r1 * w + c0..r1 * w + c1];
                if k == 0 {
                    for (o, &v) in dst_blk.iter_mut().zip(row1) {
                        *o += bk * v;
                    }
                } else {
                    let r2 = mirror_index(ri - k as i64, ni) as usize;
                    let row2 = &src[r2 * w + c0..r2 * w + c1];
                    for ((o, &v1), &v2) in dst_blk.iter_mut().zip(row1).zip(row2) {
                        *o += bk * (v1 + v2);
                    }
                }
            }
            c0 = c1;
        }
    });
}

/// The four cubic B-spline basis weights for eight fractional coordinates.
///
/// Same polynomials as [`super::cubic_bspline_basis`], evaluated on eight lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn cubic_basis8(t: std::arch::x86_64::__m256) -> [std::arch::x86_64::__m256; 4] {
    use std::arch::x86_64::*;
    let sixth = _mm256_set1_ps(1.0 / 6.0);
    let one = _mm256_set1_ps(1.0);
    let three = _mm256_set1_ps(3.0);
    let four = _mm256_set1_ps(4.0);
    let six = _mm256_set1_ps(6.0);
    let t2 = _mm256_mul_ps(t, t);
    let t3 = _mm256_mul_ps(t2, t);

    // w0 = (1 - t*(3 - t*(3 - t))) / 6
    let inner0 = _mm256_sub_ps(three, t);
    let inner1 = _mm256_fnmadd_ps(t, inner0, three);
    let w0 = _mm256_mul_ps(sixth, _mm256_fnmadd_ps(t, inner1, one));
    // w1 = (4 - t^2*(6 - 3t)) / 6
    let w1 = _mm256_mul_ps(
        sixth,
        _mm256_fnmadd_ps(t2, _mm256_fnmadd_ps(three, t, six), four),
    );
    // w2 = (1 + t*(3 + t*(3 - 3t))) / 6
    let inner2 = _mm256_fnmadd_ps(three, t, three);
    let inner3 = _mm256_fmadd_ps(t, inner2, three);
    let w2 = _mm256_mul_ps(sixth, _mm256_fmadd_ps(t, inner3, one));
    // w3 = t^3 / 6
    let w3 = _mm256_mul_ps(sixth, t3);
    [w0, w1, w2, w3]
}

/// Cubic B-spline interpolation of a 2D image (global prefilter).
#[derive(Debug, Clone)]
pub struct Bspline2D {
    image: Arc<Image2D>,
    width: usize,
    height: usize,
    /// Control net, same dimensions as the image.
    coef: Vec<f32>,
    ready: bool,
    border: usize,
}

impl Bspline2D {
    /// Wrap an image. Call [`Interpolation2D::prepare`] before sampling.
    pub fn new(image: Arc<Image2D>) -> Self {
        let (width, height) = image.dims();
        Bspline2D {
            image,
            width,
            height,
            coef: Vec::new(),
            ready: false,
            border: DEFAULT_BORDER,
        }
    }

    /// Override the border band (in pixels) in which sampling is refused.
    pub fn with_border(mut self, border: usize) -> Self {
        self.border = border;
        self
    }

    /// The control net (exposed for tests and custom kernels).
    pub fn coefficients(&self) -> &[f32] {
        &self.coef
    }

    /// The wrapped image.
    pub fn image(&self) -> &Image2D {
        &self.image
    }

    /// Eight arbitrary samples, AVX2.
    ///
    /// The sixteen taps are sixteen *gathers*: for stencil row `k` the index of
    /// lane `i` is `(floor(y_i) + k - 1) * width + floor(x_i) - 1`, and the four
    /// `t` of that row are four adjacent coefficients, so one gather per `t`
    /// covers all eight lanes. The basis weights are the same cubic polynomial
    /// evaluated on eight lanes at once.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn sample8_avx2(&self, xs: &[f32; 8], ys: &[f32; 8], out: &mut [f32; 8]) {
        use std::arch::x86_64::*;
        let xv = _mm256_loadu_ps(xs.as_ptr());
        let yv = _mm256_loadu_ps(ys.as_ptr());
        let xf = _mm256_floor_ps(xv);
        let yf = _mm256_floor_ps(yv);
        let fx = _mm256_sub_ps(xv, xf);
        let fy = _mm256_sub_ps(yv, yf);

        let wx = cubic_basis8(fx);
        let wy = cubic_basis8(fy);

        let xi = _mm256_cvttps_epi32(xf);
        let yi = _mm256_cvttps_epi32(yf);
        let width = _mm256_set1_epi32(self.width as i32);
        // base = (yi - 1) * width + (xi - 1), the (k = 0, t = 0) tap.
        let base = _mm256_add_epi32(
            _mm256_mullo_epi32(_mm256_sub_epi32(yi, _mm256_set1_epi32(1)), width),
            _mm256_sub_epi32(xi, _mm256_set1_epi32(1)),
        );

        let coef = self.coef.as_ptr();
        let mut acc = _mm256_setzero_ps();
        for k in 0..4 {
            let row = _mm256_add_epi32(base, _mm256_set1_epi32(k as i32 * self.width as i32));
            let mut row_sum = _mm256_setzero_ps();
            for t in 0..4 {
                let idx = _mm256_add_epi32(row, _mm256_set1_epi32(t as i32));
                let taps = _mm256_i32gather_ps(coef, idx, 4);
                row_sum = _mm256_fmadd_ps(wx[t], taps, row_sum);
            }
            acc = _mm256_fmadd_ps(wy[k], row_sum, acc);
        }
        _mm256_storeu_ps(out.as_mut_ptr(), acc);
    }

    /// Sample assuming the caller has already established that the location is
    /// interpolatable. Indices are unchecked.
    #[inline(always)]
    fn sample_unchecked(&self, x: f32, y: f32) -> f32 {
        let xf = x.floor();
        let yf = y.floor();
        let xi = xf as usize;
        let yi = yf as usize;
        let wx = cubic_bspline_basis(x - xf);
        let wy = cubic_bspline_basis(y - yf);
        let w = self.width;
        let c = self.coef.as_ptr();
        // SAFETY: callers guarantee `border <= x < width - border` with
        // `border >= 1`, hence `1 <= xi - 1` and `xi + 2 <= width - 1`.
        unsafe {
            let i = xi - 1;
            let r0 = (yi - 1) * w + i;
            let r1 = yi * w + i;
            let r2 = (yi + 1) * w + i;
            let r3 = (yi + 2) * w + i;
            let s0 = wx[0] * *c.add(r0)
                + wx[1] * *c.add(r0 + 1)
                + wx[2] * *c.add(r0 + 2)
                + wx[3] * *c.add(r0 + 3);
            let s1 = wx[0] * *c.add(r1)
                + wx[1] * *c.add(r1 + 1)
                + wx[2] * *c.add(r1 + 2)
                + wx[3] * *c.add(r1 + 3);
            let s2 = wx[0] * *c.add(r2)
                + wx[1] * *c.add(r2 + 1)
                + wx[2] * *c.add(r2 + 2)
                + wx[3] * *c.add(r2 + 3);
            let s3 = wx[0] * *c.add(r3)
                + wx[1] * *c.add(r3 + 1)
                + wx[2] * *c.add(r3 + 2)
                + wx[3] * *c.add(r3 + 3);
            wy[0] * s0 + wy[1] * s1 + wy[2] * s2 + wy[3] * s3
        }
    }

    /// Sample with mirror-extended indices, never panicking.
    pub fn sample_mirrored(&self, x: f32, y: f32) -> f32 {
        let w = self.width as i64;
        let h = self.height as i64;
        let xf = x.floor();
        let yf = y.floor();
        let wx = cubic_bspline_basis(x - xf);
        let wy = cubic_bspline_basis(y - yf);
        let xi = xf as i64;
        let yi = yf as i64;
        let c = &self.coef;
        let wi = self.width;
        let mut rows = [0.0f32; 4];
        for (j, row) in rows.iter_mut().enumerate() {
            let ry = mirror_index(yi + j as i64 - 1, h) as usize;
            let base = ry * wi;
            let mut acc = 0.0f32;
            for (i, &wxv) in wx.iter().enumerate() {
                let cx = mirror_index(xi + i as i64 - 1, w) as usize;
                acc += wxv * c[base + cx];
            }
            *row = acc;
        }
        wy[0] * rows[0] + wy[1] * rows[1] + wy[2] * rows[2] + wy[3] * rows[3]
    }
}

impl Interpolation2D for Bspline2D {
    fn prepare(&mut self) {
        let (w, h) = (self.width, self.height);
        if w == 0 || h == 0 {
            self.ready = false;
            return;
        }
        let src = self.image.as_slice();
        // Pass 1 -- along x.
        let mut tmp = vec![0.0f32; w * h];
        tmp.par_chunks_mut(w)
            .enumerate()
            .for_each(|(r, out)| prefilter_axis_x(&src[r * w..(r + 1) * w], w, out));
        // Pass 2 -- along y.
        self.coef.resize(w * h, 0.0);
        prefilter_axis_y(&tmp, w, h, &mut self.coef);
        self.ready = true;
    }

    #[inline]
    fn sample(&self, x: f32, y: f32) -> f32 {
        if !self.in_bounds(x, y) {
            return -1.0;
        }
        self.sample_unchecked(x, y)
    }

    fn sample_batch8(&self, xs: &[f32; 8], ys: &[f32; 8], out: &mut [f32; 8]) -> bool {
        if !self.ready {
            out.fill(-1.0);
            return false;
        }
        // Bounds first, as a whole batch: the vector path gathers with
        // unchecked indices, so an out-of-range lane would read past the
        // control net rather than return a sentinel.
        for i in 0..8 {
            if !self.in_bounds(xs[i], ys[i]) {
                out.fill(-1.0);
                return false;
            }
        }
        #[cfg(target_arch = "x86_64")]
        {
            if crate::simd::has_avx2_fma() {
                // SAFETY: guarded by the runtime feature probe, and every lane
                // is inside the interpolatable region (checked above), so the
                // gathered indices address the control net.
                unsafe { self.sample8_avx2(xs, ys, out) };
                return true;
            }
        }
        for i in 0..8 {
            out[i] = self.sample_unchecked(xs[i], ys[i]);
        }
        true
    }

    #[inline]
    fn in_bounds(&self, x: f32, y: f32) -> bool {
        if !self.ready || !x.is_finite() || !y.is_finite() {
            return false;
        }
        let b = self.border as f32;
        x >= b && y >= b && x < self.width as f32 - b && y < self.height as f32 - b
    }

    fn sample_affine_grid(&self, grid: &AffineGrid, out: &mut [f32]) -> bool {
        debug_assert!(out.len() >= grid.len());
        if !self.ready {
            out[..grid.len()].fill(-1.0);
            return false;
        }
        let b = self.border as f32;
        let (min_x, max_x, min_y, max_y) = grid.bounds();
        let inside = min_x >= b
            && min_y >= b
            && max_x < self.width as f32 - b
            && max_y < self.height as f32 - b;

        if inside {
            // The vectorised path evaluates the sixteen-tap stencil eight
            // columns at a time, which is worth most of an order of magnitude
            // -- resampling is 95% of an IC-GN iteration. It refuses any
            // lattice it cannot prove in range, and the loop below is the
            // original implementation it must agree with;
            // `tests::the_vector_path_matches_the_scalar_one` compares them
            // point by point over a sweep of realistic lattices.
            if super::affine_simd::resample_affine(&self.coef, self.width, grid, out) {
                return true;
            }
            for r in 0..grid.ny {
                let ys = grid.y0 + r as f32 * grid.dv.1;
                let xs = grid.x0 + r as f32 * grid.dv.0;
                let dst = &mut out[r * grid.nx..(r + 1) * grid.nx];
                for (ci, slot) in dst.iter_mut().enumerate() {
                    *slot = self
                        .sample_unchecked(xs + ci as f32 * grid.du.0, ys + ci as f32 * grid.du.1);
                }
            }
            return true;
        }

        let mut ok = true;
        for r in 0..grid.ny {
            let ys = grid.y0 + r as f32 * grid.dv.1;
            let xs = grid.x0 + r as f32 * grid.dv.0;
            let dst = &mut out[r * grid.nx..(r + 1) * grid.nx];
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
        ok
    }

    fn name(&self) -> &'static str {
        "bspline2d"
    }

    fn is_ready(&self) -> bool {
        self.ready
    }

    fn border(&self) -> usize {
        self.border
    }
}

// ---------------------------------------------------------------------------
// 3D
// ---------------------------------------------------------------------------

/// Tricubic B-spline interpolation of a volume.
///
/// Three separable prefilter passes (x, then y, then z), mirror-extended at the
/// boundaries.  Matches the original implementation's `TricubicBspline` in accuracy while using
/// mirrored rather than clamped borders.
#[derive(Debug, Clone)]
pub struct TricubicBspline {
    image: Arc<Image3D>,
    dim_x: usize,
    dim_y: usize,
    dim_z: usize,
    coef: Vec<f32>,
    ready: bool,
    border: usize,
}

impl TricubicBspline {
    pub fn new(image: Arc<Image3D>) -> Self {
        let (dim_x, dim_y, dim_z) = image.dims();
        TricubicBspline {
            image,
            dim_x,
            dim_y,
            dim_z,
            coef: Vec::new(),
            ready: false,
            border: DEFAULT_BORDER,
        }
    }

    pub fn with_border(mut self, border: usize) -> Self {
        self.border = border;
        self
    }

    /// The control volume.
    pub fn coefficients(&self) -> &[f32] {
        &self.coef
    }
}

impl Interpolation3D for TricubicBspline {
    fn prepare(&mut self) {
        let (w, h, d) = (self.dim_x, self.dim_y, self.dim_z);
        if w == 0 || h == 0 || d == 0 {
            self.ready = false;
            return;
        }
        let n = w * h * d;
        let src = self.image.as_slice();
        let mut buf_a = vec![0.0f32; n];
        let mut buf_b = vec![0.0f32; n];

        // Pass 1 -- along x.
        buf_a
            .par_chunks_mut(w)
            .enumerate()
            .for_each(|(i, out)| prefilter_axis_x(&src[i * w..(i + 1) * w], w, out));

        // Pass 2 -- along y: every z slice is an independent 2D image.
        buf_b
            .par_chunks_mut(w * h)
            .enumerate()
            .for_each(|(z, slice_out)| {
                let z0 = z * w * h;
                prefilter_axis_y(&buf_a[z0..z0 + w * h], w, h, slice_out);
            });

        // Pass 3 -- along z: combine whole slices.
        self.coef.resize(n, 0.0);
        let b = &BSPLINE_PREFILTER;
        let slice = w * h;
        let di = d as i64;
        self.coef
            .par_chunks_mut(slice)
            .enumerate()
            .for_each(|(z, out)| {
                out.fill(0.0);
                let zi = z as i64;
                for (k, &bk) in b.iter().enumerate() {
                    let z1 = mirror_index(zi + k as i64, di) as usize;
                    let s1 = &buf_b[z1 * slice..(z1 + 1) * slice];
                    if k == 0 {
                        for (o, &v) in out.iter_mut().zip(s1) {
                            *o += bk * v;
                        }
                    } else {
                        let z2 = mirror_index(zi - k as i64, di) as usize;
                        let s2 = &buf_b[z2 * slice..(z2 + 1) * slice];
                        for ((o, &v1), &v2) in out.iter_mut().zip(s1).zip(s2) {
                            *o += bk * (v1 + v2);
                        }
                    }
                }
            });

        self.ready = true;
    }

    fn sample(&self, x: f32, y: f32, z: f32) -> f32 {
        if !self.in_bounds(x, y, z) {
            return -1.0;
        }
        let xf = x.floor();
        let yf = y.floor();
        let zf = z.floor();
        let wx = cubic_bspline_basis(x - xf);
        let wy = cubic_bspline_basis(y - yf);
        let wz = cubic_bspline_basis(z - zf);
        let (xi, yi, zi) = (xf as usize, yf as usize, zf as usize);
        let (w, h) = (self.dim_x, self.dim_y);
        let c = &self.coef;

        let mut sy = [0.0f32; 4];
        for (j, syj) in sy.iter_mut().enumerate() {
            let yj = yi + j - 1;
            let mut sz = 0.0f32;
            for (i, &wzi) in wz.iter().enumerate() {
                let zk = zi + i - 1;
                let base = (zk * h + yj) * w + xi - 1;
                let row = &c[base..base + 4];
                let sx = wx[0] * row[0] + wx[1] * row[1] + wx[2] * row[2] + wx[3] * row[3];
                sz += wzi * sx;
            }
            *syj = sz;
        }
        wy[0] * sy[0] + wy[1] * sy[1] + wy[2] * sy[2] + wy[3] * sy[3]
    }

    fn in_bounds(&self, x: f32, y: f32, z: f32) -> bool {
        if !self.ready || !x.is_finite() || !y.is_finite() || !z.is_finite() {
            return false;
        }
        let b = self.border as f32;
        x >= b
            && y >= b
            && z >= b
            && x < self.dim_x as f32 - b
            && y < self.dim_y as f32 - b
            && z < self.dim_z as f32 - b
    }

    fn name(&self) -> &'static str {
        "tricubic-bspline"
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
    // `super` here is `bspline`, not `interp`, so the sibling module has to be
    // named from the crate root.
    use crate::interp::affine_simd;

    /// Deterministic pseudo-speckle: white noise low-pass filtered three times,
    /// then scaled to 8-bit range. Band-limited, like a real speckle pattern.
    fn speckle(width: usize, height: usize, seed: u32) -> Image2D {
        let mut state = seed | 1;
        let mut rand = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state >> 8) as f32 / 16_777_216.0
        };
        let mut field = vec![0.0f32; width * height];
        for v in field.iter_mut() {
            *v = rand();
        }
        let mut img = Image2D::from_vec(width, height, field).unwrap();
        for _ in 0..3 {
            let src = img.as_slice().to_vec();
            for r in 1..height - 1 {
                for c in 1..width - 1 {
                    let mut s = 0.0;
                    for dr in 0..3 {
                        for dc in 0..3 {
                            s += src[(r + dr - 1) * width + c + dc - 1];
                        }
                    }
                    *img.at_mut(r, c) = s / 9.0;
                }
            }
        }
        // Normalise to the 0..255 range used by real camera images.
        let (lo, hi) = img.min_max();
        let span = (hi - lo).max(1e-6);
        img.map_in_place(|v| (v - lo) / span * 255.0);
        img
    }

    #[test]
    fn prefilter_has_unit_dc_gain() {
        // A symmetric FIR with taps b[0..8] has DC gain b[0] + 2*sum(b[1..]).
        let b = &BSPLINE_PREFILTER;
        let gain = b[0] + 2.0 * b[1..].iter().sum::<f32>();
        assert!((gain - 1.0).abs() < 1e-4, "DC gain = {gain}");
        // and the ratio between taps must equal the B-spline pole
        let z = 3.0f32.sqrt() - 2.0;
        for k in 1..8 {
            assert!((BSPLINE_PREFILTER[k] / BSPLINE_PREFILTER[k - 1] - z).abs() < 1e-4);
        }
    }

    #[test]
    fn interpolates_exactly_at_integer_locations() {
        let img = Arc::new(speckle(64, 64, 12345));
        let mut interp = Bspline2D::new(img.clone());
        interp.prepare();
        // Interior only: the mirror boundary changes the control net near the edge.
        let mut worst = 0.0f32;
        for r in 10..54 {
            for c in 10..54 {
                let v = interp.sample(c as f32, r as f32);
                worst = worst.max((v - img.at(r, c)).abs());
            }
        }
        assert!(worst < 0.05, "max error at integers = {worst}");
    }

    #[test]
    fn reproduces_cubic_polynomials() {
        // Cubic B-spline interpolation is exact for cubic polynomials.
        let img = Arc::new(Image2D::from_fn(48, 48, |r, c| {
            let (x, y) = (c as f32, r as f32);
            0.01 * x * x * x - 0.02 * y * y * y + 0.5 * x * y + 3.0 * x - 2.0 * y + 7.0
        }));
        let mut interp = Bspline2D::new(img);
        interp.prepare();
        let f = |x: f32, y: f32| {
            0.01 * x * x * x - 0.02 * y * y * y + 0.5 * x * y + 3.0 * x - 2.0 * y + 7.0
        };
        let mut worst = 0.0f32;
        for &(x, y) in &[
            (8.25f32, 9.75f32),
            (15.5, 22.1),
            (30.9, 12.4),
            (20.0, 20.0),
            (11.37, 33.61),
        ] {
            let got = interp.sample(x, y);
            worst = worst.max((got - f(x, y)).abs());
        }
        assert!(worst < 1e-2, "max error on cubic = {worst}");
    }

    /// The eight-lane sampler must agree with eight scalar samples.
    ///
    /// It is the second-order solvers' entire inner loop, so a disagreement is
    /// not a rounding difference -- it is a different correlation.
    #[test]
    fn the_batch_sampler_matches_eight_scalar_samples() {
        let img = Arc::new(speckle(64, 48, 7));
        let mut interp = Bspline2D::new(img);
        interp.prepare();
        let xs = [10.0f32, 10.5, 11.25, 12.75, 20.0, 20.125, 30.5, 31.875];
        let ys = [10.0f32, 9.5, 11.0, 12.0, 20.0, 21.75, 30.25, 31.5];
        let mut batch = [0.0f32; 8];
        assert!(interp.sample_batch8(&xs, &ys, &mut batch));
        for i in 0..8 {
            let want = interp.sample(xs[i], ys[i]);
            assert!(
                (batch[i] - want).abs() < 1e-4,
                "lane {i}: {} vs {want}",
                batch[i]
            );
        }
        // One bad lane rejects the batch: the vector path gathers with
        // unchecked indices, so it must never run on a partly-outside batch.
        let mut bad = xs;
        bad[3] = 63.5;
        assert!(!interp.sample_batch8(&bad, &ys, &mut batch));
    }

    /// A grid of samples through an affine warp must match pointwise sampling.
    ///
    /// The grid sampler is what a refinement reads the target with -- a whole
    /// subset at once -- and pointwise sampling is what every other path uses.
    /// A disagreement between them would be a field that shifts depending on
    /// which sampler happened to serve it.
    #[test]
    fn grid_sampler_matches_pointwise() {
        let img = Arc::new(speckle(96, 96, 999));
        let mut interp = Bspline2D::new(img);
        interp.prepare();
        let grid = AffineGrid {
            x0: 30.4,
            y0: 25.1,
            du: (1.01, 0.02),
            dv: (-0.015, 0.99),
            nx: 17,
            ny: 17,
        };
        let mut out = vec![0.0f32; grid.len()];
        assert!(interp.sample_affine_grid(&grid, &mut out));
        for r in 0..grid.ny {
            for c in 0..grid.nx {
                let x = grid.x0 + c as f32 * grid.du.0 + r as f32 * grid.dv.0;
                let y = grid.y0 + c as f32 * grid.du.1 + r as f32 * grid.dv.1;
                let expect = interp.sample(x, y);
                assert!(
                    (out[r * grid.nx + c] - expect).abs() < 1e-4,
                    "({r},{c}) {} vs {expect}",
                    out[r * grid.nx + c]
                );
            }
        }
    }

    #[test]
    fn grid_sampler_flags_out_of_range() {
        let img = Arc::new(speckle(32, 32, 7));
        let mut interp = Bspline2D::new(img);
        interp.prepare();
        let grid = AffineGrid {
            x0: 28.0,
            y0: 5.0,
            du: (1.0, 0.0),
            dv: (0.0, 1.0),
            nx: 9,
            ny: 9,
        };
        let mut out = vec![0.0f32; grid.len()];
        assert!(!interp.sample_affine_grid(&grid, &mut out));
        assert!(out.iter().any(|&v| v < 0.0));
    }

    /// The vectorised resampler must agree with the scalar one across the whole
    /// space of lattices IC-GN actually produces.
    ///
    /// The sweep is deliberately wide: strain from -20% to +20%, shear either
    /// way, fractional starts, and grid widths on both sides of a vector
    /// boundary. An earlier version of the fast path only accepted lattices
    /// whose `floor(x)` advanced by exactly one per column, which is a function
    /// of strain -- it handled 12% of this sweep. The assertion on `fast` below
    /// is what caught that, so it stays.
    #[test]
    fn the_vector_path_matches_the_scalar_one() {
        let img = Arc::new(speckle(160, 140, 4242));
        let mut interp = Bspline2D::new(img);
        interp.prepare();

        let mut worst = 0.0f32;
        let mut cases = 0usize;
        let mut fast = 0usize;

        for &nx in &[8usize, 9, 15, 16, 17, 24, 32, 33] {
            for &ny in &[8usize, 9, 17, 33] {
                for &(sx, sy) in &[(-0.2f32, 0.05f32), (-0.02, -0.3), (0.0, 0.0), (0.2, 0.2)] {
                    for &(gx, gy) in &[(-0.15f32, -0.15f32), (0.0, 0.0), (0.15, 0.15)] {
                        for &(fx, fy) in &[(0.0f32, 0.0f32), (0.37, 0.61), (0.5, 0.5)] {
                            let grid = AffineGrid {
                                x0: 40.0 + fx,
                                y0: 40.0 + fy,
                                du: (1.0 + sx, gx),
                                dv: (gy, 1.0 + sy),
                                nx,
                                ny,
                            };
                            if !grid.bounds().0.is_finite() {
                                continue;
                            }
                            let mut got = vec![0.0f32; grid.len()];
                            if !interp.sample_affine_grid(&grid, &mut got) {
                                continue; // outside the interpolatable region
                            }
                            cases += 1;
                            // Did the fast path take it? Counted separately, so a
                            // future change that silently disables it cannot make
                            // this test pass vacuously.
                            let mut probe = vec![0.0f32; grid.len()];
                            if affine_simd::resample_affine(
                                interp.coefficients(),
                                interp.width,
                                &grid,
                                &mut probe,
                            ) {
                                fast += 1;
                                // If it claims the case, it must own the answer.
                                let scale = probe.iter().fold(1.0f32, |m, v| m.max(v.abs()));
                                for (a, b) in probe.iter().zip(&got) {
                                    worst = worst.max((a - b).abs() / scale);
                                }
                            }
                            for r in 0..grid.ny {
                                for c in 0..grid.nx {
                                    let x = grid.x0 + c as f32 * grid.du.0 + r as f32 * grid.dv.0;
                                    let y = grid.y0 + c as f32 * grid.du.1 + r as f32 * grid.dv.1;
                                    let a = got[r * grid.nx + c];
                                    let scale = 1.0f32.max(a.abs());
                                    worst = worst.max((a - interp.sample(x, y)).abs() / scale);
                                }
                            }
                        }
                    }
                }
            }
        }

        assert!(
            cases > 500,
            "the sweep degenerated: only {cases} usable cases"
        );
        assert!(
            fast == cases,
            "the fast path handled only {fast} of {cases} cases -- every lattice \
             that passes the bounds test is supposed to be vectorised, so a gap \
             here means the fast path has a shape-dependent cliff again"
        );
        // The two paths differ only in how the terms are grouped -- the vector
        // one contracts with FMA where the scalar one rounds twice, and it
        // forms `x` as a fused multiply-add where the scalar one multiplies
        // then adds. So the gap is f32 rounding, a few ulps, and it is asserted
        // as a *relative* error because these are 0..255 intensities: an
        // absolute 1e-4 would be a laxer bar than one ulp.
        assert!(
            worst < 1e-5,
            "worst relative disagreement {worst:e} is too large"
        );
    }

    /// A lattice that reaches outside the control net cannot be vectorised --
    /// the gather would read out of bounds -- and must be handed back rather
    /// than quietly mis-sampled.
    #[test]
    fn a_lattice_the_fast_path_cannot_handle_is_refused() {
        let img = Arc::new(speckle(160, 140, 77));
        let mut interp = Bspline2D::new(img);
        interp.prepare();
        let coef = interp.coefficients().to_vec();
        let width = interp.width;

        let mut out = vec![0.0f32; 33 * 17];
        // `x0 = 0.5` puts `floor(x)` at 0, where the stencil wants control
        // point -1. One pixel further right is fine, so this is a real edge.
        let outside = AffineGrid {
            x0: 0.5,
            y0: 40.0,
            du: (1.0, 0.0),
            dv: (0.0, 1.0),
            nx: 33,
            ny: 17,
        };
        assert!(
            !affine_simd::resample_affine(&coef, width, &outside, &mut out),
            "a lattice reaching past the control net must not be vectorised"
        );

        // The grid sampler must report the same thing, and mark the columns
        // that actually left the image rather than reading garbage.
        let mut got = vec![0.0f32; outside.len()];
        assert!(!interp.sample_affine_grid(&outside, &mut got));
        assert!(
            got[0] < 0.0,
            "column 0 sits at x = 0.5 and must be a sentinel"
        );
        assert!(
            got.iter().any(|&v| v >= 0.0),
            "the rest of the lattice is inside"
        );
    }

    /// The complement of the test above: a lattice with a strain far outside
    /// the range a correlation ever converges to is still vectorised. This is
    /// the regression guard for the contiguous-load design, which refused
    /// exactly this case.
    #[test]
    fn a_strongly_strained_lattice_is_still_vectorised() {
        let img = Arc::new(speckle(160, 140, 91));
        let mut interp = Bspline2D::new(img);
        interp.prepare();
        let coef = interp.coefficients().to_vec();
        let width = interp.width;

        let mut out = vec![0.0f32; 33 * 17];
        let stretched = AffineGrid {
            x0: 40.0,
            y0: 40.0,
            du: (1.5, 0.0),
            dv: (0.0, 1.5),
            nx: 33,
            ny: 17,
        };
        assert!(
            affine_simd::resample_affine(&coef, width, &stretched, &mut out),
            "a 1.5 px column step must take the vector path"
        );
        for r in 0..stretched.ny {
            for c in 0..stretched.nx {
                let x = stretched.x0 + c as f32 * stretched.du.0 + r as f32 * stretched.dv.0;
                let y = stretched.y0 + c as f32 * stretched.du.1 + r as f32 * stretched.dv.1;
                assert!(
                    (out[r * stretched.nx + c] - interp.sample(x, y)).abs() < 1e-4,
                    "mismatch at ({r}, {c})"
                );
            }
        }
    }

    #[test]
    fn mirror_sampling_never_panics() {
        let img = Arc::new(speckle(16, 16, 3));
        let mut interp = Bspline2D::new(img);
        interp.prepare();
        for &(x, y) in &[(0.5f32, 0.5f32), (15.4, 15.4), (1.0, 14.0)] {
            let v = interp.sample_mirrored(x, y);
            assert!(v.is_finite());
        }
    }

    #[test]
    fn tricubic_reproduces_voxels() {
        let n = 24;
        let data: Vec<f32> = (0..n * n * n)
            .map(|i| {
                let x = (i % n) as f32;
                let y = ((i / n) % n) as f32;
                let z = (i / (n * n)) as f32;
                (0.3 * x).sin() * (0.2 * y).cos() + 0.1 * z
            })
            .collect();
        let vol = Arc::new(Image3D::from_vec(n, n, n, data).unwrap());
        let mut interp = TricubicBspline::new(vol.clone());
        interp.prepare();
        let mut worst = 0.0f32;
        for z in 5..19 {
            for y in 5..19 {
                for x in 5..19 {
                    let v = interp.sample(x as f32, y as f32, z as f32);
                    worst = worst.max((v - vol.at(z, y, x)).abs());
                }
            }
        }
        assert!(worst < 5e-3, "max error at voxels = {worst}");
    }

    #[test]
    fn tricubic_out_of_range() {
        let n = 16;
        let vol = Arc::new(Image3D::new(n, n, n));
        let mut interp = TricubicBspline::new(vol);
        interp.prepare();
        assert!(interp.sample(-1.0, 5.0, 5.0) < 0.0);
        assert!(interp.sample(5.0, 5.0, 100.0) < 0.0);
    }
}
