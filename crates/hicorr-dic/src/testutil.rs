//! Deterministic fixtures shared by the crate's unit tests.
//!
//! Compiled only under `cfg(test)`, so it never ships.
//!
//! # Why not a sum of sinusoids?
//!
//! A smooth multi-sine looks tempting as a synthetic speckle pattern, but its
//! autocorrelation is dominated by the longest wavelength: a lag of a few pixels
//! can land near a zero crossing of the dominant term, so the *true* peak is no
//! longer the global maximum of the correlation surface.  Real speckle is
//! band-limited noise with a correlation length of one or two pixels, which
//! produces a sharply peaked, unambiguous correlation surface -- so that is what
//! the fixtures below generate.

use hicorr_core::error::Result;
use hicorr_core::image::{Image2D, Image3D};
use hicorr_core::interp::{Bspline2D, Interpolation2D, Interpolation3D, TricubicBspline};

/// xorshift32 -- tiny, deterministic, plenty good enough for a fixture.
pub struct Rng(u32);

impl Rng {
    pub fn new(seed: u32) -> Self {
        Rng(seed | 1)
    }

    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        x
    }

    /// Uniform in `[0, 1)`.
    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 / 16_777_216.0
    }

    /// Uniform in `[-1, 1)`.
    #[inline]
    pub fn next_signed(&mut self) -> f32 {
        self.next_f32() * 2.0 - 1.0
    }
}

/// Separable 5-tap binomial blur (`1 4 6 4 1`), mirror-extended at the edges.
fn blur(buf: &mut [f32], w: usize, h: usize) {
    let mut tmp = buf.to_vec();
    // horizontal
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let mut acc = 0.0f32;
            for (k, weight) in [1.0f32, 4.0, 6.0, 4.0, 1.0].into_iter().enumerate() {
                let sx = (x as i64 + k as i64 - 2).clamp(0, w as i64 - 1) as usize;
                acc += weight * buf[row + sx];
            }
            tmp[row + x] = acc / 16.0;
        }
    }
    // vertical
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0f32;
            for (k, weight) in [1.0f32, 4.0, 6.0, 4.0, 1.0].into_iter().enumerate() {
                let sy = (y as i64 + k as i64 - 2).clamp(0, h as i64 - 1) as usize;
                acc += weight * tmp[sy * w + x];
            }
            buf[y * w + x] = acc / 16.0;
        }
    }
}

/// A band-limited pseudo-random speckle pattern.
///
/// One 5-tap binomial pass (sigma ~1 px, correlation length ~2 px) -- about what
/// real speckle looks like.  The blur is deliberately light: FFT-CC correlates
/// *circularly*, so the peak is already diluted by the fraction of the subset
/// that wraps out of the window.  If the pattern is smoothed further, the
/// autocorrelation at lag 1 approaches 1 and the correlation surface becomes so
/// flat that the integer peak can land one pixel off -- which is a property of
/// the fixture, not of the algorithm.
pub fn speckle(w: usize, h: usize) -> Image2D {
    speckle_seeded(w, h, 0x9E37_79B9)
}

/// As [`speckle`], with an explicit seed.
pub fn speckle_seeded(w: usize, h: usize, seed: u32) -> Image2D {
    let mut rng = Rng::new(seed);
    let mut buf: Vec<f32> = (0..w * h).map(|_| rng.next_f32() * 255.0).collect();
    blur(&mut buf, w, h);
    // Stretch back to a full 0..255 range so the contrast matches a real image.
    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
    for &v in &buf {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    let scale = if hi > lo { 255.0 / (hi - lo) } else { 1.0 };
    for v in buf.iter_mut() {
        *v = (*v - lo) * scale;
    }
    let mut img = Image2D::new(w, h);
    img.as_mut_slice().copy_from_slice(&buf);
    img
}

/// A band-limited pseudo-random volumetric speckle pattern.
pub fn speckle_3d(nx: usize, ny: usize, nz: usize) -> Image3D {
    let mut rng = Rng::new(0x85EB_CA6B);
    let n = nx * ny * nz;
    let mut buf: Vec<f32> = (0..n).map(|_| rng.next_f32() * 255.0).collect();
    blur3(&mut buf, nx, ny, nz);
    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
    for &v in &buf {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    let scale = if hi > lo { 255.0 / (hi - lo) } else { 1.0 };
    for v in buf.iter_mut() {
        *v = (*v - lo) * scale;
    }
    let mut vol = Image3D::new(nx, ny, nz);
    vol.as_mut_slice().copy_from_slice(&buf);
    vol
}

fn blur3(buf: &mut [f32], nx: usize, ny: usize, nz: usize) {
    let taps = [1.0f32, 4.0, 6.0, 4.0, 1.0];
    let mut tmp = buf.to_vec();
    for axis in 0..3 {
        let (dim, sx, sy, sz) = match axis {
            0 => (nx, 1usize, 0usize, 0usize),
            1 => (ny, 0, 1, 0),
            _ => (nz, 0, 0, 1),
        };
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let mut acc = 0.0f32;
                    for (k, weight) in taps.iter().enumerate() {
                        let off = k as i64 - 2;
                        let cx = (x as i64 + off * sx as i64).clamp(0, nx as i64 - 1) as usize;
                        let cy = (y as i64 + off * sy as i64).clamp(0, ny as i64 - 1) as usize;
                        let cz = (z as i64 + off * sz as i64).clamp(0, nz as i64 - 1) as usize;
                        acc += weight * tmp[(cz * ny + cy) * nx + cx];
                    }
                    let _ = dim;
                    buf[(z * ny + y) * nx + x] = acc / 16.0;
                }
            }
        }
        tmp.copy_from_slice(buf);
    }
}

/// Translate `img` by the *material* displacement `(u, v)` in `(x, y)`.
///
/// The material point at `(x, y)` in the reference sits at `(x + u, y + v)` in
/// the target, so the target samples `out(y, x) = img(y - v, x - u)`.  With this
/// convention the correlation result *is* `(u, v)`.
///
/// Edges are clamped, so keep the region of interest away from the border.
pub fn translate(img: &Image2D, u: i32, v: i32) -> Image2D {
    let (w, h) = img.dims();
    let mut out = Image2D::new(w, h);
    for y in 0..h as i32 {
        let sy = (y - v).clamp(0, h as i32 - 1) as usize;
        for x in 0..w as i32 {
            let sx = (x - u).clamp(0, w as i32 - 1) as usize;
            *out.at_mut(y as usize, x as usize) = img.at(sy, sx);
        }
    }
    out
}

/// Translate `img` by a *sub-pixel* displacement, using cubic B-spline
/// interpolation of the reference.
///
/// Interpolating with the same basis the correlator fits with keeps the
/// systematic error far below the sub-pixel accuracy being asserted, so the test
/// measures the Gauss-Newton iteration rather than the interpolation model.
pub fn translate_subpixel(img: &Image2D, u: f32, v: f32) -> Result<Image2D> {
    let (w, h) = img.dims();
    let mut interp = Bspline2D::new(std::sync::Arc::new(img.clone()));
    interp.prepare();
    let mut out = Image2D::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let value = interp.sample(x as f32 - u, y as f32 - v);
            *out.at_mut(y, x) = if value < 0.0 { 0.0 } else { value };
        }
    }
    Ok(out)
}

/// Translate a volume by a sub-pixel displacement, tricubic B-spline.
pub fn translate_subpixel_3d(vol: &Image3D, u: f32, v: f32, w: f32) -> Result<Image3D> {
    let (nx, ny, nz) = vol.dims();
    let mut interp = TricubicBspline::new(std::sync::Arc::new(vol.clone()));
    interp.prepare();
    let mut out = Image3D::new(nx, ny, nz);
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let value = interp.sample(x as f32 - u, y as f32 - v, z as f32 - w);
                *out.at_mut(z, y, x) = if value < 0.0 { 0.0 } else { value };
            }
        }
    }
    Ok(out)
}

/// Apply a sub-pixel *affine* material displacement field.
///
/// The material point at reference position `(X, Y)` moves to
///
/// ```text
/// x = u0 + (1 + ux) X + uy  Y
/// y = v0 + vx      X + (1 + vy) Y
/// ```
///
/// which is the 1st-order shape function that `AffineWarp2D` fits.  Unlike a
/// pure translation this map has to be inverted to synthesise the target image,
/// because the target pixel `(x, y)` must be filled from whichever reference
/// position actually lands on it.  The forward map is affine, so the inverse is
/// a 2x2 solve -- exact, with no iteration.
///
/// Edges are clamped; keep the region of interest away from the border.
pub fn affine_subpixel(
    img: &Image2D,
    u0: f32,
    ux: f32,
    uy: f32,
    v0: f32,
    vx: f32,
    vy: f32,
) -> Result<Image2D> {
    let (w, h) = img.dims();
    let mut interp = Bspline2D::new(std::sync::Arc::new(img.clone()));
    interp.prepare();

    // A = [[1 + ux, uy], [vx, 1 + vy]]; the target is `A * X + t`.
    let det = (1.0 + ux) * (1.0 + vy) - uy * vx;
    if det.abs() < 1e-6 {
        return Err(hicorr_core::error::CorrError::Other(
            "affine_subpixel: degenerate warp".to_string(),
        ));
    }
    let id = 1.0 / det;

    let mut out = Image2D::new(w, h);
    for y in 0..h {
        for x in 0..w {
            // Solve A * X = (x, y) - t.
            let bx = x as f32 - u0;
            let by = y as f32 - v0;
            let sx = id * ((1.0 + vy) * bx - uy * by);
            let sy = id * (-vx * bx + (1.0 + ux) * by);
            let value = interp.sample(sx, sy);
            *out.at_mut(y, x) = if value < 0.0 { 0.0 } else { value };
        }
    }
    Ok(out)
}
