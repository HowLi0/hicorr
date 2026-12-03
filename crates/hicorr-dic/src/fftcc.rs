//! FFT-accelerated cross-correlation (FFT-CC) -- the integer-pixel initial
//! guess that seeds every iterative refinement.
//!
//! * [`Fftcc2D`] -- Jiang et al., *Opt. Lasers Eng.* **65**:93-102, 2015.
//! * [`Fftcc3D`] -- Wang et al., *Exp. Mech.* **56**(2):297-309, 2016.
//!
//! # How it differs from the original implementation
//!
//! The original implementation keeps a pool of FFTW plans indexed by `omp_get_thread_num()` and
//! guards plan creation with `#pragma omp critical`.  Here the plans live in the
//! per-worker [`Fftcc2DWorkspace`] that `rayon` hands out through
//! `for_each_init`, so there is no pool, no critical section, and no chance of a
//! thread-index overflow.
//!
//! # The correlation itself
//!
//! The reference and target subsets are zero-mean normalised, transformed, and
//! multiplied as `conj(R) * T` in the frequency domain.  The inverse transform
//! then holds the cross-correlation surface
//!
//! ```text
//! corr[k] = N * sum_n r[n] * t[n + k],      N = nx * ny
//! ```
//!
//! with the `N` left in because `rustfft` does not normalise the inverse
//! transform.  Its argmax is the integer-pixel displacement.  Writing `|r|` and
//! `|t|` for the zero-mean L2 norms of the two subsets, the peak value is the
//! numerator of the ZNCC and the denominator is `N * |r| * |t|`:
//!
//! ```text
//! zncc = max(corr) / (N * |r| * |t|)
//! ```
//!
//! Note that the norms are the norms themselves, **not** sums of squares --
//! `simd::zero_mean_in_place` already returns the square root.  Getting this
//! one wrong scales every reported ZNCC by a factor of a few hundred, which is
//! invisible to a test that only asserts a lower bound; see
//! `tests::the_reported_zncc_is_a_naive_circular_correlation`.
//!
//! Because the subset is `2*rx` by `2*ry` (even, with no centre pixel), the
//! wrapped half of the correlation surface is exactly the negative-lag half,
//! which is why the argmax is folded back by `-subset_width` / `-subset_height`.

use crate::config::{check_pair_2d, check_pair_3d, Dic2D, Dvc3D, SubsetSizing};
use crate::fft::{RealFft2D, RealFft3D};
use hicorr_core::error::{CorrError, Result};
use hicorr_core::image::{Image2D, Image3D};
use hicorr_core::poi::{Poi2D, Poi3D, ZNCC_OUT_OF_BOUNDS};
use hicorr_core::simd;
use rustfft::num_complex::Complex32;
use std::collections::hash_map::Entry;
use std::collections::HashMap;
use std::sync::Arc;

/// Multiply two half-spectra as `conj(a) * b`, elementwise.
///
/// `(ar - i ai)(br + i bi) = (ar*br + ai*bi) + i(ar*bi - ai*br)`.
#[inline]
fn cross_spectrum(a: &[Complex32], b: &[Complex32], out: &mut [Complex32]) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), out.len());
    for ((dst, x), y) in out.iter_mut().zip(a.iter()).zip(b.iter()) {
        *dst = Complex32::new(
            x.re.mul_add(y.re, x.im * y.im),
            x.re.mul_add(y.im, -(x.im * y.re)),
        );
    }
}

/// Find the index of the largest value, starting from `-2.0` exactly like the
/// C++ code so that an all-negative surface still yields index 0.
#[inline]
fn argmax(values: &[f32]) -> (f32, usize) {
    let mut best = -2.0f32;
    let mut index = 0usize;
    for (i, &v) in values.iter().enumerate() {
        if v > best {
            best = v;
            index = i;
        }
    }
    (best, index)
}

// ---------------------------------------------------------------------------
// 2D
// ---------------------------------------------------------------------------

/// Scratch space for one worker thread of [`Fftcc2D`].
///
/// Holds the FFT plans and every intermediate buffer, so correlating a POI
/// performs no allocation at all.
#[derive(Default)]
pub struct Fftcc2DWorkspace {
    plans: HashMap<(u32, u32), Box<Fft2DBuffers>>,
    nx: usize,
    ny: usize,
}

struct Fft2DBuffers {
    fft: RealFft2D,
    ref_subset: Vec<f32>,
    tar_subset: Vec<f32>,
    spec_ref: Vec<Complex32>,
    spec_tar: Vec<Complex32>,
    spec_cc: Vec<Complex32>,
    corr: Vec<f32>,
}

impl Fftcc2DWorkspace {
    /// Get (or build) the plan bundle for a `nx * ny` subset.
    ///
    /// Plans and buffers are cached per subset geometry, so the hot loop never
    /// allocates and never re-plans an FFT.  Realistically there is one entry
    /// per run; a `HashMap` rather than a single slot because self-adaptive
    /// subset sizing can legitimately produce a handful of geometries.
    fn buffers(&mut self, nx: usize, ny: usize) -> Result<&mut Fft2DBuffers> {
        let key = (nx as u32, ny as u32);
        if let Entry::Vacant(slot) = self.plans.entry(key) {
            let fft = RealFft2D::new(nx, ny)?;
            let spec_len = fft.spectrum_len();
            let zero = Complex32::new(0.0, 0.0);
            slot.insert(Box::new(Fft2DBuffers {
                fft,
                ref_subset: vec![0.0; nx * ny],
                tar_subset: vec![0.0; nx * ny],
                spec_ref: vec![zero; spec_len],
                spec_tar: vec![zero; spec_len],
                spec_cc: vec![zero; spec_len],
                corr: vec![0.0; nx * ny],
            }));
        }
        self.nx = nx;
        self.ny = ny;
        Ok(self.plans.get_mut(&key).expect("just inserted"))
    }
}

/// FFT cross-correlation for 2D DIC.
///
/// Integer-pixel initial guess only: the search is a peak pick over the
/// correlation surface, so the answer is always an integer displacement. Follow
/// it with [`crate::icgn::Icgn2D1`] to get subpixel accuracy.
///
/// # The ZNCC this reports is not the ZNCC you filter on
///
/// Two things make the number stored in the POI's `result.zncc` a lower bound
/// rather than a quality score:
///
/// * **The correlation is circular.** The subset is correlated with itself
///   through the FFT, so at a lag of `k` a fraction `~(|k_x|*ny + |k_y|*nx) /
///   (nx*ny)` of the window wraps onto the opposite edge and lines up with
///   unrelated speckle. At lag zero there is no wrap and the score reaches 1
///   exactly; at lag (3, -2) on a 40x40 window about 12% of the terms are
///   noise, and a perfectly matched pair scores around 0.8.
/// * **The normalisation uses the initial guess, not the peak.** The mean and
///   the L2 norm of the target subset are taken at the subset position implied
///   by the incoming guess. If the guess is a long way off, the norm belongs to
///   a different piece of the image.
///
/// So a low ZNCC here does **not** mean the point is bad. Judge the field after
/// refinement, where [`crate::icgn`] reports a true ZNSSD-derived ZNCC (0.999x
/// for a good point) that is directly comparable across POIs.
pub struct Fftcc2D {
    ref_img: Arc<Image2D>,
    tar_img: Arc<Image2D>,
    sizing: SubsetSizing,
    speckle_radius: f32,
}

impl Fftcc2D {
    /// Build with fixed subset radii, matching the original implementation's constructor.
    pub fn new(ref_img: Arc<Image2D>, tar_img: Arc<Image2D>, rx: i32, ry: i32) -> Result<Self> {
        check_pair_2d(&ref_img, &tar_img)?;
        if rx < 1 || ry < 1 {
            return Err(CorrError::InvalidSubset { rx, ry });
        }
        Ok(Fftcc2D {
            ref_img,
            tar_img,
            sizing: SubsetSizing::Fixed { rx, ry },
            speckle_radius: 4.0,
        })
    }

    /// Choose how the subset radius is picked per POI.
    pub fn set_sizing(&mut self, sizing: SubsetSizing) {
        self.sizing = sizing;
    }

    /// Speckle radius used by [`SubsetSizing::Auto`].
    pub fn set_speckle_radius(&mut self, r: f32) {
        self.speckle_radius = r;
    }

    /// FFT-CC needs no precomputation; this exists so callers can follow the
    /// same `prepare()` / `compute()` rhythm as the iterative algorithms.
    pub fn prepare(&mut self) -> Result<()> {
        Ok(())
    }

    /// The reference image.
    pub fn reference_image(&self) -> &Arc<Image2D> {
        &self.ref_img
    }

    /// The target image.
    pub fn target_image(&self) -> &Arc<Image2D> {
        &self.tar_img
    }

    /// Core routine. `poi.deformation.{u,v}` is the initial guess on entry and
    /// the refined integer-pixel displacement on exit.
    fn correlate(&self, poi: &mut Poi2D, ws: &mut Fftcc2DWorkspace) {
        let (rx, ry) = self.sizing.resolve_2d(poi, self.speckle_radius);
        if rx < 1 || ry < 1 {
            poi.result.zncc = ZNCC_OUT_OF_BOUNDS;
            return;
        }
        // Note the deliberate absence of the `+1`: the FFT subset is even-sized
        // so that the correlation surface is exactly the cyclic convolution.
        let nx = (2 * rx) as usize;
        let ny = (2 * ry) as usize;

        let initial = poi.deformation.displacement();
        let (w, h) = self.ref_img.dims();
        let (iw, ih) = (w as i32, h as i32);

        // Same boundary test as the original implementation, including the displaced centre.
        let cx = poi.location.x as i32;
        let cy = poi.location.y as i32;
        let tx = (poi.location.x + initial.x) as i32;
        let ty = (poi.location.y + initial.y) as i32;
        if cx < rx
            || cx >= iw - rx
            || cy < ry
            || cy >= ih - ry
            || tx < rx
            || tx >= iw - rx
            || ty < ry
            || ty >= ih - ry
        {
            return;
        }

        let mut result = None;
        let ref_src = self.ref_img.as_slice();
        let tar_src = self.tar_img.as_slice();
        let x0 = poi.location.x as i32 - rx;
        let y0 = poi.location.y as i32 - ry;
        let x1 = (poi.location.x + initial.x) as i32 - rx;
        let y1 = (poi.location.y + initial.y) as i32 - ry;

        let bufs = match ws.buffers(nx, ny) {
            Ok(b) => b,
            Err(_) => {
                poi.result.zncc = ZNCC_OUT_OF_BOUNDS;
                return;
            }
        };

        // --- fill the two subsets -------------------------------------------
        // Integer truncation of the sample position, exactly as the C++ code.
        for r in 0..ny {
            let rr = (y0 + r as i32) as usize * w + x0 as usize;
            bufs.ref_subset[r * nx..(r + 1) * nx].copy_from_slice(&ref_src[rr..rr + nx]);
            let tr = (y1 + r as i32) as usize * w + x1 as usize;
            bufs.tar_subset[r * nx..(r + 1) * nx].copy_from_slice(&tar_src[tr..tr + nx]);
        }

        // --- zero-mean normalise --------------------------------------------
        let ref_norm = simd::zero_mean_in_place(&mut bufs.ref_subset);
        let tar_norm = simd::zero_mean_in_place(&mut bufs.tar_subset);

        // --- forward, cross-multiply, inverse --------------------------------
        let fwd_ok = bufs
            .fft
            .forward(&mut bufs.ref_subset, &mut bufs.spec_ref)
            .and_then(|()| bufs.fft.forward(&mut bufs.tar_subset, &mut bufs.spec_tar))
            .is_ok();

        if fwd_ok {
            let Fft2DBuffers {
                fft,
                spec_ref,
                spec_tar,
                spec_cc,
                corr,
                ..
            } = bufs;
            cross_spectrum(spec_ref, spec_tar, spec_cc);
            if fft.inverse(spec_cc, corr).is_ok() {
                let (max_value, max_index) = argmax(corr);
                let mut du = (max_index % nx) as i32;
                let mut dv = (max_index / nx) as i32;
                if du > rx {
                    du -= nx as i32;
                }
                if dv > ry {
                    dv -= ny as i32;
                }
                // rustfft leaves the inverse transform unnormalised, so
                // `corr[k] = N * sum(r * t)`. Dividing by `N` recovers the
                // numerator of the ZNCC; `ref_norm` and `tar_norm` are already
                // the zero-mean L2 norms, i.e. the denominator.
                result = Some((
                    du as f32 + initial.x,
                    dv as f32 + initial.y,
                    max_value / ((nx * ny) as f32 * ref_norm * tar_norm),
                ));
            }
        }

        match result {
            Some((u, v, zncc)) => {
                poi.deformation.u = u;
                poi.deformation.v = v;
                poi.result.u0 = initial.x;
                poi.result.v0 = initial.y;
                poi.result.zncc = zncc;
            }
            None => poi.result.zncc = ZNCC_OUT_OF_BOUNDS,
        }
    }
}

impl Dic2D for Fftcc2D {
    type Workspace = Fftcc2DWorkspace;

    fn workspace(&self) -> Self::Workspace {
        Fftcc2DWorkspace::default()
    }

    fn compute(&self, poi: &mut Poi2D, ws: &mut Self::Workspace) {
        self.correlate(poi, ws);
    }

    fn name(&self) -> &'static str {
        "fftcc2d"
    }
}

// ---------------------------------------------------------------------------
// 3D
// ---------------------------------------------------------------------------

/// Scratch space for one worker thread of [`Fftcc3D`].
#[derive(Default)]
pub struct Fftcc3DWorkspace {
    plans: HashMap<(u32, u32, u32), Box<Fft3DBuffers>>,
    nx: usize,
    ny: usize,
    nz: usize,
}

struct Fft3DBuffers {
    fft: RealFft3D,
    ref_subset: Vec<f32>,
    tar_subset: Vec<f32>,
    spec_ref: Vec<Complex32>,
    spec_tar: Vec<Complex32>,
    spec_cc: Vec<Complex32>,
    corr: Vec<f32>,
}

impl Fftcc3DWorkspace {
    fn buffers(&mut self, nx: usize, ny: usize, nz: usize) -> Result<&mut Fft3DBuffers> {
        let key = (nx as u32, ny as u32, nz as u32);
        if let Entry::Vacant(slot) = self.plans.entry(key) {
            let fft = RealFft3D::new(nx, ny, nz)?;
            let spec_len = fft.spectrum_len();
            let zero = Complex32::new(0.0, 0.0);
            slot.insert(Box::new(Fft3DBuffers {
                fft,
                ref_subset: vec![0.0; nx * ny * nz],
                tar_subset: vec![0.0; nx * ny * nz],
                spec_ref: vec![zero; spec_len],
                spec_tar: vec![zero; spec_len],
                spec_cc: vec![zero; spec_len],
                corr: vec![0.0; nx * ny * nz],
            }));
        }
        self.nx = nx;
        self.ny = ny;
        self.nz = nz;
        Ok(self.plans.get_mut(&key).expect("just inserted"))
    }
}

/// FFT cross-correlation for volumetric DVC.
pub struct Fftcc3D {
    ref_img: Arc<Image3D>,
    tar_img: Arc<Image3D>,
    rx: i32,
    ry: i32,
    rz: i32,
}

impl Fftcc3D {
    /// Build with fixed subset radii.
    pub fn new(
        ref_img: Arc<Image3D>,
        tar_img: Arc<Image3D>,
        rx: i32,
        ry: i32,
        rz: i32,
    ) -> Result<Self> {
        check_pair_3d(&ref_img, &tar_img)?;
        if rx < 1 || ry < 1 || rz < 1 {
            return Err(CorrError::InvalidSubset3D { rx, ry, rz });
        }
        Ok(Fftcc3D {
            ref_img,
            tar_img,
            rx,
            ry,
            rz,
        })
    }

    /// FFT-CC needs no precomputation.
    pub fn prepare(&mut self) -> Result<()> {
        Ok(())
    }

    fn correlate(&self, poi: &mut Poi3D, ws: &mut Fftcc3DWorkspace) {
        let (rx, ry, rz) = (self.rx, self.ry, self.rz);
        let nx = (2 * rx) as usize;
        let ny = (2 * ry) as usize;
        let nz = (2 * rz) as usize;

        let (dw, dh, dd) = self.ref_img.dims();
        let (iw, ih, id) = (dw as i32, dh as i32, dd as i32);

        let u0 = poi.deformation.u;
        let v0 = poi.deformation.v;
        let w0 = poi.deformation.w;

        let cx = poi.location.x as i32;
        let cy = poi.location.y as i32;
        let cz = poi.location.z as i32;
        let tx = (poi.location.x + u0) as i32;
        let ty = (poi.location.y + v0) as i32;
        let tz = (poi.location.z + w0) as i32;
        if cx < rx
            || cx >= iw - rx
            || cy < ry
            || cy >= ih - ry
            || cz < rz
            || cz >= id - rz
            || tx < rx
            || tx >= iw - rx
            || ty < ry
            || ty >= ih - ry
            || tz < rz
            || tz >= id - rz
        {
            return;
        }

        let ref_src = self.ref_img.as_slice();
        let tar_src = self.tar_img.as_slice();
        let x0 = poi.location.x as i32 - rx;
        let y0 = poi.location.y as i32 - ry;
        let z0 = poi.location.z as i32 - rz;
        let x1 = (poi.location.x + u0) as i32 - rx;
        let y1 = (poi.location.y + v0) as i32 - ry;
        let z1 = (poi.location.z + w0) as i32 - rz;

        let bufs = match ws.buffers(nx, ny, nz) {
            Ok(b) => b,
            Err(_) => return,
        };

        for z in 0..nz {
            let rz_src = ((z0 + z as i32) as usize * dh + y0 as usize) * dw;
            let tz_src = ((z1 + z as i32) as usize * dh + y1 as usize) * dw;
            let zbase = z * ny * nx;
            for y in 0..ny {
                let s = rz_src + y * dw + x0 as usize;
                bufs.ref_subset[zbase + y * nx..zbase + (y + 1) * nx]
                    .copy_from_slice(&ref_src[s..s + nx]);
                let s = tz_src + y * dw + x1 as usize;
                bufs.tar_subset[zbase + y * nx..zbase + (y + 1) * nx]
                    .copy_from_slice(&tar_src[s..s + nx]);
            }
        }

        let ref_norm = simd::zero_mean_in_place(&mut bufs.ref_subset);
        let tar_norm = simd::zero_mean_in_place(&mut bufs.tar_subset);

        if bufs
            .fft
            .forward(&mut bufs.ref_subset, &mut bufs.spec_ref)
            .and_then(|()| bufs.fft.forward(&mut bufs.tar_subset, &mut bufs.spec_tar))
            .is_err()
        {
            return;
        }

        let Fft3DBuffers {
            fft,
            spec_ref,
            spec_tar,
            spec_cc,
            corr,
            ..
        } = bufs;
        cross_spectrum(spec_ref, spec_tar, spec_cc);
        if fft.inverse(spec_cc, corr).is_err() {
            return;
        }

        let (max_value, max_index) = argmax(corr);
        let mut du = (max_index % nx) as i32;
        let mut dv = ((max_index / nx) % ny) as i32;
        let mut dw_ = (max_index / (nx * ny)) as i32;
        if du > rx {
            du -= nx as i32;
        }
        if dv > ry {
            dv -= ny as i32;
        }
        if dw_ > rz {
            dw_ -= nz as i32;
        }

        poi.deformation.u = du as f32 + u0;
        poi.deformation.v = dv as f32 + v0;
        poi.deformation.w = dw_ as f32 + w0;
        poi.result.u0 = u0;
        poi.result.v0 = v0;
        poi.result.w0 = w0;
        poi.result.zncc = max_value / ((nx * ny * nz) as f32 * ref_norm * tar_norm);
    }
}

impl Dvc3D for Fftcc3D {
    type Workspace = Fftcc3DWorkspace;

    fn workspace(&self) -> Self::Workspace {
        Fftcc3DWorkspace::default()
    }

    fn compute(&self, poi: &mut Poi3D, ws: &mut Self::Workspace) {
        self.correlate(poi, ws);
    }

    fn name(&self) -> &'static str {
        "fftcc3d"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{
        speckle, speckle_3d, translate, translate_subpixel, translate_subpixel_3d,
    };

    /// The textbook ZNCC of two equally sized windows, in `f64`, with no FFT
    /// anywhere near it.
    fn naive_zncc(a: &[f32], b: &[f32]) -> f32 {
        let mean = |v: &[f32]| v.iter().map(|x| *x as f64).sum::<f64>() / v.len() as f64;
        let (ma, mb) = (mean(a), mean(b));
        let (mut num, mut da, mut db) = (0.0f64, 0.0f64, 0.0f64);
        for (x, y) in a.iter().zip(b) {
            let (x, y) = (*x as f64 - ma, *y as f64 - mb);
            num += x * y;
            da += x * x;
            db += y * y;
        }
        (num / (da.sqrt() * db.sqrt())) as f32
    }

    /// The *circular* ZNCC at a lag, which is what the FFT actually evaluates.
    ///
    /// Both windows are `nx * ny` row-major. The target index wraps, so this is
    /// an O(N^2) naive model of the whole FFT path: the transform, the
    /// conjugate cross-spectrum, the peak search and the normalisation. If any
    /// of them is wrong, this number and the reported one diverge.
    fn circular_zncc(r_win: &[f32], t_win: &[f32], nx: usize, ny: usize, du: i32, dv: i32) -> f32 {
        let mean = |v: &[f32]| v.iter().map(|x| *x as f64).sum::<f64>() / v.len() as f64;
        let (mr, mt) = (mean(r_win), mean(t_win));
        let (mut num, mut dr, mut dt) = (0.0f64, 0.0f64, 0.0f64);
        for row in 0..ny {
            for col in 0..nx {
                let a = r_win[row * nx + col] as f64 - mr;
                let sr = (row as i32 + dv).rem_euclid(ny as i32) as usize;
                let sc = (col as i32 + du).rem_euclid(nx as i32) as usize;
                let b = t_win[sr * nx + sc] as f64 - mt;
                num += a * b;
            }
        }
        for (x, y) in r_win.iter().zip(t_win) {
            let (x, y) = (*x as f64 - mr, *y as f64 - mt);
            dr += x * x;
            dt += y * y;
        }
        (num / (dr.sqrt() * dt.sqrt())) as f32
    }

    /// The `nx * ny` window of `img` whose top-left corner is `(x, y)`.
    fn window_2d(img: &Image2D, x: i32, y: i32, nx: usize, ny: usize) -> Vec<f32> {
        let w = img.dims().0;
        let src = img.as_slice();
        let mut out = Vec::with_capacity(nx * ny);
        for row in 0..ny as i32 {
            let base = (y + row) as usize * w + x as usize;
            out.extend_from_slice(&src[base..base + nx]);
        }
        out
    }

    #[test]
    fn integer_shift_is_recovered() {
        let r = Arc::new(speckle(128, 128));
        let t = Arc::new(translate(&r, 3, -2));
        let fftcc = Fftcc2D::new(r, t, 20, 20).unwrap();

        let mut poi = Poi2D::new(64.0, 64.0);
        fftcc.compute_one(&mut poi);

        assert_eq!(poi.deformation.u, 3.0, "u = {}", poi.deformation.u);
        assert_eq!(poi.deformation.v, -2.0, "v = {}", poi.deformation.v);
        // A hard upper bound as well as a lower one. A lower bound alone would
        // happily accept a ZNCC that is out by a factor of a few hundred. The
        // value is well below 1 here because the peak is three pixels off the
        // origin and the correlation is circular -- see
        // `circular_wrap_dilutes_the_peak_at_a_non_zero_lag`.
        assert!(
            (0.80..=1.0).contains(&poi.result.zncc),
            "zncc should be inside the unit interval, got {}",
            poi.result.zncc
        );
    }

    /// The definitive check of the FFT path.
    ///
    /// A naive O(N^2) circular correlation reproduces the transform, the
    /// conjugate cross-spectrum, the peak search and the normalisation. An
    /// independent implementation agreeing to four decimals leaves no room for
    /// a wrong constant.
    #[test]
    fn the_reported_zncc_is_a_naive_circular_correlation() {
        let (rx, ry) = (20i32, 20i32);
        let (nx, ny) = (2 * rx as usize, 2 * ry as usize);
        let r = Arc::new(speckle(128, 128));
        let t = Arc::new(translate(&r, 3, -2));
        let fftcc = Fftcc2D::new(r.clone(), t.clone(), rx, ry).unwrap();

        for (cx, cy) in [(64.0f32, 64.0f32), (40.0, 90.0), (100.0, 40.0)] {
            let mut poi = Poi2D::new(cx, cy);
            fftcc.compute_one(&mut poi);

            let (du, dv) = (poi.deformation.u as i32, poi.deformation.v as i32);
            let naive = circular_zncc(
                &window_2d(&r, cx as i32 - rx, cy as i32 - ry, nx, ny),
                &window_2d(&t, cx as i32 - rx, cy as i32 - ry, nx, ny),
                nx,
                ny,
                du,
                dv,
            );
            assert!(
                (poi.result.zncc - naive).abs() < 1e-4,
                "at ({cx}, {cy}): fft = {}, naive = {}",
                poi.result.zncc,
                naive
            );
        }
    }

    /// The peak of a *circular* correlation is diluted whenever the lag is not
    /// zero, because part of the window wraps onto the opposite edge and lines
    /// up with unrelated speckle.
    ///
    /// This is a property of FFT-CC, not a defect, but it means the ZNCC that
    /// FFT-CC reports is **not** comparable with the one IC-GN reports (which
    /// is a true ZNSSD-derived ZNCC, typically 0.999x). Filtering POIs on a
    /// threshold like 0.95 straight after the FFT-CC stage would throw away
    /// almost every point. The initial guess makes it worse or better: put the
    /// guess on the answer and the same pair scores ~1.
    #[test]
    fn circular_wrap_dilutes_the_peak_at_a_non_zero_lag() {
        let (rx, ry) = (20i32, 20i32);
        let r = Arc::new(speckle(128, 128));
        let t = Arc::new(translate(&r, 3, -2));
        let fftcc = Fftcc2D::new(r, t, rx, ry).unwrap();

        // Guessing zero leaves the peak at lag (3, -2), so 194 of the 1600
        // window positions wrap and contribute noise instead of signal.
        let mut from_zero = Poi2D::new(64.0, 64.0);
        fftcc.compute_one(&mut from_zero);

        // Guessing the answer moves the peak to lag zero: no wrap at all.
        let mut from_answer = Poi2D::new(64.0, 64.0);
        from_answer.deformation.u = 3.0;
        from_answer.deformation.v = -2.0;
        fftcc.compute_one(&mut from_answer);

        assert!(
            (from_answer.result.zncc - 1.0).abs() < 1e-4,
            "no wrap should mean a perfect score, got {}",
            from_answer.result.zncc
        );
        assert!(
            from_zero.result.zncc < 0.9,
            "the wrapped peak should be visibly diluted, got {}",
            from_zero.result.zncc
        );
        // The wrap fraction is (3 * 40 + 2 * 40 - 3 * 2) / 1600 = 12.1%, and
        // the wrapped terms are anti-correlated rather than merely absent, so
        // the loss is a little larger than the wrap fraction alone.
        let wrap = (3.0 * 40.0 + 2.0 * 40.0 - 3.0 * 2.0) / 1600.0;
        assert!(
            from_zero.result.zncc > 1.0 - 2.5 * wrap,
            "diluted by more than the wrap fraction explains: {}",
            from_zero.result.zncc
        );
    }

    /// Pin the normalisation constant of the FFT path against a direct
    /// summation.
    ///
    /// With an integer shift and the initial guess already on the answer the
    /// correlation peak sits at lag zero, so the FFT and the naive sum compare
    /// exactly the same two windows. Any missing factor of `N`, or a
    /// sum-of-squares confused with an L2 norm, shows up here as a factor of
    /// hundreds rather than as rounding.
    #[test]
    fn zncc_agrees_with_a_direct_summation() {
        let (rx, ry) = (20i32, 20i32);
        let (nx, ny) = (2 * rx as usize, 2 * ry as usize);
        let r = Arc::new(speckle(128, 128));
        let t = Arc::new(translate(&r, 3, -2));
        let fftcc = Fftcc2D::new(r.clone(), t.clone(), rx, ry).unwrap();

        let mut poi = Poi2D::new(64.0, 64.0);
        poi.deformation.u = 3.0; // start on the answer, so the peak is at lag 0
        poi.deformation.v = -2.0;
        fftcc.compute_one(&mut poi);

        assert_eq!((poi.deformation.u, poi.deformation.v), (3.0, -2.0));
        let direct = naive_zncc(
            &window_2d(&r, 64 - rx, 64 - ry, nx, ny),
            &window_2d(&t, 64 + 3 - rx, 64 - 2 - ry, nx, ny),
        );
        assert!(
            (poi.result.zncc - direct).abs() < 1e-4,
            "fft zncc = {}, direct = {}",
            poi.result.zncc,
            direct
        );
        assert!(direct > 0.99, "the fixture itself is poor: {direct}");
    }

    #[test]
    fn initial_guess_is_added_to_the_result() {
        let r = Arc::new(speckle(128, 128));
        let t = Arc::new(translate(&r, 3, -2));
        let fftcc = Fftcc2D::new(r, t, 20, 20).unwrap();

        let mut poi = Poi2D::new(64.0, 64.0);
        poi.deformation.u = 3.0; // start already on the answer
        poi.deformation.v = -2.0;
        fftcc.compute_one(&mut poi);

        assert_eq!(poi.deformation.u, 3.0);
        assert_eq!(poi.deformation.v, -2.0);
        assert_eq!(poi.result.u0, 3.0);
        assert_eq!(poi.result.v0, -2.0);
    }

    /// Two identical windows correlate perfectly, so the ZNCC is exactly 1.
    /// Anything that scales the correlation without scaling the norm shows up
    /// as an immediate, unambiguous failure.
    #[test]
    fn identical_images_give_zero_displacement() {
        let r = Arc::new(speckle(96, 96));
        let t = r.clone();
        let fftcc = Fftcc2D::new(r, t, 16, 16).unwrap();

        let mut poi = Poi2D::new(48.0, 48.0);
        fftcc.compute_one(&mut poi);
        assert_eq!((poi.deformation.u, poi.deformation.v), (0.0, 0.0));
        assert!(
            (poi.result.zncc - 1.0).abs() < 1e-4,
            "zncc = {}",
            poi.result.zncc
        );
    }

    /// A subpixel shift cannot reach 1, but it must stay below it.
    ///
    /// The exact integer peak is deliberately not asserted. For a shift of
    /// -2.6 px the correlation surface at lag -2 and lag -3 differ by well
    /// under a percent, and the circular wrap nudges the winner toward zero, so
    /// which one wins flips with the speckle pattern under the window (here it
    /// is -2 at x = 40 but -3 at x = 80 and 120). That marginality is the whole
    /// reason the pipeline runs a subpixel refinement afterwards.
    #[test]
    fn subpixel_shift_stays_inside_the_unit_interval() {
        let r = Arc::new(speckle(160, 160));
        let t = Arc::new(translate_subpixel(&r, 3.4, -2.6).unwrap());
        let fftcc = Fftcc2D::new(r, t, 20, 20).unwrap();

        for cx in [40.0f32, 80.0, 120.0] {
            let mut poi = Poi2D::new(cx, cx);
            fftcc.compute_one(&mut poi);
            // The upper bound is the point: a normalisation error of any kind
            // pushes this above 1.
            assert!(
                (0.7..=1.0).contains(&poi.result.zncc),
                "at {cx}: zncc = {}",
                poi.result.zncc
            );
            // Integral, and within one pixel of the truth.
            assert_eq!(poi.deformation.u, poi.deformation.u.trunc(), "at {cx}");
            assert_eq!(poi.deformation.v, poi.deformation.v.trunc(), "at {cx}");
            assert!((poi.deformation.u - 3.4).abs() <= 1.0, "at {cx}");
            assert!((poi.deformation.v + 2.6).abs() <= 1.0, "at {cx}");
        }
    }

    #[test]
    fn a_three_d_subset_also_reports_a_bounded_zncc() {
        let r = Arc::new(speckle_3d(64, 64, 64));
        let t = Arc::new(translate_subpixel_3d(&r, 2.0, -1.0, 1.0).unwrap());
        let fftcc = Fftcc3D::new(r, t, 12, 12, 12).unwrap();

        let mut poi = Poi3D::new(32.0, 32.0, 32.0);
        fftcc.compute_one(&mut poi);

        assert_eq!(poi.deformation.u, 2.0);
        assert_eq!(poi.deformation.v, -1.0);
        assert_eq!(poi.deformation.w, 1.0);
        assert!(
            (0.7..=1.0).contains(&poi.result.zncc),
            "zncc = {}",
            poi.result.zncc
        );
    }

    #[test]
    fn boundary_poi_is_skipped() {
        let r = Arc::new(speckle(64, 64));
        let t = r.clone();
        let fftcc = Fftcc2D::new(r, t, 16, 16).unwrap();

        let mut poi = Poi2D::new(8.0, 8.0);
        let before = poi.result.zncc;
        fftcc.compute_one(&mut poi);
        // The original implementation leaves the POI untouched when it is too close to the border.
        assert_eq!(poi.result.zncc, before);
    }

    #[test]
    fn parallel_and_serial_agree() {
        let r = Arc::new(speckle(160, 160));
        let t = Arc::new(translate(&r, -4, 5));
        let fftcc = Fftcc2D::new(r, t, 16, 16).unwrap();

        let mut a = hicorr_core::poi::grid_poi_2d(30.0, 130.0, 10.0, 30.0, 130.0, 10.0);
        let mut b = a.clone();
        fftcc.compute_all(&mut a);
        fftcc.compute_all_serial(&mut b);

        for (p, q) in a.iter().zip(b.iter()) {
            assert_eq!(p.deformation.u, q.deformation.u);
            assert_eq!(p.deformation.v, q.deformation.v);
            assert_eq!(p.result.zncc, q.result.zncc);
        }
        // Every interior POI should have locked onto the true shift.
        for p in &a {
            assert_eq!(p.deformation.u, -4.0);
            assert_eq!(p.deformation.v, 5.0);
        }
    }
}
