//! Gaussian blurring, resampling and the scale-space bookkeeping both SIFT
//! variants share.
//!
//! # Boundary condition
//!
//! Every convolution here uses **whole-sample-symmetric mirror extension**
//! (`-1 -> 1`, `n -> n - 2`), the same rule as the image interpolators in
//! `hicorr-core`.  It is the boundary condition under which the scale-space is
//! free of the step discontinuity a zero-order clamp would introduce -- and a
//! step is exactly what a difference-of-Gaussian detector would report as a
//! keypoint, so getting this wrong shows up as a row of spurious detections
//! hugging every edge.
//!
//! # Separability
//!
//! A 2D Gaussian is the outer product of two 1D kernels, so an `r`-radius blur
//! costs `2(2r+1)` multiply-adds per pixel instead of `(2r+1)^2`.  For the
//! smallest useful radius (3) that is 14 against 49, and the gap widens fast.
//! The 3D case is the same argument one dimension up: `3(2r+1)` against
//! `(2r+1)^3`.
//!
//! The price is an intermediate buffer, and for the vertical pass an access
//! pattern that walks *down* a column.  The buffer is a caller-supplied
//! scratch slice so that a pyramid build -- which blurs tens of layers in a
//! row -- reuses one allocation rather than making tens.

use hicorr_core::interp::mirror_index;

/// The 1D Gaussian kernel for `sigma`, truncated at `ceil(3 sigma)` and
/// normalised.
///
/// `radius = ceil(3 sigma)` keeps 99.7% of the mass, which is the usual choice
/// and the one OpenCV and the original implementation both make.  `sigma <= 0` yields a radius-1
/// identity kernel rather than a division by zero.
///
/// The kernel is returned as **half** a symmetric kernel: `k[0]` is the centre
/// weight and `k[i]` the weight at offset `+i`, which is also the weight at
/// `-i`.  Convolution therefore reads `k[0]*x[j] + sum_i k[i]*(x[j-i] + x[j+i])`
/// -- one multiply per *pair* of taps, and no need to index a kernel twice as
/// long.
pub fn gaussian_kernel(sigma: f32) -> Vec<f32> {
    let radius = kernel_radius(sigma);
    let mut k = vec![0.0f32; radius + 1];
    if sigma <= 0.0 {
        k[0] = 1.0;
        return k;
    }
    let inv = 1.0 / (2.0 * sigma * sigma);
    // The running total must not live in `k[0]`: `k[0]` is the centre *weight*
    // (1 before normalisation), while the total is 1 + 2*sum(k[1..]).  Folding
    // them together and then scaling the total by its own reciprocal leaves
    // `k[0] = 1` and makes the kernel sum to `2 - 1/total` -- which is a
    // silently wider blur, not a crash.
    let mut total = 1.0f32;
    for (i, slot) in k.iter_mut().enumerate().skip(1) {
        let x = i as f32;
        *slot = (-x * x * inv).exp();
        total += 2.0 * *slot;
    }
    let norm = 1.0 / total;
    k[0] = norm;
    for v in k[1..].iter_mut() {
        *v *= norm;
    }
    k
}

/// `ceil(3 sigma)`, floored at 1.
#[inline]
pub fn kernel_radius(sigma: f32) -> usize {
    if sigma <= 0.0 {
        return 1;
    }
    let r = (3.0 * sigma).ceil();
    if r < 1.0 {
        1
    } else {
        r as usize
    }
}

/// The blur that composes with an existing blur of `sigma_in` to give
/// `sigma_out`.
///
/// Gaussians compose in quadrature, so a layer that is already blurred by
/// `sigma_in` needs only `sqrt(sigma_out^2 - sigma_in^2)` more.  This is what
/// makes an octave's layers cheap: each is one small blur from the previous,
/// never a blur from the original.
///
/// Returns `None` when `sigma_out <= sigma_in` -- the layer would have to be
/// *sharpened*, which no convolution can do, so the caller has a scheduling
/// bug rather than a numerical one.
#[inline]
pub fn incremental_sigma(sigma_out: f32, sigma_in: f32) -> Option<f32> {
    let d = sigma_out * sigma_out - sigma_in * sigma_in;
    if d <= 0.0 {
        None
    } else {
        Some(d.sqrt())
    }
}

/// Blur a `w x h` single-channel image with a separable Gaussian.
///
/// `scratch` must be at least `w * h` and is fully overwritten. `dst` and `src`
/// may not overlap.
pub fn blur_2d(src: &[f32], w: usize, h: usize, sigma: f32, scratch: &mut [f32], dst: &mut [f32]) {
    if w == 0 || h == 0 {
        return;
    }
    let k = gaussian_kernel(sigma);
    let r = k.len() - 1;
    if r == 0 {
        dst[..w * h].copy_from_slice(&src[..w * h]);
        return;
    }
    blur_2d_x(src, w, h, &k, scratch);
    blur_2d_y(scratch, w, h, &k, dst);
}

/// The horizontal half of [`blur_2d`], writing `w x h` into `dst`.
///
/// Exposed because a separable blur is sometimes wanted one axis at a time --
/// a caller who has already blurred vertically does not want to pay for it
/// again -- and because [`blur_2d`] is then just the two halves in sequence.
/// `k` is a half-kernel from [`gaussian_kernel`]: `k[0]` is the centre tap and
/// `k[i]` is the weight at both `+i` and `-i`.
pub fn blur_2d_x(src: &[f32], w: usize, h: usize, k: &[f32], dst: &mut [f32]) {
    use rayon::prelude::*;
    let wl = w as i64;
    dst[..w * h]
        .par_chunks_mut(w)
        .enumerate()
        .for_each(|(row, out)| {
            let line = &src[row * w..(row + 1) * w];
            for (c, slot) in out.iter_mut().enumerate() {
                let ci = c as i64;
                let mut acc = k[0] * line[c];
                for (i, &ki) in k.iter().enumerate().skip(1) {
                    let i = i as i64;
                    let a = mirror_index(ci - i, wl) as usize;
                    let b = mirror_index(ci + i, wl) as usize;
                    acc += ki * (line[a] + line[b]);
                }
                *slot = acc;
            }
        });
}

/// The vertical half of [`blur_2d`].
pub fn blur_2d_y(src: &[f32], w: usize, h: usize, k: &[f32], dst: &mut [f32]) {
    use rayon::prelude::*;
    let hl = h as i64;
    dst[..w * h]
        .par_chunks_mut(w)
        .enumerate()
        .for_each(|(row, out)| {
            let ri = row as i64;
            let mut acc = vec![0.0f32; w];
            for (c, slot) in acc.iter_mut().enumerate() {
                *slot = k[0] * src[row * w + c];
            }
            for (i, &ki) in k.iter().enumerate().skip(1) {
                let i = i as i64;
                let a = mirror_index(ri - i, hl) as usize * w;
                let b = mirror_index(ri + i, hl) as usize * w;
                for c in 0..w {
                    acc[c] += ki * (src[a + c] + src[b + c]);
                }
            }
            out.copy_from_slice(&acc);
        });
}

/// Blur with a caller-supplied kernel, splitting the work into a horizontal
/// pass into `scratch` and a vertical pass into `dst`.
///
/// Exists for the anisotropic 3D case, where each axis has its own radius
/// because the physical voxel size differs per axis.
pub fn blur_2d_with_kernel(
    src: &[f32],
    w: usize,
    h: usize,
    k: &[f32],
    scratch: &mut [f32],
    dst: &mut [f32],
) {
    if w == 0 || h == 0 {
        return;
    }
    if k.len() == 1 {
        dst[..w * h].copy_from_slice(&src[..w * h]);
        return;
    }
    blur_2d_x(src, w, h, k, scratch);
    blur_2d_y(scratch, w, h, k, dst);
}

/// Halve an image by taking every second sample, starting at `(0, 0)`.
///
/// No prefilter: the caller is expected to have blurred first, which is how
/// both pyramids here are built.  A bare decimation would alias, and aliasing
/// in a DoG pyramid manufactures extrema that are not in the specimen.
pub fn downsample_2d(src: &[f32], w: usize, _h: usize, dst: &mut [f32], dw: usize, dh: usize) {
    for r in 0..dh {
        let srow = &src[(r * 2) * w..(r * 2) * w + dw * 2];
        let drow = &mut dst[r * dw..(r + 1) * dw];
        for c in 0..dw {
            drow[c] = srow[c * 2];
        }
    }
}

/// Double an image with bilinear interpolation, **sample-aligned**.
///
/// The sample positions are `src = dst * 0.5`, so `dst[2c] == src[c]` exactly
/// and `dst[2c + 1]` is the midpoint between two source samples.  Clamping at
/// the edges then costs nothing, because no sample is ever asked for outside
/// `[0, n - 1]`.
///
/// The alternative -- the "half-pixel centre" convention `src = (dst + 0.5)/2 -
/// 0.5`, which is what OpenCV's `resize` uses -- places the upsampled grid a
/// quarter pixel off the original.  That is not wrong in itself (the same shift
/// applies to every image, so a *relative* displacement is unaffected), but it
/// breaks the round trip: decimating the doubled image would not return the
/// original, which makes the pyramid's octave-0 layer a subtly different
/// picture from the input and is a nasty thing to debug later.  Sample-aligned
/// doubling keeps `upsample` and [`downsample_2d`] exact inverses on the
/// samples they share.
pub fn upsample_2d(src: &[f32], w: usize, h: usize, dst: &mut [f32]) {
    let dw = w * 2;
    let dh = h * 2;
    for r in 0..dh {
        let sy = r as f32 * 0.5;
        let y0 = (sy.floor() as usize).min(h - 1);
        let y1 = (y0 + 1).min(h - 1);
        let fy = sy - y0 as f32;
        for c in 0..dw {
            let sx = c as f32 * 0.5;
            let x0 = (sx.floor() as usize).min(w - 1);
            let x1 = (x0 + 1).min(w - 1);
            let fx = sx - x0 as f32;
            let top = src[y0 * w + x0] * (1.0 - fx) + src[y0 * w + x1] * fx;
            let bot = src[y1 * w + x0] * (1.0 - fx) + src[y1 * w + x1] * fx;
            dst[r * dw + c] = top * (1.0 - fy) + bot * fy;
        }
    }
}

/// Halve a volume by taking every second voxel on each axis.
pub fn downsample_3d(
    src: &[f32],
    w: usize,
    h: usize,
    dst: &mut [f32],
    dw: usize,
    dh: usize,
    dd: usize,
) {
    let sw = w;
    let sh = h;
    for z in 0..dd {
        for y in 0..dh {
            let sbase = (z * 2) * sh * sw + (y * 2) * sw;
            let dbase = z * dh * dw + y * dw;
            for x in 0..dw {
                dst[dbase + x] = src[sbase + x * 2];
            }
        }
    }
}

/// Blur a `w x h x d` volume, **separably and anisotropically**.
///
/// Each axis gets its own radius because the physical size of a voxel differs
/// per axis: a blur of `sigma` *millimetres* is a wider kernel in voxels along
/// a finely sampled axis than a coarse one.  Passing the same kernel on all
/// three axes would blur the volume by an ellipsoid, not a sphere, and the
/// descriptors that follow would not be rotation invariant -- which is the
/// whole point of the 3D orientation assignment.
///
/// `kx`, `ky`, `kz` are half-kernels from [`gaussian_kernel`]; `scratch` is
/// `w * h * d` of workspace.  `dst` and `src` may not overlap.
// Nine arguments is the honest signature here: a volume needs its three
// dimensions, its three kernels, a source, a destination and a scratch buffer,
// and bundling them into a struct would only move the list somewhere else.
#[allow(clippy::too_many_arguments)]
pub fn blur_3d(
    src: &[f32],
    w: usize,
    h: usize,
    d: usize,
    kx: &[f32],
    ky: &[f32],
    kz: &[f32],
    scratch: &mut [f32],
    dst: &mut [f32],
) {
    if w == 0 || h == 0 || d == 0 {
        return;
    }
    // Pass 1: x. src -> dst
    convolve_axis(src, w, h, d, kx, 0, dst);
    // Pass 2: y. dst -> scratch
    convolve_axis(dst, w, h, d, ky, 1, scratch);
    // Pass 3: z. scratch -> dst
    convolve_axis(scratch, w, h, d, kz, 2, dst);
}

/// One separable pass of [`blur_3d`] along `axis` (`0 = x, 1 = y, 2 = z`).
///
/// # How this is parallelised
///
/// A separable pass along one axis leaves the *other* two axes independent, so
/// the output can be cut into disjoint blocks with no synchronisation at all --
/// no locks, no atomics, no `unsafe`.  Which cut is used depends on the axis,
/// because the block has to be contiguous in the row-major layout:
///
/// | axis | block | blocks | why |
/// |------|-------|--------|-----|
/// | x | one row | `h * d` | a row is already contiguous |
/// | y | one z-slab | `d` | a column is strided, so a whole slab is the smallest contiguous unit |
/// | z | one z-slab | `d` | the pass reads `z +/- t`, so a slab must be one task |
fn convolve_axis(
    src: &[f32],
    w: usize,
    h: usize,
    d: usize,
    k: &[f32],
    axis: usize,
    dst: &mut [f32],
) {
    use rayon::prelude::*;
    if k.len() == 1 {
        dst[..w * h * d].copy_from_slice(&src[..w * h * d]);
        return;
    }
    match axis {
        // One contiguous row per task.
        0 => dst[..w * h * d]
            .par_chunks_mut(w)
            .enumerate()
            .for_each(|(row, out)| {
                let base = row * w;
                let line = &src[base..base + w];
                conv_run(line, out, w, k);
            }),
        // One z-slab per task; inside it, each column is walked.
        1 => dst[..w * h * d]
            .par_chunks_mut(h * w)
            .enumerate()
            .for_each(|(z, slab)| {
                for y in 0..h {
                    for x in 0..w {
                        slab[y * w + x] = tap_column(src, z * h * w + x, w, h, y, k);
                    }
                }
            }),
        // One z-slab per task; inside it, each (y, x) column is walked.
        _ => dst[..w * h * d]
            .par_chunks_mut(h * w)
            .enumerate()
            .for_each(|(z, slab)| {
                for y in 0..h {
                    for x in 0..w {
                        slab[y * w + x] = tap_column(src, y * w + x, h * w, d, z, k);
                    }
                }
            }),
    }
}

/// Convolve one contiguous run of `n` samples.
#[inline]
fn conv_run(src: &[f32], dst: &mut [f32], n: usize, k: &[f32]) {
    let n_i = n as i64;
    for i in 0..n {
        let ii = i as i64;
        let mut acc = k[0] * src[i];
        for (t, &kt) in k.iter().enumerate().skip(1) {
            let t = t as i64;
            acc += kt
                * (src[mirror_index(ii - t, n_i) as usize]
                    + src[mirror_index(ii + t, n_i) as usize]);
        }
        dst[i] = acc;
    }
}

/// Convolve one strided run of `n` samples: `src[base + i * stride]`.
#[inline]
fn tap_column(src: &[f32], base: usize, stride: usize, n: usize, at: usize, k: &[f32]) -> f32 {
    let n_i = n as i64;
    let at_i = at as i64;
    let mut acc = k[0] * src[base + at * stride];
    for (t, &kt) in k.iter().enumerate().skip(1) {
        let t = t as i64;
        let a = mirror_index(at_i - t, n_i) as usize;
        let b = mirror_index(at_i + t, n_i) as usize;
        acc += kt * (src[base + a * stride] + src[base + b * stride]);
    }
    acc
}

/// Build one half-kernel per axis for an anisotropic 3D blur.
///
/// `sigma` is a length in physical units -- millimetres, say -- and `unit[a]`
/// is how many of those one voxel step along axis `a` covers. The blur that is
/// wanted is a sphere in physical space, so expressed in voxels it is an
/// ellipsoid: an axis sampled more finely needs a *wider* kernel, by exactly
/// the factor `1 / unit[a]`.
///
/// # How this relates to the original implementation
///
/// The original implementation's `SIFT3D::gaussianBlur` builds its kernel from `sigma` used
/// directly as a voxel count, and stretches only the *radius* by
/// `unit_max / unit[a]`. Since a Gaussian is already negligible past three
/// sigma, widening the truncation adds no weight, so on a genuinely anisotropic
/// volume -- `unit = [0.1, 0.1, 0.5]` millimetres, say -- the blur is isotropic
/// in voxels and therefore an ellipsoid in space, which is the opposite of what
/// `setPhysicalUnit` is for.
///
/// Its *pyramid* is nevertheless correct, and it is worth being precise about
/// why, because the reason is not obvious. `createGaussianPyramid` computes
/// each layer's blur as `sqrt(kappa^2 - 1)` times the scale of
/// `gaussian_pyramid[layer_in_octave - 1]` -- an index into **octave 0's**
/// layers, not the current octave's -- so above octave 0 the value it hands to
/// `gaussianBlur` is smaller than the layer's own physical scale by
/// `2^octave`. Feeding that smaller number in as a voxel count is exactly
/// right, because the voxels are `2^octave` bigger. The two mistakes compose
/// into the correct octave-invariant voxel-space sigma.
///
/// This function reaches the same place the other way round: `sigma` is the
/// real physical increment and it is divided by the voxel size, so in the
/// pyramid -- where `unit` doubles each octave while the scale doubles with it
/// -- the voxel-space sigma is constant, and on anisotropic input it is
/// genuinely spherical. See `the_voxel_space_sigma_is_octave_invariant`.
///
/// Getting this wrong is not subtle in its consequences. Building the kernel
/// from the raw physical `sigma` over-blurs octave `o` by `2^o`: measured on
/// The original implementation's own Torus volumes, that left 2697 keypoints in octave 0, 42 in
/// octave 1, and none at all above it, and dropped the agreement with
/// The original implementation's reference keypoints from 29% within a voxel to 0.1%.
pub fn anisotropic_3d_kernels(sigma: f32, unit: [f32; 3]) -> [Vec<f32>; 3] {
    let mut ks = [Vec::new(), Vec::new(), Vec::new()];
    for (axis, slot) in ks.iter_mut().enumerate() {
        let u = if unit[axis] > 0.0 { unit[axis] } else { 1.0 };
        *slot = gaussian_kernel(sigma / u);
    }
    ks
}

#[cfg(test)]
mod tests {
    use super::*;

    fn impulse(w: usize, h: usize, x: usize, y: usize) -> Vec<f32> {
        let mut v = vec![0.0f32; w * h];
        v[y * w + x] = 1.0;
        v
    }

    #[test]
    fn a_kernel_sums_to_one() {
        for &s in &[0.5f32, 1.0, 1.6, 3.0, 7.0] {
            let k = gaussian_kernel(s);
            let sum = k[0] + 2.0 * k[1..].iter().sum::<f32>();
            assert!((sum - 1.0).abs() < 1e-6, "sigma {s} sums to {sum}");
        }
    }

    #[test]
    fn a_zero_sigma_kernel_is_an_identity() {
        let k = gaussian_kernel(0.0);
        assert_eq!(k.len(), 2);
        assert_eq!(k[0], 1.0);
        assert_eq!(k[1], 0.0);
    }

    #[test]
    fn blurring_a_constant_leaves_it_constant() {
        let (w, h) = (17usize, 13usize);
        let src = vec![3.5f32; w * h];
        let mut scratch = vec![0.0f32; w * h];
        let mut dst = vec![0.0f32; w * h];
        blur_2d(&src, w, h, 2.0, &mut scratch, &mut dst);
        for (i, &v) in dst.iter().enumerate() {
            assert!((v - 3.5).abs() < 1e-5, "pixel {i} drifted to {v}");
        }
    }

    #[test]
    fn blurring_a_ramp_preserves_the_ramp_in_the_interior() {
        // A Gaussian has zero first moment, so it cannot move a linear ramp.
        // At the mirrored border it can, which is why only the interior is
        // asserted.
        let (w, h) = (40usize, 40usize);
        let src: Vec<f32> = (0..h)
            .flat_map(|r| (0..w).map(move |c| 2.0 * c as f32 + 5.0 * r as f32))
            .collect();
        let mut scratch = vec![0.0f32; w * h];
        let mut dst = vec![0.0f32; w * h];
        blur_2d(&src, w, h, 2.0, &mut scratch, &mut dst);
        for r in 8..h - 8 {
            for c in 8..w - 8 {
                let want = 2.0 * c as f32 + 5.0 * r as f32;
                assert!((dst[r * w + c] - want).abs() < 1e-3, "at ({r},{c})");
            }
        }
    }

    #[test]
    fn blurring_preserves_total_mass() {
        let (w, h) = (23usize, 19usize);
        let src = impulse(w, h, 7, 9);
        let mut scratch = vec![0.0f32; w * h];
        let mut dst = vec![0.0f32; w * h];
        blur_2d(&src, w, h, 1.6, &mut scratch, &mut dst);
        let sum: f32 = dst.iter().sum();
        assert!((sum - 1.0).abs() < 1e-4, "mass {sum}");
    }

    #[test]
    fn a_wide_blur_is_isotropic_on_an_impulse() {
        // The 2D response to an impulse must be symmetric about the centre.
        let (w, h) = (41usize, 41usize);
        let src = impulse(w, h, 20, 20);
        let mut scratch = vec![0.0f32; w * h];
        let mut dst = vec![0.0f32; w * h];
        blur_2d(&src, w, h, 3.0, &mut scratch, &mut dst);
        for r in 0..h {
            for c in 0..w {
                let v = dst[r * w + c];
                let mirror_x = dst[r * w + (w - 1 - c)];
                let mirror_y = dst[(h - 1 - r) * w + c];
                assert!((v - mirror_x).abs() < 1e-6, "x symmetry at ({r},{c})");
                assert!((v - mirror_y).abs() < 1e-6, "y symmetry at ({r},{c})");
            }
        }
    }

    #[test]
    fn upsample_then_downsample_round_trips_a_linear_ramp() {
        // Bilinear upscaling reproduces a linear ramp exactly, so decimating
        // the result must return the original.
        let (w, h) = (16usize, 12usize);
        let src: Vec<f32> = (0..h)
            .flat_map(|r| (0..w).map(move |c| 0.25 * c as f32 - 0.75 * r as f32 + 3.0))
            .collect();
        let mut up = vec![0.0f32; w * 2 * h * 2];
        upsample_2d(&src, w, h, &mut up);
        let mut back = vec![0.0f32; w * h];
        downsample_2d(&up, w * 2, h * 2, &mut back, w, h);
        for (i, (&a, &b)) in src.iter().zip(&back).enumerate() {
            assert!((a - b).abs() < 1e-4, "sample {i}: {a} vs {b}");
        }
    }

    #[test]
    fn incremental_sigma_composes_in_quadrature() {
        let s = incremental_sigma(2.0, 1.0).unwrap();
        assert!((s * s + 1.0 - 4.0).abs() < 1e-6);
        assert!(incremental_sigma(1.0, 2.0).is_none());
        assert!(incremental_sigma(1.0, 1.0).is_none());
    }

    #[test]
    fn the_3d_blur_keeps_a_constant_and_is_separable() {
        let (w, h, d) = (9usize, 7usize, 5usize);
        let src = vec![2.25f32; w * h * d];
        let ks = anisotropic_3d_kernels(1.0, [1.0, 1.0, 1.0]);
        let mut scratch = vec![0.0f32; w * h * d];
        let mut dst = vec![0.0f32; w * h * d];
        blur_3d(
            &src,
            w,
            h,
            d,
            &ks[0],
            &ks[1],
            &ks[2],
            &mut scratch,
            &mut dst,
        );
        for &v in &dst {
            assert!((v - 2.25).abs() < 1e-4);
        }
    }

    /// Mirror extension is not mass conserving: a kernel that reaches past a
    /// face sees the mirrored copy of the impulse as well as the impulse, so
    /// the total grows.  The impulse is therefore placed further than one
    /// radius from every face, which is the regime the pyramid actually runs
    /// in -- and the regime the property is worth asserting.
    #[test]
    fn the_3d_blur_preserves_total_mass() {
        let (w, h, d) = (15usize, 13usize, 11usize);
        let (ix, iy, iz) = (7usize, 6usize, 5usize);
        let mut src = vec![0.0f32; w * h * d];
        src[iz * h * w + iy * w + ix] = 1.0;
        let sigma = 1.0;
        assert!(
            ix.min(w - 1 - ix) as f32 > 3.0 * sigma
                && iy.min(h - 1 - iy) as f32 > 3.0 * sigma
                && iz.min(d - 1 - iz) as f32 > 3.0 * sigma,
            "the impulse must clear the mirror by more than one kernel radius"
        );
        let ks = anisotropic_3d_kernels(sigma, [1.0, 1.0, 1.0]);
        let mut scratch = vec![0.0f32; w * h * d];
        let mut dst = vec![0.0f32; w * h * d];
        blur_3d(
            &src,
            w,
            h,
            d,
            &ks[0],
            &ks[1],
            &ks[2],
            &mut scratch,
            &mut dst,
        );
        let sum: f32 = dst.iter().sum();
        assert!((sum - 1.0).abs() < 1e-3, "mass {sum}");
    }

    /// A voxel that is physically twice as tall needs half the kernel taps
    /// along that axis for the same physical blur.
    #[test]
    fn anisotropic_kernels_scale_with_voxel_size() {
        let ks = anisotropic_3d_kernels(2.0, [1.0, 2.0, 1.0]);
        assert_eq!(ks[0].len(), ks[2].len());
        assert!(
            ks[1].len() < ks[0].len(),
            "the coarse axis must use fewer taps"
        );

        // The point of the anisotropy is that the blur is a *sphere* in
        // physical units. Measure each kernel's second moment in voxels and
        // scale it back by the voxel size; the three must agree.
        let unit = [1.0f32, 2.0, 1.0];
        let physical: Vec<f32> = ks
            .iter()
            .zip(unit)
            .map(|(k, u)| {
                // A half-kernel: tap 0 once, every other tap twice.
                let total: f32 = k[0] + 2.0 * k[1..].iter().sum::<f32>();
                let m2: f32 = (2.0
                    * k[1..]
                        .iter()
                        .enumerate()
                        .map(|(i, v)| (i + 1) as f32 * (i + 1) as f32 * v)
                        .sum::<f32>())
                    / total;
                m2.sqrt() * u
            })
            .collect();
        for s in &physical {
            assert!(
                (s - physical[0]).abs() < 0.05,
                "physical sigma differs per axis: {physical:?}"
            );
        }
        // And it really is the requested sigma, in physical units.
        assert!(
            (physical[0] - 2.0).abs() < 0.05,
            "physical sigma should be the requested 2, got {}",
            physical[0]
        );
    }

    /// The pyramid doubles `unit` every octave, so a kernel that ignores it
    /// blurs octave `o` by `2^o` too much. This is the invariant that the bug
    /// violated, stated in the units the pyramid actually uses: the same
    /// physical sigma must give the same *voxel* sigma in every octave.
    #[test]
    fn the_voxel_space_sigma_is_octave_invariant() {
        // Octave 0 has 1.0-unit voxels, octave 3 has 8.0-unit voxels.
        let mut seen = Vec::new();
        for octave in 0..4 {
            let unit = [2f32.powi(octave); 3];
            // `scale` doubles per octave, and the increment is proportional to
            // it -- so the physical sigma passed in doubles too.
            let sigma = 1.25 * 2f32.powi(octave);
            let ks = anisotropic_3d_kernels(sigma, unit);
            let k = &ks[0];
            let total: f32 = k[0] + 2.0 * k[1..].iter().sum::<f32>();
            let m2: f32 = (2.0
                * k[1..]
                    .iter()
                    .enumerate()
                    .map(|(i, v)| ((i + 1) * (i + 1)) as f32 * v)
                    .sum::<f32>())
                / total;
            seen.push(m2.sqrt());
        }
        for s in &seen {
            assert!(
                (s - seen[0]).abs() < 1e-3,
                "voxel-space sigma varies with octave: {seen:?}"
            );
        }
        // The absolute value carries the usual truncation bias of a kernel cut
        // at three sigma -- about 0.2% low -- so it is checked loosely. The
        // invariance above is the exact part and is checked tightly.
        assert!((seen[0] - 1.25).abs() < 5e-3, "got {}", seen[0]);
    }
}
