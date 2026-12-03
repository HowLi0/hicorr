//! Vectorised resampling of an affine lattice from a cubic B-spline control
//! net.
//!
//! # Why this exists
//!
//! Resampling the warped target subset is **95% of the cost of an IC-GN
//! iteration** -- measured, not guessed: for a 33x33 subset the resample takes
//! 18.3 ns per sample while the zero-mean, the scaled difference, the sum of
//! squares and all six steepest-descent dot products together take 1.0 ns. The
//! scalar loop in [`super::bspline`] is the whole ball game.
//!
//! It is slow because it evaluates the cubic B-spline basis twice per sample
//! (once per axis) and then does sixteen *scattered* coefficient reads, so the
//! compiler cannot vectorise the inner loop at all.
//!
//! # What the lattice gives us
//!
//! A lattice column is `x = x0 + r*dv.0 + c*du.0`. Two facts follow, and both
//! are used:
//!
//! * **Eight consecutive columns share one `floor(y)`.** `du.1` is the shear
//!   `vx`, so over eight columns `y` moves by `8*vx`, which is well under a
//!   pixel for any shear a correlation converges to. One `floor` therefore
//!   covers the whole vector.
//! * **The four taps of a row are four consecutive coefficients.** For sample
//!   `(r, c)` the tap `(k, t)` reads `coef[(yi-1+k)*width + xi-1+t]`. Holding
//!   `k` fixed, the four `t` are adjacent, so the 16 reads collapse to four
//!   *rows* of four adjacent floats.
//!
//! What remains is the column index, which does move per lane. `xi` is a
//! `floor` of an affine function, so it is not an affine function of the lane
//! and cannot be turned into a constant stride. That is what the gather is for.
//!
//! # Why gathers, and not contiguous loads
//!
//! The obvious refinement -- note that `du.0 = 1 + ux` is close to one, so
//! `floor(x)` advances by exactly one per column and the four taps of eight
//! columns form a *contiguous run of eight*, letting unaligned loads replace
//! the gathers -- was implemented first and then thrown away. It is a trap:
//! `floor(x_7) - floor(x_0) == 7` needs `du.0` inside roughly `[1, 8/7)`, so
//! any strain beyond about 12% disqualifies the chunk, and the fractional phase
//! makes it fail intermittently well below that. Measured over a sweep of
//! realistic lattices it accepted **12% of cases** and fell back to scalar for
//! the rest -- which is worse than no fast path at all, because the caller
//! cannot tell which side of the cliff a given iteration landed on.
//!
//! `_mm256_i32gather_ps` has no such cliff. It costs more per element than a
//! contiguous load, but it accepts *every* lattice, so the optimisation is
//! unconditional rather than occasional.
//!
//! # What the three shapes actually cost
//!
//! Measured on an i9-13900HX, one chunk of eight columns, 16-tap stencil,
//! minimum of seven runs of 200 000 chunks (`examples/gather_probe.rs`, since
//! deleted -- recreate it from this table if the question comes up again):
//!
//! | Inner loop | ns / chunk | ns / sample |
//! |------------|-----------:|------------:|
//! | contiguous loads (needs `rel == identity`) | 7.7 | 0.96 |
//! | two loads + blend + `vpermps` | 25.1 | 3.14 |
//! | sixteen gathers | 43.6 | 5.45 |
//!
//! So the contiguous shape is 5.7x the gather, and it is worth knowing why it
//! is *not* used: `rel == identity` means `xi(c + l) == xi(c) + l` for all
//! eight lanes, which needs the column step `du.0 = 1 + ux` to be at least
//! one. Compression -- `ux < 0`, half of any real strain field -- can never
//! satisfy it, and neither can tension beyond about 14%. A middle tier
//! (two overlapping loads blended into a 16-wide sliding window, then one
//! `vpermps` to place each lane) covers everything down to `du.0 > 0` but only
//! buys 1.7x over the gather for a large increase in code. The gather was kept
//! as the single tier because it is the one that never silently changes which
//! path a given iteration takes.
//!
//! # Correctness
//!
//! The bounds test is done **once for the whole lattice**, from
//! [`AffineGrid::bounds`], which is exact because the sample coordinates are
//! bilinear and therefore take their extremes at a corner. A lattice that
//! reaches outside the region where a cubic stencil exists is refused and the
//! caller falls back to the scalar path, which is always correct. So does a
//! non-finite lattice, a lattice narrower than one vector, and any machine
//! without AVX2+FMA.
//!
//! Because the test covers the entire lattice before the first read, every
//! index computed below is provably inside `coef` -- see the note at the
//! gather.

use super::AffineGrid;

/// Resample `grid` from `coef` into `out`, eight columns at a time.
///
/// Returns `false` if the lattice reaches outside the control net, is not
/// finite, or is narrower than one vector -- or if AVX2+FMA is unavailable.
/// `out` is then in an unspecified state and the caller must run the scalar
/// path.
pub(crate) fn resample_affine(
    coef: &[f32],
    width: usize,
    grid: &AffineGrid,
    out: &mut [f32],
) -> bool {
    if width < 4 || coef.len() < width * 4 || out.len() < grid.len() {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if crate::simd::has_avx2_fma() {
            // SAFETY: guarded by the runtime feature probe immediately above,
            // and by the bounds test inside.
            return unsafe { resample_avx2(coef, width, grid, out) };
        }
    }
    false
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn resample_avx2(coef: &[f32], width: usize, grid: &AffineGrid, out: &mut [f32]) -> bool {
    use std::arch::x86_64::*;

    let (nx, ny) = (grid.nx, grid.ny);
    if nx < 8 || ny == 0 {
        return false;
    }
    let height = coef.len() / width;

    // One test for the whole lattice. A cubic B-spline at `x` reads control
    // points `floor(x) - 1 .. floor(x) + 2`, so a lattice point needs
    // `1 <= floor(x) <= width - 3`, and likewise in `y`.
    let (min_x, max_x, min_y, max_y) = grid.bounds();
    if !(min_x.is_finite() && max_x.is_finite() && min_y.is_finite() && max_y.is_finite()) {
        return false;
    }
    if min_x.floor() < 1.0
        || min_y.floor() < 1.0
        || max_x.floor() > (width - 3) as f32
        || max_y.floor() > (height - 3) as f32
    {
        return false;
    }

    let (du0, du1) = grid.du;
    let (dv0, dv1) = grid.dv;
    let w = width as i32;

    let lanes = _mm256_setr_ps(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0);
    let du0v = _mm256_set1_ps(du0);
    let du1v = _mm256_set1_ps(du1);
    let wv = _mm256_set1_epi32(w);
    let w1v = _mm256_set1_epi32(w + 1);
    let sixth = _mm256_set1_ps(1.0 / 6.0);
    let one = _mm256_set1_ps(1.0);
    let three = _mm256_set1_ps(3.0);
    let four = _mm256_set1_ps(4.0);
    let six = _mm256_set1_ps(6.0);

    let cp = coef.as_ptr();
    let op = out.as_mut_ptr();

    for r in 0..ny {
        let xs = grid.x0 + r as f32 * dv0;
        let ys = grid.y0 + r as f32 * dv1;
        let dst_row = op.add(r * nx);

        // Chunks at 0, 8, 16, ... and then a final one pinned to `nx - 8` so
        // the last columns are covered without a masked tail. That last chunk
        // re-writes columns the previous chunk already wrote, with bit-identical
        // values -- the arithmetic below depends only on `c`, never on where
        // the chunk started -- so the overlap is harmless.
        let mut c = 0usize;
        loop {
            let cv = _mm256_set1_ps(c as f32);
            let xv = _mm256_fmadd_ps(du0v, _mm256_add_ps(lanes, cv), _mm256_set1_ps(xs));
            let yv = _mm256_fmadd_ps(du1v, _mm256_add_ps(lanes, cv), _mm256_set1_ps(ys));
            let xf = _mm256_floor_ps(xv);
            let yf = _mm256_floor_ps(yv);

            let (wx0, wx1, wx2, wx3) = basis4(_mm256_sub_ps(xv, xf), sixth, one, three, four, six);
            let (wy0, wy1, wy2, wy3) = basis4(_mm256_sub_ps(yv, yf), sixth, one, three, four, six);

            // `q` is the flat index of the *first* tap, `(yi - 1, xi - 1)`,
            // minus the row stride, so that tap `(k, t)` is one gather from
            // `cp + k*width + t` with the very same `q`. That is what lets the
            // sixteen gathers share one index vector.
            //
            // Provably in range: the bounds test above gives `yi >= 1` and
            // `xi >= 1`, so `q = (yi-1)*width + xi - 1 >= 0`; and
            // `yi + 2 <= height - 1`, `xi + 2 <= width - 1`, so the largest
            // byte touched is `coef[len - 1]`.
            let idx = _mm256_add_epi32(
                _mm256_mullo_epi32(_mm256_cvttps_epi32(yf), wv),
                _mm256_cvttps_epi32(xf),
            );
            let q = _mm256_sub_epi32(idx, w1v);

            let mut s = [_mm256_setzero_ps(); 4];
            for k in 0..4isize {
                let row = cp.offset(k * w as isize);
                let mut acc = _mm256_mul_ps(wx0, _mm256_i32gather_ps::<4>(row, q));
                acc = _mm256_fmadd_ps(wx1, _mm256_i32gather_ps::<4>(row.add(1), q), acc);
                acc = _mm256_fmadd_ps(wx2, _mm256_i32gather_ps::<4>(row.add(2), q), acc);
                acc = _mm256_fmadd_ps(wx3, _mm256_i32gather_ps::<4>(row.add(3), q), acc);
                s[k as usize] = acc;
            }

            let acc = _mm256_mul_ps(wy0, s[0]);
            let acc = _mm256_fmadd_ps(wy1, s[1], acc);
            let acc = _mm256_fmadd_ps(wy2, s[2], acc);
            let acc = _mm256_fmadd_ps(wy3, s[3], acc);
            _mm256_storeu_ps(dst_row.add(c), acc);

            if c + 8 >= nx {
                break;
            }
            c = (c + 8).min(nx - 8);
        }
    }
    true
}

/// The four cubic B-spline weights at `t`, eight lanes at a time.
///
/// Same formulas as [`super::cubic_bspline_basis`], in the same order, so the
/// vector and scalar paths agree to the last bit whenever the FMA contraction
/// happens to round the same way.
///
/// Carries its own `target_feature` so that LLVM will inline it into the
/// caller, which has the same features. (`#[inline(always)]` is rejected
/// alongside `target_feature`; same-feature inlining happens regardless.)
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn basis4(
    t: std::arch::x86_64::__m256,
    sixth: std::arch::x86_64::__m256,
    one: std::arch::x86_64::__m256,
    three: std::arch::x86_64::__m256,
    four: std::arch::x86_64::__m256,
    six: std::arch::x86_64::__m256,
) -> (
    std::arch::x86_64::__m256,
    std::arch::x86_64::__m256,
    std::arch::x86_64::__m256,
    std::arch::x86_64::__m256,
) {
    use std::arch::x86_64::*;

    let t2 = _mm256_mul_ps(t, t);
    let t3 = _mm256_mul_ps(t2, t);

    // w0 = SIXTH * (1 - t * (3 - t * (3 - t)))
    let a = _mm256_mul_ps(t, _mm256_sub_ps(three, t));
    let w0 = _mm256_mul_ps(
        sixth,
        _mm256_sub_ps(one, _mm256_mul_ps(t, _mm256_sub_ps(three, a))),
    );

    // w1 = SIXTH * (4 - t2 * (6 - 3t))  ==  SIXTH * (4 + t2 * (3t - 6))
    let e = _mm256_fmsub_ps(three, t, six);
    let w1 = _mm256_mul_ps(sixth, _mm256_add_ps(four, _mm256_mul_ps(t2, e)));

    // w2 = SIXTH * (1 + t * (3 + t * (3 - 3t)))  ==  SIXTH * (1 + t * (3 - t * (3t - 3)))
    let g = _mm256_fmsub_ps(three, t, three);
    let inner = _mm256_sub_ps(three, _mm256_mul_ps(t, g));
    let w2 = _mm256_mul_ps(sixth, _mm256_add_ps(one, _mm256_mul_ps(t, inner)));

    // w3 = SIXTH * t3
    let w3 = _mm256_mul_ps(sixth, t3);

    (w0, w1, w2, w3)
}
