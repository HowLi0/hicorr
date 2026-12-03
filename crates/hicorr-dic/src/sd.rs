//! Steepest-descent image construction, shared by the iterative correlators.
//!
//! The steepest-descent image is the gradient of the reference subset projected
//! onto the basis of the shape function.  It is *the* thing that makes the
//! inverse-compositional trick pay off: because the reference subset and the
//! warp basis do not depend on the current estimate, the projection can be
//! built once per POI and reused for every iteration.
//!
//! For a 1st-order 2D shape function the six planes are
//!
//! ```text
//! [ gx, gx*xl, gx*yl, gy, gy*xl, gy*yl ]
//! ```
//!
//! and for the 2nd-order one they are the same with `gx`/`gy` also multiplied
//! by `xl*xl/2`, `xl*yl` and `yl*yl/2`, giving twelve planes.  The volumetric
//! 1st-order variant uses the same idea with `zl` in place of the quadratic
//! terms.
//!
//! Every plane is stored as one flat `Vec<f32>` rather than as a plane of a
//! `float***`: the six or twelve planes are then contiguous, which is what lets
//! [`hessian_from_sd`] reduce them with the AVX2 kernels instead of walking
//! pointers.
//!
//! # Coordinate convention
//!
//! `xl[r]`, `yl[r]`, `zl[r]` hold the local offsets `-r ..= r`, i.e.
//! `xl[i] == i as f32 - radius`.  The caller owns those buffers (they live in
//! the per-thread workspace) because rebuilding them per POI would be pure
//! overhead -- they depend only on the subset size.

use hicorr_core::simd;

/// Build the six steepest-descent planes of a 1st-order 2D shape function.
///
/// `gx`/`gy` are the flat reference gradients, `grad_w` the gradient image
/// width, `(cx, cy)` the integer subset centre and `(rx, ry)` its radii.
///
/// `nx`/`ny` must equal `2*rx + 1` and `2*ry + 1`; `xl`/`yl` must hold at least
/// `nx`/`ny` entries.  `sd` is fully overwritten.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sd_2d1(
    gx: &[f32],
    gy: &[f32],
    grad_w: usize,
    cx: i32,
    cy: i32,
    rx: i32,
    ry: i32,
    nx: usize,
    ny: usize,
    xl: &[f32],
    yl: &[f32],
    sd: &mut [Vec<f32>; 6],
) {
    // Trimming the coordinate tables to the subset extent lets the compiler
    // prove `c < nx` / `r < ny` and drop every bounds check in the inner loop.
    let xl = &xl[..nx];
    let yl = &yl[..ny];
    let c0 = (cx - rx) as usize;

    // Splitting the array once gives six independent `&mut Vec<f32>`, so the
    // per-row slices below can all be live at the same time.
    let [p0, p1, p2, p3, p4, p5] = sd;

    for (r, &ylv) in yl.iter().enumerate() {
        let base = r * nx;
        let end = base + nx;
        let g_row = (cy + r as i32 - ry) as usize * grad_w + c0;
        let gx_row = &gx[g_row..g_row + nx];
        let gy_row = &gy[g_row..g_row + nx];
        let (d0, d1, d2, d3, d4, d5) = (
            &mut p0[base..end],
            &mut p1[base..end],
            &mut p2[base..end],
            &mut p3[base..end],
            &mut p4[base..end],
            &mut p5[base..end],
        );
        for c in 0..nx {
            let xlv = xl[c];
            let vx = gx_row[c];
            let vy = gy_row[c];
            d0[c] = vx;
            d1[c] = vx * xlv;
            d2[c] = vx * ylv;
            d3[c] = vy;
            d4[c] = vy * xlv;
            d5[c] = vy * ylv;
        }
    }
}

/// Build the twelve steepest-descent planes of a 2nd-order 2D shape function.
///
/// The quadratic terms are `xl*xl/2`, `xl*yl` and `yl*yl/2`, matching the
/// `0.5` factors the original implementation bakes into `QuadraticWarp2D`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sd_2d2(
    gx: &[f32],
    gy: &[f32],
    grad_w: usize,
    cx: i32,
    cy: i32,
    rx: i32,
    ry: i32,
    nx: usize,
    ny: usize,
    xl: &[f32],
    yl: &[f32],
    sd: &mut [Vec<f32>; 12],
) {
    let xl = &xl[..nx];
    let yl = &yl[..ny];
    let c0 = (cx - rx) as usize;

    for (r, &ylv) in yl.iter().enumerate() {
        let base = r * nx;
        let g_row = (cy + r as i32 - ry) as usize * grad_w + c0;
        let gx_row = &gx[g_row..g_row + nx];
        let gy_row = &gy[g_row..g_row + nx];
        for (c, &xlv) in xl.iter().enumerate() {
            let i = base + c;
            let vx = gx_row[c];
            let vy = gy_row[c];
            let xx = 0.5 * xlv * xlv;
            let xy = xlv * ylv;
            let yy = 0.5 * ylv * ylv;
            sd[0][i] = vx;
            sd[1][i] = vx * xlv;
            sd[2][i] = vx * ylv;
            sd[3][i] = vx * xx;
            sd[4][i] = vx * xy;
            sd[5][i] = vx * yy;
            sd[6][i] = vy;
            sd[7][i] = vy * xlv;
            sd[8][i] = vy * ylv;
            sd[9][i] = vy * xx;
            sd[10][i] = vy * xy;
            sd[11][i] = vy * yy;
        }
    }
}

/// Build the twelve steepest-descent planes of a 1st-order 3D shape function.
///
/// `dx`/`dy` are the volume dimensions along x and y (the z stride is
/// `dx * dy`), matching [`hicorr_core::image::Image3D`]'s layout.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sd_3d1(
    gx: &[f32],
    gy: &[f32],
    gz: &[f32],
    dx: usize,
    dy: usize,
    cx: i32,
    cy: i32,
    cz: i32,
    rx: i32,
    ry: i32,
    rz: i32,
    nx: usize,
    ny: usize,
    nz: usize,
    xl: &[f32],
    yl: &[f32],
    zl: &[f32],
    sd: &mut [Vec<f32>; 12],
) {
    let xl = &xl[..nx];
    let yl = &yl[..ny];
    let zl = &zl[..nz];
    let c0 = (cx - rx) as usize;

    for (k, &zlv) in zl.iter().enumerate() {
        let z_base = (cz + k as i32 - rz) as usize * dx * dy;
        for (r, &ylv) in yl.iter().enumerate() {
            let g_row = z_base + (cy + r as i32 - ry) as usize * dx + c0;
            let gx_row = &gx[g_row..g_row + nx];
            let gy_row = &gy[g_row..g_row + nx];
            let gz_row = &gz[g_row..g_row + nx];
            let base = (k * ny + r) * nx;
            for (c, &xlv) in xl.iter().enumerate() {
                let i = base + c;
                let vx = gx_row[c];
                let vy = gy_row[c];
                let vz = gz_row[c];
                sd[0][i] = vx;
                sd[1][i] = vx * xlv;
                sd[2][i] = vx * ylv;
                sd[3][i] = vx * zlv;
                sd[4][i] = vy;
                sd[5][i] = vy * xlv;
                sd[6][i] = vy * ylv;
                sd[7][i] = vy * zlv;
                sd[8][i] = vz;
                sd[9][i] = vz * xlv;
                sd[10][i] = vz * ylv;
                sd[11][i] = vz * zlv;
            }
        }
    }
}

/// Accumulate `sd^T sd` into a row-major `n x n` buffer.
///
/// Only the upper triangle is computed; it is mirrored on the fly, so the
/// result is exactly symmetric rather than symmetric-up-to-rounding.
pub(crate) fn hessian_from_sd(sd: &[Vec<f32>], n: usize, out: &mut [f32]) {
    debug_assert_eq!(out.len(), n * n);
    for i in 0..n {
        for j in 0..=i {
            let v = simd::dot(&sd[i], &sd[j]);
            out[i * n + j] = v;
            out[j * n + i] = v;
        }
    }
}

/// Fill the local-offset tables `xl`, `yl` and (optionally) `zl`.
///
/// `xl[i] == i as f32 - radius`, so the values run `-radius ..= radius` and the
/// subset centre sits at index `radius`.
pub(crate) fn fill_offsets(nx: usize, ny: usize, xl: &mut Vec<f32>, yl: &mut Vec<f32>) {
    xl.clear();
    xl.extend((0..nx).map(|i| i as f32 - (nx / 2) as f32));
    yl.clear();
    yl.extend((0..ny).map(|j| j as f32 - (ny / 2) as f32));
}

/// As [`fill_offsets`], plus the z table for volumetric correlation.
pub(crate) fn fill_offsets_3d(
    nx: usize,
    ny: usize,
    nz: usize,
    xl: &mut Vec<f32>,
    yl: &mut Vec<f32>,
    zl: &mut Vec<f32>,
) {
    fill_offsets(nx, ny, xl, yl);
    zl.clear();
    zl.extend((0..nz).map(|k| k as f32 - (nz / 2) as f32));
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Allocate `n` planes of `len` zeros, the shape a workspace would hand in.
    fn planes<const N: usize>(len: usize) -> [Vec<f32>; N] {
        std::array::from_fn(|_| vec![0.0f32; len])
    }

    /// The six planes must reproduce the analytic projection for a known
    /// gradient field, and the Hessian must equal the plane Gram matrix.
    #[test]
    fn first_order_planes_match_the_analytic_projection() {
        let (nx, ny) = (5usize, 5usize);
        let (rx, ry) = (2i32, 2i32);
        // gx = x, gy = 2y over a 9x9 gradient image, subset centre at (4, 4).
        let w = 9usize;
        let gx: Vec<f32> = (0..w * w).map(|i| (i % w) as f32).collect();
        let gy: Vec<f32> = (0..w * w).map(|i| 2.0 * (i / w) as f32).collect();

        let mut xl = Vec::new();
        let mut yl = Vec::new();
        fill_offsets(nx, ny, &mut xl, &mut yl);
        assert_eq!(xl, vec![-2.0, -1.0, 0.0, 1.0, 2.0]);

        let mut sd = planes::<6>(nx * ny);
        sd_2d1(&gx, &gy, w, 4, 4, rx, ry, nx, ny, &xl, &yl, &mut sd);

        for r in 0..ny {
            let yl_v = yl[r];
            for c in 0..nx {
                let i = r * nx + c;
                let xl_v = xl[c];
                let vx = gx[(4 + r as i32 - ry) as usize * w + (4 + c as i32 - rx) as usize];
                let vy = gy[(4 + r as i32 - ry) as usize * w + (4 + c as i32 - rx) as usize];
                assert_eq!(sd[0][i], vx);
                assert_eq!(sd[1][i], vx * xl_v);
                assert_eq!(sd[2][i], vx * yl_v);
                assert_eq!(sd[3][i], vy);
                assert_eq!(sd[4][i], vy * xl_v);
                assert_eq!(sd[5][i], vy * yl_v);
            }
        }

        let mut hess = [0.0f32; 36];
        hessian_from_sd(&sd, 6, &mut hess);
        for i in 0..6 {
            for j in 0..6 {
                let expect: f32 = (0..nx * ny).map(|k| sd[i][k] * sd[j][k]).sum();
                assert!(
                    (hess[i * 6 + j] - expect).abs() < 1e-3,
                    "H[{i}][{j}] = {} expected {expect}",
                    hess[i * 6 + j]
                );
                assert_eq!(hess[i * 6 + j], hess[j * 6 + i]);
            }
        }
    }

    /// The quadratic basis must carry the `0.5` factors, because
    /// `QuadraticWarp2D` folds them into the warp matrix.
    #[test]
    fn second_order_planes_carry_the_half_factors() {
        let (nx, ny) = (3usize, 3usize);
        let w = 5usize;
        let gx: Vec<f32> = vec![1.0; w * w];
        let gy: Vec<f32> = vec![0.5; w * w];
        let mut xl = Vec::new();
        let mut yl = Vec::new();
        fill_offsets(nx, ny, &mut xl, &mut yl);
        let mut sd = planes::<12>(nx * ny);
        sd_2d2(&gx, &gy, w, 2, 2, 1, 1, nx, ny, &xl, &yl, &mut sd);

        // Local corner (xl, yl) = (1, 1) sits at index 2 * 3 + 2.
        let i = 2 * 3 + 2;
        assert_eq!(sd[3][i], 1.0 * 0.5);
        assert_eq!(sd[4][i], 1.0 * 1.0);
        assert_eq!(sd[5][i], 1.0 * 0.5);
        assert_eq!(sd[9][i], 0.5 * 0.5);
        assert_eq!(sd[10][i], 0.5 * 1.0);
        assert_eq!(sd[11][i], 0.5 * 0.5);
    }

    /// The volumetric planes must use `zl` in the fourth slot of each block.
    #[test]
    fn volumetric_planes_use_the_z_offset() {
        let (nx, ny, nz) = (3usize, 3usize, 3usize);
        let (dx, dy) = (5usize, 5usize);
        let n = dx * dy * 5;
        let gx: Vec<f32> = vec![1.0; n];
        let gy: Vec<f32> = vec![2.0; n];
        let gz: Vec<f32> = vec![3.0; n];
        let mut xl = Vec::new();
        let mut yl = Vec::new();
        let mut zl = Vec::new();
        fill_offsets_3d(nx, ny, nz, &mut xl, &mut yl, &mut zl);
        assert_eq!(zl, vec![-1.0, 0.0, 1.0]);

        let mut sd = planes::<12>(nx * ny * nz);
        sd_3d1(
            &gx, &gy, &gz, dx, dy, 2, 2, 2, 1, 1, 1, nx, ny, nz, &xl, &yl, &zl, &mut sd,
        );

        // Corner (x, y, z) = (1, 1, 1).
        let i = (2 * ny + 2) * nx + 2;
        assert_eq!(sd[0][i], 1.0);
        assert_eq!(sd[1][i], 1.0);
        assert_eq!(sd[2][i], 1.0);
        assert_eq!(sd[3][i], 1.0);
        assert_eq!(sd[4][i], 2.0);
        assert_eq!(sd[7][i], 2.0);
        assert_eq!(sd[8][i], 3.0);
        assert_eq!(sd[11][i], 3.0);
    }
}
