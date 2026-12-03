//! Image gradient maps (4th-order accurate central differences).
//!
//! The stencil is the one used by the original implementation's `Gradient2D4` / `Gradient3D4`:
//!
//! ```text
//! gx = ( f[c-2] - 8 f[c-1] + 8 f[c+1] - f[c+2] ) / 12
//! ```
//!
//! Borders are left at zero, exactly as in the original implementation; the
//! DIC algorithms reject subsets that reach into the border anyway.

use crate::error::{CorrError, Result};
use crate::image::{Image2D, Image3D};
use rayon::prelude::*;

const FIRST: f32 = 1.0 / 12.0;
const SECOND: f32 = 2.0 / 3.0;

/// 2D gradient maps (`gradient_x`, `gradient_y`, optionally `gradient_xy`).
#[derive(Debug, Clone, Default)]
pub struct Gradient2D {
    pub height: usize,
    pub width: usize,
    /// d/dx
    pub gx: Vec<f32>,
    /// d/dy
    pub gy: Vec<f32>,
    /// d2/dxdy (populated lazily by [`Gradient2D::gradient_xy`]).
    pub gxy: Vec<f32>,
}

impl Gradient2D {
    /// Compute `gx` and `gy` for an image.
    pub fn compute(image: &Image2D) -> Self {
        let (width, height) = image.dims();
        let mut g = Gradient2D {
            height,
            width,
            gx: vec![0.0; width * height],
            gy: vec![0.0; width * height],
            gxy: Vec::new(),
        };
        g.compute_x(image);
        g.compute_y(image);
        g
    }

    fn compute_x(&mut self, image: &Image2D) {
        let width = self.width;
        let src = image.as_slice();
        self.gx
            .par_chunks_mut(width)
            .enumerate()
            .for_each(|(r, out)| {
                if width < 5 {
                    return;
                }
                let row = &src[r * width..(r + 1) * width];
                let mut c = 2;
                while c + 2 < width {
                    out[c] =
                        (row[c - 2] - row[c - 1] * 8.0 + row[c + 1] * 8.0 - row[c + 2]) * FIRST;
                    c += 1;
                }
            });
    }

    fn compute_y(&mut self, image: &Image2D) {
        let (height, width) = (self.height, self.width);
        let src = image.as_slice();
        self.gy
            .par_chunks_mut(width)
            .enumerate()
            .for_each(|(r, out)| {
                if r < 2 || r + 2 >= height {
                    return;
                }
                let up2 = &src[(r - 2) * width..(r - 1) * width];
                let up1 = &src[(r - 1) * width..r * width];
                let dn1 = &src[(r + 1) * width..(r + 2) * width];
                let dn2 = &src[(r + 2) * width..(r + 3) * width];
                for c in 0..width {
                    out[c] = (up2[c] - up1[c] * 8.0 + dn1[c] * 8.0 - dn2[c]) * FIRST;
                }
            });
    }

    /// Compute (and cache) the mixed second derivative.
    pub fn gradient_xy(&mut self) -> &[f32] {
        if self.gxy.len() != self.gx.len() {
            self.compute_xy();
        }
        &self.gxy
    }

    fn compute_xy(&mut self) {
        let (height, width) = (self.height, self.width);
        if self.gx.len() != width * height {
            return;
        }
        self.gxy = vec![0.0; width * height];
        let gx = &self.gx;
        self.gxy
            .par_chunks_mut(width)
            .enumerate()
            .for_each(|(r, out)| {
                if r < 2 || r + 2 >= height {
                    return;
                }
                let up2 = &gx[(r - 2) * width..(r - 1) * width];
                let up1 = &gx[(r - 1) * width..r * width];
                let dn1 = &gx[(r + 1) * width..(r + 2) * width];
                let dn2 = &gx[(r + 2) * width..(r + 3) * width];
                for c in 0..width {
                    out[c] = (up2[c] - up1[c] * 8.0 + dn1[c] * 8.0 - dn2[c]) * FIRST;
                }
            });
    }

    /// Gradient at `(y, x)` as a pair -- same argument order as
    /// [`Image2D::at`](crate::image::Image2D::at).
    #[inline(always)]
    pub fn at(&self, y: usize, x: usize) -> (f32, f32) {
        let i = y * self.width + x;
        (self.gx[i], self.gy[i])
    }
}

/// 3D gradient maps for DVC.
#[derive(Debug, Clone, Default)]
pub struct Gradient3D {
    pub dim_x: usize,
    pub dim_y: usize,
    pub dim_z: usize,
    pub gx: Vec<f32>,
    pub gy: Vec<f32>,
    pub gz: Vec<f32>,
}

impl Gradient3D {
    /// Compute `gx`, `gy` and `gz` for a volume.
    pub fn compute(image: &Image3D) -> Result<Self> {
        let (dim_x, dim_y, dim_z) = image.dims();
        if dim_x < 5 || dim_y < 5 || dim_z < 5 {
            return Err(CorrError::VolumeTooSmall {
                dim_x,
                dim_y,
                dim_z,
                min: 5,
            });
        }
        let mut g = Gradient3D {
            dim_x,
            dim_y,
            dim_z,
            gx: vec![0.0; dim_x * dim_y * dim_z],
            gy: vec![0.0; dim_x * dim_y * dim_z],
            gz: vec![0.0; dim_x * dim_y * dim_z],
        };
        let src = image.as_slice();
        let slice = dim_x * dim_y;

        // Along x: parallelise over (z, y) lines.
        g.gx.par_chunks_mut(dim_x).enumerate().for_each(|(i, out)| {
            let row = &src[i * dim_x..(i + 1) * dim_x];
            let mut c = 2;
            while c + 2 < dim_x {
                out[c] = (row[c - 2] - row[c - 1] * 8.0 + row[c + 1] * 8.0 - row[c + 2]) * FIRST;
                c += 1;
            }
        });

        // Along y: parallelise over z slices.
        g.gy.par_chunks_mut(slice).enumerate().for_each(|(z, out)| {
            let base = z * slice;
            for y in 2..dim_y.saturating_sub(2) {
                let up2 = &src[base + (y - 2) * dim_x..base + (y - 1) * dim_x];
                let up1 = &src[base + (y - 1) * dim_x..base + y * dim_x];
                let dn1 = &src[base + (y + 1) * dim_x..base + (y + 2) * dim_x];
                let dn2 = &src[base + (y + 2) * dim_x..base + (y + 3) * dim_x];
                let dst = &mut out[y * dim_x..(y + 1) * dim_x];
                for x in 0..dim_x {
                    dst[x] = (up2[x] - up1[x] * 8.0 + dn1[x] * 8.0 - dn2[x]) * FIRST;
                }
            }
        });

        // Along z: parallelise over (y, x) lines.
        g.gz.par_chunks_mut(slice).enumerate().for_each(|(z, out)| {
            if z < 2 || z + 2 >= dim_z {
                return;
            }
            let zm2 = (z - 2) * slice;
            let zm1 = (z - 1) * slice;
            let zp1 = (z + 1) * slice;
            let zp2 = (z + 2) * slice;
            for i in 0..slice {
                out[i] =
                    (src[zm2 + i] - src[zm1 + i] * 8.0 + src[zp1 + i] * 8.0 - src[zp2 + i]) * FIRST;
            }
        });

        Ok(g)
    }

    /// Gradient at `(z, y, x)`.
    #[inline(always)]
    pub fn at(&self, z: usize, y: usize, x: usize) -> (f32, f32, f32) {
        let i = (z * self.dim_y + y) * self.dim_x + x;
        (self.gx[i], self.gy[i], self.gz[i])
    }
}

// Keep the constants referenced so the intent is explicit if someone tunes them.
#[allow(dead_code)]
const _: (f32, f32) = (SECOND, FIRST);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gradient_of_linear_ramp_is_constant() {
        // f(r, c) = 3c  ->  df/dx = 3, df/dy = 0
        let img = Image2D::from_fn(32, 32, |_, c| 3.0 * c as f32 + 10.0);
        let g = Gradient2D::compute(&img);
        for r in 4..28 {
            for c in 4..28 {
                let (gx, gy) = g.at(r, c);
                assert!((gx - 3.0).abs() < 1e-3, "gx = {gx}");
                assert!(gy.abs() < 1e-3, "gy = {gy}");
            }
        }
        // Borders stay zero, matching the original implementation.
        assert_eq!(g.at(10, 0).0, 0.0);
        assert_eq!(g.at(10, 31).0, 0.0);
        assert_eq!(g.at(0, 10).1, 0.0);
    }

    #[test]
    fn gradient_of_quadratic_is_linear() {
        // f(c) = c^2 -> f'(c) = 2c (the 4th-order stencil is exact for cubics)
        let img = Image2D::from_fn(32, 32, |_, c| (c * c) as f32);
        let g = Gradient2D::compute(&img);
        for c in 4..28 {
            let (gx, _) = g.at(10, c);
            assert!((gx - 2.0 * c as f32).abs() < 1e-2, "c = {c}, gx = {gx}");
        }
    }

    #[test]
    fn gradient_3d_matches_analytic() {
        let vol = Image3D::from_vec(
            16,
            16,
            16,
            (0..16 * 16 * 16)
                .map(|i| {
                    let x = (i % 16) as f32;
                    let y = ((i / 16) % 16) as f32;
                    let z = (i / 256) as f32;
                    2.0 * x - 3.0 * y + 0.5 * z
                })
                .collect(),
        )
        .unwrap();
        let g = Gradient3D::compute(&vol).unwrap();
        let (gx, gy, gz) = g.at(8, 8, 8);
        assert!((gx - 2.0).abs() < 1e-3);
        assert!((gy + 3.0).abs() < 1e-3);
        assert!((gz - 0.5).abs() < 1e-3);
    }
}
