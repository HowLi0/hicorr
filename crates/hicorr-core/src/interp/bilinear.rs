//! Bilinear interpolation.
//!
//! Cheap and C0-continuous: not accurate enough to drive the IC-GN iteration to
//! its final answer, but ideal for FFT cross-correlation refinement, epipolar
//! pre-matching and speckle-size estimation.

use super::{AffineGrid, Interpolation2D, Interpolation3D};
use crate::image::{Image2D, Image3D};
use std::sync::Arc;

/// Bilinear interpolation over a 2D image.
#[derive(Debug, Clone)]
pub struct Bilinear2D {
    image: Arc<Image2D>,
    width: usize,
    height: usize,
}

impl Bilinear2D {
    pub fn new(image: Arc<Image2D>) -> Self {
        let (width, height) = image.dims();
        Bilinear2D {
            image,
            width,
            height,
        }
    }

    #[inline(always)]
    fn sample_raw(&self, x: f32, y: f32) -> f32 {
        let xi = x.floor();
        let yi = y.floor();
        let fx = x - xi;
        let fy = y - yi;
        let x0 = xi as usize;
        let y0 = yi as usize;
        let d = self.image.as_slice();
        let w = self.width;
        let i00 = d[y0 * w + x0];
        let i01 = d[y0 * w + x0 + 1];
        let i10 = d[(y0 + 1) * w + x0];
        let i11 = d[(y0 + 1) * w + x0 + 1];
        let top = i00 + fx * (i01 - i00);
        let bot = i10 + fx * (i11 - i10);
        top + fy * (bot - top)
    }
}

impl Interpolation2D for Bilinear2D {
    fn prepare(&mut self) {}

    #[inline]
    fn sample(&self, x: f32, y: f32) -> f32 {
        if !self.in_bounds(x, y) {
            return -1.0;
        }
        self.sample_raw(x, y)
    }

    #[inline]
    fn in_bounds(&self, x: f32, y: f32) -> bool {
        x.is_finite()
            && y.is_finite()
            && x >= 0.0
            && y >= 0.0
            && x < (self.width - 1) as f32
            && y < (self.height - 1) as f32
    }

    fn sample_affine_grid(&self, grid: &AffineGrid, out: &mut [f32]) -> bool {
        debug_assert!(out.len() >= grid.len());
        let (min_x, max_x, min_y, max_y) = grid.bounds();
        let (fw, fh) = ((self.width - 1) as f32, (self.height - 1) as f32);
        let inside = min_x >= 0.0 && max_x < fw && min_y >= 0.0 && max_y < fh;

        if inside {
            for r in 0..grid.ny {
                let ys = grid.y0 + r as f32 * grid.dv.1;
                let xs = grid.x0 + r as f32 * grid.dv.0;
                let dst = &mut out[r * grid.nx..(r + 1) * grid.nx];
                for (c, slot) in dst.iter_mut().enumerate() {
                    *slot = self.sample_raw(xs + c as f32 * grid.du.0, ys + c as f32 * grid.du.1);
                }
            }
            return true;
        }

        let mut ok = true;
        for r in 0..grid.ny {
            let ys = grid.y0 + r as f32 * grid.dv.1;
            let xs = grid.x0 + r as f32 * grid.dv.0;
            let dst = &mut out[r * grid.nx..(r + 1) * grid.nx];
            for (c, slot) in dst.iter_mut().enumerate() {
                let x = xs + c as f32 * grid.du.0;
                let y = ys + c as f32 * grid.du.1;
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
        "bilinear2d"
    }

    fn is_ready(&self) -> bool {
        true
    }

    fn border(&self) -> usize {
        1
    }
}

/// Trilinear interpolation over a 3D volume.
#[derive(Debug, Clone)]
pub struct Bilinear3D {
    image: Arc<Image3D>,
    dim_x: usize,
    dim_y: usize,
    dim_z: usize,
}

impl Bilinear3D {
    pub fn new(image: Arc<Image3D>) -> Self {
        let (dim_x, dim_y, dim_z) = image.dims();
        Bilinear3D {
            image,
            dim_x,
            dim_y,
            dim_z,
        }
    }

    #[inline(always)]
    fn sample_raw(&self, x: f32, y: f32, z: f32) -> f32 {
        let xi = x.floor();
        let yi = y.floor();
        let zi = z.floor();
        let fx = x - xi;
        let fy = y - yi;
        let fz = z - zi;
        let (x0, y0, z0) = (xi as usize, yi as usize, zi as usize);
        let d = self.image.as_slice();
        let (w, h) = (self.dim_x, self.dim_y);
        let base = |z: usize, y: usize, x: usize| d[(z * h + y) * w + x];

        let c000 = base(z0, y0, x0);
        let c100 = base(z0, y0, x0 + 1);
        let c010 = base(z0, y0 + 1, x0);
        let c110 = base(z0, y0 + 1, x0 + 1);
        let c001 = base(z0 + 1, y0, x0);
        let c101 = base(z0 + 1, y0, x0 + 1);
        let c011 = base(z0 + 1, y0 + 1, x0);
        let c111 = base(z0 + 1, y0 + 1, x0 + 1);

        let a = c000 + fx * (c100 - c000);
        let b = c010 + fx * (c110 - c010);
        let c = c001 + fx * (c101 - c001);
        let e = c011 + fx * (c111 - c011);
        let lo = a + fy * (b - a);
        let hi = c + fy * (e - c);
        lo + fz * (hi - lo)
    }
}

impl Interpolation3D for Bilinear3D {
    fn prepare(&mut self) {}

    fn sample(&self, x: f32, y: f32, z: f32) -> f32 {
        if !self.in_bounds(x, y, z) {
            return -1.0;
        }
        self.sample_raw(x, y, z)
    }

    fn in_bounds(&self, x: f32, y: f32, z: f32) -> bool {
        x.is_finite()
            && y.is_finite()
            && z.is_finite()
            && x >= 0.0
            && y >= 0.0
            && z >= 0.0
            && x < (self.dim_x - 1) as f32
            && y < (self.dim_y - 1) as f32
            && z < (self.dim_z - 1) as f32
    }

    fn name(&self) -> &'static str {
        "bilinear3d"
    }

    fn is_ready(&self) -> bool {
        true
    }

    fn border(&self) -> usize {
        1
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::point::Point2D;

    #[test]
    fn bilinear_reproduces_pixels() {
        let img = Arc::new(Image2D::from_fn(16, 16, |r, c| (r * 16 + c) as f32));
        let interp = Bilinear2D::new(img.clone());
        for r in 0..15 {
            for c in 0..15 {
                let v = interp.sample(c as f32, r as f32);
                assert!((v - img.at(r, c)).abs() < 1e-3);
            }
        }
    }

    #[test]
    fn bilinear_is_exact_for_affine_signal() {
        let img = Arc::new(Image2D::from_fn(32, 32, |r, c| {
            3.0 * c as f32 + 5.0 * r as f32
        }));
        let interp = Bilinear2D::new(img);
        for &(x, y) in &[(3.25f32, 4.75f32), (10.5, 2.1), (20.9, 19.9)] {
            let v = interp.sample(x, y);
            let expect = 3.0 * x + 5.0 * y;
            assert!((v - expect).abs() < 1e-2, "{v} vs {expect}");
        }
    }

    #[test]
    fn out_of_range_returns_negative() {
        let img = Arc::new(Image2D::from_fn(8, 8, |_, _| 1.0));
        let interp = Bilinear2D::new(img);
        assert!(interp.sample(-1.0, 3.0) < 0.0);
        assert!(interp.sample(3.0, 100.0) < 0.0);
        assert!(interp.sample(f32::NAN, 3.0) < 0.0);
    }

    #[test]
    fn grid_sampler_matches_pointwise() {
        // Smooth signal: the two evaluation orders differ by ~1e-6 in the sample
        // position, which only matters for a discontinuous test image.
        let img = Arc::new(Image2D::from_fn(64, 64, |r, c| {
            (0.21 * c as f32).sin() * 40.0 + (0.13 * r as f32).cos() * 25.0 + 0.4 * r as f32
        }));
        let interp = Bilinear2D::new(img);
        let grid = AffineGrid {
            x0: 12.3,
            y0: 9.7,
            du: (1.02, 0.03),
            dv: (-0.02, 0.98),
            nx: 9,
            ny: 9,
        };
        let mut out = vec![0.0f32; grid.len()];
        assert!(interp.sample_affine_grid(&grid, &mut out));
        for r in 0..grid.ny {
            for c in 0..grid.nx {
                let x = grid.x0 + c as f32 * grid.du.0 + r as f32 * grid.dv.0;
                let y = grid.y0 + c as f32 * grid.du.1 + r as f32 * grid.dv.1;
                let expect = interp.sample(x, y);
                assert!(
                    (out[r * grid.nx + c] - expect).abs() < 1e-3,
                    "({r},{c}) {} vs {expect}",
                    out[r * grid.nx + c]
                );
            }
        }
    }

    #[test]
    fn grid_sampler_flags_out_of_range() {
        let img = Arc::new(Image2D::from_fn(32, 32, |r, c| (r + c) as f32));
        let interp = Bilinear2D::new(img);
        let grid = AffineGrid {
            x0: 30.0,
            y0: 4.0,
            du: (1.0, 0.0),
            dv: (0.0, 1.0),
            nx: 8,
            ny: 8,
        };
        let mut out = vec![0.0f32; grid.len()];
        assert!(!interp.sample_affine_grid(&grid, &mut out));
        assert!(out.iter().any(|&v| v < 0.0));
    }

    #[test]
    fn trilinear_reproduces_voxels() {
        let vol =
            Arc::new(Image3D::from_vec(8, 8, 8, (0..512).map(|i| i as f32).collect()).unwrap());
        let interp = Bilinear3D::new(vol.clone());
        for z in 0..7 {
            for y in 0..7 {
                for x in 0..7 {
                    let v = interp.sample(x as f32, y as f32, z as f32);
                    assert!((v - vol.at(z, y, x)).abs() < 1e-3);
                }
            }
        }
        let _ = Point2D::ZERO;
    }
}
