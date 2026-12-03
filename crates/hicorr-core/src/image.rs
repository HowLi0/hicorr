//! Image containers.
//!
//! Grayscale data is kept in a single contiguous, row-major `Vec<f32>`.  This is
//! deliberately *not* a matrix-of-matrices: one flat allocation means no pointer
//! chasing, perfect cache behaviour for the row-wise kernels, and it can be
//! handed to SIMD loads without any gather step.

use crate::error::{CorrError, Result};
use crate::simd;
use std::path::{Path, PathBuf};

/// A 2D grayscale image (`height` rows x `width` columns).
#[derive(Debug, Clone, Default)]
pub struct Image2D {
    height: usize,
    width: usize,
    data: Vec<f32>,
    path: Option<PathBuf>,
}

/// A 3D grayscale volume (`dim_z` slices of `dim_y` x `dim_x`).
///
/// Index order matches the original implementation's `vol_mat[z][y][x]`.
#[derive(Debug, Clone, Default)]
pub struct Image3D {
    dim_x: usize,
    dim_y: usize,
    dim_z: usize,
    data: Vec<f32>,
    path: Option<PathBuf>,
}

/// A 2D colour image split into blue / green / red planes.
#[derive(Debug, Clone, Default)]
pub struct ColorfulImage2D {
    height: usize,
    width: usize,
    /// Planes in `[b, g, r]` order, matching OpenCV's channel ordering.
    pub channels: [Vec<f32>; 3],
    path: Option<PathBuf>,
}

impl Image2D {
    /// A box-filtered copy at `1 / factor` the resolution.
    ///
    /// For feature detection, not for measurement. SIFT is scale-invariant, so a
    /// keypoint found at a quarter resolution is the same keypoint -- and costs a
    /// sixteenth as much to find. Measured on a 2448 x 2048 pair: detecting at
    /// full resolution took eighteen seconds a frame, which made the option
    /// unusable no matter how many points it saved.
    pub fn downsample(&self, factor: usize) -> Image2D {
        let factor = factor.max(1);
        if factor == 1 {
            return self.clone();
        }
        let width = (self.width / factor).max(1);
        let height = (self.height / factor).max(1);
        let mut out = Image2D::new(width, height);
        let area = (factor * factor) as f32;
        for y in 0..height {
            for x in 0..width {
                let mut sum = 0.0f32;
                for dy in 0..factor {
                    let sy = y * factor + dy;
                    if sy >= self.height {
                        break;
                    }
                    for dx in 0..factor {
                        let sx = x * factor + dx;
                        if sx >= self.width {
                            break;
                        }
                        sum += self.data[sy * self.width + sx];
                    }
                }
                out.data[y * width + x] = sum / area;
            }
        }
        out
    }


    /// Allocate a zero-filled image.
    pub fn new(width: usize, height: usize) -> Self {
        Image2D {
            height,
            width,
            data: vec![0.0; width * height],
            path: None,
        }
    }

    /// Build from an existing row-major buffer.
    pub fn from_vec(width: usize, height: usize, data: Vec<f32>) -> Result<Self> {
        if data.len() != width * height {
            return Err(CorrError::Other(format!(
                "buffer length {} does not match {}x{} = {}",
                data.len(),
                width,
                height,
                width * height
            )));
        }
        Ok(Image2D {
            height,
            width,
            data,
            path: None,
        })
    }

    /// Build from a closure `f(row, col)`.
    pub fn from_fn(width: usize, height: usize, mut f: impl FnMut(usize, usize) -> f32) -> Self {
        let mut data = Vec::with_capacity(width * height);
        for r in 0..height {
            for c in 0..width {
                data.push(f(r, c));
            }
        }
        Image2D {
            height,
            width,
            data,
            path: None,
        }
    }

    #[inline(always)]
    pub fn height(&self) -> usize {
        self.height
    }

    #[inline(always)]
    pub fn width(&self) -> usize {
        self.width
    }

    /// The image dimensions as `(width, height)`.
    ///
    /// This deliberately matches the argument order of [`Image2D::new`],
    /// [`Image2D::from_vec`] and [`Image2D::from_fn`], and matches
    /// [`Image3D::dims`] returning `(dim_x, dim_y, dim_z)`.  The alternative --
    /// `(height, width)`, which is the row-major storage order -- reads the same
    /// way for square images and silently transposes every non-square one, so
    /// the two conventions must not be mixed.
    #[inline(always)]
    pub fn dims(&self) -> (usize, usize) {
        (self.width, self.height)
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[f32] {
        &self.data
    }

    #[inline(always)]
    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        &mut self.data
    }

    #[inline(always)]
    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    pub fn set_path(&mut self, p: impl Into<PathBuf>) {
        self.path = Some(p.into());
    }

    /// Pixel value at `(y, x)` -- row `y`, column `x`.
    ///
    /// The argument order deliberately matches [`Image3D::at`] (`z, y, x`) and
    /// [`Point2D`](crate::point::Point2D) (`x`, `y` being the horizontal
    /// coordinate): `x` is the fastest-varying axis in the flat buffer, so it
    /// comes last.  Passing `(x, y)` here silently transposes the access.
    #[inline(always)]
    pub fn at(&self, y: usize, x: usize) -> f32 {
        debug_assert!(y < self.height && x < self.width);
        // SAFETY: bounds are checked by the debug assertion above and by every
        // caller in the library (subsets are validated before use).
        unsafe { *self.data.get_unchecked(y * self.width + x) }
    }

    /// Mutable pixel access, same argument order as [`Image2D::at`].
    #[inline(always)]
    pub fn at_mut(&mut self, y: usize, x: usize) -> &mut f32 {
        debug_assert!(y < self.height && x < self.width);
        unsafe { self.data.get_unchecked_mut(y * self.width + x) }
    }

    /// Bounds-checked pixel access.
    #[inline]
    pub fn get(&self, y: usize, x: usize) -> Option<f32> {
        if y < self.height && x < self.width {
            Some(self.data[y * self.width + x])
        } else {
            None
        }
    }

    /// Pixel access with edge clamping, same argument order as [`Image2D::at`].
    #[inline(always)]
    pub fn at_clamped(&self, y: i64, x: i64) -> f32 {
        let r = y.clamp(0, self.height as i64 - 1) as usize;
        let c = x.clamp(0, self.width as i64 - 1) as usize;
        self.data[r * self.width + c]
    }

    /// Whole row as a slice.
    #[inline(always)]
    pub fn row(&self, r: usize) -> &[f32] {
        let start = r * self.width;
        &self.data[start..start + self.width]
    }

    /// Whole row as a mutable slice.
    #[inline(always)]
    pub fn row_mut(&mut self, r: usize) -> &mut [f32] {
        let start = r * self.width;
        &mut self.data[start..start + self.width]
    }

    /// Copy a rectangular block into `dst` (which must hold `h * w` values).
    #[inline]
    pub fn copy_block(
        &self,
        row0: usize,
        col0: usize,
        h: usize,
        w: usize,
        dst: &mut [f32],
    ) -> Result<()> {
        if row0 + h > self.height || col0 + w > self.width || dst.len() < h * w {
            return Err(CorrError::Other(format!(
                "block ({row0},{col0}) {h}x{w} is out of bounds for {}x{} image",
                self.height, self.width
            )));
        }
        for r in 0..h {
            let src = &self.data[(row0 + r) * self.width + col0..][..w];
            dst[r * w..r * w + w].copy_from_slice(src);
        }
        Ok(())
    }

    /// Statistics of the whole image.
    pub fn moments(&self) -> simd::Moments {
        simd::moments(&self.data)
    }

    /// Minimum and maximum pixel value.
    pub fn min_max(&self) -> (f32, f32) {
        let m = self.moments();
        (m.min, m.max)
    }

    /// Replace every pixel through `f`.
    pub fn map_in_place(&mut self, mut f: impl FnMut(f32) -> f32) {
        for v in self.data.iter_mut() {
            *v = f(*v);
        }
    }
}

impl Image3D {
    pub fn new(dim_x: usize, dim_y: usize, dim_z: usize) -> Self {
        Image3D {
            dim_x,
            dim_y,
            dim_z,
            data: vec![0.0; dim_x * dim_y * dim_z],
            path: None,
        }
    }

    pub fn from_vec(dim_x: usize, dim_y: usize, dim_z: usize, data: Vec<f32>) -> Result<Self> {
        if data.len() != dim_x * dim_y * dim_z {
            return Err(CorrError::Other(format!(
                "buffer length {} does not match {}x{}x{} = {}",
                data.len(),
                dim_x,
                dim_y,
                dim_z,
                dim_x * dim_y * dim_z
            )));
        }
        Ok(Image3D {
            dim_x,
            dim_y,
            dim_z,
            data,
            path: None,
        })
    }

    #[inline(always)]
    pub fn dim_x(&self) -> usize {
        self.dim_x
    }
    #[inline(always)]
    pub fn dim_y(&self) -> usize {
        self.dim_y
    }
    #[inline(always)]
    pub fn dim_z(&self) -> usize {
        self.dim_z
    }
    #[inline(always)]
    pub fn dims(&self) -> (usize, usize, usize) {
        (self.dim_x, self.dim_y, self.dim_z)
    }
    #[inline(always)]
    pub fn as_slice(&self) -> &[f32] {
        &self.data
    }
    #[inline(always)]
    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        &mut self.data
    }
    #[inline(always)]
    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }
    pub fn set_path(&mut self, p: impl Into<PathBuf>) {
        self.path = Some(p.into());
    }

    /// Voxel value at `(z, y, x)`.
    #[inline(always)]
    pub fn at(&self, z: usize, y: usize, x: usize) -> f32 {
        debug_assert!(x < self.dim_x && y < self.dim_y && z < self.dim_z);
        unsafe {
            *self
                .data
                .get_unchecked((z * self.dim_y + y) * self.dim_x + x)
        }
    }

    #[inline(always)]
    pub fn at_mut(&mut self, z: usize, y: usize, x: usize) -> &mut f32 {
        debug_assert!(x < self.dim_x && y < self.dim_y && z < self.dim_z);
        unsafe {
            self.data
                .get_unchecked_mut((z * self.dim_y + y) * self.dim_x + x)
        }
    }

    /// Voxel access with edge clamping.
    #[inline(always)]
    pub fn at_clamped(&self, z: i64, y: i64, x: i64) -> f32 {
        let zz = z.clamp(0, self.dim_z as i64 - 1) as usize;
        let yy = y.clamp(0, self.dim_y as i64 - 1) as usize;
        let xx = x.clamp(0, self.dim_x as i64 - 1) as usize;
        self.data[(zz * self.dim_y + yy) * self.dim_x + xx]
    }

    /// One x-row of one y-line of one z-slice.
    #[inline(always)]
    pub fn row(&self, z: usize, y: usize) -> &[f32] {
        let start = (z * self.dim_y + y) * self.dim_x;
        &self.data[start..start + self.dim_x]
    }

    /// A whole `z` slice: `dim_y` rows of `dim_x` voxels, in order.
    ///
    /// The natural unit for exporting a volume as a stack of images.
    /// `hicorr_io::image::volume_from_slices` is the inverse, and lives in the
    /// IO crate rather than here so that this crate stays free of file formats.
    ///
    /// # Panics
    ///
    /// If `z >= dim_z`.  Like [`Image3D::row`], this is a slice index, so it
    /// panics rather than returning an empty slice -- silently producing a
    /// blank image is worse than a loud failure.
    #[inline]
    pub fn slice(&self, z: usize) -> &[f32] {
        let per = self.dim_x * self.dim_y;
        let start = z * per;
        &self.data[start..start + per]
    }

    /// Mutable counterpart of [`Image3D::slice`].
    #[inline]
    pub fn slice_mut(&mut self, z: usize) -> &mut [f32] {
        let per = self.dim_x * self.dim_y;
        let start = z * per;
        &mut self.data[start..start + per]
    }

    pub fn moments(&self) -> simd::Moments {
        simd::moments(&self.data)
    }
}

impl ColorfulImage2D {
    pub fn new(width: usize, height: usize) -> Self {
        ColorfulImage2D {
            height,
            width,
            channels: [
                vec![0.0; width * height],
                vec![0.0; width * height],
                vec![0.0; width * height],
            ],
            path: None,
        }
    }

    #[inline(always)]
    pub fn height(&self) -> usize {
        self.height
    }
    #[inline(always)]
    pub fn width(&self) -> usize {
        self.width
    }
    #[inline(always)]
    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }
    pub fn set_path(&mut self, p: impl Into<PathBuf>) {
        self.path = Some(p.into());
    }

    /// Blue plane.
    pub fn blue(&self) -> &[f32] {
        &self.channels[0]
    }
    /// Green plane.
    pub fn green(&self) -> &[f32] {
        &self.channels[1]
    }
    /// Red plane.
    pub fn red(&self) -> &[f32] {
        &self.channels[2]
    }

    /// Convert to a grayscale image using ITU-R BT.601 luma weights.
    pub fn to_gray(&self) -> Image2D {
        let n = self.width * self.height;
        let mut data = Vec::with_capacity(n);
        for i in 0..n {
            data.push(
                0.114 * self.channels[0][i]
                    + 0.587 * self.channels[1][i]
                    + 0.299 * self.channels[2][i],
            );
        }
        Image2D {
            height: self.height,
            width: self.width,
            data,
            path: self.path.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn image_2d_basics() {
        let mut img = Image2D::from_fn(4, 3, |r, c| (r * 4 + c) as f32);
        assert_eq!(img.dims(), (4, 3));
        assert_eq!(img.at(0, 0), 0.0);
        assert_eq!(img.at(2, 3), 11.0);
        assert_eq!(img.row(1), &[4.0, 5.0, 6.0, 7.0]);
        *img.at_mut(0, 1) = 100.0;
        assert_eq!(img.at(0, 1), 100.0);
        assert_eq!(img.at_clamped(-5, 100), img.at(0, 3));
    }

    #[test]
    fn copy_block_roundtrip() {
        let img = Image2D::from_fn(6, 5, |r, c| (r * 6 + c) as f32);
        let mut buf = vec![0.0f32; 6];
        img.copy_block(1, 2, 2, 3, &mut buf).unwrap();
        assert_eq!(buf, vec![8.0, 9.0, 10.0, 14.0, 15.0, 16.0]);
        assert!(img.copy_block(4, 0, 2, 2, &mut buf).is_err());
    }

    #[test]
    fn image_3d_indexing() {
        let v = Image3D::from_vec(3, 2, 2, (0..12).map(|i| i as f32).collect()).unwrap();
        assert_eq!(v.at(0, 0, 0), 0.0);
        assert_eq!(v.at(0, 1, 2), 5.0);
        assert_eq!(v.at(1, 0, 0), 6.0);
        assert_eq!(v.at(1, 1, 2), 11.0);
    }
}
