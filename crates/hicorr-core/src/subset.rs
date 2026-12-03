//! Correlation subsets: the small image patches a POI is correlated over.

use crate::error::{CorrError, Result};
use crate::image::{Image2D, Image3D};
use crate::point::{Point2D, Point3D};
use crate::simd;

/// The shape a subset's pixels are given weight by.
///
/// A correlation is a weighted least-squares fit of a shape function to a patch
/// of image, and until this existed the weights were all one -- a square patch
/// with its corners counting as much as its centre. That is wrong twice over:
///
/// * **Model error.** A first-order shape function cannot represent a strain
///   gradient, and the error grows with distance from the centre. The corners of
///   a square patch are the pixels where the model is worst, and uniform
///   weighting gives them the same vote as the centre.
/// * **Contamination.** A patch that straddles an ROI boundary -- the edge of
///   the specimen, a hole, a masked-out region -- pulls background pixels into
///   the normalisation. They are not the material under test.
///
/// A disc removes both: the corners are gone, and a disc inscribed in the same
/// bounding box never reaches a boundary the square did not.
///
/// # Cost
///
/// `Rect` is the default and is the path the vectorised kernels take. The others
/// cost one extra multiply per sample and are not implemented on the device
/// back end, which refuses them rather than silently correlating a square.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum SubsetShape {
    /// Every pixel of the bounding box, weight one.
    #[default]
    Rect,
    /// The disc inscribed in the bounding box: weight one inside, zero outside.
    Circle,
    /// A Gaussian of `sigma = 0.5 * R` truncated at the inscribed disc.
    ///
    /// Falls off smoothly instead of cutting off, which suppresses the ring of
    /// half-weighted pixels a hard disc leaves at its rim. It also shrinks the
    /// *effective* patch: the variance of the weights is what sets the noise
    /// floor, so a Gaussian of the same radius is noisier than a disc of the
    /// same radius. That trade is why it is not the default.
    Gaussian,
}

impl SubsetShape {
    /// Every variant, for a caller that has to offer a choice.
    pub const ALL: [SubsetShape; 3] = [
        SubsetShape::Rect,
        SubsetShape::Circle,
        SubsetShape::Gaussian,
    ];

    /// A short name, for a dialog or a log line.
    pub fn name(self) -> &'static str {
        match self {
            SubsetShape::Rect => "rect",
            SubsetShape::Circle => "circle",
            SubsetShape::Gaussian => "gaussian",
        }
    }

    /// True when the weights are all one, i.e. the vectorised path applies.
    #[inline(always)]
    pub fn is_uniform(self) -> bool {
        matches!(self, SubsetShape::Rect)
    }
}

/// The square root of the weight of every pixel of a `2*rx+1` by `2*ry+1`
/// subset, row-major, or `None` for a uniform subset.
///
/// The square root, and not the weight, because every quantity a correlator
/// reduces is a *sum of products*: `sum w x y == sum (sqrt(w) x)(sqrt(w) y)`.
/// Storing the root lets the weighted path reuse the unweighted reductions
/// unchanged, which is what keeps the two from drifting apart.
///
/// The radius is normalised, so a non-square subset gets the ellipse inscribed
/// in its bounding box rather than a circle that overflows it.
pub fn root_weights(shape: SubsetShape, rx: i32, ry: i32) -> Option<Vec<f32>> {
    if shape.is_uniform() || rx < 1 || ry < 1 {
        return None;
    }
    let nx = (2 * rx + 1) as usize;
    let ny = (2 * ry + 1) as usize;
    let (fx, fy) = (rx as f32, ry as f32);
    let mut out = vec![0.0f32; nx * ny];
    for r in 0..ny {
        let yl = r as f32 - fy;
        for c in 0..nx {
            let xl = c as f32 - fx;
            let rho2 = (xl / fx) * (xl / fx) + (yl / fy) * (yl / fy);
            out[r * nx + c] = if rho2 > 1.0 {
                0.0
            } else {
                match shape {
                    // Truncated Gaussian, sigma = 0.5 R, so `exp(-2 rho^2)`.
                    SubsetShape::Gaussian => (-2.0 * rho2).exp().sqrt(),
                    // A hard disc. `rho2 > 1` was handled above.
                    _ => 1.0,
                }
            };
        }
    }
    Some(out)
}

/// The sum of the squared root weights, i.e. the total weight of the subset.
///
/// `sum w` is what a weighted mean divides by, and it is not `nx * ny` once the
/// corners are gone.
#[inline]
pub fn weight_sum(root_w: &[f32]) -> f32 {
    root_w.iter().map(|r| r * r).sum()
}

/// A rectangular 2D patch centred on a POI.
///
/// Data is stored row-major with `height = 2*radius_y + 1` and
/// `width = 2*radius_x + 1`.
#[derive(Debug, Clone, PartialEq)]
pub struct Subset2D {
    pub center: Point2D,
    pub radius_x: i32,
    pub radius_y: i32,
    pub height: usize,
    pub width: usize,
    pub size: usize,
    pub data: Vec<f32>,
}

impl Subset2D {
    /// Allocate a zero-filled subset.
    pub fn new(center: Point2D, radius_x: i32, radius_y: i32) -> Result<Self> {
        if radius_x < 1 || radius_y < 1 {
            return Err(CorrError::InvalidSubset {
                rx: radius_x,
                ry: radius_y,
            });
        }
        let width = (radius_x * 2 + 1) as usize;
        let height = (radius_y * 2 + 1) as usize;
        Ok(Subset2D {
            center,
            radius_x,
            radius_y,
            height,
            width,
            size: width * height,
            data: vec![0.0; width * height],
        })
    }

    /// Resize in place, reusing the allocation when possible.
    pub fn resize(&mut self, radius_x: i32, radius_y: i32) -> Result<()> {
        if radius_x < 1 || radius_y < 1 {
            return Err(CorrError::InvalidSubset {
                rx: radius_x,
                ry: radius_y,
            });
        }
        self.radius_x = radius_x;
        self.radius_y = radius_y;
        self.width = (radius_x * 2 + 1) as usize;
        self.height = (radius_y * 2 + 1) as usize;
        self.size = self.width * self.height;
        self.data.resize(self.size, 0.0);
        Ok(())
    }

    /// Copy the patch centred on `center` out of `image`.
    pub fn fill(&mut self, image: &Image2D) -> Result<()> {
        let r0 = (self.center.y as i32 - self.radius_y) as usize;
        let c0 = (self.center.x as i32 - self.radius_x) as usize;
        image.copy_block(r0, c0, self.height, self.width, &mut self.data)
    }

    /// Subtract the mean and return the L2 norm of the centred data.
    #[inline]
    pub fn zero_mean_norm(&mut self) -> f32 {
        simd::zero_mean_in_place(&mut self.data)
    }

    /// Mean of the current contents.
    #[inline]
    pub fn mean(&self) -> f32 {
        simd::mean(&self.data)
    }

    /// L2 norm of the current contents.
    #[inline]
    pub fn norm(&self) -> f32 {
        simd::sum_sq(&self.data).sqrt()
    }

    /// Row `r` of the patch.
    #[inline(always)]
    pub fn row(&self, r: usize) -> &[f32] {
        &self.data[r * self.width..(r + 1) * self.width]
    }

    /// Row `r` of the patch, mutable.
    #[inline(always)]
    pub fn row_mut(&mut self, r: usize) -> &mut [f32] {
        &mut self.data[r * self.width..(r + 1) * self.width]
    }

    /// Value at patch-local `(row, col)`.
    #[inline(always)]
    pub fn at(&self, r: usize, c: usize) -> f32 {
        self.data[r * self.width + c]
    }
}

/// A cubic 3D patch centred on a POI, stored row-major as `[z][y][x]`.
#[derive(Debug, Clone, PartialEq)]
pub struct Subset3D {
    pub center: Point3D,
    pub radius_x: i32,
    pub radius_y: i32,
    pub radius_z: i32,
    pub dim_x: usize,
    pub dim_y: usize,
    pub dim_z: usize,
    pub size: usize,
    pub data: Vec<f32>,
}

impl Subset3D {
    pub fn new(center: Point3D, radius_x: i32, radius_y: i32, radius_z: i32) -> Result<Self> {
        if radius_x < 1 || radius_y < 1 || radius_z < 1 {
            return Err(CorrError::InvalidSubset3D {
                rx: radius_x,
                ry: radius_y,
                rz: radius_z,
            });
        }
        let (dim_x, dim_y, dim_z) = (
            (radius_x * 2 + 1) as usize,
            (radius_y * 2 + 1) as usize,
            (radius_z * 2 + 1) as usize,
        );
        Ok(Subset3D {
            center,
            radius_x,
            radius_y,
            radius_z,
            dim_x,
            dim_y,
            dim_z,
            size: dim_x * dim_y * dim_z,
            data: vec![0.0; dim_x * dim_y * dim_z],
        })
    }

    /// Copy the sub-volume centred on `center` out of `image`.
    pub fn fill(&mut self, image: &Image3D) -> Result<()> {
        let z0 = (self.center.z as i32 - self.radius_z) as usize;
        let y0 = (self.center.y as i32 - self.radius_y) as usize;
        let x0 = (self.center.x as i32 - self.radius_x) as usize;
        if z0 + self.dim_z > image.dim_z()
            || y0 + self.dim_y > image.dim_y()
            || x0 + self.dim_x > image.dim_x()
        {
            return Err(CorrError::Other(
                "subset extends past the volume boundary".into(),
            ));
        }
        let src = image.as_slice();
        let (iy, src_x) = (image.dim_y(), image.dim_x());
        for z in 0..self.dim_z {
            for y in 0..self.dim_y {
                let s = ((z0 + z) * iy + (y0 + y)) * src_x + x0;
                let d = (z * self.dim_y + y) * self.dim_x;
                self.data[d..d + self.dim_x].copy_from_slice(&src[s..s + self.dim_x]);
            }
        }
        Ok(())
    }

    /// Subtract the mean and return the L2 norm of the centred data.
    #[inline]
    pub fn zero_mean_norm(&mut self) -> f32 {
        simd::zero_mean_in_place(&mut self.data)
    }

    #[inline(always)]
    pub fn at(&self, z: usize, y: usize, x: usize) -> f32 {
        self.data[(z * self.dim_y + y) * self.dim_x + x]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fill_matches_image() {
        let img = Image2D::from_fn(16, 16, |r, c| (r * 16 + c) as f32);
        let mut s = Subset2D::new(Point2D::new(8.0, 7.0), 3, 2).unwrap();
        assert_eq!((s.width, s.height, s.size), (7, 5, 35));
        s.fill(&img).unwrap();
        // Top-left of the patch is (row 5, col 5).
        assert_eq!(s.at(0, 0), img.at(5, 5));
        assert_eq!(s.at(4, 6), img.at(9, 11));
        assert_eq!(s.row(0), &[85.0, 86.0, 87.0, 88.0, 89.0, 90.0, 91.0]);
        assert_eq!(s.row(1), &[101.0, 102.0, 103.0, 104.0, 105.0, 106.0, 107.0]);
    }

    #[test]
    fn zero_mean_norm_of_constant_is_zero() {
        let img = Image2D::from_fn(16, 16, |_, _| 42.0);
        let mut s = Subset2D::new(Point2D::new(8.0, 8.0), 3, 3).unwrap();
        s.fill(&img).unwrap();
        assert!(s.zero_mean_norm().abs() < 1e-5);
    }

    #[test]
    fn zero_mean_norm_matches_definition() {
        let img = Image2D::from_fn(16, 16, |r, c| ((r * 7 + c * 13) % 251) as f32);
        let mut s = Subset2D::new(Point2D::new(8.0, 8.0), 4, 4).unwrap();
        s.fill(&img).unwrap();
        let n = s.zero_mean_norm();
        let mean: f32 = s.data.iter().sum::<f32>() / s.size as f32;
        let expect: f32 = s
            .data
            .iter()
            .map(|v| (v - mean) * (v - mean))
            .sum::<f32>()
            .sqrt();
        assert!((n - expect).abs() < 1e-3, "{n} vs {expect}");
    }

    #[test]
    fn subset_3d_fill() {
        let vol = Image3D::from_vec(8, 8, 8, (0..512).map(|i| i as f32).collect()).unwrap();
        let mut s = Subset3D::new(Point3D::new(4.0, 4.0, 4.0), 1, 1, 1).unwrap();
        s.fill(&vol).unwrap();
        assert_eq!(s.at(0, 0, 0), vol.at(3, 3, 3));
        assert_eq!(s.at(2, 2, 2), vol.at(5, 5, 5));
    }
}
