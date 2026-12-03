//! Geometric primitives.
//!
//! Mirrors the original implementation's `Point2D` / `Point3D`, including the slightly unusual
//! operator overloads (`*` is the dot product, `/` is the cross product) so that
//! code ported from the C++ library keeps compiling.

use core::fmt;
use core::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};

/// A point (or offset vector) in the 2D image plane.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(C)]
pub struct Point2D {
    pub x: f32,
    pub y: f32,
}

/// A point (or offset vector) in 3D space.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(C)]
pub struct Point3D {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

macro_rules! impl_point_common {
    ($t:ty, $n:expr) => {
        impl $t {
            /// Euclidean length of the vector.
            #[inline(always)]
            pub fn norm(self) -> f32 {
                self.norm_sq().sqrt()
            }

            /// Squared Euclidean length (avoids the square root).
            #[inline(always)]
            pub fn norm_sq(self) -> f32 {
                let mut s = 0.0f32;
                let mut i = 0;
                while i < $n {
                    let v = self.as_array()[i];
                    s += v * v;
                    i += 1;
                }
                s
            }

            /// Euclidean distance to another point.
            #[inline(always)]
            pub fn distance(self, other: $t) -> f32 {
                (self - other).norm()
            }

            /// True when every component is finite (no NaN / inf).
            #[inline(always)]
            pub fn is_finite(self) -> bool {
                self.as_array().iter().all(|v| v.is_finite())
            }

            /// Clamp every component into `[lo, hi]`.
            #[inline]
            pub fn clamp(self, lo: f32, hi: f32) -> $t {
                let mut out = self;
                for v in out.as_array_mut() {
                    *v = v.clamp(lo, hi);
                }
                out
            }
        }
    };
}

impl Point2D {
    /// The origin `(0, 0)`.
    pub const ZERO: Point2D = Point2D { x: 0.0, y: 0.0 };

    #[inline(always)]
    pub const fn new(x: f32, y: f32) -> Self {
        Point2D { x, y }
    }

    /// Borrow the components as an array.
    #[inline(always)]
    pub fn as_array(&self) -> &[f32; 2] {
        // SAFETY: `Point2D` is `#[repr(C)]` with two contiguous `f32` fields.
        unsafe { &*(self as *const Point2D as *const [f32; 2]) }
    }

    /// Mutably borrow the components as an array.
    #[inline(always)]
    pub fn as_array_mut(&mut self) -> &mut [f32; 2] {
        // SAFETY: see `as_array`.
        unsafe { &mut *(self as *mut Point2D as *mut [f32; 2]) }
    }

    /// Dot product (the `*` operator, as in the original implementation).
    #[inline(always)]
    pub fn dot(self, other: Point2D) -> f32 {
        self.x * other.x + self.y * other.y
    }

    /// 2D cross product / z-component of the 3D cross product (the `/` operator).
    #[inline(always)]
    pub fn cross(self, other: Point2D) -> f32 {
        self.x * other.y - self.y * other.x
    }

    /// Rotate by `theta` radians around the origin.
    #[inline]
    pub fn rotated(self, theta: f32) -> Point2D {
        let (s, c) = theta.sin_cos();
        Point2D::new(c * self.x - s * self.y, s * self.x + c * self.y)
    }

    /// Scale in place.
    #[inline(always)]
    pub fn scale(&mut self, f: f32) {
        self.x *= f;
        self.y *= f;
    }
}

impl Point3D {
    /// The origin `(0, 0, 0)`.
    pub const ZERO: Point3D = Point3D {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };

    #[inline(always)]
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Point3D { x, y, z }
    }

    #[inline(always)]
    pub fn as_array(&self) -> &[f32; 3] {
        // SAFETY: `Point3D` is `#[repr(C)]` with three contiguous `f32` fields.
        unsafe { &*(self as *const Point3D as *const [f32; 3]) }
    }

    #[inline(always)]
    pub fn as_array_mut(&mut self) -> &mut [f32; 3] {
        // SAFETY: see `as_array`.
        unsafe { &mut *(self as *mut Point3D as *mut [f32; 3]) }
    }

    /// Dot product.
    #[inline(always)]
    pub fn dot(self, other: Point3D) -> f32 {
        self.x * other.x + self.y * other.y + self.z * other.z
    }

    /// Cross product (the `/` operator, as in the original implementation).
    #[inline(always)]
    pub fn cross(self, other: Point3D) -> Point3D {
        Point3D::new(
            self.y * other.z - self.z * other.y,
            self.z * other.x - self.x * other.z,
            self.x * other.y - self.y * other.x,
        )
    }
}

impl_point_common!(Point2D, 2);
impl_point_common!(Point3D, 3);

// ---------------------------------------------------------------------------
// Operator overloads (the original implementation semantics)
// ---------------------------------------------------------------------------

impl Add for Point2D {
    type Output = Point2D;
    #[inline(always)]
    fn add(self, o: Point2D) -> Point2D {
        Point2D::new(self.x + o.x, self.y + o.y)
    }
}

impl Sub for Point2D {
    type Output = Point2D;
    #[inline(always)]
    fn sub(self, o: Point2D) -> Point2D {
        Point2D::new(self.x - o.x, self.y - o.y)
    }
}

impl AddAssign for Point2D {
    #[inline(always)]
    fn add_assign(&mut self, o: Point2D) {
        self.x += o.x;
        self.y += o.y;
    }
}

impl SubAssign for Point2D {
    #[inline(always)]
    fn sub_assign(&mut self, o: Point2D) {
        self.x -= o.x;
        self.y -= o.y;
    }
}

impl Neg for Point2D {
    type Output = Point2D;
    #[inline(always)]
    fn neg(self) -> Point2D {
        Point2D::new(-self.x, -self.y)
    }
}

impl Mul<f32> for Point2D {
    type Output = Point2D;
    #[inline(always)]
    fn mul(self, f: f32) -> Point2D {
        Point2D::new(self.x * f, self.y * f)
    }
}

impl Mul<Point2D> for f32 {
    type Output = Point2D;
    #[inline(always)]
    fn mul(self, p: Point2D) -> Point2D {
        Point2D::new(self * p.x, self * p.y)
    }
}

impl Mul<i32> for Point2D {
    type Output = Point2D;
    #[inline(always)]
    fn mul(self, f: i32) -> Point2D {
        Point2D::new(self.x * f as f32, self.y * f as f32)
    }
}

impl Div<f32> for Point2D {
    type Output = Point2D;
    #[inline(always)]
    fn div(self, f: f32) -> Point2D {
        Point2D::new(self.x / f, self.y / f)
    }
}

impl Div<i32> for Point2D {
    type Output = Point2D;
    #[inline(always)]
    fn div(self, f: i32) -> Point2D {
        self / f as f32
    }
}

impl Add for Point3D {
    type Output = Point3D;
    #[inline(always)]
    fn add(self, o: Point3D) -> Point3D {
        Point3D::new(self.x + o.x, self.y + o.y, self.z + o.z)
    }
}

impl Sub for Point3D {
    type Output = Point3D;
    #[inline(always)]
    fn sub(self, o: Point3D) -> Point3D {
        Point3D::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }
}

impl AddAssign for Point3D {
    #[inline(always)]
    fn add_assign(&mut self, o: Point3D) {
        self.x += o.x;
        self.y += o.y;
        self.z += o.z;
    }
}

impl SubAssign for Point3D {
    #[inline(always)]
    fn sub_assign(&mut self, o: Point3D) {
        self.x -= o.x;
        self.y -= o.y;
        self.z -= o.z;
    }
}

impl Neg for Point3D {
    type Output = Point3D;
    #[inline(always)]
    fn neg(self) -> Point3D {
        Point3D::new(-self.x, -self.y, -self.z)
    }
}

impl Mul<f32> for Point3D {
    type Output = Point3D;
    #[inline(always)]
    fn mul(self, f: f32) -> Point3D {
        Point3D::new(self.x * f, self.y * f, self.z * f)
    }
}

impl Mul<Point3D> for f32 {
    type Output = Point3D;
    #[inline(always)]
    fn mul(self, p: Point3D) -> Point3D {
        Point3D::new(self * p.x, self * p.y, self * p.z)
    }
}

impl Div<f32> for Point3D {
    type Output = Point3D;
    #[inline(always)]
    fn div(self, f: f32) -> Point3D {
        Point3D::new(self.x / f, self.y / f, self.z / f)
    }
}

impl fmt::Display for Point2D {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{},{}", self.x, self.y)
    }
}

impl fmt::Display for Point3D {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{},{},{}", self.x, self.y, self.z)
    }
}

impl From<(f32, f32)> for Point2D {
    #[inline]
    fn from(v: (f32, f32)) -> Self {
        Point2D::new(v.0, v.1)
    }
}

impl From<[f32; 2]> for Point2D {
    #[inline]
    fn from(v: [f32; 2]) -> Self {
        Point2D::new(v[0], v[1])
    }
}

impl From<(f32, f32, f32)> for Point3D {
    #[inline]
    fn from(v: (f32, f32, f32)) -> Self {
        Point3D::new(v.0, v.1, v.2)
    }
}

impl From<[f32; 3]> for Point3D {
    #[inline]
    fn from(v: [f32; 3]) -> Self {
        Point3D::new(v[0], v[1], v[2])
    }
}

impl From<Point2D> for (f32, f32) {
    #[inline]
    fn from(p: Point2D) -> Self {
        (p.x, p.y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arithmetic() {
        let a = Point2D::new(3.0, 4.0);
        assert_eq!(a.norm(), 5.0);
        assert_eq!(a.norm_sq(), 25.0);
        assert_eq!(a.dot(Point2D::new(1.0, 0.0)), 3.0);
        assert_eq!(a.cross(Point2D::new(1.0, 0.0)), -4.0);
        assert_eq!((a - Point2D::new(1.0, 1.0)).norm_sq(), 13.0);
        assert_eq!((a * 2.0).x, 6.0);
        assert_eq!((a / 2.0).y, 2.0);
        assert_eq!((-a).x, -3.0);
    }

    #[test]
    fn cross_product_3d() {
        let x = Point3D::new(1.0, 0.0, 0.0);
        let y = Point3D::new(0.0, 1.0, 0.0);
        assert_eq!(x.cross(y), Point3D::new(0.0, 0.0, 1.0));
    }

    #[test]
    fn array_view_matches_fields() {
        let p = Point3D::new(1.0, 2.0, 3.0);
        assert_eq!(p.as_array(), &[1.0, 2.0, 3.0]);
        let mut q = p;
        q.as_array_mut()[1] = 9.0;
        assert_eq!(q.y, 9.0);
    }
}
