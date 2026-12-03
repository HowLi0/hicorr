//! Points of interest and the shape/result vectors attached to them.
//!
//! Every POI is a flat `#[repr(C)]` struct of named fields: the compiler can
//! reason about aliasing, the field order is guaranteed, and the SIMD kernels
//! can reinterpret a parameter block as a fixed-size array without copying.

use crate::point::{Point2D, Point3D};

// ---------------------------------------------------------------------------
// Sentinel ZNCC values (identical to the original implementation)
// ---------------------------------------------------------------------------

/// Not yet computed, or explicitly reset for further processing.
pub const ZNCC_RESET: f32 = 0.0;
/// Insufficient features in the subset (`FeatureAffine`).
pub const ZNCC_FEATURE_INSUFFICIENT: f32 = -1.0;
/// Inconsistent set in RANSAC (`FeatureAffine`).
pub const ZNCC_RANSAC_INCONSISTENT: f32 = -2.0;
/// Terminated at the beginning of IC-GN (out of bounds / non-finite guess).
pub const ZNCC_OUT_OF_BOUNDS: f32 = -3.0;
/// Iteration limit reached without converging.
pub const ZNCC_NOT_CONVERGED: f32 = -4.0;
/// NaN produced during the iteration.
pub const ZNCC_NAN: f32 = -5.0;
/// Rejected after the fact because it disagreed with its neighbourhood.
///
/// Not a correlation failure: the subset matched, it matched the wrong
/// material. See `hicorr_dic::outlier` for the test that decides this and for
/// why a ZNCC threshold cannot.
pub const ZNCC_OUTLIER: f32 = -6.0;

/// True when `zncc` is a real correlation coefficient rather than a sentinel.
#[inline(always)]
pub fn zncc_is_valid(zncc: f32) -> bool {
    zncc > 0.0
}

// ---------------------------------------------------------------------------
// 2D DIC
// ---------------------------------------------------------------------------

/// The 12 coefficients of the 1st- and 2nd-order 2D shape functions.
///
/// Order matches the original implementation: `u ux uy uxx uxy uyy v vx vy vxx vxy vyy`.
/// The 1st-order algorithms only touch the first six and `v*` fields.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[repr(C)]
pub struct ShapeVector2D {
    pub u: f32,
    pub ux: f32,
    pub uy: f32,
    pub uxx: f32,
    pub uxy: f32,
    pub uyy: f32,
    pub v: f32,
    pub vx: f32,
    pub vy: f32,
    pub vxx: f32,
    pub vxy: f32,
    pub vyy: f32,
}

impl ShapeVector2D {
    pub const ZERO: ShapeVector2D = ShapeVector2D {
        u: 0.0,
        ux: 0.0,
        uy: 0.0,
        uxx: 0.0,
        uxy: 0.0,
        uyy: 0.0,
        v: 0.0,
        vx: 0.0,
        vy: 0.0,
        vxx: 0.0,
        vxy: 0.0,
        vyy: 0.0,
    };

    /// All twelve coefficients as an array.
    #[inline(always)]
    pub fn as_array(&self) -> &[f32; 12] {
        // SAFETY: `#[repr(C)]` struct of twelve contiguous `f32`.
        unsafe { &*(self as *const ShapeVector2D as *const [f32; 12]) }
    }

    #[inline(always)]
    pub fn as_array_mut(&mut self) -> &mut [f32; 12] {
        unsafe { &mut *(self as *mut ShapeVector2D as *mut [f32; 12]) }
    }

    /// The 1st-order subset `[u, ux, uy, v, vx, vy]`.
    #[inline(always)]
    pub fn first_order(&self) -> [f32; 6] {
        [self.u, self.ux, self.uy, self.v, self.vx, self.vy]
    }

    /// Overwrite the 1st-order subset, leaving the 2nd-order terms untouched.
    #[inline]
    pub fn set_first_order(&mut self, p: [f32; 6]) {
        self.u = p[0];
        self.ux = p[1];
        self.uy = p[2];
        self.v = p[3];
        self.vx = p[4];
        self.vy = p[5];
    }

    /// `[u, v]`
    #[inline(always)]
    pub fn displacement(&self) -> Point2D {
        Point2D::new(self.u, self.v)
    }

    /// This warp followed by `next`, as one warp.
    ///
    /// `self` maps the original reference onto some intermediate state, and
    /// `next` maps that state onto the target. The result maps the original
    /// reference onto the target, which is what a batch that changes its
    /// reference mid-sequence has to report: every POI is still a displacement
    /// from frame zero, whatever the correlation was actually run against.
    ///
    /// # Why it is a composition and not a sum
    ///
    /// Adding the two `(u, v)` pairs is right only for a rigid translation. With
    /// any strain the second step starts from a subset that is already stretched,
    /// and the stretch multiplies the second displacement. For the first-order
    /// shape function
    ///
    /// ```text
    /// d(p) = d0 + (J - I) p,      J = [[1+ux, uy], [vx, 1+vy]]
    /// ```
    ///
    /// so composing gives `t = d2 + J2 d1` and `J = J2 J1`. At a strain of
    /// 1e-2 the difference between that and a sum is a hundredth of the
    /// displacement -- small, systematic, and exactly the size of the thing a
    /// strain measurement is trying to resolve.
    ///
    /// # Second-order terms
    ///
    /// The composition is exact only for the affine part; the second-order
    /// coefficients of the result are zero. A second-order refinement cannot be
    /// accumulated across a reference change, and a caller that needs one has to
    /// keep correlating against a single reference.
    pub fn then(&self, next: &ShapeVector2D) -> ShapeVector2D {
        let (a1, b1) = (1.0 + self.ux, self.uy);
        let (c1, d1) = (self.vx, 1.0 + self.vy);
        let (a2, b2) = (1.0 + next.ux, next.uy);
        let (c2, d2) = (next.vx, 1.0 + next.vy);

        ShapeVector2D {
            // t = d2 + J2 d1
            u: next.u + a2 * self.u + b2 * self.v,
            v: next.v + c2 * self.u + d2 * self.v,
            // J = J2 J1
            ux: a2 * a1 + b2 * c1 - 1.0,
            uy: a2 * b1 + b2 * d1,
            vx: c2 * a1 + d2 * c1,
            vy: c2 * b1 + d2 * d1 - 1.0,
            uxx: 0.0,
            uxy: 0.0,
            uyy: 0.0,
            vxx: 0.0,
            vxy: 0.0,
            vyy: 0.0,
        }
    }
}

/// Diagnostic outputs of a 2D correlation run.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[repr(C)]
pub struct Result2D {
    /// Initial guess of `u` before the iteration started.
    pub u0: f32,
    /// Initial guess of `v` before the iteration started.
    pub v0: f32,
    /// Final ZNCC (or a negative sentinel -- see the `ZNCC_*` constants).
    pub zncc: f32,
    /// Number of iterations performed.
    pub iteration: f32,
    /// Norm of the last deformation increment.
    pub convergence: f32,
    /// Number of image features collected around the POI (`FeatureAffine`).
    pub feature: f32,
}

impl Result2D {
    pub const ZERO: Result2D = Result2D {
        u0: 0.0,
        v0: 0.0,
        zncc: 0.0,
        iteration: 0.0,
        convergence: 0.0,
        feature: 0.0,
    };
}

/// Cauchy/Green strain at a 2D POI.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[repr(C)]
pub struct StrainVector2D {
    pub exx: f32,
    pub eyy: f32,
    pub exy: f32,
}

impl StrainVector2D {
    pub const ZERO: StrainVector2D = StrainVector2D {
        exx: 0.0,
        eyy: 0.0,
        exy: 0.0,
    };

    #[inline(always)]
    pub fn as_array(&self) -> &[f32; 3] {
        unsafe { &*(self as *const StrainVector2D as *const [f32; 3]) }
    }

    /// Maximum in-plane shear strain.
    #[inline]
    pub fn max_shear(&self) -> f32 {
        let d = self.exx - self.eyy;
        (0.25 * d * d + self.exy * self.exy).sqrt()
    }

    /// First principal strain.
    #[inline]
    pub fn principal_major(&self) -> f32 {
        0.5 * (self.exx + self.eyy) + self.max_shear()
    }

    /// Second principal strain.
    #[inline]
    pub fn principal_minor(&self) -> f32 {
        0.5 * (self.exx + self.eyy) - self.max_shear()
    }

    /// von Mises equivalent strain (in-plane).
    #[inline]
    pub fn von_mises(&self) -> f32 {
        let a = self.exx;
        let b = self.eyy;
        let c = self.exy;
        ((2.0 / 3.0) * (a * a - a * b + b * b) + 2.0 * c * c).sqrt()
    }
}

/// How well a strain fit was determined.
///
/// A strain tensor without this is not a measurement. A fit over a degenerate
/// neighbourhood -- collinear points, a nearly flat surface probed in three
/// dimensions, a hole in the ROI -- returns a tensor that looks like every
/// other tensor and whose variance is orders of magnitude above the noise
/// floor. The numbers here make that visible instead of silent, which is the
/// difference between a value an engineer can defend and one they cannot.
///
/// The default, [`StrainQuality::UNFITTED`], means "no fit ran". It is a
/// sentinel rather than a zero because `inflation` is at least 1 for every real
/// fit, so zero cannot be confused with a well-conditioned result.
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct StrainQuality {
    /// Largest variance-inflation factor over the gradient columns.
    ///
    /// For a least-squares fit the variance of coefficient `j` is
    /// `sigma^2 * VIF_j`, where `VIF_j = (A^T A)^-1[jj] * (A^T A)[jj]`. An
    /// orthogonal, evenly spread neighbourhood gives `VIF = 1`; a collinear one
    /// gives large values. This is the number that says whether a strain value
    /// is worth reporting.
    ///
    /// It is used in place of a condition number because it is scale-free: a
    /// condition number changes if the coordinates are in pixels instead of
    /// millimetres, which makes it useless as a quality threshold.
    pub inflation: f32,
    /// RMS of the fit residual, in the displacement's own units.
    pub residual: f32,
    /// Standard deviation of `(exx, eyy, exy)` at this point, dimensionless.
    ///
    /// This is the number that turns a strain map into a measurement. It comes
    /// from the fit itself -- `sigma * sqrt((A^T A)^-1[jj])` with `sigma` the
    /// residual above -- so it is a Type-A estimate from the data in the
    /// neighbourhood, not a manufacturer's figure and not an assumed noise
    /// level.
    ///
    /// Read it as "two points whose `exx` differ by less than `2.8 * sigma` are
    /// not distinguishable". On a well-conditioned fit at the noise floor that
    /// is a few tens of microstrain; on a collinear neighbourhood it is
    /// thousands, which is the same conclusion `inflation` draws, expressed in
    /// the units of the answer.
    ///
    /// All zero on [`StrainQuality::UNFITTED`], where there is no fit to
    /// propagate.
    pub sigma: [f32; 3],
    /// Neighbours that entered the fit.
    pub neighbours: u32,
}

impl StrainQuality {
    /// The value a POI carries when no fit ran or the fit was singular.
    pub const UNFITTED: StrainQuality = StrainQuality {
        inflation: 0.0,
        residual: 0.0,
        sigma: [0.0; 3],
        neighbours: 0,
    };

    /// True when a fit produced a result worth reporting.
    #[inline(always)]
    pub fn is_fitted(&self) -> bool {
        self.inflation > 0.0
    }

    /// The 95% confidence half-width on `(exx, eyy, exy)`.
    ///
    /// `1.96 * sigma`, the normal quantile. It is a half-width rather than an
    /// interval so that it can be subtracted from and added to the strain
    /// without allocating: `[e - ci, e + ci]` per component.
    ///
    /// The normal quantile is the right one here because the estimate is a
    /// least-squares combination of many neighbours, and the fit already reports
    /// how many -- a neighbourhood of five or fewer is a small-sample case where
    /// a Student `t` quantile would be the honest choice, and `neighbours` is
    /// there for a caller that wants to make it.
    #[inline]
    pub fn ci95(&self) -> [f32; 3] {
        [
            1.96 * self.sigma[0],
            1.96 * self.sigma[1],
            1.96 * self.sigma[2],
        ]
    }
}

impl Default for StrainQuality {
    fn default() -> Self {
        StrainQuality::UNFITTED
    }
}

/// The strain uncertainty of a whole field, summarised.
///
/// A map of error bars is not readable, and a single number is not honest. This
/// is the compromise every metrology report makes: the median says what the
/// field is typically worth, and the worst says whether a corner of it is
/// worthless.
///
/// Built from [`StrainQuality::sigma`] over the points that have one. A field
/// whose fits were all singular -- or whose mode could not predict a sigma --
/// yields `None`, which is different from a field of zeros.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StrainUncertainty {
    /// Points that contributed, i.e. had a finite sigma.
    pub points: usize,
    /// Median `(exx, eyy, exy)` standard deviation.
    pub median: [f32; 3],
    /// Largest `(exx, eyy, exy)` standard deviation anywhere in the field.
    pub worst: [f32; 3],
}

impl StrainUncertainty {
    /// Summarise the qualities of a field.
    ///
    /// Components are summarised independently rather than by a norm: a field
    /// with a good `exx` and a terrible `exy` is a field with a bad `exy`, and
    /// averaging them would hide which.
    pub fn of<'a>(qualities: impl Iterator<Item = &'a StrainQuality>) -> Option<Self> {
        let mut exx: Vec<f32> = Vec::new();
        let mut eyy: Vec<f32> = Vec::new();
        let mut exy: Vec<f32> = Vec::new();
        for q in qualities {
            if q.sigma.iter().all(|v| v.is_finite()) {
                exx.push(q.sigma[0]);
                eyy.push(q.sigma[1]);
                exy.push(q.sigma[2]);
            }
        }
        if exx.is_empty() {
            return None;
        }
        let summarise = |v: &mut Vec<f32>| -> (f32, f32) {
            v.sort_by(f32::total_cmp);
            (v[v.len() / 2], *v.last().unwrap())
        };
        let (mx, wx) = summarise(&mut exx);
        let (my, wy) = summarise(&mut eyy);
        let (mxy, wxy) = summarise(&mut exy);
        Some(StrainUncertainty {
            points: exx.len(),
            median: [mx, my, mxy],
            worst: [wx, wy, wxy],
        })
    }
}

/// A point of interest for 2D DIC.
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct Poi2D {
    pub location: Point2D,
    pub deformation: ShapeVector2D,
    pub result: Result2D,
    pub strain: StrainVector2D,
    /// How well [`Poi2D::strain`] was determined.
    pub strain_quality: StrainQuality,
    /// Subset radii actually used, in pixels. Kept as floats for API parity
    /// with the original implementation; use [`Poi2D::subset_radius_int`] when an integer is
    /// needed.
    pub subset_radius: Point2D,
}

impl Poi2D {
    #[inline]
    pub fn new(x: f32, y: f32) -> Self {
        Poi2D {
            location: Point2D::new(x, y),
            deformation: ShapeVector2D::ZERO,
            result: Result2D::ZERO,
            strain: StrainVector2D::ZERO,
            strain_quality: StrainQuality::UNFITTED,
            subset_radius: Point2D::ZERO,
        }
    }

    #[inline]
    pub fn from_point(p: Point2D) -> Self {
        Poi2D::new(p.x, p.y)
    }

    #[inline(always)]
    pub fn x(&self) -> f32 {
        self.location.x
    }

    #[inline(always)]
    pub fn y(&self) -> f32 {
        self.location.y
    }

    /// Reset everything except the location.
    #[inline]
    pub fn clear(&mut self) {
        self.deformation = ShapeVector2D::ZERO;
        self.result = Result2D::ZERO;
        self.strain = StrainVector2D::ZERO;
        self.strain_quality = StrainQuality::UNFITTED;
        self.subset_radius = Point2D::ZERO;
    }

    /// Integer subset radii `(rx, ry)`.
    #[inline(always)]
    pub fn subset_radius_int(&self) -> (i32, i32) {
        (
            self.subset_radius.x.round() as i32,
            self.subset_radius.y.round() as i32,
        )
    }

    /// True when the result is a usable correlation rather than a sentinel.
    #[inline(always)]
    pub fn is_valid(&self) -> bool {
        zncc_is_valid(self.result.zncc)
    }
}

impl From<Point2D> for Poi2D {
    fn from(p: Point2D) -> Self {
        Poi2D::from_point(p)
    }
}

// ---------------------------------------------------------------------------
// 3D / stereo DIC
// ---------------------------------------------------------------------------

/// Zero-order 3D displacement (`u`, `v`, `w`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[repr(C)]
pub struct DisplacementVector3D {
    pub u: f32,
    pub v: f32,
    pub w: f32,
}

impl DisplacementVector3D {
    pub const ZERO: DisplacementVector3D = DisplacementVector3D {
        u: 0.0,
        v: 0.0,
        w: 0.0,
    };

    #[inline(always)]
    pub fn as_array(&self) -> &[f32; 3] {
        unsafe { &*(self as *const DisplacementVector3D as *const [f32; 3]) }
    }
}

/// Diagnostics for stereo DIC: the match scores and the matched 2D locations.
///
/// # What changed when the stereo match moved to the reference frame
///
/// A stereo sequence used to make *three* matches per point per frame: `r1->r2`
/// (stereo, reference state), `r1->t1` (temporal) and `t1->t2` (stereo,
/// deformed state).  The last one is gone.  Once the correspondence between the
/// two cameras is fixed at the reference, the deformed state's stereo match is
/// not a search at all: it is the same material point tracked through the
/// *second* camera's own image sequence, so the point pair `(t1, t2)` is known
/// as soon as both cameras have been tracked.
///
/// That removes the one score that used to say whether the two tracked
/// positions still describe the same physical point -- the cross ZNCC `r1->t2`.
/// [`Self::r1t2_zncc`] keeps its name and its role as *the* per-point quality
/// figure, but it is now the weaker of the two temporal scores, because a 3D
/// point is only as good as its worse view.  The geometric check the cross
/// match used to provide is replaced by [`Self::epipolar_residual`], which is
/// both cheaper (twelve flops against a full subset correlation) and stricter
/// (it tests the epipolar constraint, not a texture similarity).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[repr(C)]
pub struct Result2DS {
    /// ZNCC between the reference views (stereo matching in the reference state).
    ///
    /// Measured once per reference epoch, so this is constant across the frames
    /// of an epoch.
    pub r1r2_zncc: f32,
    /// ZNCC between reference view 1 and target view 1 (temporal matching).
    pub r1t1_zncc: f32,
    /// ZNCC between reference view 2 and target view 2 (temporal matching).
    ///
    /// The second camera's own track.  It is what makes the deformed state's
    /// stereo correspondence free: point *i* is the same material point in both
    /// cameras by construction, so tracking it independently in each view gives
    /// the pair without a search.
    pub r2t2_zncc: f32,
    /// The per-point quality figure: `min(r1t1_zncc, r2t2_zncc)`.
    ///
    /// See the type's documentation for why the cross match it used to hold is
    /// gone.
    pub r1t2_zncc: f32,
    /// Distance, in pixels, from the tracked point in view 2 to the epipolar
    /// line of its tracked point in view 1.
    ///
    /// A correct correspondence lies on the line to within the calibration's
    /// own error -- a few tenths of a pixel on a decent rig.  A point that
    /// locked onto the wrong speckle peak in either view sits several pixels
    /// off.  `NaN` when the point was not triangulated.
    pub epipolar_residual: f32,
    pub r2_x: f32,
    pub r2_y: f32,
    pub t1_x: f32,
    pub t1_y: f32,
    pub t2_x: f32,
    pub t2_y: f32,
}

impl Result2DS {
    pub const ZERO: Result2DS = Result2DS {
        r1r2_zncc: 0.0,
        r1t1_zncc: 0.0,
        r2t2_zncc: 0.0,
        r1t2_zncc: 0.0,
        epipolar_residual: 0.0,
        r2_x: 0.0,
        r2_y: 0.0,
        t1_x: 0.0,
        t1_y: 0.0,
        t2_x: 0.0,
        t2_y: 0.0,
    };
}

/// Symmetric 3D strain tensor in Voigt-like ordering.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[repr(C)]
pub struct StrainVector3D {
    pub exx: f32,
    pub eyy: f32,
    pub ezz: f32,
    pub exy: f32,
    pub eyz: f32,
    pub ezx: f32,
}

impl StrainVector3D {
    pub const ZERO: StrainVector3D = StrainVector3D {
        exx: 0.0,
        eyy: 0.0,
        ezz: 0.0,
        exy: 0.0,
        eyz: 0.0,
        ezx: 0.0,
    };

    #[inline(always)]
    pub fn as_array(&self) -> &[f32; 6] {
        unsafe { &*(self as *const StrainVector3D as *const [f32; 6]) }
    }

    /// Equivalent (von Mises) strain.
    #[inline]
    pub fn von_mises(&self) -> f32 {
        let (a, b, c) = (self.exx, self.eyy, self.ezz);
        let (d, e, f) = (self.exy, self.eyz, self.ezx);
        ((2.0 / 9.0) * ((a - b) * (a - b) + (b - c) * (b - c) + (c - a) * (c - a))
            + (4.0 / 3.0) * (d * d + e * e + f * f))
            .sqrt()
    }
}

/// A point of interest for 3D / stereo DIC (lives in the 2D image plane of
/// view 1, carries the reconstructed 3D coordinates).
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct StereoPoi {
    pub location: Point2D,
    pub deformation: DisplacementVector3D,
    pub result: Result2DS,
    pub ref_coor: Point3D,
    pub tar_coor: Point3D,
    pub strain: StrainVector3D,
    /// How well [`StereoPoi::strain`] was determined, in the surface's own frame.
    pub strain_quality: StrainQuality,
    /// Per-axis standard deviation of [`StereoPoi::ref_coor`], in world units.
    ///
    /// From the triangulation's covariance, `sigma_px^2 (J^T J)^-1`, evaluated
    /// at the point's own image observations. The three numbers are not
    /// comparable to each other in any useful way on their own -- what matters
    /// is that `[2]` is typically five to fifty times `[0]` and `[1]`, because a
    /// stereo pair resolves depth through the disparity and the other two axes
    /// through the image plane.
    ///
    /// `NaN` for a point that was not triangulated, alongside `ref_coor`. A zero
    /// here would mean "known exactly", which is the one thing a reconstructed
    /// point never is.
    pub position_sigma: [f32; 3],
    pub subset_radius: Point2D,
}

impl StereoPoi {
    #[inline]
    pub fn new(x: f32, y: f32) -> Self {
        StereoPoi {
            location: Point2D::new(x, y),
            deformation: DisplacementVector3D::ZERO,
            result: Result2DS::ZERO,
            ref_coor: Point3D::ZERO,
            tar_coor: Point3D::ZERO,
            strain: StrainVector3D::ZERO,
            strain_quality: StrainQuality::UNFITTED,
            // `NaN` rather than zero: see the field's doc. `StereoPoi::new`
            // makes a point that has not been triangulated, and "not measured"
            // must not read as "measured exactly".
            position_sigma: [f32::NAN; 3],
            subset_radius: Point2D::ZERO,
        }
    }

    #[inline(always)]
    pub fn x(&self) -> f32 {
        self.location.x
    }

    #[inline(always)]
    pub fn y(&self) -> f32 {
        self.location.y
    }

    #[inline]
    pub fn clear(&mut self) {
        self.deformation = DisplacementVector3D::ZERO;
        self.result = Result2DS::ZERO;
        self.ref_coor = Point3D::ZERO;
        self.tar_coor = Point3D::ZERO;
        self.strain = StrainVector3D::ZERO;
        self.strain_quality = StrainQuality::UNFITTED;
        self.position_sigma = [f32::NAN; 3];
        self.subset_radius = Point2D::ZERO;
    }

    /// True when every correlation this point went through produced a usable
    /// ZNCC.
    ///
    /// Which correlations those are depends on the pipeline, and the field
    /// names are the ones the original implementation's layout fixed: `r1r2` is the reference
    /// state's stereo match, `r1t1` is camera 1's track against its reference,
    /// and `r1t2` is the quality figure the 3D pipelines gate on -- in the
    /// sequence path, `min(r1t1, r2t2)`, the weaker of the two tracks.
    ///
    /// Not a test that the point was *reconstructed*. A point can pass all
    /// three and still fail triangulation or the epipolar tolerance, and it
    /// then has no position: see [`Result2DS::epipolar_residual`] and the
    /// `NaN` coordinates the stereo path leaves behind.
    #[inline(always)]
    pub fn is_valid(&self, threshold: f32) -> bool {
        self.result.r1r2_zncc >= threshold
            && self.result.r1t1_zncc >= threshold
            && self.result.r1t2_zncc >= threshold
    }
}

/// The 12 coefficients of the 1st-order 3D shape function.
///
/// Order: `u ux uy uz v vx vy vz w wx wy wz`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[repr(C)]
pub struct ShapeVector3D {
    pub u: f32,
    pub ux: f32,
    pub uy: f32,
    pub uz: f32,
    pub v: f32,
    pub vx: f32,
    pub vy: f32,
    pub vz: f32,
    pub w: f32,
    pub wx: f32,
    pub wy: f32,
    pub wz: f32,
}

impl ShapeVector3D {
    pub const ZERO: ShapeVector3D = ShapeVector3D {
        u: 0.0,
        ux: 0.0,
        uy: 0.0,
        uz: 0.0,
        v: 0.0,
        vx: 0.0,
        vy: 0.0,
        vz: 0.0,
        w: 0.0,
        wx: 0.0,
        wy: 0.0,
        wz: 0.0,
    };

    #[inline(always)]
    pub fn as_array(&self) -> &[f32; 12] {
        unsafe { &*(self as *const ShapeVector3D as *const [f32; 12]) }
    }

    #[inline(always)]
    pub fn as_array_mut(&mut self) -> &mut [f32; 12] {
        unsafe { &mut *(self as *mut ShapeVector3D as *mut [f32; 12]) }
    }

    #[inline(always)]
    pub fn displacement(&self) -> DisplacementVector3D {
        DisplacementVector3D {
            u: self.u,
            v: self.v,
            w: self.w,
        }
    }
}

/// Diagnostic outputs of a volumetric correlation run.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[repr(C)]
pub struct Result3D {
    pub u0: f32,
    pub v0: f32,
    pub w0: f32,
    pub zncc: f32,
    pub iteration: f32,
    pub convergence: f32,
    pub feature: f32,
}

impl Result3D {
    pub const ZERO: Result3D = Result3D {
        u0: 0.0,
        v0: 0.0,
        w0: 0.0,
        zncc: 0.0,
        iteration: 0.0,
        convergence: 0.0,
        feature: 0.0,
    };
}

/// Former name of [`StereoPoi`].
///
/// The trailing `S` stood for "stereo" and was invisible to every reader who had
/// not been told, which is most of them.
#[deprecated(since = "0.1.0", note = "renamed to `StereoPoi`")]
pub type Poi2DS = StereoPoi;

/// A point of interest for volumetric DIC (DVC).
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct Poi3D {
    pub location: Point3D,
    pub deformation: ShapeVector3D,
    pub result: Result3D,
    pub strain: StrainVector3D,
    /// How well [`Poi3D::strain`] was determined.
    pub strain_quality: StrainQuality,
    pub subset_radius: Point3D,
}

impl Poi3D {
    #[inline]
    pub fn new(x: f32, y: f32, z: f32) -> Self {
        Poi3D {
            location: Point3D::new(x, y, z),
            deformation: ShapeVector3D::ZERO,
            result: Result3D::ZERO,
            strain: StrainVector3D::ZERO,
            strain_quality: StrainQuality::UNFITTED,
            subset_radius: Point3D::ZERO,
        }
    }

    #[inline(always)]
    pub fn x(&self) -> f32 {
        self.location.x
    }
    #[inline(always)]
    pub fn y(&self) -> f32 {
        self.location.y
    }
    #[inline(always)]
    pub fn z(&self) -> f32 {
        self.location.z
    }

    #[inline]
    pub fn clear(&mut self) {
        self.deformation = ShapeVector3D::ZERO;
        self.result = Result3D::ZERO;
        self.strain = StrainVector3D::ZERO;
        self.strain_quality = StrainQuality::UNFITTED;
        self.subset_radius = Point3D::ZERO;
    }

    #[inline(always)]
    pub fn is_valid(&self) -> bool {
        zncc_is_valid(self.result.zncc)
    }
}

impl From<Point3D> for Poi3D {
    fn from(p: Point3D) -> Self {
        Poi3D::new(p.x, p.y, p.z)
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Generate a regular grid of 2D POIs.
///
/// `x0..=x1` and `y0..=y1` are inclusive bounds; `step_x`/`step_y` are the
/// spacing. Matches the point sets used by the original implementation examples.
///
/// Nine parameters, because a grid is defined by three inclusive ranges;
/// naming them individually reads better at the call site than a struct.
#[allow(clippy::too_many_arguments)]
pub fn grid_poi_2d(x0: f32, x1: f32, step_x: f32, y0: f32, y1: f32, step_y: f32) -> Vec<Poi2D> {
    let nx = if step_x > 0.0 {
        ((x1 - x0) / step_x).floor() as usize + 1
    } else {
        1
    };
    let ny = if step_y > 0.0 {
        ((y1 - y0) / step_y).floor() as usize + 1
    } else {
        1
    };
    let mut out = Vec::with_capacity(nx * ny);
    for j in 0..ny {
        for i in 0..nx {
            out.push(Poi2D::new(x0 + i as f32 * step_x, y0 + j as f32 * step_y));
        }
    }
    out
}

/// Generate a regular grid of 3D POIs.
///
/// Nine parameters, because a grid is defined by three inclusive ranges;
/// naming them individually reads better at the call site than a struct.
#[allow(clippy::too_many_arguments)]
pub fn grid_poi_3d(
    x0: f32,
    x1: f32,
    step_x: f32,
    y0: f32,
    y1: f32,
    step_y: f32,
    z0: f32,
    z1: f32,
    step_z: f32,
) -> Vec<Poi3D> {
    let count = |a: f32, b: f32, s: f32| {
        if s > 0.0 {
            ((b - a) / s).floor() as usize + 1
        } else {
            1
        }
    };
    let (nx, ny, nz) = (
        count(x0, x1, step_x),
        count(y0, y1, step_y),
        count(z0, z1, step_z),
    );
    let mut out = Vec::with_capacity(nx * ny * nz);
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                out.push(Poi3D::new(
                    x0 + i as f32 * step_x,
                    y0 + j as f32 * step_y,
                    z0 + k as f32 * step_z,
                ));
            }
        }
    }
    out
}

/// Sort POIs by descending ZNCC (the ordering used by reliability-guided DIC).
pub fn sort_by_zncc_desc(pois: &mut [Poi2D]) {
    pois.sort_unstable_by(|a, b| {
        b.result
            .zncc
            .partial_cmp(&a.result.zncc)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shape_vector_layout() {
        let mut s = ShapeVector2D::ZERO;
        s.set_first_order([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        // Layout is u ux uy uxx uxy uyy v vx vy vxx vxy vyy.
        assert_eq!(s.as_array()[0..6], [1.0, 2.0, 3.0, 0.0, 0.0, 0.0]);
        assert_eq!(s.as_array()[6..], [4.0, 5.0, 6.0, 0.0, 0.0, 0.0]);
        assert_eq!(s.first_order(), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(s.displacement(), Point2D::new(1.0, 4.0));
        assert_eq!(core::mem::size_of::<ShapeVector2D>(), 48);
        assert_eq!(core::mem::size_of::<ShapeVector3D>(), 48);
    }

    #[test]
    fn poi_grid() {
        let p = grid_poi_2d(30.0, 34.0, 2.0, 30.0, 32.0, 2.0);
        assert_eq!(p.len(), 6);
        assert_eq!(p[0].location, Point2D::new(30.0, 30.0));
        assert_eq!(p[5].location, Point2D::new(34.0, 32.0));
    }

    #[test]
    fn strain_invariants() {
        let s = StrainVector2D {
            exx: 0.01,
            eyy: -0.01,
            exy: 0.0,
        };
        assert!((s.max_shear() - 0.01).abs() < 1e-6);
        assert!((s.principal_major() - 0.01).abs() < 1e-6);
        assert!((s.principal_minor() + 0.01).abs() < 1e-6);
    }

    #[test]
    fn zncc_sentinels_are_negative() {
        for z in [
            ZNCC_FEATURE_INSUFFICIENT,
            ZNCC_RANSAC_INCONSISTENT,
            ZNCC_OUT_OF_BOUNDS,
            ZNCC_NOT_CONVERGED,
            ZNCC_NAN,
        ] {
            assert!(!zncc_is_valid(z));
        }
        assert!(zncc_is_valid(0.98));
    }

    /// Where the composed warp puts a point, against where the two warps put it
    /// one after the other.
    ///
    /// This is the definition of composition, so it is the test that decides
    /// whether the algebra in `then` is right. A pure translation would pass
    /// even if `then` just added the displacements; the strain here is what
    /// makes the two differ.
    #[test]
    fn a_composed_warp_is_the_two_warps_applied_in_order() {
        let first = ShapeVector2D {
            u: 1.5,
            v: -0.75,
            ux: 0.012,
            uy: -0.004,
            vx: 0.003,
            vy: -0.007,
            ..ShapeVector2D::ZERO
        };
        let second = ShapeVector2D {
            u: -0.4,
            v: 2.1,
            ux: -0.006,
            uy: 0.002,
            vx: 0.005,
            vy: 0.011,
            ..ShapeVector2D::ZERO
        };
        let both = first.then(&second);

        let warp = |d: &ShapeVector2D, p: (f32, f32)| -> (f32, f32) {
            (
                p.0 + d.u + d.ux * p.0 + d.uy * p.1,
                p.1 + d.v + d.vx * p.0 + d.vy * p.1,
            )
        };
        for p in [(-20.0f32, -20.0), (0.0, 0.0), (17.0, -9.0), (31.0, 24.0)] {
            let once = warp(&first, p);
            let twice = warp(&second, once);
            let direct = warp(&both, p);
            assert!(
                (twice.0 - direct.0).abs() < 1e-4 && (twice.1 - direct.1).abs() < 1e-4,
                "at {p:?}: stepwise {twice:?} vs composed {direct:?}"
            );
        }
    }

    /// Composing with nothing changes nothing.
    #[test]
    fn the_identity_is_the_identity_of_composition() {
        let d = ShapeVector2D {
            u: 2.0,
            v: -3.0,
            ux: 0.01,
            vy: -0.02,
            ..ShapeVector2D::ZERO
        };
        let after = d.then(&ShapeVector2D::ZERO);
        let before = ShapeVector2D::ZERO.then(&d);
        for (a, b) in [(after, d), (before, d)] {
            assert!((a.u - b.u).abs() < 1e-6 && (a.v - b.v).abs() < 1e-6);
            assert!((a.ux - b.ux).abs() < 1e-6 && (a.vy - b.vy).abs() < 1e-6);
        }
    }
}
