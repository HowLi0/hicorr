//! Strain from a correlated displacement field.
//!
//! A local least-squares plane fit over the displacement of the POIs inside a
//! circular subregion, following Pan et al., *Opt. Lasers Eng.* **45**:762-770,
//! 2007.
//!
//! # Fitting
//!
//! For each POI the neighbours inside [`Strain::subregion_radius`] whose ZNCC
//! clears [`Strain::zncc_threshold`] are collected, and
//!
//! ```text
//! u(x, y) = u0 + ux*(x - x0) + uy*(y - y0)
//! v(x, y) = v0 + vx*(x - x0) + vy*(y - y0)
//! ```
//!
//! is solved by QR least squares (see [`hicorr_core::linalg::lstsq_qr`]).  If the
//! radius search yields fewer than [`Strain::neighbor_min`] usable points, a
//! k-nearest-neighbour search is used instead -- the same two-stage fallback as
//! The original implementation.
//!
//! # Parallelism
//!
//! The original implementation keeps one `NearestNeighbor` per OpenMP thread because nanoflann's
//! index is mutable.  Our kd-tree is immutable after construction, so a single
//! tree is shared across all rayon workers and the snapshot of displacements is
//! taken once up front.  That removes the thread pool, the duplicated indexes and
//! the per-thread `omp_get_thread_num()` lookup entirely.
//!
//! Because each POI only *reads* its neighbours and *writes* its own strain, the
//! whole pass is embarrassingly parallel with no aliasing.

use crate::config::DefaultInterp;
use crate::neighbor::NearestNeighbor;
use hicorr_core::linalg;
use hicorr_core::poi::{Poi2D, StereoPoi, Poi3D, StrainQuality};
use hicorr_core::point::{Point2D, Point3D};
use rayon::prelude::*;

/// Cauchy (small) or Green (finite) strain.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum StrainApproximation {
    /// `exy = (uy + vx) / 2`
    #[default]
    Cauchy,
    /// Includes the quadratic terms, e.g. `exx = ux + (ux^2 + vx^2) / 2`
    Green,
}

impl StrainApproximation {
    /// Every variant, for a caller that has to offer a choice.
    ///
    /// D-050's 应变近似 dropdown is the caller, and it is why this exists: a
    /// dialog that listed the two itself would be a second list to keep in step
    /// with the enum, and the failure mode of a drift is a form that cannot
    /// select a value the solver accepts.
    pub const ALL: [StrainApproximation; 2] =
        [StrainApproximation::Cauchy, StrainApproximation::Green];
}

/// Whether the strain is expressed in the reference or the deformed configuration.
///
/// The plane fit itself is identical either way; this only selects which
/// coordinates the IO layer reports the result against, matching the original implementation's
/// `Strain::setDescription`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum StrainDescription {
    /// Referred to the reference configuration.
    #[default]
    Lagrangian,
    /// Referred to the deformed configuration.
    Eulerian,
}

impl StrainDescription {
    /// Every variant, for a caller that has to offer a choice.
    ///
    /// See [`StrainApproximation::ALL`] for why this exists.
    pub const ALL: [StrainDescription; 2] =
        [StrainDescription::Lagrangian, StrainDescription::Eulerian];
}

/// How a POI's strain is obtained from the correlation result.
///
/// The two answers are not the same measurement, and a strain map that does not
/// say which one it is cannot be compared with another map.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum StrainMode {
    /// Fit a plane to the displacements of the neighbourhood.
    ///
    /// Low noise, low spatial resolution: the neighbourhood radius *is* the
    /// virtual strain gauge, so a strain value is an average over a patch of
    /// material and two values closer together than the patch are not
    /// independent.
    #[default]
    LocalFit,
    /// Read the gradient the correlation already solved for.
    ///
    /// The first-order shape function carries `du/dx`, `du/dy`, `dv/dx` and
    /// `dv/dy`, so every POI has a strain without any neighbourhood at all.
    /// Highest spatial resolution, highest noise: the four gradients are fitted
    /// to one subset, and their variance is the subset's noise divided by its
    /// extent squared. Use it when the strain field varies faster than a
    /// neighbourhood, and expect the noise floor to be several times higher.
    ShapeGradient,
}

impl StrainMode {
    /// Every variant, for a caller that has to offer a choice.
    pub const ALL: [StrainMode; 2] = [StrainMode::LocalFit, StrainMode::ShapeGradient];

    /// A short name, for a dialog or a log line.
    pub fn name(self) -> &'static str {
        match self {
            StrainMode::LocalFit => "local-fit",
            StrainMode::ShapeGradient => "shape-gradient",
        }
    }
}

/// Per-worker scratch buffers, so the strain pass allocates nothing per POI.
#[derive(Debug, Default)]
pub struct StrainWorkspace {
    fits: Vec<usize>,
    matches: Vec<(u32, f32)>,
    k_idx: Vec<u32>,
    k_dist: Vec<f32>,
    design: Vec<f32>,
    values_u: Vec<f32>,
    values_v: Vec<f32>,
    values_w: Vec<f32>,
}

impl StrainWorkspace {
    /// Drop every scratch buffer.
    ///
    /// The buffers are reused across POIs and only ever grow, so a long run
    /// leaves them sized for the largest neighbourhood encountered.  Call this
    /// between runs to hand that memory back; it is never needed for
    /// correctness.
    pub fn reset(&mut self) {
        self.fits = Vec::new();
        self.matches = Vec::new();
        self.k_idx = Vec::new();
        self.k_dist = Vec::new();
        self.design = Vec::new();
        self.values_u = Vec::new();
        self.values_v = Vec::new();
        self.values_w = Vec::new();
    }
}

/// Local least-squares strain from a displacement field.
#[derive(Debug, Clone)]
pub struct Strain {
    subregion_radius: f32,
    neighbor_min: usize,
    zncc_threshold: f32,
    description: StrainDescription,
    approximation: StrainApproximation,
    tree: NearestNeighbor,
    prepared: usize,
    /// Sub-pixel noise of the displacement field, in pixels.
    ///
    /// Only [`StrainMode::ShapeGradient`] needs it: that mode has no
    /// neighbourhood and therefore no residual to estimate noise from, so the
    /// caller has to say what the correlation's noise floor is. The pipeline
    /// sets it from the outlier stage's robust sigma, which is measured on the
    /// same field. `NaN` -- the default -- means "not supplied", and the strain
    /// uncertainty is then `NaN` rather than a fabricated zero.
    sigma_u: f32,
    /// Half-width of the correlation subset, in pixels.
    ///
    /// The shape-gradient mode's gauge: its `du/dx` is fitted over one subset,
    /// so the subset's extent sets the slope's variance. Unused by the
    /// neighbourhood fits, whose gauge is `subregion_radius`.
    subset_radius: f32,
}

impl Default for Strain {
    fn default() -> Self {
        Strain::new(20.0, 7)
    }
}

impl Strain {
    /// A strain estimator with the original implementation's defaults for threshold, description
    /// and approximation.
    pub fn new(subregion_radius: f32, neighbor_min: usize) -> Self {
        let mut tree = NearestNeighbor::new();
        tree.set_search_radius(subregion_radius);
        tree.set_search_k(neighbor_min.max(1));
        Strain {
            subregion_radius,
            neighbor_min: neighbor_min.max(1),
            zncc_threshold: 0.9,
            description: StrainDescription::Lagrangian,
            approximation: StrainApproximation::Cauchy,
            tree,
            prepared: 0,
            sigma_u: f32::NAN,
            subset_radius: 16.0,
        }
    }

    /// Radius of the fitting subregion, in pixels.
    pub fn subregion_radius(&self) -> f32 {
        self.subregion_radius
    }

    /// Minimum number of usable neighbours for a fit to be attempted.
    pub fn neighbor_min(&self) -> usize {
        self.neighbor_min
    }

    /// ZNCC a POI must reach to take part in a fit.
    pub fn zncc_threshold(&self) -> f32 {
        self.zncc_threshold
    }

    /// Strain description (Lagrangian / Eulerian).
    pub fn description(&self) -> StrainDescription {
        self.description
    }

    /// Strain approximation (Cauchy / Green).
    pub fn approximation(&self) -> StrainApproximation {
        self.approximation
    }

    /// Set the fitting subregion radius. Requires a new `prepare_*` call.
    pub fn set_subregion_radius(&mut self, r: f32) {
        self.subregion_radius = r;
        self.tree.set_search_radius(r);
        self.prepared = 0;
    }

    /// Set the minimum neighbour count. Requires a new `prepare_*` call.
    pub fn set_neighbor_min(&mut self, n: usize) {
        self.neighbor_min = n.max(1);
        self.tree.set_search_k(self.neighbor_min);
        self.prepared = 0;
    }

    /// Set the ZNCC threshold; takes effect immediately.
    pub fn set_zncc_threshold(&mut self, t: f32) {
        self.zncc_threshold = t;
    }

    /// Declare the displacement field's noise floor, in pixels.
    ///
    /// Used only by [`StrainMode::ShapeGradient`], whose error bar has to be
    /// predicted rather than measured. The pipeline fills this from the outlier
    /// stage's robust sigma; a caller running the mode on its own should pass
    /// whatever `subpixel_bias` measured for its camera and subset.
    pub fn set_sigma_u(&mut self, px: f32) {
        self.sigma_u = px;
    }

    /// Declare the correlation subset's half-width, in pixels.
    ///
    /// Only [`StrainMode::ShapeGradient`] reads it: the mode's gradient is
    /// fitted over one subset, so the subset's size sets the gradient's
    /// variance. Ignored by the neighbourhood fits.
    pub fn set_subset_radius(&mut self, r: f32) {
        self.subset_radius = r;
    }

    /// Choose Lagrangian or Eulerian description.
    pub fn set_description(&mut self, d: StrainDescription) {
        self.description = d;
    }

    /// Choose Cauchy or Green strain.
    pub fn set_approximation(&mut self, a: StrainApproximation) {
        self.approximation = a;
    }

    /// Index the 2D POI locations. Call this after correlation and before
    /// [`Strain::compute_2d`].
    pub fn prepare_2d(&mut self, pois: &[Poi2D]) {
        let points: Vec<Point3D> = pois
            .iter()
            .map(|p| Point3D::new(p.x(), p.y(), 0.0))
            .collect();
        self.build(&points);
    }

    /// Index the stereo POI locations (their view-1 image coordinates).
    pub fn prepare_2ds(&mut self, pois: &[StereoPoi]) {
        let points: Vec<Point3D> = pois
            .iter()
            .map(|p| Point3D::new(p.x(), p.y(), 0.0))
            .collect();
        self.build(&points);
    }

    /// Index the 3D POI locations.
    pub fn prepare_3d(&mut self, pois: &[Poi3D]) {
        let points: Vec<Point3D> = pois
            .iter()
            .map(|p| Point3D::new(p.location.x, p.location.y, p.location.z))
            .collect();
        self.build(&points);
    }

    fn build(&mut self, points: &[Point3D]) {
        self.tree.clear();
        self.tree.assign_points(points);
        self.tree.set_search_radius(self.subregion_radius);
        self.tree.set_search_k(self.neighbor_min);
        self.tree.construct();
        self.prepared = points.len();
    }

    /// Collect the neighbour indices to fit, honouring the ZNCC threshold.
    ///
    /// Mirrors the original implementation: try the radius search first, fall back to k-NN when it
    /// returns too few candidates.
    fn collect_neighbors(
        &self,
        query: Point3D,
        zncc_of: impl Fn(usize) -> f32,
        ws: &mut StrainWorkspace,
    ) {
        ws.fits.clear();
        let n = self.tree.radius_search(query, &mut ws.matches);
        if n >= self.neighbor_min {
            for &(idx, _) in ws.matches.iter() {
                if zncc_of(idx as usize) >= self.zncc_threshold {
                    ws.fits.push(idx as usize);
                }
            }
        } else {
            let k = self.neighbor_min;
            let n = self
                .tree
                .knn_search(query, k, &mut ws.k_idx, &mut ws.k_dist);
            for i in 0..n {
                let idx = ws.k_idx[i] as usize;
                if zncc_of(idx) >= self.zncc_threshold {
                    ws.fits.push(idx);
                }
            }
        }
    }

    /// Compute strain for every 2D POI.
    ///
    /// POIs whose own ZNCC is below the threshold are skipped, leaving their
    /// strain at zero -- the same behaviour as the original implementation's
    /// `Strain::compute(std::vector<POI2D>&)`.
    /// Compute strain for every 2D POI, returning how many were fitted.
    ///
    /// The return value exists because a POI can be skipped for three different
    /// reasons -- ZNCC below [`Strain::zncc_threshold`], too few neighbours, or
    /// a singular fit -- and none of them is distinguishable afterwards: the
    /// strain of a skipped POI is left at zero, which is also the correct
    /// answer for a rigid translation.  A caller that needs the count must get
    /// it here.
    pub fn compute_2d(&self, pois: &mut [Poi2D]) -> usize {
        if pois.is_empty() {
            return 0;
        }
        debug_assert_eq!(
            self.prepared,
            pois.len(),
            "Strain::prepare_2d must be called after the POI queue is finalised"
        );

        // Immutable snapshot of everything the fits read, so the mutable pass
        // over `pois` has no aliasing to worry about.
        let samples: Vec<Sample2D> = pois
            .iter()
            .map(|p| Sample2D {
                x: p.x(),
                y: p.y(),
                u: p.deformation.u,
                v: p.deformation.v,
                zncc: p.result.zncc,
            })
            .collect();

        let approx = self.approximation;
        // Which configuration the gradient is taken in. The neighbourhood is
        // *gathered* in reference coordinates either way -- it is the same
        // material neighbourhood -- but the coordinate differences that enter
        // the design matrix are the deformed ones under the Eulerian
        // description, which is the difference between dU/dX and dU/dx.
        //
        // This was stored, set and never read: the dialog offered the choice,
        // the plan carried it, and every fit took the Lagrangian branch. A
        // control that changes nothing is worse than no control, because the
        // number it appears to have changed is then reported with confidence.
        let euler = matches!(self.description, StrainDescription::Eulerian);
        pois.par_iter_mut()
            .enumerate()
            .map_init(StrainWorkspace::default, |ws, (i, poi)| {
                if poi.result.zncc < self.zncc_threshold {
                    return 0usize;
                }
                let query = Point3D::new(samples[i].x, samples[i].y, 0.0);
                self.collect_neighbors(query, |idx| samples[idx].zncc, ws);
                let m = ws.fits.len();
                if m < self.neighbor_min {
                    return 0;
                }

                ws.design.clear();
                ws.values_u.clear();
                ws.values_v.clear();
                for &idx in &ws.fits {
                    let s = &samples[idx];
                    ws.design.push(1.0);
                    ws.design.push(if euler {
                        (s.x + s.u) - (samples[i].x + samples[i].u)
                    } else {
                        s.x - samples[i].x
                    });
                    ws.design.push(if euler {
                        (s.y + s.v) - (samples[i].y + samples[i].v)
                    } else {
                        s.y - samples[i].y
                    });
                    ws.values_u.push(s.u);
                    ws.values_v.push(s.v);
                }

                let (Some(gu), Some(gv)) = (
                    linalg::lstsq_qr(&ws.design, &ws.values_u, m, 3),
                    linalg::lstsq_qr(&ws.design, &ws.values_v, m, 3),
                ) else {
                    return 0;
                };
                let (ux, uy) = (gu[1], gu[2]);
                let (vx, vy) = (gv[1], gv[2]);
                write_strain_2d(&mut poi.strain, ux, uy, vx, vy, approx);
                poi.strain_quality = fit_quality(
                    &ws.design,
                    m,
                    3,
                    [(&ws.values_u, &gu), (&ws.values_v, &gv)],
                    sigma_2d,
                );
                1
            })
            .sum()
    }

    /// Compute strain for every stereo POI.
    ///
    /// The fit runs in the *reconstructed* 3D coordinates (`ref_coor`), which is
    /// what makes the stereo strain a true surface strain rather than a pair of
    /// image-plane strains.
    pub fn compute_2ds(&self, pois: &mut [StereoPoi]) -> usize {
        if pois.is_empty() {
            return 0;
        }
        debug_assert_eq!(self.prepared, pois.len());

        let samples: Vec<Sample2DS> = pois
            .iter()
            .map(|p| Sample2DS {
                x: p.x(),
                y: p.y(),
                coor: p.ref_coor,
                u: p.deformation.u,
                v: p.deformation.v,
                w: p.deformation.w,
                // A point also has to *have* a position. The 3D pipeline
                // leaves `NaN` in `ref_coor` for a point it could not
                // triangulate, and such a point cannot enter a fit that
                // differentiates with respect to position: the design matrix
                // would be `NaN` and the poison would spread to every
                // neighbourhood it sits in, not just to its own answer.
                //
                // Its ZNCCs can be perfectly good while this is true -- both
                // cameras can track confidently and the pair can still fall
                // outside the epipolar tolerance -- so the ZNCC test alone is
                // not enough to say a point was measured.
                valid: p.result.r1r2_zncc >= self.zncc_threshold
                    && p.result.r1t1_zncc >= self.zncc_threshold
                    && p.result.r1t2_zncc >= self.zncc_threshold
                    && p.ref_coor.x.is_finite()
                    && p.ref_coor.y.is_finite()
                    && p.ref_coor.z.is_finite(),
            })
            .collect();

        let approx = self.approximation;
        // Which configuration the gradient is taken in. The neighbourhood is
        // *gathered* in reference coordinates either way -- it is the same
        // material neighbourhood -- but the coordinate differences that enter
        // the design matrix are the deformed ones under the Eulerian
        // description, which is the difference between dU/dX and dU/dx.
        //
        // This was stored, set and never read: the dialog offered the choice,
        // the plan carried it, and every fit took the Lagrangian branch. A
        // control that changes nothing is worse than no control, because the
        // number it appears to have changed is then reported with confidence.
        let euler = matches!(self.description, StrainDescription::Eulerian);
        pois.par_iter_mut()
            .enumerate()
            .map_init(StrainWorkspace::default, |ws, (i, poi)| {
                if !samples[i].valid {
                    return 0usize;
                }
                let query = Point3D::new(samples[i].x, samples[i].y, 0.0);
                self.collect_neighbors(query, |idx| if samples[idx].valid { 1.0 } else { 0.0 }, ws);
                let m = ws.fits.len();
                if m < self.neighbor_min {
                    return 0;
                }

                // The surface's own frame, from a principal-component plane fit.
                // `None` means the neighbourhood does not span a plane -- three
                // collinear points, or a specimen seen exactly edge-on -- and a
                // surface strain is not defined there.
                let Some((t1, t2, _n)) = tangent_basis(&ws.fits, |k| {
                    let c = samples[k].coor;
                    (c.x, c.y, c.z)
                }) else {
                    return 0;
                };

                // Parameterise the neighbourhood in the tangent plane and
                // project the displacement onto it.
                //
                // This is the step that makes the fit well posed. A surface has
                // two degrees of freedom; fitting three coordinates `(dx, dy,
                // dz)` over it leaves one direction determined only by
                // triangulation noise, and because `dz` has a tiny spread that
                // direction's coefficient is amplified by roughly
                // `sqrt(m) * std(dz) / sigma_u` -- hundreds of times. Rotating
                // that coefficient into the surface frame and reading it as
                // strain is where a thousand-microstrain floor on a tilted
                // specimen came from.
                ws.design.clear();
                ws.values_u.clear();
                ws.values_v.clear();
                for &idx in &ws.fits {
                    let s = &samples[idx];
                    let (dx, dy, dz) = if euler {
                        // `coor + displacement` is the deformed position: the
                        // sequence defines the displacement as `tar - ref` in one
                        // frame, so this is `tar` without needing a second field.
                        (
                            (s.coor.x + s.u) - (samples[i].coor.x + samples[i].u),
                            (s.coor.y + s.v) - (samples[i].coor.y + samples[i].v),
                            (s.coor.z + s.w) - (samples[i].coor.z + samples[i].w),
                        )
                    } else {
                        (
                            s.coor.x - samples[i].coor.x,
                            s.coor.y - samples[i].coor.y,
                            s.coor.z - samples[i].coor.z,
                        )
                    };
                    ws.design.push(1.0);
                    ws.design.push(dx * t1[0] + dy * t1[1] + dz * t1[2]);
                    ws.design.push(dx * t2[0] + dy * t2[1] + dz * t2[2]);
                    // The in-plane components of the 3D displacement. The normal
                    // component is not a surface quantity: a single view of a
                    // surface cannot measure how much the material thickens.
                    ws.values_u.push(s.u * t1[0] + s.v * t1[1] + s.w * t1[2]);
                    ws.values_v.push(s.u * t2[0] + s.v * t2[1] + s.w * t2[2]);
                }

                let (Some(gu), Some(gv)) = (
                    linalg::lstsq_qr(&ws.design, &ws.values_u, m, 3),
                    linalg::lstsq_qr(&ws.design, &ws.values_v, m, 3),
                ) else {
                    return 0;
                };
                // `g[a][b] = d(u . t_a) / d(s_b)`: the 2x2 surface gradient.
                let g = [[gu[1], gu[2]], [gv[1], gv[2]]];
                write_surface_strain(&mut poi.strain, g, approx);
                poi.strain_quality = fit_quality(
                    &ws.design,
                    m,
                    3,
                    [(&ws.values_u, &gu), (&ws.values_v, &gv)],
                    sigma_2d,
                );
                1
            })
            .sum()
    }

    /// Strain from the gradient the correlation already solved for.
    ///
    /// No neighbourhood, no fit, no neighbours count: every POI carries
    /// `du/dx`, `du/dy`, `dv/dx` and `dv/dy` from its own first-order shape
    /// function, and this turns them into a strain tensor. See
    /// [`StrainMode::ShapeGradient`] for when that is the right answer.
    ///
    /// The quality record reports `neighbours = 1` and `inflation = 1.0`: there
    /// is no collinearity to report and no residual to pool, and leaving the
    /// sentinel there would make a perfectly good value indistinguishable from
    /// a failed fit.
    ///
    /// # The error bar
    ///
    /// A shape-function gradient has no neighbourhood to take a residual from,
    /// so its uncertainty has to be predicted from the noise level instead:
    /// [`Strain::set_sigma_u`]. With `n = (2r+1)^2` pixels spread over a span
    /// of `2r`, the slope's variance is `sigma_u^2 / (n * Var(x))` and
    /// `Var(x) = (2r)^2 / 12`, so
    ///
    /// ```text
    /// sigma(d/dx) = sigma_u * sqrt(12) / (2r * sqrt(n))
    /// ```
    ///
    /// When no noise level has been supplied the sigmas are `NaN`. That is the
    /// same "not measured" the rest of the workspace uses, and it is the honest
    /// answer: this mode cannot estimate its own noise, and a zero there would
    /// read as an exact gradient.
    pub fn compute_shape_gradient_2d(&self, pois: &mut [Poi2D]) -> usize {
        let approx = self.approximation;
        let threshold = self.zncc_threshold;
        let sigma = self.shape_gradient_sigma();
        pois.par_iter_mut()
            .filter(|p| p.result.zncc >= threshold)
            .map(|p| {
                let d = p.deformation;
                write_strain_2d(&mut p.strain, d.ux, d.uy, d.vx, d.vy, approx);
                p.strain_quality = StrainQuality {
                    inflation: 1.0,
                    residual: 0.0,
                    sigma,
                    neighbours: 1,
                };
                1
            })
            .sum()
    }

    /// The predicted `(exx, eyy, exy)` standard deviation of a shape-function
    /// gradient, from the configured noise level and the subset size.
    ///
    /// `NaN` when [`Strain::set_sigma_u`] has not been called. See
    /// [`Strain::compute_shape_gradient_2d`] for the derivation.
    fn shape_gradient_sigma(&self) -> [f32; 3] {
        let half = self.subset_radius;
        if !self.sigma_u.is_finite() || !(half > 0.0) {
            return [f32::NAN; 3];
        }
        let n = (2.0 * half + 1.0).powi(2);
        let s = self.sigma_u * 12.0f32.sqrt() / (2.0 * half * n.sqrt());
        [s, s, s]
    }

    /// Compute strain for every volumetric POI, returning how many were fitted.
    pub fn compute_3d(&self, pois: &mut [Poi3D]) -> usize {
        if pois.is_empty() {
            return 0;
        }
        debug_assert_eq!(self.prepared, pois.len());

        let samples: Vec<Sample3D> = pois
            .iter()
            .map(|p| Sample3D {
                x: p.location.x,
                y: p.location.y,
                z: p.location.z,
                u: p.deformation.u,
                v: p.deformation.v,
                w: p.deformation.w,
                zncc: p.result.zncc,
            })
            .collect();

        let approx = self.approximation;
        // Which configuration the gradient is taken in. The neighbourhood is
        // *gathered* in reference coordinates either way -- it is the same
        // material neighbourhood -- but the coordinate differences that enter
        // the design matrix are the deformed ones under the Eulerian
        // description, which is the difference between dU/dX and dU/dx.
        //
        // This was stored, set and never read: the dialog offered the choice,
        // the plan carried it, and every fit took the Lagrangian branch. A
        // control that changes nothing is worse than no control, because the
        // number it appears to have changed is then reported with confidence.
        let euler = matches!(self.description, StrainDescription::Eulerian);
        pois.par_iter_mut()
            .enumerate()
            .map_init(StrainWorkspace::default, |ws, (i, poi)| {
                if poi.result.zncc < self.zncc_threshold {
                    return 0usize;
                }
                let query = Point3D::new(samples[i].x, samples[i].y, samples[i].z);
                self.collect_neighbors(query, |idx| samples[idx].zncc, ws);
                let m = ws.fits.len();
                if m < self.neighbor_min {
                    return 0;
                }

                ws.design.clear();
                ws.values_u.clear();
                ws.values_v.clear();
                ws.values_w.clear();
                for &idx in &ws.fits {
                    let s = &samples[idx];
                    ws.design.push(1.0);
                    ws.design.push(if euler {
                        (s.x + s.u) - (samples[i].x + samples[i].u)
                    } else {
                        s.x - samples[i].x
                    });
                    ws.design.push(if euler {
                        (s.y + s.v) - (samples[i].y + samples[i].v)
                    } else {
                        s.y - samples[i].y
                    });
                    ws.design.push(if euler {
                        (s.z + s.w) - (samples[i].z + samples[i].w)
                    } else {
                        s.z - samples[i].z
                    });
                    ws.values_u.push(s.u);
                    ws.values_v.push(s.v);
                    ws.values_w.push(s.w);
                }

                let (Some(gu), Some(gv), Some(gw)) = (
                    linalg::lstsq_qr(&ws.design, &ws.values_u, m, 4),
                    linalg::lstsq_qr(&ws.design, &ws.values_v, m, 4),
                    linalg::lstsq_qr(&ws.design, &ws.values_w, m, 4),
                ) else {
                    return 0;
                };
                // Express the displacement gradient in the surface's own frame
                // before turning it into strain.
                //
                // `exx`, `eyy`, `exy` are only "the strain in the plane" if the
                // plane is the x-y plane. On a curved specimen, or a flat one
                // tilted against the rig, they are the strain along the global
                // axes -- a mixture of in-plane stretch and out-of-plane bending
                // that reads as neither. Rotating the gradient into `(t1, t2, n)`
                // makes the first two components the surface's own, and for a
                // fronto-parallel surface the basis *is* the global one, so
                // nothing moves on the easy case.
                // Volumetric data has no surface, so there is no tangent plane
                // to express the strain in: the global frame is the only frame a
                // DVC neighbourhood has. The surface rotation belongs to
                // `compute_2ds`, where the points really do lie on one.
                write_strain_3d(
                    &mut poi.strain,
                    [gu[1], gu[2], gu[3]],
                    [gv[1], gv[2], gv[3]],
                    [gw[1], gw[2], gw[3]],
                    approx,
                );
                poi.strain_quality = fit_quality(
                    &ws.design,
                    m,
                    4,
                    [
                        (&ws.values_u, &gu),
                        (&ws.values_v, &gv),
                        (&ws.values_w, &gw),
                    ],
                    // No rotation here: volumetric data has no surface to
                    // rotate into, so the fitted coefficients already are the
                    // strain components.
                    sigma_3d,
                );
                1
            })
            .sum()
    }
}

struct Sample2D {
    x: f32,
    y: f32,
    u: f32,
    v: f32,
    zncc: f32,
}

struct Sample2DS {
    x: f32,
    y: f32,
    coor: Point3D,
    u: f32,
    v: f32,
    w: f32,
    valid: bool,
}


/// An orthonormal basis of the surface through a neighbourhood.
///
/// Returns `(t1, t2, n)`: two tangents and the normal, right-handed. The plane
/// is the total-least-squares (principal-component) fit through the
/// neighbours' **reference** coordinates -- reference, not deformed, because the
/// strain is a property of the material frame and the deformed surface has
/// already moved.
///
/// # Why a principal-component fit and not `z = a x + b y + c`
///
/// The algebraic form is one line shorter and it is what this used to do, but it
/// treats `z` as the dependent variable. That is a choice of coordinate system,
/// not a property of the surface: as the specimen turns away from the camera the
/// coefficients diverge, and at 90 degrees of tilt there is no such fit at all.
/// A stereo rig routinely views a specimen at 30-50 degrees, and a bent or
/// curved part locally reaches much more than that.
///
/// The eigenvector of the smallest eigenvalue of the scatter matrix is the
/// normal for *any* orientation, with no privileged axis, and the two larger
/// eigenvalues are the neighbourhood's extent along the tangents -- so the same
/// decomposition also says whether the neighbourhood is wide enough to define a
/// gradient at all.
///
/// `None` when the neighbours do not span a plane: fewer than three of them, or
/// a set whose second eigenvalue is negligible against the first (collinear).
fn tangent_basis<F: Fn(usize) -> (f32, f32, f32)>(
    fits: &[usize],
    coor: F,
) -> Option<([f32; 3], [f32; 3], [f32; 3])> {
    let m = fits.len();
    if m < 3 {
        return None;
    }
    // Scatter matrix about the neighbourhood centroid, in f64: the points are
    // millimetres and the differences between them are microns, so the mean has
    // to be subtracted before squaring or the smallest eigenvalue is lost.
    let (mut mx, mut my, mut mz) = (0.0f64, 0.0f64, 0.0f64);
    for &idx in fits {
        let (x, y, z) = coor(idx);
        mx += x as f64;
        my += y as f64;
        mz += z as f64;
    }
    let mf = m as f64;
    mx /= mf;
    my /= mf;
    mz /= mf;

    let mut c = [0.0f64; 9];
    for &idx in fits {
        let (x, y, z) = coor(idx);
        let d = [x as f64 - mx, y as f64 - my, z as f64 - mz];
        for r in 0..3 {
            for s in 0..3 {
                c[r * 3 + s] += d[r] * d[s];
            }
        }
    }
    for v in c.iter_mut() {
        *v /= mf;
    }

    let mut c32 = [0.0f32; 9];
    for (dst, src) in c32.iter_mut().zip(c.iter()) {
        *dst = *src as f32;
    }
    let (values, vectors) = linalg::sym3_eigen(&c32);
    // values are ascending: [thickness, extent_a, extent_b]. A neighbourhood
    // whose larger two extents are not both positive is a point or a line.
    if !(values[1] > 0.0) || values[1] < 1e-12 * values[2].max(1e-30) {
        return None;
    }
    let n = vectors[0];

    // `t1` is the in-plane direction closest to the global x axis, so that on an
    // upright specimen the reported `exx` is the horizontal strain, which is how
    // a user reads it. When the surface is nearly perpendicular to x the
    // projection degenerates and the global y axis is used instead.
    let project = |axis: [f32; 3]| -> [f32; 3] {
        let d = axis[0] * n[0] + axis[1] * n[1] + axis[2] * n[2];
        [axis[0] - d * n[0], axis[1] - d * n[1], axis[2] - d * n[2]]
    };
    let mut t1 = project([1.0, 0.0, 0.0]);
    let mut len = (t1[0] * t1[0] + t1[1] * t1[1] + t1[2] * t1[2]).sqrt();
    if len < 1e-3 {
        t1 = project([0.0, 1.0, 0.0]);
        len = (t1[0] * t1[0] + t1[1] * t1[1] + t1[2] * t1[2]).sqrt();
        if len < 1e-3 {
            return None;
        }
    }
    t1 = [t1[0] / len, t1[1] / len, t1[2] / len];
    // t2 = n x t1, which makes (t1, t2, n) right-handed.
    let t2 = [
        n[1] * t1[2] - n[2] * t1[1],
        n[2] * t1[0] - n[0] * t1[2],
        n[0] * t1[1] - n[1] * t1[0],
    ];
    Some((t1, t2, n))
}

/// The surface strain tensor from a 2x2 in-plane displacement gradient.
///
/// `ezz`, `eyz` and `ezx` are left at zero on purpose. A stereo pair sees one
/// side of a surface; how much the material thickens in the normal direction is
/// not observable, and reporting a number for it -- which is what fitting three
/// coordinates used to do -- reports triangulation noise as strain. Zero here
/// means "plane stress: not measured", and [`StrainQuality`] on the POI is what
/// says whether the other three components are trustworthy.
#[inline]
fn write_surface_strain(
    out: &mut hicorr_core::poi::StrainVector3D,
    g: [[f32; 2]; 2],
    approx: StrainApproximation,
) {
    let (g00, g01, g10, g11) = (g[0][0], g[0][1], g[1][0], g[1][1]);
    match approx {
        StrainApproximation::Cauchy => {
            out.exx = g00;
            out.eyy = g11;
            out.exy = 0.5 * (g01 + g10);
        }
        StrainApproximation::Green => {
            // E = (G + G^T + G^T G) / 2
            out.exx = g00 + 0.5 * (g00 * g00 + g10 * g10);
            out.eyy = g11 + 0.5 * (g01 * g01 + g11 * g11);
            out.exy = 0.5 * (g01 + g10 + g00 * g01 + g10 * g11);
        }
    }
    out.ezz = 0.0;
    out.eyz = 0.0;
    out.ezx = 0.0;
}

/// The normal matrix's inverse and the variance-inflation factors it implies.
///
/// `VIF_j = (A^T A)^-1[jj] * (A^T A)[jj]`. It is the factor by which
/// collinearity inflates the variance of coefficient `j` relative to an
/// orthogonal design, and unlike a condition number it does not change when the
/// coordinates change units -- which is what makes it usable as a threshold.
///
/// `None` when the normal matrix is singular, which is the honest answer: no
/// gradient exists.
///
/// The inverse itself is returned because the standard error of a coefficient
/// needs it: `se_j = sigma * sqrt(inv[jj])`. Computing it once for both is not
/// an optimisation, it is what keeps the two numbers consistent -- a quality
/// flag derived from one inverse and an error bar from another could disagree.
fn normal_inverse(design: &[f32], m: usize, cols: usize) -> Option<(Vec<f32>, Vec<f32>)> {
    let mut ata = vec![0.0f32; cols * cols];
    for i in 0..m {
        let row = &design[i * cols..(i + 1) * cols];
        for r in 0..cols {
            for c in 0..cols {
                ata[r * cols + c] = row[r].mul_add(row[c], ata[r * cols + c]);
            }
        }
    }
    let inv = linalg::sym_inverse(&ata, cols)?;
    let mut vif = vec![0.0f32; cols];
    for j in 0..cols {
        vif[j] = inv[j * cols + j] * ata[j * cols + j];
    }
    Some((inv, vif))
}

/// Quality of a fit, from its design matrix and one `(residual, coefficients)`
/// pair per dependent variable.
///
/// The residual is pooled over the variables rather than reported per variable:
/// a point whose `w` is badly fitted is not a good point even when `u` and `v`
/// are, and a caller deciding whether to trust the strain should not have to
/// combine three numbers.
///
/// # The error bar
///
/// `sigma` is the standard error of each coefficient, `residual * sqrt(inv[jj])`
/// -- the textbook ordinary-least-squares result, with the residual standing in
/// for the noise because the data supplies it. The three strain components are
/// then combined from those: `exx` is one coefficient, `eyy` is one, and `exy`
/// is half the sum of two, so its variance is a quarter of the sum of theirs.
/// Off-diagonal terms are dropped: the two variables are fitted against the same
/// design, so their coefficients *are* correlated, and including that
/// correlation would make `exy`'s error bar smaller. Leaving it out is the
/// conservative direction, and the alternative needs a 6x6 cross-covariance
/// block that nothing downstream consumes.
fn fit_quality<const K: usize>(
    design: &[f32],
    m: usize,
    cols: usize,
    variables: [(&[f32], &[f32]); K],
    combine: impl Fn(&[f32]) -> [f32; 3],
) -> StrainQuality {
    let Some((inv, vif)) = normal_inverse(design, m, cols) else {
        return StrainQuality::UNFITTED;
    };
    // Column 0 is the constant; only the gradient columns decide whether the
    // neighbourhood is spread enough.
    let inflation = vif[1..].iter().copied().fold(0.0f32, f32::max);
    let mut ss = 0.0f64;
    let mut n = 0usize;
    for (y, coef) in variables {
        for i in 0..m {
            let row = &design[i * cols..(i + 1) * cols];
            let mut pred = 0.0f64;
            for j in 0..cols {
                pred += (row[j] as f64) * (coef[j] as f64);
            }
            let r = y[i] as f64 - pred;
            ss += r * r;
        }
        n += m;
    }
    let residual = (ss / n.max(1) as f64).sqrt() as f32;

    // Standard error of each coefficient, then of each strain component.
    let se: Vec<f32> = (0..cols)
        .map(|j| residual * inv[j * cols + j].max(0.0).sqrt())
        .collect();
    StrainQuality {
        inflation: if inflation.is_finite() {
            inflation
        } else {
            f32::INFINITY
        },
        residual,
        sigma: combine(&se),
        neighbours: m as u32,
    }
}

/// `(exx, eyy, exy)`'s standard errors from a 4-column design's, in 3D.
///
/// The volumetric fit is `[1, s1, s2, s3]` against the global axes, so the
/// gradient components sit at indices 1..4 and `exy` combines the two that the
/// 2D case combines. Kept separate from [`sigma_2d`] rather than indexing by
/// `cols - 2` because the two differ in which coefficient is which, and a
/// silent off-by-one here would report a plausible wrong number.
fn sigma_3d(se: &[f32]) -> [f32; 3] {
    let s_x = se.get(1).copied().unwrap_or(0.0);
    let s_y = se.get(2).copied().unwrap_or(0.0);
    [s_x, s_y, 0.5 * (s_x * s_x + s_y * s_y).sqrt()]
}

/// `(exx, eyy, exy)`'s standard errors from the coefficients' own, in 2D.
///
/// `se` is `[const, d/dx, d/dy]`, shared by the `u` and `v` fits because they
/// run against the same design matrix. `exy = (du/dy + dv/dx)/2`, so its
/// variance is a quarter of the sum of the two gradients' variances -- the
/// cross term is dropped, which over-states rather than under-states the error.
fn sigma_2d(se: &[f32]) -> [f32; 3] {
    let s_x = se.get(1).copied().unwrap_or(0.0);
    let s_y = se.get(2).copied().unwrap_or(0.0);
    [s_x, s_y, 0.5 * (s_x * s_x + s_y * s_y).sqrt()]
}

struct Sample3D {
    x: f32,
    y: f32,
    z: f32,
    u: f32,
    v: f32,
    w: f32,
    zncc: f32,
}

#[inline]
fn write_strain_2d(
    out: &mut hicorr_core::poi::StrainVector2D,
    ux: f32,
    uy: f32,
    vx: f32,
    vy: f32,
    approx: StrainApproximation,
) {
    match approx {
        StrainApproximation::Cauchy => {
            out.exx = ux;
            out.eyy = vy;
            out.exy = 0.5 * (uy + vx);
        }
        StrainApproximation::Green => {
            out.exx = ux + 0.5 * (ux * ux + vx * vx);
            out.eyy = vy + 0.5 * (uy * uy + vy * vy);
            out.exy = 0.5 * (uy + vx + uy * ux + vy * vx);
        }
    }
}

#[inline]
fn write_strain_3d(
    out: &mut hicorr_core::poi::StrainVector3D,
    u: [f32; 3],
    v: [f32; 3],
    w: [f32; 3],
    approx: StrainApproximation,
) {
    let (ux, uy, uz) = (u[0], u[1], u[2]);
    let (vx, vy, vz) = (v[0], v[1], v[2]);
    let (wx, wy, wz) = (w[0], w[1], w[2]);
    match approx {
        StrainApproximation::Cauchy => {
            out.exx = ux;
            out.eyy = vy;
            out.ezz = wz;
            out.exy = 0.5 * (uy + vx);
            out.eyz = 0.5 * (vz + wy);
            out.ezx = 0.5 * (wx + uz);
        }
        StrainApproximation::Green => {
            out.exx = ux + 0.5 * (ux * ux + vx * vx + wx * wx);
            out.eyy = vy + 0.5 * (uy * uy + vy * vy + wy * wy);
            out.ezz = wz + 0.5 * (uz * uz + vz * vz + wz * wz);
            out.exy = 0.5 * (uy + vx + uy * ux + vy * vx + wy * wx);
            out.eyz = 0.5 * (vz + wy + uz * uy + vz * vy + wz * wy);
            out.ezx = 0.5 * (wx + uz + ux * uz + vx * vz + wx * wz);
        }
    }
}

/// Keep the default interpolator type referenced so the import is meaningful
/// for downstream users of the prelude.
#[allow(dead_code)]
type _DefaultInterp = DefaultInterp;

/// Convenience: the affine map implied by a first-order shape function.
///
/// Exposed because it is the bridge between a correlated POI and the strain
/// tensor, and callers that only need the local gradient (no neighbourhood fit)
/// can use it directly.
#[inline]
pub fn shape_gradient(poi: &Poi2D) -> (f32, f32, f32, f32) {
    (
        poi.deformation.ux,
        poi.deformation.uy,
        poi.deformation.vx,
        poi.deformation.vy,
    )
}

/// Distance between two 2D points; handy when sanity-checking a subregion.
#[inline]
pub fn distance_2d(a: Point2D, b: Point2D) -> f32 {
    a.distance(b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use hicorr_core::poi::grid_poi_2d;

    /// Synthesise a displacement field and check the fitted strain.
    fn field(exx: f32, eyy: f32, exy: f32, n: usize, step: f32) -> Vec<Poi2D> {
        let mut pois = grid_poi_2d(
            0.0,
            (n - 1) as f32 * step,
            step,
            0.0,
            (n - 1) as f32 * step,
            step,
        );
        for p in pois.iter_mut() {
            let (x, y) = (p.x(), p.y());
            // Cauchy strain from the linear field:
            //   u = exx*x + exy*y,  v = exy*x + eyy*y
            p.deformation.u = exx * x + exy * y;
            p.deformation.v = exy * x + eyy * y;
            p.result.zncc = 0.99;
        }
        pois
    }

    #[test]
    fn recovers_a_constant_strain_field() {
        let mut pois = field(0.002, -0.001, 0.0005, 21, 10.0);
        let mut strain = Strain::new(30.0, 7);
        strain.prepare_2d(&pois);
        strain.compute_2d(&mut pois);

        // Interior POIs must reproduce the field exactly (the fit is exact).
        for p in pois.iter() {
            if p.x() < 20.0 || p.x() > 180.0 || p.y() < 20.0 || p.y() > 180.0 {
                continue;
            }
            assert!(
                (p.strain.exx - 0.002).abs() < 1e-5,
                "exx = {}",
                p.strain.exx
            );
            assert!(
                (p.strain.eyy + 0.001).abs() < 1e-5,
                "eyy = {}",
                p.strain.eyy
            );
            assert!(
                (p.strain.exy - 0.0005).abs() < 1e-5,
                "exy = {}",
                p.strain.exy
            );
        }
    }

    #[test]
    fn green_strain_adds_the_quadratic_terms() {
        let mut pois = field(0.01, 0.02, 0.0, 21, 10.0);
        let mut strain = Strain::new(30.0, 7);
        strain.set_approximation(StrainApproximation::Green);
        strain.prepare_2d(&pois);
        strain.compute_2d(&mut pois);

        let p = pois
            .iter()
            .find(|p| p.x() == 100.0 && p.y() == 100.0)
            .unwrap();
        // exx = ux + (ux^2 + vx^2)/2 = 0.01 + (1e-4 + 0)/2
        assert!(
            (p.strain.exx - 0.01005).abs() < 1e-6,
            "exx = {}",
            p.strain.exx
        );
        // eyy = vy + (uy^2 + vy^2)/2 = 0.02 + (0 + 4e-4)/2
        assert!(
            (p.strain.eyy - 0.0202).abs() < 1e-6,
            "eyy = {}",
            p.strain.eyy
        );
    }

    #[test]
    fn low_zncc_pois_are_skipped() {
        let mut pois = field(0.001, 0.001, 0.0, 11, 10.0);
        for p in pois.iter_mut() {
            p.result.zncc = 0.5; // below the default 0.9 threshold
        }
        let mut strain = Strain::new(30.0, 7);
        strain.prepare_2d(&pois);
        strain.compute_2d(&mut pois);
        for p in &pois {
            assert_eq!(p.strain.exx, 0.0);
        }
    }

    #[test]
    fn too_few_neighbors_leaves_strain_untouched() {
        // Two POIs only: the k-NN fallback cannot reach neighbor_min.
        let mut pois = field(0.001, 0.001, 0.0, 2, 10.0);
        let mut strain = Strain::new(5.0, 7);
        strain.prepare_2d(&pois);
        strain.compute_2d(&mut pois);
        for p in &pois {
            assert_eq!(p.strain.exx, 0.0);
        }
    }

    /// A perfectly planar tilted surface must fit at every point.
    ///
    /// This is the regression test for the three-coordinate fit. A plane is a
    /// two-dimensional manifold, so a `[1, dx, dy, dz]` design is rank
    /// deficient on it; the old code only appeared to work because real point
    /// clouds carry a little roughness, and the test that covered it added some
    /// on purpose. The tangent-plane parameterisation has no such requirement,
    /// so the roughness is gone and the surface is exactly planar.
    #[test]
    fn a_perfectly_planar_tilted_surface_is_fitted() {
        let theta = 30.0f32.to_radians();
        let (st, ct) = theta.sin_cos();

        let mut pois = Vec::new();
        for j in 0..15 {
            for i in 0..15 {
                let (s, t) = (i as f32 * 2.0, j as f32 * 2.0);
                // s runs along (cos θ, 0, sin θ), t along y. No roughness.
                let (x, y, z) = (s * ct, t, s * st);
                let mut p = StereoPoi::new(x, y);
                p.ref_coor = Point3D::new(x, y, z);
                p.result.r1r2_zncc = 0.99;
                p.result.r1t1_zncc = 0.99;
                p.result.r1t2_zncc = 0.99;
                pois.push(p);
            }
        }
        let mut strain = Strain::new(20.0, 7);
        strain.prepare_2ds(&pois);
        let fitted = strain.compute_2ds(&mut pois);
        assert_eq!(
            fitted,
            pois.len(),
            "a planar surface must fit at every point"
        );

        let p = &pois[7 * 15 + 7];
        assert!(p.strain_quality.is_fitted());
        assert!(
            p.strain_quality.inflation < 20.0,
            "inflation {} on a well-spread neighbourhood",
            p.strain_quality.inflation
        );
        assert!(p.strain.exx.abs() < 1e-5, "exx = {}", p.strain.exx);
        assert!(p.strain.eyy.abs() < 1e-5, "eyy = {}", p.strain.eyy);
    }

    /// A rigid motion along the surface normal is not a strain.
    ///
    /// The global frame would read `k * sin θ` of `exx` here, because the
    /// motion has an x component. The surface frame is what makes it zero.
    #[test]
    fn a_tilted_surface_does_not_report_its_normal_motion_as_strain() {
        let theta = 30.0f32.to_radians();
        let (st, ct) = theta.sin_cos();
        let normal = [-st, 0.0, ct];
        let k = 0.01f32;

        let mut pois = Vec::new();
        for j in 0..15 {
            for i in 0..15 {
                let (s, t) = (i as f32 * 2.0, j as f32 * 2.0);
                let (x, y, z) = (s * ct, t, s * st);
                let mut p = StereoPoi::new(x, y);
                p.ref_coor = Point3D::new(x, y, z);
                // u = k * x * normal, entirely along the surface's normal.
                p.deformation.u = k * x * normal[0];
                p.deformation.v = 0.0;
                p.deformation.w = k * x * normal[2];
                p.result.r1r2_zncc = 0.99;
                p.result.r1t1_zncc = 0.99;
                p.result.r1t2_zncc = 0.99;
                pois.push(p);
            }
        }
        let mut strain = Strain::new(20.0, 7);
        strain.prepare_2ds(&pois);
        let fitted = strain.compute_2ds(&mut pois);
        assert!(fitted > 100, "only {fitted} points were fitted");

        let p = &pois[7 * 15 + 7];
        assert!(
            p.strain.exx.abs() < 2e-4,
            "in-plane exx = {} (the global frame would report {})",
            p.strain.exx,
            k * normal[0]
        );
        assert!(
            p.strain.eyy.abs() < 2e-4,
            "in-plane eyy = {}",
            p.strain.eyy
        );
    }

    /// A known in-plane strain on a tilted surface comes back as itself.
    ///
    /// The three-coordinate fit used to mix the unobservable normal gradient
    /// into this number; the tolerance here is a fortieth of the strain being
    /// measured, which no noise-amplified component can meet.
    #[test]
    fn a_tilted_surface_recovers_its_in_plane_strain() {
        let theta = 30.0f32.to_radians();
        let (st, ct) = theta.sin_cos();
        let eps = 1.0e-3f32;

        let mut pois = Vec::new();
        for j in 0..15 {
            for i in 0..15 {
                let (s, t) = (i as f32 * 2.0, j as f32 * 2.0);
                let (x, y, z) = (s * ct, t, s * st);
                let mut p = StereoPoi::new(x, y);
                p.ref_coor = Point3D::new(x, y, z);
                // u = eps * s * t1, with t1 = (cos θ, 0, sin θ) and s = p . t1.
                p.deformation.u = eps * s * ct;
                p.deformation.v = 0.0;
                p.deformation.w = eps * s * st;
                p.result.r1r2_zncc = 0.99;
                p.result.r1t1_zncc = 0.99;
                p.result.r1t2_zncc = 0.99;
                pois.push(p);
            }
        }
        let mut strain = Strain::new(20.0, 7);
        strain.prepare_2ds(&pois);
        strain.compute_2ds(&mut pois);

        let p = &pois[7 * 15 + 7];
        assert!((p.strain.exx - eps).abs() < 2.5e-5, "exx = {}", p.strain.exx);
        assert!(p.strain.eyy.abs() < 2.5e-5, "eyy = {}", p.strain.eyy);
        assert!(p.strain.exy.abs() < 2.5e-5, "exy = {}", p.strain.exy);
        // Not observable from one surface view, and reported as such rather
        // than as triangulation noise.
        assert_eq!(p.strain.ezz, 0.0);
        assert_eq!(p.strain.eyz, 0.0);
    }

    /// The shape-function gradient is the applied gradient, exactly.
    ///
    /// No neighbourhood and no fit: `exx` is `du/dx`, so on a field whose shape
    /// function is exactly first-order there is nothing to approximate and the
    /// answer is the input.
    /// The reported sigma is the actual scatter of the estimate.
    ///
    /// This is the test that decides whether the error bars mean anything: run
    /// the same fit on many noisy realisations of the same field and compare the
    /// spread of the answers against the sigma the fit predicted from its own
    /// residual. A formula that is off by a factor of two is worse than none,
    /// because it will be quoted.
    #[test]
    fn the_predicted_sigma_matches_the_observed_scatter() {
        let spacing = 4.0f32;
        let radius = 20.0f32;
        let true_gradient = 1e-3f32;
        let noise = 5e-3f32;
        let trials = 64;

        let mut observed: Vec<f32> = Vec::new();
        let mut predicted: Vec<f32> = Vec::new();
        let mut seed = 0x1234_5678u32;
        let mut uniform = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed as f32 / u32::MAX as f32) - 0.5
        };

        for _ in 0..trials {
            let mut pois = Vec::new();
            for j in 0..11 {
                for i in 0..11 {
                    let x = i as f32 * spacing;
                    let y = j as f32 * spacing;
                    let mut p = Poi2D::new(x, y);
                    p.deformation.u = true_gradient * x + noise * uniform();
                    p.deformation.v = noise * uniform();
                    p.result.zncc = 0.99;
                    pois.push(p);
                }
            }
            let mut strain = Strain::new(radius, 7);
            strain.prepare_2d(&pois);
            strain.compute_2d(&mut pois);
            let p = &pois[5 * 11 + 5];
            observed.push(p.strain.exx);
            predicted.push(p.strain_quality.sigma[0]);
        }

        let mean = observed.iter().sum::<f32>() / trials as f32;
        let sd = (observed.iter().map(|v| (v - mean).powi(2)).sum::<f32>()
            / (trials - 1) as f32)
            .sqrt();
        let sigma = predicted.iter().sum::<f32>() / trials as f32;
        // A factor of two either way: the residual is itself estimated from 80
        // neighbours, and 64 trials give a standard error of about 9% on the
        // observed spread. Anything outside that band is a wrong formula, not
        // sampling noise.
        assert!(
            (sd / sigma) > 0.5 && (sd / sigma) < 2.0,
            "predicted sigma {sigma:.3e} vs observed spread {sd:.3e} (ratio {:.2})",
            sd / sigma
        );
    }

    /// More neighbours, less uncertainty -- and as the *square* of the radius.
    ///
    /// The slope's variance is `sigma^2 / (n * Var(x))`, and on a disc both `n`
    /// and `Var(x)` grow with the square of the radius, so the standard error
    /// falls as `1/r^2`: doubling the neighbourhood quarters it. A sigma that
    /// falls more slowly is not coming from the fit; one that falls faster is
    /// counting the same pixels twice.
    #[test]
    fn sigma_falls_with_the_neighbourhood() {
        // One field, generated once, so every radius sees the same data and the
        // only variable is the neighbourhood. A pattern that depended on the
        // radius would change the residual too, and then the test would be
        // measuring two things at once.
        let mut seed = 0x9e37_79b9u32;
        let mut uniform = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed as f32 / u32::MAX as f32) - 0.5
        };
        let field: Vec<Poi2D> = (0..40)
            .flat_map(|j| {
                (0..40).map(move |i| {
                    let mut p = Poi2D::new(i as f32 * 2.0, j as f32 * 2.0);
                    p.deformation.u = 1e-3 * p.x();
                    p.deformation.v = 0.0;
                    p.result.zncc = 0.99;
                    p
                })
            })
            .map(|mut p| {
                // The noise is added after the closure so the closure can stay
                // `move`-free and the generator stay in one place.
                p.deformation.u += 4e-3 * uniform();
                p.deformation.v += 4e-3 * uniform();
                p
            })
            .collect();

        let mut sigmas = Vec::new();
        for radius in [12.0f32, 24.0, 48.0] {
            let mut pois = field.clone();
            let mut strain = Strain::new(radius, 7);
            strain.prepare_2d(&pois);
            strain.compute_2d(&mut pois);
            sigmas.push(pois[20 * 40 + 20].strain_quality.sigma[0]);
        }
        assert!(
            sigmas[0] > sigmas[1] && sigmas[1] > sigmas[2],
            "sigma did not fall: {sigmas:?}"
        );
        // Doubling the radius should quarter it, to within the neighbourhood
        // being a disc clipped by a finite grid.
        let ratio = sigmas[0] / sigmas[1];
        assert!(
            (3.0..5.0).contains(&ratio),
            "sigma fell by {ratio:.2}x when the neighbourhood doubled: {sigmas:?}"
        );
    }

    /// A shape-function gradient has no residual, so it either gets a noise
    /// level from the caller or reports that it has none.
    #[test]
    fn shape_gradient_sigma_needs_a_declared_noise_level() {
        let mut pois = vec![Poi2D::new(0.0, 0.0)];
        pois[0].deformation.ux = 1e-3;
        pois[0].result.zncc = 0.99;

        let strain = Strain::new(40.0, 7);
        strain.compute_shape_gradient_2d(&mut pois);
        assert!(
            pois[0].strain_quality.sigma[0].is_nan(),
            "an undeclared noise level must not produce a number"
        );

        let mut strain = Strain::new(40.0, 7);
        strain.set_sigma_u(0.01);
        strain.set_subset_radius(16.0);
        strain.compute_shape_gradient_2d(&mut pois);
        let s = pois[0].strain_quality.sigma[0];
        // sigma_u * sqrt(12) / (2r * sqrt(n)) with n = 33^2, r = 16.
        let want = 0.01 * 12.0f32.sqrt() / (32.0 * 33.0);
        assert!(
            (s - want).abs() < 1e-9,
            "sigma {s:.3e}, formula says {want:.3e}"
        );
    }

    #[test]
    fn shape_gradient_strain_is_the_gradient_it_was_given() {
        let (ux, uy, vx, vy) = (1.5e-3f32, 2.5e-4, -7.0e-4, -3.0e-3);
        let mut pois = Vec::new();
        for j in 0..4 {
            for i in 0..4 {
                let mut p = Poi2D::new(i as f32 * 8.0, j as f32 * 8.0);
                p.deformation.ux = ux;
                p.deformation.uy = uy;
                p.deformation.vx = vx;
                p.deformation.vy = vy;
                p.result.zncc = 0.99;
                pois.push(p);
            }
        }

        let strain = Strain::new(40.0, 7);
        let fitted = strain.compute_shape_gradient_2d(&mut pois);
        assert_eq!(fitted, pois.len());

        for p in &pois {
            assert!((p.strain.exx - ux).abs() < 1e-7);
            assert!((p.strain.eyy - vy).abs() < 1e-7);
            assert!((p.strain.exy - 0.5 * (uy + vx)).abs() < 1e-7);
            // A shape-function gradient is one observation, not a fit; saying
            // so keeps it distinguishable from a failed fit.
            assert!(p.strain_quality.is_fitted());
            assert_eq!(p.strain_quality.neighbours, 1);
        }
    }

    /// A POI the correlation rejected carries no strain, in either mode.
    #[test]
    fn shape_gradient_skips_rejected_pois() {
        let mut pois = vec![Poi2D::new(0.0, 0.0), Poi2D::new(8.0, 0.0)];
        pois[0].deformation.ux = 1e-3;
        pois[0].result.zncc = 0.99;
        // The second one carries the out-of-bounds sentinel.
        pois[1].result.zncc = hicorr_core::poi::ZNCC_OUT_OF_BOUNDS;
        pois[1].deformation.ux = 1e-3;

        let strain = Strain::new(40.0, 7);
        assert_eq!(strain.compute_shape_gradient_2d(&mut pois), 1);
        assert_eq!(pois[1].strain.exx, 0.0);
        assert!(!pois[1].strain_quality.is_fitted());
    }

    #[test]
    fn three_dimensional_field_is_recovered() {
        let mut pois = Vec::new();
        for k in 0..9 {
            for j in 0..9 {
                for i in 0..9 {
                    let (x, y, z) = (i as f32 * 10.0, j as f32 * 10.0, k as f32 * 10.0);
                    let mut p = Poi3D::new(x, y, z);
                    // exx = 0.003, eyy = -0.002, ezz = 0.001, others zero
                    p.deformation.u = 0.003 * x;
                    p.deformation.v = -0.002 * y;
                    p.deformation.w = 0.001 * z;
                    p.result.zncc = 0.99;
                    pois.push(p);
                }
            }
        }
        let mut strain = Strain::new(25.0, 7);
        strain.prepare_3d(&pois);
        strain.compute_3d(&mut pois);

        let p = pois
            .iter()
            .find(|p| p.location.x == 40.0 && p.location.y == 40.0 && p.location.z == 40.0)
            .unwrap();
        assert!(
            (p.strain.exx - 0.003).abs() < 1e-5,
            "exx = {}",
            p.strain.exx
        );
        assert!(
            (p.strain.eyy + 0.002).abs() < 1e-5,
            "eyy = {}",
            p.strain.eyy
        );
        assert!(
            (p.strain.ezz - 0.001).abs() < 1e-5,
            "ezz = {}",
            p.strain.ezz
        );
        assert!(p.strain.exy.abs() < 1e-6);
        assert!(p.strain.eyz.abs() < 1e-6);
        assert!(p.strain.ezx.abs() < 1e-6);
    }

    #[test]
    fn radius_search_and_knn_fallback_agree_on_a_dense_grid() {
        // With a radius comfortably larger than the grid step the two paths see
        // the same points, so the strain must be identical either way.
        let mut pois = field(0.001, 0.001, 0.0005, 21, 5.0);
        let mut a = pois.clone();
        let mut wide = Strain::new(40.0, 7);
        wide.prepare_2d(&a);
        wide.compute_2d(&mut a);

        let mut narrow = Strain::new(6.5, 7); // only ~4 neighbours within radius
        narrow.prepare_2d(&pois);
        narrow.compute_2d(&mut pois);

        // Both must recover the linear field; the exact neighbour set differs.
        let pa = a.iter().find(|p| p.x() == 50.0 && p.y() == 50.0).unwrap();
        let pb = pois
            .iter()
            .find(|p| p.x() == 50.0 && p.y() == 50.0)
            .unwrap();
        assert!((pa.strain.exx - 0.001).abs() < 1e-5);
        assert!((pb.strain.exx - 0.001).abs() < 1e-5);
    }
}
