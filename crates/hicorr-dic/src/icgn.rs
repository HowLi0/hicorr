//! Inverse-compositional Gauss-Newton (IC-GN) correlation.
//!
//! * [`Icgn2D1`] -- 1st-order 2D shape function (Jiang et al., *Opt. Lasers
//!   Eng.* **65**:93-102, 2015).
//! * [`Icgn2D2`] -- 2nd-order 2D shape function (Gao et al., *Opt. Lasers Eng.*
//!   **65**:73-80, 2015).
//! * [`Icgn3D1`] -- 1st-order 3D shape function for DVC (Yang et al.,
//!   *Opt. Lasers Eng.* **136**:106323, 2021).
//!
//! # How the inner loop is organised
//!
//! For every POI the reference subset is read once, zero-mean normalised, and
//! turned into a *steepest-descent image* of six planes:
//!
//! ```text
//! sd = [ gx, gx*xl, gx*yl, gy, gy*xl, gy*yl ]
//! ```
//!
//! Because the shape function is inverted (the reference subset never changes
//! during the iteration) the Hessian `sd^T sd` and its inverse are also
//! computed exactly once per POI.  Each iteration then only has to
//!
//! 1. resample the warped target subset -- one batched call into the
//!    interpolator, which is where the real time goes;
//! 2. form the error image;
//! 3. project it onto the six steepest-descent planes.
//!
//! Steps 2 and 3 are plain contiguous vector reductions, so they map directly
//! onto the AVX2 kernels in `hicorr_core::simd`.

use crate::config::{
    check_pair_2d, check_pair_3d, subset_centre, subset_centre_3d, Dic2D, Dic3DConfig, Dvc3D,
    SubsetSizing,
};
use crate::sd;
use hicorr_core::deformation::{AffineWarp2D, QuadraticWarp2D, AffineWarp3D};
use hicorr_core::error::Result;
use hicorr_core::gradient::{Gradient2D, Gradient3D};
use hicorr_core::image::{Image2D, Image3D};
use hicorr_core::interp::{
    AffineGrid, Bspline2D, Interpolation2D, Interpolation3D, TricubicBspline,
};
use hicorr_core::linalg;
use hicorr_core::poi::{Poi2D, Poi3D, ZNCC_NAN, ZNCC_NOT_CONVERGED, ZNCC_OUT_OF_BOUNDS};
use hicorr_core::point::{Point2D, Point3D};
use hicorr_core::simd;
use hicorr_core::subset::{root_weights, weight_sum, SubsetShape};
use std::sync::Arc;

/// Fill a subset that a *quadratic* warp traces, eight samples at a time.
///
/// The first-order solvers resample through
/// [`Interpolation2D::sample_affine_grid`], which exploits the fact that an
/// affine warp traces a lattice. A quadratic warp does not, so the
/// second-order solvers used to call [`Interpolation2D::sample`] once per pixel
/// -- sixteen scalar loads and two basis evaluations each, with no
/// vectorisation anywhere. [`Interpolation2D::sample_batch8`] takes eight of
/// those locations at once; the stencil vectorises because the four taps of one
/// stencil row are four adjacent coefficients.
///
/// Returns `false` when any location is outside the interpolatable region, in
/// which case the subset holds the interpolator's sentinel and the caller must
/// reject the POI.
pub(crate) fn sample_quadratic_subset(
    interp: &dyn Interpolation2D,
    warp: &QuadraticWarp2D,
    xl: &[f32],
    yl: &[f32],
    anchor: Point2D,
    nx: usize,
    ny: usize,
    out: &mut [f32],
) -> bool {
    let mut ok = true;
    for r in 0..ny {
        let base = r * nx;
        let mut c = 0usize;
        while c < nx {
            let lanes = (nx - c).min(8);
            let mut xs = [0.0f32; 8];
            let mut ys = [0.0f32; 8];
            let mut vs = [0.0f32; 8];
            for l in 0..lanes {
                let w = warp.warp_point(xl[c + l], yl[r]);
                xs[l] = anchor.x + w.x;
                ys[l] = anchor.y + w.y;
            }
            // Unused lanes repeat the last coordinate: the sampler is
            // branch-free and their results are dropped, and repeating a
            // *valid* coordinate keeps the whole-batch bounds test honest.
            for l in lanes..8 {
                xs[l] = xs[lanes - 1];
                ys[l] = ys[lanes - 1];
            }
            if !interp.sample_batch8(&xs, &ys, &mut vs) {
                ok = false;
            }
            out[base + c..base + c + lanes].copy_from_slice(&vs[..lanes]);
            c += lanes;
        }
    }
    ok
}

// ---------------------------------------------------------------------------
// 1st-order 2D
// ---------------------------------------------------------------------------

/// The iteration-invariant half of an IC-GN run for one POI.
///
/// Inverse-compositional IC-GN computes the reference subset, its norm, the six
/// steepest-descent planes and the inverse Hessian **once**, then reuses them
/// for every iteration. That is what makes it cheaper than the forward
/// formulation, and it is also what makes it a natural fit for a device: this
/// structure is uploaded once and never touched again, so an iteration costs one
/// resample and a handful of reductions rather than a full setup.
///
/// Produced by [`Icgn2D1::prepare_batch`], which runs the same setup code as the
/// per-POI loop -- deliberately, so that the two cannot start from different
/// states.
#[derive(Debug, Clone)]
pub struct Icgn2D1Prepared {
    /// Subset dimensions, `2*rx + 1` by `2*ry + 1`.
    pub nx: usize,
    /// Subset height.
    pub ny: usize,
    /// The initial warp matrix, row-major 3x3.
    pub warp: [f32; 9],
    /// The reference subset, already zero-meaned.
    pub ref_subset: Vec<f32>,
    /// L2 norm of the zero-meaned reference subset.
    pub ref_norm: f32,
    /// Six steepest-descent planes, each `nx * ny`, row-major.
    pub sd: Vec<f32>,
    /// The inverse Hessian, row-major 6x6.
    pub inv_hessian: [f32; 36],
    /// `[u, v]` at the start of the run, reported back as `u0` and `v0`.
    pub initial_uv: [f32; 2],
    /// The subset centre, in reference-image coordinates.
    ///
    /// Carried so that a device driver can rebuild the affine lattice from the
    /// warp matrix without a host round trip per iteration -- the lattice's
    /// origin depends on the centre, and the centre never changes.
    pub center: [f32; 2],
}

/// Outcome of [`Icgn2D1::setup`].
enum Setup {
    /// The initial warp matrix, plus the reference subset's L2 norm.
    Ready([f32; 9], f32),
    /// The POI cannot be iterated. The payload is the sentinel to record.
    Failed(f32),
}

/// Scratch space for one worker thread of [`Icgn2D1`].
#[derive(Debug, Clone)]
pub struct Icgn2D1Workspace {
    nx: usize,
    ny: usize,
    ref_subset: Vec<f32>,
    tar_subset: Vec<f32>,
    error: Vec<f32>,
    /// Six steepest-descent planes, each `nx * ny`.
    sd: [Vec<f32>; 6],
    hessian: [f32; 36],
    inv_hessian: [f32; 36],
    /// Local x offsets `-rx ..= rx`.
    xl: Vec<f32>,
    /// Local y offsets `-ry ..= ry`.
    yl: Vec<f32>,
    /// The shape the weights below were built for.
    shape: SubsetShape,
    /// `sqrt(w)` per pixel, or empty for a uniform subset.
    ///
    /// Empty is the common case and the fast one: every reduction then takes
    /// the vectorised unweighted path, which is what keeps `Rect` bit-identical
    /// to what it was before weights existed.
    root_w: Vec<f32>,
    /// `sum w`, the denominator of a weighted mean.
    wsum: f32,
}

impl Default for Icgn2D1Workspace {
    fn default() -> Self {
        Icgn2D1Workspace {
            nx: 0,
            ny: 0,
            ref_subset: Vec::new(),
            tar_subset: Vec::new(),
            error: Vec::new(),
            sd: Default::default(),
            hessian: [0.0; 36],
            inv_hessian: [0.0; 36],
            xl: Vec::new(),
            yl: Vec::new(),
            shape: SubsetShape::Rect,
            root_w: Vec::new(),
            wsum: 0.0,
        }
    }
}

impl Icgn2D1Workspace {
    fn ensure(&mut self, nx: usize, ny: usize) {
        if self.nx == nx && self.ny == ny {
            return;
        }
        self.nx = nx;
        self.ny = ny;
        let n = nx * ny;
        self.ref_subset.resize(n, 0.0);
        self.tar_subset.resize(n, 0.0);
        self.error.resize(n, 0.0);
        for plane in self.sd.iter_mut() {
            plane.resize(n, 0.0);
        }
        sd::fill_offsets(nx, ny, &mut self.xl, &mut self.yl);
    }

    /// Build the weight plane for `shape`, if the current one is not already it.
    ///
    /// Keyed on the shape *and* the dimensions, because a per-POI subset radius
    /// gives a different disc for every POI and a stale plane would be a weight
    /// for the wrong patch.
    fn ensure_shape(&mut self, shape: SubsetShape, rx: i32, ry: i32) {
        if self.shape == shape && self.root_w.len() == self.nx * self.ny {
            return;
        }
        self.shape = shape;
        match root_weights(shape, rx, ry) {
            Some(w) => {
                self.wsum = weight_sum(&w);
                self.root_w = w;
            }
            None => {
                self.root_w = Vec::new();
                self.wsum = 0.0;
            }
        }
    }
}

/// Weighted zero-mean, returning the weighted L2 norm, with `sqrt(w)` folded
/// into the values.
///
/// After this call `a[i] == sqrt(w_i) * (a_i - mean_w)`, so every downstream
/// *unweighted* dot product or sum of squares is the weighted one. That is the
/// whole trick: the weighted correlator is the unweighted correlator over
/// rescaled vectors, and there is no second set of reductions to keep in step.
///
/// The mean is accumulated in `f64` because a weighted mean subtracts two
/// nearly equal numbers of order `1e5` (8-bit intensities) to produce a
/// displacement-scale difference.
fn weighted_zero_mean(a: &mut [f32], root_w: &[f32], wsum: f32) -> f32 {
    if !(wsum > 0.0) {
        return 0.0;
    }
    let mut acc = 0.0f64;
    for (v, r) in a.iter().zip(root_w) {
        acc += ((*r as f64) * (*r as f64)) * (*v as f64);
    }
    let mean = (acc / wsum as f64) as f32;
    let mut ss = 0.0f64;
    for (v, r) in a.iter_mut().zip(root_w) {
        let s = (*v - mean) * *r;
        *v = s;
        ss += (s as f64) * (s as f64);
    }
    ss.sqrt() as f32
}

/// 1st-order IC-GN for 2D DIC.
pub struct Icgn2D1 {
    ref_img: Arc<Image2D>,
    tar_img: Arc<Image2D>,
    /// Shared, because a batch correlates many targets against one reference and
    /// the map is 4 bytes per pixel: cloning it would cost more than recomputing.
    ref_grad: Arc<Gradient2D>,
    tar_interp: Box<dyn Interpolation2D>,
    sizing: SubsetSizing,
    conv_criterion: f32,
    stop_condition: i32,
    speckle_radius: f32,
    /// How the subset's pixels are weighted. See [`SubsetShape`].
    shape: SubsetShape,
    ready: bool,
}

/// Fluent constructor for [`Icgn2D1`].
pub struct Icgn2D1Builder {
    ref_img: Option<Arc<Image2D>>,
    tar_img: Option<Arc<Image2D>>,
    sizing: SubsetSizing,
    conv_criterion: f32,
    stop_condition: i32,
    interp: Option<Box<dyn Interpolation2D>>,
    shape: SubsetShape,
}

impl Icgn2D1Builder {
    /// Reference and target images.
    pub fn images(mut self, ref_img: Arc<Image2D>, tar_img: Arc<Image2D>) -> Self {
        self.ref_img = Some(ref_img);
        self.tar_img = Some(tar_img);
        self
    }

    /// Fixed subset radii.
    pub fn subset(mut self, rx: i32, ry: i32) -> Self {
        self.sizing = SubsetSizing::Fixed { rx, ry };
        self
    }

    /// Convergence criterion (norm of the deformation increment) and the
    /// maximum number of iterations.
    pub fn iteration(mut self, convergence: f32, max_iterations: i32) -> Self {
        self.conv_criterion = convergence;
        self.stop_condition = max_iterations;
        self
    }

    /// Use a custom interpolator for the target image.
    pub fn interpolation(mut self, interp: Box<dyn Interpolation2D>) -> Self {
        self.interp = Some(interp);
        self
    }

    /// Weight the subset's pixels by a disc instead of a square.
    ///
    /// See [`SubsetShape`] for what the corners cost. The default is `Rect`.
    pub fn shape(mut self, shape: SubsetShape) -> Self {
        self.shape = shape;
        self
    }

    /// Finish construction.
    pub fn build(self) -> Result<Icgn2D1> {
        let ref_img = self
            .ref_img
            .ok_or(hicorr_core::error::CorrError::MissingReference)?;
        let tar_img = self
            .tar_img
            .ok_or(hicorr_core::error::CorrError::MissingTarget)?;
        check_pair_2d(&ref_img, &tar_img)?;
        let tar_interp = self
            .interp
            .unwrap_or_else(|| Box::new(Bspline2D::new(tar_img.clone())));
        Ok(Icgn2D1 {
            ref_img,
            tar_img,
            ref_grad: Arc::new(Gradient2D::default()),
            tar_interp,
            sizing: self.sizing,
            conv_criterion: self.conv_criterion,
            stop_condition: self.stop_condition,
            speckle_radius: 4.0,
            shape: self.shape,
            ready: false,
        })
    }
}

impl Icgn2D1 {
    /// Start building an instance.
    pub fn builder() -> Icgn2D1Builder {
        Icgn2D1Builder {
            ref_img: None,
            tar_img: None,
            sizing: SubsetSizing::Fixed { rx: 16, ry: 16 },
            conv_criterion: hicorr_core::defaults::ICGN_CONVERGENCE,
            stop_condition: hicorr_core::defaults::ICGN_MAX_ITERATIONS,
            interp: None,
            shape: SubsetShape::default(),
        }
    }

    /// Construct with a fixed subset and the default B-spline interpolator.
    pub fn new(
        ref_img: Arc<Image2D>,
        tar_img: Arc<Image2D>,
        rx: i32,
        ry: i32,
        conv_criterion: f32,
        stop_condition: i32,
    ) -> Result<Self> {
        Icgn2D1::builder()
            .images(ref_img, tar_img)
            .subset(rx, ry)
            .iteration(conv_criterion, stop_condition)
            .build()
    }

    /// Replace the target-image interpolator (rebuilds nothing until
    /// [`Icgn2D1::prepare`] is called again).
    pub fn set_interpolation(&mut self, interp: Box<dyn Interpolation2D>) {
        self.tar_interp = interp;
        self.ready = false;
    }

    /// Update the convergence criterion and iteration limit.
    pub fn set_iteration(&mut self, convergence: f32, max_iterations: i32) {
        self.conv_criterion = convergence;
        self.stop_condition = max_iterations;
    }

    /// Choose how the subset radius is picked per POI.
    pub fn set_sizing(&mut self, sizing: SubsetSizing) {
        self.sizing = sizing;
    }

    /// Speckle radius used by [`SubsetSizing::Auto`].
    /// Weight the subset by a disc rather than a square.
    ///
    /// Takes effect on the next [`Icgn2D1::prepare`]; the reference subset and
    /// its Hessian depend on the weights, so changing them mid-run would leave
    /// a prepared state that does not match the configuration.
    pub fn set_shape(&mut self, shape: SubsetShape) {
        self.shape = shape;
        self.ready = false;
    }

    pub fn set_speckle_radius(&mut self, r: f32) {
        self.speckle_radius = r;
    }

    /// Compute the reference gradient map and the target interpolation table.
    pub fn prepare(&mut self) -> Result<()> {
        self.prepare_with(None)
    }

    /// Prepare, taking the reference gradient from the caller when it has one.
    ///
    /// `None` computes it, which is what a one-off call wants. `Some` is the
    /// batch case: the reference does not change between frames, and the map is
    /// 4 bytes per pixel, so handing it in is the difference between paying for
    /// it once and paying for it every frame.
    pub fn prepare_with(&mut self, gradient: Option<Arc<Gradient2D>>) -> Result<()> {
        match gradient {
            Some(g) => self.ref_grad = g,
            None => self.prepare_ref(),
        }
        self.prepare_tar();
        self.ready = true;
        Ok(())
    }

    /// Reference-image gradients only.
    pub fn prepare_ref(&mut self) {
        self.ref_grad = Arc::new(Gradient2D::compute(&self.ref_img));
    }

    /// Take a reference gradient map computed elsewhere.
    ///
    /// A batch correlates every frame against the same reference, and the
    /// gradient of that reference does not change between frames. Computing it
    /// once and handing it in saves 5.2 ms of a 62 ms frame on a 2448 x 2048
    /// image -- which is 8 %, for one pointer.
    pub fn set_reference_gradient(&mut self, gradient: Arc<Gradient2D>) {
        self.ref_grad = gradient;
    }

    /// Target-image interpolation table only.
    pub fn prepare_tar(&mut self) {
        self.tar_interp.prepare();
    }

    /// Access the reference gradient map.
    pub fn reference_gradient(&self) -> &Gradient2D {
        &self.ref_grad
    }

    /// Access the target interpolator.
    pub fn interpolation(&self) -> &dyn Interpolation2D {
        self.tar_interp.as_ref()
    }

    /// The target image.
    pub fn target_image(&self) -> &Arc<Image2D> {
        &self.tar_img
    }

    /// The reference image.
    pub fn reference_image(&self) -> &Arc<Image2D> {
        &self.ref_img
    }

    /// Correlate a POI whose warped subset centre is displaced by `center_offset`.
    ///
    /// This is the "subset centre offset" variant of Zhou et al. (2014) used by
    /// self-adaptive subset and reliability-guided schemes.
    pub fn compute_offset(
        &self,
        poi: &mut Poi2D,
        center_offset: Point2D,
        ws: &mut Icgn2D1Workspace,
    ) {
        let saved = poi.location;
        poi.location.x += center_offset.x;
        poi.location.y += center_offset.y;
        self.compute(poi, ws);
        poi.location = saved;
    }

    /// The iteration-invariant setup for one POI.
    ///
    /// Fills `ws` with the zero-meaned reference subset, its norm, the six
    /// steepest-descent planes and the inverse Hessian, and returns the initial
    /// warp. A [`Setup::Failed`] means the POI is finished and must not be
    /// iterated; the sentinel says why.
    ///
    /// Shared by [`Icgn2D1::correlate`] and [`Icgn2D1::prepare_batch`]. That
    /// sharing is the point: a batched device path that reimplemented this would
    /// be starting from a subtly different state, and the difference would show
    /// up as a small disagreement in the results rather than as a bug.
    fn setup(
        &self,
        poi: &Poi2D,
        rx: i32,
        ry: i32,
        ws: &mut Icgn2D1Workspace,
        center: Point2D,
    ) -> Setup {
        let nx = (2 * rx + 1) as usize;
        let ny = (2 * ry + 1) as usize;
        ws.ensure(nx, ny);

        let img_w = self.ref_img.dims().0;
        let cx = center.x as i32;
        let cy = center.y as i32;
        let grad_w = self.ref_grad.width;

        // --- reference subset -------------------------------------------------
        let r0 = (center.y - ry as f32) as i32;
        let c0 = (center.x - rx as f32) as i32;
        {
            let src = self.ref_img.as_slice();
            for r in 0..ny {
                let row = (r0 + r as i32) as usize * img_w;
                let dst = &mut ws.ref_subset[r * nx..(r + 1) * nx];
                let s = row + c0 as usize;
                dst.copy_from_slice(&src[s..s + nx]);
            }
        }
        ws.ensure_shape(self.shape, rx, ry);
        let ref_norm = {
            let Icgn2D1Workspace {
                ref_subset,
                root_w,
                wsum,
                ..
            } = ws;
            if root_w.is_empty() {
                simd::zero_mean_in_place(ref_subset)
            } else {
                weighted_zero_mean(ref_subset, root_w, *wsum)
            }
        };
        if ref_norm <= 1e-12 {
            return Setup::Failed(ZNCC_OUT_OF_BOUNDS);
        }

        // --- steepest-descent image + Hessian --------------------------------
        {
            let Icgn2D1Workspace {
                sd: planes,
                xl,
                yl,
                hessian,
                root_w,
                ..
            } = ws;
            sd::sd_2d1(
                &self.ref_grad.gx,
                &self.ref_grad.gy,
                grad_w,
                cx,
                cy,
                rx,
                ry,
                nx,
                ny,
                xl,
                yl,
                planes,
            );
            // Fold `sqrt(w)` into every plane, so the unweighted Hessian
            // reduction below is the weighted one. The corners of a square
            // subset are the pixels where a first-order shape function fits
            // worst, and this is where they stop counting as much as the centre.
            if !root_w.is_empty() {
                for plane in planes.iter_mut() {
                    for (v, r) in plane.iter_mut().zip(root_w.iter()) {
                        *v *= *r;
                    }
                }
            }
            sd::hessian_from_sd(planes, 6, hessian);
        }
        let Some(inv) = linalg::sym6_inverse(&ws.hessian) else {
            return Setup::Failed(ZNCC_NAN);
        };
        ws.inv_hessian = inv;
        Setup::Ready(
            AffineWarp2D::from_params(poi.deformation.first_order()).warp,
            ref_norm,
        )
    }

    /// The core loop, shared by all entry points.
    fn correlate(
        &self,
        poi: &mut Poi2D,
        rx: i32,
        ry: i32,
        ws: &mut Icgn2D1Workspace,
        center: Point2D,
    ) {
        let nx = (2 * rx + 1) as usize;
        let ny = (2 * ry + 1) as usize;

        let (initial_warp, ref_norm) = match self.setup(poi, rx, ry, ws, center) {
            Setup::Ready(w, n) => (w, n),
            Setup::Failed(why) => {
                poi.result.zncc = why;
                return;
            }
        };

        // --- iterate ----------------------------------------------------------
        let p_initial = AffineWarp2D::from_params(poi.deformation.first_order());
        let mut p = p_initial;
        // The target lattice is anchored on the *reference slice's* centre, not
        // on the POI.  See `subset_centre` for what anchoring it on the POI
        // measures instead.
        let anchor = subset_centre(center);
        let rx2 = (rx * rx) as f32;
        let ry2 = (ry * ry) as f32;
        let _ = initial_warp;
        let mut iteration = 0i32;
        let mut dp_norm: f32;
        let mut znssd: f32;
        // For the stagnation test: the previous increment, and how many
        // iterations in a row have failed to halve it.
        let mut previous_dp_norm = f32::INFINITY;
        let mut stagnant = 0u32;

        loop {
            iteration += 1;
            let grid = AffineGrid::from_warp_2d1((anchor.x, anchor.y), &p.warp, nx, ny);
            if !self
                .tar_interp
                .sample_affine_grid(&grid, &mut ws.tar_subset)
            {
                poi.result.zncc = ZNCC_OUT_OF_BOUNDS;
                return;
            }
            let tar_norm = {
                let Icgn2D1Workspace {
                    tar_subset,
                    root_w,
                    wsum,
                    ..
                } = ws;
                if root_w.is_empty() {
                    simd::zero_mean_in_place(tar_subset)
                } else {
                    weighted_zero_mean(tar_subset, root_w, *wsum)
                }
            };
            if tar_norm <= 1e-12 {
                poi.result.zncc = ZNCC_OUT_OF_BOUNDS;
                return;
            }

            let scale = ref_norm / tar_norm;
            simd::scaled_diff(&ws.tar_subset, scale, &ws.ref_subset, &mut ws.error);
            znssd = simd::sum_sq(&ws.error) / (ref_norm * ref_norm);

            let mut numerator = [0.0f32; 6];
            for (i, n) in numerator.iter_mut().enumerate() {
                *n = simd::dot(&ws.sd[i], &ws.error);
            }
            let mut dp = [0.0f32; 6];
            linalg::mat_vec_square(6, &ws.inv_hessian, &numerator, &mut dp);

            let increment = AffineWarp2D::from_params(dp);
            if !p.compose_inverse(&increment) {
                poi.result.zncc = ZNCC_NAN;
                return;
            }

            dp_norm = (dp[0] * dp[0]
                + dp[1] * dp[1] * rx2
                + dp[2] * dp[2] * ry2
                + dp[3] * dp[3]
                + dp[4] * dp[4] * rx2
                + dp[5] * dp[5] * ry2)
                .sqrt();

            if !(iteration < self.stop_condition && dp_norm >= self.conv_criterion) {
                break;
            }
            // Stagnation. A more accurate interpolant leaves a smaller
            // residual, so the increment it can resolve is smaller too: the
            // quintic plateaus at 6e-5 px where the cubic reaches 1e-5, not
            // because it is converging worse but because it is converging to a
            // sharper minimum. An absolute threshold alone would call that a
            // failure and throw the point away.
            //
            // The `dp_norm < 1e-3` guard is what keeps this from rescuing a
            // genuinely diverging point: there the increment is large and
            // growing, and the iteration should run to the cap and be flagged.
            if dp_norm < 1e-3 {
                if dp_norm > 0.5 * previous_dp_norm {
                    stagnant += 1;
                    if stagnant >= 3 {
                        break;
                    }
                } else {
                    stagnant = 0;
                }
            }
            previous_dp_norm = dp_norm;
        }

        // --- store ------------------------------------------------------------
        poi.deformation.set_first_order(p.params());
        poi.result.u0 = p_initial.u;
        poi.result.v0 = p_initial.v;
        poi.result.zncc = 0.5 * (2.0 - znssd);
        poi.result.iteration = iteration as f32;
        poi.result.convergence = dp_norm;
        poi.subset_radius = Point2D::new(rx as f32, ry as f32);

        if poi.result.convergence >= self.conv_criterion
            && poi.result.iteration >= self.stop_condition as f32
        {
            poi.result.zncc = ZNCC_NOT_CONVERGED;
        }
        if !poi.result.zncc.is_finite()
            || !poi.deformation.u.is_finite()
            || !poi.deformation.v.is_finite()
        {
            poi.deformation.u = poi.result.u0;
            poi.deformation.v = poi.result.v0;
            poi.result.zncc = ZNCC_NAN;
        }
    }

    /// The admission test for one POI, shared by [`Dic2D::compute`] and
    /// [`Icgn2D1::prepare_batch`].
    ///
    /// Returns the subset radii when the POI may be processed, or `None` after
    /// recording the sentinel that explains the refusal. Factoring it out is
    /// not tidiness: a batched path that admitted POIs the serial one rejects
    /// would produce a table with rows in it that the serial run does not have,
    /// and the difference would look like a numerical discrepancy.
    fn admit(&self, poi: &mut Poi2D) -> Option<(i32, i32)> {
        let (rx, ry) = self.sizing.resolve_2d(poi, self.speckle_radius);
        if rx < 1 || ry < 1 {
            poi.result.zncc = ZNCC_OUT_OF_BOUNDS;
            return None;
        }
        let (img_w, img_h) = self.ref_img.dims();
        let (w, h) = (img_w as f32, img_h as f32);
        let d = &poi.deformation;

        // Identical rejection rules to the original implementation's ICGN2D1::compute().
        if poi.location.y - (ry as f32) < 0.0
            || poi.location.x - (rx as f32) < 0.0
            || poi.location.y + (ry as f32) > h - 1.0
            || poi.location.x + (rx as f32) > w - 1.0
            || d.u.abs() >= w
            || d.v.abs() >= h
            || poi.result.zncc < 0.0
            || !d.u.is_finite()
            || !d.v.is_finite()
        {
            if poi.result.zncc >= 0.0 {
                poi.result.zncc = ZNCC_OUT_OF_BOUNDS;
            }
            return None;
        }
        Some((rx, ry))
    }

    /// Compute the iteration-invariant state for a batch of POIs.
    ///
    /// The returned vector is parallel to `pois`; an entry is `None` when the
    /// POI could not be prepared, and `poi.result.zncc` already holds the
    /// sentinel explaining why.
    ///
    /// This exists so that a batched accelerator can run the *same* setup the
    /// per-POI loop runs, upload the result once, and then iterate without ever
    /// repeating it. Reimplementing the setup on the device would be faster to
    /// write and would put two slightly different definitions of the reference
    /// subset into the same program.
    pub fn prepare_batch(
        &self,
        pois: &mut [Poi2D],
        ws: &mut Icgn2D1Workspace,
    ) -> Vec<Option<Icgn2D1Prepared>> {
        debug_assert!(self.ready, "Icgn2D1::prepare() was not called");
        pois.iter_mut()
            .map(|poi| {
                let (rx, ry) = self.admit(poi)?;
                let center = poi.location;
                let initial = AffineWarp2D::from_params(poi.deformation.first_order());
                match self.setup(poi, rx, ry, ws, center) {
                    Setup::Failed(why) => {
                        poi.result.zncc = why;
                        None
                    }
                    Setup::Ready(warp, ref_norm) => {
                        let (nx, ny) = (ws.nx, ws.ny);
                        Some(Icgn2D1Prepared {
                            nx,
                            ny,
                            warp,
                            ref_subset: ws.ref_subset[..nx * ny].to_vec(),
                            ref_norm,
                            sd: {
                                let mut v = Vec::with_capacity(6 * nx * ny);
                                for plane in &ws.sd {
                                    v.extend_from_slice(&plane[..nx * ny]);
                                }
                                v
                            },
                            inv_hessian: ws.inv_hessian,
                            initial_uv: [initial.u, initial.v],
                            center: [center.x, center.y],
                        })
                    }
                }
            })
            .collect()
    }
}

impl Dic2D for Icgn2D1 {
    type Workspace = Icgn2D1Workspace;

    fn workspace(&self) -> Self::Workspace {
        Icgn2D1Workspace::default()
    }

    fn compute(&self, poi: &mut Poi2D, ws: &mut Self::Workspace) {
        debug_assert!(self.ready, "Icgn2D1::prepare() was not called");
        let Some((rx, ry)) = self.admit(poi) else {
            return;
        };
        let center = poi.location;
        self.correlate(poi, rx, ry, ws, center);
    }

    fn name(&self) -> &'static str {
        "icgn2d1"
    }
}

// ---------------------------------------------------------------------------
// 2nd-order 2D
// ---------------------------------------------------------------------------

/// Scratch space for [`Icgn2D2`].
#[derive(Debug, Clone)]
pub struct Icgn2D2Workspace {
    nx: usize,
    ny: usize,
    ref_subset: Vec<f32>,
    tar_subset: Vec<f32>,
    error: Vec<f32>,
    sd: [Vec<f32>; 12],
    hessian: [f32; 144],
    inv_hessian: [f32; 144],
    xl: Vec<f32>,
    yl: Vec<f32>,
}

impl Default for Icgn2D2Workspace {
    fn default() -> Self {
        Icgn2D2Workspace {
            nx: 0,
            ny: 0,
            ref_subset: Vec::new(),
            tar_subset: Vec::new(),
            error: Vec::new(),
            sd: Default::default(),
            hessian: [0.0; 144],
            inv_hessian: [0.0; 144],
            xl: Vec::new(),
            yl: Vec::new(),
        }
    }
}

impl Icgn2D2Workspace {
    fn ensure(&mut self, nx: usize, ny: usize) {
        if self.nx == nx && self.ny == ny {
            return;
        }
        self.nx = nx;
        self.ny = ny;
        let n = nx * ny;
        self.ref_subset.resize(n, 0.0);
        self.tar_subset.resize(n, 0.0);
        self.error.resize(n, 0.0);
        for plane in self.sd.iter_mut() {
            plane.resize(n, 0.0);
        }
        sd::fill_offsets(nx, ny, &mut self.xl, &mut self.yl);
    }
}

/// 2nd-order IC-GN for 2D DIC.
pub struct Icgn2D2 {
    ref_img: Arc<Image2D>,
    tar_img: Arc<Image2D>,
    /// Shared for the same reason as `Icgn2D1`'s: a batch refines many frames
    /// against one reference, and the map is four bytes per pixel.
    ref_grad: Arc<Gradient2D>,
    tar_interp: Box<dyn Interpolation2D>,
    sizing: SubsetSizing,
    conv_criterion: f32,
    stop_condition: i32,
    speckle_radius: f32,
    ready: bool,
}

impl Icgn2D2 {
    /// Construct with a fixed subset and the default B-spline interpolator.
    pub fn new(
        ref_img: Arc<Image2D>,
        tar_img: Arc<Image2D>,
        rx: i32,
        ry: i32,
        conv_criterion: f32,
        stop_condition: i32,
    ) -> Result<Self> {
        check_pair_2d(&ref_img, &tar_img)?;
        let tar_interp = Box::new(Bspline2D::new(tar_img.clone()));
        Ok(Icgn2D2 {
            ref_img,
            tar_img,
            ref_grad: Arc::new(Gradient2D::default()),
            tar_interp,
            sizing: SubsetSizing::Fixed { rx, ry },
            conv_criterion,
            stop_condition,
            speckle_radius: 4.0,
            ready: false,
        })
    }

    /// Choose how the subset radius is picked per POI.
    pub fn set_sizing(&mut self, sizing: SubsetSizing) {
        self.sizing = sizing;
    }

    /// Update the convergence criterion and iteration limit.
    pub fn set_iteration(&mut self, convergence: f32, max_iterations: i32) {
        self.conv_criterion = convergence;
        self.stop_condition = max_iterations;
    }

    /// Compute gradients and the interpolation table.
    pub fn prepare(&mut self) -> Result<()> {
        self.prepare_with(None)
    }

    /// Prepare, taking the reference gradient from the caller when it has one.
    ///
    /// See [`Icgn2D1::prepare_with`]. The second-order scheme uses the same
    /// gradient map plus a second derivative of its own, so a caller that
    /// already holds the map saves the first-order part of the cost.
    pub fn prepare_with(&mut self, gradient: Option<Arc<Gradient2D>>) -> Result<()> {
        match gradient {
            Some(g) => self.ref_grad = g,
            None => self.ref_grad = Arc::new(Gradient2D::compute(&self.ref_img)),
        }
        self.tar_interp.prepare();
        self.ready = true;
        Ok(())
    }

    /// The reference gradient map.
    pub fn reference_gradient(&self) -> &Gradient2D {
        &self.ref_grad
    }

    /// The reference image.
    pub fn reference_image(&self) -> &Arc<Image2D> {
        &self.ref_img
    }

    /// The target image.
    pub fn target_image(&self) -> &Arc<Image2D> {
        &self.tar_img
    }

    /// The target interpolator.
    pub fn interpolation(&self) -> &dyn Interpolation2D {
        self.tar_interp.as_ref()
    }
}

impl Dic2D for Icgn2D2 {
    type Workspace = Icgn2D2Workspace;

    fn workspace(&self) -> Self::Workspace {
        Icgn2D2Workspace::default()
    }

    fn compute(&self, poi: &mut Poi2D, ws: &mut Self::Workspace) {
        debug_assert!(self.ready, "Icgn2D2::prepare() was not called");
        let (rx, ry) = self.sizing.resolve_2d(poi, self.speckle_radius);
        if rx < 1 || ry < 1 {
            poi.result.zncc = ZNCC_OUT_OF_BOUNDS;
            return;
        }
        let (img_w, img_h) = self.ref_img.dims();
        let (w, h) = (img_w as f32, img_h as f32);
        let d = &poi.deformation;
        if poi.location.y - (ry as f32) < 0.0
            || poi.location.x - (rx as f32) < 0.0
            || poi.location.y + (ry as f32) > h - 1.0
            || poi.location.x + (rx as f32) > w - 1.0
            || d.u.abs() >= w
            || d.v.abs() >= h
            || poi.result.zncc < 0.0
            || !d.u.is_finite()
            || !d.v.is_finite()
        {
            if poi.result.zncc >= 0.0 {
                poi.result.zncc = ZNCC_OUT_OF_BOUNDS;
            }
            return;
        }

        let nx = (2 * rx + 1) as usize;
        let ny = (2 * ry + 1) as usize;
        ws.ensure(nx, ny);

        let center = poi.location;
        let cx = center.x as i32;
        let cy = center.y as i32;
        let grad_w = self.ref_grad.width;

        // Reference subset.
        let r0 = (center.y - ry as f32) as i32;
        let c0 = (center.x - rx as f32) as i32;
        {
            let src = self.ref_img.as_slice();
            for r in 0..ny {
                let s = (r0 + r as i32) as usize * img_w + c0 as usize;
                let dst = &mut ws.ref_subset[r * nx..(r + 1) * nx];
                dst.copy_from_slice(&src[s..s + nx]);
            }
        }
        let ref_norm = simd::zero_mean_in_place(&mut ws.ref_subset);
        if ref_norm <= 1e-12 {
            poi.result.zncc = ZNCC_OUT_OF_BOUNDS;
            return;
        }

        // Steepest-descent image.
        {
            let Icgn2D2Workspace {
                sd: planes,
                xl,
                yl,
                hessian,
                ..
            } = ws;
            sd::sd_2d2(
                &self.ref_grad.gx,
                &self.ref_grad.gy,
                grad_w,
                cx,
                cy,
                rx,
                ry,
                nx,
                ny,
                xl,
                yl,
                planes,
            );
            sd::hessian_from_sd(planes, 12, hessian);
        }
        match linalg::sym12_inverse(&ws.hessian) {
            Some(v) => ws.inv_hessian = v,
            None => {
                poi.result.zncc = ZNCC_NAN;
                return;
            }
        }

        let p_initial = AffineWarp2D::from_params(poi.deformation.first_order());
        let mut p = QuadraticWarp2D::from_first_order(&p_initial);
        // See `subset_centre`: the lattice belongs on the reference slice's
        // centre, not on the POI's fractional location.
        let anchor = subset_centre(center);
        let rx2 = (rx * rx) as f32;
        let ry2 = (ry * ry) as f32;
        let rxy2 = rx2 * ry2;
        let rx4 = rx2 * rx2 * 0.25;
        let ry4 = ry2 * ry2 * 0.25;

        let mut iteration = 0i32;
        let mut dp_norm: f32;
        let mut znssd: f32;

        loop {
            iteration += 1;
            // The quadratic warp is not affine, so the subset is resampled
            // eight locations at a time rather than through the affine lattice
            // path. The bounds test is a *coordinate* test, not a sign test on
            // the value: the cubic B-spline rings below zero on hard-edged
            // speckle, and testing `v < 0.0` rejected 7036 of 7056 POIs on real
            // data.
            if !sample_quadratic_subset(
                self.tar_interp.as_ref(),
                &p,
                &ws.xl,
                &ws.yl,
                anchor,
                nx,
                ny,
                &mut ws.tar_subset,
            ) {
                poi.result.zncc = ZNCC_OUT_OF_BOUNDS;
                return;
            }
            let tar_norm = simd::zero_mean_in_place(&mut ws.tar_subset);
            if tar_norm <= 1e-12 {
                poi.result.zncc = ZNCC_OUT_OF_BOUNDS;
                return;
            }
            let scale = ref_norm / tar_norm;
            simd::scaled_diff(&ws.tar_subset, scale, &ws.ref_subset, &mut ws.error);
            znssd = simd::sum_sq(&ws.error) / (ref_norm * ref_norm);

            let mut numerator = [0.0f32; 12];
            for (i, n) in numerator.iter_mut().enumerate() {
                *n = simd::dot(&ws.sd[i], &ws.error);
            }
            let mut dp = [0.0f32; 12];
            linalg::mat_vec_square(12, &ws.inv_hessian, &numerator, &mut dp);

            let increment = QuadraticWarp2D::from_params(dp);
            if !p.compose_inverse(&increment) {
                poi.result.zncc = ZNCC_NAN;
                return;
            }

            dp_norm = (dp[0] * dp[0]
                + dp[1] * dp[1] * rx2
                + dp[2] * dp[2] * ry2
                + dp[3] * dp[3] * rx4
                + dp[4] * dp[4] * rxy2
                + dp[5] * dp[5] * ry4
                + dp[6] * dp[6]
                + dp[7] * dp[7] * rx2
                + dp[8] * dp[8] * ry2
                + dp[9] * dp[9] * rx4
                + dp[10] * dp[10] * rxy2
                + dp[11] * dp[11] * ry4)
                .sqrt();

            if !(iteration < self.stop_condition && dp_norm >= self.conv_criterion) {
                break;
            }
        }

        poi.deformation = hicorr_core::poi::ShapeVector2D {
            u: p.u,
            ux: p.ux,
            uy: p.uy,
            uxx: p.uxx,
            uxy: p.uxy,
            uyy: p.uyy,
            v: p.v,
            vx: p.vx,
            vy: p.vy,
            vxx: p.vxx,
            vxy: p.vxy,
            vyy: p.vyy,
        };
        poi.result.u0 = p_initial.u;
        poi.result.v0 = p_initial.v;
        poi.result.zncc = 0.5 * (2.0 - znssd);
        poi.result.iteration = iteration as f32;
        poi.result.convergence = dp_norm;
        poi.subset_radius = Point2D::new(rx as f32, ry as f32);

        if poi.result.convergence >= self.conv_criterion
            && poi.result.iteration >= self.stop_condition as f32
        {
            poi.result.zncc = ZNCC_NOT_CONVERGED;
        }
        if !poi.result.zncc.is_finite()
            || !poi.deformation.u.is_finite()
            || !poi.deformation.v.is_finite()
        {
            poi.deformation.u = poi.result.u0;
            poi.deformation.v = poi.result.v0;
            poi.result.zncc = ZNCC_NAN;
        }
    }

    fn name(&self) -> &'static str {
        "icgn2d2"
    }
}

// ---------------------------------------------------------------------------
// 1st-order 3D (DVC)
// ---------------------------------------------------------------------------

/// Scratch space for [`Icgn3D1`].
#[derive(Debug, Clone)]
pub struct Icgn3D1Workspace {
    dims: (usize, usize, usize),
    ref_subset: Vec<f32>,
    tar_subset: Vec<f32>,
    error: Vec<f32>,
    sd: [Vec<f32>; 12],
    hessian: [f32; 144],
    inv_hessian: [f32; 144],
    xl: Vec<f32>,
    yl: Vec<f32>,
    zl: Vec<f32>,
}

impl Default for Icgn3D1Workspace {
    fn default() -> Self {
        Icgn3D1Workspace {
            dims: (0, 0, 0),
            ref_subset: Vec::new(),
            tar_subset: Vec::new(),
            error: Vec::new(),
            sd: Default::default(),
            hessian: [0.0; 144],
            inv_hessian: [0.0; 144],
            xl: Vec::new(),
            yl: Vec::new(),
            zl: Vec::new(),
        }
    }
}

impl Icgn3D1Workspace {
    fn ensure(&mut self, nx: usize, ny: usize, nz: usize) {
        if self.dims == (nx, ny, nz) {
            return;
        }
        self.dims = (nx, ny, nz);
        let n = nx * ny * nz;
        self.ref_subset.resize(n, 0.0);
        self.tar_subset.resize(n, 0.0);
        self.error.resize(n, 0.0);
        for plane in self.sd.iter_mut() {
            plane.resize(n, 0.0);
        }
        sd::fill_offsets_3d(nx, ny, nz, &mut self.xl, &mut self.yl, &mut self.zl);
    }
}

/// 1st-order IC-GN for volumetric DIC.
pub struct Icgn3D1 {
    ref_img: Arc<Image3D>,
    tar_img: Arc<Image3D>,
    ref_grad: Gradient3D,
    tar_interp: Box<dyn Interpolation3D>,
    cfg: Dic3DConfig,
    conv_criterion: f32,
    stop_condition: i32,
    ready: bool,
}

impl Icgn3D1 {
    /// Construct a DVC correlation instance.
    pub fn new(
        ref_img: Arc<Image3D>,
        tar_img: Arc<Image3D>,
        rx: i32,
        ry: i32,
        rz: i32,
        conv_criterion: f32,
        stop_condition: i32,
    ) -> Result<Self> {
        check_pair_3d(&ref_img, &tar_img)?;
        let tar_interp = Box::new(TricubicBspline::new(tar_img.clone()));
        Ok(Icgn3D1 {
            ref_img,
            tar_img,
            ref_grad: Gradient3D::default(),
            tar_interp,
            cfg: Dic3DConfig {
                rx,
                ry,
                rz,
                parallel: true,
            },
            conv_criterion,
            stop_condition,
            ready: false,
        })
    }

    /// Update the convergence criterion and iteration limit.
    pub fn set_iteration(&mut self, convergence: f32, max_iterations: i32) {
        self.conv_criterion = convergence;
        self.stop_condition = max_iterations;
    }

    /// Compute gradients and the interpolation table.
    pub fn prepare(&mut self) -> Result<()> {
        self.ref_grad = Gradient3D::compute(&self.ref_img)?;
        self.tar_interp.prepare();
        self.ready = true;
        Ok(())
    }

    /// The reference gradient volume.
    pub fn reference_gradient(&self) -> &Gradient3D {
        &self.ref_grad
    }

    /// The reference volume.
    pub fn reference_image(&self) -> &Arc<Image3D> {
        &self.ref_img
    }

    /// The target volume.
    pub fn target_image(&self) -> &Arc<Image3D> {
        &self.tar_img
    }

    /// The target interpolator.
    pub fn interpolation(&self) -> &dyn Interpolation3D {
        self.tar_interp.as_ref()
    }
}

impl Dvc3D for Icgn3D1 {
    type Workspace = Icgn3D1Workspace;

    fn workspace(&self) -> Self::Workspace {
        Icgn3D1Workspace::default()
    }

    fn compute(&self, poi: &mut Poi3D, ws: &mut Self::Workspace) {
        debug_assert!(self.ready, "Icgn3D1::prepare() was not called");
        let (rx, ry, rz) = (self.cfg.rx, self.cfg.ry, self.cfg.rz);
        if rx < 1 || ry < 1 || rz < 1 {
            poi.result.zncc = ZNCC_OUT_OF_BOUNDS;
            return;
        }
        let (dx, dy, dz) = self.ref_img.dims();
        let (fx, fy, fz) = (dx as f32, dy as f32, dz as f32);
        let d = &poi.deformation;
        if poi.location.x - (rx as f32) < 0.0
            || poi.location.y - (ry as f32) < 0.0
            || poi.location.z - (rz as f32) < 0.0
            || poi.location.x + (rx as f32) > fx - 1.0
            || poi.location.y + (ry as f32) > fy - 1.0
            || poi.location.z + (rz as f32) > fz - 1.0
            || d.u.abs() >= fx
            || d.v.abs() >= fy
            || d.w.abs() >= fz
            || poi.result.zncc < 0.0
            || !d.u.is_finite()
            || !d.v.is_finite()
            || !d.w.is_finite()
        {
            if poi.result.zncc >= 0.0 {
                poi.result.zncc = ZNCC_OUT_OF_BOUNDS;
            }
            return;
        }

        let (nx, ny, nz) = (
            (2 * rx + 1) as usize,
            (2 * ry + 1) as usize,
            (2 * rz + 1) as usize,
        );
        ws.ensure(nx, ny, nz);
        let n = nx * ny * nz;

        let center = poi.location;
        let (cx, cy, cz) = (center.x as i32, center.y as i32, center.z as i32);

        // Reference subset.
        {
            let src = self.ref_img.as_slice();
            let (x0, y0, z0) = (
                (center.x - rx as f32) as i32,
                (center.y - ry as f32) as i32,
                (center.z - rz as f32) as i32,
            );
            for z in 0..nz {
                for y in 0..ny {
                    let s = ((z0 + z as i32) as usize * dy + (y0 + y as i32) as usize) * dx
                        + x0 as usize;
                    let dst = (z * ny + y) * nx;
                    ws.ref_subset[dst..dst + nx].copy_from_slice(&src[s..s + nx]);
                }
            }
        }
        let ref_norm = simd::zero_mean_in_place(&mut ws.ref_subset);
        if ref_norm <= 1e-12 {
            poi.result.zncc = ZNCC_OUT_OF_BOUNDS;
            return;
        }

        // Steepest-descent volume.
        {
            let Icgn3D1Workspace {
                sd: planes,
                xl,
                yl,
                zl,
                hessian,
                ..
            } = ws;
            sd::sd_3d1(
                &self.ref_grad.gx,
                &self.ref_grad.gy,
                &self.ref_grad.gz,
                dx,
                dy,
                cx,
                cy,
                cz,
                rx,
                ry,
                rz,
                nx,
                ny,
                nz,
                xl,
                yl,
                zl,
                planes,
            );
            sd::hessian_from_sd(planes, 12, hessian);
        }
        match linalg::sym12_inverse(&ws.hessian) {
            Some(v) => ws.inv_hessian = v,
            None => {
                poi.result.zncc = ZNCC_NAN;
                return;
            }
        }

        let p_initial = AffineWarp3D::from_params(*poi.deformation.as_array());
        let mut p = p_initial;
        // See `subset_centre`: the lattice belongs on the reference block's
        // centre, not on the POI's fractional location.
        let anchor = subset_centre_3d(center);
        let mut iteration = 0i32;
        let mut dp_norm: f32;
        let mut znssd: f32;

        loop {
            iteration += 1;
            {
                let mut ok = true;
                for z in 0..nz {
                    let zl = ws.zl[z];
                    for y in 0..ny {
                        let yl = ws.yl[y];
                        let base = (z * ny + y) * nx;
                        for x in 0..nx {
                            let w = p.warp_point(ws.xl[x], yl, zl);
                            let sx = anchor.x + w.x;
                            let sy = anchor.y + w.y;
                            let sz = anchor.z + w.z;
                            // A coordinate test; see `Icgn2D2::correlate`.
                            if !self.tar_interp.in_bounds(sx, sy, sz) {
                                ok = false;
                            }
                            ws.tar_subset[base + x] = self.tar_interp.sample(sx, sy, sz);
                        }
                    }
                }
                if !ok {
                    poi.result.zncc = ZNCC_OUT_OF_BOUNDS;
                    return;
                }
            }
            let tar_norm = simd::zero_mean_in_place(&mut ws.tar_subset);
            if tar_norm <= 1e-12 {
                poi.result.zncc = ZNCC_OUT_OF_BOUNDS;
                return;
            }
            let scale = ref_norm / tar_norm;
            simd::scaled_diff(&ws.tar_subset, scale, &ws.ref_subset, &mut ws.error);
            znssd = simd::sum_sq(&ws.error) / (ref_norm * ref_norm);

            let mut numerator = [0.0f32; 12];
            for (i, num) in numerator.iter_mut().enumerate() {
                *num = simd::dot(&ws.sd[i], &ws.error);
            }
            let mut dp = [0.0f32; 12];
            linalg::mat_vec_square(12, &ws.inv_hessian, &numerator, &mut dp);

            let increment = AffineWarp3D::from_params(dp);
            if !p.compose_inverse(&increment) {
                poi.result.zncc = ZNCC_NAN;
                return;
            }

            dp_norm = (dp[0] * dp[0] + dp[4] * dp[4] + dp[8] * dp[8]).sqrt();
            if !(iteration < self.stop_condition && dp_norm >= self.conv_criterion) {
                break;
            }
        }

        poi.deformation = hicorr_core::poi::ShapeVector3D {
            u: p.u,
            ux: p.ux,
            uy: p.uy,
            uz: p.uz,
            v: p.v,
            vx: p.vx,
            vy: p.vy,
            vz: p.vz,
            w: p.w,
            wx: p.wx,
            wy: p.wy,
            wz: p.wz,
        };
        poi.result.u0 = p_initial.u;
        poi.result.v0 = p_initial.v;
        poi.result.w0 = p_initial.w;
        poi.result.zncc = 0.5 * (2.0 - znssd);
        poi.result.iteration = iteration as f32;
        poi.result.convergence = dp_norm;
        poi.subset_radius = Point3D::new(rx as f32, ry as f32, rz as f32);
        let _ = n;

        if poi.result.convergence >= self.conv_criterion
            && poi.result.iteration >= self.stop_condition as f32
        {
            poi.result.zncc = ZNCC_NOT_CONVERGED;
        }
        if !poi.result.zncc.is_finite()
            || !poi.deformation.u.is_finite()
            || !poi.deformation.v.is_finite()
            || !poi.deformation.w.is_finite()
        {
            poi.deformation.u = poi.result.u0;
            poi.deformation.v = poi.result.v0;
            poi.deformation.w = poi.result.w0;
            poi.result.zncc = ZNCC_NAN;
        }
    }

    fn name(&self) -> &'static str {
        "icgn3d1"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Dic2D;
    use crate::testutil as tu;
    use hicorr_core::poi::grid_poi_2d;

    /// Seed every POI with the integer part of the true shift.
    ///
    /// This is what an FFT-CC pass hands IC-GN in a real pipeline, and it is
    /// not optional here: IC-GN's basin of convergence is only a couple of
    /// pixels wide, so seeding from zero on a multi-pixel shift makes the test
    /// measure the fixture's speckle correlation length instead of the subset
    /// addressing it is meant to guard.
    fn seed_with_coarse_shift(pois: &mut [Poi2D], u: f32, v: f32) {
        for poi in pois.iter_mut() {
            poi.deformation.u = u.round();
            poi.deformation.v = v.round();
        }
    }

    /// A POI that sits *between* pixels must measure the same shift as one that
    /// does not.
    ///
    /// The reference subset is an exact integer slice of the reference image,
    /// so it is centred on `floor(location)` rather than on the POI itself.
    /// The target lattice has to be anchored on that same pixel; anchored on
    /// the POI instead it measures `shift - frac(location)`.
    ///
    /// The failure is invisible from every other direction.  The ZNCC stays
    /// above 0.99, every POI still reports valid, the shape of the answer is
    /// right, and the error is a number that depends on where each POI happens
    /// to fall -- so in a strain field, where neighbouring displacements are
    /// differenced, it is a fake gradient.
    ///
    /// Every other fixture in this file puts its POIs on whole pixels, which is
    /// exactly the case where the two conventions agree, and that is why none
    /// of them can see it.  This one sweeps the fractional part.
    #[test]
    fn a_fractional_poi_location_does_not_shift_the_answer() {
        let (u, v) = (2.5f32, -1.25f32);
        let ref_img = Arc::new(tu::speckle_seeded(200, 200, 11));
        let tar_img = Arc::new(tu::translate_subpixel(&ref_img, u, v).unwrap());

        let mut icgn = Icgn2D1::new(ref_img, tar_img, 16, 16, 1e-4, 30).unwrap();
        icgn.prepare().unwrap();

        let mut worst = 0.0f32;
        for k in 0..8 {
            let frac = k as f32 / 8.0;
            let mut pois = grid_poi_2d(
                60.0 + frac,
                140.0 + frac,
                40.0,
                60.0 + frac,
                140.0 + frac,
                40.0,
            );
            seed_with_coarse_shift(&mut pois, u, v);
            icgn.compute_all(&mut pois);

            assert!(!pois.is_empty(), "frac {frac} produced no POIs");
            for poi in &pois {
                assert!(poi.result.zncc > 0.99, "zncc = {}", poi.result.zncc);
                let (du, dv) = ((poi.deformation.u - u).abs(), (poi.deformation.v - v).abs());
                worst = worst.max(du.max(dv));
                assert!(
                    du < 0.02 && dv < 0.02,
                    "frac {frac}: u = {} (expected {u}), v = {} (expected {v}) \
                     at ({}, {}) -- the target lattice is anchored somewhere \
                     other than the reference slice's centre",
                    poi.deformation.u,
                    poi.deformation.v,
                    poi.location.x,
                    poi.location.y
                );
            }
        }
        // Reported so a regression that only widens the spread is still visible
        // in the output rather than merely passing.
        assert!(worst < 0.02, "worst error over the sweep was {worst} px");
    }

    /// Correlating a **non-square** image must work.
    ///
    /// This is the guard for a whole class of bug.  `Image2D::dims` used to
    /// return `(height, width)` while `Image2D::new` took `(width, height)`, and
    /// `Image3D::dims` returned `(x, y, z)`.  On a square image all three
    /// readings agree -- the row stride is the same either way -- so every
    /// fixture in the crate passed while the subset addressing in this file was
    /// transposed.  Only a non-square image exposes it.
    #[test]
    fn a_non_square_image_is_correlated_correctly() {
        let (u, v) = (7.3f32, -4.6f32);
        let ref_img = Arc::new(tu::speckle_seeded(320, 200, 5));
        let tar_img = Arc::new(tu::translate_subpixel(&ref_img, u, v).unwrap());
        assert_eq!(ref_img.dims(), (320, 200));
        assert_eq!(tar_img.dims(), (320, 200));

        let mut icgn = Icgn2D1::new(ref_img, tar_img, 20, 20, 1e-4, 30).unwrap();
        icgn.prepare().unwrap();

        // The grid must clear the border by more than the subset radius *plus*
        // the shift, because it is the *target* window that is bounds-checked
        // first: a POI at y = 20 with v = -4.6 samples target rows -25..15, and
        // the sample fails before the reference window is ever considered.
        // So x in [21, 291] and y in [25, 178] here; 40..280 x 40..160 is
        // comfortably inside and still spans the 320:200 aspect ratio.
        let mut pois = grid_poi_2d(40.0, 280.0, 40.0, 40.0, 160.0, 40.0);
        seed_with_coarse_shift(&mut pois, u, v);
        icgn.compute_all(&mut pois);

        assert!(!pois.is_empty());
        for poi in pois.iter() {
            assert!(
                poi.result.zncc > 0.99,
                "zncc = {} at ({}, {})",
                poi.result.zncc,
                poi.location.x,
                poi.location.y
            );
            assert!(
                (poi.deformation.u - u).abs() < 0.02,
                "u = {} (expected {u}) at ({}, {})",
                poi.deformation.u,
                poi.location.x,
                poi.location.y
            );
            assert!(
                (poi.deformation.v - v).abs() < 0.02,
                "v = {} (expected {v})",
                poi.deformation.v
            );
        }
    }

    /// A negative interpolated intensity is not an out-of-bounds signal.
    ///
    /// The interpolators report "this location cannot be sampled" by returning
    /// a negative value, and the second-order solvers read that as
    /// `if v < 0.0 { out of bounds }`. A cubic B-spline undershoots below zero
    /// in the dark fringes of *hard-edged* speckle, which is what an 8-bit
    /// camera delivers, so a perfectly valid sample can be negative.
    ///
    /// The failure is not marginal. On `data/test2d` at rx = 20, `Icgn1`
    /// correlates all 7056 POIs at a mean ZNCC of 0.978 while `Icgn2` returns
    /// `ZNCC = -3` for 7036 of them: about 0.2 % of the samples in a 41 x 41
    /// subset ring below zero, so roughly 95 % of subsets contain at least one
    /// and the POI is discarded. The window then shows a table of `-3`s and a
    /// fully transparent map, which reads like "nothing was computed".
    ///
    /// Every other fixture in this file is smooth -- `translate_subpixel`
    /// clamps the interpolator's undershoot to zero while it synthesises the
    /// target -- so none of them can produce the condition.
    #[test]
    fn a_negative_interpolation_is_not_an_out_of_bounds_signal() {
        let (u, v) = (3.4f32, -2.3f32);
        // Hard-edged speckle: the same continuous pattern, thresholded, in both
        // frames. Thresholding the *shifted* field rather than shifting a
        // thresholded one keeps the true displacement exactly `(u, v)` while
        // leaving both images with the edges that make the interpolant ring.
        let hard = |img: &hicorr_core::image::Image2D| {
            let mut out = img.clone();
            for value in out.as_mut_slice() {
                *value = if *value > 128.0 { 255.0 } else { 0.0 };
            }
            out
        };
        let smooth = tu::speckle_seeded(200, 200, 17);
        let ref_img = Arc::new(hard(&smooth));
        let tar_img = Arc::new(hard(&tu::translate_subpixel(&smooth, u, v).unwrap()));

        let mut icgn = Icgn2D2::new(ref_img, tar_img, 16, 16, 1e-4, 30).unwrap();
        icgn.prepare().unwrap();

        // An *integer* seed on a fractional shift, which is what FFT-CC hands
        // over. The first iteration therefore samples on whole pixels and the
        // second lands between them -- the condition being guarded.
        let mut pois = grid_poi_2d(60.0, 140.0, 40.0, 60.0, 140.0, 40.0);
        seed_with_coarse_shift(&mut pois, u, v);
        icgn.compute_all(&mut pois);

        assert!(!pois.is_empty());
        for poi in &pois {
            assert!(
                poi.result.zncc > 0.5,
                "({}, {}): ZNCC {} is a refused sample, not a correlation",
                poi.location.x,
                poi.location.y,
                poi.result.zncc
            );
            assert!(
                (poi.deformation.u - u).abs() < 0.5 && (poi.deformation.v - v).abs() < 0.5,
                "({}, {}): u = {} v = {} (expected {u}, {v})",
                poi.location.x,
                poi.location.y,
                poi.deformation.u,
                poi.deformation.v
            );
        }
    }

    /// A tall image must work as well as a wide one: the transposition bug is
    /// symmetric, so testing only one orientation would leave half of it live.
    #[test]
    fn a_tall_image_is_correlated_correctly() {
        let (u, v) = (-5.4f32, 6.3f32);
        let ref_img = Arc::new(tu::speckle_seeded(200, 320, 6));
        let tar_img = Arc::new(tu::translate_subpixel(&ref_img, u, v).unwrap());
        assert_eq!(ref_img.dims(), (200, 320));

        let mut icgn = Icgn2D1::new(ref_img, tar_img, 20, 20, 1e-4, 30).unwrap();
        icgn.prepare().unwrap();

        // The mirror of the grid above: narrow in x, long in y.  With
        // u = -5.4 the admissible x is [26, 179] and with v = +6.3 the
        // admissible y is [14, 293].
        let mut pois = grid_poi_2d(40.0, 160.0, 40.0, 40.0, 280.0, 40.0);
        seed_with_coarse_shift(&mut pois, u, v);
        icgn.compute_all(&mut pois);

        assert!(!pois.is_empty());
        for poi in pois.iter() {
            assert!(poi.result.zncc > 0.99, "zncc = {}", poi.result.zncc);
            assert!(
                (poi.deformation.u - u).abs() < 0.02,
                "u = {}",
                poi.deformation.u
            );
            assert!(
                (poi.deformation.v - v).abs() < 0.02,
                "v = {}",
                poi.deformation.v
            );
        }
    }
    /// The quintic interpolant must converge where the cubic does, and agree.
    ///
    /// A higher-order interpolant that made IC-GN converge less reliably would
    /// be a regression dressed as an accuracy improvement: the bias table would
    /// look better while the valid count quietly fell.
    #[test]
    fn the_quintic_interpolant_converges_like_the_cubic() {
        use crate::testutil::{speckle, translate_subpixel};
        use hicorr_core::interp::QuinticBspline2D;

        let (u, v) = (0.3f32, 0.2f32);
        let reference = Arc::new(speckle(160, 160));
        let target = Arc::new(translate_subpixel(&reference, u, v).expect("sub-pixel shift"));

        let mut seen = Vec::new();
        for use_quintic in [false, true] {
            let mut builder = Icgn2D1::builder()
                .images(reference.clone(), target.clone())
                .subset(16, 16)
                // The quintic's residual is two orders smaller, so the
                // increment it can resolve is too: measured, it plateaus at
                // 6e-5 px where the cubic reaches 1e-5. The criterion is set
                // accordingly, and the accuracy assertion below is what says
                // the looser rule is not hiding a worse answer.
                .iteration(if use_quintic { 1e-4 } else { 1e-5 }, 200);
            if use_quintic {
                builder = builder
                    .interpolation(Box::new(QuinticBspline2D::new(target.clone())));
            }
            let mut d = builder.build().expect("IC-GN construction");
            // The quintic solver must be given the quintic's own gradient; that
            // is the point of the exercise, and the assertion below is what
            // proves the two are consistent.
            let gradient = if use_quintic {
                let mut q = QuinticBspline2D::new(reference.clone());
                q.prepare();
                Some(Arc::new(q.gradient_map()))
            } else {
                None
            };
            d.prepare_with(gradient).expect("preparation");

            let mut pois = grid_poi_2d(40.0, 120.0, 20.0, 40.0, 120.0, 20.0);
            d.compute_all(&mut pois);
            let valid = pois.iter().filter(|p| p.is_valid()).count();
            let mut hist = std::collections::BTreeMap::new();
            for p in &pois {
                *hist.entry(format!("{:.1}", p.result.zncc)).or_insert(0usize) += 1;
            }
            assert_eq!(
                valid,
                pois.len(),
                "{}: only {valid}/{} converged; zncc histogram {:?}; mean last increment {:.2e}; u = {:?}",
                if use_quintic { "quintic" } else { "cubic" },
                pois.len(),
                hist,
                pois.iter().map(|p| p.result.convergence).sum::<f32>() / pois.len() as f32,
                pois.iter().map(|p| p.deformation.u).collect::<Vec<_>>()
            );
            for p in &pois {
                assert!(
                    (p.deformation.u - u).abs() < 5e-3 && (p.deformation.v - v).abs() < 5e-3,
                    "{}: ({}, {}) vs ({u}, {v})",
                    if use_quintic { "quintic" } else { "cubic" },
                    p.deformation.u,
                    p.deformation.v
                );
            }
            seen.push(pois[pois.len() / 2].deformation);
        }
        // The two do *not* have to agree: the target was built by cubic
        // interpolation, so the quintic resolves a kink the cubic smooths over
        // and the difference between them is that kink, not an error. A few
        // thousandths of a pixel is the right order for it -- an order *larger*
        // would mean one of them is broken.
        assert!(
            (seen[0].u - seen[1].u).abs() < 5e-3,
            "the interpolants disagree by {} px",
            seen[0].u - seen[1].u
        );
    }

    /// A disc ignores what a square cannot: the corners of the bounding box.
    ///
    /// The target is the reference shifted by half a pixel and then damaged in
    /// the four corner blocks of one subset -- inside the square, outside the
    /// inscribed disc. A square subset correlates against that damage and moves;
    /// a disc never looks at those pixels.
    ///
    /// The first half of the test is the control: with the corners intact the
    /// two shapes must agree, so the difference the second half measures is the
    /// corners and not the weighting itself.
    #[test]
    fn a_disc_ignores_the_corners_of_the_bounding_box() {
        use crate::testutil::{speckle, translate_subpixel};

        const R: i32 = 16;
        let (u, v) = (0.5f32, 0.25f32);
        let centre = 80i32;

        let reference = Arc::new(speckle(160, 160));
        let clean = Arc::new(translate_subpixel(&reference, u, v).expect("sub-pixel shift"));

        // Damage everything inside the subset's bounding box but outside the
        // inscribed disc. That is precisely the region the two shapes disagree
        // about, so the square sees it and the disc cannot.
        let mut damaged = (*clean).clone();
        let lo = (centre - R) as usize;
        let hi = (centre + R) as usize;
        let mut painted = 0usize;
        for y in lo..=hi {
            for x in lo..=hi {
                let dx = (x as f32 - centre as f32) / R as f32;
                let dy = (y as f32 - centre as f32) / R as f32;
                if dx * dx + dy * dy > 1.02 {
                    *damaged.at_mut(y, x) = 128.0;
                    painted += 1;
                }
            }
        }
        assert!(painted > 200, "only {painted} pixels were damaged");

        let run = |target: &Arc<Image2D>, shape: SubsetShape| -> (f32, f32) {
            let mut poi = Poi2D::new(centre as f32, centre as f32);
            poi.deformation.u = 0.0;
            let mut d = Icgn2D1::builder()
                .images(reference.clone(), target.clone())
                .subset(R, R)
                .iteration(1e-5, 50)
                .shape(shape)
                .build()
                .expect("IC-GN construction");
            d.prepare().expect("preparation");
            d.compute_one(&mut poi);
            (poi.deformation.u, poi.deformation.v)
        };

        let damaged = Arc::new(damaged);
        let (ru, rv) = run(&clean, SubsetShape::Rect);
        let (cu, cv) = run(&clean, SubsetShape::Circle);
        assert!(
            (ru - cu).abs() < 2e-3 && (rv - cv).abs() < 2e-3,
            "with the corners intact the shapes must agree: rect ({ru}, {rv}) vs circle ({cu}, {cv})"
        );

        let (du, dv) = run(&damaged, SubsetShape::Rect);
        let (eu, ev) = run(&damaged, SubsetShape::Circle);
        // Not zero: the target is resampled through a cubic B-spline, whose 4x4
        // stencil reaches a pixel or so past the disc's rim. A mask isolates a
        // subset from the *model*, not from the interpolant, so the residue here
        // is the rim of the stencil -- two thousandths of a pixel, against the
        // square's thirty.
        assert!(
            (eu - cu).abs() < 0.01 && (ev - cv).abs() < 0.01,
            "the disc must be nearly unmoved by damage outside it: ({eu}, {ev}) vs clean ({cu}, {cv})"
        );
        assert!(
            (du - ru).abs() > 0.02 || (dv - rv).abs() > 0.02,
            "the square must be moved by the damaged corners, else the test has no teeth: \
             ({du}, {dv}) vs clean ({ru}, {rv})"
        );
    }
}
