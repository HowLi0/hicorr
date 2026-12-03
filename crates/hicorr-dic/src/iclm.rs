//! Inverse-compositional Levenberg-Marquardt (IC-LM) correlation.
//!
//! Port of B. Chen & E. Jungstedt, *Opt. Lasers Eng.* **151**:106930, 2022
//! ("Fast and robust digital image correlation analysis using an adaptive
//! Levenberg-Marquardt algorithm").
//!
//! * [`Iclm2D1`] -- 1st-order 2D shape function (6 unknowns).
//! * [`Iclm2D2`] -- 2nd-order 2D shape function (12 unknowns).
//!
//! # What LM adds to IC-GN
//!
//! IC-GN solves `H dp = sd^T e` with a fixed Hessian.  When the initial guess
//! is poor -- a coarse FFT-CC peak plus a zero strain estimate, say -- that
//! system is badly conditioned along the "strain" directions and the first
//! step can overshoot so far that the iteration never recovers.  IC-LM
//! interpolates between Gauss-Newton and steepest descent by shifting the
//! diagonal:
//!
//! ```text
//! H' = H + lambda * I        dp = H'^-1 (sd^T e)
//! ```
//!
//! A large `lambda` turns the step into a short gradient-descent step (safe but
//! slow); `lambda -> 0` recovers Gauss-Newton (fast but fragile).  The trick is
//! choosing `lambda`, and the paper's contribution is to seed it from the
//! error of the initial guess itself:
//!
//! ```text
//! lambda_0 = damping.lambda ^ (znssd / znssd0) - 1,     znssd0 = 4
//! ```
//!
//! where `znssd` is measured at the initial guess.  A good initial guess gives
//! `znssd ~ 0` and therefore `lambda_0 ~ 0` -- pure Gauss-Newton, so IC-LM
//! costs nothing when IC-GN would have worked.  A bad one gives a large
//! `lambda_0` and a cautious first step.
//!
//! After that the damping is updated by a trust-region-style accept/reject:
//!
//! * the step *improved* the error (`znssd < znssd0`) -> accept the warp and
//!   relax the damping, `lambda *= alpha` (`0.1`);
//! * it did not -> keep the old warp and stiffen, `lambda *= beta` (`10`).
//!
//! A rejected step is not wasted: the next iteration re-solves with the larger
//! `lambda`, which produces a shorter step in a safer direction.  Because a
//! rejected `dp` still feeds the convergence test, the loop terminates once
//! the damping has shrunk the step below `conv_criterion`.
//!
//! # Cost
//!
//! The reference-side steepest-descent image is still built once per POI, so
//! the only extra work over IC-GN is a 6x6 or 12x12 inverse **per iteration**
//! instead of once.  That is a few hundred flops against the ~1000+
//! interpolation taps each iteration already performs, i.e. well under 1%.

use crate::config::{check_pair_2d, subset_centre, Dic2D, SubsetSizing};
use crate::sd;
use hicorr_core::deformation::{AffineWarp2D, QuadraticWarp2D};
use hicorr_core::error::Result;
use hicorr_core::gradient::Gradient2D;
use hicorr_core::image::Image2D;
use hicorr_core::interp::{AffineGrid, Bspline2D, Interpolation2D};
use hicorr_core::linalg;
use hicorr_core::poi::{Poi2D, ZNCC_NAN, ZNCC_NOT_CONVERGED, ZNCC_OUT_OF_BOUNDS};
use hicorr_core::point::Point2D;
use hicorr_core::simd;
use std::sync::Arc;

/// The three constants that govern the adaptive damping.
///
/// The defaults are the ones used in the original implementation and in the
/// paper's experiments; there is rarely a reason to change them.  `lambda` is
/// the base of the initial damping, `alpha` the relaxation factor applied to
/// accepted steps and `beta` the stiffening factor applied to rejected ones.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DampingParameter {
    /// Base of the initial damping exponent (default `100.0`).
    pub lambda: f32,
    /// Multiplier applied to `lambda` when a step improves the error
    /// (default `0.1`).
    pub alpha: f32,
    /// Multiplier applied to `lambda` when a step does not improve the error
    /// (default `10.0`).
    pub beta: f32,
}

impl Default for DampingParameter {
    fn default() -> Self {
        DampingParameter {
            lambda: 100.0,
            alpha: 0.1,
            beta: 10.0,
        }
    }
}

impl DampingParameter {
    /// Build a parameter set explicitly.
    pub fn new(lambda: f32, alpha: f32, beta: f32) -> Self {
        DampingParameter {
            lambda,
            alpha,
            beta,
        }
    }
}

/// Per-POI damping state.
///
/// Split out from the correlation loop because it is the one piece of IC-LM
/// that is easy to get subtly wrong, and because it is pure arithmetic and
/// therefore directly testable.
#[derive(Debug, Clone, Copy)]
struct Damping {
    param: DampingParameter,
    /// Current diagonal shift.
    current_lambda: f32,
    /// Best ZNSSD seen so far, i.e. the value at the currently accepted warp.
    znssd0: f32,
}

impl Damping {
    /// The initial error baseline is fixed at `4.0`, which is the maximum
    /// attainable ZNSSD (a ZNCC of `-1`).  It is *not* the error of the
    /// initial guess: seeding `lambda` from `znssd / 4` is what makes the
    /// initial damping scale with how bad the guess was.
    const INITIAL_ZNSSD0: f32 = 4.0;

    fn new(param: DampingParameter) -> Self {
        Damping {
            param,
            current_lambda: 0.0,
            znssd0: Self::INITIAL_ZNSSD0,
        }
    }

    /// Seed the damping from the error of the initial guess.  Called exactly
    /// once, on the first iteration.
    fn seed(&mut self, znssd: f32) {
        self.current_lambda = self.param.lambda.powf(znssd / self.znssd0) - 1.0;
    }

    /// The diagonal shift for this iteration.
    fn lambda(&self) -> f32 {
        self.current_lambda
    }

    /// Fold this iteration's error back into the state.
    ///
    /// Returns `true` when the step improved the error and should therefore be
    /// applied to the warp.  On `false` the caller must leave the warp alone --
    /// that is what makes the next, more heavily damped, step a retry rather
    /// than a compounding error.
    fn update(&mut self, znssd: f32) -> bool {
        if znssd < self.znssd0 {
            self.current_lambda *= self.param.alpha;
            self.znssd0 = znssd;
            true
        } else {
            self.current_lambda *= self.param.beta;
            false
        }
    }
}

/// `(H + lambda*I)^-1` for a row-major `n x n` symmetric matrix, `n` being 6
/// or 12.
///
/// `scratch` must hold at least `n * n` entries and is used as the working
/// copy so the caller's Hessian is left untouched (it is reused every
/// iteration).  Returns `false` if the shifted matrix is not invertible.
fn damped_inverse(
    hessian: &[f32],
    n: usize,
    lambda: f32,
    scratch: &mut [f32; 144],
    out: &mut [f32],
) -> bool {
    let nn = n * n;
    scratch[..nn].copy_from_slice(&hessian[..nn]);
    for i in 0..n {
        scratch[i * n + i] += lambda;
    }
    match n {
        6 => {
            let mut m = [0.0f32; 36];
            m.copy_from_slice(&scratch[..36]);
            match linalg::sym6_inverse(&m) {
                Some(v) => {
                    out[..36].copy_from_slice(&v);
                    true
                }
                None => false,
            }
        }
        12 => {
            let mut m = [0.0f32; 144];
            m.copy_from_slice(&scratch[..144]);
            match linalg::sym12_inverse(&m) {
                Some(v) => {
                    out[..144].copy_from_slice(&v);
                    true
                }
                None => false,
            }
        }
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// 1st-order 2D
// ---------------------------------------------------------------------------

/// Scratch space for one worker thread of [`Iclm2D1`].
#[derive(Debug, Clone)]
pub struct Iclm2D1Workspace {
    nx: usize,
    ny: usize,
    ref_subset: Vec<f32>,
    tar_subset: Vec<f32>,
    error: Vec<f32>,
    /// Six steepest-descent planes, each `nx * ny`.
    sd: [Vec<f32>; 6],
    hessian: [f32; 36],
    inv_hessian: [f32; 36],
    /// Working copy for the damped inverse; sized for the 12x12 case too so
    /// that one buffer type serves both correlators.
    scratch: [f32; 144],
    xl: Vec<f32>,
    yl: Vec<f32>,
}

impl Default for Iclm2D1Workspace {
    fn default() -> Self {
        Iclm2D1Workspace {
            nx: 0,
            ny: 0,
            ref_subset: Vec::new(),
            tar_subset: Vec::new(),
            error: Vec::new(),
            sd: Default::default(),
            hessian: [0.0; 36],
            inv_hessian: [0.0; 36],
            scratch: [0.0; 144],
            xl: Vec::new(),
            yl: Vec::new(),
        }
    }
}

impl Iclm2D1Workspace {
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

/// 1st-order IC-LM for 2D DIC.
pub struct Iclm2D1 {
    ref_img: Arc<Image2D>,
    tar_img: Arc<Image2D>,
    ref_grad: Gradient2D,
    tar_interp: Box<dyn Interpolation2D>,
    sizing: SubsetSizing,
    conv_criterion: f32,
    stop_condition: i32,
    speckle_radius: f32,
    damping: DampingParameter,
    ready: bool,
}

impl Iclm2D1 {
    /// Construct an IC-LM instance with the default damping.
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
        Ok(Iclm2D1 {
            ref_img,
            tar_img,
            ref_grad: Gradient2D::default(),
            tar_interp,
            sizing: SubsetSizing::Fixed { rx, ry },
            conv_criterion,
            stop_condition,
            speckle_radius: 4.0,
            damping: DampingParameter::default(),
            ready: false,
        })
    }

    /// Replace the target-image interpolator.
    pub fn set_interpolation(&mut self, interp: Box<dyn Interpolation2D>) {
        self.tar_interp = interp;
        self.ready = false;
    }

    /// Update the convergence criterion and iteration limit.
    pub fn set_iteration(&mut self, convergence: f32, max_iterations: i32) {
        self.conv_criterion = convergence;
        self.stop_condition = max_iterations;
    }

    /// Replace the damping constants.
    pub fn set_damping(&mut self, damping: DampingParameter) {
        self.damping = damping;
    }

    /// The current damping constants.
    pub fn damping(&self) -> DampingParameter {
        self.damping
    }

    /// Choose how the subset radius is picked per POI.
    pub fn set_sizing(&mut self, sizing: SubsetSizing) {
        self.sizing = sizing;
    }

    /// Speckle radius used by [`SubsetSizing::Auto`].
    pub fn set_speckle_radius(&mut self, r: f32) {
        self.speckle_radius = r;
    }

    /// Compute the reference gradients and the target interpolation table.
    pub fn prepare(&mut self) -> Result<()> {
        self.ref_grad = Gradient2D::compute(&self.ref_img);
        self.tar_interp.prepare();
        self.ready = true;
        Ok(())
    }

    /// The reference gradient map.
    pub fn reference_gradient(&self) -> &Gradient2D {
        &self.ref_grad
    }

    /// The target interpolator.
    pub fn interpolation(&self) -> &dyn Interpolation2D {
        self.tar_interp.as_ref()
    }

    /// The reference image.
    pub fn reference_image(&self) -> &Arc<Image2D> {
        &self.ref_img
    }

    /// The target image.
    pub fn target_image(&self) -> &Arc<Image2D> {
        &self.tar_img
    }

    fn correlate(
        &self,
        poi: &mut Poi2D,
        rx: i32,
        ry: i32,
        ws: &mut Iclm2D1Workspace,
        center: Point2D,
    ) {
        let nx = (2 * rx + 1) as usize;
        let ny = (2 * ry + 1) as usize;
        ws.ensure(nx, ny);

        let (img_w, _img_h) = self.ref_img.dims();
        let cx = center.x as i32;
        let cy = center.y as i32;
        let grad_w = self.ref_grad.width;

        // --- reference subset -------------------------------------------------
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

        // --- steepest-descent image + Hessian --------------------------------
        {
            let Iclm2D1Workspace {
                sd: planes,
                xl,
                yl,
                hessian,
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
            sd::hessian_from_sd(planes, 6, hessian);
        }

        // --- iterate ----------------------------------------------------------
        let p_initial = AffineWarp2D::from_params(poi.deformation.first_order());
        let mut p = p_initial;
        // See `subset_centre`: the lattice belongs on the reference slice's
        // centre, not on the POI's fractional location.
        let anchor = subset_centre(center);
        let rx2 = (rx * rx) as f32;
        let ry2 = (ry * ry) as f32;
        let ref_norm_sq = ref_norm * ref_norm;

        let mut damping = Damping::new(self.damping);
        let mut iteration = 0i32;
        let mut dp_norm: f32;
        let mut znssd: f32;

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
            let tar_norm = simd::zero_mean_in_place(&mut ws.tar_subset);
            if tar_norm <= 1e-12 {
                poi.result.zncc = ZNCC_OUT_OF_BOUNDS;
                return;
            }
            let scale = ref_norm / tar_norm;
            simd::scaled_diff(&ws.tar_subset, scale, &ws.ref_subset, &mut ws.error);
            znssd = simd::sum_sq(&ws.error) / ref_norm_sq;

            // The damping is seeded once, from the error of the initial guess.
            if iteration == 1 {
                damping.seed(znssd);
            }

            if !damped_inverse(
                &ws.hessian,
                6,
                damping.lambda(),
                &mut ws.scratch,
                &mut ws.inv_hessian,
            ) {
                poi.result.zncc = ZNCC_NAN;
                return;
            }

            let mut numerator = [0.0f32; 6];
            for (i, n) in numerator.iter_mut().enumerate() {
                *n = simd::dot(&ws.sd[i], &ws.error);
            }
            let mut dp = [0.0f32; 6];
            linalg::mat_vec_square(6, &ws.inv_hessian, &numerator, &mut dp);

            // Apply the step only if it improved the error; otherwise the
            // larger lambda on the next pass produces a retry from the same
            // warp.
            if damping.update(znssd) {
                let increment = AffineWarp2D::from_params(dp);
                if !p.compose_inverse(&increment) {
                    poi.result.zncc = ZNCC_NAN;
                    return;
                }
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
}

impl Dic2D for Iclm2D1 {
    type Workspace = Iclm2D1Workspace;

    fn workspace(&self) -> Self::Workspace {
        Iclm2D1Workspace::default()
    }

    fn compute(&self, poi: &mut Poi2D, ws: &mut Self::Workspace) {
        debug_assert!(self.ready, "Iclm2D1::prepare() was not called");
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

        let center = poi.location;
        self.correlate(poi, rx, ry, ws, center);
    }

    fn name(&self) -> &'static str {
        "iclm2d1"
    }
}

// ---------------------------------------------------------------------------
// 2nd-order 2D
// ---------------------------------------------------------------------------

/// Scratch space for [`Iclm2D2`].
#[derive(Debug, Clone)]
pub struct Iclm2D2Workspace {
    nx: usize,
    ny: usize,
    ref_subset: Vec<f32>,
    tar_subset: Vec<f32>,
    error: Vec<f32>,
    sd: [Vec<f32>; 12],
    hessian: [f32; 144],
    inv_hessian: [f32; 144],
    scratch: [f32; 144],
    xl: Vec<f32>,
    yl: Vec<f32>,
}

impl Default for Iclm2D2Workspace {
    fn default() -> Self {
        Iclm2D2Workspace {
            nx: 0,
            ny: 0,
            ref_subset: Vec::new(),
            tar_subset: Vec::new(),
            error: Vec::new(),
            sd: Default::default(),
            hessian: [0.0; 144],
            inv_hessian: [0.0; 144],
            scratch: [0.0; 144],
            xl: Vec::new(),
            yl: Vec::new(),
        }
    }
}

impl Iclm2D2Workspace {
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

/// 2nd-order IC-LM for 2D DIC.
pub struct Iclm2D2 {
    ref_img: Arc<Image2D>,
    tar_img: Arc<Image2D>,
    ref_grad: Gradient2D,
    tar_interp: Box<dyn Interpolation2D>,
    sizing: SubsetSizing,
    conv_criterion: f32,
    stop_condition: i32,
    speckle_radius: f32,
    damping: DampingParameter,
    ready: bool,
}

impl Iclm2D2 {
    /// Construct an IC-LM instance with the default damping.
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
        Ok(Iclm2D2 {
            ref_img,
            tar_img,
            ref_grad: Gradient2D::default(),
            tar_interp,
            sizing: SubsetSizing::Fixed { rx, ry },
            conv_criterion,
            stop_condition,
            speckle_radius: 4.0,
            damping: DampingParameter::default(),
            ready: false,
        })
    }

    /// Update the convergence criterion and iteration limit.
    pub fn set_iteration(&mut self, convergence: f32, max_iterations: i32) {
        self.conv_criterion = convergence;
        self.stop_condition = max_iterations;
    }

    /// Replace the damping constants.
    pub fn set_damping(&mut self, damping: DampingParameter) {
        self.damping = damping;
    }

    /// The current damping constants.
    pub fn damping(&self) -> DampingParameter {
        self.damping
    }

    /// Choose how the subset radius is picked per POI.
    pub fn set_sizing(&mut self, sizing: SubsetSizing) {
        self.sizing = sizing;
    }

    /// Speckle radius used by [`SubsetSizing::Auto`].
    pub fn set_speckle_radius(&mut self, r: f32) {
        self.speckle_radius = r;
    }

    /// Compute the reference gradients and the target interpolation table.
    pub fn prepare(&mut self) -> Result<()> {
        self.ref_grad = Gradient2D::compute(&self.ref_img);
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
}

impl Dic2D for Iclm2D2 {
    type Workspace = Iclm2D2Workspace;

    fn workspace(&self) -> Self::Workspace {
        Iclm2D2Workspace::default()
    }

    fn compute(&self, poi: &mut Poi2D, ws: &mut Self::Workspace) {
        debug_assert!(self.ready, "Iclm2D2::prepare() was not called");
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

        // --- reference subset -------------------------------------------------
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

        // --- steepest-descent image + Hessian --------------------------------
        {
            let Iclm2D2Workspace {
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

        // --- iterate ----------------------------------------------------------
        // Only the first-order terms of the incoming POI seed the warp; the
        // quadratic terms start at zero, exactly as in the reference
        // implementation.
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
        let ref_norm_sq = ref_norm * ref_norm;

        let mut damping = Damping::new(self.damping);
        let mut iteration = 0i32;
        let mut dp_norm: f32;
        let mut znssd: f32;

        loop {
            iteration += 1;

            // The quadratic warp is not affine, so the subset is resampled
            // eight locations at a time. the original implementation silently mixes the -1 the
            // interpolator returns into the subset here, which corrupts the mean
            // and the ZNSSD; rejecting the POI is strictly more useful than
            // returning a plausible-looking wrong number.
            if !crate::icgn::sample_quadratic_subset(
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
            znssd = simd::sum_sq(&ws.error) / ref_norm_sq;

            if iteration == 1 {
                damping.seed(znssd);
            }

            if !damped_inverse(
                &ws.hessian,
                12,
                damping.lambda(),
                &mut ws.scratch,
                &mut ws.inv_hessian,
            ) {
                poi.result.zncc = ZNCC_NAN;
                return;
            }

            let mut numerator = [0.0f32; 12];
            for (i, n) in numerator.iter_mut().enumerate() {
                *n = simd::dot(&ws.sd[i], &ws.error);
            }
            let mut dp = [0.0f32; 12];
            linalg::mat_vec_square(12, &ws.inv_hessian, &numerator, &mut dp);

            if damping.update(znssd) {
                let increment = QuadraticWarp2D::from_params(dp);
                if !p.compose_inverse(&increment) {
                    poi.result.zncc = ZNCC_NAN;
                    return;
                }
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

        // --- store ------------------------------------------------------------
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
        "iclm2d2"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::icgn::{Icgn2D1, Icgn2D2};
    use crate::testutil as tu;
    use hicorr_core::poi::grid_poi_2d;

    /// A speckle reference plus its sub-pixel translated target.
    fn translated(w: usize, h: usize, seed: u32, u: f32, v: f32) -> (Arc<Image2D>, Arc<Image2D>) {
        let r = Arc::new(tu::speckle_seeded(w, h, seed));
        let t = Arc::new(tu::translate_subpixel(&r, u, v).unwrap());
        (r, t)
    }

    /// Give every POI the integer-pixel guess an FFT-CC pass would produce.
    ///
    /// This matters: IC-GN's basin of convergence is only a couple of pixels
    /// wide, so seeding from zero would make a comparison test measure the
    /// fixture's speckle correlation length rather than the algorithm.  Real
    /// pipelines always run FFT-CC first.
    fn seed_with_fftcc(
        ref_img: Arc<Image2D>,
        tar_img: Arc<Image2D>,
        rx: i32,
        ry: i32,
        pois: &mut [Poi2D],
    ) {
        let mut fftcc = crate::fftcc::Fftcc2D::new(ref_img, tar_img, rx, ry).unwrap();
        fftcc.prepare().unwrap();
        fftcc.compute_all(pois);
    }

    /// On a pure translation, IC-LM must land on the same answer as IC-GN.
    #[test]
    fn first_order_agrees_with_icgn_on_a_subpixel_shift() {
        let (u, v) = (3.4f32, -2.6f32);
        let (ref_img, tar_img) = translated(192, 192, 11, u, v);

        let mut icgn = Icgn2D1::new(ref_img.clone(), tar_img.clone(), 20, 20, 1e-4, 30).unwrap();
        icgn.prepare().unwrap();
        let mut iclm = Iclm2D1::new(ref_img.clone(), tar_img.clone(), 20, 20, 1e-4, 30).unwrap();
        iclm.prepare().unwrap();

        let mut seeded = grid_poi_2d(40.0, 152.0, 28.0, 40.0, 152.0, 28.0);
        seed_with_fftcc(ref_img, tar_img, 20, 20, &mut seeded);
        let mut a = seeded.clone();
        let mut b = seeded;
        icgn.compute_all(&mut a);
        iclm.compute_all(&mut b);

        assert_eq!(a.len(), 25);
        let mut compared = 0;
        for (pa, pb) in a.iter().zip(b.iter()) {
            assert!(
                pa.result.zncc > 0.99,
                "IC-GN did not converge at ({}, {}): zncc = {}",
                pa.location.x,
                pa.location.y,
                pa.result.zncc
            );
            assert!(
                pb.result.zncc > 0.99,
                "IC-LM did not converge at ({}, {}): zncc = {}",
                pb.location.x,
                pb.location.y,
                pb.result.zncc
            );
            assert!(
                (pa.deformation.u - pb.deformation.u).abs() < 1e-3,
                "u differs at ({}, {}): {} vs {}",
                pa.location.x,
                pa.location.y,
                pa.deformation.u,
                pb.deformation.u
            );
            assert!((pa.deformation.v - pb.deformation.v).abs() < 1e-3);
            assert!((pa.deformation.ux - pb.deformation.ux).abs() < 1e-3);
            assert!((pa.deformation.vy - pb.deformation.vy).abs() < 1e-3);
            compared += 1;
        }
        assert_eq!(compared, 25);

        // And both must recover the imposed shift.
        for p in b.iter() {
            assert!(
                (p.deformation.u - u).abs() < 0.01,
                "u = {} at ({}, {})",
                p.deformation.u,
                p.location.x,
                p.location.y
            );
            assert!((p.deformation.v - v).abs() < 0.01);
        }
    }

    /// IC-LM's selling point: from an initial guess well outside IC-GN's basin
    /// the adaptive damping keeps the first step finite and still converges.
    ///
    /// The assertion is a *lower bound* against IC-GN rather than a fixed
    /// count, so it cannot go flaky if the fixture is retuned -- it can only
    /// fail if IC-LM genuinely stops being at least as robust as IC-GN.
    #[test]
    fn first_order_survives_a_poor_initial_guess() {
        let (u, v) = (4.0f32, 3.0f32);
        let (ref_img, tar_img) = translated(160, 160, 23, u, v);
        const RX: i32 = 22;

        let mut icgn = Icgn2D1::new(ref_img.clone(), tar_img.clone(), RX, RX, 1e-4, 50).unwrap();
        icgn.prepare().unwrap();
        let mut iclm = Iclm2D1::new(ref_img, tar_img, RX, RX, 1e-4, 50).unwrap();
        iclm.prepare().unwrap();

        // A guess that is 2 px off in both axes *and* has the wrong strain, so
        // the mismatch at the subset edge is closer to 3 px.
        let guess = || {
            let mut pois = grid_poi_2d(48.0, 112.0, 32.0, 48.0, 112.0, 32.0);
            for p in pois.iter_mut() {
                p.deformation.u = 2.0;
                p.deformation.v = 1.0;
                p.deformation.ux = 0.02;
                p.deformation.uy = -0.02;
                p.deformation.vx = 0.015;
                p.deformation.vy = -0.025;
            }
            pois
        };

        let mut a = guess();
        let mut b = guess();
        icgn.compute_all(&mut a);
        iclm.compute_all(&mut b);

        let converged = |pois: &[Poi2D]| {
            pois.iter()
                .filter(|p| p.result.zncc > 0.99)
                .filter(|p| {
                    (p.deformation.u - u).abs() < 0.02 && (p.deformation.v - v).abs() < 0.02
                })
                .count()
        };
        let n_icgn = converged(&a);
        let n_iclm = converged(&b);
        assert_eq!(b.len(), 9);
        assert!(
            n_iclm >= n_icgn,
            "IC-LM converged on {n_iclm}/9 POIs, IC-GN on {n_icgn}/9"
        );
        assert_eq!(
            n_iclm, 9,
            "IC-LM only converged on {n_iclm}/9 POIs (IC-GN: {n_icgn}/9)"
        );
    }

    /// Heavier damping must never make things worse: with a huge `lambda` the
    /// first step is tiny, so the iteration is slower but still monotone.
    #[test]
    fn strong_damping_still_converges() {
        let (u, v) = (2.2f32, 1.7f32);
        let (ref_img, tar_img) = translated(128, 128, 31, u, v);

        let mut iclm = Iclm2D1::new(ref_img, tar_img, 18, 18, 1e-4, 60).unwrap();
        iclm.set_damping(DampingParameter::new(1e6, 0.1, 10.0));
        iclm.prepare().unwrap();

        let mut pois = grid_poi_2d(40.0, 88.0, 48.0, 40.0, 88.0, 48.0);
        iclm.compute_all(&mut pois);
        let p = &pois[0];
        assert!(p.result.zncc > 0.99, "zncc = {}", p.result.zncc);
        assert!(
            (p.deformation.u - u).abs() < 0.05,
            "u = {}",
            p.deformation.u
        );
        assert!(
            (p.deformation.v - v).abs() < 0.05,
            "v = {}",
            p.deformation.v
        );
    }

    /// 2nd-order IC-LM must recover an affine field and agree with IC-GN.
    #[test]
    fn second_order_agrees_with_icgn() {
        let ref_img = Arc::new(tu::speckle_seeded(192, 192, 47));
        // Affine warp: u = 2 + 0.01x - 0.004y, v = -1 + 0.003x + 0.008y.
        let tar_img =
            Arc::new(tu::affine_subpixel(&ref_img, 2.0, 0.01, -0.004, -1.0, 0.003, 0.008).unwrap());

        let mut icgn = Icgn2D2::new(ref_img.clone(), tar_img.clone(), 22, 22, 1e-4, 40).unwrap();
        icgn.prepare().unwrap();
        let mut iclm = Iclm2D2::new(ref_img, tar_img, 22, 22, 1e-4, 40).unwrap();
        iclm.prepare().unwrap();

        let mut a = grid_poi_2d(48.0, 144.0, 32.0, 48.0, 144.0, 32.0);
        let mut b = a.clone();
        icgn.compute_all(&mut a);
        iclm.compute_all(&mut b);

        let mut compared = 0;
        for (pa, pb) in a.iter().zip(b.iter()) {
            if pa.result.zncc < 0.0 || pb.result.zncc < 0.0 {
                continue;
            }
            assert!(
                (pa.deformation.u - pb.deformation.u).abs() < 5e-3,
                "u differs at ({}, {}): {} vs {}",
                pa.location.x,
                pa.location.y,
                pa.deformation.u,
                pb.deformation.u
            );
            assert!((pa.deformation.ux - pb.deformation.ux).abs() < 5e-3);
            assert!((pa.deformation.uy - pb.deformation.uy).abs() < 5e-3);
            assert!((pa.deformation.v - pb.deformation.v).abs() < 5e-3);
            compared += 1;
        }
        assert!(compared >= 16, "only {compared} POIs were comparable");

        // And the affine field itself must come out right.
        let mid = &b[b.len() / 2];
        assert!(mid.result.zncc > 0.99, "zncc = {}", mid.result.zncc);
        assert!(
            (mid.deformation.ux - 0.01).abs() < 2e-3,
            "ux = {}",
            mid.deformation.ux
        );
        assert!(
            (mid.deformation.vy - 0.008).abs() < 2e-3,
            "vy = {}",
            mid.deformation.vy
        );
    }

    /// Boundary POIs must be rejected with the out-of-bounds sentinel, and an
    /// already-failed POI must keep its sentinel.
    #[test]
    fn boundary_and_failed_pois_are_rejected() {
        let (ref_img, tar_img) = translated(96, 96, 59, 1.0, 1.0);

        let mut iclm = Iclm2D1::new(ref_img.clone(), tar_img.clone(), 16, 16, 1e-4, 20).unwrap();
        iclm.prepare().unwrap();
        let mut ws = iclm.workspace();

        let mut p = Poi2D::new(8.0, 48.0);
        iclm.compute(&mut p, &mut ws);
        assert_eq!(p.result.zncc, ZNCC_OUT_OF_BOUNDS);

        let mut p = Poi2D::new(48.0, 48.0);
        p.result.zncc = -1.0;
        iclm.compute(&mut p, &mut ws);
        assert_eq!(p.result.zncc, -1.0, "a failed POI must keep its sentinel");

        // A 2nd-order instance over the same pair, to cover that path too.
        let mut iclm2 = Iclm2D2::new(ref_img, tar_img, 16, 16, 1e-4, 20).unwrap();
        iclm2.prepare().unwrap();
        let mut ws2 = iclm2.workspace();
        let mut p = Poi2D::new(90.0, 48.0);
        iclm2.compute(&mut p, &mut ws2);
        assert_eq!(p.result.zncc, ZNCC_OUT_OF_BOUNDS);
    }

    /// The parallel and serial paths must agree exactly, since the workspace
    /// is the only per-thread state.
    #[test]
    fn parallel_and_serial_agree() {
        let (ref_img, tar_img) = translated(192, 192, 71, 2.5, 3.5);

        let mut iclm = Iclm2D1::new(ref_img, tar_img, 18, 18, 1e-4, 30).unwrap();
        iclm.prepare().unwrap();

        let mut serial = grid_poi_2d(32.0, 160.0, 16.0, 32.0, 160.0, 16.0);
        let mut parallel = serial.clone();
        let mut ws = iclm.workspace();
        for p in serial.iter_mut() {
            iclm.compute(p, &mut ws);
        }
        iclm.compute_all(&mut parallel);

        for (a, b) in serial.iter().zip(parallel.iter()) {
            assert_eq!(a.result.zncc, b.result.zncc);
            assert_eq!(a.result.iteration, b.result.iteration);
            assert_eq!(a.deformation.u, b.deformation.u);
            assert_eq!(a.deformation.v, b.deformation.v);
        }
    }
}
