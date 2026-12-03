//! Forward-additive Gauss-Newton correlation (the classic Newton-Raphson
//! scheme of Bruck et al., *Exp. Mech.* **29**:261-267, 1989).
//!
//! # Why this is slower than IC-GN
//!
//! The shape function acts on the *target* image, so every iteration has to
//!
//! 1. resample the warped target subset **and** the two components of the target
//!    gradient at the warped coordinates (three interpolations per pixel, not
//!    one), and
//! 2. rebuild the steepest-descent image and its 6x6 Hessian from those
//!    gradients, then invert the Hessian again.
//!
//! IC-GN hoists all of that out of the loop: the reference subset and its
//! gradients never change, so the Hessian is inverted once per POI.  FA-GN is
//! kept here for completeness and for reproducing published FA-GN results; new
//! work should use [`crate::icgn::Icgn2D1`].
//!
//! The extra cost is why [`Nr2D1::prepare`] allocates three B-spline prefilter
//! tables (target intensity, target dI/dx, target dI/dy) instead of one.

use crate::config::{check_pair_2d, subset_centre, Dic2D, SubsetSizing};
use crate::sd;
use hicorr_core::deformation::AffineWarp2D;
use hicorr_core::error::{CorrError, Result};
use hicorr_core::gradient::Gradient2D;
use hicorr_core::image::Image2D;
use hicorr_core::interp::{Bspline2D, Interpolation2D};
use hicorr_core::linalg;
use hicorr_core::poi::{Poi2D, ZNCC_FEATURE_INSUFFICIENT, ZNCC_NAN, ZNCC_NOT_CONVERGED};
use hicorr_core::point::Point2D;
use hicorr_core::simd;
use std::sync::Arc;

/// Scratch space for one worker thread of [`Nr2D1`].
#[derive(Debug, Clone)]
pub struct Nr2D1Workspace {
    nx: usize,
    ny: usize,
    ref_subset: Vec<f32>,
    tar_subset: Vec<f32>,
    tar_grad_x: Vec<f32>,
    tar_grad_y: Vec<f32>,
    error: Vec<f32>,
    sd: [Vec<f32>; 6],
    hessian: [f32; 36],
    inv_hessian: [f32; 36],
    xl: Vec<f32>,
    yl: Vec<f32>,
}

impl Default for Nr2D1Workspace {
    fn default() -> Self {
        Nr2D1Workspace {
            nx: 0,
            ny: 0,
            ref_subset: Vec::new(),
            tar_subset: Vec::new(),
            tar_grad_x: Vec::new(),
            tar_grad_y: Vec::new(),
            error: Vec::new(),
            sd: Default::default(),
            hessian: [0.0; 36],
            inv_hessian: [0.0; 36],
            xl: Vec::new(),
            yl: Vec::new(),
        }
    }
}

impl Nr2D1Workspace {
    fn ensure(&mut self, nx: usize, ny: usize) {
        if self.nx == nx && self.ny == ny {
            return;
        }
        self.nx = nx;
        self.ny = ny;
        let n = nx * ny;
        self.ref_subset.resize(n, 0.0);
        self.tar_subset.resize(n, 0.0);
        self.tar_grad_x.resize(n, 0.0);
        self.tar_grad_y.resize(n, 0.0);
        self.error.resize(n, 0.0);
        for plane in self.sd.iter_mut() {
            plane.resize(n, 0.0);
        }
        self.xl.clear();
        self.xl.extend((0..nx).map(|i| i as f32 - (nx / 2) as f32));
        self.yl.clear();
        self.yl.extend((0..ny).map(|j| j as f32 - (ny / 2) as f32));
    }
}

/// Forward-additive Gauss-Newton (Newton-Raphson) for 2D DIC.
pub struct Nr2D1 {
    ref_img: Arc<Image2D>,
    tar_img: Arc<Image2D>,
    /// Interpolator over the target intensity.
    tar_interp: Box<dyn Interpolation2D>,
    /// Interpolator over the target dI/dx map.
    tar_interp_x: Box<dyn Interpolation2D>,
    /// Interpolator over the target dI/dy map.
    tar_interp_y: Box<dyn Interpolation2D>,
    sizing: SubsetSizing,
    conv_criterion: f32,
    stop_condition: i32,
    speckle_radius: f32,
    ready: bool,
}

impl Nr2D1 {
    /// Construct with fixed subset radii.
    pub fn new(
        ref_img: Arc<Image2D>,
        tar_img: Arc<Image2D>,
        rx: i32,
        ry: i32,
        conv_criterion: f32,
        stop_condition: i32,
    ) -> Result<Self> {
        check_pair_2d(&ref_img, &tar_img)?;
        if rx < 1 || ry < 1 {
            return Err(CorrError::InvalidSubset { rx, ry });
        }
        let i0 = Box::new(Bspline2D::new(tar_img.clone()));
        let i1 = Box::new(Bspline2D::new(tar_img.clone()));
        let i2 = Box::new(Bspline2D::new(tar_img.clone()));
        Ok(Nr2D1 {
            ref_img,
            tar_img,
            tar_interp: i0,
            tar_interp_x: i1,
            tar_interp_y: i2,
            sizing: SubsetSizing::Fixed { rx, ry },
            conv_criterion,
            stop_condition,
            speckle_radius: 4.0,
            ready: false,
        })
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
    pub fn set_speckle_radius(&mut self, r: f32) {
        self.speckle_radius = r;
    }

    /// Build the target gradient maps and the three interpolation tables.
    pub fn prepare(&mut self) -> Result<()> {
        let grad = Gradient2D::compute(&self.tar_img);
        let (w, h) = self.tar_img.dims();

        // `Bspline2D` borrows its image, so the gradient planes have to be
        // materialised as images first.
        let gx = Image2D::from_vec(w, h, grad.gx.clone())?;
        let gy = Image2D::from_vec(w, h, grad.gy.clone())?;

        self.tar_interp = Box::new(Bspline2D::new(self.tar_img.clone()));
        self.tar_interp_x = Box::new(Bspline2D::new(Arc::new(gx)));
        self.tar_interp_y = Box::new(Bspline2D::new(Arc::new(gy)));

        self.tar_interp.prepare();
        self.tar_interp_x.prepare();
        self.tar_interp_y.prepare();
        self.ready = true;
        Ok(())
    }

    /// The reference image.
    pub fn reference_image(&self) -> &Arc<Image2D> {
        &self.ref_img
    }

    /// The target image.
    pub fn target_image(&self) -> &Arc<Image2D> {
        &self.tar_img
    }

    fn correlate(&self, poi: &mut Poi2D, rx: i32, ry: i32, ws: &mut Nr2D1Workspace) {
        let nx = (2 * rx + 1) as usize;
        let ny = (2 * ry + 1) as usize;
        ws.ensure(nx, ny);

        let (img_w, _) = self.ref_img.dims();
        let center = poi.location;
        let r0 = (center.y - ry as f32) as i32;
        let c0 = (center.x - rx as f32) as i32;

        // Reference subset: copied once, never touched again.
        {
            let src = self.ref_img.as_slice();
            for r in 0..ny {
                let row = (r0 + r as i32) as usize * img_w;
                let dst = &mut ws.ref_subset[r * nx..(r + 1) * nx];
                let s = row + c0 as usize;
                dst.copy_from_slice(&src[s..s + nx]);
            }
        }
        let ref_norm = simd::zero_mean_in_place(&mut ws.ref_subset);
        if ref_norm <= 1e-12 {
            poi.result.zncc = ZNCC_FEATURE_INSUFFICIENT;
            return;
        }

        let p_initial = AffineWarp2D::from_params(poi.deformation.first_order());
        let mut p = p_initial;
        // See `subset_centre`: the lattice belongs on the reference slice's
        // centre, not on the POI's fractional location.
        let anchor = subset_centre(center);

        let rx2 = (rx * rx) as f32;
        let ry2 = (ry * ry) as f32;
        let mut iteration = 0i32;
        let mut dp_norm: f32;
        let mut znssd: f32;

        loop {
            iteration += 1;

            // --- resample the warped target subset and its gradients ---------
            {
                let xl = &ws.xl[..nx];
                let yl = &ws.yl[..ny];
                let tar = &mut ws.tar_subset;
                let gx = &mut ws.tar_grad_x;
                let gy = &mut ws.tar_grad_y;
                for (r, &yl_v) in yl.iter().enumerate() {
                    let base = r * nx;
                    let end = base + nx;
                    let (tar_row, gx_row, gy_row) =
                        (&mut tar[base..end], &mut gx[base..end], &mut gy[base..end]);
                    for (c, &xl_v) in xl.iter().enumerate() {
                        let w = p.warp_point(xl_v, yl_v);
                        let px = anchor.x + w.x;
                        let py = anchor.y + w.y;
                        tar_row[c] = self.tar_interp.sample(px, py);
                        gx_row[c] = self.tar_interp_x.sample(px, py);
                        gy_row[c] = self.tar_interp_y.sample(px, py);
                    }
                }
            }

            let tar_norm = simd::zero_mean_in_place(&mut ws.tar_subset);
            if tar_norm <= 1e-12 {
                poi.result.zncc = ZNCC_FEATURE_INSUFFICIENT;
                return;
            }

            // --- steepest-descent image and Hessian, rebuilt every iteration ---
            {
                let sd = &mut ws.sd;
                let gx = &ws.tar_grad_x;
                let gy = &ws.tar_grad_y;
                let xl = &ws.xl[..nx];
                let yl = &ws.yl[..ny];
                for (r, &yl_v) in yl.iter().enumerate() {
                    let base = r * nx;
                    for (c, &xl_v) in xl.iter().enumerate() {
                        let i = base + c;
                        let vx = gx[i];
                        let vy = gy[i];
                        sd[0][i] = vx;
                        sd[1][i] = vx * xl_v;
                        sd[2][i] = vx * yl_v;
                        sd[3][i] = vy;
                        sd[4][i] = vy * xl_v;
                        sd[5][i] = vy * yl_v;
                    }
                }
            }
            sd::hessian_from_sd(&ws.sd, 6, &mut ws.hessian);
            ws.inv_hessian = match linalg::sym6_inverse(&ws.hessian) {
                Some(v) => v,
                None => {
                    poi.result.zncc = ZNCC_NAN;
                    return;
                }
            };

            // --- error image and ZNSSD ---------------------------------------
            let scale = tar_norm / ref_norm;
            simd::scaled_diff(&ws.ref_subset, scale, &ws.tar_subset, &mut ws.error);
            znssd = simd::sum_sq(&ws.error) / (tar_norm * tar_norm);

            let mut numerator = [0.0f32; 6];
            for (i, n) in numerator.iter_mut().enumerate() {
                *n = simd::dot(&ws.sd[i], &ws.error);
            }
            let mut dp = [0.0f32; 6];
            linalg::mat_vec_square(6, &ws.inv_hessian, &numerator, &mut dp);

            // Additive update: p <- p + dp.
            p.u += dp[0];
            p.ux += dp[1];
            p.uy += dp[2];
            p.v += dp[3];
            p.vx += dp[4];
            p.vy += dp[5];
            p.set_warp();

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

        poi.deformation.set_first_order(p.params());
        poi.result.u0 = p_initial.u;
        poi.result.v0 = p_initial.v;
        poi.result.zncc = 0.5 * (2.0 - znssd);
        poi.result.iteration = iteration as f32;
        poi.result.convergence = dp_norm;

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

impl Dic2D for Nr2D1 {
    type Workspace = Nr2D1Workspace;

    fn workspace(&self) -> Self::Workspace {
        Nr2D1Workspace::default()
    }

    fn compute(&self, poi: &mut Poi2D, ws: &mut Self::Workspace) {
        debug_assert!(self.ready, "Nr2D1::prepare() was not called");
        let (rx, ry) = self.sizing.resolve_2d(poi, self.speckle_radius);
        if rx < 1 || ry < 1 {
            poi.result.zncc = ZNCC_FEATURE_INSUFFICIENT;
            return;
        }
        let (img_w, img_h) = self.ref_img.dims();
        let (w, h) = (img_w as f32, img_h as f32);
        let d = &poi.deformation;

        // The original implementation's rejection rule, including the `zncc < -1` pass-through.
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
            poi.result.zncc = if poi.result.zncc < -1.0 {
                poi.result.zncc
            } else {
                ZNCC_FEATURE_INSUFFICIENT
            };
            return;
        }

        let center = poi.location;
        let saved = poi.location;
        let _ = center;
        self.correlate(poi, rx, ry, ws);
        poi.location = saved;
        poi.subset_radius = Point2D::new(rx as f32, ry as f32);
    }

    fn name(&self) -> &'static str {
        "nr2d1"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fftcc::Fftcc2D;
    use crate::icgn::Icgn2D1;
    use crate::testutil::{speckle, translate};

    fn pofs() -> Vec<Poi2D> {
        hicorr_core::poi::grid_poi_2d(30.0, 130.0, 20.0, 30.0, 130.0, 20.0)
    }

    #[test]
    fn recovers_an_integer_shift() {
        let r = Arc::new(speckle(160, 160));
        let t = Arc::new(translate(&r, 3, -2));

        let mut nr = Nr2D1::new(r.clone(), t.clone(), 20, 20, 1e-4, 20).unwrap();
        nr.prepare().unwrap();

        let mut pois = pofs();
        let fftcc = Fftcc2D::new(r, t, 20, 20).unwrap();
        fftcc.compute_all(&mut pois);
        nr.compute_all(&mut pois);

        for p in &pois {
            assert!(
                (p.deformation.u - 3.0).abs() < 0.02,
                "u = {} at ({}, {})",
                p.deformation.u,
                p.x(),
                p.y()
            );
            assert!(
                (p.deformation.v + 2.0).abs() < 0.02,
                "v = {}",
                p.deformation.v
            );
            assert!(p.result.zncc > 0.99, "zncc = {}", p.result.zncc);
        }
    }

    #[test]
    fn agrees_with_icgn_on_a_subpixel_shift() {
        let r = Arc::new(speckle(160, 160));
        let t = Arc::new(crate::testutil::translate_subpixel(&r, 2.35, -1.7).unwrap());

        let mut icgn = Icgn2D1::new(r.clone(), t.clone(), 20, 20, 1e-4, 20).unwrap();
        icgn.prepare().unwrap();
        let mut nr = Nr2D1::new(r.clone(), t.clone(), 20, 20, 1e-4, 20).unwrap();
        nr.prepare().unwrap();

        let mut a = pofs();
        let mut b = pofs();
        let fftcc = Fftcc2D::new(r, t, 20, 20).unwrap();
        fftcc.compute_all(&mut a);
        fftcc.compute_all(&mut b);

        icgn.compute_all(&mut a);
        nr.compute_all(&mut b);

        for (pa, pb) in a.iter().zip(b.iter()) {
            assert!(
                (pa.deformation.u - 2.35).abs() < 0.02,
                "icgn u = {}",
                pa.deformation.u
            );
            assert!(
                (pb.deformation.u - 2.35).abs() < 0.02,
                "nr u = {}",
                pb.deformation.u
            );
            // The two schemes solve the same normal equations, so they must land
            // on the same answer to within the convergence tolerance.
            assert!(
                (pa.deformation.u - pb.deformation.u).abs() < 0.01,
                "u: icgn {} vs nr {}",
                pa.deformation.u,
                pb.deformation.u
            );
            assert!((pa.deformation.v - pb.deformation.v).abs() < 0.01);
        }
    }

    #[test]
    fn boundary_pois_are_rejected_with_the_feature_sentinel() {
        let r = Arc::new(speckle(64, 64));
        let t = r.clone();
        let mut nr = Nr2D1::new(r, t, 16, 16, 1e-4, 20).unwrap();
        nr.prepare().unwrap();

        let mut poi = Poi2D::new(8.0, 8.0);
        nr.compute_one(&mut poi);
        assert_eq!(poi.result.zncc, ZNCC_FEATURE_INSUFFICIENT);
    }

    #[test]
    fn an_already_failed_poi_keeps_its_sentinel() {
        let r = Arc::new(speckle(64, 64));
        let t = r.clone();
        let mut nr = Nr2D1::new(r, t, 16, 16, 1e-4, 20).unwrap();
        nr.prepare().unwrap();

        let mut poi = Poi2D::new(8.0, 8.0);
        poi.result.zncc = -3.0;
        nr.compute_one(&mut poi);
        assert_eq!(poi.result.zncc, -3.0);
    }
}
