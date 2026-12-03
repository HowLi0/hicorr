//! The non-linear least-squares step that both calibration solvers share.
//!
//! # Why this is one function and not two
//!
//! Single-camera calibration refines ten intrinsics and one pose per view;
//! stereo calibration refines twenty intrinsics, one relative pose, and one pose
//! per view.  The parameter vectors are different sizes and mean different
//! things, and it is tempting to write the loop twice.  Everything *subtle* about
//! the loop is identical in the two cases, though, and every one of those details
//! was arrived at by measuring:
//!
//! * the normal equations are `f64` (see below);
//! * damping is Marquardt's `lambda * diag(J^T J)`, not `lambda * I`;
//! * the Jacobian is by **central** differences with a **relative** step;
//! * a parameter with no curvature is an error, not a zero step;
//! * a rejected step multiplies lambda by ten and is retried, an accepted one
//!   divides it by three.
//!
//! A second copy would drift from the first on the first bug fix, and the
//! difference would be invisible until someone compared two calibrations that
//! disagreed.  The residual function is the part that differs, so the residual
//! function is the parameter.

use hicorr_core::error::{CorrError, Result};
use hicorr_core::linalg::sym_solve_f64;
use rayon::prelude::*;

/// How much a single bad observation is allowed to move the fit.
///
/// Least squares has a breakdown point of zero: one grossly wrong correspondence
/// -- a mis-detected target dot, a pose shot through a reflection -- pulls the
/// whole solution, and with twenty-odd parameters there is nothing in the
/// residuals to show it happened. A forty-pose industrial calibration routinely
/// contains one or two such frames, and the usual response ("shoot it again")
/// is only possible if the solver says which frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RobustLoss {
    /// Plain least squares. What the closed form and every textbook use.
    None,
    /// Huber, applied by iteratively reweighted least squares.
    ///
    /// Residuals inside `k` robust standard deviations keep unit weight; beyond
    /// that the weight falls as `k sigma / |r|`, so a residual ten times the
    /// noise floor counts one tenth as much instead of a hundred times as much
    /// in the sum of squares. `k = 1.345` is the value that makes the estimator
    /// 95 % efficient against clean Gaussian noise, which is why it is the
    /// default everywhere this is used.
    Huber {
        /// Threshold in robust standard deviations.
        k: f64,
    },
}

impl Default for RobustLoss {
    fn default() -> Self {
        RobustLoss::Huber { k: 1.345 }
    }
}

/// How the non-linear refinement behaves.
#[derive(Debug, Clone, Copy)]
pub struct RefineOptions {
    /// Upper bound on outer iterations.
    pub max_iterations: usize,
    /// Stop once a step moves every parameter by less than this.
    pub tolerance: f64,
    /// How a bad observation is down-weighted.
    pub robust: RobustLoss,
}

impl Default for RefineOptions {
    fn default() -> Self {
        RefineOptions {
            max_iterations: 60,
            tolerance: 1e-9,
            robust: RobustLoss::default(),
        }
    }
}

/// Robust standard deviation of a residual vector, from its median absolute
/// deviation.
///
/// The `1.4826` makes it agree with the ordinary standard deviation on clean
/// Gaussian data, so a threshold expressed in these units means what a reader
/// expects. The median is used rather than the mean because the mean is exactly
/// what a single outlier destroys.
pub fn robust_sigma(r: &[f64]) -> f64 {
    if r.is_empty() {
        return 0.0;
    }
    let mut a: Vec<f64> = r.iter().map(|v| v.abs()).collect();
    a.sort_by(f64::total_cmp);
    let median = if a.len() % 2 == 0 {
        0.5 * (a[a.len() / 2 - 1] + a[a.len() / 2])
    } else {
        a[a.len() / 2]
    };
    1.4826 * median
}

/// The IRLS weight of every residual under a loss function.
///
/// Returns one weight per residual, in `[0, 1]`. `None` means plain least
/// squares, which is the same as every weight being one.
pub fn loss_weights(r: &[f64], loss: RobustLoss) -> Vec<f64> {
    match loss {
        RobustLoss::None => vec![1.0; r.len()],
        RobustLoss::Huber { k } => {
            let sigma = robust_sigma(r);
            if !(sigma > 0.0) {
                return vec![1.0; r.len()];
            }
            let cut = k * sigma;
            r.iter()
                .map(|v| {
                    let a = v.abs();
                    if a <= cut {
                        1.0
                    } else {
                        cut / a
                    }
                })
                .collect()
        }
    }
}

/// Which calibration parameters the refinement may move.
///
/// The names follow OpenCV's `CALIB_*` flags, because that is the vocabulary the
/// field uses and the one a user arrives with. Everything defaults to *refine*,
/// which is OpenCV's own default and the right one for a lens whose distortion
/// the data has not measured before; the flags exist because a planar target
/// trades parameters against each other, and the standard remedy is to hold the
/// one you trust. A principal point that has been measured on a grid, a lens
/// whose k3 the vendor published, a tangential term a centred lens does not
/// have -- those are held, and the rest are solved for.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CalibOptions {
    /// `CALIB_FIX_PRINCIPAL_POINT`.
    pub fix_principal_point: bool,
    /// Pin the principal point at a sensor coordinate, in pixels, and hold it
    /// there.
    ///
    /// Not the same statement as [`Self::fix_principal_point`], which freezes
    /// whatever the closed form produced.  On a narrow-angle lens the closed
    /// form has almost no leverage on the centre -- an eleven-degree field puts
    /// the whole sensor within a few degrees of the axis, so a small angular
    /// error anywhere else moves `cx` by hundreds of pixels -- and the estimate
    /// drifts to absorb errors that have nothing to do with the centre.  A lens
    /// built on centre has its principal point at the sensor centre, and saying
    /// so is both stronger and truer than letting a weak fit decide.
    ///
    /// Measured on the DIC Challenge stereo sample: `fix_principal_point` alone
    /// left `cx` at 874 px on a 2448-wide sensor.
    pub principal_point: Option<(f32, f32)>,
    /// `CALIB_FIX_FOCAL_LENGTH`.
    pub fix_focal_length: bool,
    /// `CALIB_FIX_SKEW`: `fs` stays where the closed form put it.
    pub fix_skew: bool,
    /// `CALIB_FIX_K1`.
    pub fix_k1: bool,
    /// `CALIB_FIX_K2`.
    pub fix_k2: bool,
    /// `CALIB_FIX_K3`.
    pub fix_k3: bool,
    /// `CALIB_ZERO_TANGENT_DIST`: `p1` and `p2` are held at zero, not at their
    /// starting value -- a centred lens has no tangential distortion, and
    /// letting the solver put a small number there costs it a degree of freedom
    /// that trades against the principal point.
    pub zero_tangential_dist: bool,
}

impl Default for CalibOptions {
    fn default() -> Self {
        CalibOptions {
            fix_principal_point: false,
            principal_point: None,
            fix_focal_length: false,
            fix_skew: false,
            fix_k1: false,
            fix_k2: false,
            fix_k3: false,
            zero_tangential_dist: false,
        }
    }
}

impl CalibOptions {
    /// Which entries of an intrinsics block are held.
    ///
    /// The block is `[fx fy fs cx cy k1 k2 k3 p1 p2]`, repeated once per camera,
    /// so the mask is the same ten entries `cameras` times. Poses are never in
    /// the mask: a calibration with a held pose is a different statement about
    /// the data, and nobody asks for it.
    pub fn fixed(&self, cameras: usize) -> Vec<bool> {
        // A pinned centre is a held centre: `refine` writes the pin into the
        // intrinsics before the mask is used, so holding it is what keeps it
        // there.
        let hold_centre = self.fix_principal_point || self.principal_point.is_some();
        // `[fx, fy, cx, cy, k1, k2, p1, p2, k3, fs]`: `calibrateCamera`'s order
        // for the nine it refines, with the skew last.
        let held = [
            self.fix_focal_length, // fx
            self.fix_focal_length, // fy
            hold_centre,           // cx
            hold_centre,           // cy
            self.fix_k1,
            self.fix_k2,
            self.zero_tangential_dist, // p1
            self.zero_tangential_dist, // p2
            self.fix_k3,
            self.fix_skew, // fs
        ];
        (0..cameras).flat_map(|_| held.iter().copied()).collect()
    }
}

/// Minimise the sum of squares of `residuals` by Levenberg-Marquardt.
///
/// `residuals` maps a parameter vector to its residuals; the length of that
/// vector is what the cost is the mean square of, and it must be the same for
/// every parameter vector or the Jacobian is meaningless.
///
/// # Why the normal equations are `f64`
///
/// `J^T J` entries are sums of products of pixel-scale derivatives and reach
/// about `1e9`.  `f32` carries seven significant digits, so the *small*
/// eigenvalues -- the ones that decide the step direction for exactly the
/// parameters that are hardest to pin down -- lose almost all their precision.
///
/// # Why the damping is scaled
///
/// Levenberg's `lambda * I` assumes the parameters are commensurate.  Here they
/// are not: a focal length in the thousands against a distortion coefficient in
/// the hundredths.  Marquardt's `lambda * diag(J^T J)` damps each parameter in
/// proportion to how much the data says about it, which is what lets one
/// `lambda` serve both.
pub(crate) fn refine_least_squares(
    mut p: Vec<f64>,
    residuals: impl Fn(&[f64]) -> Vec<f64> + Sync,
    options: RefineOptions,
    fixed: &[bool],
) -> Result<Vec<f64>> {
    let n = p.len();
    // A held parameter is *out* of the system, not a zero row in it: a zero row
    // in a damped normal-equation system is a zero pivot, which the solver reads
    // as "raise lambda and try again" and then gives up on. Excluding it keeps
    // the same answer as a constrained solve and the same cost as an unconstrained
    // one.
    assert_eq!(fixed.len(), n, "the fixed mask must cover every parameter");
    let free: Vec<usize> = (0..n).filter(|&k| !fixed[k]).collect();
    let nf = free.len();
    if nf == 0 {
        return Err(CorrError::Degenerate(
            "every calibration parameter is held; there is nothing to solve for",
        ));
    }
    let mut r = residuals(&p);
    // Set at the top of every outer iteration, once the IRLS weights are known.
    let mut cost;
    let mut lambda = 1e-3f64;

    for _ in 0..options.max_iterations {
        // The IRLS weights come from the residuals at the start of the outer
        // iteration and are held fixed through the inner LM loop: the weights
        // define the cost, and the LM loop minimises that cost. Recomputing
        // them mid-step would make the accept/reject test compare two different
        // objectives.
        let w = loss_weights(&r, options.robust);
        cost = weighted_squares(&r, &w);

        // Central differences, one column per parameter.  A relative step keeps
        // the same accuracy on a parameter of size 1000 and one of size 0.01.
        //
        // The columns are independent and there are two hundred of them in a
        // stereo rig, each costing a full residual evaluation over every view --
        // which is why this loop, and not the linear algebra, is what made a
        // forty-seven-pose calibration take seventy seconds.  They are computed
        // in parallel; the arithmetic is unchanged, so the answer is too.
        let columns: Vec<Vec<f64>> = free
            .par_iter()
            .map(|&k| {
                let h = 1e-6 * (1.0 + p[k].abs());
                let mut plus = p.clone();
                plus[k] += h;
                let rp = residuals(&plus);
                let mut minus = p.clone();
                minus[k] -= h;
                let rm = residuals(&minus);
                let inv = 1.0 / (2.0 * h);
                (0..r.len()).map(|row| (rp[row] - rm[row]) * inv).collect()
            })
            .collect();

        // J^T J and J^T r, accumulated in f64.  One row of the Gram matrix per
        // parameter, in parallel, for the same reason: it is `n^2` dot products
        // over every residual.
        let dot = |a: &[f64], b: &[f64]| -> f64 {
            a.iter().zip(b).zip(&w).map(|((x, y), wi)| wi * x * y).sum()
        };
        let rows: Vec<(Vec<f64>, f64)> = (0..nf)
            .into_par_iter()
            .map(|a| {
                let row: Vec<f64> = (0..nf).map(|b| dot(&columns[a], &columns[b])).collect();
                (row, dot(&columns[a], &r))
            })
            .collect();
        let mut jtj = vec![0.0f64; nf * nf];
        let mut jtr = vec![0.0f64; nf];
        for (a, (row, value)) in rows.iter().enumerate() {
            for (b, v) in row.iter().enumerate() {
                jtj[a * nf + b] = *v;
            }
            jtr[a] = *value;
        }

        // A parameter the data says nothing about has a flat direction, and the
        // fit would then report a confident-looking number for a coefficient it
        // never actually constrained.  Say so instead.  A *held* parameter has no
        // curvature by construction and is excluded above, so it never trips
        // this.
        for k in 0..nf {
            let curvature = jtj[k * nf + k];
            if !curvature.is_finite() || curvature <= 0.0 {
                return Err(CorrError::Degenerate(
                    "a calibration parameter is not observable from these views \
                     (a flat direction in the normal equations)",
                ));
            }
        }

        let mut accepted = false;
        let mut step_norm = 0.0f64;
        let mut improved = 1.0f64;
        for _ in 0..40 {
            let mut damped = jtj.clone();
            for k in 0..nf {
                damped[k * nf + k] += lambda * jtj[k * nf + k];
            }
            let rhs: Vec<f64> = jtr.iter().map(|v| -v).collect();
            let Some(step) = sym_solve_f64(&damped, &rhs, nf) else {
                lambda *= 10.0;
                if lambda > 1e14 {
                    break;
                }
                continue;
            };
            // Scattered back into the full vector, with the held entries left
            // exactly where they were: a step of zero is not the same thing as
            // "never moved", because a rounding difference would show up as a
            // parameter that was supposedly fixed drifting over a long run.
            let mut delta = vec![0.0f64; n];
            for (slot, &k) in free.iter().enumerate() {
                delta[k] = step[slot];
            }
            let trial: Vec<f64> = p.iter().zip(&delta).map(|(a, b)| a + b).collect();
            let rt = residuals(&trial);
            let ct = weighted_squares(&rt, &w);
            if ct.is_finite() && ct < cost {
                step_norm = delta.iter().fold(0.0f64, |m, d| m.max(d.abs()));
                // How much of the cost the step actually removed.  A relative
                // improvement below `1e-10` is a fit that has run out of
                // signal: continuing costs a Jacobian per iteration and moves
                // the answer by less than the last bit of an `f32`, which is
                // what a calibration is narrowed to anyway.  This is the test
                // that stops a run; `tolerance` on the step norm never fires,
                // because a step of `1e-9` on a focal length of `12000` is a
                // relative `1e-13` and the arithmetic cannot reach it.
                improved = (cost - ct) / cost.max(f64::MIN_POSITIVE);
                p = trial;
                r = rt;
                // `cost` is recomputed from `r` at the top of the next
                // iteration, together with the weights, so it is not written
                // here: the value would be the same and keeping two copies of
                // it is how they drift apart.
                lambda = (lambda * 0.3).max(1e-12);
                accepted = true;
                break;
            }
            lambda *= 10.0;
            if lambda > 1e14 {
                break;
            }
        }

        if !accepted || step_norm < options.tolerance || improved < 1e-10 {
            break;
        }
    }

    Ok(p)
}

/// The cost a parameter vector is judged by: `sum w_i r_i^2`.
///
/// With every weight one this is the plain sum of squares, which is what the
/// least-squares path gets -- so there is one cost function rather than two that
/// have to be kept in agreement.
pub(crate) fn weighted_squares(r: &[f64], w: &[f64]) -> f64 {
    r.iter().zip(w).map(|(v, wi)| wi * v * v).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A gross outlier must not move a Huber fit.
    ///
    /// Twenty points on a line plus one a hundred units off it. Plain least
    /// squares shifts the line by about `100 / 21`; Huber leaves it where the
    /// inliers put it. This is the case an industrial calibration hits when one
    /// pose is shot through a reflection.
    #[test]
    fn an_outlier_does_not_move_a_huber_fit() {
        let xs: Vec<f64> = (0..21).map(|i| i as f64 * 0.5 - 5.0).collect();
        let truth = [2.0f64, 0.5f64];
        let mut ys: Vec<f64> = xs.iter().map(|x| truth[0] + truth[1] * x).collect();
        ys[10] += 100.0;

        let residuals = |p: &[f64]| -> Vec<f64> {
            xs.iter()
                .zip(&ys)
                .map(|(x, y)| p[0] + p[1] * x - y)
                .collect()
        };

        let plain = refine_least_squares(
            vec![0.0, 0.0],
            residuals,
            RefineOptions {
                robust: RobustLoss::None,
                ..RefineOptions::default()
            },
            &[false, false],
        )
        .expect("a straight line is not degenerate");
        let robust = refine_least_squares(
            vec![0.0, 0.0],
            residuals,
            RefineOptions::default(),
            &[false, false],
        )
        .expect("a straight line is not degenerate");

        let plain_err = (plain[0] - truth[0]).abs() + (plain[1] - truth[1]).abs();
        let robust_err = (robust[0] - truth[0]).abs() + (robust[1] - truth[1]).abs();
        assert!(
            plain_err > 1.0,
            "plain least squares should be dragged off the line: {plain:?}"
        );
        assert!(
            robust_err < 0.02,
            "the Huber fit should stay on the inliers: {robust:?}"
        );
    }

    /// A linear fit converges to the known answer.
    #[test]
    fn a_linear_fit_converges_to_the_known_answer() {
        let xs: Vec<f64> = (0..20).map(|i| i as f64 * 0.5 - 3.0).collect();
        let truth = [2.5f64, -0.75f64];
        let ys: Vec<f64> = xs.iter().map(|x| truth[0] + truth[1] * x).collect();

        let residuals = |p: &[f64]| -> Vec<f64> {
            xs.iter()
                .zip(&ys)
                .map(|(x, y)| p[0] + p[1] * x - y)
                .collect()
        };
        let fitted = refine_least_squares(
            vec![0.0, 0.0],
            residuals,
            RefineOptions::default(),
            &[false, false],
        )
        .expect("a straight line is not a degenerate fit");
        assert!((fitted[0] - truth[0]).abs() < 1e-6, "{fitted:?}");
        assert!((fitted[1] - truth[1]).abs() < 1e-6, "{fitted:?}");
    }

    /// The reason the damping is scaled: a parameter of order 1000 and one of
    /// order 0.01 have to converge in the same run, and a single `lambda * I`
    /// cannot serve both -- it either crawls along the small parameter or
    /// overshoots the large one.
    #[test]
    fn parameters_of_wildly_different_scale_both_converge() {
        let xs: Vec<f64> = (0..30).map(|i| i as f64 * 0.1 - 1.5).collect();
        let truth = [1000.0f64, 0.01f64];
        let ys: Vec<f64> = xs.iter().map(|x| truth[0] + truth[1] * x).collect();

        let residuals = |p: &[f64]| -> Vec<f64> {
            xs.iter()
                .zip(&ys)
                .map(|(x, y)| p[0] + p[1] * x - y)
                .collect()
        };
        // Starting a factor of two away from a parameter of size 1000 and a
        // factor of 100 away from one of size 0.01.
        let fitted = refine_least_squares(
            vec![500.0, 1.0],
            residuals,
            RefineOptions::default(),
            &[false, false],
        )
        .expect("not degenerate");
        assert!((fitted[0] - truth[0]).abs() < 1e-3, "{fitted:?}");
        assert!((fitted[1] - truth[1]).abs() < 1e-7, "{fitted:?}");
    }

    /// A parameter that does not appear in any residual has zero curvature, and
    /// a fit that reported a number for it anyway would be reporting noise as a
    /// measurement.
    #[test]
    fn an_unobservable_parameter_is_an_error() {
        let residuals = |p: &[f64]| -> Vec<f64> { vec![p[0] - 1.0] };
        let error = refine_least_squares(
            vec![0.0, 0.0],
            residuals,
            RefineOptions::default(),
            &[false, false],
        )
        .expect_err("the second parameter appears in no residual");
        assert!(matches!(error, CorrError::Degenerate(_)), "{error}");
    }

    #[test]
    fn the_iteration_budget_is_respected() {
        let residuals = |p: &[f64]| -> Vec<f64> { vec![p[0] - 1.0] };
        // An atomic rather than a `Cell`: the residual function is called
        // through `Fn + Sync` -- the Jacobian evaluates it on every core -- so
        // it cannot hold a cell, which is neither `Sync` nor shareable.
        let seen = std::sync::atomic::AtomicUsize::new(0);
        let counting = |p: &[f64]| {
            seen.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            residuals(p)
        };
        refine_least_squares(
            vec![0.0],
            counting,
            RefineOptions {
                max_iterations: 2,
                tolerance: 0.0,
                ..RefineOptions::default()
            },
            &[false],
        )
        .unwrap();
        // Two iterations, each with one central-difference pair plus the trial
        // step of each, plus one initial evaluation.  With the tolerance at zero
        // a run that ignored the budget would keep going until the step vanished,
        // which is tens of iterations, so the bound is what catches that.
        let count = seen.load(std::sync::atomic::Ordering::Relaxed);
        assert!(count <= 1 + 2 * (2 + 2), "{count} evaluations");
    }
}
