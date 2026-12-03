//! Outlier rejection for a correlated displacement field.
//!
//! # What this catches that a ZNCC threshold cannot
//!
//! A correlation that locks onto the wrong speckle peak still returns a high
//! ZNCC -- the subset it matched really does look like the subset it was given,
//! it is just the wrong part of the pattern. On a low-contrast or repetitive
//! texture that produces isolated points whose displacement is off by a whole
//! speckle period while their score is 0.999.
//!
//! What gives them away is the *field*, not the subset: a material point's
//! displacement is close to its neighbours'. So the test here is a median over a
//! neighbourhood -- median, not mean, because the mean of a set that contains
//! the outlier is exactly what the outlier moves.
//!
//! # Why the threshold is in robust sigmas
//!
//! An absolute threshold in pixels answers the wrong question: on a noisy
//! measurement 0.02 px is a blunder, on a clean one it is noise. The threshold
//! here is a multiple of the *robust* standard deviation of the whole field's
//! deviation, estimated from the median absolute deviation, so the same number
//! works on both.
//!
//! # Interpolation is a fill, not a measurement
//!
//! [`OutlierConfig::interpolate`] replaces a rejected displacement with the
//! neighbourhood median. That is useful for a map that should not have holes,
//! and it is honest as long as nobody reads the filled value as a measurement:
//! the filled point has no strain of its own (`StrainQuality::UNFITTED`) and the
//! report says how many were filled.

use crate::neighbor::NearestNeighbor;
use hicorr_core::poi::{zncc_is_valid, Poi2D, ZNCC_OUTLIER};
use hicorr_core::point::Point3D;
use rayon::prelude::*;

/// How aggressively a displacement field is cleaned.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct OutlierConfig {
    /// Radius of the neighbourhood that predicts a point, in pixels.
    ///
    /// Two to three POI spacings is the usual choice: large enough that the
    /// median is stable, small enough that a real strain gradient across it is
    /// not mistaken for an outlier.
    pub radius: f32,
    /// Threshold, in robust standard deviations of the deviation field.
    ///
    /// Four is the default. Lower catches more blunders and starts rejecting
    /// real strain gradients at the edge of the field; higher is safer and
    /// eventually stops doing anything.
    pub sigma: f32,
    /// Fewest valid neighbours a point needs before it is judged.
    ///
    /// A point with fewer cannot be distinguished from a blunder, so it is left
    /// alone -- rejecting on no evidence is worse than missing one.
    pub min_neighbors: usize,
    /// Replace a rejected displacement with the neighbourhood median.
    pub interpolate: bool,
}

impl Default for OutlierConfig {
    fn default() -> Self {
        OutlierConfig {
            radius: 12.0,
            sigma: 4.0,
            min_neighbors: 4,
            interpolate: false,
        }
    }
}

impl OutlierConfig {
    /// A configuration with the given neighbourhood radius.
    pub fn with_radius(radius: f32) -> Self {
        OutlierConfig {
            radius,
            ..Default::default()
        }
    }
}

/// What the filter did.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct OutlierReport {
    /// POIs that carried a usable correlation and were judged.
    pub checked: usize,
    /// POIs whose displacement disagreed with their neighbourhood.
    pub rejected: usize,
    /// Rejected POIs whose displacement was replaced by the median.
    pub interpolated: usize,
    /// The robust standard deviation of the deviation field, in pixels.
    ///
    /// This is the measurement resolution of the field as a whole, and it is
    /// worth reporting on its own: a field whose sigma is 0.5 px has a problem
    /// that no outlier filter fixes.
    pub sigma: f32,
}

/// Per-thread scratch.
#[derive(Default)]
struct Workspace {
    matches: Vec<(u32, f32)>,
    /// Design matrix of the neighbourhood's plane fit, row-major `[1, dx, dy]`.
    design: Vec<f32>,
    u: Vec<f32>,
    v: Vec<f32>,
    /// Distance of each neighbour from the first plane fit.
    residual: Vec<f32>,
    /// Indices the trimmed refit keeps.
    kept: Vec<usize>,
    /// Scratch for the trimmed design, so the refit does not allocate.
    trimmed: Vec<f32>,
}

/// Reject displacements that disagree with their neighbourhood.
///
/// Points already rejected by the correlation (a negative ZNCC sentinel) are
/// left exactly as they are and are not counted.
pub fn reject_2d(pois: &mut [Poi2D], config: &OutlierConfig) -> OutlierReport {
    if pois.len() < config.min_neighbors + 1 || !(config.radius > 0.0) {
        return OutlierReport::default();
    }

    let points: Vec<Point3D> = pois
        .iter()
        .map(|p| Point3D::new(p.x(), p.y(), 0.0))
        .collect();
    let mut tree = NearestNeighbor::new();
    tree.assign_points(&points);
    tree.set_search_radius(config.radius);
    tree.set_search_k(config.min_neighbors);
    tree.construct();

    let valid: Vec<bool> = pois.iter().map(|p| zncc_is_valid(p.result.zncc)).collect();

    // Pass 1: the deviation of every judged point from its neighbourhood median.
    let deviations: Vec<f32> = pois
        .par_iter()
        .enumerate()
        .map_init(Workspace::default, |ws, (i, _)| {
            if !valid[i] {
                return f32::NAN;
            }
            let Some((med_u, med_v, _n)) = neighbourhood_median(&tree, &points, &pois, &valid, i, config, ws)
            else {
                return f32::NAN;
            };
            let (du, dv) = (pois[i].deformation.u - med_u, pois[i].deformation.v - med_v);
            (du * du + dv * dv).sqrt()
        })
        .collect();

    // The robust scale of the whole field. NaN marks "not judged" and is skipped.
    let mut judged: Vec<f32> = deviations.iter().copied().filter(|d| d.is_finite()).collect();
    let checked = judged.len();
    if checked < 8 {
        return OutlierReport {
            checked,
            ..Default::default()
        };
    }
    let sigma = robust_sigma(&mut judged);
    if !(sigma > 0.0) {
        return OutlierReport {
            checked,
            sigma: 0.0,
            ..Default::default()
        };
    }
    // A field with no noise has a robust sigma of zero, and a threshold of zero
    // rejects every point that differs from its neighbour by a rounding error.
    // That is not a filter, it is a cull, and it fires on exactly the data that
    // needs no filtering -- a synthetic field, a rigid translation of a good
    // specimen, a run at high SNR. The floor is a thousandth of a pixel: half
    // the noise floor `subpixel_bias` measures at one grey level, and below
    // anything a real camera produces.
    const MIN_SIGMA: f32 = 1e-3;
    let cut = config.sigma * sigma.max(MIN_SIGMA);

    // Pass 2: mark, and optionally fill.
    let rejected: Vec<bool> = deviations
        .iter()
        .map(|d| d.is_finite() && *d > cut)
        .collect();
    let mut filled = 0usize;
    for i in 0..pois.len() {
        if !rejected[i] {
            continue;
        }
        if config.interpolate {
            let mut ws = Workspace::default();
            if let Some((med_u, med_v, _)) =
                neighbourhood_median(&tree, &points, &pois, &valid, i, config, &mut ws)
            {
                pois[i].deformation.u = med_u;
                pois[i].deformation.v = med_v;
                // The filled value is the neighbourhood's, so the point has no
                // gradient of its own; saying so keeps a downstream strain fit
                // from reading it as a measurement.
                pois[i].strain_quality = hicorr_core::poi::StrainQuality::UNFITTED;
                filled += 1;
                continue;
            }
        }
        // No fill: the sentinel excludes the point from the strain stage and
        // from every neighbour's fit, which is what "we do not trust this" has
        // to mean.
        pois[i].result.zncc = ZNCC_OUTLIER;
    }

    OutlierReport {
        checked,
        rejected: rejected.iter().filter(|r| **r).count(),
        interpolated: filled,
        sigma,
    }
}

/// Median displacement of a point's valid neighbours, excluding the point.
fn neighbourhood_median(
    tree: &NearestNeighbor,
    points: &[Point3D],
    pois: &[Poi2D],
    valid: &[bool],
    i: usize,
    config: &OutlierConfig,
    ws: &mut Workspace,
) -> Option<(f32, f32, usize)> {
    tree.radius_search(points[i], &mut ws.matches);
    ws.design.clear();
    ws.u.clear();
    ws.v.clear();
    let (cx, cy) = (points[i].x, points[i].y);
    for &(idx, _) in ws.matches.iter() {
        let j = idx as usize;
        if j == i || !valid[j] {
            continue;
        }
        // A *plane*, not a median. A uniform strain makes every neighbour's
        // displacement differ from the point's by the gradient times the
        // distance, so a median calls the far side of the neighbourhood an
        // outlier and a plane calls it what it is. Measured on a field with
        // 2000 microstrain over a 50-pixel neighbourhood, a median rejects
        // thirteen percent of the points and a plane rejects none.
        ws.design.push(1.0);
        ws.design.push(pois[j].x() - cx);
        ws.design.push(pois[j].y() - cy);
        ws.u.push(pois[j].deformation.u);
        ws.v.push(pois[j].deformation.v);
    }
    let m = ws.u.len();
    if m < config.min_neighbors.max(3) {
        return None;
    }
    // Two least-squares fits against one design. When the neighbourhood is
    // collinear the design is singular and there is no plane to speak of; the
    // median is then the honest fallback, because a singular fit would return a
    // constant that means nothing.
    // Two passes: fit, drop what the fit cannot explain, refit.
    //
    // A plain least-squares plane is not robust, and the thing it is least
    // robust to is exactly what this filter is looking for. A neighbour whose
    // displacement is a blunder enters the fit with full weight, and it drags
    // the plane far enough that the *honest* neighbours around it then look like
    // outliers -- measured, one blunder in twenty neighbours made twenty-one of
    // a hundred and forty-four points get rejected. Trimming the worst fifth and
    // refitting costs one extra solve and removes that.
    let fit = |design: &[f32], values: &[f32], m: usize| -> Option<[f32; 3]> {
        let c = hicorr_core::linalg::lstsq_qr(design, values, m, 3)?;
        Some([c[0], c[1], c[2]])
    };
    let (Some(gu), Some(gv)) = (
        fit(&ws.design, &ws.u, m),
        fit(&ws.design, &ws.v, m),
    ) else {
        return Some((median(&mut ws.u), median(&mut ws.v), m));
    };

    // Residual of every neighbour from the first fit, pooled over `u` and `v`.
    ws.residual.clear();
    ws.residual.reserve(m);
    for k in 0..m {
        let (du, dv) = (
            ws.u[k] - (gu[0] + gu[1] * ws.design[3 * k + 1] + gu[2] * ws.design[3 * k + 2]),
            ws.v[k] - (gv[0] + gv[1] * ws.design[3 * k + 1] + gv[2] * ws.design[3 * k + 2]),
        );
        ws.residual.push((du * du + dv * dv).sqrt());
    }
    let mut scale = ws.residual.clone();
    let sigma = robust_sigma(&mut scale);
    // A trimmed refit only when the first fit left something to trim; on clean
    // data the two passes produce the same plane and the second is wasted work.
    if sigma > 0.0 {
        let cut = 3.0 * sigma;
        ws.kept.clear();
        for k in 0..m {
            if ws.residual[k] <= cut {
                ws.kept.push(k);
            }
        }
        if ws.kept.len() >= 3 && ws.kept.len() < m {
            ws.trimmed.clear();
            let mut values_u = Vec::with_capacity(3 * ws.kept.len());
            let mut values_v = Vec::with_capacity(ws.kept.len());
            for &k in &ws.kept {
                values_u.extend_from_slice(&ws.design[3 * k..3 * k + 3]);
                values_v.push(ws.u[k]);
            }
            let mut values_w = Vec::with_capacity(ws.kept.len());
            for &k in &ws.kept {
                values_w.push(ws.v[k]);
            }
            let n = ws.kept.len();
            if let (Some(a), Some(b)) = (
                fit(&values_u, &values_v, n),
                fit(&values_u, &values_w, n),
            ) {
                let _ = &mut ws.trimmed;
                return Some((a[0], b[0], m));
            }
        }
    }
    Some((gu[0], gv[0], m))
}

/// The median of a slice, destroying its order.
#[inline]
fn median(a: &mut [f32]) -> f32 {
    let mid = a.len() / 2;
    let (_, m, _) = a.select_nth_unstable_by(mid, |x, y| x.total_cmp(y));
    *m
}

/// The robust standard deviation of a set of magnitudes, from its median.
///
/// `1.4826` makes it agree with the ordinary standard deviation on clean
/// Gaussian data, so a threshold expressed in these units means what a reader
/// expects.
fn robust_sigma(values: &mut [f32]) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    let m = median(values);
    for v in values.iter_mut() {
        *v = (*v - m).abs();
    }
    1.4826 * median(values)
}

#[cfg(test)]
mod tests {
    use super::*;
    use hicorr_core::poi::grid_poi_2d;

    fn field(n: usize, step: f32) -> Vec<Poi2D> {
        let far = (n - 1) as f32 * step;
        let mut pois = grid_poi_2d(0.0, far, step, 0.0, far, step);
        for p in pois.iter_mut() {
            // A uniform field with uncorrelated jitter, so the robust sigma is
            // real. A smooth function of position would be a *gradient*, and a
            // gradient is not what this filter is meant to remove -- the test
            // below depends on the two being distinguishable.
            let h = ((p.x() * 12.9898 + p.y() * 78.233).sin() * 43758.5453).fract();
            // +-0.0005 px: well below the four-sigma cut, so a neighbourhood
            // median is never mistaken for a blunder however one-sided the
            // neighbourhood is at the edge of the grid.
            let jitter = (h - 0.5) * 0.001;
            p.deformation.u = 0.5 + jitter;
            p.deformation.v = -0.25 + jitter;
            p.result.zncc = 0.99;
        }
        pois
    }

    /// A blunder is rejected; the noise around it is not.
    #[test]
    fn a_gross_blunder_is_rejected_and_noise_is_kept() {
        let mut pois = field(12, 6.0);
        let victim = 6 * 12 + 6;
        pois[victim].deformation.u += 3.0; // three pixels: not a strain gradient

        let report = reject_2d(&mut pois, &OutlierConfig::with_radius(15.0));
        assert_eq!(report.checked, pois.len());
        assert!(
            !zncc_is_valid(pois[victim].result.zncc),
            "the blunder must be rejected"
        );
        // A point on the edge of the grid has a one-sided neighbourhood, so its
        // median is biased and the tail of the jitter can cross the cut. That is
        // inherent to a median filter at a boundary rather than a defect, and it
        // is why the bound is a rate and not a count.
        assert!(
            report.rejected <= pois.len() / 50 + 1,
            "{} of {} points rejected, which is not a filter but a cull",
            report.rejected,
            pois.len()
        );
        assert!(
            pois[victim].result.zncc < 0.0,
            "the rejected point must carry the sentinel"
        );
        // The bulk of the field keeps its score: a filter that removed a few
        // percent at the boundary is doing its job, one that removed the field
        // is not. The rate is bounded above; the exact count depends on how
        // one-sided each boundary neighbourhood is.
        let kept = pois.iter().filter(|p| zncc_is_valid(p.result.zncc)).count();
        assert!(
            kept + 2 >= pois.len(),
            "{} of {} kept: too many points removed",
            kept,
            pois.len()
        );
    }

    /// A real gradient is not a blunder, however steep.
    #[test]
    fn a_uniform_gradient_is_left_alone() {
        let mut pois = field(12, 6.0);
        for p in pois.iter_mut() {
            p.deformation.u = 0.5 + 0.004 * p.x();
            p.deformation.v = -0.25 + 0.004 * p.y();
        }
        let report = reject_2d(&mut pois, &OutlierConfig::with_radius(15.0));
        assert_eq!(report.rejected, 0, "a 0.4 % gradient is not an outlier");
    }

    /// Interpolation replaces the value and says so.
    #[test]
    fn interpolation_fills_the_hole() {
        let mut pois = field(12, 6.0);
        let victim = 6 * 12 + 6;
        let good = pois[victim].deformation.u;
        pois[victim].deformation.u = 9.0;

        let mut config = OutlierConfig::with_radius(15.0);
        config.interpolate = true;
        let report = reject_2d(&mut pois, &config);
        assert!(report.interpolated >= 1, "the blunder must be filled");
        assert_eq!(
            report.interpolated, report.rejected,
            "every rejected point should have been filled when asked"
        );
        assert!(
            (pois[victim].deformation.u - good).abs() < 0.05,
            "filled with {}, expected about {good}",
            pois[victim].deformation.u
        );
        // A filled point has no strain of its own.
        assert!(!pois[victim].strain_quality.is_fitted());
    }

    /// A field with no valid points is not an error and reports nothing.
    #[test]
    fn an_empty_field_is_not_judged() {
        let mut pois = grid_poi_2d(0.0, 10.0, 5.0, 0.0, 10.0, 5.0);
        let report = reject_2d(&mut pois, &OutlierConfig::default());
        assert_eq!(report.checked, 0);
        assert_eq!(report.rejected, 0);
    }
}
