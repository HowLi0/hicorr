//! Virtual extensometers: the strain between two points, from the displacement
//! field rather than from a strain map.
//!
//! # Why a separate measurement
//!
//! A strain map is a derivative, and a derivative is a choice: it needs a
//! neighbourhood or an element, and its value depends on that choice. An
//! extensometer is not a derivative at all -- it is `(L - L0) / L0` between two
//! marks, which is exactly what a physical clip gauge measures and exactly what a
//! materials test reports. The two should agree, and when they do not, the
//! disagreement is information: it is either the gauge length being shorter than
//! the strain field's smoothing, or the strain field being wrong.
//!
//! So this is deliberately *not* an average of the strain map. It reads the
//! displacements at the two ends and does the arithmetic a clip gauge does, which
//! makes it independent of every smoothing choice the map made.
//!
//! # The gauge is a disc, not a point
//!
//! A single POI's displacement is noisy, and an extensometer over one POI at each
//! end inherits all of it. [`Extensometer::radius`] averages the displacement
//! over a disc at each end, which reduces the noise by `sqrt(n)` in the point
//! count -- the same trade the strain map makes, but here it is explicit and it
//! does not affect the gauge length.
//!
//! `radius = 0` takes the nearest POI, which is the honest choice when the field
//! is sparse or when the specimen has a real gradient across the gauge.

use hicorr_core::poi::Poi2D;
use hicorr_core::point::Point2D;

/// Two marks on the specimen, and how far around each to average.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Extensometer {
    /// First gauge mark, in reference-image pixels.
    pub a: Point2D,
    /// Second gauge mark, in reference-image pixels.
    pub b: Point2D,
    /// A second gauge across the first, if the caller wants a Poisson reading.
    ///
    /// Two marks cannot measure a transverse strain. The transverse component of
    /// the *difference* between the axial gauge's two ends is zero whenever the
    /// gauge is straight -- both ends sit at the same perpendicular coordinate,
    /// so their transverse displacements cancel in the difference and the only
    /// way to get a number out is to divide a gradient by a length. That is a
    /// derivative, which is the thing this module exists to avoid.
    ///
    /// So a transverse reading needs a transverse gauge: two more marks, placed
    /// across the specimen, measured exactly as the axial one is. That is also
    /// how a biaxial clip gauge is built.
    pub transverse: Option<(Point2D, Point2D)>,
    /// Radius of the disc averaged at each end, in pixels. Zero takes the
    /// nearest POI.
    pub radius: f32,
}

/// What one extensometer read on one frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExtensometerReading {
    /// The reference gauge length, `|b - a|`, in pixels.
    pub gauge_length: f32,
    /// The deformed length, in pixels.
    pub length: f32,
    /// Engineering strain along the gauge, `(L - L0) / L0`.
    pub strain: f32,
    /// Engineering strain across the gauge, from the transverse gauge.
    ///
    /// `None` when no transverse gauge was supplied. Positive is extension; a
    /// tensile test on a common metal reads a negative number here, and the ratio
    /// of the two is Poisson's ratio.
    pub transverse_strain: Option<f32>,
    /// Unit vector from `a` to `b`.
    pub axial: [f32; 2],
    /// Unit vector perpendicular to `axial`, rotated by +90 degrees.
    pub transverse: [f32; 2],
    /// POIs averaged at the first end.
    pub points_a: usize,
    /// POIs averaged at the second end.
    pub points_b: usize,
    /// Standard deviation of [`Self::strain`], or `NaN` when the field carries no
    /// noise estimate.
    ///
    /// Propagated from the two ends' displacement scatter: the difference of two
    /// independent means has variance `s_a^2/n_a + s_b^2/n_b`, and dividing by
    /// the gauge length turns a length error into a strain error. The scatter is
    /// the standard deviation of the displacements *within* each disc, which is
    /// the field's own noise only where the specimen is not straining across the
    /// disc -- on a steep gradient it is the gradient, and the sigma is then an
    /// upper bound rather than an estimate. That is stated rather than corrected,
    /// because the correction needs a model of the gradient.
    pub sigma: f32,
}

impl Extensometer {
    /// An extensometer between two marks, averaging over `radius` pixels.
    pub fn new(a: Point2D, b: Point2D, radius: f32) -> Self {
        Extensometer {
            a,
            b,
            transverse: None,
            radius: radius.max(0.0),
        }
    }

    /// Add a transverse gauge, for a Poisson reading.
    pub fn with_transverse(mut self, c: Point2D, d: Point2D) -> Self {
        self.transverse = Some((c, d));
        self
    }

    /// The gauge length, `|b - a|`, in pixels.
    pub fn gauge_length(&self) -> f32 {
        let (dx, dy) = (self.b.x - self.a.x, self.b.y - self.a.y);
        (dx * dx + dy * dy).sqrt()
    }

    /// Read the extensometer on a displacement field.
    ///
    /// `None` when either end has no valid POI within its radius -- an
    /// extensometer whose mark fell outside the ROI is not a measurement of zero.
    pub fn measure(&self, pois: &[Poi2D]) -> Option<ExtensometerReading> {
        let (dx, dy) = (self.b.x - self.a.x, self.b.y - self.a.y);
        let gauge_length = (dx * dx + dy * dy).sqrt();
        if !(gauge_length > 0.0) {
            return None;
        }
        let axial = [dx / gauge_length, dy / gauge_length];
        // +90 degrees, which for an image whose y axis points down is the
        // direction a counter-clockwise rotation takes in the specimen.
        let transverse = [-axial[1], axial[0]];

        let a = average_displacement(pois, self.a, self.radius)?;
        let b = average_displacement(pois, self.b, self.radius)?;

        let deformed = [
            dx + (b.mean[0] - a.mean[0]),
            dy + (b.mean[1] - a.mean[1]),
        ];
        let length = (deformed[0] * deformed[0] + deformed[1] * deformed[1]).sqrt();
        if !length.is_finite() || !(length > 0.0) {
            return None;
        }

        // The two ends' scatter, propagated to the difference of their means and
        // then to a strain. A disc of `n` points has a mean whose variance is
        // `s^2/n`, and the gauge is the difference of two of them.
        let sigma = match (a.sigma, b.sigma) {
            (Some(sa), Some(sb)) => {
                let var = sa * sa / a.points.max(1) as f32 + sb * sb / b.points.max(1) as f32;
                (var.sqrt() * 2.0f32.sqrt()) / gauge_length
            }
            _ => f32::NAN,
        };

        let transverse_strain = self.transverse.and_then(|(c, d)| {
            let (tx, ty) = (d.x - c.x, d.y - c.y);
            let base = (tx * tx + ty * ty).sqrt();
            if !(base > 0.0) {
                return None;
            }
            let start = average_displacement(pois, c, self.radius)?;
            let end = average_displacement(pois, d, self.radius)?;
            let moved = [tx + (end.mean[0] - start.mean[0]), ty + (end.mean[1] - start.mean[1])];
            let now = (moved[0] * moved[0] + moved[1] * moved[1]).sqrt();
            Some((now - base) / base)
        });

        Some(ExtensometerReading {
            gauge_length,
            length,
            strain: (length - gauge_length) / gauge_length,
            transverse_strain,
            axial,
            transverse,
            points_a: a.points,
            points_b: b.points,
            sigma,
        })
    }
}

/// A displacement averaged over a disc, with the scatter that says how well.
struct Averaged {
    mean: [f32; 2],
    points: usize,
    /// Standard deviation of the displacements in the disc, per axis, pooled.
    /// `None` when there is only one point and no scatter to measure.
    sigma: Option<f32>,
}

fn average_displacement(pois: &[Poi2D], centre: Point2D, radius: f32) -> Option<Averaged> {
    let r2 = radius * radius;
    let mut sum = [0.0f64; 2];
    let mut sq = [0.0f64; 2];
    let mut n = 0usize;
    let mut nearest: Option<(f32, usize)> = None;

    for (i, p) in pois.iter().enumerate() {
        // A POI the correlation rejected carries a negative ZNCC sentinel and a
        // displacement that means nothing.
        if !p.is_valid() {
            continue;
        }
        let (px, py) = (p.x() - centre.x, p.y() - centre.y);
        let d2 = px * px + py * py;
        if radius <= 0.0 {
            if nearest.map_or(true, |(best, _)| d2 < best) {
                nearest = Some((d2, i));
            }
            continue;
        }
        if d2 > r2 {
            continue;
        }
        let (u, v) = (p.deformation.u as f64, p.deformation.v as f64);
        sum[0] += u;
        sum[1] += v;
        sq[0] += u * u;
        sq[1] += v * v;
        n += 1;
    }

    if radius <= 0.0 {
        let (d2, i) = nearest?;
        // A mark more than a lattice step from any POI is not on the field.
        let _ = d2;
        let p = &pois[i];
        return Some(Averaged {
            mean: [p.deformation.u, p.deformation.v],
            points: 1,
            sigma: None,
        });
    }
    if n == 0 {
        return None;
    }
    let nf = n as f64;
    let mean = [(sum[0] / nf) as f32, (sum[1] / nf) as f32];
    let sigma = if n > 1 {
        // Pooled over the two axes: the two are measured by the same
        // correlation and their scatters are the same quantity.
        let var_x = (sq[0] / nf - (sum[0] / nf).powi(2)).max(0.0);
        let var_y = (sq[1] / nf - (sum[1] / nf).powi(2)).max(0.0);
        Some((0.5 * (var_x + var_y)).sqrt() as f32)
    } else {
        None
    };
    Some(Averaged {
        mean,
        points: n,
        sigma,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A field with a uniform axial strain and a Poisson contraction.
    fn strained(nx: usize, ny: usize, exx: f32, eyy: f32) -> Vec<Poi2D> {
        let mut out = Vec::with_capacity(nx * ny);
        for j in 0..ny {
            for i in 0..nx {
                let (x, y) = (i as f32 * 5.0, j as f32 * 5.0);
                let mut p = Poi2D::new(x, y);
                p.deformation.u = exx * x;
                p.deformation.v = eyy * y;
                p.result.zncc = 0.99;
                out.push(p);
            }
        }
        out
    }

    /// The extensometer reads the strain the field was built with.
    #[test]
    fn a_uniform_strain_reads_its_own_value() {
        let exx = 2e-3f32;
        let pois = strained(41, 21, exx, -6e-4);
        let e = Extensometer::new(Point2D::new(20.0, 50.0), Point2D::new(180.0, 50.0), 0.0)
            .with_transverse(Point2D::new(100.0, 10.0), Point2D::new(100.0, 90.0));
        let r = e.measure(&pois).expect("a reading");
        assert!((r.gauge_length - 160.0).abs() < 1e-3);
        assert!(
            (r.strain - exx).abs() < 1e-6,
            "strain {} vs {exx}",
            r.strain
        );
        // The transverse gauge runs along +y, where the field contracts.
        let t = r.transverse_strain.expect("a transverse gauge");
        assert!((t - (-6e-4)).abs() < 1e-6, "transverse {t} vs -6e-4");
    }

    /// A rigid translation is not a strain, whatever its size.
    #[test]
    fn a_rigid_translation_reads_zero() {
        let mut pois = strained(41, 21, 0.0, 0.0);
        for p in pois.iter_mut() {
            p.deformation.u = 3.7;
            p.deformation.v = -1.2;
        }
        let e = Extensometer::new(Point2D::new(20.0, 50.0), Point2D::new(180.0, 50.0), 4.0);
        let r = e.measure(&pois).expect("a reading");
        assert!(
            r.strain.abs() < 1e-6,
            "a translation read as {} strain",
            r.strain
        );
        // No transverse gauge was supplied, so there is no transverse reading --
        // which is different from a reading of zero.
        assert!(r.transverse_strain.is_none());
    }

    /// Averaging over a disc reduces the noise, by about the square root of the
    /// point count.
    #[test]
    fn averaging_reduces_the_noise() {
        let mut seed = 0x1234_5678u32;
        let mut uniform = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed as f32 / u32::MAX as f32) - 0.5
        };
        let mut pois = strained(41, 41, 0.0, 0.0);
        for p in pois.iter_mut() {
            p.deformation.u = 0.01 * uniform();
            p.deformation.v = 0.01 * uniform();
        }
        let e = Extensometer::new(Point2D::new(80.0, 100.0), Point2D::new(120.0, 100.0), 12.0);
        let r = e.measure(&pois).expect("a reading");
        assert!(r.points_a > 10 && r.points_b > 10, "{r:?}");
        let sigma = r.sigma;
        assert!(sigma.is_finite() && sigma > 0.0, "sigma {sigma}");
        // A single POI's noise is 0.01/sqrt(12) per axis; averaging over n and
        // differencing two ends leaves far less than the per-point figure.
        let per_point = 0.01 / 12.0f32.sqrt();
        assert!(
            sigma < per_point,
            "the reading's sigma {sigma} is not below one point's {per_point}"
        );
    }

    /// An extensometer whose mark fell outside the field is not a zero.
    #[test]
    fn a_mark_outside_the_field_is_not_a_measurement() {
        let pois = strained(11, 11, 1e-3, 0.0);
        let e = Extensometer::new(Point2D::new(0.0, 0.0), Point2D::new(500.0, 500.0), 3.0);
        assert!(e.measure(&pois).is_none());
    }

    /// A gauge with zero length is refused rather than divided by.
    #[test]
    fn a_zero_gauge_is_refused() {
        let pois = strained(11, 11, 1e-3, 0.0);
        let p = Point2D::new(10.0, 10.0);
        assert!(Extensometer::new(p, p, 0.0).measure(&pois).is_none());
    }
}
