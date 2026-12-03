//! Comparing a measured field against a simulated one on the same mesh.
//!
//! # Why this belongs next to the solver
//!
//! A validation study asks one question: does the measurement agree with the
//! model? Answering it needs both fields on the *same* discretisation -- not
//! resampled onto a common grid, not interpolated onto one another's points, but
//! sharing the nodes -- because otherwise the comparison's residual is partly the
//! interpolation and the number cannot be interpreted.
//!
//! `hicorr-global` already owns a mesh and can solve for a nodal field on it, so
//! the comparison is a short step from there: take the measured nodal values, take
//! the simulated ones, and report the difference at the nodes and the difference
//! in the strain the two fields imply. Doing it anywhere else would mean shipping
//! a second mesh implementation whose element ordering might not match this one.
//!
//! # What is reported and why
//!
//! * **Bias** (`mean`) and **scatter** (`rms` about the bias, not about zero).
//!   A simulation that is uniformly five percent stiff shows up as a bias; one
//!   that is right on average and wrong point by point shows up as scatter. The
//!   two have different causes and different fixes, so they are not combined into
//!   one "error" number.
//! * **Worst** (`max`), because a validation that passes on average and fails at
//!   one node has a stress concentration it is not modelling.
//! * **Correlation**, because a scale factor is the most common disagreement
//!   between a measurement and a model, and correlation is blind to it while
//!   `rms` is not. Reporting both says whether the fields have the same *shape*.
//! * **Strain**, because a displacement field can agree while its derivative does
//!   not -- and the derivative is what a stress analysis consumes.

use hicorr_core::point::Point2D;

use crate::mesh::{Element, Mesh};

/// How a measured field differs from a simulated one.
#[derive(Debug, Clone, PartialEq)]
pub struct FieldComparison {
    /// Nodes compared.
    pub nodes: usize,
    /// Mean difference, `(u, v)`: the measurement minus the simulation.
    ///
    /// Positive means the measurement is larger. This is the bias, and it is the
    /// number to subtract if the two are to be brought into agreement.
    pub mean: [f32; 2],
    /// Root-mean-square difference about zero, `(u, v)`.
    ///
    /// About zero rather than about the bias, so that it is the total error --
    /// the number a validation report quotes.
    pub rms: [f32; 2],
    /// Largest single-node difference, `(u, v)`.
    pub max: [f32; 2],
    /// Pearson correlation of the two fields, `(u, v)`.
    ///
    /// One when the shapes match exactly, whatever the scale. `NaN` when either
    /// field is constant, because a constant has no shape to correlate.
    pub correlation: [f32; 2],
    /// The strain each field implies, compared at the element centres.
    pub strain: StrainComparison,
}

/// How the strain implied by two nodal fields differs.
///
/// The strain is `sum_k dN_k/dx u_k` on each element, evaluated at its centre --
/// the same derivative the solver reports at a POI, so the two numbers are the
/// same quantity rather than two approximations of it.
#[derive(Debug, Clone, PartialEq)]
pub struct StrainComparison {
    /// Elements compared.
    pub elements: usize,
    /// Mean difference `(exx, eyy, exy)`.
    pub mean: [f32; 3],
    /// RMS difference about zero, `(exx, eyy, exy)`.
    pub rms: [f32; 3],
    /// Largest difference, `(exx, eyy, exy)`.
    pub max: [f32; 3],
}

/// Compare two nodal fields on one mesh.
///
/// Returns `None` when the fields do not have one value per node, which is a
/// caller error rather than a measurement: comparing fields on different meshes
/// is not a comparison, it is a resampling problem, and pretending otherwise
/// would put an interpolation error into the answer.
pub fn compare(
    measured: &[[f32; 2]],
    simulated: &[[f32; 2]],
    mesh: &Mesh,
) -> Option<FieldComparison> {
    let n = mesh.node_count();
    if measured.len() != n || simulated.len() != n || n == 0 {
        return None;
    }

    let mut mean = [0.0f64; 2];
    let mut sq = [0.0f64; 2];
    let mut max = [0.0f32; 2];
    for (a, b) in measured.iter().zip(simulated) {
        for k in 0..2 {
            let d = a[k] - b[k];
            mean[k] += d as f64;
            sq[k] += (d as f64) * (d as f64);
            max[k] = max[k].max(d.abs());
        }
    }
    let nf = n as f64;
    let mean_f = [(mean[0] / nf) as f32, (mean[1] / nf) as f32];
    let rms = [
        (sq[0] / nf).sqrt() as f32,
        (sq[1] / nf).sqrt() as f32,
    ];

    let mut correlation = [f32::NAN; 2];
    for k in 0..2 {
        correlation[k] = pearson(
            measured.iter().map(|v| v[k]),
            simulated.iter().map(|v| v[k]),
        );
    }

    Some(FieldComparison {
        nodes: n,
        mean: mean_f,
        rms,
        max,
        correlation,
        strain: compare_strain(measured, simulated, mesh),
    })
}

/// The strain comparison, at element centres.
fn compare_strain(
    measured: &[[f32; 2]],
    simulated: &[[f32; 2]],
    mesh: &Mesh,
) -> StrainComparison {
    let mut mean = [0.0f64; 3];
    let mut sq = [0.0f64; 3];
    let mut max = [0.0f32; 3];
    let mut count = 0usize;

    for corners in &mesh.elements {
        let coords: Vec<Point2D> = corners
            .iter()
            .map(|&n| mesh.nodes[n as usize])
            .collect();
        let e = Element::new(&coords);
        // The element centre, where a bilinear field's gradient is its average
        // gradient -- the least arbitrary point to compare on.
        let Some(dn) = e.shape_gradient(0.0, 0.0) else {
            continue;
        };
        let mut a = [0.0f32; 3];
        let mut b = [0.0f32; 3];
        for (field, out) in [(measured, &mut a), (simulated, &mut b)] {
            let (mut du_dx, mut du_dy, mut dv_dx, mut dv_dy) = (0.0f32, 0.0, 0.0, 0.0);
            for k in 0..4 {
                let v = field[corners[k] as usize];
                du_dx += dn[0][k] * v[0];
                du_dy += dn[1][k] * v[0];
                dv_dx += dn[0][k] * v[1];
                dv_dy += dn[1][k] * v[1];
            }
            out[0] = du_dx;
            out[1] = dv_dy;
            out[2] = 0.5 * (du_dy + dv_dx);
        }
        for k in 0..3 {
            let d = a[k] - b[k];
            mean[k] += d as f64;
            sq[k] += (d as f64) * (d as f64);
            max[k] = max[k].max(d.abs());
        }
        count += 1;
    }

    let nf = count.max(1) as f64;
    StrainComparison {
        elements: count,
        mean: [
            (mean[0] / nf) as f32,
            (mean[1] / nf) as f32,
            (mean[2] / nf) as f32,
        ],
        rms: [
            (sq[0] / nf).sqrt() as f32,
            (sq[1] / nf).sqrt() as f32,
            (sq[2] / nf).sqrt() as f32,
        ],
        max,
    }
}

/// Pearson's correlation of two equal-length sequences.
///
/// `NaN` when either has no variance: a constant field correlates with nothing,
/// and returning zero would say "uncorrelated" instead of "not a question".
fn pearson(mut a: impl Iterator<Item = f32>, mut b: impl Iterator<Item = f32>) -> f32 {
    let mut n = 0.0f64;
    let (mut sa, mut sb, mut saa, mut sbb, mut sab) = (0.0f64, 0.0, 0.0, 0.0, 0.0);
    loop {
        match (a.next(), b.next()) {
            (Some(x), Some(y)) => {
                let (x, y) = (x as f64, y as f64);
                sa += x;
                sb += y;
                saa += x * x;
                sbb += y * y;
                sab += x * y;
                n += 1.0;
            }
            _ => break,
        }
    }
    if n < 2.0 {
        return f32::NAN;
    }
    let cov = sab - sa * sb / n;
    let va = saa - sa * sa / n;
    let vb = sbb - sb * sb / n;
    let den = (va * vb).sqrt();
    if den > 1e-30 {
        (cov / den) as f32
    } else {
        f32::NAN
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mesh() -> Mesh {
        Mesh::grid(0.0, 0.0, 40.0, 40.0, 4, 4)
    }

    /// A field is identical to itself.
    #[test]
    fn a_field_agrees_with_itself() {
        let m = mesh();
        let field: Vec<[f32; 2]> = (0..m.node_count())
            .map(|i| [i as f32 * 0.1, -(i as f32) * 0.05])
            .collect();
        let c = compare(&field, &field, &m).expect("a comparison");
        assert_eq!(c.nodes, m.node_count());
        assert_eq!(c.mean, [0.0, 0.0]);
        assert_eq!(c.rms, [0.0, 0.0]);
        assert_eq!(c.max, [0.0, 0.0]);
        assert_eq!(c.correlation, [1.0, 1.0]);
        assert_eq!(c.strain.rms, [0.0, 0.0, 0.0]);
    }

    /// A uniform offset is a bias, and nothing else.
    ///
    /// This is the distinction the report exists to make: a simulation that is
    /// shifted is not a simulation with scatter, and `rms` alone would not say
    /// which.
    #[test]
    fn a_uniform_offset_is_reported_as_a_bias() {
        let m = mesh();
        let a: Vec<[f32; 2]> = (0..m.node_count()).map(|i| [i as f32, 0.0]).collect();
        let b: Vec<[f32; 2]> = a.iter().map(|v| [v[0] - 0.25, v[1] + 0.5]).collect();
        let c = compare(&a, &b, &m).expect("a comparison");
        assert!((c.mean[0] - 0.25).abs() < 1e-6, "{:?}", c.mean);
        assert!((c.mean[1] + 0.5).abs() < 1e-6, "{:?}", c.mean);
        assert!((c.rms[0] - 0.25).abs() < 1e-6);
        assert!((c.max[0] - 0.25).abs() < 1e-6);
        // A constant offset changes neither the shape nor the strain.
        assert!((c.correlation[0] - 1.0).abs() < 1e-5);
        assert!(c.strain.rms.iter().all(|v| *v < 1e-6));
    }

    /// A scale error shows up in the strain and not in the correlation.
    #[test]
    fn a_scale_error_is_a_strain_error_not_a_shape_error() {
        let m = mesh();
        // A uniform 1e-3 strain in x, measured; the simulation has 1.1e-3.
        let a: Vec<[f32; 2]> = m.nodes.iter().map(|p| [1e-3 * p.x, 0.0]).collect();
        let b: Vec<[f32; 2]> = m.nodes.iter().map(|p| [1.1e-3 * p.x, 0.0]).collect();
        let c = compare(&a, &b, &m).expect("a comparison");
        assert!(
            (c.correlation[0] - 1.0).abs() < 1e-5,
            "a scale factor must not change the correlation: {}",
            c.correlation[0]
        );
        assert!(
            (c.strain.mean[0] + 1e-4).abs() < 1e-6,
            "exx bias {:?}, expected -1e-4",
            c.strain.mean
        );
        // `rms` is about zero, so for a pure scale error it equals the bias:
        // that equality *is* the statement that there is no scatter.
        assert!(
            (c.strain.rms[0] - c.strain.mean[0].abs()).abs() < 1e-6,
            "a uniform scale has no scatter, but rms {:?} and bias {:?} disagree",
            c.strain.rms,
            c.strain.mean
        );
    }

    /// Fields of different lengths are refused rather than truncated.
    #[test]
    fn a_length_mismatch_is_refused() {
        let m = mesh();
        let short = vec![[0.0f32; 2]; m.node_count() - 1];
        let full = vec![[0.0f32; 2]; m.node_count()];
        assert!(compare(&short, &full, &m).is_none());
    }

    /// A constant field has no shape to correlate.
    #[test]
    fn a_constant_field_has_no_correlation() {
        let m = mesh();
        let flat = vec![[0.0f32; 2]; m.node_count()];
        let sloped: Vec<[f32; 2]> = (0..m.node_count())
            .map(|i| [i as f32, 0.0])
            .collect();
        let c = compare(&sloped, &flat, &m).expect("a comparison");
        assert!(c.correlation[0].is_nan(), "{:?}", c.correlation);
    }
}
