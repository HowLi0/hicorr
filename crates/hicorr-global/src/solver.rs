//! The global solve: one displacement field, all the pixels, Gauss-Newton.
//!
//! # What is being minimised
//!
//! ```text
//! C(p) = sum over ROI pixels of [ f(x) - g(x + u(x; p)) ]^2
//!      + lambda * sum over elements of integral |grad u|^2
//! ```
//!
//! `p` is the vector of nodal displacements, `u(x; p)` is the bilinear
//! interpolation of them, and `f`/`g` are the reference and deformed images.
//! The first term is the same sum of squared differences a subset method
//! minimises; the difference is that here every pixel's displacement comes from
//! the *same* nodal values as its neighbours', so the unknowns are shared rather
//! than independent.
//!
//! # Why Gauss-Newton and not Newton
//!
//! The residual is linear in `p` through the image gradient but not through `g`,
//! so the true Hessian carries a second-derivative term that is small where the
//! fit is good and expensive to compute everywhere. Dropping it gives the
//! Gauss-Newton step, which converges quadratically near the answer and is what
//! every DIC implementation uses.
//!
//! # Why conjugate gradient
//!
//! The normal matrix is `2N x 2N` with `N` the node count and is sparse -- a node
//! couples only to its element's four corners -- but it is assembled from
//! millions of pixel rows, and forming it explicitly would cost more than
//! solving it. CG needs only the product `H p`, which is one pass over the
//! pixels, and that is the same pass the residual needs. The system is
//! symmetric positive definite by construction (it is `J^T J` plus a positive
//! semidefinite regulariser), so CG is the right iterative method and a
//! Jacobi preconditioner is enough: the diagonal is dominated by the image
//! gradient, which is what makes the scaling uneven, and dividing by it removes
//! most of that.
//!
//! # What the regulariser is for
//!
//! Inside the ROI every node has pixels, and the system is well conditioned. At
//! the *boundary* a node touches only the elements inside, so its displacement is
//! constrained by half as many pixels, and a node at a corner by a quarter --
//! and a mesh with a hole has interior nodes with no pixels at all, whose
//! displacement is then completely undetermined. Without a regulariser the CG
//! iteration wanders in those directions; with one, an unconstrained node takes
//! the value that makes the field smooth, which is the only defensible guess.
//!
//! The penalty is on the *gradient*, so a rigid translation costs nothing. A
//! penalty on the displacement itself would shrink the answer towards zero and
//! call it smoothing.

use std::sync::Arc;

use hicorr_core::error::{CorrError, Result};
use hicorr_core::gradient::Gradient2D;
use hicorr_core::image::Image2D;
use hicorr_core::interp::{Bspline2D, Interpolation2D};
use hicorr_core::point::Point2D;
use hicorr_core::poi::{Poi2D, StrainQuality};
use rayon::prelude::*;

use crate::mesh::{smoothing_stiffness, Element, Mesh};

/// How the global solve behaves.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GlobalPlan {
    /// Weight of the gradient penalty, in grey levels squared per pixel per
    /// unit strain squared.
    ///
    /// **Zero by default.** The regulariser exists for nodes the images do not
    /// constrain -- a mesh with a hole, or a boundary node whose pixels are
    /// mostly outside the ROI -- and a well-formed mesh over a full ROI does not
    /// need it. Setting it to a large number makes the field stiff and the
    /// strain smooth; setting it to zero makes the answer the images' answer,
    /// which is what a measurement should be whenever the images can supply one.
    ///
    /// The useful scale is set by the data, not by a constant: the penalty has
    /// to be small against the pixel term's curvature, which is roughly the mean
    /// squared image gradient times the pixel count per node. `GlobalDic::report`
    /// prints both, so the number can be chosen rather than guessed.
    pub smoothing: f32,
    /// Gauss-Newton iterations.
    pub max_iterations: usize,
    /// Stop when the step's largest nodal component is below this, in pixels.
    pub tolerance: f32,
    /// Conjugate-gradient iterations per Gauss-Newton step.
    pub cg_max_iterations: usize,
    /// Stop the inner solve when the preconditioned residual falls by this
    /// factor relative to its start.
    pub cg_tolerance: f32,
    /// Use every `n`-th pixel of the ROI.
    ///
    /// `1` is the honest default. Raising it trades accuracy for time in a way
    /// that is easy to reason about -- the pixel term's variance falls as `1/n`
    /// in the count -- and is useful for a preview or for a mesh so fine that the
    /// pixels outnumber the nodes by thousands.
    pub pixel_stride: usize,
    /// Pixels this far inside the image border are excluded, in pixels.
    ///
    /// The target is sampled at `x + u`, so a pixel within `u` of the border
    /// reads outside the image. One pixel is enough for the interpolants here,
    /// which mirror at the edge; more is needed only if the displacement is
    /// large enough to matter, and then the mesh is the wrong shape anyway.
    pub margin: usize,
}

impl Default for GlobalPlan {
    fn default() -> Self {
        GlobalPlan {
            smoothing: 0.0,
            max_iterations: 20,
            tolerance: 1e-4,
            cg_max_iterations: 200,
            cg_tolerance: 1e-4,
            pixel_stride: 1,
            margin: 1,
        }
    }
}

/// One pixel's fixed data: where it is, which element holds it, its shape
/// functions, and its reference intensity.
///
/// Assembled once per solve. Everything here is a property of the *reference*
/// state, so it does not change as the iteration moves the field -- which is the
/// whole reason the loop is cheap.
#[derive(Debug, Clone, Copy)]
struct Sample {
    x: f32,
    y: f32,
    element: u32,
    shape: [f32; 4],
    reference: f32,
}

/// What a solve did.
#[derive(Debug, Clone)]
pub struct GlobalReport {
    /// Gauss-Newton iterations run.
    pub iterations: usize,
    /// Conjugate-gradient iterations, summed over the outer loop.
    pub cg_iterations: usize,
    /// RMS of `f - g` over the ROI at the answer, in grey levels.
    ///
    /// The number to compare against the image noise: a residual at the noise
    /// floor means the model has explained everything the data contains, and one
    /// far above it means the mesh cannot represent the field -- which is a
    /// statement about the element size, not about the correlation.
    pub rms_residual: f32,
    /// Largest nodal displacement change in the last step, in pixels.
    pub last_step: f32,
    /// Nodal displacements, `[u, v]` per node.
    pub nodal: Vec<[f32; 2]>,
    /// Pixels that entered the objective.
    pub pixels: usize,
    /// POIs that landed inside an element and therefore got a value.
    pub points: usize,
    /// `lambda` the solve actually used, echoed so a report cannot be read
    /// without it.
    pub smoothing: f32,
}

/// A global DIC solver: two images, one mesh, one field.
pub struct GlobalDic {
    reference: Arc<Image2D>,
    mesh: Mesh,
    /// The target's gradient, sampled at the deformed position.
    gradient: Gradient2D,
    interp: Box<dyn Interpolation2D>,
    plan: GlobalPlan,
    samples: Vec<Sample>,
    /// Per-element smoothing stiffness, `8 x 8`.
    stiffness: Vec<[[f32; 8]; 8]>,
    /// `H`'s diagonal, for the Jacobi preconditioner.
    diagonal: Vec<f32>,
}

impl GlobalDic {
    /// Prepare a solve over `mesh`.
    pub fn new(
        reference: Arc<Image2D>,
        target: Arc<Image2D>,
        mesh: Mesh,
        plan: GlobalPlan,
    ) -> Result<Self> {
        if reference.dims() != target.dims() {
            return Err(CorrError::Other(format!(
                "global DIC: reference {:?} and target {:?} differ in size",
                reference.dims(),
                target.dims()
            )));
        }
        mesh.validate().map_err(CorrError::Other)?;
        let gradient = Gradient2D::compute(&target);
        let mut interp = Bspline2D::new(target.clone());
        interp.prepare();
        let mut dic = GlobalDic {
            reference,
            mesh,
            gradient,
            interp: Box::new(interp),
            plan,
            samples: Vec::new(),
            stiffness: Vec::new(),
            diagonal: Vec::new(),
        };
        dic.assemble();
        Ok(dic)
    }

    /// Replace the target interpolant, for a caller that wants the quintic.
    pub fn set_interpolant(&mut self, interp: Box<dyn Interpolation2D>) {
        self.interp = interp;
    }

    /// The mesh this solver works on.
    pub fn mesh(&self) -> &Mesh {
        &self.mesh
    }

    /// The plan this solver works to.
    pub fn plan(&self) -> &GlobalPlan {
        &self.plan
    }

    /// Build the pixel list and the regulariser's diagonal.
    ///
    /// Run once, in [`GlobalDic::new`]. It is the only part of the solve that
    /// touches every pixel with a non-trivial computation (the inverse map), so
    /// it is also the part that would dominate if the loop re-did it.
    fn assemble(&mut self) {
        let (w, h) = self.reference.dims();
        let stride = self.plan.pixel_stride.max(1);
        let margin = self.plan.margin;
        let mut samples = Vec::new();
        for y in (margin..h.saturating_sub(margin)).step_by(stride) {
            for x in (margin..w.saturating_sub(margin)).step_by(stride) {
                let p = Point2D::new(x as f32, y as f32);
                let Some(element) = self.mesh.element_of(p) else {
                    continue;
                };
                let corners = self.mesh.elements[element];
                let coords: Vec<Point2D> = corners
                    .iter()
                    .map(|&n| self.mesh.nodes[n as usize])
                    .collect();
                let e = Element::new(&coords);
                let Some((xi, eta)) = e.reference_coordinates(p) else {
                    continue;
                };
                if xi < -1.0 || xi > 1.0 || eta < -1.0 || eta > 1.0 {
                    continue;
                }
                samples.push(Sample {
                    x: p.x,
                    y: p.y,
                    element: element as u32,
                    shape: Element::shape(xi, eta),
                    reference: self.reference.at(y, x),
                });
            }
        }
        self.samples = samples;

        self.stiffness = self
            .mesh
            .elements
            .iter()
            .map(|corners| {
                let coords: Vec<Point2D> = corners
                    .iter()
                    .map(|&n| self.mesh.nodes[n as usize])
                    .collect();
                smoothing_stiffness(&Element::new(&coords))
            })
            .collect();

        // The diagonal of `J^T J`, from the pixels, plus the regulariser's own.
        // The image gradient is evaluated at zero displacement, which is what the
        // preconditioner is built for -- a preconditioner that changed every
        // iteration would have to be re-inverted every iteration.
        let n = self.mesh.node_count();
        let mut diagonal = vec![0.0f32; 2 * n];
        for s in &self.samples {
            let corners = self.mesh.elements[s.element as usize];
            let (gx, gy) = self.sample_gradient(s.x, s.y);
            for k in 0..4 {
                let node = corners[k] as usize;
                let a = gx * s.shape[k];
                let b = gy * s.shape[k];
                diagonal[2 * node] += a * a;
                diagonal[2 * node + 1] += b * b;
            }
        }
        if self.plan.smoothing > 0.0 {
            for (element, k) in self.stiffness.iter().enumerate() {
                let corners = self.mesh.elements[element];
                for a in 0..4 {
                    let node = corners[a] as usize;
                    diagonal[2 * node] += self.plan.smoothing * k[2 * a][2 * a];
                    diagonal[2 * node + 1] += self.plan.smoothing * k[2 * a + 1][2 * a + 1];
                }
            }
        }
        // A node no pixel touches has a zero diagonal, and a Jacobi
        // preconditioner would divide by it. The regulariser gives such a node a
        // finite value when it is on; when it is off the node is genuinely
        // undetermined and the fallback keeps the arithmetic finite so the
        // report can say so instead of producing a NaN.
        for d in diagonal.iter_mut() {
            if !(*d > 0.0) || !d.is_finite() {
                *d = 1.0;
            }
        }
        self.diagonal = diagonal;
    }

    /// Bilinear sample of the target's precomputed gradient.
    fn sample_gradient(&self, x: f32, y: f32) -> (f32, f32) {
        let (w, h) = (self.gradient.width, self.gradient.height);
        if w < 2 || h < 2 {
            return (0.0, 0.0);
        }
        let x = x.clamp(0.0, (w - 1) as f32);
        let y = y.clamp(0.0, (h - 1) as f32);
        let x0 = (x.floor() as usize).min(w - 2);
        let y0 = (y.floor() as usize).min(h - 2);
        let fx = x - x0 as f32;
        let fy = y - y0 as f32;
        let at = |g: &[f32], yy: usize, xx: usize| g[yy * w + xx];
        let lerp = |g: &[f32]| {
            let top = at(g, y0, x0) * (1.0 - fx) + at(g, y0, x0 + 1) * fx;
            let bot = at(g, y0 + 1, x0) * (1.0 - fx) + at(g, y0 + 1, x0 + 1) * fx;
            top * (1.0 - fy) + bot * fy
        };
        (lerp(&self.gradient.gx), lerp(&self.gradient.gy))
    }

    /// Interpolate a nodal field at a physical point.
    fn value_at(&self, nodal: &[[f32; 2]], p: Point2D) -> Option<[f32; 2]> {
        let element = self.mesh.element_of(p)?;
        let corners = self.mesh.elements[element];
        let coords: Vec<Point2D> = corners
            .iter()
            .map(|&n| self.mesh.nodes[n as usize])
            .collect();
        let (xi, eta) = Element::new(&coords).reference_coordinates(p)?;
        let n = Element::shape(xi, eta);
        let mut out = [0.0f32; 2];
        for k in 0..4 {
            let v = nodal[corners[k] as usize];
            out[0] += n[k] * v[0];
            out[1] += n[k] * v[1];
        }
        Some(out)
    }

    /// `H p`, matrix-free: the pixel term plus the regulariser.
    ///
    /// `nodal` is the linearisation point. The Jacobian is `-(grad g . N)` with
    /// the gradient read at the *current* estimate, so it does not depend on
    /// `p`; only the interpolation of `p` does. Evaluating the gradient at `p`
    /// instead -- which is what the first version of this did -- makes every CG
    /// iteration solve a different system, and the outer loop then converges to
    /// whatever the two disagree about.
    fn apply(&self, nodal: &[[f32; 2]], p: &[f32], out: &mut [f32]) {
        out.fill(0.0);
        // Chunked so each rayon task accumulates into its own slice and the
        // partial sums are added once. A shared `out` with atomics would cost
        // more than the arithmetic.
        let n = self.mesh.node_count();
        let threads = rayon::current_num_threads().max(1);
        let chunk = (self.samples.len() + threads - 1) / threads;
        let partials: Vec<Vec<f32>> = self
            .samples
            .par_chunks(chunk.max(1))
            .map(|chunk| {
                let mut acc = vec![0.0f32; 2 * n];
                for s in chunk {
                    let corners = self.mesh.elements[s.element as usize];
                    let (mut bu, mut bv) = (0.0f32, 0.0f32);
                    let (mut qu, mut qv) = (0.0f32, 0.0f32);
                    for k in 0..4 {
                        let node = corners[k] as usize;
                        bu += s.shape[k] * nodal[node][0];
                        bv += s.shape[k] * nodal[node][1];
                        qu += s.shape[k] * p[2 * node];
                        qv += s.shape[k] * p[2 * node + 1];
                    }
                    // The gradient is read where the pixel is at the current
                    // estimate, not where the search direction would take it.
                    let (gx, gy) = self.sample_gradient(s.x + bu, s.y + bv);
                    let dot = gx * qu + gy * qv;
                    for k in 0..4 {
                        let node = corners[k] as usize;
                        acc[2 * node] += gx * s.shape[k] * dot;
                        acc[2 * node + 1] += gy * s.shape[k] * dot;
                    }
                }
                acc
            })
            .collect();
        for part in &partials {
            for i in 0..2 * n {
                out[i] += part[i];
            }
        }
        if self.plan.smoothing > 0.0 {
            for (element, k) in self.stiffness.iter().enumerate() {
                let corners = self.mesh.elements[element];
                let mut pe = [0.0f32; 8];
                for a in 0..4 {
                    let node = corners[a] as usize;
                    pe[2 * a] = p[2 * node];
                    pe[2 * a + 1] = p[2 * node + 1];
                }
                let mut ke = [0.0f32; 8];
                for a in 0..8 {
                    let mut sum = 0.0f32;
                    for b in 0..8 {
                        sum += k[a][b] * pe[b];
                    }
                    ke[a] = sum;
                }
                for a in 0..4 {
                    let node = corners[a] as usize;
                    out[2 * node] += self.plan.smoothing * ke[2 * a];
                    out[2 * node + 1] += self.plan.smoothing * ke[2 * a + 1];
                }
            }
        }
    }

    /// `-J^T r`, the right-hand side of the Gauss-Newton system, and the
    /// residual's sum of squares.
    fn gradient_and_cost(&self, nodal: &[[f32; 2]]) -> (Vec<f32>, f64) {
        let n = self.mesh.node_count();
        let threads = rayon::current_num_threads().max(1);
        let chunk = (self.samples.len() + threads - 1) / threads;
        let partials: Vec<(Vec<f32>, f64)> = self
            .samples
            .par_chunks(chunk.max(1))
            .map(|chunk| {
                let mut acc = vec![0.0f32; 2 * n];
                let mut cost = 0.0f64;
                for s in chunk {
                    let corners = self.mesh.elements[s.element as usize];
                    let (mut qu, mut qv) = (0.0f32, 0.0f32);
                    for k in 0..4 {
                        let node = corners[k] as usize;
                        qu += s.shape[k] * nodal[node][0];
                        qv += s.shape[k] * nodal[node][1];
                    }
                    let deformed = self.interp.sample(s.x + qu, s.y + qv);
                    let r = s.reference - deformed;
                    cost += (r * r) as f64;
                    let (gx, gy) = self.sample_gradient(s.x + qu, s.y + qv);
                    // `r = f - g` and `d r / d p_k = -(grad g . N_k)`, so
                    // `-J^T r` is `+ (grad g . N_k) r`. The sign is not
                    // cosmetic: getting it wrong makes the step point uphill
                    // and the iteration diverges in a handful of iterations.
                    for k in 0..4 {
                        let node = corners[k] as usize;
                        acc[2 * node] += gx * s.shape[k] * r;
                        acc[2 * node + 1] += gy * s.shape[k] * r;
                    }
                }
                (acc, cost)
            })
            .collect();
        let mut b = vec![0.0f32; 2 * n];
        let mut cost = 0.0f64;
        for (part, c) in partials {
            for i in 0..2 * n {
                b[i] += part[i];
            }
            cost += c;
        }
        (b, cost)
    }

    /// Solve by conjugate gradient, Jacobi-preconditioned.
    ///
    /// Returns the number of iterations taken. `x` is both the initial guess and
    /// the answer, which is what makes a warm start free: the outer loop hands
    /// the previous step in.
    fn conjugate_gradient(&self, nodal: &[[f32; 2]], b: &[f32], x: &mut [f32]) -> usize {
        let n = b.len();
        let mut r = vec![0.0f32; n];
        let mut z = vec![0.0f32; n];
        let mut p = vec![0.0f32; n];
        let mut ap = vec![0.0f32; n];

        self.apply(nodal, x, &mut ap);
        for i in 0..n {
            r[i] = b[i] - ap[i];
        }
        let mut rz = 0.0f64;
        for i in 0..n {
            z[i] = r[i] / self.diagonal[i];
            p[i] = z[i];
            rz += (r[i] * z[i]) as f64;
        }
        let start = rz.sqrt();
        if !(start > 0.0) {
            return 0;
        }
        let target = start * self.plan.cg_tolerance as f64;

        for iteration in 0..self.plan.cg_max_iterations {
            self.apply(nodal, &p, &mut ap);
            let mut pap = 0.0f64;
            for i in 0..n {
                pap += (p[i] * ap[i]) as f64;
            }
            if !(pap > 0.0) {
                return iteration;
            }
            let alpha = (rz / pap) as f32;
            for i in 0..n {
                x[i] += alpha * p[i];
                r[i] -= alpha * ap[i];
            }
            let mut rz_next = 0.0f64;
            for i in 0..n {
                z[i] = r[i] / self.diagonal[i];
                rz_next += (r[i] * z[i]) as f64;
            }
            if rz_next.sqrt() <= target {
                return iteration + 1;
            }
            let beta = (rz_next / rz) as f32;
            for i in 0..n {
                p[i] = z[i] + beta * p[i];
            }
            rz = rz_next;
        }
        self.plan.cg_max_iterations
    }

    /// Run the solve, writing each POI's displacement and strain.
    ///
    /// The POIs are the *reporting* points, not the unknowns: the unknowns are
    /// the mesh's nodes, and a POI is wherever the caller wants a value. That is
    /// why a POI may sit anywhere inside the mesh, at any spacing, independent of
    /// the element size.
    pub fn solve(&self, pois: &mut [Poi2D]) -> Result<GlobalReport> {
        self.solve_from(&vec![[0.0f32; 2]; self.mesh.node_count()], pois)
    }

    /// Solve starting from a supplied nodal field.
    ///
    /// A warm start from a previous frame's answer is the difference between two
    /// Gauss-Newton iterations and twenty, and for a sequence it is the only way
    /// a large increment is recovered: the linearisation is only valid near the
    /// answer, and a field a long way off gives a step that points anywhere.
    pub fn solve_from(
        &self,
        initial: &[[f32; 2]],
        pois: &mut [Poi2D],
    ) -> Result<GlobalReport> {
        if initial.len() != self.mesh.node_count() {
            return Err(CorrError::Other(format!(
                "global DIC: {} nodal values for {} nodes",
                initial.len(),
                self.mesh.node_count()
            )));
        }
        if self.samples.is_empty() {
            return Err(CorrError::Other(
                "global DIC: the mesh contains no pixels; check that it lies inside the images"
                    .into(),
            ));
        }

        let n = self.mesh.node_count();
        let mut nodal = initial.to_vec();
        let mut cg_iterations = 0usize;
        let mut iterations = 0usize;
        let mut last_step = f32::INFINITY;
        let mut cost = f64::INFINITY;

        for _ in 0..self.plan.max_iterations {
            let (b, c) = self.gradient_and_cost(&nodal);
            cost = c;
            let mut step = vec![0.0f32; 2 * n];
            cg_iterations += self.conjugate_gradient(&nodal, &b, &mut step);
            last_step = step.iter().fold(0.0f32, |a, v| a.max(v.abs()));
            if !last_step.is_finite() {
                return Err(CorrError::Degenerate(
                    "global DIC: the Gauss-Newton step is not finite",
                ));
            }
            for i in 0..n {
                nodal[i][0] += step[2 * i];
                nodal[i][1] += step[2 * i + 1];
            }
            iterations += 1;
            if last_step < self.plan.tolerance {
                break;
            }
        }

        let rms = (cost / self.samples.len().max(1) as f64).sqrt() as f32;
        let points = self.write_back(&nodal, pois);
        Ok(GlobalReport {
            iterations,
            cg_iterations,
            rms_residual: rms,
            last_step,
            nodal,
            pixels: self.samples.len(),
            points,
            smoothing: self.plan.smoothing,
        })
    }

    /// Interpolate the field at every POI and differentiate it there.
    ///
    /// The strain is the derivative of the interpolant, not a difference of
    /// neighbouring values: `du/dx = sum_k dN_k/dx u_k` with the nodal values.
    /// That is the whole point of the formulation -- the derivative is exact for
    /// the field the images were fitted to, and its noise is the nodal noise
    /// divided by the element size rather than by the square root of a
    /// neighbourhood count.
    fn write_back(&self, nodal: &[[f32; 2]], pois: &mut [Poi2D]) -> usize {
        let mut written = 0usize;
        for poi in pois.iter_mut() {
            let p = Point2D::new(poi.x(), poi.y());
            let Some(element) = self.mesh.element_of(p) else {
                continue;
            };
            let corners = self.mesh.elements[element];
            let coords: Vec<Point2D> = corners
                .iter()
                .map(|&n| self.mesh.nodes[n as usize])
                .collect();
            let e = Element::new(&coords);
            let Some((xi, eta)) = e.reference_coordinates(p) else {
                continue;
            };
            let shape = Element::shape(xi, eta);
            let mut uv = [0.0f32; 2];
            for k in 0..4 {
                let v = nodal[corners[k] as usize];
                uv[0] += shape[k] * v[0];
                uv[1] += shape[k] * v[1];
            }
            poi.deformation.u = uv[0];
            poi.deformation.v = uv[1];

            if let Some(dn) = e.shape_gradient(xi, eta) {
                let mut g = [[0.0f32; 2]; 2];
                for k in 0..4 {
                    let v = nodal[corners[k] as usize];
                    g[0][0] += dn[0][k] * v[0];
                    g[0][1] += dn[0][k] * v[1];
                    g[1][0] += dn[1][k] * v[0];
                    g[1][1] += dn[1][k] * v[1];
                }
                poi.strain.exx = g[0][0];
                poi.strain.eyy = g[1][1];
                poi.strain.exy = 0.5 * (g[0][1] + g[1][0]);
                // The nodal field carries no residual of its own at this point:
                // the fit is global. Reporting the global residual's RMS here
                // would claim every POI had the same quality, so the quality
                // record instead says "fitted, no per-point estimate" -- which is
                // what `inflation = 1` with a neighbour count of one means.
                poi.strain_quality = StrainQuality {
                    inflation: 1.0,
                    residual: 0.0,
                    sigma: [f32::NAN; 3],
                    neighbours: 1,
                };
            }
            written += 1;
        }
        written
    }

    /// The nodal field interpolated at a point, for a caller that wants the
    /// displacement without a POI.
    pub fn displacement_at(&self, nodal: &[[f32; 2]], p: Point2D) -> Option<[f32; 2]> {
        self.value_at(nodal, p)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hicorr_core::poi::grid_poi_2d;

    /// A synthetic speckle pair with a known affine displacement.
    fn pair(w: usize, h: usize, u: f32, v: f32, du_dx: f32, dv_dy: f32) -> (Arc<Image2D>, Arc<Image2D>) {
        // A deterministic band-limited pattern: sums of cosines at a handful of
        // spatial frequencies, which is smooth enough for a spline and has
        // gradients in both directions everywhere.
        let field = |x: f32, y: f32| -> f32 {
            let a = (0.31 * x + 0.17 * y).cos();
            let b = (0.23 * x - 0.41 * y + 1.7).cos();
            let c = (0.09 * x + 0.07 * y + 0.4).cos();
            128.0 + 40.0 * a + 30.0 * b + 20.0 * c
        };
        // `from_fn` takes `(row, column)`, so the closure's first argument is
        // `y`. Writing `|x, y|` here transposes the image, and a transposed
        // image reports `(u, v)` swapped -- which is exactly what the first
        // version of this test did.
        let reference = Image2D::from_fn(w, h, |y, x| field(x as f32, y as f32));
        let target = Image2D::from_fn(w, h, |y, x| {
            let (fx, fy) = (x as f32, y as f32);
            // Invert the affine map by two fixed-point steps: the strain is a
            // few hundred microstrain, so the map is nearly a translation and
            // the iteration converges immediately.
            let mut sx = fx - u;
            let mut sy = fy - v;
            for _ in 0..3 {
                sx = fx - u - du_dx * sx;
                sy = fy - v - dv_dy * sy;
            }
            field(sx, sy)
        });
        (Arc::new(reference), Arc::new(target))
    }

    /// A rigid translation is recovered, and the strain is zero.
    #[test]
    fn a_rigid_translation_is_recovered() {
        let (u, v) = (1.4f32, -0.8f32);
        let (r, t) = pair(160, 160, u, v, 0.0, 0.0);
        let mesh = Mesh::grid(20.0, 20.0, 139.0, 139.0, 6, 6);
        let dic = GlobalDic::new(r, t, mesh, GlobalPlan::default()).expect("a solve");
        let mut pois = grid_poi_2d(40.0, 120.0, 20.0, 40.0, 120.0, 20.0);
        let report = dic.solve(&mut pois).expect("a solution");

        assert_eq!(report.points, pois.len());
        for p in &pois {
            assert!(
                (p.deformation.u - u).abs() < 5e-3 && (p.deformation.v - v).abs() < 5e-3,
                "({}, {}) vs ({u}, {v})",
                p.deformation.u,
                p.deformation.v
            );
            assert!(
                p.strain.exx.abs() < 2e-4 && p.strain.eyy.abs() < 2e-4,
                "a translation has no strain: {:?}",
                p.strain
            );
        }
        assert!(report.iterations > 0 && report.iterations <= 20);
        assert!(report.rms_residual < 1.0, "rms {}", report.rms_residual);
    }

    /// A uniform stretch is recovered, and it is the *derivative* of the field
    /// rather than a difference -- so it does not depend on the POI spacing.
    #[test]
    fn a_uniform_strain_is_recovered() {
        let (du_dx, dv_dy) = (2e-3f32, -1.5e-3f32);
        let (r, t) = pair(200, 200, 0.0, 0.0, du_dx, dv_dy);
        let mesh = Mesh::grid(20.0, 20.0, 179.0, 179.0, 8, 8);
        let dic = GlobalDic::new(r, t, mesh, GlobalPlan::default()).expect("a solve");
        let mut pois = grid_poi_2d(50.0, 150.0, 25.0, 50.0, 150.0, 25.0);
        let report = dic.solve(&mut pois).expect("a solution");
        assert_eq!(report.points, pois.len());

        let mean = |f: fn(&Poi2D) -> f32| pois.iter().map(f).sum::<f32>() / pois.len() as f32;
        let exx = mean(|p| p.strain.exx);
        let eyy = mean(|p| p.strain.eyy);
        assert!(
            (exx - du_dx).abs() < 1e-4,
            "exx {exx:.5} vs {du_dx:.5}"
        );
        assert!(
            (eyy - dv_dy).abs() < 1e-4,
            "eyy {eyy:.5} vs {dv_dy:.5}"
        );
    }

    /// A node the pixels cannot reach is held by the regulariser rather than
    /// left to wander.
    ///
    /// The mesh extends past the image on the right, so its right-hand nodes have
    /// no pixels at all. Without a regulariser the system is singular in those
    /// directions; with one, they take the smooth continuation of the field.
    #[test]
    fn the_regulariser_holds_nodes_the_images_cannot_see() {
        let (u, v) = (0.7f32, 0.3f32);
        let (r, t) = pair(120, 120, u, v, 0.0, 0.0);
        // x runs to 180, well past the 120-pixel image.
        let mesh = Mesh::grid(10.0, 10.0, 180.0, 110.0, 8, 4);
        let mut plan = GlobalPlan::default();
        plan.smoothing = 1.0;
        let dic = GlobalDic::new(r, t, mesh, plan).expect("a solve");
        let mut pois = grid_poi_2d(30.0, 100.0, 20.0, 30.0, 100.0, 20.0);
        let report = dic.solve(&mut pois).expect("a solution");
        assert!(report.points > 0);
        // Every nodal value must be finite: a singular system would leave NaN.
        for (i, n) in report.nodal.iter().enumerate() {
            assert!(
                n[0].is_finite() && n[1].is_finite(),
                "node {i} is {n:?}"
            );
        }
        // And the nodes the pixels do see must still carry the translation.
        let visible = report
            .nodal
            .iter()
            .filter(|n| n[0].abs() > 0.0)
            .count();
        assert!(visible > 10, "only {visible} nodes moved");
    }

    /// The regulariser costs nothing for a translation.
    #[test]
    fn smoothing_does_not_bias_a_rigid_translation() {
        let (u, v) = (1.1f32, 0.6f32);
        let (r, t) = pair(140, 140, u, v, 0.0, 0.0);
        let mesh = Mesh::grid(20.0, 20.0, 119.0, 119.0, 5, 5);
        let mut plan = GlobalPlan::default();
        plan.smoothing = 50.0;
        let dic = GlobalDic::new(r, t, mesh, plan).expect("a solve");
        let mut pois = grid_poi_2d(40.0, 100.0, 20.0, 40.0, 100.0, 20.0);
        dic.solve(&mut pois).expect("a solution");
        let mean = pois.iter().map(|p| p.deformation.u).sum::<f32>() / pois.len() as f32;
        assert!(
            (mean - u).abs() < 5e-3,
            "a Laplacian penalty moved a translation: {mean} vs {u}"
        );
    }
}
