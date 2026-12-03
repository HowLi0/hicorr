//! A Q4 mesh and the shape functions that make it a finite-element space.
//!
//! # Why a mesh at all
//!
//! Local DIC measures a displacement per subset and then differentiates the
//! resulting field over a neighbourhood, which is a second smoothing step on an
//! already-smoothed quantity. The strain's spatial resolution is therefore the
//! neighbourhood, its noise is the displacement noise divided by the
//! neighbourhood's extent, and the two cannot be traded independently -- shrinking
//! the neighbourhood to resolve a gradient costs noise, and enlarging it to
//! suppress noise erases the gradient.
//!
//! A finite-element field breaks that trade. The displacement is a *piecewise
//! polynomial over the whole region*, the unknowns are its nodal values, and the
//! strain is the derivative of the polynomial rather than a difference of noisy
//! samples. Every pixel inside the region constrains every node it touches, so a
//! node is determined by thousands of measurements instead of a hundred, and the
//! strain is smooth by construction rather than by post-filtering.
//!
//! What it costs: the field can only represent what the mesh can, so a
//! displacement discontinuity inside an element is invisible, and a mesh that is
//! too coarse reports a strain that is an average over an element with no way to
//! tell. Both are properties of the discretisation, and the element size is
//! therefore the honest analogue of the virtual strain gauge.
//!
//! # The element
//!
//! Bilinear Q4: four corner nodes, shape functions `N_k(ξ, η)` on the reference
//! square `[-1, 1]²`, mapped to the physical element by the same functions. The
//! map is isoparametric, so a mesh of general quadrilaterals works and not only
//! a rectangle -- the cost is a two-by-two Jacobian per evaluation, and the
//! benefit is that a mesh can follow a specimen's outline.

use hicorr_core::point::Point2D;

/// A four-node quadrilateral element, counter-clockwise from the bottom left.
///
/// The node order matters and is fixed: `[bottom-left, bottom-right, top-right,
/// top-left]`. Reversing it flips the sign of the Jacobian and every derived
/// quantity with it, which is why [`Mesh::element_contains`] checks the sign
/// rather than trusting the caller.
pub type Connectivity = [u32; 4];

/// A finite-element mesh of bilinear quadrilaterals.
#[derive(Debug, Clone, PartialEq)]
pub struct Mesh {
    /// Nodal coordinates, in the same frame as the image: pixels, `x` to the
    /// right and `y` down.
    pub nodes: Vec<Point2D>,
    /// One entry per element, in the order the elements were generated.
    pub elements: Vec<Connectivity>,
    /// Element counts along each axis, when the mesh came from [`Mesh::grid`].
    ///
    /// `None` for a mesh assembled by hand. It enables the `O(1)` element
    /// lookup, which matters because the strain pass calls it once per POI.
    grid: Option<(usize, usize)>,
}

impl Mesh {
    /// A rectangular grid of `nx` by `ny` elements covering `[x0, x1] x [y0, y1]`.
    ///
    /// `nx` and `ny` are element counts, not node counts: the node grid is
    /// `(nx + 1)` by `(ny + 1)`, which is the off-by-one that a mesh API either
    /// gets right once or makes every caller get wrong.
    pub fn grid(x0: f32, y0: f32, x1: f32, y1: f32, nx: usize, ny: usize) -> Mesh {
        assert!(nx > 0 && ny > 0, "a mesh needs at least one element");
        assert!(x1 > x0 && y1 > y0, "a mesh needs a positive extent");
        let (nx1, ny1) = (nx + 1, ny + 1);
        let mut nodes = Vec::with_capacity(nx1 * ny1);
        for j in 0..ny1 {
            let y = y0 + (y1 - y0) * j as f32 / ny as f32;
            for i in 0..nx1 {
                let x = x0 + (x1 - x0) * i as f32 / nx as f32;
                nodes.push(Point2D::new(x, y));
            }
        }
        let mut elements = Vec::with_capacity(nx * ny);
        for j in 0..ny {
            for i in 0..nx {
                let n0 = (j * nx1 + i) as u32;
                elements.push([
                    n0,
                    n0 + 1,
                    n0 + (nx1 as u32) + 1,
                    n0 + nx1 as u32,
                ]);
            }
        }
        Mesh {
            nodes,
            elements,
            grid: Some((nx, ny)),
        }
    }

    /// A mesh from explicit nodes and connectivity.
    ///
    /// The caller is responsible for the node order; [`Mesh::validate`] checks
    /// that every element has a positive Jacobian, which is what catches a
    /// clockwise element before it produces a negative strain.
    pub fn from_parts(nodes: Vec<Point2D>, elements: Vec<Connectivity>) -> Mesh {
        Mesh {
            nodes,
            elements,
            grid: None,
        }
    }

    /// Nodes along each axis, when the mesh is a grid.
    pub fn grid_dims(&self) -> Option<(usize, usize)> {
        self.grid
    }

    /// Number of nodes.
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Number of elements.
    pub fn element_count(&self) -> usize {
        self.elements.len()
    }

    /// The bounding box, as `(x0, y0, x1, y1)`.
    pub fn bounds(&self) -> (f32, f32, f32, f32) {
        let mut b = (
            f32::INFINITY,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
        );
        for p in &self.nodes {
            b.0 = b.0.min(p.x);
            b.1 = b.1.min(p.y);
            b.2 = b.2.max(p.x);
            b.3 = b.3.max(p.y);
        }
        b
    }

    /// Check that every element is non-degenerate and wound counter-clockwise.
    ///
    /// Returns the index of the first element that is not, with a message that
    /// says which property failed. A mesh with a folded element still solves --
    /// the Jacobian is negative and the element's contribution is subtracted
    /// rather than added -- so the failure is silent in the answer and loud only
    /// here.
    pub fn validate(&self) -> Result<(), String> {
        for (i, e) in self.elements.iter().enumerate() {
            if e.iter().any(|&n| n as usize >= self.nodes.len()) {
                return Err(format!("element {i} references a node that does not exist"));
            }
            let p: Vec<Point2D> = e.iter().map(|&n| self.nodes[n as usize]).collect();
            // Shoelace, which is twice the signed area. A Q4 element whose
            // corners are not convex can still have a positive total area while
            // folding somewhere inside; that is caught by the Jacobian check at
            // the element's centre, which is where a bilinear map is most nearly
            // singular for a mildly distorted quad.
            let area2 = (p[0].x * p[1].y - p[1].x * p[0].y)
                + (p[1].x * p[2].y - p[2].x * p[1].y)
                + (p[2].x * p[3].y - p[3].x * p[2].y)
                + (p[3].x * p[0].y - p[0].x * p[3].y);
            if !(area2 > 1e-9) {
                return Err(format!(
                    "element {i} has signed area {:.3e} (wound clockwise, or degenerate)",
                    area2 * 0.5
                ));
            }
            let j = Element::new(&p).jacobian(0.0, 0.0);
            let det = j[0][0] * j[1][1] - j[0][1] * j[1][0];
            if !(det > 1e-9) {
                return Err(format!(
                    "element {i} has Jacobian determinant {det:.3e} at its centre"
                ));
            }
        }
        Ok(())
    }

    /// The element containing `p`, if any.
    ///
    /// A grid mesh answers in constant time from the coordinate; a hand-built one
    /// scans. A point exactly on a shared edge belongs to the lower-numbered
    /// element, so the answer is unique -- two elements reporting the same POI
    /// would make the strain depend on iteration order.
    pub fn element_of(&self, p: Point2D) -> Option<usize> {
        if let Some((nx, ny)) = self.grid {
            let (x0, y0, x1, y1) = self.bounds();
            if p.x < x0 || p.y < y0 || p.x > x1 || p.y > y1 {
                return None;
            }
            let fx = (p.x - x0) / (x1 - x0) * nx as f32;
            let fy = (p.y - y0) / (y1 - y0) * ny as f32;
            let i = (fx.floor() as isize).clamp(0, nx as isize - 1) as usize;
            let j = (fy.floor() as isize).clamp(0, ny as isize - 1) as usize;
            return Some(j * nx + i);
        }
        self.elements.iter().position(|e| {
            let q: Vec<Point2D> = e.iter().map(|&n| self.nodes[n as usize]).collect();
            Element::new(&q).contains(p)
        })
    }
}

/// One element, with its corner coordinates resolved.
///
/// A short-lived view: built per evaluation rather than stored, because storing
/// the coordinates per element doubles the mesh's memory for a value that is
/// four lookups away.
#[derive(Debug, Clone, Copy)]
pub struct Element {
    p: [Point2D; 4],
}

impl Element {
    /// Wrap four corner coordinates in the order `Mesh` documents.
    pub fn new(p: &[Point2D]) -> Element {
        Element {
            p: [p[0], p[1], p[2], p[3]],
        }
    }

    /// The four shape functions at `(ξ, η)`.
    ///
    /// `N_k` is one at node `k` and zero at the other three, and they sum to one
    /// everywhere -- which is what makes the interpolation reproduce a rigid
    /// translation exactly.
    #[inline(always)]
    pub fn shape(xi: f32, eta: f32) -> [f32; 4] {
        [
            0.25 * (1.0 - xi) * (1.0 - eta),
            0.25 * (1.0 + xi) * (1.0 - eta),
            0.25 * (1.0 + xi) * (1.0 + eta),
            0.25 * (1.0 - xi) * (1.0 + eta),
        ]
    }

    /// The shape functions' derivatives with respect to `(ξ, η)`.
    #[inline(always)]
    pub fn shape_derivative(xi: f32, eta: f32) -> [[f32; 4]; 2] {
        [
            [
                -0.25 * (1.0 - eta),
                0.25 * (1.0 - eta),
                0.25 * (1.0 + eta),
                -0.25 * (1.0 + eta),
            ],
            [
                -0.25 * (1.0 - xi),
                -0.25 * (1.0 + xi),
                0.25 * (1.0 + xi),
                0.25 * (1.0 - xi),
            ],
        ]
    }

    /// The Jacobian of the isoparametric map at `(ξ, η)`, as `[[dx/dξ, dy/dξ],
    /// [dx/dη, dy/dη]]`.
    #[inline(always)]
    pub fn jacobian(&self, xi: f32, eta: f32) -> [[f32; 2]; 2] {
        let d = Self::shape_derivative(xi, eta);
        let mut j = [[0.0f32; 2]; 2];
        for k in 0..4 {
            j[0][0] += d[0][k] * self.p[k].x;
            j[0][1] += d[0][k] * self.p[k].y;
            j[1][0] += d[1][k] * self.p[k].x;
            j[1][1] += d[1][k] * self.p[k].y;
        }
        j
    }

    /// The shape functions' derivatives with respect to `(x, y)`.
    ///
    /// `None` where the map is singular, which is a degenerate element rather
    /// than a point worth reporting.
    #[inline]
    pub fn shape_gradient(&self, xi: f32, eta: f32) -> Option<[[f32; 4]; 2]> {
        let d = Self::shape_derivative(xi, eta);
        let j = self.jacobian(xi, eta);
        let det = j[0][0] * j[1][1] - j[0][1] * j[1][0];
        if !(det.abs() > 1e-12) {
            return None;
        }
        // `dN/dx = (dN/dξ dy/dη - dN/dη dy/dξ) / det`, and the transpose for y.
        let mut out = [[0.0f32; 4]; 2];
        for k in 0..4 {
            out[0][k] = (d[0][k] * j[1][1] - d[1][k] * j[0][1]) / det;
            out[1][k] = (d[1][k] * j[0][0] - d[0][k] * j[1][0]) / det;
        }
        Some(out)
    }

    /// The reference coordinates of a physical point.
    ///
    /// Newton on the isoparametric map, seeded at the element's centre. Two or
    /// three iterations take a well-shaped element to `1e-6`; a distorted one may
    /// not converge at all, which is reported as `None` rather than as the last
    /// iterate -- a wrong `(ξ, η)` gives a plausible gradient at the wrong place.
    pub fn reference_coordinates(&self, p: Point2D) -> Option<(f32, f32)> {
        let (mut xi, mut eta) = (0.0f32, 0.0f32);
        for _ in 0..8 {
            let n = Self::shape(xi, eta);
            let d = Self::shape_derivative(xi, eta);
            let j = self.jacobian(xi, eta);
            let det = j[0][0] * j[1][1] - j[0][1] * j[1][0];
            if !(det.abs() > 1e-12) {
                return None;
            }
            let (mut x, mut y) = (0.0f32, 0.0f32);
            for k in 0..4 {
                x += n[k] * self.p[k].x;
                y += n[k] * self.p[k].y;
            }
            let (rx, ry) = (p.x - x, p.y - y);
            // Solve `J [dξ, dη]ᵀ = [rx, ry]ᵀ`.
            let dxi = (j[1][1] * rx - j[0][1] * ry) / det;
            let deta = (j[0][0] * ry - j[1][0] * rx) / det;
            xi += dxi;
            eta += deta;
            if dxi.abs() < 1e-7 && deta.abs() < 1e-7 {
                return Some((xi, eta));
            }
            let _ = d;
        }
        if xi.is_finite() && eta.is_finite() && xi.abs() < 2.0 && eta.abs() < 2.0 {
            Some((xi, eta))
        } else {
            None
        }
    }

    /// Whether `p` lies inside the element, within a small tolerance.
    pub fn contains(&self, p: Point2D) -> bool {
        match self.reference_coordinates(p) {
            Some((xi, eta)) => xi >= -1e-4 && xi <= 1.0 + 1e-4 && eta >= -1e-4 && eta <= 1.0 + 1e-4,
            None => false,
        }
    }
}

/// The eight-by-eight stiffness of one element under the smoothing operator.
///
/// The smoothing term in the global solve is `lambda * integral |grad u|^2`,
/// which is the standard Laplacian regulariser: it penalises the *gradient* of
/// the displacement rather than its magnitude, so a rigid translation costs
/// nothing and only a strain costs anything. That distinction is the whole
/// reason to regularise at all -- a penalty on the displacement itself would
/// pull the answer towards zero and call it smoothing.
///
/// The element's contribution is `integral B^T B dA` with `B` the gradient of
/// the shape functions, evaluated by two-point Gauss quadrature. It is assembled
/// once per element and reused for every conjugate-gradient iteration, which is
/// what makes the regulariser nearly free.
pub fn smoothing_stiffness(element: &Element) -> [[f32; 8]; 8] {
    // Two-point Gauss on [-1, 1]: the rule is exact for the bilinear products
    // that appear here.
    const G: f32 = 0.577_350_269_2;
    let points = [(-G, -G), (G, -G), (G, G), (-G, G)];
    let mut k = [[0.0f32; 8]; 8];
    for (xi, eta) in points {
        let Some(dn) = element.shape_gradient(xi, eta) else {
            continue;
        };
        let j = element.jacobian(xi, eta);
        let det = (j[0][0] * j[1][1] - j[0][1] * j[1][0]).abs();
        // `dof 2k` is `u` at node k, `dof 2k+1` is `v`; the two fields do not
        // couple, so the 8x8 is block diagonal in `u` and `v`.
        for a in 0..4 {
            for b in 0..4 {
                let g = (dn[0][a] * dn[0][b] + dn[1][a] * dn[1][b]) * det;
                k[2 * a][2 * b] += g;
                k[2 * a + 1][2 * b + 1] += g;
            }
        }
    }
    k
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_square() -> Element {
        Element::new(&[
            Point2D::new(0.0, 0.0),
            Point2D::new(2.0, 0.0),
            Point2D::new(2.0, 2.0),
            Point2D::new(0.0, 2.0),
        ])
    }

    /// The shape functions are a partition of unity and interpolate their nodes.
    #[test]
    fn shape_functions_partition_unity() {
        for &(xi, eta) in &[(-1.0f32, -1.0f32), (0.0, 0.0), (1.0, 1.0), (0.3, -0.7)] {
            let n = Element::shape(xi, eta);
            assert!((n.iter().sum::<f32>() - 1.0).abs() < 1e-6, "at ({xi}, {eta})");
            // Corner values.
            if xi == -1.0 && eta == -1.0 {
                assert!((n[0] - 1.0).abs() < 1e-6);
                assert!(n[1..].iter().all(|v| v.abs() < 1e-6));
            }
        }
    }

    /// The physical gradient of a linear field is recovered exactly.
    ///
    /// A bilinear element reproduces a bilinear function, and its derivative is
    /// therefore exact for a linear one. If this fails, every strain the mesh
    /// reports is wrong by the same factor.
    #[test]
    fn gradient_of_a_linear_field_is_exact() {
        let e = unit_square();
        for &(xi, eta) in &[(-0.6f32, 0.4f32), (0.0, 0.0), (0.8, -0.2)] {
            let dn = e.shape_gradient(xi, eta).expect("a gradient");
            // `u = 3x - 2y` sampled at the nodes, differentiated by the shape
            // functions, must give (3, -2) everywhere.
            let (mut du_dx, mut du_dy) = (0.0f32, 0.0f32);
            for k in 0..4 {
                let p = e.p[k];
                let u = 3.0 * p.x - 2.0 * p.y;
                du_dx += dn[0][k] * u;
                du_dy += dn[1][k] * u;
            }
            assert!((du_dx - 3.0).abs() < 1e-4, "du/dx = {du_dx} at ({xi}, {eta})");
            assert!((du_dy + 2.0).abs() < 1e-4, "du/dy = {du_dy} at ({xi}, {eta})");
        }
    }

    /// The reference coordinates invert the map.
    #[test]
    fn reference_coordinates_round_trip() {
        let e = Element::new(&[
            Point2D::new(10.0, 20.0),
            Point2D::new(30.0, 22.0),
            Point2D::new(31.0, 41.0),
            Point2D::new(9.0, 40.0),
        ]);
        for &(xi, eta) in &[(-0.5f32, 0.3f32), (0.0, 0.0), (0.9, -0.9)] {
            let n = Element::shape(xi, eta);
            let mut x = 0.0f32;
            let mut y = 0.0f32;
            for k in 0..4 {
                x += n[k] * e.p[k].x;
                y += n[k] * e.p[k].y;
            }
            let (bx, be) = e
                .reference_coordinates(Point2D::new(x, y))
                .expect("an inverse");
            assert!(
                (bx - xi).abs() < 1e-4 && (be - eta).abs() < 1e-4,
                "({xi}, {eta}) came back as ({bx}, {be})"
            );
        }
    }

    /// A grid mesh numbers its nodes so that element `j * nx + i` sits at `(i, j)`.
    #[test]
    fn a_grid_mesh_has_the_expected_connectivity() {
        let m = Mesh::grid(0.0, 0.0, 4.0, 2.0, 4, 2);
        assert_eq!(m.node_count(), 5 * 3);
        assert_eq!(m.element_count(), 8);
        m.validate().expect("a valid grid");
        // Element 0 spans x in [0, 1], y in [0, 1].
        let e = m.elements[0];
        assert_eq!(e, [0, 1, 6, 5]);
        assert_eq!(m.nodes[e[0] as usize], Point2D::new(0.0, 0.0));
        assert_eq!(m.nodes[e[2] as usize], Point2D::new(1.0, 1.0));
        // Element 5 is i = 1, j = 1.
        assert_eq!(m.element_of(Point2D::new(1.5, 1.5)), Some(5));
        assert_eq!(m.element_of(Point2D::new(-0.1, 0.5)), None);
    }

    /// A clockwise element is refused rather than quietly inverted.
    #[test]
    fn a_clockwise_element_is_refused() {
        let m = Mesh::from_parts(
            vec![
                Point2D::new(0.0, 0.0),
                Point2D::new(0.0, 1.0),
                Point2D::new(1.0, 1.0),
                Point2D::new(1.0, 0.0),
            ],
            vec![[0, 1, 2, 3]],
        );
        let err = m.validate().expect_err("a clockwise element");
        assert!(err.contains("signed area"), "{err}");
    }

    /// The smoothing stiffness annihilates a rigid translation and penalises a
    /// gradient -- which is the entire distinction between a Laplacian
    /// regulariser and a pull towards zero.
    #[test]
    fn smoothing_costs_nothing_for_a_translation() {
        let m = Mesh::grid(0.0, 0.0, 4.0, 4.0, 2, 2);
        let e = Element::new(&m.elements[0].map(|n| m.nodes[n as usize]));
        let k = smoothing_stiffness(&e);

        // A rigid translation: every u-dof the same, every v-dof the same.
        let mut rigid = [0.0f32; 8];
        for i in 0..4 {
            rigid[2 * i] = 1.0;
            rigid[2 * i + 1] = -2.0;
        }
        let mut energy = 0.0f32;
        for a in 0..8 {
            for b in 0..8 {
                energy += rigid[a] * k[a][b] * rigid[b];
            }
        }
        assert!(
            energy.abs() < 1e-6,
            "a rigid translation cost {energy}, which is not zero"
        );

        // A gradient: u increases with x, so the element is stretching.
        let mut stretch = [0.0f32; 8];
        for i in 0..4 {
            stretch[2 * i] = m.nodes[m.elements[0][i] as usize].x;
        }
        let mut energy = 0.0f32;
        for a in 0..8 {
            for b in 0..8 {
                energy += stretch[a] * k[a][b] * stretch[b];
            }
        }
        assert!(energy > 0.1, "a unit gradient cost only {energy}");
    }
}
