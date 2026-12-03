//! Local plane fitting of a displacement field -- the original implementation's `RegionFit2D` and
//! `RegionFit3D`.
//!
//! # What it is for
//!
//! IC-GN needs an initial guess for every POI, and a subset-based guess (FFT-CC)
//! is expensive. When the specimen carries features that can be matched --
//! SIFT keypoints, or a coarse first pass -- the displacement field is already
//! known at a sparse set of points, and the deformation at any other point can
//! be read off a *local plane fit* to those points. That is all this module
//! does, and it is why it appears in the original implementation's pipeline between feature
//! matching and IC-GN.
//!
//! # The model
//!
//! For a 2D POI at `(x0, y0)` with neighbours `(xi, yi)` carrying displacements
//! `(ui, vi)`, both `u` and `v` are fitted to the same first-order plane
//!
//! ```text
//! u(x, y) = a + b * (x - x0) + c * (y - y0)
//! ```
//!
//! by QR least squares. The three coefficients are exactly the shape-function
//! parameters the original implementation calls `u`, `ux`, `uy`, so the fit drops straight into
//! `ShapeVector2D` with no conversion. The 3D case is the same with a fourth
//! column for `z`, giving `u, ux, uy, uz` and likewise for `v` and `w`.
//!
//! # Choosing the neighbours
//!
//! A radius search over the supplied cloud is tried first. If it turns up fewer
//! than `neighbor_min` points, a k-nearest search takes over -- so a POI in a
//! sparse corner still gets a fit, at the cost of reaching further than the
//! caller asked for. Below `neighbor_min` either way the POI is left **exactly
//! as it was**: no fit, no partial write, no sentinel. The caller can tell how
//! many were fitted from the return value of [`RegionFit2D::compute_all`].
//!
//! # The second-order terms
//!
//! A successful fit writes the six first-order parameters and sets `zncc` to
//! zero, and it also **zeros the six second-order terms**. That is not an
//! arbitrary choice: in the original implementation nothing ever writes `uxx..vyy` -- neither
//! `RegionFit` (six fields) nor `ICGN2D2` (six fields, its second-order solution
//! is discarded) -- so in the original implementation those slots are *always* zero. Zeroing them
//! here reproduces the original implementation's observable state instead of leaking a curvature
//! that a plane fit has no information about into a later IC-GN run.
//!
//! # `zncc` is set to zero, not to a sentinel
//!
//! `0.0` is [`ZNCC_RESET`](hicorr_core::poi::ZNCC_RESET), so a fitted POI reads
//! as "not yet correlated". That is the intent -- the fit is an initial guess,
//! not a measurement -- but it has a consequence worth stating: a POI that has
//! been region-fitted and *not* subsequently refined has `zncc = 0`, which
//! `zncc_is_valid` rejects, so it will be excluded from a strain fit and from
//! any later ZNCC-thresholded pass. Run IC-GN after this, always.

use hicorr_core::linalg;
use hicorr_core::poi::{Poi2D, Poi3D};
use hicorr_core::point::Point3D;
use rayon::prelude::*;

use crate::neighbor::NearestNeighbor;

/// A neighbour reduced to the four numbers a 2D fit reads.
///
/// Kept as its own type rather than borrowing the caller's `Poi2D` slice so
/// that the parallel pass below can write to the POI queue while reading the
/// neighbour cloud, with no aliasing and no lifetime parameter on the struct.
#[derive(Debug, Clone, Copy)]
struct Neighbor2D {
    x: f32,
    y: f32,
    u: f32,
    v: f32,
}

/// A neighbour reduced to the six numbers a 3D fit reads.
#[derive(Debug, Clone, Copy)]
struct Neighbor3D {
    x: f32,
    y: f32,
    z: f32,
    u: f32,
    v: f32,
    w: f32,
}

/// Per-worker scratch, so a region-fit pass allocates nothing per POI.
#[derive(Debug, Default)]
pub struct RegionFitWorkspace {
    matches: Vec<(u32, f32)>,
    k_idx: Vec<u32>,
    k_dist: Vec<f32>,
    design: Vec<f32>,
    values_u: Vec<f32>,
    values_v: Vec<f32>,
    values_w: Vec<f32>,
}

impl RegionFitWorkspace {
    /// Drop every scratch buffer, handing the memory back.
    ///
    /// Never needed for correctness -- the buffers only ever grow and are
    /// reused across POIs.
    pub fn reset(&mut self) {
        self.matches = Vec::new();
        self.k_idx = Vec::new();
        self.k_dist = Vec::new();
        self.design = Vec::new();
        self.values_u = Vec::new();
        self.values_v = Vec::new();
        self.values_w = Vec::new();
    }
}

/// The number of neighbour POIs a fit needs, shared by both dimensionalities.
fn usable_count(found: usize, neighbor_min: usize) -> bool {
    found >= neighbor_min
}

/// 2D local plane fit of a displacement field.
#[derive(Debug, Clone)]
pub struct RegionFit2D {
    search_radius: f32,
    neighbor_min: usize,
    neighbors: Vec<Neighbor2D>,
    positions: Vec<Point3D>,
    tree: NearestNeighbor,
    prepared: usize,
}

impl Default for RegionFit2D {
    fn default() -> Self {
        RegionFit2D::new(20.0, 7)
    }
}

impl RegionFit2D {
    /// A fitter that searches `search_radius` pixels for at least
    /// `neighbor_min` neighbours.
    pub fn new(search_radius: f32, neighbor_min: usize) -> Self {
        let mut tree = NearestNeighbor::new();
        tree.set_search_radius(search_radius);
        tree.set_search_k(neighbor_min.max(1));
        RegionFit2D {
            search_radius,
            neighbor_min: neighbor_min.max(1),
            neighbors: Vec::new(),
            positions: Vec::new(),
            tree,
            prepared: 0,
        }
    }

    /// Radius of the neighbour search, in pixels.
    pub fn search_radius(&self) -> f32 {
        self.search_radius
    }

    /// Minimum neighbour count for a fit to be attempted.
    pub fn neighbor_min(&self) -> usize {
        self.neighbor_min
    }

    /// How many neighbours the last [`RegionFit2D::prepare`] was given.
    pub fn neighbor_count(&self) -> usize {
        self.prepared
    }

    /// Set the search radius. Requires a new `prepare` call.
    pub fn set_search_radius(&mut self, r: f32) {
        self.search_radius = r;
        self.tree.set_search_radius(r);
        self.prepared = 0;
    }

    /// Set the minimum neighbour count. Requires a new `prepare` call.
    pub fn set_neighbor_min(&mut self, n: usize) {
        self.neighbor_min = n.max(1);
        self.tree.set_search_k(self.neighbor_min);
        self.prepared = 0;
    }

    /// Snapshot the cloud of *reliable* POIs and build the search tree over it.
    ///
    /// "Reliable" is the caller's judgement -- typically the POIs that already
    /// carry a trusted displacement, such as the SIFT-matched keypoints after
    /// [`FeatureAffine2D`](crate::feature::FeatureAffine2D) has assigned them,
    /// or the output of a coarse first pass.
    pub fn prepare(&mut self, neighbors: &[Poi2D]) {
        self.neighbors.clear();
        self.positions.clear();
        self.neighbors.reserve(neighbors.len());
        self.positions.reserve(neighbors.len());
        for p in neighbors {
            self.neighbors.push(Neighbor2D {
                x: p.x(),
                y: p.y(),
                u: p.deformation.u,
                v: p.deformation.v,
            });
            self.positions.push(Point3D::new(p.x(), p.y(), 0.0));
        }
        self.tree.clear();
        self.tree.assign_points(&self.positions);
        self.tree.set_search_radius(self.search_radius);
        self.tree.set_search_k(self.neighbor_min);
        self.tree.construct();
        self.prepared = self.neighbors.len();
    }

    /// Collect the neighbours of `query` into `ws`.
    ///
    /// Radius search first, k-nearest as a fallback when the radius is short.
    /// Returns the number of usable neighbours, which is `0` when there are
    /// fewer than `neighbor_min` either way.
    fn collect(&self, query: Point3D, ws: &mut RegionFitWorkspace) -> usize {
        let n = self.tree.radius_search(query, &mut ws.matches);
        if usable_count(n, self.neighbor_min) {
            ws.design.clear();
            ws.values_u.clear();
            ws.values_v.clear();
            for &(idx, _) in ws.matches.iter() {
                let s = &self.neighbors[idx as usize];
                ws.design.push(1.0);
                ws.design.push(s.x - query.x);
                ws.design.push(s.y - query.y);
                ws.values_u.push(s.u);
                ws.values_v.push(s.v);
            }
            return n;
        }

        let k = self.neighbor_min;
        let n = self
            .tree
            .knn_search(query, k, &mut ws.k_idx, &mut ws.k_dist);
        ws.design.clear();
        ws.values_u.clear();
        ws.values_v.clear();
        for i in 0..n {
            let s = &self.neighbors[ws.k_idx[i] as usize];
            ws.design.push(1.0);
            ws.design.push(s.x - query.x);
            ws.design.push(s.y - query.y);
            ws.values_u.push(s.u);
            ws.values_v.push(s.v);
        }
        n
    }

    /// Fit one POI in place. Returns `true` if a fit was written.
    pub fn compute(&self, poi: &mut Poi2D, ws: &mut RegionFitWorkspace) -> bool {
        let query = Point3D::new(poi.x(), poi.y(), 0.0);
        let m = self.collect(query, ws);
        if !usable_count(m, self.neighbor_min) {
            return false;
        }
        let (Some(gu), Some(gv)) = (
            linalg::lstsq_qr(&ws.design, &ws.values_u, m, 3),
            linalg::lstsq_qr(&ws.design, &ws.values_v, m, 3),
        ) else {
            return false;
        };
        let d = &mut poi.deformation;
        d.u = gu[0];
        d.ux = gu[1];
        d.uy = gu[2];
        d.v = gv[0];
        d.vx = gv[1];
        d.vy = gv[2];
        // See the module docs: a plane fit carries no curvature, and the original implementation's
        // equivalent state always has these at zero.
        d.uxx = 0.0;
        d.uxy = 0.0;
        d.uyy = 0.0;
        d.vxx = 0.0;
        d.vxy = 0.0;
        d.vyy = 0.0;
        poi.result.zncc = 0.0;
        true
    }

    /// Fit every POI, returning how many were written.
    ///
    /// The count is the only way to tell a fitted POI from an untouched one
    /// afterwards, because both are left without a sentinel.
    pub fn compute_all(&self, pois: &mut [Poi2D]) -> usize {
        if pois.is_empty() {
            return 0;
        }
        debug_assert_eq!(
            self.prepared,
            self.neighbors.len(),
            "RegionFit2D::prepare must be called before compute_all"
        );
        pois.par_iter_mut()
            .map_init(RegionFitWorkspace::default, |ws, poi| {
                self.compute(poi, ws) as usize
            })
            .sum()
    }

    /// Fit every POI on the calling thread.
    ///
    /// Exists so that a caller already inside a parallel region does not
    /// oversubscribe the machine, and so the parallel and serial paths can be
    /// checked against each other.
    pub fn compute_all_serial(&self, pois: &mut [Poi2D]) -> usize {
        let mut ws = RegionFitWorkspace::default();
        let mut n = 0;
        for poi in pois.iter_mut() {
            n += self.compute(poi, &mut ws) as usize;
        }
        n
    }
}

/// 3D local plane fit of a displacement field.
#[derive(Debug, Clone)]
pub struct RegionFit3D {
    search_radius: f32,
    neighbor_min: usize,
    neighbors: Vec<Neighbor3D>,
    positions: Vec<Point3D>,
    tree: NearestNeighbor,
    prepared: usize,
}

impl Default for RegionFit3D {
    fn default() -> Self {
        RegionFit3D::new(20.0, 7)
    }
}

impl RegionFit3D {
    /// A fitter that searches `search_radius` voxels for at least
    /// `neighbor_min` neighbours.
    pub fn new(search_radius: f32, neighbor_min: usize) -> Self {
        let mut tree = NearestNeighbor::new();
        tree.set_search_radius(search_radius);
        tree.set_search_k(neighbor_min.max(1));
        RegionFit3D {
            search_radius,
            neighbor_min: neighbor_min.max(1),
            neighbors: Vec::new(),
            positions: Vec::new(),
            tree,
            prepared: 0,
        }
    }

    /// Radius of the neighbour search, in voxels.
    pub fn search_radius(&self) -> f32 {
        self.search_radius
    }

    /// Minimum neighbour count for a fit to be attempted.
    pub fn neighbor_min(&self) -> usize {
        self.neighbor_min
    }

    /// How many neighbours the last [`RegionFit3D::prepare`] was given.
    pub fn neighbor_count(&self) -> usize {
        self.prepared
    }

    /// Set the search radius. Requires a new `prepare` call.
    pub fn set_search_radius(&mut self, r: f32) {
        self.search_radius = r;
        self.tree.set_search_radius(r);
        self.prepared = 0;
    }

    /// Set the minimum neighbour count. Requires a new `prepare` call.
    pub fn set_neighbor_min(&mut self, n: usize) {
        self.neighbor_min = n.max(1);
        self.tree.set_search_k(self.neighbor_min);
        self.prepared = 0;
    }

    /// Snapshot the cloud of *reliable* POIs and build the search tree over it.
    pub fn prepare(&mut self, neighbors: &[Poi3D]) {
        self.neighbors.clear();
        self.positions.clear();
        self.neighbors.reserve(neighbors.len());
        self.positions.reserve(neighbors.len());
        for p in neighbors {
            self.neighbors.push(Neighbor3D {
                x: p.x(),
                y: p.y(),
                z: p.z(),
                u: p.deformation.u,
                v: p.deformation.v,
                w: p.deformation.w,
            });
            self.positions.push(Point3D::new(p.x(), p.y(), p.z()));
        }
        self.tree.clear();
        self.tree.assign_points(&self.positions);
        self.tree.set_search_radius(self.search_radius);
        self.tree.set_search_k(self.neighbor_min);
        self.tree.construct();
        self.prepared = self.neighbors.len();
    }

    /// Radius search first, k-nearest as a fallback; fills the design matrix.
    fn collect(&self, query: Point3D, ws: &mut RegionFitWorkspace) -> usize {
        let n = self.tree.radius_search(query, &mut ws.matches);
        ws.design.clear();
        ws.values_u.clear();
        ws.values_v.clear();
        ws.values_w.clear();
        if usable_count(n, self.neighbor_min) {
            for &(idx, _) in ws.matches.iter() {
                let s = &self.neighbors[idx as usize];
                ws.design.push(1.0);
                ws.design.push(s.x - query.x);
                ws.design.push(s.y - query.y);
                ws.design.push(s.z - query.z);
                ws.values_u.push(s.u);
                ws.values_v.push(s.v);
                ws.values_w.push(s.w);
            }
            return n;
        }

        let k = self.neighbor_min;
        let n = self
            .tree
            .knn_search(query, k, &mut ws.k_idx, &mut ws.k_dist);
        for i in 0..n {
            let s = &self.neighbors[ws.k_idx[i] as usize];
            ws.design.push(1.0);
            ws.design.push(s.x - query.x);
            ws.design.push(s.y - query.y);
            ws.design.push(s.z - query.z);
            ws.values_u.push(s.u);
            ws.values_v.push(s.v);
            ws.values_w.push(s.w);
        }
        n
    }

    /// Fit one POI in place. Returns `true` if a fit was written.
    pub fn compute(&self, poi: &mut Poi3D, ws: &mut RegionFitWorkspace) -> bool {
        let query = Point3D::new(poi.x(), poi.y(), poi.z());
        let m = self.collect(query, ws);
        if !usable_count(m, self.neighbor_min) {
            return false;
        }
        let (Some(gu), Some(gv), Some(gw)) = (
            linalg::lstsq_qr(&ws.design, &ws.values_u, m, 4),
            linalg::lstsq_qr(&ws.design, &ws.values_v, m, 4),
            linalg::lstsq_qr(&ws.design, &ws.values_w, m, 4),
        ) else {
            return false;
        };
        let d = &mut poi.deformation;
        d.u = gu[0];
        d.ux = gu[1];
        d.uy = gu[2];
        d.uz = gu[3];
        d.v = gv[0];
        d.vx = gv[1];
        d.vy = gv[2];
        d.vz = gv[3];
        d.w = gw[0];
        d.wx = gw[1];
        d.wy = gw[2];
        d.wz = gw[3];
        poi.result.zncc = 0.0;
        true
    }

    /// Fit every POI, returning how many were written.
    pub fn compute_all(&self, pois: &mut [Poi3D]) -> usize {
        if pois.is_empty() {
            return 0;
        }
        debug_assert_eq!(self.prepared, self.neighbors.len());
        pois.par_iter_mut()
            .map_init(RegionFitWorkspace::default, |ws, poi| {
                self.compute(poi, ws) as usize
            })
            .sum()
    }

    /// Fit every POI on the calling thread.
    pub fn compute_all_serial(&self, pois: &mut [Poi3D]) -> usize {
        let mut ws = RegionFitWorkspace::default();
        let mut n = 0;
        for poi in pois.iter_mut() {
            n += self.compute(poi, &mut ws) as usize;
        }
        n
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A cloud sampling the exact affine field
    /// `u = 1 + 0.01 dx + 0.002 dy`, `v = -2 + 0.003 dx - 0.004 dy`
    /// on a `n x n` lattice of pitch `pitch` centred on the origin.
    fn affine_cloud_2d(n: i32, pitch: f32) -> Vec<Poi2D> {
        let mut v = Vec::new();
        for i in -n..=n {
            for j in -n..=n {
                let (x, y) = (j as f32 * pitch, i as f32 * pitch);
                let mut p = Poi2D::new(x, y);
                p.deformation.u = 1.0 + 0.01 * x + 0.002 * y;
                p.deformation.v = -2.0 + 0.003 * x - 0.004 * y;
                v.push(p);
            }
        }
        v
    }

    #[test]
    fn a_plane_field_is_recovered_exactly() {
        let cloud = affine_cloud_2d(6, 2.0);
        let fit = {
            let mut f = RegionFit2D::new(8.0, 7);
            f.prepare(&cloud);
            f
        };
        // A POI at the origin: the fitted value is the field at the origin, and
        // the gradients are the field's gradients.
        let mut poi = Poi2D::new(0.0, 0.0);
        let mut ws = RegionFitWorkspace::default();
        assert!(fit.compute(&mut poi, &mut ws));
        assert!(
            (poi.deformation.u - 1.0).abs() < 1e-5,
            "u = {}",
            poi.deformation.u
        );
        assert!((poi.deformation.ux - 0.01).abs() < 1e-6);
        assert!((poi.deformation.uy - 0.002).abs() < 1e-6);
        assert!((poi.deformation.v + 2.0).abs() < 1e-5);
        assert!((poi.deformation.vx - 0.003).abs() < 1e-6);
        assert!((poi.deformation.vy + 0.004).abs() < 1e-6);
    }

    /// A point away from the centre still gets the *local* value, because the
    /// design matrix is centred on the POI.
    #[test]
    fn the_fit_is_centred_on_the_poi() {
        let cloud = affine_cloud_2d(8, 2.0);
        let fit = {
            let mut f = RegionFit2D::new(9.0, 7);
            f.prepare(&cloud);
            f
        };
        let mut poi = Poi2D::new(6.0, -4.0);
        let mut ws = RegionFitWorkspace::default();
        assert!(fit.compute(&mut poi, &mut ws));
        let expect_u = 1.0 + 0.01 * 6.0 + 0.002 * -4.0;
        let expect_v = -2.0 + 0.003 * 6.0 - 0.004 * -4.0;
        assert!((poi.deformation.u - expect_u).abs() < 1e-5);
        assert!((poi.deformation.v - expect_v).abs() < 1e-5);
    }

    #[test]
    fn a_fit_clears_zncc_and_the_second_order_terms() {
        let cloud = affine_cloud_2d(6, 2.0);
        let mut fit = RegionFit2D::new(8.0, 7);
        fit.prepare(&cloud);
        let mut poi = Poi2D::new(0.0, 0.0);
        poi.result.zncc = 0.97;
        poi.deformation.uxx = 5.0;
        poi.deformation.vyy = -5.0;
        let mut ws = RegionFitWorkspace::default();
        assert!(fit.compute(&mut poi, &mut ws));
        assert_eq!(poi.result.zncc, 0.0);
        assert_eq!(poi.deformation.uxx, 0.0);
        assert_eq!(poi.deformation.vyy, 0.0);
    }

    /// Too few neighbours means *no* write at all -- not a zeroed fit.
    #[test]
    fn too_few_neighbours_leaves_the_poi_alone() {
        let cloud: Vec<Poi2D> = (0..3)
            .map(|i| {
                let mut p = Poi2D::new(i as f32, 0.0);
                p.deformation.u = 7.0;
                p
            })
            .collect();
        let mut fit = RegionFit2D::new(1.0, 7);
        fit.prepare(&cloud);
        let mut poi = Poi2D::new(0.0, 0.0);
        poi.deformation.u = 123.0;
        poi.result.zncc = 0.9;
        let mut ws = RegionFitWorkspace::default();
        assert!(!fit.compute(&mut poi, &mut ws));
        assert_eq!(poi.deformation.u, 123.0);
        assert_eq!(poi.result.zncc, 0.9);
    }

    /// The k-nearest fallback must rescue a POI whose radius search came up
    /// short, and it must reach *outside* the radius to do so.
    #[test]
    fn the_knn_fallback_reaches_past_the_radius() {
        // Neighbours on a wide lattice: a radius of 3 sees nothing.
        let cloud = affine_cloud_2d(5, 10.0);
        let mut fit = RegionFit2D::new(3.0, 7);
        fit.prepare(&cloud);
        let mut poi = Poi2D::new(0.0, 0.0);
        let mut ws = RegionFitWorkspace::default();
        assert!(
            fit.compute(&mut poi, &mut ws),
            "the kNN fallback should have fitted this"
        );
        assert!((poi.deformation.u - 1.0).abs() < 1e-4);
    }

    #[test]
    fn the_parallel_and_serial_passes_agree() {
        let cloud = affine_cloud_2d(6, 2.0);
        let mut fit = RegionFit2D::new(8.0, 7);
        fit.prepare(&cloud);

        let mut pois: Vec<Poi2D> = (0..400)
            .map(|i| Poi2D::new((i % 20) as f32 * 1.5 - 15.0, (i / 20) as f32 * 1.5 - 15.0))
            .collect();
        let mut serial = pois.clone();

        let n_par = fit.compute_all(&mut pois);
        let n_ser = fit.compute_all_serial(&mut serial);
        assert_eq!(n_par, n_ser);
        assert!(n_par > 0);
        for (a, b) in pois.iter().zip(&serial) {
            assert_eq!(a.deformation.u, b.deformation.u);
            assert_eq!(a.deformation.vx, b.deformation.vx);
            assert_eq!(a.result.zncc, b.result.zncc);
        }
    }

    #[test]
    fn a_3d_plane_field_is_recovered_exactly() {
        let mut cloud = Vec::new();
        for i in -5..=5 {
            for j in -5..=5 {
                for k in -5..=5 {
                    let (x, y, z) = (k as f32 * 2.0, j as f32 * 2.0, i as f32 * 2.0);
                    let mut p = Poi3D::new(x, y, z);
                    p.deformation.u = 0.5 + 0.01 * x + 0.002 * y - 0.003 * z;
                    p.deformation.v = -0.25 + 0.004 * x - 0.005 * y + 0.001 * z;
                    p.deformation.w = 1.5 - 0.002 * x + 0.003 * y + 0.006 * z;
                    cloud.push(p);
                }
            }
        }
        let mut fit = RegionFit3D::new(6.0, 7);
        fit.prepare(&cloud);
        let mut poi = Poi3D::new(2.0, 2.0, 2.0);
        let mut ws = RegionFitWorkspace::default();
        assert!(fit.compute(&mut poi, &mut ws));
        assert!((poi.deformation.ux - 0.01).abs() < 1e-5);
        assert!((poi.deformation.uz + 0.003).abs() < 1e-5);
        assert!((poi.deformation.wz - 0.006).abs() < 1e-5);
        assert_eq!(poi.result.zncc, 0.0);
    }

    /// The neighbour cloud is snapshotted at `prepare` time, so later edits to
    /// the caller's POIs cannot change a fit that is already prepared.
    #[test]
    fn prepare_snapshots_the_cloud() {
        let mut cloud = affine_cloud_2d(6, 2.0);
        let mut fit = RegionFit2D::new(8.0, 7);
        fit.prepare(&cloud);
        for p in cloud.iter_mut() {
            p.deformation.u = 999.0;
        }
        let mut poi = Poi2D::new(0.0, 0.0);
        let mut ws = RegionFitWorkspace::default();
        assert!(fit.compute(&mut poi, &mut ws));
        assert!(
            (poi.deformation.u - 1.0).abs() < 1e-5,
            "the snapshot was not taken"
        );
    }

    #[test]
    fn an_empty_cloud_fits_nothing_and_does_not_panic() {
        let mut fit = RegionFit2D::new(8.0, 7);
        fit.prepare(&[]);
        let mut pois = vec![Poi2D::new(0.0, 0.0), Poi2D::new(1.0, 1.0)];
        assert_eq!(fit.compute_all(&mut pois), 0);
        assert_eq!(pois[0].deformation.u, 0.0);
    }

    #[test]
    fn an_empty_poi_queue_is_not_a_panic() {
        let cloud = affine_cloud_2d(3, 2.0);
        let mut fit = RegionFit2D::new(8.0, 7);
        fit.prepare(&cloud);
        let mut none: Vec<Poi2D> = Vec::new();
        assert_eq!(fit.compute_all(&mut none), 0);
    }
}
