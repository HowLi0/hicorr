//! Approximate nearest-neighbour search over a point cloud.
//!
//! The original implementation delegates this to nanoflann; this is a compact, allocation-free
//! static kd-tree that covers the two queries the library needs:
//!
//! * radius search -- used by `Strain` to collect the POIs inside a
//!   displacement-fitting subregion;
//! * k-nearest-neighbour search -- the fallback when the radius search returns
//!   too few points.
//!
//! The tree is built once and then queried from many threads, so it is
//! immutable after [`NearestNeighbor::construct`] and trivially `Sync`.

use hicorr_core::point::{Point2D, Point3D};

/// Number of points in a leaf.
const LEAF_SIZE: usize = 16;

#[derive(Debug, Clone, Copy, Default)]
struct Node {
    /// Split axis (0 = x, 1 = y, 2 = z); `255` marks a leaf.
    axis: u8,
    split: f32,
    left: u32,
    right: u32,
    start: u32,
    end: u32,
}

impl Node {
    #[inline(always)]
    fn is_leaf(&self) -> bool {
        self.axis == 255
    }
}

/// A static kd-tree over 3D points.
///
/// 2D points are stored with `z = 0`, which is how the original implementation uses it for 2D DIC.
#[derive(Debug, Clone, Default)]
pub struct NearestNeighbor {
    points: Vec<Point3D>,
    /// Permutation of point indices, partitioned by the tree structure.
    order: Vec<u32>,
    nodes: Vec<Node>,
    root: u32,
    search_radius: f32,
    search_k: usize,
}

impl NearestNeighbor {
    /// An empty index.
    pub fn new() -> Self {
        NearestNeighbor {
            root: u32::MAX,
            search_radius: 16.0,
            search_k: 16,
            ..Default::default()
        }
    }

    /// Drop all points and tree nodes.
    pub fn clear(&mut self) {
        self.points.clear();
        self.order.clear();
        self.nodes.clear();
        self.root = u32::MAX;
    }

    /// Index a set of 3D points.
    pub fn assign_points(&mut self, points: &[Point3D]) {
        self.clear();
        self.points.extend_from_slice(points);
        self.order = (0..self.points.len() as u32).collect();
    }

    /// Index a set of 2D points (lifted to `z = 0`).
    pub fn assign_points_2d(&mut self, points: &[Point2D]) {
        self.clear();
        self.points.reserve(points.len());
        for p in points {
            self.points.push(Point3D::new(p.x, p.y, 0.0));
        }
        self.order = (0..self.points.len() as u32).collect();
    }

    /// Radius used by [`NearestNeighbor::radius_search`].
    pub fn search_radius(&self) -> f32 {
        self.search_radius
    }

    /// Set the radius used by [`NearestNeighbor::radius_search`].
    pub fn set_search_radius(&mut self, r: f32) {
        self.search_radius = r;
    }

    /// `k` used by [`NearestNeighbor::knn_search`].
    pub fn search_k(&self) -> usize {
        self.search_k
    }

    /// Set `k` used by [`NearestNeighbor::knn_search`].
    pub fn set_search_k(&mut self, k: usize) {
        self.search_k = k;
    }

    /// Number of indexed points.
    pub fn len(&self) -> usize {
        self.points.len()
    }

    /// True when nothing has been indexed.
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// All indexed points.
    pub fn points(&self) -> &[Point3D] {
        &self.points
    }

    /// Build the tree. Must be called before any query.
    pub fn construct(&mut self) {
        self.nodes.clear();
        if self.points.is_empty() {
            self.root = u32::MAX;
            return;
        }
        self.order = (0..self.points.len() as u32).collect();
        let n = self.points.len();
        let mut nodes = Vec::with_capacity(2 * (n / LEAF_SIZE + 1) + 4);
        // `build_rec` borrows `points` immutably and `order`/`nodes` mutably, so
        // take the pieces out of `self` for the duration of the build.
        let points = std::mem::take(&mut self.points);
        let mut order = std::mem::take(&mut self.order);
        let root = build_rec(&points, &mut order, 0, n, &mut nodes, 0);
        self.points = points;
        self.order = order;
        self.nodes = nodes;
        self.root = root;
    }

    /// Collect the points within [`NearestNeighbor::search_radius`] of `query`.
    ///
    /// Returns the number of matches and appends `(point index, distance)` pairs
    /// to `out`.
    pub fn radius_search(&self, query: Point3D, out: &mut Vec<(u32, f32)>) -> usize {
        out.clear();
        if self.root == u32::MAX {
            return 0;
        }
        let r2 = self.search_radius * self.search_radius;
        // Depth-first, so the stack holds one pending sibling per level; 128 is
        // far more than a balanced tree of any realistic size needs. It is not
        // allowed to *fill up*, though: the old code checked `sp < len` before
        // pushing and silently dropped the near subtree when it did, which made
        // a point at the edge of a cloud search a neighbourhood it did not have.
        // A wrong neighbour set is worse than a slow answer, so a full stack
        // falls back to a linear scan.
        let mut stack = [0u32; 128];
        let mut sp = 0usize;
        stack[sp] = self.root;
        sp += 1;

        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp] as usize];
            if node.is_leaf() {
                for &pi in &self.order[node.start as usize..node.end as usize] {
                    let p = self.points[pi as usize];
                    let d2 = (p.x - query.x) * (p.x - query.x)
                        + (p.y - query.y) * (p.y - query.y)
                        + (p.z - query.z) * (p.z - query.z);
                    if d2 <= r2 {
                        out.push((pi, d2.sqrt()));
                    }
                }
                continue;
            }
            let q = match node.axis {
                0 => query.x,
                1 => query.y,
                _ => query.z,
            };
            let delta = q - node.split;
            // Visit the near side first so the far side is often pruned.
            let (near, far) = if delta <= 0.0 {
                (node.left, node.right)
            } else {
                (node.right, node.left)
            };
            let want_far = delta * delta <= r2;
            if sp + if want_far { 2 } else { 1 } > stack.len() {
                return self.radius_search_linear(query, r2, out);
            }
            if want_far {
                stack[sp] = far;
                sp += 1;
            }
            stack[sp] = near;
            sp += 1;
        }
        out.len()
    }

    /// Every point within `r2`, by scanning the whole cloud.
    ///
    /// The correct answer at the price of `O(n)`. Reached only when the
    /// traversal's fixed stack would overflow, which is a property of the tree
    /// and the radius rather than of the query, so it either never happens for a
    /// given problem or happens for every query in it.
    fn radius_search_linear(&self, query: Point3D, r2: f32, out: &mut Vec<(u32, f32)>) -> usize {
        out.clear();
        for (i, p) in self.points.iter().enumerate() {
            let d2 = (p.x - query.x) * (p.x - query.x)
                + (p.y - query.y) * (p.y - query.y)
                + (p.z - query.z) * (p.z - query.z);
            if d2 <= r2 {
                out.push((i as u32, d2.sqrt()));
            }
        }
        out.len()
    }

    /// Collect the `k` nearest points to `query`.
    ///
    /// Returns the number of matches and appends indices to `out_idx` and
    /// Euclidean distances to `out_dist`, ordered nearest first.
    pub fn knn_search(
        &self,
        query: Point3D,
        k: usize,
        out_idx: &mut Vec<u32>,
        out_dist: &mut Vec<f32>,
    ) -> usize {
        out_idx.clear();
        out_dist.clear();
        if self.root == u32::MAX || k == 0 {
            return 0;
        }
        // Bounded max-heap: keep the k smallest squared distances seen so far.
        let mut heap: Vec<(f32, u32)> = Vec::with_capacity(k + 1);
        let mut stack = [0u32; 64];
        let mut sp = 0usize;
        stack[sp] = self.root;
        sp += 1;

        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp] as usize];
            if node.is_leaf() {
                for &pi in &self.order[node.start as usize..node.end as usize] {
                    let p = self.points[pi as usize];
                    let d2 = (p.x - query.x) * (p.x - query.x)
                        + (p.y - query.y) * (p.y - query.y)
                        + (p.z - query.z) * (p.z - query.z);
                    if heap.len() < k {
                        heap.push((d2, pi));
                        // The push may violate the heap property at the new
                        // leaf, so rebuild once the buffer is full.
                        if heap.len() == k {
                            heapify(&mut heap);
                        }
                    } else if d2 < heap[0].0 {
                        heap[0] = (d2, pi);
                        sift_down(&mut heap, 0);
                    }
                }
                continue;
            }
            let q = match node.axis {
                0 => query.x,
                1 => query.y,
                _ => query.z,
            };
            let delta = q - node.split;
            let (near, far) = if delta <= 0.0 {
                (node.left, node.right)
            } else {
                (node.right, node.left)
            };
            let worst = if heap.len() < k {
                f32::INFINITY
            } else {
                heap[0].0
            };
            if delta * delta <= worst && sp < stack.len() {
                stack[sp] = far;
                sp += 1;
            }
            if sp < stack.len() {
                stack[sp] = near;
                sp += 1;
            }
        }

        // Sort ascending and emit.
        heap.sort_unstable_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        for (d2, i) in heap {
            out_idx.push(i);
            out_dist.push(d2.sqrt());
        }
        out_idx.len()
    }

    /// `k`-nearest search using the configured `k`.
    pub fn knn_search_default(
        &self,
        query: Point3D,
        out_idx: &mut Vec<u32>,
        out_dist: &mut Vec<f32>,
    ) -> usize {
        self.knn_search(query, self.search_k, out_idx, out_dist)
    }
}

/// Restore the max-heap property, starting from index `i`.
///
/// The heap is a plain `Vec<(squared distance, point index)>` whose root is the
/// *largest* squared distance seen so far -- the one to evict when a closer
/// point shows up.
#[inline]
fn sift_down(heap: &mut [(f32, u32)], mut i: usize) {
    let n = heap.len();
    loop {
        let l = 2 * i + 1;
        let r = l + 1;
        let mut largest = i;
        if l < n && heap[l].0 > heap[largest].0 {
            largest = l;
        }
        if r < n && heap[r].0 > heap[largest].0 {
            largest = r;
        }
        if largest == i {
            break;
        }
        heap.swap(i, largest);
        i = largest;
    }
}

/// Turn an arbitrary slice into a max-heap in O(n).
#[inline]
fn heapify(heap: &mut [(f32, u32)]) {
    if heap.len() < 2 {
        return;
    }
    for i in (0..heap.len() / 2).rev() {
        sift_down(heap, i);
    }
}

/// Recursively build the tree over `order[lo..hi]`.
///
/// `lo`/`hi` are indices into the *global* `order` array, so a leaf can record
/// its span directly and the queries can read the points back without a second
/// indirection level.
fn build_rec(
    points: &[Point3D],
    order: &mut [u32],
    lo: usize,
    hi: usize,
    nodes: &mut Vec<Node>,
    depth: usize,
) -> u32 {
    let node_idx = nodes.len() as u32;
    let n = hi - lo;
    nodes.push(Node {
        axis: 255,
        split: 0.0,
        left: u32::MAX,
        right: u32::MAX,
        start: lo as u32,
        end: hi as u32,
    });
    if n <= LEAF_SIZE {
        return node_idx;
    }

    // Split on the axis with the widest spread.
    let mut lo_b = [f32::INFINITY; 3];
    let mut hi_b = [f32::NEG_INFINITY; 3];
    for &pi in &order[lo..hi] {
        let p = points[pi as usize];
        for (a, v) in [p.x, p.y, p.z].into_iter().enumerate() {
            lo_b[a] = lo_b[a].min(v);
            hi_b[a] = hi_b[a].max(v);
        }
    }
    let spread = [hi_b[0] - lo_b[0], hi_b[1] - lo_b[1], hi_b[2] - lo_b[2]];
    let axis = if spread[0] >= spread[1] && spread[0] >= spread[2] {
        0
    } else if spread[1] >= spread[2] {
        1
    } else {
        2
    };
    // Degenerate cloud (all points identical) -> leaf, avoids infinite recursion.
    //
    // Written as a negated `>` rather than `<=` on purpose: if the spread is
    // NaN the comparison is false and the negation is true, so a corrupt
    // coordinate stops the recursion instead of driving it forever.
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    if !(spread[axis] > 0.0) {
        return node_idx;
    }

    let key = |pi: u32| match axis {
        0 => points[pi as usize].x,
        1 => points[pi as usize].y,
        _ => points[pi as usize].z,
    };
    let mid = lo + n / 2;
    order[lo..hi].select_nth_unstable_by(mid - lo, |&a, &b| {
        key(a)
            .partial_cmp(&key(b))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let split = key(order[mid]);
    let _ = depth;

    let left = build_rec(points, order, lo, mid, nodes, depth + 1);
    let right = build_rec(points, order, mid, hi, nodes, depth + 1);
    nodes[node_idx as usize] = Node {
        axis: axis as u8,
        split,
        left,
        right,
        start: lo as u32,
        end: hi as u32,
    };
    node_idx
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid(n: usize) -> Vec<Point3D> {
        let mut v = Vec::new();
        for z in 0..n {
            for y in 0..n {
                for x in 0..n {
                    v.push(Point3D::new(x as f32, y as f32, z as f32));
                }
            }
        }
        v
    }

    #[test]
    fn radius_search_matches_brute_force() {
        let pts = grid(10);
        let mut nn = NearestNeighbor::new();
        nn.assign_points(&pts);
        nn.set_search_radius(2.5);
        nn.construct();

        let query = Point3D::new(4.3, 5.1, 3.7);
        let mut got = Vec::new();
        nn.radius_search(query, &mut got);
        got.sort_by_key(|&(i, _)| i);

        let mut expect: Vec<u32> = (0..pts.len() as u32)
            .filter(|&i| {
                let p = pts[i as usize];
                (p - query).norm() <= 2.5
            })
            .collect();
        expect.sort_unstable();
        assert_eq!(got.len(), expect.len());
        assert_eq!(got.iter().map(|&(i, _)| i).collect::<Vec<_>>(), expect);
    }

    #[test]
    fn knn_matches_brute_force() {
        let pts = grid(8);
        let mut nn = NearestNeighbor::new();
        nn.assign_points(&pts);
        nn.construct();

        let query = Point3D::new(3.2, 4.9, 2.1);
        let mut idx = Vec::new();
        let mut dist = Vec::new();
        let k = 12;
        assert_eq!(nn.knn_search(query, k, &mut idx, &mut dist), k);

        let mut brute: Vec<(f32, u32)> = pts
            .iter()
            .enumerate()
            .map(|(i, p)| ((*p - query).norm(), i as u32))
            .collect();
        brute.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());

        for (rank, (&i, &d)) in idx.iter().zip(dist.iter()).enumerate() {
            assert!((d - brute[rank].0).abs() < 1e-4, "rank {rank}");
            // ties are possible on a regular grid, so only compare distances
            assert!((d - (pts[i as usize] - query).norm()).abs() < 1e-4);
        }
    }

    #[test]
    fn knn_when_k_exceeds_points() {
        let pts = vec![Point3D::new(0.0, 0.0, 0.0), Point3D::new(1.0, 0.0, 0.0)];
        let mut nn = NearestNeighbor::new();
        nn.assign_points(&pts);
        nn.construct();
        let mut idx = Vec::new();
        let mut dist = Vec::new();
        assert_eq!(
            nn.knn_search(Point3D::new(0.1, 0.0, 0.0), 5, &mut idx, &mut dist),
            2
        );
        assert_eq!(idx[0], 0);
    }

    #[test]
    fn handles_duplicate_points() {
        let pts = vec![Point3D::new(1.0, 1.0, 1.0); 100];
        let mut nn = NearestNeighbor::new();
        nn.assign_points(&pts);
        nn.construct();
        let mut out = Vec::new();
        nn.set_search_radius(0.5);
        assert_eq!(nn.radius_search(Point3D::new(1.0, 1.0, 1.0), &mut out), 100);
    }

    #[test]
    fn empty_index_is_safe() {
        let nn = NearestNeighbor::new();
        let mut out = Vec::new();
        assert_eq!(nn.radius_search(Point3D::ZERO, &mut out), 0);
        let mut idx = Vec::new();
        let mut dist = Vec::new();
        assert_eq!(nn.knn_search(Point3D::ZERO, 3, &mut idx, &mut dist), 0);
    }

    #[test]
    fn two_dimensional_input() {
        let pts: Vec<Point2D> = (0..10)
            .flat_map(|y| (0..10).map(move |x| Point2D::new(x as f32, y as f32)))
            .collect();
        let mut nn = NearestNeighbor::new();
        nn.assign_points_2d(&pts);
        nn.set_search_radius(1.1);
        nn.construct();
        let mut out = Vec::new();
        let n = nn.radius_search(Point3D::new(5.0, 5.0, 0.0), &mut out);
        assert_eq!(n, 5); // centre + 4 axis neighbours

        // Widening the radius past sqrt(2) also pulls in the four diagonals.
        nn.set_search_radius(1.5);
        let n = nn.radius_search(Point3D::new(5.0, 5.0, 0.0), &mut out);
        assert_eq!(n, 9);
    }
}
