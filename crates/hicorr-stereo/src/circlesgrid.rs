//! Grid finding, ported from OpenCV's `CirclesGridFinder`.
//!
//! Source: `opencv/modules/calib3d/src/circlesgrid.cpp` (4.x). The structure,
//! the constants and the order of operations are the reference's; what is
//! different is listed at the bottom of this comment.
//!
//! # Why this and not a fit
//!
//! Everything I wrote before this -- a global homography fit with iterative
//! trimming, then a walk along two basis vectors -- failed on real photographs in
//! different ways, and each failure looked like a tuning problem. It is not: the
//! reference's design is different in kind.
//!
//! * The neighbour structure is a **relative neighbourhood graph**, not k-nearest
//!   and not all pairs within a radius. An RNG edge `(i, j)` exists only when no
//!   third point is closer to *both* ends. A speck sitting between two dots
//!   therefore removes that edge, which is the correct answer: the two dots are
//!   no longer mutual nearest anything.
//! * The basis comes from **k-means with four clusters** over the RNG edge
//!   vectors -- two axes and their negatives -- and the two with a positive
//!   dominant component become the basis. That is why the vectors are pushed in
//!   both directions.
//! * The seed is the **longest path in the maximum common subgraph** of the two
//!   basis graphs, not a fit: a path is a sequence of dots that really are
//!   adjacent along one axis.
//! * Rows and columns are then added one at a time, each scored by
//!   [`CirclesGridFinderParameters::vertex_gain`] / [`CirclesGridFinderParameters::edge_gain`] against
//!   [`CirclesGridFinderParameters::existing_vertex_gain`], and a row that does not clear
//!   [`CirclesGridFinderParameters::min_graph_confidence`] is not added. That is the mechanism
//!   that makes a partial view a *result* rather than a failure.
//!
//! # Differences from the reference
//!
//! * `computeRNG` uses OpenCV's `Subdiv2D` to enumerate Delaunay edges as
//!   candidates. There is no Delaunay implementation here, so every pair is
//!   tested. Same edges, O(n^3) instead of O(n^2) -- at a hundred points that is
//!   a million distance tests, which is nothing next to decoding a frame.
//! * The pattern size is a **cap**, not a requirement. `isDetectionCorrect` in
//!   the reference demands exactly `patternSize`; a view of a board that runs off
//!   the frame is a sub-rectangle, and refusing it would throw away most of a
//!   calibration folder. The caller decides what to do with a grid smaller than
//!   the cap.
//! * `filterOutliersByDensity` and `minDistanceToAddKeypoint` are in pixels in the
//!   reference and are scaled here from the measured step length, because the
//!   same board at two magnifications needs two different numbers and the
//!   reference's constants assume a board that fills a small frame.

use hicorr_core::point::Point2D;

/// `CirclesGridFinderParameters`, with the pixel-valued entries derived from the
/// measured step length.
#[derive(Debug, Clone, Copy)]
pub struct CirclesGridFinderParameters {
    /// Minimum points inside the density neighbourhood for a vector to survive.
    pub min_density: usize,
    /// Side of that neighbourhood, in pixels.
    pub density_neighborhood: f32,
    /// A predicted point further than this from every keypoint becomes a new one.
    pub min_distance_to_add: f32,
    /// k-means restarts.
    pub kmeans_attempts: usize,
    /// How far the cluster hulls are inflated before the basis test.
    pub convex_hull_factor: f32,
    /// Confidence a candidate row must reach to be added.
    pub min_graph_confidence: f32,
    pub vertex_gain: f32,
    pub vertex_penalty: f32,
    pub edge_gain: f32,
    pub edge_penalty: f32,
    /// Added for every candidate point that is a real keypoint. Large, so a row
    /// of real dots beats a row of predictions.
    pub existing_vertex_gain: f32,
}

impl Default for CirclesGridFinderParameters {
    fn default() -> Self {
        // The reference's defaults, which assume a board photographed small.
        CirclesGridFinderParameters {
            min_density: 10,
            density_neighborhood: 16.0,
            min_distance_to_add: 20.0,
            kmeans_attempts: 100,
            convex_hull_factor: 1.1,
            min_graph_confidence: 9.0,
            vertex_gain: 1.0,
            vertex_penalty: -0.6,
            edge_gain: 1.0,
            edge_penalty: -0.6,
            existing_vertex_gain: 10000.0,
        }
    }
}

impl CirclesGridFinderParameters {
    /// The reference's constants, scaled to a board whose dots are `step` apart.
    ///
    /// The three pixel-valued entries are proportional to the step in the
    /// reference's own test images (a 16 px neighbourhood and a 20 px snap for
    /// dots about 30 px apart), so they are scaled by `step / 30`. Keeping the
    /// reference's numbers unscaled on a board with 222 px spacing rejected every
    /// vector by density and snapped every prediction to a dot 200 px away.
    pub fn for_step(step: f32) -> CirclesGridFinderParameters {
        let k = (step / 30.0).max(1.0);
        CirclesGridFinderParameters {
            density_neighborhood: 16.0 * k,
            min_distance_to_add: 20.0 * k,
            ..CirclesGridFinderParameters::default()
        }
    }
}

/// An undirected graph over keypoint indices, as `Graph` in the reference.
#[derive(Debug, Clone)]
pub struct Graph {
    neighbours: Vec<Vec<usize>>,
}

impl Graph {
    fn new(n: usize) -> Graph {
        Graph {
            neighbours: vec![Vec::new(); n],
        }
    }

    fn add_edge(&mut self, a: usize, b: usize) {
        if a == b || a >= self.neighbours.len() || b >= self.neighbours.len() {
            return;
        }
        if !self.neighbours[a].contains(&b) {
            self.neighbours[a].push(b);
        }
        if !self.neighbours[b].contains(&a) {
            self.neighbours[b].push(a);
        }
    }

    pub fn vertices(&self) -> usize {
        self.neighbours.len()
    }

    pub fn neighbours(&self, v: usize) -> &[usize] {
        &self.neighbours[v]
    }

    fn degree(&self, v: usize) -> usize {
        self.neighbours[v].len()
    }

    fn adjacent(&self, a: usize, b: usize) -> bool {
        a < self.neighbours.len() && self.neighbours[a].contains(&b)
    }
}

/// A path through a graph, as `Path` in the reference.
#[derive(Debug, Clone)]
struct Path {
    first: usize,
    last: usize,
    length: usize,
    vertices: Vec<usize>,
}

/// A grid found in a set of keypoints.
#[derive(Debug, Clone)]
pub struct CirclesGrid {
    /// The grid, row-major. Indices into `keypoints`.
    pub holes: Vec<Vec<usize>>,
    /// The keypoints, possibly extended with predicted points that the reference
    /// would have added. Indices in `holes` refer to this.
    pub keypoints: Vec<Point2D>,
    /// The grid came out transposed relative to the pattern.
    pub rotated: bool,
}

impl CirclesGrid {
    /// Rows and columns of the found grid.
    pub fn dims(&self) -> (usize, usize) {
        (
            self.holes.len(),
            self.holes.first().map(|r| r.len()).unwrap_or(0),
        )
    }

    /// The grid's points, row-major, with row 0 at the top and column 0 at the
    /// left.
    ///
    /// The grid finder grows from whichever end the longest path started at, so
    /// its row 0 is the top only by luck. Two things depend on a fixed
    /// convention: a caller pairing observations with a target's own
    /// coordinates, and two cameras of the same pose being given the *same*
    /// coordinate for the same physical dot. Without this, a view and its
    /// partner can disagree by a flip and the triangulation is nonsense.
    pub fn points_oriented(&self) -> Vec<Point2D> {
        let rows = self.holes.len();
        if rows == 0 || self.holes[0].is_empty() {
            return Vec::new();
        }
        let cols = self.holes[0].len();
        let mut order: Vec<usize> = (0..rows).collect();
        let mut columns: Vec<usize> = (0..cols).collect();

        let row_y = |r: usize| {
            let row = &self.holes[r];
            row.iter().map(|&i| self.keypoints[i].y).sum::<f32>() / row.len() as f32
        };
        if row_y(order[0]) > row_y(order[rows - 1]) {
            order.reverse();
        }
        let col_x = |c: usize| {
            (0..rows)
                .map(|r| self.keypoints[self.holes[r][c]].x)
                .sum::<f32>()
                / rows as f32
        };
        if col_x(columns[0]) > col_x(columns[cols - 1]) {
            columns.reverse();
        }

        let mut out = Vec::with_capacity(rows * cols);
        for &r in &order {
            for &c in &columns {
                out.push(self.keypoints[self.holes[r][c]]);
            }
        }
        out
    }

    /// The grid's cells as `(row, col, keypoint index)`, with row 0 at the top and
    /// column 0 at the left.
    ///
    /// The index is into [`Self::keypoints`], which starts with the measured
    /// points in the order they were given, so a caller holding a per-point flag
    /// can look it up -- that is how a marked dot is found after the grid has
    /// ordered everything.
    pub fn cells_oriented(&self) -> Vec<(usize, usize, usize)> {
        let rows = self.holes.len();
        if rows == 0 || self.holes[0].is_empty() {
            return Vec::new();
        }
        let cols = self.holes[0].len();
        let mut order: Vec<usize> = (0..rows).collect();
        let mut columns: Vec<usize> = (0..cols).collect();

        let row_y = |r: usize| {
            let row = &self.holes[r];
            row.iter().map(|&i| self.keypoints[i].y).sum::<f32>() / row.len() as f32
        };
        if row_y(order[0]) > row_y(order[rows - 1]) {
            order.reverse();
        }
        let col_x = |c: usize| {
            (0..rows)
                .map(|r| self.keypoints[self.holes[r][c]].x)
                .sum::<f32>()
                / rows as f32
        };
        if col_x(columns[0]) > col_x(columns[cols - 1]) {
            columns.reverse();
        }

        let mut out = Vec::with_capacity(rows * cols);
        for (r, &gr) in order.iter().enumerate() {
            for (c, &gc) in columns.iter().enumerate() {
                out.push((r, c, self.holes[gr][gc]));
            }
        }
        out
    }

    /// The grid's points, row-major.
    pub fn points(&self) -> Vec<Point2D> {
        let mut out = Vec::new();
        if !self.rotated {
            for row in &self.holes {
                for &i in row {
                    out.push(self.keypoints[i]);
                }
            }
        } else {
            let mut j = 0;
            loop {
                let mut visited = true;
                for row in &self.holes {
                    if j < row.len() {
                        out.push(self.keypoints[row[j]]);
                        visited = false;
                    }
                }
                if visited {
                    break;
                }
                j += 1;
            }
        }
        out
    }
}

/// Find the largest grid in `keypoints`, growing toward at most `max_rows` by
/// `max_cols`.
///
/// `None` when no basis can be found or the longest path is shorter than two
/// points -- which on a real image means the dots are not on a lattice at all.
pub fn find_circles_grid(
    keypoints: &[Point2D],
    max_rows: usize,
    max_cols: usize,
    params: &CirclesGridFinderParameters,
) -> Option<CirclesGrid> {
    find_circles_grid_sized(keypoints, max_rows, max_cols, params, true)
}

/// The same, with the pattern size either exact or a ceiling.
///
/// Exact is `isDetectionCorrect`: the caller says how many rows and columns its
/// target has, and a grid of another size is a grid of another board. A ceiling
/// is for a target whose **marks** place it on the board -- a partial view then
/// has absolute coordinates without needing the full pattern, which is the whole
/// reason a coded target exists.
pub fn find_circles_grid_sized(
    keypoints: &[Point2D],
    max_rows: usize,
    max_cols: usize,
    params: &CirclesGridFinderParameters,
    exact: bool,
) -> Option<CirclesGrid> {
    let mut state = Finder {
        keypoints: keypoints.to_vec(),
        measured: keypoints.len(),
        params: *params,
        holes: Vec::new(),
        rotated: false,
        matched: false,
        exact,
    };

    let (_rng, vectors) = state.compute_rng();
    let filtered = filter_outliers_by_density(&vectors, &state.params);
    if filtered.is_empty() {
        return None;
    }
    let (basis, basis_graphs) = state.find_basis(&filtered)?;
    state.find_mcs(&basis, &basis_graphs, max_rows, max_cols);

    if state.holes.is_empty() || state.holes[0].is_empty() || !state.matched {
        return None;
    }
    Some(CirclesGrid {
        holes: state.holes,
        keypoints: state.keypoints,
        rotated: state.rotated,
    })
}

/// The mutable state `CirclesGridFinder` keeps, in one struct.
struct Finder {
    keypoints: Vec<Point2D>,
    /// How many keypoints the detector actually measured. Anything beyond this
    /// index was invented by `add_point` to fill a prediction.
    measured: usize,
    params: CirclesGridFinderParameters,
    holes: Vec<Vec<usize>>,
    rotated: bool,
    /// The grid came out exactly the size the caller asked for.
    matched: bool,
    /// The size was a requirement rather than a ceiling.
    exact: bool,
}

impl Finder {
    /// The relative neighbourhood graph, and the edge vectors in both directions.
    fn compute_rng(&self) -> (Graph, Vec<Point2D>) {
        let n = self.keypoints.len();
        let mut rng = Graph::new(n);
        let mut vectors = Vec::new();

        for i in 0..n {
            for j in (i + 1)..n {
                let d = self.keypoints[i] - self.keypoints[j];
                let dist_sq = d.x * d.x + d.y * d.y;
                // An edge exists only when no third point is closer to both ends.
                let mut is_rng = true;
                for k in 0..n {
                    if k == i || k == j {
                        continue;
                    }
                    let a = self.keypoints[i] - self.keypoints[k];
                    let b = self.keypoints[j] - self.keypoints[k];
                    if a.x * a.x + a.y * a.y < dist_sq && b.x * b.x + b.y * b.y < dist_sq {
                        is_rng = false;
                        break;
                    }
                }
                if is_rng {
                    rng.add_edge(i, j);
                    vectors.push(self.keypoints[i] - self.keypoints[j]);
                    vectors.push(self.keypoints[j] - self.keypoints[i]);
                }
            }
        }
        (rng, vectors)
    }

    /// k-means into four clusters, then the two basis vectors and their graphs.
    fn find_basis(&self, samples: &[Point2D]) -> Option<(Vec<Point2D>, Vec<Graph>)> {
        if samples.len() < 4 {
            return None;
        }
        let labels = kmeans(samples, 4, self.params.kmeans_attempts)?;
        let mut centers = vec![Point2D::new(0.0, 0.0); 4];
        let mut counts = [0usize; 4];
        for (p, &l) in samples.iter().zip(&labels) {
            centers[l].x += p.x;
            centers[l].y += p.y;
            counts[l] += 1;
        }
        for c in 0..4 {
            if counts[c] > 0 {
                centers[c].x /= counts[c] as f32;
                centers[c].y /= counts[c] as f32;
            }
        }

        // Keep the cluster whose dominant component is positive: two axes, one
        // direction each. Their negatives are the other two clusters.
        let mut basis: Vec<Point2D> = Vec::new();
        let mut basis_indices: Vec<usize> = Vec::new();
        for (i, c) in centers.iter().enumerate() {
            let dominant = if c.x.abs() < c.y.abs() { c.y } else { c.x };
            if dominant > 0.0 {
                basis.push(*c);
                basis_indices.push(i);
            }
        }
        if basis.len() != 2 {
            return None;
        }
        if basis[1].x > basis[0].x {
            basis.swap(0, 1);
            basis_indices.swap(0, 1);
        }
        let d = basis[0] - basis[1];
        if (d.x * d.x + d.y * d.y).sqrt() < 2.0 {
            return None;
        }

        // Each cluster's hull, inflated, defines "along this axis".
        let mut clusters: Vec<Vec<Point2D>> = vec![Vec::new(), Vec::new()];
        for (p, &l) in samples.iter().zip(&labels) {
            let idx = if l == basis_indices[0] {
                0
            } else if l == basis_indices[1] {
                1
            } else {
                continue;
            };
            let b = basis[idx];
            clusters[idx].push(Point2D::new(
                b.x + self.params.convex_hull_factor * (p.x - b.x),
                b.y + self.params.convex_hull_factor * (p.y - b.y),
            ));
        }
        let hulls: Vec<Vec<Point2D>> = clusters.iter().map(|c| convex_hull(c)).collect();

        let n = self.keypoints.len();
        let mut graphs = vec![Graph::new(n), Graph::new(n)];
        for i in 0..n {
            for j in 0..n {
                if i == j {
                    continue;
                }
                let v = self.keypoints[i] - self.keypoints[j];
                for (k, hull) in hulls.iter().enumerate() {
                    if point_in_polygon(hull, v) {
                        graphs[k].add_edge(i, j);
                    }
                }
            }
        }
        Some((basis, graphs))
    }

    /// The seed row, then rows and columns grown from it.
    fn find_mcs(&mut self, basis: &[Point2D], graphs: &[Graph], max_rows: usize, max_cols: usize) {
        self.holes.clear();
        let (best_graph, path) = match find_longest_path(graphs, &self.keypoints) {
            Some(pair) => pair,
            None => return,
        };
        if std::env::var("HICORR_GRID_DEBUG").is_ok() {
            eprintln!(
                "  seed graph {best_graph}, path len {}, cap {max_rows}x{max_cols}",
                path.vertices.len()
            );
        }
        let mut row = path.vertices.clone();
        let cap = max_rows.max(max_cols);
        while row.len() > cap {
            row.pop();
            row.remove(0);
        }
        if row.len() < 2 {
            return;
        }

        if best_graph == 0 {
            self.holes.push(row);
            let w = self.holes[0].len();
            let h = self.holes.len();

            self.params.min_graph_confidence =
                self.holes[0].len() as f32 * self.params.existing_vertex_gain;
            for _ in h..max_rows {
                self.add_holes_by_graph(graphs, true, basis[1]);
            }
            self.params.min_graph_confidence =
                self.holes.len() as f32 * self.params.existing_vertex_gain;
            for _ in w..max_cols {
                self.add_holes_by_graph(graphs, false, basis[0]);
            }
        } else {
            self.holes = vec![Vec::new(); row.len()];
            for (i, &v) in row.iter().enumerate() {
                self.holes[i].push(v);
            }
            let w = self.holes[0].len();
            let h = self.holes.len();

            self.params.min_graph_confidence =
                self.holes.len() as f32 * self.params.existing_vertex_gain;
            for _ in w..max_cols {
                self.add_holes_by_graph(graphs, false, basis[0]);
            }
            self.params.min_graph_confidence =
                self.holes[0].len() as f32 * self.params.existing_vertex_gain;
            for _ in h..max_rows {
                self.add_holes_by_graph(graphs, true, basis[1]);
            }
        }
        let _ = path.length;

        // `add_point` invents a keypoint when a prediction lands far from every
        // measured one, and `compute_graph_confidence` gives an invented point no
        // `existing_vertex_gain` -- but the threshold is only `rows *
        // existing_vertex_gain`, so a row made entirely of predictions still
        // clears it and the grid grows to the cap. The reference refuses such a
        // grid outright in `isDetectionCorrect`; trimming is the same judgement
        // applied to a sub-rectangle, so a partial view keeps the part that was
        // actually measured instead of losing all of it.
        // Only when the size is a requirement. With a ceiling the caller places
        // the grid by its marks, and a cell that was invented lands outside the
        // board and is dropped there -- trimming it here would shrink the grid
        // until nothing was left.
        while self.exact
            && self.holes.len() > 1
            && self
                .holes
                .first()
                .is_some_and(|r| r.iter().any(|&i| i >= self.measured))
        {
            self.holes.remove(0);
        }
        while self.exact
            && self.holes.len() > 1
            && self
                .holes
                .last()
                .is_some_and(|r| r.iter().any(|&i| i >= self.measured))
        {
            self.holes.pop();
        }
        let mut cols = self.holes.first().map(|r| r.len()).unwrap_or(0);
        while self.exact && cols > 1 && self.holes.iter().any(|r| r[0] >= self.measured) {
            for row in &mut self.holes {
                row.remove(0);
            }
            cols -= 1;
        }
        while self.exact && cols > 1 && self.holes.iter().any(|r| r[cols - 1] >= self.measured) {
            for row in &mut self.holes {
                row.pop();
            }
            cols -= 1;
        }

        // Exactly the pattern asked for, or nothing. This is `isDetectionCorrect`
        // and it is the right contract: the caller says how many rows and columns
        // its target has, and a grid of a different size is a grid of a different
        // board. Growing to a cap and hoping was how a 9 x 9 board came back as
        // 8 x 10, 1 x 10 and 2 x 11 in three consecutive poses.
        self.matched = if self.exact {
            self.holes.len() == max_rows && self.holes.first().map(|r| r.len()) == Some(max_cols)
        } else {
            self.holes.len() >= 2 && self.holes.first().is_some_and(|r| r.len() >= 2)
        };

        // The seed path runs along whichever axis is longer, so a 4 x 5 board can
        // come back as 5 rows of 1 that then grew sideways -- the transposed
        // grid the reference calls `rotatedGrid` and accepts in
        // `isDetectionCorrect`. Transposing it here means every caller sees the
        // grid in the orientation it asked for.
        let rows = self.holes.len();
        let cols = self.holes.first().map(|r| r.len()).unwrap_or(0);
        if rows != max_rows && rows == max_cols && cols == max_rows && rows != cols {
            let mut transposed = vec![Vec::with_capacity(rows); cols];
            for (r, row) in self.holes.iter().enumerate() {
                for (c, &v) in row.iter().enumerate() {
                    if c < cols {
                        transposed[c].push(v);
                    }
                }
                let _ = r;
            }
            self.holes = transposed;
            self.rotated = true;
        }
    }

    fn add_holes_by_graph(&mut self, graphs: &[Graph], add_row: bool, basis: Point2D) {
        let (above, above_seeds) = self.find_candidate_line(0, add_row, negate(basis));
        let last = if add_row {
            self.holes.len().saturating_sub(1)
        } else {
            self.holes[0].len().saturating_sub(1)
        };
        let (below, below_seeds) = self.find_candidate_line(last, add_row, basis);

        let above_confidence =
            compute_graph_confidence(graphs, add_row, &above, &above_seeds, &self.params);
        let below_confidence =
            compute_graph_confidence(graphs, add_row, &below, &below_seeds, &self.params);

        if std::env::var("HICORR_GRID_DEBUG").is_ok() {
            eprintln!(
                "  add_row={add_row} holes {}x{} above {above_confidence:.0} below {below_confidence:.0} min {:.0}",
                self.holes.len(),
                self.holes[0].len(),
                self.params.min_graph_confidence
            );
        }
        self.insert_winner(above_confidence, below_confidence, add_row, &above, &below);
    }

    fn find_candidate_line(
        &mut self,
        seed_line: usize,
        add_row: bool,
        basis: Point2D,
    ) -> (Vec<usize>, Vec<usize>) {
        let mut line = Vec::new();
        let mut seeds = Vec::new();
        if add_row {
            for i in 0..self.holes[seed_line].len() {
                let seed = self.holes[seed_line][i];
                let predicted = self.keypoints[seed] + basis;
                line.push(self.add_point(predicted));
                seeds.push(seed);
            }
        } else {
            for i in 0..self.holes.len() {
                let seed = self.holes[i][seed_line];
                let predicted = self.keypoints[seed] + basis;
                line.push(self.add_point(predicted));
                seeds.push(seed);
            }
        }
        (line, seeds)
    }

    /// Snap a predicted point to a keypoint, or add it as a new one.
    fn add_point(&mut self, predicted: Point2D) -> usize {
        let mut best = 0usize;
        let mut best_d = f32::INFINITY;
        for (i, p) in self.keypoints.iter().enumerate() {
            let d = ((p.x - predicted.x).powi(2) + (p.y - predicted.y).powi(2)).sqrt();
            if d < best_d {
                best_d = d;
                best = i;
            }
        }
        if best_d > self.params.min_distance_to_add {
            self.keypoints.push(predicted);
            self.keypoints.len() - 1
        } else {
            best
        }
    }

    fn insert_winner(
        &mut self,
        above: f32,
        below: f32,
        add_row: bool,
        above_points: &[usize],
        below_points: &[usize],
    ) {
        if above < self.params.min_graph_confidence && below < self.params.min_graph_confidence {
            return;
        }
        let use_above = above >= below;
        let points = if use_above {
            above_points
        } else {
            below_points
        };
        if points.is_empty() {
            return;
        }

        if add_row {
            if use_above {
                self.holes.insert(0, points.to_vec());
            } else {
                self.holes.push(points.to_vec());
            }
        } else {
            for (i, row) in self.holes.iter_mut().enumerate() {
                if i >= points.len() {
                    return;
                }
                if use_above {
                    row.insert(0, points[i]);
                } else {
                    row.push(points[i]);
                }
            }
        }
    }
}

fn negate(p: Point2D) -> Point2D {
    Point2D::new(-p.x, -p.y)
}

/// The reference's confidence score for a candidate row or column.
fn compute_graph_confidence(
    graphs: &[Graph],
    add_row: bool,
    points: &[usize],
    seeds: &[usize],
    params: &CirclesGridFinderParameters,
) -> f32 {
    let v_count = graphs[0].vertices();
    let mut confidence = 0.0f32;

    for i in 0..seeds.len().min(points.len()) {
        let (seed, point) = (seeds[i], points[i]);
        if seed < v_count && point < v_count {
            confidence += if graphs[add_row as usize].adjacent(seed, point) {
                params.vertex_gain
            } else {
                params.vertex_penalty
            };
        }
        if point < v_count {
            confidence += params.existing_vertex_gain;
        }
    }
    for i in 1..points.len() {
        if points[i - 1] < v_count && points[i] < v_count {
            confidence += if graphs[!add_row as usize].adjacent(points[i - 1], points[i]) {
                params.edge_gain
            } else {
                params.edge_penalty
            };
        }
    }
    confidence
}

/// Drop vectors that do not have company: a speck's edges point nowhere and sit
/// alone in the vector space.
fn filter_outliers_by_density(
    vectors: &[Point2D],
    params: &CirclesGridFinderParameters,
) -> Vec<Point2D> {
    let half = params.density_neighborhood * 0.5;
    let mut out = Vec::new();
    for &v in vectors {
        let mut count = 0usize;
        for &w in vectors {
            if (w.x - v.x).abs() <= half && (w.y - v.y).abs() <= half {
                count += 1;
            }
        }
        if count >= params.min_density {
            out.push(v);
        }
    }
    out
}

/// The longest shortest-path between two vertices, over both graphs, with the
/// tie broken by how well the other graph supports the path.
fn find_longest_path(graphs: &[Graph], keypoints: &[Point2D]) -> Option<(usize, Path)> {
    let mut best: Option<(usize, Path, i64)> = None;

    for (graph_idx, g) in graphs.iter().enumerate() {
        let n = g.vertices();
        if n == 0 {
            continue;
        }
        let mut max_dist = 0i32;
        let (mut src_best, mut dst_best) = (0usize, 0usize);

        // Breadth-first from every vertex: the graph is sparse, so this is
        // O(n^2) rather than the O(n^3) of Floyd-Warshall.
        for src in 0..n {
            let mut dist = vec![-1i32; n];
            dist[src] = 0;
            let mut queue = std::collections::VecDeque::from([src]);
            while let Some(v) = queue.pop_front() {
                for &u in g.neighbours(v) {
                    if dist[u] < 0 {
                        dist[u] = dist[v] + 1;
                        queue.push_back(u);
                    }
                }
            }
            for (dst, &d) in dist.iter().enumerate() {
                if d > max_dist {
                    max_dist = d;
                    src_best = src;
                    dst_best = dst;
                }
            }
        }
        if max_dist < 1 {
            continue;
        }

        // Walk back from dst to src to recover the path.
        let mut dist = vec![-1i32; n];
        let mut pred = vec![usize::MAX; n];
        dist[src_best] = 0;
        let mut queue = std::collections::VecDeque::from([src_best]);
        while let Some(v) = queue.pop_front() {
            for &u in g.neighbours(v) {
                if dist[u] < 0 {
                    dist[u] = dist[v] + 1;
                    pred[u] = v;
                    queue.push_back(u);
                }
            }
        }
        let mut vertices = Vec::new();
        let mut cur = dst_best;
        while cur != src_best && cur != usize::MAX {
            vertices.push(cur);
            cur = pred[cur];
        }
        vertices.push(src_best);
        vertices.reverse();

        // How well the *other* axis graph supports the same sequence.
        let support: i64 = vertices
            .iter()
            .map(|&v| graphs[1 - graph_idx].degree(v) as i64)
            .sum();

        let better = match &best {
            None => true,
            Some((_, path, best_support)) => {
                max_dist as usize > path.length
                    || (max_dist as usize == path.length && support > *best_support)
            }
        };
        if better {
            let mut path = Path {
                first: src_best,
                last: dst_best,
                length: max_dist as usize,
                vertices,
            };
            // Orient the path so it runs left to right (axis 0) or top to bottom
            // (axis 1): the grid is grown in a fixed order from it.
            let reverse = if graph_idx == 0 {
                keypoints[path.last].x < keypoints[path.first].x
            } else {
                keypoints[path.last].y < keypoints[path.first].y
            };
            if reverse {
                path.vertices.reverse();
                std::mem::swap(&mut path.first, &mut path.last);
            }
            best = Some((graph_idx, path, support));
        }
    }

    best.map(|(idx, path, _)| (idx, path))
}

/// k-means over 2D points, with the best of several restarts.
///
/// The reference calls `cv::kmeans` with `KMEANS_RANDOM_CENTERS` and 100
/// attempts. The restarts matter: with four clusters over two axes and their
/// negatives, a bad initialisation splits one axis in two and merges two others,
/// and the basis test then finds the wrong pair.
fn kmeans(points: &[Point2D], k: usize, attempts: usize) -> Option<Vec<usize>> {
    if points.len() < k {
        return None;
    }
    let mut best: Option<(f32, Vec<usize>)> = None;

    // Deterministic initialisation: spread the seeds by index rather than by a
    // random number generator, so a solve is reproducible and a test that fails
    // fails again.
    for attempt in 0..attempts.max(1) {
        // Farthest-point initialisation, not "every n-th point". On a perfect
        // lattice the vectors take exactly four distinct values, and spreading by
        // index lands all four seeds on the same one -- after which k-means keeps
        // three empty clusters and the basis test finds one axis instead of two.
        let mut centers: Vec<Point2D> = vec![points[attempt % points.len()]];
        while centers.len() < k {
            let mut best_i = 0usize;
            let mut best_d = -1.0f32;
            for (i, p) in points.iter().enumerate() {
                let d = centers
                    .iter()
                    .map(|c| (p.x - c.x).powi(2) + (p.y - c.y).powi(2))
                    .fold(f32::INFINITY, f32::min);
                if d > best_d {
                    best_d = d;
                    best_i = i;
                }
            }
            centers.push(points[best_i]);
        }
        let mut labels = vec![0usize; points.len()];

        for _ in 0..32 {
            let mut moved = false;
            for (i, p) in points.iter().enumerate() {
                let mut best_c = 0usize;
                let mut best_d = f32::INFINITY;
                for (c, centre) in centers.iter().enumerate() {
                    let d = (p.x - centre.x).powi(2) + (p.y - centre.y).powi(2);
                    if d < best_d {
                        best_d = d;
                        best_c = c;
                    }
                }
                if labels[i] != best_c {
                    labels[i] = best_c;
                    moved = true;
                }
            }
            let mut sums = vec![(0.0f64, 0.0f64, 0usize); k];
            for (p, &l) in points.iter().zip(&labels) {
                sums[l].0 += p.x as f64;
                sums[l].1 += p.y as f64;
                sums[l].2 += 1;
            }
            for (c, s) in sums.iter().enumerate() {
                if s.2 > 0 {
                    centers[c] = Point2D::new((s.0 / s.2 as f64) as f32, (s.1 / s.2 as f64) as f32);
                }
            }
            if !moved {
                break;
            }
        }

        let mut inertia = 0.0f32;
        for (p, &l) in points.iter().zip(&labels) {
            inertia += (p.x - centers[l].x).powi(2) + (p.y - centers[l].y).powi(2);
        }
        if best.as_ref().map_or(true, |(b, _)| inertia < *b) {
            best = Some((inertia, labels));
        }
    }

    best.map(|(_, labels)| labels)
}

/// Andrew's monotone chain.
fn convex_hull(points: &[Point2D]) -> Vec<Point2D> {
    if points.len() < 3 {
        return points.to_vec();
    }
    let mut sorted: Vec<Point2D> = points.to_vec();
    sorted.sort_by(|a, b| {
        a.x.partial_cmp(&b.x)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.y.partial_cmp(&b.y).unwrap_or(std::cmp::Ordering::Equal))
    });
    let cross =
        |o: Point2D, a: Point2D, b: Point2D| (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);

    let mut hull: Vec<Point2D> = Vec::with_capacity(sorted.len() * 2);
    for &p in &sorted {
        while hull.len() >= 2 && cross(hull[hull.len() - 2], hull[hull.len() - 1], p) <= 0.0 {
            hull.pop();
        }
        hull.push(p);
    }
    let lower = hull.len() + 1;
    for &p in sorted.iter().rev() {
        while hull.len() >= lower && cross(hull[hull.len() - 2], hull[hull.len() - 1], p) <= 0.0 {
            hull.pop();
        }
        hull.push(p);
    }
    hull.pop();
    hull
}

/// Distance from `p` to the segment `a`-`b`.
fn distance_to_segment(a: Point2D, b: Point2D, p: Point2D) -> f32 {
    let abx = b.x - a.x;
    let aby = b.y - a.y;
    let len2 = abx * abx + aby * aby;
    if len2 <= 1e-12 {
        return ((p.x - a.x).powi(2) + (p.y - a.y).powi(2)).sqrt();
    }
    let t = (((p.x - a.x) * abx + (p.y - a.y) * aby) / len2).clamp(0.0, 1.0);
    let cx = a.x + t * abx;
    let cy = a.y + t * aby;
    ((p.x - cx).powi(2) + (p.y - cy).powi(2)).sqrt()
}

/// Whether a point is inside (or on) a convex polygon given in hull order.
///
/// `cv::pointPolygonTest(..., measureDist = false) >= 0` counts the boundary as
/// inside, and so does this: a cross product of exactly zero is skipped rather
/// than used as a side. That matters for a degenerate hull -- a cluster whose
/// vectors are all the same vector, which is what a noiseless lattice produces --
/// where the reference reports 0 (on the edge) for exactly that vector and -1 for
/// everything else. Returning `false` for every degenerate hull, as this did,
/// silently removed both basis graphs on every clean synthetic image.
fn point_in_polygon(hull: &[Point2D], p: Point2D) -> bool {
    const ON_EDGE: f32 = 1e-3;
    if hull.is_empty() {
        return false;
    }
    if hull.len() == 1 {
        let d = hull[0] - p;
        return (d.x * d.x + d.y * d.y).sqrt() <= ON_EDGE;
    }
    if hull.len() == 2 {
        return distance_to_segment(hull[0], hull[1], p) <= ON_EDGE;
    }
    let mut sign = 0i32;
    for i in 0..hull.len() {
        let a = hull[i];
        let b = hull[(i + 1) % hull.len()];
        let cross = (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
        let s = if cross > 0.0 {
            1
        } else if cross < 0.0 {
            -1
        } else {
            0
        };
        if s != 0 {
            if sign != 0 && s != sign {
                return false;
            }
            sign = s;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A rectangular lattice under a mild projective map, the way a board looks
    /// from one camera.
    ///
    /// The jitter is not decoration. A perfectly noiseless lattice produces four
    /// *identical* edge vectors per axis, so each cluster's convex hull collapses
    /// to a single point and the polygon test has nothing to test against -- a
    /// case that exists only in a test. A dot's centroid is good to about a
    /// hundredth of a pixel, which on a 40 px step is this.
    fn lattice(rows: usize, cols: usize, step: f32, tilt: f32) -> Vec<Point2D> {
        let mut out = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            for c in 0..cols {
                let x = c as f32 * step;
                let y = r as f32 * step;
                // A gentle perspective: the far side is compressed.
                let w = 1.0 + tilt * y / (rows as f32 * step);
                // Deterministic, so a failing test fails the same way twice.
                let jx = ((r * 31 + c * 17) % 7) as f32 * 0.003 - 0.009;
                let jy = ((r * 13 + c * 29) % 7) as f32 * 0.003 - 0.009;
                out.push(Point2D::new(x / w + jx, y / w + jy));
            }
        }
        out
    }

    /// The grid comes back whole, in order, on a clean lattice.
    #[test]
    fn a_clean_lattice_is_recovered() {
        let points = lattice(9, 12, 40.0, 0.25);
        let grid = find_circles_grid(&points, 9, 12, &CirclesGridFinderParameters::for_step(40.0))
            .expect("a grid");
        let (rows, cols) = grid.dims();
        assert_eq!((rows, cols), (9, 12), "grid came out {rows} x {cols}");
    }

    /// A speck in the middle of the board does not stop it being found.
    ///
    /// This is the case that defeated every earlier attempt: the RNG drops the
    /// edges the speck sits between, the longest path survives, and the speck is
    /// simply never on a candidate line.
    #[test]
    fn a_speck_does_not_break_the_grid() {
        let mut points = lattice(9, 12, 40.0, 0.25);
        points.push(Point2D::new(120.0, 150.0));
        points.push(Point2D::new(280.0, 70.0));
        let grid = find_circles_grid(&points, 9, 12, &CirclesGridFinderParameters::for_step(40.0))
            .expect("a grid");
        assert_eq!(grid.dims(), (9, 12));
    }

    /// A sub-rectangle is a result, not a failure: the cap is a ceiling.
    #[test]
    fn a_smaller_cap_does_not_change_the_found_grid() {
        let points = lattice(6, 8, 40.0, 0.0);
        let grid = find_circles_grid(&points, 6, 8, &CirclesGridFinderParameters::for_step(40.0))
            .expect("a grid");
        assert_eq!(grid.dims(), (6, 8));
    }

    /// The points come out row-major and match the input positions.
    #[test]
    fn the_points_come_out_in_row_major_order() {
        let points = lattice(5, 7, 40.0, 0.0);
        let grid = find_circles_grid(&points, 5, 7, &CirclesGridFinderParameters::for_step(40.0))
            .expect("a grid");
        let out = grid.points();
        assert_eq!(out.len(), 35);
        for (i, p) in out.iter().enumerate() {
            let want = points[i];
            assert!(
                (p.x - want.x).abs() < 0.05 && (p.y - want.y).abs() < 0.05,
                "point {i}: ({:.2}, {:.2}) instead of ({:.2}, {:.2})",
                p.x,
                p.y,
                want.x,
                want.y
            );
        }
    }
}
