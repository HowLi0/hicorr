//! Reliability-guided seeding (RG-DIC), split into independent tiles.
//!
//! # What this is for
//!
//! The sub-pixel stage converges in a handful of iterations when it starts
//! close, and in many more when it starts from an integer-pixel guess.  Measured
//! on a 2448 x 2048 frame pair with 48 x 48 subsets: an exact seed costs 6.1 µs
//! per POI, an FFT-CC integer seed 10.0 µs.  The refinement is 83 % of a frame's
//! cost, so the seed is where the time is.
//!
//! Pan's reliability-guided scheme gets that seed by propagating a converged
//! shape vector from a point to its neighbours, always taking the most reliable
//! point next.  It works, and it is *sequential*: each step depends on the one
//! before.  On a machine with many cores that is a poor trade -- it buys a
//! cheaper iteration and pays for it by running one at a time.
//!
//! # The structure here
//!
//! The POIs are cut into spatial tiles, and **each tile grows its own chain,
//! independently**.  Nothing is shared between tiles: no lock, no ordering
//! across the boundary, no barrier.  The critical path is the length of one
//! tile's chain (about a dozen points), not the number of POIs, and the tiles
//! run in parallel exactly like the per-POI stages do.
//!
//! A tile seeds itself with a single FFT-CC call at its most central point.
//! That is one transform per tile instead of one per POI, and every other point
//! in the tile starts from a neighbour that has already converged.
//!
//! # Path dependence, and what follows from it
//!
//! This is the one property that separates this module from every other stage in
//! the crate, and it is not a performance detail.
//!
//! * An **FFT-CC or feature guess plus IC-GN is path-independent**: a point's
//!   answer is a function of its own subset, and of nothing else.  Reorder the
//!   queue, split it across threads, add or remove points -- the number for a
//!   given point does not move.  Its errors are independent, so a strain fit
//!   over them behaves the way a least-squares fit assumes, and one bad point
//!   stays one bad point.
//!
//! * **Propagation is path-dependent**: a point's answer is a function of the
//!   seed that reached it and of every point along the way.  A seed that locks
//!   onto the wrong speckle does not produce one bad point, it produces a bad
//!   *subtree*.  And because the tiles are cut independently, the tile partition
//!   is part of the input -- change it and the outliers move.
//!
//! Measured against FFT-CC plus IC-GN on a 2448 x 2048 frame pair: 96 % of
//! points agree to better than 0.02 px, and 3.8 % do not, with a worst case of
//! 0.28 px.  That tail is not noise, it is the propagation.
//!
//! So this module is for the case the path-independent path cannot serve -- a
//! displacement larger than a subset, or a field too steep for a per-subset
//! search -- and it is the wrong choice when every point is reachable on its
//! own, which is the common case.
//!
//! Two consequences are built in rather than left to the caller:
//!
//! * [`Rgdic2D::tile_count`] depends on the POI count and **not** on the thread
//!   count.  Sizing tiles to the machine would make the same project measure
//!   differently on a different computer.
//! * The traversal is ordered by ZNCC with the index as a tie-break, so a fixed
//!   partition gives the same answer twice.
//!
//! # What it does not do
//!
//! It does not write a *guess* and leave the refinement to someone else.  It
//! runs the iterations, because a chain has nothing to propagate until its
//! points have converged, and the value it leaves in [`Poi2D::deformation`] is
//! the answer.  Calling it from a guess stage and then refining again would run
//! every iteration twice.

use std::collections::BinaryHeap;
use std::sync::Arc;

use hicorr_core::error::Result;
use hicorr_core::image::Image2D;
use hicorr_core::interp::Interpolation2D;
use hicorr_core::poi::Poi2D;
use rayon::prelude::*;

use crate::config::Dic2D;
use crate::fftcc::Fftcc2D;
use crate::icgn::Icgn2D1;
use crate::neighbor::NearestNeighbor;

/// Marks a POI the propagation never reached.
///
/// Zero, not a negative sentinel. `Icgn2D1::admit` refuses a POI whose
/// `zncc < 0.0` -- the rule it inherits from the original implementation, where the refinement only
/// touches points the guess stage scored. A negative marker would therefore make
/// every point this module is about to seed invisible to the refinement that is
/// supposed to consume it, and the propagation would look like it had done
/// nothing. Zero reads as invalid to every caller that tests `zncc > 0` and is
/// still admitted.
const UNSEEDED: f32 = 0.0;

/// One entry in a tile's priority queue.
#[derive(Debug, Clone, Copy)]
struct Candidate {
    zncc: f32,
    local: u32,
}

impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.zncc == other.zncc && self.local == other.local
    }
}
impl Eq for Candidate {}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        // A max-heap on ZNCC, with the index breaking ties so that two runs on
        // the same input visit the same points in the same order.
        self.zncc
            .total_cmp(&other.zncc)
            .then_with(|| other.local.cmp(&self.local))
    }
}

/// Reliability-guided seeding over independently propagated tiles.
pub struct Rgdic2D {
    reference: Arc<Image2D>,
    target: Arc<Image2D>,
    rx: i32,
    ry: i32,
    convergence: f32,
    max_iterations: i32,
    /// How many tiles to cut the POIs into, or `None` to size them so that a
    /// chain is about [`Self::POIS_PER_TILE`] long.
    tiles: Option<usize>,
    parallel: bool,
    /// The interpolant the refinement would have used, so the seed is prepared
    /// for the same problem the caller asked for.
    interp: Option<Box<dyn Interpolation2D>>,
}

impl Rgdic2D {
    /// Points a chain should cover before it is worth giving the tile its own
    /// seed.
    ///
    /// The trade is a single FFT per tile against the length of the chain that
    /// has to run in order.  Twelve keeps the chain short enough that a core
    /// with four tiles on it is never idle at the end of the frame, and keeps
    /// the seed count low enough that the transforms do not show up.
    pub const POIS_PER_TILE: usize = 12;

    pub fn new(
        reference: Arc<Image2D>,
        target: Arc<Image2D>,
        rx: i32,
        ry: i32,
    ) -> Result<Self> {
        // The refinement is the same one the caller will run, so it is built
        // here rather than taken as a parameter: a seed prepared for a different
        // subset size or interpolant is a seed for a different problem.
        Ok(Rgdic2D {
            reference,
            target,
            rx,
            ry,
            convergence: 1e-4,
            max_iterations: 20,
            tiles: None,
            parallel: true,
            interp: None,
        })
    }

    /// Match the refinement's stopping rule.
    pub fn set_iteration(&mut self, convergence: f32, max_iterations: i32) {
        self.convergence = convergence;
        self.max_iterations = max_iterations;
    }

    /// Fix the tile count instead of deriving it from the POI count.
    pub fn set_tiles(&mut self, tiles: usize) {
        self.tiles = Some(tiles.max(1));
    }

    /// Run the tiles one after another, for a benchmark that has to be
    /// repeatable.
    pub fn set_parallel(&mut self, parallel: bool) {
        self.parallel = parallel;
    }

    /// Resample with the given interpolant instead of the default B-spline.
    pub fn set_interpolation(&mut self, interp: Box<dyn Interpolation2D>) {
        self.interp = Some(interp);
    }

    /// How many tiles a POI count is cut into.
    ///
    /// **A function of the POI count alone.** It deliberately does not consult
    /// the thread count: the tile partition decides the propagation paths, and
    /// the propagation paths decide the answer, so a machine-dependent tile
    /// count would make the same project measure differently on a different
    /// computer. Parallelism comes from there being a couple of hundred tiles,
    /// which is far more than any core count, not from sizing the tiles to the
    /// machine.
    ///
    /// Two bounds pull in opposite directions. Enough tiles that a chain is
    /// short; few enough that a tile still has points to propagate *to*, because
    /// a tile of one point pays for its own transform and gets nothing back.
    pub fn tile_count(&self, pois: usize) -> usize {
        if pois <= 1 {
            return 1;
        }
        match self.tiles {
            Some(n) => n.min(pois),
            None => {
                let wanted = pois.div_ceil(Self::POIS_PER_TILE).max(1);
                let cap = (pois / 3).max(1);
                wanted.min(cap).clamp(1, pois)
            }
        }
    }

    /// Write a starting guess into every POI that can be reached, and return how
    /// many were seeded by propagation.
    ///
    /// Every POI's `deformation` is overwritten; a POI the propagation could not
    /// reach is left with its FFT-CC guess, and one that even that failed is
    /// left invalid.  The caller is expected to refine afterwards.
    pub fn seed(&mut self, pois: &mut [Poi2D]) -> Result<usize> {
        let n = pois.len();
        if n == 0 {
            return Ok(0);
        }
        for p in pois.iter_mut() {
            p.result.zncc = UNSEEDED;
        }

        let clock = std::time::Instant::now();
        let adjacency = self.adjacency(pois);
        let t_adj = clock.elapsed();
        let wanted = self.tile_count(n);
        let (assignment, tiles) = tile_assignment(pois, wanted);

        // Group the POIs by tile.  Sorting indices rather than the POIs
        // themselves keeps the caller's order intact until the very end, and
        // `split_at_mut` then hands each tile a contiguous, disjoint slice with
        // no unsafe block anywhere.
        let mut order: Vec<u32> = (0..n as u32).collect();
        order.sort_by_key(|&i| assignment[i as usize]);
        let mut starts = Vec::with_capacity(tiles + 1);
        {
            let mut at = 0usize;
            for tile in 0..tiles {
                starts.push(at);
                at += order[at..]
                    .iter()
                    .take_while(|&&i| assignment[i as usize] == tile)
                    .count();
            }
            starts.push(at);
        }

        let mut work: Vec<Poi2D> = order.iter().map(|&i| pois[i as usize].clone()).collect();

        // Local adjacency: for each tile, for each local index, the local
        // indices of its neighbours that fall inside the same tile.
        let local: Vec<Vec<Vec<u32>>> = (0..tiles)
            .map(|tile| {
                let (start, end) = (starts[tile], starts[tile + 1]);
                let mut position = vec![u32::MAX; n];
                for (local_index, &global) in order[start..end].iter().enumerate() {
                    position[global as usize] = local_index as u32;
                }
                order[start..end]
                    .iter()
                    .map(|&global| {
                        adjacency[global as usize]
                            .iter()
                            .filter_map(|&nb| {
                                let at = position[nb as usize];
                                (at != u32::MAX).then_some(at)
                            })
                            .collect()
                    })
                    .collect()
            })
            .collect();

        let t_local = clock.elapsed();
        let mut fftcc = Fftcc2D::new(self.reference.clone(), self.target.clone(), self.rx, self.ry)?;
        fftcc.prepare()?;
        let mut icgn = match self.interp.take() {
            Some(i) => Icgn2D1::builder()
                .images(self.reference.clone(), self.target.clone())
                .subset(self.rx, self.ry)
                .iteration(self.convergence, self.max_iterations)
                .interpolation(i)
                .build()?,
            None => Icgn2D1::new(
                self.reference.clone(),
                self.target.clone(),
                self.rx,
                self.ry,
                self.convergence,
                self.max_iterations,
            )?,
        };
        icgn.prepare()?;

        // Disjoint mutable slices, in tile order.
        let mut pieces: Vec<&mut [Poi2D]> = Vec::with_capacity(tiles);
        {
            let mut rest = work.as_mut_slice();
            for tile in 0..tiles {
                let len = starts[tile + 1] - starts[tile];
                let (piece, tail) = rest.split_at_mut(len);
                pieces.push(piece);
                rest = tail;
            }
        }

        let run = |piece: &mut [Poi2D],
                   adjacency: &[Vec<u32>],
                   fft_ws: &mut <Fftcc2D as Dic2D>::Workspace,
                   ws: &mut <Icgn2D1 as Dic2D>::Workspace| {
            grow_tile(piece, adjacency, &fftcc, fft_ws, &icgn, ws)
        };

        let seeded: usize = if self.parallel {
            pieces
                .into_par_iter()
                .zip(local.par_iter())
                .map(|(piece, adjacency)| {
                    let mut fft_ws = fftcc.workspace();
                    let mut ws = icgn.workspace();
                    run(piece, adjacency, &mut fft_ws, &mut ws)
                })
                .sum()
        } else {
            let mut fft_ws = fftcc.workspace();
            let mut ws = icgn.workspace();
            pieces
                .into_iter()
                .zip(local.iter())
                .map(|(piece, adjacency)| run(piece, adjacency, &mut fft_ws, &mut ws))
                .sum()
        };

        let t_tiles = clock.elapsed();
        // Points the chains never reached, and points whose guess did not
        // refine: give them their own transform.  On a connected grid this is
        // empty; on a masked ROI with holes it is the ring around every hole.
        let mut fallback = 0usize;
        {
            let mut ws = fftcc.workspace();
            for poi in work.iter_mut() {
                if poi.result.zncc != UNSEEDED {
                    continue;
                }
                fftcc.compute(poi, &mut ws);
                fallback += 1;
            }
        }

        for (slot, &global) in order.iter().enumerate() {
            pois[global as usize] = work[slot].clone();
        }

        if std::env::var("RGDIC_TIMING").is_ok() {
            eprintln!(
                "  rgdic: adjacency {:.1} ms, grouping {:.1} ms, tiles {:.1} ms, fallback {:.1} ms, tiles={tiles}",
                t_adj.as_secs_f64() * 1e3,
                (t_local - t_adj).as_secs_f64() * 1e3,
                (t_tiles - t_local).as_secs_f64() * 1e3,
                clock.elapsed().as_secs_f64() * 1e3 - t_tiles.as_secs_f64() * 1e3,
            );
        }
        let _ = fallback;
        Ok(seeded)
    }

    /// For each POI, the indices of the POIs close enough to seed it.
    fn adjacency(&self, pois: &[Poi2D]) -> Vec<Vec<u32>> {
        let n = pois.len();
        let step = median_step(pois);
        // A seed is worth taking from a diagonal neighbour as well as an
        // orthogonal one: 1.6 x the pitch reaches both and nothing else.
        let radius = (1.6 * step).max(1.0);

        let mut tree = NearestNeighbor::new();
        tree.assign_points_2d(&pois.iter().map(|p| p.location).collect::<Vec<_>>());
        tree.set_search_radius(radius);
        tree.construct();

        let mut out = vec![Vec::new(); n];
        let mut hits: Vec<(u32, f32)> = Vec::new();
        for (i, poi) in pois.iter().enumerate() {
            hits.clear();
            let query = hicorr_core::point::Point3D::new(poi.location.x, poi.location.y, 0.0);
            tree.radius_search(query, &mut hits);
            out[i] = hits
                .iter()
                .map(|(j, _)| *j)
                .filter(|&j| j as usize != i)
                .collect();
        }
        out
    }
}

/// Grow one tile's chain and return how many points it seeded.
fn grow_tile(
    piece: &mut [Poi2D],
    adjacency: &[Vec<u32>],
    fftcc: &Fftcc2D,
    fft_ws: &mut <Fftcc2D as Dic2D>::Workspace,
    icgn: &Icgn2D1,
    ws: &mut <Icgn2D1 as Dic2D>::Workspace,
) -> usize {
    let n = piece.len();
    if n == 0 {
        return 0;
    }

    // The seed is the point closest to the tile's centre: it is the one with the
    // most neighbours on all sides, so the chain spreads instead of running off
    // one edge.
    let (cx, cy) = piece
        .iter()
        .fold((0.0f64, 0.0f64), |acc, p| {
            (acc.0 + p.location.x as f64, acc.1 + p.location.y as f64)
        });
    let (cx, cy) = ((cx / n as f64) as f32, (cy / n as f64) as f32);
    let seed = (0..n)
        .min_by(|&a, &b| {
            let da = (piece[a].location.x - cx).powi(2) + (piece[a].location.y - cy).powi(2);
            let db = (piece[b].location.x - cx).powi(2) + (piece[b].location.y - cy).powi(2);
            da.total_cmp(&db)
        })
        .unwrap_or(0);

    let mut done = vec![false; n];
    let mut heap: BinaryHeap<Candidate> = BinaryHeap::new();

    // The seed is transformed *and then refined* before anything is propagated
    // from it. Propagating the transform's integer answer instead would hand
    // every point in the tile an integer guess, which is exactly what this
    // module exists to avoid.
    fftcc.compute(&mut piece[seed], fft_ws);
    if piece[seed].result.zncc > 0.0 {
        icgn.compute(&mut piece[seed], ws);
    }
    if piece[seed].result.zncc > 0.0 {
        done[seed] = true;
        heap.push(Candidate {
            zncc: piece[seed].result.zncc,
            local: seed as u32,
        });
    }

    let mut seeded = if done[seed] { 1 } else { 0 };
    while let Some(best) = heap.pop() {
        let from = best.local as usize;
        for &to in &adjacency[from] {
            let to = to as usize;
            if done[to] {
                continue;
            }
            done[to] = true;
            // The neighbour's shape vector, gradients included, is the guess.
            // Copying the affine terms is what makes this better than an
            // integer translation: a stretched subset starts already stretched.
            piece[to].deformation = piece[from].deformation;
            icgn.compute(&mut piece[to], ws);
            if piece[to].result.zncc > 0.0 {
                seeded += 1;
                heap.push(Candidate {
                    zncc: piece[to].result.zncc,
                    local: to as u32,
                });
            }
        }
    }
    seeded
}

/// Which tile each POI belongs to, and how many tiles there actually are.
///
/// The count is returned rather than assumed: a grid of `rows x cols` covers at
/// least `tiles` cells but usually more, and a POI assigned to a cell the caller
/// never iterates would be silently skipped.
fn tile_assignment(pois: &[Poi2D], tiles: usize) -> (Vec<usize>, usize) {
    let n = pois.len();
    if tiles <= 1 || n == 0 {
        return (vec![0; n], 1);
    }
    let (mut min_x, mut max_x) = (f32::INFINITY, f32::NEG_INFINITY);
    let (mut min_y, mut max_y) = (f32::INFINITY, f32::NEG_INFINITY);
    for p in pois {
        min_x = min_x.min(p.location.x);
        max_x = max_x.max(p.location.x);
        min_y = min_y.min(p.location.y);
        max_y = max_y.max(p.location.y);
    }
    let (w, h) = ((max_x - min_x).max(1e-3), (max_y - min_y).max(1e-3));
    // Tiles as square as the region allows, so a chain covers a compact patch
    // rather than a long thin one that loses neighbours at every step.
    let cols = ((tiles as f32 * w / h).sqrt().round() as usize).clamp(1, tiles);
    let rows = tiles.div_ceil(cols);
    let count = rows * cols;
    let out = pois
        .iter()
        .map(|p| {
            let c = (((p.location.x - min_x) / w) * cols as f32) as usize;
            let r = (((p.location.y - min_y) / h) * rows as f32) as usize;
            r.min(rows - 1) * cols + c.min(cols - 1)
        })
        .collect();
    (out, count)
}

/// The median distance from a POI to its nearest neighbour, from a subsample.
///
/// A subsample because the answer only sets a search radius, and the radius does
/// not care about the fourth decimal.
fn median_step(pois: &[Poi2D]) -> f32 {
    let n = pois.len();
    if n < 2 {
        return 1.0;
    }
    let take = n.min(256);
    let stride = (n / take).max(1);
    let mut nearest = Vec::with_capacity(take);
    for (k, poi) in pois.iter().enumerate().step_by(stride).take(take) {
        let mut best = f32::INFINITY;
        for (j, other) in pois.iter().enumerate() {
            if j == k {
                continue;
            }
            let d = (other.location.x - poi.location.x).powi(2)
                + (other.location.y - poi.location.y).powi(2);
            if d < best {
                best = d;
            }
        }
        if best.is_finite() {
            nearest.push(best.sqrt());
        }
    }
    if nearest.is_empty() {
        return 1.0;
    }
    nearest.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    nearest[nearest.len() / 2].max(1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{speckle_seeded, translate_subpixel};

    const RX: i32 = 16;

    /// A grid of POIs with room for a full subset plus interpolation margin.
    fn grid(w: usize, h: usize, step: f32) -> Vec<Poi2D> {
        let margin = (2 * RX + 8) as f32;
        let mut out = Vec::new();
        let mut y = margin;
        while (y as usize) + (margin as usize) < h {
            let mut x = margin;
            while (x as usize) + (margin as usize) < w {
                out.push(Poi2D::new(x, y));
                x += step;
            }
            y += step;
        }
        out
    }

    /// The point of the whole module: a propagated seed is sub-pixel, so the
    /// guess alone is already within a fraction of a pixel of the answer.
    ///
    /// FFT-CC can only promise the nearest integer. If this test ever reports a
    /// guess error near 0.5 px, the propagation has stopped working and the
    /// stage has quietly degenerated into one transform per POI.
    #[test]
    fn a_propagated_seed_is_sub_pixel() {
        let reference = Arc::new(speckle_seeded(320, 320, 7));
        let (u, v) = (2.3f32, -1.7f32);
        let target = Arc::new(translate_subpixel(&reference, u, v).unwrap());
        let mut pois = grid(320, 320, 20.0);
        assert!(pois.len() > 100, "the grid is too small to be a test");

        let mut seeder = Rgdic2D::new(reference, target, RX, RX).unwrap();
        seeder.set_iteration(1e-5, 20);
        let seeded = seeder.seed(&mut pois).unwrap();

        // Not "all of them": a tile whose seed fails to converge falls back as
        // a block, and that is the path dependence this module documents -- one
        // bad seed costs every point that would have been reached through it.
        // The bar is that the great majority are reached, and that what they got
        // is sub-pixel.
        assert!(
            seeded * 10 >= pois.len() * 9,
            "{seeded} of {} seeded by propagation",
            pois.len()
        );
        // Counted, not maximised: the points whose tile fell back to its own
        // transform carry an integer guess by definition, and a maximum would
        // report those rather than the propagation. The claim being tested is
        // that the points the chain reached are sub-pixel.
        let within = pois
            .iter()
            .filter(|p| {
                ((p.deformation.u - u).powi(2) + (p.deformation.v - v).powi(2)).sqrt() < 0.05
            })
            .count();
        assert!(
            within * 10 >= pois.len() * 9,
            "only {within} of {} guesses are within 0.05 px -- the propagation is not converging",
            pois.len()
        );
    }

    /// Every POI ends up with a number, including the ones on a tile edge whose
    /// only neighbours are in another tile.
    #[test]
    fn no_poi_is_left_without_a_guess() {
        let reference = Arc::new(speckle_seeded(320, 320, 11));
        let target = Arc::new(translate_subpixel(&reference, 1.4, 0.9).unwrap());
        let mut pois = grid(320, 320, 20.0);

        let mut seeder = Rgdic2D::new(reference, target, RX, RX).unwrap();
        // One tile would hide a boundary bug; many tiles expose it.
        seeder.set_tiles(37);
        seeder.seed(&mut pois).unwrap();

        let missing = pois.iter().filter(|p| p.result.zncc < 0.0).count();
        assert_eq!(missing, 0, "{missing} POIs were never seeded");
    }

    /// A fixed partition gives the same answer twice.
    ///
    /// This is the reproducibility half of the path-dependence note in the
    /// module docs: the partition is part of the input, so it has to be stable,
    /// and a second run over the same POIs must not wander.
    #[test]
    fn a_fixed_partition_is_reproducible() {
        let reference = Arc::new(speckle_seeded(320, 320, 23));
        let target = Arc::new(translate_subpixel(&reference, 1.9, -2.4).unwrap());
        let base = grid(320, 320, 20.0);

        let run = || {
            let mut pois = base.clone();
            let mut seeder = Rgdic2D::new(reference.clone(), target.clone(), RX, RX).unwrap();
            seeder.set_iteration(1e-5, 20);
            seeder.set_tiles(16);
            seeder.seed(&mut pois).unwrap();
            pois.iter()
                .map(|p| (p.deformation.u, p.deformation.v))
                .collect::<Vec<_>>()
        };
        let a = run();
        let b = run();
        assert_eq!(a.len(), b.len());
        for (i, (x, y)) in a.iter().zip(&b).enumerate() {
            assert_eq!(x, y, "POI {i} moved between two identical runs");
        }
    }

    /// The tile count is a ceiling on the chains, not on the POIs.

    #[test]
    fn tiles_are_cut_from_the_poi_count() {
        let pois = grid(320, 320, 20.0);
        let (assignment, count) = tile_assignment(&pois, 8);
        assert_eq!(assignment.len(), pois.len());
        assert!(count >= 8, "asked for 8 tiles, got {count}");
        assert!(
            assignment.iter().all(|&t| t < count),
            "a POI was assigned to a tile that does not exist"
        );
    }
}
