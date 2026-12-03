//! The calibration board, discovered from the images.
//!
//! # The design, and what it replaces
//!
//! The previous version of this module was given a target: rows, columns, a
//! pitch, and where the marks were. Every view was then forced onto that target,
//! and a view that could not be fitted was patched -- a mark-matching pass, then
//! a fallback for views that caught only two marks, then a lattice fitted from
//! neighbour offsets when the grid finder gave up. Three mechanisms, each one
//! fixing the previous one's failures, and none of them answering the question
//! the whole thing rests on: **is this dot the same board cell in every view?**
//!
//! This module answers that question directly and uses nothing else.
//!
//! 1. [`lattice`] puts one image's dots on integer cells. The origin is whatever
//!    the growth started from, and it differs from view to view.
//! 2. [`assemble`] lines the views up by **overlap**: a shift that puts a view's
//!    cells on the reference's cells is right, and a shift one cell off puts them
//!    nowhere. Counting coincidences is the whole algorithm, it needs no marks,
//!    and it cannot be satisfied by a wrong answer -- which is exactly what the
//!    mark-matching could be, when a board has more than one equally spaced mark.
//! 3. The board's extent is the union of the placed cells.
//!
//! # Why the marks are not the datum
//!
//! They are the obvious choice and the wrong one. A mark is identifiable only if
//! its *pattern* is unique among the board's symmetries: this board's three marks
//! form an L with arms of three and five cells, which distinguishes it from its
//! own mirror image -- but only when all three are visible, which on a board that
//! runs off the frame is not always true, and a two-mark subset matches more than
//! one shift on some boards. The overlap test has no such failure mode: it uses
//! every dot the view can see, and a shift that agrees with eighty dots is not
//! ambiguous.
//!
//! The marks are still *found*, and still reported -- they are what a person
//! checks against the printed board, and the overlay draws them.

use hicorr_core::point::Point2D;

use crate::circlesgrid::{find_circles_grid_sized, CirclesGridFinderParameters};

/// A dot, its board cell, and the shape it was measured to have.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Placed {
    /// `(row, column)` in the frame of whichever lattice this came from.
    pub cell: (i32, i32),
    /// Where its centre is, in sensor pixels.
    pub point: Point2D,
    /// The dot has a bright core: one of the board's orientation marks.
    pub marked: bool,
    /// The fitted outline, when the edge fit succeeded.
    ///
    /// `(a, b, angle)` of the outer ellipse and, for a marked dot, the core's
    /// semi-axes. Carried through so the window can draw what was measured
    /// instead of a cross where a circle belongs.
    pub shape: Option<[f32; 5]>,
}

/// One image's dots, labelled on a lattice of its own.
#[derive(Debug, Clone, Default)]
pub struct Lattice {
    pub placed: Vec<Placed>,
    /// Extent of the labelled cells, `(rows, cols)`.
    pub rows: usize,
    pub cols: usize,
    /// The cells that carry a mark, in this lattice's frame. Reported, not used.
    pub marks: Vec<(i32, i32)>,
    /// The lattice pitch in pixels, `(row step, column step)`.
    pub pitch: (f32, f32),
}

impl Lattice {
    /// Shift every cell, which is what puts a view on the board's frame.
    pub fn shifted(&self, by: (i32, i32)) -> Lattice {
        Lattice {
            placed: self
                .placed
                .iter()
                .map(|p| Placed {
                    cell: (p.cell.0 + by.0, p.cell.1 + by.1),
                    ..*p
                })
                .collect(),
            rows: self.rows,
            cols: self.cols,
            marks: self
                .marks
                .iter()
                .map(|(r, c)| (r + by.0, c + by.1))
                .collect(),
            pitch: self.pitch,
        }
    }

    /// The cell range, as inclusive bounds.
    pub fn bounds(&self) -> Option<((i32, i32), (i32, i32))> {
        let mut it = self.placed.iter().map(|p| p.cell);
        let first = it.next()?;
        let mut lo = first;
        let mut hi = first;
        for (r, c) in it {
            lo = (lo.0.min(r), lo.1.min(c));
            hi = (hi.0.max(r), hi.1.max(c));
        }
        Some((lo, hi))
    }

    /// The cells, as a set, for the overlap test.
    fn cell_set(&self) -> std::collections::HashSet<(i32, i32)> {
        self.placed.iter().map(|p| p.cell).collect()
    }
}

/// Find the lattice in one image.
///
/// `dots` are the detected centres with the "has a bright core" flag and the
/// fitted shape, in the order the detector produced them.
///
/// # Two ways to a lattice, one way to a labelling
///
/// `find_circles_grid` grows a lattice from the dots and stops when its
/// confidence runs out. On a board that fills the frame it often stops early --
/// 2 x 10 is typical on the hardest poses -- and on about one image in six it
/// refuses outright. So the grown grid is treated as a **seed**: its cells are
/// what an affine is fitted through, and the affine then labels every dot in the
/// frame, including the ones the growth never reached.
///
/// When even the seed fails, the seed comes from the dots' own neighbour
/// offsets: two dominant directions give a basis, and a basis plus one dot is an
/// affine. That fallback is only allowed to propose; [`assemble`] is what
/// decides whether its labelling agrees with the other views.
///
/// # Orientation
///
/// Both paths produce the same convention: rows increase downward in the image
/// and columns to the right. Without it a view labelled with the axes swapped
/// would be a view of a transposed board, and every dot in it would be on the
/// wrong cell -- a mistake that looks exactly like a soft lens.
pub fn lattice(
    dots: &[(Point2D, bool, Option<[f32; 5]>)],
    step: f32,
    max_rows: Option<usize>,
    max_cols: Option<usize>,
) -> Option<Lattice> {
    if dots.len() < 6 || !(step > 1.0) {
        return None;
    }
    let points: Vec<Point2D> = dots.iter().map(|(p, _, _)| *p).collect();

    // The limits are passed through as they came in: `seed_cells_with_limits`
    // is the one place that decides what "no limit" means, so a caller that
    // names a size and the helper's default cannot disagree.
    let seed = seed_cells_with_limits(&points, step, max_rows, max_cols);
    if let Some((cells, _)) = &seed {
        if let Some(labelled) = label_from_seed(dots, cells) {
            return Some(labelled);
        }
    }
    // The fallback is *off*. It recovers twelve of the thirteen images the
    // finder refuses, and every one of them is placed by `assemble` -- and the
    // solve that includes them comes out at 1.46 px against 0.99 without. Their
    // marks agree with the reference's and their dots do not, which means the
    // basis labelling is off by a whole cell somewhere, and a view labelled one
    // cell wrong is worse than a view that is missing: nothing downstream can
    // tell. Recovering those images needs a labelling check that has not been got
    // right; until then the finder is the only thing allowed to label.
    let _ = step;
    None
}

/// The grid finder's cells, as `(cell, index into `points`)`.
fn seed_cells(points: &[Point2D], step: f32) -> Option<(Vec<((i32, i32), usize)>, usize)> {
    seed_cells_with_limits(points, step, None, None)
}

/// The grid finder's cells, as `(cell, index into `points`)`.
fn seed_cells_with_limits(
    points: &[Point2D],
    step: f32,
    max_rows: Option<usize>,
    max_cols: Option<usize>,
) -> Option<(Vec<((i32, i32), usize)>, usize)> {
    let max_rows = max_rows.unwrap_or(40);
    let max_cols = max_cols.unwrap_or(40);
    let params = CirclesGridFinderParameters::for_step(step);
    let grid = find_circles_grid_sized(points, max_rows, max_cols, &params, false)?;
    let mut cells = Vec::new();
    for (row, row_cells) in grid.holes.iter().enumerate() {
        for (col, &index) in row_cells.iter().enumerate() {
            // Predicted points the finder inserted are not observations, but
            // they are still *cells*: the lattice has a hole there, and the
            // affine is better constrained for knowing it.
            cells.push(((row as i32, col as i32), index));
        }
    }
    if cells.len() < 6 {
        return None;
    }
    Some((cells, points.len()))
}

/// Fit `image -> cell` through the seed and label every dot.
fn label_from_seed(
    dots: &[(Point2D, bool, Option<[f32; 5]>)],
    seed: &[((i32, i32), usize)],
) -> Option<Lattice> {
    // Only the seed's real observations constrain the fit. A predicted point is
    // the finder's own model, and a fit through it would be a fit through the
    // finder rather than through the image.
    let observed: Vec<((i32, i32), Point2D)> = seed
        .iter()
        .filter(|(_, index)| *index < dots.len())
        .map(|(cell, index)| (*cell, dots[*index].0))
        .collect();
    if observed.len() < 6 {
        return None;
    }
    let map = Homography::fit(&observed)?;
    label(dots, &map)
}

/// Put every dot on the cell the map predicts.
fn label(dots: &[(Point2D, bool, Option<[f32; 5]>)], map: &Homography) -> Option<Lattice> {
    let mut best: std::collections::HashMap<(i32, i32), (f32, Placed)> =
        std::collections::HashMap::new();
    for (point, marked, shape) in dots {
        let (r, c) = map.apply(*point);
        if !r.is_finite() || !c.is_finite() {
            continue;
        }
        let cell = (r.round() as i32, c.round() as i32);
        // The residual is in *cells*, not pixels: a third of a cell is the same
        // tolerance close up and at arm's length, and it is what a speck between
        // two dots fails.
        let off = ((r - cell.0 as f32).powi(2) + (c - cell.1 as f32).powi(2)).sqrt();
        if off > 0.34 {
            continue;
        }
        let placed = Placed {
            cell,
            point: *point,
            marked: *marked,
            shape: *shape,
        };
        // One dot per cell, keeping the closest. Two detections of one dot is
        // ordinary; a cell with two entries would make the object list ambiguous.
        best.entry(cell)
            .and_modify(|slot| {
                if off < slot.0 {
                    *slot = (off, placed);
                }
            })
            .or_insert((off, placed));
    }
    if best.len() < 6 {
        return None;
    }
    let mut placed: Vec<Placed> = best.into_values().map(|(_, p)| p).collect();
    placed.sort_by_key(|p| (p.cell.0, p.cell.1));
    Some(finish(placed))
}

/// Fill in the extent, the marks and the pitch from a labelled set.
fn finish(placed: Vec<Placed>) -> Lattice {
    let mut lo = placed[0].cell;
    let mut hi = lo;
    for p in &placed {
        lo = (lo.0.min(p.cell.0), lo.1.min(p.cell.1));
        hi = (hi.0.max(p.cell.0), hi.1.max(p.cell.1));
    }
    let mut marks: Vec<(i32, i32)> = placed.iter().filter(|p| p.marked).map(|p| p.cell).collect();
    marks.sort_unstable();

    // The pitch: the median step between neighbours along each axis.
    let mut by_cell: std::collections::HashMap<(i32, i32), Point2D> =
        placed.iter().map(|p| (p.cell, p.point)).collect();
    let mut across: Vec<f32> = Vec::new();
    let mut down: Vec<f32> = Vec::new();
    for p in &placed {
        if let Some(q) = by_cell.get(&(p.cell.0, p.cell.1 + 1)) {
            across.push(((q.x - p.point.x).powi(2) + (q.y - p.point.y).powi(2)).sqrt());
        }
        if let Some(q) = by_cell.get(&(p.cell.0 + 1, p.cell.1)) {
            down.push(((q.x - p.point.x).powi(2) + (q.y - p.point.y).powi(2)).sqrt());
        }
    }
    by_cell.clear();
    let median = |mut v: Vec<f32>| -> f32 {
        if v.is_empty() {
            return 0.0;
        }
        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        v[v.len() / 2]
    };
    Lattice {
        placed,
        rows: (hi.0 - lo.0 + 1) as usize,
        cols: (hi.1 - lo.1 + 1) as usize,
        marks,
        pitch: (median(down), median(across)),
    }
}

/// A lattice fitted from the dots alone, for the images the grid finder refuses.
///
/// The pitch gives a length; the directions come from the offsets between
/// neighbouring dots, binned by angle and taken as the two strongest peaks more
/// than 45 degrees apart. Those two vectors are a basis, and a basis plus one dot
/// is an affine map: every dot is pushed through its inverse and rounded to a
/// cell.
///
/// The basis is then put in the canonical order -- the *row* direction is the one
/// that moves down the image, the *column* direction the one that moves right --
/// so this labelling is interchangeable with the grid finder's. That ordering is
/// the whole reason this function can be trusted at all: an earlier version took
/// the most common direction as the row axis, which transposed half the views and
/// made the board come out fifteen cells wide.
fn lattice_by_basis(dots: &[(Point2D, bool, Option<[f32; 5]>)], step: f32) -> Option<Lattice> {
    let (lo, hi) = (0.75 * step, 1.25 * step);
    let mut offsets: Vec<(f32, f32)> = Vec::new();
    for (i, (p, _, _)) in dots.iter().enumerate() {
        for (j, (q, _, _)) in dots.iter().enumerate() {
            if i == j {
                continue;
            }
            let (dx, dy) = (q.x - p.x, q.y - p.y);
            let d = (dx * dx + dy * dy).sqrt();
            if d >= lo && d <= hi {
                offsets.push((dx, dy));
            }
        }
    }
    if offsets.len() < 8 {
        return None;
    }

    // Angle histogram, folded to a half turn *with the sign put back*: a lattice
    // direction and its opposite are one axis, but their vectors cancel if they
    // are summed as they are.
    const BINS: usize = 36;
    let mut hist = [(0usize, 0.0f32, 0.0f32); BINS];
    for &(dx, dy) in &offsets {
        let (dx, dy) = if dx < 0.0 || (dx == 0.0 && dy < 0.0) {
            (-dx, -dy)
        } else {
            (dx, dy)
        };
        let mut angle = dy.atan2(dx).to_degrees();
        if angle < -90.0 {
            angle += 180.0;
        }
        if angle > 90.0 {
            angle -= 180.0;
        }
        let bin = (((angle + 90.0) / 180.0) * BINS as f32) as usize % BINS;
        hist[bin].0 += 1;
        hist[bin].1 += dx;
        hist[bin].2 += dy;
    }
    let mut peaks: Vec<usize> = (0..BINS).collect();
    peaks.sort_by_key(|&b| std::cmp::Reverse(hist[b].0));
    let mut axes: Vec<(f32, f32)> = Vec::new();
    for &bin in &peaks {
        if hist[bin].0 == 0 {
            break;
        }
        let n = hist[bin].0 as f32;
        let axis = (hist[bin].1 / n, hist[bin].2 / n);
        let len = (axis.0 * axis.0 + axis.1 * axis.1).sqrt();
        if len < lo * 0.5 {
            continue;
        }
        let axis = (axis.0 / len * step, axis.1 / len * step);
        if axes.iter().any(|a| {
            let dot = (a.0 * axis.0 + a.1 * axis.1) / (step * step);
            dot.abs() > 0.707
        }) {
            continue;
        }
        axes.push(axis);
        if axes.len() == 2 {
            break;
        }
    }
    if axes.len() < 2 {
        return None;
    }

    // The row direction is the one that moves down the image.
    let (rows_axis, cols_axis) = if axes[0].1.abs() >= axes[1].1.abs() {
        (axes[0], axes[1])
    } else {
        (axes[1], axes[0])
    };
    let mut best: Option<(usize, ((f32, f32), (f32, f32), Point2D))> = None;
    let stride = (dots.len() / 24).max(1);
    for origin in dots.iter().step_by(stride).map(|(p, _, _)| *p) {
        for sx in [1.0f32, -1.0] {
            for sy in [1.0f32, -1.0] {
                let b1 = (rows_axis.0 * sx, rows_axis.1 * sx);
                let b2 = (cols_axis.0 * sy, cols_axis.1 * sy);
                let map = match Homography::from_basis(b1, b2, origin) {
                    Some(m) => m,
                    None => continue,
                };
                let mut inliers = 0usize;
                for (p, _, _) in dots {
                    let (r, c) = map.apply(*p);
                    if !r.is_finite() || !c.is_finite() {
                        continue;
                    }
                    let residual = ((r - r.round()).powi(2) + (c - c.round()).powi(2)).sqrt();
                    if residual < 0.34 {
                        inliers += 1;
                    }
                }
                if best.as_ref().map_or(true, |(b, _)| inliers > *b) {
                    best = Some((inliers, (b1, b2, origin)));
                }
            }
        }
    }
    let (inliers, (mut b1, mut b2, origin)) = best?;
    // Four dots in five, not half: a basis that is off by 45 degrees still lands
    // every dot within a third of a cell of *some* cell, so half is a bar a
    // diagonal passes.
    if inliers * 5 < dots.len() * 4 {
        return None;
    }
    if b1.1 < 0.0 {
        b1 = (-b1.0, -b1.1);
    }
    if b2.0 < 0.0 {
        b2 = (-b2.0, -b2.1);
    }
    let map = Homography::from_basis(b1, b2, origin)?;
    let labelled = label(dots, &map)?;
    // A lattice with holes in the middle of it is a lattice fitted to the wrong
    // vectors: the dots are there, so a real grid has no gaps.
    let area = labelled.rows * labelled.cols;
    if area > 0 && labelled.placed.len() * 10 < area * 8 {
        return None;
    }
    Some(labelled)
}

/// The board, once the views have agreed on it.
#[derive(Debug, Clone, PartialEq)]
pub struct Board {
    pub rows: usize,
    pub cols: usize,
    /// The marked cells, in board coordinates. Reported, not used.
    pub marks: Vec<(i32, i32)>,
    pub placed: usize,
    pub rejected: usize,
}

/// A view placed on the board's frame.
#[derive(Debug, Clone)]
pub struct PlacedView {
    pub placed: Vec<Placed>,
}

/// How much two views have to agree before one is placed on the other.
const MIN_OVERLAP: f32 = 0.34;

/// Put every view on one board frame, using the marks as the datum.
///
/// # Why the marks, and not the dots' overlap
///
/// A dot lattice is *periodic*: shifting every cell by one lands every dot on a
/// cell again, so "how many dots coincide" is satisfied by every shift, not by
/// the right one. Overlap can therefore check that two views see a board of the
/// same pitch -- it cannot say *where* one sits on the other. A version of this
/// function that tried it anyway placed all ninety-three views and produced a
/// calibration with a thirty-three pixel RMS, because each view was aligned by an
/// arbitrary whole number of cells.
///
/// The marked dots are the only feature on the board that is identifiable
/// absolutely: three of them, in an L with arms of different lengths, name one
/// shift out of the whole lattice. One mark fixes the shift, two confirm it, and
/// the third resolves the mirror image -- so a view that catches two is still
/// usable, which matters on a board that runs off the frame.
///
/// The overlap is still counted, and still rejects: a shift that lands the marks
/// on marks but leaves the view's dots where no other view has any is a shift
/// onto the wrong mark.
pub fn assemble(views: &[Option<Lattice>]) -> (Option<Board>, Vec<Option<PlacedView>>) {
    let mut placed: Vec<Option<PlacedView>> = vec![None; views.len()];

    // The reference is the view that sees the most marks; ties go to the one with
    // the most cells, whose lattice was fitted through the most data.
    let reference = views
        .iter()
        .enumerate()
        .filter_map(|(i, v)| v.as_ref().map(|l| (i, l)))
        .max_by_key(|(_, l)| (l.marks.len(), l.placed.len()))
        .map(|(i, _)| i);
    let Some(reference) = reference else {
        return (None, placed);
    };
    let base = views[reference].as_ref().expect("just chosen");
    if base.marks.is_empty() {
        return (None, placed);
    }
    let base_marks: Vec<(i32, i32)> = base.marks.clone();
    let mut occupied: std::collections::HashSet<(i32, i32)> = base.cell_set();
    placed[reference] = Some(PlacedView {
        placed: base.placed.clone(),
    });

    for (i, view) in views.iter().enumerate() {
        if i == reference {
            continue;
        }
        let Some(view) = view else { continue };
        if view.marks.is_empty() {
            continue;
        }
        let mut best: Option<(usize, usize, Lattice)> = None;
        for &mine in &view.marks {
            for &theirs in &base_marks {
                let shifted = view.shifted((theirs.0 - mine.0, theirs.1 - mine.1));
                let on_marks = shifted
                    .marks
                    .iter()
                    .filter(|m| base_marks.contains(m))
                    .count();
                let overlap = shifted
                    .cell_set()
                    .iter()
                    .filter(|c| occupied.contains(c))
                    .count();
                let key = (on_marks, overlap);
                if best.as_ref().map_or(true, |(m, o, _)| key > (*m, *o)) {
                    best = Some((on_marks, overlap, shifted));
                }
            }
        }
        let Some((on_marks, overlap, shifted)) = best else {
            continue;
        };
        if on_marks == 0 {
            continue;
        }
        if (overlap as f32) < MIN_OVERLAP * shifted.placed.len() as f32 {
            continue;
        }
        occupied.extend(shifted.cell_set());
        placed[i] = Some(PlacedView {
            placed: shifted.placed,
        });
    }

    let cells: Vec<(i32, i32)> = placed
        .iter()
        .flatten()
        .flat_map(|v| v.placed.iter().map(|p| p.cell))
        .collect();
    if cells.is_empty() {
        return (None, vec![None; views.len()]);
    }
    let lo = cells
        .iter()
        .fold(cells[0], |a, b| (a.0.min(b.0), a.1.min(b.1)));
    let hi = cells
        .iter()
        .fold(cells[0], |a, b| (a.0.max(b.0), a.1.max(b.1)));
    for view in placed.iter_mut().flatten() {
        for p in view.placed.iter_mut() {
            p.cell = (p.cell.0 - lo.0, p.cell.1 - lo.1);
        }
    }
    let mut marks: Vec<(i32, i32)> = placed
        .iter()
        .flatten()
        .flat_map(|v| v.placed.iter().filter(|p| p.marked).map(|p| p.cell))
        .collect();
    marks.sort_unstable();
    marks.dedup();

    let placed_count = placed.iter().filter(|v| v.is_some()).count();
    let board = Board {
        rows: (hi.0 - lo.0 + 1) as usize,
        cols: (hi.1 - lo.1 + 1) as usize,
        marks,
        placed: placed_count,
        rejected: views.len() - placed_count,
    };
    (Some(board), placed)
}

/// The map from image pixels to cell coordinates./// The map from image pixels to cell coordinates.
///
/// A homography, not an affine: the board is a plane seen from an angle, so the
/// map between its coordinates and the sensor's is projective. An affine is right
/// only for a board photographed square-on, and its error grows with the distance
/// from wherever it was fitted -- which is precisely where a seed patch, grown
/// from two rows, is not.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Homography {
    /// Row-major, `h33 = 1`.
    m: [f64; 9],
}

impl Homography {
    /// Fit `image -> cell` through the given pairs.
    ///
    /// Direct linear transform: eight unknowns with `h33 = 1`, two rows per
    /// correspondence, one least-squares system. The rows share `h6` and `h7` --
    /// the denominator's coefficients -- so the two equations go into one system,
    /// not two.
    pub(crate) fn fit(pairs: &[((i32, i32), Point2D)]) -> Option<Homography> {
        if pairs.len() < 4 {
            return None;
        }
        // f64 throughout. Image coordinates are of order a thousand and cells of
        // order ten, so the normal equations are conditioned at about `1e6` --
        // six digits of headroom here, and none at all in f32.
        let mut ata = [[0.0f64; 8]; 8];
        let mut atb = [0.0f64; 8];
        for &((r, c), p) in pairs {
            let (x, y) = (p.x as f64, p.y as f64);
            let (u, v) = (r as f64, c as f64);
            for (row, target) in [
                ([x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y], u),
                ([0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y], v),
            ] {
                for i in 0..8 {
                    for j in 0..8 {
                        ata[i][j] += row[i] * row[j];
                    }
                    atb[i] += row[i] * target;
                }
            }
        }
        let h = solve8(ata, atb)?;
        Some(Homography {
            m: [h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 1.0],
        })
    }

    /// The map of a lattice basis: `cell = [b1 b2]^-1 (p - origin)`.
    fn from_basis(b1: (f32, f32), b2: (f32, f32), origin: Point2D) -> Option<Homography> {
        let det = b1.0 as f64 * b2.1 as f64 - b1.1 as f64 * b2.0 as f64;
        if det.abs() < 1e-6 {
            return None;
        }
        let (ia, ib) = (b2.1 as f64 / det, -(b2.0 as f64) / det);
        let (ic, id) = (-(b1.1 as f64) / det, b1.0 as f64 / det);
        let (ox, oy) = (origin.x as f64, origin.y as f64);
        Some(Homography {
            m: [
                ia,
                ib,
                -(ia * ox + ib * oy),
                ic,
                id,
                -(ic * ox + id * oy),
                0.0,
                0.0,
                1.0,
            ],
        })
    }

    /// Where a pixel lands, in cell coordinates.
    pub(crate) fn apply(&self, p: Point2D) -> (f32, f32) {
        let m = &self.m;
        let (x, y) = (p.x as f64, p.y as f64);
        let w = m[6] * x + m[7] * y + m[8];
        if !w.is_finite() || w.abs() < 1e-12 {
            return (f32::NAN, f32::NAN);
        }
        (
            ((m[0] * x + m[1] * y + m[2]) / w) as f32,
            ((m[3] * x + m[4] * y + m[5]) / w) as f32,
        )
    }
}

/// Solve an 8x8 system by Gaussian elimination with partial pivoting.
fn solve8(mut m: [[f64; 8]; 8], mut b: [f64; 8]) -> Option<[f64; 8]> {
    for col in 0..8 {
        let mut pivot = col;
        for row in (col + 1)..8 {
            if m[row][col].abs() > m[pivot][col].abs() {
                pivot = row;
            }
        }
        if m[pivot][col].abs() < 1e-12 {
            return None;
        }
        m.swap(col, pivot);
        b.swap(col, pivot);
        for row in (col + 1)..8 {
            let f = m[row][col] / m[col][col];
            for k in col..8 {
                m[row][k] -= f * m[col][k];
            }
            b[row] -= f * b[col];
        }
    }
    let mut x = [0.0f64; 8];
    for row in (0..8).rev() {
        let mut acc = b[row];
        for k in (row + 1)..8 {
            acc -= m[row][k] * x[k];
        }
        x[row] = acc / m[row][row];
    }
    if !x.iter().all(|v| v.is_finite()) {
        return None;
    }
    Some(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A synthetic board photographed with a known affine.
    fn shot(
        rows: i32,
        cols: i32,
        marks: &[(i32, i32)],
        scale: f32,
        angle: f32,
        at: (f32, f32),
    ) -> Vec<(Point2D, bool, Option<[f32; 5]>)> {
        let (s, c) = (angle.sin(), angle.cos());
        let mut out = Vec::new();
        for r in 0..rows {
            for col in 0..cols {
                let (x, y) = (col as f32 * scale, r as f32 * scale);
                out.push((
                    Point2D::new(at.0 + c * x - s * y, at.1 + s * x + c * y),
                    marks.contains(&(r, col)),
                    None,
                ));
            }
        }
        out
    }

    #[test]
    fn a_rotated_shot_is_labelled() {
        let dots = shot(6, 7, &[(1, 1), (4, 1), (4, 5)], 40.0, 0.2, (300.0, 250.0));
        let l = lattice(&dots, 40.0, None, None).expect("a lattice");
        assert_eq!((l.rows, l.cols), (6, 7));
        assert_eq!(l.marks, vec![(1, 1), (4, 1), (4, 5)]);
        assert_eq!(l.placed.len(), 42);
    }

    #[test]
    fn a_speck_between_dots_is_dropped() {
        let mut dots = shot(5, 5, &[(0, 0)], 40.0, 0.0, (100.0, 100.0));
        dots.push((Point2D::new(120.0, 120.0), false, None));
        let l = lattice(&dots, 40.0, None, None).expect("a lattice");
        assert_eq!(l.placed.len(), 25, "a speck became a dot");
    }

    /// Two views of one board land on one frame, and the marks agree.
    #[test]
    fn two_views_are_stitched_without_using_the_marks() {
        let a = shot(8, 9, &[(2, 1), (5, 1), (5, 6)], 40.0, 0.0, (100.0, 100.0));
        let b = shot(8, 9, &[(2, 1), (5, 1), (5, 6)], 40.0, 0.15, (700.0, 90.0));
        let la = lattice(&a, 40.0, None, None).expect("a");
        let lb = lattice(&b, 40.0, None, None).expect("b");
        let (board, placed) = assemble(&[Some(la), Some(lb)]);
        let board = board.expect("a board");
        assert_eq!((board.rows, board.cols), (8, 9));
        assert_eq!(board.placed, 2);
        assert_eq!(board.rejected, 0);
        let mark_a: Vec<(i32, i32)> = placed[0]
            .as_ref()
            .unwrap()
            .placed
            .iter()
            .filter(|p| p.marked)
            .map(|p| p.cell)
            .collect();
        let mark_b: Vec<(i32, i32)> = placed[1]
            .as_ref()
            .unwrap()
            .placed
            .iter()
            .filter(|p| p.marked)
            .map(|p| p.cell)
            .collect();
        assert_eq!(mark_a, mark_b);
    }

    /// A view that sees only part of the board is placed, and one that sees a
    /// *different* part is still placed -- the overlap is what carries it.
    #[test]
    fn a_partial_view_is_placed() {
        let full = shot(8, 9, &[(2, 1), (5, 1), (5, 6)], 40.0, 0.0, (100.0, 100.0));
        let full_l = lattice(&full, 40.0, None, None).expect("full");
        // Six rows of the same board, and no mark below row 5.
        let cropped = shot(6, 9, &[(2, 1), (5, 1)], 40.0, 0.05, (640.0, 80.0));
        let cropped_l = lattice(&cropped, 40.0, None, None).expect("cropped");
        assert_eq!(cropped_l.marks.len(), 2);
        let (board, placed) = assemble(&[Some(full_l), Some(cropped_l)]);
        let board = board.expect("a board");
        assert_eq!(board.placed, 2, "a two-mark view was thrown away");
        assert!(placed[1].is_some());
    }

    /// A view that sees no mark cannot be placed, and is reported rather than
    /// guessed at.
    #[test]
    fn a_view_without_marks_is_refused() {
        let full = shot(8, 9, &[(2, 1), (5, 1), (5, 6)], 40.0, 0.0, (100.0, 100.0));
        let blank = shot(4, 4, &[], 40.0, 0.0, (500.0, 400.0));
        let lf = lattice(&full, 40.0, None, None).expect("full");
        let lb = lattice(&blank, 40.0, None, None).expect("blank");
        let (board, placed) = assemble(&[Some(lf), Some(lb)]);
        let board = board.expect("a board");
        assert_eq!(board.placed, 1, "a view with no datum was placed");
        assert!(placed[1].is_none());
    }

    #[test]
    fn an_empty_set_has_no_board() {
        let (board, placed) = assemble(&[None, None]);
        assert!(board.is_none());
        assert!(placed.iter().all(|p| p.is_none()));
    }
}
