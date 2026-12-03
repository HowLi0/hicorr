//! Finding a calibration target in an image.
//!
//! [`crate::solve`] turns a list of target-to-image correspondences into a
//! camera.  This module produces that list: given an image and a description of
//! the target, it finds the features and puts them in a known order.
//!
//! # Two kinds of target
//!
//! * A **chessboard** is detected at its *inner corners* -- the points where
//!   four squares meet.  Those are saddle points of the intensity surface: the
//!   brightness rises along one diagonal and falls along the other.  That
//!   property is what makes them findable without knowing anything about the
//!   board's size, and it is used here to *find* them.  Measuring them to
//!   sub-pixel accuracy is a different problem with a different answer: a corner
//!   is where two straight edges cross, and that is what the refinement fits.
//! * A **dot grid** is detected at the *centres* of its dots, from the
//!   intensity-weighted centroid of each blob.  Dots are more forgiving of
//!   printing and lighting than a chessboard -- there are no thin diagonal edges
//!   to blur -- which is why they are preferred for large fields of view.
//!
//! # Two things that look like corners and are not
//!
//! Both are handled inside, but they are worth naming because each one cost a
//! round of debugging:
//!
//! * **A staircase.**  The candidate test is applied to the *thresholded* image,
//!   and thresholding a tilted straight edge -- the board's own outer boundary,
//!   for instance -- leaves a staircase whose inside corners alternate dark and
//!   light exactly the way a chessboard corner does.  The saddle check re-tests
//!   on the unthresholded image, where a staircase does not exist.
//! * **A row through a corner.**  The corner's two edges cross every row and
//!   column of a window centred on it, so a profile that looks like one step
//!   often contains two.  The profile estimator refuses those, and the edges are
//!   then fitted as lines rather than averaged.
//!
//! # Ordering is part of the measurement, not bookkeeping
//!
//! A detected point cloud is useless until it is paired with the target's own
//! coordinates, and the pairing has to be *consistent between views*: if view 1
//! orders the corners one way and view 2 the other, the poses come out
//! inconsistent and the solve fails in a way that looks like a numerical
//! problem.  The convention here is the usual one: index `(0, 0)` is the corner
//! nearest the top-left of the image, rows increase downwards and columns to the
//! right.  That is unambiguous as long as the target is not rotated more than
//! about 45 degrees in the image plane, which is how calibration targets are
//! photographed in practice.
//!
//! A *square* target (equal rows and columns) is ambiguous under a quarter turn
//! even so; use a non-square board, or keep every view similarly oriented.

use hicorr_core::error::{CorrError, Result};
use hicorr_core::image::Image2D;
use hicorr_core::point::{Point2D, Point3D};

use crate::solve::{planar_grid, View, MIN_POINTS};

/// Which kind of target is being looked for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TargetKind {
    /// Alternating squares; the features are the inner corners.
    Chessboard,
    /// A grid of filled dots; the features are the dot centres.
    DotGrid,
    /// A dot grid whose dots carry a mark -- typically a small bright core.
    ///
    /// Different from [`TargetKind::DotGrid`] in two ways that matter to the
    /// detector, and only those two: a marked dot is *annular*, so the fill test
    /// has to accept a hole, and the target is allowed to be **incompletely
    /// visible**. The marks are what makes a partial view usable, so a detector
    /// that demands every dot defeats the target it is looking at.
    CodedDotGrid,
}

/// A target's geometry.
///
/// `rows` and `cols` count **features**, not squares.  For a chessboard the
/// features are the inner corners, so a board with 9 x 6 squares has 8 x 5
/// features -- see [`TargetSpec::chessboard`], which takes the square count and
/// does the subtraction, because that is the number written on the board.
#[derive(Debug, Clone, PartialEq)]
pub struct TargetSpec {
    pub kind: TargetKind,
    /// Feature rows.
    pub rows: usize,
    /// Feature columns.
    pub cols: usize,
    /// Centre-to-centre spacing of adjacent features, in millimetres.
    pub spacing: f32,
    /// Where the marked dots sit on the board, as `(row, col)` in the target's own
    /// frame.
    ///
    /// This is what a coded target is for. The marks are at known positions, so
    /// observing them fixes the grid's origin: a view that shows only part of the
    /// board still knows *which* part, and its points get absolute coordinates.
    /// Empty for a target with no marks.
    pub marks: Vec<(usize, usize)>,
}

impl TargetSpec {
    /// A chessboard described by its **squares**.
    ///
    /// The off-by-one lives here and nowhere else.  A chessboard's detectable
    /// features are the corners *between* squares, so a board sold as "9 x 6"
    /// has 8 x 5 of them -- and an operator who is asked for the feature count
    /// will give the number printed on the board every time.
    pub fn chessboard(squares_rows: usize, squares_cols: usize, spacing: f32) -> Result<Self> {
        if squares_rows < 2 || squares_cols < 2 {
            return Err(CorrError::InsufficientPoints {
                found: squares_rows.min(squares_cols),
                required: 2,
            });
        }
        Self::checked(
            TargetKind::Chessboard,
            squares_rows - 1,
            squares_cols - 1,
            spacing,
        )
    }

    /// A grid of dots, described by its dot counts.
    pub fn dot_grid(rows: usize, cols: usize, spacing: f32) -> Result<Self> {
        Self::checked(TargetKind::DotGrid, rows, cols, spacing)
    }

    /// A dot grid with marked dots, which may be only partly visible.
    pub fn coded_dot_grid(rows: usize, cols: usize, spacing: f32) -> Result<Self> {
        Self::checked(TargetKind::CodedDotGrid, rows, cols, spacing)
    }

    /// A coded grid, with the marked dots' lattice positions.
    pub fn coded_dot_grid_with_marks(
        rows: usize,
        cols: usize,
        spacing: f32,
        marks: Vec<(usize, usize)>,
    ) -> Result<Self> {
        let mut spec = Self::checked(TargetKind::CodedDotGrid, rows, cols, spacing)?;
        spec.marks = marks;
        Ok(spec)
    }

    /// Whether a view of this target may be missing some of its features.
    ///
    /// True only for [`TargetKind::CodedDotGrid`]: the marks identify the dots
    /// that *are* visible, so a view with the board running off the frame still
    /// says which lattice positions it shows. A plain grid has no such
    /// information, and accepting a subset of it would silently shift every
    /// point by one.
    pub fn allows_missing(&self) -> bool {
        // Only when the marks can place the view. A partial view of a board with
        // no marks cannot be registered, and a *wrongly* placed partial view is
        // worse than a dropped one.
        self.kind == TargetKind::CodedDotGrid && self.marks.len() >= 2
    }

    fn checked(kind: TargetKind, rows: usize, cols: usize, spacing: f32) -> Result<Self> {
        if rows == 0 || cols == 0 {
            return Err(CorrError::InsufficientPoints {
                found: 0,
                required: 1,
            });
        }
        if !spacing.is_finite() || spacing <= 0.0 {
            return Err(CorrError::Other(format!(
                "target spacing must be a positive number of millimetres, got {spacing}"
            )));
        }
        Ok(TargetSpec {
            kind,
            rows,
            cols,
            spacing,
            marks: Vec::new(),
        })
    }

    /// How many features a view of this target should produce.
    pub fn feature_count(&self) -> usize {
        self.rows * self.cols
    }

    /// The target's own coordinates, in millimetres, in detection order.
    pub fn object_points(&self) -> Vec<Point3D> {
        planar_grid(self.rows, self.cols, self.spacing)
    }
}

/// A target found in one image, already paired with its own coordinates.
#[derive(Debug, Clone)]
pub struct Detected {
    object: Vec<Point3D>,
    image: Vec<Point2D>,
}

impl Detected {
    /// The target coordinates, in millimetres.
    pub fn object(&self) -> &[Point3D] {
        &self.object
    }

    /// The image observations, in sensor pixels.
    pub fn image(&self) -> &[Point2D] {
        &self.image
    }

    /// How many correspondences were found.
    pub fn len(&self) -> usize {
        self.object.len()
    }

    /// Whether nothing was found.
    pub fn is_empty(&self) -> bool {
        self.object.is_empty()
    }

    /// Hand this view to [`crate::solve`].
    pub fn into_view(self) -> Result<View> {
        View::new(self.object, self.image)
    }
}

/// Find `spec` in `image`.
pub fn detect(image: &Image2D, spec: &TargetSpec) -> Result<Detected> {
    // Refuse an image that cannot hold the grid it is asked for before Otsu is
    // handed it: a histogram of a handful of pixels is all one class, and the
    // threshold that comes out of it is noise dressed up as a decision.
    let min = spec.rows.max(spec.cols);
    if image.width() < min || image.height() < min {
        return Err(CorrError::ImageTooSmall {
            width: image.width(),
            height: image.height(),
            min,
        });
    }
    // Detection runs on the illumination-flattened image, not the original.
    // See `flatten`: a single threshold cannot separate two populations that sit
    // on a ramp, and a real photograph is on one.
    let flat = flatten(image);

    if spec.kind == TargetKind::Chessboard {
        let threshold = otsu(&flat);
        let (dark, light) = class_means(&flat, threshold);
        // The floor a profile's step has to clear to count as an edge. Relative
        // to the image's own two levels rather than absolute: an 8-bit frame, a
        // 16-bit frame and a normalised one have the same board in them.
        let min_contrast = 0.2 * (light - dark).abs();
        let found = find_chessboard_corners(&flat, threshold, spec.feature_count(), min_contrast)?;
        // **Not** a count check. A real photograph of a board on a plate has
        // corners that are not the board's: the plate's own edge, a second
        // target at the frame border, whatever is behind it. Requiring the
        // detected count to equal the target's forces the detector to pick a
        // subset by strength, and strength is not a lattice -- the subset is
        // then a mix, and the grid finder refuses it with "no grid could be
        // grown", which reads like the board is not there.
        //
        // The lattice finder is the thing that can tell them apart, so it is
        // given every candidate and asked for the largest lattice it can grow.
        // A cluttered frame then yields the board, and a frame with no board
        // yields nothing.
        if std::env::var("HICORR_CORNER_DEBUG").is_ok() {
            eprintln!(
                "  chess: {} candidates for a {}x{} target",
                found.len(),
                spec.rows,
                spec.cols
            );
        }
        // Two things have to be true at once, and they pull in opposite
        // directions.
        //
        // * A frame of a board on a plate has corners that are not the board's:
        //   the plate's edge, a second target at the border, whatever is behind
        //   it. Demanding that the detected count equal the target's forces a
        //   subset to be picked by strength, and strength is not a lattice -- the
        //   subset is then a mix and the grid finder refuses it, which reads as
        //   "the board is not there". Measured on a 10 x 10 board with a white
        //   plate behind it: 132 to 187 candidates for 81 corners, and 0 of 19
        //   frames detected under the old rule.
        // * A caller who typed the wrong size must not be handed a subset. A
        //   5 x 7 board contains a 4 x 4 sub-lattice, and growing exactly four
        //   by four would find it and report success.
        //
        // So: grow exactly the requested size, and require that the frame is not
        // overwhelmingly more corners than that. Twice the target is the line --
        // a board plus its plate edge fits inside it, a board that is actually
        // twice as big does not.
        let step = median_nearest(&found);
        let grid = crate::circlesgrid::find_circles_grid_sized(
            &found,
            spec.rows,
            spec.cols,
            &crate::circlesgrid::CirclesGridFinderParameters::for_step(step),
            // A sub-rectangle is not accepted for a plain board: without marks
            // there is nothing that says which part of the board a partial view
            // shows, and a wrongly placed sub-rectangle shifts every corner by a
            // whole cell.
            true,
        )
        .ok_or(CorrError::Degenerate(
            "no grid could be grown from the detected corners",
        ))?;
        if grid.dims() != (spec.rows, spec.cols) {
            return Err(CorrError::InsufficientPoints {
                found: grid.dims().0 * grid.dims().1,
                required: spec.feature_count(),
            });
        }
        if found.len() > spec.feature_count() * 2 {
            return Err(CorrError::InsufficientPoints {
                found: found.len(),
                required: spec.feature_count(),
            });
        }
        return Ok(Detected {
            object: spec.object_points(),
            image: grid.points_oriented(),
        });
    }

    // Dots: `SimpleBlobDetector`, then `findCirclesGrid`. The grid finder grows
    // the largest lattice it can and stops when a candidate row does not clear
    // its confidence, so `spec.rows` and `spec.cols` are a ceiling rather than a
    // requirement -- a view where the board runs off the frame is a
    // sub-rectangle, and refusing it would throw away most of a folder.
    let dots = dots_in(&flat, spec.kind == TargetKind::CodedDotGrid);
    if dots.len() < MIN_POINTS {
        return Err(CorrError::InsufficientPoints {
            found: dots.len(),
            required: MIN_POINTS,
        });
    }
    let points: Vec<Point2D> = dots.iter().map(|(p, _, _)| *p).collect();
    let cores: Vec<bool> = dots.iter().map(|(_, c, _)| *c).collect();
    let step = median_nearest(&points);
    let grid = crate::circlesgrid::find_circles_grid_sized(
        &points,
        spec.rows,
        spec.cols,
        &crate::circlesgrid::CirclesGridFinderParameters::for_step(step),
        // `exact = false`: a view where the board runs off the frame is a
        // sub-rectangle, and demanding the full board threw away all 47 poses.
        false,
    )
    .ok_or(CorrError::Degenerate(
        "no grid of the requested size could be grown from the detected dots",
    ))?;

    // The marks are the orientation reference, and the usable region is a
    // `rows x cols` window **centred on them**. That is what makes two cameras
    // agree: each grows whatever lattice it can see, but both then take the same
    // window around the same marks, so the points pair up. Taking "the first
    // rows x cols cells" instead gave 60 points in one camera and 80 in the
    // other for the same pose, and `StereoView::new` refused every pair.
    // A target without marks has no datum, so it falls back to the grid finder:
    // it can only report the cells it grew, which is right for a fully visible
    // board and wrong for a partial one. A marked target does not need it.
    if spec.marks.len() < 3 {
        let step = median_nearest(&points);
        let grid = crate::circlesgrid::find_circles_grid_sized(
            &points,
            spec.rows,
            spec.cols,
            &crate::circlesgrid::CirclesGridFinderParameters::for_step(step),
            true,
        )
        .ok_or(CorrError::Degenerate(
            "no grid of the requested size could be grown from the detected dots",
        ))?;
        let cells = grid.cells_oriented();
        let board = planar_grid(spec.rows, spec.cols, spec.spacing);
        let mut object = Vec::with_capacity(cells.len());
        let mut image = Vec::with_capacity(cells.len());
        for (row, col, index) in cells {
            object.push(board[row * spec.cols + col]);
            image.push(grid.keypoints[index]);
        }
        if object.len() != board.len() {
            return Err(CorrError::InsufficientPoints {
                found: object.len(),
                required: board.len(),
            });
        }
        return Ok(Detected { object, image });
    }

    let placed = assign_by_marks(&points, &cores, spec).ok_or_else(|| {
        if std::env::var("HICORR_GRID_DEBUG").is_ok() {
            eprintln!(
                "  assign_by_marks failed: {} dots, {} with a core",
                points.len(),
                cores.iter().filter(|c| **c).count()
            );
        }
        CorrError::Degenerate("the marked dots do not place this view on the board")
    })?;

    // Centred on the board's own origin, so the principal point that comes out of
    // the solve is the one a original implementation reports. An uncentred grid
    // is a translation of the target, which is absorbed into each view's pose --
    // correct, but it moves `cx` by half the board and makes the numbers
    // impossible to compare with anyone else's.
    let board: Vec<hicorr_core::point::Point3D> = {
        let (mid_r, mid_c) = (
            (spec.rows as f32 - 1.0) * 0.5,
            (spec.cols as f32 - 1.0) * 0.5,
        );
        (0..spec.rows)
            .flat_map(|r| {
                (0..spec.cols).map(move |c| {
                    hicorr_core::point::Point3D::new(
                        (c as f32 - mid_c) * spec.spacing,
                        (r as f32 - mid_r) * spec.spacing,
                        0.0,
                    )
                })
            })
            .collect()
    };
    let mut object = Vec::with_capacity(placed.len());
    let mut image = Vec::with_capacity(placed.len());
    for (row, col, index) in placed {
        object.push(board[row * spec.cols + col]);
        image.push(grid.keypoints[index]);
    }
    if object.len() < MIN_POINTS {
        return Err(CorrError::InsufficientPoints {
            found: object.len(),
            required: MIN_POINTS,
        });
    }
    Ok(Detected { object, image })
}

/// How coarsely the illumination envelope is measured, in pixels.
///
/// Several dot diameters wide, so a dot never dominates its own neighbourhood,
/// and far narrower than the scale a lamp's falloff varies over. Measuring the
/// envelope on a coarse grid is what keeps the max filter cheap -- the envelope
/// is a smooth field and loses nothing by being sampled every few pixels.
const ENVELOPE_CELL: usize = 16;

/// Radius of the envelope's max filter, in envelope cells.
///
/// Has to exceed the **radius** of the widest dark feature, or that feature fills
/// its own window: the maximum inside a black dot is the dot itself, so
/// subtracting the envelope leaves the dot at zero and only its rim shows. That
/// is exactly what happened on the DIC Challenge board, whose dots are ~200 px
/// across: with a 96 px window every dot came back as a ring, and the ring broke
/// into a dozen fragments that the detector then reported as a dozen points.
///
/// 12 cells at 16 px is 192 px, which covers a 200 px dot with the background
/// still winning outside it.
const ENVELOPE_RADIUS: usize = 12;

/// Remove the illumination gradient from an image.
///
/// Otsu assumes the histogram holds two populations. A real calibration
/// photograph holds two populations **on a ramp**: the DIC Challenge stereo
/// sample runs from 46 to 120 across the frame, a factor of 2.5, and a single
/// threshold then cuts the ramp instead of the dots -- the entire dark corner
/// becomes "foreground" and the detector finds thousands of blobs that are not
/// there. Measured on `CalB-sys2-0001_0.tif`: Otsu puts the split at 96.6 and
/// calls 49.6 % of the frame foreground, which is the illumination, not the
/// target.
///
/// The envelope is a **maximum**, not a mean. A mean over a window containing a
/// dot is dragged down by the dot, and over a chessboard's black square it is
/// dragged down by half the square. The maximum over a window wider than the
/// darkest feature is the background's own level, which is what "the
/// illumination" means.
/// The illumination-flattened image the detectors run on.
///
/// Public because the app's overlay and diagnostics draw on the same
/// preprocessing the solver's detection used; keeping the two in agreement is
/// worth one more `pub`.
pub fn flatten(image: &Image2D) -> Image2D {
    let (w, h) = image.dims();
    let src = image.as_slice();
    let cw = w.div_ceil(ENVELOPE_CELL);
    let ch = h.div_ceil(ENVELOPE_CELL);

    // Cell maxima: the brightest pixel of each cell.
    let mut coarse = vec![f32::NEG_INFINITY; cw * ch];
    for y in 0..h {
        let row = &src[y * w..(y + 1) * w];
        let base = (y / ENVELOPE_CELL) * cw;
        for (x, &v) in row.iter().enumerate() {
            let slot = &mut coarse[base + x / ENVELOPE_CELL];
            if v > *slot {
                *slot = v;
            }
        }
    }

    // Separable max filter, so a cell that was all dark is filled from its
    // neighbours. Rows first, then columns.
    let r = ENVELOPE_RADIUS;
    let mut rows = vec![f32::NEG_INFINITY; cw * ch];
    for y in 0..ch {
        for x in 0..cw {
            let lo = x.saturating_sub(r);
            let hi = (x + r).min(cw - 1);
            rows[y * cw + x] = coarse[y * cw + lo..=y * cw + hi]
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
        }
    }
    let mut env = vec![0.0f32; cw * ch];
    for x in 0..cw {
        for y in 0..ch {
            let lo = y.saturating_sub(r);
            let hi = (y + r).min(ch - 1);
            let mut m = f32::NEG_INFINITY;
            for k in lo..=hi {
                m = m.max(rows[k * cw + x]);
            }
            env[y * cw + x] = m;
        }
    }

    // Bilinear upsample, subtracted. The result is centred on zero: background
    // at 0, ink below it.
    let mut out = vec![0.0f32; w * h];
    for y in 0..h {
        let gy = (y as f32 + 0.5) / ENVELOPE_CELL as f32 - 0.5;
        let y0 = gy.floor().max(0.0) as usize;
        let y1 = (y0 + 1).min(ch - 1);
        let ty = (gy - y0 as f32).clamp(0.0, 1.0);
        for x in 0..w {
            let gx = (x as f32 + 0.5) / ENVELOPE_CELL as f32 - 0.5;
            let x0 = gx.floor().max(0.0) as usize;
            let x1 = (x0 + 1).min(cw - 1);
            let tx = (gx - x0 as f32).clamp(0.0, 1.0);
            let top = env[y0 * cw + x0] * (1.0 - tx) + env[y0 * cw + x1] * tx;
            let bottom = env[y1 * cw + x0] * (1.0 - tx) + env[y1 * cw + x1] * tx;
            let background = top * (1.0 - ty) + bottom * ty;
            out[y * w + x] = src[y * w + x] - background;
        }
    }

    Image2D::from_vec(w, h, out).expect("the buffer is exactly w * h")
}

/// The threshold that best separates the image into two classes, by Otsu's
/// method.
///
/// A fixed threshold cannot work here: the illumination of a calibration board
/// varies across the frame, and a target photographed under a lamp has a
/// background far brighter than one photographed in shade.  Otsu picks the split
/// that maximises the between-class variance, which is exactly the choice that
/// makes the two populations as separate as they can be.
fn otsu(image: &Image2D) -> f32 {
    let data = image.as_slice();
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for &v in data {
        if v < lo {
            lo = v;
        }
        if v > hi {
            hi = v;
        }
    }
    if !lo.is_finite() || !hi.is_finite() || hi <= lo {
        return lo;
    }

    const BINS: usize = 256;
    let scale = (BINS - 1) as f32 / (hi - lo);
    let mut hist = [0u64; BINS];
    for &v in data {
        let b = (((v - lo) * scale) as usize).min(BINS - 1);
        hist[b] += 1;
    }

    let total = data.len() as f64;
    let sum_all: f64 = (0..BINS).map(|i| i as f64 * hist[i] as f64).sum();
    let mut weight_below = 0.0f64;
    let mut sum_below = 0.0f64;
    let mut best = 0usize;
    let mut best_variance = -1.0f64;
    for (i, &count) in hist.iter().enumerate() {
        weight_below += count as f64;
        if weight_below == 0.0 {
            continue;
        }
        let weight_above = total - weight_below;
        if weight_above == 0.0 {
            break;
        }
        sum_below += i as f64 * count as f64;
        let mean_below = sum_below / weight_below;
        let mean_above = (sum_all - sum_below) / weight_above;
        let d = mean_below - mean_above;
        let variance = weight_below * weight_above * d * d;
        if variance > best_variance {
            best_variance = variance;
            best = i;
        }
    }
    // The threshold sits *between* the last bin of the lower class and the first
    // bin of the upper one.  Returning `lo + best / scale` instead puts it on the
    // lower *edge* of bin `best`, which is a different thing whenever the
    // histogram has a gap there -- and on a two-level image (a synthetic board, or
    // a real one lit hard enough to clip) the histogram is two spikes, `best` is
    // 0, and the threshold comes back as exactly 0.  `v < 0` is then never true
    // and the detector finds nothing on the easiest image it will ever be given.
    let bin_width = 1.0 / scale;
    lo + (best as f32 + 0.5) * bin_width
}

/// The mean brightness of the darker and the lighter class.
///
/// Used as the "amount of ink" reference for the centroid weighting: a pixel's
/// contribution should be how far it is from the *background*, not its absolute
/// brightness, or a dim frame and a bright frame would weight their own edges
/// differently.
fn class_means(image: &Image2D, threshold: f32) -> (f32, f32) {
    let mut dark_sum = 0.0f64;
    let mut dark_n = 0u64;
    let mut light_sum = 0.0f64;
    let mut light_n = 0u64;
    for &v in image.as_slice() {
        if v < threshold {
            dark_sum += v as f64;
            dark_n += 1;
        } else {
            light_sum += v as f64;
            light_n += 1;
        }
    }
    let dark = if dark_n > 0 {
        (dark_sum / dark_n as f64) as f32
    } else {
        threshold
    };
    let light = if light_n > 0 {
        (light_sum / light_n as f64) as f32
    } else {
        threshold
    };
    (dark, light)
}

/// Candidate chessboard corners: pixels whose four diagonal neighbours alternate
/// between dark and light.
///
/// This is the defining property of a corner where four squares meet -- along
/// one diagonal the brightness rises, along the other it falls.  It also
/// *rejects* the two things that would otherwise be mistaken for corners: a
/// straight edge (two diagonals agree) and the outer boundary of the board (two
/// diagonals fall on the background).  Neither needs a special case.
///
/// It is only a *candidate* test, because it is applied to the thresholded image
/// and thresholding has an artefact of its own -- see [`saddle_response`].
fn corner_candidates(image: &Image2D, threshold: f32, radius: i64) -> Vec<(usize, usize)> {
    let (w, h) = (image.width(), image.height());
    let r = radius as usize;
    let mut out = Vec::new();
    if w <= 2 * r || h <= 2 * r {
        return out;
    }
    for y in r..h - r {
        for x in r..w - r {
            let b: [bool; 4] = [
                image.at_clamped(y as i64 - radius, x as i64 - radius) < threshold,
                image.at_clamped(y as i64 - radius, x as i64 + radius) < threshold,
                image.at_clamped(y as i64 + radius, x as i64 + radius) < threshold,
                image.at_clamped(y as i64 + radius, x as i64 - radius) < threshold,
            ];
            if b[0] != b[1] && b[1] != b[2] && b[2] != b[3] && b[3] != b[0] {
                out.push((x, y));
            }
        }
    }
    out
}

/// How strongly the four diagonal quadrants around a point look like a saddle,
/// or `None` if they do not.
///
/// # Why the candidate test cannot be trusted on its own
///
/// Thresholding a *straight* edge turns it into a staircase, and the inside
/// corner of a staircase alternates dark and light exactly the way a chessboard
/// corner does.  Measured on a board rotated by 0.2 rad, the thresholded test
/// returned 85 points for a 35-corner board, strung out along the board's outer
/// boundary and up to 8.8 px from any real corner.  Raising the sampling radius
/// does not help: a long boundary has staircase steps at every scale.
///
/// Sampling the image itself separates the two cases, because a staircase is
/// only a staircase *after* thresholding.  Write the four quadrant means as
/// `tl`, `tr`, `bl`, `br`; a saddle makes the two row differences opposite
/// (`(tl - tr) * (bl - br) < 0`) and a straight edge at any angle makes them
/// agree or vanish.  A 45-degree edge is the case worth checking: its samples
/// are `[0.5, light, 0.5, dark]`, giving `(-0.5) * (-0.5) = +0.25` and a
/// rejection, where a threshold-based test on the same four pixels can go either
/// way.
///
/// Each quadrant mean is a 2x2 patch rather than one pixel, so a single noisy
/// pixel cannot decide it.
fn saddle_response(image: &Image2D, p: Point2D, d: i64, min_contrast: f32) -> Option<f32> {
    let cx = p.x.round() as i64;
    let cy = p.y.round() as i64;
    let quadrant = |sx: i64, sy: i64| -> f32 {
        let mut sum = 0.0f32;
        for y in [cy + sy * (d - 1), cy + sy * d] {
            for x in [cx + sx * (d - 1), cx + sx * d] {
                sum += image.at_clamped(y, x);
            }
        }
        sum * 0.25
    };
    let (tl, tr) = (quadrant(-1, -1), quadrant(1, -1));
    let (bl, br) = (quadrant(-1, 1), quadrant(1, 1));
    let (top, bottom) = (tl - tr, bl - br);
    // Both rows have to carry a real edge, or "opposite signs" is a statement
    // about noise.
    if !top.is_finite() || !bottom.is_finite() {
        return None;
    }
    if top.abs() < min_contrast || bottom.abs() < min_contrast {
        return None;
    }
    let response = -top * bottom;
    if response <= 0.0 {
        return None;
    }
    Some(response)
}

/// How close two refined corners must be to be the same corner.
///
/// The alternating-diagonal test fires on a small block of pixels around each
/// corner, and after refinement they land within a few hundredths of a pixel of
/// each other, so one pixel is generous.  Two *real* corners are never this
/// close: a target whose corners were would not be resolvable at all.
const CORNER_MERGE: f32 = 1.0;

/// The half-width of the window a corner is measured over.
///
/// Three, not two.  The block the diagonal test fires on is a pixel or two
/// across, so a candidate can be one or two pixels diagonally off the corner,
/// and the row and column profiles through the window have to reach past the
/// corner on all four sides for their ends to be saturated.  Three also keeps
/// the window inside a square that is 24 px across, which is the smallest board
/// an operator would photograph.
const CORNER_WINDOW: i64 = 3;

/// How many times the corner estimate may be re-centred.
const CORNER_ITERATIONS: usize = 10;

/// How little the estimate has to move to be considered settled, in pixels.
///
/// A hundredth of a pixel is below the accuracy any of this can claim, and the
/// estimate is a fixed point once it is this close, so iterating further only
/// costs time.
const CORNER_TOLERANCE: f32 = 0.01;

/// Locate a corner to sub-pixel accuracy from the two edges that meet there.
///
/// # Why not a quadratic fit of the intensity
///
/// The obvious method -- fit `1, x, y, x^2, xy, y^2` over a small window and
/// take the point where the gradient vanishes -- is what OpenCV's
/// `cornerSubPix` does, and it is a *mismatched model*.  A checkerboard corner
/// is two steps meeting: along the axes the intensity is constant, so the true
/// `f_xx` and `f_yy` are zero and the whole signal is in the cross term.  The
/// fitted Hessian is then `[[0, e], [e, 0]]`, whose inverse is `1/e` times a
/// swap -- and `e` is small.  Measured on a synthetic board with 24 px squares,
/// the estimate came out a constant `(0.17, 0.15)` px off, the same for every
/// corner, and it moved by 0.03 px when the renderer's anti-aliasing was
/// quadrupled, so it was the model and not the fixture.
///
/// # What it does instead
///
/// The corner is where a near-vertical and a near-horizontal edge cross.  Each
/// row of the window gives one point on the vertical edge and each column one
/// point on the horizontal edge -- see [`profile_edge`], which is exact for a
/// step however the optics blurred it -- and the two edges are then fitted as
/// *lines* and intersected.
///
/// # Why the edges are fitted rather than averaged
///
/// A row measures the vertical edge *at that row*, and the edge is tilted, so
/// the readings walk sideways as the row moves away from the corner.  Averaging
/// them would be right only for rows symmetric about the corner, which a window
/// on whole pixels cannot guarantee: the residual tilt bias is half a pixel
/// times `tan(tilt)`, about 0.1 px on a board tilted 11 degrees, and it survives
/// the iteration because it is the same at every step.  A line through the
/// readings has no such term -- the intersection of two fitted lines is the
/// corner itself.
///
/// # Why this iterates
///
/// The window is `2k + 1` pixels wide and the corner can be anywhere in it, so
/// the first pass may find only the rows and columns that happen to have one
/// edge in them.  Re-centring on the answer widens that set, and the fixed point
/// is the corner.
fn refine_corner(
    image: &Image2D,
    x: usize,
    y: usize,
    k: i64,
    min_contrast: f32,
) -> Option<Point2D> {
    let mut estimate = Point2D::new(x as f32, y as f32);
    let mut converged = false;
    for _ in 0..CORNER_ITERATIONS {
        // Re-centre on the nearest whole pixel: the profiles are taken through
        // pixel rows and columns, so the window can only move in whole pixels,
        // and the estimator's own sub-pixel answer carries the rest.
        let cx = estimate.x.round() as i64;
        let cy = estimate.y.round() as i64;
        let Some(step) = corner_step(image, cx, cy, k, min_contrast) else {
            // A failed step after a successful one means the estimate has left
            // the corner; keep what we have.  A failed *first* step means there
            // was no corner here to begin with.
            return if converged { Some(estimate) } else { None };
        };
        let moved = ((step.x - estimate.x).powi(2) + (step.y - estimate.y).powi(2)).sqrt();
        estimate = step;
        if moved < CORNER_TOLERANCE {
            return Some(estimate);
        }
        converged = true;
    }
    Some(estimate)
}

/// One step of the corner estimate: where the two edges through the pixel
/// `(cx, cy)` cross.
///
/// Every row of the window that contains the near-vertical edge contributes a
/// point on it, and every such column a point on the near-horizontal one; the
/// two edges are fitted as lines and intersected.  Coordinates are relative to
/// the window centre, which keeps the fit's sums small enough for `f32`.
fn corner_step(image: &Image2D, cx: i64, cy: i64, k: i64, min_contrast: f32) -> Option<Point2D> {
    let n = (2 * k + 1) as usize;
    let mut profile = vec![0.0f32; n];

    let mut rows: Vec<(f32, f32)> = Vec::new();
    for y in cy - k..=cy + k {
        for (j, slot) in profile.iter_mut().enumerate() {
            *slot = image.at_clamped(y, cx - k + j as i64);
        }
        if let Some((x, contrast)) = profile_edge(&profile, cx - k) {
            if contrast >= min_contrast {
                rows.push(((y - cy) as f32, x - cx as f32));
            }
        }
    }

    let mut cols: Vec<(f32, f32)> = Vec::new();
    for x in cx - k..=cx + k {
        for (i, slot) in profile.iter_mut().enumerate() {
            *slot = image.at_clamped(cy - k + i as i64, x);
        }
        if let Some((y, contrast)) = profile_edge(&profile, cy - k) {
            if contrast >= min_contrast {
                cols.push(((x - cx) as f32, y - cy as f32));
            }
        }
    }

    // A corner needs both edges.  A point on a straight edge has one of these
    // sets populated and the other empty, and is rejected here -- the diagonal
    // test has already rejected it, but a corner is only a corner if two edges
    // are there, and this is where that is checked.
    let (a, b) = line(&rows)?;
    let (c, d) = line(&cols)?;

    // `x = a + b*y` and `y = c + d*x`, in window-relative coordinates.
    let denom = 1.0 - b * d;
    if !denom.is_finite() || denom.abs() < 1e-3 {
        return None;
    }
    let px = (a + b * c) / denom;
    let py = c + d * px;
    // A crossing further out than the window is the lines being extrapolated to
    // meet, not an edge that is really there.
    if !px.is_finite() || !py.is_finite() || px.abs() > k as f32 || py.abs() > k as f32 {
        return None;
    }
    Some(Point2D::new(cx as f32 + px, cy as f32 + py))
}

/// Least squares `value = a + b * offset` through the samples.
///
/// Two unknowns, so this is the normal equations solved directly rather than
/// anything iterative: the fit is exact for points that really do lie on a line,
/// which -- under a projective camera -- the image of a board edge does.
fn line(points: &[(f32, f32)]) -> Option<(f32, f32)> {
    if points.len() < 2 {
        return None;
    }
    let (mut sw, mut so, mut sv, mut soo, mut sov) = (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
    for &(offset, value) in points {
        sw += 1.0;
        so += offset;
        sv += value;
        soo += offset * offset;
        sov += offset * value;
    }
    let normal = [sw, so, so, soo];
    let rhs = [sv, sov];
    let solution = hicorr_core::linalg::sym_solve(&normal, &rhs, 2)?;
    let (a, b) = (solution[0], solution[1]);
    if !a.is_finite() || !b.is_finite() {
        return None;
    }
    Some((a, b))
}

/// The position of the step in a one-dimensional profile, and its contrast.
///
/// `i0` is the pixel index the profile starts at.
///
/// # Why the sum of the profile *is* the edge position
///
/// A pixel's value is the average of the image over that pixel, so for a step
/// from `A` on the right to `B` on the left the profile is
/// `p(i) = A + (B - A) * c(i)`, where `c(i)` is the fraction of pixel `i` that
/// lies left of the edge.  The `c` values of a monotone step sum to exactly the
/// distance from the window's left edge to the step, so
/// `sum = N * A + (B - A) * (x - i0 + 0.5)` and
///
/// ```text
/// x = (sum - N * A) / (B - A) + i0 - 0.5
/// ```
///
/// One subtraction and one division, and it is exact for *any* symmetric blur:
/// blurring redistributes the coverage between pixels but cannot change its sum.
/// The ends of the window are saturated -- the edge is within `k` pixels of the
/// centre and the window is `2k + 1` wide -- so their means are `A` and `B`.
///
/// # Why a non-monotone profile is refused
///
/// The formula is the sum of *one* step's coverage.  A row within `k * tan(tilt)`
/// of the corner carries the *other* edge as well -- the corner's two edges
/// cross every row and column through it -- and the profile then rises and falls,
/// so its sum is not the position of either step.  Refusing those costs one or
/// two rows of the `2k + 1` and is what makes the rest of them trustworthy.  On a
/// board tilted 11 degrees the readings from the contaminated rows were 1 to
/// 3 px out and there were five different fixed points per corner.
fn profile_edge(profile: &[f32], i0: i64) -> Option<(f32, f32)> {
    let n = profile.len();
    if n < 4 {
        return None;
    }
    // Two samples rather than one at each end: a single noisy pixel would
    // otherwise set the contrast that the whole profile is scaled by.
    let left = 0.5 * (profile[0] + profile[1]);
    let right = 0.5 * (profile[n - 1] + profile[n - 2]);
    let step = left - right;
    if !step.is_finite() || step == 0.0 {
        return None;
    }
    let slack = 0.1 * step.abs();
    let rising = step < 0.0;
    for pair in profile.windows(2) {
        let violates = if rising {
            pair[1] < pair[0] - slack
        } else {
            pair[1] > pair[0] + slack
        };
        if violates {
            return None;
        }
    }
    let sum: f32 = profile.iter().sum();
    let coverage = (sum - n as f32 * right) / step;
    if !coverage.is_finite() {
        return None;
    }
    Some((coverage + i0 as f32 - 0.5, step.abs()))
}

/// Find the inner corners of a chessboard.
///
/// `min_contrast` is the edge contrast below which a profile is treated as flat,
/// in the image's own units.
fn find_chessboard_corners(
    image: &Image2D,
    threshold: f32,
    expected: usize,
    min_contrast: f32,
) -> Result<Vec<Point2D>> {
    // The sampling radius has to land inside the squares, and the square size in
    // pixels is not known until the target has been found -- it depends on the
    // camera's distance and focal length, neither of which is available yet.
    // Trying a ladder of radii and keeping the one that produces the expected
    // number of corners is cruder than estimating the scale, but it cannot be
    // fooled by a bad estimate, and the whole ladder costs less than one DIC
    // subset.
    let mut fallback: Option<Vec<(Point2D, f32)>> = None;
    for radius in [2i64, 3, 4, 5, 6, 8, 10, 12, 16, 20] {
        let candidates = corner_candidates(image, threshold, radius);
        if candidates.is_empty() {
            continue;
        }
        let refined = refine_and_merge(image, candidates, min_contrast);
        if refined.len() == expected {
            return Ok(refined.into_iter().map(|(p, _)| p).collect());
        }
        // More corners than asked for is the normal case on a real photograph:
        // the background contributes edges, and so does the plate the board is
        // mounted on. Keeping only the strongest `expected` of them is what
        // turns a cluttered frame into a wrong set -- strength is not a lattice,
        // and the grid finder downstream is the only thing that can tell the
        // board's corners from the plate's. So the whole set is kept, capped so
        // that the lattice search stays bounded.
        if refined.len() > expected && fallback.is_none() {
            let mut sorted = refined;
            sorted.truncate(expected * CORNER_OVERSAMPLE);
            fallback = Some(sorted);
        }
    }
    fallback
        .map(|v| v.into_iter().map(|(p, _)| p).collect())
        .ok_or_else(|| {
            CorrError::Other(format!(
                "expected {expected} chessboard corners but found none; check the \
             target size, and that the board is in focus and fills enough of the \
             frame"
            ))
        })
}

/// Refine every candidate to sub-pixel accuracy, verify it is a saddle, and drop
/// the duplicates.
///
/// The order matters and is the whole point of this function.  The
/// alternating-diagonal test fires on a block of pixels around a corner, and the
/// *strongest* of them are the four pixels on the diagonals -- not the corner
/// pixel, which has the same contrast but loses every tie.  Suppressing by
/// strength before refining therefore keeps four points that are one step off
/// the corner and throws the corner away, which is what made the detector find
/// nothing on an axis-aligned board.  Refining first moves all five to the same
/// place, and *then* the duplicates collapse.
///
/// The returned strength is the saddle response, not the thresholded contrast
/// the candidate was found by: it is the one measure here that does not depend
/// on where the threshold happened to fall.
fn refine_and_merge(
    image: &Image2D,
    candidates: Vec<(usize, usize)>,
    min_contrast: f32,
) -> Vec<(Point2D, f32)> {
    let merge2 = CORNER_MERGE * CORNER_MERGE;
    let mut kept: Vec<(Point2D, f32)> = Vec::new();
    for (x, y) in candidates {
        let Some(p) = refine_corner(image, x, y, CORNER_WINDOW, min_contrast) else {
            continue;
        };
        let Some(response) = saddle_response(image, p, CORNER_WINDOW, min_contrast) else {
            continue;
        };
        let duplicate = kept
            .iter()
            .any(|(k, _)| (k.x - p.x) * (k.x - p.x) + (k.y - p.y) * (k.y - p.y) < merge2);
        if !duplicate {
            kept.push((p, response));
        }
    }
    // Strongest first, so the truncation in `find_chessboard_corners` keeps the
    // corners with the most evidence behind them when the image has clutter.
    kept.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    kept
}

/// The largest lattice a chessboard may be, in corners.
///
/// Generous -- no calibration board has sixty-four corners across -- and there
/// only to keep the cubic lattice search bounded on a frame full of clutter.
const MAX_CHESSBOARD: usize = 64;

/// How many times the expected corner count the lattice finder may be given.
///
/// The lattice search is cubic in the number of points, so the cap is what keeps
/// a cluttered frame from turning a cheap detection into an expensive one. Four
/// is enough for the board plus a plate edge and a second target.
const CORNER_OVERSAMPLE: usize = 4;

/// How far off a direction a vector may be and still count as along it.
const AXIS_TOLERANCE_DEGREES: f32 = 20.0;

/// The dot candidates in an image, before any lattice fitting.
///
/// For diagnosis, and for choosing a target spec: "how many dots, and how big a
/// grid do they sit on" is the question a folder of calibration images has to
/// answer before anyone can say whether the spec is right. Deliberately not a
/// `detect` result -- the whole point is to look before ordering.
pub fn dot_candidates(image: &Image2D, spec: &TargetSpec) -> Vec<Point2D> {
    dots_in(&flatten(image), spec.kind == TargetKind::CodedDotGrid)
        .into_iter()
        .map(|(p, _, _)| p)
        .collect()
}

/// The quality below which a detection is dropped.
///
/// The reference uses the score to rank and to match, not to reject, and that is
/// right for a marker search on a speckled specimen: a missing marker is worse
/// than an imprecise one. A calibration board is the other way round -- the
/// points are interchangeable and there are a hundred of them, so a bad one is
/// pure cost. Half is where a dot that lost its edge and a dot that never had one
/// separate.
const MIN_QUALITY: f32 = 0.5;

/// The dot centres in an image: point, marked, and the fitted outline.
///
/// One detector for the whole crate. `SimpleBlobDetector` used to be it, and it
/// is a *finder*: a union of thresholds, moments of a binary mask, and a centre
/// that moves with the threshold. A calibration target needs a measurement, and
/// [`crate::dots::detect`] is the reference's chain -- circularity, equivalent
/// radius, intensity-weighted centre, quality score.
pub fn dot_centres(image: &Image2D) -> Vec<(Point2D, bool, Option<[f32; 5]>)> {
    crate::dots::detect(image)
        .into_iter()
        .map(|d| {
            // `[a, b, angle, inner_a, inner_b]`, with the inner pair zeroed for
            // an unmarked dot: one array rather than a nested option, because the
            // only consumer is a JSON payload.
            let (ia, ib) = d.inner.unwrap_or((0.0, 0.0));
            (d.centre, d.marked, Some([d.a, d.b, d.angle, ia, ib]))
        })
        .collect()
}

/// The same, for the spec-driven path, which needs no shape.
fn dots_in(image: &Image2D, _coded: bool) -> Vec<(Point2D, bool, Option<[f32; 5]>)> {
    dot_centres(image)
}

/// Give every detected dot its board coordinates, using the marks as the datum.
///
/// This is the whole detector for a marked target, and it is deliberately not a
/// grid search. Three marked dots fix an affine map from the board's own
/// coordinates to the image; every detected dot is then pushed through the
/// inverse of that map and rounded to the nearest cell. A speck lands between
/// cells and is dropped, a view that shows only part of the board simply has
/// fewer cells, and nothing depends on growing a lattice outward from a seed.
///
/// The three marks are tried against every assignment of observations and every
/// ordering, and the winner is the one that explains the most dots. That is the
/// verification the grid finder was doing with confidence scores, but here it is
/// a count of dots that landed on a cell, which is a much harder number to fool.
fn assign_by_marks(
    points: &[Point2D],
    cores: &[bool],
    spec: &TargetSpec,
) -> Option<Vec<(usize, usize, usize)>> {
    let marked: Vec<usize> = (0..points.len()).filter(|i| cores[*i]).collect();
    if marked.len() < 3 || spec.marks.len() < 3 {
        return None;
    }
    let target: Vec<(f32, f32)> = spec
        .marks
        .iter()
        .map(|(r, c)| (*r as f32, *c as f32))
        .collect();

    // Every choice of three marked dots and every order of them.
    let mut best: Option<(usize, [f32; 6])> = None;
    for i in 0..marked.len() {
        for j in (i + 1)..marked.len() {
            for k in (j + 1)..marked.len() {
                let trio = [marked[i], marked[j], marked[k]];
                for order in [
                    [0, 1, 2],
                    [0, 2, 1],
                    [1, 0, 2],
                    [1, 2, 0],
                    [2, 0, 1],
                    [2, 1, 0],
                ] {
                    let src = [target[0], target[1], target[2]];
                    let dst = [
                        points[trio[order[0]]],
                        points[trio[order[1]]],
                        points[trio[order[2]]],
                    ];
                    let Some(affine) = affine_from_three(&src, &dst) else {
                        continue;
                    };
                    let count = points
                        .iter()
                        .filter(|p| board_cell(**p, &affine, spec.rows, spec.cols).is_some())
                        .count();
                    if best.as_ref().map_or(true, |(b, _)| count > *b) {
                        best = Some((count, affine));
                    }
                }
            }
        }
    }

    let (count, affine) = best?;
    if std::env::var("HICORR_GRID_DEBUG").is_ok() {
        eprintln!("  assign_by_marks: best {count} dots on cells, affine {affine:?}, MIN_POINTS {MIN_POINTS}");
    }
    if count < MIN_POINTS {
        return None;
    }

    // One dot per cell, keeping the one closest to its cell's centre. Two
    // detections of one dot, or a speck that happens to fall inside a cell, are
    // both ordinary; refusing the whole view over one of them is not.
    let mut by_slot: Vec<Option<(f32, usize)>> = vec![None; spec.rows * spec.cols];
    for (index, point) in points.iter().enumerate() {
        if let Some((row, col, residual)) = board_cell(*point, &affine, spec.rows, spec.cols) {
            let slot = row * spec.cols + col;
            if by_slot[slot].map_or(true, |(r, _)| residual < r) {
                by_slot[slot] = Some((residual, index));
            }
        }
    }

    // The affine from three marks cannot represent perspective, and the board
    // is photographed from every angle: seen obliquely the affine drifts by up
    // to the acceptance gate itself, and dots land on their neighbours -- the
    // correspondences are then consistently wrong by one cell, which no amount
    // of averaging in the solve can undo. The marks only have to *seed* the
    // assignment; from there the correspondences define the map, and a
    // homography fitted to them carries the perspective exactly. Fit on the
    // current assignment, re-assign through it, stop when nothing moves.
    for _ in 0..4 {
        let pairs: Vec<((i32, i32), Point2D)> = by_slot
            .iter()
            .enumerate()
            .filter_map(|(slot, cell)| {
                cell.map(|(_, index)| {
                    (
                        ((slot / spec.cols) as i32, (slot % spec.cols) as i32),
                        points[index],
                    )
                })
            })
            .collect();
        let Some(map) = crate::board::Homography::fit(&pairs) else {
            break;
        };
        let mut next: Vec<Option<(f32, usize)>> = vec![None; spec.rows * spec.cols];
        for (index, point) in points.iter().enumerate() {
            let (r, c) = map.apply(*point);
            let (rr, cc) = (r.round(), c.round());
            // The same gate `board_cell` applies: a third of a cell.
            let residual = (r - rr).abs().max((c - cc).abs());
            if residual > 0.35 || !rr.is_finite() || !cc.is_finite() {
                continue;
            }
            if rr < 0.0 || cc < 0.0 || rr as usize >= spec.rows || cc as usize >= spec.cols {
                continue;
            }
            let slot = rr as usize * spec.cols + cc as usize;
            if next[slot].map_or(true, |(d, _)| residual < d) {
                next[slot] = Some((residual, index));
            }
        }
        let moved = next
            .iter()
            .zip(by_slot.iter())
            .any(|(a, b)| match (a, b) {
                (Some((_, ai)), Some((_, bi))) => ai != bi,
                (Some(_), None) | (None, Some(_)) => true,
                (None, None) => false,
            });
        if !moved {
            break;
        }
        by_slot = next;
    }

    let mut out: Vec<(usize, usize, usize)> = by_slot
        .iter()
        .enumerate()
        .filter_map(|(slot, cell)| {
            cell.map(|(_, index)| (slot / spec.cols, slot % spec.cols, index))
        })
        .collect();
    if out.len() < MIN_POINTS {
        return None;
    }
    out.sort_by_key(|(r, c, _)| (*r, *c));
    Some(out)
}

/// The affine map that takes three board points onto three image points.
///
/// `[x y] = [[a b] [c d]] [r c] + [e f]`, as `[a b c d e f]`.
fn affine_from_three(src: &[(f32, f32)], dst: &[Point2D]) -> Option<[f32; 6]> {
    // Solve for (a, b, e) from  r*a + c*b + e = x  over the three points.
    let mut m = [[0.0f64; 4]; 3];
    for i in 0..3 {
        m[i] = [src[i].0 as f64, src[i].1 as f64, 1.0, 0.0];
        m[i][3] = dst[i].x as f64;
    }
    let (a, b, e) = solve3(m)?;
    for i in 0..3 {
        m[i] = [src[i].0 as f64, src[i].1 as f64, 1.0, 0.0];
        m[i][3] = dst[i].y as f64;
    }
    let (c, d, f) = solve3(m)?;

    let det = a * d - b * c;
    if det.abs() < 1e-9 {
        return None;
    }
    Some([a as f32, b as f32, c as f32, d as f32, e as f32, f as f32])
}

/// Gaussian elimination on a 3x4 augmented matrix.
fn solve3(mut m: [[f64; 4]; 3]) -> Option<(f64, f64, f64)> {
    for col in 0..3 {
        let mut pivot = col;
        for row in (col + 1)..3 {
            if m[row][col].abs() > m[pivot][col].abs() {
                pivot = row;
            }
        }
        if m[pivot][col].abs() < 1e-12 {
            return None;
        }
        m.swap(col, pivot);
        let scale = m[col][col];
        for k in col..4 {
            m[col][k] /= scale;
        }
        for row in 0..3 {
            if row == col {
                continue;
            }
            let factor = m[row][col];
            for k in col..4 {
                m[row][k] -= factor * m[col][k];
            }
        }
    }
    Some((m[0][3], m[1][3], m[2][3]))
}

/// Which board cell an image point falls in, or `None` when it is off the board
/// or more than a third of a cell from the cell's centre.
fn board_cell(
    point: Point2D,
    affine: &[f32; 6],
    rows: usize,
    cols: usize,
) -> Option<(usize, usize, f32)> {
    let (a, b, c, d, e, f) = (
        affine[0], affine[1], affine[2], affine[3], affine[4], affine[5],
    );
    let det = a * d - b * c;
    if det.abs() < 1e-9 {
        return None;
    }
    let (px, py) = (point.x - e, point.y - f);
    let r = (d * px - b * py) / det;
    let col = (a * py - c * px) / det;
    let (rr, cc) = (r.round(), col.round());
    // A third of a cell: a dot is a small fraction of a cell, and debris is
    // uniformly distributed, so this keeps dots and drops specks.
    let residual = (r - rr).abs().max((col - cc).abs());
    if residual > 0.35 {
        return None;
    }
    if rr < 0.0 || cc < 0.0 || rr as usize >= rows || cc as usize >= cols {
        return None;
    }
    Some((rr as usize, cc as usize, residual))
}

/// Where the observed marks put this view on the board.
///
/// The marked dots are at known lattice positions, so observing them fixes the
/// grid's origin: the offset `(dr, dc)` that carries every observed mark onto a
/// known one. The offset has to be *unique* -- with one mark seen, three offsets
/// fit and a wrongly placed view is worse than a dropped one -- so an ambiguous
/// view is refused rather than guessed.
fn anchor_marks(
    cells: &[(usize, usize, usize)],
    cores: &[bool],
    spec: &TargetSpec,
) -> Result<(isize, isize)> {
    let observed: Vec<(isize, isize)> = cells
        .iter()
        .filter(|(_, _, index)| cores.get(*index).copied().unwrap_or(false))
        .map(|(r, c, _)| (*r as isize, *c as isize))
        .collect();
    if observed.is_empty() {
        return Err(CorrError::Other(
            "no marked dot in this view, so it cannot be placed on the board".into(),
        ));
    }
    let known: Vec<(isize, isize)> = spec
        .marks
        .iter()
        .map(|&(r, c)| (r as isize, c as isize))
        .collect();

    let mut best_score = isize::MIN;
    let mut best: Vec<(isize, isize)> = Vec::new();
    let span_r = spec.rows as isize;
    let span_c = spec.cols as isize;
    for dr in -span_r..=span_r {
        for dc in -span_c..=span_c {
            let mut score = 0isize;
            for &(r, c) in &observed {
                if known.contains(&(r + dr, c + dc)) {
                    score += 1;
                } else {
                    // A mark that lands where the board has none is evidence
                    // against this offset, and stronger evidence than a match is
                    // for it: there are only a handful of marks.
                    score -= 3;
                }
            }
            if score > best_score {
                best_score = score;
                best.clear();
                best.push((dr, dc));
            } else if score == best_score {
                best.push((dr, dc));
            }
        }
    }

    if best.len() != 1 {
        return Err(CorrError::Other(format!(
            "{} marks seen, and they fit {} places on the board equally well",
            observed.len(),
            best.len()
        )));
    }
    Ok(best[0])
}

/// Every dot the blob detector finds, with no count requirement.
///
/// Two passes, because the merge radius is a fraction of the dot diameter and the
/// diameter is not known before something has been found: the first pass
/// over-segments and gives the diameter, the second merges with a radius derived
/// from it.
/// The median nearest-neighbour distance: the lattice step, before there is a
/// lattice.
fn median_nearest(points: &[Point2D]) -> f32 {
    let mut nearest: Vec<f32> = Vec::with_capacity(points.len());
    for i in 0..points.len() {
        let mut best = f32::INFINITY;
        for j in 0..points.len() {
            if i == j {
                continue;
            }
            let d =
                ((points[j].x - points[i].x).powi(2) + (points[j].y - points[i].y).powi(2)).sqrt();
            best = best.min(d);
        }
        if best.is_finite() {
            nearest.push(best);
        }
    }
    nearest.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    nearest.get(nearest.len() / 2).copied().unwrap_or(30.0)
}

/// Why a grid could or could not be grown. For diagnosis.
///
/// A detector that answers "no grid" without saying which step refused costs a
/// round trip per hypothesis.
pub fn lattice_diagnosis(points: &[Point2D]) -> String {
    let step = median_nearest(points);
    let grown = crate::circlesgrid::find_circles_grid(
        points,
        32,
        32,
        &crate::circlesgrid::CirclesGridFinderParameters::for_step(step),
    );
    match grown {
        Some(grid) => {
            let (rows, cols) = grid.dims();
            format!(
                "{} points, step {step:.1}, grid {rows} x {cols}",
                points.len()
            )
        }
        None => format!("{} points, step {step:.1}, no grid", points.len()),
    }
}

/// How many cells the detected points span, from the points alone.
pub fn lattice_extent(points: &[Point2D]) -> Option<(usize, usize)> {
    let step = median_nearest(points);
    crate::circlesgrid::find_circles_grid(
        points,
        32,
        32,
        &crate::circlesgrid::CirclesGridFinderParameters::for_step(step),
    )
    .map(|grid| grid.dims())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calib_file::CalibrationDocument;
    use crate::calibration::{CameraExtrinsics, CameraIntrinsics};
    use crate::solve::{homography, project, solve};

    /// How many samples per axis when anti-aliasing a synthetic target.
    ///
    /// A rendered edge can only be as sharp as this makes it: coverage is
    /// quantised to `1 / SUPERSAMPLE` of a pixel, so the apparent position of a
    /// step is quantised too, and that sets a floor under every corner error the
    /// tests below can measure.  Measured on the fractional-origin board, the
    /// worst corner error falls from 0.0675 px at 6 to 0.0158 px at 24 -- the
    /// detector is better than both, and the fixture is what the bar has to
    /// clear.  Twenty-four costs about 2 s across the module; below about 12 the
    /// fixture, not the detector, is what the thresholds are testing.
    const SUPERSAMPLE: usize = 24;

    /// The continuous coordinate a sample falls on, given a pixel index and a
    /// sub-pixel step.
    ///
    /// The crate's convention is that pixel index `i` has its **centre** at
    /// coordinate `i`, so a pixel spans `[i - 0.5, i + 0.5)`.  Sampling at
    /// `i + (sx + 0.5) * step` instead spans `[i, i + 1)`, which puts every
    /// rendered feature half a pixel away from the coordinate the detector
    /// reports it at -- a constant offset that looks exactly like a detector
    /// bias, and would have been "fixed" by subtracting 0.5 from real output.
    fn sample_at(index: usize, sub: usize, step: f32) -> f32 {
        index as f32 - 0.5 + (sub as f32 + 0.5) * step
    }

    /// Render an anti-aliased chessboard and return the true inner corners.
    ///
    /// `origin` is where the board's top-left square corner lands, in pixels, and
    /// `angle` rotates the board about that point.
    fn render_chessboard(
        squares_rows: usize,
        squares_cols: usize,
        square_px: f32,
        origin: (f32, f32),
        angle: f32,
        width: usize,
        height: usize,
    ) -> (Image2D, Vec<Point2D>) {
        let (sin, cos) = angle.sin_cos();
        let to_local = |px: f32, py: f32| -> (f32, f32) {
            let dx = px - origin.0;
            let dy = py - origin.1;
            // Rotate by -angle, then scale to squares.
            (
                (dx * cos + dy * sin) / square_px,
                (-dx * sin + dy * cos) / square_px,
            )
        };
        let dark = |px: f32, py: f32| -> bool {
            let (lx, ly) = to_local(px, py);
            if lx < 0.0 || ly < 0.0 || lx >= squares_cols as f32 || ly >= squares_rows as f32 {
                return false;
            }
            ((lx.floor() as i64 + ly.floor() as i64) & 1) == 0
        };

        let mut data = vec![0.0f32; width * height];
        let step = 1.0 / SUPERSAMPLE as f32;
        for y in 0..height {
            for x in 0..width {
                let mut acc = 0.0f32;
                for sy in 0..SUPERSAMPLE {
                    for sx in 0..SUPERSAMPLE {
                        let px = sample_at(x, sx, step);
                        let py = sample_at(y, sy, step);
                        if !dark(px, py) {
                            acc += 1.0;
                        }
                    }
                }
                data[y * width + x] = acc / (SUPERSAMPLE * SUPERSAMPLE) as f32;
            }
        }

        let mut truth = Vec::new();
        for r in 1..squares_rows {
            for c in 1..squares_cols {
                let lx = c as f32 * square_px;
                let ly = r as f32 * square_px;
                truth.push(Point2D::new(
                    origin.0 + lx * cos - ly * sin,
                    origin.1 + lx * sin + ly * cos,
                ));
            }
        }
        (Image2D::from_vec(width, height, data).unwrap(), truth)
    }

    /// Render an anti-aliased dot grid and return the true dot centres.
    fn render_dots(
        rows: usize,
        cols: usize,
        spacing_px: f32,
        radius_px: f32,
        origin: (f32, f32),
        width: usize,
        height: usize,
    ) -> (Image2D, Vec<Point2D>) {
        let mut data = vec![0.0f32; width * height];
        let step = 1.0 / SUPERSAMPLE as f32;
        for y in 0..height {
            for x in 0..width {
                let mut acc = 0.0f32;
                for sy in 0..SUPERSAMPLE {
                    for sx in 0..SUPERSAMPLE {
                        let px = sample_at(x, sx, step);
                        let py = sample_at(y, sy, step);
                        let mut on_dot = false;
                        for r in 0..rows {
                            for c in 0..cols {
                                let cx = origin.0 + c as f32 * spacing_px;
                                let cy = origin.1 + r as f32 * spacing_px;
                                let dx = px - cx;
                                let dy = py - cy;
                                if dx * dx + dy * dy <= radius_px * radius_px {
                                    on_dot = true;
                                }
                            }
                        }
                        // Dark dots on a light background.
                        if !on_dot {
                            acc += 1.0;
                        }
                    }
                }
                data[y * width + x] = acc / (SUPERSAMPLE * SUPERSAMPLE) as f32;
            }
        }
        let mut truth = Vec::new();
        for r in 0..rows {
            for c in 0..cols {
                truth.push(Point2D::new(
                    origin.0 + c as f32 * spacing_px,
                    origin.1 + r as f32 * spacing_px,
                ));
            }
        }
        (Image2D::from_vec(width, height, data).unwrap(), truth)
    }

    fn worst_error(found: &[Point2D], truth: &[Point2D]) -> f32 {
        assert_eq!(found.len(), truth.len(), "count mismatch");
        found
            .iter()
            .zip(truth)
            .map(|(f, t)| ((f.x - t.x).powi(2) + (f.y - t.y).powi(2)).sqrt())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn a_board_is_described_by_its_squares_but_measured_by_its_corners() {
        let spec = TargetSpec::chessboard(9, 6, 30.0).unwrap();
        assert_eq!(spec.rows, 8);
        assert_eq!(spec.cols, 5);
        assert_eq!(spec.feature_count(), 40);
    }

    #[test]
    fn a_one_square_board_is_not_a_target() {
        assert!(TargetSpec::chessboard(1, 6, 30.0).is_err());
    }

    #[test]
    fn a_target_needs_a_positive_spacing() {
        assert!(TargetSpec::dot_grid(4, 5, 0.0).is_err());
        assert!(TargetSpec::dot_grid(4, 5, -1.0).is_err());
        assert!(TargetSpec::dot_grid(0, 5, 10.0).is_err());
    }

    #[test]
    fn the_object_points_are_centred_and_in_row_major_order() {
        let spec = TargetSpec::chessboard(4, 5, 20.0).unwrap();
        let object = spec.object_points();
        assert_eq!(object.len(), 3 * 4);
        let sx: f32 = object.iter().map(|p| p.x).sum();
        let sy: f32 = object.iter().map(|p| p.y).sum();
        assert!(
            sx.abs() < 1e-3 && sy.abs() < 1e-3,
            "not centred on the origin"
        );
        // Row-major over `cols` = 4: the first four points share a row, and the
        // fifth starts the next one.  Checking `object[2].y > object[1].y` would
        // be testing for column-major order instead -- which is what this test
        // said before it was run, and `planar_grid` never did.
        assert!((object[0].y - object[1].y).abs() < 1e-4);
        assert!(object[1].x > object[0].x, "columns do not run to the right");
        assert!(object[4].y > object[0].y, "rows do not run downwards");
    }

    #[test]
    fn a_chessboard_is_found_at_its_corners() {
        let (image, truth) = render_chessboard(6, 8, 24.0, (30.0, 25.0), 0.0, 320, 260);
        let spec = TargetSpec::chessboard(6, 8, 30.0).unwrap();
        assert_eq!(spec.feature_count(), truth.len());
        let found = detect(&image, &spec).unwrap();
        let error = worst_error(found.image(), &truth);
        // The bar sits just above what this fixture produces, and the fixture is
        // the limit: a corner that lands exactly on a pixel centre is found
        // exactly (this case reads under 0.001 px), while a fractional one is
        // bounded by the renderer's coverage quantisation.  Measured at
        // `SUPERSAMPLE = 24`: 0.0158 px here, 0.046 px on the perspective
        // fixture.  The same fixture read 0.21 px through a quadratic intensity
        // fit, so the bar is set where it catches that class of regression.
        assert!(error < 0.03, "worst corner error {error} px");
    }

    #[test]
    fn the_corner_order_matches_the_object_order() {
        let (image, truth) = render_chessboard(6, 8, 24.0, (30.0, 25.0), 0.0, 320, 260);
        let spec = TargetSpec::chessboard(6, 8, 30.0).unwrap();
        let found = detect(&image, &spec).unwrap();
        // `truth` is already row-major from the board's top-left, and so is the
        // detector's output, so the two must correspond one for one -- not merely
        // contain the same points.
        for (i, (f, t)) in found.image().iter().zip(&truth).enumerate() {
            assert!(
                (f.x - t.x).abs() < 0.3 && (f.y - t.y).abs() < 0.3,
                "point {i}: found ({}, {}) for truth ({}, {})",
                f.x,
                f.y,
                t.x,
                t.y
            );
        }
    }

    #[test]
    fn corner_detection_is_sub_pixel_on_a_fractional_origin() {
        // An integer origin would be found exactly by a method that only ever
        // returns whole pixels, so the offset is deliberately fractional.
        let (image, truth) = render_chessboard(6, 8, 24.0, (30.37, 25.61), 0.0, 320, 260);
        let spec = TargetSpec::chessboard(6, 8, 30.0).unwrap();
        let found = detect(&image, &spec).unwrap();
        let error = worst_error(found.image(), &truth);
        // 0.0158 px measured; see `a_chessboard_is_found_at_its_corners` for why
        // the bar is here.
        assert!(error < 0.03, "worst corner error {error} px");
        // And the answer must not be a whole number, or nothing was refined.
        let fractional = found
            .image()
            .iter()
            .any(|p| (p.x - p.x.round()).abs() > 0.05);
        assert!(fractional, "every detected corner sits on a pixel centre");
    }

    #[test]
    fn a_dot_grid_is_found_at_its_centres() {
        let (image, truth) = render_dots(5, 6, 26.0, 6.0, (40.0, 35.0), 300, 240);
        let spec = TargetSpec::dot_grid(5, 6, 30.0).unwrap();
        let found = detect(&image, &spec).unwrap();
        let error = worst_error(found.image(), &truth);
        assert!(error < 0.01, "worst dot error {error} px");
    }

    #[test]
    fn the_ordering_survives_an_in_plane_rotation() {
        // Rotation is what breaks a thresholded corner test: the board's outer
        // boundary is no longer axis-aligned, and thresholding a tilted edge
        // leaves a staircase whose inside corners look exactly like chessboard
        // corners.  Before the saddle check was moved onto the unthresholded
        // image this fixture returned 85 points for a 35-corner board.
        let (image, truth) = render_chessboard(6, 8, 24.0, (60.0, 55.0), 0.20, 340, 300);
        let spec = TargetSpec::chessboard(6, 8, 30.0).unwrap();
        let found = detect(&image, &spec).unwrap();
        assert_eq!(found.len(), 35);
        // The detector orders from the top-left of the *image*, and so does
        // `truth` for a rotation small enough not to move a different corner
        // there.  Measured 0.0161 px.
        let error = worst_error(found.image(), &truth);
        assert!(error < 0.03, "worst corner error {error} px");
    }

    #[test]
    fn an_empty_image_yields_no_corners_rather_than_inventing_them() {
        let image = Image2D::from_vec(64, 64, vec![0.5; 64 * 64]).unwrap();
        let spec = TargetSpec::chessboard(6, 8, 30.0).unwrap();
        assert!(detect(&image, &spec).is_err());
    }

    #[test]
    fn asking_for_the_wrong_target_size_is_refused() {
        let (image, _) = render_chessboard(6, 8, 24.0, (30.0, 25.0), 0.0, 320, 260);
        // The image holds 5 x 7 corners; asking for 4 x 4 must not silently
        // return a subset of them.
        let spec = TargetSpec::chessboard(5, 5, 30.0).unwrap();
        assert!(detect(&image, &spec).is_err());
    }

    #[test]
    fn a_dot_grid_can_be_light_on_dark() {
        // The same target photographed the other way up: invert the image and
        // the detector must still find it, because the polarity of a real board
        // is a choice of printing, not a property of the geometry.
        let (image, truth) = render_dots(4, 5, 26.0, 6.0, (40.0, 35.0), 220, 200);
        let mut inverted = image.clone();
        inverted.map_in_place(|v| 1.0 - v);
        let spec = TargetSpec::dot_grid(4, 5, 30.0).unwrap();
        let found = detect(&inverted, &spec).unwrap();
        assert!(worst_error(found.image(), &truth) < 0.01);
    }

    /// Render a board the way a *camera* would see it: a true perspective view.
    ///
    /// The axis-aligned renderer above is enough to measure the detector, but it
    /// cannot test the pipeline end to end.  A board drawn axis-aligned is a view
    /// of a camera with no tilt, so solving over such images recovers *that*
    /// camera -- a solve that "passes" would be proving nothing about the pose it
    /// was handed.
    ///
    /// Here the plane-to-image map is the camera's own homography, built from
    /// four projected board corners, and each pixel is rendered by mapping it
    /// *back* through the inverse.  The image is therefore genuinely what the
    /// given pose produces.
    fn render_chessboard_projected(
        squares_rows: usize,
        squares_cols: usize,
        spacing: f32,
        intrinsics: &CameraIntrinsics,
        extrinsics: &CameraExtrinsics,
        width: usize,
        height: usize,
    ) -> (Image2D, Vec<Point2D>) {
        let hw = squares_cols as f32 * spacing * 0.5;
        let hh = squares_rows as f32 * spacing * 0.5;
        let object: Vec<Point3D> = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]
            .iter()
            .map(|&(x, y)| Point3D::new(x, y, 0.0))
            .collect();
        let image: Vec<Point2D> = object
            .iter()
            .map(|o| project(intrinsics, extrinsics, *o))
            .collect();
        let h = homography(&View::new(object, image).unwrap()).unwrap();
        let h_inv = hicorr_core::linalg::mat3_inverse(&h).unwrap();

        let is_dark = |px: f32, py: f32| -> bool {
            let w = h_inv[6] * px + h_inv[7] * py + h_inv[8];
            if w.abs() < 1e-12 {
                return false;
            }
            let x = (h_inv[0] * px + h_inv[1] * py + h_inv[2]) / w;
            let y = (h_inv[3] * px + h_inv[4] * py + h_inv[5]) / w;
            let i = (x / spacing + squares_cols as f32 * 0.5).floor();
            let j = (y / spacing + squares_rows as f32 * 0.5).floor();
            if i < 0.0 || j < 0.0 || i >= squares_cols as f32 || j >= squares_rows as f32 {
                return false;
            }
            (((i + j) as i64) & 1) == 0
        };

        let mut data = vec![0.0f32; width * height];
        let step = 1.0 / SUPERSAMPLE as f32;
        for y in 0..height {
            for x in 0..width {
                let mut acc = 0.0f32;
                for sy in 0..SUPERSAMPLE {
                    for sx in 0..SUPERSAMPLE {
                        let px = sample_at(x, sx, step);
                        let py = sample_at(y, sy, step);
                        if !is_dark(px, py) {
                            acc += 1.0;
                        }
                    }
                }
                data[y * width + x] = acc / (SUPERSAMPLE * SUPERSAMPLE) as f32;
            }
        }

        // Truth in the same order `planar_grid` uses: row-major and centred.
        let (rows_f, cols_f) = (squares_rows - 1, squares_cols - 1);
        let mut truth = Vec::with_capacity(rows_f * cols_f);
        for r in 0..rows_f {
            for c in 0..cols_f {
                let x = (c as f32 - (cols_f as f32 - 1.0) * 0.5) * spacing;
                let y = (r as f32 - (rows_f as f32 - 1.0) * 0.5) * spacing;
                truth.push(project(intrinsics, extrinsics, Point3D::new(x, y, 0.0)));
            }
        }
        (Image2D::from_vec(width, height, data).unwrap(), truth)
    }

    /// The point of the whole module: images in, a calibration out.
    #[test]
    fn detected_views_solve_into_a_camera() {
        let spec = TargetSpec::chessboard(6, 8, 30.0).unwrap();
        let truth = CameraIntrinsics {
            fx: 1400.0,
            fy: 1400.0,
            fs: 0.0,
            cx: 190.0,
            cy: 150.0,
            ..CameraIntrinsics::new()
        };
        // Tilts about both axes, at a distance that keeps the whole board inside
        // a 380 x 300 frame at this focal length.
        let poses = [
            (-0.25f32, 0.20f32, 0.10f32, -15.0f32, -10.0f32, 1700.0f32),
            (0.22, -0.24, -0.08, 12.0, 14.0, 1750.0),
            (-0.18, -0.26, 0.30, -8.0, 18.0, 1650.0),
            (0.28, 0.16, -0.22, 16.0, -12.0, 1800.0),
        ];

        let mut views = Vec::new();
        for &(rx, ry, rz, tx, ty, tz) in &poses {
            let extrinsics = CameraExtrinsics {
                rx,
                ry,
                rz,
                tx,
                ty,
                tz,
            };
            let (image, rendered) =
                render_chessboard_projected(6, 8, 30.0, &truth, &extrinsics, 380, 300);
            let detected = detect(&image, &spec).unwrap();
            assert_eq!(detected.len(), spec.feature_count());
            let error = worst_error(detected.image(), &rendered);
            // 0.073 px worst over the four poses.  The same fixture read 0.26 px
            // through a quadratic intensity fit, which is what "the corner
            // refinement is the accuracy limit" looks like.  A perspective view
            // reads worse than the axis-aligned one because the board's edges are
            // no longer parallel to the sampling grid, so the renderer's coverage
            // quantisation lands on the corner differently.
            assert!(error < 0.1, "worst corner error {error} px");
            views.push(detected.into_view().unwrap());
        }

        let solution = solve(&views).unwrap();
        // A perfect pinhole renderer with no noise and no distortion, so what is
        // left is the detector's own error.
        assert!(
            solution.report.rms < 0.1,
            "rms {} px over detected corners",
            solution.report.rms
        );
        assert!(
            (solution.intrinsics.fx - 1400.0).abs() / 1400.0 < 0.01,
            "fx {} against 1400",
            solution.intrinsics.fx
        );
        assert!(
            (solution.intrinsics.cx - 190.0).abs() < 5.0,
            "cx {} against 190",
            solution.intrinsics.cx
        );
    }

    /// P1 end to end: render a board, find it, solve the camera, write the
    /// result where the next run can pick it up, and read it back.
    ///
    /// The three stages have their own tests; what this one adds is that they
    /// agree about the *answer*.  Each of them could be right in isolation and
    /// still hand the next stage something it cannot use -- a detector whose
    /// point order is column-major solves fine and files a camera under a
    /// transposed target, and a writer that loses the distortion order produces
    /// a camera that passes every check and is wrong at the edges.
    #[test]
    fn the_whole_chain_survives_a_calibration_file() {
        let spec = TargetSpec::chessboard(6, 8, 30.0).unwrap();
        let intrinsics = CameraIntrinsics {
            fx: 1400.0,
            fy: 1400.0,
            fs: 0.0,
            cx: 190.0,
            cy: 150.0,
            ..CameraIntrinsics::new()
        };
        let poses = [
            (-0.25f32, 0.20f32, 0.10f32, -15.0f32, -10.0f32, 1700.0f32),
            (0.22, -0.24, -0.08, 12.0, 14.0, 1750.0),
            (-0.18, -0.26, 0.30, -8.0, 18.0, 1650.0),
            (0.28, 0.16, -0.22, 16.0, -12.0, 1800.0),
        ];

        let mut views = Vec::new();
        for &(rx, ry, rz, tx, ty, tz) in &poses {
            let extrinsics = CameraExtrinsics {
                rx,
                ry,
                rz,
                tx,
                ty,
                tz,
            };
            let (image, _) =
                render_chessboard_projected(6, 8, 30.0, &intrinsics, &extrinsics, 380, 300);
            let detected = detect(&image, &spec).unwrap();
            views.push(detected.into_view().unwrap());
        }
        let solution = solve(&views).unwrap();

        let document = CalibrationDocument::from_solution(&solution, (380, 300));
        let text = document.to_opencv().unwrap();
        let reloaded = CalibrationDocument::from_opencv(&text).unwrap();

        assert_eq!(reloaded.image_size, (380, 300));
        assert_eq!(reloaded.first.intrinsics, solution.intrinsics);
        assert_eq!(reloaded.quality.as_ref().unwrap().rms, solution.report.rms);
        // And the camera the file describes is the camera that was solved: the
        // whole of `Calibration::new`'s validation runs on the way out.
        let camera = reloaded.first_calibration().unwrap();
        assert_eq!(camera.intrinsics, solution.intrinsics);
        assert!(
            (camera.intrinsics.fx - 1400.0).abs() / 1400.0 < 0.01,
            "fx {} against 1400",
            camera.intrinsics.fx
        );
    }
}
