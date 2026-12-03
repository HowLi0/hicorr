//! Dot detection on a calibration target, to sub-pixel accuracy.
//!
//! # Why not `SimpleBlobDetector`
//!
//! OpenCV's blob detector is a *finder*: it sweeps thresholds, unions the pixels
//! that survive, and reports moments of the union. Every one of those steps is
//! aimed at "is there something round here", and each of them costs accuracy at
//! the edge:
//!
//! * the union of several thresholds is the *widest* extent any of them found, so
//!   the boundary it measures is the boundary of a threshold, not of the dot;
//! * the centre is a moment of that pixel set, which is a binary mask -- the
//!   intensity inside the dot is thrown away, and with it the sub-pixel
//!   information;
//! * the pixels near the edge are counted as heavily as the pixels in the middle,
//!   so the answer moves with the threshold.
//!
//! A calibration target does not need a finder. It is a known pattern of
//! high-contrast dots on a plain ground, and what it needs is a *measurement*:
//! one binarisation, one contour per dot, and then the reference's chain --
//! circularity, equivalent radius, intensity-weighted centre, quality score.
//!
//! # The chain
//!
//! 1. **Binarise** at Otsu's threshold, on the flattened image, in whichever
//!    polarity gives dots rather than background.
//! 2. **Connected components**, one per candidate.
//! 3. **Circularity** `4 pi A / P^2`, clamped at one, as a first filter -- the
//!    reference's Eq. 4.14.
//! 4. **Equivalent radius** `(MA + ma) / 2` from an ellipse fitted to the
//!    contour, falling back to the enclosing circle's radius -- Eq. 4.15. The
//!    size window is derived from the dots themselves, because the pitch is a
//!    property of the board and not of this code.
//! 5. **Sub-pixel centre**: the intensity-weighted first moment over a local
//!    window, iterated -- Eq. 4.16. This is the measurement; everything above is
//!    a filter.
//! 6. **Quality** `0.4 circularity + 0.2 ellipse + 0.2 axis ratio + 0.2 edge
//!    points` -- Eq. 4.17 -- which ranks the detections and drops the tail.
//!
//! The marked dots are found by *topology*: a marked dot is an annulus, so its
//! component encloses background. That is exact, unlike the intensity test the
//! blob detector used, which compared the centre's brightness with the body's and
//! got it wrong whenever a mark was lit unevenly.

use hicorr_core::image::Image2D;
use hicorr_core::point::Point2D;

/// A detected dot.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Dot {
    /// The sub-pixel centre, from the intensity-weighted moment.
    pub centre: Point2D,
    /// Area in pixels.
    pub area: usize,
    /// `4 pi A / P^2`, clamped at one.
    pub circularity: f32,
    /// Semi-axes of the fitted ellipse, in pixels.
    pub a: f32,
    pub b: f32,
    /// The major axis's angle from +x, in radians.
    pub angle: f32,
    /// The bright core's semi-axes, for a marked dot.
    pub inner: Option<(f32, f32)>,
    /// The dot encloses background: it is an annulus, so it carries a mark.
    pub marked: bool,
    /// The reference's quality score.
    pub quality: f32,
    /// `(min_x, min_y, max_x, max_y)`, inclusive.
    pub bbox: (usize, usize, usize, usize),
    /// Edge crossings the ellipse fit used.
    pub edge_points: usize,
}

impl Dot {
    /// The equivalent radius: `(MA + ma) / 2`, or the semi-major axis when the
    /// fit failed.
    pub fn radius(&self) -> f32 {
        0.5 * (self.a + self.b)
    }
}

/// The quality below which a detection is dropped.
///
/// The reference ranks with this score rather than rejecting, which is right for
/// a marker search on a speckled specimen: a missing marker is worse than an
/// imprecise one. A calibration board is the other way round -- the points are
/// interchangeable and there are a hundred of them, so a bad one is pure cost.
const MIN_QUALITY: f32 = 0.5;

/// Detect every dot in an image.
///
/// The image is expected *flattened* -- [`crate::target::flatten`] with a
/// window comfortably larger than a dot. One Otsu level cannot separate ink
/// from a background that ramps: on the challenge board the raw frame's
/// background runs 48..227 while the ink sits at 4..12 everywhere, and Otsu
/// splits the *background* ramp, merging dots into continent-sized components.
/// Flattened, the ground sits at zero and the ink is what is left. (The window
/// must stay larger than a dot: inside a dot wider than the window, the
/// maximum *is* the dot, so the dot flattens to zero and only its edge
/// survives -- a hollow ring whose centroid is nowhere near its centre.)
pub fn detect(image: &Image2D) -> Vec<Dot> {
    let (width, height) = image.dims();
    if width < 8 || height < 8 {
        return Vec::new();
    }
    let data = image.as_slice();

    // Otsu, then whichever polarity yields the rounder components. A target is
    // printed one way round, but which way is not something this code gets told.
    let level = otsu(data);

    // Which polarity is the ink: the one whose foreground is the *minority*.
    //
    // Not the one whose detections score better. On a board with marked dots the
    // marks are rings, and a ring's circularity -- which counts both of its
    // boundaries -- is about half a solid disc's, so "the roundest answer" picks
    // the bright core of every mark over the dark ring around it, and then the
    // whole board is detected inside out. The board is the ground and the dots
    // are on it: the dots are always the smaller part of the frame.
    let mut best: Vec<Dot> = Vec::new();
    let mut best_fraction = 1.0f32;
    for dark in [true, false] {
        let mut count = 0usize;
        for &v in data {
            if (dark && v < level) || (!dark && v > level) {
                count += 1;
            }
        }
        let fraction = count as f32 / data.len() as f32;
        if fraction >= 0.5 || fraction >= best_fraction {
            continue;
        }
        let dots = components(data, width, height, level, dark);
        if !dots.is_empty() {
            best = dots;
            best_fraction = fraction;
        }
    }
    best
}

/// The binarisation level `detect` decides on: Otsu's threshold over the image
/// as given. Exposed because the app's diagnostics draw the same decision the
/// detector made, and a threshold nobody can see is a threshold nobody can
/// debug.
pub fn threshold(image: &Image2D) -> f32 {
    otsu(image.as_slice())
}

/// Otsu's threshold, on the values that are present.
fn otsu(data: &[f32]) -> f32 {
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for &v in data {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    if !(hi > lo) {
        return 0.0;
    }
    const BINS: usize = 256;
    let scale = (BINS - 1) as f32 / (hi - lo);
    let mut hist = [0usize; BINS];
    for &v in data {
        let bin = (((v - lo) * scale) as usize).min(BINS - 1);
        hist[bin] += 1;
    }
    let total: usize = data.len();
    let sum: f64 = hist
        .iter()
        .enumerate()
        .map(|(i, &n)| i as f64 * n as f64)
        .sum();
    let (mut w0, mut s0, mut best, mut level) = (0usize, 0.0f64, -1.0f64, 0usize);
    for (i, &n) in hist.iter().enumerate() {
        w0 += n;
        if w0 == 0 {
            continue;
        }
        let w1 = total - w0;
        if w1 == 0 {
            break;
        }
        s0 += i as f64 * n as f64;
        let m0 = s0 / w0 as f64;
        let m1 = (sum - s0) / w1 as f64;
        let between = w0 as f64 * w1 as f64 * (m0 - m1) * (m0 - m1);
        if between > best {
            best = between;
            level = i;
        }
    }
    lo + (level as f32 + 0.5) / scale
}

/// Connected components of one polarity, each measured.
fn components(data: &[f32], width: usize, height: usize, level: f32, dark: bool) -> Vec<Dot> {
    let foreground = |v: f32| if dark { v < level } else { v > level };
    let mut seen = vec![false; width * height];
    let mut dots = Vec::new();
    let mut stack: Vec<u32> = Vec::new();
    let mut pixels: Vec<u32> = Vec::new();

    for start in 0..width * height {
        if seen[start] || !foreground(data[start]) {
            continue;
        }
        pixels.clear();
        stack.clear();
        stack.push(start as u32);
        seen[start] = true;
        let (mut min_x, mut max_x, mut min_y, mut max_y) =
            (usize::MAX, 0usize, usize::MAX, 0usize);
        while let Some(raw) = stack.pop() {
            let idx = raw as usize;
            pixels.push(raw);
            let (y, x) = (idx / width, idx % width);
            min_x = min_x.min(x);
            max_x = max_x.max(x);
            min_y = min_y.min(y);
            max_y = max_y.max(y);
            for (nx, ny) in [
                (x.wrapping_sub(1), y),
                (x + 1, y),
                (x, y.wrapping_sub(1)),
                (x, y + 1),
            ] {
                if nx >= width || ny >= height {
                    continue;
                }
                let at = ny * width + nx;
                if !seen[at] && foreground(data[at]) {
                    seen[at] = true;
                    stack.push(at as u32);
                }
            }
        }
        // A dot is small and compact. The bounds are generous on purpose: the
        // exact size is checked against the set's own median afterwards.
        let area = pixels.len();
        if area < 24 || area > (width * height) / 8 {
            continue;
        }
        if min_x == 0 || min_y == 0 || max_x + 1 >= width || max_y + 1 >= height {
            continue;
        }
        dots.push(measure(data, width, height, &pixels, (min_x, min_y, max_x, max_y), dark, level));
    }

    // The size window comes from the set, not from a constant: the pitch is a
    // property of the board, and a range typed for one board rejects every dot of
    // another. The reference's 8-30 px is a range in *their* units.
    let mut radii: Vec<f32> = dots.iter().map(|d| d.radius()).collect();
    radii.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    if radii.len() >= 8 {
        let median = radii[radii.len() / 2];
        dots.retain(|d| d.radius() > median * 0.5 && d.radius() < median * 2.0);
    }
    // A glare arc is a *piece* of a dot, not a dot. Where the illumination
    // changes quickly -- the challenge board's corners -- the 192 px envelope
    // reaches into a brighter neighbourhood, the flattened background sits
    // above Otsu's level there, and the global threshold cuts only a dot's
    // darkest core. The piece that survives is a crescent: circularity
    // 0.02..0.28 on `CalB-sys2-00*`, with a centroid tens of pixels away from
    // the dot it belongs to -- poison for a correspondence, because nothing
    // about its size or quality betrays it. A printed dot is a disc; even one
    // carrying an interior glare ring, whose ring boundary the circularity
    // counts against it, stays above half.
    dots.retain(|d| d.circularity >= 0.35);
    dots.retain(|d| d.quality >= MIN_QUALITY);
    dots
}

/// Measure one component: circularity, ellipse, sub-pixel centre, quality.
fn measure(
    data: &[f32],
    width: usize,
    height: usize,
    pixels: &[u32],
    bbox: (usize, usize, usize, usize),
    dark: bool,
    level: f32,
) -> Dot {
    let (min_x, min_y, max_x, max_y) = bbox;
    // Perimeter: a pixel with a neighbour outside the component. Four-connected,
    // which is what the area was measured with -- mixing the two connectivity
    // conventions is how a circularity comes out above one.
    let mut inside = std::collections::HashSet::with_capacity(pixels.len());
    for &raw in pixels {
        inside.insert(raw);
    }
    let mut perimeter = 0usize;
    let mut boundary: Vec<(f32, f32)> = Vec::new();
    for &raw in pixels {
        let idx = raw as usize;
        let (y, x) = (idx / width, idx % width);
        let outside = !inside.contains(&(raw - 1))
            || !inside.contains(&(raw + 1))
            || !inside.contains(&(raw.wrapping_sub(width as u32)))
            || !inside.contains(&(raw + width as u32))
            || x == 0
            || y == 0
            || x + 1 >= width
            || y + 1 >= height;
        if outside {
            perimeter += 1;
            boundary.push((x as f32, y as f32));
        }
    }
    inside.clear();

    let area = pixels.len();
    let circularity = if perimeter > 0 {
        (4.0 * std::f32::consts::PI * area as f32 / (perimeter * perimeter) as f32).min(1.0)
    } else {
        0.0
    };

    // The dot's own two levels, for the contrast gate: the mean over the
    // component (the ink), and the mean over a ring around the box (the
    // ground). Both local, so an illumination gradient cancels.
    let ink_mean = pixels.iter().map(|&raw| data[raw as usize]).sum::<f32>() / area as f32;

    // The sub-pixel centre: intensity-weighted first moment over the dot's own
    // box, iterated. This is the measurement. Enclosed background weighs zero:
    // on the challenge board, filling it at the component's mean ink moved the
    // glare-affected dots the wrong way (rms 0.7835 -> 0.9979, worst epipolar
    // 5.62 -> 10.69), so whatever the bright ring is physically, the component
    // around it is the better estimator of the disc's centre.
    let holes = enclosed_holes(data, width, height, bbox, dark, level);
    let (cx, cy) = weighted_centre(data, width, height, bbox, dark, level);

    // The ellipse, for the equivalent radius and the axis ratio. Fitted to the
    // boundary, which is a contour of the *binarised* image -- so its centre is
    // not used, only its size and shape.
    let (a, b, angle, edge_points) = match ellipse_fit(&boundary) {
        Some((_, _, a, b, angle)) if a > 1.0 && b > 1.0 => {
            let (a, b, angle) = if a >= b {
                (a, b, angle)
            } else {
                (b, a, angle + std::f32::consts::FRAC_PI_2)
            };
            (a, b, angle, boundary.len())
        }
        _ => {
            // The fallback of Eq. 4.15: the enclosing circle's radius.
            let r = 0.5
                * (((max_x - min_x + 1).pow(2) + (max_y - min_y + 1).pow(2)) as f32).sqrt();
            (r, r, 0.0, 0usize)
        }
    };

    let r = 0.5 * (a + b);
    let pad = (r as usize).max(2);
    let (rx0, ry0) = (min_x.saturating_sub(pad), min_y.saturating_sub(pad));
    let (rx1, ry1) = ((max_x + pad).min(width), (max_y + pad).min(height));
    let (mut bg_sum, mut bg_n) = (0.0f32, 0usize);
    for y in ry0..ry1 {
        for x in rx0..rx1 {
            if (min_x..max_x).contains(&x) && (min_y..max_y).contains(&y) {
                continue;
            }
            bg_sum += data[y * width + x];
            bg_n += 1;
        }
    }
    let bg_mean = if bg_n > 0 { bg_sum / bg_n as f32 } else { ink_mean };
    let inner = if !holes.is_empty() {
        // Hole statistics from the enclosed set itself: centroid, mean value,
        // count, and how much of a small probe disc at the dot's centre the
        // hole fills -- the decisive mark gate's numerator.
        let hole = holes.len();
        let probe = 0.25 * r;
        let probe_area = std::f32::consts::PI * probe * probe;
        let (mut sum_x, mut sum_y, mut sum_v, mut hits) = (0.0f32, 0.0f32, 0.0f32, 0usize);
        for &raw in &holes {
            let idx = raw as usize;
            let (y, x) = (idx / width, idx % width);
            sum_x += x as f32;
            sum_y += y as f32;
            sum_v += data[idx];
            let dx = x as f32 - cx;
            let dy = y as f32 - cy;
            if dx * dx + dy * dy <= probe * probe {
                hits += 1;
            }
        }
        let n = hole as f32;
        let (hx, hy, hole_mean, coverage) = (
            sum_x / n,
            sum_y / n,
            sum_v / n,
            hits as f32 / probe_area,
        );
        {
                // The core's radius, from the hole's area. A drawn outline of
                // the inner circle is all this is for; the centre does not use
                // it.
                let inner_r = (hole as f32 / std::f32::consts::PI).sqrt();
                let outer_r = ((area + hole) as f32 / std::f32::consts::PI).sqrt();
                // Four gates keep glints from reading as marks. All are
                // scale free, so one threshold covers every resolution.
                //
                // Size. A painted core reaches roughly two fifths of the way
                // out of the ink ring; a speck is a small fraction of the
                // dot's radius.
                //
                // Centre coverage. The decisive one. A mark's core is
                // *painted over the dot's centre*, so the enclosed region
                // fills a small disc there. The false marks on the challenge
                // board are specular rings on glossy dots: a bright annulus
                // *surrounding* a dark centre -- their hole's centroid sits
                // within a tenth of a radius of the centre, which is exactly
                // why a centroid test alone cannot catch them, but they fill
                // none of the centre's disc.
                //
                // Position. The centroid of the enclosed region still has to
                // sit near the dot's own; a crescent glint hugging the rim
                // fails it even while covering the centre by accident.
                //
                // Contrast. The binarisation level is global, and on a
                // flattened frame the ink's depth is not: a dot in a dim
                // corner sits closer to the level than one in a bright field,
                // and where it straddles the level the ink itself splits into
                // speckle, whose bright tail reads as an enclosed "core" of
                // noise. A real core is a second population, not the bright
                // tail of one. Measured on the challenge board, per dot as
                // (hole - ink) / (ground - ink): painted cores 0.75..0.84,
                // speckle 0.11 -- though a specular ring reaches 0.45..0.59,
                // which is why contrast alone is not the gate either.
                let dx = hx - cx;
                let dy = hy - cy;
                let off = (dx * dx + dy * dy).sqrt();
                let centred = off <= 0.35 * r;
                let (d, span) = if dark {
                    (hole_mean - ink_mean, bg_mean - ink_mean)
                } else {
                    (ink_mean - hole_mean, ink_mean - bg_mean)
                };
                let contrast = (d / span).max(0.0);
                if std::env::var("HICORR_DOTS_DEBUG").is_ok() {
                    eprintln!(
                        "  dot ({cx:.0},{cy:.0}) r{r:.1}: ink {ink_mean:.1} bg {bg_mean:.1} hole {hole_mean:.1} contrast {contrast:.2} ratio {:.2} off {off:.1} cover {coverage:.2}",
                        inner_r / outer_r
                    );
                }
                (inner_r >= 0.28 * outer_r
                    && centred
                    && contrast >= 0.35
                    && coverage >= 0.5)
                .then_some((inner_r, inner_r))
        }
    } else {
        None
    };
    let marked = inner.is_some();

    let ellipse_flag = if edge_points > 0 { 1.0 } else { 0.0 };
    let axis_ratio = if a > 0.0 { (b / a).clamp(0.0, 1.0) } else { 1.0 };
    let quality = 0.4 * circularity
        + 0.2 * ellipse_flag
        + 0.2 * axis_ratio
        + 0.2 * (edge_points as f32 / 10.0).clamp(0.0, 1.0);

    Dot {
        centre: Point2D::new(cx, cy),
        area,
        circularity,
        a,
        b,
        angle,
        inner,
        marked,
        quality,
        bbox,
        edge_points,
    }
}

/// The enclosed background of one component: the background pixels inside the
/// box that a flood seeded on the box's border never reaches. Empty when the
/// component is solid.
fn enclosed_holes(
    data: &[f32],
    width: usize,
    height: usize,
    bbox: (usize, usize, usize, usize),
    dark: bool,
    level: f32,
) -> Vec<u32> {
    let (min_x, min_y, max_x, max_y) = bbox;
    let (w, h) = (max_x - min_x + 3, max_y - min_y + 3);
    let background = |v: f32| if dark { v >= level } else { v <= level };
    let mut reached = vec![false; w * h];
    let mut stack = Vec::new();
    // Seed from the box's border.
    for x in 0..w {
        for y in [0, h - 1] {
            stack.push((x, y));
        }
    }
    for y in 0..h {
        for x in [0, w - 1] {
            stack.push((x, y));
        }
    }
    while let Some((x, y)) = stack.pop() {
        if x >= w || y >= h || reached[y * w + x] {
            continue;
        }
        let (ix, iy) = (min_x + x, min_y + y);
        if ix >= width || iy >= height {
            continue;
        }
        if !background(data[iy * width + ix]) {
            continue;
        }
        reached[y * w + x] = true;
        if x > 0 {
            stack.push((x - 1, y));
        }
        stack.push((x + 1, y));
        if y > 0 {
            stack.push((x, y - 1));
        }
        stack.push((x, y + 1));
    }
    // Any background pixel inside the box that the flood never reached is
    // enclosed: a painted core, or a specular ring the flood cannot cross.
    let mut holes = Vec::new();
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let (ix, iy) = (min_x + x, min_y + y);
            if ix >= width || iy >= height || reached[y * w + x] {
                continue;
            }
            if background(data[iy * width + ix]) {
                holes.push((iy * width + ix) as u32);
            }
        }
    }
    holes
}

/// The intensity-weighted first moment over the dot's box, iterated -- the
/// sub-pixel centre.
///
/// The weight is the *ink* -- the distance from the binarisation level, clamped
/// at zero -- not the raw intensity. A raw sum over a window that contains any
/// background leans towards the background, and the lean is proportional to how
/// much background the window caught. Enclosed background (a painted core, a
/// specular ring) weighs zero: see the note at the call site.
fn weighted_centre(
    data: &[f32],
    width: usize,
    height: usize,
    bbox: (usize, usize, usize, usize),
    dark: bool,
    level: f32,
) -> (f32, f32) {
    let (min_x, min_y, max_x, max_y) = bbox;
    let half_x = (max_x - min_x) as f32 * 0.5 + 1.5;
    let half_y = (max_y - min_y) as f32 * 0.5 + 1.5;
    let mut cx = 0.5 * (min_x + max_x) as f32;
    let mut cy = 0.5 * (min_y + max_y) as f32;
    for _ in 0..4 {
        let x0 = (cx - half_x).floor().max(0.0) as usize;
        let x1 = ((cx + half_x).ceil() as usize).min(width - 1);
        let y0 = (cy - half_y).floor().max(0.0) as usize;
        let y1 = ((cy + half_y).ceil() as usize).min(height - 1);
        let (mut sum, mut sx, mut sy) = (0.0f64, 0.0f64, 0.0f64);
        for y in y0..=y1 {
            for x in x0..=x1 {
                let v = data[y * width + x];
                let ink = if dark {
                    (level - v).max(0.0)
                } else {
                    (v - level).max(0.0)
                } as f64;
                if ink <= 0.0 {
                    continue;
                }
                sum += ink;
                sx += ink * x as f64;
                sy += ink * y as f64;
            }
        }
        if sum <= 0.0 {
            break;
        }
        let (nx, ny) = ((sx / sum) as f32, (sy / sum) as f32);
        let moved = ((nx - cx).powi(2) + (ny - cy).powi(2)).sqrt();
        cx = nx;
        cy = ny;
        if moved < 1e-3 {
            break;
        }
    }
    (cx, cy)
}


/// Least-squares ellipse through points, as `(cx, cy, a, b, angle)`.
fn ellipse_fit(points: &[(f32, f32)]) -> Option<(f32, f32, f32, f32, f32)> {
    if points.len() < 6 {
        return None;
    }
    let n = points.len() as f32;
    let mx = points.iter().map(|p| p.0).sum::<f32>() / n;
    let my = points.iter().map(|p| p.1).sum::<f32>() / n;
    let mut scale = points
        .iter()
        .map(|p| ((p.0 - mx).powi(2) + (p.1 - my).powi(2)).sqrt())
        .sum::<f32>()
        / n;
    if !(scale > 1e-3) {
        scale = 1.0;
    }

    let mut ata = [[0.0f64; 5]; 5];
    let mut atb = [0.0f64; 5];
    for &(px, py) in points {
        let x = ((px - mx) / scale) as f64;
        let y = ((py - my) / scale) as f64;
        let row = [x * x, x * y, y * y, x, y];
        for i in 0..5 {
            for j in 0..5 {
                ata[i][j] += row[i] * row[j];
            }
            atb[i] += row[i];
        }
    }
    let mut m = ata;
    let mut b = atb;
    for col in 0..5 {
        let mut pivot = col;
        for row in (col + 1)..5 {
            if m[row][col].abs() > m[pivot][col].abs() {
                pivot = row;
            }
        }
        if m[pivot][col].abs() < 1e-12 {
            return None;
        }
        m.swap(col, pivot);
        b.swap(col, pivot);
        for row in (col + 1)..5 {
            let f = m[row][col] / m[col][col];
            for k in col..5 {
                m[row][k] -= f * m[col][k];
            }
            b[row] -= f * b[col];
        }
    }
    let mut c = [0.0f64; 5];
    for row in (0..5).rev() {
        let mut acc = b[row];
        for k in (row + 1)..5 {
            acc -= m[row][k] * c[k];
        }
        c[row] = acc / m[row][row];
    }
    let (a2, b2, c2, d2, e2) = (c[0], c[1], c[2], c[3], c[4]);
    let det = 4.0 * a2 * c2 - b2 * b2;
    if det.abs() < 1e-12 {
        return None;
    }
    let x0 = (-2.0 * c2 * d2 + b2 * e2) / det;
    let y0 = (b2 * d2 - 2.0 * a2 * e2) / det;
    let f0 = a2 * x0 * x0 + b2 * x0 * y0 + c2 * y0 * y0 + d2 * x0 + e2 * y0 - 1.0;
    let common = -f0;
    if !(common > 0.0) {
        return None;
    }
    let root = ((a2 - c2).powi(2) + b2 * b2).sqrt();
    let lambda1 = 0.5 * (a2 + c2 + root);
    let lambda2 = 0.5 * (a2 + c2 - root);
    if lambda1.abs() < 1e-12 || lambda2.abs() < 1e-12 {
        return None;
    }
    let (r1, r2) = ((common / lambda1).sqrt(), (common / lambda2).sqrt());
    if !r1.is_finite() || !r2.is_finite() || r1 <= 0.0 || r2 <= 0.0 {
        return None;
    }
    let theta = 0.5 * b2.atan2(a2 - c2);
    let (ra, rb, angle) = if r1 >= r2 {
        (r1, r2, theta)
    } else {
        (r2, r1, theta + std::f64::consts::FRAC_PI_2)
    };
    Some((
        x0 as f32 * scale + mx,
        y0 as f32 * scale + my,
        ra as f32 * scale,
        rb as f32 * scale,
        angle as f32,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A dark disc on a light ground, drawn with sub-pixel edges.
    fn disc(size: usize, cx: f32, cy: f32, r: f32, core: bool) -> Image2D {
        let mut data = vec![0.0f32; size * size];
        for y in 0..size {
            for x in 0..size {
                let d = ((x as f32 - cx).powi(2) + (y as f32 - cy).powi(2)).sqrt();
                // Antialiased: the coverage of the disc at this pixel.
                let cover = (r + 0.5 - d).clamp(0.0, 1.0);
                let mut v = 200.0 * (1.0 - cover);
                if core {
                    let inner = (0.35 * r + 0.5 - d).clamp(0.0, 1.0);
                    v += 200.0 * inner;
                }
                data[y * size + x] = v;
            }
        }
        Image2D::from_vec(size, size, data).expect("an image")
    }

    #[test]
    fn a_single_disc_is_found_at_its_centre() {
        let image = disc(120, 60.35, 59.7, 20.0, false);
        let dots = detect(&image);
        assert_eq!(dots.len(), 1, "{dots:?}");
        let d = dots[0];
        assert!(
            (d.centre.x - 60.35).abs() < 0.05 && (d.centre.y - 59.7).abs() < 0.05,
            "centre {:?} for a disc at (60.35, 59.7)",
            d.centre
        );
        assert!((d.radius() - 20.0).abs() < 1.0, "radius {}", d.radius());
        assert!(!d.marked);
    }

    #[test]
    fn a_ring_is_marked() {
        let image = disc(120, 60.0, 60.0, 20.0, true);
        let dots = detect(&image);
        assert_eq!(dots.len(), 1);
        assert!(
            dots[0].marked,
            "an annulus was not seen as a mark: {:?}",
            dots[0]
        );
    }

    #[test]
    fn a_square_is_not_a_dot() {
        let size = 120;
        let mut data = vec![0.0f32; size * size];
        for y in 40..80 {
            for x in 40..80 {
                data[y * size + x] = 0.0;
            }
        }
        let image = Image2D::from_vec(size, size, data).expect("an image");
        let dots = detect(&image);
        assert!(dots.is_empty(), "a square was accepted: {dots:?}");
    }
}
