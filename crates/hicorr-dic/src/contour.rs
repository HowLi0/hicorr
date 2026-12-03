//! Contour maps: rasterising a scattered field and tracing its iso-lines.
//!
//! # Why a raster in the middle
//!
//! A DIC field is a set of points, not an image: the lattice may be rectangular,
//! it may be a circle, it may have holes where the correlation failed. Marching
//! squares needs a grid. So the field is first resampled onto a regular raster
//! and the iso-lines are traced on that.
//!
//! The resampling is inverse-distance weighted over the nearest few points, which
//! is the cheapest rule that does not invent structure: it reproduces a linear
//! ramp exactly (any linear combination of the neighbours is exact for a linear
//! function when the weights sum to one), it leaves a hole a hole rather than
//! filling it with an average, and it costs four lookups per pixel.
//!
//! # Why not interpolate along the lattice
//!
//! Because the lattice is a property of how the points were *chosen*, not of the
//! measurement. A contour drawn by connecting lattice neighbours breaks wherever
//! the lattice does -- a circular ROI has a ragged boundary, a failed point is a
//! hole -- and the map then shows the ROI's shape rather than the field's. A
//! raster makes the resolution an explicit parameter instead of a side effect.
//!
//! # What "no data" means
//!
//! A pixel further than `max_distance` from any valid point is `NaN`, and a
//! contour never crosses it. That is the same convention the rest of the
//! workspace uses, and it is what stops a contour from being drawn through a hole
//! as though the material were continuous.

use hicorr_core::poi::Poi2D;

/// A scalar field sampled on a regular raster.
///
/// Row-major, `width * height`, with `NaN` where nothing was measured.
#[derive(Debug, Clone, PartialEq)]
pub struct ScalarGrid {
    /// Samples per row.
    pub width: usize,
    /// Rows.
    pub height: usize,
    /// Where sample `(0, 0)` sits, in image pixels.
    pub origin: [f32; 2],
    /// Distance between samples, in image pixels.
    pub spacing: f32,
    /// The samples.
    pub values: Vec<f32>,
}

impl ScalarGrid {
    /// The value at `(column, row)`, or `NaN` outside the raster.
    #[inline]
    pub fn at(&self, x: usize, y: usize) -> f32 {
        if x >= self.width || y >= self.height {
            return f32::NAN;
        }
        self.values[y * self.width + x]
    }

    /// The value range over the samples that were measured.
    pub fn range(&self) -> Option<(f32, f32)> {
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for &v in &self.values {
            if v.is_finite() {
                lo = lo.min(v);
                hi = hi.max(v);
            }
        }
        if lo <= hi {
            Some((lo, hi))
        } else {
            None
        }
    }

    /// Trace one iso-line.
    ///
    /// Returns polylines in image coordinates. A cell where the level crosses
    /// twice produces two segments, and they are returned as separate polylines
    /// unless a neighbouring cell joins them -- the standard marching-squares
    /// behaviour, and the reason a contour of a saddle is not a single line.
    pub fn contour(&self, level: f32) -> Vec<Vec<[f32; 2]>> {
        let mut segments: Vec<([f32; 2], [f32; 2])> = Vec::new();
        for y in 0..self.height.saturating_sub(1) {
            for x in 0..self.width.saturating_sub(1) {
                let v = [
                    self.at(x, y),
                    self.at(x + 1, y),
                    self.at(x + 1, y + 1),
                    self.at(x, y + 1),
                ];
                if v.iter().any(|s| !s.is_finite()) {
                    continue;
                }
                let p = [
                    self.point(x, y),
                    self.point(x + 1, y),
                    self.point(x + 1, y + 1),
                    self.point(x, y + 1),
                ];
                let mut hits: Vec<[f32; 2]> = Vec::new();
                // The four edges, in order: bottom, right, top, left. Walking
                // them in order makes the two crossings of a saddle pair up
                // consistently rather than arbitrarily.
                for (a, b) in [(0, 1), (1, 2), (2, 3), (3, 0)] {
                    if (v[a] < level) != (v[b] < level) {
                        let t = (level - v[a]) / (v[b] - v[a]);
                        hits.push([
                            p[a][0] + t * (p[b][0] - p[a][0]),
                            p[a][1] + t * (p[b][1] - p[a][1]),
                        ]);
                    }
                }
                match hits.len() {
                    2 => segments.push((hits[0], hits[1])),
                    4 => {
                        segments.push((hits[0], hits[1]));
                        segments.push((hits[2], hits[3]));
                    }
                    _ => {}
                }
            }
        }
        join(segments)
    }

    /// The image coordinate of a raster sample.
    fn point(&self, x: usize, y: usize) -> [f32; 2] {
        [
            self.origin[0] + x as f32 * self.spacing,
            self.origin[1] + y as f32 * self.spacing,
        ]
    }
}

impl ScalarGrid {
    /// Render the field as an SVG: filled bands with the iso-lines on top.
    ///
    /// `levels` is the number of bands, `scale` multiplies the raster's pixel
    /// spacing to give the SVG's size. The bands are drawn as run-length merged
    /// rectangles -- one rect per horizontal run of one band rather than one per
    /// sample -- which is what keeps a smooth field's file small instead of
    /// quadratic in the resolution.
    ///
    /// # The colour ramp
    ///
    /// Viridis, approximated by seven stops. It is perceptually uniform in
    /// lightness, so a band boundary is equally visible wherever it falls; a
    /// rainbow ramp puts a bright yellow in the middle of the range and makes a
    /// gradient there look like a plateau. The seven-stop approximation is not
    /// the exact table, and it does not need to be: what matters is monotone
    /// lightness, which linear interpolation between these stops preserves.
    pub fn to_svg(&self, levels: usize, scale: f32) -> String {
        let mut out = String::new();
        let (w, h) = (
            (self.width as f32 * scale).max(1.0),
            (self.height as f32 * scale).max(1.0),
        );
        out.push_str(&format!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{w:.0}\" height=\"{h:.0}\" viewBox=\"0 0 {w:.0} {h:.0}\">\n"
        ));
        out.push_str(&format!(
            "<rect width=\"{w:.0}\" height=\"{h:.0}\" fill=\"#ffffff\"/>\n"
        ));
        let Some((lo, hi)) = self.range() else {
            out.push_str("</svg>\n");
            return out;
        };
        let levels = levels.max(1);
        let span = (hi - lo).max(f32::MIN_POSITIVE);
        // A flat field has no bands to draw; one band of the middle colour.
        let band_of = |v: f32| -> usize {
            if !v.is_finite() {
                return usize::MAX;
            }
            (((v - lo) / span * levels as f32).floor() as isize).clamp(0, levels as isize - 1)
                as usize
        };

        for row in 0..self.height {
            let mut col = 0usize;
            while col < self.width {
                let band = band_of(self.at(col, row));
                if band == usize::MAX {
                    col += 1;
                    continue;
                }
                let mut end = col + 1;
                while end < self.width && band_of(self.at(end, row)) == band {
                    end += 1;
                }
                let [r, g, b] = ramp((band as f32 + 0.5) / levels as f32);
                out.push_str(&format!(
                    "<rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\" fill=\"#{r:02x}{g:02x}{b:02x}\"/>\n",
                    col as f32 * scale,
                    row as f32 * scale,
                    (end - col) as f32 * scale,
                    scale
                ));
                col = end;
            }
        }

        // The iso-lines, at the band boundaries.
        for k in 1..levels {
            let level = lo + span * k as f32 / levels as f32;
            for line in self.contour(level) {
                if line.len() < 2 {
                    continue;
                }
                out.push_str("<polyline fill=\"none\" stroke=\"#101010\" stroke-width=\"0.6\" stroke-opacity=\"0.55\" points=\"");
                for (i, p) in line.iter().enumerate() {
                    if i > 0 {
                        out.push(' ');
                    }
                    out.push_str(&format!(
                        "{:.2},{:.2}",
                        (p[0] - self.origin[0]) / self.spacing * scale,
                        (p[1] - self.origin[1]) / self.spacing * scale
                    ));
                }
                out.push_str("\"/>\n");
            }
        }
        out.push_str("</svg>\n");
        out
    }
}

/// The viridis approximation: seven stops, linearly interpolated.
fn ramp(t: f32) -> [u8; 3] {
    const STOPS: [[u8; 3]; 7] = [
        [68, 1, 84],
        [72, 40, 120],
        [62, 74, 137],
        [49, 104, 142],
        [38, 130, 142],
        [31, 158, 137],
        [53, 183, 121],
    ];
    let t = t.clamp(0.0, 1.0) * (STOPS.len() - 1) as f32;
    let i = (t.floor() as usize).min(STOPS.len() - 2);
    let f = t - i as f32;
    let a = STOPS[i];
    let b = STOPS[i + 1];
    [
        (a[0] as f32 + f * (b[0] as f32 - a[0] as f32)) as u8,
        (a[1] as f32 + f * (b[1] as f32 - a[1] as f32)) as u8,
        (a[2] as f32 + f * (b[2] as f32 - a[2] as f32)) as u8,
    ]
}

/// Chain segments that share an endpoint into polylines.
///
/// Marching squares produces independent segments; a caller that wants lines has
/// to join them. The tolerance is a hundredth of a sample spacing, which is far
/// below any real geometry and far above the rounding of the interpolation.
fn join(mut segments: Vec<([f32; 2], [f32; 2])>) -> Vec<Vec<[f32; 2]>> {
    let mut out: Vec<Vec<[f32; 2]>> = Vec::new();
    if segments.is_empty() {
        return out;
    }
    // A spatial hash of endpoints would be the general answer; with a few
    // thousand segments a scan is faster than building one.
    let same = |a: [f32; 2], b: [f32; 2]| (a[0] - b[0]).abs() < 1e-3 && (a[1] - b[1]).abs() < 1e-3;
    while let Some((start, end)) = segments.pop() {
        let mut line = vec![start, end];
        // Extend forward.
        let mut grew = true;
        while grew {
            grew = false;
            let tail = *line.last().unwrap();
            if let Some(i) = segments.iter().position(|(a, _)| same(*a, tail)) {
                let (_, e) = segments.swap_remove(i);
                line.push(e);
                grew = true;
            } else if let Some(i) = segments.iter().position(|(_, b)| same(*b, tail)) {
                let (a, _) = segments.swap_remove(i);
                line.push(a);
                grew = true;
            }
        }
        // And backward.
        let mut grew = true;
        while grew {
            grew = false;
            let head = line[0];
            if let Some(i) = segments.iter().position(|(_, b)| same(*b, head)) {
                let (a, _) = segments.swap_remove(i);
                line.insert(0, a);
                grew = true;
            } else if let Some(i) = segments.iter().position(|(a, _)| same(*a, head)) {
                let (_, b) = segments.swap_remove(i);
                line.insert(0, b);
                grew = true;
            }
        }
        out.push(line);
    }
    out
}

/// Resample a POI field onto a raster.
///
/// `value` reads the quantity to map; a POI that is not valid, or whose value is
/// not finite, contributes nothing. A raster sample with no valid point within
/// `max_distance` is `NaN`.
///
/// `spacing` is the raster's resolution in image pixels. It should be about the
/// lattice spacing: finer invents detail the measurement does not have, coarser
/// discards detail it does.
pub fn rasterize<F>(
    pois: &[Poi2D],
    value: F,
    origin: [f32; 2],
    width: usize,
    height: usize,
    spacing: f32,
    max_distance: f32,
) -> ScalarGrid
where
    F: Fn(&Poi2D) -> f32,
{
    let mut values = vec![f32::NAN; width * height];
    if pois.is_empty() || width == 0 || height == 0 || !(spacing > 0.0) {
        return ScalarGrid {
            width,
            height,
            origin,
            spacing,
            values,
        };
    }
    let r2 = max_distance * max_distance;
    for row in 0..height {
        let y = origin[1] + row as f32 * spacing;
        for col in 0..width {
            let x = origin[0] + col as f32 * spacing;
            // Inverse-distance weights over everything inside the radius. Four
            // neighbours would be cheaper and would leave a visible diamond
            // pattern on a lattice that is not axis-aligned; the radius is
            // bounded, so this is a fixed small number of candidates.
            let mut sum = 0.0f64;
            let mut weight = 0.0f64;
            for poi in pois {
                if !poi.is_valid() {
                    continue;
                }
                let v = value(poi);
                if !v.is_finite() {
                    continue;
                }
                let (dx, dy) = (poi.x() - x, poi.y() - y);
                let d2 = dx * dx + dy * dy;
                if d2 > r2 {
                    continue;
                }
                if d2 < 1e-6 {
                    // A sample that lands on a point takes its value, not a
                    // limit: the limit would be the same number computed more
                    // slowly.
                    sum = v as f64;
                    weight = 1.0;
                    break;
                }
                let w = 1.0 / d2 as f64;
                sum += w * v as f64;
                weight += w;
            }
            if weight > 0.0 {
                values[row * width + col] = (sum / weight) as f32;
            }
        }
    }
    ScalarGrid {
        width,
        height,
        origin,
        spacing,
        values,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ramp(nx: usize, ny: usize, step: f32) -> Vec<Poi2D> {
        let mut out = Vec::new();
        for j in 0..ny {
            for i in 0..nx {
                let mut p = Poi2D::new(i as f32 * step, j as f32 * step);
                p.result.zncc = 0.99;
                out.push(p);
            }
        }
        out
    }

    /// A linear ramp rasterises to itself, so its iso-lines are where the
    /// arithmetic says they are.
    #[test]
    fn a_ramp_produces_straight_iso_lines() {
        let pois = ramp(21, 21, 5.0);
        let grid = rasterize(&pois, |p| p.x(), [0.0, 0.0], 21, 21, 5.0, 8.0);
        let (lo, hi) = grid.range().expect("a range");
        assert!((lo - 0.0).abs() < 1e-3 && (hi - 100.0).abs() < 1e-3, "{lo} {hi}");

        let lines = grid.contour(50.0);
        assert!(!lines.is_empty(), "a ramp at 50 must cross the field");
        for line in &lines {
            for p in line {
                assert!(
                    (p[0] - 50.0).abs() < 0.2,
                    "an iso-line of x at 50 has a point at x = {}",
                    p[0]
                );
            }
        }
        // One line, not a scatter of segments: the segments must have been
        // chained.
        assert_eq!(lines.len(), 1, "{} polylines", lines.len());
        assert!(lines[0].len() >= 21, "{} points", lines[0].len());
    }

    /// A level the field never reaches produces nothing.
    #[test]
    fn a_level_outside_the_range_is_empty() {
        let pois = ramp(11, 11, 5.0);
        let grid = rasterize(&pois, |p| p.x(), [0.0, 0.0], 11, 11, 5.0, 8.0);
        assert!(grid.contour(-10.0).is_empty());
        assert!(grid.contour(1000.0).is_empty());
    }

    /// A hole stays a hole: no contour crosses it.
    #[test]
    fn a_hole_is_not_interpolated_across() {
        let mut pois = ramp(21, 21, 5.0);
        // Delete a disc of points in the middle.
        pois.retain(|p| {
            let (dx, dy) = (p.x() - 50.0, p.y() - 50.0);
            dx * dx + dy * dy > 12.0 * 12.0
        });
        let grid = rasterize(&pois, |p| p.x(), [0.0, 0.0], 21, 21, 5.0, 6.0);
        // The centre of the hole is NaN.
        assert!(grid.at(10, 10).is_nan(), "the hole was filled in");
        // And a level that would have crossed the hole is split in two.
        let lines = grid.contour(50.0);
        assert!(
            lines.len() >= 2,
            "a contour through a hole must be broken, got {} polyline(s)",
            lines.len()
        );
    }

    /// An invalid POI contributes nothing, whatever its value.
    #[test]
    fn an_invalid_poi_is_ignored() {
        let mut pois = ramp(11, 11, 5.0);
        for p in pois.iter_mut() {
            p.result.zncc = -3.0;
        }
        let grid = rasterize(&pois, |p| p.x(), [0.0, 0.0], 11, 11, 5.0, 8.0);
        assert!(grid.values.iter().all(|v| v.is_nan()));
        assert!(grid.range().is_none());
    }
}
