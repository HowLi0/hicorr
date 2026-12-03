//! One 2D correlation run, and the pictures that come out of it.
//!
//! The grid, the plan and the correlator are all `hicorr`'s. What lives here is
//! the glue: turn the session's two frames into a run, and turn the run's POIs
//! into the two things the window draws -- a table of numbers and a colour map.
//!
//! Nothing in this file decides what a displacement is. `u` comes from
//! `Poi2D::deformation`, `zncc` from `Poi2D::result`, and a map's colours from
//! `hicorr_io::image::colorize_map` -- the same function the CSV/PNG exporters
//! use, so the picture and the file cannot disagree about what red means.

use serde::{Deserialize, Serialize};

use crate::roi::RoiRect;
use hicorr::Dic2DPlan;
use hicorr_core::poi::{grid_poi_2d, Poi2D};
use hicorr_io::image::{colorize_map, ColorMap, MapRange};
use hicorr_io::variable::OutputVariable;

/// The ramp every map and its legend are drawn from.
///
/// `Turbo` rather than `Jet`: Jet's luminance is not monotone and its banding
/// makes a plateau look like a feature. Turbo keeps the conventional DIC
/// rainbow while being far closer to perceptually uniform. `Viridis` would be
/// the better choice for a figure that may be printed in grey -- that belongs
/// in D-062 as a preference, not hard-coded in two places.
pub const MAP_RAMP: ColorMap = ColorMap::Turbo;

/// The POI lattice a run used.
///
/// Sent to the front end so that "which POI is this pixel" is answered by the
/// same numbers the correlator used, rather than by the browser guessing a
/// spacing from the POIs it happens to have.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Grid {
    pub x0: f32,
    pub y0: f32,
    pub step: f32,
    pub nx: usize,
    pub ny: usize,
}

impl Grid {
    /// The largest lattice the plan can place on an image of `dims`.
    ///
    /// The bounds come from [`Dic2DPlan::auto_grid_bounds`], which is the plan's
    /// own answer to "how close to an edge may a POI sit" -- so the automatic
    /// grid here, the one the CLI would place and the one a test asserts on are
    /// the same grid.
    /// The largest lattice the plan can place on an image of `dims`.
    ///
    /// The bounds come from [`Dic2DPlan::auto_grid_bounds`], which is the plan's
    /// own answer to "how close to an edge may a POI sit" -- so the automatic
    /// grid here, the one the CLI would place and the one a test asserts on are
    /// the same grid.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn for_plan(plan: &Dic2DPlan, dims: (usize, usize)) -> Option<Grid> {
        Self::for_plan_with(plan, dims, None)
    }

    /// The same lattice with the spacing forced.
    ///
    /// The automatic spacing is one point per subset radius: denser costs
    /// correlation time roughly with the square of the inverse step and buys
    /// nothing, because neighbouring subsets at one radius already overlap by
    /// half. A caller who wants a *different* spacing -- to compare the same
    /// data at two point densities, or to line the lattice up with a feature --
    /// says so here.
    ///
    /// A step below 1 px is clamped rather than refused: the lattice would have
    /// more points than the image has pixels, and that is a slow run rather than
    /// a wrong one.
    pub fn for_plan_with(
        plan: &Dic2DPlan,
        dims: (usize, usize),
        step: Option<f32>,
    ) -> Option<Grid> {
        let (x0, x1, y0, y1) = plan.auto_grid_bounds(dims)?;
        let step = match step {
            Some(s) if s.is_finite() && s >= 1.0 => s,
            _ => plan.subset_radius.0.max(1) as f32,
        };
        let nx = ((x1 - x0) / step).floor() as usize + 1;
        let ny = ((y1 - y0) / step).floor() as usize + 1;
        Some(Grid {
            x0,
            y0,
            step,
            nx,
            ny,
        })
    }

    /// The same lattice, cut down to the box that contains the ROI.
    ///
    /// The lattice stays *dense* over that box: a box selects a contiguous
    /// range of indices on each axis, so the result is still a full `nx * ny`
    /// grid and the colour map can keep being one bitmap stretched over it.
    /// Which of those points a non-rectangular ROI actually keeps is a second
    /// question, answered per point by [`crate::roi::Roi::contains`] -- the
    /// cells it rejects stay in the raster and are drawn as holes.
    ///
    /// `None` when the box contains no lattice point. Reporting that is the
    /// caller's job: a ROI that selects nothing must not silently run a
    /// one-point correlation and call it a result.
    pub fn within(mut self, roi: RoiRect) -> Option<Grid> {
        let roi = roi.normalized();
        // The first and last index whose coordinate lies inside the rectangle.
        // `ceil` / `floor` rather than rounding: a point outside the drawn box
        // is outside, however close it is.
        let ix0 = ((roi.x0 - self.x0) / self.step).ceil().max(0.0);
        let ix1 = ((roi.x1 - self.x0) / self.step)
            .floor()
            .min((self.nx - 1) as f32);
        let iy0 = ((roi.y0 - self.y0) / self.step).ceil().max(0.0);
        let iy1 = ((roi.y1 - self.y0) / self.step)
            .floor()
            .min((self.ny - 1) as f32);
        if ix1 < ix0 || iy1 < iy0 {
            return None;
        }

        let (ix0, iy0) = (ix0 as usize, iy0 as usize);
        self.x0 += ix0 as f32 * self.step;
        self.y0 += iy0 as f32 * self.step;
        self.nx = ix1 as usize - ix0 + 1;
        self.ny = iy1 as usize - iy0 + 1;
        Some(self)
    }

    pub fn pois(&self) -> Vec<Poi2D> {
        // Rebuilt from the grid's own extents rather than from the original
        // bounds, so `nx * ny` is exactly the number of POIs returned.
        let x1 = self.x0 + (self.nx.saturating_sub(1)) as f32 * self.step;
        let y1 = self.y0 + (self.ny.saturating_sub(1)) as f32 * self.step;
        grid_poi_2d(self.x0, x1, self.step, self.y0, y1, self.step)
    }
}

/// One row of the result table.
#[derive(Debug, Clone, Serialize)]
pub struct PoiRow {
    pub x: f32,
    pub y: f32,
    pub u: f32,
    pub v: f32,
    pub zncc: f32,
    pub iteration: f32,
    pub convergence: f32,
    pub valid: bool,
    /// Normal strains, or `NaN` when the plan did not compute strain.
    ///
    /// `NaN` and not zero: a plan with `strain: None` leaves the POI's strain at
    /// its default, and a column of zeroes labelled `exx` is a measurement that
    /// was never made. The table and the export both drop the columns rather
    /// than print them.
    pub exx: f32,
    pub eyy: f32,
    pub exy: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct StageRow {
    pub stage: String,
    pub ms: f64,
}

/// What the window is told about a finished run.
#[derive(Debug, Clone, Serialize)]
pub struct RunSummary {
    pub reference: usize,
    pub target: usize,
    pub grid: Grid,
    pub pois: Vec<PoiRow>,
    pub stages: Vec<StageRow>,
    pub total_ms: f64,
    pub valid: usize,
    pub mean_zncc: f32,
    pub min_zncc: f32,
    /// `[min, max]` over the valid POIs, or `[NaN, NaN]` when none are.
    pub u_range: [f32; 2],
    pub v_range: [f32; 2],
}

/// A colour map, encoded for the web view.
#[derive(Debug, Clone, Serialize)]
pub struct MapImage {
    pub data: String,
    pub width: usize,
    pub height: usize,
    pub min: f32,
    pub max: f32,
    pub variable: String,
}

/// A finished run, kept so that changing the plotted variable does not re-run
/// the correlation.
#[derive(Debug)]
pub struct Run {
    pub summary: RunSummary,
    pois: Vec<Poi2D>,
    /// Raster cell of each POI in `summary.grid`, row-major.
    ///
    /// A ROI that is not a rectangle leaves gaps: the POIs it rejected were
    /// never correlated, so `pois` is shorter than `nx * ny` and the map cannot
    /// assume one POI per cell. This is the mapping that lets the raster keep
    /// its geometry with holes in it -- which is the honest picture of a
    /// measurement taken only where the shape was.
    cells: Vec<usize>,
}

impl Run {
    /// A run rebuilt from a saved batch.
    ///
    /// `total_ms` comes from the file rather than from the report:
    /// `report.total_elapsed()` sums the stage timings, and a restored report
    /// has no stages. The timing is a property of the run that happened, not of
    /// the data, so it has to be carried separately.
    pub fn restored(
        reference: usize,
        target: usize,
        grid: Grid,
        cells: Vec<usize>,
        report: hicorr::Dic2DReport,
        has_strain: bool,
        total_ms: f64,
    ) -> Run {
        let mut one = Run::new(reference, target, grid, cells, report, has_strain);
        one.summary.total_ms = total_ms;
        one
    }

    /// `cells[i]` is the raster cell of `report.pois[i]`.
    ///
    /// `has_strain` is the plan's `strain.is_some()`: without it the rows carry
    /// `NaN` in the strain columns instead of the POI's untouched default.
    pub fn new(
        reference: usize,
        target: usize,
        grid: Grid,
        cells: Vec<usize>,
        report: hicorr::Dic2DReport,
        has_strain: bool,
    ) -> Run {
        debug_assert_eq!(cells.len(), report.pois.len());
        // A plan without strain leaves `poi.strain` at its default, which is
        // zero. Zero is a strain, so "not computed" has to be spelled `NaN`.
        let strain = |v: f32| if has_strain { v } else { f32::NAN };
        let total_ms = report.total_elapsed().as_secs_f64() * 1e3;
        let stages = report
            .stages
            .iter()
            .map(|s| StageRow {
                stage: s.stage.to_string(),
                ms: s.elapsed.as_secs_f64() * 1e3,
            })
            .collect();

        let valid = report.valid_count();
        let mut zncc_sum = 0.0f64;
        let mut zncc_min = f32::INFINITY;
        let (mut u_min, mut u_max) = (f32::INFINITY, f32::NEG_INFINITY);
        let (mut v_min, mut v_max) = (f32::INFINITY, f32::NEG_INFINITY);

        for p in report.pois.iter().filter(|p| p.is_valid()) {
            let z = p.result.zncc;
            zncc_sum += z as f64;
            zncc_min = zncc_min.min(z);
            u_min = u_min.min(p.deformation.u);
            u_max = u_max.max(p.deformation.u);
            v_min = v_min.min(p.deformation.v);
            v_max = v_max.max(p.deformation.v);
        }
        // A run with nothing valid has no range and no mean. Reporting zeros
        // would draw a flat map and read as "no deformation", which is the one
        // thing a failed run must not look like.
        let empty = valid == 0;
        let summary = RunSummary {
            reference,
            target,
            grid,
            pois: report
                .pois
                .iter()
                .map(|p| PoiRow {
                    x: p.location.x,
                    y: p.location.y,
                    u: p.deformation.u,
                    v: p.deformation.v,
                    zncc: p.result.zncc,
                    exx: strain(p.strain.exx),
                    eyy: strain(p.strain.eyy),
                    exy: strain(p.strain.exy),
                    iteration: p.result.iteration,
                    convergence: p.result.convergence,
                    valid: p.is_valid(),
                })
                .collect(),
            stages,
            total_ms,
            valid,
            mean_zncc: if empty {
                f32::NAN
            } else {
                (zncc_sum / valid as f64) as f32
            },
            min_zncc: if empty { f32::NAN } else { zncc_min },
            u_range: if empty { [f32::NAN; 2] } else { [u_min, u_max] },
            v_range: if empty { [f32::NAN; 2] } else { [v_min, v_max] },
        };

        Run {
            summary,
            pois: report.pois,
            cells,
        }
    }

    /// Which raster cell each POI occupies.
    ///
    /// Needed by anything that writes the lattice back out: a saved batch has to
    /// remember where each value goes, because the POI list is a subset of the
    /// grid whenever the region is not the whole frame.
    pub fn cells(&self) -> &[usize] {
        &self.cells
    }

    /// The POIs this frame measured, in the correlator's own type.
    ///
    /// Exposed for the exporters: `hicorr-io`'s table writer takes `&[Poi2D]`,
    /// and mapping through this module's `PoiRow` and back would be a
    /// conversion that can only lose something.
    pub fn pois(&self) -> &[Poi2D] {
        &self.pois
    }

    /// Scatter one variable over the POI lattice and colour it.
    ///
    /// The image is `nx` by `ny` -- one pixel per POI -- not image-sized. The
    /// browser stretches it over the ROI with its own smoothing, which is
    /// honest: the data really is a lattice, and upscaling on screen does not
    /// put interpolated values into a file anyone can export.
    /// The raster a map is: one RGBA pixel per lattice cell, plus its range.
    ///
    /// Shared by the picture on screen and the file that is written to disk, so
    /// the two cannot disagree about the colours or about which cells are
    /// holes. `Rgba` rather than `Rgb` because a cell nobody measured has to be
    /// transparent -- see [`Raster::rgba`].
    pub fn map_rgba(&self, variable: &str) -> Result<Raster, String> {
        let var = OutputVariable::from_name(variable)
            .ok_or_else(|| format!("`{variable}` is not an output variable"))?;

        let grid = self.summary.grid;
        let cells = grid.nx * grid.ny;

        // The raster is the grid's, not the POI list's. A ROI that is not a
        // rectangle leaves cells that were never measured, and those stay NaN
        // and untrusted -- so they end up transparent, which is what a hole in
        // the measurement should look like.
        let mut field = vec![f32::NAN; cells];
        // Which cells are a measurement and which are the absence of one.
        //
        // A POI below the ZNCC threshold still carries whatever the refinement
        // stopped at. That number is not a displacement -- it is where the
        // iteration ran out -- and letting it into the range is how a map of a
        // well-behaved field ends up uniformly blue: measured on the synthetic
        // sequence at rx=12, 92 failed points out of 1617 set a range of
        // 0.695 … 1.292 around a field whose real values are all 0.84.
        let mut trusted = vec![false; cells];
        for (index, poi) in self.pois.iter().enumerate() {
            let Some(&cell) = self.cells.get(index) else {
                break;
            };
            if cell >= cells {
                continue;
            }
            field[cell] = var.value_of_2d(poi).unwrap_or(f32::NAN);
            trusted[cell] = self.summary.pois.get(index).is_some_and(|row| row.valid);
        }

        // The range is the data's own, computed here rather than through
        // `MapRange::NonZero`. `NonZero` exists for a *sparse* map, where a
        // zero cell means "no POI here" and pinning zero to the bottom keeps
        // the background from setting the scale. This field is dense over the
        // ROI's box -- one value per cell, holes included as NaN -- so there is
        // no zero to protect against, and `NonZero` would report a range of
        // `0.000 .. 0.850` for a field whose values are all between 0.83 and
        // 0.85. A user reading that legend would conclude some point had zero
        // displacement.
        let (min, max) = colour_range(&field, &trusted)
            .ok_or_else(|| format!("`{variable}` 的每个格子都没有值，无法着色"))?;

        let mut rgba = vec![0u8; cells * 4];
        // A constant field has no range to spread over the ramp. `(v - min) / 0`
        // is either a division by zero or a NaN, and both come out as a rainbow
        // of nonsense -- and this is not a corner case: every batch computes the
        // reference frame against itself, where the displacement is zero
        // everywhere by definition.
        let flat = max - min <= flat_span(variable);
        let rgb = if flat {
            None
        } else {
            Some(colorize_map(&field, MapRange::Fixed(min, max), MAP_RAMP))
        };
        let mid = flat.then(|| colorize_map(&[0.5], MapRange::Fixed(0.0, 1.0), MAP_RAMP));

        for (index, &value) in field.iter().enumerate() {
            let dst = &mut rgba[index * 4..index * 4 + 4];
            if value.is_finite() && trusted[index] {
                let colour = match (&rgb, &mid) {
                    (Some(rgb), _) => &rgb[index * 3..index * 3 + 3],
                    (_, Some(mid)) => &mid[..3],
                    _ => continue,
                };
                dst[..3].copy_from_slice(colour);
                dst[3] = 255;
            }
            // A cell with no value, or one whose value is not trustworthy, stays
            // fully transparent: the checkerboard behind the viewport shows
            // through instead of a colour that is in the ramp but not in the
            // data. A hole is the honest picture of "no measurement here", and
            // it is the same idiom the empty viewport already uses.
        }

        Ok(Raster {
            rgba,
            width: grid.nx,
            height: grid.ny,
            min,
            max,
            variable: variable.to_string(),
        })
    }

    /// The map, encoded for the web view.
    pub fn map_png(&self, variable: &str) -> Result<MapImage, String> {
        let raster = self.map_rgba(variable)?;
        Ok(MapImage {
            data: encode_rgba_png(&raster.rgba, raster.width, raster.height)?,
            width: raster.width,
            height: raster.height,
            min: raster.min,
            max: raster.max,
            variable: raster.variable,
        })
    }
}

/// A coloured map, before it becomes a PNG or a file.
#[derive(Debug)]
pub struct Raster {
    /// RGBA, row-major, one pixel per lattice cell. Holes are alpha 0.
    pub rgba: Vec<u8>,
    pub width: usize,
    pub height: usize,
    pub min: f32,
    pub max: f32,
    pub variable: String,
}

/// Every frame of one batch, kept so that a map or a table can be asked for a
/// frame other than the one that finished last.
///
/// The frames are stored, not re-computed: a 600-frame run at 100 ms a frame is
/// a minute of the user's time, and re-running it because they stepped to frame
/// 12 and back would be the worst kind of slow.
#[derive(Debug)]
pub struct Batch {
    pub reference: usize,
    pub grid: Grid,
    pub runs: Vec<Run>,
    /// Whether the user stopped it before `end`. The frames that did finish are
    /// real results, so they are kept rather than thrown away.
    pub cancelled: bool,
    /// Whether the plan that produced this batch computed strain.
    ///
    /// Recorded on the batch rather than read back from the plan in force: the
    /// two are the same today (a parameter change clears the batch), and the
    /// moment they are not, this is the one that is true.
    pub has_strain: bool,
}

/// The small per-frame numbers: everything the timeline and the results list
/// need, and nothing that scales with the POI count.
///
/// A full `RunSummary` carries one row per POI -- 690 of them on a 640x480
/// frame, 288 000 on a 12-megapixel one. Sending all of that for 600 frames
/// would be hundreds of megabytes of JSON to draw a bar chart.
#[derive(Debug, Clone, Serialize)]
pub struct FrameStat {
    pub target: usize,
    pub pois: usize,
    pub valid: usize,
    pub mean_zncc: f32,
    pub min_zncc: f32,
    pub u_range: [f32; 2],
    pub v_range: [f32; 2],
    pub total_ms: f64,
}

impl Batch {
    pub fn run(&self, index: usize) -> Option<&Run> {
        self.runs.iter().find(|r| r.summary.target == index)
    }

    /// The frames a run covered, in order.
    pub fn frames(&self) -> Vec<usize> {
        self.runs.iter().map(|r| r.summary.target).collect()
    }

    pub fn stats(&self) -> Vec<FrameStat> {
        self.runs
            .iter()
            .map(|r| {
                let s = &r.summary;
                FrameStat {
                    target: s.target,
                    pois: s.pois.len(),
                    valid: s.valid,
                    mean_zncc: s.mean_zncc,
                    min_zncc: s.min_zncc,
                    u_range: s.u_range,
                    v_range: s.v_range,
                    total_ms: s.total_ms,
                }
            })
            .collect()
    }
}

/// The narrowest span worth colouring, per variable.
///
/// A map whose span is below the quantity's own resolution is a picture of
/// rounding error. Frame 0 correlated against itself is the case that forces
/// this: the displacement is zero everywhere, the refinement leaves about
/// 1e-5 px of noise, and spreading that over the whole ramp draws a field of
/// structure that does not exist. The numbers are the resolution each quantity
/// is reported at, not a taste call.
fn flat_span(variable: &str) -> f32 {
    match variable {
        // Sub-pixel DIC repeats to about a hundredth of a pixel. The magnitude
        // is a length in the same pixels, so it gets the same floor -- without
        // it a reference frame correlated against itself would spread 1e-5 px
        // of rounding error over the whole ramp.
        "u" | "v" | "magnitude" => 1e-3,
        // ZNCC differences below this are noise in the correlation itself.
        "zncc" => 1e-4,
        // Strains are reported to five decimals.
        _ => 1e-6,
    }
}

/// The range a map's colours span: the trustworthy cells only.
///
/// Returns `None` when nothing is drawable. When *no* cell is trusted the range
/// falls back to every finite cell rather than refusing: a run where every POI
/// failed the threshold is exactly the run whose picture the user needs, and the
/// report already says `有效 0`.
fn colour_range(field: &[f32], trusted: &[bool]) -> Option<(f32, f32)> {
    let span = |skip_untrusted: bool| {
        let mut min = f32::INFINITY;
        let mut max = f32::NEG_INFINITY;
        for (index, &value) in field.iter().enumerate() {
            if !value.is_finite()
                || (skip_untrusted && !trusted.get(index).copied().unwrap_or(false))
            {
                continue;
            }
            min = min.min(value);
            max = max.max(value);
        }
        (min.is_finite() && max.is_finite()).then_some((min, max))
    };

    // Percentiles, not the extremes.
    //
    // A displacement field with a few gross outliers spans far more than the
    // field itself: on a 7056-point map, twenty bad points at +/-3 px against a
    // real range of 0.2 compress everything else into one colour. p1..p99 keeps
    // the outliers off the ramp, where they belong -- they are still drawn, just
    // clipped to the ends. Below a thousand points the percentile is too coarse
    // to mean anything, so the full span is used.
    let mut values: Vec<f32> = field
        .iter()
        .enumerate()
        .filter(|(index, v)| {
            v.is_finite() && trusted.get(*index).copied().unwrap_or(false)
        })
        .map(|(_, v)| *v)
        .collect();
    if values.len() >= 1000 {
        values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let at = |f: f32| values[((values.len() - 1) as f32 * f) as usize];
        let (lo, hi) = (at(0.01), at(0.99));
        if hi - lo > 1e-12 {
            return Some((lo, hi));
        }
    }
    span(true).or_else(|| span(false))
}

/// The legend's stops, taken from the same ramp the map is drawn with.
///
/// Returned as hex strings rather than as a CSS gradient written in JavaScript:
/// a legend that is a second description of the ramp is a legend that will
/// eventually disagree with the picture next to it.
pub fn ramp_hex(steps: usize) -> Vec<String> {
    let steps = steps.max(2);
    let field: Vec<f32> = (0..steps).map(|i| i as f32 / (steps - 1) as f32).collect();
    let rgb = colorize_map(&field, MapRange::Fixed(0.0, 1.0), MAP_RAMP);
    (0..steps)
        .map(|i| {
            format!(
                "#{:02x}{:02x}{:02x}",
                rgb[i * 3],
                rgb[i * 3 + 1],
                rgb[i * 3 + 2]
            )
        })
        .collect()
}

pub(crate) fn encode_rgba_png(
    rgba: &[u8],
    width: usize,
    height: usize,
) -> Result<String, String> {
    use base64::Engine;
    use image::ImageEncoder;

    let mut out = Vec::new();
    image::codecs::png::PngEncoder::new(&mut out)
        .write_image(
            rgba,
            width as u32,
            height as u32,
            image::ExtendedColorType::Rgba8,
        )
        .map_err(|e| e.to_string())?;
    Ok(base64::engine::general_purpose::STANDARD.encode(&out))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan() -> Dic2DPlan {
        Dic2DPlan::default()
    }

    /// The raster cells of a run with no ROI: every cell, in order.
    fn whole(grid: &Grid) -> Vec<usize> {
        (0..grid.nx * grid.ny).collect()
    }

    /// The lattice the window draws on and the lattice the correlator was given
    /// must be the same one, or a POI's pixel in the map is not that POI.
    #[test]
    fn the_grid_holds_exactly_the_points_it_promises() {
        let grid = Grid::for_plan(&plan(), (640, 480)).expect("a 640x480 image holds a grid");
        assert_eq!(grid.pois().len(), grid.nx * grid.ny);
        assert!(grid.nx > 1 && grid.ny > 1);
    }

    /// `auto_grid_bounds` insets by the subset radius plus the interpolant's
    /// border, so a plan whose subset is wider than the image has no grid at
    /// all. That is a refusal, not an empty run.
    #[test]
    fn an_image_too_small_for_one_subset_has_no_grid() {
        assert!(Grid::for_plan(&plan(), (8, 8)).is_none());
    }

    /// The ROI shrinks the lattice and keeps it dense -- that is the property
    /// the colour map depends on, so it is asserted rather than assumed.
    #[test]
    fn a_roi_shrinks_the_lattice_without_punching_holes_in_it() {
        let full = Grid::for_plan(&plan(), (640, 480)).expect("a grid");
        let (x0, y0, step) = (full.x0, full.y0, full.step);

        // A box over the middle four-by-four block of lattice points.
        let roi = RoiRect {
            x0: x0 + 3.0 * step,
            y0: y0 + 2.0 * step,
            x1: x0 + 6.0 * step,
            y1: y0 + 5.0 * step,
        };
        let cut = full.within(roi).expect("four by four points");

        assert_eq!((cut.nx, cut.ny), (4, 4));
        assert_eq!((cut.x0, cut.y0), (x0 + 3.0 * step, y0 + 2.0 * step));
        assert_eq!(cut.pois().len(), cut.nx * cut.ny);
    }

    #[test]
    fn a_roi_covering_the_whole_image_changes_nothing() {
        let full = Grid::for_plan(&plan(), (640, 480)).expect("a grid");
        let everything = RoiRect {
            x0: 0.0,
            y0: 0.0,
            x1: 639.0,
            y1: 479.0,
        };
        assert_eq!(full.within(everything), Some(full));
    }

    /// A ROI between two lattice points selects none of them, and that has to be
    /// a refusal: running it would produce a one-point "map".
    #[test]
    fn a_roi_between_lattice_points_selects_nothing() {
        let full = Grid::for_plan(&plan(), (640, 480)).expect("a grid");
        let sliver = RoiRect {
            x0: full.x0 + full.step * 0.2,
            y0: full.y0,
            x1: full.x0 + full.step * 0.8,
            y1: full.y0 + full.step * 4.0,
        };
        assert!(full.within(sliver).is_none());
    }

    #[test]
    fn the_legend_is_the_ramp_the_map_uses() {
        let ramp = ramp_hex(9);
        assert_eq!(ramp.len(), 9);
        assert!(ramp.iter().all(|c| c.len() == 7 && c.starts_with('#')));
        // The two ends of a Turbo ramp are a dark violet and a dark red, so the
        // legend's first and last stop must differ -- a ramp that came back
        // constant would still pass a "is it hex" check.
        assert_ne!(ramp[0], ramp[8]);
    }

    #[test]
    fn an_unknown_variable_is_refused_by_name() {
        let grid = Grid::for_plan(&plan(), (640, 480)).unwrap();
        let report = hicorr::Dic2DReport {
            pois: grid.pois(),
            stages: Vec::new(),
        };
        let run = Run::new(0, 1, grid, whole(&grid), report, false);
        let error = run.map_png("not_a_variable").unwrap_err();
        assert!(error.contains("not_a_variable"), "got: {error}");
    }

    /// The gate for the whole run: shift an image by a known sub-pixel amount,
    /// correlate it against its original, and read the shift back out of the
    /// same numbers the table and the map are built from.
    ///
    /// This is the S4d gate re-stated for the new front end. It is what makes
    /// "the table says u = 0.75" a claim about the image rather than a claim
    /// about the JSON.
    #[test]
    fn a_known_shift_comes_back_out_of_a_run() {
        let (du, dv) = (0.75f32, -0.4f32);
        let reference = std::sync::Arc::new(hicorr_dic::testutil::speckle_seeded(320, 320, 11));
        let target = std::sync::Arc::new(
            hicorr_dic::testutil::translate_subpixel(&reference, du, dv)
                .expect("the synthetic translation succeeds"),
        );

        let plan = plan();
        let grid = Grid::for_plan(&plan, (320, 320)).expect("a 320x320 image holds a grid");
        let report = hicorr::correlate_2d(reference, target, grid.pois(), &plan)
            .expect("the synthetic pair correlates");
        let run = Run::new(0, 1, grid, whole(&grid), report, false);

        assert!(run.summary.valid > 0, "no POI reached the ZNCC threshold");

        let mean = |pick: fn(&PoiRow) -> f32| {
            let values: Vec<f32> = run
                .summary
                .pois
                .iter()
                .filter(|p| p.valid)
                .map(pick)
                .collect();
            values.iter().sum::<f32>() / values.len() as f32
        };
        let u = mean(|p| p.u);
        let v = mean(|p| p.v);
        assert!((u - du).abs() < 0.02, "u came back as {u}, expected {du}");
        assert!((v - dv).abs() < 0.02, "v came back as {v}, expected {dv}");
    }

    /// The map the window draws has to be the lattice the correlator filled --
    /// one pixel per POI, in the grid's own dimensions -- and it has to be a
    /// real PNG of that size.
    #[test]
    fn the_map_is_the_size_of_the_lattice_and_a_real_png() {
        use base64::Engine;

        let reference = std::sync::Arc::new(hicorr_dic::testutil::speckle_seeded(320, 320, 5));
        let target = std::sync::Arc::new(
            hicorr_dic::testutil::translate_subpixel(&reference, 0.5, 0.25).unwrap(),
        );
        let plan = plan();
        let grid = Grid::for_plan(&plan, (320, 320)).unwrap();
        let report = hicorr::correlate_2d(reference, target, grid.pois(), &plan).unwrap();
        let run = Run::new(0, 1, grid, whole(&grid), report, false);

        let map = run.map_png("u").expect("u is an output variable");
        assert_eq!((map.width, map.height), (grid.nx, grid.ny));
        assert!(map.min < map.max, "a constant map has no range to colour");

        let bytes = base64::engine::general_purpose::STANDARD
            .decode(&map.data)
            .expect("the payload is base64");
        assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n", "not a PNG");
        // IHDR is the first chunk: 8 signature bytes, 4 length, 4 tag, then
        // width and height as big-endian u32.
        let width = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        let height = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
        assert_eq!(
            (width as usize, height as usize),
            (grid.nx, grid.ny),
            "the PNG is not one pixel per POI"
        );
    }

    /// The legend's numbers are the data's numbers.
    ///
    /// A map whose scale is `0.000 .. 0.850` while every value sits between
    /// 0.83 and 0.85 is not a cosmetic problem: it tells the user that some
    /// point has zero displacement, which is false.
    ///
    /// One failed point must not set the colour scale.
    ///
    /// This is the failure the editable plan exposed: at `rx = 12` on the
    /// synthetic sequence, 92 of 1617 POIs fell below the ZNCC threshold and
    /// their garbage `u` widened the range to 0.695 … 1.292 around a field
    /// whose real values are all 0.84 -- which paints the whole map one shade
    /// of blue and makes it look like the run found nothing.
    #[test]
    fn a_failed_point_does_not_set_the_colour_range() {
        let field = [0.84, 0.85, 0.83, 0.9, 0.84];
        let trusted = [true, true, true, false, true];
        assert_eq!(colour_range(&field, &trusted), Some((0.83, 0.85)));
    }

    /// A field where every point failed is still drawable: refusing to draw
    /// hides the evidence, and `有效 0` in the report is the thing to look at.
    #[test]
    fn a_field_with_no_trusted_point_still_has_a_range() {
        let field = [0.2, 0.4];
        let trusted = [false, false];
        assert_eq!(colour_range(&field, &trusted), Some((0.2, 0.4)));
    }

    #[test]
    fn a_field_with_nothing_finite_has_no_range() {
        assert_eq!(colour_range(&[f32::NAN, f32::NAN], &[true, true]), None);
    }

    /// The legend's numbers are the data's numbers.
    ///
    /// This one lost its `#[test]` for a while and had never run. A test that
    /// is not annotated is a comment, so it is back under the harness where it
    /// belongs.
    #[test]
    fn the_reported_range_brackets_the_data() {
        let reference = std::sync::Arc::new(hicorr_dic::testutil::speckle_seeded(320, 320, 3));
        let target = std::sync::Arc::new(
            hicorr_dic::testutil::translate_subpixel(&reference, 0.8, -0.3).unwrap(),
        );
        let plan = plan();
        let grid = Grid::for_plan(&plan, (320, 320)).unwrap();
        let report = hicorr::correlate_2d(reference, target, grid.pois(), &plan).unwrap();
        let run = Run::new(0, 1, grid, whole(&grid), report, false);

        let map = run.map_png("u").expect("u is an output variable");
        let values: Vec<f32> = run
            .summary
            .pois
            .iter()
            .map(|p| p.u)
            .filter(|v| v.is_finite())
            .collect();
        let data_min = values.iter().copied().fold(f32::INFINITY, f32::min);
        let data_max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);

        assert!(
            (map.min - data_min).abs() < 1e-6,
            "min {} vs {data_min}",
            map.min
        );
        assert!(
            (map.max - data_max).abs() < 1e-6,
            "max {} vs {data_max}",
            map.max
        );
        // The synthetic shift is 0.8 px, so a range that starts at zero would
        // mean the scale was pinned rather than measured.
        assert!(
            map.min > 0.5,
            "the scale was pinned to zero: min = {}",
            map.min
        );
    }

    /// SIFT finds keypoints on the synthetic sequence and matches them across a
    /// shift.
    ///
    /// The 初值猜测 = SIFT option is only honest if SIFT works on the images the
    /// app is normally given. Speckle is not a natural scene: it has no corners
    /// in the usual sense, and a detector that finds nothing here would make the
    /// option a button that always errors.
    #[test]
    fn sift_matches_keypoints_across_a_translation() {
        use hicorr::hicorr_sift::{match_features, Sift2D};

        let reference = hicorr_dic::testutil::speckle_seeded(320, 320, 41);
        let target =
            hicorr_dic::testutil::translate_subpixel(&reference, 3.5, -2.0).expect("a shift");

        let detector = Sift2D::new();
        let reference_features = detector.detect(&reference);
        let target_features = detector.detect(&target);
        assert!(
            reference_features.keypoints.len() >= 8,
            "only {} keypoints on speckle",
            reference_features.keypoints.len()
        );

        let pairs = match_features(
            &reference_features.descriptors,
            &target_features.descriptors,
            detector.matching_ratio(),
        );
        assert!(!pairs.is_empty(), "no matches across a 3.5 px shift");

        // The matches must agree with the shift, or the initial guess they seed
        // is worse than the zero it replaces. Median rather than mean: a couple
        // of bad pairs are expected, a systematic offset is not.
        let mut dx: Vec<f32> = pairs
            .iter()
            .map(|(i, j)| target_features.keypoints[*j].x - reference_features.keypoints[*i].x)
            .collect();
        dx.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
        let median = dx[dx.len() / 2];
        assert!(
            (median - 3.5).abs() < 0.5,
            "median dx is {median}, expected about 3.5"
        );
    }

    /// A batch keeps every frame, and hands each one back by its frame number.
    ///
    /// The page asks for one frame at a time; if `run()` returned the wrong one
    /// the table would describe a frame the viewport is not showing, and the
    /// map would disagree with it. `stats()` is the same list, small enough to
    /// draw a timeline from.
    #[test]
    fn a_batch_hands_back_each_frame_by_number() {
        let reference = std::sync::Arc::new(hicorr_dic::testutil::speckle_seeded(320, 320, 13));
        let plan = plan();
        let grid = Grid::for_plan(&plan, (320, 320)).unwrap();

        let mut runs = Vec::new();
        for target in 0..3usize {
            let shift = 0.3 * target as f32;
            let target_image = std::sync::Arc::new(
                hicorr_dic::testutil::translate_subpixel(&reference, shift, 0.0).unwrap(),
            );
            let report =
                hicorr::correlate_2d(reference.clone(), target_image, grid.pois(), &plan).unwrap();
            runs.push(Run::new(0, target, grid, whole(&grid), report, false));
        }
        let batch = Batch {
            reference: 0,
            grid,
            runs,
            cancelled: false,
            has_strain: false,
        };

        assert_eq!(batch.stats().len(), 3);
        assert_eq!(
            batch.stats().iter().map(|s| s.target).collect::<Vec<_>>(),
            vec![0, 1, 2]
        );
        assert_eq!(batch.run(2).map(|r| r.summary.target), Some(2));
        assert!(
            batch.run(7).is_none(),
            "a frame that was not computed has no result"
        );
        // Frame 0 is the reference against itself: zero shift, perfect match.
        let first = &batch.stats()[0];
        assert!(first.valid > 0);
        assert!(first.mean_zncc > 0.99, "got {}", first.mean_zncc);
    }

    /// A field that is the same everywhere is one colour, not a rainbow.
    ///
    /// Every batch computes the reference frame against itself, so this is the
    /// first map of every run: displacement zero at every POI. Spreading
    /// `(v - min) / 0` over the ramp produced a noise picture that looked like a
    /// measurement and was an artefact of the range being degenerate.
    #[test]
    fn a_constant_field_is_one_colour() {
        use base64::Engine;

        let reference = std::sync::Arc::new(hicorr_dic::testutil::speckle_seeded(320, 320, 17));
        let plan = plan();
        let grid = Grid::for_plan(&plan, (320, 320)).unwrap();
        let report =
            hicorr::correlate_2d(reference.clone(), reference, grid.pois(), &plan).unwrap();
        let run = Run::new(0, 0, grid, whole(&grid), report, false);
        let map = run.map_png("u").expect("u is an output variable");

        // The two ends are not bit-identical -- the refinement leaves ~1e-5 px
        // of noise -- but they are the same number at any resolution a DIC
        // measurement has.
        assert!(
            (map.max - map.min).abs() < 1e-3,
            "frame 0 against itself spans {} px",
            map.max - map.min
        );

        let bytes = base64::engine::general_purpose::STANDARD
            .decode(&map.data)
            .expect("base64");
        let decoded = image::load_from_memory(&bytes).expect("a PNG").to_rgba8();
        let mut colours = std::collections::HashSet::new();
        for pixel in decoded.pixels().filter(|p| p[3] > 0) {
            colours.insert([pixel[0], pixel[1], pixel[2]]);
        }
        assert_eq!(
            colours.len(),
            1,
            "a constant field came back with {} colours",
            colours.len()
        );
    }

    /// A ROI that is not a rectangle leaves cells nobody measured, and those

    /// cells have to come back transparent.
    ///
    /// This is the whole reason the raster is the grid's and not the POI list's.
    /// If the map were built from `pois` alone, an ellipse would be stretched
    /// over its bounding box and the corners -- never measured -- would be
    /// painted with the colour of whatever happened to be first in the list.
    #[test]
    fn a_round_roi_leaves_transparent_cells_in_the_map() {
        use crate::roi::{Roi, RoiShape};
        use base64::Engine;

        let reference = std::sync::Arc::new(hicorr_dic::testutil::speckle_seeded(320, 320, 7));
        let target = std::sync::Arc::new(
            hicorr_dic::testutil::translate_subpixel(&reference, 0.4, 0.2).unwrap(),
        );
        let plan = plan();
        let full = Grid::for_plan(&plan, (320, 320)).expect("a grid");
        let roi = Roi::new(RoiShape::Ellipse {
            cx: 160.0,
            cy: 160.0,
            rx: 90.0,
            ry: 70.0,
        });

        let grid = full
            .within(roi.bounds((320, 320)))
            .expect("the bounding box holds lattice points");
        let (pois, cells): (Vec<_>, Vec<_>) = grid
            .pois()
            .into_iter()
            .enumerate()
            .filter(|(_, p)| roi.contains(p.location.x, p.location.y))
            .map(|(index, poi)| (poi, index))
            .unzip();
        assert!(
            cells.len() < grid.nx * grid.ny,
            "the ellipse kept the whole bounding box, so this test proves nothing"
        );
        assert!(!cells.is_empty(), "the ellipse kept nothing");

        let report = hicorr::correlate_2d(reference, target, pois, &plan).unwrap();
        let run = Run::new(0, 1, grid, cells, report, false);
        let map = run.map_png("u").expect("u is an output variable");

        let bytes = base64::engine::general_purpose::STANDARD
            .decode(&map.data)
            .expect("base64");
        let decoded = image::load_from_memory(&bytes).expect("a PNG").to_rgba8();
        assert_eq!(decoded.dimensions(), (grid.nx as u32, grid.ny as u32));

        let transparent = decoded.pixels().filter(|p| p[3] == 0).count();
        let measured = run.summary.pois.len();
        // Every cell is either painted or transparent -- no third state.
        assert_eq!(transparent + measured, grid.nx * grid.ny);
        assert!(
            transparent > 0,
            "the ellipse's box corners came out painted"
        );
        // The first cell of the raster is a box corner, so it is outside the
        // ellipse. If the map were built from the POI list it would be the
        // first measurement instead.
        assert_eq!(
            decoded.get_pixel(0, 0)[3],
            0,
            "the top-left corner is outside the ellipse"
        );
    }
}
