//! What each subcommand does.
//!
//! This module is the only place that knows the CLI's jobs are "load, plan,
//! correlate, write".  It uses the facade crate exactly as an application
//! would, which is the point: if something here needs an awkward workaround,
//! the facade is missing an API.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use hicorr::pipeline::{
    correlate_2d, correlate_2d_global, correlate_3d, Dic2DPlan, Dic2DReport, Dvc3DPlan,
    Dvc3DReport, StageReport,
};
use hicorr_core::error::{CorrError, Result};
use hicorr_core::poi::{grid_poi_2d, grid_poi_3d, Poi2D, Poi3D};
use hicorr_io::csv::Delimiter;
use hicorr_io::image as img;
use hicorr_io::{ColorMap, MapRange, NumberFormat, OutputVariable, TableOptions, IO2D, IO3D};

use crate::args::{
    radii2d, radii3d, strain_config, Cli, Dic2dArgs, Dvc3dArgs, OutputArgs, PoiSource2D,
    PoiSource3D,
};

// ---------------------------------------------------------------------------
// Reporting
// ---------------------------------------------------------------------------

/// Print one line per stage.
///
/// Goes to `stdout` rather than `stderr` because it is the command's result
/// summary, not a diagnostic -- and it is the only thing a user sees when
/// `--map` is not used.
fn print_stages(stages: &[StageReport]) {
    println!(
        "{:>8}  {:>7}  {:>6}  {:>9}  {:>9}  {:>9}  {:>10}",
        "stage", "pois", "valid", "mean ZNCC", "min ZNCC", "max ZNCC", "time"
    );
    for s in stages {
        if s.mean_zncc == 0.0 && s.min_zncc == 0.0 && s.max_zncc == 0.0 {
            // The feature and strain stages produce no ZNCC.
            println!(
                "{:>8}  {:>7}  {:>6}  {:>9}  {:>9}  {:>9}  {:>10.3?}",
                s.stage, s.pois, s.valid, "-", "-", "-", s.elapsed
            );
        } else {
            println!(
                "{:>8}  {:>7}  {:>6}  {:>9.5}  {:>9.5}  {:>9.5}  {:>10.3?}",
                s.stage, s.pois, s.valid, s.mean_zncc, s.min_zncc, s.max_zncc, s.elapsed
            );
        }
    }

    // Without this, the fftcc row looks like a field full of bad points.
    //
    // Matched by prefix rather than equality because a device run names its
    // stages `fftcc-device` / `icgn1-device`: the engine is part of the name,
    // the scheme is the prefix, and only the scheme decides how a row reads.
    let is_guess = |name: &str| name.starts_with("fftcc");
    let has_guess = stages.iter().any(|s| is_guess(s.stage));
    let has_refined = stages
        .iter()
        .any(|s| !is_guess(s.stage) && s.stage != "feature" && s.stage != "strain");
    if has_guess && has_refined {
        println!(
            "note: the fftcc row is a *circular* correlation peak, diluted by the part of each"
        );
        println!(
            "      subset that wraps around, so it reads lower than the refined rows for the very"
        );
        println!(
            "      same points. Compare a column down the table, never a row across it. The fftcc"
        );
        println!("      `valid` count means \"produced a number\", not \"scored well\".");
    }
}

/// Warn about the two failure modes a user can act on, without being noisy
/// about a run that is fine.
/// Write `<prefix>_<var>.svg`: a filled contour map with iso-lines.
///
/// The raster is built at the POI spacing, and a sample with no POI within one
/// and a half spacings is left empty -- so a hole in the ROI stays a hole rather
/// than being smeared over by the interpolation.
/// Write a self-contained HTML report.
///
/// One file, no external references: the contour map is inlined as SVG, and the
/// stylesheet is a `<style>` block. That is what makes it something a user can
/// email, and it is also what makes "print to PDF" work without a PDF writer in
/// this crate.
fn write_report(
    path: &std::path::Path,
    args: &Dic2dArgs,
    plan: &Dic2DPlan,
    report: &Dic2DReport,
    dims: (usize, usize),
    contour_svg: Option<&str>,
) -> Result<()> {
    let mut html = String::new();
    html.push_str(
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">\
         <title>hicorr 2D DIC report</title><style>\
         body{font:14px/1.5 system-ui,-apple-system,Segoe UI,sans-serif;margin:2rem;color:#111}\
         h1{font-size:1.4rem;margin:0 0 .2rem} h2{font-size:1.05rem;margin:2rem 0 .5rem}\
         table{border-collapse:collapse;margin:.5rem 0}\
         th,td{border:1px solid #ccc;padding:.25rem .6rem;text-align:right}\
         th{background:#f4f4f4;text-align:left} td:first-child,th:first-child{text-align:left}\
         .note{color:#555;font-size:.9rem} .big{font-size:1.1rem;font-weight:600}\
         figure{margin:1rem 0} svg{max-width:100%;height:auto;border:1px solid #ddd}\
         </style></head><body>",
    );
    html.push_str("<h1>2D DIC report</h1>");
    html.push_str(&format!(
        "<p class=\"note\">{} &rarr; {} &middot; {}&times;{} px</p>",
        args.reference.display(),
        args.target.display(),
        dims.0,
        dims.1
    ));

    html.push_str("<h2>Result</h2><table>");
    html.push_str(&format!(
        "<tr><th>POIs</th><td>{}</td></tr>",
        report.pois.len()
    ));
    html.push_str(&format!(
        "<tr><th>Valid</th><td>{}</td></tr>",
        report.valid_count()
    ));
    html.push_str(&format!(
        "<tr><th>Total time</th><td>{:?}</td></tr>",
        report.total_elapsed()
    ));
    html.push_str("</table>");

    if let Some(u) = report.strain_uncertainty() {
        let us = |v: f32| v * 1e6;
        html.push_str("<h2>Strain uncertainty</h2>");
        html.push_str("<p class=\"note\">Standard error of the fitted strain, from each                        neighbourhood's own residual. Two values closer than 2.8&times;                        these are not distinguishable at 95%.</p><table>");
        html.push_str("<tr><th></th><th>exx</th><th>eyy</th><th>exy</th></tr>");
        html.push_str(&format!(
            "<tr><th>Median</th><td>{:.1}</td><td>{:.1}</td><td>{:.1}</td></tr>",
            us(u.median[0]),
            us(u.median[1]),
            us(u.median[2])
        ));
        html.push_str(&format!(
            "<tr><th>Worst</th><td>{:.1}</td><td>{:.1}</td><td>{:.1}</td></tr>",
            us(u.worst[0]),
            us(u.worst[1]),
            us(u.worst[2])
        ));
        html.push_str("</table><p class=\"note\">Values in microstrain.</p>");
    }

    html.push_str("<h2>Stages</h2><table>");
    html.push_str(
        "<tr><th>Stage</th><th>POIs</th><th>Valid</th><th>Rejected</th>\
         <th>Mean ZNCC</th><th>Time</th></tr>",
    );
    for s in &report.stages {
        let zncc = if s.mean_zncc > 0.0 {
            format!("{:.4}", s.mean_zncc)
        } else {
            "&ndash;".into()
        };
        html.push_str(&format!(
            "<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{:?}</td></tr>",
            s.stage, s.pois, s.valid, s.rejected, zncc, s.elapsed
        ));
    }
    html.push_str("</table>");

    html.push_str("<h2>Parameters</h2><table>");
    html.push_str(&format!(
        "<tr><th>Subset radius</th><td>{} &times; {}</td></tr>",
        plan.subset_radius.0, plan.subset_radius.1
    ));
    html.push_str(&format!(
        "<tr><th>Refinement</th><td>{}</td></tr>",
        plan.refinement.name()
    ));
    html.push_str(&format!(
        "<tr><th>Interpolant</th><td>{}</td></tr>",
        plan.interpolant.name()
    ));
    html.push_str(&format!(
        "<tr><th>Subset shape</th><td>{}</td></tr>",
        plan.subset_shape.name()
    ));
    html.push_str(&format!(
        "<tr><th>Convergence</th><td>{:.1e} / {} iterations</td></tr>",
        plan.convergence, plan.max_iterations
    ));
    html.push_str(&format!(
        "<tr><th>ZNCC threshold</th><td>{:.3}</td></tr>",
        plan.zncc_threshold
    ));
    if let Some(s) = &plan.strain {
        html.push_str(&format!(
            "<tr><th>Strain</th><td>{} ({}), VSG {:.0} px</td></tr>",
            s.mode.name(),
            match s.description {
                hicorr::hicorr_dic::strain::StrainDescription::Lagrangian => "Lagrangian",
                hicorr::hicorr_dic::strain::StrainDescription::Eulerian => "Eulerian",
            },
            s.vsg_px()
        ));
    }
    html.push_str("</table>");

    if let Some(svg) = contour_svg {
        html.push_str("<h2>Contour</h2><figure>");
        html.push_str(svg);
        html.push_str("</figure>");
    }

    html.push_str("</body></html>\n");
    std::fs::write(path, html).map_err(|e| {
        CorrError::Other(format!("writing {}: {e}", path.display()))
    })
}

/// Build the contour SVG for a variable, without writing it.
///
/// Split from the writer so the report can embed the same drawing rather than
/// producing a second one: two renderings of one field is how a report ends up
/// disagreeing with the file it is supposed to describe.
fn contour_svg_for(pois: &[Poi2D], name: &str, levels: usize) -> Result<String> {
    let var = OutputVariable::from_name(name).ok_or_else(|| {
        CorrError::Other(format!(
            "unknown contour variable `{name}`; run `hicorr info` for the list"
        ))
    })?;
    let mut x0 = f32::INFINITY;
    let mut y0 = f32::INFINITY;
    let mut x1 = f32::NEG_INFINITY;
    let mut y1 = f32::NEG_INFINITY;
    for p in pois {
        x0 = x0.min(p.x());
        y0 = y0.min(p.y());
        x1 = x1.max(p.x());
        y1 = y1.max(p.y());
    }
    if !(x1 > x0 && y1 > y0) {
        return Err(CorrError::Other(
            "a contour needs at least two POIs with different positions".into(),
        ));
    }
    // The lattice spacing, from the median nearest-neighbour gap: taken from the
    // field rather than from the run settings, because after a re-reference the
    // settings no longer describe where the points are.
    let spacing = lattice_spacing(pois).unwrap_or((x1 - x0).max(y1 - y0) / 64.0);
    let width = (((x1 - x0) / spacing).round() as usize + 1).clamp(2, 4096);
    let height = (((y1 - y0) / spacing).round() as usize + 1).clamp(2, 4096);
    let grid = hicorr::hicorr_dic::contour::rasterize(
        pois,
        |p| var.value_of_2d(p).unwrap_or(f32::NAN),
        [x0, y0],
        width,
        height,
        spacing,
        1.5 * spacing,
    );
    Ok(grid.to_svg(levels.max(1), 4.0))
}

/// The median nearest-neighbour distance of a POI set, in pixels.
fn lattice_spacing(pois: &[Poi2D]) -> Option<f32> {
    if pois.len() < 2 {
        return None;
    }
    // A sample of the queue rather than all of it: the spacing is a property of
    // the lattice, and a hundred points describe it as well as a hundred
    // thousand would.
    let stride = (pois.len() / 100).max(1);
    let mut gaps: Vec<f32> = Vec::new();
    for p in pois.iter().step_by(stride) {
        let mut best = f32::INFINITY;
        for q in pois {
            let d = (q.x() - p.x()).hypot(q.y() - p.y());
            if d > 1e-3 && d < best {
                best = d;
            }
        }
        if best.is_finite() {
            gaps.push(best);
        }
    }
    if gaps.is_empty() {
        return None;
    }
    gaps.sort_by(f32::total_cmp);
    Some(gaps[gaps.len() / 2])
}

/// Print the strain field's error bars, or say why there are none.
///
/// Printed as microstrain because that is the unit a strain map is read in, and
/// because a figure in `1e-5` is a figure nobody compares against anything.
fn print_strain_uncertainty(u: Option<hicorr_core::poi::StrainUncertainty>) {
    match u {
        Some(u) => {
            let us = |v: f32| v * 1e6;
            println!(
                "strain uncertainty over {} points: median {:.1}/{:.1}/{:.1} ue, worst {:.1}/{:.1}/{:.1} ue (exx/eyy/exy)",
                u.points,
                us(u.median[0]),
                us(u.median[1]),
                us(u.median[2]),
                us(u.worst[0]),
                us(u.worst[1]),
                us(u.worst[2])
            );
            println!(
                "      a difference smaller than 2.8x these is not a measurement: that is the 95% interval"
            );
        }
        None => println!("strain uncertainty: not available (no fit, or no declared noise level)"),
    }
}

fn warn_about_rejections(stages: &[StageReport]) {
    for s in stages {
        if s.rejected == 0 {
            continue;
        }
        let hint = match s.stage {
            n if n.starts_with("fftcc") => {
                "the displacement may exceed the subset, or the POIs are too close to the edge"
            }
            "feature" => "increase the neighbour search radius or add keypoints",
            _ => "the POIs may be too close to the edge, or the initial guess too far off",
        };
        eprintln!(
            "note: {} rejected {} of {} POIs; {}",
            s.stage, s.rejected, s.pois, hint
        );
    }
}

// ---------------------------------------------------------------------------
// Output configuration
// ---------------------------------------------------------------------------

/// A filename-safe form of a variable's name (`r1r2 ZNCC` -> `r1r2_ZNCC`).
fn slug(name: &str) -> String {
    name.chars()
        .map(|c| if c.is_whitespace() { '_' } else { c })
        .collect()
}

/// `prefix` + `suffix`, keeping the directory the user gave.
fn with_suffix(prefix: &Path, suffix: &str) -> PathBuf {
    let mut s = prefix.as_os_str().to_os_string();
    s.push(suffix);
    PathBuf::from(s)
}

/// Apply the shared `--delimiter/--precision/--shortest/--no-trailing-delimiter`
/// options.
fn number_format(o: &OutputArgs) -> NumberFormat {
    if o.shortest {
        NumberFormat::Shortest
    } else {
        NumberFormat::Fixed(o.precision)
    }
}

fn delimiter(o: &OutputArgs) -> Result<Delimiter> {
    Delimiter::new(o.delimiter.clone()).map_err(|e| CorrError::Other(format!("--delimiter: {e}")))
}

/// The output settings the flags describe, as one value.
///
/// The same type the D-020 dialog builds, which is what makes the S5
/// consistency gate ("the CSV the UI exports is byte-identical to what
/// `hicorr-cli dic2d` writes") a statement about one value rather than about
/// two lists of field names that have to be kept in step by hand. See
/// [`TableOptions`] and `docs/ui/03-backend-binding.md` §S5.
fn table_options(o: &OutputArgs) -> Result<TableOptions> {
    Ok(TableOptions {
        delimiter: delimiter(o)?,
        number_format: number_format(o),
        trailing_delimiter: !o.no_trailing_delimiter,
        // The command line has no `--no-header`, so this is always the default.
        // Written out rather than left to `..Default::default()` so that a
        // future flag has one obvious place to land, and so that this struct
        // literal stays a complete statement of what the CLI writes.
        header: true,
    })
}

/// Resolve every `--map` name up front, so a typo is reported before any
/// correlation work is done.
fn map_variables(o: &OutputArgs) -> Result<Vec<OutputVariable>> {
    o.map
        .iter()
        .map(|name| {
            OutputVariable::from_name(name).ok_or_else(|| {
                CorrError::Other(format!(
                    "unknown map variable `{name}`; run `hicorr info` for the list"
                ))
            })
        })
        .collect()
}

/// Write `<prefix>_table.csv` plus one CSV (and optionally PNG) per map.
fn write_outputs_2d(
    o: &OutputArgs,
    pois: &[Poi2D],
    dims: (usize, usize),
    variables: &[OutputVariable],
) -> Result<()> {
    let mut io = IO2D::with_size(dims.0, dims.1);
    io.set_table_options(table_options(o)?);

    let table = with_suffix(&o.output, "_table.csv");
    io.save_table_2d(&table, pois)?;
    println!("wrote {}", table.display());

    for &var in variables {
        let stem = slug(var.name());
        let path = with_suffix(&o.output, &format!("_{stem}.csv"));
        io.save_map_2d(&path, pois, var)?;
        println!("wrote {}", path.display());

        if o.map_image {
            let field = io.map_field_2d(pois, var)?;
            let image = with_suffix(&o.output, &format!("_{stem}.png"));
            img::save_map_as_image_with(
                &image,
                &field,
                dims.0,
                dims.1,
                MapRange::Full,
                ColorMap::Viridis,
            )?;
            println!("wrote {}", image.display());
        }
    }
    Ok(())
}

/// The volumetric counterpart of [`write_outputs_2d`].
///
/// `--map-image` is not offered: a 3D map is a volume, and flattening it to one
/// PNG would have to pick a projection the user did not ask for.  Write the CSV
/// and slice it downstream.
fn write_outputs_3d(
    o: &OutputArgs,
    pois: &[Poi3D],
    dims: (usize, usize, usize),
    variables: &[OutputVariable],
) -> Result<()> {
    let mut io = IO3D::with_size(dims.0, dims.1, dims.2);
    io.set_table_options(table_options(o)?);

    let table = with_suffix(&o.output, "_table.csv");
    io.save_table_3d(&table, pois)?;
    println!("wrote {}", table.display());

    for &var in variables {
        let path = with_suffix(&o.output, &format!("_{}.csv", slug(var.name())));
        io.save_map_3d(&path, pois, var)?;
        println!("wrote {}", path.display());
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// POI construction
// ---------------------------------------------------------------------------

/// Turn a plan's auto bounds into a grid, or explain why the image is too small.
///
/// The bounds themselves come from the plan ([`Dic2DPlan::auto_grid_bounds`]),
/// not from here: "where may a POI sit" is a property of the subset and the
/// interpolator, and a browser page driving the same plan has to place the same
/// grid.  This function only turns them into a `Vec`.
fn auto_grid_2d(plan: &Dic2DPlan, dims: (usize, usize), step: f32) -> Result<Vec<Poi2D>> {
    let (rx, _) = plan.subset_radius;
    let Some((x0, x1, y0, y1)) = plan.auto_grid_bounds(dims) else {
        return Err(CorrError::Other(format!(
            "a {}x{} image cannot hold a subset of radius {rx} at any position",
            dims.0, dims.1
        )));
    };
    let pois = grid_poi_2d(x0, x1, step, y0, y1, step);
    println!(
        "built a grid of {} points over x {x0}..={x1}, y {y0}..={y1}",
        pois.len()
    );
    Ok(pois)
}

fn build_pois_2d(src: &PoiSource2D, plan: &Dic2DPlan, dims: (usize, usize)) -> Result<Vec<Poi2D>> {
    if let Some(path) = &src.poi {
        let points = IO2D::new().load_point_2d(path)?;
        println!("loaded {} points from {}", points.len(), path.display());
        return Ok(points.into_iter().map(Poi2D::from).collect());
    }
    if src.grid.is_some() {
        let [x0, x1, sx, y0, y1, sy] = src.grid().map_err(CorrError::Other)?;
        let pois = grid_poi_2d(x0, x1, sx, y0, y1, sy);
        println!("built a grid of {} points", pois.len());
        return Ok(pois);
    }
    let step = src
        .auto_grid
        .expect("clap's group guarantees exactly one POI source");
    if !(step.is_finite() && step > 0.0) {
        return Err(CorrError::Other(format!(
            "--auto-grid step must be positive, got {step}"
        )));
    }
    auto_grid_2d(plan, dims, step)
}

fn build_pois_3d(
    src: &PoiSource3D,
    plan: &Dvc3DPlan,
    dims: (usize, usize, usize),
) -> Result<Vec<Poi3D>> {
    if let Some(path) = &src.poi {
        let points = IO3D::new().load_point_3d(path)?;
        println!("loaded {} points from {}", points.len(), path.display());
        return Ok(points.into_iter().map(Poi3D::from).collect());
    }
    if src.grid.is_some() {
        let [x0, x1, sx, y0, y1, sy, z0, z1, sz] = src.grid().map_err(CorrError::Other)?;
        let pois = grid_poi_3d(x0, x1, sx, y0, y1, sy, z0, z1, sz);
        println!("built a grid of {} points", pois.len());
        return Ok(pois);
    }
    let step = src
        .auto_grid
        .expect("clap's group guarantees exactly one POI source");
    if !(step.is_finite() && step > 0.0) {
        return Err(CorrError::Other(format!(
            "--auto-grid step must be positive, got {step}"
        )));
    }
    let (rx, _, _) = plan.subset_radius;
    let Some((x0, x1, y0, y1, z0, z1)) = plan.auto_grid_bounds(dims) else {
        return Err(CorrError::Other(format!(
            "a {}x{}x{} volume cannot hold a subset of radius {rx} at any position",
            dims.0, dims.1, dims.2
        )));
    };
    let pois = grid_poi_3d(x0, x1, step, y0, y1, step, z0, z1, step);
    println!(
        "built a grid of {} points over x {x0}..={x1}, y {y0}..={y1}, z {z0}..={z1}",
        pois.len()
    );
    Ok(pois)
}

/// Load the two keypoint lists for `--guess feature`.
fn load_keypoints(
    paths: &[PathBuf],
) -> Result<(
    Vec<hicorr_core::point::Point2D>,
    Vec<hicorr_core::point::Point2D>,
)> {
    let io = IO2D::new();
    let reference = io.load_point_2d(&paths[0])?;
    let target = io.load_point_2d(&paths[1])?;
    if reference.len() != target.len() {
        return Err(CorrError::Other(format!(
            "{} has {} keypoints but {} has {}",
            paths[0].display(),
            reference.len(),
            paths[1].display(),
            target.len()
        )));
    }
    println!("loaded {} keypoint pairs", reference.len());
    Ok((reference, target))
}

// ---------------------------------------------------------------------------
// The commands
// ---------------------------------------------------------------------------

/// `hicorr plan`: the default correlation plan, as JSON.
///
/// Deliberately the *default* rather than the flags' plan: a subcommand has no
/// flags to describe, and a template is what a script needs. `--plan` then reads
/// whatever the script edited.
pub fn plan() -> Result<()> {
    let text = serde_json::to_string_pretty(&Dic2DPlan::default())
        .map_err(|e| CorrError::Other(format!("serialising the plan: {e}")))?;
    println!("{text}");
    Ok(())
}

/// `hicorr dic2d`.
pub fn dic2d(args: &Dic2dArgs, quiet: bool) -> Result<()> {
    let (rx, ry) = radii2d(&args.subset).ok_or_else(|| {
        CorrError::Other(format!(
            "--subset takes one or two radii, got {} values",
            args.subset.len()
        ))
    })?;

    // A plan file replaces every flag below it. The two are not merged: a
    // partial merge is a configuration nobody can reason about, and the file is
    // written by `--print-plan` precisely so that it is complete.
    let mut plan = if let Some(path) = &args.plan {
        let text = std::fs::read_to_string(path).map_err(|e| {
            CorrError::Other(format!("reading plan {}: {e}", path.display()))
        })?;
        serde_json::from_str::<Dic2DPlan>(&text).map_err(|e| {
            CorrError::Other(format!("parsing plan {}: {e}", path.display()))
        })?
    } else {
    Dic2DPlan {
        subset_radius: (rx, ry),
        initial_guess: args.guess.into(),
        refinement: args.refine.into(),
        interpolant: args.interpolant.into(),
        subset_shape: args.shape.into(),
        convergence: args.convergence,
        max_iterations: args.max_iterations,
        zncc_threshold: args.zncc,
        // Off unless `--outliers` asks for it: a rejected point is written
        // with a negative ZNCC sentinel, and a script reading the table expects
        // a row's score to be its correlation score unless the correlation
        // failed.
        outliers: (args.outliers > 0.0).then(|| hicorr_dic::outlier::OutlierConfig {
            sigma: args.outliers,
            ..Default::default()
        }),
        strain: None,
        feature_keypoints: None,
        // D-050's 并行处理 POI switch, left on: the command line's way to ask
        // for one thread is `--threads 1`, which sizes the pool. The plan's flag
        // is the stricter one -- it skips rayon entirely -- and it is here for
        // the dialog and for a caller replaying a run under a debugger.
        parallel: true,
        // One pair per invocation: there is no previous frame to seed from, and
        // no sequence to re-reference.
        temporal_seed: false,
        refresh_every: None,
        // The command line has no adaptive switch: it runs one pair and there
        // is no sequence for a fallback to be adaptive about.
        auto_guess: false,
    }
    };
    if args.plan.is_none() {
    if let Some(radius) = args.strain {
        plan.strain = Some(strain_config(
            radius,
            args.strain_neighbors,
            args.strain_description,
            args.strain_approximation,
            args.strain_mode,
        ));
    }
    if let Some(paths) = &args.keypoints {
        let (reference, target) = load_keypoints(paths)?;
        // Assigning the pairs would leave `initial_guess` alone; the builder
        // sets it, so use the builder.
        plan = plan.with_feature_keypoints(reference, target);
    }
    }

    // Reject a bad configuration before loading images.
    plan.validate()?;

    let variables = map_variables(&args.output)?;

    let reference = Arc::new(img::load_image_2d(&args.reference)?);
    let target = Arc::new(img::load_image_2d(&args.target)?);
    let dims = reference.dims();
    println!(
        "reference {}: {} x {}",
        args.reference.display(),
        dims.0,
        dims.1
    );

    let pois = build_pois_2d(&args.pois, &plan, dims)?;
    let report: Dic2DReport = if let Some(element_size) = args.global {
        // The global mode replaces the whole per-POI chain: the mesh is the
        // unknown, and the strain is its derivative rather than a neighbourhood
        // fit. `--subset`, `--refine`, `--shape`, `--interpolant` and
        // `--strain-mode` therefore do not apply, and saying so beats silently
        // ignoring them.
        use crate::args::{RefineArg, ShapeArg, StrainModeArg};
        for (name, given) in [
            ("--refine", args.refine != RefineArg::Icgn1),
            ("--shape", args.shape != ShapeArg::Rect),
            ("--strain-mode", args.strain_mode != StrainModeArg::LocalFit),
        ] {
            if given {
                eprintln!("note: {name} does not apply to --global and was ignored");
            }
        }
        let global = hicorr::hicorr_global::GlobalPlan {
            smoothing: args.global_smoothing,
            ..Default::default()
        };
        correlate_2d_global(reference, target, pois, element_size, global)?
    } else if args.gpu {
        correlate_2d_on_device(reference, target, pois, &plan, !quiet)?
    } else {
        correlate_2d(reference, target, pois, &plan)?
    };

    if !quiet {
        print_stages(&report.stages);
        print_strain_uncertainty(report.strain_uncertainty());
    }
    warn_about_rejections(&report.stages);
    println!(
        "{} of {} POIs valid, {:?} total",
        report.valid_count(),
        report.pois.len(),
        report.total_elapsed()
    );

    let mut contour_svg = None;
    if let Some(name) = &args.contour {
        let svg = contour_svg_for(&report.pois, name, args.contour_levels)?;
        let path = with_suffix(&args.output.output, &format!("_{}.svg", slug(name)));
        std::fs::write(&path, &svg)
            .map_err(|e| CorrError::Other(format!("writing {}: {e}", path.display())))?;
        println!("wrote {}", path.display());
        contour_svg = Some(svg);
    }
    if let Some(path) = &args.report {
        write_report(path, args, &plan, &report, dims, contour_svg.as_deref())?;
        println!("wrote {}", path.display());
    }
    write_outputs_2d(&args.output, &report.pois, dims, &variables)
}

/// `hicorr dvc3d`.
pub fn dvc3d(args: &Dvc3dArgs, quiet: bool) -> Result<()> {
    let (rx, ry, rz) = radii3d(&args.subset).ok_or_else(|| {
        CorrError::Other(format!(
            "--subset takes one or three radii, got {} values",
            args.subset.len()
        ))
    })?;

    let mut plan = Dvc3DPlan {
        subset_radius: (rx, ry, rz),
        convergence: args.convergence,
        max_iterations: args.max_iterations,
        zncc_threshold: args.zncc,
        strain: None,
        // See `dic2d` above.
        parallel: true,
    };
    if let Some(radius) = args.strain {
        plan.strain = Some(strain_config(
            radius,
            args.strain_neighbors,
            args.strain_description,
            args.strain_approximation,
            args.strain_mode,
        ));
    }
    plan.validate()?;

    let variables = map_variables(&args.output)?;

    let reference = Arc::new(img::load_volume(&args.reference)?);
    let target = Arc::new(img::load_volume(&args.target)?);
    let dims = reference.dims();
    println!(
        "reference {}: {} x {} x {}",
        args.reference.display(),
        dims.0,
        dims.1,
        dims.2
    );

    let pois = build_pois_3d(&args.pois, &plan, dims)?;
    let report: Dvc3DReport = correlate_3d(reference, target, pois, &plan)?;

    if !quiet {
        print_stages(&report.stages);
    }
    warn_about_rejections(&report.stages);
    println!(
        "{} of {} POIs valid, {:?} total",
        report.valid_count(),
        report.pois.len(),
        report.total_elapsed()
    );

    write_outputs_3d(&args.output, &report.pois, dims, &variables)
}

/// `hicorr info`.
pub fn info() -> Result<()> {
    println!("hicorr {}", hicorr::VERSION);
    println!(
        "hicorr-core {} / hicorr-dic {} / hicorr-io {} / hicorr-stereo {}",
        hicorr_core::VERSION,
        hicorr_dic::VERSION,
        hicorr_io::VERSION,
        hicorr_stereo::VERSION,
    );
    println!("threads: {}", rayon::current_num_threads());
    println!("simd: {}", hicorr_core::simd::backend());
    println!();
    println!("refinement schemes (--refine):");
    for (name, note) in [
        (
            "icgn1",
            "inverse-compositional Gauss-Newton, first order (default)",
        ),
        ("icgn2", "IC-GN, second-order shape function"),
        ("iclm1", "IC Levenberg-Marquardt, first order"),
        ("iclm2", "IC Levenberg-Marquardt, second order"),
        ("nr1", "forward-additive Newton-Raphson (legacy)"),
        ("none", "keep the integer-pixel guess"),
    ] {
        println!("  {name:<6} {note}");
    }
    println!();
    println!("initial guesses (--guess):");
    for (name, note) in [
        ("fftcc", "frequency-domain cross-correlation (default)"),
        ("none", "keep the deformation already in the POI file"),
        ("feature", "affine fit to --keypoints correspondences"),
    ] {
        println!("  {name:<8} {note}");
    }
    println!();
    println!("map variables (--map):");
    for var in OutputVariable::ALL {
        println!("  {:<12} {}", var.name(), var.code());
    }
    println!();
    println!("volume formats accepted by dvc3d --reference/--target:");
    println!("  <dir>/          a directory of image slices, sorted by name");
    println!("  *.tif/*.tiff    a multi-page TIFF");
    println!("  *.bin           raw little-endian f32, header = dim_x, dim_y, dim_z (u32)");
    Ok(())
}

/// Entry point used by `main`, so the CLI can apply global options once.
pub fn run(cli: &Cli) -> Result<()> {
    if let Some(n) = cli.threads {
        if n == 0 {
            return Err(CorrError::Other("--threads must be at least 1".into()));
        }
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build_global()
            .map_err(|e| CorrError::Other(format!("could not set the thread count: {e}")))?;
    }
    match &cli.command {
        crate::args::Command::Dic2d(args) => dic2d(args, cli.quiet),
        crate::args::Command::Dvc3d(args) => dvc3d(args, cli.quiet),
        crate::args::Command::Info => info(),
        crate::args::Command::Plan => plan(),
    }
}

/// The 2D run with both correlation stages on the device.
///
/// # Why the device is opened here and not in `main`
///
/// Opening it costs tens of milliseconds and several hundred megabytes of
/// device memory, so it is worth paying once for a batch of image pairs. The
/// CLI processes exactly one pair per invocation, so there is nothing to reuse
/// it across -- but a caller embedding `commands::dic2d` in a loop should hoist
/// a [`hicorr_gpu::GpuPipeline2D`] out instead of calling this.
///
/// The `gpu`-less arm is the whole body rather than a shared tail, because with
/// the feature off the tail would be unreachable and the compiler says so.
#[cfg(feature = "gpu")]
fn correlate_2d_on_device(
    reference: Arc<hicorr_core::image::Image2D>,
    target: Arc<hicorr_core::image::Image2D>,
    pois: Vec<Poi2D>,
    plan: &Dic2DPlan,
    announce: bool,
) -> Result<Dic2DReport> {
    let mut device = hicorr_gpu::GpuPipeline2D::new()
        .map_err(|e| CorrError::Other(format!("--gpu was asked for, but {e}")))?;
    if announce {
        println!("device {}", device.device_info().summary());
    }
    // The first kernel launch in a process costs ~110 ms (the driver JITs the
    // PTX), and every launch after it costs microseconds. Paying it here rather
    // than inside the first stage is what makes the stage table readable: a
    // cold run otherwise reports `fftcc-device` at 175 ms against a warm 21 ms
    // for identical work. Reported on its own line so the total still adds up.
    let warm = device.warm_up()?;
    if announce {
        println!(
            "device warm-up {:.1?} (one-time; per-stage times below exclude it)",
            warm
        );
    }
    let report =
        hicorr::pipeline::correlate_2d_on_device(reference, target, pois, plan, &mut device)?;
    // The cuFFT plans are built by the facade, once the POIs are known, because
    // a plan is keyed on the batch size as well as the shape -- so the warm-up
    // above cannot build them. That puts a one-time ~100 ms outside every stage
    // in the table, which is exactly the kind of cost that makes a timing look
    // like it does not add up. Reported on its own line, and only when there was
    // one: on every call after the first the plans are cached and this is zero.
    if announce {
        let plans = device.plan_build_time();
        if !plans.is_zero() {
            println!(
                "device cuFFT plans {:.1?} (one-time; per-stage times below exclude it)",
                plans
            );
        }
    }
    Ok(report)
}

#[cfg(not(feature = "gpu"))]
fn correlate_2d_on_device(
    _reference: Arc<hicorr_core::image::Image2D>,
    _target: Arc<hicorr_core::image::Image2D>,
    _pois: Vec<Poi2D>,
    _plan: &Dic2DPlan,
    _announce: bool,
) -> Result<Dic2DReport> {
    Err(CorrError::Other(
        "--gpu needs a build with the `gpu` feature; this binary has no device code in it".into(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slugs_are_filename_safe() {
        assert_eq!(slug("u"), "u");
        assert_eq!(slug("r1r2 ZNCC"), "r1r2_ZNCC");
        assert_eq!(slug("convergence"), "convergence");
    }

    #[test]
    fn suffixes_keep_the_directory() {
        assert_eq!(
            with_suffix(Path::new("out/run1"), "_table.csv"),
            PathBuf::from("out/run1_table.csv")
        );
        assert_eq!(
            with_suffix(Path::new("/tmp/x"), "_u.csv"),
            PathBuf::from("/tmp/x_u.csv")
        );
    }

    /// The auto grid must stay inside the band the interpolators accept.
    ///
    /// The bounds themselves are the facade's
    /// ([`Dic2DPlan::auto_grid_bounds`]); what this pins is that the CLI's grid
    /// really is built from them, and that the margin is what the docs claim.
    #[test]
    fn auto_grid_stays_inside_the_interpolator_border() {
        let plan = Dic2DPlan::with_subset(20, 20);
        // radius 20 -> margin 20 + 20 + 2 = 42
        let (x0, x1, y0, y1) = plan.auto_grid_bounds((640, 480)).unwrap();
        assert_eq!((x0, x1), (42.0, 597.0));
        assert_eq!((y0, y1), (42.0, 437.0));

        let pois = auto_grid_2d(&plan, (640, 480), 8.0).unwrap();
        assert!(pois.iter().all(|p| p.x() >= 42.0 && p.x() <= 597.0));
        assert!(pois.iter().all(|p| p.y() >= 42.0 && p.y() <= 437.0));
        assert!(!pois.is_empty());
    }

    #[test]
    fn auto_grid_reports_a_hopeless_image() {
        // A 32x32 image cannot hold a radius-20 subset.
        let plan = Dic2DPlan::with_subset(20, 20);
        assert!(plan.auto_grid_bounds((32, 32)).is_none());
        let err = auto_grid_2d(&plan, (32, 32), 4.0).unwrap_err();
        assert!(err.to_string().contains("cannot hold"), "{err}");
    }

    #[test]
    fn an_unknown_map_variable_is_reported_by_name() {
        let o = OutputArgs {
            output: PathBuf::from("x"),
            map: vec!["nope".into()],
            map_image: false,
            delimiter: ",".into(),
            precision: 8,
            shortest: false,
            no_trailing_delimiter: false,
        };
        let err = map_variables(&o).unwrap_err().to_string();
        assert!(err.contains("unknown map variable `nope`"), "{err}");
        assert!(err.contains("hicorr info"), "{err}");
    }

    #[test]
    fn map_variables_resolve_by_name_and_code() {
        let o = OutputArgs {
            output: PathBuf::from("x"),
            map: vec!["u".into(), "ZNCC".into(), "4".into()],
            map_image: false,
            delimiter: ",".into(),
            precision: 8,
            shortest: false,
            no_trailing_delimiter: false,
        };
        assert_eq!(
            map_variables(&o).unwrap(),
            vec![OutputVariable::U, OutputVariable::Zncc, OutputVariable::Exx]
        );
    }

    #[test]
    fn an_empty_delimiter_is_reported() {
        let o = OutputArgs {
            output: PathBuf::from("x"),
            map: vec![],
            map_image: false,
            delimiter: String::new(),
            precision: 8,
            shortest: false,
            no_trailing_delimiter: false,
        };
        assert!(delimiter(&o).is_err());
    }

    #[test]
    fn shortest_overrides_the_precision() {
        let mut o = OutputArgs {
            output: PathBuf::from("x"),
            map: vec![],
            map_image: false,
            delimiter: ",".into(),
            precision: 3,
            shortest: true,
            no_trailing_delimiter: false,
        };
        assert_eq!(number_format(&o), NumberFormat::Shortest);
        o.shortest = false;
        assert_eq!(number_format(&o), NumberFormat::Fixed(3));
    }
}
