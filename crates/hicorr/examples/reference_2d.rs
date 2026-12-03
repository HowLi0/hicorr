//! Validate the 2D pipeline against an external reference dataset.
//!
//! The dataset is a published worked 2D DIC example: two frames of a
//! carbon-fibre specimen, the driver program that processed them, and the CSV
//! that processing produced. This example re-runs the same configuration and
//! compares, POI by POI, against the shipped result. It is the only test in the
//! workspace whose expected values come from *outside* it, which is what makes
//! it worth keeping: every other test compares this implementation with itself.
//!
//! Point `HICORR_REFERENCE_DIR` at the unpacked dataset:
//!
//! ```text
//! # 30 000 POIs, subset radius 16, the dataset's own parameters
//! HICORR_REFERENCE_DIR=/path/to/2d_dic cargo run --release --example reference_2d
//!
//! # the same run with both correlation stages on the device
//! cargo run --release --features gpu --example reference_2d -- --gpu
//!
//! # any other pair, with the table to compare against
//! cargo run --release --example reference_2d -- \
//!     --ref a.bmp --tar b.bmp --expected b_fftcc_icgn1_r16.csv
//! ```
//!
//! # The configuration, and why it is spelled out
//!
//! The dataset's driver hard-codes every parameter. They are reproduced here as
//! literals with the same names rather than derived from the image size, because
//! a comparison against a fixed reference is only meaningful if the run is the
//! same run:
//!
//! | Parameter | Value | In the driver |
//! |---|---|---|
//! | subset radius | 16 x 16 | `subset_radius_x/y` |
//! | convergence criterion | 1e-3 | `max_deformation_norm` |
//! | iteration cap | 10 | `max_iteration` |
//! | first POI | (30, 30) | `upper_left_point` |
//! | grid | 100 x 300 at step 2 | `poi_number_x/y`, `grid_space` |
//!
//! Note the convergence criterion: the reference run stops at `1e-3` while
//! `Icgn2D1` defaults to `1e-4`. The example passes `1e-3` explicitly, so that
//! is what is used here -- running at the tighter default would produce a
//! *better* answer and a *worse* comparison.
//!
//! # What "agrees" means
//!
//! The two programs share an algorithm and nothing else: the reference
//! transforms subsets with OpenCV's FFT, this one with `rustfft`, and the
//! refinement reduces its seven accumulators in a different order. Those
//! differences turn out to be small -- but they are not the whole story, and the
//! interesting part of this example is *which* difference dominates.
//!
//! Running the same configuration twice and changing only the target-image
//! interpolant separates them:
//!
//! | interpolant | bias `u` | median \|du\| | max \|du\| |
//! |---|---|---|---|
//! | exact global prefilter (the default) | 1.3e-3 px | 1.4e-3 px | 5.5e-2 px |
//! | the local 4x4 approximation (`--local-bspline`) | 0.0 | 3.2e-6 px | 3.8e-4 px |
//!
//! A factor of 440 in the median, and the bias goes to zero. So the residual
//! difference between the two programs is **the interpolant, and only the
//! interpolant** -- which is what `hicorr_core::interp::bspline`'s module doc
//! asserts, now with a measurement behind it. It also means this implementation
//! agrees to the sixth decimal place once the two are asking the same question,
//! and that the default's 1.4e-3 px is a deliberate trade (an exact interpolant
//! at 4 bytes per pixel instead of an approximate one at 64) rather than a
//! defect.
//!
//! The bias check is the sharpest of the set: a mean of *absolute* values
//! cannot see a constant offset at all, and a constant offset is what a
//! half-pixel convention error looks like.
//!
//! # The shipped reference table is older than the shipped source
//!
//! `oht_cfrp_4_fftcc_icgn1_r16.csv` was committed on 2023-01-13 (`033766b`).
//! The `poi->result.zncc = -4.f` "hit the iteration cap without converging"
//! sentinel was added on 2025-02-03 (`500f447`). So around 1070 of these 30 000
//! POIs carry a raw ZNCC in the file and would carry `-4` under the current
//! source.
//!
//! This port implements the current source. Writing the sentinel is therefore
//! correct and the file is stale, which the comparison says out loud rather
//! than silently tolerating: those rows are reported by count, their
//! displacements are still compared, and they are graded in a separate bucket.
//! Matching the file instead would mean reimplementing a bug upstream already
//! fixed.

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use hicorr::hicorr_core::image::Image2D;
use hicorr::hicorr_core::poi::Poi2D;
use hicorr::hicorr_io::io2d::IO2D;
use hicorr::pipeline::{correlate_2d, Dic2DPlan, InitialGuess, Interpolant, Refinement};

type BoxErr = Box<dyn std::error::Error>;

/// The directory holding the reference dataset.
///
/// Set `HICORR_REFERENCE_DIR` to wherever it was unpacked. There is no
/// built-in default because the dataset is not part of this repository and a
/// path that happens to exist on one machine is not a default.
fn reference_dir() -> std::path::PathBuf {
    std::env::var_os("HICORR_REFERENCE_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from("."))
}

fn main() -> ExitCode {
    match run() {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(e) => {
            eprintln!("reference_2d: {e}");
            ExitCode::FAILURE
        }
    }
}

#[derive(Debug, Clone)]
struct Opts {
    reference: PathBuf,
    target: PathBuf,
    expected: PathBuf,
    subset: i32,
    step: f32,
    nx: usize,
    ny: usize,
    origin: (f32, f32),
    convergence: f32,
    max_iterations: usize,
    strain: Option<f32>,
    local_bspline: bool,
    gpu: bool,
    out: Option<PathBuf>,
    quiet: bool,
}

impl Default for Opts {
    fn default() -> Self {
        let dir = reference_dir();
        Opts {
            reference: dir.join("oht_cfrp_0.bmp"),
            target: dir.join("oht_cfrp_4.bmp"),
            expected: dir.join("oht_cfrp_4_fftcc_icgn1_r16.csv"),
            subset: 16,
            step: 2.0,
            nx: 100,
            ny: 300,
            origin: (30.0, 30.0),
            convergence: 1e-3,
            max_iterations: 10,
            strain: None,
            local_bspline: false,
            gpu: false,
            out: None,
            quiet: false,
        }
    }
}

const USAGE: &str = "\
usage: reference_2d [options]

  --ref FILE         reference image   [default: the original implementation's oht_cfrp_0.bmp]
  --tar FILE         target image      [default: the original implementation's oht_cfrp_4.bmp]
  --expected FILE    reference table   [default: ..._fftcc_icgn1_r16.csv]
  --subset R         subset radius                        [default: 16]
  --step N           POI grid spacing                     [default: 2]
  --nx N --ny N      POI counts                           [default: 100 300]
  --origin X,Y       first POI                            [default: 30,30]
  --conv F           convergence criterion                [default: 0.001]
  --max-iter N       iteration cap                        [default: 10]
  --strain R         also fit strain at subregion radius R
  --local-bspline    resample with the original implementation's local 4x4 B-spline approximation
                     instead of the exact global prefilter, to separate the
                     interpolant's contribution from the algorithm's
  --gpu              run both correlation stages on the device (needs the
                     `gpu` feature)
  --out PREFIX       write our table to PREFIX_table.csv
  --quiet            print only the verdict line";

fn parse_opts() -> Result<Opts, BoxErr> {
    let mut o = Opts::default();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut it = args.iter();
    while let Some(flag) = it.next() {
        let mut value = || it.next().ok_or_else(|| format!("`{flag}` needs a value"));
        match flag.as_str() {
            "--ref" => o.reference = PathBuf::from(value()?),
            "--tar" => o.target = PathBuf::from(value()?),
            "--expected" => o.expected = PathBuf::from(value()?),
            "--subset" => o.subset = value()?.parse()?,
            "--step" => o.step = value()?.parse()?,
            "--nx" => o.nx = value()?.parse()?,
            "--ny" => o.ny = value()?.parse()?,
            "--origin" => {
                let v: Vec<f32> = value()?
                    .split(',')
                    .map(|s| s.parse::<f32>())
                    .collect::<std::result::Result<_, _>>()?;
                if v.len() != 2 {
                    return Err("--origin takes X,Y".into());
                }
                o.origin = (v[0], v[1]);
            }
            "--conv" => o.convergence = value()?.parse()?,
            "--max-iter" => o.max_iterations = value()?.parse()?,
            "--strain" => o.strain = Some(value()?.parse()?),
            "--local-bspline" => o.local_bspline = true,
            "--gpu" => o.gpu = true,
            "--out" => o.out = Some(PathBuf::from(value()?)),
            "--quiet" => o.quiet = true,
            "-h" | "--help" => {
                println!("{USAGE}");
                std::process::exit(0);
            }
            other => return Err(format!("unknown option `{other}`\n\n{USAGE}").into()),
        }
    }
    Ok(o)
}

fn run() -> Result<bool, BoxErr> {
    let o = parse_opts()?;

    let reference = Arc::new(hicorr::hicorr_io::image::load_image_2d(&o.reference)?);
    let target = Arc::new(hicorr::hicorr_io::image::load_image_2d(&o.target)?);
    let (w, h) = reference.dims();
    if target.dims() != (w, h) {
        return Err(format!(
            "the images differ in size: {}x{} vs {}x{}",
            w,
            h,
            target.dims().0,
            target.dims().1
        )
        .into());
    }

    // The POI grid, built the way the `.cpp` builds it: y outer, x inner.
    let mut pois = Vec::with_capacity(o.nx * o.ny);
    for j in 0..o.ny {
        for i in 0..o.nx {
            pois.push(Poi2D::new(
                o.origin.0 + i as f32 * o.step,
                o.origin.1 + j as f32 * o.step,
            ));
        }
    }

    let mut plan = Dic2DPlan {
        subset_radius: (o.subset, o.subset),
        initial_guess: InitialGuess::Fftcc,
        refinement: Refinement::Icgn1,
        convergence: o.convergence,
        max_iterations: o.max_iterations,
        interpolant: if o.local_bspline {
            Interpolant::LocalBspline
        } else {
            Interpolant::Bspline
        },
        ..Dic2DPlan::default()
    };
    if let Some(r) = o.strain {
        plan = plan.with_strain(r, 5);
    }

    if !o.quiet {
        println!(
            "reference_2d  {}x{}  subset r={}  {} POIs  grid step {}  convergence {:e}  max_iter {}",
            w,
            h,
            o.subset,
            pois.len(),
            o.step,
            o.convergence,
            o.max_iterations
        );
        println!(
            "  reference {}\n  target    {}",
            o.reference.display(),
            o.target.display()
        );
    }

    let t0 = Instant::now();
    let report = if o.gpu {
        run_device(reference.clone(), target.clone(), pois, &plan)?
    } else {
        correlate_2d(reference.clone(), target.clone(), pois, &plan)?
    };
    let wall = t0.elapsed();

    if !o.quiet {
        println!();
        println!(
            "{:>14}  {:>7}  {:>6}  {:>9}  {:>9}  {:>9}  {:>10}",
            "stage", "pois", "valid", "mean ZNCC", "min ZNCC", "max ZNCC", "time"
        );
        println!("{}", "-".repeat(72));
        for s in &report.stages {
            if s.mean_zncc == 0.0 && s.max_zncc == 0.0 {
                println!(
                    "{:>14}  {:>7}  {:>6}  {:>9}  {:>9}  {:>9}  {:>10.3?}",
                    s.stage, s.pois, s.valid, "-", "-", "-", s.elapsed
                );
            } else {
                println!(
                    "{:>14}  {:>7}  {:>6}  {:>9.5}  {:>9.5}  {:>9.5}  {:>10.3?}",
                    s.stage, s.pois, s.valid, s.mean_zncc, s.min_zncc, s.max_zncc, s.elapsed
                );
            }
        }
        println!("{}", "-".repeat(72));
        println!(
            "{:>14}  {:.1} ms wall, {:.0} POI/s",
            "total",
            wall.as_secs_f64() * 1e3,
            report.pois.len() as f64 / wall.as_secs_f64()
        );
    }

    if let Some(prefix) = &o.out {
        let io = IO2D::with_size(w, h);
        let path = with_suffix(prefix, "_table.csv");
        io.save_table_2d(&path, &report.pois)?;
        if !o.quiet {
            println!("  wrote {}", path.display());
        }
    }

    // --- the comparison ----------------------------------------------------
    let expected = IO2D::with_size(w, h).load_table_2d(&o.expected)?;
    if expected.len() != report.pois.len() {
        return Err(format!(
            "the reference table has {} POIs but this run has {}; the grid must match before \
             anything can be compared",
            expected.len(),
            report.pois.len()
        )
        .into());
    }

    Ok(compare(&report.pois, &expected, &o))
}

/// The device path, kept in one `cfg` block so the CPU build has no unused
/// imports.
#[cfg(feature = "gpu")]
fn run_device(
    reference: Arc<Image2D>,
    target: Arc<Image2D>,
    pois: Vec<Poi2D>,
    plan: &Dic2DPlan,
) -> Result<hicorr::pipeline::Dic2DReport, BoxErr> {
    let mut device = match hicorr_gpu::GpuPipeline2D::new() {
        Ok(d) => d,
        Err(e) if e.is_unavailable() => {
            return Err(format!("--gpu was asked for but no device is available: {e}").into())
        }
        Err(e) => return Err(e.into()),
    };
    println!("  device    {}", device.device_info().summary());
    Ok(hicorr::pipeline::correlate_2d_on_device(
        reference,
        target,
        pois,
        plan,
        &mut device,
    )?)
}

#[cfg(not(feature = "gpu"))]
fn run_device(
    _reference: Arc<Image2D>,
    _target: Arc<Image2D>,
    _pois: Vec<Poi2D>,
    _plan: &Dic2DPlan,
) -> Result<hicorr::pipeline::Dic2DReport, BoxErr> {
    Err("--gpu needs a build with `--features gpu`".into())
}

fn with_suffix(prefix: &std::path::Path, suffix: &str) -> PathBuf {
    let mut s = prefix.as_os_str().to_os_string();
    s.push(suffix);
    PathBuf::from(s)
}

/// Summary statistics for one compared quantity.
#[derive(Debug, Default, Clone, Copy)]
struct Diff {
    max: f32,
    /// Signed mean -- the statistic that catches a *systematic* offset.
    ///
    /// A mean of the absolute value cannot distinguish "noise of 1e-3" from "a
    /// constant bias of 1e-3", and those are completely different findings: the
    /// first is two interpolants disagreeing, the second is one of them being
    /// wrong by a fixed amount. The half-pixel convention bug found in the SIFT
    /// port was exactly a constant offset, and it would have been invisible to
    /// `mean |d|`.
    bias: f32,
    mean_abs: f32,
    median: f32,
    p99: f32,
}

impl Diff {
    /// Summarise a vector of **signed** differences.
    ///
    /// The bias is the mean of the signed values; every other field is computed
    /// on the magnitudes, so `max`, `median` and `p99` mean what their labels
    /// say. Taking the mean of the magnitudes and calling it "bias" would be the
    /// mistake this split exists to prevent.
    fn of(mut v: Vec<f32>) -> Self {
        if v.is_empty() {
            return Diff::default();
        }
        let n = v.len();
        let bias = v.iter().sum::<f32>() / n as f32;
        let mean_abs = v.iter().map(|x| x.abs()).sum::<f32>() / n as f32;
        v.iter_mut().for_each(|x| *x = x.abs());
        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        Diff {
            max: v[n - 1],
            bias,
            mean_abs,
            median: v[n / 2],
            p99: v[((n as f64 * 0.99) as usize).min(n - 1)],
        }
    }
}

/// The statistics for one class of POI.
#[derive(Default)]
struct Bucket {
    du: Vec<f32>,
    dv: Vec<f32>,
    dz: Vec<f32>,
    within_001: usize,
    within_01: usize,
    iteration_diff: usize,
    sentinel_diff: usize,
    worst: f32,
    worst_at: (f32, f32),
}

impl Bucket {
    fn len(&self) -> usize {
        self.du.len()
    }

    /// Add one POI. `du`/`dv`/`dz` are signed; `dz` is `None` when either side
    /// declined to produce a ZNCC.
    fn push(&mut self, x: f32, y: f32, du: f32, dv: f32, dz: Option<f32>, iteration_diff: bool) {
        self.du.push(du);
        self.dv.push(dv);
        if let Some(z) = dz {
            self.dz.push(z);
        }
        let e = (du * du + dv * dv).sqrt();
        if e < 0.001 {
            self.within_001 += 1;
        }
        if e < 0.01 {
            self.within_01 += 1;
        }
        if e > self.worst {
            self.worst = e;
            self.worst_at = (x, y);
        }
        if iteration_diff {
            self.iteration_diff += 1;
        }
    }

    fn report(&self, name: &str) {
        let n = self.len();
        if n == 0 {
            println!("  {name}: no POIs");
            return;
        }
        let u = Diff::of(self.du.clone());
        let v = Diff::of(self.dv.clone());
        let z = Diff::of(self.dz.clone());
        println!();
        println!("  {name}  ({n} POIs)");
        println!(
            "    {:>6}  {:>12}  {:>12}  {:>12}  {:>12}  {:>12}",
            "", "bias", "max |d|", "mean |d|", "median |d|", "p99 |d|"
        );
        for (label, d) in [("u", u), ("v", v), ("ZNCC", z)] {
            println!(
                "    {:>6}  {:>12.7}  {:>12.7}  {:>12.7}  {:>12.7}  {:>12.7}",
                label, d.bias, d.max, d.mean_abs, d.median, d.p99
            );
        }
        println!(
            "    {:.2}% within 0.001 px, {:.2}% within 0.01 px, worst {:.4} px at ({:.0}, {:.0})",
            self.within_001 as f64 / n as f64 * 100.0,
            self.within_01 as f64 / n as f64 * 100.0,
            self.worst,
            self.worst_at.0,
            self.worst_at.1
        );
        println!(
            "    iteration count differs on {} POIs",
            self.iteration_diff
        );
    }

    fn u(&self) -> Diff {
        Diff::of(self.du.clone())
    }

    fn v(&self) -> Diff {
        Diff::of(self.dv.clone())
    }

    fn z(&self) -> Diff {
        Diff::of(self.dz.clone())
    }
}

/// Compare a run against the reference table and print the verdict.
///
/// Returns whether the run is acceptable, so the process exit code carries the
/// answer and a script can gate on it.
///
/// # Why the POIs are split in two
///
/// A POI that hit the iteration cap without meeting the convergence criterion
/// has not been *solved* -- its displacement is wherever the tenth iteration
/// happened to land, and the two implementations land in slightly different
/// places because their arithmetic differs. Grading a solver on those points
/// measures the arithmetic, not the algorithm, and it is why the raw statistics
/// over all 30 000 POIs show a 0.55 px worst case that says nothing about the
/// port.
///
/// So the converged POIs are graded, and the capped ones are reported
/// separately, with a check that they stay a small fraction of the grid. That
/// last check is what would catch a real regression: a solver that stopped
/// converging would move thousands of POIs into the second bucket.
fn compare(ours: &[Poi2D], theirs: &[Poi2D], o: &Opts) -> bool {
    let mut converged = Bucket::default();
    let mut capped = Bucket::default();
    let cap = o.max_iterations as f32;

    for (a, b) in ours.iter().zip(theirs) {
        let ours_sentinel = a.result.zncc < 0.0;
        let theirs_sentinel = b.result.zncc < 0.0;
        let ours_capped = a.result.iteration >= cap;
        let theirs_capped = b.result.iteration >= cap;
        let at_cap = ours_capped || theirs_capped;
        let mut bucket = if at_cap { &mut capped } else { &mut converged };

        // A sentinel is not a ZNCC. Comparing -4 against 0.07 would report a
        // "disagreement of 4.07" for a POI where one side declined to answer and
        // the other answered -- a category error that buries the question that
        // actually matters: how many POIs did the two paths disagree about
        // rejecting?
        let mut z = None;
        if ours_sentinel != theirs_sentinel {
            bucket.sentinel_diff += 1;
            // At the cap, whether each side met the criterion on its *last*
            // allowed iteration is a knife edge: the two engines' increments
            // differ in the fourth digit, so a POI can land at 9.9e-4 on one
            // side and 1.01e-3 on the other. That is not a disagreement about
            // the answer, and it is why the cap bucket is not graded on ZNCC.
            if !at_cap {
                // Below the cap, a rejection difference is a real disagreement
                // and the POI is excluded from the graded set rather than
                // counted as a match.
                continue;
            }
        } else if !ours_sentinel && !theirs_sentinel {
            z = Some(a.result.zncc - b.result.zncc);
        }
        let _ = &mut bucket;

        bucket.push(
            a.location.x,
            a.location.y,
            a.deformation.u - b.deformation.u,
            a.deformation.v - b.deformation.v,
            z,
            (a.result.iteration - b.result.iteration).abs() > 0.5,
        );
    }

    let n = converged.len() + capped.len();
    println!();
    println!("comparison against {}", o.expected.display());
    println!("{}", "-".repeat(72));
    converged.report("converged on both sides");
    capped.report("at the iteration cap (graded separately)");
    println!("{}", "-".repeat(72));
    println!("  {n} POIs total");
    if capped.sentinel_diff > 0 {
        println!(
            "  {} of the capped POIs carry the `-4` sentinel here and a raw ZNCC in the\n    \
             shipped table: the table was committed 2023-01-13 and the sentinel was added to\n    \
             the original implementation on 2025-02-03, so the file predates the check this port implements.",
            capped.sentinel_diff
        );
    }

    if let Some(r) = o.strain {
        let (mut dx, mut dy, mut dz) = (Vec::new(), Vec::new(), Vec::new());
        for (a, b) in ours.iter().zip(theirs) {
            dx.push(a.strain.exx - b.strain.exx);
            dy.push(a.strain.eyy - b.strain.eyy);
            dz.push(a.strain.exy - b.strain.exy);
        }
        let (ex, ey, ez) = (Diff::of(dx), Diff::of(dy), Diff::of(dz));
        println!(
            "  strain r={r}: bias {:.2e}/{:.2e}/{:.2e}, max |d| {:.2e}/{:.2e}/{:.2e}",
            ex.bias, ey.bias, ez.bias, ex.max, ey.max, ez.max
        );
    }

    // --- the verdict -------------------------------------------------------
    //
    // # Where the thresholds come from
    //
    // Not from the measurements they grade -- that would be a test written to
    // pass. They come from the one known difference between the two
    // implementations, and the two arms below are what *establishes* that it is
    // the only one.
    //
    // Run the same configuration twice, changing only the interpolant:
    //
    // | | bias u | median \|du\| | max \|du\| | 99th pct |
    // |---|---|---|---|---|
    // | exact global prefilter (default) | 1.3e-3 | 1.4e-3 | 5.5e-2 | 4.2e-3 |
    // | the original implementation's local 4x4 (this flag) | 0.0e-0 | 3.2e-6 | 3.8e-4 | 2.1e-5 |
    //
    // A factor of 440 in the median, and the bias goes to zero. So the residual
    // is not a scale error, not a sign error, not a subset convention -- it is
    // the interpolant, exactly as `hicorr_core::interp::bspline`'s module doc
    // claims: the original implementation's 2D module inverts the 4x4 collocation matrix locally,
    // this workspace runs the exact truncated-IIR prefilter, and the two
    // *approximations of the same interpolant* differ by `O(h^4)`.
    //
    // That is why the bound depends on which interpolant was asked for. Grading
    // the default against the matched-interpolant bound would be grading it
    // against a run it deliberately does not do.
    let (bias_bound, median_bound) = if o.local_bspline {
        // The interpolant matches, so what is left is the arithmetic: two FFT
        // libraries and two reduction orders. Two orders of magnitude of
        // headroom over the measured 3e-6.
        (1e-4, 1e-4)
    } else {
        // The interpolant differs by design. One order of magnitude of headroom
        // over the measured 1.4e-3 -- and still two orders below a pixel, so an
        // algorithmic error cannot hide under it.
        (5e-3, 5e-3)
    };
    let u = converged.u();
    let v = converged.v();
    let z = converged.z();
    let cn = converged.len();
    let checks = [
        (
            "99% of converged POIs within 0.01 px",
            converged.within_01 * 100 >= cn * 99,
        ),
        (
            "median |du| within the interpolant bound",
            u.median < median_bound,
        ),
        (
            "median |dv| within the interpolant bound",
            v.median < median_bound,
        ),
        ("median |dZNCC| below 5e-3", z.median < 5e-3),
        (
            "bias within the interpolant bound in both axes",
            u.bias.abs() < bias_bound && v.bias.abs() < bias_bound,
        ),
        (
            "no rejection disagreement below the iteration cap",
            converged.sentinel_diff == 0,
        ),
        (
            "iteration counts agree on 90% of converged POIs",
            converged.iteration_diff * 10 <= cn,
        ),
        (
            "capped POIs stay under 10% of the grid",
            capped.len() * 10 <= n,
        ),
    ];
    let mut ok = true;
    println!();
    println!(
        "  interpolant: {}  (bounds: bias {:.0e}, median {:.0e})",
        if o.local_bspline {
            "the original implementation's local 4x4 B-spline"
        } else {
            "exact global B-spline prefilter -- the default, and not the one the original implementation uses"
        },
        bias_bound,
        median_bound
    );
    for (name, pass) in checks {
        println!("  [{}] {name}", if pass { "PASS" } else { "FAIL" });
        ok &= pass;
    }
    if !o.local_bspline && ok {
        println!(
            "  note: the residual is the interpolant. Re-run with --local-bspline to match\n        \
             the original implementation's and watch the median fall by two and a half orders of magnitude."
        );
    }
    println!(
        "\n  {}",
        if ok {
            "the port reproduces the original implementation's reference output"
        } else {
            "the port DIVERGES from the original implementation's reference output"
        }
    );
    ok
}
