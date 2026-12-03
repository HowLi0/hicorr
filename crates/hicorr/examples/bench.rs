//! A benchmark harness for the correlation pipelines.
//!
//! Run it in release mode; the workspace's `[profile.release]` turns on fat LTO,
//! one codegen unit and `-C target-cpu=native`, all of which the hot kernels
//! depend on:
//!
//! ```text
//! # the synthetic 30 000-POI case
//! cargo run --release --example bench -- dic2d
//!
//! # a real specimen: point HICORR_REFERENCE_DIR at the unpacked dataset
//! cargo run --release --example bench -- dic2d \
//!     --ref   $HICORR_REFERENCE_DIR/oht_cfrp_0.bmp \
//!     --tar   $HICORR_REFERENCE_DIR/oht_cfrp_4.bmp
//!
//! # a 64^3 volume, 6^3 grid
//! cargo run --release -p hicorr --example bench -- dvc3d --size 64 --grid 8 --subset 16
//! ```
//!
//! # What it reports
//!
//! One row per stage, with the **minimum** of `--samples` runs as the headline
//! number. A minimum is the right statistic for this kind of work: the noise is
//! all upward (scheduler preemption, cache eviction by another process, a
//! frequency dip), so the fastest observed run is the closest estimate of what
//! the code costs. The median is printed next to it so a bimodal result -- which
//! means the machine is contended and the measurement cannot be trusted -- is
//! obvious rather than hidden.
//!
//! # Options
//!
//! | flag | meaning |
//! |---|---|
//! | `--ref FILE` `--tar FILE` | real images; otherwise a synthetic pair is made |
//! | `--size N` | synthetic image edge, or volume edge (default 280x900 for 2D) |
//! | `--grid STEP` | POI grid spacing in pixels (default 2) |
//! | `--subset R` | subset radius (default 16) |
//! | `--refine NAME` | `icgn1`, `icgn2`, `iclm1`, `iclm2`, `nr1`, `none` |
//! | `--strain R` | enable the strain stage with this subregion radius |
//! | `--samples N` | timed runs (default 7) |
//! | `--warmup N` | untimed runs first (default 2) |
//! | `--threads N` | worker threads (default: all logical cores) |
//! | `--csv FILE` | append one row per stage, for tracking across commits |

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Duration, Instant};

use hicorr::hicorr_core::error::{CorrError, Result};
use hicorr::hicorr_core::image::Image2D;
use hicorr::hicorr_core::poi::{grid_poi_2d, grid_poi_3d, Poi2D};
use hicorr::pipeline::{correlate_2d, correlate_3d, Dic2DPlan, Dvc3DPlan, Refinement};
use hicorr_dic::testutil::{speckle_3d, speckle_seeded, translate_subpixel, translate_subpixel_3d};

type BoxErr = Box<dyn std::error::Error>;

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("bench: {e}");
            ExitCode::FAILURE
        }
    }
}

// ---------------------------------------------------------------------------
// Options
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct Opts {
    command: String,
    reference: Option<PathBuf>,
    target: Option<PathBuf>,
    size: Option<usize>,
    grid: f32,
    subset: i32,
    refine: String,
    strain: Option<f32>,
    samples: usize,
    warmup: usize,
    threads: Option<usize>,
    csv: Option<PathBuf>,
    /// Also run the refinement stage on a CUDA device and report the whole
    /// pipeline against the CPU one.
    gpu: bool,
}

impl Default for Opts {
    fn default() -> Self {
        Opts {
            command: String::new(),
            reference: None,
            target: None,
            size: None,
            grid: 2.0,
            subset: 16,
            refine: "icgn1".into(),
            strain: None,
            samples: 7,
            warmup: 2,
            threads: None,
            csv: None,
            gpu: false,
        }
    }
}

fn parse_opts() -> std::result::Result<Opts, BoxErr> {
    let mut opts = Opts::default();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut it = args.iter();
    let command = it
        .next()
        .ok_or("expected a subcommand: dic2d or dvc3d")?
        .clone();
    opts.command = command;

    while let Some(flag) = it.next() {
        let mut value = || it.next().ok_or_else(|| format!("`{flag}` needs a value"));
        match flag.as_str() {
            "--ref" => opts.reference = Some(PathBuf::from(value()?)),
            "--tar" => opts.target = Some(PathBuf::from(value()?)),
            "--size" => opts.size = Some(value()?.parse()?),
            "--grid" => opts.grid = value()?.parse()?,
            "--subset" => opts.subset = value()?.parse()?,
            "--refine" => opts.refine = value()?.to_string(),
            "--strain" => opts.strain = Some(value()?.parse()?),
            "--samples" => opts.samples = value()?.parse()?,
            "--warmup" => opts.warmup = value()?.parse()?,
            "--threads" => opts.threads = Some(value()?.parse()?),
            "--csv" => opts.csv = Some(PathBuf::from(value()?)),
            "--gpu" => opts.gpu = true,
            "--help" | "-h" => {
                println!("{USAGE}");
                std::process::exit(0);
            }
            other => return Err(format!("unknown flag `{other}`\n{USAGE}").into()),
        }
    }
    if opts.samples == 0 {
        return Err("--samples must be at least 1".into());
    }
    Ok(opts)
}

const USAGE: &str = "\
usage: bench <dic2d|dvc3d> [options]

  --ref FILE --tar FILE   real images (otherwise a synthetic pair is generated)
  --size N                synthetic edge length
  --grid STEP             POI grid spacing in pixels        [default: 2]
  --subset R              subset radius                     [default: 16]
  --refine NAME           icgn1|icgn2|iclm1|iclm2|nr1|none  [default: icgn1]
  --gpu                   also run both correlation stages on a CUDA device
                          (needs the `gpu` feature); reports the whole
                          pipeline both ways
  --strain R              enable the strain stage
  --samples N             timed runs                         [default: 7]
  --warmup N              untimed runs first                 [default: 2]
  --threads N             worker threads                     [default: all cores]
  --csv FILE              append per-stage rows to a CSV";

// ---------------------------------------------------------------------------
// Timing
// ---------------------------------------------------------------------------

/// One stage's samples across every run.
#[derive(Default)]
struct Samples {
    /// `stage name -> one duration per run`
    stages: Vec<(String, Vec<Duration>)>,
    total: Vec<Duration>,
}

impl Samples {
    fn push(&mut self, stage: &str, d: Duration) {
        match self.stages.iter_mut().find(|(n, _)| n == stage) {
            Some((_, v)) => v.push(d),
            None => self.stages.push((stage.to_string(), vec![d])),
        }
    }
}

fn min(d: &[Duration]) -> Duration {
    d.iter().copied().min().unwrap_or_default()
}

fn median(d: &[Duration]) -> Duration {
    let mut v = d.to_vec();
    v.sort_unstable();
    v[v.len() / 2]
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

/// Print one stage row: name, minimum, median, and cost per POI.
fn report_stage(name: &str, samples: &[Duration], pois: usize) {
    let lo = min(samples);
    let mid = median(samples);
    let per_poi = lo.as_secs_f64() / pois.max(1) as f64 * 1e6;
    // A median far above the minimum means the machine was contended, and the
    // minimum is then the only trustworthy number.
    let flag = if mid.as_secs_f64() > lo.as_secs_f64() * 1.25 {
        "  <- noisy"
    } else {
        ""
    };
    println!(
        "{name:>10}  {:>10.3}  {:>10.3}  {:>12.3}{flag}",
        ms(lo),
        ms(mid),
        per_poi
    );
}

fn header(title: &str, pois: usize, extra: &str) {
    println!();
    println!("{title}");
    println!("{pois} points of interest{extra}");
    println!();
    println!(
        "{:>10}  {:>10}  {:>10}  {:>12}",
        "stage", "min ms", "median ms", "ns / POI"
    );
    println!("{}", "-".repeat(50));
}

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

/// The POI grid the original implementation's `test_2d_dic_fftcc_icgn1.cpp` uses: a 100x300 lattice
/// from (30, 30) at 2 px spacing, on a 280x900 specimen.
fn oht_grid(step: f32) -> Vec<Poi2D> {
    let (x0, y0) = (30.0f32, 30.0f32);
    let (nx, ny) = (100, 300);
    grid_poi_2d(
        x0,
        x0 + (nx - 1) as f32 * step,
        step,
        y0,
        y0 + (ny - 1) as f32 * step,
        step,
    )
}

fn synthetic_2d(size: Option<usize>) -> (Arc<Image2D>, Arc<Image2D>) {
    // 280x900 matches the real specimen, so the synthetic and real runs are
    // directly comparable in cache behaviour as well as in POI count.
    let (w, h) = match size {
        Some(n) => (n, n),
        None => (280, 900),
    };
    let reference = speckle_seeded(w, h, 3);
    let target = translate_subpixel(&reference, 3.4, -2.6).expect("the shift is small");
    (Arc::new(reference), Arc::new(target))
}

fn load_2d(ref_path: &PathBuf, tar_path: &PathBuf) -> Result<(Arc<Image2D>, Arc<Image2D>)> {
    Ok((
        Arc::new(hicorr::hicorr_io::image::load_image_2d(ref_path)?),
        Arc::new(hicorr::hicorr_io::image::load_image_2d(tar_path)?),
    ))
}

// ---------------------------------------------------------------------------
// dic2d
// ---------------------------------------------------------------------------

/// The same pipeline with both correlation stages on the device.
///
/// Deliberately reports the *whole* pipeline, not just the stages that moved.
/// The strain fit still runs on the CPU, and the image-pair preparation
/// (gradients, B-spline control net) is host work too -- quoting only the
/// accelerated stages would overstate the win by the ratio of the two.
fn device_run(
    reference: &Arc<hicorr::hicorr_core::image::Image2D>,
    target: &Arc<hicorr::hicorr_core::image::Image2D>,
    pois: &[hicorr::hicorr_core::poi::Poi2D],
    plan: &hicorr::Dic2DPlan,
    opts: &Opts,
) -> std::result::Result<(), BoxErr> {
    // Each `cfg` block is the entire body, rather than one of them falling
    // through to a shared tail: with the feature off that tail would be
    // unreachable, and the compiler says so.
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (reference, target, pois, plan, opts);
        Err("--gpu needs a build with `--features gpu`".into())
    }

    #[cfg(feature = "gpu")]
    {
        use hicorr::hicorr_gpu::GpuPipeline2D;

        let mut device = match GpuPipeline2D::new() {
            Ok(d) => d,
            Err(e) if e.is_unavailable() => {
                println!("\n  (no device: {e})");
                return Ok(());
            }
            Err(e) => return Err(e.into()),
        };
        if plan.refinement != Refinement::Icgn1 || plan.subset_radius.0 != plan.subset_radius.1 {
            println!(
                "\n  (the device path needs icgn1 with a square subset; this run is {} {})",
                plan.refinement.name(),
                if plan.subset_radius.0 == plan.subset_radius.1 {
                    "square"
                } else {
                    "non-square"
                }
            );
            return Ok(());
        }

        let mut device_samples = Samples::default();
        let mut last = None;

        // The first kernel launch in a process costs ~110 ms; every launch
        // after it costs microseconds. Without this the first sample would be
        // 5x the others and, with `--warmup 0`, the reported minimum would be
        // that one-time cost rather than the stage's throughput.
        let warm = device.warm_up()?;
        println!("\n  device warm-up {warm:.1?} (one-time; excluded from the timings below)");

        for run in 0..opts.warmup + opts.samples {
            let t0 = Instant::now();
            let report = hicorr::correlate_2d_on_device(
                reference.clone(),
                target.clone(),
                pois.to_vec(),
                plan,
                &mut device,
            )?;
            let total = t0.elapsed();
            if run >= opts.warmup {
                for s in &report.stages {
                    device_samples.push(s.stage, s.elapsed);
                }
                device_samples.total.push(total);
            }
            last = Some(report);
        }

        println!();
        println!("device  {}", device.device_info().summary());
        for (name, durations) in &device_samples.stages {
            report_stage(name, durations, pois.len());
        }
        let lo = min(&device_samples.total);
        println!("{}", "-".repeat(50));
        println!(
            "{:>10}  {:>10.3}  {:>10.3}  {:>12.3}",
            "total",
            ms(lo),
            ms(median(&device_samples.total)),
            lo.as_secs_f64() / pois.len() as f64 * 1e6
        );
        println!(
            "{:>10}  {:.0} POI/s",
            "",
            pois.len() as f64 / lo.as_secs_f64()
        );

        // Agreement with the CPU pipeline, on the same POIs. The CPU run is
        // paid for here rather than reused from the loop above because that
        // loop discards its results.
        let cpu = hicorr::correlate_2d(reference.clone(), target.clone(), pois.to_vec(), plan)?;
        let gpu = last.expect("at least one run happened");
        let mut worst = 0.0f32;
        let mut worst_zncc = 0.0f32;
        let mut sentinel_diff = 0usize;
        for (a, b) in cpu.pois.iter().zip(&gpu.pois) {
            worst = worst.max(
                ((a.deformation.u - b.deformation.u).powi(2)
                    + (a.deformation.v - b.deformation.v).powi(2))
                .sqrt(),
            );
            // A sentinel is not a ZNCC. Subtracting -4 from 0.997 reports a
            // "disagreement of 5" for a POI where one engine declined to answer
            // and the other answered -- which buries the number that matters,
            // namely how many POIs the two engines disagreed about rejecting.
            if (a.result.zncc < 0.0) != (b.result.zncc < 0.0) {
                sentinel_diff += 1;
                continue;
            }
            worst_zncc = worst_zncc.max((a.result.zncc - b.result.zncc).abs());
        }
        println!("  worst disagreement vs the CPU pipeline: {worst:.5} px / {worst_zncc:.5} ZNCC");
        if sentinel_diff > 0 {
            println!("  POIs where one engine rejected and the other did not: {sentinel_diff}");
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// dic2d
// ---------------------------------------------------------------------------

fn refinement(name: &str) -> Result<Refinement> {
    Ok(match name {
        "icgn1" => Refinement::Icgn1,
        "icgn2" => Refinement::Icgn2,
        "iclm1" => Refinement::Iclm1,
        "iclm2" => Refinement::Iclm2,
        "nr1" => Refinement::Nr1,
        "none" => Refinement::None,
        other => return Err(CorrError::Other(format!("unknown refinement `{other}`"))),
    })
}

fn bench_dic2d(opts: &Opts) -> std::result::Result<(), BoxErr> {
    let (reference, target) = match (&opts.reference, &opts.target) {
        (Some(r), Some(t)) => load_2d(r, t)?,
        (None, None) => synthetic_2d(opts.size),
        _ => return Err("--ref and --tar must be given together".into()),
    };
    let (w, h) = reference.dims();

    let pois = oht_grid(opts.grid);
    let mut plan = Dic2DPlan {
        refinement: refinement(&opts.refine)?,
        max_iterations: 10,
        convergence: 1e-3,
        ..Dic2DPlan::with_subset(opts.subset, opts.subset)
    };
    if let Some(r) = opts.strain {
        plan = plan.with_strain(r, 5);
    }
    plan.validate()?;

    header(
        &format!(
            "dic2d  {w}x{h}  subset r={}  refine={}",
            opts.subset, opts.refine
        ),
        pois.len(),
        &format!(
            "  grid step {}  strain {:?}",
            opts.grid,
            opts.strain
                .map(|r| format!("r={r}"))
                .unwrap_or("off".into())
        ),
    );

    let mut samples = Samples::default();
    for run in 0..opts.warmup + opts.samples {
        let t0 = Instant::now();
        let report = correlate_2d(reference.clone(), target.clone(), pois.clone(), &plan)?;
        let total = t0.elapsed();
        if run >= opts.warmup {
            for s in &report.stages {
                samples.push(s.stage, s.elapsed);
            }
            samples.total.push(total);
        }
    }

    for (name, durations) in &samples.stages {
        report_stage(name, durations, pois.len());
    }
    println!("{}", "-".repeat(50));
    // The total includes the per-POI setup the stages time separately, so it is
    // the number that matters for throughput.
    let lo = min(&samples.total);
    println!(
        "{:>10}  {:>10.3}  {:>10.3}  {:>12.3}",
        "total",
        ms(lo),
        ms(median(&samples.total)),
        lo.as_secs_f64() / pois.len() as f64 * 1e6
    );
    println!(
        "{:>10}  {:.0} POI/s",
        "",
        pois.len() as f64 / lo.as_secs_f64()
    );

    if opts.gpu {
        device_run(&reference, &target, &pois, &plan, opts)?;
    }

    if let Some(path) = &opts.csv {
        let rows: Vec<String> = samples
            .stages
            .iter()
            .map(|(n, d)| format!("dic2d,{n},{},{:.6}", pois.len(), ms(min(d))))
            .collect();
        append_csv(path, &rows)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// interp -- kernel-level micro-benchmark
// ---------------------------------------------------------------------------

/// Time the kernels that dominate an IC-GN iteration, one at a time.
///
/// The pipeline benchmark says *how much*; this says *where*. An IC-GN
/// iteration is one bicubic B-spline resample of the subset followed by a
/// handful of passes over it, so attributing the cost between them is the whole
/// question when deciding what to vectorise.
fn bench_interp(opts: &Opts) -> std::result::Result<(), BoxErr> {
    use hicorr::hicorr_core::interp::{AffineGrid, Bspline2D, Interpolation2D};
    use hicorr::hicorr_core::simd;

    let (w, h) = match opts.size {
        Some(n) => (n, n),
        None => (280, 900),
    };
    let r = opts.subset;
    let nx = (2 * r + 1) as usize;
    let ny = nx;
    let n = nx * ny;

    let image = Arc::new(speckle_seeded(w, h, 3));
    let mut interp = Bspline2D::new(image);
    interp.prepare();

    // A warp typical of a converged DIC point: a few pixels of translation plus
    // strains near 1e-3. `from_warp_2d1` wants the 3x3 matrix in row-major.
    let warp = [
        1.001f32, 0.0002, 3.4, //
        -0.0003, 1.0012, -2.6, //
        0.0, 0.0, 1.0,
    ];
    let grid = AffineGrid::from_warp_2d1((w as f32 / 2.0, h as f32 / 2.0), &warp, nx, ny);

    let mut out = vec![0.0f32; n];
    let mut a = vec![0.5f32; n];
    let b = vec![0.25f32; n];
    let mut err = vec![0.0f32; n];
    let sd = vec![0.3f32; 6 * n];

    // Enough repetitions that each timing is well above the clock resolution.
    let reps = 2000usize;
    println!();
    println!("kernels for a {nx}x{ny} subset ({n} samples), {reps} repetitions each");
    println!();
    println!(
        "{:>22}  {:>12}  {:>12}",
        "kernel", "total ms", "ns / sample"
    );
    println!("{}", "-".repeat(50));

    let time_it = |name: &str, mut f: Box<dyn FnMut() + '_>| {
        // warm up so the first-touch page faults do not land in the timing
        for _ in 0..20 {
            f();
        }
        let mut best = f64::INFINITY;
        for _ in 0..opts.samples {
            let t0 = Instant::now();
            for _ in 0..reps {
                f();
            }
            best = best.min(t0.elapsed().as_secs_f64());
        }
        println!(
            "{name:>22}  {:>12.3}  {:>12.3}",
            best * 1e3,
            best / reps as f64 / n as f64 * 1e9
        );
    };

    time_it(
        "sample_affine_grid",
        Box::new(|| {
            std::hint::black_box(interp.sample_affine_grid(&grid, &mut out));
        }),
    );
    time_it(
        "zero_mean_in_place",
        Box::new(|| {
            a.copy_from_slice(&out);
            std::hint::black_box(simd::zero_mean_in_place(&mut a));
        }),
    );
    time_it(
        "scaled_diff",
        Box::new(|| {
            simd::scaled_diff(&b, 0.999, &a, &mut err);
            std::hint::black_box(&err);
        }),
    );
    time_it(
        "sum_sq",
        Box::new(|| {
            std::hint::black_box(simd::sum_sq(&err));
        }),
    );
    time_it(
        "6 dots (the SD projection)",
        Box::new(|| {
            let mut acc = 0.0f32;
            for i in 0..6 {
                acc += simd::dot(&sd[i * n..(i + 1) * n], &err);
            }
            std::hint::black_box(acc);
        }),
    );

    // The reference: how long the same loop takes with no interpolation at all,
    // which is the floor any implementation of this iteration has to pay.
    println!();
    println!("(the four passes below `sample_affine_grid` are what one IC-GN iteration");
    println!(" pays on top of the resample)");
    Ok(())
}

// ---------------------------------------------------------------------------
// dvc3d
// ---------------------------------------------------------------------------

fn bench_dvc3d(opts: &Opts) -> std::result::Result<(), BoxErr> {
    let n = opts.size.unwrap_or(64);
    let step = opts.grid as usize;
    let r = opts.subset;

    let reference = Arc::new(speckle_3d(n, n, n));
    let target = Arc::new(translate_subpixel_3d(&reference, 1.0, -1.0, 1.0)?);

    // Keep every POI clear of the border the interpolator refuses.
    let margin = r as f32 + 2.0;
    let lo = margin;
    let hi = n as f32 - margin;
    let pois = grid_poi_3d(
        lo,
        hi,
        step as f32,
        lo,
        hi,
        step as f32,
        lo,
        hi,
        step as f32,
    );

    let plan = Dvc3DPlan {
        convergence: 1e-3,
        max_iterations: 10,
        ..Dvc3DPlan::with_subset(r, r, r)
    };
    plan.validate()?;

    header(
        &format!("dvc3d  {n}^3  subset r={r}"),
        pois.len(),
        &format!("  grid step {step}"),
    );

    let mut samples = Samples::default();
    for run in 0..opts.warmup + opts.samples {
        let t0 = Instant::now();
        let report = correlate_3d(reference.clone(), target.clone(), pois.clone(), &plan)?;
        let total = t0.elapsed();
        if run >= opts.warmup {
            for s in &report.stages {
                samples.push(s.stage, s.elapsed);
            }
            samples.total.push(total);
        }
    }

    for (name, durations) in &samples.stages {
        report_stage(name, durations, pois.len());
    }
    println!("{}", "-".repeat(50));
    let lo = min(&samples.total);
    println!(
        "{:>10}  {:>10.3}  {:>10.3}  {:>12.3}",
        "total",
        ms(lo),
        ms(median(&samples.total)),
        lo.as_secs_f64() / pois.len() as f64 * 1e6
    );
    println!(
        "{:>10}  {:.0} POI/s",
        "",
        pois.len() as f64 / lo.as_secs_f64()
    );
    Ok(())
}

// ---------------------------------------------------------------------------

fn append_csv(path: &PathBuf, rows: &[String]) -> std::result::Result<(), BoxErr> {
    use std::io::Write;
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?;
    for r in rows {
        writeln!(f, "{r}")?;
    }
    Ok(())
}

fn run() -> std::result::Result<(), BoxErr> {
    let opts = parse_opts()?;
    if let Some(n) = opts.threads {
        // rayon reads this once, at pool construction.
        std::env::set_var("RAYON_NUM_THREADS", n.to_string());
    }
    match opts.command.as_str() {
        "dic2d" => bench_dic2d(&opts),
        "dvc3d" => bench_dvc3d(&opts),
        "interp" => bench_interp(&opts),
        other => Err(format!("unknown subcommand `{other}`\n{USAGE}").into()),
    }
}
