//! Run a synthetic sequence through the engine and report what it cost.
//!
//! ```text
//! cargo run --release -p hicorr-engine --example sequence
//! cargo run --release -p hicorr-engine --example sequence --features gpu
//! ```
//!
//! # What this is measuring, and why it is not a micro-benchmark
//!
//! The interesting number is not how fast one frame is.  It is whether the
//! *steady state* differs from the cold path, because that is the whole claim
//! temporal seeding makes: that on a real sequence the guess stage can be
//! skipped, and that skipping it does not move the answer.
//!
//! So the example runs the same sequence twice -- once with temporal seeding
//! and once without -- and compares both the timings and the fields.  A version
//! that only printed timings would be unable to tell a successful optimisation
//! from a broken one.

use hicorr::pipeline::Dic2DPlan;
use hicorr_core::poi::{grid_poi_2d, Poi2D};
use hicorr_dic::testutil::{speckle_seeded, translate_subpixel};
use hicorr_engine::{DeviceChoice, Engine, EnginePolicy, RoiPolicy};
use std::sync::Arc;
use std::time::Duration;

const W: usize = 1024;
const H: usize = 1024;
const FRAMES: usize = 40;
/// Per-frame translation, in pixels.  Small, because that is what a frame rate
/// means: at 100 fps a 0.3 px/frame motion is 30 px/s, which is already fast.
const STEP: (f32, f32) = (0.3, -0.2);

/// Read a dimension from the environment, so the same binary can be pointed at
/// a different image size without a rebuild.
///
/// This matters for one diagnostic in particular: the device path spends time
/// on work that is proportional to *pixels* (the reference gradient, the target
/// prefilter, the upload) and time proportional to *POIs* (the correlation).
/// Varying the two independently is what tells them apart, and rebuilding to do
/// it invites comparing two different builds.
fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// The plan every path in this example uses, with an optional cap override.
///
/// The iteration cap is the one knob that trades the answer against the clock,
/// and the claim being tested -- `the_iteration_cap_does_not_change_the_answer`
/// -- is that below what the data needs, it costs neither.  Being able to move
/// it without a rebuild is what lets this example show *where* the cap stops
/// buying convergence and starts buying launches, on the real pipeline rather
/// than on a standalone solver.
fn plan() -> Dic2DPlan {
    let mut p = Dic2DPlan::with_subset(16, 16);
    if let Some(n) = std::env::var("HICORR_MAX_ITER")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
    {
        p.max_iterations = n;
    }
    p
}

fn main() -> hicorr_engine::Result<()> {
    let w = env_usize("HICORR_W", W);
    let h = env_usize("HICORR_H", H);
    let spacing = env_usize("HICORR_SPACING", 20) as f32;

    let reference = Arc::new(speckle_seeded(w, h, 3));

    // A grid inset from the edges so every POI has a full subset, at the
    // requested spacing.
    let pois = grid_poi_2d(
        60.0,
        (w - 60) as f32,
        spacing,
        60.0,
        (h - 60) as f32,
        spacing,
    );

    // Build every target up front so that image synthesis is not inside the
    // measurement, and so both runs see byte-identical inputs.
    let targets: Vec<Arc<_>> = (1..=FRAMES)
        .map(|i| {
            let (u, v) = (STEP.0 * i as f32, STEP.1 * i as f32);
            Arc::new(translate_subpixel(&reference, u, v).unwrap())
        })
        .collect();

    println!("{w}x{h}, {} POIs, {FRAMES} frames", pois.len());
    println!(
        "motion: {:.1} px/frame, {:.1} px by the last frame\n",
        STEP.0.abs() + STEP.1.abs(),
        (STEP.0 * FRAMES as f32).abs()
    );

    let warm = run(&reference, &pois, &targets, true, "temporal seeding on")?;
    let cold = run(&reference, &pois, &targets, false, "temporal seeding off")?;

    profile_stages(&reference, &pois, &targets, true, "temporal seeding on")?;
    profile_stages(&reference, &pois, &targets, false, "temporal seeding off")?;

    pair_vs_series(&reference, &pois, &targets)?;

    compare(&warm, &cold);
    Ok(())
}

/// The pair entry point against the series entry point, on identical frames.
///
/// # Why this can be an A/B and not an estimate
///
/// Both entry points still exist, and the only difference between them is
/// *when* the reference side reaches the device.  So the comparison is exact:
/// same device, same plan, same POIs, same images, same stages -- the pair path
/// re-sends the reference and its gradients every frame, the series path sends
/// them once.  Measuring the removed cost against a remembered number would
/// have meant trusting two builds and a machine that may have been doing
/// something else in between.
///
/// The times here cover the correlation call only, not the engine's region and
/// seeding work, because that work is identical on both sides and would only
/// dilute the thing being measured.
#[cfg(feature = "gpu")]
fn pair_vs_series(
    reference: &Arc<hicorr_core::image::Image2D>,
    pois: &[Poi2D],
    targets: &[Arc<hicorr_core::image::Image2D>],
) -> hicorr_engine::Result<()> {
    use hicorr::pipeline::{correlate_2d_on_device, DeviceSeries2D};
    use hicorr_gpu::GpuPipeline2D;
    // Imported here rather than at the top: only this variant times anything,
    // and a top-level import would be unused in a build without device code.
    use std::time::Instant;

    // A device that is opened and warmed up, or the reason it could not be.
    let open = || -> std::result::Result<GpuPipeline2D, String> {
        let mut d = GpuPipeline2D::new().map_err(|e| e.to_string())?;
        d.warm_up().map_err(|e| e.to_string())?;
        Ok(d)
    };

    let (mut pair_device, mut series) = match (open(), open()) {
        (Ok(a), Ok(b)) => (a, DeviceSeries2D::from_device(b)),
        (Err(e), _) | (_, Err(e)) => {
            println!("--- pair entry point vs series entry point: skipped ({e}) ---\n");
            return Ok(());
        }
    };
    series.set_reference(Arc::clone(reference))?;

    let plan = plan();
    let mut pair_times = Vec::with_capacity(targets.len());
    let mut series_times = Vec::with_capacity(targets.len());
    let mut pair_fields = Vec::with_capacity(targets.len());
    let mut series_fields = Vec::with_capacity(targets.len());

    for target in targets {
        let t0 = Instant::now();
        pair_fields.push(correlate_2d_on_device(
            Arc::clone(reference),
            Arc::clone(target),
            pois.to_vec(),
            &plan,
            &mut pair_device,
        )?);
        pair_times.push(t0.elapsed());

        let t0 = Instant::now();
        series_fields.push(series.correlate(Arc::clone(target), pois.to_vec(), &plan)?);
        series_times.push(t0.elapsed());
    }

    let steady = |t: &[Duration]| {
        let rest = &t[1..];
        rest.iter().sum::<Duration>() / rest.len() as u32
    };
    let (p, s) = (steady(&pair_times), steady(&series_times));

    println!("--- pair entry point vs series entry point (device) ---");
    println!(
        "  pair   (set_pair per frame): {p:.2?}/frame, {} reference uploads",
        pair_device.reference_uploads()
    );
    println!(
        "  series (set_reference once): {s:.2?}/frame, {} reference uploads",
        series.device().reference_uploads()
    );
    println!("  ratio: {:.2}x", p.as_secs_f64() / s.as_secs_f64());
    println!(
        "  frames: {FRAMES}, {} POIs, {}x{}",
        pois.len(),
        reference.dims().0,
        reference.dims().1
    );

    // What one of those uploads costs, measured rather than assumed.
    //
    // The comparison above cannot see it: both arms send the target side in
    // full, and what differs between them is the *reference*.  This is the copy
    // a temporal frame no longer sends -- one plane, on its own, on a device
    // that is otherwise idle.  That makes it an upper bound (a real frame
    // shares the bus with its kernels) but it is the right order, and it is the
    // thing the `guess-target uploads` line in the engine report counts.
    //
    // Without this, the counter says "156 MiB not sent" and nothing says
    // whether that is worth having.  With it, the claim is a time.
    if let Some(first) = targets.first() {
        let (w, h) = first.dims();
        let plane = first.as_slice();
        let reps = 20u32;
        let t0 = Instant::now();
        for _ in 0..reps {
            pair_device.fftcc().set_target_image(plane, w, h)?;
        }
        let each = t0.elapsed() / reps;
        println!(
            "  one target upload ({w}x{h}, {:.1} MiB): {each:.2?}  <- what a \
             temporal frame skips",
            (w * h * 4) as f64 / (1024.0 * 1024.0)
        );
    }

    // The cheaper upload has to be the *only* difference.  A hundredth of a
    // pixel is invisible in a strain field plot and decisive in a number.
    let mut worst = 0.0f32;
    for (a, b) in pair_fields.iter().zip(&series_fields) {
        for (x, y) in a.pois.iter().zip(&b.pois) {
            assert_eq!(x.result.zncc > 0.0, y.result.zncc > 0.0);
            worst = worst.max(
                ((x.deformation.u - y.deformation.u).powi(2)
                    + (x.deformation.v - y.deformation.v).powi(2))
                .sqrt(),
            );
        }
    }
    println!("  worst |delta(u,v)| = {worst:.3e} px across every frame");

    // The counterfactual, kept because it is the number the change was made
    // for: what the target's cubic B-spline prefilter cost on the host, per
    // frame, before the device computed it.  It is O(pixels) and, unlike the
    // reference's gradients, genuinely changes every frame -- which is why it
    // was the one piece of the per-frame upload block that could not be moved
    // out of the loop, and why it had to move *onto the device* instead.
    //
    // It is no longer on the path: the device derives the control net from the
    // target it is already being sent, so this number is now the frame time
    // that was saved rather than the frame time that was spent.
    let reps = 8usize;
    let t0 = Instant::now();
    let mut coefficients = 0usize;
    for target in targets.iter().take(reps) {
        // `prepare` is on the trait, not the struct: the facade imports it too.
        use hicorr_core::interp::Interpolation2D;
        let mut interp = hicorr_core::interp::Bspline2D::new(Arc::clone(target));
        interp.prepare();
        coefficients = interp.coefficients().len();
    }
    println!(
        "  host prefilter the device now replaces: {:.2?}/frame over {coefficients} coefficients",
        t0.elapsed() / reps as u32
    );
    println!();
    Ok(())
}

/// Without device code there is no pair entry point to compare against.
#[cfg(not(feature = "gpu"))]
fn pair_vs_series(
    _reference: &Arc<hicorr_core::image::Image2D>,
    _pois: &[Poi2D],
    _targets: &[Arc<hicorr_core::image::Image2D>],
) -> hicorr_engine::Result<()> {
    println!("--- pair entry point vs series entry point: this build has no device code ---\n");
    Ok(())
}

/// Print where the time actually goes, stage by stage, on a cold frame and on a
/// steady-state one.
///
/// This is the diagnostic that says whether skipping the guess stage *can* pay:
/// a stage that is 8% of the frame is worth 1.09x at most, however thoroughly
/// it is removed.
fn profile_stages(
    reference: &Arc<hicorr_core::image::Image2D>,
    pois: &[Poi2D],
    targets: &[Arc<hicorr_core::image::Image2D>],
    temporal: bool,
    label: &'static str,
) -> hicorr_engine::Result<()> {
    let policy = EnginePolicy {
        temporal,
        ..EnginePolicy::default()
    };
    let mut engine = Engine::open(plan(), policy, pois.to_vec(), DeviceChoice::Auto)?;
    engine.set_reference(Arc::clone(reference))?;

    println!("--- stage profile: {label} ---");

    // Every frame, averaged, rather than the first two printed raw.
    //
    // Two frames was enough to *name* the stages and not enough to attribute
    // time to them: the same stage reads 2.5 ms on one frame and 3.9 ms on the
    // next, so a two-frame sample cannot tell a 20% regression from noise. That
    // is not a hypothetical -- it is exactly how a bounded-grid change looked
    // like a 7% end-to-end regression until it was measured over the whole run.
    //
    // The first frame is excluded: it is cold, so it runs the guess stage and
    // the reference upload, and neither is part of the steady state this is
    // profiling.
    let mut total = Duration::ZERO;
    let mut per_stage: Vec<(&'static str, Duration)> = Vec::new();
    let mut frames = 0u32;
    for (i, target) in targets.iter().enumerate() {
        let s = engine.process(Arc::clone(target))?;
        if i == 0 {
            continue;
        }
        total += s.latency;
        frames += 1;
        for (j, st) in engine.stages().iter().enumerate() {
            if j >= per_stage.len() {
                per_stage.push((st.stage, Duration::ZERO));
            }
            per_stage[j].1 += st.elapsed;
        }
    }
    let accounted: Duration = per_stage.iter().map(|(_, d)| *d).sum();
    let split: Vec<String> = per_stage
        .iter()
        .map(|(name, d)| format!("{name} {:.2?}", *d / frames))
        .collect();
    println!(
        "  mean frame {:.2?} over {frames} frames: {}  |  other {:.2?}",
        total / frames,
        split.join("  |  "),
        (total - accounted) / frames
    );
    println!();
    Ok(())
}

struct Run {
    label: &'static str,
    per_frame: Vec<Duration>,
    acquisitions: Vec<hicorr_engine::Acquisition>,
    pois: Vec<Poi2D>,
    backend: &'static str,
}

fn run(
    reference: &Arc<hicorr_core::image::Image2D>,
    pois: &[Poi2D],
    targets: &[Arc<hicorr_core::image::Image2D>],
    temporal: bool,
    label: &'static str,
) -> hicorr_engine::Result<Run> {
    let policy = EnginePolicy {
        roi: RoiPolicy::Full,
        temporal,
        ..EnginePolicy::default()
    };
    let mut engine = Engine::open(plan(), policy, pois.to_vec(), DeviceChoice::Auto)?;
    engine.set_reference(Arc::clone(reference))?;

    let backend = engine.backend_name();
    let mut per_frame = Vec::with_capacity(targets.len());
    let mut acquisitions = Vec::with_capacity(targets.len());

    for target in targets {
        let s = engine.process(Arc::clone(target))?;
        per_frame.push(s.latency);
        acquisitions.push(s.acquisition);
    }

    let stats = engine.stats();
    println!("--- {label} ({backend}) ---");
    println!(
        "  {} frames, {} re-acquisitions, {} roi fallbacks",
        stats.frames, stats.reacquisitions, stats.roi_fallbacks
    );
    // The one number that says whether the reference is resident rather than
    // re-sent.  It has to be `1` for the whole run on the device path, and it is
    // the only way to see that from outside: a per-frame upload would give the
    // same fields and, on a machine that is doing anything else, the same
    // timings.
    match engine.device_reference_uploads() {
        Some(n) => println!("  reference uploads: {n} for {} frames", stats.frames),
        None => println!("  reference uploads: none (the CPU path has no device to hold one)"),
    }
    // The same kind of evidence for the other saving temporal seeding buys.
    // A temporal frame does not run the guess stage, so the target copy that
    // stage would have read is never sent -- and the field is identical either
    // way, so the count is the only place the difference shows.
    match engine.device_guess_target_uploads() {
        Some(n) => println!("  guess-target uploads: {n} for {} frames", stats.frames),
        None => println!("  guess-target uploads: none (the CPU path has no device to hold one)"),
    }
    let lat = engine.latency();
    println!(
        "  latency  mean {:.2?}  p50 {:.2?}  p95 {:.2?}  p99 {:.2?}  worst {:.2?}",
        lat.mean(),
        lat.percentile(0.5),
        lat.percentile(0.95),
        lat.percentile(0.99),
        lat.worst()
    );
    let first = per_frame[0];
    let rest: Vec<Duration> = per_frame[1..].to_vec();
    let rest_mean = rest.iter().sum::<Duration>() / rest.len() as u32;
    println!(
        "  first frame {first:.2?} (cold), steady state {rest_mean:.2?} over {} frames",
        rest.len()
    );
    println!();

    Ok(Run {
        label,
        per_frame,
        acquisitions,
        pois: engine.pois().to_vec(),
        backend,
    })
}

fn compare(warm: &Run, cold: &Run) {
    // --- the timings ------------------------------------------------------
    let steady = |r: &Run| {
        let rest = &r.per_frame[1..];
        rest.iter().sum::<Duration>() / rest.len() as u32
    };
    let (w, c) = (steady(warm), steady(cold));
    println!("--- steady state ---");
    println!("  {}: {w:.2?}/frame", warm.label);
    println!("  {}: {c:.2?}/frame", cold.label);
    let speedup = c.as_secs_f64() / w.as_secs_f64();
    println!("  ratio: {speedup:.2}x");
    println!(
        "  implied rate: {:.0} fps vs {:.0} fps",
        1.0 / w.as_secs_f64(),
        1.0 / c.as_secs_f64()
    );
    println!();

    // --- which stages actually ran ---------------------------------------
    println!("--- what ran on frame 1 (index 0 is the cold acquisition) ---");
    for r in [warm, cold].iter() {
        println!("  {:<24} {:?}", r.label, r.acquisitions[1]);
    }
    println!();

    // --- and the part that matters most: the answers must agree ----------
    println!("--- agreement ---");
    println!("  backends: {} vs {}", warm.backend, cold.backend);
    let mut worst_u = 0.0f32;
    let mut worst_v = 0.0f32;
    let mut compared = 0usize;
    for (a, b) in warm.pois.iter().zip(cold.pois.iter()) {
        if a.is_valid() && b.is_valid() {
            worst_u = worst_u.max((a.deformation.u - b.deformation.u).abs());
            worst_v = worst_v.max((a.deformation.v - b.deformation.v).abs());
            compared += 1;
        }
    }
    println!("  {compared} POIs valid on both paths");
    println!("  max |delta u| = {worst_u:.3e} px");
    println!("  max |delta v| = {worst_v:.3e} px");
    if compared > 0 && worst_u < 1e-3 && worst_v < 1e-3 {
        println!("  the optimisation did not change the answer");
    } else if compared == 0 {
        println!("  WARNING: no POI was valid on both paths, so nothing was compared");
    } else {
        println!("  WARNING: the two paths disagree by more than 1e-3 px");
    }
}
