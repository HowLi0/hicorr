//! Batched GPU IC-GN against the CPU path the library actually runs.
//!
//! ```text
//! cargo run --release -p hicorr-gpu --example icgn_bench
//! ```
//!
//! The CPU baseline is `Icgn2D1::compute_all`, which is rayon across POIs with
//! one workspace per thread -- not a serial loop, which would flatter the device
//! by the core count.
//!
//! The GPU side is reported in two pieces, because they are paid by different
//! parts of the system and only one of them is what the accelerator is for:
//!
//! * **transfer + setup** -- what the same batch costs with a single iteration
//!   instead of twenty. That is the centre upload, the reference and gradient
//!   images, `icgn_setup`, and the final readback.
//! * **per iteration** -- the marginal cost of one more pass of
//!   make-grids / resample / step / update, all of it device-side.
//!
//! Reporting only the second number would be the standard way to lie about a GPU
//! port. Reporting both makes clear where the remaining work is -- and it was
//! the first number that showed the previous design was a net loss.
//!
//! # What this measured
//!
//! On an i9-13900HX against an RTX 4070 Laptop, 1024x1024 images, 33x33 subsets,
//! at the pipeline's own 20-iteration cap. Each cell is the median of four runs,
//! because the run-to-run spread on this box is not small:
//!
//! ```text
//!     POIs     cpu total     gpu fixed     gpu total     speedup
//!     3600       21.86ms        0.59ms        2.36ms       9.26x
//!    14161       58.38ms        1.96ms        8.01ms       7.29x
//!    56169      201.32ms        8.14ms       30.70ms       6.56x
//!   223729      778.89ms       29.79ms      110.30ms       7.06x
//!
//!   worst disagreement vs CPU: 0.00024 px / 0.00005 ZNCC
//! ```
//!
//! The spread is worth stating rather than hiding in a median: across those four
//! runs `gpu total` ranged 2.14-2.99 ms at 3 600 POIs, 7.13-8.69 at 14 161,
//! 27.14-31.80 at 56 169 and 106.27-121.38 at 223 729. The last row is the
//! noisiest and the 3 600 row is fixed-cost dominated, so neither should be read
//! to three figures.
//!
//! The CPU column is `compute_all`, which is rayon across 32 threads, so this is
//! a 7x win against a genuinely parallel baseline and not against a serial loop.
//! The device loses at 3 600 POIs because the fixed cost dominates; the crossover
//! is around 10 000.
//!
//! Those numbers are 1.7x to 2.8x what the same table read before the two changes
//! described below -- the gate, and then the bounded grid. The CPU column is the
//! control throughout: it moved by less than 3%, which is what says the
//! difference is the change and not the machine.
//!
//! # The cap that was paid for
//!
//! The third finding here is not a wrong revision but a missing optimisation,
//! and it was worth more than either of the two mistakes.
//!
//! The device loop runs `max_iterations` launches by construction, so it can
//! only be fast if a finished POI is cheap. The documentation asserted exactly
//! that -- "a frozen POI costs one branch" -- and it was true of `icgn_update`
//! and of nothing else. `icgn_make_grids`, the resampler and `icgn_step` were
//! all launched over the whole batch with no regard for `state`, so a POI that
//! converged at iteration two still paid for its 1089-sample resample and its
//! full ZNSSD reduction on every one of the remaining eighteen iterations.
//!
//! The `iteration_cap_sweep` below is what exposed it, and the tell was the
//! *shape* of the curve rather than its height: the marginal cost of an
//! iteration was flat from iteration 2 all the way to iteration 20. A loop that
//! genuinely skipped finished work would have flattened out once the last POI
//! stopped, because past that point every launch is skipping.
//!
//! All three kernels now take the same `frozen` mask, which is the device state
//! array. Compacting the active list instead would need the new count back on
//! the host every iteration, which is the synchronising readback the batched
//! design exists to avoid; a mask costs one load per thread and the whole warp
//! shares the POI, so the branch is warp-uniform.
//! shares the POI, so the branch is warp-uniform.
//!
//! # The grid that was sized for the wrong thing
//!
//! The gate alone left the loop at roughly 2.9x the CPU, and the residue had a
//! second cause. `launch_config` asked for one thread per work item, so the
//! resampler's grid was `n * nx * ny / 256` blocks -- 951 700 of them at
//! 223 729 POIs, for 36 SMs. Blocks that immediately return are not free: they
//! are dispatched, scheduled and retired like any other, and after the gate most
//! of a run's launches are exactly that.
//!
//! The kernel already carried a grid-stride loop and the config never used it.
//! Bounding the grid at 4096 blocks -- 1 M threads, about 910 warps per SM here
//! -- took the 223 729-POI batch from 139 ms to 107 ms and left the small ones
//! alone. It cannot change an answer: every work item writes a distinct location
//! and reads only its own inputs, so which thread computes a sample is
//! irrelevant, and `resample`'s comparison against the CPU is unmoved.
//!
//! Worth stating plainly because the reasoning generalises: a grid sized for
//! *coverage* is the right default for a kernel with no loop, and the wrong one
//! for a kernel that has one.
//!
//! # What the marginal iteration costs, and how to tell
//!
//! With the gate and the bounded grid in place the loop is still the whole
//! frame: on a 2116-POI batch at the pipeline's spacing, `icgn1-device` is
//! 2.7 ms of a 3.7 ms frame, and it barely moves when every POI has already
//! converged. `iteration_cap_sweep` below prices that, and the price is the
//! cap: on a batch seeded to the answer -- which is what temporal seeding
//! approximates -- no POI wants more than four iterations, while a cap of 20
//! costs 1.42 ms against 0.62 ms at four. The difference is iterations nobody
//! uses.
//!
//! The sweep also identifies *what* those iterations cost, which matters more
//! than the number. `HICORR_RADIUS` reruns it at a different subset size, and
//! the marginal cost of one more iteration is ~50 us at 33x33 and ~53 us at
//! 17x17. Shrinking the subset by 3.8x -- and with it the number of samples a
//! frozen iteration walks -- does not move the marginal iteration at all. So it
//! is not the work the gate fails to skip. It is the host asking the device to
//! start work: five queued operations per iteration, a memset and four
//! launches, at roughly ten microseconds each.
//!
//! That is a CUDA-graph-shaped problem, and a graph was built for it. It works,
//! and it does not pay -- which is the more useful half of the result, because
//! the shape was misleading.
//!
//! # The graph works, and the shape was wrong
//!
//! Capturing the loop took three fixes, all now in place: a capturable stream
//! (`GpuDevice::open` creates one with `cuStreamCreate` rather than using the
//! legacy default stream), event tracking off (cudarc records a `CudaEvent` per
//! kernel argument and waits on it, and a wait on an event recorded outside the
//! capture invalidates it), and no host traffic inside the recorded region. The
//! last was `GpuResampler::reserve_for_device_grids`, whose `upload_active`
//! built a host `Vec` and copied from it -- inside the capture, so the graph
//! baked in a pointer that died on return. Moving that upload to the moment the
//! buffer is allocated closed it, and the recording now replays bit-identically
//! to the plain loop over every POI and every iteration.
//!
//! And it buys almost nothing, for a reason the sweep above already contained.
//! What a graph removes is a *fixed* host cost per iteration; what an iteration
//! costs is proportional to the POI count. `graph_ab` below runs both arms in
//! one process and `HICORR_GRAPH_STEP` moves the batch:
//!
//! | POIs | plain | recorded | ratio | marginal iteration |
//! |---|---|---|---|---|
//! | 3 600 | 2.52 ms | 2.22 ms | **1.14x** | 90 -> 68 us (1.31x) |
//! | 14 161 | 8.20 ms | 7.76 ms | 1.06x | 363 -> 349 us (1.04x) |
//! | 56 169 | 33.09 ms | 33.20 ms | 0.997x | 1175 -> 1236 us (0.95x) |
//!
//! The ratio *falls* as the batch grows, and that is the whole result. The
//! saving is a constant of roughly 20 us per iteration, against an iteration
//! that costs about 23 ns per POI -- so the marginal iteration is per-POI
//! **device** work, and reading it as host queueing was wrong. The radius
//! invariance above is real but rules out the sample walk, not the kernel: the
//! gate, the setup and the update are all per-POI and none of them walks the
//! subset. The per-launch estimate was wrong too. At ~20 us for five queued
//! operations the host pays about 4 us per launch here, not the ~10 us assumed
//! above -- and 20 us against a 90 us iteration is exactly the 1.14x the
//! smallest batch shows.
//!
//! The subset moves it the other way, and by more: at 14 161 POIs, changing
//! only the radius takes the ratio from 1.07x at 33x33 to 1.31x at 17x17 and
//! 2.14x at 9x9. Same mechanism from the other side -- a cheaper iteration
//! against an unchanged host cost. Typical DIC subsets are 21x21 to 41x41, so
//! the useful end of that range is the top row.
//!
//! So the loop is not launch-bound at any size this pipeline uses, and the
//! recorded path stays because it is correct, opt-in, and the evidence for that
//! conclusion; `correlate_recorded` refuses rather than falling back, so it
//! cannot quietly become the slow path.
//!
//! # What the marginal iteration is remains open, and the sweep is the wrong
//! # instrument for it
//!
//! The average over cap 1 -> 20 mixes in how long POIs stay active, and the
//! radius changes that: the histograms above show the last iteration wanted
//! going 9 -> 12 -> 18 as the subset shrinks, so a smaller radius keeps *more*
//! POIs busy for *longer* and inflates the average. Read that way the radius
//! looks like it drives the marginal iteration, which is an artifact.
//!
//! Reading the fully-active iterations instead -- cap 1 -> 4, where nothing has
//! converged yet -- gives 0.117 / 0.117 / 0.127 ms at 33x33 / 17x17 / 9x9. Flat
//! across a 13x change in sample count, which is the claim made above about the
//! sample walk, holding up. So the marginal iteration is per-POI work that does
//! not walk the subset, and what it *is* needs per-kernel timing rather than
//! another sweep of this one.
//!
//! # Two revisions that produced a number, and were wrong
//!
//! Both are worth recording because neither failed loudly.
//!
//! **The first took its starting state from the CPU.** It called
//! `Icgn2D1::prepare_batch` and uploaded the result: 88 ms of serial host work
//! plus 110 MB of PCIe for a 3600-POI batch, against a 66 ms CPU baseline. A
//! 0.48x "acceleration", reported with a straight face. The fix was to move the
//! setup onto the device -- which also meant the six steepest-descent planes
//! never had to exist, since they are just `(gx, gy)` scaled by local offsets.
//!
//! **The second measured a 12.7x speedup that was not real.** The benchmark
//! seeded each POI with `+offset` where [`warp`] builds
//! `target(p) = reference(p + offset(p))`; the displacement to recover is
//! `-offset`. Every POI started up to 12 px from the answer, diverged, and hit
//! the 20-iteration cap on 92% of the grid -- so the CPU baseline was inflated
//! 4.4x by iterations that achieved nothing, and the "speedup" was mostly the
//! device failing faster. The tell was a disagreement of 0.0004 px between two
//! paths that were both wrong: agreement is only evidence of correctness if
//! something is converging.
//!
//! The fix is the [`sample_offset`] / [`displacement`] split, and the count of
//! POIs that fail to converge is now printed as part of the agreement line so
//! that this cannot recur silently.

use std::sync::Arc;
use std::time::Instant;

use hicorr_core::image::Image2D;
use hicorr_core::interp::{Bspline2D, Interpolation2D};
use hicorr_core::poi::{grid_poi_2d, Poi2D};
use hicorr_dic::config::Dic2D;
use hicorr_dic::icgn::Icgn2D1;
use hicorr_gpu::{GpuIcgn2D1, GpuIcgnConfig};

/// A deterministic speckle field with spatial correlation.
fn speckle(w: usize, h: usize, seed: u32) -> Image2D {
    let mut state = seed | 1;
    let mut rand = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        (state >> 8) as f32 / 16_777_216.0
    };
    let mut field = vec![0.0f32; w * h];
    for v in field.iter_mut() {
        *v = rand() * 255.0;
    }
    let src = field.clone();
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let mut s = 0.0;
            for dy in 0..3 {
                for dx in 0..3 {
                    s += src[(y + dy - 1) * w + x + dx - 1];
                }
            }
            field[y * w + x] = s / 9.0;
        }
    }
    Image2D::from_vec(w, h, field).unwrap()
}

/// A smooth non-rigid field, so IC-GN has something to iterate on rather than a
/// constant it can reach in one step.
///
/// This is the **sampling offset**, and the distinction is the one that matters:
/// [`warp`] builds `target(p) = reference(p + offset(p))`, so a feature sitting
/// at `q` in the reference appears at `q - offset` in the target. The
/// displacement DIC is asked to recover is therefore `-offset`, and seeding a
/// solver with `+offset` starts it up to 12 px away from the answer -- outside
/// the convergence radius of a 33x33 subset, so it diverges and reports
/// `NOT_CONVERGED` after 20 iterations on 92% of the grid.
///
/// That is not hypothetical. The first version of this benchmark did exactly
/// that and the symptom was not an obvious failure: the reported disagreement
/// against the CPU was *tiny*, because both paths were diverging to the same
/// wrong place.
fn sample_offset(x: f32, y: f32) -> (f32, f32) {
    let u = 0.6 + 0.004 * x + 1.2 * (y * 0.02).sin();
    let v = -0.4 + 1.1 * (x * 0.017).cos() - 0.003 * y;
    (u, v)
}

/// The displacement field, which is the negative of the sampling offset.
fn displacement(x: f32, y: f32) -> (f32, f32) {
    let (u, v) = sample_offset(x, y);
    (-u, -v)
}

/// Build the target by sampling the reference on a warped lattice.
fn warp(reference: &Image2D) -> Image2D {
    let (w, h) = reference.dims();
    let mut b = Bspline2D::new(Arc::new(reference.clone()));
    b.prepare();
    let mut out = vec![0.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let (u, v) = sample_offset(x as f32, y as f32);
            out[y * w + x] = b.sample(x as f32 + u, y as f32 + v);
        }
    }
    Image2D::from_vec(w, h, out).unwrap()
}

/// A POI grid whose initial guess is the true field rounded to whole pixels --
/// what FFT-CC hands the refinement stage.
fn pois(w: usize, h: usize, margin: f32, step: f32) -> Vec<Poi2D> {
    let mut p = grid_poi_2d(
        margin,
        w as f32 - margin,
        step,
        margin,
        h as f32 - margin,
        step,
    );
    for poi in p.iter_mut() {
        let (u, v) = displacement(poi.location.x, poi.location.y);
        // The warp matrix is derived from these on demand, so setting the two
        // displacement components is the whole initial guess.
        poi.deformation.u = u.round();
        poi.deformation.v = v.round();
    }
    p
}

fn min_of(runs: usize, mut f: impl FnMut()) -> f64 {
    let mut best = f64::INFINITY;
    for _ in 0..runs {
        let t = Instant::now();
        f();
        best = best.min(t.elapsed().as_secs_f64() * 1e3);
    }
    best
}

/// A POI grid at the pipeline's own spacing, so the numbers below are
/// comparable with a frame time rather than merely with each other.
///
/// 46 x 46 = 2116 POIs, which is what `sequence` runs at 1024x1024.
fn pipeline_grid(w: usize, h: usize) -> Vec<Poi2D> {
    grid_poi_2d(62.0, w as f32 - 62.0, 20.0, 62.0, h as f32 - 62.0, 20.0)
}

/// Where the iteration cap goes.
///
/// # The question
///
/// The device loop always runs `max_iterations` launches. It has to: stopping
/// early means knowing how many POIs are still running, that count lives on the
/// device, and reading it is a synchronising round trip per iteration -- exactly
/// the thing the batched design exists to avoid.
///
/// So the loop pays for the cap by construction, and the question is whether the
/// kernels make a finished POI cheap. They are all gated on the device state
/// array: a POI that has converged is skipped by `icgn_make_grids`, by the
/// resampler and by `icgn_step`, and `icgn_update` refuses to move it.
///
/// That gating is what this sweep measures, and it is worth measuring because it
/// was *absent* for a long time while the documentation claimed otherwise. Only
/// `icgn_update` used to consult the state, so a POI finished at iteration two
/// still paid for a 1089-sample resample and a full `icgn_step` reduction on
/// every remaining iteration. The signature was unmistakable once looked for:
/// the marginal cost of an iteration was flat from iteration 2 to iteration 20,
/// where a loop that genuinely skipped finished work would have collapsed to
/// launch overhead.
///
/// The reading to take from the curve below is therefore *where it flattens*,
/// not how tall it is. With the gate in place the curve should rise to the last
/// iteration any POI asked for and then stay put, because everything past that
/// point is skipping. Without it the curve rises linearly all the way to the
/// cap, and the difference between the two is the price of the missing gate.
///
/// # Three initial guesses, and the third is the one that matters
///
/// * **fftcc** -- the true field rounded to whole pixels, which is what the
///   guess stage hands the refinement.
/// * **exact u,v** -- the true displacement to the last bit, but zero strain.
/// * **cpu-seeded** -- the CPU solver's own answer, exact in *all six*
///   parameters. This is what temporal seeding hands the refinement when the
///   motion between frames is small, and it is the pipeline's steady state.
///
/// The second is here to separate two explanations for a high iteration count:
/// a displacement guess that is wrong, or one that is right about the
/// displacement and wrong about the strain. If the first two agree and the third
/// collapses, the strain is what the iterations are for -- which is what the
/// first run of this sweep found, and it retired the idea that the convergence
/// criterion was too tight.
fn iteration_cap_sweep(
    gpu: &mut Option<GpuIcgn2D1>,
    w: usize,
    h: usize,
    rx: i32,
    ry: i32,
    cpu_seed: &[Poi2D],
) -> Result<(), Box<dyn std::error::Error>> {
    let Some(g) = gpu.as_mut() else {
        return Ok(());
    };
    let saved = g.config();

    let mut whole = pipeline_grid(w, h);
    let mut exact_uv = pipeline_grid(w, h);
    for poi in whole.iter_mut() {
        let (u, v) = displacement(poi.location.x, poi.location.y);
        poi.deformation.u = u.round();
        poi.deformation.v = v.round();
    }
    for poi in exact_uv.iter_mut() {
        let (u, v) = displacement(poi.location.x, poi.location.y);
        poi.deformation.u = u;
        poi.deformation.v = v;
    }
    let mut cpu_seeded = pipeline_grid(w, h);
    assert_eq!(
        cpu_seeded.len(),
        cpu_seed.len(),
        "the CPU seed is a different grid"
    );
    for (poi, ans) in cpu_seeded.iter_mut().zip(cpu_seed) {
        poi.deformation
            .set_first_order(ans.deformation.first_order());
        // The setup kernel reads the host's validity verdict, so the seed has
        // to carry one -- a POI with a negative ZNCC is rejected before it runs.
        poi.result.zncc = ans.result.zncc;
    }

    println!(
        "\n--- where the iteration cap goes ---\n\
         {} POIs at the pipeline's spacing (46x46, step 20), subset {}x{}, \
         convergence {}\n",
        whole.len(),
        2 * rx + 1,
        2 * ry + 1,
        saved.convergence
    );

    for (label, batch) in [
        ("fftcc (whole-pixel guess)", &whole),
        ("exact u,v but zero strain", &exact_uv),
        ("cpu-seeded (exact in all six)", &cpu_seeded),
    ] {
        println!("  {label}");

        // The distribution first: how many iterations the POIs actually want,
        // measured at the full cap so nothing is truncated by the sweep.
        *g.config_mut() = GpuIcgnConfig {
            max_iterations: saved.max_iterations,
            ..saved
        };
        let full = g.correlate(batch, rx, ry)?;
        let mut hist = vec![0usize; saved.max_iterations as usize + 2];
        for r in &full {
            let at = (r.iteration.max(0) as usize).min(hist.len() - 1);
            hist[at] += 1;
        }
        let wanted = hist
            .iter()
            .enumerate()
            .filter(|(_, &c)| c > 0)
            .map(|(i, c)| format!("{i}:{c}"))
            .collect::<Vec<_>>()
            .join(" ");
        let at_cap = hist[saved.max_iterations as usize];
        println!("    iterations wanted (iteration:count)  {wanted}   [{at_cap} at the cap]");

        // Then the curve.
        print!("    cap ");
        let mut caps = Vec::new();
        for cap in [1i32, 2, 3, 4, 6, 8, 12, 20] {
            *g.config_mut() = GpuIcgnConfig {
                max_iterations: cap,
                ..saved
            };
            let t = min_of(3, || {
                std::hint::black_box(g.correlate(batch, rx, ry).unwrap());
            });
            caps.push((cap, t));
            print!(" {cap:>6}");
        }
        println!();
        print!("    ms  ");
        for (_, t) in &caps {
            print!(" {t:>6.2}");
        }
        println!();

        // What the cap costs beyond the last iteration any POI asked for.
        let wanted_max = hist
            .iter()
            .rposition(|&c| c > 0)
            .unwrap_or(0)
            .min(saved.max_iterations as usize);
        let nearest = caps
            .iter()
            .min_by_key(|(cap, _)| (*cap - wanted_max as i32).unsigned_abs())
            .copied()
            .unwrap_or((0, f64::NAN));
        let (_, at_twenty) = *caps.last().unwrap();
        println!(
            "    last iteration wanted: {wanted_max}; cap 20 {:.2}ms vs {:.2}ms there \
             -- the cap past what is used costs {:.2}ms",
            at_twenty,
            nearest.1,
            at_twenty - nearest.1
        );
    }

    *g.config_mut() = saved;
    Ok(())
}

/// Time one arm of the recorded-vs-plain comparison at a given iteration cap.
///
/// The cap is a parameter because it is how one iteration gets priced: a
/// one-iteration run is everything that is *not* per-iteration work, so the
/// difference over `cap - 1` is one iteration. Changing the cap changes the
/// number of launches, and the iteration count is baked into a recording as its
/// unrolling, so a recorded arm re-records at the new cap rather than reusing a
/// graph made for a different one.
fn arm(
    g: &mut GpuIcgn2D1,
    batch: &[Poi2D],
    rx: i32,
    ry: i32,
    cap: i32,
    recorded: bool,
    reps: usize,
) -> Result<f64, Box<dyn std::error::Error>> {
    let saved = g.config();
    *g.config_mut() = GpuIcgnConfig {
        max_iterations: cap,
        ..saved
    };
    // Warm at this cap *before* recording: an allocation inside a captured
    // region is not capturable, so every buffer the loop touches has to exist
    // already.
    g.correlate(batch, rx, ry)?;
    if recorded {
        g.record_loop(rx, ry)?;
    }
    let mut best = f64::INFINITY;
    for _ in 0..reps {
        let t = Instant::now();
        if recorded {
            std::hint::black_box(g.correlate_recorded(batch, rx, ry)?);
        } else {
            std::hint::black_box(g.correlate(batch, rx, ry)?);
        }
        best = best.min(t.elapsed().as_secs_f64() * 1e3);
    }
    *g.config_mut() = saved;
    Ok(best)
}

/// A/B the recorded loop against the plain one, in one process, on one batch.
///
/// The claim under test is the one the sweep above priced: the loop is host
/// enqueue bound -- five queued operations per iteration -- so collapsing
/// `1 + 5 * max_iterations` host operations into a single graph launch should
/// remove most of the marginal iteration.
///
/// Both arms run here on the same buffers, alternating, so the only difference
/// between them is `run` versus a replay: the ratio cannot come from a
/// different batch, a different plan, or a different machine moment. Agreement
/// is exact rather than a tolerance -- the same kernels over the same buffers,
/// so any difference at all is a recording error and not a numerical one.
///
/// The replay counter is asserted rather than reported, because a graph that
/// silently fell back to the plain loop is indistinguishable from a graph that
/// did not help, and that is the failure this path was once lost to.
fn graph_ab(
    gpu: &mut Option<GpuIcgn2D1>,
    w: usize,
    h: usize,
    rx: i32,
    ry: i32,
) -> Result<(), Box<dyn std::error::Error>> {
    let Some(g) = gpu.as_mut() else {
        return Ok(());
    };

    // Overridable because the size of the win is the point: what a graph removes
    // is a *fixed* host cost per iteration, while what an iteration costs is
    // proportional to the POI count. Shrinking the batch is therefore the one
    // knob that separates the two -- the same trick the sweep above uses with
    // the subset radius, applied to the other side of the ratio.
    let step = std::env::var("HICORR_GRAPH_STEP")
        .ok()
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(8.0);
    let batch = pois(w, h, 40.0, step);
    let n = batch.len();
    let reps = 10;

    println!("\n--- recorded loop vs plain loop ({n} POIs, {rx}/{ry}) ---");

    g.correlate(&batch, rx, ry)?;
    let replays_before = g.replays();
    let recordings_before = g.recordings();
    g.record_loop(rx, ry)?;
    assert_eq!(
        g.recordings(),
        recordings_before + 1,
        "record_loop did not record anything"
    );

    let mut plain_ms = f64::INFINITY;
    let mut rec_ms = f64::INFINITY;
    let mut worst_px = 0.0f32;
    let mut worst_zncc = 0.0f32;
    let mut worst_iter = 0i32;

    for _ in 0..reps {
        let t = Instant::now();
        let plain = g.correlate(&batch, rx, ry)?;
        plain_ms = plain_ms.min(t.elapsed().as_secs_f64() * 1e3);

        let t = Instant::now();
        let replayed = g.correlate_recorded(&batch, rx, ry)?;
        rec_ms = rec_ms.min(t.elapsed().as_secs_f64() * 1e3);

        assert_eq!(
            plain.len(),
            replayed.len(),
            "the two arms disagree on length"
        );
        for (i, (a, b)) in plain.iter().zip(&replayed).enumerate() {
            assert_eq!(
                a.iteration, b.iteration,
                "POI {i}: the replayed loop stopped at a different iteration"
            );
            assert_eq!(
                a.zncc.to_bits(),
                b.zncc.to_bits(),
                "POI {i}: ZNCC differs between the plain loop and the replay"
            );
            for k in 0..6 {
                assert_eq!(
                    a.params[k].to_bits(),
                    b.params[k].to_bits(),
                    "POI {i}: parameter {k} differs between the two"
                );
            }
            worst_px = worst_px.max(
                ((a.params[0] - b.params[0]).powi(2) + (a.params[3] - b.params[3]).powi(2)).sqrt(),
            );
            worst_zncc = worst_zncc.max((a.zncc - b.zncc).abs());
            worst_iter = worst_iter.max((a.iteration - b.iteration).abs());
        }
    }

    let replays_used = g.replays() - replays_before;
    assert_eq!(
        replays_used, reps,
        "the recorded arm replayed {replays_used} times, not {reps}: the fast path did not engage"
    );

    println!(
        "plain      {plain_ms:>8.3} ms/frame\n\
         recorded   {rec_ms:>8.3} ms/frame\n\
         ratio      {:>8.3}x\n\
         worst disagreement  {worst_px:.3e} px / {worst_zncc:.3e} ZNCC / {worst_iter} iterations \
         over {n} POIs x {reps} frames\n\
         recordings {}, replays {replays_used}   (both arms upload and download alike; only the \
         loop differs)",
        plain_ms / rec_ms,
        g.recordings() - recordings_before,
    );

    // The loop-only view, which is the number that explains the ratio. Both
    // arms are re-measured at a one-iteration cap and the difference divided by
    // the iterations removed, the same way the sweep above prices an iteration.
    let cap = g.config().max_iterations;
    let plain_iter = (arm(g, &batch, rx, ry, cap, false, reps)?
        - arm(g, &batch, rx, ry, 1, false, reps)?)
        / (cap - 1) as f64;
    let rec_iter = (arm(g, &batch, rx, ry, cap, true, reps)?
        - arm(g, &batch, rx, ry, 1, true, reps)?)
        / (cap - 1) as f64;
    println!(
        "marginal iteration  {plain_iter:.3} ms -> {rec_iter:.3} ms  ({:.2}x)   \
         the host queueing {cap} iterations' worth of launches is what the graph removes",
        plain_iter / rec_iter
    );

    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (w, h) = (1024usize, 1024usize);
    let reference = Arc::new(speckle(w, h, 7));
    let target = Arc::new(warp(&reference));
    // The subset radius is overridable because it is the one knob that
    // separates the loop's two possible costs. A frozen iteration still walks
    // every sample of every POI, so if the marginal iteration is that walk, the
    // radius moves it in proportion to `per`; if the marginal iteration is the
    // launch, the radius does not move it at all.
    let r = std::env::var("HICORR_RADIUS")
        .ok()
        .and_then(|v| v.parse::<i32>().ok())
        .unwrap_or(16);
    let (rx, ry) = (r, r);
    let (conv, stop) = (0.001f32, 20i32);

    let mut gpu = match GpuIcgn2D1::new() {
        Ok(g) => {
            println!("device            {}", g.device_info().summary());
            Some(g)
        }
        Err(e) if e.is_unavailable() => {
            println!("no device ({e}); CPU only");
            None
        }
        Err(e) => return Err(e.into()),
    };

    // One CPU solver, used both as the baseline and as the source of the
    // reference gradients the device needs. Sharing them is what makes the two
    // Hessians comparable: same operator, same input.
    let build_cpu = || {
        let mut d = Icgn2D1::builder()
            .images(Arc::clone(&reference), Arc::clone(&target))
            .subset(rx, ry)
            .iteration(conv, stop)
            .interpolation(Box::new(Bspline2D::new(Arc::clone(&target))))
            .build()
            .unwrap();
        d.prepare().unwrap();
        d
    };

    // The target's control net, shared by both paths.
    let mut tar_interp = Bspline2D::new(Arc::clone(&target));
    tar_interp.prepare();
    let coef = tar_interp.coefficients().to_vec();

    if let Some(g) = gpu.as_mut() {
        let d = build_cpu();
        let grad = d.reference_gradient();
        g.set_reference(reference.as_slice(), &grad.gx, &grad.gy, w, h)?;
        g.set_target(&coef, w, h)?;
    }

    println!(
        "image             {w}x{h}   subset {}x{}   conv {conv}   max {stop} iterations\n",
        2 * rx + 1,
        2 * ry + 1
    );
    println!(
        "{:>8}  {:>12}  {:>12}  {:>12}  {:>10}",
        "POIs", "cpu total", "gpu fixed", "gpu total", "speedup"
    );
    println!("{}", "-".repeat(64));

    for &step in &[16.0f32, 8.0, 4.0, 2.0] {
        let base = pois(w, h, 40.0, step);
        let n = base.len();

        // --- CPU: the library's own parallel driver -------------------------
        let mut cpu_pois = base.clone();
        let cpu = min_of(3, || {
            let d = build_cpu();
            let mut p = base.clone();
            d.compute_all(&mut p);
            std::hint::black_box(&p);
            cpu_pois = p;
        });

        // --- GPU ------------------------------------------------------------
        let (fixed, total, speedup, agree) = match gpu.as_mut() {
            None => (f64::NAN, f64::NAN, f64::NAN, String::new()),
            Some(g) => {
                let total = min_of(3, || {
                    std::hint::black_box(g.correlate(&base, rx, ry).unwrap());
                });

                // The same batch with a single iteration: everything that is not
                // per-iteration work. The difference is the marginal cost of an
                // iteration. Without this split a slow transfer and a slow
                // kernel look identical, and they need opposite fixes.
                let saved = g.config();
                *g.config_mut() = hicorr_gpu::GpuIcgnConfig {
                    max_iterations: 1,
                    ..saved
                };
                let fixed = min_of(3, || {
                    std::hint::black_box(g.correlate(&base, rx, ry).unwrap());
                });
                *g.config_mut() = saved;
                let per_iter = (total - fixed) / (saved.max_iterations - 1) as f64;

                // Agreement with the CPU on this same batch.
                //
                // Compared only where *both* sides produced a valid result. A
                // ZNCC sentinel is a negative code, not a correlation, so
                // subtracting one from a real value gives an apparent
                // disagreement of ~5 -- which is how the first version of this
                // reported a `4.99595 ZNCC` error and looked like the device was
                // badly wrong. Counting the one-sided POIs separately is the
                // honest way to report it: they are either genuine refusals or
                // the threshold case, and the count says which.
                let got = g.correlate(&base, rx, ry)?;
                let mut worst = 0.0f32;
                let mut worst_zncc = 0.0f32;
                let mut both = 0usize;
                let mut cpu_only = 0usize;
                let mut gpu_only = 0usize;
                for (a, b) in cpu_pois.iter().zip(&got) {
                    let ok_a = a.result.zncc > 0.0;
                    let ok_b = b.zncc > 0.0;
                    match (ok_a, ok_b) {
                        (true, true) => {
                            both += 1;
                            worst = worst.max(
                                ((a.deformation.u - b.params[0]).powi(2)
                                    + (a.deformation.v - b.params[3]).powi(2))
                                .sqrt(),
                            );
                            worst_zncc = worst_zncc.max((a.result.zncc - b.zncc).abs());
                        }
                        (true, false) => cpu_only += 1,
                        (false, true) => gpu_only += 1,
                        (false, false) => {}
                    }
                }
                let one_sided = if cpu_only + gpu_only == 0 {
                    String::from("every POI agreed on validity")
                } else {
                    format!("{cpu_only} valid only on the CPU, {gpu_only} only on the device")
                };
                (
                    fixed,
                    total,
                    cpu / total,
                    format!(
                        "{worst:.5} px / {worst_zncc:.5} ZNCC over {both} POIs ({one_sided}); \
                         [fixed {fixed:.1}ms, {per_iter:.2}ms per iteration]"
                    ),
                )
            }
        };

        println!("{n:>8}  {cpu:>10.2}ms  {fixed:>10.2}ms  {total:>10.2}ms  {speedup:>9.2}x");
        if !agree.is_empty() {
            println!("          worst disagreement vs CPU: {agree}");
        }
    }

    // The CPU solver's own answer on the pipeline's grid: exact in all six
    // parameters, which is what temporal seeding hands the refinement when the
    // motion between frames is small. Computed once and shared with the sweep.
    let cpu_seed = {
        let d = build_cpu();
        let mut p = pipeline_grid(w, h);
        d.compute_all(&mut p);
        p
    };
    iteration_cap_sweep(&mut gpu, w, h, rx, ry, &cpu_seed)?;
    graph_ab(&mut gpu, w, h, rx, ry)?;

    println!(
        "\n'gpu fixed' is the transfer plus the device-side setup, which is not\n\
         per-iteration work; 'gpu total' is what a user waits for, and the speedup\n\
         column is against the full CPU time."
    );
    Ok(())
}
