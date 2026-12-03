//! Is the accelerator actually faster? This example answers that, and nothing
//! else.
//!
//! The comparison is deliberately unfair to the GPU in one direction and
//! scrupulously fair in the other:
//!
//! * The CPU is given **rayon across POIs**, which is how `hicorr-dic` actually
//!   drives IC-GN. Timing a serial loop would flatter the device by a factor of
//!   the core count.
//! * The GPU is timed **twice**: once as a bare kernel, and once including the
//!   host round trip. Both numbers are printed, because they answer different
//!   questions. The bare kernel is the ceiling; the round trip is what you get
//!   from a drop-in `resample` call that returns the subsets to the host.
//!
//! The gap between those two GPU figures is the whole argument for the batched
//! IC-GN driver: in the real loop the subsets never leave the device, because
//! what comes back is six dot products and one scalar per POI, not 1089
//! samples. This benchmark exists to size that prize before building it.
//!
//! ```text
//! cargo run --release -p hicorr-gpu --example resample_bench
//! ```

use std::sync::Arc;
use std::time::Instant;

use hicorr_core::image::Image2D;
use hicorr_core::interp::{AffineGrid, Bspline2D, Interpolation2D};
use hicorr_gpu::GpuResampler;

/// A deterministic speckle field with spatial correlation, so the B-spline
/// prefilter is doing real work.
fn speckle(width: usize, height: usize, seed: u32) -> Image2D {
    let mut state = seed | 1;
    let mut rand = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        (state >> 8) as f32 / 16_777_216.0
    };
    let mut field = vec![0.0f32; width * height];
    for v in field.iter_mut() {
        *v = rand() * 255.0;
    }
    let src = field.clone();
    for y in 1..height - 1 {
        for x in 1..width - 1 {
            let mut s = 0.0;
            for dy in 0..3 {
                for dx in 0..3 {
                    s += src[(y + dy - 1) * width + x + dx - 1];
                }
            }
            field[y * width + x] = s / 9.0;
        }
    }
    Image2D::from_vec(width, height, field).unwrap()
}

/// `n` lattices of the given shape, scattered over an image of the given size
/// with a spread of sub-pixel phases and small strains -- what a real POI grid
/// looks like after a few FFT-CC initial guesses.
fn lattices(n: usize, nx: usize, ny: usize, w: usize, h: usize) -> Vec<AffineGrid> {
    let (lo_x, lo_y) = (40.0f32, 40.0f32);
    let span_x = (w - 80 - nx) as f32;
    let span_y = (h - 80 - ny) as f32;
    (0..n)
        .map(|i| {
            let f = i as f32;
            // The golden ratio, for a low-discrepancy spread of sub-pixel phases.
            let g = 0.618_034f32;
            let ux = 0.01 * (f * 0.7).sin();
            let uy = 0.008 * (f * 0.3).cos();
            AffineGrid {
                x0: lo_x + ((f * g) % 1.0) * span_x,
                y0: lo_y + ((f * g * 1.37) % 1.0) * span_y,
                du: (1.0 + ux, uy),
                dv: (-uy, 1.0 + ux),
                nx,
                ny,
            }
        })
        .collect()
}

/// Minimum and median of `runs` timings, in milliseconds.
///
/// The minimum, not the mean: every source of noise here -- scheduler
/// preemption, a PCIe retry, a clock change -- makes a run slower, never
/// faster, so the minimum is the closest thing to the cost of the work itself.
fn bench(runs: usize, mut f: impl FnMut()) -> (f64, f64) {
    let mut times = Vec::with_capacity(runs);
    for _ in 0..runs {
        let t = Instant::now();
        f();
        times.push(t.elapsed().as_secs_f64() * 1e3);
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (times[0], times[times.len() / 2])
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (w, h) = (2048usize, 2048usize);
    let (nx, ny) = (33usize, 33usize);
    let per = nx * ny;

    let mut interp = Bspline2D::new(Arc::new(speckle(w, h, 7)));
    interp.prepare();
    let coef = interp.coefficients().to_vec();

    let gpu = match GpuResampler::new() {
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
    println!(
        "image             {w}x{h}   subset {nx}x{ny}   {} samples per POI\n",
        per
    );

    println!(
        "{:>8}  {:>10}  {:>12}  {:>12}  {:>12}  {:>10}  {:>10}",
        "POIs", "samples", "cpu serial", "cpu rayon", "gpu kernel", "gpu r/t", "gpu/rayon"
    );
    println!("{}", "-".repeat(84));

    for &n in &[256usize, 1024, 4096, 16_384, 65_536] {
        let grids = lattices(n, nx, ny, w, h);
        let samples = (n * per) as f64;

        // --- CPU, serially --------------------------------------------------
        let mut out = vec![0.0f32; n * per];
        let (cpu_serial, _) = bench(3, || {
            for (g, chunk) in grids.iter().zip(out.chunks_mut(per)) {
                std::hint::black_box(interp.sample_affine_grid(g, chunk));
            }
        });

        // --- CPU, rayon across POIs, which is how the library drives it -----
        use rayon::prelude::*;
        let (cpu_rayon, _) = bench(3, || {
            grids
                .par_iter()
                .zip(out.par_chunks_mut(per))
                .for_each(|(g, chunk)| {
                    std::hint::black_box(interp.sample_affine_grid(g, chunk));
                });
        });

        // --- GPU ------------------------------------------------------------
        let (gpu_kernel, gpu_round, ratio) = match &gpu {
            None => (f64::NAN, f64::NAN, f64::NAN),
            Some(g) => {
                let mut gpu = GpuResampler::new()?;
                gpu.set_coefficients(&coef, w, h)?;
                let mut got = vec![0.0f32; n * per];
                // Warm the path so buffer growth and the first launch are not
                // counted.
                gpu.resample(&grids, &mut got)?;

                // Launch only: the subsets stay on the device, which is what a
                // batched IC-GN iteration does. The sync is inside the timing
                // because without it this would measure how fast the host can
                // enqueue work, which is not a useful number.
                let (kernel, _) = bench(5, || {
                    gpu.launch(&grids).unwrap();
                    gpu.synchronize().unwrap();
                });

                // Launch plus the readback of every sample: what a drop-in
                // `resample` call costs.
                let (round, _) = bench(5, || {
                    gpu.resample(&grids, &mut got).unwrap();
                });
                let _ = g;

                (kernel, round, cpu_rayon / round)
            }
        };

        println!(
            "{:>8}  {:>10.1}M  {:>10.2}ms  {:>10.2}ms  {:>12}  {:>8.2}ms  {:>9.2}x",
            n,
            samples / 1e6,
            cpu_serial,
            cpu_rayon,
            if gpu_kernel.is_nan() {
                "n/a".to_string()
            } else {
                format!("{gpu_kernel:.2}ms")
            },
            gpu_round,
            ratio
        );
    }

    println!(
        "\n'gpu r/t' includes the host readback of every sample, which the real\n\
         IC-GN loop does not need: what comes back from an iteration is six dot\n\
         products and one scalar per POI, not 1089 samples."
    );

    // --- the B-spline prefilter -------------------------------------------
    //
    // Not part of the table above: that one is handed the *coefficients*, so it
    // never touches the prefilter at all.  This is the other half of a target
    // upload -- the half that turns a raw image into a control net -- and it
    // runs once per frame on the real pipeline rather than once per benchmark
    // loop, so it is worth knowing what it costs before trying to make it
    // cheaper.
    //
    // `blocks` is the grid the prefilter's own `launch_config` asks for, one
    // thread per output sample, and it is printed because it is the whole
    // question.  `resample.rs` bounds its grid at `MAX_BLOCKS` = 4096 and gained
    // 20-25%, so the same bound looks like the obvious thing to do here -- but
    // that kernel asked for ~950 000 blocks on a large batch, and this one asks
    // for 16 384 at 2048x2048.  The bound would therefore bind four-to-one at
    // most, and not at all below a megapixel.
    //
    // It was tried anyway.  An interleaved A/B measured 4.083 ms bounded against
    // 4.090 ms unbounded at 2048x2048, and 0.923 against 0.950 at 1024x1024 --
    // where the grid is already 4096 and a bound cannot change anything, so zero
    // is the only correct answer and reading it is what shows the method works.
    // The bound, and the grid-stride loops it required, were reverted.  This
    // table stays because it is what decided that, and because "the grid is
    // already sane" is a claim worth being able to re-check rather than trust.
    if gpu.is_some() {
        println!("\n--- the device prefilter (`set_target_image`, once per frame) ---");
        println!(
            "{:>10}  {:>8}  {:>9}  {:>9}  {:>9}  {:>9}",
            "image", "blocks", "device", "upload", "filter", "host"
        );
        println!("{}", "-".repeat(62));
        let mut pre = GpuResampler::new()?;
        for &(w, h) in &[(512usize, 512usize), (1024, 1024), (2048, 2048)] {
            // Both images built once, outside every timing.  Generating four
            // million samples is milliseconds of PRNG and smoothing, and inside
            // a closure it lands in that column and gets read as the cost of
            // the thing being timed -- which is exactly the mistake this
            // benchmark exists to avoid making.
            let raw = speckle(w, h, 11);
            let img = raw.as_slice();
            let host_src = Arc::new(speckle(w, h, 11));
            let same_size = vec![0.0f32; w * h];
            // Warm: the first call allocates the coefficient buffer, and the
            // first launch pays the driver's JIT.
            pre.set_target_image(img, w, h)?;
            pre.synchronize()?;

            let (device, _) = bench(5, || {
                pre.set_target_image(img, w, h).unwrap();
                pre.synchronize().unwrap();
            });
            // The same number of bytes moved with the filter taken out, so the
            // difference between the two columns is the filter and not the
            // transfer.  Both are measured here, in this process, on this
            // device -- subtracting a number from another run would be
            // subtracting two different machines.
            let (upload, _) = bench(5, || {
                pre.set_coefficients(&same_size, w, h).unwrap();
                pre.synchronize().unwrap();
            });
            let (host, _) = bench(3, || {
                let mut i = Bspline2D::new(Arc::clone(&host_src));
                i.prepare();
                std::hint::black_box(i.coefficients().len());
            });
            println!(
                "{:>10}  {:>8}  {:>7.2}ms  {:>7.2}ms  {:>7.2}ms  {:>7.2}ms",
                format!("{w}x{h}"),
                (w * h).div_ceil(256),
                device,
                upload,
                device - upload,
                host
            );
        }
    }
    Ok(())
}
