//! Time the tricubic volume resampler on the CPU and on the device.
//!
//! A DVC iteration resamples one `N^3` subset per POI per iteration, sixty-four
//! coefficients per sample. This measures the two paths on the same lattices so
//! that "put it on the device" is a claim with a number behind it.
//!
//! ```text
//! cargo run --release -p hicorr-gpu --example resample3d
//! cargo run --release -p hicorr-gpu --example resample3d -- 33 20000
//! ```

use std::sync::Arc;

use hicorr_core::image::Image3D;
use hicorr_core::interp::{Interpolation3D, TricubicBspline};
use hicorr_gpu::{resample_cpu, GpuResampler3D, Lattice3D};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let side: usize = args.first().and_then(|s| s.parse().ok()).unwrap_or(21);
    let pois: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(10_000);

    let (w, h, d) = (128usize, 128usize, 96usize);
    let mut s = 0x9e37_79b9u32;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        s as f32 / u32::MAX as f32
    };
    let raw: Vec<f32> = (0..w * h * d).map(|_| 40.0 + 160.0 * next()).collect();
    let image = Arc::new(Image3D::from_vec(w, h, d, raw).expect("a volume"));
    let mut spline = TricubicBspline::new(image);
    spline.prepare();
    assert!(spline.is_ready());

    // Lattices spread over the interior, half a voxel apart so the fractional
    // part varies and the basis weights are exercised.
    let half = (side as f32) * 0.5;
    let lattices: Vec<Lattice3D> = (0..pois)
        .map(|i| {
            let f = i as f32 / pois as f32;
            let x0 = 20.0 + f * 80.0;
            let y0 = 20.0 + (1.0 - f) * 80.0;
            let z0 = 16.0 + 0.5 * f * 50.0;
            [
                x0, y0, z0, 0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5,
            ]
        })
        .collect();
    let per = side * side * side;
    let samples = pois * per;
    println!(
        "{pois} POIs x {side}^3 = {samples} samples ({:.1} M)",
        samples as f64 / 1e6
    );

    let mut cpu = vec![0.0f32; samples];
    let t0 = std::time::Instant::now();
    resample_cpu(
        spline.coefficients(),
        (w, h, d),
        &lattices,
        side,
        side,
        side,
        &mut cpu,
    );
    let cpu_time = t0.elapsed().as_secs_f64();
    println!(
        "cpu   : {cpu_time:.3} s  ({:.2} ns/sample)",
        cpu_time * 1e9 / samples as f64
    );

    let mut gpu = match GpuResampler3D::new() {
        Ok(g) => g,
        Err(e) if e.is_unavailable() => {
            println!("device: no CUDA device ({e})");
            return;
        }
        Err(e) => panic!("opening the device failed: {e}"),
    };
    gpu.set_coefficients(spline.coefficients(), w, h, d)
        .expect("upload");
    let mut device = vec![0.0f32; samples];
    // One warm-up for the compile and the upload.
    gpu.resample(&lattices, side, side, side, &mut device)
        .expect("warm-up");
    let t0 = std::time::Instant::now();
    gpu.resample(&lattices, side, side, side, &mut device)
        .expect("resample");
    let gpu_time = t0.elapsed().as_secs_f64();
    println!(
        "device: {gpu_time:.3} s  ({:.2} ns/sample)  {:.2}x",
        gpu_time * 1e9 / samples as f64,
        cpu_time / gpu_time
    );

    let worst = cpu
        .iter()
        .zip(&device)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("worst difference: {worst:.3e} grey levels");
}
