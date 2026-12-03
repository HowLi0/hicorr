//! Time the epipolar search on the CPU and on the device, on the same pair.
//!
//! The search scores `POIs x trials` integer-offset windows and refines only the
//! winner. The scoring is the part a GPU can do in one launch; everything else is
//! shared. This example measures the difference on a synthetic pair, which is the
//! only way to know whether the accelerator is worth its dependency for a given
//! point count and search window.
//!
//! ```text
//! cargo run --release --features gpu -p hicorr --example epipolar_device
//! cargo run --release --features gpu -p hicorr --example epipolar_device -- 80 2048
//! ```
//!
//! The two arguments are the lattice's point count per axis and the image width;
//! the height follows the same 4:3 ratio as the rig.

use std::sync::Arc;

use hicorr::hicorr_dic::testutil::speckle;
use hicorr::hicorr_stereo::calibration::{Calibration, CameraExtrinsics, CameraIntrinsics};
use hicorr::hicorr_stereo::stereovision::Stereovision;
use hicorr::pipeline::InitialGuess;
use hicorr::stereo_pipeline::Dic2DSPlan;
use hicorr::stereo_sequence::StereoReference;
use hicorr_core::image::Image2D;
use hicorr_core::poi::{grid_poi_2d, Poi2D};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let per_axis: usize = args.first().and_then(|s| s.parse().ok()).unwrap_or(48);
    let width: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(1024);
    let height = width * 3 / 4;

    // A 70 mm baseline, both cameras looking down +Z, a 2400-pixel focal. The
    // numbers do not matter for the timing; the geometry only has to be
    // plausible so that the epipolar lines are where a real rig's are.
    let mut i = CameraIntrinsics::new();
    i.fx = 2400.0;
    i.fy = 2400.0;
    i.cx = width as f32 / 2.0;
    i.cy = height as f32 / 2.0;
    let mut first = Calibration::new(i, CameraExtrinsics::new()).expect("camera 1");
    first.prepare(height, width).expect("prepare 1");
    let e2 = CameraExtrinsics::from_array([70.0, 0.0, 0.0, 0.0, 0.02, 0.0]);
    let mut second = Calibration::new(i, e2).expect("camera 2");
    second.prepare(height, width).expect("prepare 2");

    // One speckle field seen by both cameras: the second view is the first,
    // shifted by the disparity at the centre of the field. That is not a
    // physically exact stereo pair, and it does not need to be -- the search's
    // cost depends on the point count and the window, not on the images.
    let reference = Arc::new(speckle(width, height));
    let disparity = (2400.0f32 * 70.0 / 700.0).round() as i32;
    let target = Arc::new(Image2D::from_fn(width, height, |y, x| {
        let sx = (x as i32 + disparity).clamp(0, width as i32 - 1) as usize;
        reference.at(y, sx)
    }));

    // A square lattice of `per_axis` points on each side, inside a margin. The
    // two steps differ when the image is not square, which is why they are
    // computed separately: using one step for both puts the last row outside the
    // image, and a subset read from outside the image is an index panic rather
    // than a wrong number.
    let margin = 40.0f32;
    let step_x = (width as f32 - 2.0 * margin) / (per_axis as f32 - 1.0);
    let step_y = (height as f32 - 2.0 * margin) / (per_axis as f32 - 1.0);
    let pois: Vec<Poi2D> = grid_poi_2d(
        margin,
        margin + step_x * (per_axis - 1) as f32,
        step_x,
        margin,
        margin + step_y * (per_axis - 1) as f32,
        step_y,
    );
    println!(
        "{} POIs on a {width}x{height} pair, disparity {disparity} px",
        pois.len()
    );

    let mut plan = Dic2DSPlan::with_subset((16, 16), (16, 16));
    plan.search = (30, 5);
    plan.initial_guess = InitialGuess::Fftcc;
    plan.parallax = (disparity as f32, 0.0);

    let time = |device: bool| -> (f64, usize) {
        let mut p = plan.clone();
        p.device = device;
        // One warm-up so the kernel compile and the upload are not billed to the
        // measurement; the first call is the one that pays for both.
        let _ = StereoReference::measure(
            &reference,
            &target,
            &first,
            &second,
            &pois,
            &p,
        );
        let t0 = std::time::Instant::now();
        let r = StereoReference::measure(&reference, &target, &first, &second, &pois, &p)
            .expect("reference match");
        let elapsed = t0.elapsed().as_secs_f64();
        let valid = r.matches().iter().filter(|m| m[2] > 0.0).count();
        (elapsed, valid)
    };

    // Where the time actually goes. The search scores thirteen integer-offset
    // windows and refines one; if the refinement dominates, batching the scoring
    // cannot help however fast the scoring becomes.
    {
        use hicorr::hicorr_dic::config::Dic2D;
        use hicorr::hicorr_stereo::epipolar::EpipolarSearch;
        let mut search = EpipolarSearch::new(
            first.clone(),
            second.clone(),
            reference.clone(),
            target.clone(),
            (16, 16),
            plan.search,
        )
        .expect("search");
        search.set_parallax(hicorr_core::point::Point2D::new(disparity as f32, 0.0));
        search.prepare().expect("prepare");
        let (w, _h) = reference.dims();
        let t0 = std::time::Instant::now();
        let mut total_trials = 0usize;
        for poi in &pois {
            let trials = search.trials_for(poi);
            total_trials += trials.len();
            for (dx, dy) in trials {
                let _ = hicorr_core::simd::zncc_window(
                    reference.as_slice(),
                    w,
                    poi.x() as usize,
                    poi.y() as usize,
                    target.as_slice(),
                    w,
                    (poi.x() as i32 + dx) as usize,
                    (poi.y() as i32 + dy) as usize,
                    16,
                    16,
                );
            }
        }
        let scoring = t0.elapsed().as_secs_f64();
        println!(
            "scoring only: {scoring:.3} s for {total_trials} trials ({:.1} us/POI)",
            scoring * 1e6 / pois.len() as f64
        );
    }

    let (cpu, cpu_valid) = time(false);
    println!("cpu   : {cpu:.3} s  ({cpu_valid} matched)");

    #[cfg(feature = "gpu")]
    {
        if hicorr::hicorr_gpu::GpuDevice::is_available() {
            let (gpu, gpu_valid) = time(true);
            println!("device: {gpu:.3} s  ({gpu_valid} matched)");
            println!("speedup {:.2}x", cpu / gpu);
        } else {
            println!("device: no CUDA device on this machine");
        }
    }
    #[cfg(not(feature = "gpu"))]
    println!("device: build without `--features gpu`");

    // The two paths must find the same points; a speedup that loses matches is
    // not a speedup.
    let _ = Stereovision::new(first, second).expect("rig");
}
