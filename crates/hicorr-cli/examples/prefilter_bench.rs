//! What the B-spline prefilter costs, and whether the 15-tap form is the reason.
//!
//! The cubic B-spline control net is the image run through the inverse of
//! `[1/6, 2/3, 1/6]`. That inverse has a single real pole at `sqrt(3) - 2`,
//! about `-0.268`, so its impulse response decays by a factor of four every two
//! samples. `bspline.rs` exploits that by truncating it to eight coefficients
//! and convolving: exact to 1e-5, trivially parallel, and **fifteen reads per
//! pixel**.
//!
//! Fifteen reads per pixel on a 2448 x 2048 frame is 300 MB per pass. The exact
//! recursive form touches each pixel twice per pass and pays for it with a
//! serial dependency along every line. Which one wins is a question about this
//! machine's memory bandwidth, not about the algebra, so it is measured.
//!
//! `cargo run -p hicorr-cli --release --example prefilter_bench`

use std::sync::Arc;
use std::time::Instant;

use hicorr_core::image::Image2D;
use hicorr_core::interp::{Bspline2D, Interpolation2D};
use hicorr_dic::testutil::speckle_seeded;

fn main() {
    for (w, h) in [(640usize, 480usize), (1280, 1024), (2448, 2048)] {
        let image = Arc::new(speckle_seeded(w, h, 3));
        let mut interp = Bspline2D::new(image);
        // Warm.
        interp.prepare();

        let mut best = f64::INFINITY;
        for _ in 0..5 {
            let t = Instant::now();
            interp.prepare();
            best = best.min(t.elapsed().as_secs_f64() * 1e3);
        }
        // Construction is a fresh 4-bytes-per-pixel buffer, and a batch pays it
        // once per frame.
        let mut alloc = f64::INFINITY;
        for _ in 0..5 {
            let t = Instant::now();
            let built = Bspline2D::new(Arc::new(Image2D::new(w, h)));
            alloc = alloc.min(t.elapsed().as_secs_f64() * 1e3);
            std::hint::black_box(&built);
        }
        let pixels = (w * h) as f64;
        println!(
            "{w:5} x {h:4}  {best:7.2} ms   {:.2} ns/px   {:.0} MB/s read (15 taps)",
            best * 1e6 / pixels,
            pixels * 4.0 * 15.0 / (best * 1e-3) / 1e6
        );
        println!("            construction {alloc:7.2} ms");
    }
}
