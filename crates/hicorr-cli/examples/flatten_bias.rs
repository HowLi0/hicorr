//! Whether the illumination flattening moves the dot centres.
//!
//! `flatten` subtracts a max-filtered envelope before the detector runs, and on
//! real frames that envelope is a coarse, blocky estimate of a smooth field. If
//! its error is not flat, it multiplies the dot's own asymmetry and the centroid
//! moves -- by an amount that varies across the frame, which is exactly the kind
//! of error a camera model cannot absorb and a lens model will pretend to.
//!
//! This compares the centres found on the flattened frame with the centres found
//! on the raw one. The raw frame cannot be trusted globally (that is why the
//! flattening exists), but the *difference* between the two is informative: a
//! large, spatially smooth difference means the preprocessing is contributing a
//! systematic term of its own.
//!
//! `cargo run -p hicorr-cli --release --example flatten_bias -- <image>`

use std::path::PathBuf;

use hicorr_core::point::Point2D;
use hicorr_io::image::load_image_2d;
use hicorr_stereo::target::{dot_centres, flatten};

fn main() {
    let path = PathBuf::from(
        std::env::args().nth(1).unwrap_or_else(|| {
            "data/StereoSample5 - Experimental Tension/Cal12x9-3.5mm/CalB-sys2-0001_0.tif".into()
        }),
    );
    let image = load_image_2d(&path).expect("an image");
    let (w, h) = image.dims();
    println!("{}  {} x {}", path.display(), w, h);

    let flat = flatten(&image);
    let on_flat: Vec<Point2D> = dot_centres(&flat).iter().map(|(p, _, _)| *p).collect();
    let on_raw: Vec<Point2D> = dot_centres(&image).iter().map(|(p, _, _)| *p).collect();
    println!("dots: flattened {}  raw {}", on_flat.len(), on_raw.len());

    // Nearest-neighbour pairing; a dot that only one of the two found cannot
    // say anything about the shift.
    let mut pairs: Vec<(Point2D, Point2D)> = Vec::new();
    for a in &on_flat {
        let mut best = f32::INFINITY;
        let mut pick = None;
        for b in &on_raw {
            let d = (a.x - b.x).powi(2) + (a.y - b.y).powi(2);
            if d < best {
                best = d;
                pick = Some(*b);
            }
        }
        // Within a quarter of a dot pitch: the raw pass merges or splits blobs
        // when the gradient wins, and those are not the same dot.
        if let Some(b) = pick {
            if best.sqrt() < 55.0 {
                pairs.push((*a, b));
            }
        }
    }
    if pairs.is_empty() {
        println!("no pair to compare");
        return;
    }
    let n = pairs.len() as f32;
    let dx: Vec<f32> = pairs.iter().map(|(a, b)| a.x - b.x).collect();
    let dy: Vec<f32> = pairs.iter().map(|(a, b)| a.y - b.y).collect();
    let (mx, my) = (
        dx.iter().sum::<f32>() / n,
        dy.iter().sum::<f32>() / n,
    );
    let (sx, sy) = (
        (dx.iter().map(|v| (v - mx).powi(2)).sum::<f32>() / n).sqrt(),
        (dy.iter().map(|v| (v - my).powi(2)).sum::<f32>() / n).sqrt(),
    );
    let rms = (dx
        .iter()
        .zip(&dy)
        .map(|(a, b)| a * a + b * b)
        .sum::<f32>()
        / n)
        .sqrt();
    println!(
        "  flattened - raw: mean ({mx:+.3}, {my:+.3})  sd ({sx:.3}, {sy:.3})  rms {rms:.3} px  n {}",
        pairs.len()
    );

    // Per-column-band means, printed as a coarse map: a smooth ramp shows as a
    // monotone row of numbers, a random one as a jumble.
    let mut bins = vec![(0.0f64, 0.0f64, 0usize); 8];
    for (a, b) in &pairs {
        let bin = ((a.x / w as f32) * 8.0) as usize;
        let bin = bin.min(7);
        bins[bin].0 += (a.x - b.x) as f64;
        bins[bin].1 += (a.y - b.y) as f64;
        bins[bin].2 += 1;
    }
    println!("  mean shift by column band (left to right):");
    for (i, (ax, ay, c)) in bins.iter().enumerate() {
        if *c == 0 {
            continue;
        }
        println!(
            "    band {i}  dx {:+.3}  dy {:+.3}   n {c}",
            ax / *c as f64,
            ay / *c as f64
        );
    }
}
