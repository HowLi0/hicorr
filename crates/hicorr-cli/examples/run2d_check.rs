//! Run the 2D pipeline over a folder and print what came out.
//!
//! `cargo run -p hicorr-cli --release --example run2d_check -- <folder>`

use hicorr::Dic2DPlan;
use hicorr_io::image::load_image_2d;
use std::path::PathBuf;

fn reference_clone(path: &PathBuf) -> hicorr_core::image::Image2D {
    load_image_2d(path).expect("a frame")
}

fn main() {
    let dir = std::env::args().nth(1).expect("a folder");
    let mut names: Vec<PathBuf> = std::fs::read_dir(&dir)
        .expect("a readable folder")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("png")
            || e.eq_ignore_ascii_case("tif") || e.eq_ignore_ascii_case("tiff")))
        .collect();
    names.sort();
    println!("{} frames in {dir}", names.len());
    if names.len() < 2 {
        return;
    }
    let reference = load_image_2d(&names[0]).expect("frame 0");
    let target = load_image_2d(&names[1]).expect("frame 1");
    println!("{}x{}", reference.width(), reference.height());

    let plan = Dic2DPlan::default();
    let dims = (reference.width(), reference.height());
    let (x0, x1, y0, y1) = plan.auto_grid_bounds(dims).expect("a grid inside the frame");
    let step = std::env::var("HICORR_STEP")
        .ok()
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(plan.subset_radius.0 as f32);
    let mut pois = Vec::new();
    let mut y = y0;
    while y <= y1 {
        let mut x = x0;
        while x <= x1 {
            pois.push(hicorr_core::poi::Poi2D::new(x, y));
            x += step;
        }
        y += step;
    }
    println!("{} POIs, subset {:?}, step {step}", pois.len(), plan.subset_radius);

    let report = match hicorr::correlate_2d(
        std::sync::Arc::new(reference),
        std::sync::Arc::new(target),
        pois,
        &plan,
    ) {
        Ok(r) => r,
        Err(e) => {
            println!("correlate_2d failed: {e}");
            return;
        }
    };
    let valid = report
        .pois
        .iter()
        .filter(|p| p.result.zncc >= plan.zncc_threshold)
        .count();
    println!("{} POIs, {valid} above the threshold", report.pois.len());
    // The batch path uses the cached reference gradient; the single-pair path
    // computes it. If the two disagree, the cache is the difference.
    {
        let again = load_image_2d(&names[0]).expect("frame 0");
        let tgt = load_image_2d(&names[1]).expect("frame 1");
        let pois2: Vec<_> = (0..441)
            .map(|i| {
                let (gx, gy) = (i % 21, i / 21);
                hicorr_core::poi::Poi2D::new(42.0 + gx as f32 * 20.0, 42.0 + gy as f32 * 20.0)
            })
            .collect();
        let cache = hicorr::ReferenceCache::new(std::sync::Arc::new(again));
        match hicorr::correlate_2d_cached(&cache, std::sync::Arc::new(tgt), pois2, &plan) {
            Ok(r) => {
                let bad = r.pois.iter().filter(|p| p.result.zncc <= 0.0).count();
                let us: Vec<f32> = r.pois.iter().map(|p| p.deformation.u).collect();
                println!(
                    "cached path: {} POIs, {} with zncc <= 0, u {:.3}..{:.3}",
                    r.pois.len(),
                    bad,
                    us.iter().cloned().fold(f32::INFINITY, f32::min),
                    us.iter().cloned().fold(f32::NEG_INFINITY, f32::max)
                );
            }
            Err(e) => println!("cached path failed: {e}"),
        }
    }
    {
        // Spatial coherence: a real displacement field varies smoothly between
        // neighbours 20 px apart; noise jumps every point. This is the test that
        // separates "the correlator found the surface" from "it found a peak".
        let step = std::env::var("HICORR_STEP")
        .ok()
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(plan.subset_radius.0 as f32);
        let mut deltas: Vec<f32> = Vec::new();
        for a in report.pois.iter() {
            if let Some(b) = report
                .pois
                .iter()
                .find(|b| (b.location.x - a.location.x - step).abs() < 1e-3
                    && (b.location.y - a.location.y).abs() < 1e-3)
            {
                if a.result.zncc >= plan.zncc_threshold && b.result.zncc >= plan.zncc_threshold {
                    deltas.push((a.deformation.u - b.deformation.u).abs());
                }
            }
        }
        deltas.sort_by(|a, b| a.partial_cmp(b).unwrap());
        if !deltas.is_empty() {
            let q = |f: f32| deltas[((deltas.len() - 1) as f32 * f) as usize];
            println!(
                "neighbour |du| over {step} px: p50 {:.3} p90 {:.3} p99 {:.3}",
                q(0.5),
                q(0.9),
                q(0.99)
            );
        }
    }
    {
        let mut us: Vec<f32> = report
            .pois
            .iter()
            .filter(|p| p.result.zncc >= plan.zncc_threshold)
            .map(|p| p.deformation.u)
            .collect();
        us.sort_by(|a, b| a.partial_cmp(b).unwrap());
        if !us.is_empty() {
            let q = |f: f32| us[((us.len() - 1) as f32 * f) as usize];
            println!(
                "u percentiles: p1 {:.3} p50 {:.3} p99 {:.3} | min {:.3} max {:.3}",
                q(0.01),
                q(0.50),
                q(0.99),
                us[0],
                us[us.len() - 1]
            );
        }
    }
    // The reference frame is correlated against itself by every batch, and the
    // table the window shows for it came out as ZNCC -3 (out of bounds).
    {
        let again = load_image_2d(&names[0]).expect("frame 0");
        let pois2: Vec<_> = (0..441)
            .map(|i| {
                let (gx, gy) = (i % 21, i / 21);
                hicorr_core::poi::Poi2D::new(42.0 + gx as f32 * 20.0, 42.0 + gy as f32 * 20.0)
            })
            .collect();
        match hicorr::correlate_2d(
            std::sync::Arc::new(reference_clone(&names[0])),
            std::sync::Arc::new(again),
            pois2,
            &plan,
        ) {
            Ok(r) => {
                let z: Vec<f32> = r.pois.iter().map(|p| p.result.zncc).collect();
                let bad = z.iter().filter(|v| **v <= 0.0).count();
                println!(
                    "self-correlation: {} POIs, {} with zncc <= 0, first zncc {:.4}",
                    z.len(),
                    bad,
                    z.first().copied().unwrap_or(f32::NAN)
                );
            }
            Err(e) => println!("self-correlation failed: {e}"),
        }
    }
    for st in &report.stages {
        println!(
            "  {:20} valid {:5}/{:<5} rejected {:5} zncc {:.3}",
            st.stage, st.valid, st.pois, st.rejected, st.mean_zncc
        );
    }
}
