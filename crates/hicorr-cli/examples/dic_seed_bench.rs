//! What a batch saves -- and what it loses -- by seeding each frame from the
//! one before it, with and without reference updating.
//!
//! Three policies, on the same sequence:
//!
//! * **independent** -- every frame against frame zero, every POI from its own
//!   transform. Path-independent, and the baseline.
//! * **temporal** -- every frame against frame zero, each POI seeded from its own
//!   previous answer. Still path-independent between POIs.
//! * **temporal + refresh** -- the same, but the reference moves every `n`
//!   frames and the increments are composed back onto frame zero.
//!
//! The valid count is the number that matters. A speed-up that quietly loses
//! points is not a speed-up, and correlating a whole sequence against frame zero
//! loses all of them once the specimen has moved further than a subset can
//! search.
//!
//! `cargo run -p hicorr-cli --release --example dic_seed_bench [frames] [refresh]`

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use hicorr::{correlate_2d, correlate_2d_cached, Dic2DPlan, InitialGuess, ReferenceCache, Refinement};
use hicorr_core::image::Image2D;
use hicorr_core::poi::{Poi2D, ShapeVector2D};
use hicorr_io::image::load_image_2d;

const RADIUS: i32 = 24;
const STEP: f32 = 40.0;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let root = PathBuf::from(
        args.iter()
            .find(|a| !a.chars().all(|c| c.is_ascii_digit()))
            .cloned()
            .unwrap_or_else(|| "data/StereoSample5 - Experimental Tension/StereoTensile-LR".into()),
    );
    let numbers: Vec<usize> = args.iter().filter_map(|a| a.parse().ok()).collect();
    let frames = numbers.first().copied().unwrap_or(30);
    let refresh = numbers.get(1).copied().unwrap_or(5);

    let mut names: Vec<PathBuf> = std::fs::read_dir(root.join("L"))
        .map(|it| it.filter_map(|e| e.ok()).map(|e| e.path()).collect())
        .unwrap_or_default();
    names.sort();
    if names.len() < frames + 1 {
        println!("need {} frames, found {}", frames + 1, names.len());
        return;
    }
    let reference: Arc<Image2D> = Arc::new(load_image_2d(&names[0]).expect("reference"));
    let (w, h) = reference.dims();

    let margin = 2 * RADIUS + 8;
    let mut grid = Vec::new();
    let mut y = margin as f32;
    while (y as i32) + margin < h as i32 {
        let mut x = margin as f32;
        while (x as i32) + margin < w as i32 {
            grid.push(Poi2D::new(x, y));
            x += STEP;
        }
        y += STEP;
    }
    println!(
        "{} x {}, subset {}, {} POIs, {} frames, refresh every {}\n",
        w,
        h,
        2 * RADIUS,
        grid.len(),
        frames,
        refresh
    );

    let base = Dic2DPlan {
        subset_radius: (RADIUS, RADIUS),
        initial_guess: InitialGuess::Fftcc,
        refinement: Refinement::Icgn1,
        // Off for the first two policies: they are the controls, and a control
        // that re-references is not a control.
        refresh_every: None,
        ..Default::default()
    };
    let seeded = Dic2DPlan {
        initial_guess: InitialGuess::None,
        ..base.clone()
    };

    let mut independent = Vec::new();
    let t = Instant::now();
    for k in 1..=frames {
        let target = load(&names[k]);
        let start = Instant::now();
        let r = correlate_2d(reference.clone(), target, grid.clone(), &base).expect("a run");
        independent.push((r.valid_count(), start.elapsed().as_secs_f64() * 1e3));
    }
    let t_independent = t.elapsed().as_secs_f64() * 1e3;

    let mut temporal = Vec::new();
    let mut carried: Option<Vec<Poi2D>> = None;
    let cache = ReferenceCache::new(reference.clone());
    let t = Instant::now();
    for k in 1..=frames {
        let target = load(&names[k]);
        let (start_points, plan) = match &carried {
            Some(prev) => (clear(prev), &seeded),
            None => (grid.clone(), &base),
        };
        let start = Instant::now();
        let r = correlate_2d_cached(&cache, target, start_points, plan).expect("a run");
        carried = Some(r.pois.clone());
        temporal.push((r.valid_count(), start.elapsed().as_secs_f64() * 1e3));
    }
    let t_temporal = t.elapsed().as_secs_f64() * 1e3;

    let mut updated = Vec::new();
    let mut carried: Option<Vec<Poi2D>> = None;
    let mut current = reference.clone();
    let mut cache = ReferenceCache::new(current.clone());
    let mut accumulated: Vec<ShapeVector2D> = vec![ShapeVector2D::ZERO; grid.len()];
    let mut since = 0usize;
    let t = Instant::now();
    for k in 1..=frames {
        let target = load(&names[k]);
        let (start_points, plan) = match &carried {
            Some(prev) => (clear(prev), &seeded),
            None => (grid.clone(), &base),
        };
        let start = Instant::now();
        let mut r =
            correlate_2d_cached(&cache, target.clone(), start_points, plan).expect("a run");
        // Compose before the next frame: the increment is the seed, the total is
        // the answer.
        let increment: Vec<ShapeVector2D> = r.pois.iter().map(|p| p.deformation).collect();
        for (poi, base) in r.pois.iter_mut().zip(&accumulated) {
            poi.deformation = base.then(&poi.deformation);
        }
        carried = Some(
            r.pois
                .iter()
                .zip(&increment)
                .map(|(p, inc)| {
                    let mut q = *p;
                    q.deformation = *inc;
                    q
                })
                .collect(),
        );
        since += 1;
        if since >= refresh {
            current = target;
            cache = ReferenceCache::new(current.clone());
            accumulated = r.pois.iter().map(|p| p.deformation).collect();
            since = 0;
            if let Some(prev) = carried.as_mut() {
                for p in prev.iter_mut() {
                    p.deformation = ShapeVector2D::ZERO;
                }
            }
        }
        updated.push((r.valid_count(), start.elapsed().as_secs_f64() * 1e3));
    }
    let t_updated = t.elapsed().as_secs_f64() * 1e3;

    println!("frame   independent        temporal        + refresh");
    for k in 0..frames {
        println!(
            "  {:2}   {:5} {:7.1} ms   {:5} {:7.1} ms   {:5} {:7.1} ms",
            k + 1,
            independent[k].0,
            independent[k].1,
            temporal[k].0,
            temporal[k].1,
            updated[k].0,
            updated[k].1
        );
    }
    let sum = |v: &[(usize, f64)]| -> (usize, f64) {
        (
            v.last().map(|x| x.0).unwrap_or(0),
            v.iter().map(|x| x.1).sum::<f64>(),
        )
    };
    let (vi, ti) = sum(&independent);
    let (vt, tt) = sum(&temporal);
    let (vu, tu) = sum(&updated);
    println!("\nlast-frame valid: independent {vi}, temporal {vt}, +refresh {vu}");
    println!(
        "total time:       independent {ti:.0} ms, temporal {tt:.0} ms ({:.2}x), +refresh {tu:.0} ms ({:.2}x)",
        ti / tt,
        ti / tu
    );
}

fn load(path: &PathBuf) -> Arc<Image2D> {
    Arc::new(load_image_2d(path).expect("a frame"))
}

/// Carry the deformation but not the ZNCC sentinel.
///
/// The refinement refuses a POI whose ZNCC is negative, and a point that failed
/// last frame carries exactly that -- so carrying it unchanged takes the point
/// out for the rest of the sequence.
fn clear(prev: &[Poi2D]) -> Vec<Poi2D> {
    let mut out = prev.to_vec();
    for p in out.iter_mut() {
        p.result.zncc = 0.0;
    }
    out
}
