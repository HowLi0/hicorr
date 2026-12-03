//! Where the calibration residual actually comes from.
//!
//! A single RMS number cannot tell a lens model that is too poor from a detector
//! that is biased, and the two want opposite fixes. This splits the residual of
//! a solved camera into the part that points at the principal point (radial) and
//! the part that goes around it (tangential), and bins both by image radius.
//!
//! A real lens leaves a radial curve that a polynomial can follow and that
//! shrinks to nothing when the distortion model is adequate. A detector bias
//! leaves a radial curve that does *not* shrink, and that is the signature worth
//! recognising: on a narrow-angle lens there is no distortion to explain a
//! residual of a pixel, so whatever the model fits is compensating for
//! something else.
//!
//! `cargo run -p hicorr-cli --release --example calib_diag -- <folder>`

use std::path::{Path, PathBuf};

use hicorr_core::point::Point2D;
use hicorr_io::image::load_image_2d;
use hicorr_stereo::prelude::*;
use hicorr_stereo::solve::{self, CalibOptions, RefineOptions};

fn main() {
    let dir = PathBuf::from(
        std::env::args()
            .nth(1)
            .unwrap_or_else(|| "data/StereoSample5 - Experimental Tension/Cal12x9-3.5mm".into()),
    );
    let which: usize = std::env::args()
        .nth(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);

    let pairs = pairs_in(&dir);
    let mut spec = TargetSpec::dot_grid(8, 9, 3.5).expect("a spec");
    spec.marks = vec![(2, 1), (5, 1), (5, 6)];

    let mut views: Vec<View> = Vec::new();
    let mut names: Vec<String> = Vec::new();
    let mut dims = (0usize, 0usize);
    for (stem, left, right) in &pairs {
        let path = if which == 0 { left } else { right };
        let Ok(image) = load_image_2d(path) else {
            continue;
        };
        dims = image.dims();
        let Ok(found) = detect(&image, &spec) else {
            continue;
        };
        if let Ok(view) = found.into_view() {
            views.push(view);
            names.push(stem.clone());
        }
    }
    println!(
        "{} views from {} pairs, image {} x {}",
        views.len(),
        pairs.len(),
        dims.0,
        dims.1
    );

    // Two models: the one the tool ships with, and the one a narrow-angle lens
    // actually earns. If the second is barely worse, the first was fitting
    // something that is not distortion.
    for (label, options) in [
        ("k1 k2 k3 p1 p2", CalibOptions::default()),
        (
            "k1 only",
            CalibOptions {
                fix_k2: true,
                fix_k3: true,
                zero_tangential_dist: true,
                ..Default::default()
            },
        ),
        (
            "no distortion",
            CalibOptions {
                fix_k1: true,
                fix_k2: true,
                fix_k3: true,
                zero_tangential_dist: true,
                ..Default::default()
            },
        ),
        (
            "pinned pp + k1",
            CalibOptions {
                principal_point: Some(((dims.0 as f32 - 1.0) * 0.5, (dims.1 as f32 - 1.0) * 0.5)),
                fix_k2: true,
                fix_k3: true,
                zero_tangential_dist: true,
                ..Default::default()
            },
        ),
    ] {
        let Ok(sol) = solve::solve_with(&views, RefineOptions::default(), options) else {
            println!("  {label:16} failed");
            continue;
        };
        let k = &sol.intrinsics;
        println!(
            "  {label:16} rms {:.4} px  fx {:.1} fy {:.1} cx {:.1} cy {:.1}  k1 {:+.4} k2 {:+.4} k3 {:+.4}",
            sol.report.rms, k.fx, k.fy, k.cx, k.cy, k.k1, k.k2, k.k3
        );
    }

    // The signed field of the default model.
    let sol = solve::solve_with(&views, RefineOptions::default(), CalibOptions::default())
        .expect("a solution");
    let k = &sol.intrinsics;
    println!(
        "\nsigned residual field, default model (cx {:.1}, cy {:.1})",
        k.cx, k.cy
    );

    // Worst views first: a correspondence that landed one cell off shows up as a
    // view with a handful of enormous residuals, which is a different fault from
    // a view whose residuals are all around the mean.
    let mut per_view: Vec<(f32, f32, usize, &str)> = Vec::new();
    for (i, view) in views.iter().enumerate() {
        let mut acc = 0.0f64;
        let mut worst = 0.0f32;
        for (object, observed) in view.object().iter().zip(view.image()) {
            let q = solve::project(k, &sol.poses[i], *object);
            let d = ((q.x - observed.x).powi(2) + (q.y - observed.y).powi(2)).sqrt();
            acc += (d as f64) * (d as f64);
            worst = worst.max(d);
        }
        let rms = (acc / view.len().max(1) as f64).sqrt() as f32;
        per_view.push((rms, worst, view.len(), &names[i]));
    }
    per_view.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    println!("  worst views by rms:");
    for (rms, worst, n, name) in per_view.iter().take(8) {
        println!("    {name}  rms {rms:6.3}  max {worst:7.2}  {n} pts");
    }

    // Bin every residual by its distance from the principal point and report the
    // radial and tangential means. A radial curve that flattens when the model
    // is given more terms is distortion; one that does not is the detector.
    let mut bins: Vec<(f64, f64, f64, usize)> = vec![(0.0, 0.0, 0.0, 0); 12];
    let max_r = ((dims.0 as f32 - k.cx).max(k.cx)).hypot((dims.1 as f32 - k.cy).max(k.cy)) as f64;
    let mut sum_dx = 0.0f64;
    let mut sum_dy = 0.0f64;
    let mut n = 0usize;
    for (i, view) in views.iter().enumerate() {
        for (object, observed) in view.object().iter().zip(view.image()) {
            let q = solve::project(k, &sol.poses[i], *object);
            let (dx, dy) = ((q.x - observed.x) as f64, (q.y - observed.y) as f64);
            sum_dx += dx;
            sum_dy += dy;
            n += 1;
            let (ux, uy) = (
                (observed.x - k.cx) as f64,
                (observed.y - k.cy) as f64,
            );
            let r = (ux * ux + uy * uy).sqrt();
            if r < 1e-6 {
                continue;
            }
            let radial = (dx * ux + dy * uy) / r;
            let tangential = (-dx * uy + dy * ux) / r;
            let b = ((r / max_r) * bins.len() as f64) as usize;
            let b = b.min(bins.len() - 1);
            bins[b].0 += radial;
            bins[b].1 += tangential;
            bins[b].2 += r;
            bins[b].3 += 1;
        }
    }
    println!(
        "\n  mean signed residual: dx {:+.4}  dy {:+.4} px over {n} points",
        sum_dx / n as f64,
        sum_dy / n as f64
    );
    println!("  radius bin   mean r     radial     tangential     n");
    for (i, (rad, tan, r, count)) in bins.iter().enumerate() {
        if *count == 0 {
            continue;
        }
        println!(
            "  {:>2} ({:.2}-{:.2})  {:7.1}   {:+.4}     {:+.4}   {:5}",
            i,
            max_r * i as f64 / bins.len() as f64,
            max_r * (i + 1) as f64 / bins.len() as f64,
            r / *count as f64,
            rad / *count as f64,
            tan / *count as f64,
            count
        );
    }

    // The four corners: a distortion model that is compensating for something
    // shows its worst at the field edge, and a per-corner number says whether
    // the pattern is radial (all four alike) or a tilt (opposite signs).
    println!("\n  residual at the field corners (mean over views):");
    for (label, sx, sy) in [
        ("top-left", 0.08, 0.08),
        ("top-right", 0.92, 0.08),
        ("bottom-left", 0.08, 0.92),
        ("bottom-right", 0.92, 0.92),
    ] {
        let (tx, ty) = (dims.0 as f32 * sx, dims.1 as f32 * sy);
        let (mut ax, mut ay, mut m) = (0.0f64, 0.0f64, 0usize);
        for (i, view) in views.iter().enumerate() {
            let mut best = f32::INFINITY;
            let mut pick = 0usize;
            for (j, p) in view.image().iter().enumerate() {
                let d = (p.x - tx).powi(2) + (p.y - ty).powi(2);
                if d < best {
                    best = d;
                    pick = j;
                }
            }
            if !best.is_finite() {
                continue;
            }
            let q = solve::project(k, &sol.poses[i], view.object()[pick]);
            ax += (q.x - view.image()[pick].x) as f64;
            ay += (q.y - view.image()[pick].y) as f64;
            m += 1;
        }
        if m > 0 {
            println!(
                "    {label:12} dx {:+.3}  dy {:+.3}  ({m} views)",
                ax / m as f64,
                ay / m as f64
            );
        }
    }

    // The board's own planarity, with no camera model in the way.
    //
    // A planar target seen by a pinhole camera is an exact homography. Whatever
    // a per-view homography cannot absorb is therefore *not* the lens: it is the
    // board leaving its own plane, or the detector misplacing points. Those two
    // want different fixes, and this number says whether either is big enough to
    // matter before any intrinsics are blamed.
    let mut homography_rms: Vec<f32> = Vec::new();
    let mut worst_h = (0.0f32, String::new());
    for (i, view) in views.iter().enumerate() {
        let Ok(h) = solve::homography(view) else {
            continue;
        };
        let mut acc = 0.0f64;
        for (object, observed) in view.object().iter().zip(view.image()) {
            let (x, y) = (object.x as f64, object.y as f64);
            let w = h[6] as f64 * x + h[7] as f64 * y + h[8] as f64;
            let px = (h[0] as f64 * x + h[1] as f64 * y + h[2] as f64) / w;
            let py = (h[3] as f64 * x + h[4] as f64 * y + h[5] as f64) / w;
            let d = ((px - observed.x as f64).powi(2) + (py - observed.y as f64).powi(2)).sqrt();
            acc += d * d;
        }
        let rms = (acc / view.len().max(1) as f64).sqrt() as f32;
        if rms > worst_h.0 {
            worst_h = (rms, names[i].clone());
        }
        homography_rms.push(rms);
    }
    if !homography_rms.is_empty() {
        let mut sorted = homography_rms.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mean = sorted.iter().map(|v| *v as f64).sum::<f64>() / sorted.len() as f64;
        println!(
            "\n  per-view homography rms (board planarity + detection, no lens): mean {mean:.4} px, \
             median {:.4}, worst {:.4} ({})",
            sorted[sorted.len() / 2],
            sorted[sorted.len() - 1],
            worst_h.1
        );
    }

    // Points per view, which is what a partial view costs.
    let mut counts: Vec<usize> = views.iter().map(|v| v.len()).collect();
    counts.sort();
    println!(
        "\n  points per view: min {}  p25 {}  median {}  p75 {}  max {}",
        counts.first().copied().unwrap_or(0),
        counts[counts.len() / 4],
        counts[counts.len() / 2],
        counts[counts.len() * 3 / 4],
        counts.last().copied().unwrap_or(0)
    );
    let _ = Point2D::new(0.0, 0.0);
}

fn pairs_in(dir: &Path) -> Vec<(String, PathBuf, PathBuf)> {
    let mut names: Vec<PathBuf> = std::fs::read_dir(dir)
        .map(|it| {
            it.filter_map(|e| e.ok())
                .map(|e| e.path())
                .filter(|p| p.is_file())
                .collect()
        })
        .unwrap_or_else(|_| Vec::new());
    names.sort();

    let mut out: Vec<(String, PathBuf, PathBuf)> = Vec::new();
    for path in names {
        let Some(stem) = path.file_stem().map(|s| s.to_string_lossy().into_owned()) else {
            continue;
        };
        let Some((base, tail)) = stem.rsplit_once('_') else {
            continue;
        };
        if tail != "0" {
            continue;
        }
        let other = path.with_file_name(format!(
            "{base}_1.{}",
            path.extension()
                .map(|e| e.to_string_lossy().into_owned())
                .unwrap_or_default()
        ));
        if other.is_file() {
            out.push((base.to_string(), path, other));
        }
    }
    out
}
