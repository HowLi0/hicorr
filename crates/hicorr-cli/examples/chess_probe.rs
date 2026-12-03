//! What the checkerboard detector actually finds on a given folder.
//!
//! `detect` reports one error for the whole chain, which is the right thing for
//! an operator and the wrong thing for finding out where it stopped. This prints
//! the corner count per image, so "the grid could not be grown" can be told apart
//! from "the corners are not a lattice".
//!
//! `cargo run -p hicorr-cli --release --example chess_probe -- <folder> [rows] [cols]`

use std::path::PathBuf;

use hicorr_io::image::load_image_2d;
use hicorr_stereo::prelude::*;
use hicorr_stereo::solve::CalibOptions;
use hicorr_stereo::stereo_solve::solve_rig_with;
use hicorr_stereo::target::{detect, TargetKind, TargetSpec};

fn main() {
    let dir = PathBuf::from(
        std::env::args()
            .nth(1)
            .unwrap_or_else(|| "data/test1/calibration/Camera0".into()),
    );
    let rows: usize = std::env::args()
        .nth(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(10);
    let cols: usize = std::env::args()
        .nth(3)
        .and_then(|s| s.parse().ok())
        .unwrap_or(10);

    let spec = TargetSpec::chessboard(rows, cols, 10.0).expect("a spec");
    println!(
        "{}: chessboard {rows} x {cols} squares -> {} x {} corners",
        dir.display(),
        spec.rows,
        spec.cols
    );

    let mut names: Vec<PathBuf> = std::fs::read_dir(&dir)
        .map(|it| it.filter_map(|e| e.ok()).map(|e| e.path()).collect())
        .unwrap_or_default();
    names.sort();

    let mut ok = 0usize;
    for path in &names {
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        let image = match load_image_2d(path) {
            Ok(i) => i,
            Err(e) => {
                println!("  {name}: unreadable ({e})");
                continue;
            }
        };
        match detect(&image, &spec) {
            Ok(d) => {
                ok += 1;
                println!("  {name}: {} corners", d.len());
            }
            Err(e) => println!("  {name}: {e}"),
        }
    }
    println!("{ok} of {} images detected", names.len());

    let _ = TargetKind::Chessboard;

    // Solve, if there is a second folder beside this one.
    let Some(other) = std::env::var("PAIR_DIR").ok() else {
        return;
    };
    let other = PathBuf::from(other);
    let mut theirs: Vec<PathBuf> = std::fs::read_dir(&other)
        .map(|it| it.filter_map(|e| e.ok()).map(|e| e.path()).collect())
        .unwrap_or_default();
    theirs.sort();

    let mut views = Vec::new();
    for (i, path) in names.iter().enumerate() {
        let Some(partner) = theirs.get(i) else { continue };
        let (Ok(a), Ok(b)) = (load_image_2d(path), load_image_2d(partner)) else {
            continue;
        };
        let (Ok(left), Ok(right)) = (detect(&a, &spec), detect(&b, &spec)) else {
            continue;
        };
        // Both cameras see the same board, so the object points are identical
        // whenever both detected the whole thing.
        let mut object = Vec::new();
        let (mut l, mut r) = (Vec::new(), Vec::new());
        for (j, p) in left.object().iter().enumerate() {
            if let Some(k) = right
                .object()
                .iter()
                .position(|q| (q.x - p.x).abs() < 1e-3 && (q.y - p.y).abs() < 1e-3)
            {
                object.push(*p);
                l.push(left.image()[j]);
                r.push(right.image()[k]);
            }
        }
        if object.len() < 6 {
            continue;
        }
        if let Ok(v) = StereoView::new(object, l, r) {
            views.push(v);
        }
    }
    println!("{} paired views", views.len());
    // A plane under a pinhole camera is exactly a homography. If a single view
    // cannot be fitted to a fraction of a pixel, the corners or their order are
    // wrong and no multi-view solve can rescue it.
    for (i, v) in views.iter().enumerate().take(6) {
        if let Ok(view) = v.first_view() {
            if let Ok(h) = hicorr_stereo::solve::homography(&view) {
                let mut acc = 0.0f64;
                for (o, obs) in view.object().iter().zip(view.image()) {
                    let (x, y) = (o.x as f64, o.y as f64);
                    let w = h[6] as f64 * x + h[7] as f64 * y + h[8] as f64;
                    let px = (h[0] as f64 * x + h[1] as f64 * y + h[2] as f64) / w;
                    let py = (h[3] as f64 * x + h[4] as f64 * y + h[5] as f64) / w;
                    acc += (px - obs.x as f64).powi(2) + (py - obs.y as f64).powi(2);
                }
                println!(
                    "  view {i}: homography rms {:.3} px",
                    (acc / view.len() as f64).sqrt()
                );
            }
        }
    }
    if views.len() < 3 {
        return;
    }
    match solve_rig_with(&views, Default::default(), CalibOptions::default()) {
        Ok(rig) => {
            let k = &rig.first.intrinsics;
            let t = &rig.second.extrinsics;
            println!(
                "rms {:.4} px (per camera {:.4} / {:.4})",
                rig.report.rms, rig.report.per_camera_rms[0], rig.report.per_camera_rms[1]
            );
            println!(
                "cam0 fx {:.1} fy {:.1} cx {:.1} cy {:.1} k1 {:.4} k2 {:.4}",
                k.fx, k.fy, k.cx, k.cy, k.k1, k.k2
            );
            let mut pv: Vec<(usize, [f32; 2])> = rig
                .report
                .per_view_rms
                .iter()
                .copied()
                .enumerate()
                .collect();
            pv.sort_by(|a, b| {
                b.1[0]
                    .max(b.1[1])
                    .partial_cmp(&a.1[0].max(a.1[1]))
                    .unwrap()
            });
            println!("  per-view rms, worst first (left / right):");
            for (i, r) in pv.iter().take(14) {
                println!("    view {i:2}  {:8.3} / {:8.3} px", r[0], r[1]);
            }
            println!(
                "baseline {:.3} mm, worst epipolar {:.3} px",
                (t.tx * t.tx + t.ty * t.ty + t.tz * t.tz).sqrt(),
                rig.report.worst_epipolar
            );
        }
        Err(e) => println!("solve failed: {e}"),
    }
}
