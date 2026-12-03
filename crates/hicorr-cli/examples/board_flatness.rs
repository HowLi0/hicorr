//! Whether the residual belongs to the board or to the image.
//!
//! A per-view homography is the exact model of a flat target under a pinhole
//! camera, so its residual is not the lens. It is either the board leaving its
//! plane or the detector misplacing points -- and the two are distinguishable,
//! because one is a function of where a dot is *on the board* and the other of
//! where it is *in the image*.
//!
//! Each view puts the same board cell at a different image position, so a
//! residual that follows the board stays the same when expressed in the board's
//! own coordinates, and a residual that follows the image does not. This maps
//! every residual back through the homography's Jacobian and averages per cell,
//! in micrometres of board space. A smooth surface is a warped target; a jumble
//! is the measurement.
//!
//! `cargo run -p hicorr-cli --release --example board_flatness -- <folder>`

use std::path::{Path, PathBuf};

use hicorr_io::image::load_image_2d;
use hicorr_stereo::prelude::*;
use hicorr_stereo::solve;

const SPACING: f32 = 3.5;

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
    let rows: usize = std::env::args()
        .nth(3)
        .and_then(|s| s.parse().ok())
        .unwrap_or(10);
    let cols: usize = std::env::args()
        .nth(4)
        .and_then(|s| s.parse().ok())
        .unwrap_or(12);

    let pairs = pairs_in(&dir);
    let mut spec = TargetSpec::dot_grid(rows, cols, SPACING).expect("a spec");
    spec.marks = vec![(3, 3), (6, 3), (6, 8)];

    // Accumulate the board-space residual per cell, twice: once for the even
    // views and once for the odd. A residual that belongs to the board is the
    // same in both halves; a residual that belongs to the view is not, and the
    // two maps then have nothing to do with each other.
    let cells = rows * cols;
    let mut sum = vec![(0.0f64, 0.0f64, 0usize); cells];
    let mut halves = [
        vec![(0.0f64, 0.0f64, 0usize); cells],
        vec![(0.0f64, 0.0f64, 0usize); cells],
    ];
    let mut views = 0usize;

    for (_, left, right) in &pairs {
        let path = if which == 0 { left } else { right };
        let Ok(image) = load_image_2d(path) else {
            continue;
        };
        let Ok(found) = detect(&image, &spec) else {
            continue;
        };
        let Ok(view) = found.into_view() else {
            continue;
        };
        let Ok(h) = solve::homography(&view) else {
            continue;
        };
        let parity = views % 2;
        views += 1;
        for (object, observed) in view.object().iter().zip(view.image()) {
            let (x, y) = (object.x as f64, object.y as f64);
            let w = h[6] as f64 * x + h[7] as f64 * y + h[8] as f64;
            let px = (h[0] as f64 * x + h[1] as f64 * y + h[2] as f64) / w;
            let py = (h[3] as f64 * x + h[4] as f64 * y + h[5] as f64) / w;
            let (rx, ry) = (px - observed.x as f64, py - observed.y as f64);

            // The Jacobian of the homography at this point, so the residual can
            // be expressed in millimetres of board instead of pixels of image.
            let du_dx = (h[0] as f64 - px * h[6] as f64) / w;
            let du_dy = (h[1] as f64 - px * h[7] as f64) / w;
            let dv_dx = (h[3] as f64 - py * h[6] as f64) / w;
            let dv_dy = (h[4] as f64 - py * h[7] as f64) / w;
            let det = du_dx * dv_dy - du_dy * dv_dx;
            if det.abs() < 1e-12 {
                continue;
            }
            let bx = (dv_dy * rx - du_dy * ry) / det;
            let by = (-dv_dx * rx + du_dx * ry) / det;

            let col = (object.x / SPACING + (cols as f32 - 1.0) * 0.5).round() as i64;
            let row = (object.y / SPACING + (rows as f32 - 1.0) * 0.5).round() as i64;
            if row < 0 || col < 0 || row as usize >= rows || col as usize >= cols {
                continue;
            }
            let slot = row as usize * cols + col as usize;
            sum[slot].0 += bx;
            sum[slot].1 += by;
            sum[slot].2 += 1;
            halves[parity][slot].0 += bx;
            halves[parity][slot].1 += by;
            halves[parity][slot].2 += 1;
        }
    }

    println!("{views} views, board {rows} x {cols}, residual in µm of board space");
    let mut all: Vec<(f64, f64)> = Vec::new();
    for (bx, by, n) in &sum {
        if *n > 0 {
            all.push((bx / *n as f64, by / *n as f64));
        }
    }
    if all.is_empty() {
        println!("nothing accumulated");
        return;
    }
    let mean = (
        all.iter().map(|v| v.0).sum::<f64>() / all.len() as f64,
        all.iter().map(|v| v.1).sum::<f64>() / all.len() as f64,
    );
    let rms = (all
        .iter()
        .map(|v| (v.0 - mean.0).powi(2) + (v.1 - mean.1).powi(2))
        .sum::<f64>()
        / all.len() as f64)
        .sqrt();
    println!(
        "  per-cell mean residual: rms {:.2} µm, mean ({:+.2}, {:+.2}) µm",
        rms * 1000.0,
        mean.0 * 1000.0,
        mean.1 * 1000.0
    );

    // The grid, in micrometres. A warped target reads as a smooth surface; a
    // detector reading as noise reads as a jumble of signs with no structure.
    println!("  |residual| per cell, µm:");
    for row in 0..rows {
        let mut line = String::new();
        for col in 0..cols {
            let slot = row * cols + col;
            if sum[slot].2 == 0 {
                line.push_str("    .  ");
                continue;
            }
            let bx = sum[slot].0 / sum[slot].2 as f64;
            let by = sum[slot].1 / sum[slot].2 as f64;
            line.push_str(&format!("{:6.1} ", (bx * bx + by * by).sqrt() * 1000.0));
        }
        println!("   {line}");
    }

    // Split-half agreement: the correlation between the two halves' per-cell
    // residuals. Near 1 means a fixed property of the target -- a misplaced
    // printed dot or a warp, both of which no algorithm can remove. Near 0 means
    // the error moves with the view, which is the detector or the projection.
    let mut a: Vec<(f64, f64)> = Vec::new();
    let mut b: Vec<(f64, f64)> = Vec::new();
    for i in 0..cells {
        if halves[0][i].2 >= 3 && halves[1][i].2 >= 3 {
            a.push((
                halves[0][i].0 / halves[0][i].2 as f64,
                halves[0][i].1 / halves[0][i].2 as f64,
            ));
            b.push((
                halves[1][i].0 / halves[1][i].2 as f64,
                halves[1][i].1 / halves[1][i].2 as f64,
            ));
        }
    }
    if a.len() >= 4 {
        let corr = |f: &dyn Fn(&(f64, f64)) -> f64| -> f64 {
            let n = a.len() as f64;
            let ma = a.iter().map(f).sum::<f64>() / n;
            let mb = b.iter().map(f).sum::<f64>() / n;
            let (mut sab, mut saa, mut sbb) = (0.0, 0.0, 0.0);
            for (x, y) in a.iter().zip(&b) {
                let (dx, dy) = (f(x) - ma, f(y) - mb);
                sab += dx * dy;
                saa += dx * dx;
                sbb += dy * dy;
            }
            if saa <= 0.0 || sbb <= 0.0 {
                0.0
            } else {
                sab / (saa.sqrt() * sbb.sqrt())
            }
        };
        println!(
            "\n  split-half correlation over {} cells: dx {:.3}, dy {:.3}",
            a.len(),
            corr(&|v| v.0),
            corr(&|v| v.1)
        );
        let ra = (a.iter().map(|v| v.0 * v.0 + v.1 * v.1).sum::<f64>() / a.len() as f64).sqrt();
        let rb = (b.iter().map(|v| v.0 * v.0 + v.1 * v.1).sum::<f64>() / b.len() as f64).sqrt();
        println!("  half rms: {:.2} / {:.2} µm", ra * 1000.0, rb * 1000.0);
    }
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
