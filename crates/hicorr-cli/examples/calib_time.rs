//! Times the calibration pipeline on the DIC Challenge stereo sample.
//!
//! Not a product: this is the tool the calibration detector is measured with,
//! because "47 poses took four minutes" is a number nobody can act on until it
//! is split into reading, detecting and solving.
//!
//! `cargo run -p hicorr-cli --release --example calib_time -- <folder> [poses]`

use std::path::{Path, PathBuf};
use std::time::Instant;

use hicorr_io::image::load_image_2d;
use hicorr_stereo::prelude::*;
use hicorr_stereo::solve::{CalibOptions, RefineOptions};
use hicorr_stereo::stereo_solve::solve_rig_with;

fn main() {
    let mut args = std::env::args().skip(1);
    let dir = PathBuf::from(
        args.next()
            .unwrap_or_else(|| "data/StereoSample5 - Experimental Tension/Cal12x9-3.5mm".into()),
    );
    let limit: usize = args
        .next()
        .and_then(|s| s.parse().ok())
        .unwrap_or(usize::MAX);

    let pairs = pairs_in(&dir);
    let n = pairs.len().min(limit);
    if std::env::var("HICORR_BOARD").is_ok() {
        boards(&dir);
        return;
    }
    if let Ok(spec) = std::env::var("HICORR_DUMP_CAM") {
        let mut it = spec.split(',').map(|v| v.parse().unwrap_or(0));
        dump_camera(&dir, it.next().unwrap_or(0), it.next().unwrap_or(0));
        return;
    }
    if let Ok(index) = std::env::var("HICORR_DUMP") {
        dump(&dir, index.parse().unwrap_or(0));
        return;
    }
    println!("{} pairs in {}", pairs.len(), dir.display());

    let mut spec = TargetSpec::dot_grid(8, 9, 3.5).expect("a spec");
    spec.marks = vec![(2, 1), (5, 1), (5, 6)];

    let mut views = Vec::new();
    let mut failed = Vec::new();
    let (mut t_read, mut t_detect) = (0.0, 0.0);

    let start = Instant::now();
    for (stem, first, second) in pairs.iter().take(n) {
        let t = Instant::now();
        let a_img = match load_image_2d(first) {
            Ok(i) => i,
            Err(e) => {
                failed.push((stem.clone(), format!("{e}")));
                continue;
            }
        };
        let b_img = match load_image_2d(second) {
            Ok(i) => i,
            Err(e) => {
                failed.push((stem.clone(), format!("{e}")));
                continue;
            }
        };
        t_read += t.elapsed().as_secs_f64();

        let t = Instant::now();
        let (a, b) = match (detect(&a_img, &spec), detect(&b_img, &spec)) {
            (Ok(a), Ok(b)) => (a, b),
            (Err(e), _) => {
                failed.push((stem.clone(), format!("left: {e}")));
                continue;
            }
            (_, Err(e)) => {
                failed.push((stem.clone(), format!("right: {e}")));
                continue;
            }
        };
        t_detect += t.elapsed().as_secs_f64();

        let mut object = Vec::new();
        let (mut left, mut right) = (Vec::new(), Vec::new());
        for (i, p) in a.object().iter().enumerate() {
            if let Some(j) = b
                .object()
                .iter()
                .position(|q| (q.x - p.x).abs() < 1e-3 && (q.y - p.y).abs() < 1e-3)
            {
                object.push(*p);
                left.push(a.image()[i]);
                right.push(b.image()[j]);
            }
        }
        if object.len() < 4 {
            failed.push((stem.clone(), format!("{} shared", object.len())));
            continue;
        }
        match StereoView::new(object, left, right) {
            Ok(v) => views.push(v),
            Err(e) => failed.push((stem.clone(), format!("pair: {e}"))),
        }
    }
    let t_detect_all = start.elapsed().as_secs_f64();

    let first_views: Vec<View> = views.iter().filter_map(|v| v.first_view().ok()).collect();
    let t = Instant::now();
    // The OpenCV flags, tried the way a user would: the default, and then the
    // two models a centred lens normally gets. Holding the principal point is
    // what a calibration does when it has been measured on a grid; zeroing the
    // tangential terms is what a lens without de-centred elements earns.
    let mut models: Vec<(&str, CalibOptions)> = vec![
        ("refine all", CalibOptions::default()),
        (
            "fix pp",
            CalibOptions {
                fix_principal_point: true,
                ..Default::default()
            },
        ),
        (
            "fix k3",
            CalibOptions {
                fix_k3: true,
                ..Default::default()
            },
        ),
        (
            "fix k2 k3",
            CalibOptions {
                fix_k2: true,
                fix_k3: true,
                ..Default::default()
            },
        ),
        (
            "zero tangential",
            CalibOptions {
                zero_tangential_dist: true,
                ..Default::default()
            },
        ),
        (
            "fix pp + zero tangential",
            CalibOptions {
                fix_principal_point: true,
                zero_tangential_dist: true,
                ..Default::default()
            },
        ),
    ];
    let mut chosen = 0usize;
    for (i, (label, flags)) in models.iter().enumerate() {
        match solve_rig_with(&views, RefineOptions::default(), *flags) {
            Ok(r) => {
                println!(
                    "  model {label:26} rms {:.4} px  fx {:.1} cx {:.1} cy {:.1} k1 {:.4} k2 {:.3} k3 {:.3} p1 {:.4} p2 {:.4}",
                    r.report.rms,
                    r.first.intrinsics.fx,
                    r.first.intrinsics.cx,
                    r.first.intrinsics.cy,
                    r.first.intrinsics.k1,
                    r.first.intrinsics.k2,
                    r.first.intrinsics.k3,
                    r.first.intrinsics.p1,
                    r.first.intrinsics.p2,
                );
                let _ = i;
            }
            Err(e) => println!("  model {label:26} failed: {e}"),
        }
    }
    let rig = match solve_rig(&views) {
        Ok(r) => r,
        Err(e) => {
            println!("solve failed: {e}");
            return;
        }
    };
    let _ = chosen;
    let _ = &models;
    let t_solve = t.elapsed().as_secs_f64();

    println!(
        "{} views, {} failed | read {:.1} s, detect {:.1} s ({:.2} s/image), total {:.1} s, solve {:.1} s",
        views.len(),
        failed.len(),
        t_read,
        t_detect,
        t_detect / (2 * views.len().max(1)) as f64,
        t_detect_all,
        t_solve
    );
    for (stem, why) in failed.iter().take(6) {
        println!("  {stem}: {why}");
    }
    {
        let rig = &rig;
        let mut z: Vec<f32> = rig.poses.iter().map(|p| p.tz).collect();
        z.sort_by(|a, b| a.partial_cmp(b).unwrap());
        for (name, cam) in [("first", &rig.first), ("second", &rig.second)] {
            let k = &cam.intrinsics;
            println!(
                    "  {name}: fx {:.1} fy {:.1} cx {:.1} cy {:.1} k1 {:.5} k2 {:.5} k3 {:.5} p1 {:.5} p2 {:.5}",
                    k.fx, k.fy, k.cx, k.cy, k.k1, k.k2, k.k3, k.p1, k.p2
                );
        }
        println!(
                "rms {:.4} px (per camera {:.4} / {:.4}), fx {:.1}, baseline {:.2} mm, target distance {:.1} mm",
                rig.report.rms,
                rig.report.per_camera_rms[0],
                rig.report.per_camera_rms[1],
                rig.first.intrinsics.fx,
                (rig.second.extrinsics.tx.powi(2)
                    + rig.second.extrinsics.ty.powi(2)
                    + rig.second.extrinsics.tz.powi(2))
                .sqrt(),
                z[z.len() / 2]
            );
        // How much each distortion term actually buys. The stereo solve
        // fits ten intrinsics per camera, and k2/k3 on a planar target are
        // exactly the terms that trade against the principal point.
        for (label, keep) in [
            ("k1 k2 k3 p1 p2", [true, true, true, true, true]),
            ("k1 k2", [true, true, false, false, false]),
            ("k1", [true, false, false, false, false]),
        ] {
            let mut k = rig.first.intrinsics;
            if !keep[0] {
                k.k1 = 0.0;
            }
            if !keep[1] {
                k.k2 = 0.0;
            }
            if !keep[2] {
                k.k3 = 0.0;
            }
            if !keep[3] {
                k.p1 = 0.0;
            }
            if !keep[4] {
                k.p2 = 0.0;
            }
            if let Ok(r) = hicorr_stereo::solve::report(&first_views, &k, &rig.poses) {
                println!("  model {label:18} rms {:.4} px", r.rms);
            }
        }
        let d = z[z.len() / 2];
        if let Ok((px, py)) = hicorr::parallax_at(&rig.first, &rig.second, d) {
            println!("parallax at that distance: ({px:.1}, {py:.1}) px");
        }
        if std::env::var("HICORR_STEREO").is_ok() {
            temporal(rig);
            disparity(rig);
            stereo(rig);
        }
    }
}

/// The `_0` / `_1` pairing, kept here so the example does not depend on the
/// app crate (which pulls in a web view).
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

/// One stereo pair through the whole 3D chain, printing what each stage found.
///
/// The chain is the one the application runs: one stereo match for the epoch
/// (`StereoReference::measure`, timed on its own), then two 2D tracks and a
/// triangulation per frame. There is no per-frame epipolar search to time,
/// which is why this prints a `reference` line and a `frame` line rather than a
/// six-row stage table.
fn stereo(rig: &Rig) {
    use hicorr::{Dic2DSPlan, StereoReference, StereoSequence, TrackSeed};
    use hicorr_core::poi::Poi2D;
    use std::sync::Arc;

    let root = PathBuf::from("data/StereoSample5 - Experimental Tension/StereoTensile-LR");
    let pick = |view: &str, index: usize| -> Arc<hicorr_core::image::Image2D> {
        let dir = root.join(view);
        let mut names: Vec<PathBuf> = std::fs::read_dir(&dir)
            .map(|it| it.filter_map(|e| e.ok()).map(|e| e.path()).collect())
            .unwrap_or_else(|_| Vec::new());
        names.sort();
        Arc::new(load_image_2d(&names[index]).expect("a frame"))
    };
    let (a, b) = (pick("L", 0), pick("L", 1));
    let (c, d) = (pick("R", 0), pick("R", 1));
    let (w, h) = a.dims();

    let distance = {
        let mut z: Vec<f32> = rig.poses.iter().map(|p| p.tz.abs()).collect();
        z.sort_by(|a, b| a.partial_cmp(b).unwrap());
        z[z.len() / 2]
    };
    println!("stereo: working distance {distance:.1} mm, frame {w} x {h}");

    let radius = 24;
    let margin = 2 * radius + 8;
    let mut pois = Vec::new();
    let mut y = margin as f32;
    while (y as i32) + margin < h as i32 {
        let mut x = margin as f32;
        while (x as i32) + margin < w as i32 {
            pois.push(Poi2D::new(x, y));
            x += 40.0;
        }
        y += 40.0;
    }
    println!("{} POIs", pois.len());

    let plan = Dic2DSPlan {
        subset_radius: (radius, radius),
        stereo_subset_radius: (radius, radius),
        ..Dic2DSPlan::default()
    };
    let plan = match plan.with_parallax_plane_from(&rig.first, &rig.second, distance, (w, h)) {
        Ok(p) => p,
        Err(e) => {
            println!("parallax plane failed: {e}");
            return;
        }
    }
    // Four POI spacings, eight neighbours: the same default the application
    // gives a 3D run, so this reports what an operator would see.
    .with_strain(160.0, 8);
    println!(
        "parallax coefficients x {:?} y {:?}",
        plan.parallax_coefficients.unwrap().0,
        plan.parallax_coefficients.unwrap().1
    );

    // A sequence with reference updating, which is the case the single pair
    // cannot show: the increment is small only while the reference is recent.
    if let Some(n) = std::env::var("HICORR_SEQ")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
    {
        let refresh = std::env::var("HICORR_REFRESH")
            .ok()
            .and_then(|v| v.parse::<usize>().ok());
        let mut plan = plan.clone();
        plan.refresh_every = refresh;

        let t = Instant::now();
        let reference = match StereoReference::measure(
            &a,
            &c,
            &rig.first,
            &rig.second,
            &pois,
            &plan,
        ) {
            Ok(r) => r,
            Err(e) => {
                println!("reference state failed: {e}");
                return;
            }
        };
        let reference_ms = t.elapsed().as_secs_f64() * 1e3;
        println!(
            "\nreference state (once per epoch): {reference_ms:.0} ms, {}/{} reconstructed",
            reference.reconstructed(),
            pois.len()
        );
        let mut sequence = StereoSequence::new(
            reference,
            pois.iter().map(|p| p.location).collect(),
            0,
        );
        println!("sequence: {n} frames, refresh {refresh:?}");
        for k in 1..=n {
            let l = pick("L", k);
            let r = pick("R", k);

            // SIFT for the frames where the increment is larger than a subset
            // can search. The dataset strides 25 frames between images once the
            // test gets going, which is well past what FFT-CC's one-subset
            // window can follow.
            let pairs = if std::env::var("HICORR_SIFT").is_ok() {
                let mut config = hicorr::hicorr_sift::Sift2DConfig::default();
                config.upsample = false;
                config.n_features = 4000;
                let detector = hicorr::hicorr_sift::Sift2D::with_config(config);
                let rf = detector.detect(sequence.reference().left());
                let tf = detector.detect(&l);
                let matched = hicorr::hicorr_sift::match_features(
                    &rf.descriptors,
                    &tf.descriptors,
                    detector.matching_ratio(),
                );
                if matched.is_empty() {
                    None
                } else {
                    let from: Vec<hicorr_core::point::Point2D> = matched
                        .iter()
                        .map(|&(i, _)| {
                            hicorr_core::point::Point2D::new(rf.keypoints[i].x, rf.keypoints[i].y)
                        })
                        .collect();
                    let to: Vec<hicorr_core::point::Point2D> = matched
                        .iter()
                        .map(|&(_, j)| {
                            hicorr_core::point::Point2D::new(tf.keypoints[j].x, tf.keypoints[j].y)
                        })
                        .collect();
                    Some((from, to))
                }
            } else {
                None
            };

            // The seed is the caller's choice; the re-reference policy is the
            // sequence's. `Previous` is the steady state -- and the reason a
            // frame costs two IC-GN passes instead of a search.
            let seed = match &pairs {
                Some(p) => TrackSeed::Feature(p),
                None => TrackSeed::Previous,
            };
            let t = Instant::now();
            let report = match sequence.track(&l, &r, &plan, seed) {
                Ok(v) => v,
                Err(e) => {
                    println!("  frame {k}: failed {e}");
                    break;
                }
            };
            let ms = t.elapsed().as_secs_f64() * 1e3;
            let refreshed = refresh.is_some_and(|e| k % e.max(1) == 0) && k < n;
            println!(
                "  frame {k:2}: {:4}/{} matched, {:.0} ms, epi rms {:.3} px{}",
                report
                    .pois
                    .iter()
                    .filter(|p| p.result.r1t2_zncc >= 0.9)
                    .count(),
                report.pois.len(),
                ms,
                report.epipolar_rms,
                if refreshed { "  <- refresh" } else { "" }
            );
            if refreshed {
                if let Err(e) = sequence.re_reference(
                    &report,
                    l.clone(),
                    r.clone(),
                    &rig.first,
                    &rig.second,
                    0.9,
                    k,
                ) {
                    println!("  frame {k}: re-reference failed {e}");
                    break;
                }
            }
        }
    }

    // ------------------------------------------------------------------
    // One pair, with every number the chain can produce.
    // ------------------------------------------------------------------
    let t = Instant::now();
    let reference = match StereoReference::measure(&a, &c, &rig.first, &rig.second, &pois, &plan) {
        Ok(r) => r,
        Err(e) => {
            println!("reference state failed: {e}");
            return;
        }
    };
    let reference_ms = t.elapsed().as_secs_f64() * 1e3;
    println!(
        "\nreference match (once): {reference_ms:.0} ms, {}/{} reconstructed",
        reference.reconstructed(),
        pois.len()
    );
    let mut sequence = StereoSequence::new(
        reference,
        pois.iter().map(|p| p.location).collect(),
        0,
    );

    let t = Instant::now();
    let report = match sequence.track(&b, &d, &plan, TrackSeed::Scratch) {
        Ok(r) => r,
        Err(e) => {
            println!("frame failed: {e}");
            return;
        }
    };
    let frame_ms = t.elapsed().as_secs_f64() * 1e3;
    println!(
        "frame (two tracks + triangulation): {frame_ms:.0} ms, {} matched, epi rms {:.3} px",
        report
            .pois
            .iter()
            .filter(|p| p.result.r1t2_zncc >= 0.9)
            .count(),
        report.epipolar_rms
    );
    for stage in &report.stages {
        println!(
            "  {:<20} valid {}/{} rejected {} zncc {:.3}  {:6.1} ms",
            stage.stage,
            stage.valid,
            stage.pois,
            stage.rejected,
            stage.mean_zncc,
            stage.elapsed.as_secs_f64() * 1e3
        );
    }

    // The one check that does not use the calibration target at all: the
    // specimen's own correspondences, measured against the fundamental matrix
    // the calibration implies. A calibration that is wrong in its principal
    // point or its distortion shows up here as a systematic residual, on data
    // it never saw. The per-point residual is already in the record, computed
    // the same way -- one definition of the number rather than two.
    let mut res: Vec<f32> = report
        .pois
        .iter()
        .filter(|p| p.result.r1r2_zncc > 0.0)
        .map(|p| p.result.epipolar_residual)
        .filter(|r| r.is_finite())
        .collect();
    res.sort_by(|a, b| a.partial_cmp(b).unwrap());
    if !res.is_empty() {
        let n = res.len();
        println!(
            "specimen epipolar residual: median {:.3} px, p90 {:.3}, worst {:.3} ({} points)",
            res[n / 2],
            res[(n * 9) / 10],
            res[n - 1],
            n
        );
    }

    let mut z: Vec<f32> = report
        .pois
        .iter()
        .filter(|p| p.result.r1t2_zncc >= 0.9)
        .map(|p| p.ref_coor.z)
        .collect();
    z.sort_by(|a, b| a.partial_cmp(b).unwrap());
    if !z.is_empty() {
        println!(
            "depth {:.2} mm .. {:.2} mm (spread {:.2})",
            z[0],
            z[z.len() - 1],
            z[z.len() - 1] - z[0]
        );
    }

    // Flatness, from the same function the application reports: a flat coupon
    // is the one case where a correspondence that is right on its epipolar line
    // but at the wrong place along it is directly visible.
    let cloud: Vec<[f32; 4]> = report
        .pois
        .iter()
        .filter(|p| p.result.r1t2_zncc >= 0.9)
        .map(|p| {
            [
                p.ref_coor.x,
                p.ref_coor.y,
                p.ref_coor.z,
                p.result.r1t2_zncc,
            ]
        })
        .collect();
    match hicorr::stereo_pipeline::strain_range(&report.pois, 0.9) {
        Some(r) => println!(
            "strain: major in-plane p05 {:+.1} ue, median {:+.1}, p95 {:+.1} ({} points)",
            r.p05 * 1e6,
            r.median * 1e6,
            r.p95 * 1e6,
            r.points
        ),
        None => println!("strain: not enough fitted points"),
    }
    match hicorr::stereo_pipeline::planarity(&cloud) {
        Some(p) => println!(
            "flatness: rms {:.4} mm, worst {:.4} mm over {} points ({} dropped as gross)",
            p.rms, p.worst, p.used, p.dropped
        ),
        None => println!("flatness: not enough points to fit a plane"),
    }
}

/// A plain 2D correlation of one camera's frame pair, to separate "the temporal
/// match is fine and the stereo stages are not" from the other way round.
#[allow(dead_code)]
fn temporal(rig: &Rig) {
    use hicorr::{correlate_2d, Dic2DPlan};
    use hicorr_core::poi::Poi2D;
    use std::sync::Arc;

    let root = PathBuf::from("data/StereoSample5 - Experimental Tension/StereoTensile-LR/L");
    let mut names: Vec<PathBuf> = std::fs::read_dir(&root)
        .map(|it| it.filter_map(|e| e.ok()).map(|e| e.path()).collect())
        .unwrap_or_default();
    names.sort();
    let a = Arc::new(load_image_2d(&names[0]).expect("a frame"));
    let b = Arc::new(load_image_2d(&names[1]).expect("a frame"));
    let (w, h) = a.dims();
    let _ = rig;

    let mut pois = Vec::new();
    let mut y = 60.0f32;
    while (y as usize) + 60 < h {
        let mut x = 60.0f32;
        while (x as usize) + 60 < w {
            pois.push(Poi2D::new(x, y));
            x += 200.0;
        }
        y += 200.0;
    }
    let plan = Dic2DPlan {
        subset_radius: (24, 24),
        ..Dic2DPlan::default()
    };
    let t = Instant::now();
    let report = correlate_2d(a, b, pois, &plan).expect("correlates");
    println!("temporal 2D: {} ms", t.elapsed().as_secs_f64() * 1e3);
    let mut us: Vec<f32> = Vec::new();
    let mut vs: Vec<f32> = Vec::new();
    let mut zs: Vec<f32> = Vec::new();
    for p in &report.pois {
        us.push(p.deformation.u);
        vs.push(p.deformation.v);
        zs.push(p.result.zncc);
    }
    let stat = |v: &mut Vec<f32>| {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        (v[0], v[v.len() / 2], v[v.len() - 1])
    };
    let (u0, u1, u2) = stat(&mut us);
    let (v0, v1, v2) = stat(&mut vs);
    let (z0, z1, z2) = stat(&mut zs);
    println!("  u {u0:.2} .. {u1:.2} .. {u2:.2}");
    println!("  v {v0:.2} .. {v1:.2} .. {v2:.2}");
    println!("  zncc {z0:.3} .. {z1:.3} .. {z2:.3}");
}

/// Brute-force the disparity at a handful of points, to see whether the plane
/// model is right or whether the search radius is simply too small.
#[allow(dead_code)]
fn disparity(rig: &Rig) {
    use hicorr_core::poi::Poi2D;
    use hicorr_core::point::Point2D;
    use hicorr_stereo::epipolar::EpipolarSearch;
    use std::sync::Arc;

    let root = PathBuf::from("data/StereoSample5 - Experimental Tension/StereoTensile-LR");
    let mut left: Vec<PathBuf> = std::fs::read_dir(root.join("L"))
        .map(|it| it.filter_map(|e| e.ok()).map(|e| e.path()).collect())
        .unwrap_or_default();
    left.sort();
    let mut right: Vec<PathBuf> = std::fs::read_dir(root.join("R"))
        .map(|it| it.filter_map(|e| e.ok()).map(|e| e.path()).collect())
        .unwrap_or_default();
    right.sort();
    let a = Arc::new(load_image_2d(&left[0]).expect("a frame"));
    let c = Arc::new(load_image_2d(&right[0]).expect("a frame"));
    let (w, h) = a.dims();

    let distance = {
        let mut z: Vec<f32> = rig.poses.iter().map(|p| p.tz.abs()).collect();
        z.sort_by(|a, b| a.partial_cmp(b).unwrap());
        z[z.len() / 2]
    };
    let (cx, cy) =
        hicorr::parallax_plane_at(&rig.first, &rig.second, distance, (w, h)).expect("a plane");

    let mut search = EpipolarSearch::new(
        rig.first.clone(),
        rig.second.clone(),
        a,
        c,
        (24, 24),
        (400, 4),
    )
    .expect("a search");
    search.set_parallax_coefficients([0.0; 3], [0.0; 3]);
    search.prepare().expect("prepared");

    let mut pois = Vec::new();
    for j in 0..3 {
        for i in 0..3 {
            let x = 200.0 + i as f32 * (w as f32 - 400.0) / 2.0;
            let y = 200.0 + j as f32 * (h as f32 - 400.0) / 2.0;
            pois.push(Poi2D::new(x, y));
        }
    }
    let mut ws = hicorr_dic::config::Dic2D::workspace(&search);
    let mut c1 = rig.first.clone();
    let mut c2 = rig.second.clone();
    c1.prepare(h, w).expect("a map");
    c2.prepare(h, w).expect("a map");
    let vision = hicorr_stereo::stereovision::Stereovision::new(c1, c2).expect("stereo");
    println!("disparity: model at centre ({:.1}, {:.1})", cx[2], cy[2]);
    for d in [120.0f32, 188.1, 250.0, 350.0, 500.0, 700.0] {
        if let Ok((mx, my)) = hicorr::parallax_plane_at(&rig.first, &rig.second, d, (w, h)) {
            let at = |px: f32, py: f32| {
                let (dx, dy) = (px - w as f32 * 0.5, py - h as f32 * 0.5);
                (
                    mx[0] * dx + mx[1] * dy + mx[2],
                    my[0] * dx + my[1] * dy + my[2],
                )
            };
            let (l, _) = at(200.0, 1024.0);
            let (c, _) = at(1224.0, 1024.0);
            let (r, _) = at(2248.0, 1024.0);
            println!(
                "  d {d:6.1}: dx left {l:7.2} centre {c:7.2} right {r:7.2}  swing {:.1}",
                l - r
            );
        }
    }
    for mut poi in pois {
        let (px, py) = (poi.location.x, poi.location.y);
        let (dx, dy) = (px - w as f32 * 0.5, py - h as f32 * 0.5);
        let mx = cx[0] * dx + cx[1] * dy + cx[2];
        let my = cy[0] * dx + cy[1] * dy + cy[2];
        hicorr_dic::config::Dic2D::compute(&search, &mut poi, &mut ws);
        let matched = Point2D::new(px + poi.deformation.u, py + poi.deformation.v);
        let depth = vision
            .reconstruct(Point2D::new(px, py), matched)
            .map(|p| format!("z {:.1}", p.z))
            .unwrap_or_else(|e| format!("{e}"));
        println!(
            "  ({px:6.0},{py:6.0}) found ({:7.2},{:7.2}) zncc {:.3}   model ({mx:7.2},{my:7.2})  {depth}",
            poi.deformation.u, poi.deformation.v, poi.result.zncc
        );
    }
}

/// What the images alone say about the board: how big the lattice is, and where
/// the marked dots sit on it.
///
/// No target spec is given -- that is the point. `find_circles_grid_sized` is
/// asked for the largest grid it can grow, and the answer is what the images
/// contain rather than what a header says they should.
#[allow(dead_code)]
fn boards(dir: &Path) {
    use hicorr_stereo::circlesgrid::{find_circles_grid_sized, CirclesGridFinderParameters};
    use hicorr_stereo::target::dot_candidates;

    let spec = TargetSpec::dot_grid(8, 9, 3.5).expect("a spec");
    let mut spec = spec;
    spec.marks = vec![(2, 1), (5, 1), (5, 6)];
    let pairs = pairs_in(dir);

    for (stem, left, _right) in pairs.iter().take(12) {
        let image = match load_image_2d(left) {
            Ok(i) => i,
            Err(_) => continue,
        };
        // The detector needs *some* kind to run; `dot_grid` only changes the
        // shape filters, not the count.
        let dots = dot_candidates(&image, &spec);
        if dots.len() < 8 {
            println!("  {stem}: {} dots", dots.len());
            continue;
        }
        let mut nearest: Vec<f32> = Vec::new();
        for (i, p) in dots.iter().enumerate() {
            let mut best = f32::INFINITY;
            for (j, q) in dots.iter().enumerate() {
                if i == j {
                    continue;
                }
                best = best.min(((q.x - p.x).powi(2) + (q.y - p.y).powi(2)).sqrt());
            }
            nearest.push(best);
        }
        nearest.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let step = nearest[nearest.len() / 2];
        let params = CirclesGridFinderParameters::for_step(step);
        match find_circles_grid_sized(&dots, 30, 30, &params, false) {
            Some(grid) => {
                let (rows, cols) = grid.dims();
                println!(
                    "  {stem}: {} dots, step {:.1}, grid {rows} x {cols}, {} cells",
                    dots.len(),
                    step,
                    grid.holes.iter().map(|r| r.len()).sum::<usize>()
                );
            }
            None => println!("  {stem}: {} dots, step {:.1}, no grid", dots.len(), step),
        }
    }
}

/// Write a calibration frame as a PNG, downsampled, so it can be looked at.
#[allow(dead_code)]
fn dump(dir: &Path, index: usize) {
    use hicorr_io::image::save_image_2d_scaled;
    let pairs = pairs_in(dir);
    let (stem, left, _) = &pairs[index.min(pairs.len() - 1)];
    let image = load_image_2d(left).expect("a frame");
    let out = format!("target/probe-{stem}.png");
    save_image_2d_scaled(&out, &image, 255.0).expect("writes");
    println!("{out} {} x {}", image.width(), image.height());
}

/// Dump a specific camera of a specific pose, for looking at.
#[allow(dead_code)]
fn dump_camera(dir: &Path, pose: usize, camera: usize) {
    use hicorr_io::image::save_image_2d_scaled;
    let pairs = pairs_in(dir);
    let pair = &pairs[pose.min(pairs.len() - 1)];
    let path = if camera == 0 { &pair.1 } else { &pair.2 };
    let image = load_image_2d(path).expect("a frame");
    let out = format!("target/probe-{}-c{camera}.png", pair.0);
    save_image_2d_scaled(&out, &image, 255.0).expect("writes");
    println!("{out}");
}
