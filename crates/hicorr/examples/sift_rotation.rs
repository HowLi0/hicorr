//! Validate `Sift2D` against the original implementation's own 2D DIC example.
//!
//! The original implementation ships a pair of images and the keypoint matches its own
//! `test_2d_dic_sift_icgn2.cpp` produced from them:
//!
//! | File | What it is |
//! |---|---|
//! | `rotation_000.tif` | 512x512 8-bit reference frame |
//! | `rotation_170.tif` | the same scene rotated by about -170 degrees |
//! | `rotation_170_matched_kp.csv` | 7665 matched pairs, `x_ref,y_ref,x_tar,y_tar` |
//!
//! The reference was produced by OpenCV's `cv::SIFT` at its default settings
//! plus a FLANN ratio test at 0.8, which is exactly what the original implementation's `SIFT2D`
//! wraps and exactly what this crate reimplements from the paper. Two
//! independent implementations will not agree keypoint-for-keypoint -- the
//! scale-space discretisation and the descriptor interpolation both differ in
//! the last decimal -- so comparing coordinates one by one would be measuring
//! noise. What *is* comparable, and what DIC actually consumes, is the motion
//! the matches encode:
//!
//! 1. **How many survive the ratio test**, against the reference's 7665.
//! 2. **The similarity transform** `tar = s R(theta) ref + t` fitted to each
//!    set. If our features are real, both fits describe the same rotation.
//! 3. **How well our matches fit that transform.** A rotation is rigid, so the
//!    residual is a direct measure of match quality with no model to hide in.
//! 4. **Whether we found the same physical features**, by measuring how close
//!    each reference keypoint is to our nearest one.
//!
//! ```text
//! cargo run --release --example sift_rotation
//! cargo run --release --example sift_rotation -- <dir with the original implementation files>
//! ```

use hicorr::prelude::*;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// The reference table, split into reference-side and target-side coordinates.
type Pairs = (Vec<(f64, f64)>, Vec<(f64, f64)>);

/// The error type this example reports failures with.
type Err = hicorr::hicorr_core::error::CorrError;

/// Build a plain message error, so the loader can use `?` without importing
/// the whole error enum at every call site.
fn fail(msg: String) -> Err {
    Err::Other(msg)
}

/// Where the reference dataset lives.
///
/// Set `HICORR_REFERENCE_DIR` to the directory holding the reference images and
/// the match table. There is no built-in default: the dataset is not part of
/// this repository.
fn default_dir() -> std::path::PathBuf {
    std::env::var_os("HICORR_REFERENCE_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from("."))
}

/// How many timed repetitions to run; the minimum is reported.
const REPEATS: usize = 5;

// ---------------------------------------------------------------------------
// Similarity fitting
// ---------------------------------------------------------------------------

/// The similarity `tar = s * R(theta) * ref + t`, stored as `w = c z + d` in
/// the complex plane with `c = s * (cos theta + i sin theta)`.
///
/// Treating the plane as `C` rather than as two coupled real equations is not
/// just shorter: the closed form below is the exact least-squares solution, so
/// there is no normal matrix to invert and no conditioning to worry about.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Similarity {
    /// `s * cos(theta)`
    a: f64,
    /// `s * sin(theta)`
    b: f64,
    tx: f64,
    ty: f64,
}

impl Similarity {
    fn scale(&self) -> f64 {
        (self.a * self.a + self.b * self.b).sqrt()
    }

    /// Rotation in degrees.
    fn degrees(&self) -> f64 {
        self.b.atan2(self.a).to_degrees()
    }

    fn apply(&self, x: f64, y: f64) -> (f64, f64) {
        (
            self.a * x - self.b * y + self.tx,
            self.b * x + self.a * y + self.ty,
        )
    }
}

/// Least-squares similarity from `src` to `dst`, using only the listed indices.
///
/// Returns `None` when the selected points are collinear or fewer than two,
/// either of which leaves the rotation undetermined.
fn fit_similarity(src: &[(f64, f64)], dst: &[(f64, f64)], keep: &[usize]) -> Option<Similarity> {
    if keep.len() < 2 {
        return None;
    }
    let n = keep.len() as f64;
    let (mut mx, mut my, mut nx, mut ny) = (0.0, 0.0, 0.0, 0.0);
    for &i in keep {
        mx += src[i].0;
        my += src[i].1;
        nx += dst[i].0;
        ny += dst[i].1;
    }
    (mx, my, nx, ny) = (mx / n, my / n, nx / n, ny / n);

    // c = sum(u* v) / sum(|u|^2), with u and v the mean-centred coordinates.
    let (mut num_re, mut num_im, mut den) = (0.0, 0.0, 0.0);
    for &i in keep {
        let (ux, uy) = (src[i].0 - mx, src[i].1 - my);
        let (vx, vy) = (dst[i].0 - nx, dst[i].1 - ny);
        // u* v = (ux - i uy)(vx + i vy)
        num_re += ux * vx + uy * vy;
        num_im += ux * vy - uy * vx;
        den += ux * ux + uy * uy;
    }
    if den <= f64::EPSILON {
        return None;
    }
    let (a, b) = (num_re / den, num_im / den);
    Some(Similarity {
        a,
        b,
        tx: nx - (a * mx - b * my),
        ty: ny - (b * mx + a * my),
    })
}

/// Fit a similarity while rejecting outliers, by three rounds of
/// fit -> drop everything beyond `k` robust sigmas -> refit.
///
/// `sigma` is estimated from the median absolute residual, so a handful of
/// gross mismatches inflate it only mildly and the first round already removes
/// them. Three rounds is plenty: each one can only shrink the inlier set, and
/// by the second the set is stable on this data.
fn fit_robust(src: &[(f64, f64)], dst: &[(f64, f64)], k: f64) -> Option<(Similarity, Vec<usize>)> {
    let mut keep: Vec<usize> = (0..src.len()).collect();
    let mut best = None;
    for _ in 0..3 {
        let sim = fit_similarity(src, dst, &keep)?;
        let mut res: Vec<f64> = keep
            .iter()
            .map(|&i| {
                let (px, py) = sim.apply(src[i].0, src[i].1);
                ((px - dst[i].0).powi(2) + (py - dst[i].1).powi(2)).sqrt()
            })
            .collect();
        let mut sorted = res.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let median = sorted[sorted.len() / 2];
        // 1.4826 converts a median absolute deviation to a Gaussian sigma.
        let sigma = (1.4826 * median).max(1e-6);
        res.clear();
        keep = (0..src.len())
            .filter(|&i| {
                let (px, py) = sim.apply(src[i].0, src[i].1);
                ((px - dst[i].0).powi(2) + (py - dst[i].1).powi(2)).sqrt() <= k * sigma
            })
            .collect();
        if keep.len() < 3 {
            return best.map(|(s, _)| (s, (0..src.len()).collect()));
        }
        best = Some((sim, keep.clone()));
    }
    best
}

/// Residuals of every pair under a fixed transform.
fn residuals(sim: &Similarity, src: &[(f64, f64)], dst: &[(f64, f64)]) -> Vec<f64> {
    src.iter()
        .zip(dst)
        .map(|(&(x, y), &(px, py))| {
            let (qx, qy) = sim.apply(x, y);
            ((qx - px).powi(2) + (qy - py).powi(2)).sqrt()
        })
        .collect()
}

fn describe(label: &str, res: &[f64]) -> String {
    if res.is_empty() {
        return format!("{label}: (no pairs)");
    }
    let mut s = res.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = s.len();
    let rms = (s.iter().map(|v| v * v).sum::<f64>() / n as f64).sqrt();
    format!(
        "{label}: n = {n:5}  median {:6.3} px  RMS {:6.3} px  p95 {:6.3} px  max {:7.3} px",
        s[n / 2],
        rms,
        s[(n * 95) / 100],
        s[n - 1]
    )
}

// ---------------------------------------------------------------------------
// Data loading
// ---------------------------------------------------------------------------

/// Read the original implementation's `x_ref,y_ref,x_tar,y_tar` match table.
fn read_reference_pairs(path: &Path) -> Result<Pairs> {
    let text =
        std::fs::read_to_string(path).map_err(|e| fail(format!("{}: {e}", path.display())))?;
    let mut src = Vec::new();
    let mut dst = Vec::new();
    for (line_no, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with("x_ref") {
            continue;
        }
        let mut it = line.split(',');
        let mut next = || -> Option<f64> { it.next()?.trim().parse::<f64>().ok() };
        match (next(), next(), next(), next()) {
            (Some(x0), Some(y0), Some(x1), Some(y1)) => {
                src.push((x0, y0));
                dst.push((x1, y1));
            }
            _ => {
                return Err(fail(format!(
                    "{}:{}: expected four numbers, got {line:?}",
                    path.display(),
                    line_no + 1
                )))
            }
        }
    }
    Ok((src, dst))
}

/// Minimum wall time over `REPEATS` runs of `f`, plus the median.
///
/// The minimum is the honest number for a throughput measurement: scheduling
/// noise, cache interference and frequency scaling only ever add time, so the
/// fastest observed run is the closest estimate of the cost of the work itself.
fn timed<T>(mut f: impl FnMut() -> T) -> (T, f64, f64) {
    let mut times = Vec::with_capacity(REPEATS);
    let mut last = f();
    for _ in 0..REPEATS {
        let t = Instant::now();
        last = f();
        times.push(t.elapsed().as_secs_f64() * 1e3);
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (last, times[0], times[REPEATS / 2])
}

/// For each point in `a`, the distance to the closest point in `b` and its
/// index.
///
/// Brute force: a few thousand points squared is tens of millions of distance
/// evaluations, which is far below the cost of building an index and is not
/// worth a dependency here.
fn nearest_with_index(a: &[(f64, f64)], b: &[(f64, f64)]) -> Vec<(f64, usize)> {
    a.iter()
        .map(|&(ax, ay)| {
            let mut best = (f64::INFINITY, 0usize);
            for (j, &(bx, by)) in b.iter().enumerate() {
                let d = ((ax - bx).powi(2) + (ay - by).powi(2)).sqrt();
                if d < best.0 {
                    best = (d, j);
                }
            }
            best
        })
        .collect()
}

fn main() -> Result<()> {
    let dir: PathBuf = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(default_dir()));

    let ref_path = dir.join("rotation_000.tif");
    let tar_path = dir.join("rotation_170.tif");
    let csv_path = dir.join("rotation_170_matched_kp.csv");
    for p in [&ref_path, &tar_path] {
        if !p.exists() {
            eprintln!(
                "missing {}\n\nPass the directory holding the original implementation's 2D DIC example files:\n  \
                 cargo run --release --example sift_rotation -- <dir>",
                p.display()
            );
            std::process::exit(2);
        }
    }

    println!("the original implementation 2D DIC example -- SIFT2D validation");
    println!("===========================================\n");

    let reference = load_image_2d(&ref_path)?;
    let target = load_image_2d(&tar_path)?;
    let (rw, rh) = reference.dims();
    let (tw, th) = target.dims();
    println!("reference {rw}x{rh}   {:?}", ref_path.file_name().unwrap());
    println!("target    {tw}x{th}   {:?}", tar_path.file_name().unwrap());
    println!("backend   {}\n", hicorr::hicorr_core::simd::backend());

    let sift = Sift2D::new();

    // ---- detection -------------------------------------------------------
    let (ref_features, ref_ms, ref_med) = timed(|| sift.detect(&reference));
    let (tar_features, tar_ms, tar_med) = timed(|| sift.detect(&target));
    println!(
        "detect  reference {:5} keypoints   {:8.2} ms (median {:8.2})",
        ref_features.len(),
        ref_ms,
        ref_med
    );
    println!(
        "detect  target    {:5} keypoints   {:8.2} ms (median {:8.2})",
        tar_features.len(),
        tar_ms,
        tar_med
    );

    // ---- matching --------------------------------------------------------
    // Timed against the already-extracted features, so this measures matching
    // alone.  `Sift2D::compute` re-runs both detections internally and would
    // report their cost as part of the match.
    let (pairs, match_ms, match_med) = timed(|| {
        match_features(
            &ref_features.descriptors,
            &tar_features.descriptors,
            sift.matching_ratio(),
        )
    });
    println!(
        "match             {:5} pairs        {:8.2} ms (median {:8.2})   ratio {:.2}",
        pairs.len(),
        match_ms,
        match_med,
        sift.matching_ratio()
    );
    println!(
        "                  {} x {} descriptors = {:.2} G distance evaluations",
        ref_features.len(),
        tar_features.len(),
        ref_features.len() as f64 * tar_features.len() as f64 / 1e9
    );

    // The whole pipeline as a caller runs it, for a like-for-like number.
    let (matches, full_ms, full_med) = timed(|| sift.compute(&reference, &target));
    println!(
        "  end-to-end detect+match {:8.2} ms (median {:8.2})\n",
        full_ms, full_med
    );

    let ours_src: Vec<(f64, f64)> = matches
        .ref_points
        .iter()
        .map(|p| (p.x as f64, p.y as f64))
        .collect();
    let ours_dst: Vec<(f64, f64)> = matches
        .tar_points
        .iter()
        .map(|p| (p.x as f64, p.y as f64))
        .collect();

    // ---- reference table -------------------------------------------------
    if !csv_path.exists() {
        println!("no {} -- skipping the comparison", csv_path.display());
        return Ok(());
    }
    let (ref_src, ref_dst) = read_reference_pairs(&csv_path)?;
    println!(
        "reference table   {} pairs   {:?}\n",
        ref_src.len(),
        csv_path.file_name().unwrap()
    );

    // ---- 1. how many survive --------------------------------------------
    println!("1. matches surviving the ratio test");
    println!("   ours      {:5}", ours_src.len());
    println!("   the original implementation  {:5}", ref_src.len());
    let ratio = ours_src.len() as f64 / ref_src.len() as f64;
    println!("   ratio     {ratio:5.2}x\n");

    // ---- 2. the motion each set encodes ---------------------------------
    println!("2. similarity `tar = s R(theta) ref + t` fitted to each set");
    let ours_fit = fit_robust(&ours_src, &ours_dst, 3.0);
    let ref_fit = fit_robust(&ref_src, &ref_dst, 3.0);
    let (Some((ours_sim, ours_in)), Some((ref_sim, ref_in))) = (ours_fit, ref_fit) else {
        println!("   a fit failed -- not enough usable pairs");
        return Ok(());
    };
    let row = |label: &str, s: &Similarity, inliers: usize, total: usize| {
        println!(
            "   {label:<9} theta {:9.5} deg   scale {:8.6}   t ({:9.4}, {:9.4})   inliers {inliers}/{total}",
            s.degrees(),
            s.scale(),
            s.tx,
            s.ty
        );
    };
    row("ours", &ours_sim, ours_in.len(), ours_src.len());
    row("the original implementation", &ref_sim, ref_in.len(), ref_src.len());
    println!(
        "   agreement: dtheta {:9.5} deg   dscale {:10.7}   dt ({:8.4}, {:8.4}) px\n",
        ours_sim.degrees() - ref_sim.degrees(),
        ours_sim.scale() - ref_sim.scale(),
        ours_sim.tx - ref_sim.tx,
        ours_sim.ty - ref_sim.ty
    );

    // ---- 3. how well our matches fit a rigid motion ---------------------
    // A rotation is rigid, so any residual is mismatch, not model error. The
    // reference set is scored the same way so the two numbers are comparable.
    println!("3. residual under each set's own fitted transform");
    println!(
        "   {}",
        describe("ours", &residuals(&ours_sim, &ours_src, &ours_dst))
    );
    println!(
        "   {}",
        describe("the original implementation", &residuals(&ref_sim, &ref_src, &ref_dst))
    );
    // And cross-scored: our matches judged by the reference's transform.
    println!(
        "   {}",
        describe(
            "ours | the original implementation transform",
            &residuals(&ref_sim, &ours_src, &ours_dst)
        )
    );
    println!();

    // ---- 4. did we find the same physical features ----------------------
    // Two independent detectors will not put the same feature at the same
    // sub-pixel coordinate, but they should put it at the same *feature*, so
    // the distances should pile up near zero with a tail for the features only
    // one of them found.
    println!("4. correspondence with the original implementation features");
    let nearest = nearest_with_index(&ref_src, &ours_src);
    let mut dist: Vec<f64> = nearest.iter().map(|&(d, _)| d).collect();
    dist.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = dist.len();
    let within = |t: f64| dist.iter().filter(|&&v| v <= t).count() as f64 / n as f64 * 100.0;
    println!("   nearest-ours distance, median {:6.3} px", dist[n / 2]);
    println!(
        "   within 1 px {:5.1}%   2 px {:5.1}%   5 px {:5.1}%   10 px {:5.1}%",
        within(1.0),
        within(2.0),
        within(5.0),
        within(10.0)
    );

    // For the pairs that clearly describe the same feature, compare where each
    // implementation says the feature *went*.  A constant part of this offset
    // is a difference of coordinate origin between the two, not of matching --
    // which is worth separating, because a coordinate convention is harmless
    // downstream (IC-GN starts from an initial guess several pixels wide)
    // whereas a matching error is not.
    //
    // The median is the statistic to use, not the mean: a pair can be within
    // 1 px on the reference side and still be a *different* feature (a speckle
    // pattern repeats), which puts the target-side offset anywhere in the
    // image and drags the mean with it.
    let close: Vec<usize> = (0..ref_src.len())
        .filter(|&i| nearest[i].0 <= 1.0)
        .collect();
    let mut offs: Vec<(f64, f64)> = close
        .iter()
        .map(|&i| {
            let j = nearest[i].1;
            (ref_dst[i].0 - ours_dst[j].0, ref_dst[i].1 - ours_dst[j].1)
        })
        .collect();
    offs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    let mx = offs[offs.len() / 2].0;
    let my = {
        let mut ys: Vec<f64> = offs.iter().map(|o| o.1).collect();
        ys.sort_by(|a, b| a.partial_cmp(b).unwrap());
        ys[ys.len() / 2]
    };
    // Median absolute deviation from the median offset: near zero means the
    // offset really is one constant, i.e. a convention and not a scatter.
    let mut dev: Vec<f64> = offs
        .iter()
        .map(|o| ((o.0 - mx).powi(2) + (o.1 - my).powi(2)).sqrt())
        .collect();
    dev.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mad = dev[dev.len() / 2];
    println!(
        "   on the {} pairs within 1 px, target-side offset (the original implementation - ours):",
        close.len()
    );
    println!("     median ({mx:7.4}, {my:7.4}) px   median |deviation| {mad:.4} px");
    println!("   (a constant offset here is a coordinate-origin convention, not a mismatch)");

    // ---- verdict ---------------------------------------------------------
    println!("\nverdict");
    let own_res = residuals(&ours_sim, &ours_src, &ours_dst);
    let mut own_sorted = own_res.clone();
    own_sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let own_median = own_sorted[own_sorted.len() / 2];
    let checks = [
        (
            "found a comparable number of matches (>= 50% of the reference)",
            ratio >= 0.5,
        ),
        (
            "recovered the same rotation (|dtheta| < 0.05 deg)",
            (ours_sim.degrees() - ref_sim.degrees()).abs() < 0.05,
        ),
        (
            "recovered the same scale (|dscale| < 1e-3)",
            (ours_sim.scale() - ref_sim.scale()).abs() < 1e-3,
        ),
        (
            "recovered the same translation (< 1 px)",
            (ours_sim.tx - ref_sim.tx).hypot(ours_sim.ty - ref_sim.ty) < 1.0,
        ),
        (
            "our matches are rigid under our own transform (median < 0.5 px)",
            own_median < 0.5,
        ),
        (
            "most reference keypoints have a near neighbour (>= 50% within 2 px)",
            within(2.0) >= 50.0,
        ),
        (
            "the coordinate-origin offset is sub-pixel (< 1 px)",
            mx.hypot(my) < 1.0,
        ),
        (
            "and is a constant, not a scatter (median deviation < 0.1 px)",
            mad < 0.1,
        ),
    ];
    let mut failed = 0;
    for (what, ok) in checks {
        println!("  [{}] {what}", if ok { "PASS" } else { "FAIL" });
        failed += usize::from(!ok);
    }
    if failed > 0 {
        std::process::exit(1);
    }
    Ok(())
}
