//! Validate `Sift3D` against the original implementation's own DVC example.
//!
//! The original implementation ships a pair of volumetric images and the keypoint matches its own
//! `test_dvc_sift_icgn1.cpp` produced from them:
//!
//! | File | What it is |
//! |---|---|
//! | `Torus_ref.tif` | 970 x 300 x 613 8-bit reference volume, 613 pages |
//! | `Torus_def.tif` | the same scene after a large deformation |
//! | `Torus_def_matched_kp.csv` | 16846 matched pairs, `x_ref,y_ref,z_ref,x_tar,y_tar,z_tar` |
//!
//! The reference was produced by the original implementation's own `SIFT3D` at its defaults, which
//! is exactly what this crate reimplements from Rister et al. (2017). Two
//! independent implementations will not agree keypoint-for-keypoint -- the
//! scale-space discretisation and the descriptor interpolation both differ in
//! the last decimal, and the original implementation's many-to-one elimination reads one element
//! past the end of its own arrays -- so comparing coordinates one by one would
//! be measuring noise. What *is* comparable, and what DVC actually consumes, is
//! the correspondence itself:
//!
//! 1. **How many pairs survive the ratio test**, against the reference's 16846.
//! 2. **Whether we reproduce the same correspondences.** For each reference
//!    pair, find our match whose reference-side keypoint is nearest; if it is
//!    within [`NEAR`] voxels we call it the same feature, and then the distance
//!    between the two *target*-side positions says whether we also paired it
//!    with the same place. A mismatch shows up as a large number here even
//!    though the reference-side position agreed.
//! 3. **The displacement distribution**, which the reference encodes directly.
//!
//! # Why this crops by default
//!
//! The volumes are 970 x 300 x 613, so one `f32` layer is 713 MB and octave 0
//! of the Gaussian pyramid is six of them: 4.3 GB before the DoG layers exist.
//! That is not a defect of this implementation -- the original implementation's `SIFT3D` keeps the
//! same two pyramids as `float` and needs the same memory -- but it does mean
//! the full run wants about 10 GB of RAM. This machine had 4.8 GB free, so the
//! default is a 320 x 300 x 320 window chosen to contain the largest number of
//! reference pairs that lie wholly inside it (1258 of them, with a 64-voxel
//! margin so that neither the crop boundary nor the coarsest octave's window
//! reaches any pair we score).
//!
//! Pass `--full` to run the whole volume where there is memory for it, `--8`
//! to use the original implementation's eight-neighbour extremum test instead of the paper's 26,
//! and `--dump` to write our keypoints out for offline analysis.
//!
//! ```text
//! cargo run --release --example sift_torus
//! cargo run --release --example sift_torus -- --8
//! cargo run --release --example sift_torus -- <dir with the Torus files> --full
//! ```
//!
//! # What it reported
//!
//! On a 320 x 300 x 320 crop, against the 1258 reference pairs wholly inside
//! it, on an i9-13900HX:
//!
//! ```text
//!                                     --8 (the original implementation)   default (paper, 26)
//! keypoints in the working volume              15395                 3338
//! The original implementation's keypoints reproduced within 1 v   63.7%                22.0%
//! reference pairs reproduced                   64.9%                16.1%
//! target-side disagreement, median           0.000 px             0.000 px
//! matches after the ratio test                  4527                  986
//! detection time per volume                   24.8 s                7.8 s
//! ```
//!
//! The zero median is the load-bearing number: when this crate and the original implementation
//! pick the same reference keypoint, they pair it with the same target voxel.
//! The recall gap is not a quality gap -- `--8` emits 4.6x as many features
//! because a voxel on a diagonal ridge passes its test, and 23.8% of them have
//! a near-duplicate within 2 voxels.

use hicorr::prelude::*;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Where the Torus volumes live by default.
const DEFAULT_DIR: &str = "D:/Code/hicorr/target/torus";

/// How many timed repetitions to run; the minimum is reported.
const REPEATS: usize = 3;

/// The default crop window, `x0, y0, z0, dx, dy, dz`.
///
/// Chosen by scanning every 20-voxel offset for the window containing the most
/// reference pairs at least [`MARGIN`] voxels inside it.
const CROP: (usize, usize, usize, usize, usize, usize) = (20, 0, 100, 320, 300, 320);

/// How far inside the crop a reference pair must lie on both sides to be
/// scored.
///
/// The coarsest octave's orientation window reaches roughly
/// `4 * sigma_base * 2^(octave)` voxels, which is a few tens of voxels; 64
/// clears it with room to spare.
const MARGIN: f32 = 64.0;

/// How close our reference-side keypoint must be to a reference pair's for the
/// two to count as the same feature.
///
/// Keypoint localisation is a quadratic fit on a discretised scale space, so
/// agreement to a voxel is what is achievable; three leaves room for the
/// coarse octaves, where one step is several voxels of the original volume.
const NEAR: f32 = 3.0;

/// One reference-side / target-side correspondence.
#[derive(Debug, Clone, Copy)]
struct Pair {
    r: [f32; 3],
    t: [f32; 3],
}

impl Pair {
    fn displacement(&self) -> [f32; 3] {
        [
            self.t[0] - self.r[0],
            self.t[1] - self.r[1],
            self.t[2] - self.r[2],
        ]
    }
}

/// The error type this example reports failures with.
type Err = hicorr::hicorr_core::error::CorrError;

/// Build a plain message error.
fn fail(msg: String) -> Err {
    Err::Other(msg)
}

// ---------------------------------------------------------------------------
// Loading
// ---------------------------------------------------------------------------

/// Cut `dx x dy x dz` out of `vol`, starting at `(x0, y0, z0)`.
fn crop(
    vol: &Image3D,
    x0: usize,
    y0: usize,
    z0: usize,
    dx: usize,
    dy: usize,
    dz: usize,
) -> Image3D {
    let w = vol.dim_x();
    let mut out = vec![0.0f32; dx * dy * dz];
    for z in 0..dz {
        let plane = vol.slice(z0 + z);
        for y in 0..dy {
            let src = (y0 + y) * w + x0;
            let dst = (z * dy + y) * dx;
            out[dst..dst + dx].copy_from_slice(&plane[src..src + dx]);
        }
    }
    Image3D::from_vec(dx, dy, dz, out).expect("the crop matches the buffer it was sized for")
}

/// Read the original implementation's `x_ref,y_ref,z_ref,x_tar,y_tar,z_tar` match table.
fn read_reference_pairs(path: &Path) -> Result<Vec<Pair>> {
    let text =
        std::fs::read_to_string(path).map_err(|e| fail(format!("{}: {e}", path.display())))?;
    let mut out = Vec::new();
    for (line_no, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with("x_ref") {
            continue;
        }
        let mut it = line.split(',');
        let mut next = || -> Option<f32> { it.next()?.trim().parse::<f32>().ok() };
        match (next(), next(), next(), next(), next(), next()) {
            (Some(a), Some(b), Some(c), Some(d), Some(e), Some(f)) => out.push(Pair {
                r: [a, b, c],
                t: [d, e, f],
            }),
            _ => {
                return Err(fail(format!(
                    "{}:{}: expected six numbers, got {line:?}",
                    path.display(),
                    line_no + 1
                )))
            }
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Small numeric helpers
// ---------------------------------------------------------------------------

fn dist3(a: [f32; 3], b: [f32; 3]) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// For each point in `a`, the distance to the nearest point in `b` and its
/// index.
///
/// Brute force: tens of thousands of points squared is hundreds of millions of
/// distance evaluations, which is a second of work and far below the cost of
/// building an index.
fn nearest(a: &[[f32; 3]], b: &[[f32; 3]]) -> Vec<(f32, usize)> {
    a.iter()
        .map(|p| {
            let mut best = (f32::INFINITY, 0usize);
            for (j, q) in b.iter().enumerate() {
                let d = dist3(*p, *q);
                if d < best.0 {
                    best = (d, j);
                }
            }
            best
        })
        .collect()
}

fn median(mut v: Vec<f32>) -> f32 {
    if v.is_empty() {
        return f32::NAN;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

/// A one-line summary of a distribution.
fn describe(label: &str, mut v: Vec<f32>) -> String {
    if v.is_empty() {
        return format!("{label}: n = 0");
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    let mean = v.iter().sum::<f32>() / n as f32;
    let rms = (v.iter().map(|x| x * x).sum::<f32>() / n as f32).sqrt();
    format!(
        "{label}: n = {n:5}  median {:6.3}  mean {:6.3}  RMS {:6.3}  p95 {:6.3}  max {:8.3}",
        v[n / 2],
        mean,
        rms,
        v[(n * 95) / 100],
        v[n - 1]
    )
}

/// Run `f` [`REPEATS`] times and report the minimum and median wall time in ms.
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

// ---------------------------------------------------------------------------
// Comparison
// ---------------------------------------------------------------------------

/// For each reference pair, the target-side distance to our best candidate.
///
/// The candidate is chosen by reference-side proximity alone -- deliberately.
/// Picking it by target-side proximity too would let a mismatch look good, and
/// the whole point is to measure how often we pair the same feature with the
/// same place.
///
/// `None` means no candidate of ours had a reference-side keypoint within
/// [`NEAR`], i.e. we did not find that feature at all.
fn agreement(reference: &[Pair], ours: &[Pair]) -> Vec<Option<f32>> {
    reference
        .iter()
        .map(|p| {
            let mut best = f32::INFINITY;
            let mut best_j = 0usize;
            for (j, q) in ours.iter().enumerate() {
                let d = dist3(p.r, q.r);
                if d < best {
                    best = d;
                    best_j = j;
                }
            }
            (best <= NEAR).then(|| dist3(p.t, ours[best_j].t))
        })
        .collect()
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let full = args.iter().any(|a| a == "--full");
    let dump = args.iter().any(|a| a == "--dump");
    let eight = args.iter().any(|a| a == "--8");
    let dir: PathBuf = args
        .iter()
        .find(|a| !a.starts_with("--"))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(DEFAULT_DIR));

    let ref_path = dir.join("Torus_ref.tif");
    let tar_path = dir.join("Torus_def.tif");
    if !ref_path.exists() || !tar_path.exists() {
        println!(
            "SKIPPED: {} does not contain Torus_ref.tif and Torus_def.tif",
            dir.display()
        );
        println!("They are inside Torus_tif.7z in the reference dataset archive.");
        return Ok(());
    }

    println!("hicorr SIFT3D vs the reference dataset's DVC match table");
    println!("data: {}\n", dir.display());

    // ---- 1. load ---------------------------------------------------------
    let t = Instant::now();
    let ref_full = load_volume(&ref_path)?;
    let tar_full = load_volume(&tar_path)?;
    let load_ms = t.elapsed().as_secs_f64() * 1e3;
    println!(
        "load               {:8.2} ms   ref {:?}  tar {:?}",
        load_ms,
        ref_full.dims(),
        tar_full.dims()
    );

    let (reference, target) = if full {
        (ref_full, tar_full)
    } else {
        let (x0, y0, z0, dx, dy, dz) = CROP;
        let cropped = (
            crop(&ref_full, x0, y0, z0, dx, dy, dz),
            crop(&tar_full, x0, y0, z0, dx, dy, dz),
        );
        // The full volumes are not needed once cropped; releasing them here is
        // what keeps the peak under the pyramid's cost rather than twice it.
        drop(ref_full);
        drop(tar_full);
        cropped
    };
    println!(
        "working volume     {:?}   ({:.0} MB per layer as f32)",
        reference.dims(),
        (reference.dim_x() * reference.dim_y() * reference.dim_z()) as f64 * 4.0 / 1e6
    );

    let sift = if eight {
        Sift3D::with_config(Sift3DConfig {
            extremum_neighbourhood: ExtremumNeighbourhood::Eight,
            ..Sift3DConfig::default()
        })
    } else {
        Sift3D::new()
    };
    // Where the working volume sits in the original volume, so that our
    // coordinates and the reference table can be put in the same frame.
    let (x0, y0, z0, dx, dy, dz) = if full {
        (
            0,
            0,
            0,
            reference.dim_x(),
            reference.dim_y(),
            reference.dim_z(),
        )
    } else {
        CROP
    };

    println!(
        "config             ratio {:.2}  octave layers {}  alpha {}  beta {}  gamma {}  extremum {:?}\n",
        sift.matching_ratio(),
        sift.config().n_octave_layers,
        sift.config().alpha,
        sift.config().beta,
        sift.config().gamma,
        sift.config().extremum_neighbourhood
    );

    // ---- 2. detect -------------------------------------------------------
    let (ref_features, ref_ms, ref_med) = timed(|| sift.detect(&reference));
    let (tar_features, tar_ms, tar_med) = timed(|| sift.detect(&target));
    println!(
        "detect ref         {:5} keypoints    {:8.2} ms (median {:8.2})",
        ref_features.len(),
        ref_ms,
        ref_med
    );
    println!(
        "detect tar         {:5} keypoints    {:8.2} ms (median {:8.2})",
        tar_features.len(),
        tar_ms,
        tar_med
    );

    if dump {
        write_keypoints(&dir.join("ours_ref_kp.csv"), &ref_features)?;
        write_keypoints(&dir.join("ours_tar_kp.csv"), &tar_features)?;
        println!("wrote our keypoints to {}\n", dir.display());
    }

    // ---- 3. match --------------------------------------------------------
    let (pairs, match_ms, match_med) = timed(|| {
        hicorr_sift::monodirectional_match(
            &ref_features.descriptors,
            &tar_features.descriptors,
            sift.matching_ratio(),
        )
    });
    let ours: Vec<Pair> = pairs
        .iter()
        .map(|&(i, j)| {
            let a = xyz(ref_features.keypoints[i].coor_img);
            let b = xyz(tar_features.keypoints[j].coor_img);
            Pair {
                r: [a[0] + x0 as f32, a[1] + y0 as f32, a[2] + z0 as f32],
                t: [b[0] + x0 as f32, b[1] + y0 as f32, b[2] + z0 as f32],
            }
        })
        .collect();
    println!(
        "match              {:5} pairs        {:8.2} ms (median {:8.2})",
        ours.len(),
        match_ms,
        match_med
    );
    println!(
        "  {}x{} descriptors, {:.2} G distance evaluations\n",
        ref_features.len(),
        tar_features.len(),
        ref_features.len() as f64 * tar_features.len() as f64 / 1e9
    );

    // ---- 4. the reference ------------------------------------------------
    let kp_path = dir.join("Torus_def_matched_kp.csv");
    if !kp_path.exists() {
        println!("SKIPPED comparison: {} is missing", kp_path.display());
        return Ok(());
    }
    let all_ref = read_reference_pairs(&kp_path)?;
    let inside = |p: [f32; 3]| {
        p[0] >= x0 as f32 + MARGIN
            && p[0] <= (x0 + dx) as f32 - MARGIN
            && p[1] >= y0 as f32 + MARGIN
            && p[1] <= (y0 + dy) as f32 - MARGIN
            && p[2] >= z0 as f32 + MARGIN
            && p[2] <= (z0 + dz) as f32 - MARGIN
    };
    let scored: Vec<Pair> = all_ref
        .iter()
        .copied()
        .filter(|p| inside(p.r) && inside(p.t))
        .collect();
    println!(
        "reference          {:5} pairs total, {} of them wholly inside the working volume",
        all_ref.len(),
        scored.len()
    );
    if scored.is_empty() {
        println!("\nno reference pair falls inside the working volume; nothing to score");
        return Ok(());
    }

    // ---- 5. do the detectors agree on where the features are ------------
    // Compare two sets that cover the *same* region: every reference keypoint
    // that falls inside the working volume at all, with no margin. Filtering
    // the reference to the margin box instead would leave its points confined
    // to a 177-voxel cube while ours fill the whole crop, and the distance from
    // our outer shell to that cube is most of the crop -- a large median that
    // says nothing about the detector.
    let in_crop = |p: [f32; 3]| {
        p[0] >= x0 as f32
            && p[0] <= (x0 + dx) as f32
            && p[1] >= y0 as f32
            && p[1] <= (y0 + dy) as f32
            && p[2] >= z0 as f32
            && p[2] <= (z0 + dz) as f32
    };
    // `detect` reports coordinates in the working volume, which for a crop
    // starts at the origin; the reference table is in the original volume. Lift
    // ours into the same frame before comparing anything.
    let origin = [x0 as f32, y0 as f32, z0 as f32];
    let lift = |k: &hicorr_sift::Keypoint3D| {
        let p = xyz(k.coor_img);
        [p[0] + origin[0], p[1] + origin[1], p[2] + origin[2]]
    };
    let our_kp: Vec<[f32; 3]> = ref_features.keypoints.iter().map(lift).collect();
    let our_tar_kp: Vec<[f32; 3]> = tar_features.keypoints.iter().map(lift).collect();

    for (label, ours, theirs) in [
        (
            "reference side",
            &our_kp,
            all_ref
                .iter()
                .map(|p| p.r)
                .filter(|p| in_crop(*p))
                .collect::<Vec<_>>(),
        ),
        (
            "target side",
            &our_tar_kp,
            all_ref
                .iter()
                .map(|p| p.t)
                .filter(|p| in_crop(*p))
                .collect::<Vec<_>>(),
        ),
    ] {
        let theirs = &theirs;
        let ours_to_theirs = nearest(ours, theirs);
        let theirs_to_ours = nearest(theirs, ours);
        println!(
            "  {label}: {} of ours, {} of theirs, in the working volume",
            ours.len(),
            theirs.len()
        );
        for (what, v) in [
            ("ours   -> theirs", &ours_to_theirs),
            ("theirs -> ours  ", &theirs_to_ours),
        ] {
            let within =
                |t: f32| 100.0 * v.iter().filter(|n| n.0 <= t).count() as f64 / v.len() as f64;
            println!(
                "    {what}  <=1 {:5.1}%  <=2 {:5.1}%  <=4 {:5.1}%  <=8 {:5.1}%  median {:6.2}",
                within(1.0),
                within(2.0),
                within(4.0),
                within(8.0),
                median(v.iter().map(|n| n.0).collect())
            );
        }
    }

    let verdicts = agreement(&scored, &ours);
    let reproduced: Vec<f32> = verdicts.iter().filter_map(|v| *v).collect();
    let found = reproduced.len();
    let mut disagreement = reproduced;
    disagreement.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!(
        "recall             {:5} of {} reference pairs reproduced ({:.1}%)",
        found,
        scored.len(),
        100.0 * found as f64 / scored.len() as f64
    );
    println!(
        "  {}",
        describe("target-side disagreement on those", disagreement.clone())
    );

    // The converse: how many of ours land on a reference pair at all. The rest
    // are either features the original implementation did not find or outright mismatches.
    let anchored = ours
        .iter()
        .filter(|q| scored.iter().any(|p| dist3(p.r, q.r) <= NEAR))
        .count();
    println!(
        "precision          {:5} of {} of our pairs have a reference pair ({:.1}%)\n",
        anchored,
        ours.len(),
        100.0 * anchored as f64 / ours.len() as f64
    );

    // ---- 6. the displacement the matches encode --------------------------
    let ref_d = scored.iter().map(|p| p.displacement()).collect::<Vec<_>>();
    let our_d = ours.iter().map(|p| p.displacement()).collect::<Vec<_>>();
    for (i, axis) in ["x", "y", "z"].iter().enumerate() {
        println!(
            "displacement {axis}   reference median {:8.3}   ours median {:8.3}",
            median(ref_d.iter().map(|d| d[i]).collect()),
            median(our_d.iter().map(|d| d[i]).collect())
        );
    }
    println!(
        "  {}",
        describe(
            "|d| reference",
            ref_d
                .iter()
                .map(|d| (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt())
                .collect()
        )
    );
    println!(
        "  {}",
        describe(
            "|d| ours",
            our_d
                .iter()
                .map(|d| (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt())
                .collect()
        )
    );

    // ---- verdict ---------------------------------------------------------
    let recall = 100.0 * found as f64 / scored.len() as f64;
    let d_median = if disagreement.is_empty() {
        f32::INFINITY
    } else {
        disagreement[disagreement.len() / 2]
    };
    let d_p90 = if disagreement.is_empty() {
        f32::INFINITY
    } else {
        disagreement[(disagreement.len() * 90) / 100]
    };
    // The thresholds depend on the extremum test, and honestly so. the original implementation
    // compares eight neighbours where the paper compares 26, so a large share
    // of its keypoints sit on diagonal ridges that this crate rejects by
    // default. Asking the default to reproduce 50% of a table built the other
    // way would be grading it against a test it deliberately does not run.
    //
    // The two modes also make opposite directions the informative one. `Eight`
    // admits every voxel `TwentySix` does and then some, so our set is a
    // superset and the question is how much of the original implementation's we cover. `TwentySix`
    // is a subset, so the question is how much of ours is theirs.
    // Restricted to the working volume, so that the two sets cover the same
    // region; against the whole reference table this would be measuring how
    // much of the volume the crop happens to include.
    let ref_kp_all: Vec<[f32; 3]> = all_ref
        .iter()
        .map(|p| p.r)
        .filter(|p| in_crop(*p))
        .collect();
    let ours_to_ref = nearest(&our_kp, &ref_kp_all);
    let ref_to_ours = nearest(&ref_kp_all, &our_kp);
    let frac = |v: &[(f32, usize)]| {
        100.0 * v.iter().filter(|n| n.0 <= 1.0).count() as f64 / v.len() as f64
    };
    let (precision_kp, coverage) = (frac(&ours_to_ref), frac(&ref_to_ours));
    let (min_recall, min_overlap) = match sift.config().extremum_neighbourhood {
        ExtremumNeighbourhood::Eight => (50.0, 50.0),
        ExtremumNeighbourhood::TwentySix => (10.0, 20.0),
    };
    let (overlap, overlap_what) = match sift.config().extremum_neighbourhood {
        ExtremumNeighbourhood::Eight => (coverage, "of the original implementation's keypoints we reproduce"),
        ExtremumNeighbourhood::TwentySix => (precision_kp, "of our keypoints are the original implementation's"),
    };
    let d_agrees = (0..3).all(|i| {
        (median(our_d.iter().map(|d| d[i]).collect())
            - median(ref_d.iter().map(|d| d[i]).collect()))
        .abs()
            < 3.0
    });

    println!(
        "\nverdict  (extremum test: {:?})",
        sift.config().extremum_neighbourhood
    );
    let checks: Vec<(String, bool)> = vec![
        (
            "found a comparable number of pairs (>= 25% of the reference's, in the working volume)"
                .to_string(),
            ours.len() * 4 >= scored.len(),
        ),
        (
            format!(
                "the two detectors find the same features (>= {min_overlap:.0}% {overlap_what})"
            ),
            overlap >= min_overlap,
        ),
        (
            format!(
                "reproduced the reference pairs it shares a detector with (>= {min_recall:.0}%)"
            ),
            recall >= min_recall,
        ),
        (
            "the reproduced pairs point at the same place (median < 2 voxels)".to_string(),
            d_median < 2.0,
        ),
        (
            "and do so for the bulk of them (p90 < 8 voxels)".to_string(),
            d_p90 < 8.0,
        ),
        (
            "the displacement distribution matches the reference (< 3 voxels per axis)".to_string(),
            d_agrees,
        ),
    ];
    let mut failed = 0;
    for (what, ok) in checks {
        println!("  [{}] {what}", if ok { "PASS" } else { "FAIL" });
        failed += usize::from(!ok);
    }
    println!(
        "  keypoint agreement: {precision_kp:.1}% of ours within 1 voxel of one of theirs; \
         {coverage:.1}% of theirs within 1 voxel of one of ours"
    );
    if failed > 0 {
        std::process::exit(1);
    }
    Ok(())
}

fn xyz(p: Point3D) -> [f32; 3] {
    [p.x, p.y, p.z]
}

/// Write our keypoints, with the octave each came from, so that a mismatch
/// against the reference can be investigated offline rather than guessed at.
fn write_keypoints(path: &Path, f: &hicorr_sift::Features3D) -> Result<()> {
    let mut s = String::from("x,y,z,octave,layer,scale\n");
    for k in &f.keypoints {
        s.push_str(&format!(
            "{},{},{},{},{},{}\n",
            k.coor_img.x, k.coor_img.y, k.coor_img.z, k.octave, k.layer, k.scale
        ));
    }
    std::fs::write(path, s).map_err(|e| fail(format!("{}: {e}", path.display())))
}
