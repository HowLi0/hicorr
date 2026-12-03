//! Calibration: reading a target out of a folder of stereo pairs.
//!
//! A calibration folder holds the same board photographed from many poses, each
//! pose seen by both cameras. The solver in `hicorr-stereo` takes, per pose, one
//! list of target coordinates and one observation per camera; everything here is
//! about producing that list -- which files pair with which, and what happens
//! when a pose cannot be measured.
//!
//! # Pairing
//!
//! The convention in the wild is a trailing `_<camera>` on the stem, with the
//! extension after it: `CalB-sys2-0001_0.tif` and `CalB-sys2-0001_1.tif` are one
//! pose. Folders laid out as `L/` and `R/` exist too, and those are two
//! directories rather than one -- [`crate::session`] already handles that shape,
//! and this module is for the single-folder case.
//!
//! # A pose that fails is reported, not skipped
//!
//! A view the detector could not read is a pose the solver must not silently do
//! without: the intrinsics are estimated from the spread of the board's
//! orientations, and a folder that quietly lost a third of its poses produces a
//! calibration that looks fine and is not. The failure is returned with the
//! stem that failed, so the user can open that one image and see what is wrong
//! with it.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use hicorr::hicorr_stereo::prelude::*;
use hicorr_io::image::{load_image_2d, slice_paths};
use rayon::prelude::*;

/// One pose: the same target seen by both cameras.
#[derive(Debug, Clone, PartialEq)]
pub struct Pair {
    /// The stem shared by both files, e.g. `CalB-sys2-0001`.
    pub stem: String,
    pub first: PathBuf,
    pub second: PathBuf,
}

/// Group a folder's images into stereo pairs, in file order.
///
/// Only `_0` and `_1` are accepted. `_1` and `_2` would be just as unambiguous,
/// but a folder that uses them is a folder whose camera numbering this build has
/// never seen, and guessing is how a calibration ends up solved against the
/// wrong camera.
pub fn pairs_in(dir: &Path) -> Result<Vec<Pair>, String> {
    let paths = slice_paths(dir, "").map_err(|e| e.to_string())?;

    // `BTreeMap` rather than `HashMap`: the poses come out in file order, which
    // is the order the user sees in the folder.
    let mut groups: BTreeMap<String, Vec<(u32, PathBuf)>> = BTreeMap::new();
    for path in paths {
        let stem = path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .ok_or_else(|| format!("{} 没有文件名", path.display()))?;
        let (base, tail) = stem
            .rsplit_once('_')
            .ok_or_else(|| format!("{stem} 不以 _<相机号> 结尾"))?;
        let camera: u32 = tail
            .parse()
            .map_err(|_| format!("{stem} 的结尾不是相机号"))?;
        groups
            .entry(base.to_string())
            .or_default()
            .push((camera, path));
    }

    let mut pairs = Vec::with_capacity(groups.len());
    for (stem, mut members) in groups {
        members.sort_by_key(|(camera, _)| *camera);
        let cameras: Vec<u32> = members.iter().map(|(c, _)| *c).collect();
        if cameras != vec![0, 1] {
            return Err(format!(
                "{stem} 有 {} 张图（相机号 {:?}），一对应该正好是 _0 和 _1",
                members.len(),
                cameras
            ));
        }
        pairs.push(Pair {
            stem,
            first: members[0].1.clone(),
            second: members[1].1.clone(),
        });
    }

    if pairs.is_empty() {
        return Err(format!("{} 里没有成对的图像", dir.display()));
    }
    Ok(pairs)
}

/// What a folder of poses came to.
pub struct Detection {
    pub views: Vec<StereoView>,
    /// Poses the detector could not read, with the reason.
    pub failed: Vec<(String, String)>,
    /// One entry per pose, in folder order, for the window's table.
    pub poses: Vec<PoseReport>,
}

/// Detect the target in every pose.
///
/// A pose where either camera failed is left out of `views` and listed in
/// `failed`; the caller decides whether that is acceptable. Refusing to guess is
/// the point: `StereoView::new` would happily pair a short detection with a long
/// one if the lengths happened to match, and the resulting pose would be wrong
/// in a way the reprojection error would report as noise.
pub fn detect_all(pairs: &[Pair], spec: &TargetSpec) -> Result<Detection, String> {
    // Detection is per-pose and independent, and one pose costs a quarter of a
    // second: on this machine a folder of 47 poses is four seconds of work that
    // took eighteen, because it ran on one core out of thirty-two.
    //
    // The chunk is for memory rather than for the scheduler. Each pose holds two
    // decoded frames -- twenty megabytes each at 2448 x 2048 in `f32` -- so
    // handing a hundred of them to the pool at once is two gigabytes of peak
    // residency for a few seconds of work. Twelve at a time is a quarter of a
    // gigabyte and still uses a third of the machine.
    const CHUNK: usize = 12;
    let mut views = Vec::with_capacity(pairs.len());
    let mut failed = Vec::new();
    let mut poses = Vec::with_capacity(pairs.len());
    for chunk in pairs.chunks(CHUNK) {
        // The stem travels with both outcomes: a report keyed on the view would
        // have no name, because a `StereoView` is object points and two image
        // lists -- it does not know which files it came from.
        let outcomes: Vec<Result<(String, StereoView, usize), (String, String)>> = chunk
            .par_iter()
            .map(|pair| {
                recognise_pair(pair, spec)
                    .map(|(view, shared)| (pair.stem.clone(), view, shared))
                    .map_err(|reason| (pair.stem.clone(), reason))
            })
            .collect();
        for outcome in outcomes {
            match outcome {
                Ok((stem, view, shared)) => {
                    poses.push(PoseReport {
                        stem,
                        left_dots: shared,
                        right_dots: shared,
                        shared,
                        used: true,
                        reason: None,
                        rms: None,
                    });
                    views.push(view);
                }
                Err((stem, reason)) => {
                    poses.push(PoseReport {
                        stem: stem.clone(),
                        left_dots: 0,
                        right_dots: 0,
                        shared: 0,
                        used: false,
                        reason: Some(reason.clone()),
                        rms: None,
                    });
                    failed.push((stem, reason));
                }
            }
        }
    }

    if views.is_empty() {
        let first = failed
            .first()
            .map(|(stem, reason)| format!("{stem}：{reason}"))
            .unwrap_or_else(|| "没有可用的位姿".to_string());
        return Err(format!("一个位姿都没读出来。第一个失败的是 {first}"));
    }
    Ok(Detection {
        views,
        failed,
        poses,
    })
}

/// Read one pose and pair the two cameras' dots.
///
/// A pose where either camera failed is an error carrying the reason; the caller
/// decides whether that is acceptable.
fn recognise_pair(pair: &Pair, spec: &TargetSpec) -> Result<(StereoView, usize), String> {
    let first =
        load_image_2d(&pair.first).map_err(|e| format!("读 {} 失败：{e}", pair.first.display()))?;
    let second = load_image_2d(&pair.second)
        .map_err(|e| format!("读 {} 失败：{e}", pair.second.display()))?;
    let a = detect(&first, spec).map_err(|e| format!("左相机：{e}"))?;
    let b = detect(&second, spec).map_err(|e| format!("右相机：{e}"))?;

    // The two cameras rarely see the same number of dots -- one frame may lose a
    // dot to a glare or to the board's edge. Only the cells both cameras measured
    // can be paired, so the view is their intersection. Taking all of one and all
    // of the other is what `StereoView::new` refuses, and refusing was 28 of 47
    // poses.
    let mut shared: Vec<(usize, usize)> = Vec::new();
    for (i, point) in a.object().iter().enumerate() {
        if let Some(j) = b
            .object()
            .iter()
            .position(|q| (q.x - point.x).abs() < 1e-3 && (q.y - point.y).abs() < 1e-3)
        {
            shared.push((i, j));
        }
    }
    if shared.len() < 4 {
        return Err(format!(
            "两台只共有 {} 个点（左 {}，右 {}）",
            shared.len(),
            a.object().len(),
            b.object().len()
        ));
    }
    let object: Vec<_> = shared.iter().map(|&(i, _)| a.object()[i]).collect();
    let left: Vec<_> = shared.iter().map(|&(i, _)| a.image()[i]).collect();
    let right: Vec<_> = shared.iter().map(|&(_, j)| b.image()[j]).collect();
    let shared = object.len();
    StereoView::new(object, left, right)
        .map(|view| (view, shared))
        .map_err(|e| format!("配对：{e}"))
}

/// Group two folders into pairs by index.
///
/// The `L/` + `R/` layout: one folder per camera, paired by position. The frame
/// counts have to match, because pairing frame 7 of one camera with frame 8 of
/// the other is a pose that never existed -- and a calibration built from it
/// reports a bad lens rather than a bad import.
pub fn pairs_of(first: &Path, second: &Path) -> Result<Vec<Pair>, String> {
    let a = slice_paths(first, "").map_err(|e| e.to_string())?;
    let b = slice_paths(second, "").map_err(|e| e.to_string())?;
    if a.is_empty() || b.is_empty() {
        return Err(format!(
            "{} 或 {} 里没有能解码的图像",
            first.display(),
            second.display()
        ));
    }
    if a.len() != b.len() {
        return Err(format!(
            "两个文件夹帧数不同：{} 有 {} 张，{} 有 {} 张",
            first.display(),
            a.len(),
            second.display(),
            b.len()
        ));
    }
    Ok(a.iter()
        .zip(&b)
        .enumerate()
        .map(|(i, (left, right))| Pair {
            stem: left
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| format!("{i:04}")),
            first: left.clone(),
            second: right.clone(),
        })
        .collect())
}

/// The size of the images in a calibration folder, from the first one.
///
/// A calibration file has to say which sensor it was solved for -- a focal
/// length in pixels means nothing without it -- and the folder is the only place
/// that knows. Reading one image is cheaper than threading the size down from
/// whatever the window happens to have open, which for a calibration folder is
/// usually nothing.
pub fn image_size(pairs: &[Pair]) -> Result<(usize, usize), String> {
    let first = &pairs
        .first()
        .ok_or_else(|| "没有成对的图像".to_string())?
        .first;
    let image = load_image_2d(first).map_err(|e| format!("读 {} 失败：{e}", first.display()))?;
    Ok(image.dims())
}

/// Which kind of target the calibration images hold.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum BoardKind {
    /// A plain grid of filled dots.
    Dots,
    /// A dot grid whose dots carry a bright core: the marks place a partial view.
    Coded,
    /// Alternating squares; the features are the inner corners.
    Chess,
}

/// What the window says the board is.
///
/// `auto` is the difference between "measure it" and "I know what it is". The
/// auto path is the one that recovers the DIC Challenge board -- which runs off
/// the frame in every pose, so its size cannot be read from a single image and
/// cannot be typed in from the label either (the label counts *spacings*, not
/// dots). A board that fits in the frame is better served by the numbers: they
/// are exact, they cost nothing to check, and a wrong one is an error message
/// rather than a plausible calibration of the wrong target.
#[derive(Debug, Clone, Copy, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "camelCase", default)]
pub struct BoardSpec {
    /// Measure rows, columns and marks from the images.
    pub auto: bool,
    pub kind: BoardKind,
    /// Feature rows -- dot rows, or a chessboard's inner-corner rows.
    pub rows: usize,
    pub cols: usize,
    /// Pitch in millimetres. Never measured: an image cannot know how big a
    /// millimetre is.
    pub spacing: f32,
}

impl Default for BoardSpec {
    fn default() -> Self {
        BoardSpec {
            auto: true,
            kind: BoardKind::Dots,
            rows: 8,
            cols: 9,
            spacing: 3.5,
        }
    }
}

impl BoardSpec {
    /// The target these numbers describe, or an error a user can act on.
    pub fn target(&self) -> Result<TargetSpec, String> {
        let spec = match self.kind {
            // The counts a user types are the *features*, which is what the
            // solver wants; a chessboard's printed "9 x 6" is squares, and
            // `TargetSpec::chessboard` is the one place that subtraction lives.
            BoardKind::Dots => TargetSpec::dot_grid(self.rows, self.cols, self.spacing),
            BoardKind::Coded => TargetSpec::coded_dot_grid(self.rows, self.cols, self.spacing),
            BoardKind::Chess => TargetSpec::chessboard(self.rows, self.cols, self.spacing),
        };
        spec.map_err(|e| format!("标定板尺寸不合法：{e}"))
    }

}

/// One pose's detection, as the window reports it.
#[derive(Debug, Clone, serde::Serialize)]
pub struct PoseReport {
    pub stem: String,
    /// Dots found in each camera.
    pub left_dots: usize,
    pub right_dots: usize,
    /// Cells both cameras saw, which is what the pose contributes.
    pub shared: usize,
    /// The pose made it into the solve.
    pub used: bool,
    /// Why it did not, when it did not.
    pub reason: Option<String>,
    /// The pose's reprojection error in the final solve, when it was used.
    ///
    /// `None` for a pose that never reached the solve, which is a different
    /// statement from a large number: the first is "no measurement", the second
    /// is "a measurement that did not fit".
    pub rms: Option<f32>,
}

/// What the board turned out to be, measured from the images.
#[derive(Debug, Clone, serde::Serialize)]
pub struct BoardReport {
    pub rows: usize,
    pub cols: usize,
    pub marks: Vec<(i32, i32)>,
    pub views_placed: usize,
    pub views_rejected: usize,
}

/// A calibration folder read the way the images describe it.
pub struct BoardDetection {
    pub views: Vec<StereoView>,
    pub poses: Vec<PoseReport>,
    pub board: Board,
    /// Per pose, per camera: the dots as they were placed on the board.
    ///
    /// Kept so the window can draw what was *actually* solved rather than
    /// re-running the detector for a picture -- the two would agree today and
    /// could disagree after any change to the detector, and the picture is what
    /// the user checks the numbers against.
    pub dots: Vec<(Vec<Placed>, Vec<Placed>)>,
}

/// The median nearest-neighbour distance between dots: the lattice pitch in
/// pixels, before there is a lattice.
fn median_step(points: &[hicorr_core::point::Point2D]) -> f32 {
    if points.len() < 2 {
        return 0.0;
    }
    let mut nearest: Vec<f32> = Vec::with_capacity(points.len());
    for (i, p) in points.iter().enumerate() {
        let mut best = f32::INFINITY;
        for (j, q) in points.iter().enumerate() {
            if i == j {
                continue;
            }
            best = best.min(((q.x - p.x).powi(2) + (q.y - p.y).powi(2)).sqrt());
        }
        nearest.push(best);
    }
    nearest.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    nearest[nearest.len() / 2]
}

/// Detect the board in a folder of poses, without being told what it is.
///
/// # What replaces the spec
///
/// [`crate::calib::detect_all`] takes a `TargetSpec` -- rows, columns, spacing,
/// and where the marks are -- and every view is forced onto it. This function
/// takes none of that. Each image's dots are put on a lattice of their own
/// (`board::lattice`), the views are stitched through their marked dots
/// (`board::assemble`), and the board's extent and the marks' positions are
/// what comes out. The only number still supplied is the **pitch in
/// millimetres**, because an image cannot know how big anything is: a board
/// photographed from twice as far is the same image at half the focal length,
/// and only a declared length breaks that tie.
///
/// # Why the stitching has to be global
///
/// Both cameras' images go into one assembly. A pose's two views must agree on
/// which cell is which, and so must every other pose -- a view placed one cell
/// off is a calibration wrong by half a pitch that looks like a soft lens. The
/// marked dots are the only feature identifiable across views, so they are the
/// datum, and a view that catches two of the three is still usable: one mark
/// fixes the offset and the second confirms it.
pub fn detect_board(pairs: &[Pair], spec: &BoardSpec) -> Result<BoardDetection, String> {
    // A board that fits in the frame is better served by the numbers the user
    // typed: they are exact, and a wrong one is an error rather than a
    // plausible calibration of the wrong target.
    if !spec.auto {
        return detect_specified(pairs, spec);
    }
    let spacing = spec.spacing;
    // Detection is per image and independent. Chunked for memory: two frames per
    // pose at 2448 x 2048 in `f32` is forty megabytes, and handing ninety-four
    // of them to the pool at once is two gigabytes for four seconds of work.
    const CHUNK: usize = 12;

    let mut dots: Vec<Option<Vec<(hicorr_core::point::Point2D, bool, Option<[f32; 5]>)>>> =
        Vec::new();
    let mut failures: Vec<Option<String>> = Vec::new();
    for chunk in pairs.chunks(CHUNK) {
        let found: Vec<Result<(Vec<_>, Vec<_>), String>> = chunk
            .par_iter()
            .map(|pair| {
                let read = |path: &Path| -> Result<Vec<_>, String> {
                    let image = load_image_2d(path)
                        .map_err(|e| format!("读 {} 失败：{e}", path.display()))?;
                    // The detector's contract is a flattened frame: on the raw
                    // image a single Otsu level cannot separate ink from a
                    // background that ramps, and it splits the *background*
                    // instead, merging dots into continent-sized components.
                    let flat = hicorr::hicorr_stereo::target::flatten(&image);
                    Ok(dot_centres(&flat))
                };
                Ok((read(&pair.first)?, read(&pair.second)?))
            })
            .collect();
        for outcome in found {
            match outcome {
                Ok((left, right)) => {
                    dots.push(Some(left));
                    dots.push(Some(right));
                    failures.push(None);
                    failures.push(None);
                }
                Err(reason) => {
                    dots.push(None);
                    dots.push(None);
                    failures.push(Some(reason.clone()));
                    failures.push(Some(reason));
                }
            }
        }
    }

    // Lattices, one per image. The pitch comes from the dots themselves.
    let lattices: Vec<Option<Lattice>> = dots
        .iter()
        .map(|found| {
            let found = found.as_ref()?;
            let points: Vec<_> = found.iter().map(|(p, _, _)| *p).collect();
            let step = median_step(&points);
            // Pass expected board size to constrain grid finder: even in auto mode,
            // the spec's rows/cols are the expected board size (ceiling for partial views).
            hicorr::hicorr_stereo::board::lattice(found, step, Some(spec.rows), Some(spec.cols))
        })
        .collect();

    if std::env::var("HICORR_BOARD_DEBUG").is_ok() {
        for (i, l) in lattices.iter().enumerate() {
            match l {
                Some(l) => {
                    let (px, py) = l.pitch;
                    eprintln!(
                        "  image {i}: {} dots, lattice {} x {}, pitch {px:.1} x {py:.1} px, bounds {:?}, marks {:?}",
                        dots[i].as_ref().map_or(0, |d| d.len()),
                        l.rows,
                        l.cols,
                        l.bounds(),
                        l.marks
                    );
                }
                None => {
                    let step = dots[i]
                        .as_ref()
                        .map(|d| {
                            let pts: Vec<_> = d.iter().map(|(p, _, _)| *p).collect();
                            median_step(&pts)
                        })
                        .unwrap_or(0.0);
                    eprintln!(
                        "  image {i}: {} dots, step {step:.1}, no lattice",
                        dots[i].as_ref().map_or(0, |d| d.len())
                    );
                }
            }
        }
    }
    let (board, placed) = assemble(&lattices);
    let Some(board) = board else {
        let first = failures
            .iter()
            .flatten()
            .next()
            .cloned()
            .unwrap_or_else(|| "一个位姿都没读出来".to_string());
        return Err(format!("没能在标定图像里认出靶面。第一个失败的是 {first}"));
    };

    let mut views = Vec::with_capacity(pairs.len());
    let mut poses = Vec::with_capacity(pairs.len());
    let mut placed_dots: Vec<(Vec<Placed>, Vec<Placed>)> = Vec::with_capacity(pairs.len());
    for (index, pair) in pairs.iter().enumerate() {
        let (left, right) = (2 * index, 2 * index + 1);
        placed_dots.push((
            placed[left]
                .as_ref()
                .map(|v| v.placed.clone())
                .unwrap_or_default(),
            placed[right]
                .as_ref()
                .map(|v| v.placed.clone())
                .unwrap_or_default(),
        ));
        let left_dots = dots[left].as_ref().map_or(0, |d| d.len());
        let right_dots = dots[right].as_ref().map_or(0, |d| d.len());
        let (Some(a), Some(b)) = (&placed[left], &placed[right]) else {
            poses.push(PoseReport {
                stem: pair.stem.clone(),
                left_dots,
                right_dots,
                shared: 0,
                used: false,
                rms: None,
                reason: Some(
                    failures[left]
                        .clone()
                        .or_else(|| failures[right].clone())
                        .unwrap_or_else(|| "这一对的点没能拼到靶面上".to_string()),
                ),
            });
            continue;
        };

        // The cells both cameras saw. A dot lost to a glare in one camera is a
        // dot the pose cannot use: pairing it with a neighbour would be a
        // correspondence that is wrong by a pitch.
        let mut by_cell: std::collections::HashMap<(i32, i32), usize> =
            std::collections::HashMap::new();
        for (i, p) in a.placed.iter().enumerate() {
            by_cell.insert(p.cell, i);
        }
        let mut object = Vec::new();
        let mut first = Vec::new();
        let mut second = Vec::new();
        for q in &b.placed {
            if let Some(&i) = by_cell.get(&q.cell) {
                object.push(q.cell);
                first.push(a.placed[i].point);
                second.push(q.point);
            }
        }
        if object.len() < 4 {
            poses.push(PoseReport {
                stem: pair.stem.clone(),
                left_dots,
                right_dots,
                shared: object.len(),
                used: false,
                rms: None,
                reason: Some(format!(
                    "两台只共有 {} 个格子（左 {} 右 {}）",
                    object.len(),
                    a.placed.len(),
                    b.placed.len()
                )),
            });
            continue;
        }

        // Board coordinates in millimetres, centred on the board: an origin at a
        // corner is a translation of the target, which every pose absorbs, but
        // it puts the principal point half a board away from the middle of the
        // numbers everyone else quotes.
        let mid_r = (board.rows as f32 - 1.0) * 0.5;
        let mid_c = (board.cols as f32 - 1.0) * 0.5;
        let points: Vec<_> = object
            .iter()
            .map(|(r, c)| {
                hicorr_core::point::Point3D::new(
                    (*c as f32 - mid_c) * spacing,
                    (*r as f32 - mid_r) * spacing,
                    0.0,
                )
            })
            .collect();
        match StereoView::new(points, first, second) {
            Ok(view) => {
                poses.push(PoseReport {
                    stem: pair.stem.clone(),
                    left_dots,
                    right_dots,
                    shared: object.len(),
                    used: true,
                    reason: None,
                    rms: None,
                });
                views.push(view);
            }
            Err(e) => poses.push(PoseReport {
                stem: pair.stem.clone(),
                left_dots,
                right_dots,
                shared: object.len(),
                used: false,
                rms: None,
                reason: Some(format!("配对：{e}")),
            }),
        }
    }

    if std::env::var("HICORR_BOARD_DEBUG").is_ok() {
        let mut spans: std::collections::BTreeMap<((i32, i32), (i32, i32)), usize> =
            std::collections::BTreeMap::new();
        for view in placed.iter().flatten() {
            let mut it = view.placed.iter().map(|p| p.cell);
            let Some(first) = it.next() else { continue };
            let mut lo = first;
            let mut hi = first;
            for c in it {
                lo = (lo.0.min(c.0), lo.1.min(c.1));
                hi = (hi.0.max(c.0), hi.1.max(c.1));
            }
            *spans.entry((lo, hi)).or_insert(0) += 1;
        }
        for (span, count) in spans {
            eprintln!("  span {:?} .. {:?}: {count} views", span.0, span.1);
        }
    }
    if views.is_empty() {
        return Err("一个位姿都没配上".to_string());
    }
    Ok(BoardDetection {
        views,
        poses,
        board,
        dots: placed_dots,
    })
}

/// The classic path: the target is described, every view is forced onto it.
fn detect_specified(pairs: &[Pair], spec: &BoardSpec) -> Result<BoardDetection, String> {
    let target = spec.target()?;
    // `detect_all` only fails when *every* pose failed, and the two ways that
    // happens are a folder that is not the target and a target that runs off
    // the frame -- in which case no image holds the whole 行×列 grid and the
    // numbers are right while the mode is wrong. The detector cannot tell those
    // apart, so the message names the one the user can act on: the other case
    // (wrong numbers) is fixed by the same field the hint points at.
    let detection = detect_all(pairs, &target).map_err(|e| {
        format!("{e}\n如果靶面在画面里出框（每一张都看不到完整的行列），把「自动检测板面」勾上再求解。")
    })?;
    let used = detection.views.len();
    let rejected = detection.failed.len();
    Ok(BoardDetection {
        views: detection.views,
        poses: detection.poses,
        // The specified path forces every view onto the target's own lattice,
        // so there is no per-image placement to draw: the overlay re-detects
        // for the picture instead.
        dots: Vec::new(),
        board: Board {
            rows: target.rows,
            cols: target.cols,
            marks: target
                .marks
                .iter()
                .map(|&(r, c)| (r as i32, c as i32))
                .collect(),
            placed: used,
            rejected,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The DIC Challenge stereo sample, when it has been downloaded.
    ///
    /// Not checked in: the folder is ~500 MB of TIFFs. The test returns quietly
    /// when it is absent, so a clone without the data still passes -- and when
    /// it is present this is the only test in the workspace that runs on real
    /// images rather than synthetic ones.
    fn challenge_calibration() -> Option<PathBuf> {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../data/StereoSample5 - Experimental Tension/Cal12x9-3.5mm");
        dir.is_dir().then_some(dir)
    }

    /// A folder of `_0`/`_1` images pairs up, in file order.
    #[test]
    fn pairs_come_out_of_one_folder() {
        let dir = std::env::temp_dir().join(format!("hicorr-app-calib-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("a temp directory");
        for stem in ["pose-0001", "pose-0002"] {
            for camera in 0..2 {
                let path = dir.join(format!("{stem}_{camera}.png"));
                let grey = vec![0u8; 16 * 16];
                image::save_buffer(&path, &grey, 16, 16, image::ExtendedColorType::L8)
                    .expect("a PNG");
            }
        }

        let pairs = pairs_in(&dir).expect("pairs");
        assert_eq!(pairs.len(), 2);
        assert_eq!(pairs[0].stem, "pose-0001");
        assert!(pairs[0].first.to_string_lossy().ends_with("_0.png"));
        assert!(pairs[0].second.to_string_lossy().ends_with("_1.png"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A lone image is refused rather than paired with the next one along.
    #[test]
    fn an_unpaired_image_is_refused() {
        let dir = std::env::temp_dir().join(format!("hicorr-app-calib1-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("a temp directory");
        for name in ["pose-0001_0.png", "pose-0002_1.png"] {
            let grey = vec![0u8; 16 * 16];
            image::save_buffer(dir.join(name), &grey, 16, 16, image::ExtendedColorType::L8)
                .expect("a PNG");
        }

        let error = pairs_in(&dir).expect_err("must refuse");
        assert!(error.contains("_0 和 _1"), "got: {error}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The challenge target is read out of a real photograph.
    ///
    /// This is the question the whole 3D route turns on: does the detector find
    /// the board in images it has never seen? A printed 12 x 9 dot grid under
    /// uneven light is a different problem from the synthetic rig the unit tests
    /// use.
    ///
    /// Ignored until the coded-dot registration step exists: the board runs off
    /// the frame in these poses, so a view shows a *sub-rectangle* of the 11 x 12
    /// grid, and placing that sub-rectangle on the target needs the marks
    /// decoded and registered against the other poses. See
    /// `docs/calibration-targets.md`.
    #[test]
    fn the_challenge_target_is_detected() {
        let Some(dir) = challenge_calibration() else {
            return;
        };
        let pairs = pairs_in(&dir).expect("pairs");
        assert_eq!(pairs.len(), 47, "47 poses in the folder");

        // A plain dot grid. Measured on `CalB-sys2-0001_0.tif`: of 82 detected
        // dots exactly 3 have a bright centre, so the "coded" reading was wrong
        // -- they are orientation marks, not a per-dot code, and a per-view
        // translation of the target is absorbed into that view's pose anyway.
        // 9 columns x 8 rows, with the L of marks at (2,1), (5,1) and (5,6) --
        // read off the board itself. The L's arms are 3 and 5 dots long, which is
        // what makes one of the eight lattice symmetries the only fit.
        let mut spec = TargetSpec::dot_grid(8, 9, 3.5).expect("a spec");
        spec.marks = vec![(2, 1), (5, 1), (5, 6)];

        let pairs_detected = pairs_in(&dir).expect("pairs");
        let detection = match detect_all(&pairs_detected, &spec) {
            Ok(d) => d,
            Err(e) => panic!("detect_all: {e}"),
        };
        eprintln!(
            "detected: {} poses, {} failed",
            detection.views.len(),
            detection.failed.len()
        );
        for (stem, reason) in detection.failed.iter().take(8) {
            eprintln!("  {stem}: {reason}");
        }
        let rig = match solve_rig(&detection.views) {
            Ok(rig) => rig,
            Err(e) => {
                eprintln!("solve failed: {e}");
                for view in detection.views.iter().take(3) {
                    let _ = view;
                }
                panic!("solve failed: {e}");
            }
        };

        for (name, camera) in [("first", &rig.first), ("second", &rig.second)] {
            let k = &camera.intrinsics;
            eprintln!(
                "  {name}: fx {:.1} fy {:.1} cx {:.1} cy {:.1} k1 {:.4} skew {:.2}",
                k.fx, k.fy, k.cx, k.cy, k.k1, k.fs
            );
        }
        eprintln!(
            "  rms {:.4} px (per camera {:.4} / {:.4}), worst epipolar {:.3} px",
            rig.report.rms,
            rig.report.per_camera_rms[0],
            rig.report.per_camera_rms[1],
            rig.report.worst_epipolar
        );
        let t = &rig.second.extrinsics;
        let baseline = (t.tx * t.tx + t.ty * t.ty + t.tz * t.tz).sqrt();
        eprintln!("  baseline {baseline:.2} mm");

        // The challenge's own answer for this rig: fx 12577.4, fy 12575.8,
        // cx 1202.5, cy 1056.0, baseline 86.5 mm. A solve within ten percent is
        // the evidence that the calibration path works; an exact match is not
        // expected, since the reference came from a different solver with a
        // different distortion model.
        assert!(
            (rig.first.intrinsics.fx - 12577.4).abs() / 12577.4 < 0.10,
            "fx {:.1} is not within 10% of the challenge's 12577.4",
            rig.first.intrinsics.fx
        );
        assert!(rig.report.rms < 1.0, "rms {:.3} px", rig.report.rms);
    }

}

