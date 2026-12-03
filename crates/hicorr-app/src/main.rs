//! The Tauri shell.
//!
//! Every command here is a thin adapter: it converts a JavaScript call into a
//! call on the numerical crates and converts the result back. The rule the egui
//! front end was held to still holds -- the UI layer does not reimplement an
//! algorithm, and it does not hold a second copy of a parameter. That is why
//! `plan_current` serialises the correlator's own `Dic2DPlan` rather than a
//! table of numbers maintained by hand in JavaScript.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod calib;
mod export;
mod plan;
mod project;
mod results;
mod roi;
mod run;
mod session;
mod stereo;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use serde::Serialize;

use hicorr_project::meta::ProjectKind;
use tauri::{Emitter, Manager, State};

use export::ExportReport;
use hicorr::hicorr_stereo::calibration::{Calibration, CameraIntrinsics};
use plan::{PlanCheck, PlanOptions};
use roi::Roi;
use run::{MapImage, RunSummary};
use session::{FrameImage, SequenceInfo, Session};

/// What the front end asks for once, at startup, to label itself.
#[derive(Serialize)]
struct AppInfo {
    name: &'static str,
    version: &'static str,
    /// Whether this build carries the device back end *and* this machine has a
    /// device to run it on.
    ///
    /// Both halves matter. A build without the `gpu` feature has no kernel code
    /// in it at all, so a control that offered "GPU" would be offering a path
    /// that does not exist; a build with it on a machine with no driver has the
    /// code and nothing to run it on, and the same control would fail on the
    /// first frame. The front end greys the control out unless this is true.
    gpu: bool,
}

/// The window's mutable state.
///
/// Three locks, not one. The session is held only long enough to decode the pair
/// a run needs; correlating happens outside it, so the viewport can keep asking
/// for frames while a run is in progress instead of freezing until it ends. The
/// plan is separate again because the dialog checks a draft while a run may be
/// reading the plan in force.
///
/// A `Mutex` and not an `RwLock`: every command that reads the session either
/// decodes a frame (which takes milliseconds and is the point of the call) or
/// replaces it, so there is no read-mostly pattern for a reader-writer lock to
/// win on.
/// The POI spacing a fresh window starts with, in pixels.
///
/// Denser than the subset radius on purpose. The radius says how big a patch one
/// point compares; the spacing says how finely the field is sampled. They are
/// different questions, and 5 px against the default 20 px radius is the usual
/// dense-DIC setting -- sixteen points per subset area instead of one.
const DEFAULT_GRID_STEP: f32 = 5.0;

struct AppState {
    session: Mutex<Session>,
    /// The last batch, kept so that stepping to another frame or changing the
    /// plotted variable does not re-run the correlation.
    batch: Mutex<Option<run::Batch>>,
    /// Which pipeline the window is set up for.
    ///
    /// The two shells differ: a 2D project has one camera viewport, a stereo one
    /// has two and a calibration step that has to happen before anything can be
    /// measured. Set by the mode dialog at startup and by opening a project, so
    /// that "which project am I in" is never inferred from what happens to be
    /// loaded.
    kind: Mutex<ProjectKind>,
    /// The POI spacing, in pixels, or `None` for "one point per subset radius".
    ///
    /// Not a plan field: the plan says how to correlate *a* point, this says
    /// which points there are. The CLI has no opinion about it -- its grid is
    /// the automatic one -- so putting it in `Dic2DPlan` would give the CLI a
    /// setting it cannot use and change a schema 33 struct literals depend on.
    grid_step: Mutex<Option<f32>>,
    /// The open project, or `None` when the window is working on a bare folder.
    ///
    /// A project is what makes the parameters and the ROI outlive the window;
    /// without one they live exactly as long as the process, which is the state
    /// every session used to start in.
    project: Mutex<Option<project::OpenProject>>,
    /// The cancel flag of the batch in flight, if any.
    ///
    /// `Some` means "a run is in progress"; the flag itself is what
    /// `cancel_run` sets. Keeping it here rather than in a `static` is what
    /// lets the front end ask "is anything running" without a second source of
    /// truth.
    running: Mutex<Option<Arc<AtomicBool>>>,
    /// The plan the next run will use. D-050's 确定 replaces it.
    plan: Mutex<hicorr::Dic2DPlan>,
    /// The region of interest, or `None` for the whole frame.
    ///
    /// App state rather than a plan field because `Dic2DPlan` has no ROI: the
    /// plan describes *how* to correlate a point, and the ROI decides *which*
    /// points. See `roi.rs` for the shapes.
    roi: Mutex<Option<Roi>>,
    /// The 3D side: the solved rig, and the cloud the last run produced.
    ///
    /// One lock rather than two because the cloud is meaningless without the
    /// rig that produced it -- a run started against one calibration and read
    /// back against another would plot depths from a different camera pair.
    stereo: Mutex<stereo::Side>,
}

impl AppState {
    fn new() -> Self {
        AppState {
            session: Mutex::new(Session::default()),
            batch: Mutex::new(None),
            kind: Mutex::new(ProjectKind::Dic2D),
            grid_step: Mutex::new(Some(DEFAULT_GRID_STEP)),
            project: Mutex::new(None),
            running: Mutex::new(None),
            plan: Mutex::new(hicorr::Dic2DPlan::default()),
            roi: Mutex::new(None),
            stereo: Mutex::new(stereo::Side::default()),
        }
    }
}

/// A poisoned lock is not recoverable here: it means a command panicked while
/// holding the data, and continuing would report a half-updated one.
///
/// Takes `&AppState` rather than `&State<AppState>`: the managed wrapper has two
/// lifetimes of its own, and naming a guard's lifetime against it is noise when
/// all this needs is the state underneath.
fn lock(state: &AppState) -> Result<std::sync::MutexGuard<'_, Session>, String> {
    state.session.lock().map_err(|_| {
        "the image session was left in an inconsistent state by an earlier failure; restart hicorr"
            .to_string()
    })
}

fn lock_batch(state: &AppState) -> Result<std::sync::MutexGuard<'_, Option<run::Batch>>, String> {
    state.batch.lock().map_err(|_| {
        "the last result was left in an inconsistent state by an earlier failure; restart hicorr"
            .to_string()
    })
}

fn lock_kind(state: &AppState) -> Result<std::sync::MutexGuard<'_, ProjectKind>, String> {
    state.kind.lock().map_err(|_| {
        "the work mode was left in an inconsistent state by an earlier failure; restart hicorr"
            .to_string()
    })
}

fn lock_grid(state: &AppState) -> Result<std::sync::MutexGuard<'_, Option<f32>>, String> {
    state.grid_step.lock().map_err(|_| {
        "the POI spacing was left in an inconsistent state by an earlier failure; restart hicorr"
            .to_string()
    })
}

fn lock_project(
    state: &AppState,
) -> Result<std::sync::MutexGuard<'_, Option<project::OpenProject>>, String> {
    state.project.lock().map_err(|_| {
        "the project was left in an inconsistent state by an earlier failure; restart hicorr"
            .to_string()
    })
}

fn lock_running(
    state: &AppState,
) -> Result<std::sync::MutexGuard<'_, Option<Arc<AtomicBool>>>, String> {
    state.running.lock().map_err(|_| {
        "the run state was left in an inconsistent state by an earlier failure; restart hicorr"
            .to_string()
    })
}

fn lock_roi(state: &AppState) -> Result<std::sync::MutexGuard<'_, Option<Roi>>, String> {
    state.roi.lock().map_err(|_| {
        "the region of interest was left in an inconsistent state by an earlier failure; restart hicorr"
            .to_string()
    })
}

fn lock_stereo(state: &AppState) -> Result<std::sync::MutexGuard<'_, stereo::Side>, String> {
    state.stereo.lock().map_err(|_| {
        "the 3D state was left in an inconsistent state by an earlier failure; restart hicorr"
            .to_string()
    })
}

fn lock_plan(state: &AppState) -> Result<std::sync::MutexGuard<'_, hicorr::Dic2DPlan>, String> {
    state.plan.lock().map_err(|_| {
        "the calculation plan was left in an inconsistent state by an earlier failure; restart hicorr"
            .to_string()
    })
}

/// Whether a device can actually be used by this build.
///
/// Separate from the feature check because the two disagree in the ordinary
/// case: a released binary is built with `gpu` on and runs on machines with no
/// driver, where the device is unavailable rather than absent. `GpuDevice::get`
/// caches that answer, so asking once at startup costs one driver probe.
fn device_available() -> bool {
    #[cfg(feature = "gpu")]
    {
        hicorr::hicorr_gpu::GpuDevice::is_available()
    }
    #[cfg(not(feature = "gpu"))]
    {
        false
    }
}

#[tauri::command]
fn app_info() -> AppInfo {
    AppInfo {
        name: "hicorr",
        version: env!("CARGO_PKG_VERSION"),
        gpu: device_available(),
    }
}

#[tauri::command]
fn open_sequence(state: State<AppState>, dir: String) -> Result<SequenceInfo, String> {
    let mut session = lock(&state)?;
    session.open(Path::new(&dir))
}

/// Which pipeline the window is set up for.
#[tauri::command]
fn app_mode(state: State<AppState>) -> Result<ProjectKind, String> {
    Ok(*lock_kind(&state)?)
}

/// Set the mode, from the startup dialog or from opening a project.
#[tauri::command]
fn set_mode(state: State<AppState>, kind: ProjectKind) -> Result<ProjectKind, String> {
    *lock_kind(&state)? = kind;
    Ok(kind)
}

/// Adopt two synchronised sequences, one per camera.
///
/// Returns both views' info so the page can draw the tree from the first and the
/// second viewport from the second without a second call.
#[tauri::command]
fn open_stereo(
    state: State<AppState>,
    first: String,
    second: Option<String>,
) -> Result<Vec<SequenceInfo>, String> {
    let mut session = lock(&state)?;
    // One folder is the `_0` / `_1` layout: both cameras' files side by side,
    // which is how calibration folders are usually shipped. Two folders is the
    // `L/` + `R/` layout. Both end up as two views, because the viewports and
    // the tree are how a user checks what they loaded.
    let infos = match second {
        Some(second) => session.open_pair(Path::new(&first), Path::new(&second))?,
        None => session.open_pairs(Path::new(&first))?,
    };
    Ok(infos)
}

/// One camera's info, for the second viewport's header.
#[tauri::command]
fn view_sequence(state: State<AppState>, view: usize) -> Result<Option<SequenceInfo>, String> {
    Ok(lock(&state)?.view_info(view))
}

/// How many cameras the open session holds: 0, 1 or 2.
#[tauri::command]
fn view_count(state: State<AppState>) -> Result<usize, String> {
    Ok(lock(&state)?.view_count())
}

#[tauri::command]
fn close_sequence(state: State<AppState>) -> Result<(), String> {
    let mut session = lock(&state)?;
    *session = Session::default();
    Ok(())
}

#[tauri::command]
fn current_sequence(state: State<AppState>) -> Result<Option<SequenceInfo>, String> {
    let session = lock(&state)?;
    Ok(if session.is_empty() {
        None
    } else {
        Some(session.info())
    })
}

#[tauri::command]
fn frame_png(state: State<AppState>, index: usize) -> Result<FrameImage, String> {
    let session = lock(&state)?;
    session.frame_png(index)
}

/// One camera's frame, encoded for the web view.
#[tauri::command]
fn view_png(state: State<AppState>, view: usize, index: usize) -> Result<FrameImage, String> {
    let session = lock(&state)?;
    session.view_png(view, index)
}

/// Choose the POIs a run will measure.
///
/// Two steps, and they answer different questions. The box narrows the lattice
/// to a rectangle so the raster stays a rectangle; the shapes then decide, point
/// by point, which of those cells are actually measured. A one-rectangle ROI
/// makes the second step a no-op, and a cropped or holed ROI leaves gaps.
///
/// Returns the (possibly narrowed) grid, the POIs, and each POI's raster cell.
fn select_points(
    full: run::Grid,
    roi: Option<&Roi>,
    dims: (usize, usize),
) -> Result<(run::Grid, Vec<hicorr_core::poi::Poi2D>, Vec<usize>), String> {
    let Some(roi) = roi else {
        let points = full.pois();
        let cells = (0..points.len()).collect();
        return Ok((full, points, cells));
    };

    let bounds = roi.bounds(dims);
    let grid = full.within(bounds).ok_or_else(|| {
        let (w, h) = bounds.size();
        format!(
            "ROI {w:.0}×{h:.0} px 里没有一个 POI：网格步长 {:.0} px，框再大一点或换个位置",
            full.step
        )
    })?;

    let mut points = Vec::new();
    let mut cells = Vec::new();
    for (cell, poi) in grid.pois().into_iter().enumerate() {
        if roi.contains(poi.location.x, poi.location.y) {
            cells.push(cell);
            points.push(poi);
        }
    }
    if points.is_empty() {
        return Err(format!(
            "{} 里没有一个 POI：网格步长 {:.0} px，形状画大一点或换个位置",
            roi.summary(),
            full.step
        ));
    }
    Ok((grid, points, cells))
}

/// What the page is told after each frame.
#[derive(Clone, Serialize)]
struct RunProgress {
    done: usize,
    total: usize,
    frame: usize,
    valid: usize,
    pois: usize,
    mean_zncc: f32,
    elapsed_ms: f64,
}

/// What the page is told when a batch ends, finished or stopped.
#[derive(Clone, Serialize)]
struct BatchReport {
    reference: usize,
    grid: run::Grid,
    stats: Vec<run::FrameStat>,
    cancelled: bool,
    total_ms: f64,
    /// Where the batch was written, when it was.
    saved: Option<String>,
    /// Why it was not, when a project was open and the write failed.
    ///
    /// A failed save must not fail the run: the numbers are in memory and on
    /// screen either way, and losing them because the disk was full would be a
    /// worse outcome than losing the copy on disk.
    save_error: Option<String>,
}

impl BatchReport {
    fn of(batch: &run::Batch) -> BatchReport {
        let stats = batch.stats();
        BatchReport {
            reference: batch.reference,
            grid: batch.grid,
            total_ms: stats.iter().map(|s| s.total_ms).sum(),
            cancelled: batch.cancelled,
            stats,
            saved: None,
            save_error: None,
        }
    }
}

/// Write a finished batch into the open project, if there is one.
///
/// `Ok(None)` means "no project open": the window works on a bare folder too,
/// and a run there is still a run -- it just has nowhere to be kept.
fn save_batch(
    app: &tauri::AppHandle,
    batch: &run::Batch,
    plan: &hicorr::Dic2DPlan,
    roi: Option<&Roi>,
) -> Result<Option<String>, String> {
    let state = app.state::<AppState>();
    let root = {
        let guard = lock_project(&state)?;
        match guard.as_ref() {
            Some(open) => open.root.clone(),
            None => return Ok(None),
        }
    };
    // The identity of every source image, read now rather than at open time: a
    // batch is only valid for the files as they are, and they may have changed
    // while it ran.
    let paths: Vec<String> = {
        let session = lock(&state)?;
        session
            .info()
            .frames
            .iter()
            .map(|f| f.path.clone())
            .collect()
    };
    let inputs = results::inputs(&paths)?;
    let written = results::save(&root, batch, plan, roi, inputs)?;
    Ok(Some(written.display().to_string()))
}

/// Correlate every frame up to `end` against `reference`.
///
/// The reference is decoded once and shared by every frame -- it is the same
/// pixels 600 times over, and re-decoding it would be most of the run's I/O.
///
/// Cancellation is checked between frames, not inside one: a single
/// correlation is bounded by `max_iterations` and finishes in milliseconds, so
/// the granularity costs nothing and keeps the inner loop free of atomics.
fn run_batch(
    app: &tauri::AppHandle,
    reference: usize,
    end: usize,
    plan: &hicorr::Dic2DPlan,
    roi: Option<&Roi>,
    dims: (usize, usize),
    cancel: &AtomicBool,
) -> Result<run::Batch, String> {
    let step = {
        let state = app.state::<AppState>();
        let guard = lock_grid(&state)?;
        *guard
    };
    let full = run::Grid::for_plan_with(plan, dims, step).ok_or_else(|| {
        format!(
            "图像 {dims:?} 放不下一个子区：子区半径 {:?} 加上插值边界已经超过图像尺寸",
            plan.subset_radius
        )
    })?;
    let (grid, points, cells) = select_points(full, roi, dims)?;

    let reference_image = {
        let state = app.state::<AppState>();
        let session = lock(&state)?;
        session.load_frame(reference)?
    };

    // Whether the strain columns are a measurement or an absence, decided once
    // from the plan rather than guessed per row.
    let has_strain = plan.strain.is_some();

    // SIFT, when the plan asks for it. The reference's keypoints do not depend
    // on the target, so they are detected once for the whole batch -- half the
    // SIFT cost of the naive version, which matters because SIFT is the slow
    // option by design.
    let sift = (plan.initial_guess == hicorr::InitialGuess::Feature).then(|| {
        let detector = hicorr::hicorr_sift::Sift2D::new();
        let reference = detector.detect(&reference_image);
        (detector, reference)
    });
    let total = end + 1;
    let mut runs = Vec::with_capacity(total);
    // The previous frame's answers, for temporal seeding. `None` until one frame
    // has run, and cleared when the plan says every frame stands alone.
    let mut previous: Option<Vec<hicorr_core::poi::Poi2D>> = None;
    // The valid count of the previous frame, which is what decides whether a
    // carried seed has gone stale.
    let mut last_valid: Option<usize> = None;
    // Reference updating. `current_reference` is the frame this iteration
    // correlates against, and `accumulated` is the warp that takes the original
    // reference to it -- so a POI can still report a displacement from frame
    // zero after the reference has moved.
    let refresh = plan.refresh_every;
    let mut current_reference = reference_image.clone();
    // The reference gradient map, computed once per reference. It is 4 bytes per
    // pixel and does not change while the reference does not.
    let mut current_cache = hicorr::ReferenceCache::new(current_reference.clone());
    let mut accumulated: Vec<hicorr_core::poi::ShapeVector2D> =
        vec![hicorr_core::poi::ShapeVector2D::ZERO; points.len()];
    let mut since_refresh = 0usize;
    let started = std::time::Instant::now();

    for target in 0..=end {
        if cancel.load(Ordering::Relaxed) {
            return Ok(run::Batch {
                reference,
                grid,
                runs,
                cancelled: true,
                has_strain,
            });
        }
        // The session lock is taken per frame and released before the
        // correlation: decoding is milliseconds and the correlation is not, and
        // holding it across the second would freeze the viewport for the whole
        // batch.
        let target_image = {
            let state = app.state::<AppState>();
            let session = lock(&state)?;
            session.load_frame(target)?
        };

        // The keypoints are per frame, so the plan is too. Cloning it is a
        // handful of numbers; the alternative is a `feature_keypoints` field
        // that is right for one frame and wrong for the rest.
        let mut frame_plan = match &sift {
            Some((detector, reference_features)) => {
                let target_features = detector.detect(&target_image);
                let pairs = hicorr::hicorr_sift::match_features(
                    &reference_features.descriptors,
                    &target_features.descriptors,
                    detector.matching_ratio(),
                );
                if pairs.is_empty() {
                    return Err(format!(
                        "第 {target} 帧：SIFT 没能在这一对上匹配到关键点。\n                         散斑太少、位移太大或两帧亮度差太多都会这样；改用 FFT-CC 先看一遍。"
                    ));
                }
                let reference_points = pairs
                    .iter()
                    .map(|(i, _)| {
                        let k = reference_features.keypoints[*i];
                        hicorr_core::point::Point2D::new(k.x, k.y)
                    })
                    .collect();
                let target_points = pairs
                    .iter()
                    .map(|(_, j)| {
                        let k = target_features.keypoints[*j];
                        hicorr_core::point::Point2D::new(k.x, k.y)
                    })
                    .collect();
                plan.clone()
                    .with_feature_keypoints(reference_points, target_points)
            }
            None => plan.clone(),
        };
        // When the reference moves, the strain inside `correlate_2d` would be
        // fitted to the increment rather than to the total, and the total is
        // what a strain field means. It is computed below, after composing.
        if refresh.is_some() {
            frame_plan.strain = None;
        }

        // Temporal seeding: the previous frame's answer for the same POI is a
        // far better guess than an integer transform, and it costs nothing to
        // carry. `recover_failed` is implied -- a carried seed that is outside
        // the basin would otherwise take that POI out for the rest of the
        // sequence.
        let (start_points, frame_plan, carried) = match previous.as_ref() {
            Some(prev) if frame_plan.temporal_seed && target != reference => {
                // The deformation carries over; the ZNCC sentinel does not. A
                // point that failed last frame holds a negative sentinel, and
                // the refinement refuses a POI whose ZNCC is negative -- so
                // carrying it unchanged would take that point out for the rest
                // of the sequence. Clearing it costs nothing and lets the point
                // try again from where it was.
                let mut carried = prev.clone();
                for p in carried.iter_mut() {
                    p.result.zncc = 0.0;
                }
                (
                    carried,
                    hicorr::Dic2DPlan {
                        initial_guess: hicorr::InitialGuess::None,
                        ..frame_plan
                    },
                    true,
                )
            }
            _ => (points.clone(), frame_plan, false),
        };

        let mut report = hicorr::correlate_2d_cached(
            &current_cache,
            target_image.clone(),
            start_points,
            &frame_plan,
        )
        .map_err(|e| format!("第 {target} 帧：{e}"))?;

        // A carried seed is only worth having while it is close. A load step, a
        // pause between frames, or a dropped frame moves the specimen further
        // than the seed can absorb, and the failure is not graceful: measured on
        // the tensile sequence, one such frame took the valid count from 2634 to
        // 1381, and a point that fails is a point the next frame cannot seed
        // from either. So a frame that loses more than a fifth of the previous
        // frame's points is redone from its own transforms.
        //
        // The trigger is deliberately crude. It does not have to identify *why*
        // the seed went stale -- only notice that it did, which the valid count
        // says plainly and a per-point test would not.
        if carried {
            if let Some(before) = last_valid {
                let after = report.valid_count();
                if after * 5 < before * 4 {
                    report = hicorr::correlate_2d_cached(
                        &current_cache,
                        target_image.clone(),
                        points.clone(),
                        plan,
                    )
                    .map_err(|e| format!("第 {target} 帧（重算）：{e}"))?;
                }
            }
        }
        // The increment is what the next frame is seeded with; the total is what
        // gets reported. Keeping them apart is the whole point: after a
        // reference change the seed must be measured from the new reference,
        // while the answer must still be measured from frame zero.
        let incremental: Vec<hicorr_core::poi::ShapeVector2D> =
            report.pois.iter().map(|p| p.deformation).collect();
        if refresh.is_some() {
            for (poi, base) in report.pois.iter_mut().zip(accumulated.iter()) {
                poi.deformation = base.then(&poi.deformation);
            }
            if let Some(s) = &plan.strain {
                fit_strain(&mut report.pois, s, plan.zncc_threshold);
            }
        }

        last_valid = Some(report.valid_count());
        previous = Some(
            report
                .pois
                .iter()
                .zip(&incremental)
                .map(|(p, inc)| {
                    let mut q = *p;
                    q.deformation = *inc;
                    q
                })
                .collect(),
        );

        if let Some(every) = refresh {
            since_refresh += 1;
            if since_refresh >= every.max(1) {
                current_reference = target_image.clone();
                current_cache = hicorr::ReferenceCache::new(current_reference.clone());
                accumulated = report.pois.iter().map(|p| p.deformation).collect();
                since_refresh = 0;
                // The next increment is measured from this frame, so its seed is
                // the identity rather than this frame's total.
                if let Some(prev) = previous.as_mut() {
                    for p in prev.iter_mut() {
                        p.deformation = hicorr_core::poi::ShapeVector2D::ZERO;
                    }
                }
            }
        }

        let one = run::Run::new(reference, target, grid, cells.clone(), report, has_strain);
        let summary = &one.summary;
        let progress = RunProgress {
            done: target + 1,
            total,
            frame: target,
            valid: summary.valid,
            pois: summary.pois.len(),
            mean_zncc: summary.mean_zncc,
            elapsed_ms: started.elapsed().as_secs_f64() * 1e3,
        };
        runs.push(one);
        let _ = app.emit("hicorr://run/progress", progress);
    }

    Ok(run::Batch {
        reference,
        grid,
        runs,
        cancelled: false,
        has_strain,
    })
}

/// Fit the strain field to a set of POIs.
///
/// The pipeline does this itself, but only for the field it just measured. A
/// batch that changes its reference measures increments, and the strain of an
/// increment is not the strain of the test -- so the caller that composed the
/// increments back together is the caller that has to fit.
fn fit_strain(pois: &mut [hicorr_core::poi::Poi2D], config: &hicorr::StrainConfig, threshold: f32) {
    let mut strain =
        hicorr::hicorr_dic::strain::Strain::new(config.subregion_radius, config.neighbor_min);
    strain.set_description(config.description);
    strain.set_approximation(config.approximation);
    strain.set_zncc_threshold(threshold);
    strain.prepare_2d(pois);
    strain.compute_2d(pois);
}

/// Start a batch: every frame `0..=end`, correlated against `reference`.
///
/// Returns as soon as the thread is up, so the dialog that started it stays
/// responsive. Progress arrives as `hicorr://run/progress` events and the
/// result as `hicorr://run/done`; nothing here polls.
///
/// Everything that can be refused is refused *before* the thread starts: a bad
/// frame range or an empty sequence must come back as a form error, not as an
/// event three seconds later.
/// Solve the rig from a folder of stereo poses.
///
/// The folder is the *calibration* folder -- the one holding `_0` / `_1` pairs
/// of the target -- not the specimen. Nothing is written into the project: a
/// calibration belongs to the camera pair, and the file goes beside the poses so
/// that re-solving a rig does not have to find the project it was used in.
#[tauri::command]
fn stereo_calibrate(
    state: State<AppState>,
    first: String,
    second: Option<String>,
    board: Option<calib::BoardSpec>,
    distance: Option<f32>,
    flags: Option<stereo::CalibFlags>,
    threshold: Option<f32>,
) -> Result<CalibSolved, String> {
    let mut calib = flags.map(stereo::CalibOptions::from).unwrap_or_default();
    let pin = flags.map(|f| f.pin_principal_point).unwrap_or(false);
    let board = board.unwrap_or_default();
    // 0.1 px is the default the flow is specified with: a frame whose
    // reprojection is worse than that is a frame the target did not sit still
    // for, and it is cheaper to drop it than to let it drag the extrinsics.
    let threshold = threshold.unwrap_or(0.1).max(1e-4);
    // One folder is the `_0` / `_1` layout, two are `L/` + `R/`. Both give a
    // list of poses, and the rest of the pipeline does not care which.
    let pairs = match &second {
        Some(second) => calib::pairs_of(Path::new(&first), Path::new(second))?,
        None => calib::pairs_in(Path::new(&first))?,
    };
    // The pin has to be resolved here: it is a sensor coordinate, and only the
    // images know how large the sensor is.
    if pin {
        let (w, h) = calib::image_size(&pairs)?;
        calib.principal_point = Some(((w as f32 - 1.0) * 0.5, (h as f32 - 1.0) * 0.5));
    }
    let mut rig = stereo::Rig3D::solve(Path::new(&first), &pairs, &board, calib, threshold)?;
    if let Some(d) = distance {
        rig.distance = Some(d);
        rig.summary.distance = Some(d);
    }
    let summary = rig.summary.clone();
    let mut side = lock_stereo(&state)?;
    side.rigs.push(rig);
    let id = side.rigs.len() - 1;
    side.active = Some(id);
    // A new calibration invalidates every cloud computed under the old one: the
    // depths on screen would silently describe a different camera pair.
    side.batch = None;
    Ok(CalibSolved { rig: id, summary })
}

/// What a solve hands back: the new rig's id in the window's rig list, and the
/// numbers the log line quotes. The id is what the tree nodes carry; every
/// per-rig command takes it back.
#[derive(serde::Serialize)]
struct CalibSolved {
    rig: usize,
    summary: stereo::Summary,
}

/// Pick the rig a command acts on: the one the window names, else the active
/// one. An id that outlived the list is an error, not a silent fallback -- the
/// alternative is a report that describes a different calibration than the
/// node the user clicked.
fn pick_rig<'a>(side: &'a stereo::Side, rig: Option<usize>) -> Result<&'a stereo::Rig3D, String> {
    match rig {
        Some(i) => side
            .rigs
            .get(i)
            .ok_or_else(|| format!("第 {i} 份标定不存在（现有 {} 份）", side.rigs.len())),
        None => side.rig().ok_or_else(|| "还没有标定".to_string()),
    }
}

/// Make one of the session's rigs the active one.
///
/// The tree shows one node per calibration; clicking a node points the window
/// at that rig, and every rig-reading command (overlay, pose images, report,
/// run) follows. Switching does not re-solve -- the rig is in memory.
#[tauri::command]
fn stereo_select(state: State<AppState>, rig: usize) -> Result<CalibSolved, String> {
    let mut side = lock_stereo(&state)?;
    let summary = side
        .rigs
        .get(rig)
        .ok_or_else(|| format!("第 {rig} 份标定不存在（现有 {} 份）", side.rigs.len()))?
        .summary
        .clone();
    side.active = Some(rig);
    Ok(CalibSolved { rig, summary })
}

/// One pose of a calibration folder, as the dialog lists it.
#[derive(serde::Serialize)]
struct PairRow {
    stem: String,
    first: String,
    second: String,
}

/// List the `_0` / `_1` pairs in a folder, for the import dialog.
///
/// The dialog shows the filenames before it solves anything: a folder whose
/// pairing is wrong -- `_1` and `_2`, or an odd file with no partner -- has to be
/// visible as a wrong pairing, not as a solve that produced strange numbers.
#[tauri::command]
fn list_pairs(folder: String) -> Result<Vec<PairRow>, String> {
    let pairs = calib::pairs_in(Path::new(&folder))?;
    Ok(pairs
        .into_iter()
        .map(|p| PairRow {
            stem: p.stem,
            first: p
                .first
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default(),
            second: p
                .second
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default(),
        })
        .collect())
}

/// List the frames of one or two folders, for the speckle import dialog.
///
/// Two folders are paired by index, and a count mismatch is refused here rather
/// than at `open_stereo`: the dialog is where the user can still see which
/// folder is short.
#[tauri::command]
fn list_frames(first: Option<String>, second: Option<String>) -> Result<Vec<PairRow>, String> {
    let names = |dir: &str| -> Result<Vec<String>, String> {
        let paths = hicorr_io::image::slice_paths(Path::new(dir), "").map_err(|e| e.to_string())?;
        Ok(paths
            .iter()
            .map(|p| {
                p.file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default()
            })
            .collect())
    };
    let left = match &first {
        Some(dir) => names(dir)?,
        None => return Ok(Vec::new()),
    };
    let right = match &second {
        Some(dir) => names(dir)?,
        None => Vec::new(),
    };
    if !right.is_empty() && left.len() != right.len() {
        return Err(format!(
            "两个文件夹帧数不同：{} vs {}",
            left.len(),
            right.len()
        ));
    }
    Ok((0..left.len())
        .map(|i| PairRow {
            stem: i.to_string(),
            first: left[i].clone(),
            second: right.get(i).cloned().unwrap_or_default(),
        })
        .collect())
}

/// What the detector found in one calibration image, for drawing over it.
#[derive(serde::Serialize)]
struct Overlay {
    /// One row per dot, in sensor pixels:
    /// `[x, y, marked, a, b, angle, inner_a, inner_b]`.
    ///
    /// `a`/`b` are the fitted outer ellipse's semi-axes and `angle` its long
    /// axis in radians; they are `0, 0, 0` when the edge fit did not succeed,
    /// and the window falls back to a cross. `inner_*` are the bright core's
    /// semi-axes on a marked dot, `0` otherwise.
    dots: Vec<[f32; 8]>,
    /// The board's own frame, drawn from one dot: `origin`, then the unit steps
    /// towards increasing column and increasing row.
    axes: Option<Axes>,
}

#[derive(serde::Serialize)]
struct Axes {
    /// The corner of the L the marked dots form -- the board's datum.
    origin: [f32; 2],
    /// Along the L's long arm, one cell long, pointing at that arm's mark.
    x: [f32; 2],
    /// Along the L's short arm, one cell long, pointing at that arm's mark.
    y: [f32; 2],
}

/// The detections for one pose and camera, in image coordinates.
///
/// The window draws these over the frame it is showing, because "94 dots found"
/// is a number and a dot in the wrong place is a picture. The axes are there for
/// the same reason: a lattice whose rows run bottom-up looks perfectly regular
/// until you see which way its X points.
#[tauri::command]
fn calib_overlay(
    state: State<AppState>,
    pose: usize,
    camera: usize,
    rig: Option<usize>,
) -> Result<Option<Overlay>, String> {
    let side = lock_stereo(&state)?;
    let Ok(rig) = pick_rig(&side, rig) else {
        return Ok(None);
    };
    let Some((left, right)) = rig.detection.dots.get(pose) else {
        return Ok(None);
    };
    let placed = if camera == 0 { left } else { right };
    if placed.is_empty() {
        return Ok(None);
    }
    let dots = placed
        .iter()
        .map(|p| {
            let (a, b, angle, ia, ib) = match p.shape {
                Some(s) => (s[0], s[1], s[2], s[3], s[4]),
                None => (0.0, 0.0, 0.0, 0.0, 0.0),
            };
            [
                p.point.x,
                p.point.y,
                if p.marked { 1.0 } else { 0.0 },
                a,
                b,
                angle,
                ia,
                ib,
            ]
        })
        .collect();

    // The board's frame: origin at the corner of the L the marks form, X along
    // its long arm, Y along its short one, both pointing at the other two marks.
    //
    // The marks are the only identifiable dots -- `calib` numbers every cell
    // from them (`assign_by_marks` fits the image→cell map through three) -- so
    // they are also the only frame a person can check against the board. The
    // corner is the mark that shares a row with one of the others and a column
    // with another; the arm's own direction decides the sign, which is why Y
    // points up in a pose where the row arm does.
    let find = |r: i32, c: i32| placed.iter().find(|p| p.cell == (r, c));
    let has_both = |r: i32, c: i32| find(r, c + 1).is_some() && find(r + 1, c).is_some();
    let board = &rig.detection.board;
    let corner = board.marks.iter().find(|&&(r, c)| {
        board.marks.iter().any(|&(r2, c2)| r2 == r && c2 != c)
            && board.marks.iter().any(|&(r2, c2)| c2 == c && r2 != r)
    });
    let axes = corner.and_then(|&(r, c)| {
        let p = find(r, c)?;
        let along = |dr: i32, dc: i32| -> Option<[f32; 2]> {
            let q = find(r + dr, c + dc)?;
            Some([q.point.x - p.point.x, q.point.y - p.point.y])
        };
        let span = |q: &hicorr::hicorr_stereo::board::Placed| {
            let (dx, dy) = (q.point.x - p.point.x, q.point.y - p.point.y);
            (dx * dx + dy * dy).sqrt()
        };
        // The two mates: one down the column, one along the row.
        let row_mate = board.marks.iter().find(|&&(r2, c2)| c2 == c && r2 != r);
        let col_mate = board.marks.iter().find(|&&(r2, c2)| r2 == r && c2 != c);
        if let (Some(&(r2, c2)), Some(&(r3, c3))) = (row_mate, col_mate) {
            let row_arm = along((r2 - r).signum(), 0)?;
            let col_arm = along(0, (c3 - c).signum())?;
            let row_len = find(r2, c2).map(span).unwrap_or(0.0);
            let col_len = find(r3, c3).map(span).unwrap_or(0.0);
            // The long arm is X.
            return Some(if col_len >= row_len {
                Axes { origin: [p.point.x, p.point.y], x: col_arm, y: row_arm }
            } else {
                Axes { origin: [p.point.x, p.point.y], x: row_arm, y: col_arm }
            });
        }
        // A view that cut a mate out of frame still gets axes, along the
        // lattice's own +column / +row.
        let x = along(0, 1)?;
        let y = along(1, 0)?;
        Some(Axes { origin: [p.point.x, p.point.y], x, y })
    });
    // Nothing marked, or the corner is not in this view: the dot nearest the
    // middle that has both neighbours, with the lattice's own directions.
    let axes = axes.or_else(|| {
        let mid = ((board.rows as i32 - 1) / 2, (board.cols as i32 - 1) / 2);
        let p = placed
            .iter()
            .filter(|p| has_both(p.cell.0, p.cell.1))
            .min_by_key(|p| (p.cell.0 - mid.0).abs() + (p.cell.1 - mid.1).abs())?;
        let (r, c) = p.cell;
        let right = find(r, c + 1)?;
        let down = find(r + 1, c)?;
        Some(Axes {
            origin: [p.point.x, p.point.y],
            x: [right.point.x - p.point.x, right.point.y - p.point.y],
            y: [down.point.x - p.point.x, down.point.y - p.point.y],
        })
    });
    Ok(Some(Overlay { dots, axes }))
}

/// What the last calibration found, pose by pose.
#[derive(serde::Serialize)]
struct CalibReport {
    summary: stereo::Summary,
    board: calib::BoardReport,
    poses: Vec<calib::PoseReport>,
    /// Each camera's own numbers: the tree's 内参 node quotes both, and a
    /// summary that carries only the first camera's fx says nothing about
    /// whether the two agree.
    cameras: [CameraInt; 2],
    /// The second camera in the first camera's frame: the tree's 外参 node.
    extrinsics: RigExtrinsics,
    /// The single-camera calibration each side started from.
    ///
    /// `None` for a rig read back from a file -- the pair's answer is what the
    /// file holds. `per_view` is one entry per pose *that reached the solve*, in
    /// the same order as `poses` filtered to `used`.
    mono: Option<[MonoInt; 2]>,
    /// The per-camera reprojection error a frame had to stay under, in pixels.
    threshold: Option<f32>,
    /// The frame whose extrinsics the rig took.
    chosen_stem: Option<String>,
}

/// One camera calibrated from its own frames, before the pair was tied together.
#[derive(serde::Serialize)]
struct MonoInt {
    /// Reprojection RMS over this camera's views, in pixels.
    rms: f32,
    /// The same per view, in the order the used poses appear in `poses`.
    per_view: Vec<f32>,
    intrinsics: CameraInt,
}

/// One camera's calibration, as the tree shows it.
#[derive(serde::Serialize)]
struct CameraInt {
    fx: f32,
    fy: f32,
    cx: f32,
    cy: f32,
    /// Skew.
    fs: f32,
    /// Radial distortion.
    k1: f32,
    k2: f32,
    k3: f32,
    /// Tangential distortion.
    p1: f32,
    p2: f32,
}

impl CameraInt {
    fn of(c: &Calibration) -> Self {
        CameraInt::of_intrinsics(&c.intrinsics)
    }

    fn of_intrinsics(i: &CameraIntrinsics) -> Self {
        CameraInt {
            fx: i.fx,
            fy: i.fy,
            cx: i.cx,
            cy: i.cy,
            fs: i.fs,
            k1: i.k1,
            k2: i.k2,
            k3: i.k3,
            p1: i.p1,
            p2: i.p2,
        }
    }
}

/// Where the second camera sits, in the first camera's frame.
#[derive(serde::Serialize)]
struct RigExtrinsics {
    /// Row-major 3×3 rotation.
    r: [f32; 9],
    /// Translation; its length is the baseline.
    t: [f32; 3],
    baseline: f32,
}

#[tauri::command]
fn calib_report(state: State<AppState>, rig: Option<usize>) -> Result<Option<CalibReport>, String> {
    let side = lock_stereo(&state)?;
    let Ok(rig) = pick_rig(&side, rig) else {
        return Ok(None);
    };
    let board = &rig.detection.board;
    let second = &rig.second.extrinsics;
    Ok(Some(CalibReport {
        summary: rig.summary.clone(),
        board: calib::BoardReport {
            rows: board.rows,
            cols: board.cols,
            marks: board.marks.clone(),
            views_placed: board.placed,
            views_rejected: board.rejected,
        },
        poses: rig.detection.poses.clone(),
        cameras: [CameraInt::of(&rig.first), CameraInt::of(&rig.second)],
        mono: rig.mono.as_ref().map(|m| {
            m.each_ref().map(|one| MonoInt {
                rms: one.report.rms,
                per_view: one.report.per_view_rms.clone(),
                intrinsics: CameraInt::of_intrinsics(&one.intrinsics),
            })
        }),
        threshold: rig.threshold,
        chosen_stem: rig.chosen_stem.clone(),
        extrinsics: RigExtrinsics {
            r: rig.second.rotation_matrix,
            t: rig.second.translation_vector,
            baseline: (second.tx * second.tx + second.ty * second.ty + second.tz * second.tz)
                .sqrt(),
        },
    }))
}

/// The rig in force, loading it from the open project when nothing is loaded.
///
/// The fallback is what makes a saved calibration survive a restart: the file
/// sits in the project, and a window that only looked in memory would report
/// "not calibrated" every time it was reopened.
#[tauri::command]
fn stereo_status(state: State<AppState>) -> Result<Option<CalibSolved>, String> {
    // The project is read before the 3D lock is taken, not inside it: the two
    // commands that touch both take them in the order session, project, stereo,
    // and a second order is a deadlock waiting for the wrong pair of clicks.
    let path = {
        let project = lock_project(&state)?;
        project.as_ref().map(|p| p.root.join("calibration.json"))
    };
    let mut side = lock_stereo(&state)?;
    if side.rig().is_none() {
        if let Some(path) = path {
            if path.is_file() {
                match stereo::Rig3D::load(&path) {
                    Ok(rig) => {
                        let summary = rig.summary.clone();
                        side.rigs.push(rig);
                        let id = side.rigs.len() - 1;
                        side.active = Some(id);
                        return Ok(Some(CalibSolved { rig: id, summary }));
                    }
                    Err(e) => {
                        // A file that will not parse is worth saying out loud:
                        // the alternative is a window that silently behaves as
                        // though the rig was never calibrated.
                        eprintln!("{} 读不了：{e}", path.display());
                    }
                }
            }
        }
    }
    Ok(side
        .rig()
        .map(|r| r.summary.clone())
        .map(|summary| CalibSolved {
            rig: side.active.unwrap_or(0),
            summary,
        }))
}

/// The guess policy a command name asks for: `(guess, retry with SIFT)`.
///
/// Three behaviours from two fields. `auto` is a *policy*, not a guess, which is
/// why it is not a value of [`hicorr::InitialGuess`] -- the plan keeps the two
/// real choices and the batch decides per frame whether to retry.
///
/// Extracted so the mapping can be tested by calling it. It used to live inline
/// in two commands, and the only test of it grepped `main.rs` for the literal
/// `"fftcc" => ...`; that assertion went red the moment the match grew a second
/// value per arm, while the mapping itself was fine.
fn guess_policy(name: &str) -> Option<(hicorr::InitialGuess, bool)> {
    Some(match name {
        "fftcc" => (hicorr::InitialGuess::Fftcc, false),
        "sift" => (hicorr::InitialGuess::Feature, false),
        "auto" => (hicorr::InitialGuess::Fftcc, true),
        _ => return None,
    })
}

/// The cloud of one frame of the last batch, without re-running anything.
///
/// `frame` is a *sequence index* (`StereoFrame::target`), not a position in the
/// batch's frame list: a run that was cancelled early has gaps, and addressing
/// by position would return a different frame than the one the window is
/// showing. The default is the last frame that was measured, which is what a
/// page reload into an existing session wants.
///
/// This used to read a slot only the single-pair command filled, and nothing
/// called that command -- so the 3D tab's restore path returned `None` every
/// time and the tab came back empty after a reload.
#[tauri::command]
fn stereo_cloud(
    state: State<AppState>,
    frame: Option<usize>,
) -> Result<Option<stereo::Cloud>, String> {
    let side = lock_stereo(&state)?;
    let Some(batch) = side.batch.as_ref() else {
        return Ok(None);
    };
    let picked = match frame {
        Some(index) => batch.frames.iter().find(|f| f.target == index),
        None => batch.frames.last(),
    };
    Ok(picked.map(|f| f.cloud()))
}

/// One frame of the sequence timeline, shaped like the 2D run's `FrameStat`
/// so the page's timeline reads both kinds the same way.
#[derive(Clone, serde::Serialize)]
struct StereoStat {
    target: usize,
    valid: usize,
    pois: usize,
    mean_zncc: f32,
    total_ms: f64,
    /// RMS epipolar residual of this frame, in pixels.
    epipolar_rms: f32,
    /// Points the neighbourhood filter discarded this frame.
    outliers: usize,
    /// Which frame this one was measured against.
    reference_frame: usize,
    /// The frame's own stage breakdown: `(name, milliseconds)`.
    stages: Vec<(String, f64)>,
}

/// What a sequence run reports when it is over.
#[derive(Clone, serde::Serialize)]
struct StereoBatchReport {
    reference: usize,
    cancelled: bool,
    total_ms: f64,
    stats: Vec<StereoStat>,
    z_min: f32,
    z_max: f32,
    /// What the run's single stereo match cost, in milliseconds.
    reference_ms: f64,
    /// How many lattice points the stereo match reconstructed.
    reference_reconstructed: usize,
    /// How many points the run asked for, which is the ceiling on every frame:
    /// a point with no reference position has nothing to be displaced from.
    points: usize,
}

/// Reconstruct a frame range against one reference frame, on a worker thread.
///
/// The 3D twin of [`run_sequence`]: same cancellation, same progress events in
/// spirit, but the numbers are stereo's -- reconstructed and unmatched instead
/// of valid, and the event names are the stereo ones. Errors ride the same
/// `hicorr://run/error` event: the page handles "a run failed" identically
/// whichever kind it was.
#[tauri::command]
#[allow(clippy::too_many_arguments)]
fn stereo_run_sequence(
    app: tauri::AppHandle,
    state: State<AppState>,
    reference: usize,
    end: usize,
    subset: Option<i32>,
    step: Option<f32>,
    distance: Option<f32>,
    guess: Option<String>,
    // The plan's 自适应 setting, so a caller that names no policy gets it.
    auto_guess: Option<bool>,
    // Epipolar residual tolerance in pixels; `None` takes the pipeline's 1.5.
    epipolar_tolerance: Option<f32>,
    // Neighbourhood outlier threshold in robust sigmas; `None` takes 4, zero
    // keeps every point.
    outlier_sigma: Option<f32>,
) -> Result<usize, String> {
    // Frame *lists*, not directories. A `_0` / `_1` session keeps both cameras
    // in one folder, so two directories are the same path there and pairing by
    // index pairs the left camera with itself -- zero disparity, every
    // triangulation refused, and a run that reports 0 points without an error.
    let (first_frames, second_frames, frames) = {
        let session = lock(&state)?;
        if session.is_empty() {
            return Err("还没有打开图像对".to_string());
        }
        let first = session
            .view_frames(0)
            .ok_or_else(|| "没有加载图像对".to_string())?
            .to_vec();
        let second = session
            .view_frames(1)
            .ok_or_else(|| "只加载了一台相机".to_string())?
            .to_vec();
        if first.len() != second.len() {
            return Err(format!(
                "两台帧数不同：{} vs {}",
                first.len(),
                second.len()
            ));
        }
        let count = first.len();
        (first, second, count)
    };
    if reference >= frames {
        return Err(format!("参考帧 {reference} 不在序列里（共 {frames} 帧）"));
    }
    if end >= frames {
        return Err(format!("结束帧 {end} 不在序列里（共 {frames} 帧）"));
    }
    if reference > end {
        return Err(format!(
            "参考帧 {reference} 在结束帧 {end} 之后：0…{end} 里没有参考帧"
        ));
    }

    // The cameras outlive this command's lock: the worker thread runs against
    // clones, and the working distance is resolved here where the rig is at
    // hand rather than deep in the sequence.
    let (first_camera, second_camera, distance) = {
        let side = lock_stereo(&state)?;
        let rig = side
            .rig()
            .ok_or_else(|| "还没有标定，先做标定".to_string())?;
        let resolved = distance
            .or(rig.distance)
            .map(Ok)
            .unwrap_or_else(|| rig.working_distance())?;
        (rig.first.clone(), rig.second.clone(), resolved)
    };

    // The guess is spelled out in the command because the web view cannot send
    // a Rust enum: a string that is not one of the two names is refused here
    // rather than becoming "the default", which would be a silent change of
    // algorithm.
    // FFT-CC unless asked otherwise, and SIFT is retried per frame by the batch
    // when FFT-CC's match rate collapses. It is not the default because it is
    // expensive: a 2448 x 2048 frame yields about 41 600 keypoints, and matching
    // them by the ratio test is 220 GFLOP -- 1.6 s, against 5 ms for FFT-CC.
    // Worth it on the frames that would otherwise lose every point; ruinous on
    // the ones that would not.
    // 自适应 is FFT-CC with a SIFT retry on the frames it loses, which is what
    // the batch does anyway; naming it here means the single-frame path behaves
    // the same way as the sequence.
    // The caller may name the policy, or leave it to the plan's `auto_guess`.
    let policy = guess
        .as_deref()
        .unwrap_or(if auto_guess.unwrap_or(true) { "auto" } else { "fftcc" });
    let (initial_guess, fallback_to_sift) = guess_policy(policy).ok_or_else(|| {
        format!("初值方式只认 fftcc、sift 或 auto，得到 \"{policy}\"")
    })?;
    // The dialog passes both, always. The plan the user
    // installed supplies everything else.
    let shared = lock_plan(&state)?.clone();
    let radius = subset.unwrap_or(20).max(2);
    let spacing = step.unwrap_or(radius as f32).max(1.0);
    // The pipeline's own default, not a second copy of the number: a run that
    // names no tolerance has to behave exactly like one that names 1.5, and the
    // way to guarantee that is to read the default from where it is defined.
    let epipolar_tolerance =
        epipolar_tolerance.unwrap_or_else(|| hicorr::Dic2DSPlan::default().epipolar_tolerance);
    let outlier_sigma =
        outlier_sigma.unwrap_or_else(|| hicorr::Dic2DSPlan::default().outlier_sigma);
    let settings = stereo::StereoRun {
        subset_radius: radius,
        grid_step: spacing,
        zncc_threshold: shared.zncc_threshold,
        distance: Some(distance),
        initial_guess,
        fallback_to_sift,
        epipolar_tolerance,
        outlier_sigma,
        // The batch gets the same default as the single frame: four spacings,
        // eight neighbours. A batch whose frames carry strain is the difference
        // between a cloud sequence and a strain sequence.
        strain: Some((spacing * 4.0, 8)),
    };

    let roi = lock_roi(&state)?.clone();

    let cancel = Arc::new(AtomicBool::new(false));
    {
        let mut running = lock_running(&state)?;
        if running.is_some() {
            return Err("上一次计算还在跑，等它结束或先停止".to_string());
        }
        *running = Some(cancel.clone());
    }

    let handle = app.clone();
    std::thread::spawn(move || {
        let outcome = stereo::run_sequence(
            &first_frames,
            &second_frames,
            reference,
            end,
            &first_camera,
            &second_camera,
            &shared,
            roi.as_ref(),
            settings,
            &cancel,
            |p| {
                let _ = handle.emit("hicorr://stereo/progress", &p);
            },
        );
        let state = handle.state::<AppState>();
        // Cleared first: a batch that ended must not leave the 停止计算
        // button armed, and the flag is what that button tests.
        if let Ok(mut running) = state.running.lock() {
            *running = None;
        }
        match outcome {
            Ok(batch) => {
                let (mut z_min, mut z_max) = (f32::INFINITY, f32::NEG_INFINITY);
                let stats: Vec<StereoStat> = batch
                    .frames
                    .iter()
                    .map(|f| {
                        let (mut sum, mut n) = (0.0f32, 0usize);
                        for p in &f.points {
                            sum += p[6];
                            n += 1;
                            z_min = z_min.min(p[2]);
                            z_max = z_max.max(p[2]);
                        }
                        StereoStat {
                            target: f.target,
                            valid: f.reconstructed,
                            pois: f.reconstructed + f.unmatched,
                            mean_zncc: if n > 0 { sum / n as f32 } else { 0.0 },
                            total_ms: f.total_ms,
                            epipolar_rms: f.epipolar_rms,
                            outliers: f.outliers,
                            reference_frame: f.reference_frame,
                            stages: f.stages.clone(),
                        }
                    })
                    .collect();
                if stats.is_empty() {
                    z_min = 0.0;
                    z_max = 0.0;
                }
                let report = StereoBatchReport {
                    reference: batch.reference,
                    cancelled: batch.cancelled,
                    total_ms: batch.total_ms,
                    stats,
                    z_min,
                    z_max,
                    reference_ms: batch.reference_ms,
                    reference_reconstructed: batch.reference_reconstructed,
                    points: batch.lattice.len(),
                };
                if let Ok(mut side) = state.stereo.lock() {
                    side.batch = Some(batch);
                }
                let _ = handle.emit("hicorr://stereo/done", report);
            }
            Err(message) => {
                let _ = handle.emit("hicorr://run/error", message);
            }
        }
    });

    Ok(frames)
}

/// One frame of the stored sequence batch, as a cloud -- the same shape the
/// single-pair run returns, so the viewport draws both kinds alike.
#[tauri::command]
fn stereo_frame(state: State<AppState>, index: usize) -> Result<Option<stereo::Cloud>, String> {
    let side = lock_stereo(&state)?;
    Ok(side
        .batch
        .as_ref()
        .and_then(|b| b.frames.iter().find(|f| f.target == index))
        .map(|f| f.cloud()))
}

/// A frame's field drawn in one camera's own image pixels.
///
/// The 3D twin of [`map_png`], and the reason the 云图 tab has something to show
/// in a stereo session: `map_png` reads the 2D batch, which a 3D run never
/// fills. `view` is 0 for the left camera and 1 for the right; the raster is
/// that camera's image, so a point's colour sits where that point was measured.
#[tauri::command]
fn stereo_map_png(
    state: State<AppState>,
    variable: String,
    index: usize,
    view: usize,
) -> Result<run::MapImage, String> {
    let side = lock_stereo(&state)?;
    let batch = side
        .batch
        .as_ref()
        .ok_or_else(|| "还没有 3D 计算结果；先跑一次 3D 计算".to_string())?;
    let frame = batch
        .frames
        .iter()
        .find(|f| f.target == index)
        .ok_or_else(|| format!("第 {index} 帧不在这次计算的范围里"))?;
    let var = stereo::CloudVariable::from_name(&variable)
        .ok_or_else(|| format!("`{variable}` 不是点云可着色的变量"))?;
    // The lattice's own spacing, so a point paints the square the next point
    // would have filled. Taken as the smallest neighbour distance rather than
    // the first pair, because a lattice rebuilt from a ROI can start with a
    // short row.
    let step = batch
        .lattice
        .windows(2)
        .map(|w| ((w[1][0] - w[0][0]).powi(2) + (w[1][1] - w[0][1]).powi(2)).sqrt())
        .filter(|d| d.is_finite() && *d > 0.5)
        .fold(f32::INFINITY, f32::min);
    let step = if step.is_finite() { step } else { 1.0 };
    stereo::frame_map(frame, var, view, batch.image_size, step)
}

/// One lattice point's displacement history across the stored batch -- the 3D
/// twin of `poi_series`, feeding the 曲线 view.
#[tauri::command]
fn stereo_series(
    state: State<AppState>,
    index: usize,
) -> Result<Option<stereo::StereoSeries>, String> {
    let side = lock_stereo(&state)?;
    Ok(side.batch.as_ref().and_then(|b| stereo::series(b, index)))
}

#[tauri::command]
fn run_sequence(
    app: tauri::AppHandle,
    state: State<AppState>,
    reference: usize,
    end: usize,
) -> Result<usize, String> {
    let (frames, dims) = {
        let session = lock(&state)?;
        if session.is_empty() {
            return Err("还没有打开图像序列".to_string());
        }
        let info = session.info();
        (info.frames.len(), (info.width, info.height))
    };
    if reference >= frames {
        return Err(format!("参考帧 {reference} 不在序列里（共 {frames} 帧）"));
    }
    if end >= frames {
        return Err(format!("结束帧 {end} 不在序列里（共 {frames} 帧）"));
    }
    if reference > end {
        return Err(format!(
            "参考帧 {reference} 在结束帧 {end} 之后：0…{end} 里没有参考帧"
        ));
    }

    let plan = lock_plan(&state)?.clone();
    let roi = lock_roi(&state)?.clone();

    let cancel = Arc::new(AtomicBool::new(false));
    {
        let mut running = lock_running(&state)?;
        if running.is_some() {
            return Err("上一次计算还在跑，等它结束或先停止".to_string());
        }
        *running = Some(cancel.clone());
    }

    let handle = app.clone();
    std::thread::spawn(move || {
        let outcome = run_batch(&handle, reference, end, &plan, roi.as_ref(), dims, &cancel);
        let state = handle.state::<AppState>();
        // Cleared first: a batch that ended must not leave the dialog's
        // 停止计算 armed, and the flag is what that button tests.
        if let Ok(mut running) = state.running.lock() {
            *running = None;
        }
        match outcome {
            Ok(batch) => {
                let mut report = BatchReport::of(&batch);
                // Persisted before publishing: the page's "已算 N 帧" and the
                // file then agree, and a save failure is reported in the same
                // event as the numbers it failed to keep.
                match save_batch(&handle, &batch, &plan, roi.as_ref()) {
                    Ok(path) => report.saved = path,
                    Err(e) => report.save_error = Some(e),
                }
                if let Ok(mut slot) = state.batch.lock() {
                    *slot = Some(batch);
                }
                let _ = handle.emit("hicorr://run/done", report);
            }
            Err(message) => {
                let _ = handle.emit("hicorr://run/error", message);
            }
        }
    });

    Ok(frames)
}

/// Ask the batch in flight to stop after the frame it is on.
///
/// Returns whether there was anything to stop, so the page can tell "stopped"
/// from "it had already finished".
#[tauri::command]
fn cancel_run(state: State<AppState>) -> Result<bool, String> {
    match lock_running(&state)?.as_ref() {
        Some(flag) => {
            flag.store(true, Ordering::Relaxed);
            Ok(true)
        }
        None => Ok(false),
    }
}

/// Write the 3D batch's clouds as PLY.
///
/// A separate command from `export_cloud` because it reads a different batch and
/// writes different columns: `export_cloud` is the 2D one, whose `z` is zero
/// because it was never measured.
#[tauri::command]
fn stereo_export_cloud(
    state: State<AppState>,
    path: String,
    frame: usize,
    all: bool,
) -> Result<export::ExportReport, String> {
    let side = lock_stereo(&state)?;
    let batch = side
        .batch
        .as_ref()
        .ok_or_else(|| "还没有 3D 计算结果；先跑一次 3D 计算".to_string())?;
    export::stereo_cloud(batch, Path::new(&path), frame, all)
}

/// The last batch's per-frame numbers, for a window that reopens after a run.
#[tauri::command]
fn batch_report(state: State<AppState>) -> Result<Option<BatchReport>, String> {
    Ok(lock_batch(&state)?.as_ref().map(BatchReport::of))
}

/// One frame's full result, POI by POI.
///
/// Asked for on demand rather than shipped with the batch: a `RunSummary`
/// carries a row per POI, and the window shows one frame at a time.
#[tauri::command]
fn frame_result(state: State<AppState>, index: usize) -> Result<RunSummary, String> {
    let guard = lock_batch(&state)?;
    let batch = guard
        .as_ref()
        .ok_or_else(|| "还没有计算结果；先运行一次计算".to_string())?;
    batch
        .run(index)
        .map(|one| one.summary.clone())
        .ok_or_else(|| format!("第 {index} 帧不在这次计算的范围里"))
}

/// The time history of one POI across every frame of the last batch.
///
/// Index `i` is the same lattice point in every frame -- the batch correlates
/// one `points` vector against every target -- so a series is a straight read
/// down the runs. Strain is `NaN` when the plan did not compute it.
#[derive(Serialize)]
struct PoiSeries {
    x: f32,
    y: f32,
    frames: Vec<usize>,
    u: Vec<f32>,
    v: Vec<f32>,
    zncc: Vec<f32>,
    exx: Vec<f32>,
    eyy: Vec<f32>,
    exy: Vec<f32>,
}

#[tauri::command]
fn poi_series(state: State<AppState>, index: usize) -> Result<PoiSeries, String> {
    let guard = lock_batch(&state)?;
    let batch = guard
        .as_ref()
        .ok_or_else(|| "还没有计算结果；先运行一次计算".to_string())?;
    if batch.runs.is_empty() {
        return Err("这次计算没有帧".to_string());
    }

    let mut series = PoiSeries {
        x: 0.0,
        y: 0.0,
        frames: Vec::with_capacity(batch.runs.len()),
        u: Vec::with_capacity(batch.runs.len()),
        v: Vec::with_capacity(batch.runs.len()),
        zncc: Vec::with_capacity(batch.runs.len()),
        exx: Vec::with_capacity(batch.runs.len()),
        eyy: Vec::with_capacity(batch.runs.len()),
        exy: Vec::with_capacity(batch.runs.len()),
    };
    for one in &batch.runs {
        let row = one
            .summary
            .pois
            .get(index)
            .ok_or_else(|| format!("第 {index} 个 POI 不在这次计算里"))?;
        series.x = row.x;
        series.y = row.y;
        series.frames.push(one.summary.target);
        series.u.push(row.u);
        series.v.push(row.v);
        series.zncc.push(row.zncc);
        series.exx.push(row.exx);
        series.eyy.push(row.eyy);
        series.exy.push(row.exy);
    }
    Ok(series)
}

/// The POI lattice the plan in force would use on an image of `dims`.
///
/// Sent to the page so the viewport can draw the subset windows without
/// guessing a spacing: the lattice the preview shows and the lattice the run
/// fills are then the same numbers, not two implementations of "one POI per
/// subset radius".
#[tauri::command]
fn grid_current(
    state: State<AppState>,
    dims: Option<(usize, usize)>,
) -> Result<Option<run::Grid>, String> {
    let Some(dims) = dims else {
        return Ok(None);
    };
    let plan = lock_plan(&state)?.clone();
    let step = *lock_grid(&state)?;
    Ok(run::Grid::for_plan_with(&plan, dims, step))
}

/// Set the POI spacing, or clear it back to the automatic one.
///
/// Returns the lattice the new spacing produces on the open sequence, so the
/// page can show the POI count without a second call -- and so a step that
/// leaves fewer than two points is reported here rather than at run time.
#[tauri::command]
fn grid_set(state: State<AppState>, step: Option<f32>) -> Result<Option<run::Grid>, String> {
    let dims = {
        let session = lock(&state)?;
        if session.is_empty() {
            None
        } else {
            let info = session.info();
            Some((info.width, info.height))
        }
    };
    let plan = lock_plan(&state)?.clone();

    if let (Some(s), Some(dims)) = (step, dims) {
        if !s.is_finite() || s < 1.0 {
            return Err(format!("步长必须在 1 px 以上，收到 {s}"));
        }
        // A lattice with one row or one column is not a field. Refused here
        // because the alternative is a run that finishes with two numbers and
        // no way to draw them.
        let grid = run::Grid::for_plan_with(&plan, dims, Some(s))
            .ok_or_else(|| "图像放不下一个子区".to_string())?;
        if grid.nx < 2 || grid.ny < 2 {
            return Err(format!(
                "步长 {s} px 太粗：{}×{} 的图像上只剩 {}×{} 个点",
                dims.0, dims.1, grid.nx, grid.ny
            ));
        }
    }

    *lock_grid(&state)? = step;
    Ok(match dims {
        Some(dims) => run::Grid::for_plan_with(&plan, dims, step),
        None => None,
    })
}

/// One variable of one frame, coloured, at POI-lattice resolution.
#[tauri::command]
fn map_png(state: State<AppState>, variable: String, index: usize) -> Result<MapImage, String> {
    let guard = lock_batch(&state)?;
    let batch = guard
        .as_ref()
        .ok_or_else(|| "还没有计算结果；先运行一次计算".to_string())?;
    batch
        .run(index)
        .ok_or_else(|| format!("第 {index} 帧不在这次计算的范围里"))?
        .map_png(&variable)
}

/// The legend's stops, from the ramp the map itself is drawn with.
#[tauri::command]
fn map_ramp(steps: Option<usize>) -> Vec<String> {
    run::ramp_hex(steps.unwrap_or(9))
}

/// D-020: write the result table.
///
/// `all` writes one file per frame, with the frame number appended to `path`;
/// otherwise just `frame`. The naming is [`export::per_frame`]'s, so the table,
/// the map and the cloud all name their files the same way.
#[tauri::command]
fn export_table(
    state: State<AppState>,
    path: String,
    frame: usize,
    all: bool,
) -> Result<ExportReport, String> {
    let guard = lock_batch(&state)?;
    let batch = guard
        .as_ref()
        .ok_or_else(|| "还没有计算结果；先运行一次计算".to_string())?;
    export::table(batch, Path::new(&path), frame, all)
}

/// Whether two paths name the same directory.
///
/// Case-insensitive and separator-insensitive: the sequence directory is stored
/// as the user typed it and the save dialog hands back its own spelling, so a
/// byte comparison would miss `D:/a/b` against `D:\a\b`.
fn same_dir(a: &Path, b: &Path) -> bool {
    let norm = |p: &Path| {
        p.to_string_lossy()
            .replace('/', "\\")
            .trim_end_matches('\\')
            .to_lowercase()
    };
    !a.as_os_str().is_empty() && norm(a) == norm(b)
}

/// D-021: write the colour map of one variable.
///
/// Refuses to write into the sequence folder. That folder *is* the sequence --
/// `slice_paths` asks the decoder rather than the file name -- so an exported
/// `map_u.png` would come back as an extra frame the next time it is opened, and
/// the user would have silently changed their own data set.
#[tauri::command]
fn export_map(
    state: State<AppState>,
    path: String,
    frame: usize,
    all: bool,
    variable: String,
) -> Result<ExportReport, String> {
    let sequence_dir = lock(&state)?.info().dir;
    let target = Path::new(&path);
    if let Some(parent) = target.parent() {
        if same_dir(parent, Path::new(&sequence_dir)) {
            return Err(format!(
                "不要写进序列文件夹（{}）：导出的图会在下次打开这个序列时被当成一帧。换一个目录。",
                sequence_dir
            ));
        }
    }

    let guard = lock_batch(&state)?;
    let batch = guard
        .as_ref()
        .ok_or_else(|| "还没有计算结果；先运行一次计算".to_string())?;
    export::map(batch, Path::new(&path), frame, all, &variable)
}

/// D-022: write the point cloud.
#[tauri::command]
fn export_cloud(
    state: State<AppState>,
    path: String,
    frame: usize,
    all: bool,
) -> Result<ExportReport, String> {
    let guard = lock_batch(&state)?;
    let batch = guard
        .as_ref()
        .ok_or_else(|| "还没有计算结果；先运行一次计算".to_string())?;
    export::cloud(batch, Path::new(&path), frame, all)
}

/// What opening or creating a project hands back.
///
/// The sequence is included so the page can draw the tree without a second
/// round trip -- and so that a project whose images have moved fails here,
/// before anything has been adopted.
#[derive(Serialize)]
struct ProjectOpened {
    project: project::ProjectInfo,
    sequence: Option<SequenceInfo>,
    /// The batch found on disk, if any. `None` means the project has never been
    /// run; `Some` says whether what was found still describes the inputs.
    results: Option<RestoredResults>,
}

/// What a project's saved batch amounts to.
#[derive(Serialize)]
struct RestoredResults {
    verdict: results::Verdict,
    frames: usize,
}

/// The folder the window is showing, as a project sequence would record it.
///
/// Not `current_sequence`: that name is the `tauri::command` the page calls to
/// ask what is open.
fn sequence_for_project(
    state: &AppState,
) -> Result<Option<(String, PathBuf, (usize, usize))>, String> {
    let session = lock(state)?;
    if session.is_empty() {
        return Ok(None);
    }
    let info = session.info();
    let dir = PathBuf::from(&info.dir);
    let name = dir
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "序列".to_string());
    Ok(Some((name, dir, (info.width, info.height))))
}

/// The project in force, or `null`.
#[tauri::command]
fn project_current(state: State<AppState>) -> Result<Option<project::ProjectInfo>, String> {
    Ok(lock_project(&state)?.as_ref().map(|p| p.info()))
}

/// D-001: create a project in `path` and adopt it.
///
/// The sequence already open, if any, becomes the project's first sequence.
/// Creating a project *after* opening a folder is the order people actually
/// work in, and making them re-import would be a step for nothing.
#[tauri::command]
fn project_new(
    state: State<AppState>,
    path: String,
    name: Option<String>,
) -> Result<project::ProjectInfo, String> {
    let root = PathBuf::from(&path);
    let (seq_name, seq_path, dims) = {
        let session = lock(&state)?;
        if session.is_empty() {
            (None, None, None)
        } else {
            let info = session.info();
            let dir = PathBuf::from(&info.dir);
            let stem = dir
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| "序列".to_string());
            (Some(stem), Some(dir), Some((info.width, info.height)))
        }
    };
    let sequence = match (seq_name.as_deref(), seq_path.as_deref()) {
        (Some(n), Some(p)) => Some((n, p)),
        _ => None,
    };

    let chosen = name.filter(|n| !n.trim().is_empty()).unwrap_or_else(|| {
        root.file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "未命名项目".to_string())
    });

    let kind = *lock_kind(&state)?;
    let mut built = project::build(&chosen, kind, sequence, dims)?;
    let plan = lock_plan(&state)?.clone();
    let roi = lock_roi(&state)?.clone();
    let grid_step = *lock_grid(&state)?;
    project::save(
        &root,
        &mut built,
        project::Snapshot {
            plan: &plan,
            roi: roi.as_ref(),
            grid_step,
            sequence: None,
        },
    )?;

    let opened = project::OpenProject {
        project: built,
        root,
    };
    let info = opened.info();
    *lock_project(&state)? = Some(opened);
    Ok(info)
}

/// D-003: open a project.
///
/// The images are opened first. A project whose folder has moved is a project
/// the window cannot show, and that has to fail before the parameters are
/// adopted -- otherwise the user gets a half-open project: new parameters, old
/// pictures.
#[tauri::command]
fn project_open(state: State<AppState>, path: String) -> Result<ProjectOpened, String> {
    let root = PathBuf::from(&path);
    let (opened, restored) = project::load(&root)?;

    let sequence = match opened.sequence_dir() {
        Some(dir) => {
            let mut session = lock(&state)?;
            Some(session.open(dir)?)
        }
        None => None,
    };

    // The project decides the shell: opening a stereo project must bring up the
    // stereo one, whatever the startup dialog said.
    *lock_kind(&state)? = opened.project.meta.kind;

    if let Some(plan) = restored.plan {
        *lock_plan(&state)? = plan;
    }
    if let Some(roi) = restored.roi {
        *lock_roi(&state)? = roi;
    }
    // The spacing is applied unconditionally: absent means "automatic", and a
    // project saved without one must not inherit the previous project's.
    *lock_grid(&state)? = restored.grid_step;

    // The saved batch is offered, not trusted: `check` decides whether it still
    // describes the parameters, the region and the images in front of the user.
    let plan = lock_plan(&state)?.clone();
    let roi = lock_roi(&state)?.clone();
    let saved = match results::read_manifest(&root) {
        Ok(None) => None,
        Ok(Some(manifest)) => {
            let frames = manifest.frames.len();
            let verdict = match sequence.is_some() {
                true => {
                    let paths: Vec<String> = {
                        let session = lock(&state)?;
                        session
                            .info()
                            .frames
                            .iter()
                            .map(|f| f.path.clone())
                            .collect()
                    };
                    match results::inputs(&paths) {
                        Ok(inputs) => results::check(&manifest, &plan, roi.as_ref(), &inputs),
                        Err(e) => results::Verdict::Stale { reason: e },
                    }
                }
                // A manifest with no images to compare against cannot be
                // verified, and an unverified batch is not shown.
                false => results::Verdict::Stale {
                    reason: "项目里没有图像序列".to_string(),
                },
            };
            if verdict.is_fresh() {
                match results::load(&root) {
                    Ok((batch, _)) => *lock_batch(&state)? = Some(batch),
                    Err(e) => {
                        return Ok(ProjectOpened {
                            project: opened.info(),
                            sequence,
                            results: Some(RestoredResults {
                                verdict: results::Verdict::Stale { reason: e },
                                frames,
                            }),
                        })
                    }
                }
            }
            Some(RestoredResults { verdict, frames })
        }
        Err(e) => Some(RestoredResults {
            verdict: results::Verdict::Stale { reason: e },
            frames: 0,
        }),
    };

    let info = opened.info();
    *lock_project(&state)? = Some(opened);
    Ok(ProjectOpened {
        project: info,
        sequence,
        results: saved,
    })
}

/// Write the manifest and the parameters.
#[tauri::command]
fn project_save(state: State<AppState>) -> Result<project::ProjectInfo, String> {
    let plan = lock_plan(&state)?.clone();
    let roi = lock_roi(&state)?.clone();
    let seq = sequence_for_project(&state)?;
    let grid_step = *lock_grid(&state)?;
    let mut guard = lock_project(&state)?;
    let opened = guard
        .as_mut()
        .ok_or_else(|| "还没有项目：先「新建项目」，或用「项目另存为」".to_string())?;
    project::save(
        &opened.root,
        &mut opened.project,
        project::Snapshot {
            plan: &plan,
            roi: roi.as_ref(),
            grid_step,
            sequence: seq.as_ref().map(|(n, p, d)| (n.as_str(), p.as_path(), *d)),
        },
    )?;
    let info = opened.info();
    Ok(info)
}

/// Write the project somewhere else, and follow it there.
#[tauri::command]
fn project_save_as(state: State<AppState>, path: String) -> Result<project::ProjectInfo, String> {
    let plan = lock_plan(&state)?.clone();
    let roi = lock_roi(&state)?.clone();
    let mut guard = lock_project(&state)?;
    let mut opened = guard
        .take()
        .ok_or_else(|| "还没有项目：先「新建项目」".to_string())?;

    let seq = sequence_for_project(&state)?;
    let grid_step = *lock_grid(&state)?;
    let root = PathBuf::from(&path);
    if let Err(e) = project::save(
        &root,
        &mut opened.project,
        project::Snapshot {
            plan: &plan,
            roi: roi.as_ref(),
            grid_step,
            sequence: seq.as_ref().map(|(n, p, d)| (n.as_str(), p.as_path(), *d)),
        },
    ) {
        // Put it back: a failed save must not leave the window with no project.
        *guard = Some(opened);
        return Err(e);
    }
    opened.root = root;
    let info = opened.info();
    *guard = Some(opened);
    Ok(info)
}

/// Forget the project. The images stay open: closing a project is not closing
/// the folder.
#[tauri::command]
fn project_close(state: State<AppState>) -> Result<(), String> {
    *lock_project(&state)? = None;
    Ok(())
}

/// The plan the next run will use, as the correlator defines it.
///
/// The 计算参数 panel is a read-only echo of exactly this value. Serialising the
/// plan rather than listing the fields in JavaScript is what keeps the echo
/// honest: a field renamed in `hicorr` renames here the same build.
#[tauri::command]
fn plan_current(state: State<AppState>) -> Result<serde_json::Value, String> {
    let plan = lock_plan(&state)?;
    serde_json::to_value(&*plan).map_err(|e| format!("这份计划无法序列化：{e}"))
}

/// The defaults, as the correlator defines them.
///
/// Pure: it installs nothing. The dialog's 恢复默认 resets its *draft* to this,
/// so a user who changes their mind can still press 取消 -- a reset that wrote
/// the plan in force would make 取消 unable to undo it.
#[tauri::command]
fn plan_defaults() -> Result<serde_json::Value, String> {
    serde_json::to_value(hicorr::Dic2DPlan::default())
        .map_err(|e| format!("这份计划无法序列化：{e}"))
}

/// Validate a draft without installing it.
///
/// Separate from [`plan_apply`] so the dialog can mark a row red while the user
/// is still typing, and so the run in progress keeps the plan it started with.
#[tauri::command]
fn plan_check(plan: serde_json::Value) -> Result<PlanCheck, String> {
    plan::check_value(&plan)
}

/// Install a draft as the plan in force.
///
/// Refuses anything [`plan_check`] would have complained about. The dialog
/// already greys out 确定 in that case, so reaching this error means the page
/// and this module disagree -- which is a bug worth surfacing rather than
/// papering over with the last good plan.
#[tauri::command]
fn plan_apply(
    state: State<AppState>,
    plan: serde_json::Value,
) -> Result<serde_json::Value, String> {
    let candidate = plan::decode(&plan)?;
    let complaints = plan::check(&candidate);
    if let Some(first) = complaints.first() {
        return Err(format!("{}（{} 处待修）", first.message, complaints.len()));
    }
    // The solver's own contract, not the form's. `check` covers what a form can
    // say in Chinese and point at a row for; this covers the rest, and it is the
    // last word on whether the plan can run. `plan::validate` rather than
    // `candidate.validate()`: the SIFT rule is about keypoints the run has not
    // produced yet, and refusing them here refused the option itself.
    plan::validate(&candidate)?;

    *lock_plan(&state)? = candidate.clone();
    serde_json::to_value(&candidate).map_err(|e| format!("这份计划无法序列化：{e}"))
}

/// The region of interest in force, or `null` for the whole frame.
#[tauri::command]
fn roi_current(state: State<AppState>) -> Result<Option<Roi>, String> {
    Ok(lock_roi(&state)?.clone())
}

/// Set or clear the region of interest.
///
/// Takes the whole shape rather than a point at a time: a gesture produces one,
/// and a half-set ROI has no meaning. Clipped to the frame here, so the stored
/// value is always one the run can use -- a drag that leaves the canvas would
/// otherwise store a shape outside the image.
///
/// `dims` is optional because the front end also calls this to clear, before any
/// sequence is open.
#[tauri::command]
fn roi_set(
    state: State<AppState>,
    roi: Option<Roi>,
    dims: Option<(usize, usize)>,
) -> Result<Option<Roi>, String> {
    let stored = match roi {
        None => None,
        Some(roi) => match dims {
            Some(dims) => roi.clipped(dims),
            None => roi.is_usable().then_some(roi),
        },
    };
    *lock_roi(&state)? = stored.clone();
    Ok(stored)
}

/// The vocabulary the dialog's dropdowns offer, spelled as the solver spells it.
#[tauri::command]
fn plan_options() -> PlanOptions {
    plan::options()
}

/// The UI tree's fingerprint, from `build.rs`.
///
/// Referenced so the constant is part of the crate: a change to any file under
/// `ui/` changes this string and therefore recompiles the binary, which is what
/// re-embeds the interface. Without a reference the compiler is free to drop it,
/// and with it the only thing that makes the crate depend on its own assets.
const UI_FINGERPRINT: &str = env!("HICORR_UI_FINGERPRINT");

fn main() {
    let state = AppState::new();

    // A directory on the command line is opened before the window appears. This
    // is how a folder dropped on the executable starts the program, and it is
    // also the only way to open a sequence without driving the native picker --
    // which is what a smoke test needs.
    if let Some(dir) = std::env::args().nth(1) {
        let opened = state
            .session
            .lock()
            .map_err(|_| "the session lock was poisoned at startup".to_string())
            .and_then(|mut session| session.open(Path::new(&dir)));
        if let Err(error) = opened {
            // Reported rather than ignored: a mistyped path must not present
            // itself as an empty project.
            eprintln!("cannot open {dir}: {error}");
        }
    }

    // Touched once so `UI_FINGERPRINT` is used, not just declared.
    let _ = UI_FINGERPRINT;
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(state)
        .invoke_handler(tauri::generate_handler![
            app_info,
            app_mode,
            set_mode,
            open_sequence,
            open_stereo,
            view_sequence,
            view_count,
            view_png,
            close_sequence,
            current_sequence,
            frame_png,
            plan_current,
            plan_defaults,
            plan_check,
            plan_apply,
            plan_options,
            roi_current,
            roi_set,
            grid_current,
            grid_set,
            run_sequence,
            cancel_run,
            batch_report,
            frame_result,
            poi_series,
            map_png,
            export_table,
            export_map,
            export_cloud,
            stereo_export_cloud,
            project_current,
            project_new,
            project_open,
            project_save,
            project_save_as,
            project_close,
            map_ramp,
            stereo_calibrate,
            stereo_status,
            stereo_select,
            stereo_cloud,
            stereo_run_sequence,
            stereo_frame,
            stereo_map_png,
            stereo_series,
            list_pairs,
            list_frames,
            calib_report,
            calib_overlay,
        ])
        .run(tauri::generate_context!())
        .expect("the Tauri runtime failed to start");
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The device flag says what the build and the machine can actually do.
    ///
    /// A front end that greys out a control has to be right about it: claiming a
    /// GPU the binary cannot reach lets a user pick a path that fails on the
    /// first frame, and denying one it can reach hides the feature entirely.
    #[test]
    fn the_device_flag_reflects_the_build_and_the_machine() {
        let info = app_info();
        #[cfg(feature = "gpu")]
        assert_eq!(
            info.gpu,
            hicorr::hicorr_gpu::GpuDevice::is_available(),
            "with the back end compiled in, the flag is the device probe"
        );
        #[cfg(not(feature = "gpu"))]
        assert!(
            !info.gpu,
            "a build without the device back end cannot claim a device"
        );
    }

    /// The design system is `docs/ui/prototype.html`'s `<style>` block, copied
    /// into `ui/prototype.css` so the web view can link it. Copying is a
    /// one-time act; staying in step is not, and a palette that silently drifts
    /// from the reviewed prototype is exactly the failure this port exists to
    /// fix. So the copy is checked, not trusted.
    #[test]
    fn the_shipped_stylesheet_is_the_prototype_s() {
        const HTML: &str = include_str!("../../../docs/ui/prototype.html");
        const CSS: &str = include_str!("../ui/prototype.css");

        let open = HTML
            .find("<style>")
            .expect("the prototype has a <style> block")
            + "<style>".len();
        let close = HTML
            .find("</style>")
            .expect("the prototype's <style> block is closed");
        let expected = HTML[open..close].trim();

        assert_eq!(
            CSS.trim(),
            expected,
            "ui/prototype.css has drifted from docs/ui/prototype.html; regenerate it with \
             `sed -n '/<style>/,/<\\/style>/p' docs/ui/prototype.html`"
        );
    }

    /// Every asset the page links must exist, because a missing stylesheet in a
    /// bundled web view fails silently -- the window opens, unstyled, and looks
    /// like a layout bug rather than a packaging one.
    #[test]
    fn the_page_links_only_assets_that_exist() {
        const HTML: &str = include_str!("../ui/index.html");
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("ui");

        for name in ["prototype.css", "app.css", "app.js"] {
            assert!(
                HTML.contains(&format!("href=\"{name}\""))
                    || HTML.contains(&format!("src=\"{name}\"")),
                "index.html no longer references {name}"
            );
            assert!(
                dir.join(name).is_file(),
                "ui/{name} is referenced but missing"
            );
        }
    }

    /// The 计算参数 panel reads a fixed set of names out of the serialised plan.
    /// Renaming a field in `hicorr` would otherwise turn that panel into a row of
    /// em dashes with nothing failing -- which is how a UI quietly stops being
    /// wired to its data.
    #[test]
    fn the_parameter_panel_reads_fields_the_plan_actually_has() {
        // `strain` is `None` in the default plan, and the panel has a branch for
        // exactly that ("不做应变"). The strain rows are only read when it is
        // `Some`, so the shape has to be checked on a plan that has one.
        let plan = hicorr::Dic2DPlan {
            strain: Some(Default::default()),
            ..Default::default()
        };
        let plan = serde_json::to_value(&plan).expect("Dic2DPlan serialises");

        for field in [
            "subset_radius",
            "initial_guess",
            "interpolant",
            "refinement",
            "convergence",
            "max_iterations",
            "zncc_threshold",
            "strain",
        ] {
            assert!(
                plan.get(field).is_some(),
                "Dic2DPlan no longer serialises `{field}`, which ui/app.js reads"
            );
        }

        for field in ["subregion_radius", "neighbor_min"] {
            assert!(
                plan["strain"].get(field).is_some(),
                "StrainConfig no longer serialises `{field}`, which ui/app.js reads"
            );
        }
    }

    /// Every option `plan_options` offers must have a Chinese label in
    /// `ui/app.js`'s `OPTION_LABELS`.
    ///
    /// Without this, adding a variant to `Interpolant` produces a dropdown with
    /// one entry reading `local-bspline` among the Chinese ones -- it works, and
    /// it looks like a bug. The check is textual because the labels are, and
    /// because the alternative is a build script for one table.
    #[test]
    fn every_option_name_has_a_label() {
        const JS: &str = include_str!("../ui/app.js");
        let options = serde_json::to_value(crate::plan::options()).expect("PlanOptions serialises");

        for (table, names) in options.as_object().expect("an object") {
            let names = names.as_array().expect("a list of names");
            assert!(!names.is_empty(), "`{table}` offers nothing");
            for name in names {
                let name = name.as_str().expect("a name");
                // `table: { a: '…', 'b-c': '…' }` -- the name as an object key,
                // quoted when it is not an identifier.
                assert!(
                    JS.contains(&format!("{name}: '")) || JS.contains(&format!("'{name}': '")),
                    "ui/app.js has no label for `{table}` / `{name}`; add it to OPTION_LABELS"
                );
            }
        }
    }

    /// The plan the dialog round-trips must come back clean.
    #[test]
    fn the_default_plan_survives_the_dialogs_round_trip() {
        let value = serde_json::to_value(hicorr::Dic2DPlan::default()).expect("serialises");
        let verdict = crate::plan::check_value(&value).expect("decodes");
        assert!(
            verdict.complaints.is_empty(),
            "the default plan has complaints: {:?}",
            verdict
                .complaints
                .iter()
                .map(|c| &c.message)
                .collect::<Vec<_>>()
        );
        assert_eq!(verdict.subset_pixels, 41 * 41);
    }

    /// The text of a top-level function in `app.js`, from its `function` line to
    /// the closing brace in column zero.
    ///
    /// Line endings are normalised first: the file is checked out with CRLF on
    /// Windows, and a search for `"\n}\n"` that never matches would silently
    /// return the whole rest of the file -- a test that passes because it is
    /// looking at everything is worse than no test.
    fn js_function(source: &str, signature: &str) -> String {
        let source = source.replace("\r\n", "\n");
        let start = source
            .find(signature)
            .unwrap_or_else(|| panic!("ui/app.js no longer defines `{signature}`"));
        let rest = &source[start..];
        let end = rest
            .find("\n}\n")
            .unwrap_or_else(|| panic!("`{signature}` has no closing brace in column zero"));
        rest[..end].to_string()
    }

    /// Stepping a frame must move the highlight, not rebuild the tree.
    ///
    /// The tree is one row per frame now -- hundreds of them -- so calling
    /// `renderTree` from `showFrame` would rebuild the whole list on every arrow
    /// key and drop the scroll position with it. That is the difference between
    /// "select frame 137" and "the list keeps jumping back to the top".
    #[test]
    fn a_frame_step_moves_the_highlight_instead_of_rebuilding_the_tree() {
        const JS: &str = include_str!("../ui/app.js");
        let body = js_function(JS, "async function showFrame(");
        assert!(
            body.contains("markTree("),
            "showFrame no longer highlights the tree row"
        );
        assert!(
            !body.contains("renderTree("),
            "showFrame rebuilds the whole tree; use markTree so the scroll position survives"
        );
    }

    /// The tree lists every frame, so any frame can be selected.
    ///
    /// The first version listed the first, the current and the last with the
    /// rest folded into `… N 帧`, which left no way to open frame 137 at all.
    #[test]
    fn the_tree_can_reach_every_frame() {
        const JS: &str = include_str!("../ui/app.js");
        let body = js_function(JS, "function renderTree(");
        assert!(
            !body.contains("i - previous"),
            "renderTree folds frames into a `… N 帧` placeholder again"
        );
        assert!(
            JS.contains("state.treeRows.set(i, row)"),
            "no row registry, so markTree cannot find a frame's row"
        );
        assert!(
            js_function(JS, "function listFrames(").contains("frames.length"),
            "listFrames does not walk the whole sequence"
        );
    }

    /// The ROI is a gesture on the viewport, not a dialog.
    ///
    /// D-051 was a window whose only content was a copy of the frame to drag a
    /// box on -- one window per box. It is gone on request; this gate is here so
    /// it cannot come back as a convenience entry that then becomes the only way
    /// to set a ROI.
    #[test]
    fn the_roi_is_a_gesture_not_a_dialog() {
        const JS: &str = include_str!("../ui/app.js");
        const HTML: &str = include_str!("../ui/index.html");
        for (name, text) in [("ui/app.js", JS), ("ui/index.html", HTML)] {
            assert!(
                !text.contains("D-051"),
                "{name} still refers to D-051, the ROI editor dialog"
            );
        }
        assert!(
            JS.contains("onRoi: commitRoi"),
            "the camera viewport is not wired to commitRoi, so a gesture cannot set a ROI"
        );
        // The viewport chains its extra layers (ROI under the calib overlay):
        // a second `drawExtra` key in the same object literal would be silently
        // overwritten, which is exactly how the left viewport lost its ROI
        // drawing once. The chained call is the form the gate asks for, and it
        // has to take both arguments -- an arrow written as `(vp)` takes the
        // canvas context as the viewport and throws on the first draw.
        assert!(
            JS.contains("drawCameraLayer(ctx, vp)"),
            "the camera viewport does not draw the ROI"
        );
    }

    /// The sequence-folder guard compares the way Windows does.
    ///
    /// The sequence directory is stored as the user typed it (`target/speckle`
    /// or `D:/Code/hicorr/target/speckle`) and the save dialog returns its own
    /// spelling. A byte comparison would miss every one of these.
    #[test]
    fn the_sequence_folder_is_recognised_however_it_is_spelled() {
        use std::path::Path;

        let a = Path::new("D:/Code/hicorr/target/speckle");
        assert!(crate::same_dir(
            a,
            Path::new(r"D:\Code\hicorr\target\speckle")
        ));
        assert!(crate::same_dir(
            a,
            Path::new("d:/code/hicorr/target/speckle/")
        ));
        assert!(!crate::same_dir(a, Path::new("D:/Code/hicorr/target")));
        assert!(!crate::same_dir(
            a,
            Path::new("D:/Code/hicorr/target/speckle/x")
        ));
        // No sequence open: nothing to protect.
        assert!(!crate::same_dir(Path::new(""), Path::new("D:/anything")));
    }

    /// A form row with no label must render nothing, not `undefined`.
    ///
    /// The export dialogs' 范围 row is a lone checkbox: it has a `text` and no
    /// `label`, and the first version printed `undefined` in the label column.
    #[test]
    fn a_form_row_without_a_label_renders_nothing_in_its_place() {
        let js = include_str!("../ui/app.js").replace("\r\n", "\n");
        assert!(
            js.contains("if (row.label != null) line.appendChild(el('label'"),
            "the form builder writes `esc(row.label)` unconditionally again"
        );
    }

    /// Opening a project must not clear the ROI it just restored.
    ///
    /// `adoptSequence` drops the region because importing a folder means the
    /// old region belonged to other images. Opening a project installs one
    /// first, so it has to say `keepRoi` -- otherwise the region comes back and
    /// is wiped in the next statement, which is exactly what happened.
    #[test]
    fn opening_a_project_keeps_the_restored_roi() {
        let js = include_str!("../ui/app.js").replace("\r\n", "\n");
        let body = js_function(&js, "async function projectOpen(");
        assert!(
            body.contains("keepRoi: true"),
            "projectOpen does not keep the ROI the backend restored"
        );
        assert!(
            body.contains("syncPlanState()"),
            "projectOpen never reads the restored parameters back out"
        );
    }

    /// 保存 with no project must create one, not refuse.
    ///
    /// `project_save_as` needs a project to write; sending it the path the user
    /// just picked left them with a chosen folder and nothing in it.
    #[test]
    fn saving_with_no_project_creates_one() {
        let js = include_str!("../ui/app.js").replace("\r\n", "\n");
        let body = js_function(&js, "async function projectSaveAs(");
        assert!(
            body.contains("invoke('project_new'"),
            "projectSaveAs never falls back to creating a project"
        );
        assert!(
            body.contains("!state.project"),
            "projectSaveAs does not test whether a project is open"
        );
    }

    /// Every result-view tab must have a renderer, and be clickable.
    ///
    /// All five were `disabled` placeholders at some point. A tab that is
    /// enabled with no `case` in the dispatcher draws the map and looks like a
    /// view that does nothing; a tab left `disabled` after its renderer lands is
    /// the same lie the other way round.
    #[test]
    fn every_result_view_has_a_renderer() {
        let js = include_str!("../ui/app.js").replace("\r\n", "\n");
        let html = include_str!("../ui/index.html").replace("\r\n", "\n");

        for view in ["rvec", "rprof", "rcurve", "r3d"] {
            assert!(
                js.contains(&format!("case '{view}': return draw")),
                "the {view} tab has no renderer"
            );
            assert!(
                !html.contains(&format!("data-r=\"{view}\" disabled")),
                "the {view} tab is still disabled"
            );
        }
        // The dispatcher is what the viewport calls, not `drawMapLayer`.
        assert!(
            js.contains("drawExtra: drawResultLayer"),
            "the result viewport does not use the view dispatcher"
        );
    }

    /// The curve view's data comes from a command this build registers.
    #[test]
    fn the_curve_is_fed_by_a_registered_command() {
        let js = include_str!("../ui/app.js").replace("\r\n", "\n");
        let main = include_str!("main.rs").replace("\r\n", "\n");
        assert!(
            js.contains("invoke('poi_series'"),
            "ui/app.js never asks for a time history"
        );
        assert!(
            main.contains("\n            poi_series,\n"),
            "`poi_series` is not in generate_handler"
        );
    }

    /// The toolbar has two workflows, and each one's buttons do something.
    ///
    /// Both 标定 and 散斑 used to be `dlg:` entries pointing at placeholder
    /// dialogs -- the state that looks finished from a screenshot and does
    /// nothing when clicked. Now they are a mode segment that swaps the strip,
    /// so the test pins three things: the segment exists, each workflow has its
    /// own tools, and entering a workflow opens that workflow's import.
    #[test]
    fn the_toolbar_swaps_with_the_workflow() {
        let js = include_str!("../ui/app.js").replace("\r\n", "\n");

        assert!(js.contains("const WORKFLOWS = ["), "no workflow segment");
        assert!(
            js.contains("{ key: 'calib', l: '标定'") && js.contains("{ key: 'speckle', l: '散斑'"),
            "the segment does not have both workflows"
        );
        assert!(
            js.contains("const TOOLS = {")
                && js.contains("  calib: [")
                && js.contains("  speckle: ["),
            "the two workflows do not have their own tool sets"
        );
        // Entering a workflow starts it: the image dialog for 标定 (which loads
        // and does not solve -- 求解 is its own button), the speckle import for
        // the other.
        assert!(
            js.contains("if (key === 'calib') calibImages();"),
            "entering 标定 does not open the image dialog"
        );
        assert!(
            js.contains("else openStereo();"),
            "entering 散斑 does not open the speckle dialog"
        );
        // The calibration strip has to offer the target and the solve.
        assert!(
            js.contains("act: 'board-spec'") && js.contains("act: 'calibrate'"),
            "the calibration strip is missing its target or its solve"
        );
        assert!(js.contains("function boardDialog("), "no target dialog");
        assert!(
            js.contains("board: state.board"),
            "the target never reaches the solver"
        );
    }

    /// A calibration folder opens like any other pair, and its detections are
    /// drawn over the frames.
    ///
    /// The images a user just calibrated against have to be visible in the tree
    /// and both viewports: "which images did it use" is a question only the
    /// picture answers, and a window that required File -> Import to see them
    /// would be asking the user to reload what it already has.
    #[test]
    fn a_calibration_opens_in_the_viewports_with_its_detections() {
        let js = include_str!("../ui/app.js").replace("\r\n", "\n");
        let main = include_str!("main.rs").replace("\r\n", "\n");

        assert!(
            main.contains("fn calib_overlay("),
            "nothing serves the detections to the viewports"
        );
        assert!(
            js.contains("drawExtra: drawCalibOverlay"),
            "the camera viewports do not draw the detections"
        );
        assert!(
            js.contains("function drawCalibOverlay("),
            "the overlay renderer is missing"
        );
        // The fitted outline, not just a cross where a circle is assumed; the
        // marks are the datum; the axes are how a wrong handedness becomes
        // visible.
        assert!(
            js.contains("ctx.ellipse(") && js.contains("if (marked"),
            "the overlay draws dots but not the fitted ellipses and marks"
        );
        assert!(
            js.contains("'X'") && js.contains("'Y'"),
            "the overlay does not draw the board axes"
        );
        assert!(
            js.contains("await invoke('open_stereo', {"),
            "the calibration images never reach the session"
        );
    }

    /// The import pickers show files, not just folders.
    ///
    /// Windows' folder picker hides files, so a folder holding ninety-four TIFFs
    /// and nothing else came up empty and there was no way to tell "wrong
    /// folder" from "the picker is broken". The import path picks *images* and
    /// derives the folder from them; a `pickFolder` in that path is the bug
    /// coming back.
    #[test]
    fn the_import_pickers_show_files() {
        let js = include_str!("../ui/app.js").replace("\r\n", "\n");

        assert!(
            js.contains("async function pickImages("),
            "there is no image picker"
        );
        assert!(
            js.contains("directory: false"),
            "the image picker is a folder picker"
        );
        // Two: the sequence import, and the dialog's column picker -- one
        // function that serves both columns, because the columns differ in what
        // they *fill*, not in what they ask for.
        assert!(
            js.matches("await pickImages(").count() >= 2,
            "the sequence import and the dialog's columns have to use it"
        );
        assert!(
            !js.contains("'选相机 1 的图像文件夹'"),
            "a dialog column still asks for a folder"
        );
    }

    /// SIFT reaches the stereo run's temporal guess, not just the 2D one.
    ///
    /// The option is spelled in the command as a string and becomes an enum
    /// there; a name that drifts on either side turns the radio button into
    /// "always FFT-CC", which is a silent change of algorithm.
    #[test]
    fn the_stereo_guess_reaches_the_plan() {
        let stereo = include_str!("stereo.rs").replace("\r\n", "\n");

        // Called, not grepped. The old version read `main.rs` looking for the
        // literal `"fftcc" => ...`, so it broke when the arm grew a second
        // value -- a test failing because the code changed shape while the
        // behaviour did not.
        assert_eq!(
            super::guess_policy("fftcc"),
            Some((hicorr::InitialGuess::Fftcc, false)),
            "the command no longer accepts fftcc by name"
        );
        assert_eq!(
            super::guess_policy("sift"),
            Some((hicorr::InitialGuess::Feature, false)),
            "the command no longer accepts sift by name"
        );
        // `auto` must be FFT-CC *with* the retry: the whole point of the option
        // is that the expensive guess is only paid on frames that need it.
        assert_eq!(
            super::guess_policy("auto"),
            Some((hicorr::InitialGuess::Fftcc, true)),
            "自适应 no longer retries with SIFT"
        );
        assert_eq!(super::guess_policy("feature"), None, "an unknown policy is accepted");
        // The last two hops are still text assertions, and they are the only
        // ones here: exercising them needs two textured 2448 x 2048 frames and
        // a SIFT run, which is the chain test's job (and it does exercise them).
        // What is pinned here is that the value threaded into the plan is the
        // one the command resolved -- the hop where "always FFT-CC" would come
        // back.
        assert!(
            stereo.contains("settings.initial_guess"),
            "the stereo run ignores the requested guess"
        );
        // The keypoints are detected for the pair the run is actually given, and
        // they reach the plan. Both halves matter: a plan carrying keypoints from
        // another pair validates and produces a guess that is confidently wrong.
        //
        // The pair is the epoch's reference and this frame's target -- the two
        // images the retry is about to correlate -- not a stored copy of the
        // first frame, which is what this assertion used to name.
        assert!(
            stereo.contains("feature_pairs(&epoch_reference, &first_target)"),
            "the feature guess does not detect keypoints for its own pair"
        );
        // The constructor, not a local variable name: what matters is that the
        // detected pairs are handed to the seed, and pinning `p` would break the
        // day the binding is renamed -- which is what it did.
        assert!(
            stereo.contains("TrackSeed::Feature("),
            "the SIFT keypoints never reach the run's seed"
        );
    }

    /// The calibration flags travel from the checkbox to the solver.
    ///
    /// Three hops -- a checkbox, a JSON field, a solver flag -- and a rename on
    /// any of them leaves every checkbox doing nothing. That is worse than a
    /// missing feature: it looks like a preference that is honoured.
    #[test]
    fn the_calibration_flags_reach_the_solver() {
        let js = include_str!("../ui/app.js").replace("\r\n", "\n");
        let stereo = include_str!("stereo.rs").replace("\r\n", "\n");
        let main = include_str!("main.rs").replace("\r\n", "\n");

        // The dialog draws one checkbox per flag, and the backend accepts one
        // field per flag. Written out rather than derived: a conversion routine
        // in a test proves the conversion agrees with itself, not that the two
        // lists agree with each other.
        for (flag, field) in [
            ("fixPrincipalPoint", "fix_principal_point"),
            ("fixFocalLength", "fix_focal_length"),
            ("fixSkew", "fix_skew"),
            ("fixK1", "fix_k1"),
            ("fixK2", "fix_k2"),
            ("fixK3", "fix_k3"),
            ("zeroTangentialDist", "zero_tangential_dist"),
        ] {
            // The checkbox's `data-flag` is built from the array by a template,
            // so the name is what appears in the source -- and the name is what
            // travels to the backend, so the name is what has to match.
            assert!(
                js.contains(&format!("'{flag}'")),
                "the dialog has no checkbox for {flag}"
            );
            assert!(
                stereo.contains(&format!("pub {field}: bool")),
                "the flags struct has no {field} field"
            );
        }
        assert!(
            main.contains("flags: Option<stereo::CalibFlags>"),
            "the command does not take the flags"
        );
        assert!(
            main.contains("stereo::CalibOptions::from"),
            "the flags are never converted into the solver's own type"
        );
    }

    /// The 3D commands the window calls are the ones it registers.
    ///
    /// A command that exists, is correct, and is not in `generate_handler` fails
    /// at the *invoke*, in the web view, as a rejected promise with a message
    /// about an unknown command -- and the panel it belongs to just does nothing.
    /// The name is the contract, so the name is what is checked.
    #[test]
    fn the_three_d_commands_are_registered_and_called() {
        let js = include_str!("../ui/app.js").replace("\r\n", "\n");
        let main = include_str!("main.rs").replace("\r\n", "\n");

        for command in [
            "stereo_calibrate",
            "stereo_status",
            "stereo_run_sequence",
            "stereo_frame",
            "stereo_cloud",
            "stereo_series",
        ] {
            assert!(
                js.contains(&format!("invoke('{command}'")),
                "ui/app.js never calls `{command}`"
            );
            assert!(
                main.contains(&format!("\n            {command},\n")),
                "`{command}` is not in generate_handler"
            );
        }
        // Every view has to reach a renderer, or the tab is a picture of nothing.
        // The detection has no view of its own: it is drawn on the camera
        // viewports, which is the only place a dot's position can be judged at
        // full resolution.
        for renderer in ["drawCloudLayer", "drawCalibLayer"] {
            assert!(
                js.contains(&format!("function {renderer}")),
                "{renderer} is missing"
            );
        }
        assert!(
            js.contains("function drawCalibOverlay"),
            "the detections are not drawn on the camera viewports"
        );
        assert!(
            js.contains("state.cloud = cloud"),
            "the cloud never reaches the state the renderer reads"
        );
    }

    /// SIFT is wired, not just renamed.
    ///
    /// The option used to be called 特征引导 and refused at validation because
    /// nothing could produce keypoints. Renaming it to SIFT without wiring SIFT
    /// would have turned a refusing option into a lying one.
    #[test]
    fn sift_is_wired_not_just_renamed() {
        let main = include_str!("main.rs").replace("\r\n", "\n");
        let manifest = include_str!("../Cargo.toml").replace("\r\n", "\n");

        assert!(
            manifest.contains(r#""serde", "sift""#),
            "the `sift` feature is off, so `Sift2D` does not exist"
        );
        assert!(
            main.contains("Sift2D::new()"),
            "nothing constructs a SIFT detector"
        );
        assert!(
            main.contains("with_feature_keypoints("),
            "the detected keypoints never reach the plan"
        );
        // The reference's keypoints do not depend on the target, so detecting
        // them once is what makes SIFT affordable for a batch.
        assert!(
            main.contains("let reference = detector.detect(&reference_image);"),
            "the reference is re-detected for every frame"
        );
    }

    /// The POI spacing reaches both the preview and the run.
    ///
    /// Two call sites, and a spacing that only reached one of them would draw a
    /// lattice the run does not use -- which is the failure the subset-window
    /// overlay exists to prevent.
    #[test]
    fn the_poi_spacing_reaches_the_preview_and_the_run() {
        let main = include_str!("main.rs").replace("\r\n", "\n");
        let js = include_str!("../ui/app.js").replace("\r\n", "\n");

        // Per function, not a total count: a count is off by one the moment a
        // comment mentions the call, and it cannot say *which* site is wrong.
        for signature in ["fn grid_current(", "fn grid_set(", "fn run_batch("] {
            let start = main.find(signature).expect("the function exists");
            let rest = &main[start..];
            let end = rest.find("\n}\n").map(|i| i + 3).unwrap_or(rest.len());
            assert!(
                rest[..end].contains("Grid::for_plan_with("),
                "`{signature}` ignores the POI spacing"
            );
        }
        assert!(
            main.contains("\n            grid_set,"),
            "`grid_set` is not registered"
        );
        assert!(
            js.contains("invoke('grid_set'"),
            "the toolbar never sets the spacing"
        );
        assert!(js.contains("state.stepInput"), "there is no spacing input");
    }

    /// A run writes itself into the project, and an open reads it back.
    ///
    /// The two halves are in different files and neither compiles against the
    /// other: a `save_batch` that nobody calls, or a `results` field the page
    /// never reads, is a feature that exists and does nothing.
    #[test]
    fn a_run_is_persisted_and_an_open_restores_it() {
        let js = include_str!("../ui/app.js").replace("\r\n", "\n");
        let main = include_str!("main.rs").replace("\r\n", "\n");

        assert!(
            main.contains("save_batch(&handle, &batch, &plan, roi.as_ref())"),
            "the run thread never writes the batch"
        );
        assert!(
            main.contains("results::load(&root)"),
            "opening a project never reads a saved batch"
        );
        assert!(
            js.contains("report.saved"),
            "the page never reports where the batch went"
        );
        assert!(
            js.contains("saved?.verdict?.state === 'fresh'"),
            "the page ignores the restored batch"
        );
    }

    /// Every project command the page calls must be registered.
    ///
    /// Same failure mode as the exports: the name in the page and the name in
    /// the handler list are two strings nothing else connects, and a typo is a
    /// menu item that fails after the user has already picked a folder.
    #[test]
    fn every_project_command_is_registered() {
        let js = include_str!("../ui/app.js").replace("\r\n", "\n");
        let main = include_str!("main.rs").replace("\r\n", "\n");

        for command in [
            "project_current",
            "project_new",
            "project_open",
            "project_save",
            "project_save_as",
            "project_close",
        ] {
            assert!(
                js.contains(&format!("'{command}'")),
                "ui/app.js never calls `{command}`"
            );
            assert!(
                main.contains(&format!("\n            {command},\n")),
                "`{command}` is not in generate_handler"
            );
        }
        // And the menu reaches the actions, or the commands are unreachable.
        for action in [
            "project-new",
            "project-open",
            "project-save",
            "project-save-as",
            "project-close",
        ] {
            assert!(
                js.contains(&format!("case '{action}': return project")),
                "the {action} menu item has no action"
            );
        }
    }

    /// Every export the page offers must reach a command this build registers.
    ///
    /// The name in `EXPORTS[kind].command` and the name in the handler list are
    /// two strings that nothing else connects. A typo is not a compile error --
    /// it is a dialog that opens, takes a filename and then fails with "command
    /// not found".
    #[test]
    fn every_export_command_is_registered() {
        // Normalised: `include_str!` carries the file's own CRLF, and a pattern
        // that spans a newline would never match.
        let js = include_str!("../ui/app.js").replace("\r\n", "\n");
        let main = include_str!("main.rs").replace("\r\n", "\n");

        for command in ["export_table", "export_map", "export_cloud"] {
            assert!(
                js.contains(&format!("command: '{command}'")),
                "ui/app.js has no export using `{command}`"
            );
            assert!(
                main.contains(&format!("\n            {command},\n")),
                "`{command}` is not in generate_handler"
            );
        }
        // And the other direction: a command with no button is dead code.
        for dialog in ["D-020", "D-021", "D-022"] {
            assert!(
                js.contains(&format!("'{dialog}': () => openExport(")),
                "{dialog} does not open an export dialog"
            );
        }
    }

    /// The calculation parameters live in the dialog, not in a dock tab.
    ///
    /// The tab was removed because it made "run with the parameters I forgot
    /// about" the default: the panel was always visible, always editable, and
    /// never in front of you when you pressed 计算. A parameter you can change
    /// without being asked to look at it is a parameter that gets forgotten.
    #[test]
    fn the_calculation_parameters_have_no_dock_tab() {
        const HTML: &str = include_str!("../ui/index.html");
        const JS: &str = include_str!("../ui/app.js");

        assert!(
            !HTML.contains("data-p=\"lt2\""),
            "index.html still has the 计算参数 tab"
        );
        assert!(
            !HTML.contains("id=\"paramlist\""),
            "index.html still has the parameter list pane"
        );
        assert!(
            !JS.contains("function renderParameters"),
            "ui/app.js still renders a parameter panel"
        );
        // 计算 opens the settings. Running with whatever is in state would put
        // the forgotten-parameter failure straight back.
        assert!(
            js_function(JS, "async function runCalculation(").contains("openCalcParams("),
            "the 计算 button does not open the settings dialog"
        );
    }

    /// Every accelerator the 计算 menu advertises must reach the keyboard.
    ///
    /// `C` was shown in the menu for a whole round while the key handler did
    /// not know it: pressing it did nothing and 裁剪 looked broken. A menu that
    /// promises a key is a contract, and this is the cheapest way to keep it.
    #[test]
    fn every_roi_accelerator_reaches_the_keyboard() {
        const JS: &str = include_str!("../ui/app.js");
        let handler = js_function(JS, "function wireKeys(");
        for (key, action) in [
            ("r", "roi-rect"),
            ("e", "roi-ellipse"),
            ("p", "roi-polygon"),
            ("l", "roi-lasso"),
            ("c", "roi-crop"),
            ("i", "roi-invert"),
        ] {
            assert!(
                handler.contains(&format!("{key}: '{action}'")),
                "ui/app.js advertises `{}` for {action} but wireKeys does not map it",
                key.to_uppercase()
            );
        }
    }

    /// 裁剪 removes the drawn shape from the region; a plain draw replaces it.
    ///
    /// The two are the same gesture with different consequences, and the
    /// difference is a latch in the toolbar. The appended part must be
    /// `inverted`: 裁剪 is "take this out", not "intersect with this", and the
    /// two are indistinguishable on a screenshot of a shape that happens to sit
    /// inside the region.
    #[test]
    fn crop_cuts_a_hole_instead_of_replacing_the_region() {
        const JS: &str = include_str!("../ui/app.js");
        let body = js_function(JS, "async function commitRoi(");
        assert!(
            body.contains("state.roiCrop"),
            "commitRoi ignores the crop latch"
        );
        assert!(
            body.contains("[...state.roi.parts, { shape, inverted: true }]"),
            "commitRoi does not append the drawn shape as a hole"
        );
        assert!(
            JS.contains("case 'roi-crop': return toggleCrop()"),
            "the 裁剪 button has no action"
        );
    }

    /// Every shape the toolbar offers must reach the backend, and every shape
    /// the backend knows must be offered.
    ///
    /// Six buttons that all draw a rectangle would look finished and be a lie.
    /// The list here is the wire vocabulary from `roi::RoiShape`, spelled the
    /// way the serde tag spells it.
    #[test]
    fn every_roi_shape_is_offered_and_wired() {
        const JS: &str = include_str!("../ui/app.js");

        // The two shapes the backend serialises as tags.
        for tag in ["rect", "ellipse", "polygon"] {
            assert!(
                JS.contains(&format!("kind: '{tag}'")) || JS.contains(&format!("kind: this.mode")),
                "ui/app.js never builds a `{tag}` ROI"
            );
        }
        // Every tool button reaches `armRoi`, and `armRoi` reaches the viewport.
        for tool in ["rect", "ellipse", "polygon", "lasso"] {
            assert!(
                JS.contains(&format!("case 'roi-{tool}': return armRoi('{tool}')")),
                "the {tool} tool has no action, so its button is dead"
            );
        }
        assert!(
            JS.contains("case 'roi-invert': return invertRoi()"),
            "the 反选 button has no action"
        );
        assert!(
            js_function(JS, "function armRoi(").contains("state.left.mode = next"),
            "armRoi does not tell the viewport which shape to draw"
        );
    }
}
