//! Results that outlive the window.
//!
//! A batch of 600 frames is a minute of the user's time, and until now it lived
//! exactly as long as the process. This module writes it next to the project and
//! reads it back, so opening a project shows its results instead of asking for
//! them again.
//!
//! # What is stored
//!
//! Two files under `results/`:
//!
//! * `manifest.json` -- human-readable provenance: the plan, the region, the
//!   lattice, the per-frame numbers the timeline needs, and the identity of the
//!   images it was computed from.
//! * `batch.bin` -- the POIs themselves, one fixed-size record per frame.
//!
//! The record is the *whole* POI (20 `f32`: position, the twelve shape
//! coefficients, ZNCC/iteration/convergence, the three strains), not just the
//! five numbers the table shows. A restored batch is then indistinguishable from
//! a computed one: every reader -- the table, the colour map, all three exports,
//! the time history -- gets the same values it would have got from memory. The
//! alternative, storing only what today's readers touch, is a file that silently
//! loses the shape gradients and makes `save_deformation_table_2d` write zeroes.
//!
//! # Why one file per batch and not one per frame
//!
//! The exports write one file per frame because each frame's field is its own
//! measurement that a person opens separately. Here the reader is this program:
//! `frame_result` wants one frame (a seek), `poi_series` wants one POI across all
//! frames (also seeks), and deleting or moving a batch should be one operation.
//! A single file with fixed-size records gives all of that.
//!
//! # Staleness
//!
//! A saved batch is only valid for the inputs that produced it. `check` compares
//! the plan, the region and every source image (name, size, modification time)
//! and returns a [`Verdict`]. A mismatch is reported, never papered over: showing
//! a result computed from different parameters is the one failure that looks like
//! success.
//!
//! Size: 20 `f32` = 80 bytes per POI per frame. 640x480 at a 20 px subset is 560
//! POIs, so 45 kB a frame and 27 MB for 600 frames. At 12 megapixels it is 23 MB
//! a frame, which is not a flaw in this format -- it is how much data a
//! correlation that size produces. Column-wise compression is the answer if it
//! ever matters.

use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use serde::{Deserialize, Serialize};

use hicorr::Dic2DPlan;
use hicorr_core::poi::{Poi2D, Result2D, ShapeVector2D, StrainVector2D};
use hicorr_core::point::Point2D;
use hicorr_project::layout::ProjectLayout;

use crate::roi::Roi;
use crate::run::{Batch, Grid, Run};

/// The manifest's file name under `results/`.
pub const MANIFEST_NAME: &str = "manifest.json";
/// The payload's file name under `results/`.
pub const PAYLOAD_NAME: &str = "batch.bin";

/// Version of this pair of files.
///
/// Bumped when a build would have to *refuse* an older file rather than read it
/// with a field missing. Adding a manifest field with a serde default is not a
/// bump.
const SCHEMA: u32 = 1;

/// Leading four bytes of the payload, so a wrong file is refused by content and
/// not by size.
const MAGIC: &[u8; 4] = b"HCB1";

/// `f32` per POI per frame: `x y`, the twelve shape coefficients,
/// `zncc iteration convergence`, `exx eyy exy`.
const VALUES: usize = 20;

/// What a saved batch says about itself.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Manifest {
    pub schema: u32,
    pub reference: usize,
    /// The lattice the POIs sit on. Their `cells` index into it.
    pub grid: Grid,
    /// The raster cell of each POI, in payload order.
    ///
    /// The POI list is a subset of the lattice when the region is not the whole
    /// frame, so this is what lets the colour map put each value back in its
    /// cell.
    pub cells: Vec<u32>,
    /// The subset radii the run used, for `save_deformation_table_2d` parity.
    pub subset_radius: [f32; 2],
    pub has_strain: bool,
    pub cancelled: bool,
    /// The plan and the region, compared on load to decide whether this batch
    /// still describes what is on screen.
    pub plan: serde_json::Value,
    pub roi: serde_json::Value,
    pub frames: Vec<FrameRecord>,
    pub inputs: Vec<InputRecord>,
}

/// One frame's small numbers -- everything the timeline and the status bar need.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrameRecord {
    pub target: usize,
    pub valid: usize,
    pub mean_zncc: f32,
    pub min_zncc: f32,
    pub u_range: [f32; 2],
    pub v_range: [f32; 2],
    pub total_ms: f64,
}

/// The identity of one source image.
///
/// Name, size and modification time, not the full path: moving the project
/// folder does not change the images, and a batch that has to be recomputed
/// because the folder was renamed is a batch recomputed for nothing. The name is
/// enough to tell two frames apart within a sequence, which is the only
/// comparison that happens.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InputRecord {
    pub name: String,
    pub bytes: u64,
    /// Milliseconds since the Unix epoch, or 0 when the platform will not say.
    pub mtime_ms: u64,
}

impl InputRecord {
    /// Read the identity of one file.
    pub fn of(path: &Path) -> Result<InputRecord, String> {
        let meta =
            fs::metadata(path).map_err(|e| format!("读 {} 的属性失败：{e}", path.display()))?;
        let mtime_ms = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        Ok(InputRecord {
            name: path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| path.display().to_string()),
            bytes: meta.len(),
            mtime_ms,
        })
    }
}

/// Whether a saved batch still describes what is on screen.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "state", rename_all = "kebab-case")]
pub enum Verdict {
    Fresh,
    Stale { reason: String },
}

impl Verdict {
    pub fn is_fresh(&self) -> bool {
        matches!(self, Verdict::Fresh)
    }

    fn stale(reason: impl Into<String>) -> Verdict {
        Verdict::Stale {
            reason: reason.into(),
        }
    }
}

/// Read the identity of every source image, in sequence order.
pub fn inputs(paths: &[String]) -> Result<Vec<InputRecord>, String> {
    paths
        .iter()
        .map(|p| InputRecord::of(Path::new(p)))
        .collect()
}

/// Where a project keeps its results.
pub fn results_dir(root: &Path) -> PathBuf {
    ProjectLayout::new(root).results_dir()
}

/// Write a batch next to its project.
///
/// The payload first: a manifest that describes a payload which failed to write
/// would be a file claiming results that are not there. The manifest is what
/// makes the pair readable, so it goes last.
pub fn save(
    root: &Path,
    batch: &Batch,
    plan: &Dic2DPlan,
    roi: Option<&Roi>,
    inputs: Vec<InputRecord>,
) -> Result<PathBuf, String> {
    let dir = results_dir(root);
    fs::create_dir_all(&dir).map_err(|e| format!("建结果目录失败：{e}"))?;

    let n_pois = batch.runs.first().map(|r| r.pois().len()).unwrap_or(0);
    if n_pois == 0 {
        return Err("这次计算没有 POI，没有可存的结果".to_string());
    }

    let payload = dir.join(PAYLOAD_NAME);
    write_payload(&payload, batch, n_pois)?;

    let subset_radius = batch
        .runs
        .first()
        .and_then(|r| r.pois().first())
        .map(|p| [p.subset_radius.x, p.subset_radius.y])
        .unwrap_or([0.0, 0.0]);

    let manifest = Manifest {
        schema: SCHEMA,
        reference: batch.reference,
        grid: batch.grid,
        cells: batch
            .runs
            .first()
            .map(|r| r.cells().iter().map(|c| *c as u32).collect())
            .unwrap_or_default(),
        subset_radius,
        has_strain: batch.has_strain,
        cancelled: batch.cancelled,
        plan: serde_json::to_value(plan).map_err(|e| format!("参数无法序列化：{e}"))?,
        roi: serde_json::to_value(roi).map_err(|e| format!("ROI 无法序列化：{e}"))?,
        frames: batch
            .stats()
            .into_iter()
            .map(|s| FrameRecord {
                target: s.target,
                valid: s.valid,
                mean_zncc: s.mean_zncc,
                min_zncc: s.min_zncc,
                u_range: s.u_range,
                v_range: s.v_range,
                total_ms: s.total_ms,
            })
            .collect(),
        inputs,
    };

    let text =
        serde_json::to_string_pretty(&manifest).map_err(|e| format!("结果清单无法序列化：{e}"))?;
    let manifest_path = dir.join(MANIFEST_NAME);
    let tmp = manifest_path.with_extension("json.tmp");
    fs::write(&tmp, text).map_err(|e| format!("写结果清单失败：{e}"))?;
    fs::rename(&tmp, &manifest_path).map_err(|e| format!("替换结果清单失败：{e}"))?;

    Ok(dir)
}

/// The payload: a header and then one fixed-size record per frame.
fn write_payload(path: &Path, batch: &Batch, n_pois: usize) -> Result<(), String> {
    let tmp = path.with_extension("bin.tmp");
    {
        let file = File::create(&tmp).map_err(|e| format!("建 {} 失败：{e}", tmp.display()))?;
        let mut out = BufWriter::new(file);

        out.write_all(MAGIC).map_err(write_error)?;
        out.write_all(&SCHEMA.to_le_bytes()).map_err(write_error)?;
        out.write_all(&(n_pois as u32).to_le_bytes())
            .map_err(write_error)?;
        out.write_all(&(batch.runs.len() as u32).to_le_bytes())
            .map_err(write_error)?;

        let mut record = Vec::with_capacity(n_pois * VALUES * 4);
        for one in &batch.runs {
            record.clear();
            for poi in one.pois() {
                push(&mut record, poi.location.x);
                push(&mut record, poi.location.y);
                for v in poi.deformation.as_array() {
                    push(&mut record, *v);
                }
                push(&mut record, poi.result.zncc);
                push(&mut record, poi.result.iteration);
                push(&mut record, poi.result.convergence);
                push(&mut record, poi.strain.exx);
                push(&mut record, poi.strain.eyy);
                push(&mut record, poi.strain.exy);
            }
            out.write_all(&record).map_err(write_error)?;
        }
        out.flush().map_err(write_error)?;
    }
    fs::rename(&tmp, path).map_err(|e| format!("替换 {} 失败：{e}", path.display()))
}

fn push(out: &mut Vec<u8>, value: f32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn write_error(e: std::io::Error) -> String {
    format!("写结果文件失败：{e}")
}

/// Read the manifest without touching the payload.
///
/// `Ok(None)` means there is no manifest, which is the ordinary state of a
/// project that has never been run.
pub fn read_manifest(root: &Path) -> Result<Option<Manifest>, String> {
    let path = results_dir(root).join(MANIFEST_NAME);
    let text = match fs::read_to_string(&path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("读 {} 失败：{e}", path.display())),
    };
    let manifest: Manifest =
        serde_json::from_str(&text).map_err(|e| format!("结果清单读不懂：{e}"))?;
    if manifest.schema != SCHEMA {
        return Err(format!(
            "结果清单是第 {} 版，这个程序读第 {SCHEMA} 版",
            manifest.schema
        ));
    }
    Ok(Some(manifest))
}

/// Does this manifest still describe the current inputs?
pub fn check(
    manifest: &Manifest,
    plan: &Dic2DPlan,
    roi: Option<&Roi>,
    inputs: &[InputRecord],
) -> Verdict {
    let plan_now = match serde_json::to_value(plan) {
        Ok(value) => value,
        Err(_) => return Verdict::stale("当前参数无法比较"),
    };
    if manifest.plan != plan_now {
        return Verdict::stale("计算参数和存的时候不一样");
    }
    let roi_now = match serde_json::to_value(roi) {
        Ok(value) => value,
        Err(_) => return Verdict::stale("当前 ROI 无法比较"),
    };
    if manifest.roi != roi_now {
        return Verdict::stale("ROI 和存的时候不一样");
    }
    if manifest.inputs.len() != inputs.len() {
        return Verdict::stale(format!(
            "存的是 {} 帧，现在是 {} 帧",
            manifest.inputs.len(),
            inputs.len()
        ));
    }
    for (saved, now) in manifest.inputs.iter().zip(inputs) {
        if saved.name != now.name {
            return Verdict::stale(format!(
                "帧对不上：存的是 {}，现在是 {}",
                saved.name, now.name
            ));
        }
        if saved.bytes != now.bytes {
            return Verdict::stale(format!("{} 的大小变了", now.name));
        }
        if saved.mtime_ms != now.mtime_ms {
            return Verdict::stale(format!("{} 的修改时间变了", now.name));
        }
    }
    Verdict::Fresh
}

/// Read a batch back into the shape the rest of the program uses.
///
/// The manifest is returned alongside so the caller can report what it restored
/// without reading the file twice.
pub fn load(root: &Path) -> Result<(Batch, Manifest), String> {
    let manifest = read_manifest(root)?.ok_or_else(|| "这个项目还没有存过结果".to_string())?;
    let path = results_dir(root).join(PAYLOAD_NAME);

    let mut file = File::open(&path).map_err(|e| format!("读 {} 失败：{e}", path.display()))?;
    let mut header = [0u8; 16];
    file.read_exact(&mut header)
        .map_err(|e| format!("结果文件头读不满：{e}"))?;
    if &header[0..4] != MAGIC {
        return Err(format!("{} 不是结果文件", path.display()));
    }
    let version = u32::from_le_bytes([header[4], header[5], header[6], header[7]]);
    if version != SCHEMA {
        return Err(format!(
            "结果文件是第 {version} 版，这个程序读第 {SCHEMA} 版"
        ));
    }
    let n_pois = u32::from_le_bytes([header[8], header[9], header[10], header[11]]) as usize;
    let n_frames = u32::from_le_bytes([header[12], header[13], header[14], header[15]]) as usize;
    if n_frames != manifest.frames.len() || n_pois != manifest.cells.len() {
        return Err(format!(
            "结果文件和清单对不上：文件说 {n_frames} 帧 × {n_pois} 点，清单说 {} 帧 × {} 点",
            manifest.frames.len(),
            manifest.cells.len()
        ));
    }

    let mut record = vec![0u8; n_pois * VALUES * 4];
    let mut runs = Vec::with_capacity(n_frames);
    for frame in &manifest.frames {
        file.read_exact(&mut record)
            .map_err(|e| format!("第 {} 帧的数据读不满：{e}", frame.target))?;

        let mut pois = Vec::with_capacity(n_pois);
        for i in 0..n_pois {
            let base = i * VALUES * 4;
            let at = |k: usize| -> f32 {
                let o = base + k * 4;
                f32::from_le_bytes([record[o], record[o + 1], record[o + 2], record[o + 3]])
            };
            let x = at(0);
            let y = at(1);
            let mut shape = [0.0f32; 12];
            for (k, slot) in shape.iter_mut().enumerate() {
                *slot = at(2 + k);
            }
            let mut deformation = ShapeVector2D::ZERO;
            deformation.as_array_mut().copy_from_slice(&shape);
            pois.push(Poi2D {
                location: Point2D::new(x, y),
                deformation,
                result: Result2D {
                    zncc: at(14),
                    iteration: at(15),
                    convergence: at(16),
                    ..Result2D::ZERO
                },
                strain: StrainVector2D {
                    exx: at(17),
                    eyy: at(18),
                    exy: at(19),
                },
                // A restored run predates the quality record, so it carries the
                // sentinel rather than a fabricated 1.0.
                strain_quality: hicorr::hicorr_core::poi::StrainQuality::UNFITTED,
                subset_radius: Point2D::new(manifest.subset_radius[0], manifest.subset_radius[1]),
            });
        }

        runs.push(Run::restored(
            manifest.reference,
            frame.target,
            manifest.grid,
            manifest.cells.iter().map(|c| *c as usize).collect(),
            hicorr::Dic2DReport {
                pois,
                stages: Vec::new(),
            },
            manifest.has_strain,
            frame.total_ms,
        ));
    }

    Ok((
        Batch {
            reference: manifest.reference,
            grid: manifest.grid,
            runs,
            cancelled: manifest.cancelled,
            has_strain: manifest.has_strain,
        },
        manifest,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::sync::Arc;

    use hicorr_project::layout::ProjectLayout;

    use crate::run::Grid;

    fn scratch(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("hicorr-app-results-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("a temp directory");
        dir
    }

    fn small_batch(frames: usize) -> (Batch, Grid) {
        let reference = Arc::new(hicorr_dic::testutil::speckle_seeded(320, 320, 31));
        let plan = Dic2DPlan::default();
        let grid = Grid::for_plan(&plan, (320, 320)).expect("a grid");
        let cells: Vec<usize> = (0..grid.nx * grid.ny).collect();

        let mut runs = Vec::new();
        for target in 0..frames {
            let shifted = Arc::new(
                hicorr_dic::testutil::translate_subpixel(&reference, 0.35 * target as f32, 0.15)
                    .expect("a translation"),
            );
            let report =
                hicorr::correlate_2d(reference.clone(), shifted, grid.pois(), &plan).expect("runs");
            runs.push(Run::new(0, target, grid, cells.clone(), report, false));
        }

        (
            Batch {
                reference: 0,
                grid,
                runs,
                cancelled: false,
                has_strain: false,
            },
            grid,
        )
    }

    /// A saved batch comes back with the same numbers.
    ///
    /// Every field the readers touch, not just `u`: the point of storing the
    /// whole POI is that a restored batch is indistinguishable from a computed
    /// one, and that is only true if the file carries all of it.
    #[test]
    fn a_batch_round_trips_through_the_file() {
        let dir = scratch("round-trip");
        let (batch, _) = small_batch(3);
        let plan = Dic2DPlan::default();
        let inputs = vec![InputRecord {
            name: "frame_000000.png".to_string(),
            bytes: 10,
            mtime_ms: 20,
        }];

        let written = save(&dir, &batch, &plan, None, inputs.clone()).expect("writes");
        assert!(written.join(MANIFEST_NAME).is_file());
        assert!(written.join(PAYLOAD_NAME).is_file());

        let (restored, manifest) = load(&dir).expect("reads");
        assert_eq!(manifest.frames.len(), 3);
        assert_eq!(restored.frames(), vec![0, 1, 2]);
        assert_eq!(restored.grid, batch.grid);

        for target in 0..3 {
            let before = batch.run(target).expect("a frame");
            let after = restored.run(target).expect("the same frame");
            assert_eq!(before.pois().len(), after.pois().len());
            for (a, b) in before.pois().iter().zip(after.pois()) {
                assert_eq!(a.location.x, b.location.x);
                assert_eq!(a.location.y, b.location.y);
                assert_eq!(a.deformation.as_array(), b.deformation.as_array());
                assert_eq!(a.result.zncc, b.result.zncc);
                assert_eq!(a.result.iteration, b.result.iteration);
                assert_eq!(a.result.convergence, b.result.convergence);
                assert_eq!(a.strain, b.strain);
            }
            // The timing is carried, not recomputed: a restored report has no
            // stages, so `total_elapsed()` would be zero. Compared with a
            // tolerance because it is the one number that goes through JSON,
            // and a duration is not a measurement at the last bit.
            let (before_ms, after_ms) = (before.summary.total_ms, after.summary.total_ms);
            assert!(
                (before_ms - after_ms).abs() < 1e-6,
                "frame {target} lost its timing: {before_ms} vs {after_ms}"
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The same plan, region and images are fresh; any difference is stale.
    #[test]
    fn a_verdict_names_what_changed() {
        let (batch, _) = small_batch(2);
        let plan = Dic2DPlan::default();
        let inputs = vec![
            InputRecord {
                name: "a.png".into(),
                bytes: 1,
                mtime_ms: 10,
            },
            InputRecord {
                name: "b.png".into(),
                bytes: 2,
                mtime_ms: 20,
            },
        ];
        let manifest = Manifest {
            schema: SCHEMA,
            reference: batch.reference,
            grid: batch.grid,
            cells: vec![0; 4],
            subset_radius: [20.0, 20.0],
            has_strain: false,
            cancelled: false,
            plan: serde_json::to_value(&plan).expect("serialises"),
            roi: serde_json::to_value(None::<Roi>).expect("serialises"),
            frames: Vec::new(),
            inputs: inputs.clone(),
        };

        assert_eq!(check(&manifest, &plan, None, &inputs), Verdict::Fresh);

        let mut changed = plan.clone();
        changed.zncc_threshold = 0.5;
        match check(&manifest, &changed, None, &inputs) {
            Verdict::Stale { reason } => assert!(reason.contains("参数"), "{reason}"),
            other => panic!("expected stale, got {other:?}"),
        }

        let mut touched = inputs.clone();
        touched[1].mtime_ms = 99;
        match check(&manifest, &plan, None, &touched) {
            Verdict::Stale { reason } => assert!(reason.contains("b.png"), "{reason}"),
            other => panic!("expected stale, got {other:?}"),
        }

        let short = &inputs[..1];
        match check(&manifest, &plan, None, short) {
            Verdict::Stale { reason } => assert!(reason.contains("帧"), "{reason}"),
            other => panic!("expected stale, got {other:?}"),
        }

        // A ROI where the file says there was none.
        let roi = Roi {
            parts: vec![crate::roi::RoiPart {
                shape: crate::roi::RoiShape::Rect {
                    x0: 1.0,
                    y0: 2.0,
                    x1: 30.0,
                    y1: 40.0,
                },
                inverted: false,
            }],
        };
        match check(&manifest, &plan, Some(&roi), &inputs) {
            Verdict::Stale { reason } => assert!(reason.contains("ROI"), "{reason}"),
            other => panic!("expected stale, got {other:?}"),
        }
    }

    /// A project that was never run has no manifest, and that is not an error.
    #[test]
    fn no_manifest_is_not_a_failure() {
        let dir = scratch("empty");
        assert!(read_manifest(&dir).expect("reads").is_none());
        // And the payload alone is not enough to load: the manifest is what says
        // what the bytes mean.
        assert!(load(&dir).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A truncated payload is refused rather than half-read.
    #[test]
    fn a_short_payload_is_refused() {
        let dir = scratch("short");
        let (batch, _) = small_batch(2);
        let plan = Dic2DPlan::default();
        save(&dir, &batch, &plan, None, Vec::new()).expect("writes");

        let payload = dir.join("results").join(PAYLOAD_NAME);
        let bytes = std::fs::read(&payload).expect("reads");
        std::fs::write(&payload, &bytes[..bytes.len() - 16]).expect("truncates");

        let error = load(&dir).expect_err("a truncated file must not load");
        assert!(error.contains("读不满"), "got: {error}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The payload lands under the project's own `results/` directory.
    #[test]
    fn results_live_in_the_project_layout() {
        let root = scratch("layout");
        assert_eq!(results_dir(&root), ProjectLayout::new(&root).results_dir());
        assert!(results_dir(&root).ends_with("results"));
        let _ = std::fs::remove_dir_all(&root);
    }
}
