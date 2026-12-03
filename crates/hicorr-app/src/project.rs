//! The project file: D-001 / D-003 / D-006.
//!
//! A project is a *directory*: `project.json` (identity, kind, image size, the
//! sequences it references), `calculation.json` (the parameters and the ROI),
//! and the `images/ calib/ results/ reports/ logs/` subdirectories. All of that
//! is `hicorr-project`'s; this module is the adapter between it and the window's
//! state, and it holds no schema of its own except the one thing
//! `hicorr-project` deliberately leaves opaque: the contents of
//! `calculation.json`.
//!
//! Why the parameters go through `CalculationDocument` rather than a file of
//! their own: that document is the one place a project records "how it computes",
//! and the CLI and the egui front end already look there. A second file would be
//! a second answer to the same question.
//!
//! `params` is opaque to `hicorr-project` -- see its module docs -- so the shape
//! below is this front end's. It is `{plan, roi}`, and a reader that only knows
//! `Dic2DPlan` (a bare plan at the top level) is accepted too.

use std::path::{Path, PathBuf};

use serde::Serialize;

use hicorr::Dic2DPlan;
use hicorr_project::calculation::{CalculationDocument, CalculationError};
use hicorr_project::images::{Sequence, SequenceSource};
use hicorr_project::io::Project;
use hicorr_project::layout::ProjectLayout;
use hicorr_project::meta::{ImageSize, ProjectKind, ProjectMeta};

use crate::roi::Roi;

/// What the page is told about the project in force.
#[derive(Debug, Clone, Serialize)]
pub struct ProjectInfo {
    /// The project root, as the user picked it.
    pub path: String,
    pub name: String,
    pub kind: ProjectKind,
    /// How many sequences the manifest lists. The window shows one at a time.
    pub sequences: usize,
}

/// The open project, and where it lives.
#[derive(Debug)]
pub struct OpenProject {
    pub project: Project,
    pub root: PathBuf,
}

impl OpenProject {
    pub fn info(&self) -> ProjectInfo {
        ProjectInfo {
            path: self.root.display().to_string(),
            name: self.project.meta.name.clone(),
            kind: self.project.meta.kind,
            sequences: self.project.sequences.len(),
        }
    }

    /// The directory the window should open images from.
    ///
    /// The first sequence, because the window shows one sequence at a time and
    /// the first is the one the user added. A project with none is a project
    /// whose images have not been imported yet, which is a legal state.
    pub fn sequence_dir(&self) -> Option<&Path> {
        self.project.sequences.first().map(|s| s.path.as_path())
    }
}

/// Everything a save writes, in one value.
///
/// A struct rather than five positional arguments: the plan and the region are
/// both "optional but meaningful when absent", and a call site that swaps two of
/// them still compiles.
#[derive(Debug, Clone, Copy)]
pub struct Snapshot<'a> {
    pub plan: &'a Dic2DPlan,
    pub roi: Option<&'a Roi>,
    /// The POI spacing, or `None` for the automatic one.
    pub grid_step: Option<f32>,
    /// The folder the window is showing: `(name, path, image size)`.
    pub sequence: Option<(&'a str, &'a Path, (usize, usize))>,
}

/// What a project restored, and what it did not.
#[derive(Debug, Default)]
pub struct Restored {
    /// `None` when the file had no readable plan; the plan in force stays.
    pub plan: Option<Dic2DPlan>,
    /// `Some(None)` when the file said "no ROI" -- which has to *clear* the one
    /// in force, not leave it. `None` when the file said nothing about it.
    pub roi: Option<Option<Roi>>,
    /// The POI spacing, or `None` for the automatic one. Absent and "automatic"
    /// are the same thing, so this needs no present/absent distinction.
    pub grid_step: Option<f32>,
}

/// Read the parameters out of a `calculation.json` payload.
///
/// Two shapes are accepted: this front end's `{plan, roi}`, and a bare
/// `Dic2DPlan` at the top level, which is what a reader that knows nothing but
/// the solver's own type would write. Anything else comes back as `None` and the
/// caller keeps the values in force -- silently falling back to defaults would
/// mean the next run computes with settings the user never chose.
pub fn restore(value: &serde_json::Value) -> Restored {
    let plan = value
        .get("plan")
        .and_then(|v| serde_json::from_value::<Dic2DPlan>(v.clone()).ok())
        .or_else(|| serde_json::from_value::<Dic2DPlan>(value.clone()).ok());

    let roi = value
        .get("roi")
        .map(|v| match serde_json::from_value::<Roi>(v.clone()) {
            Ok(roi) => Some(roi),
            // `null` is how "no ROI" is written, and it is not an error.
            Err(_) if v.is_null() => None,
            Err(_) => None,
        });

    let grid_step = value
        .get("grid")
        .and_then(|g| g.get("step"))
        .and_then(|s| s.as_f64())
        .map(|s| s as f32)
        .filter(|s| s.is_finite() && *s >= 1.0);

    Restored {
        plan,
        roi,
        grid_step,
    }
}

/// A brand-new project.
pub fn build(
    name: &str,
    kind: ProjectKind,
    sequence: Option<(&str, &Path)>,
    dims: Option<(usize, usize)>,
) -> Result<Project, String> {
    let mut meta = ProjectMeta::new(name, kind);
    if let Some((w, h)) = dims {
        meta.image_size = Some(ImageSize {
            width: w as u32,
            height: h as u32,
        });
    }
    let mut project = Project::new(meta);
    if let Some((seq_name, dir)) = sequence {
        project
            .add_sequence(Sequence::new(seq_name, SequenceSource::Folder, dir))
            .map_err(|e| format!("加不进这条序列：{e}"))?;
    }
    project.meta.validate().map_err(|errors| {
        format!(
            "项目设置有问题：{}",
            errors
                .iter()
                .map(|e| e.to_string())
                .collect::<Vec<_>>()
                .join("；")
        )
    })?;
    Ok(project)
}

/// Point the manifest at the folder the window is actually showing.
///
/// `保存` has to write what the user sees. Importing a different folder while a
/// project is open therefore replaces the *first* sequence -- the only one this
/// window can show -- and leaves any others alone: a project made elsewhere with
/// three sequences must not come back with one because this front end can only
/// display one at a time.
fn sync_sequence(project: &mut Project, sequence: Option<(&str, &Path, (usize, usize))>) {
    let Some((name, dir, (w, h))) = sequence else {
        return;
    };
    project.meta.image_size = Some(ImageSize {
        width: w as u32,
        height: h as u32,
    });
    let fresh = Sequence::new(name, SequenceSource::Folder, dir);
    match project.sequences.first_mut() {
        Some(first) => *first = fresh,
        None => project.sequences.push(fresh),
    }
}

/// Write the manifest and the parameters.
///
/// The manifest first: a `calculation.json` next to a missing `project.json`
/// would be a project nobody can open, and the reverse (a project with default
/// parameters) is a state the reader already handles.
///
/// `sequence` is `(name, folder, image size)` for the folder the window is
/// showing, or `None` when no images are open.
pub fn save(root: &Path, project: &mut Project, snapshot: Snapshot<'_>) -> Result<(), String> {
    sync_sequence(project, snapshot.sequence);
    project.meta.touch();
    ProjectLayout::new(root)
        .create_dirs()
        .map_err(|e| format!("建项目目录失败：{e}"))?;
    project
        .save(root)
        .map_err(|e| format!("写 project.json 失败：{e}"))?;

    // `grid` is `{step}` rather than a bare number so a future origin setting
    // has somewhere to go without changing the shape.
    let params = serde_json::json!({
        "plan": snapshot.plan,
        "roi": snapshot.roi,
        "grid": { "step": snapshot.grid_step },
    });
    CalculationDocument::new(params)
        .save(root)
        .map_err(|e| format!("写 calculation.json 失败：{e}"))?;
    Ok(())
}

/// Read a project and its parameters.
pub fn load(root: &Path) -> Result<(OpenProject, Restored), String> {
    let project = Project::load(root).map_err(|e| format!("读 project.json 失败：{e}"))?;
    let restored = match CalculationDocument::load(root) {
        Ok(document) => restore(&document.params),
        // No parameters file is the ordinary state of a fresh project, not a
        // problem to report.
        Err(CalculationError::Missing { .. }) => Restored::default(),
        Err(e) => return Err(format!("读 calculation.json 失败：{e}")),
    };
    Ok((
        OpenProject {
            project,
            root: root.to_path_buf(),
        },
        restored,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    use hicorr::Dic2DPlan;

    fn scratch(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("hicorr-app-project-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    fn roi() -> Roi {
        Roi {
            parts: vec![crate::roi::RoiPart {
                shape: crate::roi::RoiShape::Rect {
                    x0: 10.0,
                    y0: 20.0,
                    x1: 110.0,
                    y1: 90.0,
                },
                inverted: false,
            }],
        }
    }

    /// A project written by this build comes back with the same plan and ROI.
    #[test]
    fn a_project_round_trips_its_parameters() {
        let dir = scratch("round-trip");
        let mut plan = Dic2DPlan::default();
        plan.subset_radius = (17, 23);
        plan.zncc_threshold = 0.83;

        let mut project =
            build("试验件 A", ProjectKind::Dic2D, None, Some((640, 480))).expect("a project");
        save(
            &dir,
            &mut project,
            Snapshot {
                plan: &plan,
                roi: Some(&roi()),
                grid_step: Some(17.0),
                sequence: None,
            },
        )
        .expect("writes");

        // The layout the rest of the workspace expects.
        assert!(dir.join("project.json").is_file());
        assert!(dir.join("calculation.json").is_file());
        assert!(dir.join("images").is_dir());
        assert!(dir.join("results").is_dir());

        let (opened, restored) = load(&dir).expect("reads");
        assert_eq!(opened.project.meta.name, "试验件 A");
        assert_eq!(
            opened.project.meta.image_size.map(|s| (s.width, s.height)),
            Some((640, 480))
        );
        assert_eq!(restored.plan.expect("a plan").subset_radius, (17, 23));
        assert_eq!(
            restored.roi.expect("a ROI key").expect("a ROI").parts.len(),
            1
        );
        assert_eq!(
            restored.grid_step,
            Some(17.0),
            "the POI spacing was not saved"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// "No ROI" is written as `null` and has to clear the one in force.
    #[test]
    fn an_absent_roi_is_recorded_as_absent() {
        let dir = scratch("no-roi");
        let plan = Dic2DPlan::default();
        let mut project = build("空 ROI", ProjectKind::Dic2D, None, None).expect("a project");
        save(
            &dir,
            &mut project,
            Snapshot {
                plan: &plan,
                roi: None,
                grid_step: None,
                sequence: None,
            },
        )
        .expect("writes");

        let (_, restored) = load(&dir).expect("reads");
        assert!(restored.plan.is_some());
        // `Some(None)`: the file spoke, and it said there is no ROI.
        assert!(matches!(restored.roi, Some(None)), "got {:?}", restored.roi);

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A `calculation.json` with no `plan` key leaves the plan in force alone.
    ///
    /// Silently substituting defaults is the failure this guards: the next run
    /// would compute with parameters the user never chose, and the result would
    /// look like a bug in the correlator.
    #[test]
    fn a_parameter_file_without_a_plan_restores_nothing() {
        let restored = restore(&serde_json::json!({ "something_else": 1 }));
        assert!(restored.plan.is_none());
        assert!(restored.roi.is_none());
    }

    /// A bare `Dic2DPlan` at the top level is accepted: that is what a reader
    /// which only knows the solver's own type would have written.
    #[test]
    fn a_bare_plan_is_accepted() {
        let plan = Dic2DPlan::default();
        let value = serde_json::to_value(&plan).expect("serialises");
        let restored = restore(&value);
        assert_eq!(
            restored.plan.expect("a plan").subset_radius,
            plan.subset_radius
        );
        assert!(
            restored.roi.is_none(),
            "a bare plan says nothing about a ROI"
        );
    }

    /// A project with no parameters file opens with defaults.
    #[test]
    fn a_project_without_parameters_still_opens() {
        let dir = scratch("no-params");
        let mut project = build("裸项目", ProjectKind::Dic2D, None, None).expect("a project");
        ProjectLayout::new(&dir).create_dirs().expect("dirs");
        project.save(&dir).expect("manifest only");

        let (opened, restored) = load(&dir).expect("reads");
        assert_eq!(opened.project.meta.name, "裸项目");
        assert!(restored.plan.is_none(), "nothing to restore");

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The sequence the window should open is the first one in the manifest.
    #[test]
    fn the_first_sequence_is_the_one_to_open() {
        let dir = scratch("sequence");
        let images = dir.join("images");
        std::fs::create_dir_all(&images).expect("a directory");

        let mut project = build(
            "带序列",
            ProjectKind::Dic2D,
            Some(("序列一", &images)),
            Some((64, 48)),
        )
        .expect("a project");
        save(
            &dir,
            &mut project,
            Snapshot {
                plan: &Dic2DPlan::default(),
                roi: None,
                grid_step: None,
                sequence: Some(("序列一", &images, (64, 48))),
            },
        )
        .expect("writes");

        let (opened, _) = load(&dir).expect("reads");
        assert_eq!(opened.sequence_dir(), Some(images.as_path()));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
