//! Getting a run out of the application.
//!
//! Three files, three formats, one rule: what leaves is what was measured. The
//! table is written by `hicorr-io`'s own column writer, the picture is the same
//! RGBA the viewport draws, and the point cloud goes through the same PLY writer
//! the rest of the workspace uses. Nothing here re-derives a value; a second
//! implementation of "u" is a second answer to the same question.
//!
//! "All frames" writes one file per frame rather than one file with a `frame`
//! column. That is the DIC convention -- each frame's field is its own
//! measurement -- and it means the single-frame and multi-frame files have the
//! same schema, so a script that reads one reads the other.

use std::path::{Path, PathBuf};

use serde::Serialize;

use hicorr_io::io2d::IO2D;
use hicorr_io::ply::{borrow_columns, PlyWriter};
use hicorr_io::variable::{Axis, OutputVariable, TableColumn};

use crate::run::Batch;

/// What an export wrote.
#[derive(Debug, Clone, Serialize)]
pub struct ExportReport {
    /// Every file written, in the order they were written.
    pub files: Vec<String>,
    /// POIs per file (the same for each, since they are the same lattice).
    pub points: usize,
}

/// Write a 3D batch's point clouds as PLY.
///
/// The 2D writer above puts `z = 0` in the file and says so, because a 2D
/// measurement has no third coordinate. Here every coordinate was measured: `x`,
/// `y` and `z` are the point's position in the calibration target's frame, and
/// `u`, `v`, `w` are its displacement in that same frame, both in millimetres.
/// That distinction is the whole reason the two exports are separate functions
/// rather than one with a flag -- a 3D cloud written by the 2D writer would be a
/// flat sheet of numbers that reads like a measurement.
pub fn stereo_cloud(
    batch: &crate::stereo::StereoBatch,
    path: &Path,
    frame: usize,
    all: bool,
) -> Result<ExportReport, String> {
    let picked: Vec<(usize, PathBuf)> = if all {
        batch
            .frames
            .iter()
            .map(|f| (f.target, per_frame(path, f.target)))
            .collect()
    } else {
        if !batch.frames.iter().any(|f| f.target == frame) {
            return Err(format!("第 {frame} 帧不在这次计算的范围里"));
        }
        vec![(frame, path.to_path_buf())]
    };

    let mut files = Vec::new();
    let mut points = 0;
    for (index, out) in picked {
        let Some(f) = batch.frames.iter().find(|f| f.target == index) else {
            continue;
        };
        // `points` is `[x, y, z, u, v, w, zncc, e1]`, and only the points that
        // were *reconstructed* are in it -- both cameras tracked and the pair
        // sat on its epipolar line. Tracking scores alone are not the test: a
        // point can score well in both views and still have no position.
        //
        // `e1` is not written: it is `NaN` for a run that had no strain stage,
        // and a PLY column of `NaN` is a file some readers refuse outright --
        // worse than a file without the column, which every reader handles.
        let column = |k: usize| -> Vec<f32> { f.points.iter().map(|p| p[k]).collect() };
        let columns: Vec<(String, Vec<f32>)> = vec![
            ("x".to_string(), column(0)),
            ("y".to_string(), column(1)),
            ("z".to_string(), column(2)),
            ("u".to_string(), column(3)),
            ("v".to_string(), column(4)),
            ("w".to_string(), column(5)),
            ("zncc".to_string(), column(6)),
        ];
        let mut writer = PlyWriter::new();
        writer.set_units("mm");
        writer.add_comment(format!("hicorr {}", env!("CARGO_PKG_VERSION")));
        writer.add_comment(format!("reference frame {}", batch.reference));
        writer.add_comment(format!("target frame {index}"));
        writer.add_comment("3D measurement in the calibration target's frame");
        writer.add_comment("x y z are the position; u v w the displacement; both in mm");
        writer.add_comment("points that were not reconstructed are absent");
        writer
            .save(&out, borrow_columns(&columns))
            .map_err(|e| format!("写 {} 失败：{e}", out.display()))?;
        points = f.points.len();
        files.push(out.display().to_string());
    }
    Ok(ExportReport { files, points })
}

/// The columns of the result table, in the order the table shows them.
///
/// `valid` is not a column: it is `zncc >= the plan's threshold`, and writing it
/// would put a copy of the threshold in every file. The dialog says which
/// column to filter on instead, and reads the threshold from the plan.
///
/// The strain columns appear only when the batch computed strain. A plan with
/// `strain: None` leaves the POI's strain at zero, and a column of zeroes
/// labelled `exx` is a measurement nobody made.
fn table_columns(with_strain: bool) -> Vec<TableColumn> {
    let mut columns = vec![
        TableColumn::Coordinate(Axis::X),
        TableColumn::Coordinate(Axis::Y),
        TableColumn::Variable(OutputVariable::U),
        TableColumn::Variable(OutputVariable::V),
        TableColumn::Variable(OutputVariable::Zncc),
        TableColumn::Variable(OutputVariable::IterationStep),
        TableColumn::Variable(OutputVariable::DeformationIncrement),
    ];
    if with_strain {
        columns.push(TableColumn::Variable(OutputVariable::Exx));
        columns.push(TableColumn::Variable(OutputVariable::Eyy));
        columns.push(TableColumn::Variable(OutputVariable::Exy));
    }
    columns
}

/// The table writer, configured the way a file meant for another program should
/// be.
///
/// No trailing delimiter: `IO2D`'s default writes `x,y,u,` and the empty last
/// field becomes a phantom column in every reader that does not special-case
/// it. The reference's own files have the trailing delimiter, but this is not
/// the reference's file -- it has seven columns where the CLI's has fifteen --
/// so there is no byte-for-byte compatibility to preserve, and a reader that
/// has to strip a comma is a reader that will get it wrong.
fn io2d() -> IO2D {
    let mut io = IO2D::new();
    io.set_trailing_delimiter(false);
    io
}

/// `dir/name.ext` -> `dir/name_0007.ext`.
///
/// The frame number goes before the extension so that a folder of exports sorts
/// the way the sequence does, and so that a `.csv` stays a `.csv` for whatever
/// opens it next.
fn per_frame(path: &Path, frame: usize) -> PathBuf {
    let stem = path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "export".to_string());
    match path.extension().map(|s| s.to_string_lossy().into_owned()) {
        Some(ext) => path.with_file_name(format!("{stem}_{frame:04}.{ext}")),
        None => path.with_file_name(format!("{stem}_{frame:04}")),
    }
}

/// The frames to write, and the path to write each to.
fn targets(
    batch: &Batch,
    path: &Path,
    frame: usize,
    all: bool,
) -> Result<Vec<(usize, PathBuf)>, String> {
    if !all {
        if batch.run(frame).is_none() {
            return Err(format!("第 {frame} 帧不在这次计算的范围里"));
        }
        return Ok(vec![(frame, path.to_path_buf())]);
    }
    Ok(batch
        .frames()
        .into_iter()
        .map(|f| (f, per_frame(path, f)))
        .collect())
}

/// D-020: the result table, as CSV.
pub fn table(batch: &Batch, path: &Path, frame: usize, all: bool) -> Result<ExportReport, String> {
    let io = io2d();
    let columns = table_columns(batch.has_strain);
    let mut files = Vec::new();
    let mut points = 0;

    for (index, out) in targets(batch, path, frame, all)? {
        let run = batch
            .run(index)
            .ok_or_else(|| format!("第 {index} 帧不在这次计算的范围里"))?;
        io.save_selected_table_2d(&out, run.pois(), &columns)
            .map_err(|e| format!("写 {} 失败：{e}", out.display()))?;
        points = run.pois().len();
        files.push(out.display().to_string());
    }

    Ok(ExportReport { files, points })
}

/// D-021: the colour map, as an image.
///
/// The bytes are the ones the viewport draws, holes included: a cell nobody
/// measured stays transparent rather than becoming a colour that is in the ramp
/// but not in the data. That is why this does not go through
/// `hicorr_io::image::save_map_as_image`, which writes RGB and would have to
/// invent a colour for the holes.
pub fn map(
    batch: &Batch,
    path: &Path,
    frame: usize,
    all: bool,
    variable: &str,
) -> Result<ExportReport, String> {
    let mut files = Vec::new();
    let mut points = 0;

    for (index, out) in targets(batch, path, frame, all)? {
        let run = batch
            .run(index)
            .ok_or_else(|| format!("第 {index} 帧不在这次计算的范围里"))?;
        let raster = run.map_rgba(variable)?;
        image::save_buffer(
            &out,
            &raster.rgba,
            raster.width as u32,
            raster.height as u32,
            image::ExtendedColorType::Rgba8,
        )
        .map_err(|e| format!("写 {} 失败：{e}", out.display()))?;
        points = raster.width * raster.height;
        files.push(out.display().to_string());
    }

    Ok(ExportReport { files, points })
}

/// D-022: the point cloud, as PLY.
///
/// `x y z u v zncc`, with `z` identically zero. PLY is a 3D format and its
/// writer refuses a cloud with no `z`; for a 2D measurement the honest value is
/// zero -- the out-of-plane coordinate was not measured, and a viewer that shows
/// a flat sheet at z = 0 is showing exactly what was measured. The comment in
/// the header says so, because a column of zeroes in a file that cannot carry
/// comments would be indistinguishable from a measured plane.
pub fn cloud(batch: &Batch, path: &Path, frame: usize, all: bool) -> Result<ExportReport, String> {
    let mut files = Vec::new();
    let mut points = 0;

    for (index, out) in targets(batch, path, frame, all)? {
        let run = batch
            .run(index)
            .ok_or_else(|| format!("第 {index} 帧不在这次计算的范围里"))?;
        let pois = run.pois();

        let columns: Vec<(String, Vec<f32>)> = vec![
            ("x".to_string(), pois.iter().map(|p| p.location.x).collect()),
            ("y".to_string(), pois.iter().map(|p| p.location.y).collect()),
            // Not measured, not zero-displacement: PLY's mandatory third axis.
            ("z".to_string(), vec![0.0; pois.len()]),
            (
                "u".to_string(),
                pois.iter().map(|p| p.deformation.u).collect(),
            ),
            (
                "v".to_string(),
                pois.iter().map(|p| p.deformation.v).collect(),
            ),
            (
                "zncc".to_string(),
                pois.iter().map(|p| p.result.zncc).collect(),
            ),
        ];

        let mut writer = PlyWriter::new();
        writer.set_units("px");
        writer.add_comment(format!("hicorr {}", env!("CARGO_PKG_VERSION")));
        writer.add_comment(format!("reference frame {}", batch.reference));
        writer.add_comment(format!("target frame {index}"));
        writer.add_comment("2D measurement: z is 0 because it was not measured");
        writer.add_comment("u and v are in px; zncc is the correlation quality");
        writer
            .save(&out, borrow_columns(&columns))
            .map_err(|e| format!("写 {} 失败：{e}", out.display()))?;

        points = pois.len();
        files.push(out.display().to_string());
    }

    Ok(ExportReport { files, points })
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::sync::Arc;

    use crate::run::{Grid, Run};
    use hicorr::Dic2DPlan;

    /// A scratch directory that does not survive the test.
    fn scratch(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("hicorr-app-export-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("a temp directory");
        dir
    }

    /// Two frames of the synthetic sequence, correlated.
    fn small_batch() -> (Batch, Grid) {
        let reference = Arc::new(hicorr_dic::testutil::speckle_seeded(320, 320, 23));
        let plan = Dic2DPlan::default();
        let grid = Grid::for_plan(&plan, (320, 320)).expect("a grid");
        let cells: Vec<usize> = (0..grid.nx * grid.ny).collect();

        let mut runs = Vec::new();
        for target in 0..2usize {
            let shifted = Arc::new(
                hicorr_dic::testutil::translate_subpixel(&reference, 0.4 * target as f32, 0.2)
                    .expect("a synthetic translation"),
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

    /// All three exports write files another program can open.
    ///
    /// This is the gate the dialog cannot give: the page can only prove it
    /// called a command, and a command that writes a truncated file looks like
    /// a success from there.
    #[test]
    fn the_three_exports_write_files_another_program_can_read() {
        let (batch, grid) = small_batch();
        let dir = scratch("three");

        let csv = dir.join("field.csv");
        let report = table(&batch, &csv, 1, false).expect("the table writes");
        assert_eq!(report.files.len(), 1);
        let text = std::fs::read_to_string(&csv).expect("the table is UTF-8");
        assert_eq!(
            text.lines().next().unwrap(),
            "x,y,u,v,ZNCC,iteration,convergence"
        );
        assert_eq!(text.lines().count(), 1 + report.points);

        let png = dir.join("map.png");
        let report = map(&batch, &png, 1, false, "u").expect("the map writes");
        let bytes = std::fs::read(&png).expect("the map is on disk");
        assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n", "not a PNG");
        let decoded = image::load_from_memory(&bytes).expect("a PNG").to_rgba8();
        assert_eq!(decoded.dimensions(), (grid.nx as u32, grid.ny as u32));
        assert_eq!(report.points, grid.nx * grid.ny);

        let ply = dir.join("points.ply");
        let report = cloud(&batch, &ply, 1, false).expect("the cloud writes");
        let bytes = std::fs::read(&ply).expect("the cloud is on disk");
        assert_eq!(&bytes[..3], b"ply", "not a PLY");
        // The header is ASCII whatever the body format is.
        let head = String::from_utf8_lossy(&bytes[..bytes.len().min(2048)]).into_owned();
        assert!(
            head.contains("element vertex"),
            "no vertex element in: {head}"
        );
        for property in ["x", "y", "z", "u", "v", "zncc"] {
            assert!(
                head.contains(&format!("property float {property}")),
                "the cloud has no `{property}` column"
            );
        }
        assert_eq!(report.points, batch.run(1).unwrap().pois().len());

        // All frames: one file each, named after the frame.
        let many = table(&batch, &dir.join("all.csv"), 0, true).expect("every frame writes");
        assert_eq!(many.files.len(), batch.frames().len());
        assert!(dir.join("all_0000.csv").is_file());
        assert!(dir.join("all_0001.csv").is_file());

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A frame the batch never computed is a refusal, not an empty file.
    #[test]
    fn a_frame_outside_the_batch_is_refused() {
        let (batch, _) = small_batch();
        let dir = scratch("missing");
        let error = table(&batch, &dir.join("x.csv"), 9, false).expect_err("frame 9 was not run");
        assert!(error.contains('9'), "got: {error}");
        assert!(!dir.join("x.csv").exists(), "a refused export wrote a file");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_frame_number_goes_before_the_extension() {
        assert_eq!(
            per_frame(Path::new("D:/out/field.csv"), 7),
            PathBuf::from("D:/out/field_0007.csv")
        );
        // A name with dots in it keeps them: only the last extension is split.
        assert_eq!(
            per_frame(Path::new("D:/out/run.2.field.ply"), 12),
            PathBuf::from("D:/out/run.2.field_0012.ply")
        );
        // No extension is not an error.
        assert_eq!(
            per_frame(Path::new("D:/out/field"), 3),
            PathBuf::from("D:/out/field_0003")
        );
    }

    /// The file must not end every row with a comma.
    ///
    /// `IO2D`'s default does, and the empty last field shows up as an extra
    /// column in pandas, Excel and anything else that splits on the delimiter.
    #[test]
    fn the_table_has_no_trailing_comma() {
        use hicorr_core::poi::Poi2D;

        let columns = table_columns(false);
        let text = io2d()
            .selected_table_2d_to_string(&[Poi2D::new(1.0, 2.0)], &columns)
            .expect("the columns are all 2D ones");
        let row = text.lines().nth(1).expect("a header and one row");
        assert!(!row.ends_with(','), "the row ends with a comma: {row:?}");
        assert_eq!(row.split(',').count(), columns.len());
    }

    /// The table has to carry the numbers the results table shows, or the file
    /// and the window disagree about what was measured.
    #[test]
    fn the_table_columns_are_the_ones_the_window_shows() {
        let names: Vec<&str> = table_columns(false).iter().map(|c| c.name()).collect();
        // `ZNCC` in capitals: the header comes from `OutputVariable::name`, and
        // the dialog tells the user to filter on that spelling.
        assert_eq!(
            names,
            vec!["x", "y", "u", "v", "ZNCC", "iteration", "convergence"]
        );
        // With strain, three more -- and only then.
        let names: Vec<&str> = table_columns(true).iter().map(|c| c.name()).collect();
        assert_eq!(
            names,
            vec![
                "x",
                "y",
                "u",
                "v",
                "ZNCC",
                "iteration",
                "convergence",
                "exx",
                "eyy",
                "exy"
            ]
        );
    }
}
