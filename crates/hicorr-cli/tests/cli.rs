//! End-to-end tests: these run the real binary, as a user would.
//!
//! Everything else in the workspace tests a library function.  This file is the
//! only place that proves the pieces are wired together -- that the argument
//! parser reaches the pipeline, that the pipeline's numbers reach the writer,
//! and that the files a user is told about actually appear.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

use hicorr_core::image::Image2D;
use hicorr_dic::testutil::{speckle_seeded, translate_subpixel};
use hicorr_io::image::save_image_2d;

static NEXT: AtomicUsize = AtomicUsize::new(0);

/// A scratch directory that deletes itself.
struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Self {
        let mut p = std::env::temp_dir();
        p.push(format!(
            "hicorr-cli-{}-{}-{tag}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&p).expect("could not create the scratch directory");
        Scratch(p)
    }

    fn join(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Run the binary with `args`, returning its output.
fn run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_hicorr"))
        .args(args)
        .output()
        .expect("could not launch the hicorr binary")
}

/// Run and require success, printing both streams on failure.
fn run_ok(args: &[&str]) -> String {
    let out = run(args);
    assert!(
        out.status.success(),
        "`hicorr {}` failed with {:?}\n--- stdout ---\n{}\n--- stderr ---\n{}",
        args.join(" "),
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

/// Write a speckle image and its translated twin, returning their paths.
fn write_pair(dir: &Scratch, w: usize, h: usize, u: f32, v: f32) -> (PathBuf, PathBuf) {
    let reference = speckle_seeded(w, h, 3);
    let target = translate_subpixel(&reference, u, v).unwrap();
    let ref_path = dir.join("ref.png");
    let tar_path = dir.join("tar.png");
    save_image_2d(&ref_path, &reference).unwrap();
    save_image_2d(&tar_path, &target).unwrap();
    (ref_path, tar_path)
}

/// `--contour` writes an SVG whose bands and iso-lines are actually there.
///
/// The map is a rendering, so the test asserts the two things a rendering can
/// get wrong without failing to produce a file: the number of bands (a ramp that
/// produces one band is a broken ramp) and the presence of iso-lines (a filled
/// map with no lines is a heat map, not a contour).
#[test]
fn the_contour_writes_bands_and_lines() {
    let dir = Scratch::new("contour");
    let (r, t) = write_pair(&dir, 160, 160, 1.4, -0.6);
    // A prefix, not a filename: the writer appends `_table.csv`, `_u.csv` and
    // `_u.svg` to it.
    let out = dir.join("out");
    run(&[
        "dic2d",
        "--reference",
        r.to_str().unwrap(),
        "--target",
        t.to_str().unwrap(),
        "--subset",
        "16",
        "--auto-grid",
        "8",
        "--strain",
        "40",
        "--contour",
        "u",
        "--contour-levels",
        "8",
        "--output",
        out.to_str().unwrap(),
    ]);
    let svg = read(&dir.join("out_u.svg"));
    assert!(svg.starts_with("<svg"), "not an SVG: {:.40}", svg);
    let bands = svg.matches("<rect x=").count();
    assert!(bands > 4, "only {bands} bands were drawn");
    let lines = svg.matches("<polyline").count();
    assert!(lines > 0, "no iso-lines were drawn");
    // A rigid translation has a nearly flat `u`, so what the map shows is the
    // field's noise -- which is the honest thing for a contour of a noisy field
    // to show, and the reason the assertion is "it drew something" rather than
    // "it drew one band".
    println!("{bands} bands, {lines} iso-lines");
}

fn read(path: &Path) -> String {
    std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("could not read {}: {e}", path.display()))
}

/// Number of data rows in a table written with a trailing delimiter.
fn data_rows(text: &str) -> usize {
    text.lines().filter(|l| !l.trim().is_empty()).count() - 1
}

/// The result-table columns, so a test cannot silently read the wrong one.
///
/// The layout is `x,y,u,v,u0,v0,ZNCC,iteration,convergence,feature,exx,eyy,
/// exy,subset_rx,subset_ry` -- note that the gradients and the strain block come
/// *after* the diagnostics, not right after the displacements.
mod col {
    pub const X: usize = 0;
    pub const Y: usize = 1;
    pub const U: usize = 2;
    pub const V: usize = 3;
    pub const ZNCC: usize = 6;
    pub const EXX: usize = 10;
    pub const EYY: usize = 11;
    pub const EXY: usize = 12;
}

/// Parse one result-table row into its float fields.
fn fields(line: &str) -> Vec<f32> {
    line.split(',')
        .filter(|s| !s.is_empty())
        .map(|s| {
            s.parse()
                .unwrap_or_else(|e| panic!("`{s}` in `{line}`: {e}"))
        })
        .collect()
}

/// The header the result table must carry.
const TABLE_HEADER: &str = "x,y,u,v,u0,v0,ZNCC,iteration,convergence,feature,exx,eyy,exy,\
                             subset_rx,subset_ry,";

// ---------------------------------------------------------------------------

#[test]
fn info_reports_the_build_and_the_vocabulary() {
    let stdout = run_ok(&["info"]);
    assert!(stdout.contains("hicorr "), "{stdout}");
    assert!(stdout.contains("simd:"), "{stdout}");
    assert!(stdout.contains("icgn1"), "{stdout}");
    assert!(stdout.contains("map variables"), "{stdout}");
    // Every map variable is listed, so a user can find the spelling.
    for name in ["u", "exx", "ZNCC", "convergence"] {
        assert!(stdout.contains(name), "missing {name} in:\n{stdout}");
    }
}

#[test]
fn a_full_2d_run_writes_a_table_and_maps() {
    let dir = Scratch::new("dic2d");
    let (r, t) = write_pair(&dir, 200, 200, 3.4, -2.6);
    let out = dir.join("run");

    let stdout = run_ok(&[
        "dic2d",
        "--reference",
        r.to_str().unwrap(),
        "--target",
        t.to_str().unwrap(),
        "--auto-grid",
        "10",
        "--subset",
        "20",
        "--strain",
        "30",
        "--map",
        "u",
        "--map",
        "exx",
        "--map-image",
        "-o",
        out.to_str().unwrap(),
    ]);

    // The stage sequence is reported.
    assert!(stdout.contains("fftcc"), "{stdout}");
    assert!(stdout.contains("icgn1"), "{stdout}");
    assert!(stdout.contains("strain"), "{stdout}");

    // Every file the run promised exists.
    for suffix in ["_table.csv", "_u.csv", "_exx.csv", "_u.png", "_exx.png"] {
        let mut p = out.clone().into_os_string();
        p.push(suffix);
        let p = PathBuf::from(p);
        assert!(p.exists(), "{} was not written", p.display());
    }

    // The table has one row per POI, and the header is the original implementation layout.
    let table = read(&PathBuf::from(format!("{}_table.csv", out.display())));
    assert_eq!(table.lines().next().unwrap(), TABLE_HEADER);

    // The maps are the size of the image.
    let map = read(&PathBuf::from(format!("{}_u.csv", out.display())));
    assert_eq!(map.lines().count(), 200);
    assert_eq!(
        map.lines()
            .next()
            .unwrap()
            .split(',')
            .filter(|s| !s.is_empty())
            .count(),
        200
    );
}

/// One row of the stage table: POI count, valid count, and the ZNCC triple.
///
/// A stage that has no ZNCC of its own (the strain fit) writes `-`, which comes
/// back as `None`.
type StageRow = (usize, usize, Option<f32>, Option<f32>, Option<f32>);

/// Parse the stage table row for `stage` out of the CLI's stdout.
fn stage_row(stdout: &str, stage: &str) -> Option<StageRow> {
    let line = stdout.lines().find(|l| l.trim_start().starts_with(stage))?;
    let f: Vec<&str> = line.split_whitespace().collect();
    assert_eq!(f[0], stage, "matched the wrong row: {line}");
    let num = |s: &str| -> Option<f32> {
        if s == "-" {
            None
        } else {
            Some(
                s.parse()
                    .unwrap_or_else(|_| panic!("`{s}` is not a number in: {line}")),
            )
        }
    };
    Some((
        f[1].parse().unwrap(),
        f[2].parse().unwrap(),
        num(f[3]),
        num(f[4]),
        num(f[5]),
    ))
}

/// The ZNCC column of the stage table must be a ZNCC.
///
/// FFT-CC correlates *circularly*, so its peak is diluted by the part of the
/// subset that wraps around and a good point can sit near 0.8; IC-GN reports a
/// true ZNSSD-derived ZNCC and lands at 0.999x. Both must be inside `[0, 1]`.
///
/// This is the regression guard for a normalisation bug that made the FFT-CC
/// row read 926 -- a number a `> 0` check cannot distinguish from a good one.
#[test]
fn the_stage_table_reports_zncc_values_inside_the_unit_interval() {
    let dir = Scratch::new("zncc-range");
    let (r, t) = write_pair(&dir, 200, 200, 3.4, -2.6);
    let out = dir.join("run");

    let stdout = run_ok(&[
        "dic2d",
        "--reference",
        r.to_str().unwrap(),
        "--target",
        t.to_str().unwrap(),
        "--auto-grid",
        "20",
        "--subset",
        "20",
        "--strain",
        "40",
        "-o",
        out.to_str().unwrap(),
    ]);

    let (pois, valid, mean, min, max) = stage_row(&stdout, "fftcc").expect("no fftcc row");
    assert_eq!(pois, valid);
    let (mean, min, max) = (mean.unwrap(), min.unwrap(), max.unwrap());
    for (name, z) in [("mean", mean), ("min", min), ("max", max)] {
        assert!(
            (0.0..=1.0).contains(&z),
            "fftcc {name} ZNCC is not a correlation coefficient: {z}\n{stdout}"
        );
    }
    // The circular wrap dilutes the peak, so this row must sit below the
    // refined one -- it is not a quality score.
    assert!(mean < 0.99, "fftcc mean ZNCC should be diluted, got {mean}");

    let (_, _, mean, min, _) = stage_row(&stdout, "icgn1").expect("no icgn1 row");
    let (mean, min) = (mean.unwrap(), min.unwrap());
    assert!(
        (0.99..=1.0).contains(&mean) && (0.99..=1.0).contains(&min),
        "the refined field should score near 1: mean {mean}, min {min}\n{stdout}"
    );

    // The strain fit has no ZNCC of its own.
    let (_, _, mean, _, _) = stage_row(&stdout, "strain").expect("no strain row");
    assert_eq!(mean, None, "the strain row must not invent a ZNCC");
}

/// The whole point of the pipeline: the answer must be the shift that was
/// applied, and the report must say the run was clean.
#[test]
fn the_recovered_displacement_is_the_applied_one() {
    let dir = Scratch::new("accuracy");
    let (u, v) = (3.4f32, -2.6f32);
    let (r, t) = write_pair(&dir, 200, 200, u, v);
    let out = dir.join("run");

    let stdout = run_ok(&[
        "dic2d",
        "--reference",
        r.to_str().unwrap(),
        "--target",
        t.to_str().unwrap(),
        "--auto-grid",
        "20",
        "--subset",
        "20",
        "-o",
        out.to_str().unwrap(),
    ]);
    assert!(stdout.contains("POIs valid"), "{stdout}");

    // x,y,u,v,... -- check every POI, not a sample.
    let table = read(&PathBuf::from(format!("{}_table.csv", out.display())));
    let mut checked = 0;
    for line in table.lines().skip(1) {
        let f = fields(line);
        assert!((f[col::U] - u).abs() < 0.02, "u = {}", f[col::U]);
        assert!((f[col::V] - v).abs() < 0.02, "v = {}", f[col::V]);
        // `--auto-grid` put every POI inside the margin, 42 px in for a
        // radius-20 subset.
        assert!(
            f[col::X] >= 42.0 && f[col::Y] >= 42.0,
            "POI at ({}, {}) is inside the margin",
            f[col::X],
            f[col::Y]
        );
        checked += 1;
    }
    // 200 px wide, margin 42, step 20 -> 6 columns, so 36 POIs.
    assert!(checked >= 30, "only {checked} POIs were checked");
}

/// A pure translation has zero strain, which is the case that a naive
/// "non-zero means fitted" test gets wrong.
#[test]
fn a_rigid_translation_reports_zero_strain_and_a_full_fit_count() {
    let dir = Scratch::new("strain");
    let (r, t) = write_pair(&dir, 200, 200, 2.0, 1.0);
    let out = dir.join("run");

    let stdout = run_ok(&[
        "dic2d",
        "--reference",
        r.to_str().unwrap(),
        "--target",
        t.to_str().unwrap(),
        "--auto-grid",
        "10",
        "--subset",
        "20",
        "--strain",
        "30",
        "-o",
        out.to_str().unwrap(),
    ]);

    // The strain stage reports the fit count, not a strain-based guess.
    let strain_line = stdout
        .lines()
        .find(|l| l.trim_start().starts_with("strain"))
        .unwrap_or_else(|| panic!("no strain stage in:\n{stdout}"));
    let valid: usize = strain_line
        .split_whitespace()
        .nth(2)
        .unwrap()
        .parse()
        .unwrap();
    let pois: usize = strain_line
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    assert!(valid > 0, "no strain fits: {strain_line}");
    assert_eq!(valid, pois, "every POI should fit: {strain_line}");

    // And the strain values themselves are ~0, which is the physical answer.
    let table = read(&PathBuf::from(format!("{}_table.csv", out.display())));
    for line in table.lines().skip(1) {
        let f = fields(line);
        assert!(f[col::EXX].abs() < 5e-3, "exx = {}", f[col::EXX]);
        assert!(f[col::EYY].abs() < 5e-3, "eyy = {}", f[col::EYY]);
        assert!(f[col::EXY].abs() < 5e-3, "exy = {}", f[col::EXY]);
    }
}

#[test]
fn every_refinement_agrees_on_a_translation() {
    let dir = Scratch::new("refinements");
    let (u, v) = (2.5f32, 1.5f32);
    let (r, t) = write_pair(&dir, 160, 160, u, v);

    for scheme in ["icgn1", "icgn2", "iclm1", "iclm2", "nr1"] {
        let out = dir.join(scheme);
        run_ok(&[
            "dic2d",
            "--reference",
            r.to_str().unwrap(),
            "--target",
            t.to_str().unwrap(),
            "--auto-grid",
            "20",
            "--subset",
            "20",
            "--refine",
            scheme,
            "-o",
            out.to_str().unwrap(),
        ]);
        let table = read(&PathBuf::from(format!("{}_table.csv", out.display())));
        for line in table.lines().skip(1) {
            let f = fields(line);
            assert!(
                (f[col::U] - u).abs() < 0.02 && (f[col::V] - v).abs() < 0.02,
                "{scheme}: u = {}, v = {}",
                f[col::U],
                f[col::V]
            );
        }
    }
}

/// `--refine none` must leave an integer-pixel answer: that is the one case
/// where the result is deliberately not sub-pixel accurate.
#[test]
fn no_refinement_leaves_the_integer_guess() {
    let dir = Scratch::new("norefine");
    let (u, v) = (3.4f32, -2.6f32);
    let (r, t) = write_pair(&dir, 160, 160, u, v);
    let out = dir.join("run");
    run_ok(&[
        "dic2d",
        "--reference",
        r.to_str().unwrap(),
        "--target",
        t.to_str().unwrap(),
        "--auto-grid",
        "20",
        "--subset",
        "20",
        "--refine",
        "none",
        "-o",
        out.to_str().unwrap(),
    ]);
    let table = read(&PathBuf::from(format!("{}_table.csv", out.display())));
    for line in table.lines().skip(1) {
        let f = fields(line);
        // Which integer the peak lands on is a property of the speckle pattern,
        // not of the pipeline, so assert the invariant rather than the value.
        assert_eq!(
            f[col::U],
            f[col::U].trunc(),
            "u = {} is not an integer",
            f[col::U]
        );
        assert_eq!(
            f[col::V],
            f[col::V].trunc(),
            "v = {} is not an integer",
            f[col::V]
        );
        assert!(
            (f[col::U] - u).abs() <= 1.0,
            "u = {} is more than a pixel off",
            f[col::U]
        );
        assert!(
            (f[col::V] - v).abs() <= 1.0,
            "v = {} is more than a pixel off",
            f[col::V]
        );
    }
}

/// A POI file has to survive the round trip through the CLI.
#[test]
fn points_can_come_from_a_file() {
    let dir = Scratch::new("poifile");
    let (r, t) = write_pair(&dir, 200, 200, 2.4, -1.7);
    let poi = dir.join("poi.csv");
    std::fs::write(&poi, "x,y\n60.0,60.0\n100.0,100.0\n140.0,140.0\n").unwrap();

    let out = dir.join("run");
    let stdout = run_ok(&[
        "dic2d",
        "--reference",
        r.to_str().unwrap(),
        "--target",
        t.to_str().unwrap(),
        "--poi",
        poi.to_str().unwrap(),
        "--subset",
        "20",
        "-o",
        out.to_str().unwrap(),
    ]);
    assert!(stdout.contains("loaded 3 points"), "{stdout}");

    let table = read(&PathBuf::from(format!("{}_table.csv", out.display())));
    assert_eq!(data_rows(&table), 3);
    for line in table.lines().skip(1) {
        let f = fields(line);
        assert!((f[col::U] - 2.4).abs() < 0.02, "u = {}", f[col::U]);
    }
}

/// `--auto-grid` must not produce a single out-of-bounds POI. This is the
/// regression guard for the margin rule the library documents.
#[test]
fn auto_grid_never_produces_an_out_of_bounds_poi() {
    let dir = Scratch::new("margin");
    let (r, t) = write_pair(&dir, 160, 120, 3.0, 2.0);
    let out = dir.join("run");

    let stdout = run_ok(&[
        "dic2d",
        "--reference",
        r.to_str().unwrap(),
        "--target",
        t.to_str().unwrap(),
        "--auto-grid",
        "8",
        "--subset",
        "20",
        "--refine",
        "icgn1",
        "-o",
        out.to_str().unwrap(),
    ]);
    assert!(
        !stdout.contains("rejected"),
        "auto-grid produced out-of-bounds POIs:\n{stdout}"
    );

    // And nothing came back as a sentinel. The shift is a whole number of
    // pixels and the pair is otherwise identical, so after refinement the
    // column should sit at the top of its range -- a band, not a `> 0` check,
    // because a ZNCC is only meaningful bounded on both sides.
    let table = read(&PathBuf::from(format!("{}_table.csv", out.display())));
    for line in table.lines().skip(1) {
        let f = fields(line);
        assert!(
            (0.99..=1.0).contains(&f[col::ZNCC]),
            "ZNCC {} out of range in {line}",
            f[col::ZNCC]
        );
    }
}

#[test]
fn an_explicit_grid_that_hugs_the_edge_is_reported() {
    let dir = Scratch::new("hug");
    let (r, t) = write_pair(&dir, 160, 160, 1.0, 1.0);
    let out = dir.join("run");

    // One POI in the middle, one two pixels from the corner: FFT-CC refuses
    // the second, and the report must say so rather than staying quiet.
    let poi = dir.join("poi.csv");
    std::fs::write(&poi, "x,y\n80.0,80.0\n2.0,2.0\n").unwrap();

    let output = run(&[
        "dic2d",
        "--reference",
        r.to_str().unwrap(),
        "--target",
        t.to_str().unwrap(),
        "--poi",
        poi.to_str().unwrap(),
        "--subset",
        "20",
        "--refine",
        "none",
        "-o",
        out.to_str().unwrap(),
    ]);
    assert!(output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("rejected 1 of 2"), "stderr was:\n{stderr}");
    assert!(stderr.contains("edge"), "stderr was:\n{stderr}");
}

// ---------------------------------------------------------------------------
// Failure paths
// ---------------------------------------------------------------------------

/// Every failure must be a non-zero exit and a message on stderr, never a
/// panic.
#[test]
fn bad_input_fails_cleanly() {
    let dir = Scratch::new("bad");
    let (r, t) = write_pair(&dir, 64, 64, 1.0, 1.0);
    let out = dir.join("run");
    let base = [
        "dic2d",
        "--reference",
        r.to_str().unwrap(),
        "--target",
        t.to_str().unwrap(),
        "-o",
        out.to_str().unwrap(),
    ];

    let cases: Vec<(&str, Vec<&str>)> = vec![
        ("a missing POI file", vec!["--poi", "no-such-poi.csv"]),
        (
            "a zero subset radius",
            vec!["--auto-grid", "8", "--subset", "0"],
        ),
        (
            "a negative subset radius",
            vec!["--auto-grid", "8", "--subset=-4"],
        ),
        (
            "an unknown map variable",
            vec!["--auto-grid", "8", "--map", "nope"],
        ),
        (
            "a zero iteration cap",
            vec!["--auto-grid", "8", "--max-iterations", "0"],
        ),
        (
            "a non-positive convergence",
            vec!["--auto-grid", "8", "--convergence", "0"],
        ),
        (
            "a zero strain radius",
            vec!["--auto-grid", "8", "--strain", "0"],
        ),
        (
            "a subset too big for the image",
            vec!["--auto-grid", "8", "--subset", "200"],
        ),
    ];

    for (what, extra) in cases {
        let mut args: Vec<&str> = base.to_vec();
        args.extend(extra.iter());
        let output = run(&args);
        assert!(
            !output.status.success(),
            "{what}: expected a non-zero exit, got {:?}",
            output.status.code()
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(!stderr.is_empty(), "{what}: nothing on stderr");
        assert!(
            stderr.starts_with("hicorr: "),
            "{what}: stderr should name the program, was:\n{stderr}"
        );
        assert!(
            !stderr.contains("panicked"),
            "{what}: the CLI panicked:\n{stderr}"
        );
    }

    // A reference image that does not exist is the same story, but it has to
    // replace the good path rather than be added alongside it.
    let args = [
        "dic2d",
        "--reference",
        "no-such-file.png",
        "--target",
        t.to_str().unwrap(),
        "-o",
        out.to_str().unwrap(),
        "--auto-grid",
        "8",
    ];
    let output = run(&args);
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.starts_with("hicorr: "), "{stderr}");
    assert!(stderr.contains("no-such-file.png"), "{stderr}");
}

#[test]
fn missing_required_arguments_are_rejected_by_the_parser() {
    // No POI source.
    let output = run(&["dic2d", "--reference", "r", "--target", "t", "-o", "o"]);
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("required"), "{stderr}");

    // Two POI sources.
    let output = run(&[
        "dic2d",
        "--reference",
        "r",
        "--target",
        "t",
        "-o",
        "o",
        "--grid",
        "1,2,1,1,2,1",
        "--auto-grid",
        "8",
    ]);
    assert!(!output.status.success());

    // No subcommand at all prints help and fails. clap writes that help to
    // stderr for a missing subcommand (unlike an explicit `--help`), so check
    // both streams rather than assuming.
    let output = run(&[]);
    assert!(!output.status.success());
    let both = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(both.contains("Usage"), "{both}");
    assert!(both.contains("dic2d"), "{both}");
}

#[test]
fn help_and_version_succeed() {
    let out = run_ok(&["--help"]);
    assert!(
        out.contains("dic2d") && out.contains("dvc3d") && out.contains("info"),
        "{out}"
    );

    let out = run_ok(&["dic2d", "--help"]);
    assert!(out.contains("--auto-grid"), "{out}");
    assert!(out.contains("--strain"), "{out}");

    let out = run_ok(&["--version"]);
    assert!(out.contains(env!("CARGO_PKG_VERSION")), "{out}");
}

#[test]
fn threads_can_be_pinned_and_the_result_is_unchanged() {
    let dir = Scratch::new("threads");
    let (r, t) = write_pair(&dir, 160, 160, 2.4, -1.7);

    let mut tables = Vec::new();
    for (n, tag) in [(1usize, "t1"), (4, "t4")] {
        let out = dir.join(tag);
        run_ok(&[
            "--threads",
            &n.to_string(),
            "dic2d",
            "--reference",
            r.to_str().unwrap(),
            "--target",
            t.to_str().unwrap(),
            "--auto-grid",
            "20",
            "--subset",
            "20",
            "-o",
            out.to_str().unwrap(),
        ]);
        tables.push(read(&PathBuf::from(format!("{}_table.csv", out.display()))));
    }
    // Parallelism must not change the answer -- not even in the last digit.
    assert_eq!(tables[0], tables[1]);
}

#[test]
fn output_options_change_the_bytes_they_should() {
    let dir = Scratch::new("format");
    let (r, t) = write_pair(&dir, 160, 160, 2.0, 1.0);

    // A tab delimiter, three decimals, no trailing delimiter.
    let out = dir.join("tab");
    run_ok(&[
        "dic2d",
        "--reference",
        r.to_str().unwrap(),
        "--target",
        t.to_str().unwrap(),
        "--auto-grid",
        "20",
        "--subset",
        "20",
        "--delimiter",
        "\t",
        "--precision",
        "3",
        "--no-trailing-delimiter",
        "-o",
        out.to_str().unwrap(),
    ]);
    let table = read(&PathBuf::from(format!("{}_table.csv", out.display())));
    let first = table.lines().nth(1).unwrap();
    assert!(first.contains('\t'), "{first}");
    assert!(
        !first.ends_with('\t'),
        "trailing delimiter was not disabled: {first}"
    );
    // The first POI sits at the margin, 42 px in, with three decimals.
    assert!(first.starts_with("42.000\t"), "{first}");
    assert!(
        !first.contains("42.0000"),
        "precision was not reduced: {first}"
    );

    // `--shortest` writes the shortest decimal that reads back exactly, which
    // for a whole number is much shorter than eight decimals.
    let out = dir.join("short");
    run_ok(&[
        "dic2d",
        "--reference",
        r.to_str().unwrap(),
        "--target",
        t.to_str().unwrap(),
        "--auto-grid",
        "20",
        "--subset",
        "20",
        "--shortest",
        "-o",
        out.to_str().unwrap(),
    ]);
    let shortest = read(&PathBuf::from(format!("{}_table.csv", out.display())));
    let first = shortest.lines().nth(1).unwrap();
    assert!(
        first.starts_with("42,42,"),
        "expected `42,42,`, got {first}"
    );

    // Parse every field back and require a bit-exact f32.
    for line in shortest.lines().skip(1) {
        for field in line.split(',').filter(|s| !s.is_empty()) {
            let v: f32 = field.parse().unwrap();
            assert_eq!(v.to_string(), field, "{field} did not round-trip");
        }
    }
}

#[test]
fn a_dvc_run_reports_its_stages() {
    let dir = Scratch::new("dvc");
    let reference = hicorr_dic::testutil::speckle_3d(48, 48, 48);
    let target = hicorr_dic::testutil::translate_subpixel_3d(&reference, 1.0, -1.0, 1.0).unwrap();
    let ref_dir = dir.join("ref");
    let tar_dir = dir.join("tar");
    std::fs::create_dir_all(&ref_dir).unwrap();
    std::fs::create_dir_all(&tar_dir).unwrap();
    for z in 0..48 {
        let name = format!("{z:03}.png");
        let slice = Image2D::from_vec(48, 48, reference.slice(z).to_vec()).unwrap();
        save_image_2d(ref_dir.join(&name), &slice).unwrap();
        let slice = Image2D::from_vec(48, 48, target.slice(z).to_vec()).unwrap();
        save_image_2d(tar_dir.join(&name), &slice).unwrap();
    }

    let out = dir.join("run");
    let stdout = run_ok(&[
        "dvc3d",
        "--reference",
        ref_dir.to_str().unwrap(),
        "--target",
        tar_dir.to_str().unwrap(),
        "--grid",
        "20,28,8,20,28,8,20,28,8",
        "--subset",
        "14",
        "--map",
        "w",
        "-o",
        out.to_str().unwrap(),
    ]);
    assert!(stdout.contains("fftcc"), "{stdout}");
    assert!(stdout.contains("icgn3d1"), "{stdout}");

    let table = read(&PathBuf::from(format!("{}_table.csv", out.display())));
    assert_eq!(data_rows(&table), 8);
    // The volume map is written slice by slice.
    let map = read(&PathBuf::from(format!("{}_w.csv", out.display())));
    assert!(
        map.contains("\n\n"),
        "slices should be blank-line separated"
    );
}
