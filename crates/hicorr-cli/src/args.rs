//! The command line grammar.
//!
//! Kept separate from [`crate::commands`] on purpose: this module decides what
//! a user may *say*, and the other decides what that means.  Every type here
//! that shadows a library enum does so deliberately -- `clap` should not become
//! a dependency of `hicorr-dic` just so that `--refine` can be parsed.

use std::path::PathBuf;

use clap::{Args, Parser, Subcommand, ValueEnum};
use hicorr::pipeline::{InitialGuess, Interpolant, Refinement, StrainConfig};
use hicorr_dic::strain::{StrainApproximation, StrainDescription};

/// Top level.
#[derive(Debug, Parser)]
#[command(
    name = "hicorr",
    version,
    about = "High-performance 2D / volumetric digital image correlation",
    long_about = "High-performance 2D / volumetric digital image correlation.\n\n\
                  A Rust implementation of the original implementation: it matches a subset around every \
                  point of interest between a reference and a deformed image (or volume), \
                  refines the match to sub-pixel accuracy, and optionally derives strain \
                  from the resulting displacement field.",
    propagate_version = true,
    arg_required_else_help = true
)]
pub struct Cli {
    /// Suppress the per-stage progress lines.
    #[arg(long, global = true)]
    pub quiet: bool,

    /// Number of worker threads. Defaults to every logical core.
    #[arg(long, global = true, value_name = "N")]
    pub threads: Option<usize>,

    #[command(subcommand)]
    pub command: Command,
}

/// What to do.
#[derive(Debug, Subcommand)]
pub enum Command {
    /// Correlate two images (2D DIC).
    Dic2d(Box<Dic2dArgs>),
    /// Correlate two volumes (volumetric DVC).
    Dvc3d(Box<Dvc3dArgs>),
    /// Print build, CPU and threading information.
    Info,
    /// Print the default correlation plan as JSON.
    ///
    /// A template for `dic2d --plan`: edit the file and replay it. The plan is
    /// the library's own `Dic2DPlan`, so the file is exactly what the solver
    /// reads -- there is no second schema to drift out of step with it.
    Plan,
}

// ---------------------------------------------------------------------------
// Shared option groups
// ---------------------------------------------------------------------------

/// Where the points of interest come from. Exactly one source is required.
#[derive(Debug, Args)]
#[group(required = true, multiple = false)]
pub struct PoiSource2D {
    /// Read points of interest from a CSV list of `x,y` pairs.
    #[arg(long, value_name = "FILE")]
    pub poi: Option<PathBuf>,

    /// Regular grid, given as `x0,x1,step_x,y0,y1,step_y` (inclusive bounds).
    ///
    /// The count is checked by [`PoiSource2D::grid`] rather than by clap:
    /// `num_args` and `value_delimiter` do not compose, so a fixed `num_args`
    /// would demand six separate tokens instead of one comma-separated list.
    #[arg(long, value_name = "X0,X1,SX,Y0,Y1,SY", value_delimiter = ',')]
    pub grid: Option<Vec<f32>>,

    /// Like `--grid`, but the bounds are derived from the image size and the
    /// edge margin the configured subset radius requires, so no POI can come
    /// back out of bounds. Takes the grid step in pixels.
    #[arg(long, value_name = "STEP")]
    pub auto_grid: Option<f32>,
}

impl PoiSource2D {
    /// The `--grid` value as a fixed-size array.
    ///
    /// Errors when the count is wrong, naming the expected layout.
    pub fn grid(&self) -> Result<[f32; 6], String> {
        let values: &[f32] = self.grid.as_deref().unwrap_or(&[]);
        values.try_into().map_err(|_| {
            format!(
                "--grid takes 6 comma-separated numbers (x0,x1,step_x,y0,y1,step_y), got {}",
                values.len()
            )
        })
    }
}

/// Where the points of interest come from, volumetrically.
#[derive(Debug, Args)]
#[group(required = true, multiple = false)]
pub struct PoiSource3D {
    /// Read points of interest from a CSV list of `x,y,z` triples.
    #[arg(long, value_name = "FILE")]
    pub poi: Option<PathBuf>,

    /// Regular grid, given as `x0,x1,sx,y0,y1,sy,z0,z1,sz`.
    #[arg(long, value_name = "X0,X1,SX,Y0,Y1,SY,Z0,Z1,SZ", value_delimiter = ',')]
    pub grid: Option<Vec<f32>>,

    /// Like `--grid`, but bounded by the volume size and the edge margin.
    /// Takes the grid step in voxels.
    #[arg(long, value_name = "STEP")]
    pub auto_grid: Option<f32>,
}

impl PoiSource3D {
    /// The `--grid` value as a fixed-size array.
    ///
    /// Errors when the count is wrong, naming the expected layout.
    pub fn grid(&self) -> Result<[f32; 9], String> {
        let values: &[f32] = self.grid.as_deref().unwrap_or(&[]);
        values.try_into().map_err(|_| {
            format!(
                "--grid takes 9 comma-separated numbers \
                 (x0,x1,sx,y0,y1,sy,z0,z1,sz), got {}",
                values.len()
            )
        })
    }
}

/// How the results are written.
#[derive(Debug, Args)]
pub struct OutputArgs {
    /// Output prefix. Writes `<PREFIX>_table.csv`, plus one `<PREFIX>_<VAR>.csv`
    /// per `--map`.
    #[arg(short, long, value_name = "PREFIX")]
    pub output: PathBuf,

    /// A map variable to write; repeatable. Run `hicorr info` for
    /// the accepted names.
    #[arg(long, value_name = "VAR")]
    pub map: Vec<String>,

    /// Also render each `--map` as a colour image next to its CSV.
    #[arg(long, requires = "map")]
    pub map_image: bool,

    /// Field delimiter for every file written.
    #[arg(long, value_name = "CHAR", default_value = ",")]
    pub delimiter: String,

    /// Decimal places, for tables and maps alike.
    #[arg(long, value_name = "N", default_value_t = 8)]
    pub precision: usize,

    /// Write the shortest decimal that reads back exactly, instead of a fixed
    /// number of decimals. Usually shorter, and lossless.
    #[arg(long)]
    pub shortest: bool,

    /// Omit the delimiter after the last column of each row. the original implementation emits it,
    /// so leaving this off keeps the output diff-clean against the reference.
    #[arg(long)]
    pub no_trailing_delimiter: bool,
}

// ---------------------------------------------------------------------------
// 2D
// ---------------------------------------------------------------------------

/// Correlate two images.
#[derive(Debug, Args)]
pub struct Dic2dArgs {
    /// Reference (undeformed) image.
    #[arg(long, value_name = "FILE")]
    pub reference: PathBuf,

    /// Target (deformed) image.
    #[arg(long, value_name = "FILE")]
    pub target: PathBuf,

    #[command(flatten)]
    pub pois: PoiSource2D,

    /// Subset radius in pixels, as `RX` or `RX,RY`.
    ///
    /// Deliberately *without* `allow_hyphen_values`: on a multi-value argument
    /// it makes clap swallow the next flag, so `--subset 16 --auto-grid 8` would
    /// read `--auto-grid` as a second radius. A negative radius is not worth
    /// that, and `--subset=-4` still reaches the validator.
    #[arg(
        long,
        value_name = "RX[,RY]",
        num_args = 1..=2,
        value_delimiter = ',',
        default_values_t = [20i32]
    )]
    pub subset: Vec<i32>,

    /// How to produce the integer-pixel initial guess.
    #[arg(long, value_enum, default_value_t = GuessArg::Fftcc)]
    pub guess: GuessArg,

    /// Solve a global finite-element field of this element size, in pixels,
    /// instead of one subset per POI.
    ///
    /// The element size is the analogue of the virtual strain gauge: a strain
    /// value is an average over one element, and two values closer together than
    /// this are not independent. `--subset`, `--refine` and `--interpolant` do
    /// not apply to this mode; `--strain` does not either, because the strain is
    /// the field's own derivative.
    ///
    /// Costs one FFT-CC guess pass, which is what makes a displacement larger
    /// than a pixel reachable at all.
    #[arg(long, value_name = "PX")]
    pub global: Option<f32>,

    /// Read the whole correlation plan from a JSON file.
    ///
    /// Overrides every plan flag on the command line. The file is the
    /// `Dic2DPlan` that `--print-plan` writes, so a script can capture a working
    /// configuration once and replay it -- and a bug report can carry the plan
    /// that produced it.
    #[arg(long, value_name = "FILE")]
    pub plan: Option<PathBuf>,

    /// Write a contour map (SVG) of this variable, in addition to the CSVs.
    ///
    /// The raster's resolution is the POI spacing, so a contour cannot show
    /// detail the measurement does not have. Levels are chosen with
    /// `--contour-levels`.
    #[arg(long, value_name = "VAR")]
    pub contour: Option<String>,

    /// Bands in the contour map.
    #[arg(long, value_name = "N", default_value_t = 12)]
    pub contour_levels: usize,

    /// Write a self-contained HTML report to this file.
    ///
    /// The report carries the parameters, the stage table, the strain
    /// uncertainty and -- when `--contour` is given -- the contour map inline, so
    /// it is one file with no external references. HTML rather than PDF or DOCX
    /// because both of those are formats with a writer to maintain and this one
    /// has none: every browser prints it to PDF, and Word opens it.
    #[arg(long, value_name = "FILE")]
    pub report: Option<PathBuf>,

    /// Weight of the global solve's gradient penalty.
    ///
    /// Only meaningful with `--global`. Zero -- the default -- makes the answer
    /// the images' answer; a positive value smooths the field, which is worth
    /// doing for a mesh with holes or with nodes the images do not see.
    #[arg(long, value_name = "LAMBDA", default_value_t = 0.0)]
    pub global_smoothing: f32,

    /// Sub-pixel refinement scheme.
    #[arg(long, value_enum, default_value_t = RefineArg::Icgn1)]
    pub refine: RefineArg,

    /// Interpolant the refinement resamples the target image with.
    #[arg(long, value_enum, default_value_t = InterpolantArg::Bspline)]
    pub interpolant: InterpolantArg,

    /// Reject displacements that disagree with their neighbourhood.
    ///
    /// The value is the threshold in robust standard deviations; `0` (the
    /// default) turns the stage off. Four is the usual choice. It is off by
    /// default because a rejected point is written with a negative ZNCC
    /// sentinel, and a script that reads the table expects a row's score to be
    /// its correlation score unless the correlation failed.
    #[arg(long, value_name = "SIGMA", default_value_t = 0.0)]
    pub outliers: f32,

    /// How the subset's pixels are weighted.
    ///
    /// `rect` is the whole bounding box; `circle` drops the corners, which is
    /// where a first-order shape function fits worst and where a subset that
    /// straddles an ROI boundary picks up pixels from outside the specimen.
    /// `circle` and `gaussian` need `--refine icgn1`.
    #[arg(long, value_enum, default_value_t = ShapeArg::Rect)]
    pub shape: ShapeArg,

    /// Run both correlation stages on a CUDA device.
    ///
    /// Needs a build with the `gpu` feature. Without it this is an error rather
    /// than a quiet fall back to the CPU, because a caller who asked for the
    /// device and got a CPU result would read the timing as a device timing.
    #[arg(long)]
    pub gpu: bool,

    /// Convergence criterion on the norm of the deformation increment.
    #[arg(long, value_name = "F", default_value_t = 1e-4)]
    pub convergence: f32,

    /// Iteration cap per point of interest.
    #[arg(long, value_name = "N", default_value_t = 30)]
    pub max_iterations: usize,

    /// ZNCC at or above which a point counts as valid in the report. This only
    /// affects the report; no point is dropped.
    #[arg(long, value_name = "F", default_value_t = 0.9)]
    pub zncc: f32,

    /// Also estimate strain, fitting a plane over a neighbourhood of this
    /// radius in pixels.
    #[arg(long, value_name = "R")]
    pub strain: Option<f32>,

    /// Minimum number of neighbours a strain fit needs.
    #[arg(long, value_name = "N", default_value_t = 5)]
    pub strain_neighbors: usize,

    /// Strain measure.
    #[arg(long, value_enum, default_value_t = StrainDescArg::Lagrangian)]
    pub strain_description: StrainDescArg,

    /// Strain approximation.
    #[arg(long, value_enum, default_value_t = StrainApproxArg::Cauchy)]
    pub strain_approximation: StrainApproxArg,

    /// How the strain is obtained.
    ///
    /// `local-fit` averages a plane over a neighbourhood of radius
    /// `--strain`, so its spatial resolution is that neighbourhood's diameter.
    /// `shape-gradient` reads the gradient the correlation solved for, which
    /// resolves finer and is noisier.
    #[arg(long, value_enum, default_value_t = StrainModeArg::LocalFit)]
    pub strain_mode: StrainModeArg,

    /// Keypoint files for `--guess feature`, as `REF,TAR` (two CSV point
    /// lists). Required by, and only used by, `--guess feature`.
    #[arg(long, value_name = "REF,TAR", num_args = 2, value_delimiter = ',')]
    pub keypoints: Option<Vec<PathBuf>>,

    #[command(flatten)]
    pub output: OutputArgs,
}

// ---------------------------------------------------------------------------
// 3D
// ---------------------------------------------------------------------------

/// Correlate two volumes.
#[derive(Debug, Args)]
pub struct Dvc3dArgs {
    /// Reference volume: a directory of slices, a multi-page TIFF, or a raw
    /// little-endian `.bin` of `f32`.
    #[arg(long, value_name = "PATH")]
    pub reference: PathBuf,

    /// Target volume, same formats as `--reference`.
    #[arg(long, value_name = "PATH")]
    pub target: PathBuf,

    #[command(flatten)]
    pub pois: PoiSource3D,

    /// Subset radius in voxels, as `R` or `RX,RY,RZ`.
    #[arg(
        long,
        value_name = "R[X,Y,Z]",
        num_args = 1..=3,
        value_delimiter = ',',
        default_values_t = [20i32]
    )]
    pub subset: Vec<i32>,

    /// Convergence criterion on the norm of the deformation increment.
    #[arg(long, value_name = "F", default_value_t = 1e-4)]
    pub convergence: f32,

    /// Iteration cap per point of interest.
    #[arg(long, value_name = "N", default_value_t = 30)]
    pub max_iterations: usize,

    /// ZNCC at or above which a point counts as valid in the report.
    #[arg(long, value_name = "F", default_value_t = 0.9)]
    pub zncc: f32,

    /// Also estimate strain, over a neighbourhood of this radius in voxels.
    #[arg(long, value_name = "R")]
    pub strain: Option<f32>,

    /// Minimum number of neighbours a strain fit needs.
    #[arg(long, value_name = "N", default_value_t = 5)]
    pub strain_neighbors: usize,

    /// Strain measure.
    #[arg(long, value_enum, default_value_t = StrainDescArg::Lagrangian)]
    pub strain_description: StrainDescArg,

    /// Strain approximation.
    #[arg(long, value_enum, default_value_t = StrainApproxArg::Cauchy)]
    pub strain_approximation: StrainApproxArg,

    /// How the strain is obtained.
    ///
    /// `local-fit` averages a plane over a neighbourhood of radius
    /// `--strain`, so its spatial resolution is that neighbourhood's diameter.
    /// `shape-gradient` reads the gradient the correlation solved for, which
    /// resolves finer and is noisier.
    #[arg(long, value_enum, default_value_t = StrainModeArg::LocalFit)]
    pub strain_mode: StrainModeArg,

    #[command(flatten)]
    pub output: OutputArgs,
}

// ---------------------------------------------------------------------------
// Enum bridges
// ---------------------------------------------------------------------------

/// `--refine`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum RefineArg {
    /// Inverse-compositional Gauss-Newton, first-order shape function.
    Icgn1,
    /// IC-GN with a second-order shape function.
    Icgn2,
    /// Inverse-compositional Levenberg-Marquardt, first-order.
    Iclm1,
    /// IC-LM with a second-order shape function.
    Iclm2,
    /// Forward-additive Newton-Raphson (legacy; slower for the same answer).
    Nr1,
    /// No refinement: keep the integer-pixel guess.
    None,
}

impl From<RefineArg> for Refinement {
    fn from(v: RefineArg) -> Self {
        match v {
            RefineArg::Icgn1 => Refinement::Icgn1,
            RefineArg::Icgn2 => Refinement::Icgn2,
            RefineArg::Iclm1 => Refinement::Iclm1,
            RefineArg::Iclm2 => Refinement::Iclm2,
            RefineArg::Nr1 => Refinement::Nr1,
            RefineArg::None => Refinement::None,
        }
    }
}

/// `--interpolant`.
///
/// The default is the exact one. The other exists to reproduce published
/// The original implementation numbers, where the interpolant's difference is the whole of the
/// disagreement -- see `hicorr_core::interp::bspline`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum InterpolantArg {
    /// Exact truncated-IIR cubic B-spline control net (4 bytes per pixel).
    Bspline,
    /// The original implementation's local 4x4 bicubic B-spline approximation (64 bytes per pixel).
    LocalBspline,
    /// Degree-5 B-spline: about two orders less interpolation bias, twice the
    /// resampling arithmetic. `--refine icgn1` or `iclm1` only.
    Quintic,
}

impl From<InterpolantArg> for Interpolant {
    fn from(v: InterpolantArg) -> Self {
        match v {
            InterpolantArg::Bspline => Interpolant::Bspline,
            InterpolantArg::LocalBspline => Interpolant::LocalBspline,
            InterpolantArg::Quintic => Interpolant::Quintic,
        }
    }
}

/// `--strain-mode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum StrainModeArg {
    /// Plane fit over a neighbourhood (the virtual strain gauge is its diameter).
    LocalFit,
    /// The gradient the correlation already solved for.
    ShapeGradient,
}

impl From<StrainModeArg> for hicorr::hicorr_dic::strain::StrainMode {
    fn from(v: StrainModeArg) -> Self {
        use hicorr::hicorr_dic::strain::StrainMode;
        match v {
            StrainModeArg::LocalFit => StrainMode::LocalFit,
            StrainModeArg::ShapeGradient => StrainMode::ShapeGradient,
        }
    }
}

/// `--shape`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum ShapeArg {
    /// The whole bounding box, weight one.
    Rect,
    /// The disc inscribed in the bounding box.
    Circle,
    /// A Gaussian truncated at the inscribed disc.
    Gaussian,
}

impl From<ShapeArg> for hicorr_core::subset::SubsetShape {
    fn from(v: ShapeArg) -> Self {
        use hicorr_core::subset::SubsetShape;
        match v {
            ShapeArg::Rect => SubsetShape::Rect,
            ShapeArg::Circle => SubsetShape::Circle,
            ShapeArg::Gaussian => SubsetShape::Gaussian,
        }
    }
}

/// `--guess`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum GuessArg {
    /// Frequency-domain cross-correlation (automatic, accurate to a pixel).
    Fftcc,
    /// Keep whatever the POI file already holds.
    None,
    /// Fit an affine map to `--keypoints` correspondences.
    Feature,
}

impl From<GuessArg> for InitialGuess {
    fn from(v: GuessArg) -> Self {
        match v {
            GuessArg::Fftcc => InitialGuess::Fftcc,
            GuessArg::None => InitialGuess::None,
            GuessArg::Feature => InitialGuess::Feature,
        }
    }
}

/// `--strain-description`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum StrainDescArg {
    /// Referred to the reference configuration.
    Lagrangian,
    /// Referred to the deformed configuration.
    Eulerian,
}

impl From<StrainDescArg> for StrainDescription {
    fn from(v: StrainDescArg) -> Self {
        match v {
            StrainDescArg::Lagrangian => StrainDescription::Lagrangian,
            StrainDescArg::Eulerian => StrainDescription::Eulerian,
        }
    }
}

/// `--strain-approximation`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum StrainApproxArg {
    /// Small-strain (Cauchy) approximation.
    Cauchy,
    /// Finite-strain (Green) approximation.
    Green,
}

impl From<StrainApproxArg> for StrainApproximation {
    fn from(v: StrainApproxArg) -> Self {
        match v {
            StrainApproxArg::Cauchy => StrainApproximation::Cauchy,
            StrainApproxArg::Green => StrainApproximation::Green,
        }
    }
}

// ---------------------------------------------------------------------------
// Normalisation
// ---------------------------------------------------------------------------

/// A subset radius in both axes.
pub type Radii2D = (i32, i32);
/// A subset radius in all three axes.
pub type Radii3D = (i32, i32, i32);

/// Widen `--subset 20` to `(20, 20)` and `--subset 20,15` to `(20, 15)`.
///
/// Returns `None` when the count is wrong, which clap's `num_args` should
/// already have prevented -- but the two mechanisms disagree about what
/// `--subset 20,` means, so this is checked rather than assumed.
pub fn radii2d(values: &[i32]) -> Option<Radii2D> {
    match values {
        [r] => Some((*r, *r)),
        [rx, ry] => Some((*rx, *ry)),
        _ => None,
    }
}

/// The 3D counterpart of [`radii2d`].
pub fn radii3d(values: &[i32]) -> Option<Radii3D> {
    match values {
        [r] => Some((*r, *r, *r)),
        [rx, ry, rz] => Some((*rx, *ry, *rz)),
        _ => None,
    }
}

/// Build the strain settings from the four `--strain*` options.
pub fn strain_config(
    radius: f32,
    neighbors: usize,
    description: StrainDescArg,
    approximation: StrainApproxArg,
    mode: StrainModeArg,
) -> StrainConfig {
    StrainConfig {
        subregion_radius: radius,
        neighbor_min: neighbors,
        description: description.into(),
        approximation: approximation.into(),
        mode: mode.into(),
        // Unset: the pipeline fills this from the outlier stage's measured
        // sigma when `--outliers` is on, and the CLI has no flag for a number
        // the field itself can supply.
        assumed_sigma_u: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;
    use clap::Parser;

    /// The derive can produce a grammar that panics at runtime; this catches
    /// it at test time.
    #[test]
    fn the_grammar_is_well_formed() {
        Cli::command().debug_assert();
    }

    fn parse(args: &[&str]) -> Result<Cli, clap::Error> {
        Cli::try_parse_from(args)
    }

    #[test]
    fn a_minimal_2d_run_parses() {
        let cli = parse(&[
            "hicorr",
            "dic2d",
            "--reference",
            "r.png",
            "--target",
            "t.png",
            "--grid",
            "40,440,8,40,440,8",
            "-o",
            "out",
        ])
        .unwrap();
        let Command::Dic2d(args) = cli.command else {
            panic!("wrong subcommand")
        };
        assert_eq!(
            args.pois.grid().unwrap(),
            [40.0, 440.0, 8.0, 40.0, 440.0, 8.0]
        );
        assert_eq!(radii2d(&args.subset), Some((20, 20)));
        assert_eq!(args.refine, RefineArg::Icgn1);
        assert_eq!(args.guess, GuessArg::Fftcc);
        assert_eq!(args.zncc, 0.9);
        assert_eq!(args.max_iterations, 30);
        assert!(args.strain.is_none());
    }

    #[test]
    fn every_subset_spelling_is_accepted() {
        let base = [
            "hicorr",
            "dic2d",
            "--reference",
            "r",
            "--target",
            "t",
            "-o",
            "o",
        ];
        for (args, expect) in [
            (vec!["--auto-grid", "8"], (20, 20)),
            (vec!["--subset", "16", "--auto-grid", "8"], (16, 16)),
            (vec!["--subset", "16,12", "--auto-grid", "8"], (16, 12)),
            (vec!["--subset=16,12", "--auto-grid", "8"], (16, 12)),
        ] {
            let mut argv: Vec<&str> = base.to_vec();
            argv.extend(args.iter());
            let cli = parse(&argv).unwrap();
            let Command::Dic2d(a) = cli.command else {
                panic!()
            };
            assert_eq!(radii2d(&a.subset), Some(expect), "{args:?}");
        }
    }

    /// A negative radius must reach the validator rather than being read as a
    /// flag. That needs the attached `--subset=-4` form: on a multi-value
    /// argument, `allow_hyphen_values` would make clap swallow the next flag.
    #[test]
    fn a_negative_subset_radius_is_parsed_and_left_to_the_validator() {
        let cli = parse(&[
            "hicorr",
            "dic2d",
            "--reference",
            "r",
            "--target",
            "t",
            "-o",
            "o",
            "--auto-grid",
            "8",
            "--subset=-4",
        ])
        .unwrap();
        let Command::Dic2d(a) = cli.command else {
            panic!()
        };
        assert_eq!(radii2d(&a.subset), Some((-4, -4)));
    }

    #[test]
    fn three_d_subset_spellings_are_accepted() {
        assert_eq!(radii3d(&[16]), Some((16, 16, 16)));
        assert_eq!(radii3d(&[16, 12]), None);
        assert_eq!(radii3d(&[16, 12, 8]), Some((16, 12, 8)));
        assert_eq!(radii3d(&[]), None);
    }

    /// A POI source is mandatory, and the three are mutually exclusive.
    #[test]
    fn a_poi_source_is_required_and_unique() {
        let base = [
            "hicorr",
            "dic2d",
            "--reference",
            "r",
            "--target",
            "t",
            "-o",
            "o",
        ];
        assert!(parse(&base).is_err(), "no POI source should be an error");

        let mut both = base.to_vec();
        both.extend(["--grid", "1,2,1,1,2,1", "--auto-grid", "8"]);
        assert!(parse(&both).is_err(), "two POI sources should be an error");

        let mut poi = base.to_vec();
        poi.extend(["--poi", "poi.csv"]);
        assert!(parse(&poi).is_ok());
    }

    #[test]
    fn a_wrong_sized_grid_is_rejected_by_the_accessor() {
        let base = [
            "hicorr",
            "dic2d",
            "--reference",
            "r",
            "--target",
            "t",
            "-o",
            "o",
        ];
        for (values, count) in [("1,2,1", 3usize), ("1,2,1,1,2", 5), ("1,2,1,1,2,1,1", 7)] {
            let mut argv = base.to_vec();
            argv.extend(["--grid", values]);
            let cli = parse(&argv).unwrap();
            let Command::Dic2d(a) = cli.command else {
                panic!()
            };
            let err = a.pois.grid().unwrap_err();
            assert!(err.contains("takes 6 comma-separated numbers"), "{err}");
            assert!(err.contains(&format!("got {count}")), "{err}");
        }

        let base3d = [
            "hicorr",
            "dvc3d",
            "--reference",
            "r",
            "--target",
            "t",
            "-o",
            "o",
        ];
        let mut short3d = base3d.to_vec();
        short3d.extend(["--grid", "1,2,1,1,2,1"]);
        let cli = parse(&short3d).unwrap();
        let Command::Dvc3d(a) = cli.command else {
            panic!()
        };
        let err = a.pois.grid().unwrap_err();
        assert!(err.contains("takes 9 comma-separated numbers"), "{err}");
        assert!(err.contains("got 6"), "{err}");
    }

    #[test]
    fn map_image_requires_a_map() {
        let base = [
            "hicorr",
            "dic2d",
            "--reference",
            "r",
            "--target",
            "t",
            "-o",
            "o",
        ];
        let mut no_map = base.to_vec();
        no_map.extend(["--auto-grid", "8", "--map-image"]);
        assert!(parse(&no_map).is_err());

        let mut with_map = base.to_vec();
        with_map.extend(["--auto-grid", "8", "--map", "u", "--map-image"]);
        assert!(parse(&with_map).is_ok());
    }

    #[test]
    fn refinement_names_are_kebab_case() {
        for (arg, expect) in [
            ("icgn1", Refinement::Icgn1),
            ("icgn2", Refinement::Icgn2),
            ("iclm1", Refinement::Iclm1),
            ("iclm2", Refinement::Iclm2),
            ("nr1", Refinement::Nr1),
            ("none", Refinement::None),
        ] {
            let cli = parse(&[
                "hicorr",
                "dic2d",
                "--reference",
                "r",
                "--target",
                "t",
                "-o",
                "o",
                "--auto-grid",
                "8",
                "--refine",
                arg,
            ])
            .unwrap();
            let Command::Dic2d(a) = cli.command else {
                panic!()
            };
            assert_eq!(Refinement::from(a.refine), expect, "{arg}");
        }
    }

    #[test]
    fn an_unknown_refinement_is_rejected() {
        let err = parse(&[
            "hicorr",
            "dic2d",
            "--reference",
            "r",
            "--target",
            "t",
            "-o",
            "o",
            "--auto-grid",
            "8",
            "--refine",
            "newton",
        ])
        .unwrap_err();
        assert_eq!(err.kind(), clap::error::ErrorKind::InvalidValue);
    }

    #[test]
    fn the_three_d_grammar_parses() {
        let cli = parse(&[
            "hicorr",
            "dvc3d",
            "--reference",
            "r",
            "--target",
            "t",
            "-o",
            "o",
            "--grid",
            "20,40,20,20,40,20,20,40,20",
            "--subset",
            "16",
        ])
        .unwrap();
        let Command::Dvc3d(a) = cli.command else {
            panic!()
        };
        assert_eq!(
            a.pois.grid().unwrap(),
            [20.0, 40.0, 20.0, 20.0, 40.0, 20.0, 20.0, 40.0, 20.0]
        );
        assert_eq!(radii3d(&a.subset), Some((16, 16, 16)));
    }

    #[test]
    fn info_takes_no_arguments() {
        assert!(parse(&["hicorr", "info"]).is_ok());
        assert!(parse(&["hicorr", "info", "--nope"]).is_err());
    }

    #[test]
    fn the_thread_override_is_global() {
        let cli = parse(&["hicorr", "info", "--threads", "4"]).unwrap();
        assert_eq!(cli.threads, Some(4));
        assert!(!cli.quiet);
    }

    #[test]
    fn strain_options_are_collected() {
        let cli = parse(&[
            "hicorr",
            "dic2d",
            "--reference",
            "r",
            "--target",
            "t",
            "-o",
            "o",
            "--auto-grid",
            "8",
            "--strain",
            "40",
            "--strain-neighbors",
            "8",
            "--strain-description",
            "eulerian",
            "--strain-approximation",
            "green",
        ])
        .unwrap();
        let Command::Dic2d(a) = cli.command else {
            panic!()
        };
        let s = strain_config(
            a.strain.unwrap(),
            a.strain_neighbors,
            a.strain_description,
            a.strain_approximation,
            a.strain_mode,
        );
        assert_eq!(s.subregion_radius, 40.0);
        assert_eq!(s.neighbor_min, 8);
        assert_eq!(s.description, StrainDescription::Eulerian);
        assert_eq!(s.approximation, StrainApproximation::Green);
    }
}
