//! The 2D / stereo CSV layer, equivalent to the original implementation's `IO2D`.
//!
//! Every function reproduces the column layout of `oc_io.cpp` so that files
//! written by one implementation can be read by the other.
//!
//! # Divergence from the reference: paths are arguments
//!
//! `IO2D` keeps `file_path` as mutable state and every `save*` reads it.  Here
//! the path is a parameter of each call.  Two reasons: a save that silently
//! writes to wherever a previous `setPath` left the struct is a real source of
//! "where did my file go" bugs, and an explicit path is what makes the loaders
//! testable without shared mutable state.  The struct keeps only the format
//! settings.
//!
//! # Divergence: errors instead of `stderr`
//!
//! The reference prints a message and carries on, then indexes the field vector
//! unconditionally -- so a short row is undefined behaviour rather than an
//! error.  Here a short row, an unparseable number and a table of the wrong
//! shape all produce a [`CorrError`] naming the line.

use std::io::Write;
use std::path::Path;

use rayon::prelude::*;

use hicorr_core::error::{CorrError, Result};
use hicorr_core::poi::{Poi2D, StereoPoi, Result2D, Result2DS, StrainVector2D, StrainVector3D};
use hicorr_core::point::{Point2D, Point3D};

use crate::csv::{
    self, CsvReader, CsvWriter, Delimiter, NumberFormat, TableOptions, POINT_PRECISION,
};
use crate::variable::{OutputVariable, TableColumn};

// Only the two document conversions below need this, and only with `stereo` on.
// It is imported rather than named in full at the three use sites because the
// type appears in the return position of a public method: a signature a reader
// has to resolve through a path is a signature that does not say what it
// returns.
#[cfg(feature = "stereo")]
use hicorr_stereo::calib_file::CalibrationDocument;

/// Number of columns in a `save_table_2d` row.
pub const TABLE2D_COLUMNS: usize = 15;
/// The same row without the two trailing subset-radius columns.
///
/// The format grew `subset_rx`/`subset_ry` after the fact, and both revisions
/// are in the wild -- every reference table shipped with the original implementation's own
/// examples is the older 13-column form. A loader that only accepted 15 could
/// not read the data it exists to validate against, so both are accepted and
/// the radii simply default to zero when the columns are absent. The first
/// thirteen columns are identical between the two, so there is no ambiguity to
/// resolve.
pub const TABLE2D_COLUMNS_LEGACY: usize = 13;
/// Number of columns in a `save_deformation_table_2d` row.
pub const DEFORMATION_TABLE2D_COLUMNS: usize = 16;
/// Number of columns in a `save_table_2ds` row.
pub const TABLE2DS_COLUMNS: usize = 28;
/// Number of intrinsic coefficients per camera in a calibration file.
pub const CALIBRATION_INTRINSICS: usize = 13;
/// Number of extrinsic coefficients per camera in a calibration file.
pub const CALIBRATION_EXTRINSICS: usize = 6;

/// The raw contents of a two-camera calibration file.
///
/// Coefficient order is the reference's: intrinsics are
/// `fx fy fs cx cy k1 k2 k3 k4 k5 k6 p1 p2`, extrinsics are `tx ty tz rx ry rz`.
/// Kept as bare arrays so that reading a calibration file does not require the
/// stereo module; call [`CalibrationFile::into_calibrations`] (feature
/// `stereo`) to get ready-built [`Calibration`](hicorr_stereo::calibration::Calibration)
/// values.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CalibrationFile {
    /// Camera 1 intrinsics, `fx fy fs cx cy k1..k6 p1 p2`.
    pub cam1_intrinsics: [f32; CALIBRATION_INTRINSICS],
    /// Camera 2 intrinsics, same order.
    pub cam2_intrinsics: [f32; CALIBRATION_INTRINSICS],
    /// Camera 1 pose, `tx ty tz rx ry rz`.
    pub cam1_extrinsics: [f32; CALIBRATION_EXTRINSICS],
    /// Camera 2 pose, same order.
    pub cam2_extrinsics: [f32; CALIBRATION_EXTRINSICS],
}

#[cfg(feature = "stereo")]
impl CalibrationFile {
    /// Build a pair of ready-to-use calibrations.
    ///
    /// Returns an error if either camera's intrinsics are singular -- the same
    /// check `Calibration::new` applies, so a corrupt calibration file is
    /// reported here rather than producing a camera that silently maps every
    /// point to the same pixel.
    ///
    /// The undistortion convergence criterion and iteration cap are left at
    /// their defaults; call
    /// [`Calibration::set_undistortion`](hicorr_stereo::calibration::Calibration::set_undistortion)
    /// afterwards to change them.
    pub fn into_calibrations(
        self,
    ) -> Result<(
        hicorr_stereo::calibration::Calibration,
        hicorr_stereo::calibration::Calibration,
    )> {
        use hicorr_stereo::calibration::{Calibration, CameraExtrinsics, CameraIntrinsics};
        let one = |i: [f32; CALIBRATION_INTRINSICS], e: [f32; CALIBRATION_EXTRINSICS]| {
            Calibration::new(
                CameraIntrinsics::from_array(i),
                CameraExtrinsics::from_array(e),
            )
        };
        Ok((
            one(self.cam1_intrinsics, self.cam1_extrinsics)?,
            one(self.cam2_intrinsics, self.cam2_extrinsics)?,
        ))
    }

    /// Build the document form of this file, given the image size it was
    /// solved for.
    ///
    /// # Why the size is an argument
    ///
    /// This layout stores four arrays of coefficients and nothing else, so it
    /// does not say which sensor they were solved for -- and a focal length in
    /// pixels means nothing without that.  The caller has the images, so the
    /// caller supplies it.  A zero would produce a document that reads back as
    /// malformed, which is a worse answer than an argument.
    ///
    /// # Why the relative pose is derived
    ///
    /// This layout has a pose per camera rather than the `R`/`T` pair OpenCV
    /// writes, so the relative pose is computed from the two.  That is the
    /// general expression, and it reduces to camera 2's own pose when camera 1
    /// is at the origin -- which is where this project's own solver leaves it.
    ///
    /// The quality block is left empty rather than zeroed: this format does not
    /// record one, and an `rms` of zero would read as a perfect calibration
    /// instead of as an unknown one.
    pub fn into_document(self, image_size: (usize, usize)) -> CalibrationDocument {
        use hicorr_stereo::calib_file::{CameraRecord, RelativePose};
        use hicorr_stereo::calibration::{CameraExtrinsics, CameraIntrinsics};

        let record =
            |i: [f32; CALIBRATION_INTRINSICS], e: [f32; CALIBRATION_EXTRINSICS]| CameraRecord {
                intrinsics: CameraIntrinsics::from_array(i),
                extrinsics: CameraExtrinsics::from_array(e),
            };
        let first = record(self.cam1_intrinsics, self.cam1_extrinsics);
        let second = record(self.cam2_intrinsics, self.cam2_extrinsics);
        let (rotation, translation) =
            hicorr_stereo::stereo_solve::relative_pose(&first.extrinsics, &second.extrinsics);

        CalibrationDocument {
            image_size,
            first,
            second: Some(second),
            relative: Some(RelativePose {
                rotation,
                translation,
            }),
            quality: None,
            // This layout records no per-view poses, so it cannot say where the
            // target was. Callers that need the disparity seed must take it
            // from the OpenCV layout, which does.
            target_distance: None,
        }
    }

    /// Build this layout from a document.
    ///
    /// The inverse of [`Self::into_document`], and lossy in exactly the places
    /// that function is not: the image size and the quality block have nowhere
    /// to go here, and the relative pose is dropped because the per-camera
    /// poses already say where each camera is.
    ///
    /// Camera 2's pose is taken from the *record* rather than from the relative
    /// pose, because the record is what this format stores -- and a document
    /// that came from a solved rig has the two agreeing by construction, since
    /// [`hicorr_stereo::calib_file::CalibrationDocument::from_rig`] derives both
    /// from the same numbers.
    pub fn from_document(document: &CalibrationDocument) -> Self {
        use hicorr_stereo::calibration::{CameraExtrinsics, CameraIntrinsics};

        let intrinsics = |record: Option<hicorr_stereo::calib_file::CameraRecord>| {
            record
                .map(|r| r.intrinsics.as_array())
                .unwrap_or_else(|| CameraIntrinsics::new().as_array())
        };
        let extrinsics = |record: Option<hicorr_stereo::calib_file::CameraRecord>| {
            record
                .map(|r| r.extrinsics.as_array())
                .unwrap_or_else(|| CameraExtrinsics::new().as_array())
        };

        CalibrationFile {
            cam1_intrinsics: document.first.intrinsics.as_array(),
            cam2_intrinsics: intrinsics(document.second),
            cam1_extrinsics: document.first.extrinsics.as_array(),
            cam2_extrinsics: extrinsics(document.second),
        }
    }
}

/// Format settings shared by every operation, plus the image size needed to lay
/// out a dense map.
///
/// Defaults match the reference: comma delimiter, precision 8, trailing
/// delimiter on.
#[derive(Debug, Clone, PartialEq)]
pub struct IO2DConfig {
    /// Column separator.
    pub delimiter: Delimiter,
    /// Image width in pixels; the number of columns in a dense map.
    pub width: usize,
    /// Image height in pixels; the number of rows in a dense map.
    pub height: usize,
    /// How floats are rendered in tables and maps.
    ///
    /// Defaults to `Fixed(8)`, the reference's precision.  Note that this is
    /// lossy for small values such as strains; see [`IO2D::save_table_2d`] for
    /// the explanation and for [`NumberFormat::Shortest`].
    pub number_format: NumberFormat,
    /// Emit the delimiter after the last column of a row.
    pub trailing_delimiter: bool,
    /// Start the file with a row of column names.
    ///
    /// The fourth of [`TableOptions`]' fields, kept in step with it for the same
    /// reason as the other three: the `save_*` methods and the `*_to_string`
    /// methods both go through [`IO2D::configure`], so a setting that lived in
    /// only one of the two would make them disagree.
    pub header: bool,
}

impl Default for IO2DConfig {
    fn default() -> Self {
        IO2DConfig {
            delimiter: Delimiter::default(),
            width: 0,
            height: 0,
            number_format: NumberFormat::default(),
            trailing_delimiter: true,
            header: true,
        }
    }
}

/// Reads and writes 2D and stereo DIC data in the original implementation's CSV layout.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct IO2D {
    config: IO2DConfig,
}

impl IO2D {
    /// A reader/writer with the reference's defaults.
    pub fn new() -> Self {
        Self::default()
    }

    /// A reader/writer for images of the given size.
    pub fn with_size(width: usize, height: usize) -> Self {
        let mut io = Self::new();
        io.set_size(width, height);
        io
    }

    // -- settings ----------------------------------------------------------

    /// Replace the whole configuration.
    pub fn set_config(&mut self, config: IO2DConfig) -> &mut Self {
        self.config = config;
        self
    }

    /// The current configuration.
    pub fn config(&self) -> &IO2DConfig {
        &self.config
    }

    /// Set the column separator.
    pub fn set_delimiter(&mut self, d: Delimiter) -> &mut Self {
        self.config.delimiter = d;
        self
    }

    /// Set the image size used to lay out dense maps.
    pub fn set_size(&mut self, width: usize, height: usize) -> &mut Self {
        self.config.width = width;
        self.config.height = height;
        self
    }

    /// Set the number of decimal places for tables and maps.
    ///
    /// Defaults to 8, matching `std::setprecision(8)` with `std::ios::fixed`.
    /// See [`Self::save_table_2d`] for why 8 fixed decimals is not enough for a
    /// lossless round trip of small values, and prefer
    /// [`Self::set_number_format`] with [`NumberFormat::Shortest`] when it is.
    pub fn set_precision(&mut self, p: usize) -> &mut Self {
        self.config.number_format = NumberFormat::Fixed(p);
        self
    }

    /// Set the number format, including the lossless [`NumberFormat::Shortest`].
    ///
    /// [`NumberFormat::Shortest`] is the answer when a result table has to be
    /// read back without losing digits; see [`Self::set_precision`] for why the
    /// default of 8 fixed decimals is not enough for small values.
    pub fn set_number_format(&mut self, f: NumberFormat) -> &mut Self {
        self.config.number_format = f;
        self
    }

    /// Turn the trailing delimiter after the last column on or off.
    pub fn set_trailing_delimiter(&mut self, on: bool) -> &mut Self {
        self.config.trailing_delimiter = on;
        self
    }

    /// Apply a whole set of table output options at once.
    ///
    /// The three setters above are what the options are made of; this is the
    /// form a caller that already has the set -- the command line's flags, the
    /// D-020 dialog's fields -- can pass without unpacking it into three calls
    /// and getting one of them wrong.
    pub fn set_table_options(&mut self, options: TableOptions) -> &mut Self {
        self.config.delimiter = options.delimiter;
        self.config.number_format = options.number_format;
        self.config.trailing_delimiter = options.trailing_delimiter;
        self.config.header = options.header;
        self
    }

    /// The table output options in force.
    pub fn table_options(&self) -> TableOptions {
        TableOptions {
            delimiter: self.config.delimiter.clone(),
            number_format: self.config.number_format,
            trailing_delimiter: self.config.trailing_delimiter,
            header: self.config.header,
        }
    }

    /// The image width used for dense maps.
    #[inline]
    pub fn width(&self) -> usize {
        self.config.width
    }

    /// The image height used for dense maps.
    #[inline]
    pub fn height(&self) -> usize {
        self.config.height
    }

    /// The column separator.
    #[inline]
    pub fn delimiter(&self) -> &Delimiter {
        &self.config.delimiter
    }

    /// The number format used for tables and maps.
    #[inline]
    pub fn number_format(&self) -> NumberFormat {
        self.config.number_format
    }

    /// A writer configured the way this reader is.
    fn writer(&self, path: impl AsRef<Path>) -> Result<CsvWriter> {
        Ok(self.configure(CsvWriter::create(path)?))
    }

    /// Apply this instance's output settings to an already-built writer.
    fn configure<W: Write>(&self, w: CsvWriter<W>) -> CsvWriter<W> {
        w.delimiter(self.config.delimiter.clone())
            .number_format(self.config.number_format)
            .trailing_delimiter(self.config.trailing_delimiter)
            .write_header(self.config.header)
    }

    /// A writer over an arbitrary sink, configured the way this instance is.
    ///
    /// The `save_*` methods write to a file. A caller that wants the same bytes
    /// without a filesystem -- a browser build, an HTTP handler streaming a
    /// download, a test asserting on the text -- needs the same delimiter,
    /// precision and trailing-delimiter settings applied to its own sink. This
    /// is that, and it is also what keeps the `save_*` methods and the
    /// `*_to_string` methods from drifting apart: both go through one row
    /// writer.
    ///
    /// ```no_run
    /// # use hicorr_io::IO2D;
    /// let mut out = Vec::new();
    /// let mut w = IO2D::new().writer_on(&mut out);
    /// w.header(&["x", "y"])?;
    /// w.float_field(1.0).float_field(2.0);
    /// w.end_row()?;
    /// w.finish()?;
    /// assert_eq!(out, b"x,y,\n1.00000000,2.00000000,\n");
    /// # Ok::<(), hicorr_core::error::CorrError>(())
    /// ```
    pub fn writer_on<W: Write>(&self, inner: W) -> CsvWriter<W> {
        self.configure(CsvWriter::with_writer(inner))
    }

    // -- POI coordinates ---------------------------------------------------

    /// Read a list of coordinates.
    ///
    /// Two columns, `x` and `y`; the first line is a header and is skipped.
    /// Extra columns are ignored, matching the reference, which reads the first
    /// two fields and stops.
    pub fn load_point_2d(&self, path: impl AsRef<Path>) -> Result<Vec<Point2D>> {
        let body = csv::read_to_string(path)?;
        let mut r = CsvReader::new(&body, self.config.delimiter.as_str());
        let mut out = Vec::new();
        let mut buf = Vec::new();
        while r.next_row_into(&mut buf) {
            let line = r.line_number();
            if buf.len() < 2 {
                return Err(CorrError::Csv {
                    line,
                    message: format!("expected 2 columns (x, y), found {}", buf.len()),
                });
            }
            out.push(Point2D::new(
                csv::parse_f32(buf[0], line)?,
                csv::parse_f32(buf[1], line)?,
            ));
        }
        Ok(out)
    }

    /// Write a list of coordinates at precision 4, as the reference does.
    pub fn save_point_2d(&self, path: impl AsRef<Path>, points: &[Point2D]) -> Result<()> {
        let mut w = self.writer(path)?.precision(POINT_PRECISION);
        w.header(&["x", "y"])?;
        for p in points {
            w.float_field(p.x).float_field(p.y).end_row()?;
        }
        w.finish()
    }

    // -- calibration -------------------------------------------------------

    /// Read a two-camera calibration file.
    ///
    /// Layout: a header line, then 13 intrinsic rows, then 6 extrinsic rows.
    /// Each row is `label, camera1, camera2`; the label is ignored, as in the
    /// reference.  A row whose camera-1 or camera-2 field is empty is an error
    /// here (the reference prints a message and leaves the coefficient at
    /// whatever it was, which for a default-constructed `Calibration` is zero --
    /// a silently unusable camera).
    pub fn load_calibration(&self, path: impl AsRef<Path>) -> Result<CalibrationFile> {
        let body = csv::read_to_string(path)?;
        let mut r = CsvReader::new(&body, self.config.delimiter.as_str());
        let mut out = CalibrationFile::default();
        let mut buf = Vec::new();

        for i in 0..CALIBRATION_INTRINSICS {
            if !r.next_row_into(&mut buf) {
                return Err(CorrError::Csv {
                    line: r.line_number(),
                    message: format!(
                        "calibration file ended after {} of {} intrinsic rows",
                        i, CALIBRATION_INTRINSICS
                    ),
                });
            }
            let line = r.line_number();
            let (a, b) = calibration_pair(&buf, line)?;
            out.cam1_intrinsics[i] = a;
            out.cam2_intrinsics[i] = b;
        }
        for i in 0..CALIBRATION_EXTRINSICS {
            if !r.next_row_into(&mut buf) {
                return Err(CorrError::Csv {
                    line: r.line_number(),
                    message: format!(
                        "calibration file ended after {} of {} extrinsic rows",
                        i, CALIBRATION_EXTRINSICS
                    ),
                });
            }
            let line = r.line_number();
            let (a, b) = calibration_pair(&buf, line)?;
            out.cam1_extrinsics[i] = a;
            out.cam2_extrinsics[i] = b;
        }
        Ok(out)
    }

    /// Write a calibration file in the same layout `load_calibration` reads.
    ///
    /// The reference has no writer for this format, only a reader; one is
    /// provided here so that a calibration can be round-tripped and so that a
    /// rig produced programmatically can be handed to the original implementation.
    pub fn save_calibration(
        &self,
        path: impl AsRef<Path>,
        calibration: &CalibrationFile,
    ) -> Result<()> {
        let mut w = self.writer(path)?.precision(POINT_PRECISION);
        w.header(&["parameter", "cam1", "cam2"])?;

        const INTRINSIC_LABELS: [&str; CALIBRATION_INTRINSICS] = [
            "fx", "fy", "fs", "cx", "cy", "k1", "k2", "k3", "k4", "k5", "k6", "p1", "p2",
        ];
        for (i, label) in INTRINSIC_LABELS.iter().enumerate() {
            w.str_field(label)
                .float_field(calibration.cam1_intrinsics[i])
                .float_field(calibration.cam2_intrinsics[i])
                .end_row()?;
        }

        const EXTRINSIC_LABELS: [&str; CALIBRATION_EXTRINSICS] =
            ["tx", "ty", "tz", "rx", "ry", "rz"];
        for (i, label) in EXTRINSIC_LABELS.iter().enumerate() {
            w.str_field(label)
                .float_field(calibration.cam1_extrinsics[i])
                .float_field(calibration.cam2_extrinsics[i])
                .end_row()?;
        }
        w.finish()
    }

    // -- 2D result tables --------------------------------------------------

    /// Read a 2D result table.
    ///
    /// Columns: `x y u v u0 v0 ZNCC iteration convergence feature exx eyy exy
    /// subset_rx subset_ry` -- the exact inverse of [`Self::save_table_2d`].
    ///
    /// The header is inspected first: a file whose fourth column is `ux` is a
    /// *deformation* table (see [`Self::save_deformation_table_2d`]) and is
    /// rejected with a message saying so, rather than having its twelve shape
    /// coefficients silently reinterpreted as strains.
    /// Read a 2D result table -- the inverse of [`Self::save_table_2d`].
    ///
    /// # Two revisions
    ///
    /// Rows are 15 columns as written here, but the format's first thirteen
    /// columns are exactly the older revision's -- `subset_rx`/`subset_ry` were
    /// appended later, and every reference table shipped with the original implementation's own
    /// examples predates them. Both are accepted; a 13-column row leaves
    /// `subset_radius` at zero, because a zero there means "not recorded"
    /// rather than "a subset of no pixels", and inventing the configured radius
    /// would put a number in the file that was never in the file.
    ///
    /// The header is checked by name before the body is read, so a deformation
    /// table (`x y u ux uy ...`) is rejected as such rather than read as twelve
    /// shape coefficients in four unrelated columns.
    pub fn load_table_2d(&self, path: impl AsRef<Path>) -> Result<Vec<Poi2D>> {
        let body = csv::read_to_string(path)?;
        let mut r = CsvReader::new(&body, self.config.delimiter.as_str());
        reject_deformation_table_2d(&r.header_fields(), "load_table_2d")?;

        let mut out = Vec::new();
        let mut buf = Vec::new();
        while r.next_row_into(&mut buf) {
            let line = r.line_number();
            if buf.len() < TABLE2D_COLUMNS_LEGACY {
                return Err(CorrError::Csv {
                    line,
                    message: format!(
                        "expected {TABLE2D_COLUMNS_LEGACY} or {TABLE2D_COLUMNS} columns, found {}",
                        buf.len()
                    ),
                });
            }
            let f = |i: usize| csv::parse_f32(buf[i], line);
            let mut poi = Poi2D::new(f(0)?, f(1)?);
            poi.deformation.u = f(2)?;
            poi.deformation.v = f(3)?;
            poi.result = Result2D {
                u0: f(4)?,
                v0: f(5)?,
                zncc: f(6)?,
                iteration: f(7)?,
                convergence: f(8)?,
                feature: f(9)?,
            };
            poi.strain = StrainVector2D {
                exx: f(10)?,
                eyy: f(11)?,
                exy: f(12)?,
            };
            if buf.len() >= TABLE2D_COLUMNS {
                poi.subset_radius = Point2D::new(f(13)?, f(14)?);
            }
            out.push(poi);
        }
        Ok(out)
    }

    /// Write a 2D result table -- the inverse of [`Self::load_table_2d`].
    ///
    /// # Precision
    ///
    /// The default of 8 decimal places is the reference's, and it is **lossy**.
    /// Fixed notation spends its digits on the integer part, so the number of
    /// *significant* digits kept depends on the magnitude: a displacement of
    /// `12.5` keeps ten and survives a round trip untouched, while a strain of
    /// `-0.089115955` keeps seven and comes back as `-0.08911595`.  Since strain
    /// magnitudes sit around `1e-3` and an `f32` needs nine significant digits,
    /// the reference's default quietly costs about two digits of every strain
    /// it writes.
    ///
    /// Two ways out, both set through [`Self::set_number_format`]:
    ///
    /// * [`NumberFormat::Shortest`] -- lossless for every `f32`, and for most
    ///   DIC values *shorter* than the fixed form.  Use this whenever the file
    ///   will be read back.
    /// * [`NumberFormat::Fixed`] with a larger count, if a consumer insists on
    ///   fixed notation.  There is no single digit count that is always enough:
    ///   keeping nine significant digits for a value near `1e-6` needs fifteen
    ///   decimals.
    pub fn save_table_2d(&self, path: impl AsRef<Path>, pois: &[Poi2D]) -> Result<()> {
        let mut w = self.writer(path)?;
        Self::write_table_2d(&mut w, pois)?;
        w.finish()
    }

    /// The bytes [`Self::save_table_2d`] would write, as a `String`.
    ///
    /// Same columns, same order, same formatting, same trailing delimiter --
    /// literally the same row writer, so the two cannot disagree. It exists for
    /// callers with no filesystem: a browser build that wants to hand the user a
    /// download, an HTTP handler that wants to stream a response, a test that
    /// wants to assert on the text.
    ///
    /// The body is built in memory, so this is for tables that fit; a
    /// hundred-thousand-POI table is about 20 MB of `String`.
    pub fn table_2d_to_string(&self, pois: &[Poi2D]) -> Result<String> {
        // Roughly the reference's row width, so the buffer is not reallocated
        // once per POI. Not a limit -- `Vec` grows.
        let estimate = 160 * pois.len().max(1) + 256;
        let mut out = Vec::with_capacity(estimate);
        {
            let mut w = self.writer_on(&mut out);
            Self::write_table_2d(&mut w, pois)?;
            w.finish()?;
        }
        String::from_utf8(out).map_err(|e| {
            // Unreachable through this crate's own writers -- every field is an
            // ASCII number or a delimiter -- but the type has to say something.
            CorrError::Other(format!("the table is not valid UTF-8: {e}"))
        })
    }

    /// The one row writer both the file and the string paths use.
    fn write_table_2d<W: Write>(w: &mut CsvWriter<W>, pois: &[Poi2D]) -> Result<()> {
        w.header(&[
            "x",
            "y",
            "u",
            "v",
            "u0",
            "v0",
            "ZNCC",
            "iteration",
            "convergence",
            "feature",
            "exx",
            "eyy",
            "exy",
            "subset_rx",
            "subset_ry",
        ])?;
        for p in pois {
            w.float_field(p.location.x).float_field(p.location.y);
            w.float_field(p.deformation.u).float_field(p.deformation.v);
            w.float_field(p.result.u0).float_field(p.result.v0);
            w.float_field(p.result.zncc);
            w.float_field(p.result.iteration);
            w.float_field(p.result.convergence);
            w.float_field(p.result.feature);
            w.float_field(p.strain.exx)
                .float_field(p.strain.eyy)
                .float_field(p.strain.exy);
            w.float_field(p.subset_radius.x)
                .float_field(p.subset_radius.y);
            w.end_row()?;
        }
        Ok(())
    }

    /// Write the full shape-function vector of every POI.
    ///
    /// Columns: `x y` then the twelve `ShapeVector2D` coefficients
    /// (`u ux uy uxx uxy uyy v vx vy vxx vxy vyy`) then `subset_rx subset_ry`.
    ///
    /// There is no loader for this layout in the reference or here: the twelve
    /// coefficients are a superset of the six a `Poi2D` can act on, so a
    /// round-trip would silently drop the second-order terms.
    pub fn save_deformation_table_2d(&self, path: impl AsRef<Path>, pois: &[Poi2D]) -> Result<()> {
        let mut w = self.writer(path)?;
        w.header(&[
            "x",
            "y",
            "u",
            "ux",
            "uy",
            "uxx",
            "uxy",
            "uyy",
            "v",
            "vx",
            "vy",
            "vxx",
            "vxy",
            "vyy",
            "subset_rx",
            "subset_ry",
        ])?;
        for p in pois {
            w.float_field(p.location.x).float_field(p.location.y);
            w.float_fields(p.deformation.as_array());
            w.float_field(p.subset_radius.x)
                .float_field(p.subset_radius.y);
            w.end_row()?;
        }
        w.finish()
    }

    /// Write a table of the chosen columns.
    ///
    /// # Why this is not [`Self::save_table_2d`] with a column list
    ///
    /// Because that table's fifteen columns are not a subset of
    /// [`TableColumn`]: five of them -- `u0`, `v0`, `convergence`,
    /// `subset_rx`, `subset_ry` -- are not output variables at all. So this is
    /// a second writer rather than a generalised first one, and `save_table_2d`
    /// keeps its exact bytes: they are what `hicorr-cli dic2d` writes and what
    /// the S5 consistency gate compares against, and "generalising" it would
    /// change the CLI's file.
    ///
    /// # A column the POI kind does not have is an error
    ///
    /// Not a silent zero. Same rule as [`Self::map_field_2d`], for the same
    /// reason: a zero in a table is a measurement, so a caller who asked for
    /// `w` on a 2D result and got a column of zeroes has a file that looks
    /// like an answer.
    ///
    /// An empty `columns` writes a header row and nothing else; refusing that
    /// is the caller's job, and the dialog that has the specification's "at
    /// least one column" rule does refuse it.
    pub fn save_selected_table_2d(
        &self,
        path: impl AsRef<Path>,
        pois: &[Poi2D],
        columns: &[TableColumn],
    ) -> Result<()> {
        let mut w = self.writer(path)?;
        Self::write_selected_table_2d(&mut w, pois, columns)?;
        w.finish()
    }

    /// The bytes [`Self::save_selected_table_2d`] would write, as a `String`.
    ///
    /// Same row writer as the file path, so the two cannot disagree -- see
    /// [`Self::table_2d_to_string`] for why that matters.
    pub fn selected_table_2d_to_string(
        &self,
        pois: &[Poi2D],
        columns: &[TableColumn],
    ) -> Result<String> {
        // Sixteen bytes is about a field plus its delimiter at the default
        // precision. Not a limit -- `Vec` grows.
        let estimate = 16 * columns.len().max(1) * pois.len().max(1) + 256;
        let mut out = Vec::with_capacity(estimate);
        {
            let mut w = self.writer_on(&mut out);
            Self::write_selected_table_2d(&mut w, pois, columns)?;
            w.finish()?;
        }
        String::from_utf8(out)
            .map_err(|e| CorrError::Other(format!("the table is not valid UTF-8: {e}")))
    }

    /// The one row writer both the file and the string paths use.
    fn write_selected_table_2d<W: Write>(
        w: &mut CsvWriter<W>,
        pois: &[Poi2D],
        columns: &[TableColumn],
    ) -> Result<()> {
        // Probe once, so that an unsupported column is reported even when the
        // POI list is empty -- otherwise a bad selection over an empty result
        // would write an empty file and complain about nothing. Deriving this
        // from the same `value_of_2d` the rows use means the two cannot
        // disagree about which columns exist.
        for &column in columns {
            if column.value_of_2d(&Poi2D::new(0.0, 0.0)).is_none() {
                return Err(unsupported_column(column, "2D"));
            }
        }

        let labels: Vec<&str> = columns.iter().map(|c| c.name()).collect();
        w.header(&labels)?;
        for p in pois {
            for &column in columns {
                let value = column
                    .value_of_2d(p)
                    .ok_or_else(|| unsupported_column(column, "2D"))?;
                w.float_field(value);
            }
            w.end_row()?;
        }
        Ok(())
    }

    // -- 2D dense maps -----------------------------------------------------

    /// Write a dense `height x width` map of one scalar.
    ///
    /// POIs are placed at `(trunc(y), trunc(x))`, matching the reference's
    /// `output_map((int)y, (int)x)`.  POIs whose truncated position falls
    /// outside the map are skipped: the reference indexes the Eigen matrix
    /// unchecked, which is undefined behaviour.
    pub fn save_map_2d(
        &self,
        path: impl AsRef<Path>,
        pois: &[Poi2D],
        variable: OutputVariable,
    ) -> Result<()> {
        let field = self.map_field_2d(pois, variable)?;
        self.save_dense_map(path, &field, self.config.width, self.config.height)
    }

    /// Build the dense `width * height` field that [`IO2D::save_map_2d`] writes,
    /// without writing it.
    ///
    /// The field is row-major over the configured size, zero everywhere no POI
    /// landed.  Use this when the map is going somewhere other than a CSV --
    /// [`save_map_as_image`](crate::image::save_map_as_image) takes exactly this
    /// array, and so does any plotting code.
    ///
    /// An unsupported variable is an error even when `pois` is empty, which is
    /// the divergence from the reference described on [`OutputVariable`].
    pub fn map_field_2d(&self, pois: &[Poi2D], variable: OutputVariable) -> Result<Vec<f32>> {
        // Probe once, so that an unsupported variable is reported even when the
        // POI list is empty.  Deriving this from a dummy POI rather than a
        // hand-written list of variants means it cannot drift out of sync with
        // `value_of_2d`.
        if variable.value_of_2d(&Poi2D::new(0.0, 0.0)).is_none() {
            return Err(unsupported_variable(variable, "2D"));
        }
        self.fill_from_pois_2d(pois, |p| variable.value_of_2d(p))
    }

    /// The same field as [`IO2D::map_field_2d`], with "no POI here" as `NaN`.
    ///
    /// # Why this exists as well as `map_field_2d`
    ///
    /// A zero-filled field cannot tell "no POI landed on this cell" from "the
    /// value here is zero", and for a display that has to draw the empty cells
    /// differently -- D-021's and D-062's 无效点着色 -- that difference is the
    /// whole question. `NaN` is the value this crate already treats as "no
    /// data": [`resolve_range`](crate::image::resolve_range) skips it and
    /// [`colorize_map`](crate::image::colorize_map) gives it the bottom of the
    /// ramp, so a caller that gets `NaN` here can composite it however it likes
    /// without the colouring code needing to know.
    ///
    /// **The CSV writers keep using `map_field_2d`.** A `NaN` written into a
    /// dense map CSV would be a different file from the one the reference
    /// produces, and the reference's cells are zeros.
    pub fn map_field_2d_masked(
        &self,
        pois: &[Poi2D],
        variable: OutputVariable,
    ) -> Result<Vec<f32>> {
        if variable.value_of_2d(&Poi2D::new(0.0, 0.0)).is_none() {
            return Err(unsupported_variable(variable, "2D"));
        }
        let (width, height) = (self.config.width, self.config.height);
        if width == 0 || height == 0 {
            return Err(CorrError::Other(format!(
                "map size is {width} x {height}; call IO2D::set_size before building a map"
            )));
        }
        let mut map = vec![f32::NAN; width * height];
        for p in pois {
            if let (Some(idx), Some(v)) = (
                map_index(p.location.x, p.location.y, width, height),
                variable.value_of_2d(p),
            ) {
                map[idx] = v;
            }
        }
        Ok(map)
    }

    /// Write a dense map of an arbitrary scalar derived from each POI.
    ///
    /// The escape hatch from [`OutputVariable`]: von Mises strain, a principal
    /// strain, a validity mask, anything.  POIs map to cells by the same
    /// truncation rule, and later POIs overwrite earlier ones at the same cell.
    pub fn save_map_2d_with<F>(
        &self,
        path: impl AsRef<Path>,
        pois: &[Poi2D],
        value: F,
    ) -> Result<()>
    where
        F: Fn(&Poi2D) -> f32 + Sync,
    {
        let field = self.map_field_2d_with(pois, value)?;
        self.save_dense_map(path, &field, self.config.width, self.config.height)
    }

    /// The [`IO2D::save_map_2d_with`] counterpart of [`IO2D::map_field_2d`].
    pub fn map_field_2d_with<F>(&self, pois: &[Poi2D], value: F) -> Result<Vec<f32>>
    where
        F: Fn(&Poi2D) -> f32 + Sync,
    {
        self.fill_from_pois_2d(pois, |p| Some(value(p)))
    }

    /// Scatter POI values into a fresh map of the configured size.
    fn fill_from_pois_2d<F>(&self, pois: &[Poi2D], value: F) -> Result<Vec<f32>>
    where
        F: Fn(&Poi2D) -> Option<f32> + Sync,
    {
        self.fill_dense_map(|map, width, height| {
            for p in pois {
                if let (Some(idx), Some(v)) = (
                    map_index(p.location.x, p.location.y, width, height),
                    value(p),
                ) {
                    map[idx] = v;
                }
            }
        })
    }

    /// Write a dense map from an already-computed row-major field.
    ///
    /// `field.len()` must equal `width * height`; rows are written in order.
    pub fn save_dense_map(
        &self,
        path: impl AsRef<Path>,
        field: &[f32],
        width: usize,
        height: usize,
    ) -> Result<()> {
        if field.len() != width.saturating_mul(height) {
            return Err(CorrError::Other(format!(
                "field has {} values but {width} x {height} = {} are needed",
                field.len(),
                width.saturating_mul(height)
            )));
        }
        let mut w = self.writer(path)?;
        self.write_rows(&mut w, field, width, height)?;
        w.finish()
    }

    /// Allocate a zeroed map of the configured size and fill it.
    fn fill_dense_map<F>(&self, fill: F) -> Result<Vec<f32>>
    where
        F: FnOnce(&mut [f32], usize, usize),
    {
        let (width, height) = (self.config.width, self.config.height);
        if width == 0 || height == 0 {
            return Err(CorrError::Other(format!(
                "map size is {width} x {height}; call IO2D::set_size before writing a map"
            )));
        }
        let mut map = vec![0.0f32; width * height];
        fill(&mut map, width, height);
        Ok(map)
    }

    /// Allocate a zeroed map of the configured size, fill it, and write it.
    fn write_dense_map<F>(&self, path: impl AsRef<Path>, fill: F) -> Result<()>
    where
        F: FnOnce(&mut [f32], usize, usize),
    {
        let map = self.fill_dense_map(fill)?;
        let mut w = self.writer(path)?;
        self.write_rows(&mut w, &map, self.config.width, self.config.height)?;
        w.finish()
    }

    /// Format and write `height` rows of `width` floats, using every core.
    ///
    /// Rows are formatted into independent buffers in parallel and then written
    /// in order, so the bytes are identical to a serial loop.  Work is handed
    /// out in bands, and only one group of bands is in flight at a time, which
    /// keeps peak memory near `rows / groups` rather than the whole file.
    fn write_rows<W: std::io::Write>(
        &self,
        w: &mut CsvWriter<W>,
        map: &[f32],
        width: usize,
        height: usize,
    ) -> Result<()> {
        if height == 0 || width == 0 {
            return Ok(());
        }
        let delimiter = self.config.delimiter.as_str();
        let format = self.config.number_format;
        let trailing = self.config.trailing_delimiter;
        // A realistic per-row capacity: most f32 values in a DIC map print in
        // about `precision + 4` characters.  Undersizing only costs a
        // reallocation, so this does not need to be a true upper bound.
        let row_capacity = width.saturating_mul(format.decimals().saturating_add(4));

        let threads = rayon::current_num_threads().max(1);
        // A few bands per thread, so a straggler cannot leave a core idle.
        let band_rows = height.div_ceil(threads.saturating_mul(4)).max(1);
        let group_rows = band_rows.saturating_mul(threads).max(1);

        let format_band = |start: usize| {
            let end = (start + band_rows).min(height);
            let mut buf = Vec::with_capacity((end - start).saturating_mul(row_capacity));
            for r in start..end {
                let row = &map[r * width..(r + 1) * width];
                csv::push_row(&mut buf, row, delimiter, format, trailing);
            }
            buf
        };

        let mut group_start = 0;
        while group_start < height {
            let group_end = (group_start + group_rows).min(height);
            let bands: Vec<Vec<u8>> = (group_start..group_end)
                .step_by(band_rows)
                .collect::<Vec<_>>()
                .into_par_iter()
                .map(format_band)
                .collect();
            for band in &bands {
                w.write_bytes(band)?;
            }
            group_start = group_end;
        }
        Ok(())
    }

    // -- stereo result tables ---------------------------------------------

    /// Read a stereo DIC result table.
    ///
    /// Columns: `x y u v w r1r2_ZNCC r1t1_ZNCC r1t2_ZNCC r2_x r2_y t1_x t1_y
    /// t2_x t2_y ref_x ref_y ref_z tar_x tar_y tar_z exx eyy ezz exy eyz ezx
    /// subset_rx subset_ry` -- the inverse of [`Self::save_table_2ds`].
    pub fn load_table_2ds(&self, path: impl AsRef<Path>) -> Result<Vec<StereoPoi>> {
        let body = csv::read_to_string(path)?;
        let mut r = CsvReader::new(&body, self.config.delimiter.as_str());
        let mut out = Vec::new();
        let mut buf = Vec::new();
        while r.next_row_into(&mut buf) {
            let line = r.line_number();
            if buf.len() < TABLE2DS_COLUMNS {
                return Err(CorrError::Csv {
                    line,
                    message: format!("expected {TABLE2DS_COLUMNS} columns, found {}", buf.len()),
                });
            }
            let f = |i: usize| csv::parse_f32(buf[i], line);
            let mut poi = StereoPoi::new(f(0)?, f(1)?);
            poi.deformation.u = f(2)?;
            poi.deformation.v = f(3)?;
            poi.deformation.w = f(4)?;
            poi.result = Result2DS {
                r1r2_zncc: f(5)?,
                r1t1_zncc: f(6)?,
                // Column 7 is the per-point quality figure. In a file written
                // by a sequence it is `min(r1t1, r2t2)`; the second camera's own
                // score is not a column of its own, because the original implementation's layout has
                // no place for it and adding one would stop this reader from
                // reading the original implementation's output.
                r2t2_zncc: f(7)?,
                r1t2_zncc: f(7)?,
                // Not stored: the epipolar residual is a per-frame diagnostic,
                // and a value read back from disk would be indistinguishable
                // from a measured one.
                epipolar_residual: f32::NAN,
                r2_x: f(8)?,
                r2_y: f(9)?,
                t1_x: f(10)?,
                t1_y: f(11)?,
                t2_x: f(12)?,
                t2_y: f(13)?,
            };
            poi.ref_coor = Point3D::new(f(14)?, f(15)?, f(16)?);
            poi.tar_coor = Point3D::new(f(17)?, f(18)?, f(19)?);
            poi.strain = StrainVector3D {
                exx: f(20)?,
                eyy: f(21)?,
                ezz: f(22)?,
                exy: f(23)?,
                eyz: f(24)?,
                ezx: f(25)?,
            };
            poi.subset_radius = Point2D::new(f(26)?, f(27)?);
            out.push(poi);
        }
        Ok(out)
    }

    /// Write a stereo DIC result table -- the inverse of
    /// [`Self::load_table_2ds`].
    pub fn save_table_2ds(&self, path: impl AsRef<Path>, pois: &[StereoPoi]) -> Result<()> {
        let mut w = self.writer(path)?;
        w.header(&[
            "x",
            "y",
            "u",
            "v",
            "w",
            "r1r2 ZNCC",
            "r1t1 ZNCC",
            "r1t2 ZNCC",
            "r2_x",
            "r2_y",
            "t1_x",
            "t1_y",
            "t2_x",
            "t2_y",
            "ref_x",
            "ref_y",
            "ref_z",
            "tar_x",
            "tar_y",
            "tar_z",
            "exx",
            "eyy",
            "ezz",
            "exy",
            "eyz",
            "ezx",
            "subset_rx",
            "subset_ry",
        ])?;
        for p in pois {
            w.float_field(p.location.x).float_field(p.location.y);
            w.float_field(p.deformation.u)
                .float_field(p.deformation.v)
                .float_field(p.deformation.w);
            w.float_field(p.result.r1r2_zncc);
            w.float_field(p.result.r1t1_zncc);
            w.float_field(p.result.r1t2_zncc);
            w.float_field(p.result.r2_x).float_field(p.result.r2_y);
            w.float_field(p.result.t1_x).float_field(p.result.t1_y);
            w.float_field(p.result.t2_x).float_field(p.result.t2_y);
            w.float_field(p.ref_coor.x)
                .float_field(p.ref_coor.y)
                .float_field(p.ref_coor.z);
            w.float_field(p.tar_coor.x)
                .float_field(p.tar_coor.y)
                .float_field(p.tar_coor.z);
            w.float_fields(p.strain.as_array());
            w.float_field(p.subset_radius.x)
                .float_field(p.subset_radius.y);
            w.end_row()?;
        }
        w.finish()
    }

    /// Write a dense `height x width` map from stereo POIs.
    pub fn save_map_2ds(
        &self,
        path: impl AsRef<Path>,
        pois: &[StereoPoi],
        variable: OutputVariable,
    ) -> Result<()> {
        if variable.value_of_2ds(&StereoPoi::new(0.0, 0.0)).is_none() {
            return Err(unsupported_variable(variable, "stereo"));
        }
        self.write_dense_map(path, |map, width, height| {
            for p in pois {
                if let (Some(idx), Some(v)) = (
                    map_index(p.location.x, p.location.y, width, height),
                    variable.value_of_2ds(p),
                ) {
                    map[idx] = v;
                }
            }
        })
    }

    /// Write a dense map of an arbitrary scalar derived from each stereo POI.
    pub fn save_map_2ds_with<F>(
        &self,
        path: impl AsRef<Path>,
        pois: &[StereoPoi],
        value: F,
    ) -> Result<()>
    where
        F: Fn(&StereoPoi) -> f32 + Sync,
    {
        self.write_dense_map(path, |map, width, height| {
            for p in pois {
                if let Some(idx) = map_index(p.location.x, p.location.y, width, height) {
                    map[idx] = value(p);
                }
            }
        })
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// The cell a POI lands in, or `None` if it is outside the map.
///
/// Truncates toward zero for positive coordinates, matching the reference's
/// `(int)` cast, and bounds-checks the result.
///
/// Two deliberate divergences, both of which turn a silent wrong answer into a
/// skipped cell:
///
/// * A **negative** coordinate is rejected *before* truncation.  The reference
///   computes `(int)(-0.5)`, which is `0` in C++, so a POI half a pixel outside
///   the image is written into the first column and the map gains a spike that
///   looks like real data.
/// * A **non-finite** coordinate is rejected rather than cast, because
///   `f32::NAN as i32` is `0` in Rust and would alias onto the top-left cell.
#[inline]
pub fn map_index(x: f32, y: f32, width: usize, height: usize) -> Option<usize> {
    if !(x.is_finite() && y.is_finite()) || x < 0.0 || y < 0.0 {
        return None;
    }
    let (cx, cy) = (x as usize, y as usize);
    if cx >= width || cy >= height {
        return None;
    }
    Some(cy * width + cx)
}

fn unsupported_variable(variable: OutputVariable, kind: &str) -> CorrError {
    CorrError::Other(format!(
        "`{variable}` (code {}) is not defined for {kind} POIs",
        variable.code()
    ))
}

/// The same complaint for a table column, which may be a coordinate.
///
/// Delegates to [`unsupported_variable`] for the variable case so that a
/// variable is named with its code in both places -- the code is what a saved
/// column set carries, and a message without it makes the file that produced
/// the error harder to find.
fn unsupported_column(column: TableColumn, kind: &str) -> CorrError {
    match column {
        TableColumn::Variable(v) => unsupported_variable(v, kind),
        TableColumn::Coordinate(axis) => CorrError::Other(format!(
            "the `{}` coordinate is not defined for {kind} POIs",
            axis.name()
        )),
    }
}

/// Read the camera-1 and camera-2 fields of a calibration row.
fn calibration_pair(buf: &[&str], line: usize) -> Result<(f32, f32)> {
    if buf.len() < 3 {
        return Err(CorrError::Csv {
            line,
            message: format!(
                "expected 3 columns (label, cam1, cam2), found {}",
                buf.len()
            ),
        });
    }
    Ok((csv::parse_f32(buf[1], line)?, csv::parse_f32(buf[2], line)?))
}

/// Reject a deformation table offered to a result-table loader.
///
/// The two layouts both start `x,y,u,` and then diverge: a result table has `v`
/// fourth, a deformation table has `ux`.  Without this check the twelve shape
/// coefficients would be read as four unrelated quantities and twelve
/// nonsense values, with no error at all.
fn reject_deformation_table_2d(header: &[&str], caller: &str) -> Result<()> {
    if header.len() > 3 && header[3].eq_ignore_ascii_case("ux") {
        return Err(CorrError::Other(format!(
            "{caller}: this looks like a deformation table (fourth column is `ux`), not a result \
             table. It was written by save_deformation_table_2d, which has no loader -- read it \
             with the csv module instead."
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    // Only the tests build a column by hand; the library names it through
    // `TableColumn`'s own constructors.
    use crate::variable::Axis;

    /// A scratch file that deletes itself.
    struct TempFile(std::path::PathBuf);

    impl TempFile {
        fn new(name: &str) -> Self {
            let mut p = std::env::temp_dir();
            // Include the process id and a counter so parallel test binaries
            // cannot collide on the same name.
            p.push(format!(
                "hicorr-io-{}-{}-{name}",
                std::process::id(),
                NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            ));
            TempFile(p)
        }
        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

    fn sample_pois() -> Vec<Poi2D> {
        let mut out = Vec::new();
        for j in 0..3 {
            for i in 0..4 {
                let mut p = Poi2D::new(i as f32 * 10.0, j as f32 * 10.0);
                p.deformation.u = i as f32 * 0.5 - 1.0;
                p.deformation.v = j as f32 * -0.25 + 0.5;
                p.deformation.ux = 0.001 * i as f32;
                p.deformation.uy = 0.002;
                p.deformation.vx = -0.003;
                p.deformation.vy = 0.004 * j as f32;
                p.result = Result2D {
                    u0: i as f32,
                    v0: j as f32,
                    zncc: 0.95 + 0.01 * i as f32,
                    iteration: 5.0,
                    convergence: 1e-6,
                    feature: 7.0,
                };
                p.strain = StrainVector2D {
                    exx: 0.01 * i as f32,
                    eyy: 0.02 * j as f32,
                    exy: 0.003,
                };
                p.subset_radius = Point2D::new(20.0, 20.0);
                out.push(p);
            }
        }
        out
    }

    #[test]
    fn point_2d_round_trips() {
        let f = TempFile::new("points.csv");
        let io = IO2D::new();
        let pts = vec![
            Point2D::new(1.25, -2.5),
            Point2D::new(0.0, 0.0),
            Point2D::new(1000.5, 999.25),
        ];
        io.save_point_2d(f.path(), &pts).unwrap();
        let back = io.load_point_2d(f.path()).unwrap();
        assert_eq!(back, pts);

        // Precision 4, as the reference writes.
        let text = std::fs::read_to_string(f.path()).unwrap();
        assert_eq!(text.lines().next().unwrap(), "x,y,");
        assert_eq!(text.lines().nth(1).unwrap(), "1.2500,-2.5000,");
    }

    /// Clear the fields the 15-column result table does not carry.
    ///
    /// `save_table_2d` writes `u` and `v` but not the four first-order
    /// gradients; those live only in the deformation table.  So a result-table
    /// round trip is expected to lose them, and a comparison that does not
    /// account for that is testing the wrong thing.
    fn strip_gradients(p: &mut Poi2D) {
        p.deformation.ux = 0.0;
        p.deformation.uy = 0.0;
        p.deformation.vx = 0.0;
        p.deformation.vy = 0.0;
    }

    #[test]
    fn table_2d_round_trips_every_field() {
        let f = TempFile::new("table2d.csv");
        let io = IO2D::new();
        let pois = sample_pois();
        io.save_table_2d(f.path(), &pois).unwrap();
        let back = io.load_table_2d(f.path()).unwrap();
        assert_eq!(back.len(), pois.len());
        for (a, b) in pois.iter().zip(back.iter()) {
            let mut expected = *a;
            strip_gradients(&mut expected);
            assert_eq!(&expected, b, "at ({}, {})", a.location.x, a.location.y);
        }
    }

    /// The result table has no gradient columns, so the fixture's non-zero
    /// gradients must really be absent from the file -- and present in the
    /// deformation table, which is where they belong.
    #[test]
    fn the_result_table_has_no_gradient_columns() {
        let pois = sample_pois();
        assert!(
            pois.iter()
                .any(|p| p.deformation.ux != 0.0 && p.deformation.vy != 0.0),
            "the fixture must set gradients for this test to mean anything"
        );

        let f = TempFile::new("nograd.csv");
        IO2D::new().save_table_2d(f.path(), &pois).unwrap();
        let text = std::fs::read_to_string(f.path()).unwrap();
        let header = text.lines().next().unwrap();
        for col in ["ux", "uy", "vx", "vy"] {
            assert!(
                !header.split(',').any(|c| c == col),
                "`{col}` must not be a result-table column: {header}"
            );
        }

        // The deformation table does carry them.
        let g = TempFile::new("grad.csv");
        IO2D::new()
            .save_deformation_table_2d(g.path(), &pois)
            .unwrap();
        let text = std::fs::read_to_string(g.path()).unwrap();
        let header = text.lines().next().unwrap();
        for col in ["ux", "uy", "vx", "vy"] {
            assert!(header.split(',').any(|c| c == col), "missing `{col}`");
        }
    }

    #[test]
    fn table_2d_header_matches_the_reference() {
        let f = TempFile::new("header2d.csv");
        IO2D::new().save_table_2d(f.path(), &sample_pois()).unwrap();
        let text = std::fs::read_to_string(f.path()).unwrap();
        assert_eq!(
            text.lines().next().unwrap(),
            "x,y,u,v,u0,v0,ZNCC,iteration,convergence,feature,exx,eyy,exy,subset_rx,subset_ry,"
        );
    }

    /// The selected-column table writes the columns asked for, in the order
    /// asked for, and no others.
    #[test]
    fn a_selected_table_writes_only_the_chosen_columns() {
        let f = TempFile::new("selected.csv");
        let pois = sample_pois();
        assert!(!pois.is_empty(), "the fixture must have rows to write");
        let columns = [
            TableColumn::Coordinate(Axis::X),
            TableColumn::Variable(OutputVariable::U),
            TableColumn::Variable(OutputVariable::Zncc),
        ];
        IO2D::new()
            .save_selected_table_2d(f.path(), &pois, &columns)
            .unwrap();

        let text = std::fs::read_to_string(f.path()).unwrap();
        let mut lines = text.lines();
        assert_eq!(lines.next().unwrap(), "x,u,ZNCC,");
        let body: Vec<&str> = lines.collect();
        assert_eq!(body.len(), pois.len());
        for (line, p) in body.iter().zip(pois.iter()) {
            // Parsed rather than compared as text: a test that formatted the
            // expected string itself would be a second implementation of the
            // number format, and would agree with the writer only by luck.
            let fields: Vec<f32> = line
                .split(',')
                .filter(|field| !field.is_empty())
                .map(|field| field.parse().expect("a number"))
                .collect();
            assert_eq!(fields.len(), 3, "line: {line}");
            assert!((fields[0] - p.location.x).abs() < 1e-6);
            assert!((fields[1] - p.deformation.u).abs() < 1e-6);
            assert!((fields[2] - p.result.zncc).abs() < 1e-6);
        }
    }

    /// A column the POI kind has no value for is refused, not written as zero.
    ///
    /// `w` on a 2D result is the case that matters: a caller who selects it and
    /// gets a column of zeroes has a file that looks like an answer.
    #[test]
    fn a_selected_table_refuses_a_column_the_kind_lacks() {
        let f = TempFile::new("selected-bad.csv");
        let io = IO2D::new();

        let err = io
            .save_selected_table_2d(
                f.path(),
                &sample_pois(),
                &[TableColumn::Variable(OutputVariable::W)],
            )
            .unwrap_err();
        assert!(err.to_string().contains("not defined for 2D"), "{err}");

        // And with nothing to write, so an empty result cannot hide it: the
        // probe runs before the rows, not instead of them.
        let err = io
            .save_selected_table_2d(f.path(), &[], &[TableColumn::Coordinate(Axis::Z)])
            .unwrap_err();
        assert!(err.to_string().contains("not defined for 2D"), "{err}");
    }

    /// The string form is the file form, for the same reason the whole-table
    /// pair is (see the test below): one row writer, two sinks.
    #[test]
    fn the_selected_table_string_matches_the_file() {
        let f = TempFile::new("selected-str.csv");
        let io = IO2D::new();
        let pois = sample_pois();
        let columns = [
            TableColumn::Coordinate(Axis::Y),
            TableColumn::Variable(OutputVariable::Exx),
        ];
        io.save_selected_table_2d(f.path(), &pois, &columns)
            .unwrap();
        assert_eq!(
            std::fs::read_to_string(f.path()).unwrap(),
            io.selected_table_2d_to_string(&pois, &columns).unwrap()
        );
    }

    /// The selected table honours the shared output settings, so a D-020 option
    /// cannot mean one thing here and another in the fixed-layout table.
    #[test]
    fn a_selected_table_honours_the_format_settings() {
        let columns = [
            TableColumn::Coordinate(Axis::X),
            TableColumn::Variable(OutputVariable::U),
        ];
        let pois = [Poi2D::new(1.5, 2.5)];
        let text = IO2D::new()
            .set_delimiter(Delimiter::semicolon())
            .set_precision(2)
            .set_trailing_delimiter(false)
            .selected_table_2d_to_string(&pois, &columns)
            .unwrap();
        assert_eq!(text, "x;u\n1.50;0.00\n");
    }

    /// The options survive a round trip, and an untouched writer is already on
    /// the shared defaults.
    ///
    /// The second half is what the S5 gate leans on: the dialog and the command
    /// line both start from [`TableOptions::default`], so "the same output
    /// options" is a value the two can be compared on rather than a coincidence.
    #[test]
    fn table_options_round_trip() {
        let mut io = IO2D::new();
        let fresh = io.table_options();
        assert_eq!(fresh, TableOptions::default());
        assert_eq!(fresh.delimiter, Delimiter::comma());
        assert_eq!(fresh.number_format, NumberFormat::default());
        assert!(
            fresh.trailing_delimiter,
            "the original implementation emits the trailing comma"
        );

        let custom = TableOptions {
            delimiter: Delimiter::tab(),
            number_format: NumberFormat::Shortest,
            trailing_delimiter: false,
            header: false,
        };
        io.set_table_options(custom.clone());
        assert_eq!(io.table_options(), custom);
    }

    /// 表头 off removes the row rather than leaving names where numbers belong.
    ///
    /// Both paths, because the header is written by the shared row writer and a
    /// setting that only reached the file path would produce two different
    /// tables from one configuration.
    #[test]
    fn the_header_can_be_turned_off() {
        let pois = [Poi2D::new(1.0, 2.0)];
        let with = IO2D::new().table_2d_to_string(&pois).unwrap();
        let mut io = IO2D::new();
        io.set_table_options(TableOptions {
            header: false,
            ..TableOptions::default()
        });
        let without = io.table_2d_to_string(&pois).unwrap();

        assert!(with.starts_with("x,"), "{with}");
        assert_eq!(without.lines().count(), 1, "{without}");
        assert!(!without.contains("ZNCC"), "{without}");
        // The data row itself is untouched.
        assert_eq!(without.lines().next(), with.lines().nth(1));

        let f = TempFile::new("noheader.csv");
        io.save_table_2d(f.path(), &pois).unwrap();
        assert_eq!(std::fs::read_to_string(f.path()).unwrap(), without);
    }

    /// The in-memory form is byte-identical to the file form.
    ///
    /// This is the property the WASM build depends on: a browser page cannot
    /// write a file, so it hands the user `table_2d_to_string`'s output as a
    /// download, and the user must get the file the CLI would have written. A
    /// shared row writer is what makes that true; this test is what keeps it
    /// true if someone later "optimises" one of the two paths.
    #[test]
    fn the_in_memory_table_is_byte_identical_to_the_file() {
        let pois = sample_pois();
        let f = TempFile::new("samebytes.csv");
        IO2D::new().save_table_2d(f.path(), &pois).unwrap();
        let from_file = std::fs::read_to_string(f.path()).unwrap();
        let from_memory = IO2D::new().table_2d_to_string(&pois).unwrap();
        assert_eq!(from_file, from_memory);

        // And the configuration really is honoured on the in-memory path, not
        // just the default one: a custom delimiter and precision must show up
        // in both.
        let mut io = IO2D::new();
        io.set_delimiter(Delimiter::tab());
        io.set_number_format(NumberFormat::Shortest);
        let g = TempFile::new("samebytes_tab.csv");
        io.save_table_2d(g.path(), &pois).unwrap();
        assert_eq!(
            std::fs::read_to_string(g.path()).unwrap(),
            io.table_2d_to_string(&pois).unwrap()
        );
    }

    /// The pre-`subset_rx` revision of the result table must load.
    ///
    /// This is not a hypothetical: every reference table shipped with
    /// The original implementation's own examples is this shape, so a loader that refused it could
    /// not read the data it exists to validate against. The first thirteen
    /// columns are byte-identical between the revisions.
    #[test]
    fn the_legacy_thirteen_column_table_loads() {
        let f = TempFile::new("legacy2d.csv");
        let text = "\
x,y,u,v,u0,v0,ZNCC,iteration,convergence,feature,exx,eyy,exy,
30,30,-0.41521394,-4.13914776,0,-4,0.99734634,4,0.00056634,0,-0.00046751,0.00297127,-0.00030177,
32,30,-0.41526294,-4.14048004,0,-4,0.99749905,4,0.0005515,0,-0.00040724,0.00297606,-0.00031353,
";
        std::fs::write(f.path(), text).unwrap();
        let pois = IO2D::new().load_table_2d(f.path()).unwrap();
        assert_eq!(pois.len(), 2);
        assert_eq!(pois[0].location.x, 30.0);
        assert_eq!(pois[0].location.y, 30.0);
        assert!((pois[0].deformation.v - -4.139_147_8).abs() < 1e-6);
        assert!((pois[0].result.zncc - 0.99734634).abs() < 1e-6);
        assert_eq!(pois[0].result.iteration, 4.0);
        // Absent columns mean "not recorded", not "a subset of no pixels".
        assert_eq!(pois[0].subset_radius, Point2D::ZERO);
        assert_eq!(pois[1].location.x, 32.0);
    }

    /// A row shorter than even the legacy revision is still an error.
    ///
    /// Covered by `a_short_row_is_an_error_naming_the_line`, which now asserts
    /// the message names both accepted widths.
    #[test]
    fn the_legacy_revision_does_not_relax_the_minimum() {
        let f = TempFile::new("short-legacy.csv");
        // Twelve columns: one short of the legacy revision, so it must fail
        // even though eleven of its columns would have parsed.
        std::fs::write(
            f.path(),
            "x,y,u,v,u0,v0,ZNCC,iteration,convergence,feature,exx,eyy\n\
             1,2,3,4,5,6,7,8,9,10,11,12\n",
        )
        .unwrap();
        let err = IO2D::new().load_table_2d(f.path()).unwrap_err().to_string();
        assert!(err.contains("found 12"), "{err}");
    }

    #[test]
    fn deformation_table_2d_header_matches_the_reference() {
        let f = TempFile::new("deform2d.csv");
        IO2D::new()
            .save_deformation_table_2d(f.path(), &sample_pois())
            .unwrap();
        let text = std::fs::read_to_string(f.path()).unwrap();
        assert_eq!(
            text.lines().next().unwrap(),
            "x,y,u,ux,uy,uxx,uxy,uyy,v,vx,vy,vxx,vxy,vyy,subset_rx,subset_ry,"
        );
        // And the row really carries the shape vector, in order.
        let row = text.lines().nth(1).unwrap();
        let fields: Vec<&str> = row.trim_end_matches(',').split(',').collect();
        assert_eq!(fields.len(), DEFORMATION_TABLE2D_COLUMNS);
        // POI 0 has u = -1.0 and v = 0.5.
        assert_eq!(fields[2], "-1.00000000");
        assert_eq!(fields[8], "0.50000000");
    }

    /// The two table shapes start identically; feeding the wrong one to the
    /// loader must be caught rather than silently mis-parsed.
    #[test]
    fn a_deformation_table_is_rejected_by_the_result_table_loader() {
        let f = TempFile::new("mixed.csv");
        let io = IO2D::new();
        io.save_deformation_table_2d(f.path(), &sample_pois())
            .unwrap();
        let err = io.load_table_2d(f.path()).unwrap_err().to_string();
        assert!(err.contains("deformation table"), "{err}");
    }

    #[test]
    fn a_short_row_is_an_error_naming_the_line() {
        let f = TempFile::new("short.csv");
        std::fs::write(f.path(), "x,y,u,v\n1,2,3,4\n").unwrap();
        let err = IO2D::new().load_table_2d(f.path()).unwrap_err().to_string();
        assert!(err.contains("line 2"), "{err}");
        // Both accepted widths are named, so the fix is obvious from the
        // message alone -- "expected 15" would be wrong advice for a file
        // written by the revision that had thirteen.
        assert!(err.contains("expected 13 or 15"), "{err}");
    }

    #[test]
    fn an_unparseable_field_is_an_error_naming_the_line() {
        let f = TempFile::new("bad.csv");
        std::fs::write(
            f.path(),
            "x,y,u,v,u0,v0,ZNCC,iteration,convergence,feature,exx,eyy,exy,rx,ry\n\
             1,2,3,4,5,6,7,8,9,10,11,12,13,14,15\n\
             1,2,3,4,5,6,7,8,9,10,11,12,13,14,oops\n",
        )
        .unwrap();
        let err = IO2D::new().load_table_2d(f.path()).unwrap_err().to_string();
        assert!(err.contains("line 3"), "{err}");
        assert!(err.contains("oops"), "{err}");
    }

    #[test]
    fn map_2d_places_pois_and_zeroes_the_rest() {
        let f = TempFile::new("map2d.csv");
        let mut io = IO2D::new();
        io.set_size(5, 4);
        io.save_map_2d(f.path(), &sample_pois(), OutputVariable::U)
            .unwrap();

        let text = std::fs::read_to_string(f.path()).unwrap();
        let rows: Vec<&str> = text.lines().collect();
        assert_eq!(rows.len(), 4);
        for r in &rows {
            let fields: Vec<&str> = r.trim_end_matches(',').split(',').collect();
            assert_eq!(fields.len(), 5);
        }
        // sample_pois puts (0,0) with u = -1, (10,0) with u = -0.5, ...
        // A 5x4 map only keeps the cells x in 0..5 and y in 0..4, i.e. the
        // (0,0) POI at u = -1.
        assert_eq!(
            rows[0],
            "-1.00000000,0.00000000,0.00000000,0.00000000,0.00000000,"
        );
        assert_eq!(
            rows[1],
            "0.00000000,0.00000000,0.00000000,0.00000000,0.00000000,"
        );
    }

    /// The masked field says "no POI here" instead of "zero", and agrees with
    /// the zero-filled field everywhere a POI did land.
    #[test]
    fn a_masked_map_marks_the_empty_cells_and_leaves_the_rest_alone() {
        let mut io = IO2D::new();
        io.set_size(5, 4);

        let plain = io.map_field_2d(&sample_pois(), OutputVariable::U).unwrap();
        let masked = io
            .map_field_2d_masked(&sample_pois(), OutputVariable::U)
            .unwrap();
        assert_eq!(plain.len(), masked.len());

        // The one POI a 5x4 map keeps is at (0,0) with u = -1.
        assert_eq!(masked[0], -1.0);
        assert!(masked[1..].iter().all(|v| v.is_nan()), "{masked:?}");
        // And every cell the zero-filled field put a POI on is identical.
        for (i, (&p, &m)) in plain.iter().zip(masked.iter()).enumerate() {
            if m.is_nan() {
                assert_eq!(p, 0.0, "cell {i} is empty but the plain field is not");
            } else {
                assert_eq!(p, m, "cell {i} disagrees");
            }
        }
    }

    #[test]
    fn map_2d_matches_a_serial_reference_byte_for_byte() {
        // Enough rows that the parallel band machinery actually splits.
        let f = TempFile::new("map_big.csv");
        let (width, height) = (37, 500);
        let mut io = IO2D::new();
        io.set_size(width, height);

        let pois: Vec<Poi2D> = (0..height)
            .flat_map(|y| {
                (0..width).map(move |x| {
                    let mut p = Poi2D::new(x as f32, y as f32);
                    p.deformation.u = (x as f32).mul_add(0.25, -(y as f32) * 0.125);
                    p
                })
            })
            .collect();
        io.save_map_2d(f.path(), &pois, OutputVariable::U).unwrap();

        // Build the expected text with a plain serial loop.
        let mut expect = String::new();
        for y in 0..height {
            for x in 0..width {
                if x > 0 {
                    expect.push(',');
                }
                let v = (x as f32).mul_add(0.25, -(y as f32) * 0.125);
                expect.push_str(&format!("{v:.8}"));
            }
            expect.push_str(",\n");
        }
        assert_eq!(std::fs::read_to_string(f.path()).unwrap(), expect);
    }

    #[test]
    fn save_dense_map_checks_the_length() {
        let f = TempFile::new("dense.csv");
        let io = IO2D::new();
        let err = io
            .save_dense_map(f.path(), &[1.0, 2.0, 3.0], 2, 2)
            .unwrap_err();
        assert!(err.to_string().contains("4 are needed"), "{err}");
        io.save_dense_map(f.path(), &[1.0, 2.0, 3.0, 4.0], 2, 2)
            .unwrap();
        let text = std::fs::read_to_string(f.path()).unwrap();
        assert_eq!(text, "1.00000000,2.00000000,\n3.00000000,4.00000000,\n");
    }

    #[test]
    fn an_unsupported_map_variable_is_an_error_even_with_no_pois() {
        let f = TempFile::new("unsupported.csv");
        let mut io = IO2D::new();
        io.set_size(4, 4);
        // `w` does not exist on a 2D POI.  The reference silently writes no
        // file at all.
        let err = io
            .save_map_2d(f.path(), &[], OutputVariable::W)
            .unwrap_err()
            .to_string();
        assert!(err.contains("not defined for 2D POIs"), "{err}");
        assert!(!f.path().exists());
    }

    #[test]
    fn a_map_without_a_size_is_an_error() {
        let f = TempFile::new("nosize.csv");
        let err = IO2D::new()
            .save_map_2d(f.path(), &sample_pois(), OutputVariable::U)
            .unwrap_err()
            .to_string();
        assert!(err.contains("set_size"), "{err}");
    }

    #[test]
    fn map_2d_with_a_closure_can_express_anything() {
        let f = TempFile::new("closure.csv");
        let mut io = IO2D::new();
        io.set_size(12, 12);
        let pois = sample_pois();
        io.save_map_2d_with(f.path(), &pois, |p| p.strain.von_mises())
            .unwrap();
        let text = std::fs::read_to_string(f.path()).unwrap();
        assert_eq!(text.lines().count(), 12);
        // The (0,0) POI has exx = 0, eyy = 0, exy = 0.003 -> von Mises =
        // sqrt(2 * 0.003^2) = 0.0042426...
        let first = text.lines().next().unwrap();
        let v: f32 = first
            .trim_end_matches(',')
            .split(',')
            .next()
            .unwrap()
            .parse()
            .unwrap();
        assert!((v - 0.004_242_6).abs() < 1e-6, "{v}");
    }

    #[test]
    fn map_index_truncates_and_bounds_checks() {
        assert_eq!(map_index(0.0, 0.0, 10, 10), Some(0));
        assert_eq!(map_index(9.9, 9.9, 10, 10), Some(99));
        // Truncation, not rounding.
        assert_eq!(map_index(1.9, 0.0, 10, 10), Some(1));
        // Negative, out of range and non-finite all map to nothing.
        assert_eq!(map_index(-0.5, 0.0, 10, 10), None);
        assert_eq!(map_index(0.0, -0.5, 10, 10), None);
        assert_eq!(map_index(10.0, 0.0, 10, 10), None);
        assert_eq!(map_index(0.0, 10.0, 10, 10), None);
        assert_eq!(map_index(f32::NAN, 0.0, 10, 10), None);
        assert_eq!(map_index(0.0, f32::INFINITY, 10, 10), None);
    }

    #[test]
    fn stereo_table_round_trips_every_field() {
        let f = TempFile::new("table2ds.csv");
        let io = IO2D::new();
        let mut pois = Vec::new();
        for i in 0..4 {
            let mut p = StereoPoi::new(i as f32 * 7.0, i as f32 * 3.0);
            p.deformation = hicorr_core::poi::DisplacementVector3D {
                u: 0.1 * i as f32,
                v: -0.2 * i as f32,
                w: 0.3,
            };
            p.result = Result2DS {
                r1r2_zncc: 0.9,
                r1t1_zncc: 0.91,
                r2t2_zncc: 0.92,
                r1t2_zncc: 0.92,
                epipolar_residual: 0.12,
                r2_x: 1.0,
                r2_y: 2.0,
                t1_x: 3.0,
                t1_y: 4.0,
                t2_x: 5.0,
                t2_y: 6.0,
            };
            p.ref_coor = Point3D::new(1.5, -2.5, 3.5);
            p.tar_coor = Point3D::new(1.25, -2.25, 3.75);
            p.strain = StrainVector3D {
                exx: 0.01,
                eyy: 0.02,
                ezz: 0.03,
                exy: 0.04,
                eyz: 0.05,
                ezx: 0.06,
            };
            p.subset_radius = Point2D::new(20.0, 21.0);
            pois.push(p);
        }
        io.save_table_2ds(f.path(), &pois).unwrap();
        let back = io.load_table_2ds(f.path()).unwrap();
        assert_eq!(back.len(), pois.len());
        for (a, b) in pois.iter().zip(back.iter()) {
            // The epipolar residual is the one field that does not survive the
            // round trip, and deliberately: it is a per-frame diagnostic, not a
            // column of the original implementation's layout, and adding one would stop this reader
            // from reading the original implementation's files. It comes back
            // as "not measured" rather than as a zero, because a zero residual
            // is a *claim* -- that the correspondence sits exactly on its
            // epipolar line -- and a file cannot make it.
            assert!(
                b.result.epipolar_residual.is_nan(),
                "a residual read back from disk must not look measured"
            );
            // The position uncertainty is the second field with the same
            // problem, and for the same reason: it is not a column of the
            // layout, so a file cannot carry it, and it comes back as `NaN`.
            assert!(
                b.position_sigma.iter().all(|v| v.is_nan()),
                "a sigma read back from disk must not look measured"
            );
            // Compared field by field with the untabulated fields normalised
            // away, because `PartialEq` on a struct holding a `NaN` is false
            // even when both sides hold the same `NaN` -- which is exactly what
            // "not measured" is.
            let mut expected = a.clone();
            expected.result.epipolar_residual = 0.0;
            expected.position_sigma = [0.0; 3];
            let mut actual = b.clone();
            actual.result.epipolar_residual = 0.0;
            actual.position_sigma = [0.0; 3];
            assert_eq!(expected, actual);
        }

        let text = std::fs::read_to_string(f.path()).unwrap();
        let header = text.lines().next().unwrap();
        assert_eq!(
            header.trim_end_matches(',').split(',').count(),
            TABLE2DS_COLUMNS
        );
        assert!(header.starts_with("x,y,u,v,w,r1r2 ZNCC,r1t1 ZNCC,r1t2 ZNCC,"));
        assert!(header.contains("ref_x,ref_y,ref_z,tar_x,tar_y,tar_z,"));
        assert!(header.ends_with("subset_rx,subset_ry,"));
    }

    #[test]
    fn stereo_map_can_plot_the_stereo_zncc() {
        let f = TempFile::new("map2ds.csv");
        let mut io = IO2D::new();
        io.set_size(4, 4);
        let mut p = StereoPoi::new(1.0, 1.0);
        p.result.r1r2_zncc = 0.75;
        p.result.r1t1_zncc = 0.5;
        io.save_map_2ds(f.path(), &[p], OutputVariable::ZnccR1R2)
            .unwrap();
        let text = std::fs::read_to_string(f.path()).unwrap();
        assert_eq!(
            text.lines().nth(1).unwrap(),
            "0.00000000,0.75000000,0.00000000,0.00000000,"
        );
    }

    #[test]
    fn calibration_round_trips() {
        let f = TempFile::new("calib.csv");
        let io = IO2D::new();
        let mut calib = CalibrationFile::default();
        for i in 0..CALIBRATION_INTRINSICS {
            calib.cam1_intrinsics[i] = i as f32 + 0.5;
            calib.cam2_intrinsics[i] = -(i as f32) - 0.25;
        }
        for i in 0..CALIBRATION_EXTRINSICS {
            calib.cam1_extrinsics[i] = 100.0 + i as f32;
            calib.cam2_extrinsics[i] = -100.0 - i as f32;
        }
        io.save_calibration(f.path(), &calib).unwrap();
        let back = io.load_calibration(f.path()).unwrap();
        assert_eq!(back, calib);
    }

    #[test]
    fn a_truncated_calibration_file_is_an_error() {
        let f = TempFile::new("short_calib.csv");
        let mut text = String::from("parameter,cam1,cam2\n");
        for _ in 0..5 {
            text.push_str("fx,1.0,1.0\n");
        }
        std::fs::write(f.path(), text).unwrap();
        let err = IO2D::new()
            .load_calibration(f.path())
            .unwrap_err()
            .to_string();
        assert!(err.contains("13 intrinsic rows"), "{err}");
    }

    /// A calibration row with a missing camera-2 value used to leave the
    /// coefficient at zero and carry on.  It must be an error.
    #[test]
    fn a_calibration_row_with_a_missing_value_is_an_error() {
        let f = TempFile::new("partial_calib.csv");
        std::fs::write(f.path(), "parameter,cam1,cam2\nfx,1.0,\nfy,1.0,1.0\n").unwrap();
        let err = IO2D::new()
            .load_calibration(f.path())
            .unwrap_err()
            .to_string();
        assert!(err.contains("expected 3 columns"), "{err}");
    }

    #[test]
    fn a_custom_delimiter_round_trips() {
        let f = TempFile::new("tabbed.csv");
        let mut io = IO2D::new();
        io.set_delimiter(Delimiter::tab());
        let pois = sample_pois();
        io.save_table_2d(f.path(), &pois).unwrap();
        let text = std::fs::read_to_string(f.path()).unwrap();
        assert!(text.lines().next().unwrap().starts_with("x\ty\tu\t"));
        let back = io.load_table_2d(f.path()).unwrap();
        for (a, b) in pois.iter().zip(back.iter()) {
            let mut expected = *a;
            strip_gradients(&mut expected);
            assert_eq!(&expected, b);
        }
    }

    #[test]
    fn crlf_and_a_stray_final_newline_are_tolerated() {
        let f = TempFile::new("crlf.csv");
        std::fs::write(
            f.path(),
            "x,y,u,v,u0,v0,ZNCC,iteration,convergence,feature,exx,eyy,exy,rx,ry\r\n\
             1,2,3,4,5,6,7,8,9,10,11,12,13,14,15\r\n\r\n",
        )
        .unwrap();
        let back = IO2D::new().load_table_2d(f.path()).unwrap();
        assert_eq!(back.len(), 1);
        assert_eq!(back[0].location, Point2D::new(1.0, 2.0));
    }

    /// A POI count in the tens of thousands is the realistic upper end for a 2D
    /// run; the round trip has to stay faithful at that size.
    ///
    /// "Faithful" is magnitude-dependent, because 8 fixed decimals is not a
    /// fixed number of *significant* digits:
    ///
    /// * `|v| >= 1` keeps at least nine significant digits, so the round trip is
    ///   bit-exact.
    /// * `|v| < 1` loses digits.  The total error has two parts: the decimal
    ///   rounding (`<= 0.5e-8`) and the second rounding when the string is
    ///   parsed back to the nearest `f32` (`<= 0.5 ulp`, about `|v| * 6e-8`).
    ///   A single constant bound would be wrong for one end of the range or the
    ///   other.
    #[test]
    fn a_large_table_round_trips_within_the_rounding_bound() {
        let f = TempFile::new("large.csv");
        let io = IO2D::new();
        let pois: Vec<Poi2D> = (0..20_000)
            .map(|i| {
                let mut p = Poi2D::new((i % 500) as f32, (i / 500) as f32);
                p.deformation.u = (i as f32).sin() * 10.0;
                p.deformation.v = (i as f32).cos() * 10.0;
                p.result.zncc = 0.9 + (i % 100) as f32 * 0.001;
                p.subset_radius = Point2D::new(20.0, 20.0);
                p
            })
            .collect();
        io.save_table_2d(f.path(), &pois).unwrap();
        let back = io.load_table_2d(f.path()).unwrap();
        assert_eq!(back.len(), pois.len());

        let mut saw_a_loss = false;
        for (a, b) in pois.iter().zip(back.iter()) {
            // Locations are small integers, so they must be untouched.
            assert_eq!(a.location, b.location);
            for (x, y) in [
                (a.deformation.u, b.deformation.u),
                (a.deformation.v, b.deformation.v),
                (a.result.zncc, b.result.zncc),
            ] {
                // Compare in f64: the difference of two nearby f32 values is
                // itself rounded, which would eat the margin at the bound.
                let error = (x as f64 - y as f64).abs();
                if x.abs() >= 1.0 {
                    assert_eq!(x, y, "|v| >= 1 must round-trip exactly");
                } else {
                    let bound = 0.5e-8 + x.abs() as f64 * 6e-8;
                    assert!(error <= bound, "{x} vs {y}: {error} > {bound}");
                    if error > 0.0 {
                        saw_a_loss = true;
                    }
                }
            }
        }
        // Sub-unit values really do lose digits here, so the bound above is
        // doing work rather than passing trivially.
        assert!(
            saw_a_loss,
            "the fixture never lost a digit; test is too easy"
        );
    }

    /// [`NumberFormat::Shortest`] is the lossless answer, for every magnitude.
    ///
    /// This is the documented way out of the trap that the test above pins
    /// down: strain magnitudes sit around `1e-4`, where no practical fixed
    /// precision keeps nine significant digits, but the shortest round-trip
    /// form always does.
    #[test]
    fn shortest_precision_round_trips_every_poi_field() {
        let f = TempFile::new("precise.csv");
        let mut io = IO2D::new();
        io.set_number_format(NumberFormat::Shortest);
        let pois: Vec<Poi2D> = (0..500)
            .map(|i| {
                let mut p = Poi2D::new(i as f32, 0.0);
                // Strain-sized values, which is where Fixed(8) fails.
                p.deformation.u = (i as f32).sin() * 1e-4;
                p.deformation.v = (i as f32).cos() * 1e-6;
                p.strain.exx = (i as f32).sin() * 1e-4;
                p.strain.eyy = (i as f32).cos() * 1e-6;
                p.strain.exy = 1.0 / (i as f32 + 3.0);
                p.result.zncc = 0.9 + (i % 97) as f32 * 0.001;
                p.result.convergence = 1e-9 * (i as f32 + 1.0);
                p
            })
            .collect();
        io.save_table_2d(f.path(), &pois).unwrap();
        let back = io.load_table_2d(f.path()).unwrap();
        assert_eq!(back.len(), pois.len());
        for (a, b) in pois.iter().zip(back.iter()) {
            assert_eq!(a, b, "at ({}, {})", a.location.x, a.location.y);
        }
    }

    /// The conversions between the reference layout and the document form.
    ///
    /// In their own module because they are behind the `stereo` feature, and a
    /// test that only compiles in one configuration is a test that breaks the
    /// other one.
    #[cfg(feature = "stereo")]
    mod documents {
        use crate::io2d::{CalibrationFile, CALIBRATION_INTRINSICS};
        use hicorr_stereo::calib_file::{CalibrationDocument, CameraRecord};
        use hicorr_stereo::calibration::{CameraExtrinsics, CameraIntrinsics};
        use hicorr_stereo::stereo_solve::relative_pose;

        /// A plausible intrinsic vector, `fx fy fs cx cy k1..k6 p1 p2`.
        fn intrinsics() -> [f32; CALIBRATION_INTRINSICS] {
            [
                1400.0, 1400.0, 0.0, 320.0, 240.0, -0.12, 0.02, 0.0, 0.0, 0.0, 0.0, 0.001, -0.001,
            ]
        }

        /// A second intrinsic vector, different in every slot that matters.
        fn other_intrinsics() -> [f32; CALIBRATION_INTRINSICS] {
            let mut out = intrinsics();
            out[0] = 1380.0;
            out[1] = 1381.0;
            out[3] = 318.0;
            out[4] = 242.0;
            out[5] = -0.11;
            out
        }

        /// A calibration file with both cameras somewhere real.
        fn a_rig() -> CalibrationFile {
            CalibrationFile {
                cam1_intrinsics: intrinsics(),
                cam2_intrinsics: other_intrinsics(),
                cam1_extrinsics: [10.0, -4.0, 500.0, 0.2, -0.15, 0.05],
                cam2_extrinsics: [70.0, 8.0, 512.0, 0.22, -0.13, 0.04],
            }
        }

        #[test]
        fn the_document_form_of_a_calibration_file_derives_the_relative_pose() {
            // The reference layout has a pose per camera and no `R`/`T` pair, so
            // the document's relative pose is computed from the two -- and the
            // only place to check that is against the crate's own expression.
            let file = a_rig();
            let document = file.into_document((640, 480));
            assert_eq!(document.image_size, (640, 480));

            let (rotation, translation) = relative_pose(
                &CameraExtrinsics::from_array(file.cam1_extrinsics),
                &CameraExtrinsics::from_array(file.cam2_extrinsics),
            );
            let relative = document.relative.expect("a two-camera file is a rig");
            assert_eq!(relative.rotation, rotation);
            assert_eq!(relative.translation, translation);
            // And it really is a rigid transform: a reflection or a scaled
            // matrix here would triangulate to plausible-looking wrong points.
            relative.validate().expect("a rigid transform");
        }

        #[test]
        fn a_camera_1_away_from_the_origin_is_not_a_plain_translation_difference() {
            // `t = t2 - t1` is the simplification to watch for.  It gives a
            // baseline whose direction is right only when the cameras are
            // parallel, and no residual in the file shows it -- which is why
            // this asserts on the size of the mistake rather than on the value.
            let file = a_rig();
            let naive = [
                file.cam2_extrinsics[0] - file.cam1_extrinsics[0],
                file.cam2_extrinsics[1] - file.cam1_extrinsics[1],
                file.cam2_extrinsics[2] - file.cam1_extrinsics[2],
            ];

            let relative = file
                .into_document((640, 480))
                .relative
                .expect("a two-camera file is a rig");
            let gap = (0..3)
                .map(|i| (relative.translation[i] - naive[i]).abs())
                .fold(0.0f32, f32::max);
            assert!(
                gap > 1.0,
                "the plain difference is within {gap} mm of the answer, so this \
                 fixture cannot tell the two apart"
            );
        }

        #[test]
        fn a_calibration_file_carries_no_quality_block() {
            // `None` rather than a zeroed one: this layout does not record how
            // well it fitted, and an `rms` of zero reads as a perfect
            // calibration instead of as an unknown one.
            let document = a_rig().into_document((640, 480));
            assert!(document.quality.is_none());
        }

        #[test]
        fn the_reference_layout_round_trips_through_the_document() {
            // Whole-struct equality against a hand-written fixture, so a
            // coefficient that is dropped or reordered on the way through is
            // caught by the value rather than by a count.  The fixture's slots
            // are all distinct for that reason.
            let file = a_rig();
            let back = CalibrationFile::from_document(&file.into_document((640, 480)));
            assert_eq!(back, file, "a coefficient changed on the way through");
        }

        #[test]
        fn a_single_camera_document_has_no_second_camera_to_write() {
            // A single-camera document is the normal shape for a file solved
            // from one camera, and the reference layout has no way to say
            // "there is only one" -- so the second block is the default camera,
            // not the first one duplicated.  Duplicating would produce a file
            // that reads as a rig of two cameras in the same place, which
            // triangulates every point to infinity.
            let document = CalibrationDocument {
                image_size: (640, 480),
                first: CameraRecord {
                    intrinsics: CameraIntrinsics::from_array(intrinsics()),
                    extrinsics: CameraExtrinsics::from_array([3.0, 4.0, 5.0, 0.1, 0.2, 0.3]),
                },
                second: None,
                relative: None,
                quality: None,
                target_distance: None,
            };

            let file = CalibrationFile::from_document(&document);
            assert_eq!(file.cam1_intrinsics, intrinsics());
            assert_eq!(
                file.cam2_intrinsics,
                CameraIntrinsics::new().as_array(),
                "the missing camera must not be a copy of camera 1"
            );
            assert_eq!(file.cam2_extrinsics, CameraExtrinsics::new().as_array());
        }
    }
}
