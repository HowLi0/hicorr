//! The volumetric CSV and binary layer, equivalent to the original implementation's `IO3D`.
//!
//! Column layouts match `oc_io.cpp`.  Two notes on the reference's behaviour
//! that this module does not copy:
//!
//! * `IO3D`'s delimiter is default-constructed to the **empty string** in the
//!   reference, so every `IO3D` user has to remember `setDelimiter(",")` or the
//!   output is written with no separators at all.  Here it defaults to comma
//!   like `IO2D`.
//! * `saveMap3D` returns early -- before the output stream is opened -- when the
//!   requested variable does not exist for a 3D POI, so the call produces no
//!   file and no message.  Here it is an error.

use std::path::Path;

use rayon::prelude::*;

use hicorr_core::error::{CorrError, Result};
use hicorr_core::poi::{Poi3D, Result3D, StrainVector3D};
use hicorr_core::point::Point3D;

use crate::csv::{
    self, CsvReader, CsvWriter, Delimiter, NumberFormat, TableOptions, POINT_PRECISION,
};
use crate::variable::OutputVariable;

/// Number of columns in a `save_table_3d` row.
pub const TABLE3D_COLUMNS: usize = 31;
/// Number of `f32` values written per POI by the binary matrix format.
pub const MATRIX_BIN_STRIDE: usize = 8;
/// Number of `i32` values in the binary matrix header.
pub const MATRIX_BIN_HEADER: usize = 4;

/// Format settings for volumetric output.
///
/// Defaults match `IO2D`'s, which is *not* what the reference does -- see the
/// module docs.
#[derive(Debug, Clone, PartialEq)]
pub struct IO3DConfig {
    /// Column separator.
    pub delimiter: Delimiter,
    /// Volume size in voxels: `dim_x` is the fastest axis.
    pub dim_x: usize,
    /// Volume size along `y`.
    pub dim_y: usize,
    /// Volume size along `z`; also the number of slices in a map.
    pub dim_z: usize,
    /// How floats are rendered in tables and maps.
    ///
    /// Defaults to `Fixed(8)`, the reference's precision.  Note that this is
    /// lossy for small values such as strains; see
    /// [`IO2D::save_table_2d`](crate::io2d::IO2D::save_table_2d) for the
    /// explanation and for [`NumberFormat::Shortest`].
    pub number_format: NumberFormat,
    /// Emit the delimiter after the last column of a row.
    pub trailing_delimiter: bool,
    /// Start the file with a row of column names.  See [`TableOptions`].
    pub header: bool,
}

impl Default for IO3DConfig {
    fn default() -> Self {
        IO3DConfig {
            delimiter: Delimiter::default(),
            dim_x: 0,
            dim_y: 0,
            dim_z: 0,
            number_format: NumberFormat::default(),
            trailing_delimiter: true,
            header: true,
        }
    }
}

/// Reads and writes volumetric DIC data in the original implementation's layouts.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct IO3D {
    config: IO3DConfig,
}

impl IO3D {
    /// A reader/writer with the documented defaults.
    pub fn new() -> Self {
        Self::default()
    }

    /// A reader/writer for a volume of the given size.
    pub fn with_size(dim_x: usize, dim_y: usize, dim_z: usize) -> Self {
        let mut io = Self::new();
        io.set_size(dim_x, dim_y, dim_z);
        io
    }

    // -- settings ----------------------------------------------------------

    /// Replace the whole configuration.
    pub fn set_config(&mut self, config: IO3DConfig) -> &mut Self {
        self.config = config;
        self
    }

    /// The current configuration.
    pub fn config(&self) -> &IO3DConfig {
        &self.config
    }

    /// Set the column separator.
    pub fn set_delimiter(&mut self, d: Delimiter) -> &mut Self {
        self.config.delimiter = d;
        self
    }

    /// Set the volume size used to lay out dense maps.
    pub fn set_size(&mut self, dim_x: usize, dim_y: usize, dim_z: usize) -> &mut Self {
        self.config.dim_x = dim_x;
        self.config.dim_y = dim_y;
        self.config.dim_z = dim_z;
        self
    }

    /// Set the number of decimal places.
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
    /// See [`crate::IO2D::set_table_options`]; the volumetric writer shares the
    /// same three settings and the same type, so a caller switching a project
    /// between 2D and volumetric does not have to switch option types.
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

    /// Volume size along `x`.
    #[inline]
    pub fn dim_x(&self) -> usize {
        self.config.dim_x
    }
    /// Volume size along `y`.
    #[inline]
    pub fn dim_y(&self) -> usize {
        self.config.dim_y
    }
    /// Volume size along `z`.
    #[inline]
    pub fn dim_z(&self) -> usize {
        self.config.dim_z
    }

    /// The column separator.
    #[inline]
    pub fn delimiter(&self) -> &Delimiter {
        &self.config.delimiter
    }

    fn writer(&self, path: impl AsRef<Path>) -> Result<CsvWriter> {
        Ok(CsvWriter::create(path)?
            .delimiter(self.config.delimiter.clone())
            .number_format(self.config.number_format)
            .trailing_delimiter(self.config.trailing_delimiter)
            .write_header(self.config.header))
    }

    // -- POI coordinates ---------------------------------------------------

    /// Read a list of `(x, y, z)` coordinates.
    ///
    /// A malformed row is an error here.  The reference wraps this parse in
    /// `else` around the `position2 == npos` test, so a line with no delimiter
    /// at all is *silently skipped* -- a POI quietly disappears.
    pub fn load_point_3d(&self, path: impl AsRef<Path>) -> Result<Vec<Point3D>> {
        let body = csv::read_to_string(path)?;
        let mut r = CsvReader::new(&body, self.config.delimiter.as_str());
        let mut out = Vec::new();
        let mut buf = Vec::new();
        while r.next_row_into(&mut buf) {
            let line = r.line_number();
            if buf.len() < 3 {
                return Err(CorrError::Csv {
                    line,
                    message: format!("expected 3 columns (x, y, z), found {}", buf.len()),
                });
            }
            out.push(Point3D::new(
                csv::parse_f32(buf[0], line)?,
                csv::parse_f32(buf[1], line)?,
                csv::parse_f32(buf[2], line)?,
            ));
        }
        Ok(out)
    }

    /// Write a list of coordinates at precision 4, as the reference does.
    pub fn save_point_3d(&self, path: impl AsRef<Path>, points: &[Point3D]) -> Result<()> {
        let mut w = self.writer(path)?.precision(POINT_PRECISION);
        w.header(&["x", "y", "z"])?;
        for p in points {
            w.float_field(p.x)
                .float_field(p.y)
                .float_field(p.z)
                .end_row()?;
        }
        w.finish()
    }

    // -- result tables -----------------------------------------------------

    /// Read a volumetric result table.
    ///
    /// Columns: `x y z u v w u0 v0 w0 ZNCC iteration convergence feature` then
    /// the nine displacement gradients `ux uy uz vx vy vz wx wy wz` then
    /// `exx eyy ezz exy eyz ezx` then `subset_rx subset_ry subset_rz` -- the
    /// inverse of [`Self::save_table_3d`].
    pub fn load_table_3d(&self, path: impl AsRef<Path>) -> Result<Vec<Poi3D>> {
        let body = csv::read_to_string(path)?;
        let mut r = CsvReader::new(&body, self.config.delimiter.as_str());
        let mut out = Vec::new();
        let mut buf = Vec::new();
        while r.next_row_into(&mut buf) {
            let line = r.line_number();
            if buf.len() < TABLE3D_COLUMNS {
                return Err(CorrError::Csv {
                    line,
                    message: format!("expected {TABLE3D_COLUMNS} columns, found {}", buf.len()),
                });
            }
            let f = |i: usize| csv::parse_f32(buf[i], line);
            let mut poi = Poi3D::new(f(0)?, f(1)?, f(2)?);
            poi.deformation.u = f(3)?;
            poi.deformation.v = f(4)?;
            poi.deformation.w = f(5)?;
            poi.result = Result3D {
                u0: f(6)?,
                v0: f(7)?,
                w0: f(8)?,
                zncc: f(9)?,
                iteration: f(10)?,
                convergence: f(11)?,
                feature: f(12)?,
            };
            poi.deformation.ux = f(13)?;
            poi.deformation.uy = f(14)?;
            poi.deformation.uz = f(15)?;
            poi.deformation.vx = f(16)?;
            poi.deformation.vy = f(17)?;
            poi.deformation.vz = f(18)?;
            poi.deformation.wx = f(19)?;
            poi.deformation.wy = f(20)?;
            poi.deformation.wz = f(21)?;
            poi.strain = StrainVector3D {
                exx: f(22)?,
                eyy: f(23)?,
                ezz: f(24)?,
                exy: f(25)?,
                eyz: f(26)?,
                ezx: f(27)?,
            };
            poi.subset_radius = Point3D::new(f(28)?, f(29)?, f(30)?);
            out.push(poi);
        }
        Ok(out)
    }

    /// Write a volumetric result table -- the inverse of
    /// [`Self::load_table_3d`].
    pub fn save_table_3d(&self, path: impl AsRef<Path>, pois: &[Poi3D]) -> Result<()> {
        let mut w = self.writer(path)?;
        w.header(&[
            "x",
            "y",
            "z",
            "u",
            "v",
            "w",
            "u0",
            "v0",
            "w0",
            "ZNCC",
            "iteration",
            "convergence",
            "feature",
            "ux",
            "uy",
            "uz",
            "vx",
            "vy",
            "vz",
            "wx",
            "wy",
            "wz",
            "exx",
            "eyy",
            "ezz",
            "exy",
            "eyz",
            "ezx",
            "subset_rx",
            "subset_ry",
            "subset_rz",
        ])?;
        for p in pois {
            w.float_field(p.location.x)
                .float_field(p.location.y)
                .float_field(p.location.z);
            w.float_field(p.deformation.u)
                .float_field(p.deformation.v)
                .float_field(p.deformation.w);
            w.float_field(p.result.u0)
                .float_field(p.result.v0)
                .float_field(p.result.w0);
            w.float_field(p.result.zncc);
            w.float_field(p.result.iteration);
            w.float_field(p.result.convergence);
            w.float_field(p.result.feature);
            w.float_field(p.deformation.ux)
                .float_field(p.deformation.uy)
                .float_field(p.deformation.uz);
            w.float_field(p.deformation.vx)
                .float_field(p.deformation.vy)
                .float_field(p.deformation.vz);
            w.float_field(p.deformation.wx)
                .float_field(p.deformation.wy)
                .float_field(p.deformation.wz);
            w.float_fields(p.strain.as_array());
            w.float_field(p.subset_radius.x)
                .float_field(p.subset_radius.y)
                .float_field(p.subset_radius.z);
            w.end_row()?;
        }
        w.finish()
    }

    // -- dense maps --------------------------------------------------------

    /// Write a dense volume map of one scalar.
    ///
    /// Layout: `dim_z` slices; each slice is `dim_y` lines of `dim_x` values,
    /// and every slice is followed by a blank line -- exactly the reference's
    /// loop nest.  POIs land at `(trunc(z), trunc(y), trunc(x))`; those outside
    /// the volume are skipped rather than indexed unchecked.
    pub fn save_map_3d(
        &self,
        path: impl AsRef<Path>,
        pois: &[Poi3D],
        variable: OutputVariable,
    ) -> Result<()> {
        let field = self.map_field_3d(pois, variable)?;
        let (dx, dy, dz) = (self.config.dim_x, self.config.dim_y, self.config.dim_z);
        self.save_dense_map(path, &field, dx, dy, dz)
    }

    /// Build the dense `dim_x * dim_y * dim_z` field that [`IO3D::save_map_3d`]
    /// writes, without writing it.
    ///
    /// The field is `z`-major: `[(z * dim_y + y) * dim_x + x]`.  Zero
    /// everywhere no POI landed.
    pub fn map_field_3d(&self, pois: &[Poi3D], variable: OutputVariable) -> Result<Vec<f32>> {
        if variable.value_of_3d(&Poi3D::new(0.0, 0.0, 0.0)).is_none() {
            return Err(CorrError::Other(format!(
                "`{variable}` (code {}) is not defined for 3D POIs",
                variable.code()
            )));
        }
        self.fill_from_pois_3d(pois, |p| variable.value_of_3d(p))
    }

    /// Write a dense volume map of an arbitrary scalar derived from each POI.
    pub fn save_map_3d_with<F>(
        &self,
        path: impl AsRef<Path>,
        pois: &[Poi3D],
        value: F,
    ) -> Result<()>
    where
        F: Fn(&Poi3D) -> f32 + Sync,
    {
        let field = self.map_field_3d_with(pois, value)?;
        let (dx, dy, dz) = (self.config.dim_x, self.config.dim_y, self.config.dim_z);
        self.save_dense_map(path, &field, dx, dy, dz)
    }

    /// The [`IO3D::save_map_3d_with`] counterpart of [`IO3D::map_field_3d`].
    pub fn map_field_3d_with<F>(&self, pois: &[Poi3D], value: F) -> Result<Vec<f32>>
    where
        F: Fn(&Poi3D) -> f32 + Sync,
    {
        self.fill_from_pois_3d(pois, |p| Some(value(p)))
    }

    /// Scatter POI values into a fresh volume of the configured size.
    fn fill_from_pois_3d<F>(&self, pois: &[Poi3D], value: F) -> Result<Vec<f32>>
    where
        F: Fn(&Poi3D) -> Option<f32> + Sync,
    {
        self.fill_dense_map(|map, dims| {
            for p in pois {
                if let (Some(idx), Some(v)) = (
                    volume_index(p.location.x, p.location.y, p.location.z, dims),
                    value(p),
                ) {
                    map[idx] = v;
                }
            }
        })
    }

    /// Write a dense volume from an already-computed `z`-major field.
    ///
    /// `field` is indexed `[(z * dim_y + y) * dim_x + x]`.
    pub fn save_dense_map(
        &self,
        path: impl AsRef<Path>,
        field: &[f32],
        dim_x: usize,
        dim_y: usize,
        dim_z: usize,
    ) -> Result<()> {
        let expected = dim_x.saturating_mul(dim_y).saturating_mul(dim_z);
        if field.len() != expected {
            return Err(CorrError::Other(format!(
                "field has {} values but {dim_x} x {dim_y} x {dim_z} = {expected} are needed",
                field.len()
            )));
        }
        let mut w = self.writer(path)?;
        self.write_slices(&mut w, field, (dim_x, dim_y, dim_z))?;
        w.finish()
    }

    /// Allocate a zeroed volume of the configured size and fill it.
    fn fill_dense_map<F>(&self, fill: F) -> Result<Vec<f32>>
    where
        F: FnOnce(&mut [f32], (usize, usize, usize)),
    {
        let dims = (self.config.dim_x, self.config.dim_y, self.config.dim_z);
        if dims.0 == 0 || dims.1 == 0 || dims.2 == 0 {
            return Err(CorrError::Other(format!(
                "volume size is {} x {} x {}; call IO3D::set_size before writing a map",
                dims.0, dims.1, dims.2
            )));
        }
        let mut map = vec![0.0f32; dims.0 * dims.1 * dims.2];
        fill(&mut map, dims);
        Ok(map)
    }

    /// Format and write the volume, one slice group at a time.
    ///
    /// Slices are formatted concurrently and written in order.  As with the 2D
    /// writer, only a bounded number of slices is in flight at once: a
    /// 500-voxel-cube is over a gigabyte of text, so buffering the whole thing
    /// before writing is not an option.
    fn write_slices<W: std::io::Write>(
        &self,
        w: &mut CsvWriter<W>,
        map: &[f32],
        (dim_x, dim_y, dim_z): (usize, usize, usize),
    ) -> Result<()> {
        if dim_x == 0 || dim_y == 0 || dim_z == 0 {
            return Ok(());
        }
        let delimiter = self.config.delimiter.as_str();
        let format = self.config.number_format;
        let trailing = self.config.trailing_delimiter;
        let row_capacity = dim_x.saturating_mul(format.decimals().saturating_add(4));
        let slice_capacity = row_capacity.saturating_mul(dim_y).saturating_add(1);

        let threads = rayon::current_num_threads().max(1);
        let group_slices = threads.max(1);

        let format_slice = |z: usize| {
            let mut buf = Vec::with_capacity(slice_capacity);
            let base = z * dim_y;
            for y in 0..dim_y {
                let row = &map[(base + y) * dim_x..(base + y + 1) * dim_x];
                csv::push_row(&mut buf, row, delimiter, format, trailing);
            }
            // The reference emits a blank line between slices.
            buf.push(b'\n');
            buf
        };

        let mut group_start = 0;
        while group_start < dim_z {
            let group_end = (group_start + group_slices).min(dim_z);
            let slices: Vec<Vec<u8>> = (group_start..group_end)
                .collect::<Vec<_>>()
                .into_par_iter()
                .map(format_slice)
                .collect();
            for slice in &slices {
                w.write_bytes(slice)?;
            }
            group_start = group_end;
        }
        Ok(())
    }

    // -- binary matrix -----------------------------------------------------

    /// Write the compact binary POI matrix.
    ///
    /// Layout, matching `IO3D::saveMatrixBin`: a 16-byte header of four `i32`
    /// values (`count`, `dim_x`, `dim_y`, `dim_z`), then `count` records of
    /// eight `f32` values (`x y z u v w zncc convergence`).
    ///
    /// Written little-endian.  The reference dumps native-endian bytes, which
    /// on every platform the original implementation actually builds for is little-endian too, so
    /// the files interoperate -- but pinning the order here means the format
    /// does not change if the library is ever built for a big-endian target.
    pub fn save_matrix_bin(&self, path: impl AsRef<Path>, pois: &[Poi3D]) -> Result<()> {
        use std::io::Write;

        let path = path.as_ref();
        let file = std::fs::File::create(path)
            .map_err(|e| CorrError::Other(format!("cannot create {}: {e}", path.display())))?;
        let mut out = std::io::BufWriter::with_capacity(csv::DEFAULT_BUFFER, file);

        let count = i32::try_from(pois.len()).map_err(|_| {
            CorrError::Other(format!(
                "{} POIs does not fit the format's i32 count",
                pois.len()
            ))
        })?;
        let header = [
            count,
            i32::try_from(self.config.dim_x).unwrap_or(i32::MAX),
            i32::try_from(self.config.dim_y).unwrap_or(i32::MAX),
            i32::try_from(self.config.dim_z).unwrap_or(i32::MAX),
        ];
        for v in header {
            out.write_all(&v.to_le_bytes())?;
        }
        for p in pois {
            let record = [
                p.location.x,
                p.location.y,
                p.location.z,
                p.deformation.u,
                p.deformation.v,
                p.deformation.w,
                p.result.zncc,
                p.result.convergence,
            ];
            for v in record {
                out.write_all(&v.to_le_bytes())?;
            }
        }
        out.flush()?;
        Ok(())
    }

    /// Read the compact binary POI matrix.
    ///
    /// The header's dimensions come back in [`MatrixBin`] rather than being
    /// stored on the reader, so two files of different sizes can be read with
    /// one instance.
    pub fn load_matrix_bin(&self, path: impl AsRef<Path>) -> Result<MatrixBin> {
        let path = path.as_ref();
        let bytes = std::fs::read(path)
            .map_err(|e| CorrError::Other(format!("cannot read {}: {e}", path.display())))?;

        let header_bytes = MATRIX_BIN_HEADER * 4;
        if bytes.len() < header_bytes {
            return Err(CorrError::Other(format!(
                "{} is {} bytes, too short for a {header_bytes}-byte header",
                path.display(),
                bytes.len()
            )));
        }
        let int_at = |i: usize| {
            let b = &bytes[i * 4..(i + 1) * 4];
            i32::from_le_bytes([b[0], b[1], b[2], b[3]])
        };
        let count = int_at(0);
        let dim = (int_at(1), int_at(2), int_at(3));
        if count < 0 || dim.0 < 0 || dim.1 < 0 || dim.2 < 0 {
            return Err(CorrError::Other(format!(
                "{}: header has a negative field (count {count}, dims {dim:?})",
                path.display()
            )));
        }
        let count = count as usize;

        let needed = header_bytes + count * MATRIX_BIN_STRIDE * 4;
        if bytes.len() < needed {
            return Err(CorrError::Other(format!(
                "{} holds {} bytes but a {count}-POI matrix needs {needed}",
                path.display(),
                bytes.len()
            )));
        }

        let float_at = |i: usize| {
            let b = &bytes[i * 4..(i + 1) * 4];
            f32::from_le_bytes([b[0], b[1], b[2], b[3]])
        };
        let base = MATRIX_BIN_HEADER;
        let mut pois = Vec::with_capacity(count);
        for i in 0..count {
            let o = base + i * MATRIX_BIN_STRIDE;
            let mut p = Poi3D::new(float_at(o), float_at(o + 1), float_at(o + 2));
            p.deformation.u = float_at(o + 3);
            p.deformation.v = float_at(o + 4);
            p.deformation.w = float_at(o + 5);
            p.result.zncc = float_at(o + 6);
            p.result.convergence = float_at(o + 7);
            pois.push(p);
        }

        Ok(MatrixBin {
            dim_x: dim.0 as usize,
            dim_y: dim.1 as usize,
            dim_z: dim.2 as usize,
            pois,
        })
    }
}

/// The contents of a binary POI matrix.
#[derive(Debug, Clone, PartialEq)]
pub struct MatrixBin {
    /// Volume size recorded in the header.
    pub dim_x: usize,
    /// Volume size recorded in the header.
    pub dim_y: usize,
    /// Volume size recorded in the header.
    pub dim_z: usize,
    /// The POIs.  Only `location`, `deformation.{u,v,w}`, `result.zncc` and
    /// `result.convergence` are carried by the format; every other field is
    /// left at its default.
    pub pois: Vec<Poi3D>,
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// The voxel a POI lands in, or `None` if it is outside the volume.
///
/// Truncates toward zero for positive coordinates, matching the reference's
/// `(int)` cast.  Negative and non-finite coordinates are rejected before the
/// cast, for the reasons given on [`crate::io2d::map_index`]: the reference's
/// `(int)(-0.5)` is `0`, which aliases an out-of-volume POI onto the first
/// voxel.
#[inline]
pub fn volume_index(
    x: f32,
    y: f32,
    z: f32,
    (dim_x, dim_y, dim_z): (usize, usize, usize),
) -> Option<usize> {
    if !(x.is_finite() && y.is_finite() && z.is_finite()) || x < 0.0 || y < 0.0 || z < 0.0 {
        return None;
    }
    let (cx, cy, cz) = (x as usize, y as usize, z as usize);
    if cx >= dim_x || cy >= dim_y || cz >= dim_z {
        return None;
    }
    Some((cz * dim_y + cy) * dim_x + cx)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static NEXT: AtomicUsize = AtomicUsize::new(0);

    struct TempFile(std::path::PathBuf);

    impl TempFile {
        fn new(name: &str) -> Self {
            let mut p = std::env::temp_dir();
            p.push(format!(
                "hicorr-io3d-{}-{}-{name}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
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

    fn sample_pois() -> Vec<Poi3D> {
        let mut out = Vec::new();
        for k in 0..2 {
            for j in 0..3 {
                for i in 0..2 {
                    let mut p = Poi3D::new(i as f32 * 8.0, j as f32 * 8.0, k as f32 * 8.0);
                    p.deformation.u = 0.1 * i as f32;
                    p.deformation.v = -0.2 * j as f32;
                    p.deformation.w = 0.3 * k as f32;
                    p.deformation.ux = 0.01;
                    p.deformation.uy = 0.02;
                    p.deformation.uz = 0.03;
                    p.deformation.vx = 0.04;
                    p.deformation.vy = 0.05;
                    p.deformation.vz = 0.06;
                    p.deformation.wx = 0.07;
                    p.deformation.wy = 0.08;
                    p.deformation.wz = 0.09;
                    p.result = Result3D {
                        u0: i as f32,
                        v0: j as f32,
                        w0: k as f32,
                        zncc: 0.93,
                        iteration: 6.0,
                        convergence: 1e-7,
                        feature: 9.0,
                    };
                    p.strain = StrainVector3D {
                        exx: 0.001,
                        eyy: 0.002,
                        ezz: 0.003,
                        exy: 0.004,
                        eyz: 0.005,
                        ezx: 0.006,
                    };
                    p.subset_radius = Point3D::new(10.0, 11.0, 12.0);
                    out.push(p);
                }
            }
        }
        out
    }

    #[test]
    fn point_3d_round_trips() {
        let f = TempFile::new("points3d.csv");
        let io = IO3D::new();
        let pts = vec![Point3D::new(1.25, -2.5, 3.75), Point3D::new(0.0, 0.0, 0.0)];
        io.save_point_3d(f.path(), &pts).unwrap();
        assert_eq!(io.load_point_3d(f.path()).unwrap(), pts);

        let text = std::fs::read_to_string(f.path()).unwrap();
        assert_eq!(text.lines().next().unwrap(), "x,y,z,");
        assert_eq!(text.lines().nth(1).unwrap(), "1.2500,-2.5000,3.7500,");
    }

    /// A 3D coordinate row without separators used to be silently dropped.
    #[test]
    fn a_row_without_separators_is_an_error() {
        let f = TempFile::new("nodots.csv");
        std::fs::write(f.path(), "x,y,z\n1,2,3\n4,5\n").unwrap();
        let err = IO3D::new().load_point_3d(f.path()).unwrap_err().to_string();
        assert!(err.contains("line 3"), "{err}");
        assert!(err.contains("expected 3 columns"), "{err}");
    }

    #[test]
    fn table_3d_round_trips_every_field() {
        let f = TempFile::new("table3d.csv");
        let io = IO3D::new();
        let pois = sample_pois();
        io.save_table_3d(f.path(), &pois).unwrap();
        let back = io.load_table_3d(f.path()).unwrap();
        assert_eq!(back.len(), pois.len());
        for (a, b) in pois.iter().zip(back.iter()) {
            assert_eq!(a, b);
        }
    }

    #[test]
    fn table_3d_header_matches_the_reference() {
        let f = TempFile::new("header3d.csv");
        IO3D::new().save_table_3d(f.path(), &sample_pois()).unwrap();
        let text = std::fs::read_to_string(f.path()).unwrap();
        let header = text.lines().next().unwrap();
        assert_eq!(
            header,
            "x,y,z,u,v,w,u0,v0,w0,ZNCC,iteration,convergence,feature,\
             ux,uy,uz,vx,vy,vz,wx,wy,wz,exx,eyy,ezz,exy,eyz,ezx,\
             subset_rx,subset_ry,subset_rz,"
        );
        assert_eq!(
            header.trim_end_matches(',').split(',').count(),
            TABLE3D_COLUMNS
        );
    }

    #[test]
    fn map_3d_layout_has_a_blank_line_between_slices() {
        let f = TempFile::new("map3d.csv");
        let mut io = IO3D::new();
        io.set_size(3, 2, 2);
        let pois = sample_pois();
        io.save_map_3d(f.path(), &pois, OutputVariable::U).unwrap();

        let text = std::fs::read_to_string(f.path()).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        // 2 slices, each 2 rows, each followed by a blank line -> 6 lines.
        assert_eq!(lines.len(), 6);
        assert_eq!(lines[2], "");
        assert_eq!(lines[5], "");
        for r in [0, 1, 3, 4] {
            assert_eq!(lines[r].trim_end_matches(',').split(',').count(), 3);
        }
        // Slice 0 holds the two POIs at z = 0, at (0,0) and (8,0) -> x = 0 and
        // x = 8 is outside a 3-wide volume, so only the first survives.
        assert_eq!(lines[0], "0.00000000,0.00000000,0.00000000,");
    }

    #[test]
    fn map_3d_matches_a_serial_reference_byte_for_byte() {
        let f = TempFile::new("map3d_big.csv");
        let (dx, dy, dz) = (11, 7, 40);
        let mut io = IO3D::new();
        io.set_size(dx, dy, dz);

        let pois: Vec<Poi3D> = (0..dz)
            .flat_map(|z| {
                (0..dy).flat_map(move |y| {
                    (0..dx).map(move |x| {
                        let mut p = Poi3D::new(x as f32, y as f32, z as f32);
                        p.deformation.w = (z as f32).mul_add(0.5, y as f32 * 0.25);
                        p
                    })
                })
            })
            .collect();
        io.save_map_3d(f.path(), &pois, OutputVariable::W).unwrap();

        let mut expect = String::new();
        for z in 0..dz {
            for y in 0..dy {
                for x in 0..dx {
                    if x > 0 {
                        expect.push(',');
                    }
                    let v = (z as f32).mul_add(0.5, y as f32 * 0.25);
                    expect.push_str(&format!("{v:.8}"));
                }
                expect.push_str(",\n");
            }
            expect.push('\n');
        }
        assert_eq!(std::fs::read_to_string(f.path()).unwrap(), expect);
    }

    #[test]
    fn a_map_without_a_size_is_an_error() {
        let f = TempFile::new("nosize3d.csv");
        let err = IO3D::new()
            .save_map_3d(f.path(), &sample_pois(), OutputVariable::U)
            .unwrap_err()
            .to_string();
        assert!(err.contains("set_size"), "{err}");
    }

    #[test]
    fn a_stereo_only_map_variable_is_rejected_for_3d() {
        let f = TempFile::new("stereovar.csv");
        let mut io = IO3D::new();
        io.set_size(4, 4, 4);
        let err = io
            .save_map_3d(f.path(), &[], OutputVariable::ZnccR1R2)
            .unwrap_err()
            .to_string();
        assert!(err.contains("not defined for 3D POIs"), "{err}");
        assert!(!f.path().exists());
    }

    #[test]
    fn save_dense_map_3d_checks_the_length() {
        let f = TempFile::new("dense3d.csv");
        let io = IO3D::new();
        let err = io
            .save_dense_map(f.path(), &[1.0; 7], 2, 2, 2)
            .unwrap_err()
            .to_string();
        assert!(err.contains("8 are needed"), "{err}");
        io.save_dense_map(f.path(), &[0.0; 8], 2, 2, 2).unwrap();
    }

    #[test]
    fn volume_index_truncates_and_bounds_checks() {
        let dims = (10, 8, 6);
        assert_eq!(volume_index(0.0, 0.0, 0.0, dims), Some(0));
        assert_eq!(
            volume_index(9.9, 7.9, 5.9, dims),
            Some((5 * 8 + 7) * 10 + 9)
        );
        assert_eq!(volume_index(1.9, 0.0, 0.0, dims), Some(1));
        assert_eq!(volume_index(-0.5, 0.0, 0.0, dims), None);
        assert_eq!(volume_index(10.0, 0.0, 0.0, dims), None);
        assert_eq!(volume_index(0.0, 8.0, 0.0, dims), None);
        assert_eq!(volume_index(0.0, 0.0, 6.0, dims), None);
        assert_eq!(volume_index(f32::NAN, 0.0, 0.0, dims), None);
    }

    #[test]
    fn matrix_bin_round_trips() {
        let f = TempFile::new("matrix.bin");
        let mut io = IO3D::new();
        io.set_size(64, 48, 32);
        let pois = sample_pois();
        io.save_matrix_bin(f.path(), &pois).unwrap();

        let back = io.load_matrix_bin(f.path()).unwrap();
        assert_eq!(back.dim_x, 64);
        assert_eq!(back.dim_y, 48);
        assert_eq!(back.dim_z, 32);
        assert_eq!(back.pois.len(), pois.len());
        for (a, b) in pois.iter().zip(back.pois.iter()) {
            assert_eq!(a.location, b.location);
            assert_eq!(a.deformation.u, b.deformation.u);
            assert_eq!(a.deformation.v, b.deformation.v);
            assert_eq!(a.deformation.w, b.deformation.w);
            assert_eq!(a.result.zncc, b.result.zncc);
            assert_eq!(a.result.convergence, b.result.convergence);
        }

        // 16-byte header + 8 f32 per POI.
        let bytes = std::fs::metadata(f.path()).unwrap().len() as usize;
        assert_eq!(bytes, 16 + pois.len() * MATRIX_BIN_STRIDE * 4);
    }

    /// The binary format is read back by a *fresh* reader, and it carries its
    /// own dimensions -- so it must not depend on the reader's configured size.
    #[test]
    fn matrix_bin_dimensions_come_from_the_file() {
        let f = TempFile::new("matrix_dims.bin");
        let mut writer = IO3D::new();
        writer.set_size(7, 5, 3);
        writer.save_matrix_bin(f.path(), &sample_pois()).unwrap();

        let back = IO3D::new().load_matrix_bin(f.path()).unwrap();
        assert_eq!((back.dim_x, back.dim_y, back.dim_z), (7, 5, 3));
    }

    #[test]
    fn matrix_bin_rejects_a_truncated_file() {
        let f = TempFile::new("truncated.bin");
        std::fs::write(f.path(), [0u8; 8]).unwrap();
        let err = IO3D::new()
            .load_matrix_bin(f.path())
            .unwrap_err()
            .to_string();
        assert!(err.contains("too short"), "{err}");

        // A header claiming more POIs than the body holds.
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&10i32.to_le_bytes());
        bytes.extend_from_slice(&4i32.to_le_bytes());
        bytes.extend_from_slice(&4i32.to_le_bytes());
        bytes.extend_from_slice(&4i32.to_le_bytes());
        std::fs::write(f.path(), &bytes).unwrap();
        let err = IO3D::new()
            .load_matrix_bin(f.path())
            .unwrap_err()
            .to_string();
        assert!(err.contains("needs"), "{err}");
    }

    #[test]
    fn matrix_bin_rejects_a_negative_header() {
        let f = TempFile::new("negative.bin");
        let mut bytes = Vec::new();
        for v in [-1i32, 4, 4, 4] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(f.path(), &bytes).unwrap();
        let err = IO3D::new()
            .load_matrix_bin(f.path())
            .unwrap_err()
            .to_string();
        assert!(err.contains("negative"), "{err}");
    }

    #[test]
    fn an_empty_poi_list_round_trips() {
        let f = TempFile::new("empty3d.csv");
        let io = IO3D::new();
        io.save_table_3d(f.path(), &[]).unwrap();
        assert!(io.load_table_3d(f.path()).unwrap().is_empty());

        let f = TempFile::new("empty3d.bin");
        io.save_matrix_bin(f.path(), &[]).unwrap();
        let back = io.load_matrix_bin(f.path()).unwrap();
        assert!(back.pois.is_empty());
    }

    #[test]
    fn a_custom_delimiter_round_trips() {
        let f = TempFile::new("tabbed3d.csv");
        let mut io = IO3D::new();
        io.set_delimiter(Delimiter::semicolon());
        let pois = sample_pois();
        io.save_table_3d(f.path(), &pois).unwrap();
        assert!(std::fs::read_to_string(f.path())
            .unwrap()
            .starts_with("x;y;z;u;"));
        assert_eq!(io.load_table_3d(f.path()).unwrap(), pois);
    }
}
