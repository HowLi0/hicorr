//! PLY point-cloud I/O: the exchange format for a reconstructed surface.
//!
//! # Why PLY and not more CSV
//!
//! A 3D-DIC result is a *surface*, and the tools that inspect surfaces --
//! CloudCompare, ParaView, GOM Inspect, PolyWorks, MeshLab -- all read PLY.  A
//! CSV is a table: it has no notion of a vertex, so importing one means writing
//! a script first, and the script is different in every lab.  PLY is the format
//! that removes the script.
//!
//! # The one design decision that matters
//!
//! **The scalar properties are declared per file, and a property that was not
//! computed is not declared.**
//!
//! A PLY with only `x y z` has thrown away everything the tool computed: the
//! displacement, the match quality, the strain.  So this writer takes an
//! arbitrary list of `(name, column)` pairs and writes each as an extra `float`
//! property.  Every reader in the list above will offer them in a "colour by"
//! menu.
//!
//! The converse matters just as much.  When the strain stage did not run, the
//! strain columns must be **absent**, not zero.  A file that declares `exx` and
//! fills it with `0.0` states that the surface did not deform, which is a
//! different and false claim; a file that omits `exx` lets the reader say "this
//! file has no strain", which is true.
//!
//! # Traps
//!
//! ## The vertex count is in the header, so nothing can be filtered later
//!
//! `element vertex N` is written before the first vertex and there is no end
//! marker.  A writer that discovers a bad point halfway through cannot remove
//! it.  Every filter -- dropping points that did not triangulate, dropping
//! points outside a region -- has to happen **before** the header goes out,
//! which is why [`PlyWriter::save`] takes the whole cloud rather than a row
//! iterator.
//!
//! ## A point that did not triangulate is not `(0, 0, 0)`
//!
//! The correlator writes the origin into a point it failed to reconstruct, and
//! the origin is the one place a specimen is definitely not.  Writing those
//! points out puts a phantom blob of hundreds of vertices at the origin of
//! every downstream viewer -- and because viewers frame their camera to the
//! bounding box, that blob also pulls the view away from the real surface.
//! [`compact`] exists to drop them; the predicate to hand it is the field's own
//! `is_valid`, which is false for a point that was never triangulated.
//!
//! ## A non-finite coordinate is an error, a non-finite scalar is a value
//!
//! `NaN` in `x`, `y` or `z` poisons the bounding box of every tool that reads
//! the file, and the usual failure mode is not an error message but a cloud
//! that silently does not render.  This writer refuses it and names the point.
//!
//! `NaN` in a *scalar* property is different: it is the honest encoding of
//! "this quantity has no value here", and a viewer colouring by that property
//! will show it as a hole rather than as a zero.  Those are written verbatim.
//!
//! ## A reader that only understands `float` cannot read a scanned file
//!
//! A point cloud out of a laser scanner carries `property uchar red green blue`
//! and often `property float nx ny nz`.  A reader that assumes every property
//! is a 4-byte float walks off the end of the first vertex.  [`load_point_cloud`]
//! tracks each property's type and size, skips the ones it does not want by
//! byte count, and keeps the floats.

use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::Path;

use hicorr_core::error::{CorrError, Result};

use crate::csv::{push_number, NumberFormat};

/// The first line of every PLY file.
const MAGIC: &str = "ply";

/// How the vertex block is encoded, for writing.
///
/// Big-endian binary is legal PLY and is readable here, but it is not offered
/// for writing: nothing in this domain emits it, and a format picker with three
/// entries where the third is never right is a format picker that makes an
/// operator guess.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PlyFormat {
    /// Plain text, one vertex per line, whitespace-separated.
    ///
    /// Readable and diffable.  About four times the size of binary, and the
    /// parse is the slow part of loading a million-point cloud.
    Ascii,
    /// Packed `f32`, little-endian, no padding.
    #[default]
    BinaryLittleEndian,
}

impl PlyFormat {
    /// The word that follows `format` in the header.
    pub const fn header_word(self) -> &'static str {
        match self {
            PlyFormat::Ascii => "ascii",
            PlyFormat::BinaryLittleEndian => "binary_little_endian",
        }
    }

    /// Whether the vertex block is binary.
    pub const fn is_binary(self) -> bool {
        matches!(self, PlyFormat::BinaryLittleEndian)
    }

    /// The name shown in a picker.
    pub const fn label(self) -> &'static str {
        match self {
            PlyFormat::Ascii => "text (ASCII)",
            PlyFormat::BinaryLittleEndian => "binary (little-endian)",
        }
    }
}

/// Writes point clouds, and reads them back.
///
/// Holds the things that are the same for every file in an export session --
/// the format, the float rendering, the units, and the provenance comments --
/// so that a caller writing a hundred pairs does not restate them a hundred
/// times.
#[derive(Debug, Clone)]
pub struct PlyWriter {
    format: PlyFormat,
    number_format: NumberFormat,
    units: Option<String>,
    comments: Vec<String>,
}

impl Default for PlyWriter {
    fn default() -> Self {
        PlyWriter {
            format: PlyFormat::default(),
            // Not the CSV layer's `Fixed(8)`.  That precision reproduces
            // The original implementation's output byte for byte, which is the CSV layer's whole
            // job; a PLY is re-imported into an analysis tool, where a rounded
            // strain is a lost strain.  `Shortest` is lossless and for typical
            // DIC values is also shorter.
            number_format: NumberFormat::Shortest,
            units: None,
            comments: Vec::new(),
        }
    }
}

impl PlyWriter {
    /// A writer with the default settings: binary little-endian, lossless
    /// floats, no comments.
    pub fn new() -> Self {
        Self::default()
    }

    /// The encoding used for the vertex block.
    pub fn format(&self) -> PlyFormat {
        self.format
    }

    /// Set the encoding used for the vertex block.
    pub fn set_format(&mut self, format: PlyFormat) -> &mut Self {
        self.format = format;
        self
    }

    /// How floats are rendered in ASCII.
    ///
    /// Has no effect on a binary file, which writes `f32` bit patterns.
    pub fn number_format(&self) -> NumberFormat {
        self.number_format
    }

    /// Set how floats are rendered in ASCII.
    pub fn set_number_format(&mut self, format: NumberFormat) -> &mut Self {
        self.number_format = format;
        self
    }

    /// The length unit written as a `comment units` line, if any.
    pub fn units(&self) -> Option<&str> {
        self.units.as_deref()
    }

    /// State the length unit the coordinates are in.
    ///
    /// Worth setting.  A DIC cloud is reconstructed in whatever unit the
    /// calibration's target spacing was given in, and a file of millimetres
    /// that is read as metres is wrong by a factor of a thousand with nothing
    /// in the data to reveal it.  PLY has no units field, so the convention is
    /// a comment, and this is the one every reader shows.
    pub fn set_units(&mut self, units: impl Into<String>) -> &mut Self {
        self.units = Some(units.into());
        self
    }

    /// Drop the units line.
    pub fn clear_units(&mut self) -> &mut Self {
        self.units = None;
        self
    }

    /// The provenance comments, in the order they will be written.
    pub fn comments(&self) -> &[String] {
        &self.comments
    }

    /// Append a provenance comment.
    ///
    /// The point of these is traceability: a displacement field with no record
    /// of the subset size, the match threshold or the calibration it came from
    /// is a picture, not a measurement, and six months later nobody can say
    /// which of the two it was.
    ///
    /// # Errors
    ///
    /// Never at call time -- a newline is rejected when the file is written,
    /// where the message can name the offending text alongside the path.  The
    /// reason it must be rejected at all is that a comment is one header line:
    /// a newline in it would split into two lines, and the second would be read
    /// as a keyword.
    pub fn add_comment(&mut self, comment: impl Into<String>) -> &mut Self {
        self.comments.push(comment.into());
        self
    }

    /// Remove every comment.
    pub fn clear_comments(&mut self) -> &mut Self {
        self.comments.clear();
        self
    }

    /// Write a point cloud.
    ///
    /// `properties` is a list of `(name, column)` pairs; every column must have
    /// the same length, which becomes the header's `element vertex` count.  The
    /// order given is the order written, and by convention `x`, `y` and `z`
    /// come first -- they must be present, but they need not be first, because
    /// readers look properties up by name.
    ///
    /// Extra properties are what make the file useful: `u`, `v`, `w`,
    /// `magnitude`, `zncc` and the six strain components are all readable as
    /// scalar fields by any of the viewers listed in the module docs.
    ///
    /// # Errors
    ///
    /// * no properties, a column that is shorter or longer than the first, a
    ///   duplicate or malformed name, or a missing `x` / `y` / `z`;
    /// * a non-finite coordinate, reported with the point's index;
    /// * a comment containing a newline;
    /// * any I/O failure.
    pub fn save<'a, I>(&self, path: impl AsRef<Path>, properties: I) -> Result<()>
    where
        I: IntoIterator<Item = (&'a str, &'a [f32])>,
    {
        let path = path.as_ref();
        let properties: Vec<(&str, &[f32])> = properties.into_iter().collect();
        self.check(&properties, path)?;

        let file = File::create(path)?;
        let mut out = BufWriter::with_capacity(64 * 1024, file);
        out.write_all(&self.header(&properties)?)?;
        if self.format.is_binary() {
            self.write_binary(&mut out, &properties)?;
        } else {
            self.write_ascii(&mut out, &properties)?;
        }
        out.flush()?;
        Ok(())
    }

    /// Read a point cloud back.
    ///
    /// Equivalent to [`load_point_cloud`], and present as a method so that a
    /// caller who already has a writer does not have to reach for a free
    /// function to read what it wrote.
    pub fn load(&self, path: impl AsRef<Path>) -> Result<PointCloud> {
        load_point_cloud(path)
    }

    // -----------------------------------------------------------------
    // Writing
    // -----------------------------------------------------------------

    /// Everything that would make the header lie, checked before a byte is
    /// written.
    fn check(&self, properties: &[(&str, &[f32])], path: &Path) -> Result<()> {
        if properties.is_empty() {
            return Err(CorrError::Other(format!(
                "{}: a point cloud needs at least one property",
                path.display()
            )));
        }
        let count = properties[0].1.len();
        for (i, (name, column)) in properties.iter().enumerate() {
            if let Some(problem) = name_problem(name) {
                return Err(CorrError::Other(format!(
                    "{}: property name `{name}` {problem}",
                    path.display()
                )));
            }
            if properties[..i].iter().any(|(earlier, _)| earlier == name) {
                return Err(CorrError::Other(format!(
                    "{}: property `{name}` is declared twice",
                    path.display()
                )));
            }
            if column.len() != count {
                return Err(CorrError::Other(format!(
                    "{}: property `{name}` has {} values but `{}` has {count}; the \
                     header states one vertex count and cannot be corrected afterwards",
                    path.display(),
                    column.len(),
                    properties[0].0
                )));
            }
        }
        for axis in ["x", "y", "z"] {
            if !properties.iter().any(|(name, _)| *name == axis) {
                return Err(CorrError::Other(format!(
                    "{}: a point cloud needs an `{axis}` property",
                    path.display()
                )));
            }
        }
        for (name, column) in properties {
            if matches!(*name, "x" | "y" | "z") {
                if let Some(i) = column.iter().position(|v| !v.is_finite()) {
                    return Err(CorrError::Other(format!(
                        "{}: coordinate `{name}` of point {i} is {}, and a cloud with a \
                         non-finite position has a bounding box no viewer can frame",
                        path.display(),
                        column[i]
                    )));
                }
            }
        }
        for comment in &self.comments {
            if comment.contains('\n') || comment.contains('\r') {
                return Err(CorrError::Other(format!(
                    "{}: a comment must be one line, and this one contains a line break: \
                     `{comment}`",
                    path.display()
                )));
            }
        }
        if let Some(units) = &self.units {
            if units.contains('\n') || units.contains('\r') {
                return Err(CorrError::Other(format!(
                    "{}: the units string must be one line",
                    path.display()
                )));
            }
        }
        Ok(())
    }

    fn header(&self, properties: &[(&str, &[f32])]) -> Result<Vec<u8>> {
        let count = properties[0].1.len();
        let mut out = Vec::with_capacity(64 + properties.len() * 24);
        // Every `writeln!` below targets a `Vec<u8>`, whose `Write` impl cannot
        // fail; the results are discarded for that reason and no other.
        let _ = writeln!(out, "{MAGIC}");
        let _ = writeln!(out, "format {} 1.0", self.format.header_word());
        let _ = writeln!(out, "comment hicorr {}", crate::VERSION);
        if let Some(units) = &self.units {
            let _ = writeln!(out, "comment units {units}");
        }
        for comment in &self.comments {
            let _ = writeln!(out, "comment {comment}");
        }
        let _ = writeln!(out, "element vertex {count}");
        for (name, _) in properties {
            let _ = writeln!(out, "property float {name}");
        }
        let _ = writeln!(out, "end_header");
        Ok(out)
    }

    fn write_ascii<W: Write>(&self, out: &mut W, properties: &[(&str, &[f32])]) -> Result<()> {
        let count = properties[0].1.len();
        let mut line = Vec::with_capacity(properties.len() * 16);
        for row in 0..count {
            line.clear();
            for (i, (_, column)) in properties.iter().enumerate() {
                if i > 0 {
                    line.push(b' ');
                }
                push_number(&mut line, column[row], self.number_format);
            }
            line.push(b'\n');
            out.write_all(&line)?;
        }
        Ok(())
    }

    fn write_binary<W: Write>(&self, out: &mut W, properties: &[(&str, &[f32])]) -> Result<()> {
        let count = properties[0].1.len();
        let stride = properties.len() * 4;
        // Flushed every 64 KiB rather than accumulated whole: a million-point
        // cloud with twenty properties is 80 MB, and there is no reason to hold
        // a second copy of it in memory to save a few thousand `write` calls.
        let mut block = Vec::with_capacity(stride * count.min(16 * 1024));
        for row in 0..count {
            for (_, column) in properties {
                block.extend_from_slice(&column[row].to_le_bytes());
            }
            if block.len() >= 64 * 1024 {
                out.write_all(&block)?;
                block.clear();
            }
        }
        out.write_all(&block)?;
        Ok(())
    }
}

/// Write a point cloud with the default settings.
///
/// A one-liner for callers who have no provenance to record.  A tool exporting
/// a measurement should use [`PlyWriter`] and set the units and the comments;
/// this is for tests, conversions and throwaway files.
pub fn save_point_cloud<'a, I>(path: impl AsRef<Path>, properties: I) -> Result<()>
where
    I: IntoIterator<Item = (&'a str, &'a [f32])>,
{
    PlyWriter::new().save(path, properties)
}

/// Why a property name cannot be used, if it cannot.
fn name_problem(name: &str) -> Option<&'static str> {
    if name.is_empty() {
        return Some("is empty");
    }
    if !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
        // The header is space-separated and line-terminated, so a space would
        // truncate the name and a newline would end the line early.
        return Some("must be ASCII letters, digits and underscores only");
    }
    if name.len() > 64 {
        return Some("is longer than 64 characters");
    }
    None
}

// ---------------------------------------------------------------------------
// Reading
// ---------------------------------------------------------------------------

/// A point cloud read from a file.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PointCloud {
    /// The `comment` lines, in file order and with the keyword removed.
    ///
    /// The `units` convention lives here, as does this writer's version line.
    pub comments: Vec<String>,
    /// The float properties that were kept, in file order.
    ///
    /// Integer and colour properties are not listed: the element type of this
    /// crate is `f32`, and silently turning `red = 255` into `red = 255.0`
    /// would invite a caller to treat a colour as a measurement.
    pub properties: Vec<String>,
    /// One column per entry of [`PointCloud::properties`], all the same length.
    pub columns: Vec<Vec<f32>>,
}

impl PointCloud {
    /// How many vertices the cloud holds.
    pub fn len(&self) -> usize {
        self.columns.first().map_or(0, Vec::len)
    }

    /// Whether the cloud has no vertices.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Where a property sits in [`PointCloud::columns`].
    pub fn index_of(&self, name: &str) -> Option<usize> {
        self.properties.iter().position(|p| p == name)
    }

    /// One property's values, by name.
    pub fn column(&self, name: &str) -> Option<&[f32]> {
        self.index_of(name).map(|i| self.columns[i].as_slice())
    }

    /// The `comment units` value, if the file carried one.
    pub fn units(&self) -> Option<&str> {
        self.comments
            .iter()
            .find_map(|c| c.strip_prefix("units "))
            .map(str::trim)
    }
}

/// Read a point cloud.
///
/// Accepts ASCII, binary little-endian and binary big-endian, skips properties
/// whose element type is not a float, and stops after the vertex element --
/// faces, if a file has them, are not read, because a surface reconstruction is
/// already a set of points here.
///
/// # Errors
///
/// A file that is not PLY, a header that ends early or uses an unknown keyword
/// or type, a vertex element that does not come first, a vertex property
/// declared as a `list`, or a file that ends before its declared vertex count.
pub fn load_point_cloud(path: impl AsRef<Path>) -> Result<PointCloud> {
    let path = path.as_ref();
    let file = File::open(path)?;
    let mut reader = BufReader::with_capacity(64 * 1024, file);
    let header = read_header(&mut reader, path)?;
    let (properties, columns) = match header.layout {
        Layout::Ascii => read_ascii_vertices(&mut reader, &header, path)?,
        Layout::Binary { big_endian } => {
            read_binary_vertices(&mut reader, &header, big_endian, path)?
        }
    };
    Ok(PointCloud {
        comments: header.comments,
        properties,
        columns,
    })
}

/// How the vertex block is encoded, for reading.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Layout {
    Ascii,
    Binary { big_endian: bool },
}

/// The element type of one property.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Scalar {
    Int8,
    Uint8,
    Int16,
    Uint16,
    Int32,
    Uint32,
    Float32,
    Float64,
}

impl Scalar {
    /// The type names PLY files actually use, including the fixed-width
    /// spellings some writers emit.
    fn from_word(word: &str) -> Option<Self> {
        Some(match word {
            "char" | "int8" => Scalar::Int8,
            "uchar" | "uint8" => Scalar::Uint8,
            "short" | "int16" => Scalar::Int16,
            "ushort" | "uint16" => Scalar::Uint16,
            "int" | "int32" => Scalar::Int32,
            "uint" | "uint32" => Scalar::Uint32,
            "float" | "float32" => Scalar::Float32,
            "double" | "float64" => Scalar::Float64,
            _ => return None,
        })
    }

    /// How many bytes one value occupies in a binary file.
    const fn size(self) -> usize {
        match self {
            Scalar::Int8 | Scalar::Uint8 => 1,
            Scalar::Int16 | Scalar::Uint16 => 2,
            Scalar::Int32 | Scalar::Uint32 | Scalar::Float32 => 4,
            Scalar::Float64 => 8,
        }
    }

    /// Whether a value of this type is kept as a column.
    const fn is_float(self) -> bool {
        matches!(self, Scalar::Float32 | Scalar::Float64)
    }

    /// Decode one value.  `bytes` must be exactly [`Scalar::size`] long.
    fn decode(self, bytes: &[u8], big_endian: bool) -> f32 {
        let four = [bytes[0], bytes[1], bytes[2], bytes[3]];
        let two = [bytes[0], bytes[1]];
        match self {
            Scalar::Int8 => bytes[0] as i8 as f32,
            Scalar::Uint8 => bytes[0] as f32,
            Scalar::Int16 => {
                let v = if big_endian {
                    i16::from_be_bytes(two)
                } else {
                    i16::from_le_bytes(two)
                };
                v as f32
            }
            Scalar::Uint16 => {
                let v = if big_endian {
                    u16::from_be_bytes(two)
                } else {
                    u16::from_le_bytes(two)
                };
                v as f32
            }
            Scalar::Int32 => {
                let v = if big_endian {
                    i32::from_be_bytes(four)
                } else {
                    i32::from_le_bytes(four)
                };
                v as f32
            }
            Scalar::Uint32 => {
                let v = if big_endian {
                    u32::from_be_bytes(four)
                } else {
                    u32::from_le_bytes(four)
                };
                v as f32
            }
            Scalar::Float32 => {
                if big_endian {
                    f32::from_be_bytes(four)
                } else {
                    f32::from_le_bytes(four)
                }
            }
            Scalar::Float64 => {
                let eight = [
                    bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
                ];
                let v = if big_endian {
                    f64::from_be_bytes(eight)
                } else {
                    f64::from_le_bytes(eight)
                };
                v as f32
            }
        }
    }
}

/// What the header said.
#[derive(Debug, Clone)]
struct Header {
    layout: Layout,
    comments: Vec<String>,
    count: usize,
    properties: Vec<(String, Scalar)>,
}

fn header_error(path: &Path, message: impl std::fmt::Display) -> CorrError {
    CorrError::Other(format!("{}: {message}", path.display()))
}

fn read_header<R: BufRead>(reader: &mut R, path: &Path) -> Result<Header> {
    let mut line = String::new();
    if reader.read_line(&mut line)? == 0 {
        return Err(header_error(path, "the file is empty"));
    }
    if line.trim_end() != MAGIC {
        return Err(header_error(
            path,
            format!(
                "not a PLY file: the first line is `{}`, not `ply`",
                line.trim_end()
            ),
        ));
    }

    let mut layout: Option<Layout> = None;
    let mut comments = Vec::new();
    let mut properties: Vec<(String, Scalar)> = Vec::new();
    let mut count: Option<usize> = None;
    let mut in_vertex = false;
    let mut saw_other_element = false;

    loop {
        line.clear();
        if reader.read_line(&mut line)? == 0 {
            return Err(header_error(path, "the header ended before `end_header`"));
        }
        let text = line.trim_end_matches(['\n', '\r']);
        let trimmed = text.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut words = trimmed.split_whitespace();
        let keyword = words.next().unwrap_or_default();
        match keyword {
            // `obj_info` is a comment by another name; readers treat them alike.
            "comment" | "obj_info" => comments.push(trimmed[keyword.len()..].trim().to_string()),
            "format" => {
                let word = words.next().unwrap_or_default();
                layout = Some(match word {
                    "ascii" => Layout::Ascii,
                    "binary_little_endian" => Layout::Binary { big_endian: false },
                    "binary_big_endian" => Layout::Binary { big_endian: true },
                    other => {
                        return Err(header_error(
                            path,
                            format!("`format {other}` is not a PLY encoding"),
                        ))
                    }
                });
            }
            "element" => {
                let name = words.next().unwrap_or_default();
                let parsed = words
                    .next()
                    .and_then(|w| w.parse::<usize>().ok())
                    .ok_or_else(|| {
                        header_error(path, format!("`element {name}` has no vertex count"))
                    })?;
                if name == "vertex" {
                    if saw_other_element {
                        return Err(header_error(
                            path,
                            "the vertex element must come first: this file declares another \
                             element before it, and there is no way to know how many bytes to \
                             skip without understanding that element",
                        ));
                    }
                    if count.is_some() {
                        return Err(header_error(
                            path,
                            "the header declares `element vertex` twice",
                        ));
                    }
                    count = Some(parsed);
                    in_vertex = true;
                } else {
                    saw_other_element = true;
                    in_vertex = false;
                }
            }
            "property" => {
                // A property of an element we are not reading: skipped, and its
                // bytes are never touched because reading stops after the
                // vertices.
                if !in_vertex {
                    continue;
                }
                let kind = words.next().unwrap_or_default();
                if kind == "list" {
                    return Err(header_error(
                        path,
                        "a vertex property is declared as a `list`, which has no fixed \
                         size and cannot be decoded",
                    ));
                }
                let name = words
                    .next()
                    .ok_or_else(|| header_error(path, "a property has no name"))?;
                let scalar = Scalar::from_word(kind).ok_or_else(|| {
                    header_error(path, format!("`property {kind} {name}` is not a PLY type"))
                })?;
                properties.push((name.to_string(), scalar));
            }
            "end_header" => break,
            other => {
                return Err(header_error(
                    path,
                    format!("`{other}` is not a PLY header keyword"),
                ))
            }
        }
    }

    let layout = layout.ok_or_else(|| header_error(path, "the header has no `format` line"))?;
    let count =
        count.ok_or_else(|| header_error(path, "the header has no `element vertex` line"))?;
    if properties.is_empty() {
        return Err(header_error(path, "the vertex element has no properties"));
    }
    Ok(Header {
        layout,
        comments,
        count,
        properties,
    })
}

/// The column layout a header implies: the names kept, and how to get from a
/// property index to a column index.
fn column_layout(header: &Header) -> (Vec<String>, Vec<Option<usize>>) {
    let mut names = Vec::new();
    let mut position = Vec::with_capacity(header.properties.len());
    for (name, scalar) in &header.properties {
        if scalar.is_float() {
            position.push(Some(names.len()));
            names.push(name.clone());
        } else {
            position.push(None);
        }
    }
    (names, position)
}

fn read_ascii_vertices<R: BufRead>(
    reader: &mut R,
    header: &Header,
    path: &Path,
) -> Result<(Vec<String>, Vec<Vec<f32>>)> {
    let (names, position) = column_layout(header);
    let mut columns: Vec<Vec<f32>> = names
        .iter()
        .map(|_| Vec::with_capacity(header.count))
        .collect();
    let mut line = String::new();

    for row in 0..header.count {
        loop {
            line.clear();
            if reader.read_line(&mut line)? == 0 {
                return Err(header_error(
                    path,
                    format!("the file ended after {row} of {} vertices", header.count),
                ));
            }
            if !line.trim().is_empty() {
                break;
            }
        }
        let mut fields = line.split_whitespace();
        for (i, (name, _)) in header.properties.iter().enumerate() {
            let word = fields.next().ok_or_else(|| {
                header_error(path, format!("vertex {row} has no value for `{name}`"))
            })?;
            let value: f32 = word.parse().map_err(|_| {
                header_error(
                    path,
                    format!("vertex {row}: `{name}` is `{word}`, which is not a number"),
                )
            })?;
            if let Some(column) = position[i] {
                columns[column].push(value);
            }
        }
    }
    Ok((names, columns))
}

fn read_binary_vertices<R: Read>(
    reader: &mut R,
    header: &Header,
    big_endian: bool,
    path: &Path,
) -> Result<(Vec<String>, Vec<Vec<f32>>)> {
    let (names, position) = column_layout(header);
    let mut columns: Vec<Vec<f32>> = names
        .iter()
        .map(|_| Vec::with_capacity(header.count))
        .collect();
    let stride: usize = header.properties.iter().map(|(_, s)| s.size()).sum();
    let mut block = vec![0u8; stride];

    for row in 0..header.count {
        reader.read_exact(&mut block).map_err(|e| {
            if e.kind() == std::io::ErrorKind::UnexpectedEof {
                header_error(
                    path,
                    format!("the file ended after {row} of {} vertices", header.count),
                )
            } else {
                e.into()
            }
        })?;
        let mut offset = 0;
        for (i, (_, scalar)) in header.properties.iter().enumerate() {
            let size = scalar.size();
            if let Some(column) = position[i] {
                columns[column].push(scalar.decode(&block[offset..offset + size], big_endian));
            }
            offset += size;
        }
    }
    Ok((names, columns))
}

/// Keep only the points a predicate accepts, as owned columns.
///
/// The filter has to be applied before the header is written, because the
/// header states the vertex count and PLY has no way to amend it.  This is the
/// helper that makes that possible without every caller writing the same loop.
///
/// A caller exporting a reconstruction wants
/// `|i| field.is_valid(i)` -- which drops both the points whose match failed and
/// the points whose rays were too nearly parallel to reconstruct, since a
/// displacement with nowhere to put it is not a measurement.
///
/// The predicate is called **once per point**, not once per point per property,
/// and is expected to depend only on the index.  A caller's validity check reads
/// three arrays and compares three thresholds; calling it twelve times for the
/// same point on a forty-thousand-point cloud is half a million calls for a
/// question that has one answer.
pub fn compact(
    properties: &[(&str, &[f32])],
    keep: impl Fn(usize) -> bool,
) -> Vec<(String, Vec<f32>)> {
    let count = properties.first().map_or(0, |(_, column)| column.len());
    let mask: Vec<bool> = (0..count).map(keep).collect();
    let kept = mask.iter().filter(|k| **k).count();
    properties
        .iter()
        .map(|(name, column)| {
            let mut out = Vec::with_capacity(kept);
            for (i, value) in column.iter().enumerate() {
                // `get`, not indexing: a ragged column set is the writer's error
                // to report, not this function's panic to take.
                if mask.get(i).copied().unwrap_or(false) {
                    out.push(*value);
                }
            }
            ((*name).to_string(), out)
        })
        .collect()
}

/// Borrow owned columns for [`compact`] or [`PlyWriter::save`].
///
/// A separate step because the column builders in this crate hand back owned
/// `(String, Vec<f32>)` pairs while both consumers want borrowed ones; spelling
/// the conversion out at every call site is a line of `iter().map()` that no
/// reader benefits from seeing.
pub fn borrow_columns(columns: &[(String, Vec<f32>)]) -> Vec<(&str, &[f32])> {
    columns
        .iter()
        .map(|(name, column)| (name.as_str(), column.as_slice()))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir() -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "hicorr-ply-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir_all(&dir).expect("a temporary directory");
        dir
    }

    /// One column per property, in the order [`columns`] expects them.
    type Sample = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);

    /// Three points with a full set of scalar properties.
    fn cloud() -> Sample {
        (
            vec![1.0, 2.0, 3.0],
            vec![10.0, 20.0, 30.0],
            vec![100.0, 200.0, 300.0],
            vec![-0.125, 0.0, 0.044256978],
            vec![0.9987, 0.9512, 0.5],
        )
    }

    fn columns<'a>(
        x: &'a [f32],
        y: &'a [f32],
        z: &'a [f32],
        u: &'a [f32],
        zncc: &'a [f32],
    ) -> Vec<(&'a str, &'a [f32])> {
        vec![("x", x), ("y", y), ("z", z), ("u", u), ("zncc", zncc)]
    }

    #[test]
    fn an_ascii_cloud_round_trips_exactly() {
        let dir = temp_dir();
        let path = dir.join("ascii.ply");
        let (x, y, z, u, zncc) = cloud();
        let mut writer = PlyWriter::new();
        writer.set_format(PlyFormat::Ascii);
        writer
            .save(&path, columns(&x, &y, &z, &u, &zncc))
            .expect("a write");

        let back = load_point_cloud(&path).expect("a read");
        assert_eq!(back.len(), 3);
        assert_eq!(back.properties, vec!["x", "y", "z", "u", "zncc"]);
        // `Shortest` is lossless, so these are equalities and not tolerances --
        // which is the whole reason the PLY writer does not reuse the CSV
        // layer's fixed precision.
        assert_eq!(back.column("x"), Some(x.as_slice()));
        assert_eq!(back.column("u"), Some(u.as_slice()));
        assert_eq!(back.column("zncc"), Some(zncc.as_slice()));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn a_binary_cloud_round_trips_exactly_and_is_smaller() {
        // Two things this test has to get right to be worth having.
        //
        // A realistic point count: at three points the two encodings are within
        // a few bytes of each other, because the header dominates.
        //
        // Realistic *values*: `Shortest` renders `700` in three characters, so a
        // cloud of round numbers flatters ASCII and the test ends up measuring
        // the generator rather than the encoding.  A reconstructed surface holds
        // full-precision floats, and this generates those.
        let dir = temp_dir();
        let (ascii, binary) = (dir.join("a.ply"), dir.join("b.ply"));
        let count = 4_000;
        let mut seed = 0x2545_F491u32;
        let mut next = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / 16_777_216.0
        };
        let mut column = |scale: f32, offset: f32| -> Vec<f32> {
            (0..count).map(|_| next() * scale + offset).collect()
        };
        let x = column(200.0, -100.0);
        let y = column(200.0, -100.0);
        let z = column(20.0, 700.0);
        let u = column(0.4, -0.2);
        let zncc = column(0.1, 0.9);
        let cols = columns(&x, &y, &z, &u, &zncc);

        let mut writer = PlyWriter::new();
        writer
            .set_format(PlyFormat::Ascii)
            .save(&ascii, cols.iter().copied())
            .expect("ascii");
        writer
            .set_format(PlyFormat::BinaryLittleEndian)
            .save(&binary, cols.iter().copied())
            .expect("binary");

        let from_binary = load_point_cloud(&binary).expect("a read");
        assert_eq!(from_binary.len(), count);
        assert_eq!(from_binary.column("x"), Some(x.as_slice()));
        assert_eq!(from_binary.column("zncc"), Some(zncc.as_slice()));
        let ascii_len = std::fs::metadata(&ascii).expect("stat").len();
        let binary_len = std::fs::metadata(&binary).expect("stat").len();
        assert!(
            binary_len * 2 < ascii_len,
            "binary was {binary_len} bytes and ASCII {ascii_len}"
        );
        let _ = std::fs::remove_file(&ascii);
        let _ = std::fs::remove_file(&binary);
    }

    #[test]
    fn the_header_declares_the_count_then_every_property_in_order() {
        let dir = temp_dir();
        let path = dir.join("header.ply");
        let (x, y, z, u, zncc) = cloud();
        let mut writer = PlyWriter::new();
        writer.set_format(PlyFormat::Ascii);
        writer
            .save(&path, columns(&x, &y, &z, &u, &zncc))
            .expect("a write");
        let text = std::fs::read_to_string(&path).expect("read back");
        let header: Vec<&str> = text.lines().take_while(|l| *l != "end_header").collect();
        assert_eq!(header[0], "ply");
        assert_eq!(header[1], "format ascii 1.0");
        assert!(header.contains(&"element vertex 3"), "{header:?}");
        let declared: Vec<&str> = header
            .iter()
            .filter(|l| l.starts_with("property "))
            .copied()
            .collect();
        assert_eq!(
            declared,
            vec![
                "property float x",
                "property float y",
                "property float z",
                "property float u",
                "property float zncc",
            ]
        );
        // The declared count is the number of data lines, which is the only
        // thing that makes the file readable at all.
        let rows = text.lines().skip_while(|l| *l != "end_header").count() - 1;
        assert_eq!(rows, 3);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn a_non_finite_coordinate_is_refused_and_the_point_is_named() {
        let dir = temp_dir();
        let path = dir.join("nan.ply");
        let (x, y, z, u, zncc) = cloud();
        let mut broken = x.clone();
        broken[1] = f32::NAN;
        let error = PlyWriter::new()
            .save(&path, columns(&broken, &y, &z, &u, &zncc))
            .expect_err("a NaN position");
        let message = error.to_string();
        assert!(message.contains("coordinate `x` of point 1"), "{message}");
        assert!(message.contains("NaN"), "{message}");
        assert!(!path.exists(), "nothing should have been created");
    }

    #[test]
    fn a_non_finite_scalar_is_written_verbatim() {
        // The deliberate asymmetry with the test above: a NaN strain means the
        // fit had no answer there, and a viewer shows that as a hole.  A NaN
        // position means the file cannot be framed at all.
        let dir = temp_dir();
        let path = dir.join("nan-scalar.ply");
        let (x, y, z, u, zncc) = cloud();
        let mut exx = vec![0.001, f32::NAN, -0.002];
        exx.truncate(3);
        let mut cols = columns(&x, &y, &z, &u, &zncc);
        cols.push(("exx", exx.as_slice()));
        PlyWriter::new().save(&path, cols).expect("a write");
        let back = load_point_cloud(&path).expect("a read");
        assert!(back.column("exx").expect("exx")[1].is_nan());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn columns_of_different_lengths_are_refused() {
        let dir = temp_dir();
        let path = dir.join("ragged.ply");
        let (x, y, z, _, zncc) = cloud();
        let short = vec![0.0, 0.0];
        let error = PlyWriter::new()
            .save(&path, columns(&x, &y, &z, &short, &zncc))
            .expect_err("a ragged column");
        let message = error.to_string();
        assert!(
            message.contains("property `u` has 2 values but `x` has 3"),
            "{message}"
        );
        assert!(!path.exists());
    }

    #[test]
    fn a_cloud_without_coordinates_is_refused() {
        let dir = temp_dir();
        let path = dir.join("no-xyz.ply");
        let (_, _, _, u, zncc) = cloud();
        let error = PlyWriter::new()
            .save(&path, vec![("u", u.as_slice()), ("zncc", zncc.as_slice())])
            .expect_err("no coordinates");
        assert!(
            error.to_string().contains("needs an `x` property"),
            "{error}"
        );
    }

    #[test]
    fn a_duplicate_or_malformed_property_name_is_refused() {
        let dir = temp_dir();
        let (x, y, z, _, _) = cloud();
        let duplicated = vec![
            ("x", x.as_slice()),
            ("y", y.as_slice()),
            ("x", z.as_slice()),
        ];
        let error = PlyWriter::new()
            .save(dir.join("dup.ply"), duplicated)
            .expect_err("a duplicate");
        assert!(error.to_string().contains("declared twice"), "{error}");

        // A space would truncate the name in a whitespace-separated header.
        let spaced = vec![
            ("x", x.as_slice()),
            ("y", y.as_slice()),
            ("z ", z.as_slice()),
        ];
        let error = PlyWriter::new()
            .save(dir.join("spaced.ply"), spaced)
            .expect_err("a malformed name");
        assert!(
            error
                .to_string()
                .contains("letters, digits and underscores"),
            "{error}"
        );
        let _ = std::fs::remove_file(dir.join("dup.ply"));
    }

    #[test]
    fn a_comment_that_would_break_the_header_is_refused() {
        let dir = temp_dir();
        let path = dir.join("comment.ply");
        let (x, y, z, u, zncc) = cloud();
        let mut writer = PlyWriter::new();
        writer.add_comment("subset 21 px\nproperty float evil");
        let error = writer
            .save(&path, columns(&x, &y, &z, &u, &zncc))
            .expect_err("a two-line comment");
        assert!(error.to_string().contains("must be one line"), "{error}");
        assert!(!path.exists());
    }

    #[test]
    fn units_and_comments_are_written_as_comment_lines() {
        let dir = temp_dir();
        let path = dir.join("provenance.ply");
        let (x, y, z, u, zncc) = cloud();
        let mut writer = PlyWriter::new();
        writer.set_units("mm");
        writer.add_comment("pair 3");
        writer.add_comment("subset 21 px");
        writer
            .save(&path, columns(&x, &y, &z, &u, &zncc))
            .expect("a write");
        let back = load_point_cloud(&path).expect("a read");
        assert_eq!(back.units(), Some("mm"));
        let version = format!("hicorr {}", crate::VERSION);
        assert_eq!(back.comments[0], version);
        assert_eq!(back.comments[1], "units mm");
        assert_eq!(back.comments[2], "pair 3");
        assert_eq!(back.comments[3], "subset 21 px");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn a_property_that_is_not_a_float_is_skipped_not_misread() {
        // The shape a scanner writes: colour bytes between the coordinates.
        // A reader that assumes every property is four bytes wide reads `red`
        // as the low byte of `y` and reports a cloud that is subtly shifted.
        let dir = temp_dir();
        let path = dir.join("colour.ply");
        let text = "ply\n\
             format ascii 1.0\n\
             element vertex 2\n\
             property float x\n\
             property uchar red\n\
             property uchar green\n\
             property uchar blue\n\
             property float y\n\
             property float z\n\
             end_header\n\
             1.5 255 0 0 2.5 3.5\n\
             4.5 0 255 0 5.5 6.5\n";
        std::fs::write(&path, text).expect("a hand-written file");
        let back = load_point_cloud(&path).expect("a read");
        assert_eq!(back.properties, vec!["x", "y", "z"]);
        assert_eq!(back.column("x"), Some([1.5f32, 4.5].as_slice()));
        assert_eq!(back.column("y"), Some([2.5f32, 5.5].as_slice()));
        assert_eq!(back.column("z"), Some([3.5f32, 6.5].as_slice()));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn a_binary_cloud_with_a_colour_property_keeps_the_floats_aligned() {
        // The same shape in binary, where the byte offsets are what matters.
        let dir = temp_dir();
        let path = dir.join("colour-bin.ply");
        let header = "ply\n\
             format binary_little_endian 1.0\n\
             element vertex 2\n\
             property float x\n\
             property uchar red\n\
             property float y\n\
             property float z\n\
             end_header\n";
        let mut bytes = header.as_bytes().to_vec();
        for (x, red, y, z) in [(1.5f32, 255u8, 2.5f32, 3.5f32), (4.5, 0, 5.5, 6.5)] {
            bytes.extend_from_slice(&x.to_le_bytes());
            bytes.push(red);
            bytes.extend_from_slice(&y.to_le_bytes());
            bytes.extend_from_slice(&z.to_le_bytes());
        }
        std::fs::write(&path, &bytes).expect("a hand-written file");
        let back = load_point_cloud(&path).expect("a read");
        assert_eq!(back.properties, vec!["x", "y", "z"]);
        assert_eq!(back.column("x"), Some([1.5f32, 4.5].as_slice()));
        assert_eq!(back.column("y"), Some([2.5f32, 5.5].as_slice()));
        assert_eq!(back.column("z"), Some([3.5f32, 6.5].as_slice()));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn a_big_endian_file_is_read() {
        let dir = temp_dir();
        let path = dir.join("big.ply");
        let header = "ply\n\
             format binary_big_endian 1.0\n\
             element vertex 2\n\
             property float x\n\
             property float y\n\
             property float z\n\
             end_header\n";
        let mut bytes = header.as_bytes().to_vec();
        for v in [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0] {
            bytes.extend_from_slice(&v.to_be_bytes());
        }
        std::fs::write(&path, &bytes).expect("a hand-written file");
        let back = load_point_cloud(&path).expect("a read");
        assert_eq!(back.column("x"), Some([1.0f32, 4.0].as_slice()));
        assert_eq!(back.column("z"), Some([3.0f32, 6.0].as_slice()));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn a_face_element_after_the_vertices_is_ignored() {
        let dir = temp_dir();
        let path = dir.join("faces.ply");
        let text = "ply\n\
             format ascii 1.0\n\
             element vertex 3\n\
             property float x\n\
             property float y\n\
             property float z\n\
             element face 1\n\
             property list uchar int vertex_indices\n\
             end_header\n\
             0 0 0\n\
             1 0 0\n\
             0 1 0\n\
             3 0 1 2\n";
        std::fs::write(&path, text).expect("a hand-written file");
        let back = load_point_cloud(&path).expect("a read");
        assert_eq!(back.len(), 3);
        assert_eq!(back.properties, vec!["x", "y", "z"]);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn a_file_that_ends_early_names_the_vertex_it_stopped_at() {
        let dir = temp_dir();
        let path = dir.join("short.ply");
        let text = "ply\n\
             format ascii 1.0\n\
             element vertex 5\n\
             property float x\n\
             property float y\n\
             property float z\n\
             end_header\n\
             0 0 0\n\
             1 1 1\n";
        std::fs::write(&path, text).expect("a hand-written file");
        let error = load_point_cloud(&path).expect_err("a truncated file");
        assert!(
            error.to_string().contains("ended after 2 of 5 vertices"),
            "{error}"
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn a_file_that_is_not_ply_says_so() {
        let dir = temp_dir();
        let path = dir.join("nope.ply");
        std::fs::write(&path, "x y z\n0 0 0\n").expect("a hand-written file");
        let error = load_point_cloud(&path).expect_err("not a PLY");
        assert!(error.to_string().contains("not a PLY file"), "{error}");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn a_vertex_property_declared_as_a_list_is_refused_with_the_reason() {
        let dir = temp_dir();
        let path = dir.join("list.ply");
        let text = "ply\n\
             format ascii 1.0\n\
             element vertex 1\n\
             property list uchar float x\n\
             end_header\n";
        std::fs::write(&path, text).expect("a hand-written file");
        let error = load_point_cloud(&path).expect_err("a list property");
        assert!(
            error.to_string().contains("declared as a `list`"),
            "{error}"
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn compact_drops_the_points_the_predicate_rejects_and_keeps_the_columns_aligned() {
        let (x, y, z, u, zncc) = cloud();
        let cols = columns(&x, &y, &z, &u, &zncc);
        // Drop point 1, the one with a zero displacement.
        let kept = compact(&cols, |i| i != 1);
        let borrowed = borrow_columns(&kept);
        assert_eq!(borrowed.len(), 5);
        assert_eq!(borrowed[0].1, [1.0f32, 3.0]);
        assert_eq!(borrowed[3].1, [-0.125f32, 0.044256978]);
        assert_eq!(borrowed[4].1, [0.9987f32, 0.5]);
    }

    #[test]
    fn compact_asks_the_predicate_once_per_point() {
        // The predicate is a caller's validity check, which reads three arrays
        // and compares three thresholds.  Calling it once per property would be
        // twelve times the work for a question with one answer per point.
        let (x, y, z, u, zncc) = cloud();
        let cols = columns(&x, &y, &z, &u, &zncc);
        // A `Cell`, not a `mut` binding: the predicate is `Fn` on purpose --
        // "which points do I keep" has one answer per point, and an `FnMut` would
        // invite a caller to make it depend on the order it is asked.
        let calls = std::cell::Cell::new(0);
        let _ = compact(&cols, |_| {
            calls.set(calls.get() + 1);
            true
        });
        assert_eq!(calls.get(), 3, "one call per point, not per property");
    }

    #[test]
    fn compact_on_a_ragged_column_set_truncates_rather_than_panicking() {
        // A ragged set is the writer's error to report.  This must not be the
        // place it turns into a panic.
        let (x, _, z, _, _) = cloud();
        let short = vec![0.0f32];
        let cols = vec![
            ("x", x.as_slice()),
            ("y", short.as_slice()),
            ("z", z.as_slice()),
        ];
        let kept = compact(&cols, |_| true);
        assert_eq!(kept[0].1.len(), 3);
        assert_eq!(kept[1].1.len(), 1);
    }

    #[test]
    fn a_compacted_cloud_writes_the_reduced_count() {
        let dir = temp_dir();
        let path = dir.join("compacted.ply");
        let (x, y, z, u, zncc) = cloud();
        let cols = columns(&x, &y, &z, &u, &zncc);
        let kept = compact(&cols, |i| i != 1);
        let mut writer = PlyWriter::new();
        // ASCII so the header can be read back as text and the count asserted
        // where it actually lives.
        writer.set_format(PlyFormat::Ascii);
        writer.save(&path, borrow_columns(&kept)).expect("a write");
        let text = std::fs::read_to_string(&path).expect("read back");
        assert!(text.contains("element vertex 2"), "{text}");
        let back = load_point_cloud(&path).expect("a read");
        assert_eq!(back.len(), 2);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn an_empty_cloud_is_a_valid_file() {
        let dir = temp_dir();
        let path = dir.join("empty.ply");
        let empty: Vec<f32> = Vec::new();
        let cols = vec![
            ("x", empty.as_slice()),
            ("y", empty.as_slice()),
            ("z", empty.as_slice()),
        ];
        PlyWriter::new().save(&path, cols).expect("a write");
        let back = load_point_cloud(&path).expect("a read");
        assert!(back.is_empty());
        assert_eq!(back.properties, vec!["x", "y", "z"]);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn a_negative_and_a_subnormal_value_survive_the_round_trip() {
        // The ASCII path renders with `Display`, which never uses exponent
        // notation, so a very small value becomes a long decimal string rather
        // than `1e-30`.  It must still parse back to the same bits.
        let dir = temp_dir();
        let path = dir.join("tiny.ply");
        let x = vec![0.0f32];
        let y = vec![0.0f32];
        let z = vec![0.0f32];
        let u = vec![-1.0e-30f32];
        let strain = vec![f32::MIN_POSITIVE];
        let mut writer = PlyWriter::new();
        writer.set_format(PlyFormat::Ascii);
        writer
            .save(
                &path,
                vec![
                    ("x", x.as_slice()),
                    ("y", y.as_slice()),
                    ("z", z.as_slice()),
                    ("u", u.as_slice()),
                    ("exx", strain.as_slice()),
                ],
            )
            .expect("a write");
        let back = load_point_cloud(&path).expect("a read");
        assert_eq!(back.column("u"), Some(u.as_slice()));
        assert_eq!(back.column("exx"), Some(strain.as_slice()));
        let _ = std::fs::remove_file(&path);
    }
}
