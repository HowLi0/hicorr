//! Low-level CSV primitives: delimiters, field splitting, and a buffered
//! writer that formats floats without allocating.
//!
//! This module deliberately holds **no policy**.  It knows nothing about POIs,
//! deformation or images; it just turns rows of numbers into bytes and back.
//! The `IO2D` / `IO3D` types in the sibling modules are the policy layer that
//! reproduces the original's exact column layout on top of this.
//!
//! Keeping the two apart is what makes the crate extensible: a caller who wants
//! a different column set, a different delimiter or a different precision can
//! drop to this layer without forking `IO2D`.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use hicorr_core::error::{CorrError, Result};

// ---------------------------------------------------------------------------
// Delimiter
// ---------------------------------------------------------------------------

/// The separator between columns.
///
/// The original implementation stores this as a bare `std::string` that defaults to `","` for
/// `IO2D` and -- a latent bug -- to the *empty string* for `IO3D`, so every
/// `IO3D` user has to remember `setDelimiter`.  Here both default to comma and
/// the value is validated once at construction, so an empty or newline-bearing
/// delimiter cannot silently produce an unparseable file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Delimiter(String);

impl Delimiter {
    /// A comma.
    #[inline]
    pub fn comma() -> Self {
        Delimiter(",".to_string())
    }

    /// A tab.
    #[inline]
    pub fn tab() -> Self {
        Delimiter("\t".to_string())
    }

    /// A semicolon.
    #[inline]
    pub fn semicolon() -> Self {
        Delimiter(";".to_string())
    }

    /// A space.
    #[inline]
    pub fn space() -> Self {
        Delimiter(" ".to_string())
    }

    /// Any other separator.
    ///
    /// Rejects an empty delimiter, and one containing a newline or a carriage
    /// return -- all three would make the output ambiguous or unreadable.
    pub fn new(s: impl Into<String>) -> Result<Self> {
        let s = s.into();
        if s.is_empty() {
            return Err(CorrError::Other("delimiter must not be empty".into()));
        }
        if s.contains('\n') || s.contains('\r') {
            return Err(CorrError::Other(
                "delimiter must not contain a newline".into(),
            ));
        }
        Ok(Delimiter(s))
    }

    /// The separator as a string slice.
    #[inline]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl Default for Delimiter {
    #[inline]
    fn default() -> Self {
        Delimiter::comma()
    }
}

impl std::fmt::Display for Delimiter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

// ---------------------------------------------------------------------------
// Field splitting
// ---------------------------------------------------------------------------

/// Split one CSV line into non-empty fields.
///
/// Mirrors the original implementation's hand-rolled scanner in one specific respect that matters
/// for parity: **empty fields are skipped**, not returned as empty strings.  A
/// row written as `1.0,2.0,` therefore yields two fields, not three, and a row
/// with a stray `1.0,,2.0` yields two as well.  Rust's own CSV readers would
/// report the empty field and shift every later column by one, so this is not a
/// detail that can be left to a generic parser.
///
/// Splitting is plain substring search, not a real CSV state machine: quoted
/// fields are not supported, matching the reference.  DIC result tables are
/// numbers only, so this is not a limitation in practice.
pub fn split_fields<'a>(line: &'a str, delimiter: &'a str) -> SplitFields<'a> {
    SplitFields {
        rest: Some(line),
        delimiter,
    }
}

/// Iterator returned by [`split_fields`].
///
/// Written as an explicit state machine rather than a closure chain: the
/// "skip empty fields" rule means one call can consume several separators, and
/// a recursive helper cannot express that because the recursion gets its own
/// cursor and would re-emit the field it was called to skip.
#[derive(Debug, Clone)]
pub struct SplitFields<'a> {
    /// `None` once the line is exhausted; `Some("")` is normalised away.
    rest: Option<&'a str>,
    delimiter: &'a str,
}

impl<'a> Iterator for SplitFields<'a> {
    type Item = &'a str;

    fn next(&mut self) -> Option<&'a str> {
        // `while let` rather than `loop` so exhaustion needs no separate check;
        // `Some("")` is still handled explicitly, because an empty slice is
        // what `find` leaves behind after a trailing delimiter.
        while let Some(r) = self.rest {
            if r.is_empty() {
                self.rest = None;
                return None;
            }
            let (field, next) = match r.find(self.delimiter) {
                Some(idx) => (&r[..idx], Some(&r[idx + self.delimiter.len()..])),
                None => (r, None),
            };
            self.rest = next;
            let field = field.trim();
            if !field.is_empty() {
                return Some(field);
            }
            // An empty field: fall through and look at the next one.
        }
        None
    }
}

/// Parse a single `f32` field, reporting the line number on failure.
#[inline]
pub fn parse_f32(field: &str, line: usize) -> Result<f32> {
    field.trim().parse::<f32>().map_err(|_| CorrError::Csv {
        line,
        message: format!("`{field}` is not a number"),
    })
}

// ---------------------------------------------------------------------------
// Float formatting
// ---------------------------------------------------------------------------

/// The precision the original implementation uses for POI tables and maps (`std::setprecision(8)`
/// with `std::ios::fixed`).
pub const TABLE_PRECISION: usize = 8;

/// The precision the original implementation uses for bare coordinate lists (`setprecision(4)`).
pub const POINT_PRECISION: usize = 4;

/// How a table is written: the three settings every CSV writer here shares.
///
/// # Why this is a type and not three arguments
///
/// `docs/ui/03-backend-binding.md` §S5's consistency gate is "for the same
/// images and the same parameters, the CSV the UI exports is byte-identical to
/// what `hicorr-cli dic2d` writes". That claim is only testable if *the same
/// parameters* names something. With the command line reading its three
/// settings off `--delimiter` / `--precision` / `--no-trailing-delimiter` and
/// the dialog reading its three off D-020's fields, the two agreeing is a
/// coincidence that no test can check -- and a coincidence is exactly what
/// drifts.
///
/// So both build one of these, and [`TableOptions::default`] is the command
/// line's own default. A test can then assert that the dialog's untouched
/// settings equal the CLI's untouched settings, which is a statement about a
/// value rather than about two lists of field names kept in step by hand.
#[derive(Debug, Clone, PartialEq)]
pub struct TableOptions {
    /// The column separator.
    pub delimiter: Delimiter,
    /// Fixed decimals, or the shortest lossless form.
    pub number_format: NumberFormat,
    /// Whether each row ends with the delimiter.  the original implementation emits it, so `true`
    /// is the setting that makes a diff against the reference clean.
    pub trailing_delimiter: bool,
    /// Whether the file starts with a row of column names.
    ///
    /// `true` is the reference's behaviour and the command line's: `hicorr-cli`
    /// has no `--no-header`. D-020 does have the checkbox, and this is what it
    /// sets -- so unchecking it is a change to a *file format* rather than a
    /// change to how a number is printed, which is exactly why it belongs in
    /// the same value as the delimiter rather than beside it.
    pub header: bool,
}

impl Default for TableOptions {
    /// The original implementation's defaults, which are also the command line's: comma, eight
    /// decimals, trailing delimiter present, header present.
    fn default() -> Self {
        TableOptions {
            delimiter: Delimiter::comma(),
            number_format: NumberFormat::default(),
            trailing_delimiter: true,
            header: true,
        }
    }
}

impl TableOptions {
    /// The shortest form that reads back exactly, with everything else default.
    ///
    /// A named constructor because `--shortest` is the one option that is not
    /// about presentation: it is the setting to use for a file that will be
    /// read back, and spelling it out at each call site is how one of them ends
    /// up forgetting it.
    pub fn shortest() -> Self {
        TableOptions {
            number_format: NumberFormat::Shortest,
            ..TableOptions::default()
        }
    }
}

/// How a float is rendered.
///
/// # Why this is not just a digit count
///
/// Fixed notation spends its digits on the *integer* part, so `Fixed(8)` is not
/// a fixed number of significant digits.  For a displacement of `12.5` it keeps
/// ten significant digits and an `f32` round trip is exact; for a strain of
/// `-0.089115955` it keeps seven and the value comes back as `-0.08911595`.
/// Since strain magnitudes are around `1e-3` and `f32` needs nine significant
/// digits, the reference's default silently costs about two digits of every
/// strain it writes.
///
/// [`NumberFormat::Shortest`] sidesteps the whole question.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NumberFormat {
    /// Fixed notation with `n` decimal places.  The reference's behaviour.
    Fixed(usize),
    /// The shortest decimal string that parses back to the same `f32`.
    ///
    /// Lossless by construction, and for typical DIC values *shorter* than
    /// `Fixed(8)`: `0.044256978` instead of `0.04425698`.  This is the right
    /// choice for anything that will be read back, and for any file whose size
    /// matters.
    Shortest,
}

impl Default for NumberFormat {
    fn default() -> Self {
        NumberFormat::Fixed(TABLE_PRECISION)
    }
}

impl NumberFormat {
    /// The number of decimal places, for callers that need a buffer estimate.
    ///
    /// `Shortest` reports 9, which is `f32`'s round-trip digit count -- the most
    /// it can ever need after the point for a value below 1.
    pub const fn decimals(self) -> usize {
        match self {
            NumberFormat::Fixed(n) => n,
            NumberFormat::Shortest => 9,
        }
    }
}

/// Append `value` to `out` in the given format.
///
/// `Fixed(n)` produces exactly what `format!("{value:.n$}")` does, including the
/// `inf` / `-inf` / `NaN` spellings and Rust's round-half-to-even on the exact
/// binary value.  It is routed through `core::fmt` on purpose: an
/// integer-scaling shortcut (`(v * 1e8).round()`) is a few nanoseconds faster
/// but disagrees with `core::fmt` on values whose scaled product lands on a
/// rounding tie, and silently changing the last digit of every strain in a
/// result table is not a trade worth making.  Writing into a caller-owned
/// `Vec<u8>` is what actually removes the cost here -- it is the per-value
/// `String` allocation, not the rounding, that dominates a naive writer.
#[inline]
pub fn push_number(out: &mut Vec<u8>, value: f32, format: NumberFormat) {
    // `Vec<u8>` is a `std::io::Write`, not a `std::fmt::Write`; `write!` picks
    // the io one, and that impl cannot fail.
    use std::io::Write as _;
    match format {
        NumberFormat::Fixed(precision) => {
            let _ = write!(out, "{value:.precision$}");
        }
        NumberFormat::Shortest => {
            // Rust's `Display` for `f32` emits the shortest string that parses
            // back to the same value, which is exactly the property wanted.
            let _ = write!(out, "{value}");
        }
    }
}

/// [`push_number`] at a fixed precision.
#[inline]
pub fn push_fixed(out: &mut Vec<u8>, value: f32, precision: usize) {
    push_number(out, value, NumberFormat::Fixed(precision));
}

/// Convenience wrapper returning an owned `String`.
pub fn format_fixed(value: f32, precision: usize) -> String {
    let mut buf = Vec::with_capacity(24);
    push_fixed(&mut buf, value, precision);
    // Every byte written by `push_number` is ASCII.
    String::from_utf8(buf).expect("float formatting is ASCII")
}

/// Format one row of `values` into `out`, terminator included.
///
/// A free function rather than a method so that a caller can format row bands
/// on several threads into independent buffers and concatenate them in order --
/// which is exactly what the dense map writers do.  The result is
/// byte-identical to writing the rows one at a time through [`CsvWriter`].
pub fn push_row(
    out: &mut Vec<u8>,
    values: &[f32],
    delimiter: &str,
    format: NumberFormat,
    trailing_delimiter: bool,
) {
    for (i, &v) in values.iter().enumerate() {
        if i > 0 {
            out.extend_from_slice(delimiter.as_bytes());
        }
        push_number(out, v, format);
    }
    if trailing_delimiter && !values.is_empty() {
        out.extend_from_slice(delimiter.as_bytes());
    }
    out.push(b'\n');
}

/// Upper bound on the bytes a row of `n` floats can occupy.
///
/// Used to pre-size the per-band buffers in the parallel map writer.  A finite
/// `f32` is at most ~3.4e38, which is 39 integer digits, plus a sign, a point,
/// and `precision` decimals; `nan`/`inf` are far shorter.  Overshooting is
/// harmless, so this rounds up generously rather than trying to be tight.
pub fn max_row_bytes(n: usize, precision: usize) -> usize {
    n.saturating_mul(precision.saturating_add(48))
}

// ---------------------------------------------------------------------------
// Writer
// ---------------------------------------------------------------------------

/// A buffered CSV writer.
///
/// Rows are assembled in a reusable in-memory buffer and flushed in large
/// blocks, so a million-POI table costs a handful of `write` syscalls instead
/// of a few million.  The struct also carries the two the original implementation quirks that
/// affect the byte layout of the output:
///
/// * `number_format` -- [`NumberFormat::Fixed`] with 8 decimals for tables and
///   maps, 4 for coordinate lists.
/// * `trailing_delimiter` -- the reference emits one after the last column of
///   every row (`1.0,2.0,`), which is what makes a diff against the original implementation output
///   clean.  Turn it off for output that is easier to read by hand.
///
/// The default 64 KiB buffer is sized so that even a very wide row (a 3D table
/// row is ~40 fields) is written with a single `write` call.
pub struct CsvWriter<W: Write = BufWriter<File>> {
    inner: W,
    delimiter: Delimiter,
    number_format: NumberFormat,
    trailing_delimiter: bool,
    /// Whether [`CsvWriter::header`] writes anything.
    ///
    /// A flag rather than a second method on every `save_*`, because the header
    /// is written by the same code that writes the rows and there are a dozen
    /// such writers. With it off, a `header` call is a no-op and the file starts
    /// at the first data row -- which is what D-020's 表头 checkbox asks for.
    ///
    /// Named `with_header` rather than `header` because the row method already
    /// has that name, and a field and a method cannot share one.
    with_header: bool,
    line: Vec<u8>,
    /// Number of fields written to `line` so far; decides whether a separator
    /// is needed before the next one.
    fields_in_line: usize,
}

impl CsvWriter<BufWriter<File>> {
    /// Create (or truncate) `path` and write to it.
    pub fn create(path: impl AsRef<Path>) -> Result<Self> {
        let file = File::create(path.as_ref()).map_err(|e| {
            CorrError::Other(format!("cannot create {}: {e}", path.as_ref().display()))
        })?;
        Ok(Self::with_writer(BufWriter::with_capacity(
            DEFAULT_BUFFER,
            file,
        )))
    }
}

/// The default output buffer size.
pub const DEFAULT_BUFFER: usize = 64 * 1024;

impl<W: Write> CsvWriter<W> {
    /// Wrap an arbitrary sink.
    pub fn with_writer(inner: W) -> Self {
        CsvWriter {
            inner,
            delimiter: Delimiter::default(),
            number_format: NumberFormat::default(),
            trailing_delimiter: true,
            with_header: true,
            line: Vec::with_capacity(512),
            fields_in_line: 0,
        }
    }

    /// Use a different separator.
    pub fn delimiter(mut self, d: Delimiter) -> Self {
        self.delimiter = d;
        self
    }

    /// Use a different number of decimal places.
    pub fn precision(mut self, p: usize) -> Self {
        self.number_format = NumberFormat::Fixed(p);
        self
    }

    /// Use a different number format, including the lossless
    /// [`NumberFormat::Shortest`].
    pub fn number_format(mut self, f: NumberFormat) -> Self {
        self.number_format = f;
        self
    }

    /// Emit (default) or omit the delimiter after the final column.
    pub fn trailing_delimiter(mut self, on: bool) -> Self {
        self.trailing_delimiter = on;
        self
    }

    /// Emit (default) or suppress the header row.
    pub fn write_header(mut self, on: bool) -> Self {
        self.with_header = on;
        self
    }

    /// Whether a header row would be written.
    #[inline]
    pub fn header_enabled(&self) -> bool {
        self.with_header
    }

    /// The separator this writer is using.
    #[inline]
    pub fn delimiter_ref(&self) -> &Delimiter {
        &self.delimiter
    }

    /// The number format this writer is using.
    #[inline]
    pub fn number_format_ref(&self) -> NumberFormat {
        self.number_format
    }

    /// The decimal places this writer is using, for buffer estimates.
    #[inline]
    pub fn precision_ref(&self) -> usize {
        self.number_format.decimals()
    }

    #[inline]
    fn separator(&mut self) {
        if self.fields_in_line > 0 {
            self.line
                .extend_from_slice(self.delimiter.as_str().as_bytes());
        }
        self.fields_in_line += 1;
    }

    /// Append a text column.
    #[inline]
    pub fn str_field(&mut self, s: &str) -> &mut Self {
        self.separator();
        self.line.extend_from_slice(s.as_bytes());
        self
    }

    /// Append an integer column.
    #[inline]
    pub fn int_field(&mut self, v: impl std::fmt::Display) -> &mut Self {
        self.separator();
        // `Vec<u8>` is an `io::Write`, so route through that rather than
        // `fmt::Write`.
        let _ = write!(self.line, "{v}");
        self
    }

    /// Append a float column at the writer's number format.
    #[inline]
    pub fn float_field(&mut self, v: f32) -> &mut Self {
        self.separator();
        push_number(&mut self.line, v, self.number_format);
        self
    }

    /// Append a float column at an explicit fixed precision.
    #[inline]
    pub fn float_field_at(&mut self, v: f32, precision: usize) -> &mut Self {
        self.separator();
        push_number(&mut self.line, v, NumberFormat::Fixed(precision));
        self
    }

    /// Append every element of a slice as float columns.
    pub fn float_fields(&mut self, vs: &[f32]) -> &mut Self {
        for &v in vs {
            self.float_field(v);
        }
        self
    }

    /// Append a header row built from `&str` labels.
    ///
    /// A no-op when the writer was built with `write_header(false)`, so that a
    /// writer which has no header setting of its own still produces a
    /// header-less file rather than a row of names where numbers belong.
    pub fn header(&mut self, labels: &[&str]) -> Result<()> {
        if !self.with_header {
            return Ok(());
        }
        for l in labels {
            self.str_field(l);
        }
        self.end_row()
    }

    /// Terminate the current row and write it out.
    pub fn end_row(&mut self) -> Result<()> {
        if self.trailing_delimiter && self.fields_in_line > 0 {
            self.line
                .extend_from_slice(self.delimiter.as_str().as_bytes());
        }
        self.line.push(b'\n');
        self.inner.write_all(&self.line)?;
        self.line.clear();
        self.fields_in_line = 0;
        Ok(())
    }

    /// Write a raw pre-formatted line (no delimiter or precision applied).
    pub fn raw_line(&mut self, line: &str) -> Result<()> {
        self.inner.write_all(line.as_bytes())?;
        self.inner.write_all(b"\n")?;
        Ok(())
    }

    /// Write already-formatted bytes verbatim.
    ///
    /// The parallel map writer formats row bands into independent buffers and
    /// hands them over here in order, so the output is byte-identical to the
    /// serial path without holding the whole file in memory.
    pub fn write_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        self.inner.write_all(bytes)?;
        Ok(())
    }

    /// Write a blank line -- `IO3D::saveMap3D` separates z slices this way.
    pub fn blank_line(&mut self) -> Result<()> {
        self.inner.write_all(b"\n")?;
        Ok(())
    }

    /// Flush the buffer.  Called automatically on drop, but the error is
    /// discarded there, so call this when a write failure must be reported.
    pub fn finish(mut self) -> Result<()> {
        self.inner.flush()?;
        Ok(())
    }

    /// Access the underlying sink.
    pub fn get_ref(&self) -> &W {
        &self.inner
    }
}

// ---------------------------------------------------------------------------
// Reader
// ---------------------------------------------------------------------------

/// A line-oriented reader over an in-memory file body.
///
/// Reading the whole file up front and splitting on newlines is both simpler
/// and faster than `BufRead::lines` for the sizes involved (a million-POI table
/// is a few tens of MB), and it lets the parser borrow `&str` slices instead of
/// allocating a `String` per line.
///
/// The first line is treated as a header and skipped, matching the reference,
/// which always does a `getline` before its parse loop.  Unlike the reference
/// the header is retained, so a loader can check it and say *which* file the
/// caller actually handed it -- see [`Self::header`].
pub struct CsvReader<'a> {
    /// The first line, kept for inspection.  `None` only for an empty body.
    header: Option<&'a str>,
    lines: std::str::Split<'a, char>,
    delimiter: &'a str,
    /// 1-based index of the line returned by the most recent `next_row*`.
    line_number: usize,
    /// The header has not been handled yet.
    header_pending: bool,
    /// Consume the header as a header (default) rather than as data.
    skip_header: bool,
}

impl<'a> CsvReader<'a> {
    /// Prepare to read `body`, treating the first line as a header.
    pub fn new(body: &'a str, delimiter: &'a str) -> Self {
        // A byte-order mark at the start of the file would otherwise corrupt
        // the first header cell and, worse, the first data cell of a
        // header-less file.
        let body = body.strip_prefix('\u{feff}').unwrap_or(body);
        // An empty body must report *no* header rather than an empty one:
        // `"".split('\n')` yields a single empty item, which would otherwise
        // look like a real (blank) first line.
        let (header, lines) = if body.is_empty() {
            (None, "".split('\n'))
        } else {
            let mut it = body.split('\n');
            (it.next(), it)
        };
        CsvReader {
            header,
            lines,
            delimiter,
            line_number: 0,
            header_pending: header.is_some(),
            skip_header: true,
        }
    }

    /// Treat the first line as data rather than as a header.
    pub fn without_header(mut self) -> Self {
        self.skip_header = false;
        self
    }

    /// The first line of the body, header or not.
    ///
    /// Available before any `next_row*` call.  The table loaders use it to
    /// reject a file that is clearly a *different* table shape instead of
    /// silently reinterpreting its columns.
    pub fn header(&self) -> Option<&'a str> {
        self.header.map(|h| h.strip_suffix('\r').unwrap_or(h))
    }

    /// The header split into its non-empty fields.
    pub fn header_fields(&self) -> Vec<&'a str> {
        match self.header() {
            Some(h) => split_fields(h, self.delimiter).collect(),
            None => Vec::new(),
        }
    }

    /// The 1-based line number of the most recently returned row.
    #[inline]
    pub fn line_number(&self) -> usize {
        self.line_number
    }

    /// Advance to the next non-empty data row, reusing `buf` for the fields.
    ///
    /// This is the primitive the table loaders use.  `next_row` is a thin
    /// allocating wrapper around it; a million-row table would otherwise pay a
    /// million `Vec` allocations purely for scratch space.
    ///
    /// `buf` is cleared before use.  The returned slices borrow the *file body*,
    /// not `self`, so they stay valid across later `next_row_into` calls -- that
    /// is what lets a caller hold one row while fetching the next.
    ///
    /// Trailing `\r` from CRLF files is stripped and blank lines are skipped, so
    /// a stray newline at the end of a file does not produce a spurious row.
    /// The original implementation instead indexes an empty `key_buffer` and reads past the end of
    /// a `std::vector`, which is undefined behaviour.
    pub fn next_row_into(&mut self, buf: &mut Vec<&'a str>) -> bool {
        buf.clear();
        loop {
            let line = if self.header_pending {
                self.header_pending = false;
                self.line_number = 1;
                if self.skip_header {
                    continue;
                }
                match self.header {
                    Some(h) => h,
                    None => continue,
                }
            } else {
                match self.lines.next() {
                    Some(l) => {
                        self.line_number += 1;
                        l
                    }
                    None => return false,
                }
            };
            let line = line.strip_suffix('\r').unwrap_or(line);
            if line.trim().is_empty() {
                continue;
            }
            buf.extend(split_fields(line, self.delimiter));
            if buf.is_empty() {
                continue;
            }
            return true;
        }
    }

    /// Advance to the next non-empty data row, allocating a `Vec` for it.
    ///
    /// Convenient for one-off reads and tests; prefer [`Self::next_row_into`]
    /// in a loop.
    pub fn next_row(&mut self) -> Option<Vec<&'a str>> {
        let mut buf = Vec::new();
        if self.next_row_into(&mut buf) {
            Some(buf)
        } else {
            None
        }
    }
}

/// Read a whole file into a `String`.
pub fn read_to_string(path: impl AsRef<Path>) -> Result<String> {
    let path = path.as_ref();
    std::fs::read_to_string(path)
        .map_err(|e| CorrError::Other(format!("cannot read {}: {e}", path.display())))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_delimiters_are_rejected() {
        assert!(Delimiter::new("").is_err());
        assert!(Delimiter::new("\n").is_err());
        assert!(Delimiter::new("a\nb").is_err());
        assert!(Delimiter::new("\r").is_err());
        assert!(Delimiter::new(",").is_ok());
        assert!(Delimiter::new("::").is_ok());
        assert_eq!(Delimiter::default(), Delimiter::comma());
    }

    #[test]
    fn split_fields_skips_empties() {
        let got: Vec<_> = split_fields("1.0,2.0,3.0,", ",").collect();
        assert_eq!(got, vec!["1.0", "2.0", "3.0"]);

        // The reference skips a hole in the middle too.
        let got: Vec<_> = split_fields("1.0,,3.0", ",").collect();
        assert_eq!(got, vec!["1.0", "3.0"]);

        // Whitespace around a field is trimmed.
        let got: Vec<_> = split_fields(" 1.0 , 2.0 ", ",").collect();
        assert_eq!(got, vec!["1.0", "2.0"]);

        // A multi-character delimiter is not split into single characters.
        let got: Vec<_> = split_fields("1.0::2.0::3.0", "::").collect();
        assert_eq!(got, vec!["1.0", "2.0", "3.0"]);

        // A single field, no delimiter at all.
        let got: Vec<_> = split_fields("42", ",").collect();
        assert_eq!(got, vec!["42"]);

        // Nothing but delimiters yields nothing.
        let got: Vec<_> = split_fields(",,", ",").collect();
        assert!(got.is_empty());

        // A trailing separator must not duplicate the last field.  An earlier
        // recursive implementation of the "skip empties" rule did exactly that,
        // because the recursive cursor had not consumed the separator the outer
        // one had, so it re-emitted the field it was called to skip.
        let got: Vec<_> = split_fields("1.0,,3.0", ",").collect();
        assert_eq!(
            got,
            vec!["1.0", "3.0"],
            "no duplicates from a double separator"
        );
        let got: Vec<_> = split_fields("1.0,2.0,,", ",").collect();
        assert_eq!(got, vec!["1.0", "2.0"]);
    }

    /// `push_fixed` must agree with `core::fmt` on every value, including the
    /// awkward ones.  This is the guard that lets the rest of the crate treat
    /// the output as canonical.
    ///
    /// Several literals below carry more digits than an `f32` can hold.  That is
    /// the point: they state the decimal value whose rounding is being tested,
    /// and the compiler's nearest-`f32` conversion is part of what is under
    /// test.  Trimming them to the suggested shorter form would hide which
    /// value was meant.
    #[test]
    #[allow(clippy::excessive_precision)]
    fn fixed_formatting_matches_core_fmt() {
        let mut cases: Vec<f32> = vec![
            0.0,
            -0.0,
            1.0,
            -1.0,
            0.5,
            0.25,
            1.0 / 3.0,
            -1.0 / 3.0,
            1e-8,
            -1e-8,
            123456.789,
            -123456.789,
            f32::MIN_POSITIVE,
            f32::MAX,
            f32::MIN,
            f32::EPSILON,
            1e-30,
            1e30,
            0.1 + 0.2,
            16777216.0, // 2^24, the last exactly-representable integer
            0.000123456789,
            99999999.99,
            // Values whose scaled product lands on a rounding tie.
            0.000000005,
            0.000000015,
            0.000000025,
            -0.000000005,
            1.000000005,
            2.000000005,
        ];
        // Plus a deterministic spread of pseudo-random values.
        let mut state = 0x243F_6A88u32;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        for _ in 0..20_000 {
            let bits = next();
            let magnitude = (next() % 30) as i32 - 15;
            let v = f32::from_bits(bits) * 10f32.powi(magnitude);
            if v.is_finite() {
                cases.push(v);
            }
        }

        for &v in &cases {
            for precision in [0usize, 1, 2, 4, 6, 8, 12] {
                let want = format!("{v:.precision$}");
                let got = format_fixed(v, precision);
                assert_eq!(got, want, "value {v} at precision {precision}");
            }
        }
    }

    #[test]
    fn non_finite_values_are_spelled_like_core_fmt() {
        for precision in [0usize, 4, 8] {
            for v in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                assert_eq!(format_fixed(v, precision), format!("{v:.precision$}"));
            }
        }
        // The spellings the reference produces, spelled out so a change is loud.
        assert_eq!(format_fixed(f32::NAN, 8), "NaN");
        assert_eq!(format_fixed(f32::INFINITY, 8), "inf");
        assert_eq!(format_fixed(f32::NEG_INFINITY, 8), "-inf");
    }

    #[test]
    fn writer_matches_the_reference_layout() {
        let mut buf: Vec<u8> = Vec::new();
        {
            let mut w = CsvWriter::with_writer(&mut buf);
            w.header(&["x", "y"]).unwrap();
            w.float_field(1.5).float_field(-2.25).end_row().unwrap();
            w.finish().unwrap();
        }
        // Trailing delimiter on every row, including the header -- that is what
        // the reference emits.
        assert_eq!(
            String::from_utf8(buf).unwrap(),
            "x,y,\n1.50000000,-2.25000000,\n"
        );
    }

    #[test]
    fn trailing_delimiter_can_be_disabled() {
        let mut buf: Vec<u8> = Vec::new();
        {
            let mut w = CsvWriter::with_writer(&mut buf).trailing_delimiter(false);
            w.header(&["x", "y"]).unwrap();
            w.float_field(1.5).float_field(-2.25).end_row().unwrap();
            w.finish().unwrap();
        }
        assert_eq!(
            String::from_utf8(buf).unwrap(),
            "x,y\n1.50000000,-2.25000000\n"
        );
    }

    #[test]
    fn writer_honours_a_custom_delimiter_and_precision() {
        let mut buf: Vec<u8> = Vec::new();
        {
            let mut w = CsvWriter::with_writer(&mut buf)
                .delimiter(Delimiter::tab())
                .precision(4)
                .trailing_delimiter(false);
            w.str_field("x").float_field(1.0 / 3.0).end_row().unwrap();
            w.finish().unwrap();
        }
        assert_eq!(String::from_utf8(buf).unwrap(), "x\t0.3333\n");
    }

    #[test]
    fn int_fields_are_not_given_decimals() {
        let mut buf: Vec<u8> = Vec::new();
        {
            let mut w = CsvWriter::with_writer(&mut buf).trailing_delimiter(false);
            w.int_field(7).float_field(1.0).end_row().unwrap();
            w.finish().unwrap();
        }
        assert_eq!(String::from_utf8(buf).unwrap(), "7,1.00000000\n");
    }

    #[test]
    fn blank_lines_are_emitted_for_volume_slices() {
        let mut buf: Vec<u8> = Vec::new();
        {
            let mut w = CsvWriter::with_writer(&mut buf).trailing_delimiter(false);
            w.float_field(1.0).end_row().unwrap();
            w.blank_line().unwrap();
            w.float_field(2.0).end_row().unwrap();
            w.finish().unwrap();
        }
        assert_eq!(
            String::from_utf8(buf).unwrap(),
            "1.00000000\n\n2.00000000\n"
        );
    }

    #[test]
    fn reader_skips_the_header_and_blank_lines() {
        let body = "x,y\r\n1,2\r\n\r\n3,4\r\n";
        let mut r = CsvReader::new(body, ",");
        let row = r.next_row().unwrap();
        assert_eq!(row, vec!["1", "2"]);
        let row = r.next_row().unwrap();
        assert_eq!(row, vec!["3", "4"]);
        assert!(r.next_row().is_none());
    }

    #[test]
    fn reader_can_skip_the_header_handling() {
        let body = "1,2\n3,4\n";
        let mut r = CsvReader::new(body, ",").without_header();
        assert_eq!(r.next_row().unwrap(), vec!["1", "2"]);
        assert_eq!(r.next_row().unwrap(), vec!["3", "4"]);
        assert!(r.next_row().is_none());
    }

    #[test]
    fn reader_strips_a_byte_order_mark() {
        let body = "\u{feff}x,y\n1,2\n";
        let mut r = CsvReader::new(body, ",");
        assert_eq!(r.next_row().unwrap(), vec!["1", "2"]);
    }

    #[test]
    fn reader_reports_the_line_number() {
        let body = "x,y\n1,2\n\n3,4\n";
        let mut r = CsvReader::new(body, ",");
        r.next_row();
        assert_eq!(r.line_number(), 2);
        r.next_row();
        assert_eq!(r.line_number(), 4);
    }

    /// The reuse path must behave exactly like the allocating one, and a row
    /// must survive the next call -- the loaders hold the fields while they
    /// parse, then fetch the following row.
    #[test]
    fn next_row_into_reuses_the_buffer_and_keeps_rows_valid() {
        let body = "x,y,z\n1,2,3\n4,5,6\n";
        let mut r = CsvReader::new(body, ",");
        let mut buf = Vec::new();

        assert!(r.next_row_into(&mut buf));
        assert_eq!(buf, vec!["1", "2", "3"]);
        let first = buf[0];
        let first_len = buf.capacity();

        assert!(r.next_row_into(&mut buf));
        assert_eq!(buf, vec!["4", "5", "6"]);
        // The previous row is still readable: the fields borrow the body.
        assert_eq!(first, "1");
        // And the buffer was reused rather than reallocated.
        assert_eq!(buf.capacity(), first_len);

        assert!(!r.next_row_into(&mut buf));
        assert!(buf.is_empty());
    }

    #[test]
    fn parse_f32_reports_the_offending_line() {
        let e = parse_f32("abc", 7).unwrap_err();
        let msg = e.to_string();
        assert!(msg.contains("line 7"), "{msg}");
        assert!(msg.contains("abc"), "{msg}");
        assert_eq!(parse_f32(" 1.5 ", 1).unwrap(), 1.5);
    }

    #[test]
    fn header_is_available_for_inspection() {
        let mut r = CsvReader::new("x,y,u,v\r\n1,2,3,4\n", ",");
        assert_eq!(r.header(), Some("x,y,u,v"));
        assert_eq!(r.header_fields(), vec!["x", "y", "u", "v"]);
        // Still readable after the header has been consumed.
        assert_eq!(r.next_row().unwrap(), vec!["1", "2", "3", "4"]);
        assert_eq!(r.header(), Some("x,y,u,v"));

        // An empty body has no header at all.
        assert_eq!(CsvReader::new("", ",").header(), None);
        assert!(CsvReader::new("", ",").header_fields().is_empty());
    }

    /// The header must survive `without_header`, and the first line must then
    /// be yielded as data -- otherwise a header-less file silently loses a row.
    #[test]
    fn without_header_yields_the_first_line_as_data() {
        let mut r = CsvReader::new("1,2\n3,4\n", ",").without_header();
        assert_eq!(r.next_row().unwrap(), vec!["1", "2"]);
        assert_eq!(r.line_number(), 1);
        assert_eq!(r.next_row().unwrap(), vec!["3", "4"]);
        assert_eq!(r.line_number(), 2);
        assert!(r.next_row().is_none());
    }

    #[test]
    fn push_row_matches_the_writer_byte_for_byte() {
        let rows: [&[f32]; 3] = [&[1.0, -2.5], &[0.0], &[f32::NAN, 1e30]];
        for precision in [0usize, 4, 8] {
            for trailing in [true, false] {
                let mut via_writer: Vec<u8> = Vec::new();
                {
                    let mut w = CsvWriter::with_writer(&mut via_writer)
                        .precision(precision)
                        .trailing_delimiter(trailing);
                    for row in rows {
                        for &v in row {
                            w.float_field(v);
                        }
                        w.end_row().unwrap();
                    }
                    w.finish().unwrap();
                }

                let mut via_push: Vec<u8> = Vec::new();
                for row in rows {
                    push_row(
                        &mut via_push,
                        row,
                        ",",
                        NumberFormat::Fixed(precision),
                        trailing,
                    );
                }

                assert_eq!(
                    via_push, via_writer,
                    "precision {precision}, trailing {trailing}"
                );
            }
        }
    }

    /// `Shortest` must round-trip every `f32` bit-exactly, which `Fixed(8)`
    /// demonstrably cannot do for small magnitudes.
    #[test]
    fn shortest_formatting_is_lossless() {
        let mut cases: Vec<f32> = vec![
            0.0,
            -0.0,
            1.0,
            -1.0,
            // Strain-sized values, where 8 fixed decimals are not enough.
            -0.089115955,
            0.044256978,
            -1.45500035e-5,
            3.4028235e-5,
            f32::MIN_POSITIVE,
            f32::MAX,
            f32::MIN,
            f32::EPSILON,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ];
        let mut state = 0x9E37_79B9u32;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        for _ in 0..20_000 {
            let bits = next();
            let magnitude = (next() % 60) as i32 - 30;
            let v = f32::from_bits(bits) * 10f32.powi(magnitude);
            if v.is_finite() {
                cases.push(v);
            }
        }

        for &v in &cases {
            let text = {
                let mut buf = Vec::new();
                push_number(&mut buf, v, NumberFormat::Shortest);
                String::from_utf8(buf).unwrap()
            };
            let back: f32 = text.parse().unwrap();
            if v.is_nan() {
                assert!(back.is_nan(), "{text}");
            } else {
                // `==` rather than bit comparison, so -0.0 == 0.0 passes.
                assert_eq!(back, v, "`{text}` did not round-trip {v}");
            }
        }
    }

    /// The concrete case that motivated the variant: a strain that `Fixed(8)`
    /// silently truncates.
    #[test]
    fn shortest_is_shorter_than_fixed_eight_for_small_values() {
        let v = -0.089115955f32;
        assert_eq!(format_fixed(v, 8), "-0.08911595");
        let mut buf = Vec::new();
        push_number(&mut buf, v, NumberFormat::Shortest);
        let shortest = String::from_utf8(buf).unwrap();
        assert_eq!(shortest, "-0.089115955");
        assert!(shortest.len() > "-0.08911595".len());
        // The fixed form loses the last digit; the shortest form does not.
        assert_ne!("-0.08911595".parse::<f32>().unwrap(), v);
        assert_eq!(shortest.parse::<f32>().unwrap(), v);

        // For an ordinary displacement the shortest form is the *shorter* one.
        let mut buf = Vec::new();
        push_number(&mut buf, 1.25f32, NumberFormat::Shortest);
        assert_eq!(String::from_utf8(buf).unwrap(), "1.25");
    }

    #[test]
    fn shortest_survives_a_round_trip_through_the_writer() {
        let mut buf: Vec<u8> = Vec::new();
        {
            let mut w = CsvWriter::with_writer(&mut buf)
                .number_format(NumberFormat::Shortest)
                .trailing_delimiter(false);
            w.float_field(1.0).float_field(0.1).end_row().unwrap();
            w.finish().unwrap();
        }
        assert_eq!(String::from_utf8(buf).unwrap(), "1,0.1\n");
        assert_eq!(NumberFormat::Shortest.decimals(), 9);
    }

    #[test]
    fn max_row_bytes_is_an_upper_bound() {
        for precision in [0usize, 4, 8] {
            for v in [f32::MIN, f32::MAX, f32::MIN_POSITIVE, 0.0, f32::NAN] {
                let mut buf = Vec::new();
                push_row(&mut buf, &[v], ",", NumberFormat::Fixed(precision), true);
                assert!(
                    buf.len() <= max_row_bytes(1, precision),
                    "{v} at precision {precision} needs {} bytes",
                    buf.len()
                );
            }
        }
    }

    #[test]
    fn the_default_number_format_is_the_reference_precision() {
        assert_eq!(NumberFormat::default(), NumberFormat::Fixed(8));
        assert_eq!(NumberFormat::Fixed(8).decimals(), 8);
        assert_eq!(NumberFormat::Fixed(0).decimals(), 0);
    }
}
