//! What the user typed in "New project" (D-001), plus the identity of the file.
//!
//! Everything here is *metadata about the project*, as opposed to
//! [`crate::params`], which is metadata about the *computation*. The split
//! matters because the two have different lifetimes: a project's name and type
//! are fixed the moment it is created (the type in particular decides which
//! viewports exist at all), while correlation parameters get edited constantly.

use serde::{Deserialize, Serialize};

use crate::time::Timestamp;

/// Which flavour of DIC a project performs.
///
/// This is the single most consequential field in the file: it decides which
/// viewports the window has, whether a calibration stage exists, and which of
/// the three correlation entry points runs. It is deliberately **not** an
/// enum of "features enabled" -- a stereo project is not a 2D project with an
/// extra tab, it is a different pipeline with different parameters.
///
/// The `serde` names are spelled out rather than derived: `rename_all =
/// "snake_case"` turns `Dic2D` into `"dic2_d"`, which is not the identifier
/// [`ProjectKind::as_str`] reports and not what anyone would write by hand.
/// Every variant's wire name must equal its `as_str`, and a test enforces it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ProjectKind {
    /// One camera, one image sequence, in-plane displacement and strain.
    #[serde(rename = "dic2d")]
    Dic2D,
    /// Two synchronised cameras, calibration, 3D reconstruction.
    #[serde(rename = "stereo")]
    Stereo,
    /// One camera stack, volume correlation (DVC).
    #[serde(rename = "dvc3d")]
    Dvc3D,
}

impl ProjectKind {
    /// `true` for [`ProjectKind::Dic2D`].
    #[inline]
    pub const fn is_2d(self) -> bool {
        matches!(self, ProjectKind::Dic2D)
    }

    /// `true` for [`ProjectKind::Stereo`].
    #[inline]
    pub const fn is_stereo(self) -> bool {
        matches!(self, ProjectKind::Stereo)
    }

    /// `true` for [`ProjectKind::Dvc3D`].
    #[inline]
    pub const fn is_volume(self) -> bool {
        matches!(self, ProjectKind::Dvc3D)
    }

    /// How many image sequences the pipeline consumes.
    ///
    /// Stereo needs two (left and right); the other two need one. The
    /// acquisition panel sizes its camera list from this, so it is worth
    /// deriving rather than hard-coding "2" at the call site.
    #[inline]
    pub const fn sequence_count(self) -> usize {
        match self {
            ProjectKind::Dic2D | ProjectKind::Dvc3D => 1,
            ProjectKind::Stereo => 2,
        }
    }

    /// Every variant, in the order D-001's radio group lists them.
    pub const ALL: [ProjectKind; 3] = [ProjectKind::Dic2D, ProjectKind::Stereo, ProjectKind::Dvc3D];

    /// Stable identifier used in the file and in i18n keys.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            ProjectKind::Dic2D => "dic2d",
            ProjectKind::Stereo => "stereo",
            ProjectKind::Dvc3D => "dvc3d",
        }
    }
}

impl std::fmt::Display for ProjectKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// The unit a length is expressed in.
///
/// Wire names are the short ASCII spellings from [`LengthUnit::as_str`] (`"mm"`,
/// not `"millimetre"`), so the file, the i18n key and the on-screen suffix all
/// derive from one identifier. [`LengthUnit::symbol`] is the one that may carry
/// a non-ASCII character, and it is only ever used for display.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LengthUnit {
    /// Image pixels. A length in pixels has no intrinsic physical size.
    #[serde(rename = "px")]
    Pixel,
    /// Micrometres (`µm`).
    #[serde(rename = "um")]
    Micrometre,
    /// Millimetres (`mm`) -- the default, and what a calibration target's
    /// spacing is normally quoted in.
    #[serde(rename = "mm")]
    Millimetre,
    /// Metres (`m`).
    #[serde(rename = "m")]
    Metre,
}

impl LengthUnit {
    /// The suffix appended to a number in the UI.
    #[inline]
    pub const fn symbol(self) -> &'static str {
        match self {
            LengthUnit::Pixel => "px",
            LengthUnit::Micrometre => "µm",
            LengthUnit::Millimetre => "mm",
            LengthUnit::Metre => "m",
        }
    }

    /// How many of this unit make up one millimetre, or `None` for
    /// [`LengthUnit::Pixel`].
    ///
    /// The `Option` is the point: a pixel is not a length, so "convert pixels
    /// to mm" is a question with no answer until a calibration or a pixel
    /// equivalent supplies one. Returning `None` forces the caller to decide
    /// what to do about that instead of quietly treating a pixel as 1 mm --
    /// which is exactly the bug that produces a strain field three orders of
    /// magnitude out.
    #[inline]
    pub const fn per_millimetre(self) -> Option<f64> {
        match self {
            LengthUnit::Pixel => None,
            LengthUnit::Micrometre => Some(1000.0),
            LengthUnit::Millimetre => Some(1.0),
            LengthUnit::Metre => Some(0.001),
        }
    }

    /// Every variant, in D-001's dropdown order.
    pub const ALL: [LengthUnit; 4] = [
        LengthUnit::Pixel,
        LengthUnit::Micrometre,
        LengthUnit::Millimetre,
        LengthUnit::Metre,
    ];

    /// Stable identifier used in the file and in i18n keys.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            LengthUnit::Pixel => "px",
            LengthUnit::Micrometre => "um",
            LengthUnit::Millimetre => "mm",
            LengthUnit::Metre => "m",
        }
    }
}

/// The units a project reports its results in.
///
/// A struct with one field rather than a bare [`LengthUnit`] so that adding
/// (say) a separate force or time unit later is a new field instead of a
/// breaking change to every call site.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Units {
    /// Unit for coordinates and displacements.
    pub length: LengthUnit,
}

impl Default for Units {
    fn default() -> Self {
        Units {
            length: LengthUnit::Millimetre,
        }
    }
}

/// The pixel dimensions of the image sequences.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ImageSize {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
}

impl ImageSize {
    /// Total pixel count, saturating rather than overflowing.
    ///
    /// Used to pick a texture budget and a preview downsampling factor, so a
    /// saturating answer is fine -- the number is only ever compared against
    /// thresholds.
    #[inline]
    pub const fn pixels(self) -> u64 {
        self.width as u64 * self.height as u64
    }

    /// `true` when both dimensions are even.
    ///
    /// D-001 requires this because the 3D reconstruction path halves the image
    /// during stereo matching; an odd dimension would make the two pyramid
    /// levels disagree by a pixel.
    #[inline]
    pub const fn is_even(self) -> bool {
        self.width % 2 == 0 && self.height % 2 == 0
    }
}

/// Which separator result tables are written with.
///
/// A four-way enum rather than [`hicorr_io::csv::Delimiter`] because the latter
/// wraps a `String` and accepts arbitrary separators, which cannot be
/// represented as a dropdown. Storing the *choice* keeps the file readable and
/// leaves validation in one place; [`DelimiterChoice::to_io`] converts at the
/// boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum DelimiterChoice {
    /// `,`
    #[default]
    #[serde(rename = "comma")]
    Comma,
    /// `;` -- the choice for locales where the comma is the decimal mark.
    #[serde(rename = "semicolon")]
    Semicolon,
    /// A tab character.
    #[serde(rename = "tab")]
    Tab,
    /// A single space.
    #[serde(rename = "space")]
    Space,
}

impl DelimiterChoice {
    /// The literal separator character(s).
    ///
    /// This is what goes into the file, so it is *not* the wire name -- see
    /// [`DelimiterChoice::as_ident`] for that.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            DelimiterChoice::Comma => ",",
            DelimiterChoice::Semicolon => ";",
            DelimiterChoice::Tab => "\t",
            DelimiterChoice::Space => " ",
        }
    }

    /// Stable identifier used in the file and in i18n keys.
    ///
    /// Distinct from [`DelimiterChoice::as_str`] because a tab is not a usable
    /// identifier and a comma collides with JSON punctuation. The same rule as
    /// the other enums applies: this is the wire name.
    #[inline]
    pub const fn as_ident(self) -> &'static str {
        match self {
            DelimiterChoice::Comma => "comma",
            DelimiterChoice::Semicolon => "semicolon",
            DelimiterChoice::Tab => "tab",
            DelimiterChoice::Space => "space",
        }
    }

    /// Build the writer-side delimiter.
    #[inline]
    pub fn to_io(self) -> hicorr_io::csv::Delimiter {
        // Cannot fail: every arm is a non-empty string with no newline, which
        // is exactly what `Delimiter::new` rejects. Spelled out rather than
        // `expect`-ed because a panic in a GUI on a save path is worse than a
        // comma.
        hicorr_io::csv::Delimiter::new(self.as_str())
            .unwrap_or_else(|_| hicorr_io::csv::Delimiter::comma())
    }

    /// Every variant, in D-001's dropdown order.
    pub const ALL: [DelimiterChoice; 4] = [
        DelimiterChoice::Comma,
        DelimiterChoice::Semicolon,
        DelimiterChoice::Tab,
        DelimiterChoice::Space,
    ];
}

/// How result tables are formatted on disk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct OutputSettings {
    /// Decimal places for fixed-notation output, `0..=17`.
    ///
    /// 17 is `f64`'s round-trip guarantee; the UI offers the full range even
    /// though [`hicorr_io::csv::TABLE_PRECISION`] (8) is the sensible default,
    /// because a user comparing against a original implementation may need to
    /// reproduce its exact digit count.
    pub precision: u8,
    /// Column separator.
    pub delimiter: DelimiterChoice,
}

impl Default for OutputSettings {
    fn default() -> Self {
        OutputSettings {
            precision: hicorr_io::csv::TABLE_PRECISION as u8,
            delimiter: DelimiterChoice::default(),
        }
    }
}

/// The project's identity: what it is called, what kind of DIC it does, and how
/// its numbers are quoted.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProjectMeta {
    /// Display name. Shown in the title bar and as the root of the project tree.
    pub name: String,
    /// Which pipeline this project runs. Decides the window's whole shape.
    pub kind: ProjectKind,
    /// Units for coordinates and displacements.
    pub units: Units,
    /// Pixel dimensions of the sequences, or `None` before any image is loaded.
    ///
    /// `None` is a real state, not a placeholder: a project can be created
    /// first and have its images imported afterwards (D-001 fills this in from
    /// the first frame when one is already selected, and locks it).
    pub image_size: Option<ImageSize>,
    /// Physical size of one pixel, in [`Units::length`].
    ///
    /// Only meaningful for 2D projects; a stereo project gets its scale from the
    /// calibration instead, and this value is then ignored. Defaults to `1.0`
    /// so that an uncalibrated 2D project reports displacements in pixels
    /// rather than refusing to report anything.
    pub pixel_size: f64,
    /// How result tables are written.
    pub output: OutputSettings,
    /// When the project was created.
    pub created: Timestamp,
    /// When the project was last written.
    pub modified: Timestamp,
    /// Free-form notes. Shown in the project panel; never parsed.
    #[serde(default)]
    pub notes: String,
}

impl Default for ProjectMeta {
    fn default() -> Self {
        ProjectMeta {
            name: String::new(),
            kind: ProjectKind::Stereo,
            units: Units::default(),
            image_size: None,
            pixel_size: 1.0,
            output: OutputSettings::default(),
            created: Timestamp::EPOCH,
            modified: Timestamp::EPOCH,
            notes: String::new(),
        }
    }
}

impl ProjectMeta {
    /// A fresh project named `name` performing `kind` DIC.
    ///
    /// Both timestamps are set to now; [`ProjectMeta::touch`] moves `modified`
    /// on each save.
    pub fn new(name: impl Into<String>, kind: ProjectKind) -> Self {
        let now = Timestamp::now();
        ProjectMeta {
            name: name.into(),
            kind,
            created: now,
            modified: now,
            ..ProjectMeta::default()
        }
    }

    /// Mark the project as written just now.
    pub fn touch(&mut self) {
        self.modified = Timestamp::now();
    }

    /// Check every field against the rules D-001 states, returning *all*
    /// violations rather than the first.
    ///
    /// All of them, because the dialog paints every offending field red at once;
    /// reporting one at a time would make the user submit repeatedly to discover
    /// a form they could have fixed in one pass.
    pub fn validate(&self) -> Result<(), Vec<MetaError>> {
        let mut errors = Vec::new();

        if let Err(e) = validate_name(&self.name) {
            errors.push(e);
        }
        if !self.pixel_size.is_finite() || self.pixel_size <= 0.0 {
            errors.push(MetaError::PixelSize(self.pixel_size));
        }
        if self.output.precision > 17 {
            errors.push(MetaError::Precision(self.output.precision));
        }
        if let Some(size) = self.image_size {
            if let Err(e) = validate_image_size(size) {
                errors.push(e);
            }
        }

        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors)
        }
    }

    /// `true` when the project has a usable physical scale without a calibration.
    #[inline]
    pub fn has_physical_scale(&self) -> bool {
        self.units.length.per_millimetre().is_some()
    }
}

/// A single rule from D-001's validation column that `meta` could not satisfy.
///
/// `PartialEq` but not `Eq`: [`MetaError::PixelSize`] carries an `f64`, and a
/// NaN payload has no reflexive equality. The GUI compares these to decide which
/// field to paint red, which only ever needs `PartialEq`.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum MetaError {
    /// The name is empty.
    #[error("project name must not be empty")]
    NameEmpty,
    /// The name is longer than 80 characters.
    #[error("project name is {0} characters; the limit is 80")]
    NameTooLong(usize),
    /// The name contains a character no common file system accepts.
    #[error("project name must not contain any of \\ / : * ? \" < > | (found `{0}`)")]
    NameHasIllegalChar(char),
    /// The pixel equivalent is zero, negative, NaN or infinite.
    #[error("pixel size must be a positive number, got {0}")]
    PixelSize(f64),
    /// The output precision exceeds what an `f64` round trip needs.
    #[error("output precision must be 0..=17, got {0}")]
    Precision(u8),
    /// An image dimension is out of range or odd.
    #[error(
        "image width and height must be even and between 16 and 65536, got {width} x {height}"
    )]
    ImageSize {
        /// The offending width.
        width: u32,
        /// The offending height.
        height: u32,
    },
}

/// The character set Windows, macOS and Linux all refuse in a file name.
const ILLEGAL_NAME_CHARS: [char; 9] = ['\\', '/', ':', '*', '?', '"', '<', '>', '|'];

/// Longest project name D-001 accepts.
pub const MAX_NAME_LEN: usize = 80;

/// Smallest image dimension D-001 accepts.
pub const MIN_IMAGE_DIM: u32 = 16;

/// Largest image dimension D-001 accepts.
pub const MAX_IMAGE_DIM: u32 = 65_536;

fn validate_name(name: &str) -> Result<(), MetaError> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return Err(MetaError::NameEmpty);
    }
    // Counted in characters, not bytes: the limit is about what fits in a
    // title bar, and a 80-character Chinese name is 240 bytes.
    if trimmed.chars().count() > MAX_NAME_LEN {
        return Err(MetaError::NameTooLong(trimmed.chars().count()));
    }
    if let Some(c) = trimmed.chars().find(|c| ILLEGAL_NAME_CHARS.contains(c)) {
        return Err(MetaError::NameHasIllegalChar(c));
    }
    Ok(())
}

fn validate_image_size(size: ImageSize) -> Result<(), MetaError> {
    let bad = |_| MetaError::ImageSize {
        width: size.width,
        height: size.height,
    };
    let in_range = |v: u32| (MIN_IMAGE_DIM..=MAX_IMAGE_DIM).contains(&v);
    if !in_range(size.width) || !in_range(size.height) || !size.is_even() {
        return Err(bad(()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_match_dialog_d001() {
        let meta = ProjectMeta::new("demo", ProjectKind::Stereo);
        assert_eq!(meta.output.precision, 8);
        assert_eq!(meta.output.delimiter, DelimiterChoice::Comma);
        assert_eq!(meta.pixel_size, 1.0);
        assert!(meta.image_size.is_none());
        assert_eq!(meta.kind, ProjectKind::Stereo);
        assert!(meta.validate().is_ok());
    }

    #[test]
    fn stereo_needs_two_sequences_and_the_others_one() {
        assert_eq!(ProjectKind::Stereo.sequence_count(), 2);
        assert_eq!(ProjectKind::Dic2D.sequence_count(), 1);
        assert_eq!(ProjectKind::Dvc3D.sequence_count(), 1);
    }

    #[test]
    fn pixel_has_no_physical_size() {
        assert!(LengthUnit::Pixel.per_millimetre().is_none());
        assert_eq!(LengthUnit::Micrometre.per_millimetre(), Some(1000.0));
        assert_eq!(LengthUnit::Millimetre.per_millimetre(), Some(1.0));
        assert_eq!(LengthUnit::Metre.per_millimetre(), Some(0.001));
    }

    #[test]
    fn name_rules_are_enforced() {
        let mut meta = ProjectMeta::new("ok", ProjectKind::Dic2D);
        assert!(meta.validate().is_ok());

        meta.name = "   ".into();
        assert_eq!(meta.validate().unwrap_err(), vec![MetaError::NameEmpty]);

        meta.name = "a".repeat(81);
        assert!(matches!(
            meta.validate().unwrap_err()[0],
            MetaError::NameTooLong(81)
        ));

        meta.name = "bad/name".into();
        assert!(matches!(
            meta.validate().unwrap_err()[0],
            MetaError::NameHasIllegalChar('/')
        ));

        // A multi-byte name is limited by characters, not bytes.
        meta.name = "测".repeat(80);
        assert!(meta.validate().is_ok());
    }

    #[test]
    fn every_violation_is_reported_at_once() {
        let mut meta = ProjectMeta::new("bad/name", ProjectKind::Dic2D);
        meta.pixel_size = 0.0;
        meta.output.precision = 40;
        meta.image_size = Some(ImageSize {
            width: 15,
            height: 100,
        });
        let errors = meta.validate().unwrap_err();
        assert_eq!(errors.len(), 4, "{errors:?}");
    }

    #[test]
    fn image_size_must_be_even_and_in_range() {
        let mut meta = ProjectMeta::new("ok", ProjectKind::Dic2D);
        meta.image_size = Some(ImageSize {
            width: 1280,
            height: 1024,
        });
        assert!(meta.validate().is_ok());

        meta.image_size = Some(ImageSize {
            width: 1281,
            height: 1024,
        });
        assert!(matches!(
            meta.validate().unwrap_err()[0],
            MetaError::ImageSize { .. }
        ));

        meta.image_size = Some(ImageSize {
            width: 8,
            height: 1024,
        });
        assert!(matches!(
            meta.validate().unwrap_err()[0],
            MetaError::ImageSize { .. }
        ));
    }

    #[test]
    fn wire_names_match_as_str() {
        // The file name, the i18n key and `as_str` are the same string by
        // contract. Deriving `rename_all` instead of spelling the names out is
        // how `Dic2D` became `"dic2_d"` once already.
        for kind in ProjectKind::ALL {
            let json = serde_json::to_string(&kind).expect("serialise");
            assert_eq!(json, format!("\"{}\"", kind.as_str()), "{kind:?}");
        }
        for unit in LengthUnit::ALL {
            let json = serde_json::to_string(&unit).expect("serialise");
            assert_eq!(json, format!("\"{}\"", unit.as_str()), "{unit:?}");
        }
        for choice in DelimiterChoice::ALL {
            let json = serde_json::to_string(&choice).expect("serialise");
            assert_eq!(json, format!("\"{}\"", choice.as_ident()), "{choice:?}");
        }
    }

    #[test]
    fn every_variant_round_trips_through_json() {
        for kind in ProjectKind::ALL {
            assert_eq!(
                serde_json::from_str::<ProjectKind>(&format!("\"{}\"", kind.as_str())).unwrap(),
                kind
            );
        }
        for unit in LengthUnit::ALL {
            assert_eq!(
                serde_json::from_str::<LengthUnit>(&format!("\"{}\"", unit.as_str())).unwrap(),
                unit
            );
        }
        for choice in DelimiterChoice::ALL {
            assert_eq!(
                serde_json::from_str::<DelimiterChoice>(&format!("\"{}\"", choice.as_ident()))
                    .unwrap(),
                choice
            );
        }
    }

    #[test]
    fn delimiter_choices_convert_to_the_writer() {
        for choice in DelimiterChoice::ALL {
            let d = choice.to_io();
            assert_eq!(d.to_string(), choice.as_str());
        }
    }

    #[test]
    fn non_finite_pixel_size_is_rejected() {
        let mut meta = ProjectMeta::new("ok", ProjectKind::Dic2D);
        meta.pixel_size = f64::NAN;
        assert!(matches!(
            meta.validate().unwrap_err()[0],
            MetaError::PixelSize(_)
        ));
        meta.pixel_size = f64::INFINITY;
        assert!(matches!(
            meta.validate().unwrap_err()[0],
            MetaError::PixelSize(_)
        ));
    }
}
