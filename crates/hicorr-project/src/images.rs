//! Imported image sequences: what D-004 produces and what everything else reads.
//!
//! # Why the resolved file list is stored, not just the recipe
//!
//! D-004 describes a sequence by a *recipe*: a directory, a wildcard, whether to
//! recurse, how to sort, and an index range with a step. The obvious storage is
//! the recipe, and to re-scan on open.
//!
//! That is wrong for a scientific tool. Re-scanning means the set of frames a
//! result was computed from depends on the state of a directory at some later
//! date -- add one file to `images/` and a project that produced a published
//! figure silently acquires a different frame 37. The whole point of a project
//! file is that the parameters *and the inputs* are pinned.
//!
//! So both are stored. The recipe is kept so the sequence can be re-scanned on
//! request (the user added the frames they forgot, and wants them picked up),
//! and the resolved list is kept so that everything else -- correlation, the
//! timeline, the CLI, a colleague opening the project -- reads the same frames
//! in the same order without consulting the file system at all.
//!
//! # On the sort order
//!
//! `hicorr_io::image::slice_paths` is the definition of sequence order for a
//! caller that has only a directory, and its documentation is explicit that it
//! sorts lexicographically, so `frame_9` comes *after* `frame_10`. That is
//! correct for a streaming loader and wrong for a user, and D-004 therefore
//! makes **natural order** the default.
//!
//! The two do not conflict, because they answer different questions. `slice_paths`
//! answers "in what order would I read this directory"; this module answers "in
//! what order did the user import these files", and once the answer is written
//! into the project it is the only answer anyone reads. Nothing re-derives it.

use std::cmp::Ordering;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use hicorr_core::image::Image2D;

use crate::layout::ProjectLayout;
use crate::meta::ImageSize;
use crate::time::Timestamp;

/// The wildcard D-004 offers by default.
pub const DEFAULT_PATTERN: &str = "*.png";

/// Extensions treated as images when the pattern is empty.
///
/// Kept here rather than asking the `image` crate, because the data layer must
/// not depend on a decoder to list a directory. `hicorr-io` is the authority on
/// what can actually be *decoded*; this list is the superset a user could
/// reasonably mean, and a file on it that fails to decode is reported by the
/// loader with the file's name rather than silently skipped.
pub const IMAGE_EXTENSIONS: [&str; 8] = ["png", "tif", "tiff", "bmp", "jpg", "jpeg", "pgm", "ppm"];

/// The subdirectory of a [`SequenceSource::PairFolders`] root that defines the
/// frame index.
pub const LEFT_DIR: &str = "L";

/// The subdirectory holding the other side of each pair.
pub const RIGHT_DIR: &str = "R";

/// Which side of a stereo pair a caller is asking about.
///
/// A named enum rather than a `bool` because the two sides are symmetric and a
/// bare `true` at a call site says nothing about which camera it selects. The
/// design's viewport ① is the left camera and viewport ② the right, and both
/// need to ask the same question of the same sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Side {
    /// The `L/` side, which is what [`Sequence::files`] holds.
    Left,
    /// The `R/` side, derived from the left by swapping the path component.
    Right,
}

impl Side {
    /// Both sides, in the order a pair is written.
    pub const ALL: [Side; 2] = [Side::Left, Side::Right];

    /// The subdirectory this side lives in.
    pub fn dir(self) -> &'static str {
        match self {
            Side::Left => LEFT_DIR,
            Side::Right => RIGHT_DIR,
        }
    }

    /// The other side.
    pub fn opposite(self) -> Side {
        match self {
            Side::Left => Side::Right,
            Side::Right => Side::Left,
        }
    }
}

/// Where a sequence's frames come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SequenceSource {
    /// Every matching file in one directory.
    #[serde(rename = "folder")]
    Folder,
    /// One multi-page TIFF, whose pages are the frames.
    #[serde(rename = "multi_page_tiff")]
    MultiPageTiff,
    /// An explicit list of files, in the order given.
    #[serde(rename = "file_list")]
    FileList,
    /// One directory holding `L/` and `R/`, one frame pair per index.
    #[serde(rename = "pair_folders")]
    PairFolders,
}
impl SequenceSource {
    /// Every source, for the D-004 radio group and the round-trip test.
    pub const ALL: [SequenceSource; 4] = [
        SequenceSource::Folder,
        SequenceSource::MultiPageTiff,
        SequenceSource::FileList,
        SequenceSource::PairFolders,
    ];

    /// The stable identifier written to `project.json`.
    pub fn as_str(self) -> &'static str {
        match self {
            SequenceSource::Folder => "folder",
            SequenceSource::MultiPageTiff => "multi_page_tiff",
            SequenceSource::FileList => "file_list",
            SequenceSource::PairFolders => "pair_folders",
        }
    }

    /// The name to put in front of a user.
    ///
    /// Separate from [`SequenceSource::as_str`], which is a *file format*
    /// identifier and must stay stable -- `multi_page_tiff` is not something to
    /// show anyone, and changing it would break every project on disk.
    pub fn label(self) -> &'static str {
        match self {
            SequenceSource::Folder => "folder",
            SequenceSource::MultiPageTiff => "multi-page TIFF",
            SequenceSource::FileList => "file list",
            SequenceSource::PairFolders => "paired folders",
        }
    }

    /// `true` when the source has two sides per frame.
    pub fn is_stereo(self) -> bool {
        matches!(self, SequenceSource::PairFolders)
    }
}

impl std::fmt::Display for SequenceSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.label())
    }
}

/// How the files are ordered before the index range is applied.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum SortOrder {
    /// Digits compare as numbers: `frame_9` before `frame_10`. D-004's default.
    #[default]
    #[serde(rename = "natural")]
    Natural,
    /// `frame_10` before `frame_9`, as `slice_paths` does.
    #[serde(rename = "lexicographic")]
    Lexicographic,
    /// Oldest first.
    #[serde(rename = "modified")]
    Modified,
}

impl SortOrder {
    /// Every order, for the D-004 dropdown.
    pub const ALL: [SortOrder; 3] = [
        SortOrder::Natural,
        SortOrder::Lexicographic,
        SortOrder::Modified,
    ];

    /// The stable identifier written to `project.json`.
    pub fn as_str(self) -> &'static str {
        match self {
            SortOrder::Natural => "natural",
            SortOrder::Lexicographic => "lexicographic",
            SortOrder::Modified => "modified",
        }
    }
}

/// D-004's 图像选项 tab: how each frame is turned into the single-channel `f32`
/// plane the algorithm works in.
///
/// # Why these are recorded and the display settings are not
///
/// Everything here changes the pixels the correlation sees, so a result is only
/// reproducible if the same options are re-applied -- which means they belong to
/// the project. D-066's brightness and contrast are the opposite: they change
/// only what is drawn, and putting them here would make two runs that produced
/// identical numbers look like different experiments.
///
/// [`ImportOptions::display_normalise`] is the one field that is not a pixel
/// option. It is here because D-004 collects it, and it is named to say so: a
/// call site that reads `options.display_normalise` cannot be mistaken for one
/// that normalises before correlating.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ImportOptions {
    /// How a colour frame becomes one channel.
    #[serde(default)]
    pub color: ColorConversion,
    /// Which Bayer mosaic the sensor uses. Only read when
    /// [`ImportOptions::color`] is [`ColorConversion::BayerDemosaic`].
    #[serde(default)]
    pub bayer: BayerPattern,
    /// How the sample depth is interpreted.
    #[serde(default)]
    pub depth: BitDepth,
    /// Whether grey values are flipped, for a setup where the specimen is
    /// brighter than its background.
    #[serde(default)]
    pub invert: bool,
    /// Crop applied on import, in source pixels. `None` keeps the whole frame.
    #[serde(default)]
    pub crop: Option<Crop>,
    /// Integer decimation, one of [`DOWNSAMPLE_FACTORS`].
    #[serde(default = "one_u32")]
    pub downsample: u32,
    /// Display-only intensity mapping -- see the type docs.
    #[serde(default)]
    pub display_normalise: Normalisation,
}

/// `serde` default for [`ImportOptions::downsample`].
fn one_u32() -> u32 {
    1
}

/// The decimation factors D-004 offers.
pub const DOWNSAMPLE_FACTORS: [u32; 3] = [1, 2, 4];

impl Default for ImportOptions {
    fn default() -> Self {
        ImportOptions {
            color: ColorConversion::Auto,
            bayer: BayerPattern::Rggb,
            depth: BitDepth::Auto,
            invert: false,
            crop: None,
            downsample: 1,
            display_normalise: Normalisation::None,
        }
    }
}

impl ImportOptions {
    /// `true` when a frame is smaller after import than on disk.
    pub fn reduces_resolution(&self) -> bool {
        self.crop.is_some() || self.downsample > 1
    }

    /// Check the options, against a frame size when one is known.
    ///
    /// The size is what "x + w ≤ W" needs, and it is not available until a frame
    /// has been measured -- so `None` checks everything that can be checked
    /// without one rather than skipping the call.
    pub fn validate(&self, size: Option<ImageSize>) -> Result<(), SequenceError> {
        if !DOWNSAMPLE_FACTORS.contains(&self.downsample) {
            return Err(SequenceError::BadDownsample {
                factor: self.downsample,
            });
        }

        let (Some(size), Some(crop)) = (size, self.crop) else {
            return Ok(());
        };

        if crop.width == 0 || crop.height == 0 {
            return Err(SequenceError::EmptyCrop { crop, size });
        }
        // Summed in `u64` so a huge `x` cannot wrap into a passing total.
        let right = u64::from(crop.x) + u64::from(crop.width);
        let bottom = u64::from(crop.y) + u64::from(crop.height);
        if right > u64::from(size.width) || bottom > u64::from(size.height) {
            return Err(SequenceError::CropOutOfBounds { crop, size });
        }

        Ok(())
    }

    /// Apply the pixel-level options to a freshly decoded frame.
    ///
    /// The recipe in the project is only meaningful if the correlation and the
    /// viewport see the *same* pixels, so both call this and neither re-derives
    /// what it means. A viewer that showed the uncropped frame while the tree
    /// reported the cropped size would be worse than one that showed nothing.
    ///
    /// # What is deliberately not here
    ///
    /// [`ImportOptions::color`], [`ImportOptions::bayer`] and
    /// [`ImportOptions::depth`] are *decoding* options: they say how to read a
    /// file, and `hicorr_io::image::load_image_2d` has already applied them by
    /// the time this is called -- it returns one grayscale channel at the
    /// source's native depth. Re-applying `depth` here would quantise exactly
    /// the resolution the loader exists to preserve.
    ///
    /// [`ImportOptions::display_normalise`] is absent for the opposite reason:
    /// it is a display hint that D-004 documents as not changing the pixels fed
    /// to the algorithm, so it belongs to the viewer, not to the data. See
    /// `docs/ui/03-backend-binding.md` for the open question about how it should
    /// relate to D-066's 自动拉伸.
    pub fn apply(&self, image: &Image2D) -> Result<Image2D, SequenceError> {
        let mut out = image.clone();

        if self.invert {
            // Inverted about the *nominal* ceiling, not the frame's own
            // maximum: inverting about a per-frame maximum would map the same
            // specimen to different values on different frames, and the
            // difference between the frames is the measurement.
            let ceiling = hicorr_io::image::nominal_max_value(&out);
            out.map_in_place(|v| ceiling - v);
        }

        if let Some(crop) = self.crop {
            out = cropped(&out, crop)?;
        }

        if self.downsample > 1 {
            out = decimated(&out, self.downsample)?;
        }

        Ok(out)
    }
}

/// `image` reduced to `crop`, or the error naming what did not fit.
///
/// [`ImportOptions::validate`] is the gate that should have run first; this
/// repeats the arithmetic because a `Crop` can also arrive from a hand-edited
/// project file, and reading outside the frame must be an error rather than a
/// panic.
fn cropped(image: &Image2D, crop: Crop) -> Result<Image2D, SequenceError> {
    let size = ImageSize {
        width: image.width() as u32,
        height: image.height() as u32,
    };
    if crop.width == 0 || crop.height == 0 {
        return Err(SequenceError::EmptyCrop { crop, size });
    }
    let right = u64::from(crop.x) + u64::from(crop.width);
    let bottom = u64::from(crop.y) + u64::from(crop.height);
    if right > u64::from(size.width) || bottom > u64::from(size.height) {
        return Err(SequenceError::CropOutOfBounds { crop, size });
    }

    let (width, height) = (crop.width as usize, crop.height as usize);
    let (left, top) = (crop.x as usize, crop.y as usize);
    let mut out = Image2D::new(width, height);
    for row in 0..height {
        let source = image.row(row + top);
        out.row_mut(row)
            .copy_from_slice(&source[left..left + width]);
    }
    Ok(out)
}

/// `image` decimated by an integer factor, averaging each block.
///
/// Averaging rather than taking every n-th pixel: decimation exists for
/// previewing a large frame, and point-sampling a speckle pattern aliases it
/// into something that no longer resembles the pattern being correlated -- so
/// the preview would misrepresent the very thing it is there to preview.
fn decimated(image: &Image2D, factor: u32) -> Result<Image2D, SequenceError> {
    if !DOWNSAMPLE_FACTORS.contains(&factor) {
        return Err(SequenceError::BadDownsample { factor });
    }
    if factor <= 1 {
        return Ok(image.clone());
    }

    let factor = factor as usize;
    let (source_width, source_height) = (image.width(), image.height());
    // Integer division, matching `Sequence::processed_size`, so the reported
    // size and the real one cannot drift apart. `max(1)` because a frame
    // smaller than the factor still has to produce something.
    let width = (source_width / factor).max(1);
    let height = (source_height / factor).max(1);

    let mut out = Image2D::new(width, height);
    for row in 0..height {
        // Clamped rather than assumed: a frame narrower than the factor would
        // otherwise read past its last row.
        let top = row * factor;
        let bottom = ((row + 1) * factor).min(source_height);
        for column in 0..width {
            let left = column * factor;
            let right = ((column + 1) * factor).min(source_width);

            let mut sum = 0.0f32;
            for y in top..bottom {
                // A slice sum rather than an index loop: the block is
                // contiguous by construction, and `left..right` is non-empty
                // because `width` was already divided by `factor`.
                let line = image.row(y);
                sum += line[left..right].iter().sum::<f32>();
            }
            let count = ((bottom - top) * (right - left)).max(1) as f32;
            *out.at_mut(row, column) = sum / count;
        }
    }
    Ok(out)
}

/// A rectangular region of a frame, in source pixels, with the origin at the
/// top-left.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Crop {
    /// Left edge.
    pub x: u32,
    /// Top edge.
    pub y: u32,
    /// Width, at least 1.
    pub width: u32,
    /// Height, at least 1.
    pub height: u32,
}

impl Crop {
    /// The whole of `size`.
    pub fn full(size: ImageSize) -> Self {
        Crop {
            x: 0,
            y: 0,
            width: size.width,
            height: size.height,
        }
    }
}

/// D-004's 颜色转换.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum ColorConversion {
    /// Let the decoder decide: keep colour for a colour frame, grey otherwise.
    #[default]
    #[serde(rename = "auto")]
    Auto,
    /// Keep all three channels. Only sensible for a colour target; a
    /// single-channel correlation is run on the luminance.
    #[serde(rename = "keep")]
    Keep,
    /// Convert to grey with the Rec. 601 luma weights.
    #[serde(rename = "gray")]
    Gray,
    /// Undo a Bayer mosaic -- see [`ImportOptions::bayer`].
    #[serde(rename = "bayer_demosaic")]
    BayerDemosaic,
}

impl ColorConversion {
    /// Every choice, for D-004's dropdown.
    pub const ALL: [ColorConversion; 4] = [
        ColorConversion::Auto,
        ColorConversion::Keep,
        ColorConversion::Gray,
        ColorConversion::BayerDemosaic,
    ];

    /// The stable identifier written to `project.json`.
    pub fn as_str(self) -> &'static str {
        match self {
            ColorConversion::Auto => "auto",
            ColorConversion::Keep => "keep",
            ColorConversion::Gray => "gray",
            ColorConversion::BayerDemosaic => "bayer_demosaic",
        }
    }

    /// `true` when this choice makes [`ImportOptions::bayer`] meaningful.
    #[inline]
    pub fn needs_bayer_pattern(self) -> bool {
        self == ColorConversion::BayerDemosaic
    }
}

/// The mosaic layout of a Bayer sensor. D-004's 颜色转换 = Bayer 去马赛克.
///
/// The names are the standard four-letter shorthand: the order of the two
/// photosites in the first row, then the second. They are not translated, here
/// or anywhere -- a sensor datasheet says `RGGB` and so does the dialog.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum BayerPattern {
    /// Red, green / green, blue. The most common.
    #[default]
    #[serde(rename = "rggb")]
    Rggb,
    /// Green, red / blue, green.
    #[serde(rename = "grbg")]
    Grbg,
    /// Green, blue / red, green.
    #[serde(rename = "gbrg")]
    Gbrg,
    /// Blue, green / green, red.
    #[serde(rename = "bggr")]
    Bggr,
}

impl BayerPattern {
    /// Every pattern, for D-004's dropdown.
    pub const ALL: [BayerPattern; 4] = [
        BayerPattern::Rggb,
        BayerPattern::Grbg,
        BayerPattern::Gbrg,
        BayerPattern::Bggr,
    ];

    /// The shorthand, which is also the stable identifier.
    pub fn as_str(self) -> &'static str {
        match self {
            BayerPattern::Rggb => "RGGB",
            BayerPattern::Grbg => "GRBG",
            BayerPattern::Gbrg => "GBRG",
            BayerPattern::Bggr => "BGGR",
        }
    }
}

/// D-004's 位深处理.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum BitDepth {
    /// Take the decoder's reading.
    #[default]
    #[serde(rename = "auto")]
    Auto,
    /// Use the low 8 bits.
    #[serde(rename = "u8")]
    U8,
    /// A 12-bit sensor packed into 16: shift right by 4.
    ///
    /// The single most common way to get a nearly-black image out of a camera
    /// that is working perfectly -- the values are real, they just occupy the
    /// bottom of the range.
    #[serde(rename = "u12_to_16")]
    U12To16,
    /// Full 16-bit range.
    #[serde(rename = "u16")]
    U16,
}

impl BitDepth {
    /// Every choice, for D-004's dropdown.
    pub const ALL: [BitDepth; 4] = [
        BitDepth::Auto,
        BitDepth::U8,
        BitDepth::U12To16,
        BitDepth::U16,
    ];

    /// The stable identifier written to `project.json`.
    pub fn as_str(self) -> &'static str {
        match self {
            BitDepth::Auto => "auto",
            BitDepth::U8 => "u8",
            BitDepth::U12To16 => "u12_to_16",
            BitDepth::U16 => "u16",
        }
    }

    /// The right shift to apply, in bits.
    #[inline]
    pub fn right_shift(self) -> u32 {
        match self {
            BitDepth::U12To16 => 4,
            BitDepth::Auto | BitDepth::U8 | BitDepth::U16 => 0,
        }
    }
}

/// D-004's 强度归一化 -- display only.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum Normalisation {
    /// Show the stored values.
    #[default]
    #[serde(rename = "none")]
    None,
    /// Stretch the shown range to fill 0..255.
    #[serde(rename = "linear")]
    Linear,
    /// Equalise the shown histogram.
    #[serde(rename = "histogram_equal")]
    HistogramEqual,
}

impl Normalisation {
    /// Every choice, for D-004's dropdown.
    pub const ALL: [Normalisation; 3] = [
        Normalisation::None,
        Normalisation::Linear,
        Normalisation::HistogramEqual,
    ];

    /// The stable identifier written to `project.json`.
    pub fn as_str(self) -> &'static str {
        match self {
            Normalisation::None => "none",
            Normalisation::Linear => "linear",
            Normalisation::HistogramEqual => "histogram_equal",
        }
    }
}

/// One imported sequence.///
/// Paths are stored relative to the project root wherever they are inside it, so
/// a project directory can be moved, copied or checked in -- see
/// [`ProjectLayout::relativise`]. A sequence pointing at an external directory
/// keeps an absolute path, which is the only thing that can work.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Sequence {
    /// Display name, shown as the project tree's child node.
    pub name: String,
    /// Where the frames come from.
    pub source: SequenceSource,
    /// The directory, or the single file for [`SequenceSource::MultiPageTiff`].
    pub path: PathBuf,
    /// The wildcard, e.g. `*.png;*.tif`. Empty means "any known image".
    #[serde(default)]
    pub pattern: String,
    /// Whether subdirectories are searched.
    #[serde(default)]
    pub recursive: bool,
    /// How the files are ordered.
    #[serde(default)]
    pub sort: SortOrder,
    /// First index kept, after sorting. `None` means from the beginning.
    #[serde(default)]
    pub start: Option<usize>,
    /// Last index kept, inclusive. `None` means to the end.
    #[serde(default)]
    pub end: Option<usize>,
    /// Keep every `step`-th file. Always at least 1.
    #[serde(default = "one")]
    pub step: usize,
    /// D-004's 图像选项 tab -- how each frame is decoded.
    ///
    /// Recorded in the project rather than kept as a session preference,
    /// because it changes the pixels the correlation sees and a result is only
    /// reproducible if the same options are applied.
    #[serde(default)]
    pub options: ImportOptions,
    /// The resolved frames, in order -- see the module docs.
    pub files: Vec<PathBuf>,
    /// Frame size, when every frame agrees. `None` for an empty sequence.
    #[serde(default)]
    pub image_size: Option<ImageSize>,
    /// When the sequence was imported.
    pub imported: Timestamp,
}

/// `serde` default for [`Sequence::step`], which must never be zero.
fn one() -> usize {
    1
}

impl Sequence {
    /// A sequence describing `path`, with no files resolved yet.
    pub fn new(name: impl Into<String>, source: SequenceSource, path: impl Into<PathBuf>) -> Self {
        Sequence {
            name: name.into(),
            source,
            path: path.into(),
            pattern: DEFAULT_PATTERN.to_owned(),
            recursive: false,
            sort: SortOrder::Natural,
            start: None,
            end: None,
            step: 1,
            options: ImportOptions::default(),
            files: Vec::new(),
            image_size: None,
            imported: Timestamp::now(),
        }
    }

    /// How many frames the sequence has.
    #[inline]
    pub fn len(&self) -> usize {
        self.files.len()
    }

    /// `true` when there is nothing to correlate.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.files.is_empty()
    }

    /// The size a frame becomes once [`Sequence::options`] are applied.
    ///
    /// What the viewport, the ROI editor and the POI grid must lay out against.
    /// `None` until the first frame has been measured.
    pub fn processed_size(&self) -> Option<ImageSize> {
        let size = self.image_size?;
        let cropped = match self.options.crop {
            Some(crop) => ImageSize {
                width: crop.width,
                height: crop.height,
            },
            None => size,
        };
        let factor = self.options.downsample.max(1);
        Some(ImageSize {
            width: (cropped.width / factor).max(1),
            height: (cropped.height / factor).max(1),
        })
    }

    /// The file for frame `index`, resolved against `layout`.
    #[inline]
    pub fn frame(&self, index: usize, layout: &ProjectLayout) -> Option<PathBuf> {
        self.files.get(index).map(|p| layout.resolve(p))
    }

    /// Every frame, resolved against `layout`.
    pub fn frames<'a>(&'a self, layout: &'a ProjectLayout) -> impl Iterator<Item = PathBuf> + 'a {
        self.files.iter().map(|p| layout.resolve(p))
    }

    /// Re-list the directory and rebuild [`Sequence::files`].
    ///
    /// The only thing that changes `files`. Called on import, and again when the
    /// user asks for a rescan after adding frames.
    pub fn rescan(&mut self, layout: &ProjectLayout) -> Result<(), SequenceError> {
        let root = layout.resolve(&self.path);

        let (searched, found) = match self.source {
            SequenceSource::MultiPageTiff => {
                // One file, and its pages are the frames -- so the list has one
                // entry however many pages there are. Splitting a multi-page
                // TIFF into frames is the loader's job, not the index's: it
                // would mean decoding the file here to count them.
                if !root.is_file() {
                    return Err(SequenceError::NotAFile { path: root });
                }
                (root.clone(), vec![root])
            }
            SequenceSource::FileList => {
                // The list *is* the input; re-listing would discard it. Kept as
                // an error rather than a no-op so a caller that meant to rescan
                // finds out.
                return Err(SequenceError::NotRescannable { kind: self.source });
            }
            // The index side is `L`; the `R` file for a frame is found by
            // swapping the component back -- see [`Sequence::pair`]. Listing
            // both and interleaving them would make "frame 7" ambiguous.
            //
            // Both sides are required up front rather than discovered frame by
            // frame: a pair-folder root with no `R/` cannot work at all, and
            // saying so once beats five hundred red rows that all say the same
            // thing.
            SequenceSource::PairFolders => {
                for side in [LEFT_DIR, RIGHT_DIR] {
                    if !root.join(side).is_dir() {
                        return Err(SequenceError::MissingSideDirs {
                            path: root.clone(),
                            side,
                        });
                    }
                }
                let left = root.join(LEFT_DIR);
                let found = list_matching(&left, &self.pattern, self.recursive)?;
                (left, found)
            }
            SequenceSource::Folder => {
                let found = list_matching(&root, &self.pattern, self.recursive)?;
                (root.clone(), found)
            }
        };

        let mut found = found;
        sort_files(&mut found, self.sort);
        let found = slice(&found, self.start, self.end, self.step);

        if found.is_empty() {
            return Err(SequenceError::NoMatches {
                path: searched,
                pattern: self.pattern.clone(),
            });
        }

        self.files = found
            .iter()
            .map(|p| layout.relativise(p).unwrap_or_else(|| p.clone()))
            .collect();
        Ok(())
    }

    /// Both sides of frame `index`, for a stereo sequence.
    ///
    /// [`Sequence::files`] holds the **left** side -- the side that defines the
    /// index. The right side is found by swapping the `L` path component for
    /// `R` while keeping the file name, which is the convention the pair-folder
    /// source assumes: `L/cam0_0007.tif` pairs with `R/cam0_0007.tif`.
    ///
    /// `None` when the sequence is not stereo, when the index is past the end,
    /// or when the stored path has no `L` component to swap -- the last is a
    /// real possibility for a hand-edited project file, and reporting it as
    /// "no pair" is better than inventing a path.
    pub fn pair(&self, index: usize, layout: &ProjectLayout) -> Option<(PathBuf, PathBuf)> {
        if !self.source.is_stereo() {
            return None;
        }
        let left = self.frame(index, layout)?;
        let right = swap_side(&left)?;
        Some((left, right))
    }

    /// The file frame `index` shows on `side`.
    ///
    /// The one call a viewport makes: viewport ① asks for [`Side::Left`] and
    /// viewport ② for [`Side::Right`], both at the same index, and the pair is
    /// what a stereo correspondence is computed from.
    ///
    /// A sequence that is not stereo has one image per index, so both sides
    /// answer with that image rather than with `None`. Returning `None` would
    /// make the second viewport blank in a single-camera project, which reads as
    /// a broken viewport rather than as a project that has no second camera --
    /// and D-068's 纯 2D preset is what actually hides that viewport.
    pub fn frame_for(&self, index: usize, layout: &ProjectLayout, side: Side) -> Option<PathBuf> {
        match side {
            Side::Left => self.frame(index, layout),
            Side::Right if !self.source.is_stereo() => self.frame(index, layout),
            Side::Right => self.pair(index, layout).map(|(_, right)| right),
        }
    }

    /// Record the frame size, checking that every frame agrees.
    ///
    /// A sequence whose frames differ in size is the single most common import
    /// mistake, and it is far cheaper to catch here -- where the message can name
    /// the odd file -- than as a shape mismatch in the middle of a correlation
    /// run. The size is *not* an error by itself: D-004 shows mismatched rows in
    /// red and lets the user proceed, so this reports rather than refuses.
    pub fn note_size(&mut self, size: ImageSize) -> Result<(), SequenceError> {
        match self.image_size {
            None => {
                self.image_size = Some(size);
                Ok(())
            }
            Some(known) if known == size => Ok(()),
            Some(known) => Err(SequenceError::SizeMismatch { known, found: size }),
        }
    }

    /// Check the recipe and the import options before anything reads a frame.
    ///
    /// Called by D-004's 导入 button and by the CLI. Deliberately *not* called by
    /// [`Sequence::rescan`]: a sequence whose file list is fine but whose crop no
    /// longer fits should still open, so the user can fix the crop rather than
    /// being locked out of their own project.
    pub fn validate(&self) -> Result<(), SequenceError> {
        if self.step == 0 {
            return Err(SequenceError::ZeroStep);
        }
        self.options.validate(self.image_size)
    }

    /// `true` when the recipe and the resolved list disagree about `path`.
    ///
    /// Used by the UI to offer a rescan, and by the tests.
    pub fn needs_rescan(&self, layout: &ProjectLayout) -> bool {
        if self.source == SequenceSource::FileList {
            // The list *is* the recipe, so there is nothing for it to disagree
            // with -- and asking would report "stale" for every file-list
            // sequence forever, which is the opposite of useful.
            return false;
        }
        match self.rescan_preview(layout) {
            Ok(found) => found != self.files,
            // A recipe that cannot be scanned at all is stale by definition.
            Err(_) => true,
        }
    }

    /// What a rescan would produce, without changing anything.
    fn rescan_preview(&self, layout: &ProjectLayout) -> Result<Vec<PathBuf>, SequenceError> {
        let mut probe = self.clone();
        probe.rescan(layout)?;
        Ok(probe.files)
    }

    /// The recipe as one line, for the project tree and the log.
    pub fn describe(&self) -> String {
        let pattern = if self.pattern.is_empty() {
            "any image".to_owned()
        } else {
            self.pattern.clone()
        };
        // `Display`, not `as_str`: this line is read by a person.
        format!("{} · {pattern} · {}", self.source, self.files.len())
    }
}

/// Everything that can go wrong resolving a sequence.
#[derive(Debug, thiserror::Error)]
pub enum SequenceError {
    /// The directory could not be read.
    #[error("cannot list `{}`: {source}", path.display())]
    Read {
        /// The directory being listed.
        path: PathBuf,
        /// The underlying OS error.
        #[source]
        source: std::io::Error,
    },
    /// A multi-page TIFF source points at something that is not a file.
    #[error("`{}` is not a file", path.display())]
    NotAFile {
        /// The path that was probed.
        path: PathBuf,
    },
    /// A pair-folder root is missing one of its two side directories.
    #[error(
        "`{}` has no `{side}` subdirectory; an image-pair sequence needs both `L` and `R`",
        path.display()
    )]
    MissingSideDirs {
        /// The pair-folder root that was searched.
        path: PathBuf,
        /// The side that is missing.
        side: &'static str,
    },
    /// The source has no recipe to re-scan -- the list *is* the input.
    ///
    /// The field is `kind`, not `source`, because `thiserror` reads a field of
    /// that name as the error's cause and would demand `SequenceSource: Error`.
    #[error("a {kind} sequence has no directory to re-scan; its file list is the input")]
    NotRescannable {
        /// The source that was asked to re-scan.
        kind: SequenceSource,
    },
    /// Nothing matched.
    #[error("no files match `{pattern}` in `{}`", path.display())]
    NoMatches {
        /// The directory that was searched.
        path: PathBuf,
        /// The pattern that matched nothing.
        pattern: String,
    },
    /// A frame is a different size from the ones before it.
    #[error("frame size {found:?} does not match the sequence's {known:?}")]
    SizeMismatch {
        /// The size the sequence already had.
        known: ImageSize,
        /// The size of the frame that disagreed.
        found: ImageSize,
    },
    /// The step is zero, which would select nothing forever.
    #[error("the step must be at least 1, got 0")]
    ZeroStep,
    /// The decimation factor is not one D-004 offers.
    #[error("the downsample factor must be one of 1, 2 or 4, got {factor}")]
    BadDownsample {
        /// The factor that was asked for.
        factor: u32,
    },
    /// The crop is empty, so there would be nothing to correlate.
    #[error("the crop {}×{} selects nothing", .crop.width, .crop.height)]
    EmptyCrop {
        /// The crop that was rejected.
        crop: Crop,
        /// The frame it was checked against.
        size: ImageSize,
    },
    /// The crop does not fit inside the frame.
    #[error(
        "the crop at ({}, {}) sized {}×{} does not fit in a {}×{} frame",
        .crop.x, .crop.y, .crop.width, .crop.height, .size.width, .size.height
    )]
    CropOutOfBounds {
        /// The crop that was rejected.
        crop: Crop,
        /// The frame it was checked against.
        size: ImageSize,
    },
}

// ---------------------------------------------------------------------------
// Listing, matching, ordering
// ---------------------------------------------------------------------------

/// Every file under `dir` that matches `pattern`, unsorted.
///
/// `pattern` is a `;`-separated list of wildcards, as D-004's field accepts.
/// An empty pattern means every file whose extension is in [`IMAGE_EXTENSIONS`].
pub fn list_matching(
    dir: &Path,
    pattern: &str,
    recursive: bool,
) -> Result<Vec<PathBuf>, SequenceError> {
    let mut out = Vec::new();
    walk(dir, recursive, &mut out).map_err(|source| SequenceError::Read {
        path: dir.to_path_buf(),
        source,
    })?;

    out.retain(|p| matches_any(pattern, p));
    Ok(out)
}

/// Collect every file under `dir`, optionally descending into subdirectories.
fn walk(dir: &Path, recursive: bool, out: &mut Vec<PathBuf>) -> std::io::Result<()> {
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            if recursive {
                walk(&path, recursive, out)?;
            }
        } else if path.is_file() {
            out.push(path);
        }
    }
    Ok(())
}

/// Swap the [`LEFT_DIR`] component of a pair-folder path for [`RIGHT_DIR`].
///
/// Component-wise rather than a string replace, so a directory called `LEFT` or a
/// file called `L.png` is left alone -- only a whole component is a side marker.
/// `None` when there is no `L` component, which is how a hand-edited project file
/// with a nonsense path is reported instead of silently producing a path that
/// does not exist.
fn swap_side(path: &Path) -> Option<PathBuf> {
    let mut out = PathBuf::new();
    let mut swapped = false;

    for component in path.components() {
        if !swapped && component.as_os_str() == LEFT_DIR {
            out.push(RIGHT_DIR);
            swapped = true;
        } else {
            out.push(component);
        }
    }

    swapped.then_some(out)
}

/// `true` when `path` matches any of the `;`-separated patterns in `patterns`.
///
/// Only the *file name* is matched, which is what a user means by `*.png` -- and
/// which keeps a directory called `data.old` from being filtered out by an
/// extension rule aimed at files.
pub fn matches_any(patterns: &str, path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };

    let patterns: Vec<&str> = patterns
        .split(';')
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .collect();

    if patterns.is_empty() {
        return has_image_extension(path);
    }

    patterns.iter().any(|p| glob_matches(p, name))
}

/// `true` when `name` ends in one of [`IMAGE_EXTENSIONS`], case-insensitively.
fn has_image_extension(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()).is_some_and(|e| {
        let e = e.to_ascii_lowercase();
        IMAGE_EXTENSIONS.contains(&e.as_str())
    })
}

/// Glob match with `*` (any run) and `?` (exactly one character).
///
/// Case-insensitive: `*.PNG` and `*.png` mean the same thing to everyone who has
/// ever used a camera, and on Windows they literally are the same files.
///
/// Iterative with backtracking rather than recursive, because a pattern like
/// `*a*a*a*a*b` against a long name is exponential when written naively.
fn glob_matches(pattern: &str, name: &str) -> bool {
    let pattern: Vec<char> = pattern.to_ascii_lowercase().chars().collect();
    let name: Vec<char> = name.to_ascii_lowercase().chars().collect();

    let (mut p, mut n) = (0usize, 0usize);
    // Where to resume if the current `*` turns out to have eaten too little.
    let mut star: Option<(usize, usize)> = None;

    while n < name.len() {
        match pattern.get(p) {
            Some('*') => {
                // Try the `*` matching nothing first; the loop below will widen
                // it one character at a time if that fails.
                star = Some((p, n));
                p += 1;
            }
            Some(c) if *c == '?' || *c == name[n] => {
                p += 1;
                n += 1;
            }
            _ => match star {
                Some((sp, sn)) => {
                    p = sp + 1;
                    n = sn + 1;
                    star = Some((sp, sn + 1));
                }
                None => return false,
            },
        }
    }

    // Trailing `*`s may still match the empty remainder.
    while pattern.get(p) == Some(&'*') {
        p += 1;
    }
    p == pattern.len()
}

/// Sort `files` in place by `order`.
pub fn sort_files(files: &mut [PathBuf], order: SortOrder) {
    match order {
        SortOrder::Natural => files.sort_by(|a, b| natural_path_cmp(a, b)),
        SortOrder::Lexicographic => files.sort(),
        SortOrder::Modified => {
            // The modification time is read once per file rather than inside the
            // comparator, which would stat every file O(n log n) times.
            let mut keyed: Vec<(std::time::SystemTime, PathBuf)> = files
                .iter()
                .map(|p| {
                    let t = std::fs::metadata(p)
                        .and_then(|m| m.modified())
                        .unwrap_or(std::time::SystemTime::UNIX_EPOCH);
                    (t, p.clone())
                })
                .collect();
            keyed.sort();
            for (slot, (_, path)) in files.iter_mut().zip(keyed) {
                *slot = path;
            }
        }
    }
}

/// Natural order on whole paths.
///
/// The directory part is compared first, so that frames from several
/// subdirectories stay grouped, and the file name naturally.
fn natural_path_cmp(a: &Path, b: &Path) -> Ordering {
    natural_cmp(&a.to_string_lossy(), &b.to_string_lossy())
}

/// Natural order: digit runs compare as numbers, everything else bytewise.
///
/// This is what makes `frame_9` sort before `frame_10`, which is the whole
/// reason D-004 defaults to it. A total order -- every pair of distinct strings
/// compares unequal, and the result does not depend on the starting order --
/// because a sort that is not total produces a different sequence on different
/// machines.
pub fn natural_cmp(a: &str, b: &str) -> Ordering {
    // Byte cursors rather than iterators, because a digit run has to be handed
    // to `compare_numeric_runs` as a slice and an iterator cannot give it back.
    let mut a_at = 0usize;
    let mut b_at = 0usize;

    loop {
        let a_rest = &a[a_at..];
        let b_rest = &b[b_at..];

        let (Some(ac), Some(bc)) = (a_rest.chars().next(), b_rest.chars().next()) else {
            // At least one side is exhausted; the shorter one sorts first.
            return match (a_rest.is_empty(), b_rest.is_empty()) {
                (true, true) => Ordering::Equal,
                (true, false) => Ordering::Less,
                (false, true) => Ordering::Greater,
                // Unreachable: `chars().next()` is `None` exactly when empty.
                (false, false) => Ordering::Equal,
            };
        };

        if ac.is_ascii_digit() && bc.is_ascii_digit() {
            let a_run = leading_digits(a_rest);
            let b_run = leading_digits(b_rest);
            let ordering = compare_numeric_runs(a_run, b_run);
            if ordering != Ordering::Equal {
                return ordering;
            }
            // Equal runs, so both are the same length and both are all digits.
            a_at += a_run.len();
            b_at += b_run.len();
        } else {
            // Character-wise, so a UTF-8 name does not compare byte-by-byte
            // into the middle of a code point.
            let ordering = ac.cmp(&bc);
            if ordering != Ordering::Equal {
                return ordering;
            }
            a_at += ac.len_utf8();
            b_at += bc.len_utf8();
        }
    }
}

/// The leading run of ASCII digits of `s`, or `""` when it does not start with
/// one.
///
/// Byte-wise, which is sound because ASCII digits are single bytes: the returned
/// prefix always ends on a code-point boundary.
fn leading_digits(s: &str) -> &str {
    let end = s
        .as_bytes()
        .iter()
        .position(|b| !b.is_ascii_digit())
        .unwrap_or(s.len());
    &s[..end]
}

/// Compare two digit runs as numbers.
///
/// Leading zeros are stripped for the numeric comparison, and used as a
/// tie-break so that the order stays total: `1` before `01` before `001`.
fn compare_numeric_runs(a: &str, b: &str) -> Ordering {
    let a_trimmed = a.trim_start_matches('0');
    let b_trimmed = b.trim_start_matches('0');

    // More digits left after trimming means a larger number.
    match a_trimmed.len().cmp(&b_trimmed.len()) {
        Ordering::Equal => match a_trimmed.cmp(b_trimmed) {
            Ordering::Equal => {
                // Numerically equal; fewer leading zeros first.
                a.len().cmp(&b.len())
            }
            other => other,
        },
        other => other,
    }
}

/// Apply the index range and step.
///
/// `end` is inclusive, matching D-004's "结束索引" field, because a user who
/// types 0 and 9 expects ten frames.
pub fn slice(
    files: &[PathBuf],
    start: Option<usize>,
    end: Option<usize>,
    step: usize,
) -> Vec<PathBuf> {
    let step = step.max(1);
    let start = start.unwrap_or(0).min(files.len());
    let end = end.map_or(files.len(), |e| (e + 1).min(files.len()));

    if start >= end {
        return Vec::new();
    }

    files[start..end].iter().step_by(step).cloned().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    // --- natural order ----------------------------------------------------

    #[test]
    fn digits_compare_as_numbers() {
        // The reason D-004 defaults to natural order.
        assert_eq!(natural_cmp("frame_9.png", "frame_10.png"), Ordering::Less);
        assert_eq!(
            natural_cmp("frame_10.png", "frame_9.png"),
            Ordering::Greater
        );
        assert_eq!(natural_cmp("img2", "img10"), Ordering::Less);
        assert_eq!(natural_cmp("a1b2", "a1b10"), Ordering::Less);
    }

    #[test]
    fn padded_names_still_work() {
        assert_eq!(natural_cmp("f_0009", "f_0010"), Ordering::Less);
        assert_eq!(natural_cmp("f_0099", "f_0100"), Ordering::Less);
    }

    #[test]
    fn lexicographic_order_is_the_opposite_for_unpadded_names() {
        // This is the trap natural order exists to avoid, and it is worth
        // pinning so nobody "simplifies" the comparator into a string compare.
        assert_eq!(natural_cmp("frame_9", "frame_10"), Ordering::Less);
        assert_eq!("frame_9".cmp("frame_10"), Ordering::Greater);
    }

    #[test]
    fn leading_zeros_break_ties_deterministically() {
        // Numerically equal, so something else has to decide -- and it must
        // decide the same way every time, or two machines sort the same
        // directory differently.
        assert_eq!(natural_cmp("f_1", "f_01"), Ordering::Less);
        assert_eq!(natural_cmp("f_01", "f_001"), Ordering::Less);
        assert_eq!(natural_cmp("f_01", "f_01"), Ordering::Equal);
    }

    #[test]
    fn natural_order_is_total() {
        // Antisymmetry, and agreement with equality. A comparator that is not
        // total makes `sort_by` produce an arbitrary order.
        let samples = [
            "a", "b", "a1", "a01", "a1b", "a10", "a2", "1", "01", "10", "9", "", "A", "a-1", "a_1",
            "a1b2", "a1b10",
        ];
        for x in samples {
            for y in samples {
                let xy = natural_cmp(x, y);
                let yx = natural_cmp(y, x);
                assert_eq!(xy, yx.reverse(), "asymmetric for {x:?} vs {y:?}");
                assert_eq!(
                    xy == Ordering::Equal,
                    x == y,
                    "equality disagrees for {x:?} vs {y:?}"
                );
            }
        }
    }

    #[test]
    fn sorting_does_not_depend_on_the_starting_order() {
        let mut forward: Vec<String> = ["frame_10", "frame_2", "frame_1", "frame_100", "frame_20"]
            .iter()
            .map(|s| (*s).to_owned())
            .collect();
        let mut backward: Vec<String> = forward.iter().rev().cloned().collect();

        forward.sort_by(|a, b| natural_cmp(a, b));
        backward.sort_by(|a, b| natural_cmp(a, b));
        assert_eq!(forward, backward);
        assert_eq!(
            forward,
            ["frame_1", "frame_2", "frame_10", "frame_20", "frame_100"]
        );
    }

    #[test]
    fn natural_order_handles_a_realistic_sequence() {
        let mut names: Vec<String> = vec![
            "cam0_0000.tif",
            "cam0_0010.tif",
            "cam0_0001.tif",
            "cam0_0100.tif",
            "cam0_0099.tif",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        names.sort_by(|a, b| natural_cmp(a, b));
        assert_eq!(
            names,
            [
                "cam0_0000.tif",
                "cam0_0001.tif",
                "cam0_0010.tif",
                "cam0_0099.tif",
                "cam0_0100.tif"
            ]
        );
    }

    // --- glob matching ----------------------------------------------------

    #[test]
    fn a_star_matches_a_run_and_a_question_mark_one() {
        assert!(glob_matches("*.png", "a.png"));
        assert!(glob_matches("*.png", ".png"));
        assert!(glob_matches("frame_?.tif", "frame_1.tif"));
        assert!(!glob_matches("frame_?.tif", "frame_10.tif"));
        assert!(glob_matches("*.tif", "frame_10.tif"));
        assert!(!glob_matches("*.tif", "frame_10.png"));
        assert!(glob_matches("*", "anything"));
        assert!(glob_matches("a*b*c", "aXXbYYc"));
        assert!(!glob_matches("a*b*c", "aXXbYY"));
    }

    #[test]
    fn matching_ignores_case() {
        assert!(glob_matches("*.PNG", "a.png"));
        assert!(glob_matches("*.png", "a.PNG"));
    }

    #[test]
    fn a_star_heavy_pattern_terminates() {
        // Naive recursion is exponential here; the backtracking loop is not.
        assert!(!glob_matches("*a*a*a*a*a*a*b", &"a".repeat(64)));
    }

    #[test]
    fn semicolon_separated_patterns_all_apply() {
        assert!(matches_any("*.png;*.tif", Path::new("/x/a.png")));
        assert!(matches_any("*.png;*.tif", Path::new("/x/a.tif")));
        assert!(!matches_any("*.png;*.tif", Path::new("/x/a.bmp")));
        // Blank entries are ignored rather than matching everything.
        assert!(matches_any(" *.png ; ; ", Path::new("/x/a.png")));
    }

    #[test]
    fn an_empty_pattern_falls_back_to_known_extensions() {
        assert!(matches_any("", Path::new("/x/a.png")));
        assert!(matches_any("", Path::new("/x/a.TIFF")));
        assert!(!matches_any("", Path::new("/x/notes.txt")));
        assert!(!matches_any("", Path::new("/x/README")));
    }

    #[test]
    fn only_the_file_name_is_matched() {
        // A directory called `data.old` must not be filtered out by an
        // extension rule aimed at files.
        assert!(matches_any("*.png", Path::new("/data.old/frame.png")));
        assert!(!matches_any("*.png", Path::new("/data.old/frame.txt")));
    }

    // --- slicing ----------------------------------------------------------

    fn names(n: usize) -> Vec<PathBuf> {
        (0..n).map(|i| PathBuf::from(format!("f{i}"))).collect()
    }

    #[test]
    fn the_end_index_is_inclusive() {
        // D-004 says a user who types 0 and 9 expects ten frames.
        let got = slice(&names(20), Some(0), Some(9), 1);
        assert_eq!(got.len(), 10);
        assert_eq!(got[0], PathBuf::from("f0"));
        assert_eq!(got[9], PathBuf::from("f9"));
    }

    #[test]
    fn the_step_thins_the_range() {
        let got = slice(&names(10), None, None, 3);
        // f0, f3, f6, f9 -- the step thins, it does not renumber.
        assert_eq!(
            got,
            vec![
                PathBuf::from("f0"),
                PathBuf::from("f3"),
                PathBuf::from("f6"),
                PathBuf::from("f9")
            ]
        );
    }

    #[test]
    fn a_zero_step_is_treated_as_one() {
        // `step_by(0)` panics, and a project file is hand-editable.
        assert_eq!(slice(&names(3), None, None, 0).len(), 3);
    }

    #[test]
    fn an_out_of_range_index_is_clamped_rather_than_panicking() {
        assert_eq!(slice(&names(3), Some(99), None, 1).len(), 0);
        assert_eq!(slice(&names(3), None, Some(99), 1).len(), 3);
        // start > end selects nothing, rather than the whole list.
        assert_eq!(slice(&names(3), Some(2), Some(0), 1).len(), 0);
    }

    #[test]
    fn a_reversed_range_selects_nothing() {
        assert!(slice(&names(5), Some(3), Some(1), 1).is_empty());
    }

    // --- file-system behaviour -------------------------------------------

    fn scratch(tag: &str) -> PathBuf {
        crate::testutil::scratch_dir("hicorr-seq", tag)
    }

    fn touch(dir: &Path, name: &str) {
        if let Some(parent) = dir.join(name).parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        std::fs::write(dir.join(name), b"x").expect("write");
    }

    #[test]
    fn a_folder_sequence_imports_in_natural_order() {
        // The gate for S2 in miniature: ten frames named without padding must
        // come back in the order a human would read them.
        let dir = scratch("natural");
        for i in 0..10 {
            touch(&dir, &format!("frame_{i}.png"));
        }
        touch(&dir, "notes.txt");

        let layout = ProjectLayout::new(&dir);
        let mut seq = Sequence::new("frames", SequenceSource::Folder, ".");
        seq.pattern = "*.png".to_owned();
        seq.rescan(&layout).expect("scan");

        assert_eq!(seq.len(), 10);
        assert_eq!(seq.files[0], PathBuf::from("frame_0.png"));
        assert_eq!(seq.files[9], PathBuf::from("frame_9.png"));

        std::fs::remove_dir_all(&dir).expect("clean up");
    }

    #[test]
    fn recursion_is_off_by_default_and_works_when_on() {
        let dir = scratch("recursive");
        touch(&dir, "a.png");
        touch(&dir, "sub/b.png");

        let layout = ProjectLayout::new(&dir);
        let mut seq = Sequence::new("frames", SequenceSource::Folder, ".");
        seq.pattern = "*.png".to_owned();

        seq.rescan(&layout).expect("scan");
        assert_eq!(seq.len(), 1);

        seq.recursive = true;
        seq.rescan(&layout).expect("scan");
        assert_eq!(seq.len(), 2);
        // The subdirectory keeps its relative path, so the project can be moved.
        assert!(seq.files.iter().any(|p| p.ends_with("sub/b.png")));

        std::fs::remove_dir_all(&dir).expect("clean up");
    }

    #[test]
    fn stored_paths_are_relative_so_the_project_can_move() {
        let dir = scratch("relative");
        touch(&dir, "images/a.png");

        let layout = ProjectLayout::new(&dir);
        let mut seq = Sequence::new("frames", SequenceSource::Folder, "images");
        seq.pattern = "*.png".to_owned();
        seq.rescan(&layout).expect("scan");

        assert_eq!(seq.files, vec![PathBuf::from("images/a.png")]);
        assert!(seq.files[0].is_relative());
        // ...and resolving against the layout gets the real file back.
        assert_eq!(seq.frame(0, &layout), Some(dir.join("images/a.png")));

        std::fs::remove_dir_all(&dir).expect("clean up");
    }

    #[test]
    fn a_sequence_outside_the_project_keeps_an_absolute_path() {
        let dir = scratch("outside");
        let other = scratch("outside-external");
        touch(&other, "a.png");

        let layout = ProjectLayout::new(&dir);
        let mut seq = Sequence::new("external", SequenceSource::Folder, &other);
        seq.pattern = "*.png".to_owned();
        seq.rescan(&layout).expect("scan");

        assert!(seq.files[0].is_absolute());
        assert_eq!(seq.frame(0, &layout), Some(other.join("a.png")));

        std::fs::remove_dir_all(&dir).expect("clean up");
        std::fs::remove_dir_all(&other).expect("clean up");
    }

    #[test]
    fn nothing_matching_is_an_error_that_names_the_pattern() {
        let dir = scratch("nomatch");
        touch(&dir, "a.txt");

        let layout = ProjectLayout::new(&dir);
        let mut seq = Sequence::new("frames", SequenceSource::Folder, ".");
        seq.pattern = "*.png".to_owned();

        let err = seq.rescan(&layout).expect_err("must fail");
        match err {
            SequenceError::NoMatches { pattern, .. } => assert_eq!(pattern, "*.png"),
            other => panic!("wrong error: {other:?}"),
        }
        assert!(seq.is_empty(), "a failed scan must not half-fill the list");

        std::fs::remove_dir_all(&dir).expect("clean up");
    }

    #[test]
    fn a_missing_directory_is_an_error_not_a_panic() {
        let dir = scratch("missing");
        let layout = ProjectLayout::new(&dir);
        let mut seq = Sequence::new("frames", SequenceSource::Folder, "nope");
        seq.pattern = "*.png".to_owned();
        assert!(matches!(
            seq.rescan(&layout),
            Err(SequenceError::Read { .. })
        ));
        std::fs::remove_dir_all(&dir).expect("clean up");
    }

    #[test]
    fn a_file_list_cannot_be_rescanned() {
        // The list *is* the input; re-listing would silently discard it.
        let dir = scratch("filelist");
        let layout = ProjectLayout::new(&dir);
        let mut seq = Sequence::new("picked", SequenceSource::FileList, ".");
        assert!(matches!(
            seq.rescan(&layout),
            Err(SequenceError::NotRescannable { .. })
        ));
        std::fs::remove_dir_all(&dir).expect("clean up");
    }

    #[test]
    fn a_file_list_is_never_reported_as_stale() {
        // `needs_rescan` on a file list would otherwise answer "yes" forever,
        // because the rescan it asks for is the one thing a file list cannot do.
        let dir = scratch("filelist-stale");
        let layout = ProjectLayout::new(&dir);
        let mut seq = Sequence::new("picked", SequenceSource::FileList, ".");
        seq.files = vec![PathBuf::from("images/a.png")];
        assert!(!seq.needs_rescan(&layout));
        std::fs::remove_dir_all(&dir).expect("clean up");
    }

    // --- pair folders -----------------------------------------------------

    #[test]
    fn pair_folders_index_on_the_left_side_and_pair_by_name() {
        let dir = scratch("pairs");
        touch(&dir, "L/cam0_0000.tif");
        touch(&dir, "L/cam0_0001.tif");
        touch(&dir, "R/cam0_0000.tif");
        touch(&dir, "R/cam0_0001.tif");

        let layout = ProjectLayout::new(&dir);
        let mut seq = Sequence::new("stereo", SequenceSource::PairFolders, ".");
        seq.pattern = "*.tif".to_owned();
        seq.rescan(&layout).expect("scan");

        // The left side defines the index, so the right side is not a frame.
        assert_eq!(seq.len(), 2);
        assert_eq!(seq.files[0], PathBuf::from("L/cam0_0000.tif"));

        let (left, right) = seq.pair(0, &layout).expect("a pair");
        assert_eq!(left, dir.join("L/cam0_0000.tif"));
        assert_eq!(right, dir.join("R/cam0_0000.tif"));
        assert!(right.is_file(), "the paired path must exist");

        std::fs::remove_dir_all(&dir).expect("clean up");
    }

    #[test]
    fn pairing_is_refused_for_a_mono_sequence() {
        let dir = scratch("mono-pair");
        let layout = ProjectLayout::new(&dir);
        let mut seq = Sequence::new("frames", SequenceSource::Folder, ".");
        seq.files = vec![PathBuf::from("a.png")];
        assert!(seq.pair(0, &layout).is_none());
        std::fs::remove_dir_all(&dir).expect("clean up");
    }

    #[test]
    fn frame_for_answers_both_sides_of_a_stereo_pair() {
        let dir = scratch("frame-for");
        touch(&dir, "L/a_0.tif");
        touch(&dir, "L/a_1.tif");
        touch(&dir, "R/a_0.tif");
        touch(&dir, "R/a_1.tif");

        let layout = ProjectLayout::new(&dir);
        let mut seq = Sequence::new("stereo", SequenceSource::PairFolders, ".");
        seq.pattern = "*.tif".to_owned();
        seq.rescan(&layout).expect("scan");

        assert_eq!(
            seq.frame_for(1, &layout, Side::Left),
            Some(dir.join("L/a_1.tif"))
        );
        assert_eq!(
            seq.frame_for(1, &layout, Side::Right),
            Some(dir.join("R/a_1.tif"))
        );

        std::fs::remove_dir_all(&dir).expect("clean up");
    }

    #[test]
    fn frame_for_gives_a_single_camera_sequence_the_same_file_on_both_sides() {
        // Not `None`: a blank viewport reads as a broken viewport. A 2D project
        // hides viewport ② through the layout preset, not by refusing to answer.
        let dir = scratch("frame-for-mono");
        let layout = ProjectLayout::new(&dir);
        let mut seq = Sequence::new("frames", SequenceSource::Folder, ".");
        seq.files = vec![PathBuf::from("a.png")];
        assert_eq!(
            seq.frame_for(0, &layout, Side::Left),
            seq.frame_for(0, &layout, Side::Right)
        );
        assert!(seq.frame_for(0, &layout, Side::Right).is_some());

        // Past the end is still `None`, on either side.
        assert!(seq.frame_for(9, &layout, Side::Right).is_none());
        std::fs::remove_dir_all(&dir).expect("clean up");
    }

    #[test]
    fn the_two_sides_are_each_others_opposite() {
        assert_eq!(Side::Left.opposite(), Side::Right);
        assert_eq!(Side::Right.opposite(), Side::Left);
        assert_eq!(Side::Left.dir(), LEFT_DIR);
        assert_eq!(Side::Right.dir(), RIGHT_DIR);
        // `ALL` is what a caller iterates when it has to cover both.
        assert_eq!(Side::ALL.len(), 2);
        assert_eq!(Side::ALL[0].opposite(), Side::ALL[1]);
    }

    #[test]
    fn a_path_without_a_side_component_has_no_pair() {
        // A hand-edited project file can point anywhere; `None` beats inventing
        // a path that does not exist.
        assert!(swap_side(Path::new("images/frames/a.png")).is_none());
        // Only a whole component counts -- `LEFT` and `L.png` are not the side.
        assert!(swap_side(Path::new("LEFT/a.png")).is_none());
        assert!(swap_side(Path::new("L.png")).is_none());
        assert_eq!(
            swap_side(Path::new("seq/L/a.png")),
            Some(PathBuf::from("seq/R/a.png"))
        );
        // Only the first one is swapped, so a nested `L` is left alone.
        assert_eq!(
            swap_side(Path::new("L/R/L/a.png")),
            Some(PathBuf::from("R/R/L/a.png"))
        );
    }

    #[test]
    fn a_pair_folder_root_missing_a_side_is_reported_by_name() {
        // Both sides are required. Reporting it once beats five hundred rows
        // that all say the same thing.
        let dir = scratch("pairs-half");
        touch(&dir, "L/a.tif"); // no R/ at all
        let layout = ProjectLayout::new(&dir);
        let mut seq = Sequence::new("stereo", SequenceSource::PairFolders, ".");
        seq.pattern = "*.tif".to_owned();

        match seq.rescan(&layout) {
            Err(SequenceError::MissingSideDirs { side, .. }) => assert_eq!(side, RIGHT_DIR),
            other => panic!("wrong error: {other:?}"),
        }
        assert!(seq.is_empty(), "a failed scan must not half-fill the list");

        std::fs::remove_dir_all(&dir).expect("clean up");
    }

    #[test]
    fn a_pair_folder_root_with_neither_side_names_the_left_one_first() {
        let dir = scratch("pairs-none");
        std::fs::create_dir_all(&dir).expect("mkdir");
        let layout = ProjectLayout::new(&dir);
        let mut seq = Sequence::new("stereo", SequenceSource::PairFolders, ".");
        seq.pattern = "*.tif".to_owned();

        match seq.rescan(&layout) {
            Err(SequenceError::MissingSideDirs { side, .. }) => assert_eq!(side, LEFT_DIR),
            other => panic!("wrong error: {other:?}"),
        }

        std::fs::remove_dir_all(&dir).expect("clean up");
    }

    #[test]
    fn a_pair_folder_sequence_with_no_matches_names_the_left_directory() {
        // Both sides present, but nothing in `L/` matches. The message has to
        // name the directory actually searched, or the user goes looking in the
        // wrong one.
        let dir = scratch("pairs-empty");
        touch(&dir, "L/a.tif");
        touch(&dir, "R/a.tif");
        let layout = ProjectLayout::new(&dir);
        let mut seq = Sequence::new("stereo", SequenceSource::PairFolders, ".");
        seq.pattern = "*.png".to_owned();

        match seq.rescan(&layout) {
            Err(SequenceError::NoMatches { path, pattern }) => {
                assert_eq!(pattern, "*.png");
                assert!(
                    path.ends_with(LEFT_DIR),
                    "the message must name the side it searched, got {}",
                    path.display()
                );
            }
            other => panic!("wrong error: {other:?}"),
        }

        std::fs::remove_dir_all(&dir).expect("clean up");
    }

    #[test]
    fn the_missing_side_error_reads_as_a_sentence() {
        let err = SequenceError::MissingSideDirs {
            path: PathBuf::from("D:/data/pairs"),
            side: "R",
        };
        assert_eq!(
            err.to_string(),
            "`D:/data/pairs` has no `R` subdirectory; an image-pair sequence needs both `L` and `R`"
        );
    }

    #[test]
    fn a_multi_page_tiff_must_be_a_file() {
        let dir = scratch("mpage");
        std::fs::create_dir_all(dir.join("stack.tif")).expect("mkdir");
        let layout = ProjectLayout::new(&dir);
        let mut seq = Sequence::new("stack", SequenceSource::MultiPageTiff, "stack.tif");
        assert!(matches!(
            seq.rescan(&layout),
            Err(SequenceError::NotAFile { .. })
        ));
        std::fs::remove_dir_all(&dir).expect("clean up");
    }

    #[test]
    fn rescanning_picks_up_a_file_added_later() {
        let dir = scratch("rescan");
        touch(&dir, "a.png");
        let layout = ProjectLayout::new(&dir);

        let mut seq = Sequence::new("frames", SequenceSource::Folder, ".");
        seq.pattern = "*.png".to_owned();
        seq.rescan(&layout).expect("scan");
        assert_eq!(seq.len(), 1);
        assert!(!seq.needs_rescan(&layout));

        touch(&dir, "b.png");
        assert!(
            seq.needs_rescan(&layout),
            "the recipe and the list disagree"
        );
        seq.rescan(&layout).expect("rescan");
        assert_eq!(seq.len(), 2);
        assert!(!seq.needs_rescan(&layout));

        std::fs::remove_dir_all(&dir).expect("clean up");
    }

    #[test]
    fn size_checking_names_the_disagreement() {
        let mut seq = Sequence::new("frames", SequenceSource::Folder, ".");
        let big = ImageSize {
            width: 1280,
            height: 1024,
        };
        let odd = ImageSize {
            width: 640,
            height: 480,
        };

        seq.note_size(big).expect("first size sets it");
        seq.note_size(big).expect("the same size is fine");
        let err = seq.note_size(odd).expect_err("must report");
        assert!(matches!(err, SequenceError::SizeMismatch { .. }));
        // Reported, not fatal: D-004 lets the user proceed and flags the row.
        assert_eq!(seq.image_size, Some(big));
    }

    #[test]
    fn identifiers_are_stable_and_ascii() {
        let mut seen = std::collections::HashSet::new();
        for source in SequenceSource::ALL {
            assert!(seen.insert(source.as_str()));
            assert!(source
                .as_str()
                .chars()
                .all(|c| c.is_ascii_lowercase() || c == '_'));
        }
        let mut seen = std::collections::HashSet::new();
        for order in SortOrder::ALL {
            assert!(seen.insert(order.as_str()));
            assert!(order
                .as_str()
                .chars()
                .all(|c| c.is_ascii_lowercase() || c == '_'));
        }
    }

    #[test]
    fn the_display_name_is_readable_and_unique() {
        // The two exist for different readers. They coincide for `Folder` --
        // `folder` is fine as both -- so the invariant is that the labels are
        // unique and that the ones which would read badly are translated.
        let mut labels = std::collections::HashSet::new();
        for source in SequenceSource::ALL {
            assert_eq!(source.to_string(), source.label());
            assert!(
                labels.insert(source.label()),
                "duplicate label {:?}",
                source.label()
            );
        }
        assert_eq!(SequenceSource::MultiPageTiff.to_string(), "multi-page TIFF");
        assert_eq!(SequenceSource::MultiPageTiff.as_str(), "multi_page_tiff");
        assert_eq!(SequenceSource::FileList.to_string(), "file list");
        assert_eq!(SequenceSource::FileList.as_str(), "file_list");
    }

    #[test]
    fn the_rescan_refusal_reads_as_a_sentence() {
        let err = SequenceError::NotRescannable {
            kind: SequenceSource::FileList,
        };
        assert_eq!(
            err.to_string(),
            "a file list sequence has no directory to re-scan; its file list is the input"
        );
    }

    #[test]
    fn wire_names_match_as_str() {
        // The same rule as `meta`: a `rename_all = "snake_case"` would turn
        // `MultiPageTiff` into `multi_page_tiff` -- which happens to be right --
        // but `PairFolders` and `Modified` are where it stops being obvious.
        for source in SequenceSource::ALL {
            let json = serde_json::to_string(&source).expect("serialise");
            assert_eq!(json, format!("\"{}\"", source.as_str()));
        }
        for order in SortOrder::ALL {
            let json = serde_json::to_string(&order).expect("serialise");
            assert_eq!(json, format!("\"{}\"", order.as_str()));
        }
    }

    #[test]
    fn a_sequence_round_trips_through_json() {
        let mut seq = Sequence::new("frames", SequenceSource::Folder, "images");
        seq.recursive = true;
        seq.sort = SortOrder::Modified;
        seq.start = Some(2);
        seq.end = Some(40);
        seq.step = 2;
        seq.files = vec![PathBuf::from("images/a.png")];
        seq.image_size = Some(ImageSize {
            width: 1280,
            height: 1024,
        });

        let text = serde_json::to_string(&seq).expect("serialise");
        let back: Sequence = serde_json::from_str(&text).expect("parse");
        assert_eq!(back, seq);
    }

    #[test]
    fn a_sequence_written_before_a_field_existed_still_opens() {
        // Every optional field is `default`-ed, so a project from an earlier
        // build opens with sensible values rather than a missing-field error.
        let text = r#"{
            "name": "frames",
            "source": "folder",
            "path": "images",
            "files": [],
            "imported": 0
        }"#;
        let seq: Sequence = serde_json::from_str(text).expect("parse");
        assert_eq!(seq.pattern, "");
        assert!(!seq.recursive);
        assert_eq!(seq.sort, SortOrder::Natural);
        assert_eq!(seq.step, 1, "a missing step must not become zero");
        assert_eq!(seq.start, None);
        assert_eq!(seq.image_size, None);
    }

    #[test]
    fn a_step_of_zero_from_a_hand_edited_file_does_not_panic() {
        // `slice_by(0)` panics; the file is text and a user can write anything.
        let text = r#"{
            "name": "frames",
            "source": "folder",
            "path": ".",
            "step": 0,
            "files": ["a.png", "b.png"],
            "imported": 0
        }"#;
        let seq: Sequence = serde_json::from_str(text).expect("parse");
        assert_eq!(seq.step, 0);
        // The slice helper is what defends, not the parser.
        assert_eq!(slice(&seq.files, None, None, seq.step).len(), 2);
        // ...and `validate` is what tells the user about it.
        assert!(matches!(seq.validate(), Err(SequenceError::ZeroStep)));
    }

    // --- import options (D-004 tab 2) ------------------------------------

    #[test]
    fn import_options_default_to_d004s_stated_defaults() {
        let options = ImportOptions::default();
        assert_eq!(options.color, ColorConversion::Auto);
        assert_eq!(options.bayer, BayerPattern::Rggb);
        assert_eq!(options.depth, BitDepth::Auto);
        assert_eq!(options.display_normalise, Normalisation::None);
        assert!(!options.invert);
        assert_eq!(options.crop, None);
        assert_eq!(options.downsample, 1);
        assert!(!options.reduces_resolution());
    }

    #[test]
    fn option_identifiers_are_stable_ascii_and_unique() {
        fn check(ids: &[&str]) {
            let mut seen = std::collections::HashSet::new();
            for id in ids {
                assert!(seen.insert(*id), "duplicate identifier {id:?}");
                // Digits are allowed: `u8` and `u16` are the names of the
                // things themselves, and renaming them to `eight_bit` would make
                // the file harder to read for no gain.
                assert!(
                    id.chars()
                        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_'),
                    "{id:?} is not a stable identifier"
                );
                assert!(!id.is_empty());
            }
        }

        check(
            &ColorConversion::ALL
                .iter()
                .map(|c| c.as_str())
                .collect::<Vec<_>>(),
        );
        check(&BitDepth::ALL.iter().map(|d| d.as_str()).collect::<Vec<_>>());
        check(
            &Normalisation::ALL
                .iter()
                .map(|n| n.as_str())
                .collect::<Vec<_>>(),
        );
        // Bayer patterns are the exception: the shorthand is upper case, because
        // it is what a sensor datasheet says.
        let mut seen = std::collections::HashSet::new();
        for pattern in BayerPattern::ALL {
            assert!(seen.insert(pattern.as_str()));
            assert_eq!(pattern.as_str().len(), 4);
            assert!(pattern.as_str().chars().all(|c| c.is_ascii_uppercase()));
        }
    }

    #[test]
    fn option_wire_names_match_as_str() {
        for color in ColorConversion::ALL {
            let json = serde_json::to_string(&color).expect("serialise");
            assert_eq!(json, format!("\"{}\"", color.as_str()));
        }
        for depth in BitDepth::ALL {
            let json = serde_json::to_string(&depth).expect("serialise");
            assert_eq!(json, format!("\"{}\"", depth.as_str()));
        }
        for normalisation in Normalisation::ALL {
            let json = serde_json::to_string(&normalisation).expect("serialise");
            assert_eq!(json, format!("\"{}\"", normalisation.as_str()));
        }
        for pattern in BayerPattern::ALL {
            let json = serde_json::to_string(&pattern).expect("serialise");
            assert_eq!(
                json,
                format!("\"{}\"", pattern.as_str().to_ascii_lowercase())
            );
        }
    }

    #[test]
    fn the_bayer_pattern_is_only_read_for_a_bayer_conversion() {
        // D-004 greys the Bayer dropdown out unless 颜色转换 = Bayer 去马赛克;
        // this is the rule the UI asks for.
        for color in ColorConversion::ALL {
            assert_eq!(
                color.needs_bayer_pattern(),
                color == ColorConversion::BayerDemosaic
            );
        }
    }

    #[test]
    fn only_twelve_to_sixteen_bit_shifts() {
        // The one depth choice that is a transform rather than a reading.
        assert_eq!(BitDepth::U12To16.right_shift(), 4);
        for depth in [BitDepth::Auto, BitDepth::U8, BitDepth::U16] {
            assert_eq!(depth.right_shift(), 0);
        }
    }

    #[test]
    fn import_options_round_trip_through_json() {
        let options = ImportOptions {
            color: ColorConversion::BayerDemosaic,
            bayer: BayerPattern::Gbrg,
            depth: BitDepth::U12To16,
            invert: true,
            crop: Some(Crop {
                x: 12,
                y: 34,
                width: 2000,
                height: 1800,
            }),
            downsample: 2,
            display_normalise: Normalisation::HistogramEqual,
        };
        let text = serde_json::to_string(&options).expect("serialise");
        let back: ImportOptions = serde_json::from_str(&text).expect("parse");
        assert_eq!(back, options);
    }

    #[test]
    fn a_sequence_written_before_the_options_existed_still_opens() {
        let text = r#"{
            "name": "frames",
            "source": "folder",
            "path": "images",
            "files": [],
            "imported": 0
        }"#;
        let seq: Sequence = serde_json::from_str(text).expect("parse");
        assert_eq!(seq.options, ImportOptions::default());
        // In particular the downsample must not come back as zero, which would
        // divide the frame size by zero in `processed_size`.
        assert_eq!(seq.options.downsample, 1);
    }

    #[test]
    fn a_downsample_of_zero_from_a_hand_edited_file_does_not_divide_by_zero() {
        let text = r#"{
            "name": "frames",
            "source": "folder",
            "path": ".",
            "options": { "downsample": 0 },
            "files": [],
            "imported": 0
        }"#;
        let seq: Sequence = serde_json::from_str(text).expect("parse");
        assert_eq!(seq.options.downsample, 0);
        assert!(matches!(
            seq.validate(),
            Err(SequenceError::BadDownsample { factor: 0 })
        ));
    }

    #[test]
    fn only_the_factors_d004_offers_are_accepted() {
        let size = ImageSize {
            width: 100,
            height: 100,
        };
        for factor in DOWNSAMPLE_FACTORS {
            let options = ImportOptions {
                downsample: factor,
                ..ImportOptions::default()
            };
            assert!(options.validate(Some(size)).is_ok(), "{factor} was refused");
        }
        for factor in [0u32, 3, 5, 8, 16] {
            let options = ImportOptions {
                downsample: factor,
                ..ImportOptions::default()
            };
            assert!(matches!(
                options.validate(Some(size)),
                Err(SequenceError::BadDownsample { .. })
            ));
        }
    }

    #[test]
    fn a_crop_is_checked_against_the_frame() {
        let size = ImageSize {
            width: 2448,
            height: 2048,
        };

        let fits = ImportOptions {
            crop: Some(Crop {
                x: 0,
                y: 0,
                width: 2448,
                height: 2048,
            }),
            ..ImportOptions::default()
        };
        assert!(fits.validate(Some(size)).is_ok());

        // One pixel too wide.
        let over = ImportOptions {
            crop: Some(Crop {
                x: 1,
                y: 0,
                width: 2448,
                height: 2048,
            }),
            ..ImportOptions::default()
        };
        assert!(matches!(
            over.validate(Some(size)),
            Err(SequenceError::CropOutOfBounds { .. })
        ));

        // One pixel too tall.
        let tall = ImportOptions {
            crop: Some(Crop {
                x: 0,
                y: 1,
                width: 2448,
                height: 2048,
            }),
            ..ImportOptions::default()
        };
        assert!(matches!(
            tall.validate(Some(size)),
            Err(SequenceError::CropOutOfBounds { .. })
        ));

        // Empty, which would leave nothing to correlate.
        let empty = ImportOptions {
            crop: Some(Crop {
                x: 0,
                y: 0,
                width: 0,
                height: 10,
            }),
            ..ImportOptions::default()
        };
        assert!(matches!(
            empty.validate(Some(size)),
            Err(SequenceError::EmptyCrop { .. })
        ));
    }

    #[test]
    fn an_enormous_crop_origin_does_not_wrap_into_a_passing_sum() {
        // `x + width` in `u32` would overflow to a small number and pass.
        let size = ImageSize {
            width: 100,
            height: 100,
        };
        let options = ImportOptions {
            crop: Some(Crop {
                x: u32::MAX,
                y: 0,
                width: 2,
                height: 2,
            }),
            ..ImportOptions::default()
        };
        assert!(matches!(
            options.validate(Some(size)),
            Err(SequenceError::CropOutOfBounds { .. })
        ));
    }

    #[test]
    fn a_crop_cannot_be_checked_before_a_frame_has_been_measured() {
        // `None` is "no size known yet", not "skip the checks": the downsample
        // rule does not need a size and must still be enforced.
        let options = ImportOptions {
            downsample: 3,
            ..ImportOptions::default()
        };
        assert!(matches!(
            options.validate(None),
            Err(SequenceError::BadDownsample { .. })
        ));

        let ok = ImportOptions {
            crop: Some(Crop {
                x: 9_999,
                y: 9_999,
                width: 1,
                height: 1,
            }),
            ..ImportOptions::default()
        };
        assert!(ok.validate(None).is_ok());
    }

    #[test]
    fn default_options_leave_a_frame_exactly_as_it_was_decoded() {
        // The identity case matters: a sequence with no crop, no decimation and
        // no inversion must not pay a copy per frame that changes a value.
        let image = ramp(5, 4);
        let applied = ImportOptions::default().apply(&image).expect("apply");
        assert_eq!(applied.dims(), image.dims());
        assert_eq!(applied.as_slice(), image.as_slice());
    }

    #[test]
    fn a_crop_keeps_the_window_it_names() {
        // 5×4 with `at(y, x) = y * 5 + x`, so every pixel's value names its
        // position and a mis-offset crop is visible rather than plausible.
        let image = ramp(5, 4);
        let options = ImportOptions {
            crop: Some(Crop {
                x: 1,
                y: 1,
                width: 3,
                height: 2,
            }),
            ..ImportOptions::default()
        };

        let applied = options.apply(&image).expect("apply");
        assert_eq!(applied.dims(), (3, 2));
        assert_eq!(applied.at(0, 0), image.at(1, 1));
        assert_eq!(applied.at(0, 2), image.at(1, 3));
        assert_eq!(applied.at(1, 0), image.at(2, 1));
    }

    #[test]
    fn a_crop_that_does_not_fit_is_an_error_not_a_panic() {
        // A hand-edited project file can carry a crop that `validate` never saw.
        let image = ramp(5, 4);
        let options = ImportOptions {
            crop: Some(Crop {
                x: 3,
                y: 0,
                width: 3,
                height: 4,
            }),
            ..ImportOptions::default()
        };
        assert!(matches!(
            options.apply(&image),
            Err(SequenceError::CropOutOfBounds { .. })
        ));

        let options = ImportOptions {
            crop: Some(Crop {
                x: 0,
                y: 0,
                width: 0,
                height: 4,
            }),
            ..ImportOptions::default()
        };
        assert!(matches!(
            options.apply(&image),
            Err(SequenceError::EmptyCrop { .. })
        ));
    }

    #[test]
    fn decimation_averages_the_block_it_replaces() {
        // A 4×2 frame whose left half is 0 and right half is 100. Decimated by
        // 2, each output pixel is the average of a 2×2 block, so the two
        // columns come out at the block means -- not at the top-left sample,
        // which is what point-sampling would give.
        let mut image = Image2D::new(4, 2);
        for y in 0..2 {
            for x in 0..4 {
                *image.at_mut(y, x) = if x < 2 { 0.0 } else { 100.0 };
            }
        }
        let options = ImportOptions {
            downsample: 2,
            ..ImportOptions::default()
        };

        let applied = options.apply(&image).expect("apply");
        // 4×2 decimated by 2 is 2×1: the odd row at the bottom is dropped, which
        // is what `processed_size`'s integer division reports too.
        assert_eq!(applied.dims(), (2, 1));
        assert_eq!(applied.at(0, 0), 0.0);
        assert_eq!(applied.at(0, 1), 100.0);
    }

    #[test]
    fn decimation_survives_a_frame_smaller_than_the_factor() {
        // `processed_size` floors to 1×1 here, and reading a 4-pixel block out
        // of a 3-pixel frame is exactly the off-by-one that would panic.
        let image = ramp(3, 1);
        let options = ImportOptions {
            downsample: 4,
            ..ImportOptions::default()
        };

        let applied = options.apply(&image).expect("apply");
        assert_eq!(applied.dims(), (1, 1));
        // The block is clamped to the frame, so the mean is over 3 pixels.
        assert!((applied.at(0, 0) - (0.0 + 1.0 + 2.0) / 3.0).abs() < 1e-6);
    }

    #[test]
    fn a_factor_that_is_not_offered_is_refused() {
        let image = ramp(4, 4);
        let options = ImportOptions {
            downsample: 3,
            ..ImportOptions::default()
        };
        assert!(matches!(
            options.apply(&image),
            Err(SequenceError::BadDownsample { factor: 3 })
        ));
    }

    #[test]
    fn inversion_flips_about_the_nominal_ceiling_not_the_frames_own_maximum() {
        // Two frames of the same specimen at different exposures. Inverting
        // about each frame's own maximum would give the two frames different
        // mappings, and the difference between them is the measurement.
        let bright = Image2D::from_vec(2, 1, vec![0.0, 255.0]).unwrap();
        let dim = Image2D::from_vec(2, 1, vec![0.0, 128.0]).unwrap();
        let options = ImportOptions {
            invert: true,
            ..ImportOptions::default()
        };

        assert_eq!(options.apply(&bright).unwrap().as_slice(), &[255.0, 0.0]);
        assert_eq!(options.apply(&dim).unwrap().as_slice(), &[255.0, 127.0]);
    }

    #[test]
    fn crop_then_decimate_matches_the_reported_processed_size() {
        // The whole point of `apply` and `processed_size` being separate is that
        // they agree; this is the test that keeps them agreeing.
        let image = ramp(10, 8);
        let mut seq = Sequence::new("frames", SequenceSource::Folder, ".");
        seq.image_size = Some(ImageSize {
            width: 10,
            height: 8,
        });
        seq.options.crop = Some(Crop {
            x: 2,
            y: 2,
            width: 6,
            height: 4,
        });
        seq.options.downsample = 2;

        let applied = seq.options.apply(&image).expect("apply");
        let reported = seq.processed_size().expect("a size");
        assert_eq!(
            applied.dims(),
            (reported.width as usize, reported.height as usize)
        );
        // And the crop really moved the origin: the first output pixel is the
        // mean of the crop's top-left 2×2 block, which starts at (2, 2) and so
        // holds 22, 23, 32, 33.
        assert_eq!(applied.at(0, 0), (22.0 + 23.0 + 32.0 + 33.0) / 4.0);
    }

    /// A `width`×`height` image whose value at `(y, x)` is `y * width + x`.
    ///
    /// Every pixel's value names its own position, so a mis-offset crop or a
    /// mis-sized block is visible in the numbers rather than merely plausible.
    /// `from_fn` calls its closure as `(row, col)`.
    fn ramp(width: usize, height: usize) -> Image2D {
        Image2D::from_fn(width, height, |row, col| (row * width + col) as f32)
    }

    #[test]
    fn the_processed_size_follows_crop_then_downsample() {
        let mut seq = Sequence::new("frames", SequenceSource::Folder, ".");
        seq.image_size = Some(ImageSize {
            width: 2448,
            height: 2048,
        });
        assert_eq!(
            seq.processed_size(),
            Some(ImageSize {
                width: 2448,
                height: 2048
            })
        );

        seq.options.crop = Some(Crop {
            x: 100,
            y: 100,
            width: 2000,
            height: 1600,
        });
        assert_eq!(
            seq.processed_size(),
            Some(ImageSize {
                width: 2000,
                height: 1600
            })
        );

        seq.options.downsample = 2;
        assert_eq!(
            seq.processed_size(),
            Some(ImageSize {
                width: 1000,
                height: 800
            })
        );
        assert!(seq.options.reduces_resolution());
    }

    #[test]
    fn a_processed_size_never_rounds_down_to_zero() {
        // A 3-pixel crop at factor 4 would floor to 0, and a zero-width image is
        // a division by zero in every place that computes an aspect ratio.
        let mut seq = Sequence::new("tiny", SequenceSource::Folder, ".");
        seq.image_size = Some(ImageSize {
            width: 3,
            height: 1,
        });
        seq.options.downsample = 4;
        assert_eq!(
            seq.processed_size(),
            Some(ImageSize {
                width: 1,
                height: 1
            })
        );
    }

    #[test]
    fn an_unmeasured_sequence_has_no_processed_size() {
        let seq = Sequence::new("frames", SequenceSource::Folder, ".");
        assert_eq!(seq.processed_size(), None);
    }

    #[test]
    fn the_crop_errors_name_the_numbers() {
        let size = ImageSize {
            width: 100,
            height: 100,
        };
        let err = SequenceError::CropOutOfBounds {
            crop: Crop {
                x: 10,
                y: 20,
                width: 200,
                height: 30,
            },
            size,
        };
        assert_eq!(
            err.to_string(),
            "the crop at (10, 20) sized 200×30 does not fit in a 100×100 frame"
        );

        let err = SequenceError::BadDownsample { factor: 3 };
        assert_eq!(
            err.to_string(),
            "the downsample factor must be one of 1, 2 or 4, got 3"
        );
    }
}
