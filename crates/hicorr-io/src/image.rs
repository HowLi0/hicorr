//! Image and volume loading, and map rendering.
//!
//! # Bit depth
//!
//! The original implementation loads every image through `cv::imread(..., IMREAD_GRAYSCALE)`,
//! which collapses a 16-bit camera frame to 8 bits *before* any correlation
//! runs.  That throws away half the available intensity resolution, and
//! intensity resolution is exactly what sets the sub-pixel noise floor of a DIC
//! measurement.
//!
//! [`load_image_2d`] therefore preserves the source's native depth: an 8-bit
//! PNG becomes `0..=255`, a 16-bit TIFF becomes `0..=65535`.  Correlation is
//! invariant to an affine intensity rescale, so this changes nothing about the
//! algorithm -- it just stops the data being quantised on the way in.  Use
//! [`load_image_2d_8bit`] when bit-compatibility with the reference matters more
//! than precision.
//!
//! # Volumes
//!
//! Three layouts are supported, covering what DVC pipelines actually produce:
//!
//! * a directory of slice images ([`load_volume_from_dir`]),
//! * a multi-page TIFF ([`load_volume_tiff`]),
//! * the raw little-endian `f32` dump the original implementation writes and reads
//!   ([`load_volume_bin`], matching `Image3D::loadBin`).
//!
//! # Rendering
//!
//! [`save_map_as_image`] turns a dense scalar field into a PNG.  It exists
//! because a displacement map is far easier to check by eye than by reading a
//! CSV, and because it is what a web front end needs to show a result.

use std::path::Path;

use rayon::prelude::*;

use hicorr_core::error::{CorrError, Result};
use hicorr_core::image::{Image2D, Image3D};

/// Which part of the field's value range the colour ramp spans.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MapRange {
    /// The field's own minimum and maximum.
    ///
    /// Correct for a fully populated field.  For a sparse one it is usually
    /// wrong: cells with no POI are written as `0`, and if the field is
    /// negative anywhere the zero background sets the top of the range and
    /// flattens the interesting part of the image.
    Full,
    /// The minimum and maximum over non-zero cells only, with zero pinned to
    /// the bottom of the ramp.
    ///
    /// The default choice for a displacement or strain map, where `0` means
    /// "no POI here" rather than "zero displacement".  Falls back to `Full`
    /// when every cell is zero.
    NonZero,
    /// An explicit `(min, max)`.
    ///
    /// Use this to make two figures directly comparable, or to keep the scale
    /// stable while stepping through a time series.
    Fixed(f32, f32),
}

/// The colour ramp used when rendering a map.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ColorMap {
    /// Straight grayscale: `0` is black, `1` is white.
    Gray,
    /// A viridis-like ramp: dark purple, blue, teal, green, yellow.
    ///
    /// Preferred for quantitative figures because its luminance increases
    /// monotonically, so the image still reads correctly in greyscale or for a
    /// colour-blind viewer.
    #[default]
    Viridis,
    /// The classic blue-cyan-green-yellow-red DIC ramp.
    ///
    /// Higher contrast and the conventional look, but its luminance is not
    /// monotone, so it is a worse choice when the figure has to be printed in
    /// black and white.
    Jet,
    /// Google's Turbo: a rainbow with far better *perceptual* uniformity than
    /// [`ColorMap::Jet`], which is what removes the false banding that makes
    /// Jet's plateaus look like real features.
    ///
    /// Its luminance is **not** monotone -- it peaks in the green-yellow and
    /// falls away to a dark red, as any rainbow must. So it is the right
    /// choice for a screen figure that should look conventional and read
    /// evenly, and the wrong one for a figure that may be printed in grey.
    /// [`ColorMap::Viridis`] and [`ColorMap::Inferno`] are the monotone pair.
    Turbo,
    /// Perceptually uniform, dark purple through red to pale yellow.
    ///
    /// Like [`ColorMap::Viridis`] but with a much hotter top end, so it shows
    /// more detail in the upper part of a range that is heavily skewed.
    Inferno,
    /// A plain HSV sweep from violet to red, at full saturation and value.
    ///
    /// Not perceptually uniform and its luminance is far from monotone, so it
    /// is the *worst* choice for a figure.  It is here because it is what most
    /// DIC software means by "rainbow", and a user comparing this application's
    /// output with another package's expects to be able to ask for it.
    Rainbow,
}

/// Control points for [`ColorMap::Viridis`].
const VIRIDIS: [[u8; 3]; 5] = [
    [68, 1, 84],
    [59, 82, 139],
    [33, 145, 140],
    [94, 201, 98],
    [253, 231, 37],
];

/// Control points for [`ColorMap::Jet`].
const JET: [[u8; 3]; 6] = [
    [0, 0, 131],
    [0, 60, 255],
    [0, 255, 255],
    [128, 255, 128],
    [255, 128, 0],
    [143, 0, 0],
];

/// Control points for [`ColorMap::Turbo`].
///
/// Sampled from Google's Turbo at nine evenly spaced points.  Turbo is defined
/// by a polynomial fit rather than a table, and the fit is what makes its
/// luminance monotone; nine stops of linear interpolation reproduce it to
/// within a couple of levels, which is below the 8-bit output's own step.
const TURBO: [[u8; 3]; 9] = [
    [48, 18, 59],
    [70, 107, 227],
    [33, 173, 245],
    [26, 231, 168],
    [122, 253, 79],
    [211, 221, 34],
    [253, 158, 20],
    [238, 76, 8],
    [122, 4, 3],
];

/// Control points for [`ColorMap::Inferno`].
///
/// Nine evenly spaced samples of matplotlib's `inferno`.  It is *perceptually*
/// uniform, so the stops are not evenly spaced in RGB -- that is the property,
/// not a rounding error.
const INFERNO: [[u8; 3]; 9] = [
    [0, 0, 4],
    [22, 11, 57],
    [66, 10, 104],
    [106, 23, 110],
    [147, 38, 103],
    [188, 55, 84],
    [221, 81, 58],
    [243, 120, 25],
    [252, 255, 164],
];

/// Control points for [`ColorMap::Rainbow`].
///
/// Seven stops of a plain HSV sweep: hue from 270° (violet) to 0° (red) in
/// 45° steps, saturation and value both 1.  Written out rather than computed
/// so that the ramp is a table like every other one here, and so that reading
/// this file tells you what the ramp is without having to run the HSV
/// conversion in your head.
const RAINBOW: [[u8; 3]; 7] = [
    [128, 0, 255],
    [0, 64, 255],
    [0, 255, 255],
    [0, 255, 64],
    [128, 255, 0],
    [255, 191, 0],
    [255, 0, 0],
];

impl ColorMap {
    /// Every ramp, in the order the dialogs offer them.
    ///
    /// The order is the specification's (`Gray / Jet / Turbo / Viridis /
    /// Inferno / Rainbow`) rather than the declaration order, because it is
    /// what the dropdowns show.  A caller building a colour-map list from this
    /// cannot end up offering a different set from the one the backend
    /// supports -- which is the failure this exists to prevent, and which is
    /// easy to make when the list is written out by hand in the UI.
    pub const ALL: [ColorMap; 6] = [
        ColorMap::Gray,
        ColorMap::Jet,
        ColorMap::Turbo,
        ColorMap::Viridis,
        ColorMap::Inferno,
        ColorMap::Rainbow,
    ];

    /// Sample the ramp at `t` in `0..=1`.
    ///
    /// `t` is clamped, so a caller does not have to pre-sort a bad range.
    /// Interpolation is linear between control points, which is smooth enough
    /// at 8-bit output and has no table to get out of step with the code.
    pub fn sample(self, t: f32) -> [u8; 3] {
        let t = if t.is_finite() {
            t.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let stops: &[[u8; 3]] = match self {
            ColorMap::Gray => {
                let v = (t * 255.0).round() as u8;
                return [v, v, v];
            }
            ColorMap::Viridis => &VIRIDIS,
            ColorMap::Jet => &JET,
            ColorMap::Turbo => &TURBO,
            ColorMap::Inferno => &INFERNO,
            ColorMap::Rainbow => &RAINBOW,
        };
        let span = (stops.len() - 1) as f32;
        let scaled = t * span;
        let idx = (scaled.floor() as usize).min(stops.len() - 2);
        let frac = scaled - idx as f32;
        let (a, b) = (stops[idx], stops[idx + 1]);
        let mix = |i: usize| (a[i] as f32 + (b[i] as f32 - a[i] as f32) * frac).round() as u8;
        [mix(0), mix(1), mix(2)]
    }
}

// ---------------------------------------------------------------------------
// 2D images
// ---------------------------------------------------------------------------

/// Load a grayscale image, preserving the source's bit depth.
///
/// Returns `0..=255` for an 8-bit source and `0..=65535` for a 16-bit one.  A
/// colour source is converted to luma with the usual Rec. 601 weights, which is
/// what OpenCV's `IMREAD_GRAYSCALE` does.
pub fn load_image_2d(path: impl AsRef<Path>) -> Result<Image2D> {
    let path = path.as_ref();
    let decoded = image::open(path)
        .map_err(|e| CorrError::Image(format!("cannot load {}: {e}", path.display())))?;
    let mut out = image_from_dynamic(decoded)?;
    out.set_path(path);
    Ok(out)
}

/// The pixel dimensions of an image file, read from its header alone.
///
/// Reading the header rather than the pixels is what makes this usable for
/// checking a whole sequence before anything is loaded: a 2448 × 2048 16-bit
/// TIFF is about 10 MB of pixels and a few hundred bytes of header, and D-004's
/// preview table asks for the size of every frame in it.
///
/// For a multi-page TIFF this is the size of the **first page**. The pages of a
/// well-formed file agree; one that does not is reported by the loader, with the
/// page number, rather than being quietly resized here.
pub fn probe_size(path: impl AsRef<Path>) -> Result<(usize, usize)> {
    let path = path.as_ref();
    image::image_dimensions(path)
        .map(|(w, h)| (w as usize, h as usize))
        .map_err(|e| CorrError::Image(format!("cannot read {}: {e}", path.display())))
}

/// Decode an encoded image held in memory, in the same formats and with the
/// same bit-depth policy as [`load_image_2d`].
///
/// The format is sniffed from the bytes, not from a filename, so a caller with
/// no filesystem -- a browser page that just read a dropped `File`, an HTTP
/// handler with a request body -- gets the same result as one that has a path.
/// `load_image_2d` is this plus a file read; the conversion below is shared, so
/// the two cannot disagree about a colour or 16-bit source.
pub fn decode_image_2d(bytes: &[u8]) -> Result<Image2D> {
    let decoded = image::load_from_memory(bytes)
        .map_err(|e| CorrError::Image(format!("cannot decode the image: {e}")))?;
    image_from_dynamic(decoded)
}

/// The bit-depth policy, applied to an already-decoded image.
///
/// Shared by the file and in-memory paths.  It matches on the variant rather
/// than always going through `to_luma8`: that would quantise a 16-bit source,
/// and `to_luma16` on an 8-bit source would multiply every value by 257 and
/// pretend it had 16 bits of data.
fn image_from_dynamic(decoded: image::DynamicImage) -> Result<Image2D> {
    let (width, height, values) = match decoded {
        image::DynamicImage::ImageLuma8(img) => {
            let (w, h) = img.dimensions();
            (w, h, img.into_raw().into_iter().map(f32::from).collect())
        }
        image::DynamicImage::ImageLumaA8(img) => {
            let (w, h) = img.dimensions();
            (
                w,
                h,
                img.into_raw()
                    .chunks_exact(2)
                    .map(|p| f32::from(p[0]))
                    .collect(),
            )
        }
        image::DynamicImage::ImageRgb8(_)
        | image::DynamicImage::ImageRgba8(_)
        | image::DynamicImage::ImageLumaA16(_)
        | image::DynamicImage::ImageRgb16(_)
        | image::DynamicImage::ImageRgba16(_) => {
            let luma = decoded.to_luma16();
            let (w, h) = luma.dimensions();
            (w, h, luma.into_raw().into_iter().map(f32::from).collect())
        }
        image::DynamicImage::ImageLuma16(img) => {
            let (w, h) = img.dimensions();
            (w, h, img.into_raw().into_iter().map(f32::from).collect())
        }
        image::DynamicImage::ImageRgb32F(_) | image::DynamicImage::ImageRgba32F(_) => {
            let luma = decoded.to_luma32f();
            let (w, h) = luma.dimensions();
            (w, h, luma.into_raw())
        }
        // `DynamicImage` is `#[non_exhaustive]`, so a future variant has to
        // land somewhere.  Going through `to_luma16` is the safe default: it
        // handles any bit depth, at the cost of quantising a hypothetical
        // deeper format that this crate has never seen.
        _ => {
            let luma = decoded.to_luma16();
            let (w, h) = luma.dimensions();
            (w, h, luma.into_raw().into_iter().map(f32::from).collect())
        }
    };

    Image2D::from_vec(width as usize, height as usize, values)
}

/// Load a grayscale image rescaled to `0..=255`.
///
/// Matches what the original implementation's `Image2D::load` produces, for the cases where
/// reproducing the reference's 8-bit quantisation is the point.
pub fn load_image_2d_8bit(path: impl AsRef<Path>) -> Result<Image2D> {
    load_image_2d_scaled(path, 255.0)
}

/// Load a grayscale image rescaled so the source's full range maps to
/// `0..=target_max`.
///
/// For an 8-bit source with `target_max = 255.0` this is the identity; for a
/// 16-bit source it divides by 257.  Unlike contrast stretching it uses the
/// source's *declared* range, so the same scene loaded twice produces the same
/// values even if one frame happens to be darker.
pub fn load_image_2d_scaled(path: impl AsRef<Path>, target_max: f32) -> Result<Image2D> {
    if !(target_max.is_finite() && target_max > 0.0) {
        return Err(CorrError::Other(format!(
            "target_max must be finite and positive, got {target_max}"
        )));
    }
    let mut img = load_image_2d(path)?;
    let source_max = nominal_max_value(&img);
    if source_max > 0.0 {
        let scale = target_max / source_max;
        img.map_in_place(|v| v * scale);
    }
    Ok(img)
}

/// The largest value the loaded image could hold, inferred from its content.
///
/// The bit depth is not recorded on `Image2D`, so this is inferred from the
/// observed maximum: an 8-bit image cannot exceed 255, and anything above that
/// must have come from a wider source.  Using the observed maximum rather than
/// the nominal one keeps a 16-bit frame that happens to be dark from being
/// scaled as if it were full-range.
///
/// Public because the image viewports need the same number and must not invent
/// their own rule for it.  A viewer that normalised each frame by *its own*
/// maximum would map a dark frame and a bright frame onto the same display
/// range, so stepping through a sequence would show a scene that never changes
/// brightness -- and worse, would hide exactly the intensity drift that makes a
/// sequence worth re-shooting.  This value is fixed by the *format*, not by the
/// frame, which is what makes the display stable across a sequence.
pub fn nominal_max_value(img: &Image2D) -> f32 {
    let (_, hi) = img.min_max();
    if hi <= 255.0 {
        255.0
    } else if hi <= 65535.0 {
        65535.0
    } else {
        hi
    }
}

/// Load several images, decoding them in parallel.
///
/// Decoding is the dominant cost of opening a DIC sequence and it is fully
/// independent per frame, so this is close to a linear speed-up.  Results come
/// back in the order the paths were given.
pub fn load_image_sequence<P>(paths: &[P]) -> Result<Vec<Image2D>>
where
    P: AsRef<Path> + Sync,
{
    paths.par_iter().map(load_image_2d).collect()
}

/// Load every image in `dir` whose extension matches `extension`, sorted by
/// file name.
///
/// The extension is compared case-insensitively and may be given with or
/// without a leading dot.  Sorting is lexicographic on the file name, so
/// zero-padded slice names (`slice_0007.tif`) come out in acquisition order
/// while unpadded ones (`slice_7.tif`, `slice_10.tif`) do not -- pad the names
/// in the capture software rather than relying on a natural sort here.
pub fn load_image_sequence_from_dir(
    dir: impl AsRef<Path>,
    extension: &str,
) -> Result<Vec<Image2D>> {
    let paths = slice_paths(dir.as_ref(), extension)?;
    load_image_sequence(&paths)
}

/// The sorted list of files in `dir` matching `extension`.
///
/// An empty `extension` means "any decodable image", which is what lets
/// [`load_volume`] accept a directory without being told what is in it.
///
/// Public because this is the *definition of the sequence order*.  A caller
/// that wants to stream a sequence -- loading one slice at a time rather than
/// holding all of them in memory, which is what a live view has to do -- needs
/// the same order [`load_image_sequence_from_dir`] uses.  Listing the directory
/// itself would mean a second definition of the sort rule, and the two would
/// disagree the first time one of them was "improved"; the sort is
/// lexicographic on the whole path, exactly as documented on
/// [`load_image_sequence_from_dir`], including its warning about unpadded
/// names.
pub fn slice_paths(dir: &Path, extension: &str) -> Result<Vec<std::path::PathBuf>> {
    let want = extension.trim_start_matches('.').to_ascii_lowercase();
    let entries = std::fs::read_dir(dir)
        .map_err(|e| CorrError::Other(format!("cannot read {}: {e}", dir.display())))?;
    let mut paths: Vec<std::path::PathBuf> = Vec::new();
    for entry in entries {
        let entry =
            entry.map_err(|e| CorrError::Other(format!("cannot read {}: {e}", dir.display())))?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let matches = if want.is_empty() {
            // Ask the decoder rather than the extension, so a stray README or
            // a leftover .csv in the folder does not abort the load.
            image::ImageFormat::from_path(&path).is_ok()
        } else {
            path.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case(&want))
        };
        if matches {
            paths.push(path);
        }
    }
    if paths.is_empty() {
        let what = if want.is_empty() {
            "decodable image".to_string()
        } else {
            format!("`{want}`")
        };
        return Err(CorrError::Other(format!(
            "no {what} files in {}",
            dir.display()
        )));
    }
    paths.sort();
    Ok(paths)
}

/// Write a grayscale image as 8-bit, clamping to `0..=255`.
///
/// Use [`save_image_2d_scaled`] for a 16-bit source, which would otherwise be
/// clipped to white almost everywhere.
pub fn save_image_2d(path: impl AsRef<Path>, img: &Image2D) -> Result<()> {
    save_image_2d_scaled(path, img, 255.0)
}

/// Write a grayscale image as 8-bit, rescaling `0..=max_value` to `0..=255`.
pub fn save_image_2d_scaled(path: impl AsRef<Path>, img: &Image2D, max_value: f32) -> Result<()> {
    let path = path.as_ref();
    if !(max_value.is_finite() && max_value > 0.0) {
        return Err(CorrError::Other(format!(
            "max_value must be finite and positive, got {max_value}"
        )));
    }
    let scale = 255.0 / max_value;
    let bytes: Vec<u8> = img
        .as_slice()
        .iter()
        .map(|&v| quantise(v * scale))
        .collect();
    image::save_buffer(
        path,
        &bytes,
        img.width() as u32,
        img.height() as u32,
        image::ExtendedColorType::L8,
    )
    .map_err(|e| CorrError::Image(format!("cannot write {}: {e}", path.display())))
}

/// Round a value in `0..=255` to a byte, clamping rather than wrapping.
///
/// `f32 as u8` saturates in Rust (unlike C), but it also turns `NaN` into `0`,
/// which is what a NaN should become in a rendered image.
#[inline]
fn quantise(v: f32) -> u8 {
    if v.is_nan() {
        return 0;
    }
    v.clamp(0.0, 255.0).round() as u8
}

// ---------------------------------------------------------------------------
// Volumes
// ---------------------------------------------------------------------------

/// Load a volumetric image, choosing the reader from the path.
///
/// Three shapes are accepted, which between them cover how DVC volumes are
/// actually stored:
///
/// | Path | Reader |
/// |---|---|
/// | a directory | [`load_volume_from_dir`], using the extension of the files inside |
/// | `*.bin` | [`load_volume_bin`] |
/// | `*.tif` / `*.tiff` | [`load_volume_tiff`] |
///
/// Anything else is an error rather than a guess.
///
/// A directory is handled here rather than left to the caller because "a folder
/// of slices" is the most common way to receive a volume, and because the
/// extension cannot be inferred from a path that has none.
pub fn load_volume(path: impl AsRef<Path>) -> Result<Image3D> {
    let path = path.as_ref();
    if path.is_dir() {
        return load_volume_from_dir(path, "");
    }
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "bin" => load_volume_bin(path),
        "tif" | "tiff" => load_volume_tiff(path),
        _ => Err(CorrError::Other(format!(
            "{}: cannot tell a volume format from extension `{ext}`; \
             pass a directory of slices, a .tif/.tiff, or a .bin",
            path.display()
        ))),
    }
}

/// Load the raw volume dump written by the original implementation's `Image3D::loadBin`.
///
/// Layout: a 12-byte header of three little-endian `i32` values
/// (`dim_x`, `dim_y`, `dim_z`), then `dim_x * dim_y * dim_z` `f32` voxels in
/// `x`-fastest, then `y`, then `z` order -- the same order [`Image3D`] uses.
pub fn load_volume_bin(path: impl AsRef<Path>) -> Result<Image3D> {
    let path = path.as_ref();
    let bytes = std::fs::read(path)
        .map_err(|e| CorrError::Other(format!("cannot read {}: {e}", path.display())))?;

    const HEADER: usize = 12;
    if bytes.len() < HEADER {
        return Err(CorrError::Other(format!(
            "{} is {} bytes, too short for a {HEADER}-byte volume header",
            path.display(),
            bytes.len()
        )));
    }
    let dim_at = |i: usize| {
        let b = &bytes[i * 4..(i + 1) * 4];
        i32::from_le_bytes([b[0], b[1], b[2], b[3]])
    };
    let dims = (dim_at(0), dim_at(1), dim_at(2));
    if dims.0 <= 0 || dims.1 <= 0 || dims.2 <= 0 {
        return Err(CorrError::Other(format!(
            "{}: header has a non-positive dimension {dims:?}",
            path.display()
        )));
    }
    let (dx, dy, dz) = (dims.0 as usize, dims.1 as usize, dims.2 as usize);
    let count = dx * dy * dz;
    let needed = HEADER + count * 4;
    if bytes.len() < needed {
        return Err(CorrError::Other(format!(
            "{} holds {} bytes but a {dx} x {dy} x {dz} volume needs {needed}",
            path.display(),
            bytes.len()
        )));
    }

    let body = &bytes[HEADER..needed];
    let mut values = Vec::with_capacity(count);
    for chunk in body.chunks_exact(4) {
        values.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    let mut vol = Image3D::from_vec(dx, dy, dz, values)?;
    vol.set_path(path);
    Ok(vol)
}

/// Write a volume in the raw format [`load_volume_bin`] reads.
///
/// The reference has no writer for this format; one is provided here so that a
/// volume can be round-tripped and so that a synthesised volume can be handed
/// to the original implementation.
pub fn save_volume_bin(path: impl AsRef<Path>, vol: &Image3D) -> Result<()> {
    use std::io::Write;

    let path = path.as_ref();
    let file = std::fs::File::create(path)
        .map_err(|e| CorrError::Other(format!("cannot create {}: {e}", path.display())))?;
    let mut out = std::io::BufWriter::with_capacity(64 * 1024, file);

    for d in [vol.dim_x(), vol.dim_y(), vol.dim_z()] {
        let v = i32::try_from(d).map_err(|_| {
            CorrError::Other(format!(
                "dimension {d} does not fit the format's i32 header"
            ))
        })?;
        out.write_all(&v.to_le_bytes())?;
    }
    // One bulk write rather than a `write_all` per voxel: a 500-cube is 125
    // million values, and the per-call overhead would dominate.
    let mut bytes = Vec::with_capacity(vol.as_slice().len() * 4);
    for &v in vol.as_slice() {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    out.write_all(&bytes)?;
    out.flush()?;
    Ok(())
}

/// Load a multi-page TIFF as a volume.
///
/// Page `k` becomes slice `z = k`; all pages must have the same dimensions.
/// 8-bit, 16-bit and 32-bit float pages are accepted.  Palette and
/// colour images are rejected: a DVC volume is a scalar field, and silently
/// taking one channel of an RGB stack would produce a correlation of the wrong
/// quantity.
pub fn load_volume_tiff(path: impl AsRef<Path>) -> Result<Image3D> {
    let path = path.as_ref();
    let file = std::fs::File::open(path)
        .map_err(|e| CorrError::Other(format!("cannot open {}: {e}", path.display())))?;
    let mut decoder = tiff::decoder::Decoder::new(std::io::BufReader::new(file))
        .map_err(|e| CorrError::Image(format!("cannot read {}: {e}", path.display())))?;

    let mut values: Vec<f32> = Vec::new();
    let mut dims: Option<(usize, usize)> = None;
    let mut page = 0usize;

    loop {
        let (w, h) = decoder
            .dimensions()
            .map_err(|e| CorrError::Image(format!("{}: page {page}: {e}", path.display())))?;
        let (w, h) = (w as usize, h as usize);
        match dims {
            None => dims = Some((w, h)),
            Some(expected) if expected == (w, h) => {}
            Some(expected) => {
                return Err(CorrError::Other(format!(
                    "{}: page {page} is {w} x {h} but page 0 is {} x {}",
                    path.display(),
                    expected.0,
                    expected.1
                )))
            }
        }

        let color = decoder
            .colortype()
            .map_err(|e| CorrError::Image(format!("{}: page {page}: {e}", path.display())))?;
        if !matches!(color, tiff::ColorType::Gray(_)) {
            return Err(CorrError::Other(format!(
                "{}: page {page} is {color:?}, not grayscale; a volume must be a scalar field",
                path.display()
            )));
        }

        let decoded = decoder
            .read_image()
            .map_err(|e| CorrError::Image(format!("{}: page {page}: {e}", path.display())))?;
        let n = w * h;
        match decoded {
            tiff::decoder::DecodingResult::U8(v) => {
                values.extend(v.iter().take(n).map(|&x| f32::from(x)));
            }
            tiff::decoder::DecodingResult::U16(v) => {
                values.extend(v.iter().take(n).map(|&x| f32::from(x)));
            }
            tiff::decoder::DecodingResult::U32(v) => {
                values.extend(v.iter().take(n).map(|&x| x as f32));
            }
            tiff::decoder::DecodingResult::F32(v) => {
                values.extend(v.iter().take(n).copied());
            }
            tiff::decoder::DecodingResult::F64(v) => {
                values.extend(v.iter().take(n).map(|&x| x as f32));
            }
            other => {
                return Err(CorrError::Other(format!(
                    "{}: page {page} decodes to {}, which this loader does not handle; \
                     convert the stack to 8-bit, 16-bit or 32-bit float",
                    path.display(),
                    decoding_result_name(&other)
                )))
            }
        }
        page += 1;
        if !decoder.more_images() {
            break;
        }
        decoder
            .next_image()
            .map_err(|e| CorrError::Image(format!("{}: page {page}: {e}", path.display())))?;
    }

    let (w, h) =
        dims.ok_or_else(|| CorrError::Other(format!("{}: contains no images", path.display())))?;
    if values.len() != w * h * page {
        return Err(CorrError::Other(format!(
            "{}: decoded {} values but {w} x {h} x {page} needs {}",
            path.display(),
            values.len(),
            w * h * page
        )));
    }
    let mut vol = Image3D::from_vec(w, h, page, values)?;
    vol.set_path(path);
    Ok(vol)
}

fn decoding_result_name(r: &tiff::decoder::DecodingResult) -> &'static str {
    use tiff::decoder::DecodingResult as D;
    match r {
        D::U8(_) => "U8",
        D::U16(_) => "U16",
        D::U32(_) => "U32",
        D::U64(_) => "U64",
        D::F16(_) => "F16",
        D::F32(_) => "F32",
        D::F64(_) => "F64",
        D::I8(_) => "I8",
        D::I16(_) => "I16",
        D::I32(_) => "I32",
        D::I64(_) => "I64",
    }
}

/// Stack a directory of slice images into a volume.
///
/// Slice `z = k` is the `k`-th file in name order, so this is the natural way
/// to build a volume from a capture that wrote one TIFF per plane.  Every slice
/// must have the same dimensions.
///
/// Pass an empty `extension` to take every decodable image in the directory,
/// which is what [`load_volume`] does.
pub fn load_volume_from_dir(dir: impl AsRef<Path>, extension: &str) -> Result<Image3D> {
    let paths = slice_paths(dir.as_ref(), extension)?;
    let slices = load_image_sequence(&paths)?;
    volume_from_slices(&slices)
}

/// Stack already-loaded slices into a volume.
///
/// Every slice must have the same dimensions; the error names the first one
/// that does not, because "slice 47 is 1024x1024, expected 1024x1000" is a much
/// shorter debugging session than a bounds panic deep in a correlation kernel.
pub fn volume_from_slices(slices: &[Image2D]) -> Result<Image3D> {
    let first = slices
        .first()
        .ok_or_else(|| CorrError::Other("no slices to stack into a volume".into()))?;
    let (w, h) = (first.width(), first.height());

    let mut values = Vec::with_capacity(w * h * slices.len());
    for (z, s) in slices.iter().enumerate() {
        if s.width() != w || s.height() != h {
            return Err(CorrError::Other(format!(
                "slice {z} is {} x {} but slice 0 is {w} x {h}",
                s.width(),
                s.height()
            )));
        }
        values.extend_from_slice(s.as_slice());
    }
    Image3D::from_vec(w, h, slices.len(), values)
}

// ---------------------------------------------------------------------------
// Map rendering
// ---------------------------------------------------------------------------

/// Resolve a [`MapRange`] against a field, returning `(min, max)`.
///
/// Always returns a usable, finite, non-degenerate pair: a field that is
/// entirely `NaN`, or entirely one value, gets `(0, 1)` so the ramp still has
/// something to span rather than dividing by zero.
pub fn resolve_range(field: &[f32], range: MapRange) -> (f32, f32) {
    let (lo, hi) = match range {
        MapRange::Fixed(a, b) => (a, b),
        MapRange::Full => min_max(field.iter().copied()),
        MapRange::NonZero => {
            let (lo, hi) = min_max(field.iter().copied().filter(|v| *v != 0.0));
            if lo.is_infinite() {
                // Every cell was zero; fall back so the ramp is still defined.
                min_max(field.iter().copied())
            } else {
                // Pin the zero background to the bottom of the ramp.
                (lo.min(0.0), hi)
            }
        }
    };
    if !lo.is_finite() || !hi.is_finite() || hi <= lo {
        (0.0, 1.0)
    } else {
        (lo, hi)
    }
}

fn min_max(values: impl Iterator<Item = f32>) -> (f32, f32) {
    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
    for v in values {
        if v.is_nan() {
            continue;
        }
        lo = lo.min(v);
        hi = hi.max(v);
    }
    (lo, hi)
}

/// Render a scalar field to RGB bytes, row-major.
///
/// Exposed separately from the file writers so a web front end can hand the
/// bytes straight to a canvas or encode them itself.
pub fn colorize_map(field: &[f32], range: MapRange, color_map: ColorMap) -> Vec<u8> {
    let (lo, hi) = resolve_range(field, range);
    let scale = 1.0 / (hi - lo);
    let mut out = Vec::with_capacity(field.len() * 3);
    for &v in field {
        let t = if v.is_nan() { 0.0 } else { (v - lo) * scale };
        out.extend_from_slice(&color_map.sample(t));
    }
    out
}

/// Write a dense scalar field to a PNG using [`ColorMap::Viridis`].
///
/// `field` is row-major and `field.len()` must equal `width * height`.
pub fn save_map_as_image(
    path: impl AsRef<Path>,
    field: &[f32],
    width: usize,
    height: usize,
    range: MapRange,
) -> Result<()> {
    save_map_as_image_with(path, field, width, height, range, ColorMap::default())
}

/// Write a dense scalar field to a PNG with an explicit colour ramp.
pub fn save_map_as_image_with(
    path: impl AsRef<Path>,
    field: &[f32],
    width: usize,
    height: usize,
    range: MapRange,
    color_map: ColorMap,
) -> Result<()> {
    let path = path.as_ref();
    let expected = width.saturating_mul(height);
    if field.len() != expected {
        return Err(CorrError::Other(format!(
            "field has {} values but {width} x {height} = {expected} are needed",
            field.len()
        )));
    }
    if width == 0 || height == 0 {
        return Err(CorrError::Other("cannot render a zero-sized map".into()));
    }
    let rgb = colorize_map(field, range, color_map);
    image::save_buffer(
        path,
        &rgb,
        width as u32,
        height as u32,
        image::ExtendedColorType::Rgb8,
    )
    .map_err(|e| CorrError::Image(format!("cannot write {}: {e}", path.display())))
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::GenericImageView;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static NEXT: AtomicUsize = AtomicUsize::new(0);

    struct TempDir(std::path::PathBuf);

    impl TempDir {
        fn new() -> Self {
            let mut p = std::env::temp_dir();
            p.push(format!(
                "hicorr-io-img-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir_all(&p).unwrap();
            TempDir(p)
        }
        fn path(&self) -> &Path {
            &self.0
        }
        fn join(&self, name: &str) -> std::path::PathBuf {
            self.0.join(name)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// A deterministic gradient, so the expected byte values are known.
    fn gradient(w: usize, h: usize, max: f32) -> Vec<f32> {
        (0..w * h)
            .map(|i| (i % w) as f32 / (w - 1).max(1) as f32 * max)
            .collect()
    }

    #[test]
    fn probing_a_size_agrees_with_loading_the_image() {
        // The point of `probe_size` is that it reads the header only, so it must
        // agree with the full decode or a preview would promise a shape the
        // loader then contradicts.
        let dir = TempDir::new();
        for (name, max) in [("probe.png", 255.0f32), ("probe16.tiff", 65535.0)] {
            let path = dir.join(name);
            let img = Image2D::from_vec(37, 19, gradient(37, 19, max)).unwrap();
            save_image_2d_scaled(&path, &img, max).unwrap();

            assert_eq!(probe_size(&path).unwrap(), (37, 19));
            assert_eq!(
                probe_size(&path).unwrap(),
                load_image_2d(&path).unwrap().dims()
            );
        }
    }

    #[test]
    fn probing_a_missing_file_names_it() {
        let dir = TempDir::new();
        let err = probe_size(dir.join("absent.png")).expect_err("must fail");
        let text = err.to_string();
        assert!(text.contains("absent.png"), "unhelpful message: {text}");
    }

    #[test]
    fn probing_a_non_image_reports_rather_than_guesses() {
        let dir = TempDir::new();
        let path = dir.join("notes.txt");
        std::fs::write(&path, b"this is not an image").unwrap();
        assert!(probe_size(&path).is_err());
    }

    #[test]
    fn an_8_bit_png_round_trips_at_native_depth() {
        let dir = TempDir::new();
        let path = dir.join("gray8.png");
        let values: Vec<f32> = (0..16 * 8).map(|i| (i % 256) as f32).collect();
        let img = Image2D::from_vec(16, 8, values.clone()).unwrap();
        save_image_2d_scaled(&path, &img, 255.0).unwrap();

        let back = load_image_2d(&path).unwrap();
        assert_eq!(back.dims(), (16, 8));
        assert_eq!(back.as_slice(), values.as_slice());
    }

    /// The in-memory decoder is the file loader without the file.
    ///
    /// This is what a browser page relies on: it has the bytes of a dropped
    /// file and no path to give them. If the two ever disagreed, a page and the
    /// CLI would correlate different pixels for the same picture.
    #[test]
    fn decoding_from_memory_matches_loading_from_a_file() {
        let dir = TempDir::new();
        for (name, max) in [("mem8.png", 255.0f32), ("mem16.tiff", 65535.0)] {
            let path = dir.join(name);
            let values: Vec<f32> = (0..24 * 12).map(|i| (i % 251) as f32).collect();
            let img = Image2D::from_vec(24, 12, values.clone()).unwrap();
            save_image_2d_scaled(&path, &img, max).unwrap();

            let bytes = std::fs::read(&path).unwrap();
            let from_memory = decode_image_2d(&bytes).unwrap();
            let from_file = load_image_2d(&path).unwrap();
            assert_eq!(from_memory.dims(), from_file.dims(), "{name}");
            assert_eq!(from_memory.as_slice(), from_file.as_slice(), "{name}");
        }
    }

    /// A path is metadata on the file loader; the in-memory decoder has none to
    /// attach, and must not invent one.
    #[test]
    fn the_in_memory_decoder_sets_no_path() {
        let dir = TempDir::new();
        let path = dir.join("nopath.png");
        let img = Image2D::from_vec(8, 8, vec![1.0; 64]).unwrap();
        save_image_2d(&path, &img).unwrap();
        assert!(load_image_2d(&path).unwrap().path().is_some());
        assert!(decode_image_2d(&std::fs::read(&path).unwrap())
            .unwrap()
            .path()
            .is_none());
    }

    #[test]
    fn garbage_is_an_error_rather_than_a_panic() {
        let err = decode_image_2d(b"not an image at all").unwrap_err();
        assert!(
            matches!(err, CorrError::Image(_)),
            "expected an Image error, got {err:?}"
        );
    }

    #[test]
    fn a_16_bit_tiff_keeps_its_full_range() {
        let dir = TempDir::new();
        let path = dir.join("gray16.tiff");
        // Values above 255 would be destroyed by an 8-bit round trip.
        let values: Vec<f32> = (0..16 * 8).map(|i| ((i * 517) % 65536) as f32).collect();

        let raw: Vec<u16> = values.iter().map(|&v| v as u16).collect();
        let mut bytes = Vec::with_capacity(raw.len() * 2);
        for v in raw {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        image::save_buffer(&path, &bytes, 16, 8, image::ExtendedColorType::L16).unwrap();

        let back = load_image_2d(&path).unwrap();
        assert_eq!(back.as_slice(), values.as_slice());

        // And the 8-bit route really would have lost the information.
        let squashed = load_image_2d_8bit(&path).unwrap();
        let (_, hi) = squashed.min_max();
        assert!(hi <= 255.0);
    }

    #[test]
    fn load_image_2d_scaled_maps_the_declared_range() {
        let dir = TempDir::new();
        let path = dir.join("gray16b.tiff");
        let raw: Vec<u16> = vec![0, 65535, 32768, 65535];
        let mut bytes = Vec::new();
        for v in raw {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        image::save_buffer(&path, &bytes, 4, 1, image::ExtendedColorType::L16).unwrap();

        let native = load_image_2d(&path).unwrap();
        assert_eq!(native.as_slice()[1], 65535.0);

        let scaled = load_image_2d_scaled(&path, 255.0).unwrap();
        assert!((scaled.as_slice()[1] - 255.0).abs() < 1e-3);
        assert_eq!(scaled.as_slice()[0], 0.0);
    }

    #[test]
    fn the_nominal_max_follows_the_format_not_the_frame() {
        // An 8-bit frame that happens to be nearly black is still an 8-bit
        // frame: its ceiling is 255, not its own maximum. Getting this wrong is
        // what makes a viewer stretch every frame to full contrast and hide a
        // sequence that is drifting darker.
        let dark = Image2D::from_vec(2, 1, vec![3.0, 17.0]).unwrap();
        assert_eq!(nominal_max_value(&dark), 255.0);

        // Same for 16-bit: above 255 but below 65535 still means 16-bit.
        let dim16 = Image2D::from_vec(2, 1, vec![0.0, 40_000.0]).unwrap();
        assert_eq!(nominal_max_value(&dim16), 65535.0);

        // Beyond 16-bit -- a source with values above 65535 -- the observed
        // maximum is all there is to go on.
        let wide = Image2D::from_vec(2, 1, vec![0.0, 1.0e6]).unwrap();
        assert_eq!(nominal_max_value(&wide), 1.0e6);

        // A normalised float source (values in 0..1) lands in the 8-bit branch,
        // which is what `load_image_2d_scaled(.., 255.0)` needs: multiplying by
        // 255 is exactly the mapping such a source wants.
        let unit = Image2D::from_vec(2, 1, vec![0.0, 1.0]).unwrap();
        assert_eq!(nominal_max_value(&unit), 255.0);

        // All-zero is still an 8-bit image; the caller has to cope with a
        // ceiling it cannot divide by, which `load_image_2d_scaled` does by
        // skipping the scale rather than dividing by zero.
        let zero = Image2D::new(2, 1);
        assert_eq!(nominal_max_value(&zero), 255.0);
    }

    #[test]
    fn a_bad_target_max_is_rejected() {
        let dir = TempDir::new();
        let path = dir.join("x.png");
        let img = Image2D::new(2, 2);
        save_image_2d(&path, &img).unwrap();
        for bad in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            assert!(load_image_2d_scaled(&path, bad).is_err(), "{bad}");
            assert!(save_image_2d_scaled(&path, &img, bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn quantise_clamps_and_maps_nan_to_zero() {
        assert_eq!(quantise(-5.0), 0);
        assert_eq!(quantise(0.0), 0);
        assert_eq!(quantise(0.4), 0);
        assert_eq!(quantise(0.5), 1);
        assert_eq!(quantise(254.6), 255);
        assert_eq!(quantise(1e30), 255);
        assert_eq!(quantise(f32::NAN), 0);
    }

    #[test]
    fn a_sequence_loads_in_order_and_in_parallel() {
        let dir = TempDir::new();
        for i in 0..6 {
            let values = vec![i as f32 * 10.0; 4];
            let img = Image2D::from_vec(2, 2, values).unwrap();
            save_image_2d_scaled(dir.join(&format!("slice_{i:04}.tif")), &img, 255.0).unwrap();
        }
        let seq = load_image_sequence_from_dir(dir.path(), "tif").unwrap();
        assert_eq!(seq.len(), 6);
        for (i, img) in seq.iter().enumerate() {
            // Values above 255 were clipped by the 8-bit write, so only the
            // first few are distinguishable -- check the ordering property
            // using the ones that survive.
            let expect = (i as f32 * 10.0).min(255.0);
            assert_eq!(img.as_slice()[0], expect, "slice {i}");
        }
    }

    #[test]
    fn an_uppercase_extension_matches() {
        let dir = TempDir::new();
        let img = Image2D::from_vec(2, 2, vec![1.0; 4]).unwrap();
        save_image_2d_scaled(dir.join("a.TIF"), &img, 255.0).unwrap();
        assert_eq!(
            load_image_sequence_from_dir(dir.path(), ".tif")
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            load_image_sequence_from_dir(dir.path(), "TIF")
                .unwrap()
                .len(),
            1
        );
    }

    #[test]
    fn an_empty_directory_is_an_error() {
        let dir = TempDir::new();
        let err = load_image_sequence_from_dir(dir.path(), "tif")
            .unwrap_err()
            .to_string();
        assert!(err.contains("no `tif` files"), "{err}");
    }

    #[test]
    fn a_missing_file_is_an_error() {
        let err = load_image_2d("definitely-not-here-12345.png")
            .unwrap_err()
            .to_string();
        assert!(err.contains("cannot load"), "{err}");
    }

    #[test]
    fn volume_bin_round_trips() {
        let dir = TempDir::new();
        let path = dir.join("vol.bin");
        let (dx, dy, dz) = (5usize, 4, 3);
        let values: Vec<f32> = (0..dx * dy * dz).map(|i| i as f32 * 0.5).collect();
        let vol = Image3D::from_vec(dx, dy, dz, values.clone()).unwrap();
        save_volume_bin(&path, &vol).unwrap();

        let back = load_volume_bin(&path).unwrap();
        assert_eq!(back.dims(), (dx, dy, dz));
        assert_eq!(back.as_slice(), values.as_slice());

        // 12-byte header plus four bytes per voxel.
        let bytes = std::fs::metadata(&path).unwrap().len() as usize;
        assert_eq!(bytes, 12 + dx * dy * dz * 4);
    }

    #[test]
    fn volume_bin_rejects_a_bad_header() {
        let dir = TempDir::new();
        let path = dir.join("bad.bin");

        std::fs::write(&path, [0u8; 4]).unwrap();
        assert!(load_volume_bin(&path)
            .unwrap_err()
            .to_string()
            .contains("too short"));

        let mut bytes = Vec::new();
        for v in [0i32, 4, 4] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(&path, &bytes).unwrap();
        assert!(load_volume_bin(&path)
            .unwrap_err()
            .to_string()
            .contains("non-positive"));

        let mut bytes = Vec::new();
        for v in [4i32, 4, 4] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(&path, &bytes).unwrap();
        assert!(load_volume_bin(&path)
            .unwrap_err()
            .to_string()
            .contains("needs"));
    }

    #[test]
    fn load_volume_dispatches_on_extension() {
        let dir = TempDir::new();
        let vol = Image3D::from_vec(2, 2, 2, vec![1.0; 8]).unwrap();
        save_volume_bin(dir.join("v.bin"), &vol).unwrap();
        assert_eq!(load_volume(dir.join("v.bin")).unwrap().dims(), (2, 2, 2));

        let err = load_volume(dir.join("v.raw")).unwrap_err().to_string();
        assert!(err.contains("cannot tell a volume format"), "{err}");
    }

    #[test]
    fn a_directory_of_slices_stacks_into_a_volume() {
        let dir = TempDir::new();
        for z in 0..4usize {
            let values: Vec<f32> = (0..3 * 2).map(|i| (z * 10 + i) as f32).collect();
            let img = Image2D::from_vec(3, 2, values).unwrap();
            save_image_2d_scaled(dir.join(&format!("s{z}.tif")), &img, 255.0).unwrap();
        }
        let vol = load_volume_from_dir(dir.path(), "tif").unwrap();
        assert_eq!(vol.dims(), (3, 2, 4));
        // Slice 1 starts at 10.
        assert_eq!(vol.at(1, 0, 0), 10.0);
        assert_eq!(vol.at(1, 1, 2), 15.0);
    }

    #[test]
    fn volume_from_slices_rejects_a_ragged_stack() {
        let a = Image2D::new(4, 4);
        let b = Image2D::new(4, 5);
        let err = volume_from_slices(&[a, b]).unwrap_err().to_string();
        assert!(err.contains("slice 1 is 4 x 5"), "{err}");
        assert!(volume_from_slices(&[]).is_err());
    }

    #[test]
    fn resolve_range_handles_the_awkward_cases() {
        // Full spans everything, including the zero background.
        let f = vec![0.0, 0.0, -2.0, 3.0];
        assert_eq!(resolve_range(&f, MapRange::Full), (-2.0, 3.0));

        // NonZero ignores the zeros and pins the floor at zero, because the
        // field goes negative.
        assert_eq!(resolve_range(&f, MapRange::NonZero), (-2.0, 3.0));

        // With only positive values, the zero background becomes the floor.
        let g = vec![0.0, 0.0, 5.0, 9.0];
        assert_eq!(resolve_range(&g, MapRange::NonZero), (0.0, 9.0));
        assert_eq!(resolve_range(&g, MapRange::Full), (0.0, 9.0));

        // Fixed is honoured verbatim.
        assert_eq!(resolve_range(&g, MapRange::Fixed(1.0, 2.0)), (1.0, 2.0));

        // Degenerate inputs still give a usable ramp.
        assert_eq!(resolve_range(&[7.0, 7.0], MapRange::Full), (0.0, 1.0));
        assert_eq!(resolve_range(&[], MapRange::Full), (0.0, 1.0));
        assert_eq!(resolve_range(&[f32::NAN], MapRange::Full), (0.0, 1.0));
        assert_eq!(resolve_range(&[0.0; 4], MapRange::NonZero), (0.0, 1.0));
        // An inverted explicit range is corrected rather than dividing by a
        // negative number.
        assert_eq!(resolve_range(&g, MapRange::Fixed(5.0, 1.0)), (0.0, 1.0));
    }

    #[test]
    fn color_maps_are_clamped_and_endpoint_exact() {
        for cm in ColorMap::ALL {
            assert_eq!(cm.sample(-1.0), cm.sample(0.0), "{cm:?}");
            assert_eq!(cm.sample(2.0), cm.sample(1.0), "{cm:?}");
            assert_eq!(cm.sample(f32::NAN), cm.sample(0.0), "{cm:?}");
        }
        assert_eq!(ColorMap::Gray.sample(0.0), [0, 0, 0]);
        assert_eq!(ColorMap::Gray.sample(1.0), [255, 255, 255]);
        assert_eq!(ColorMap::Gray.sample(0.5), [128, 128, 128]);
        assert_eq!(ColorMap::Viridis.sample(0.0), VIRIDIS[0]);
        assert_eq!(ColorMap::Viridis.sample(1.0), VIRIDIS[4]);
        assert_eq!(ColorMap::Jet.sample(0.0), JET[0]);
        assert_eq!(ColorMap::Jet.sample(1.0), JET[5]);
        assert_eq!(ColorMap::Turbo.sample(0.0), TURBO[0]);
        assert_eq!(ColorMap::Turbo.sample(1.0), TURBO[8]);
        assert_eq!(ColorMap::Inferno.sample(0.0), INFERNO[0]);
        assert_eq!(ColorMap::Inferno.sample(1.0), INFERNO[8]);
        assert_eq!(ColorMap::Rainbow.sample(0.0), RAINBOW[0]);
        assert_eq!(ColorMap::Rainbow.sample(1.0), RAINBOW[6]);
    }

    /// The six ramps have to be six *different* ramps.
    ///
    /// A copy-paste that gave two variants the same control points would pass
    /// every endpoint and clamping test above -- both would be individually
    /// correct, and the dropdown would offer a duplicate. Compare each pair
    /// across the whole ramp, not at the endpoints, which the ramps share by
    /// design in some cases (`Jet` and `Turbo` both start near-black).
    #[test]
    fn the_ramps_are_all_different() {
        let samples = |cm: ColorMap| -> Vec<[u8; 3]> {
            (0..=20).map(|i| cm.sample(i as f32 / 20.0)).collect()
        };
        for (i, a) in ColorMap::ALL.iter().enumerate() {
            for b in &ColorMap::ALL[i + 1..] {
                assert_ne!(
                    samples(*a),
                    samples(*b),
                    "{a:?} and {b:?} are the same ramp"
                );
            }
        }
    }

    /// A ramp whose luminance falls is not printable in grey, so the two that
    /// are documented as monotone must actually be. This is the assertion that
    /// catches a mistyped control point, which is otherwise invisible: the ramp
    /// still looks like a plausible ramp.
    #[test]
    fn the_monotone_ramps_are_monotone() {
        let lum = |c: [u8; 3]| 0.2126 * c[0] as f32 + 0.7152 * c[1] as f32 + 0.0722 * c[2] as f32;
        for cm in [ColorMap::Viridis, ColorMap::Inferno] {
            let mut prev = lum(cm.sample(0.0));
            for i in 1..=100 {
                let cur = lum(cm.sample(i as f32 / 100.0));
                assert!(
                    cur >= prev - 0.51,
                    "{cm:?} luminance dropped at t = {}",
                    i as f32 / 100.0
                );
                prev = cur;
            }
        }
    }

    /// And the rainbows must *not* be, so that the doc comments saying so are
    /// not a claim the code quietly contradicts.
    #[test]
    fn the_rainbows_are_not_monotone() {
        let lum = |c: [u8; 3]| 0.2126 * c[0] as f32 + 0.7152 * c[1] as f32 + 0.0722 * c[2] as f32;
        for cm in [ColorMap::Jet, ColorMap::Turbo, ColorMap::Rainbow] {
            let peak = (0..=100)
                .map(|i| lum(cm.sample(i as f32 / 100.0)))
                .fold(f32::MIN, f32::max);
            let end = lum(cm.sample(1.0));
            assert!(
                end < peak - 20.0,
                "{cm:?} looks monotone (peak {peak:.1}, end {end:.1}), so the \
                 documentation calling it a rainbow is wrong"
            );
        }
    }

    /// `ALL` is what the dropdowns are built from, so its length is the number
    /// of ramps the backend has -- and the specification asks for six.
    #[test]
    fn all_lists_every_ramp() {
        assert_eq!(ColorMap::ALL.len(), 6);
        assert_eq!(ColorMap::ALL[0], ColorMap::Gray, "the list starts at 灰度");
        assert_eq!(
            ColorMap::ALL[5],
            ColorMap::Rainbow,
            "the list ends at Rainbow"
        );
    }

    /// Viridis is chosen for figures that may be printed in grey, so its
    /// luminance has to rise all the way along the ramp.
    #[test]
    fn viridis_luminance_is_monotone() {
        let lum = |c: [u8; 3]| 0.2126 * c[0] as f32 + 0.7152 * c[1] as f32 + 0.0722 * c[2] as f32;
        let mut prev = lum(ColorMap::Viridis.sample(0.0));
        for i in 1..=100 {
            let cur = lum(ColorMap::Viridis.sample(i as f32 / 100.0));
            assert!(
                cur >= prev - 0.51,
                "luminance dropped at t = {}",
                i as f32 / 100.0
            );
            prev = cur;
        }
    }

    #[test]
    fn colorize_map_produces_three_bytes_per_cell() {
        let f = vec![0.0, 1.0, 2.0, 3.0];
        let rgb = colorize_map(&f, MapRange::Full, ColorMap::Gray);
        assert_eq!(rgb.len(), 12);
        assert_eq!(&rgb[0..3], &[0, 0, 0]);
        assert_eq!(&rgb[9..12], &[255, 255, 255]);
    }

    #[test]
    fn colorize_map_puts_nan_at_the_bottom() {
        let rgb = colorize_map(&[f32::NAN, 1.0], MapRange::Full, ColorMap::Gray);
        assert_eq!(&rgb[0..3], &[0, 0, 0]);
    }

    #[test]
    fn a_map_renders_to_a_readable_png() {
        let dir = TempDir::new();
        let path = dir.join("map.png");
        let field = gradient(32, 24, 10.0);
        save_map_as_image(&path, &field, 32, 24, MapRange::Full).unwrap();

        // And the file really is a PNG of the right size that decodes back.
        let decoded = image::open(&path).unwrap();
        assert_eq!(decoded.dimensions(), (32, 24));
    }

    #[test]
    fn rendering_checks_the_field_length() {
        let dir = TempDir::new();
        let path = dir.join("bad.png");
        let err = save_map_as_image(&path, &[1.0; 5], 2, 2, MapRange::Full)
            .unwrap_err()
            .to_string();
        assert!(err.contains("4 are needed"), "{err}");
        assert!(save_map_as_image(&path, &[], 0, 4, MapRange::Full).is_err());
    }

    #[test]
    fn a_rendered_map_shows_the_range_it_was_given() {
        let dir = TempDir::new();
        let path = dir.join("ramp.png");
        // Four cells spanning 0..3; with NonZero the zero stays at the floor.
        let field = vec![0.0, 1.0, 2.0, 3.0];
        save_map_as_image_with(&path, &field, 4, 1, MapRange::NonZero, ColorMap::Gray).unwrap();
        let decoded = image::open(&path).unwrap().to_luma8();
        let px = |x: u32| decoded.get_pixel(x, 0)[0];
        assert_eq!(px(0), 0);
        assert!(
            px(1) < px(2) && px(2) < px(3),
            "{:?}",
            (px(1), px(2), px(3))
        );
        assert_eq!(px(3), 255);
    }
}
