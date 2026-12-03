//! What the window is currently looking at.
//!
//! This module holds the sequence, not the pixels: a frame is decoded on demand
//! and its PNG bytes handed to the web view, which keeps its own copy for as
//! long as it is on screen. Holding a decoded 2448x2048 frame here would be
//! 20 MB of `f32` per frame that the renderer cannot use anyway, and a sequence
//! of 500 of them would be the whole of the machine's memory.
//!
//! The decoders are `hicorr-io`'s, not this crate's. That is deliberate: the
//! value the viewport shows and the value the correlator reads then come from
//! the same function, so "the picture looked fine" is evidence about the input
//! the algorithm actually saw.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::Serialize;

use hicorr_core::image::Image2D;
use hicorr_io::image::{load_image_2d, load_image_2d_8bit, probe_size, slice_paths};

/// One row of the project tree's 图像序列 node.
#[derive(Debug, Clone, Serialize)]
pub struct FrameEntry {
    /// The file name alone, which is what the tree shows.
    pub name: String,
    /// The absolute path, which is what `frame_png` is later given.
    pub path: String,
    pub bytes: u64,
}

/// Everything the front end needs to draw the tree and the viewport header.
#[derive(Debug, Clone, Serialize)]
pub struct SequenceInfo {
    pub dir: String,
    pub frames: Vec<FrameEntry>,
    pub width: usize,
    pub height: usize,
}

/// A frame, encoded for the web view.
///
/// PNG rather than a raw buffer because the browser's decoder is the fastest
/// one available and it already handles the colour management. Base64 rather
/// than a `blob:` URL because a blob has to be revoked on a schedule the front
/// end does not control, and a leaked blob keeps the whole frame alive.
#[derive(Debug, Clone, Serialize)]
pub struct FrameImage {
    pub data: String,
    pub width: usize,
    pub height: usize,
}

/// One camera's sequence.
#[derive(Debug)]
struct View {
    dir: PathBuf,
    frames: Vec<PathBuf>,
    size: (usize, usize),
}

impl View {
    /// Read a directory as one camera's sequence.
    fn load(dir: &Path) -> Result<View, String> {
        // `slice_paths` with an empty extension asks the decoder rather than the
        // file name, so a stray README or a leftover .csv in the folder is
        // skipped instead of aborting the load.
        let paths = slice_paths(dir, "").map_err(|e| e.to_string())?;
        if paths.is_empty() {
            return Err(format!("{} 里没有能解码的图像", dir.display()));
        }
        let (width, height) = probe_size(&paths[0]).map_err(|e| e.to_string())?;

        // Absolute, because the directory is used as a base for other paths --
        // the export dialogs' suggested file name is `dir/name.csv`, and a
        // relative path there lands the native save dialog in Documents.
        // `std::path::absolute` rather than `canonicalize`: it keeps the
        // spelling the user typed and does not produce a `\\?\` prefix.
        Ok(View {
            dir: std::path::absolute(dir).unwrap_or_else(|_| dir.to_path_buf()),
            frames: paths,
            size: (width, height),
        })
    }

    /// One camera's frames, taken from a list rather than a directory.
    ///
    /// The `_0` / `_1` layout keeps both cameras in one folder, so the two views
    /// share a directory and differ only in which files they hold. Building them
    /// from a list is what lets that layout open like any other pair -- and it
    /// has to open like one, because the viewports and the tree are how a user
    /// checks that the calibration images are the ones they meant.
    fn from_frames(dir: &Path, frames: Vec<PathBuf>) -> Result<View, String> {
        if frames.is_empty() {
            return Err(format!("{} 里没有成对的图像", dir.display()));
        }
        let (width, height) = probe_size(&frames[0]).map_err(|e| e.to_string())?;
        Ok(View {
            dir: std::path::absolute(dir).unwrap_or_else(|_| dir.to_path_buf()),
            frames,
            size: (width, height),
        })
    }

    fn info(&self) -> SequenceInfo {
        SequenceInfo {
            dir: self.dir.display().to_string(),
            frames: self
                .frames
                .iter()
                .map(|p| FrameEntry {
                    name: p
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_default(),
                    path: p.display().to_string(),
                    bytes: std::fs::metadata(p).map(|m| m.len()).unwrap_or(0),
                })
                .collect(),
            width: self.size.0,
            height: self.size.1,
        }
    }
}

/// What the window is looking at: one sequence per camera, in camera order.
///
/// A 2D project has exactly one view. Everything that does not name a view --
/// `info`, `load_frame`, `frame_png` -- means view 0, which is what every caller
/// written before stereo existed means by "the sequence". That is what keeps the
/// generalisation from being a rewrite: the single-camera path keeps its
/// signatures and its behaviour, and stereo adds a second view rather than a
/// second session.
#[derive(Debug, Default)]
pub struct Session {
    views: Vec<View>,
}

impl Session {
    /// Adopt `dir` as the image sequence, replacing whatever was loaded.
    ///
    /// An empty directory or one with no decodable image is an error rather
    /// than an empty sequence: a project tree that says "0 frames" without
    /// saying why is the kind of silence this codebase avoids elsewhere.
    pub fn open(&mut self, dir: &Path) -> Result<SequenceInfo, String> {
        self.views = vec![View::load(dir)?];
        Ok(self.info())
    }

    /// Adopt two synchronised sequences, one per camera.
    ///
    /// The frame counts must match. A stereo pair whose two sides disagree is a
    /// data error, not something to trim: frame 7 on the left would be paired
    /// with whatever the right happened to have there, and the 3D coordinates
    /// that came out would be wrong in a way nothing downstream could detect.
    pub fn open_pair(&mut self, first: &Path, second: &Path) -> Result<Vec<SequenceInfo>, String> {
        let a = View::load(first)?;
        let b = View::load(second)?;
        if a.frames.len() != b.frames.len() {
            return Err(format!(
                "两台的帧数不一样：{} 有 {} 帧，{} 有 {} 帧",
                first.display(),
                a.frames.len(),
                second.display(),
                b.frames.len()
            ));
        }
        self.views = vec![a, b];
        Ok(self.infos())
    }

    /// Adopt a folder that holds both cameras as `_0` / `_1` of each stem.
    ///
    /// The layout a calibration folder uses, and the one `open_pair` cannot
    /// express: both cameras' files live in the same directory. The two views
    /// share it and differ only in their frame lists.
    pub fn open_pairs(&mut self, dir: &Path) -> Result<Vec<SequenceInfo>, String> {
        let pairs = crate::calib::pairs_in(dir)?;
        let left: Vec<PathBuf> = pairs.iter().map(|p| p.first.clone()).collect();
        let right: Vec<PathBuf> = pairs.iter().map(|p| p.second.clone()).collect();
        self.views = vec![
            View::from_frames(dir, left)?,
            View::from_frames(dir, right)?,
        ];
        Ok(self.infos())
    }

    /// One camera's frames, in sequence order.
    ///
    /// The list the correlator must pair by index. For a two-directory session
    /// it is the directory's contents; for a `_0` / `_1` session it is the
    /// subset of one directory that belongs to that camera.
    pub fn view_frames(&self, view: usize) -> Option<&[PathBuf]> {
        self.views.get(view).map(|v| v.frames.as_slice())
    }

    /// How many cameras the session holds.
    pub fn view_count(&self) -> usize {
        self.views.len()
    }

    /// Every view's info, in camera order.
    pub fn infos(&self) -> Vec<SequenceInfo> {
        self.views.iter().map(|v| v.info()).collect()
    }

    /// View 0's info, which is what the tree and the header show.
    pub fn info(&self) -> SequenceInfo {
        match self.views.first() {
            Some(view) => view.info(),
            None => SequenceInfo {
                dir: String::new(),
                frames: Vec::new(),
                width: 0,
                height: 0,
            },
        }
    }

    /// One view's info, or `None` when there is no such camera.
    pub fn view_info(&self, view: usize) -> Option<SequenceInfo> {
        self.views.get(view).map(|v| v.info())
    }

    pub fn is_empty(&self) -> bool {
        self.views
            .first()
            .map(|v| v.frames.is_empty())
            .unwrap_or(true)
    }

    /// Decode a frame at full precision, for the correlator.
    ///
    /// Deliberately *not* the 8-bit path `frame_png` uses: a 12-bit source
    /// scaled to 0..=255 for display loses four bits of the only signal the
    /// correlation has. Two decoders for two purposes, and the display one is
    /// never allowed to become the input to a measurement.
    pub fn load_frame(&self, index: usize) -> Result<Arc<Image2D>, String> {
        self.load_view(0, index)
    }

    /// Decode one camera's frame at full precision.
    pub fn load_view(&self, view: usize, index: usize) -> Result<Arc<Image2D>, String> {
        let camera = self
            .views
            .get(view)
            .ok_or_else(|| format!("没有第 {view} 台相机"))?;
        let path = camera.frames.get(index).ok_or_else(|| {
            format!(
                "frame {index} is outside the sequence ({} frames)",
                camera.frames.len()
            )
        })?;
        let image = load_image_2d(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(Arc::new(image))
    }

    /// Decode frame `index` and encode it as a PNG.
    ///
    /// `index` is into the sequence, not a frame number read from a file name.
    /// The two differ as soon as a sequence is imported with a step, and the
    /// tree shows the former.
    pub fn frame_png(&self, index: usize) -> Result<FrameImage, String> {
        self.view_png(0, index)
    }

    /// Decode one camera's frame and encode it as a PNG.
    pub fn view_png(&self, view: usize, index: usize) -> Result<FrameImage, String> {
        let camera = self
            .views
            .get(view)
            .ok_or_else(|| format!("没有第 {view} 台相机"))?;
        let path = camera.frames.get(index).ok_or_else(|| {
            format!(
                "frame {index} is outside the sequence ({} frames)",
                camera.frames.len()
            )
        })?;

        // `_8bit` maps a 16-bit source's declared range onto 0..=255 rather than
        // clipping it to white, which is what a plain cast would do.
        let img = load_image_2d_8bit(path).map_err(|e| e.to_string())?;
        let bytes = encode_png(&img)?;
        Ok(FrameImage {
            data: base64::Engine::encode(&base64::engine::general_purpose::STANDARD, &bytes),
            width: img.width(),
            height: img.height(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A directory of `n` tiny PNGs, so a sequence can be opened without a
    /// fixture.
    fn frames(name: &str, n: usize) -> PathBuf {
        // The name seeds the pattern, so two directories are different pictures.
        // Without that, "the two cameras are different" would be untestable.
        let seed = name.bytes().map(|b| b as usize).sum::<usize>();
        let dir =
            std::env::temp_dir().join(format!("hicorr-app-session-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("a temp directory");
        for i in 0..n {
            let path = dir.join(format!("frame_{i:06}.png"));
            let grey: Vec<u8> = (0..16 * 16).map(|k| ((k + i + seed) % 255) as u8).collect();
            image::save_buffer(&path, &grey, 16, 16, image::ExtendedColorType::L8).expect("a PNG");
        }
        dir
    }

    /// A directory of `n` pairs, named the `_0` / `_1` way.
    fn pair_frames(name: &str, n: usize) -> PathBuf {
        let dir = std::env::temp_dir()
            .join(format!("hicorr-app-pairs-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("a temp directory");
        for i in 0..n {
            for view in 0..2u32 {
                let path = dir.join(format!("pair_{i:04}_{view}.png"));
                let grey: Vec<u8> = (0..16 * 16)
                    .map(|k| ((k + i + view as usize * 40) % 255) as u8)
                    .collect();
                image::save_buffer(&path, &grey, 16, 16, image::ExtendedColorType::L8)
                    .expect("a PNG");
            }
        }
        dir
    }

    /// The `_0` / `_1` layout: one directory, two frame lists.
    ///
    /// This is the layout the DIC Challenge stereo sample uses, and the one
    /// where [`Session::view_dir`] returns the *same path* for both cameras. A
    /// run that pairs by directory therefore correlates the left camera against
    /// itself: zero disparity, every triangulation refused, and a report of
    /// "0 点" with no error anywhere. Measured on
    /// `data/StereoSample5 - Experimental Tension` before this was fixed:
    /// 184 161 POIs, 23 s a frame, 0 reconstructed.
    ///
    /// So the two frame lists have to be different, disjoint, and the ones the
    /// correlator pairs by index.
    #[test]
    fn one_folder_of_pairs_is_two_views_of_different_files() {
        let dir = pair_frames("pair", 3);
        let mut session = Session::default();
        let infos = session.open_pairs(&dir).expect("opens");

        assert_eq!(session.view_count(), 2);
        assert_eq!(infos[0].frames.len(), 3);
        assert_eq!(infos[1].frames.len(), 3);

        let left = session.view_frames(0).expect("left").to_vec();
        let right = session.view_frames(1).expect("right").to_vec();
        assert_eq!(left.len(), right.len());
        for (a, b) in left.iter().zip(&right) {
            assert_ne!(a, b, "the two views name the same file");
            assert!(a.to_string_lossy().ends_with("_0.png"), "{}", a.display());
            assert!(b.to_string_lossy().ends_with("_1.png"), "{}", b.display());
        }
        // Same directory, different lists -- which is the whole point.
        assert_eq!(session.views[0].dir, session.views[1].dir);

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A single-camera sequence keeps behaving exactly as before.
    #[test]
    fn one_directory_is_one_view() {
        let dir = frames("single", 3);
        let mut session = Session::default();
        let info = session.open(&dir).expect("opens");

        assert_eq!(info.frames.len(), 3);
        assert_eq!(session.view_count(), 1);
        assert!(!session.is_empty());
        // The view-less methods mean view 0, which is the only camera there is.
        assert!(session.load_frame(2).is_ok());
        assert!(
            session.load_view(1, 0).is_err(),
            "there is no second camera"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Two directories become two views of the same frames.
    #[test]
    fn a_pair_is_two_views_of_one_frame_list() {
        let left = frames("left", 4);
        let right = frames("right", 4);
        let mut session = Session::default();
        let infos = session.open_pair(&left, &right).expect("opens");

        assert_eq!(infos.len(), 2);
        assert_eq!(session.view_count(), 2);
        assert_eq!(infos[0].frames.len(), infos[1].frames.len());
        assert_eq!(session.info().frames.len(), 4, "view 0 is still the tree");
        // Both cameras decode, and they are different pixels.
        let a = session.load_view(0, 1).expect("left");
        let b = session.load_view(1, 1).expect("right");
        assert_eq!(a.dims(), b.dims());
        assert_ne!(a.as_slice(), b.as_slice());

        let _ = std::fs::remove_dir_all(&left);
        let _ = std::fs::remove_dir_all(&right);
    }

    /// A pair whose sides disagree on length is refused, not trimmed.
    ///
    /// Frame 7 on the left would otherwise be paired with whatever the right
    /// happened to have there, and the 3D coordinates that came out would be
    /// wrong in a way nothing downstream could detect.
    #[test]
    fn a_pair_with_different_frame_counts_is_refused() {
        let left = frames("short-left", 3);
        let right = frames("short-right", 2);
        let mut session = Session::default();
        let error = session.open_pair(&left, &right).expect_err("must refuse");
        assert!(error.contains('3') && error.contains('2'), "got: {error}");
        assert!(session.is_empty(), "a refused pair must not half-load");

        let _ = std::fs::remove_dir_all(&left);
        let _ = std::fs::remove_dir_all(&right);
    }

    /// An empty directory is an error with a reason, not a zero-frame sequence.
    #[test]
    fn an_empty_directory_is_refused() {
        let dir =
            std::env::temp_dir().join(format!("hicorr-app-session-{}-empty", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("a temp directory");

        let mut session = Session::default();
        let error = session.open(&dir).expect_err("must refuse");
        // The wording comes from `slice_paths`; what matters is that an empty
        // folder is a refusal and not a zero-frame sequence.
        assert!(
            error.to_lowercase().contains("no decodable") || error.contains("没有能解码"),
            "got: {error}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// Encode an 8-bit-range image as a grayscale PNG.
fn encode_png(img: &hicorr_core::image::Image2D) -> Result<Vec<u8>, String> {
    use image::ImageEncoder;

    let (width, height) = (img.width() as u32, img.height() as u32);
    // The values are already in 0..=255 -- `load_image_2d_8bit` guarantees it --
    // so the clamp only has to absorb float rounding, not stretch anything.
    let mut grey = Vec::with_capacity((width * height) as usize);
    grey.extend(
        img.as_slice()
            .iter()
            .map(|&v| v.clamp(0.0, 255.0).round() as u8),
    );

    let mut out = Vec::new();
    image::codecs::png::PngEncoder::new(&mut out)
        .write_image(&grey, width, height, image::ExtendedColorType::L8)
        .map_err(|e| e.to_string())?;
    Ok(out)
}
