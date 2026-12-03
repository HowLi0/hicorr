//! Generate a synthetic speckle image pair (or volume pair) with a known shift.
//!
//! Useful for trying the library and the CLI without a camera, and for checking
//! that a build actually recovers a displacement you chose yourself.
//!
//! ```text
//! # two 200x200 images, the target shifted by (3.4, -2.6) px
//! cargo run -p hicorr --example synthetic_pair -- pair /tmp/p 200 3.4 -2.6
//!
//! # two 48^3 volumes of slices, shifted by (1, -1, 1) voxels
//! cargo run -p hicorr --example synthetic_pair -- volume /tmp/v 48 1 -1 1
//! ```
//!
//! Then, for the 2D pair:
//!
//! ```text
//! hicorr dic2d --reference /tmp/p_ref.png --target /tmp/p_tar.png \
//!              --auto-grid 8 --subset 20 --map u -o /tmp/out
//! ```
//!
//! The target is synthesised by cubic B-spline interpolation of the reference,
//! so the ground truth is exact to well below the accuracy being demonstrated.
//! Edges are clamped, so keep the points of interest away from the border --
//! `--auto-grid` does that for you.

use std::path::PathBuf;
use std::process::ExitCode;

use hicorr::hicorr_core::error::Result;
use hicorr::hicorr_core::image::Image2D;
use hicorr::hicorr_io::image::save_image_2d;
use hicorr_dic::testutil::{speckle_3d, speckle_seeded, translate_subpixel, translate_subpixel_3d};

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("synthetic_pair: {e}");
            eprintln!("{USAGE}");
            ExitCode::FAILURE
        }
    }
}

const USAGE: &str = "\
usage:
  synthetic_pair pair   <PREFIX> <SIZE> <U> <V>
  synthetic_pair volume <PREFIX> <SIZE> <U> <V> <W>

writes <PREFIX>_ref.* and <PREFIX>_tar.* (a directory of PNG slices for volume)";

fn run() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut it = args.iter().map(String::as_str);
    match it.next() {
        Some("pair") => {
            let prefix = PathBuf::from(it.next().ok_or_else(usage)?);
            let size: usize = parse(it.next().ok_or_else(usage)?)?;
            let u: f32 = parse(it.next().ok_or_else(usage)?)?;
            let v: f32 = parse(it.next().ok_or_else(usage)?)?;
            pair(&prefix, size, u, v)
        }
        Some("volume") => {
            let prefix = PathBuf::from(it.next().ok_or_else(usage)?);
            let size: usize = parse(it.next().ok_or_else(usage)?)?;
            let u: f32 = parse(it.next().ok_or_else(usage)?)?;
            let v: f32 = parse(it.next().ok_or_else(usage)?)?;
            let w: f32 = parse(it.next().ok_or_else(usage)?)?;
            volume(&prefix, size, u, v, w)
        }
        _ => Err(usage()),
    }
}

fn usage() -> hicorr::hicorr_core::error::CorrError {
    hicorr::hicorr_core::error::CorrError::Other("bad arguments".into())
}

fn parse<T: std::str::FromStr>(s: &str) -> Result<T> {
    s.parse()
        .map_err(|_| hicorr::hicorr_core::error::CorrError::Other(format!("`{s}` is not a number")))
}

/// `PREFIX_ref.png` / `PREFIX_tar.png`.
fn pair(prefix: &std::path::Path, size: usize, u: f32, v: f32) -> Result<()> {
    let reference = speckle_seeded(size, size, 1);
    let target = translate_subpixel(&reference, u, v)?;

    let ref_path = with_suffix(prefix, "_ref.png");
    let tar_path = with_suffix(prefix, "_tar.png");
    save_image_2d(&ref_path, &reference)?;
    save_image_2d(&tar_path, &target)?;

    println!("{}: {}x{} speckle", ref_path.display(), size, size);
    println!(
        "{}: the same image shifted by ({u}, {v}) px",
        tar_path.display()
    );
    Ok(())
}

/// `PREFIX_ref/NNN.png` and `PREFIX_tar/NNN.png`.
fn volume(prefix: &std::path::Path, size: usize, u: f32, v: f32, w: f32) -> Result<()> {
    let reference = speckle_3d(size, size, size);
    let target = translate_subpixel_3d(&reference, u, v, w)?;

    let ref_dir = with_suffix(prefix, "_ref");
    let tar_dir = with_suffix(prefix, "_tar");
    std::fs::create_dir_all(&ref_dir)
        .map_err(|e| hicorr::hicorr_core::error::CorrError::Other(e.to_string()))?;
    std::fs::create_dir_all(&tar_dir)
        .map_err(|e| hicorr::hicorr_core::error::CorrError::Other(e.to_string()))?;

    for z in 0..size {
        let name = format!("{z:03}.png");
        let slice = Image2D::from_vec(size, size, reference.slice(z).to_vec())?;
        save_image_2d(ref_dir.join(&name), &slice)?;
        let slice = Image2D::from_vec(size, size, target.slice(z).to_vec())?;
        save_image_2d(tar_dir.join(&name), &slice)?;
    }

    println!("{}: {size}^3 speckle, {size} slices", ref_dir.display());
    println!(
        "{}: the same volume shifted by ({u}, {v}, {w}) voxels",
        tar_dir.display()
    );
    Ok(())
}

/// `prefix` + `suffix`, keeping the directory the user gave.
fn with_suffix(prefix: &std::path::Path, suffix: &str) -> PathBuf {
    let mut s = prefix.as_os_str().to_os_string();
    s.push(suffix);
    PathBuf::from(s)
}
