//! Build script.
//!
//! Besides Tauri's own setup, this embeds a fingerprint of the `ui/` tree as an
//! environment variable. That is not decoration:
//!
//! Tauri embeds the frontend at **compile time** (`tauri.conf.json`'s
//! `frontendDist`). Cargo has no idea that `app.js` is an input to the crate, so
//! editing the interface and running `cargo build` recompiles nothing and leaves
//! the old assets in the binary. The window then shows yesterday's interface
//! while the source says otherwise -- which is exactly the kind of silent
//! mismatch that costs an afternoon of chasing phantom bugs in code that is not
//! running.
//!
//! Changing the value of a `rustc-env` forces a recompile, so a fingerprint over
//! every file under `ui/` makes the crate depend on them.

use std::fs;
use std::path::{Path, PathBuf};

fn collect(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|e| e.path())).collect();
    paths.sort();
    for path in paths {
        if path.is_dir() {
            collect(&path, out);
        } else {
            out.push(path);
        }
    }
}

fn main() {
    println!("cargo:rerun-if-changed=ui");
    println!("cargo:rerun-if-changed=tauri.conf.json");

    let mut files = Vec::new();
    collect(Path::new("ui"), &mut files);
    // FNV-1a over every byte of every file, in sorted path order. The particular
    // hash does not matter; that it changes when a file does is the whole point.
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for path in &files {
        for byte in path.to_string_lossy().bytes() {
            hash ^= byte as u64;
            hash = hash.wrapping_mul(0x100_0000_01b3);
        }
        if let Ok(bytes) = fs::read(path) {
            for byte in bytes {
                hash ^= byte as u64;
                hash = hash.wrapping_mul(0x100_0000_01b3);
            }
        }
    }
    println!("cargo:rustc-env=HICORR_UI_FINGERPRINT={hash:016x}");

    tauri_build::build()
}
