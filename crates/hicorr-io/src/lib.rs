//! CSV, image and volume I/O for `hicorr`.
//!
//! # What this crate is
//!
//! `hicorr-io` is the file-format edge of the workspace. It turns POI queues,
//! deformation fields and speckle images into bytes and back, and it is the
//! only crate that knows what a `.csv` file looks like.
//!
//! # Two layers, on purpose
//!
//! * [`csv`] is the **mechanism**: delimiters, field splitting, a buffered
//!   writer, a float formatter. It holds no opinion about POIs.
//! * [`IO2D`] and [`IO3D`] are the **policy**: column order, header spelling,
//!   precision and the trailing delimiter. The layout matches the original implementation's so
//!   that a table written by either tool can be read by the other's downstream
//!   scripts; the *writer* is this crate's, and it does not reproduce the
//!   reference's malformed-row behaviour.
//!
//! Keeping them apart means a caller who wants a different column set or
//! format drops to [`csv`] without forking the policy layer, and a caller who
//! wants a table another tool can read gets it without thinking about buffers.
//!
//! # The other half of the edge: surfaces
//!
//! A stereo run produces a *surface*, not a table, and the tools that inspect
//! surfaces read PLY.  [`ply`] is that writer and its reader: it declares the
//! scalar fields it was given (`u`, `v`, `w`, the strain components, the match
//! scores) as extra vertex properties, so an operator can colour the cloud by
//! any of them in CloudCompare or ParaView without writing a conversion script
//! first.
//!
//! # Compatibility with the original implementation
//!
//! The `IO2D`/`IO3D` layout is byte-compatible with `oc_io.cpp`:
//!
//! | Detail | Value |
//! |---|---|
//! | Delimiter | `,` by default (both classes) |
//! | Coordinate lists | `setprecision(4)` |
//! | Tables and maps | `setprecision(8)` |
//! | Row terminator | delimiter *after* the last column, then `\n` |
//! | Map layout (2D) | `height` rows of `width` columns |
//! | Map layout (3D) | `dim_z` slices, each `dim_y` rows of `dim_x`, blank line between slices |
//!
//! Deliberate divergences, all on the error path, are listed on the functions
//! that make them. The short version: the reference prints to `stderr` and
//! keeps going, and on a malformed row reads past the end of a `std::vector`.
//! Everything here returns a [`Result`](hicorr_core::error::Result).
//!
//! # Performance
//!
//! The three costs that matter, and what is done about them:
//!
//! 1. **Syscalls.** Every writer is buffered at 64 KiB and assembles rows in a
//!    reusable byte buffer, so a million-row table costs a handful of `write`
//!    calls rather than a few million.
//! 2. **Allocation.** Row parsing reuses one `Vec<&str>`; nothing is copied out
//!    of the file body until it is parsed into a float. See
//!    [`csv::CsvReader::next_row_into`].
//! 3. **Parallelism.** Loading an image sequence, and formatting a dense
//!    displacement map, are both embarrassingly parallel and use `rayon`. The
//!    map writer formats row bands concurrently into ordered chunks, so the
//!    output is byte-identical to the serial path.
//!
//! # Example
//!
//! ```no_run
//! use hicorr_io::prelude::*;
//!
//! # fn main() -> hicorr_core::error::Result<()> {
//! let mut io = IO2D::new();
//! io.set_size(640, 480);
//!
//! // Read a POI grid, write a dense displacement map next to the table.
//! let pois = io.load_point_2d("poi.csv")?;
//! io.save_point_2d("poi_copy.csv", &pois)?;
//! # Ok(())
//! # }
//! ```

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod csv;
pub mod image;
pub mod io2d;
pub mod io3d;
pub mod ply;
pub mod variable;

pub use crate::csv::{
    CsvReader, CsvWriter, Delimiter, NumberFormat, TableOptions, POINT_PRECISION, TABLE_PRECISION,
};
pub use crate::image::{ColorMap, MapRange};
pub use crate::io2d::{IO2DConfig, IO2D};
pub use crate::io3d::{IO3DConfig, IO3D};
pub use crate::ply::{load_point_cloud, save_point_cloud, PlyFormat, PlyWriter, PointCloud};
pub use crate::variable::{Axis, OutputVariable, TableColumn};

/// Crate version, re-exported so a host can report it.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// The usual entry point: the two IO classes, the output-variable enum and the
/// image loaders.
pub mod prelude {
    pub use crate::csv::{CsvReader, CsvWriter, Delimiter, NumberFormat};
    pub use crate::image::{
        decode_image_2d, load_image_2d, load_image_sequence, load_volume, save_image_2d,
        save_map_as_image, volume_from_slices, ColorMap, MapRange,
    };
    pub use crate::io2d::IO2D;
    pub use crate::io3d::IO3D;
    pub use crate::ply::{load_point_cloud, PlyFormat, PlyWriter, PointCloud};
    pub use crate::variable::OutputVariable;
}
