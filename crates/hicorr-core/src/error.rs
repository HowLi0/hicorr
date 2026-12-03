//! Error type shared by every `hicorr` crate.

use thiserror::Error;

/// Errors that can occur while loading data or running a correlation.
#[derive(Debug, Error)]
pub enum CorrError {
    #[error("image is too small: {width} x {height} (need at least {min})")]
    ImageTooSmall {
        width: usize,
        height: usize,
        min: usize,
    },

    #[error("volume is too small: {dim_x} x {dim_y} x {dim_z} (need at least {min})")]
    VolumeTooSmall {
        dim_x: usize,
        dim_y: usize,
        dim_z: usize,
        min: usize,
    },

    #[error("subset radius must be >= 1, got ({rx}, {ry})")]
    InvalidSubset { rx: i32, ry: i32 },

    #[error("subset radius must be >= 1, got ({rx}, {ry}, {rz})")]
    InvalidSubset3D { rx: i32, ry: i32, rz: i32 },

    #[error("images have different dimensions: ref {ref_dims:?} vs tar {tar_dims:?}")]
    ImageSizeMismatch {
        ref_dims: (usize, usize),
        tar_dims: (usize, usize),
    },

    #[error("algorithm requires {required} but only {available} were provided")]
    NotPrepared {
        required: &'static str,
        available: &'static str,
    },

    #[error("no reference image set")]
    MissingReference,

    #[error("no target image set")]
    MissingTarget,

    #[error("too few points to fit ({found} < {required})")]
    InsufficientPoints { found: usize, required: usize },

    #[error("degenerate configuration: {0}")]
    Degenerate(&'static str),

    #[error("linear system is singular")]
    Singular,

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("image decode error: {0}")]
    Image(String),

    #[error("csv error on line {line}: {message}")]
    Csv { line: usize, message: String },

    /// A structured file was read successfully but does not contain a field the
    /// caller needs.
    ///
    /// # Why this is not just [`CorrError::Other`]
    ///
    /// A file that is *missing* a field and a file that has a *bad* value in it
    /// are different problems with different answers: the first means the wrong
    /// file was opened, the second means this one is corrupt.  A tool that
    /// imports calibrations in bulk wants to tell those apart without reading
    /// the message, and matching the message text is not an interface -- see
    /// [`CorrError::Unavailable`] for the same argument.
    ///
    /// `file` names what was being read rather than a path, so the crate that
    /// owns the format can raise this without knowing where the bytes came
    /// from; a caller that does know the path rewrites it (see
    /// `hicorr_stereo::calib_file::CalibrationDocument::load`).
    #[error("{file} is missing `{field}`")]
    MissingField { file: String, field: &'static str },

    /// A value in a structured file is present but cannot be used.
    ///
    /// The companion to [`CorrError::MissingField`]: the field is there, but it
    /// is not a number, has the wrong number of elements, or is not the kind of
    /// thing it claims to be.
    #[error("{file} is malformed: {message}")]
    Malformed { file: String, message: String },

    /// An accelerator this call asked for is not available, and the same work
    /// can be done another way.
    ///
    /// # Why this is not just [`CorrError::Other`]
    ///
    /// "There is no device here" is the one failure a caller can *act* on: the
    /// answer is to retry on the CPU, or to pick a different backend before the
    /// run starts.  Every other variant is about the problem or the data, and
    /// retrying those somewhere else just fails somewhere else.  Flattening this
    /// one into `Other` leaves a caller that wants to branch with nothing to
    /// match on, and matching the message text is not an interface.
    ///
    /// The payload is the reason as text -- the accelerator crates own the
    /// wording, and this crate has no business knowing what a driver is.
    #[error("{0}")]
    Unavailable(String),

    #[error("{0}")]
    Other(String),
}

impl CorrError {
    /// True when the caller should retry the same work on another backend.
    ///
    /// Only [`CorrError::Unavailable`] is in this class.  A device that fails
    /// *mid-run* is deliberately not: a lost context or a rejected argument
    /// usually means the answer would be wrong, and silently recomputing
    /// elsewhere would hide that.
    pub fn is_unavailable(&self) -> bool {
        matches!(self, CorrError::Unavailable(_))
    }
}

impl From<CorrError> for std::io::Error {
    fn from(e: CorrError) -> Self {
        std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string())
    }
}

/// Convenient result alias.
pub type Result<T> = std::result::Result<T, CorrError>;
