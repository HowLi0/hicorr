//! The engine's error type.

use thiserror::Error;

/// Everything the engine can fail at.
///
/// # Why this is not just `CorrError`
///
/// The engine has two failure modes the correlation layer does not: it can be
/// *misconfigured* (a reference never set, a policy that selects nothing), and
/// it can fail to *open a device* when one was demanded.  Both are the engine's
/// to report, and a caller that has to distinguish "the maths refused this" from
/// "you asked for a GPU on a machine without one" needs them named separately
/// rather than flattened into one string.
#[derive(Debug, Error)]
pub enum EngineError {
    /// The correlation itself refused or failed.
    ///
    /// Transparent, because the engine adds no meaning to it: a plan the
    /// pipeline will not validate is a plan the engine will not validate
    /// either, and the message should say so once.
    #[error(transparent)]
    Correlation(#[from] hicorr_core::error::CorrError),

    /// The device could not be opened or failed during a run.
    #[cfg(feature = "gpu")]
    #[error("the device failed: {0}")]
    Device(#[from] hicorr_gpu::GpuError),

    /// The engine was asked to do something it cannot.
    #[error("{0}")]
    Configuration(String),
}

/// The engine's result type.
pub type Result<T> = std::result::Result<T, EngineError>;
