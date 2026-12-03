//! What can go wrong on the way in from a camera.

use thiserror::Error;

/// The crate's result type.
pub type Result<T> = std::result::Result<T, Error>;

/// An acquisition failure.
///
/// Every variant is something a user of the desktop application has to be told
/// about, in words they can act on.  "Capture failed" is not one of them: the
/// difference between a pool that is exhausted, a producer that is missing and
/// a camera that has been unplugged is the difference between three different
/// phone calls.
#[derive(Debug, Error)]
pub enum Error {
    /// Every buffer the pool owns is checked out.
    ///
    /// This is the back-pressure signal, and it is deliberately an error rather
    /// than a reason to allocate: see [`BufferPool::acquire`](crate::BufferPool::acquire).
    #[error(
        "all {capacity} frame buffers are in flight; the consumer is not keeping up \
         with the source"
    )]
    PoolExhausted {
        /// How many buffers the pool owns.
        capacity: usize,
    },

    /// The ring buffer has been closed, so no more frames will be accepted.
    #[error("the frame ring is closed")]
    Closed,

    /// [`FrameSource::start`](crate::FrameSource::start) on a source that is
    /// already delivering.
    #[error("the source is already running")]
    AlreadyRunning,

    /// A control call on a source that has not been started.
    #[error("the source is not running")]
    NotRunning,

    /// The back end exists but this build, or this machine, cannot provide it.
    #[error("unsupported: {0}")]
    Unsupported(String),

    /// A frame's geometry does not fit the buffer it was handed.
    #[error("the frame needs {want} bytes but the buffer holds {got}")]
    ShortFrame {
        /// Bytes the declared geometry needs.
        want: usize,
        /// Bytes actually available.
        got: usize,
    },

    /// The device, its driver, or its SDK reported a failure.
    #[error("device: {0}")]
    Device(String),
}
