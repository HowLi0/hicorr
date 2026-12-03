//! Long-running work, off the thread that draws.
//!
//! # The problem this crate exists to solve
//!
//! Correlating a thousand-frame stereo sequence takes minutes.  Every
//! measurement tool that has ever been written does that work somewhere, and
//! the ones that do it on the UI thread are the ones users describe as "it
//! hangs".  The fix is not a faster loop; it is a boundary: the UI says *what*
//! to run, this crate runs it on its own thread, and the UI is handed progress
//! and a result through a channel.
//!
//! # The three things a job needs
//!
//! | | why |
//! |---|---|
//! | **Progress** | A bar that moves is the difference between "working" and "hung" |
//! | **Cancellation** | A run started with the wrong parameter must be stoppable in a second, not in ten minutes |
//! | **A result channel** | The answer arrives where the caller can reach it, without a lock |
//!
//! # Cancellation is cooperative
//!
//! There is no way to kill a thread safely, so [`Canceller`] is a flag the job
//! *checks* -- [`JobCtx::cancelled`] between points, between frames, between
//! stages.  A job that never checks is not cancellable, and the contract is
//! written on [`Job`] rather than assumed.  The check is an atomic load, so
//! calling it in an inner loop is fine.
//!
//! # Example
//!
//! ```
//! use hicorr_jobs::{Job, JobCtx, JobError, Runner};
//!
//! struct SumTo(u64);
//!
//! impl Job for SumTo {
//!     type Output = u64;
//!
//!     fn name(&self) -> String {
//!         "sum".into()
//!     }
//!
//!     fn run(self: Box<Self>, ctx: &JobCtx) -> Result<u64, JobError> {
//!         let mut total = 0u64;
//!         for i in 0..self.0 {
//!             if ctx.cancelled() {
//!                 return Err(JobError::Cancelled);
//!             }
//!             total += i;
//!             ctx.progress(i as usize, self.0 as usize, format!("adding {i}"));
//!         }
//!         Ok(total)
//!     }
//! }
//!
//! let mut handle = Runner::spawn(SumTo(1_000));
//! // ... the UI loop would poll `handle.poll()` each frame ...
//! while !handle.is_finished() {
//!     handle.poll();
//! }
//! assert_eq!(handle.take_output(), Some(499_500));
//! ```

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod cancel;
mod progress;
mod runner;

pub use cancel::Canceller;
pub use progress::Progress;
pub use runner::{Job, JobCtx, JobError, JobEvent, JobHandle, Outcome, Runner};

/// The usual entry point.
pub mod prelude {
    pub use crate::cancel::Canceller;
    pub use crate::progress::Progress;
    pub use crate::runner::{Job, JobCtx, JobError, JobEvent, JobHandle, Outcome, Runner};
}

/// Crate version, re-exported so a log line can name the build.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
