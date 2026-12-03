//! Frame acquisition for the hicorr desktop pipeline.
//!
//! # The shape of a capture path
//!
//! ```text
//!   camera / file / synthetic
//!            │  (the source's own thread)
//!            ▼
//!      BufferPool ──► Frame ──► RingBuffer ──► the engine
//!      (no alloc)      (Arc)     (bounded)
//! ```
//!
//! Three pieces, each answering one question:
//!
//! - [`BufferPool`] answers *where do frame bytes live*.  A fixed set of
//!   buffers, allocated once.  A camera at 200 fps and 5 MP would otherwise
//!   hand the allocator a gigabyte a second, and the allocator's slow path is a
//!   page fault on the thread that is meant to be finishing a DMA transfer.
//! - [`Frame`] answers *who owns them now*.  Cheap to clone, so the display,
//!   the GPU upload and the correlator can all hold the same pixels without a
//!   copy; the buffer returns to the pool when the last clone goes.
//! - [`RingBuffer`] answers *what happens when the consumer falls behind*.
//!   Bounded, with an explicit [`DropPolicy`], because the right answer for a
//!   live view (keep the newest) is the wrong answer for a triggered
//!   measurement (keep them all, and report what was lost).
//!
//! # Why this is a separate crate
//!
//! Nothing here knows what correlation is.  That is deliberate on two counts:
//! the capture path stays free of dependencies that could be inlined into a
//! camera callback thread, and a source can be tested, benchmarked and shipped
//! without a correlator, which is what makes it possible to tell a slow camera
//! from a slow algorithm.
//!
//! # Threading contract
//!
//! A [`FrameSource`] delivers frames from exactly one thread -- a camera
//! callback thread, or one it spawns -- and it is the only producer.  A sink's
//! [`on_frame`](FrameSink::on_frame) runs on that thread and must return
//! promptly; pushing onto a ring and returning is the intended shape.  The
//! consumer side ([`RingBuffer::pop`] and friends) is free-threaded but expects
//! a single consumer, which is what lets [`RingBuffer::pop_latest`] skip a
//! backlog without racing another reader.

#![deny(missing_docs)]

mod error;
mod frame;
mod pool;
mod ring;
mod source;
mod synthetic;

pub mod gentl;

pub use error::{Error, Result};
pub use frame::{Frame, FrameMeta, PixelFormat};
pub use pool::{BufferPool, PoolStats};
pub use ring::{DropPolicy, Pushed, RingBuffer, RingStats};
pub use source::{Counters, Flow, FrameSink, FrameSource, RingSink, SourceInfo, SourceStats};
pub use synthetic::{Pattern, SyntheticSource};

/// Everything you normally want in scope.
pub mod prelude {
    pub use crate::frame::{Frame, FrameMeta, PixelFormat};
    pub use crate::pool::BufferPool;
    pub use crate::ring::{DropPolicy, RingBuffer};
    pub use crate::source::{Flow, FrameSink, FrameSource, RingSink, SourceInfo, SourceStats};
    pub use crate::synthetic::SyntheticSource;
}
