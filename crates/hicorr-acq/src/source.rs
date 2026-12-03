//! What a frame source is, from the outside.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use crate::error::Result;
use crate::frame::{Frame, PixelFormat};

/// What a source can say about itself before it starts.
#[derive(Debug, Clone, PartialEq)]
pub struct SourceInfo {
    /// A name for a menu: the model, or the file.
    pub name: String,
    /// Who made it, when that is knowable.
    pub vendor: Option<String>,
    /// A serial number, which is how a camera is told apart from its twin on
    /// the same machine.  Two identical cameras are otherwise indistinguishable
    /// in a device list.
    pub serial: Option<String>,
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// How the pixels are laid out.
    pub format: PixelFormat,
    /// What the device is configured to deliver, in frames per second.
    ///
    /// Advisory: a real camera under external trigger delivers at whatever rate
    /// the line runs, and this number is then a ceiling rather than a schedule.
    pub nominal_fps: f64,
}

/// Counters a source keeps about its own delivery.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SourceStats {
    /// Frames handed to the sink.
    pub delivered: u64,
    /// Frames the source itself discarded, usually for want of a free buffer.
    pub dropped: u64,
    /// Frames that arrived but were incomplete -- a partial DMA, a truncated
    /// file, a timeout on the last packet.
    pub incomplete: u64,
    /// Failures reported by the device or its SDK.
    pub errors: u64,
}

/// Shared counters, so a source's delivery thread and the UI can both see them
/// without a lock on the hot path.
#[derive(Debug, Default)]
pub struct Counters {
    delivered: AtomicU64,
    dropped: AtomicU64,
    incomplete: AtomicU64,
    errors: AtomicU64,
}

impl Counters {
    /// A fresh set, all zero.
    pub fn new() -> Self {
        Self::default()
    }

    /// Record a frame handed to a sink.
    pub fn delivered(&self) {
        self.delivered.fetch_add(1, Ordering::Relaxed);
    }

    /// Record a frame the source discarded itself.
    pub fn dropped(&self) {
        self.dropped.fetch_add(1, Ordering::Relaxed);
    }

    /// Record a frame that arrived incomplete.
    pub fn incomplete(&self) {
        self.incomplete.fetch_add(1, Ordering::Relaxed);
    }

    /// Record a device or SDK failure.
    pub fn error(&self) {
        self.errors.fetch_add(1, Ordering::Relaxed);
    }

    /// Read all four at once.
    ///
    /// The four loads are not atomic with respect to each other, so a reader can
    /// in principle see a frame counted as delivered before the drop it caused.
    /// That is the right trade for counters that only ever appear in a
    /// diagnostic readout.
    pub fn snapshot(&self) -> SourceStats {
        SourceStats {
            delivered: self.delivered.load(Ordering::Relaxed),
            dropped: self.dropped.load(Ordering::Relaxed),
            incomplete: self.incomplete.load(Ordering::Relaxed),
            errors: self.errors.load(Ordering::Relaxed),
        }
    }
}

/// What a sink wants the source to do next.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Flow {
    /// Deliver the next frame.
    Continue,
    /// Stop delivering.
    ///
    /// The sink's polite way to end a run: a source that is asked to stop this
    /// way can finish its bookkeeping and let the SDK release the buffer
    /// properly, which matters for a camera whose driver dislikes an abrupt
    /// teardown.
    Stop,
}

/// The consumer end of a source.
pub trait FrameSink: Send + Sync {
    /// Take a frame.
    ///
    /// Called on the source's own thread, so it must not block for long: a
    /// camera's callback thread that is held up stops delivering, and a GenTL
    /// producer will start dropping buffers on the driver side where nothing in
    /// this process can see it.  Pushing onto a ring buffer and returning is
    /// the intended shape.
    fn on_frame(&self, frame: Frame) -> Flow;
}

/// A source of frames.
///
/// # Why `start` takes a sink and returns
///
/// The alternative -- a `next_frame()` the caller polls -- puts the delivery
/// loop in the caller's hands, and the caller's delivery loop is where a
/// capture pipeline loses frames: it is the place where a UI repaint, a disk
/// flush or a `println!` ends up between two frames.  Handing the source a sink
/// keeps the loop on the thread the device calls into, where the only work
/// between two frames is the work the sink does.
///
/// A source therefore owns its thread: a camera SDK callback thread, or one the
/// source spawns.  Implementations must deliver from that thread and nowhere
/// else, so that a sink can assume a single producer.
pub trait FrameSource: Send {
    /// What this source is, for a device menu.
    fn info(&self) -> &SourceInfo;

    /// Begin delivering to `sink`.
    fn start(&mut self, sink: Arc<dyn FrameSink>) -> Result<()>;

    /// Stop delivering and release the device.
    ///
    /// Must be idempotent, and must not deadlock if called from inside
    /// [`FrameSink::on_frame`] on another thread.
    fn stop(&mut self) -> Result<()>;

    /// Counters for this source's delivery so far.
    fn stats(&self) -> SourceStats;

    /// Whether frames are currently being delivered.
    fn is_running(&self) -> bool;
}

/// A source that pushes frames into a ring buffer.
///
/// This is the sink the engine uses, and it is the reason the ring's drop
/// policy matters: the source's thread must never be the one that blocks.
#[derive(Debug)]
pub struct RingSink {
    ring: Arc<crate::ring::RingBuffer>,
}

impl RingSink {
    /// Wrap a ring.
    pub fn new(ring: Arc<crate::ring::RingBuffer>) -> Self {
        Self { ring }
    }

    /// The ring behind this sink.
    pub fn ring(&self) -> &Arc<crate::ring::RingBuffer> {
        &self.ring
    }
}

impl FrameSink for RingSink {
    fn on_frame(&self, frame: Frame) -> Flow {
        use crate::ring::Pushed;
        match self.ring.push(frame) {
            // The frame is in the ring, or it is not and the ring counted why.
            // Either way the source should keep delivering: a full ring is the
            // consumer's problem, and stopping delivery to punish it would turn
            // a dropped frame into a stalled camera.
            Pushed::Queued | Pushed::ReplacedOldest | Pushed::DroppedArriving => Flow::Continue,
        }
    }
}
