//! A pool of frame buffers that never grows.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use crate::error::{Error, Result};
use crate::frame::{Frame, FrameMeta};

/// Diagnostics for a pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolStats {
    /// Buffers the pool owns.
    pub capacity: usize,
    /// Buffers currently checked out.
    pub in_flight: usize,
    /// Buffers sitting on the free list.
    pub free: usize,
    /// How many times a source asked for a buffer and there was none.
    ///
    /// This is the number that says "the consumer is too slow", and it is
    /// cumulative rather than instantaneous on purpose: a live view that drops
    /// one frame a minute looks fine and is not.
    pub exhausted: u64,
}

/// A fixed set of frame buffers, recycled rather than reallocated.
///
/// # Why a pool at all
///
/// A camera delivering 200 frames a second at 5 MP hands the allocator a
/// gigabyte a second.  The allocator's *fast* path is a lock and a pointer
/// bump; its slow path is a page fault, and a page fault on the thread that is
/// supposed to finish a DMA transfer and go straight back to waiting for the
/// next trigger is how a capture pipeline acquires a stutter nobody can
/// explain.  Allocating every buffer up front removes the question.
///
/// # Why it refuses to grow
///
/// [`acquire`](BufferPool::acquire) returns [`Error::PoolExhausted`] when every
/// buffer is in flight.  Growing instead would be the wrong kindness twice
/// over: it hides the fact that the consumer cannot keep up, and it moves the
/// failure from "this source drops a frame, and counts it" to "the process runs
/// out of memory a few minutes into the shift".
#[derive(Clone)]
pub struct BufferPool {
    inner: Arc<PoolInner>,
}

pub(crate) struct PoolInner {
    frame_bytes: usize,
    capacity: usize,
    free: Mutex<Vec<Vec<u8>>>,
    in_flight: AtomicUsize,
    exhausted: AtomicU64,
}

impl BufferPool {
    /// Build a pool of `capacity` buffers, each `frame_bytes` long.
    ///
    /// `capacity` should be at least the ring buffer's depth plus however many
    /// frames can be in flight past it -- one on the GPU, one on the display --
    /// or the pool becomes the thing that drops frames.
    ///
    /// # Panics
    ///
    /// If either argument is zero.
    pub fn new(frame_bytes: usize, capacity: usize) -> Self {
        assert!(frame_bytes > 0, "a zero-byte frame is not a frame");
        assert!(
            capacity > 0,
            "a pool with no buffers can never deliver a frame"
        );
        let mut free = Vec::with_capacity(capacity);
        for _ in 0..capacity {
            free.push(vec![0u8; frame_bytes]);
        }
        Self {
            inner: Arc::new(PoolInner {
                frame_bytes,
                capacity,
                free: Mutex::new(free),
                in_flight: AtomicUsize::new(0),
                exhausted: AtomicU64::new(0),
            }),
        }
    }

    /// Build a pool sized for a frame of the given geometry.
    pub fn for_geometry(width: u32, height: u32, stride: usize, capacity: usize) -> Self {
        Self::new(stride.max(width as usize) * height as usize, capacity)
    }

    /// Bytes in one buffer.
    pub fn frame_bytes(&self) -> usize {
        self.inner.frame_bytes
    }

    /// Buffers the pool owns.
    pub fn capacity(&self) -> usize {
        self.inner.capacity
    }

    /// Take a buffer for a source to write into.
    ///
    /// The buffer is *not* zeroed.  Zeroing a 5 MP frame 200 times a second
    /// would be a gigabyte a second of writes that the source is about to
    /// overwrite anyway.  The cost is that a source which forgets to fill part
    /// of a frame shows the previous frame there instead of black, which is a
    /// debugging annoyance rather than a correctness problem -- and the
    /// alternative is a guaranteed performance problem.
    pub fn acquire(&self, meta: FrameMeta) -> Result<Frame> {
        let mut free = self.inner.free.lock().unwrap_or_else(|e| e.into_inner());
        let Some(buf) = free.pop() else {
            self.inner.exhausted.fetch_add(1, Ordering::Relaxed);
            return Err(Error::PoolExhausted {
                capacity: self.inner.capacity,
            });
        };
        drop(free);
        debug_assert_eq!(
            buf.len(),
            self.inner.frame_bytes,
            "a buffer of the wrong size reached the free list"
        );
        self.inner.in_flight.fetch_add(1, Ordering::Relaxed);
        Ok(Frame::from_buffer(buf, Arc::clone(&self.inner), meta))
    }

    /// Current counters.
    pub fn stats(&self) -> PoolStats {
        let free = self.inner.free.lock().unwrap_or_else(|e| e.into_inner());
        PoolStats {
            capacity: self.inner.capacity,
            in_flight: self.inner.in_flight.load(Ordering::Relaxed),
            free: free.len(),
            exhausted: self.inner.exhausted.load(Ordering::Relaxed),
        }
    }
}

impl std::fmt::Debug for BufferPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = self.stats();
        f.debug_struct("BufferPool")
            .field("frame_bytes", &self.inner.frame_bytes)
            .field("capacity", &s.capacity)
            .field("in_flight", &s.in_flight)
            .field("free", &s.free)
            .finish()
    }
}

impl PoolInner {
    /// Put a buffer back.
    ///
    /// Called from `Drop`, so it must not panic: a panic here would abort the
    /// process while a thread is unwinding.  A buffer of the wrong length is
    /// simply dropped -- it belongs to a geometry the pool no longer serves,
    /// which happens when a source is reconfigured and is not an error.
    pub(crate) fn recycle(&self, buf: Vec<u8>) {
        self.in_flight.fetch_sub(1, Ordering::Relaxed);
        if buf.len() != self.frame_bytes {
            return;
        }
        let mut free = self.free.lock().unwrap_or_else(|e| e.into_inner());
        if free.len() < self.capacity {
            free.push(buf);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::PixelFormat;

    fn meta(index: u64) -> FrameMeta {
        FrameMeta {
            index,
            width: 8,
            height: 4,
            stride: 8,
            format: PixelFormat::Mono8,
            device_ns: None,
            host: std::time::Instant::now(),
            device_dropped: 0,
        }
    }

    #[test]
    fn a_buffer_returns_to_the_pool_when_the_last_clone_drops() {
        let pool = BufferPool::new(32, 2);
        assert_eq!(pool.stats().free, 2);

        let frame = pool.acquire(meta(0)).unwrap();
        assert_eq!(pool.stats().in_flight, 1);
        assert_eq!(pool.stats().free, 1);

        let second = frame.clone();
        assert_eq!(frame.refs(), 2);
        drop(frame);
        assert_eq!(
            pool.stats().in_flight,
            1,
            "a live clone must keep the buffer checked out"
        );

        drop(second);
        assert_eq!(pool.stats().in_flight, 0);
        assert_eq!(pool.stats().free, 2, "the buffer should be reusable");
    }

    #[test]
    fn the_pool_reports_exhaustion_instead_of_growing() {
        let pool = BufferPool::new(32, 2);
        let a = pool.acquire(meta(0)).unwrap();
        let b = pool.acquire(meta(1)).unwrap();

        match pool.acquire(meta(2)) {
            Err(Error::PoolExhausted { capacity }) => assert_eq!(capacity, 2),
            other => panic!("expected exhaustion, got {other:?}"),
        }
        assert_eq!(pool.stats().exhausted, 1);

        drop(a);
        drop(b);
        let c = pool.acquire(meta(3)).unwrap();
        assert_eq!(c.meta.index, 3);
    }

    #[test]
    fn a_writable_frame_is_writable_only_while_it_is_alone() {
        let pool = BufferPool::new(16, 1);
        let mut frame = pool.acquire(meta(0)).unwrap();
        frame.bytes_mut().expect("a lone frame must be writable")[0] = 7;
        assert_eq!(frame.bytes()[0], 7);

        let shared = frame.clone();
        assert!(
            frame.bytes_mut().is_none(),
            "a frame with another reference must not hand out &mut"
        );
        assert_eq!(shared.bytes()[0], 7, "the clone sees the same pixels");
    }

    #[test]
    fn the_buffer_size_follows_the_stride_not_the_width() {
        let pool = BufferPool::for_geometry(100, 10, 128, 1);
        assert_eq!(
            pool.frame_bytes(),
            1280,
            "padding counts towards the buffer"
        );
        let meta = FrameMeta {
            index: 0,
            width: 100,
            height: 10,
            stride: 128,
            format: PixelFormat::Mono8,
            device_ns: None,
            host: std::time::Instant::now(),
            device_dropped: 0,
        };
        let frame = pool.acquire(meta).unwrap();
        assert_eq!(frame.len(), 1280);
        assert_eq!(
            frame.row(0).len(),
            100,
            "but a row is only the pixels, not the padding"
        );
    }
}
