//! A bounded queue of frames between a source and its consumer.

use std::collections::VecDeque;
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

use crate::frame::Frame;

/// What to do when the ring is full and another frame arrives.
///
/// There is no policy that is right for every application, which is why this is
/// a choice rather than a constant.  The default for a live view and the
/// default for a triggered measurement are opposites, and picking one silently
/// would make the other wrong in a way that only shows up as missing data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DropPolicy {
    /// Discard the oldest queued frame and keep the arriving one.
    ///
    /// The right default for live inspection.  The newest frame is the one the
    /// operator is looking at; a queue of stale frames adds latency and nothing
    /// else, and latency in a live view is the one thing that cannot be
    /// retrofitted.
    DropOldest,
    /// Discard the arriving frame and keep the queue as it is.
    ///
    /// For a triggered measurement, where every frame is one part and dropping
    /// one loses a measurement.  Losing the *newest* is still losing data, but
    /// it is the kind that leaves the earlier results consistent.
    DropNewest,
    /// Block the producer until there is room.
    ///
    /// Only safe for a source that can absorb the stall -- a file replay, or a
    /// synthetic source.  A camera that blocks on a full ring misses hardware
    /// triggers, and a missed trigger is invisible until the parts come back
    /// uninspected.
    Block,
}

/// What became of a frame handed to the ring.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pushed {
    /// There was room.
    Queued,
    /// The ring was full, and the oldest frame was discarded to make room.
    ReplacedOldest,
    /// The ring was full, and the arriving frame was discarded.
    DroppedArriving,
}

/// Counters for a ring.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RingStats {
    /// Frames accepted.
    pub queued: u64,
    /// Frames discarded to make room for a newer one.
    pub replaced_oldest: u64,
    /// Frames discarded on arrival.
    pub dropped_arriving: u64,
    /// Frames waiting now.
    pub depth: usize,
    /// Frames the ring can hold.
    pub capacity: usize,
}

struct RingInner {
    queue: VecDeque<Frame>,
    closed: bool,
    queued: u64,
    replaced_oldest: u64,
    dropped_arriving: u64,
}

/// A bounded queue of frames.
///
/// # Why a mutex rather than a lock-free queue
///
/// A single producer and a single consumer at a few hundred hertz is not a
/// contention problem: an uncontended mutex is a compare-and-swap and a branch,
/// which at 200 Hz is lost in the noise next to a 5 MP memcpy.  What the mutex
/// buys is the `Block` policy and a consumer that can *wait* for a frame instead
/// of spinning, and those are worth more than a lock-free queue would save.
/// If a profile ever says otherwise, the interface is small enough to replace.
pub struct RingBuffer {
    inner: Mutex<RingInner>,
    ready: Condvar,
    room: Condvar,
    capacity: usize,
    policy: DropPolicy,
}

impl RingBuffer {
    /// A ring holding at most `capacity` frames.
    ///
    /// # Panics
    ///
    /// If `capacity` is zero.
    pub fn new(capacity: usize, policy: DropPolicy) -> Self {
        assert!(
            capacity > 0,
            "a ring of depth zero can never deliver a frame"
        );
        Self {
            inner: Mutex::new(RingInner {
                queue: VecDeque::with_capacity(capacity),
                closed: false,
                queued: 0,
                replaced_oldest: 0,
                dropped_arriving: 0,
            }),
            ready: Condvar::new(),
            room: Condvar::new(),
            capacity,
            policy,
        }
    }

    /// The policy this ring was built with.
    pub fn policy(&self) -> DropPolicy {
        self.policy
    }

    /// How many frames the ring holds.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Hand a frame to the consumer, applying the drop policy if it is full.
    pub fn push(&self, frame: Frame) -> Pushed {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if guard.closed {
            return Pushed::DroppedArriving;
        }
        if guard.queue.len() < self.capacity {
            guard.queue.push_back(frame);
            guard.queued += 1;
            drop(guard);
            self.ready.notify_one();
            return Pushed::Queued;
        }

        match self.policy {
            DropPolicy::DropOldest => {
                guard.queue.pop_front();
                guard.queue.push_back(frame);
                guard.queued += 1;
                guard.replaced_oldest += 1;
                drop(guard);
                self.ready.notify_one();
                Pushed::ReplacedOldest
            }
            DropPolicy::DropNewest => {
                guard.dropped_arriving += 1;
                Pushed::DroppedArriving
            }
            DropPolicy::Block => {
                while guard.queue.len() >= self.capacity && !guard.closed {
                    guard = self.room.wait(guard).unwrap_or_else(|e| e.into_inner());
                }
                if guard.closed {
                    guard.dropped_arriving += 1;
                    return Pushed::DroppedArriving;
                }
                guard.queue.push_back(frame);
                guard.queued += 1;
                drop(guard);
                self.ready.notify_one();
                Pushed::Queued
            }
        }
    }

    /// Take the oldest frame, if there is one.
    pub fn pop(&self) -> Option<Frame> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let frame = guard.queue.pop_front();
        if frame.is_some() {
            drop(guard);
            self.room.notify_one();
        }
        frame
    }

    /// Wait for a frame, up to `timeout`.
    ///
    /// Returns `None` on timeout and on a closed ring, which the caller
    /// distinguishes with [`RingBuffer::is_closed`]: a timeout means "nothing
    /// arrived", a close means "stop".
    pub fn pop_wait(&self, timeout: Duration) -> Option<Frame> {
        let deadline = Instant::now() + timeout;
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(frame) = guard.queue.pop_front() {
                drop(guard);
                self.room.notify_one();
                return Some(frame);
            }
            if guard.closed {
                return None;
            }
            let now = Instant::now();
            if now >= deadline {
                return None;
            }
            let (next, _) = self
                .ready
                .wait_timeout(guard, deadline - now)
                .unwrap_or_else(|e| e.into_inner());
            guard = next;
        }
    }

    /// Discard everything queued and return the newest frame.
    ///
    /// What a live view wants: if four frames arrived while the display was
    /// busy, the three it missed are history.  Rendering them in order would
    /// only put the view further behind.
    pub fn pop_latest(&self) -> Option<Frame> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let latest = guard.queue.pop_back();
        if latest.is_some() {
            let skipped = guard.queue.len() as u64;
            guard.replaced_oldest += skipped;
            guard.queue.clear();
            drop(guard);
            self.room.notify_all();
        }
        latest
    }

    /// Refuse further frames and wake anyone waiting.
    pub fn close(&self) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.closed = true;
        drop(guard);
        self.ready.notify_all();
        self.room.notify_all();
    }

    /// Whether the ring has been closed.
    pub fn is_closed(&self) -> bool {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).closed
    }

    /// Frames waiting now.
    pub fn len(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .queue
            .len()
    }

    /// Whether nothing is waiting.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Current counters.
    pub fn stats(&self) -> RingStats {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        RingStats {
            queued: guard.queued,
            replaced_oldest: guard.replaced_oldest,
            dropped_arriving: guard.dropped_arriving,
            depth: guard.queue.len(),
            capacity: self.capacity,
        }
    }
}

impl std::fmt::Debug for RingBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Written by hand rather than derived: a derived one would print every
        // queued frame, which for a live view is a megabyte of debug output per
        // line.  The depth and the policy are what a reader wants.
        let s = self.stats();
        f.debug_struct("RingBuffer")
            .field("capacity", &s.capacity)
            .field("depth", &s.depth)
            .field("policy", &self.policy)
            .field("queued", &s.queued)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::{FrameMeta, PixelFormat};

    fn frame(index: u64) -> Frame {
        let pool = crate::pool::BufferPool::new(4, 1);
        let meta = FrameMeta {
            index,
            width: 2,
            height: 2,
            stride: 2,
            format: PixelFormat::Mono8,
            device_ns: None,
            host: Instant::now(),
            device_dropped: 0,
        };
        pool.acquire(meta).unwrap()
    }

    #[test]
    fn drop_oldest_keeps_the_newest_frames() {
        let ring = RingBuffer::new(2, DropPolicy::DropOldest);
        assert_eq!(ring.push(frame(0)), Pushed::Queued);
        assert_eq!(ring.push(frame(1)), Pushed::Queued);
        assert_eq!(ring.push(frame(2)), Pushed::ReplacedOldest);

        let kept: Vec<u64> = std::iter::from_fn(|| ring.pop())
            .map(|f| f.meta.index)
            .collect();
        assert_eq!(kept, vec![1, 2], "frame 0 should have been the one dropped");
        assert_eq!(ring.stats().replaced_oldest, 1);
    }

    #[test]
    fn drop_newest_keeps_the_oldest_frames() {
        let ring = RingBuffer::new(2, DropPolicy::DropNewest);
        ring.push(frame(0));
        ring.push(frame(1));
        assert_eq!(ring.push(frame(2)), Pushed::DroppedArriving);

        let kept: Vec<u64> = std::iter::from_fn(|| ring.pop())
            .map(|f| f.meta.index)
            .collect();
        assert_eq!(kept, vec![0, 1]);
        assert_eq!(ring.stats().dropped_arriving, 1);
    }

    #[test]
    fn blocking_waits_for_room_rather_than_dropping() {
        use std::sync::Arc;
        let ring = Arc::new(RingBuffer::new(1, DropPolicy::Block));
        ring.push(frame(0));

        let producer = {
            let ring = Arc::clone(&ring);
            std::thread::spawn(move || ring.push(frame(1)))
        };

        std::thread::sleep(Duration::from_millis(50));
        assert!(!producer.is_finished(), "the producer should be blocked");

        assert_eq!(ring.pop().unwrap().meta.index, 0);
        assert_eq!(producer.join().unwrap(), Pushed::Queued);
        assert_eq!(ring.pop().unwrap().meta.index, 1);
    }

    #[test]
    fn pop_latest_skips_the_backlog() {
        let ring = RingBuffer::new(4, DropPolicy::DropOldest);
        for i in 0..4 {
            ring.push(frame(i));
        }
        assert_eq!(ring.pop_latest().unwrap().meta.index, 3);
        assert!(ring.is_empty(), "the backlog should be gone, not queued");
    }

    #[test]
    fn closing_wakes_a_waiting_consumer() {
        use std::sync::Arc;
        let ring = Arc::new(RingBuffer::new(1, DropPolicy::DropOldest));
        let consumer = {
            let ring = Arc::clone(&ring);
            std::thread::spawn(move || ring.pop_wait(Duration::from_secs(30)))
        };
        std::thread::sleep(Duration::from_millis(50));
        ring.close();
        assert!(
            consumer.join().unwrap().is_none(),
            "a close should end the wait, not time it out"
        );
        assert!(ring.is_closed());
    }

    #[test]
    fn closing_wakes_a_blocked_producer() {
        // Why this matters enough to have its own test: a source's `stop` joins
        // its delivery thread, and under `Block` that thread can be parked
        // inside `push` waiting for room.  If a close did not release it, then
        // stopping such a source would wait forever on a consumer that is never
        // going to run again -- so the close has to come *first*, and this is
        // the test that makes that ordering safe rather than merely plausible.
        use std::sync::Arc;
        let ring = Arc::new(RingBuffer::new(1, DropPolicy::Block));
        ring.push(frame(0));

        // Reported over a channel rather than by joining: a regression here
        // should *fail* this test, and a bare `join` would hang the suite
        // instead.
        let (tx, rx) = std::sync::mpsc::channel();
        let producer = {
            let ring = Arc::clone(&ring);
            std::thread::spawn(move || {
                let _ = tx.send(ring.push(frame(1)));
            })
        };

        std::thread::sleep(Duration::from_millis(50));
        assert!(!producer.is_finished(), "the producer should be blocked");

        ring.close();
        let pushed = rx
            .recv_timeout(Duration::from_secs(5))
            .expect("a close should release a blocked producer, not strand it");
        assert_eq!(pushed, Pushed::DroppedArriving);
        assert_eq!(ring.stats().dropped_arriving, 1);
    }
}
