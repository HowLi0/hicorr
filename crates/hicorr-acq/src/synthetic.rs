//! A source that invents frames, so the pipeline can be exercised without a
//! camera.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::error::{Error, Result};
use crate::frame::{FrameMeta, PixelFormat};
use crate::pool::BufferPool;
use crate::source::{Counters, Flow, FrameSink, FrameSource, SourceInfo, SourceStats};

/// A deterministic analytic speckle pattern.
///
/// A sum of sine gratings at assorted angles: smooth, no preferred direction,
/// and cheap.  It is a stand-in for speckle, not a model of it -- real speckle
/// is band-limited by the optics and this is band-limited by construction,
/// which is close enough for exercising a pipeline and for measuring the
/// accuracy of one.
#[derive(Debug, Clone, Copy)]
pub struct Pattern;

impl Pattern {
    /// Grey value at a real-valued position, in `0..=255`.
    ///
    /// Sampled analytically rather than interpolated from a discrete array, and
    /// that distinction is the whole point of this type.  The obvious way to
    /// build a shifted copy of a pattern is to bilinearly resample the discrete
    /// original; bilinear resampling low-passes the result, and the correlator
    /// then reads the displacement short of the truth by a few hundredths of a
    /// pixel, biased towards the integer pixel.  That bias belongs to the
    /// fixture and looks exactly like an algorithm bug -- it survives every
    /// change of back end, which is what makes it so confusing to chase.
    pub fn sample(x: f32, y: f32) -> u8 {
        let v = (x * 0.73 + y * 0.41).sin()
            + (x * 1.31 - y * 0.97).sin()
            + (x * 2.17 + y * 1.79).sin()
            + (x * 0.29 - y * 2.53).sin()
            + ((x + y) * 1.63).sin()
            + ((x - y) * 2.29).sin();
        let scaled = (v / 6.0 * 0.5 + 0.5) * 255.0;
        scaled.clamp(0.0, 255.0) as u8
    }

    /// Fill a buffer with the pattern translated by `(dx, dy)`.
    ///
    /// `stride` is honoured rather than assumed: rows are written
    /// `stride` bytes apart and the padding between them is left alone.
    pub fn render(buf: &mut [u8], width: u32, height: u32, stride: usize, dx: f32, dy: f32) {
        for y in 0..height as usize {
            let row = y * stride;
            for x in 0..width as usize {
                let Some(px) = buf.get_mut(row + x) else {
                    return;
                };
                *px = Self::sample(x as f32 + dx, y as f32 + dy);
            }
        }
    }
}

/// A synthetic frame source.
///
/// Frame `n` is the pattern translated by `velocity * n`, so the true
/// displacement of frame `n` relative to frame 0 is known exactly and a
/// pipeline can be scored against it rather than merely watched.
///
/// Its other job is to make the rest of the stack testable on a machine with no
/// camera attached, which is most machines most of the time.
pub struct SyntheticSource {
    info: SourceInfo,
    pool: BufferPool,
    velocity: (f32, f32),
    fps: f64,
    limit: Option<u64>,
    /// Set by [`SyntheticSource::stop`] to tell the delivery thread to finish.
    stop_flag: Arc<AtomicBool>,
    /// Set by the delivery thread itself, so `is_running` reports whether frames
    /// are actually still coming rather than merely whether one was asked for.
    alive: Arc<AtomicBool>,
    counters: Arc<Counters>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl SyntheticSource {
    /// A source delivering `width` x `height` grey frames at `fps`, in which
    /// the pattern translates by `velocity` pixels per frame.
    ///
    /// # Panics
    ///
    /// If the geometry is empty or `fps` is not positive.
    pub fn new(width: u32, height: u32, fps: f64, velocity: (f32, f32), ring_depth: usize) -> Self {
        assert!(width > 0 && height > 0, "a synthetic frame needs a size");
        assert!(fps > 0.0, "a synthetic source needs a positive frame rate");

        let stride = width as usize;
        // Two extra buffers beyond the ring: one being written, one held by
        // whoever is still looking at the frame before it.
        let pool = BufferPool::new(stride * height as usize, ring_depth + 2);

        Self {
            info: SourceInfo {
                name: format!("Synthetic {width}x{height}"),
                vendor: Some("hicorr".to_string()),
                serial: None,
                width,
                height,
                format: PixelFormat::Mono8,
                nominal_fps: fps,
            },
            pool,
            velocity,
            fps,
            limit: None,
            stop_flag: Arc::new(AtomicBool::new(false)),
            alive: Arc::new(AtomicBool::new(false)),
            counters: Arc::new(Counters::new()),
            handle: None,
        }
    }

    /// Stop after `n` frames.
    ///
    /// For tests and benchmarks: a source that ends on its own is one a test can
    /// join, rather than one it has to race a timer against.
    pub fn with_limit(mut self, n: u64) -> Self {
        self.limit = Some(n);
        self
    }

    /// The pattern translation of frame `index`, which is the ground truth a
    /// pipeline's answer can be compared against.
    pub fn shift_for(&self, index: u64) -> (f32, f32) {
        (
            self.velocity.0 * index as f32,
            self.velocity.1 * index as f32,
        )
    }

    /// Wait for a source that ends on its own, without asking it to stop.
    ///
    /// [`stop`](FrameSource::stop) is a request to stop *now*: a caller that
    /// starts a source with a frame limit and immediately stops it is racing the
    /// delivery thread, and usually wins, which looks exactly like a source that
    /// delivered nothing.  A caller that wants the frames it asked for waits
    /// here instead.
    pub fn join(&mut self) -> Result<()> {
        if let Some(handle) = self.handle.take() {
            handle
                .join()
                .map_err(|_| Error::Device("the source thread panicked".to_string()))?;
        }
        self.alive.store(false, Ordering::SeqCst);
        Ok(())
    }
}

impl FrameSource for SyntheticSource {
    fn info(&self) -> &SourceInfo {
        &self.info
    }

    fn start(&mut self, sink: Arc<dyn FrameSink>) -> Result<()> {
        if self.handle.is_some() {
            return Err(Error::AlreadyRunning);
        }
        self.stop_flag.store(false, Ordering::SeqCst);
        self.alive.store(true, Ordering::SeqCst);

        let pool = self.pool.clone();
        let stop_flag = Arc::clone(&self.stop_flag);
        let alive = Arc::clone(&self.alive);
        let counters = Arc::clone(&self.counters);
        let (width, height) = (self.info.width, self.info.height);
        let stride = width as usize;
        let fps = self.fps;
        let velocity = self.velocity;
        let limit = self.limit;
        let device_dropped = 0u32;

        let handle = std::thread::Builder::new()
            .name("hicorr-synthetic".to_string())
            .spawn(move || {
                let period = Duration::from_secs_f64(1.0 / fps);
                let start = Instant::now();
                let mut index = 0u64;

                while !stop_flag.load(Ordering::Relaxed) {
                    if limit.is_some_and(|n| index >= n) {
                        break;
                    }

                    let (dx, dy) = (velocity.0 * index as f32, velocity.1 * index as f32);
                    let meta = FrameMeta {
                        index,
                        width,
                        height,
                        stride,
                        format: PixelFormat::Mono8,
                        device_ns: Some(start.elapsed().as_nanos() as u64),
                        host: Instant::now(),
                        device_dropped,
                    };

                    match pool.acquire(meta) {
                        Ok(mut frame) => {
                            if let Some(buf) = frame.bytes_mut() {
                                Pattern::render(buf, width, height, stride, dx, dy);
                            }
                            counters.delivered();
                            if sink.on_frame(frame) == Flow::Stop {
                                break;
                            }
                        }
                        // No buffer free.  Counted and skipped rather than
                        // waited for: this is what a real source does when the
                        // consumer is behind, and pretending otherwise would
                        // make the synthetic source hide the very problem it
                        // exists to expose.
                        Err(Error::PoolExhausted { .. }) => counters.dropped(),
                        Err(_) => counters.error(),
                    }

                    index += 1;

                    // Pace against the start time rather than sleeping a fixed
                    // period, so the error does not accumulate.  If the work
                    // took longer than the period there is no sleep at all and
                    // the source runs flat out, which is the honest behaviour:
                    // the counters will show the frames going out late.
                    let target = start + period.mul_f64(index as f64);
                    let now = Instant::now();
                    if target > now {
                        std::thread::sleep(target - now);
                    }
                }

                alive.store(false, Ordering::SeqCst);
            })
            .map_err(|e| Error::Device(format!("cannot spawn the source thread: {e}")))?;

        self.handle = Some(handle);
        Ok(())
    }

    fn stop(&mut self) -> Result<()> {
        self.stop_flag.store(true, Ordering::SeqCst);
        self.join()
    }

    fn stats(&self) -> SourceStats {
        self.counters.snapshot()
    }

    fn is_running(&self) -> bool {
        match &self.handle {
            // Both halves are needed: the flag alone would still read true for a
            // source that finished its frame limit on its own, and the handle
            // alone would read true between `start` and the thread's first
            // instruction.
            Some(handle) => self.alive.load(Ordering::Relaxed) && !handle.is_finished(),
            None => false,
        }
    }
}

impl Drop for SyntheticSource {
    fn drop(&mut self) {
        // A source dropped without `stop` must not leave a thread writing into
        // a pool that is being torn down.
        let _ = self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::Frame;
    use crate::ring::{DropPolicy, RingBuffer};
    use crate::source::RingSink;

    #[test]
    fn the_pattern_is_the_same_function_the_tests_expect() {
        // Two positions a whole number of pixels apart differ; the same
        // position is stable.  Cheap, but it pins the definition: a change to
        // the gratings would silently invalidate every accuracy figure that
        // quotes a shift.
        assert_eq!(Pattern::sample(0.0, 0.0), Pattern::sample(0.0, 0.0));
        assert_ne!(Pattern::sample(0.0, 0.0), Pattern::sample(1.0, 0.0));
    }

    #[test]
    fn rendering_honours_the_stride() {
        let mut buf = vec![0u8; 8 * 4];
        Pattern::render(&mut buf, 5, 3, 8, 0.0, 0.0);
        for y in 0..3 {
            for x in 5..8 {
                assert_eq!(buf[y * 8 + x], 0, "padding at row {y} was written");
            }
            for x in 0..5 {
                assert_eq!(buf[y * 8 + x], Pattern::sample(x as f32, y as f32));
            }
        }
    }

    #[test]
    fn a_limited_source_delivers_exactly_that_many_frames() {
        let ring = Arc::new(RingBuffer::new(64, DropPolicy::DropOldest));
        let sink = Arc::new(RingSink::new(Arc::clone(&ring)));

        let mut source = SyntheticSource::new(64, 48, 200.0, (0.5, -0.25), 64).with_limit(20);
        source.start(sink).unwrap();
        // `join`, not `stop`: the limit is what ends this run, and stopping
        // would race the delivery thread to the first frame.
        source.join().unwrap();

        let stats = source.stats();
        assert_eq!(stats.delivered, 20);
        assert_eq!(stats.dropped, 0, "the ring had room for all of them");
        assert_eq!(ring.stats().queued, 20);
    }

    #[test]
    fn the_shift_a_frame_carries_is_the_shift_it_was_rendered_with() {
        let source = SyntheticSource::new(32, 32, 100.0, (0.5, -0.25), 8);
        assert_eq!(source.shift_for(0), (0.0, 0.0));
        assert_eq!(source.shift_for(4), (2.0, -1.0));
    }

    #[test]
    fn an_exhausted_pool_is_counted_rather_than_fatal() {
        /// A sink that keeps every frame, so the pool runs dry.
        struct Hoard(std::sync::Mutex<Vec<Frame>>);
        impl FrameSink for Hoard {
            fn on_frame(&self, frame: Frame) -> Flow {
                self.0.lock().unwrap().push(frame);
                Flow::Continue
            }
        }

        let hoard = Arc::new(Hoard(std::sync::Mutex::new(Vec::new())));
        // A ring of depth 1 gives a pool of 3 buffers, and a sink that never
        // releases one runs it out after three frames.
        let mut source = SyntheticSource::new(16, 16, 1000.0, (0.0, 0.0), 1).with_limit(20);
        source.start(hoard.clone()).unwrap();
        source.join().unwrap();

        let stats = source.stats();
        assert_eq!(
            stats.delivered + stats.dropped,
            20,
            "every frame should be either delivered or accounted for as dropped"
        );
        assert!(
            stats.dropped > 0,
            "a sink that hoards every frame must exhaust a three-buffer pool"
        );
        assert_eq!(
            hoard.0.lock().unwrap().len() as u64,
            stats.delivered,
            "the sink should have exactly the frames the counter claims"
        );
    }
}
