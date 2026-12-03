//! Frame budget and latency accounting.
//!
//! # What a real-time pipeline actually needs to know
//!
//! Not the mean.  A mean frame time of 8 ms is compatible with a pipeline that
//! misses every tenth frame, and in a production line it is the missed frames
//! that scrap parts.  What has to be visible is the *tail* -- p99 and the worst
//! case -- and whether the tail is inside the period the camera is running at.
//!
//! So [`LatencyStats`] keeps a fixed-size window of the most recent frames and
//! answers percentiles from it, and the engine records every frame's latency
//! whether or not it met the budget.  A budget that only counted the frames
//! that met it would report a perfect record for a pipeline that never kept up.

use std::time::Duration;

/// How long one frame is allowed to take.
///
/// The period is the camera's, not the algorithm's: at 60 fps a frame has
/// 16.7 ms from exposure to result, and everything the engine does has to fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameBudget {
    period: Option<Duration>,
}

impl FrameBudget {
    /// A budget of one period per frame, from a frame rate.
    ///
    /// A rate that is zero, negative, or not finite means "no budget", which is
    /// the only sensible reading of `0 fps` and is better than a division that
    /// produces an infinite period.
    pub fn from_fps(fps: f64) -> Self {
        if fps.is_finite() && fps > 0.0 {
            FrameBudget {
                period: Some(Duration::from_secs_f64(1.0 / fps)),
            }
        } else {
            FrameBudget::unlimited()
        }
    }

    /// A budget stated as a period.
    pub fn from_period(period: Duration) -> Self {
        FrameBudget {
            period: Some(period),
        }
    }

    /// No budget: every frame is measured and nothing is ever late.
    pub fn unlimited() -> Self {
        FrameBudget { period: None }
    }

    /// The period, or `None` when unlimited.
    pub fn period(&self) -> Option<Duration> {
        self.period
    }

    /// Whether there is a budget at all.
    pub fn is_unlimited(&self) -> bool {
        self.period.is_none()
    }

    /// Whether a frame that took `elapsed` met the budget.
    pub fn allows(&self, elapsed: Duration) -> bool {
        match self.period {
            Some(p) => elapsed <= p,
            None => true,
        }
    }

    /// How far over the budget a frame went, or `None` if it met it.
    pub fn overrun(&self, elapsed: Duration) -> Option<Duration> {
        match self.period {
            Some(p) if elapsed > p => Some(elapsed - p),
            _ => None,
        }
    }
}

/// What to do about a frame that missed the budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Overrun {
    /// Count it and carry on.
    ///
    /// The right default, and more useful than it sounds.  The acquisition ring
    /// is already configured with a drop policy, so a consumer that falls
    /// behind does not accumulate a backlog -- it is handed the *newest* frame
    /// and the stale ones are discarded upstream.  The engine's job is
    /// therefore not to catch up, it is to keep working on current data, and
    /// the only thing left for the budget to do is make the miss visible.
    #[default]
    Report,
    /// Spend less on the next frame, by declining to re-acquire.
    ///
    /// # What this trades, precisely
    ///
    /// When tracking is lost -- the specimen moved further than the subsets can
    /// see, or the pattern decorrelated -- the engine re-acquires with a full
    /// FFT-CC pass, which is the expensive path.  Under `Degrade` an overrun
    /// suppresses that re-acquisition for one frame and keeps refining from the
    /// previous seed instead.
    ///
    /// That is a real trade and not a free win: it buys the frame time back at
    /// the risk of refining a POI that has genuinely lost its subset, which
    /// yields a plausible-looking wrong number rather than an obvious failure.
    /// It is the right policy only when the process is known to move smoothly
    /// and a dropped frame is more expensive than a doubtful one.
    Degrade,
}

/// A fixed-size window of frame latencies, with percentiles.
///
/// # Why a window and not a running mean
///
/// A mean cannot be asked what the worst case was, and over a long run it
/// flattens exactly the excursions worth seeing.  A window answers "how are the
/// last few hundred frames behaving", which is the question an operator has,
/// and it is bounded so a shift-long run does not grow the process.
#[derive(Debug, Clone)]
pub struct LatencyStats {
    /// Ring of the most recent samples.  Never reallocated after `new`.
    samples: Vec<Duration>,
    /// Where the next sample goes.
    next: usize,
    /// How many slots hold a real sample, saturating at the capacity.
    filled: usize,
    /// Frames recorded, over the whole life of the stats.
    count: u64,
    /// Frames that missed the budget, over the whole life.
    overruns: u64,
    /// The worst frame ever recorded, which the window would otherwise forget.
    worst: Duration,
}

impl LatencyStats {
    /// A window over the last `capacity` frames.
    ///
    /// A capacity of zero is raised to one, so the ring always has somewhere to
    /// put a sample and no method has to special-case an empty buffer.
    pub fn new(capacity: usize) -> Self {
        let capacity = capacity.max(1);
        LatencyStats {
            samples: vec![Duration::ZERO; capacity],
            next: 0,
            filled: 0,
            count: 0,
            overruns: 0,
            worst: Duration::ZERO,
        }
    }

    /// Record one frame.
    ///
    /// `over_budget` is passed in rather than derived, because it comes from
    /// the [`FrameBudget`] the engine applied -- and a frame that ran under a
    /// degraded policy should be counted against the budget it was actually
    /// held to, not against the one it would have had.
    pub fn record(&mut self, elapsed: Duration, over_budget: bool) {
        self.samples[self.next] = elapsed;
        self.next = (self.next + 1) % self.samples.len();
        self.filled = (self.filled + 1).min(self.samples.len());
        self.count += 1;
        if over_budget {
            self.overruns += 1;
        }
        // Lifetime, not windowed: the single worst frame is the number a
        // customer asks about, and a window would let it age out.
        self.worst = self.worst.max(elapsed);
    }

    /// Frames recorded since construction.
    pub fn count(&self) -> u64 {
        self.count
    }

    /// Frames that missed the budget since construction.
    pub fn overruns(&self) -> u64 {
        self.overruns
    }

    /// The worst frame ever recorded.
    pub fn worst(&self) -> Duration {
        self.worst
    }

    /// Samples currently in the window.
    pub fn window(&self) -> usize {
        self.filled
    }

    /// Mean over the window.
    pub fn mean(&self) -> Duration {
        if self.filled == 0 {
            return Duration::ZERO;
        }
        let total: Duration = self.samples[..self.filled].iter().sum();
        total / self.filled as u32
    }

    /// The nearest-rank percentile over the window, with `q` in `[0, 1]`.
    ///
    /// Nearest-rank rather than interpolated: with a few hundred samples the
    /// interpolated value is a number that no frame actually took, and for a
    /// latency report the honest answer is one that was observed.
    ///
    /// Allocates and sorts, so it is meant to be called by a display at a few
    /// hertz rather than per frame.
    pub fn percentile(&self, q: f64) -> Duration {
        if self.filled == 0 {
            return Duration::ZERO;
        }
        let mut v = self.samples[..self.filled].to_vec();
        v.sort_unstable();
        let q = q.clamp(0.0, 1.0);
        let idx = (q * (v.len() - 1) as f64).round() as usize;
        v[idx]
    }

    /// Forget the window, keeping nothing but the lifetime counters.
    ///
    /// Used when the pipeline changes shape -- a new ROI, a different subset --
    /// because mixing the latencies of two different workloads into one window
    /// produces a percentile that describes neither.
    pub fn reset_window(&mut self) {
        self.next = 0;
        self.filled = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ms(v: u64) -> Duration {
        Duration::from_millis(v)
    }

    #[test]
    fn a_budget_from_a_frame_rate_is_the_reciprocal() {
        let b = FrameBudget::from_fps(50.0);
        assert_eq!(b.period(), Some(ms(20)));
        assert!(b.allows(ms(20)));
        assert!(!b.allows(ms(21)));
    }

    #[test]
    fn a_nonsensical_frame_rate_means_no_budget_rather_than_an_infinite_period() {
        for fps in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let b = FrameBudget::from_fps(fps);
            assert!(b.is_unlimited(), "{fps} should not produce a budget");
            assert!(b.allows(Duration::from_secs(3600)));
            assert_eq!(b.overrun(Duration::from_secs(3600)), None);
        }
    }

    #[test]
    fn the_overrun_is_how_far_past_the_period_a_frame_went() {
        let b = FrameBudget::from_period(ms(10));
        assert_eq!(b.overrun(ms(8)), None);
        assert_eq!(
            b.overrun(ms(10)),
            None,
            "meeting the budget is not an overrun"
        );
        assert_eq!(b.overrun(ms(14)), Some(ms(4)));
    }

    #[test]
    fn the_window_forgets_old_samples_but_the_counters_do_not() {
        let mut s = LatencyStats::new(4);
        for i in 1..=6 {
            s.record(ms(i), false);
        }
        assert_eq!(s.count(), 6);
        assert_eq!(s.window(), 4);
        // The window holds the last four: 3, 4, 5, 6.
        assert_eq!(s.mean(), ms(4) + Duration::from_micros(500));
        assert_eq!(s.percentile(0.0), ms(3));
        assert_eq!(s.percentile(1.0), ms(6));
    }

    #[test]
    fn the_worst_frame_survives_aging_out_of_the_window() {
        // The point of tracking the worst case over the lifetime: a single
        // 90 ms stall is the number worth reporting, and a window of four would
        // have dropped it two samples later.
        let mut s = LatencyStats::new(4);
        s.record(ms(90), true);
        for _ in 0..50 {
            s.record(ms(2), false);
        }
        assert_eq!(s.worst(), ms(90));
        assert_eq!(s.percentile(1.0), ms(2), "the window itself has moved on");
        assert_eq!(s.overruns(), 1);
    }

    #[test]
    fn a_percentile_over_a_single_sample_is_that_sample() {
        let mut s = LatencyStats::new(16);
        s.record(ms(7), false);
        for q in [0.0, 0.5, 0.99, 1.0] {
            assert_eq!(s.percentile(q), ms(7));
        }
    }

    #[test]
    fn an_empty_window_answers_zero_rather_than_panicking() {
        let s = LatencyStats::new(0);
        assert_eq!(s.window(), 0);
        assert_eq!(s.mean(), Duration::ZERO);
        assert_eq!(s.percentile(0.5), Duration::ZERO);
        assert_eq!(s.worst(), Duration::ZERO);
    }

    #[test]
    fn resetting_the_window_keeps_the_lifetime_numbers() {
        let mut s = LatencyStats::new(8);
        for _ in 0..5 {
            s.record(ms(4), true);
        }
        s.reset_window();
        assert_eq!(s.window(), 0);
        assert_eq!(s.mean(), Duration::ZERO);
        assert_eq!(s.count(), 5, "how many frames ran is not windowed");
        assert_eq!(s.overruns(), 5);
        assert_eq!(s.worst(), ms(4));
    }

    #[test]
    fn percentiles_are_ordered() {
        let mut s = LatencyStats::new(100);
        for i in 1..=100 {
            s.record(ms(i), false);
        }
        let (p50, p95, p99) = (s.percentile(0.5), s.percentile(0.95), s.percentile(0.99));
        assert!(p50 <= p95 && p95 <= p99, "{p50:?} {p95:?} {p99:?}");
        // Nearest-rank over 100 samples indexes at `round(q * 99)`, so the
        // median lands on sample 51 and p99 on sample 99.  Pinning the exact
        // values is the point: an interpolated percentile would report 50.5 ms
        // and 99.01 ms, numbers that no frame actually took, and for a latency
        // report the honest answer is one that was observed.
        assert_eq!(p50, ms(51));
        assert_eq!(p99, ms(99));
    }
}
