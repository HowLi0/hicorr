//! How far along a job is, and how much longer it will take.

use std::time::Duration;

/// One report from a running job.
///
/// Deliberately a plain value with no handle to anything: it is sent through a
/// channel, cloned into a log, and stored in a UI struct, and none of those
/// should be able to reach back into the work.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Progress {
    /// Which part of the work this is, in the operator's words: `"loading"`,
    /// `"frame 412 of 1000"`, `"strain"`.
    pub stage: String,
    /// Units completed.
    pub done: usize,
    /// Units expected, or `0` when the job does not know -- a stream, or a
    /// search whose length is not known in advance.
    pub total: usize,
    /// A sentence for the status bar.
    pub message: String,
}

impl Progress {
    /// A report with a known total.
    pub fn new(
        stage: impl Into<String>,
        done: usize,
        total: usize,
        message: impl Into<String>,
    ) -> Self {
        Progress {
            stage: stage.into(),
            done,
            total,
            message: message.into(),
        }
    }

    /// A report whose length is not known.
    pub fn open(stage: impl Into<String>, message: impl Into<String>) -> Self {
        Progress {
            stage: stage.into(),
            done: 0,
            total: 0,
            message: message.into(),
        }
    }

    /// The fraction complete, clamped to `0..=1`.
    ///
    /// Returns `None` when the total is unknown, which the UI should render as
    /// an indeterminate bar rather than as zero: a bar stuck at 0% is the
    /// picture of a hung process.
    pub fn fraction(&self) -> Option<f32> {
        if self.total == 0 {
            return None;
        }
        Some((self.done as f32 / self.total as f32).clamp(0.0, 1.0))
    }

    /// Whether the total is known.
    pub fn is_determinate(&self) -> bool {
        self.total > 0
    }

    /// How much longer, extrapolating from `elapsed`.
    ///
    /// Returns `None` before any unit has completed -- an estimate from zero
    /// samples is a guess, and a wildly wrong countdown is worse than no
    /// countdown.  Also `None` once finished, so a caller cannot render "-0 s".
    pub fn eta(&self, elapsed: Duration) -> Option<Duration> {
        if self.total == 0 || self.done == 0 || self.done >= self.total {
            return None;
        }
        let per_unit = elapsed.as_secs_f64() / self.done as f64;
        let remaining = (self.total - self.done) as f64 * per_unit;
        if !remaining.is_finite() || remaining < 0.0 {
            return None;
        }
        Some(Duration::from_secs_f64(remaining))
    }

    /// The countdown as `m:ss`, or `--:--` when unknown.
    pub fn eta_label(&self, elapsed: Duration) -> String {
        match self.eta(elapsed) {
            None => "--:--".to_string(),
            Some(d) => {
                let secs = d.as_secs();
                format!("{}:{:02}", secs / 60, secs % 60)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_known_total_gives_a_fraction() {
        let p = Progress::new("frame", 25, 100, "");
        assert_eq!(p.fraction(), Some(0.25));
        assert!(p.is_determinate());
    }

    #[test]
    fn an_unknown_total_is_indeterminate() {
        let p = Progress::open("loading", "reading");
        assert_eq!(p.fraction(), None);
        assert!(!p.is_determinate());
    }

    #[test]
    fn the_fraction_is_clamped() {
        // A job that over-reports (a stage that finished early, a total it
        // revised downward) must not drive a bar past its end.
        assert_eq!(Progress::new("s", 120, 100, "").fraction(), Some(1.0));
    }

    #[test]
    fn the_eta_needs_at_least_one_sample() {
        let p = Progress::new("s", 0, 100, "");
        assert_eq!(p.eta(Duration::from_secs(5)), None);
    }

    #[test]
    fn the_eta_extrapolates_linearly() {
        let p = Progress::new("s", 25, 100, "");
        let eta = p.eta(Duration::from_secs(10)).unwrap();
        assert!((eta.as_secs_f64() - 30.0).abs() < 0.01, "{eta:?}");
    }

    #[test]
    fn there_is_no_eta_once_finished() {
        let p = Progress::new("s", 100, 100, "");
        assert_eq!(p.eta(Duration::from_secs(10)), None);
        assert_eq!(p.eta_label(Duration::from_secs(10)), "--:--");
    }

    #[test]
    fn the_eta_label_reads_as_a_countdown() {
        let p = Progress::new("s", 10, 70, "");
        // 10 of 70 done in 60 s -> 360 s left -> 6:00
        assert_eq!(p.eta_label(Duration::from_secs(60)), "6:00");
    }

    #[test]
    fn an_indeterminate_job_has_no_countdown() {
        let p = Progress::open("s", "");
        assert_eq!(p.eta_label(Duration::from_secs(60)), "--:--");
    }
}
