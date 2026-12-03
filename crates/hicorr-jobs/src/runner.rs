//! Running a job and watching it.

use std::any::Any;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::mpsc::{channel, Receiver, Sender, TryRecvError};
use std::sync::Mutex;

use web_time::{Duration, Instant};

use crate::cancel::Canceller;
use crate::progress::Progress;

/// Why a job did not produce a result.
#[derive(Debug, thiserror::Error)]
pub enum JobError {
    /// The caller asked it to stop, and it did.
    ///
    /// Not a failure: a cancelled run is an operator changing their mind, and
    /// the UI should say so in the same tone it uses for a completed one.
    #[error("cancelled")]
    Cancelled,

    /// It stopped for any other reason.
    #[error("{0}")]
    Failed(String),
}

impl JobError {
    /// Wrap anything printable as a failure.
    ///
    /// The alternative is a `From` impl per error type in the workspace, which
    /// would make this crate depend on all of them to say one sentence.
    pub fn failed(error: impl std::fmt::Display) -> Self {
        JobError::Failed(error.to_string())
    }
}

/// Work that runs on its own thread.
///
/// # The contract
///
/// `run` is called exactly once, on a thread this crate owns, and it must
///
/// * **check [`JobCtx::cancelled`] often enough to matter.**  Between frames at
///   the very least, between points where that is cheap.  A job that never
///   checks is not cancellable, and the UI will have a Stop button that lies.
/// * **report progress while it works.**  A stage that takes four minutes and
///   reports once is indistinguishable from a hang.
/// * **not panic.**  A panic is caught and turned into [`JobEvent::Failed`] so
///   that it cannot take the window with it, but the message will be the
///   panic's, not a sentence about the measurement.
pub trait Job: Send + 'static {
    /// What a successful run produces.
    type Output: Send + 'static;

    /// What to call it, for a log line and a thread name.
    fn name(&self) -> String;

    /// Do the work.
    fn run(self: Box<Self>, ctx: &JobCtx) -> Result<Self::Output, JobError>;
}

/// What a job sends back.
///
/// The progress variant is what a caller sees while polling; the other three
/// arrive once, at the end.
#[derive(Debug)]
pub enum JobEvent<T> {
    /// Still working.
    Progress(Progress),
    /// Finished.
    Done(T),
    /// Stopped for a reason worth showing.
    Failed(String),
    /// Stopped because it was asked to.
    Cancelled,
}

impl<T> JobEvent<T> {
    /// Whether this event ends the job.
    pub fn is_terminal(&self) -> bool {
        !matches!(self, JobEvent::Progress(_))
    }
}

/// How a job ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    /// It produced a result.
    Done,
    /// It stopped for a reason.
    Failed(String),
    /// It was cancelled.
    Cancelled,
}

impl Outcome {
    /// Whether the job produced a result.
    pub fn is_done(&self) -> bool {
        matches!(self, Outcome::Done)
    }

    /// A sentence for a status bar.
    pub fn label(&self) -> String {
        match self {
            Outcome::Done => "finished".into(),
            Outcome::Failed(m) => format!("failed: {m}"),
            Outcome::Cancelled => "cancelled".into(),
        }
    }
}

/// The job's end of the conversation: report progress, watch for a stop.
///
/// Passed by reference to [`Job::run`], and shareable with any worker threads
/// the job starts -- it is `Sync`, so a job that fans out can hand it to its
/// own threads and their progress lands in the same bar.
#[derive(Debug)]
pub struct JobCtx {
    tx: Sender<Progress>,
    cancel: Canceller,
    started: Instant,
    stage: Mutex<String>,
}

impl JobCtx {
    /// Whether a stop has been asked for.
    pub fn cancelled(&self) -> bool {
        self.cancel.is_cancelled()
    }

    /// `Err(Cancelled)` if a stop has been asked for.
    ///
    /// The one-line form for the top of a loop body:
    ///
    /// ```text
    /// for frame in frames {
    ///     ctx.check()?;
    /// }
    /// ```
    pub fn check(&self) -> Result<(), JobError> {
        if self.cancelled() {
            Err(JobError::Cancelled)
        } else {
            Ok(())
        }
    }

    /// A clone of the flag, for a worker that wants to watch it directly.
    pub fn canceller(&self) -> Canceller {
        self.cancel.clone()
    }

    /// How long the job has been running.
    pub fn elapsed(&self) -> Duration {
        self.started.elapsed()
    }

    /// Name the current stage, for the reports that follow.
    pub fn stage(&self, name: impl Into<String>) {
        if let Ok(mut slot) = self.stage.lock() {
            *slot = name.into();
        }
    }

    /// The current stage's name.
    pub fn stage_name(&self) -> String {
        self.stage.lock().map(|s| s.clone()).unwrap_or_default()
    }

    /// Report how far along the current stage is.
    ///
    /// `total` of zero means "unknown", which the UI renders as an
    /// indeterminate bar.  Sends are best-effort: a receiver that has gone away
    /// -- the window closed -- must not fail the job.
    pub fn progress(&self, done: usize, total: usize, message: impl Into<String>) {
        self.report(Progress {
            stage: self.stage_name(),
            done,
            total,
            message: message.into(),
        });
    }

    /// Report a fully-formed [`Progress`].
    pub fn report(&self, progress: Progress) {
        let _ = self.tx.send(progress);
    }
}

/// A job that is running, and everything the caller can learn about it.
///
/// The handle owns both receivers.  Poll it from the UI's frame callback;
/// [`JobHandle::wait`] it in a headless run.
#[derive(Debug)]
pub struct JobHandle<T> {
    name: String,
    progress_rx: Receiver<Progress>,
    result_rx: Receiver<JobEvent<T>>,
    cancel: Canceller,
    started: Instant,
    latest: Option<Progress>,
    output: Option<T>,
    outcome: Option<Outcome>,
}

impl<T: Send + 'static> JobHandle<T> {
    /// What the job is called.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Whether it has stopped, for any reason.
    pub fn is_finished(&self) -> bool {
        self.outcome.is_some()
    }

    /// How it ended, once it has.
    pub fn outcome(&self) -> Option<&Outcome> {
        self.outcome.as_ref()
    }

    /// The result, once it has one.
    pub fn output(&self) -> Option<&T> {
        self.output.as_ref()
    }

    /// Take the result, leaving the handle without one.
    pub fn take_output(&mut self) -> Option<T> {
        self.output.take()
    }

    /// The most recent progress report.
    pub fn latest(&self) -> Option<&Progress> {
        self.latest.as_ref()
    }

    /// How long it has been running, or ran for.
    pub fn elapsed(&self) -> Duration {
        self.started.elapsed()
    }

    /// How much longer, from the latest report.
    pub fn eta(&self) -> Option<Duration> {
        self.latest.as_ref().and_then(|p| p.eta(self.elapsed()))
    }

    /// The countdown as `m:ss`, or `--:--`.
    pub fn eta_label(&self) -> String {
        match &self.latest {
            None => "--:--".to_string(),
            Some(p) => p.eta_label(self.elapsed()),
        }
    }

    /// The fraction complete, if known.
    pub fn fraction(&self) -> Option<f32> {
        self.latest.as_ref().and_then(|p| p.fraction())
    }

    /// Ask the job to stop.
    pub fn cancel(&self) {
        self.cancel.cancel();
    }

    /// Whether a stop has been asked for.
    pub fn is_cancelled(&self) -> bool {
        self.cancel.is_cancelled()
    }

    /// Collect anything that has arrived, and return the progress reports.
    ///
    /// Call once per UI frame.  Cheap when there is nothing: two `try_recv`s.
    /// The returned reports are for a log; the latest is also kept for
    /// [`JobHandle::latest`].
    pub fn poll(&mut self) -> Vec<Progress> {
        let mut reports = self.drain_progress();
        if self.outcome.is_none() {
            match self.result_rx.try_recv() {
                Ok(event) => {
                    self.apply(event);
                    // The job sends its last progress before its result, so a
                    // report may have landed between the drain above and the
                    // result arriving.  Draining again is what keeps the bar
                    // from stopping one unit short of the end.
                    reports.append(&mut self.drain_progress());
                }
                Err(TryRecvError::Empty) => {}
                Err(TryRecvError::Disconnected) => {
                    // The thread went away without sending.  Only reachable if
                    // it was killed, since a panic is caught and reported.
                    self.outcome = Some(Outcome::Failed(
                        "the worker thread ended without reporting".into(),
                    ));
                }
            }
        }
        reports
    }

    /// Block until the job finishes, then return how it ended.
    ///
    /// For a headless run.  A UI must use [`JobHandle::poll`] instead: blocking
    /// the thread that draws is the exact failure this crate exists to avoid.
    pub fn wait(&mut self) -> &Outcome {
        while self.outcome.is_none() {
            let _ = self.drain_progress();
            match self.result_rx.recv() {
                Ok(event) => {
                    self.apply(event);
                    let _ = self.drain_progress();
                }
                Err(_) => {
                    self.outcome = Some(Outcome::Failed(
                        "the worker thread ended without reporting".into(),
                    ));
                }
            }
        }
        self.outcome.as_ref().expect("just set")
    }

    fn drain_progress(&mut self) -> Vec<Progress> {
        let mut out = Vec::new();
        while let Ok(p) = self.progress_rx.try_recv() {
            self.latest = Some(p.clone());
            out.push(p);
        }
        out
    }

    fn apply(&mut self, event: JobEvent<T>) {
        match event {
            JobEvent::Done(value) => {
                self.output = Some(value);
                self.outcome = Some(Outcome::Done);
            }
            JobEvent::Failed(message) => self.outcome = Some(Outcome::Failed(message)),
            JobEvent::Cancelled => self.outcome = Some(Outcome::Cancelled),
            // Not sent on the result channel, but the enum is shared.
            JobEvent::Progress(p) => self.latest = Some(p),
        }
    }
}

/// Starts jobs on threads it owns.
#[derive(Debug, Default, Clone, Copy)]
pub struct Runner;

impl Runner {
    /// Run a job on a new thread and hand back a handle to it.
    ///
    /// The thread is named after the job, which is what makes a profiler's
    /// thread list readable when three jobs are running.
    pub fn spawn<J: Job>(job: J) -> JobHandle<J::Output> {
        let name = job.name();
        let (progress_tx, progress_rx) = channel();
        let (result_tx, result_rx) = channel();
        let cancel = Canceller::new();
        let started = Instant::now();

        let ctx = JobCtx {
            tx: progress_tx,
            cancel: cancel.clone(),
            started,
            stage: Mutex::new(name.clone()),
        };

        let spawned = std::thread::Builder::new()
            .name(format!("hicorr-job:{name}"))
            .spawn(move || {
                // Boxed as a trait object rather than calling `job.run`
                // directly, so that `spawn` accepts the same thing whether the
                // caller has a concrete job or has already erased it.
                let job: Box<dyn Job<Output = J::Output>> = Box::new(job);
                // A panic in a job must not take the window with it.  The job
                // is discarded afterwards either way, so relaxing the unwind
                // bound here costs nothing and buys the whole application.
                let event = match catch_unwind(AssertUnwindSafe(move || job.run(&ctx))) {
                    Ok(Ok(value)) => JobEvent::Done(value),
                    Ok(Err(JobError::Cancelled)) => JobEvent::Cancelled,
                    Ok(Err(JobError::Failed(message))) => JobEvent::Failed(message),
                    Err(payload) => JobEvent::Failed(panic_message(payload)),
                };
                let _ = result_tx.send(event);
            });

        let mut handle = JobHandle {
            name,
            progress_rx,
            result_rx,
            cancel,
            started,
            latest: None,
            output: None,
            outcome: None,
        };

        if let Err(e) = spawned {
            // Out of threads or out of memory.  Report it the same way a job
            // failure is reported, so the caller has one path to handle.
            handle.outcome = Some(Outcome::Failed(format!("could not start the worker: {e}")));
        }

        handle
    }
}

fn panic_message(payload: Box<dyn Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        format!("the job panicked: {s}")
    } else if let Some(s) = payload.downcast_ref::<String>() {
        format!("the job panicked: {s}")
    } else {
        "the job panicked".to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    struct CountTo(usize);

    impl Job for CountTo {
        type Output = usize;
        fn name(&self) -> String {
            "count".into()
        }
        fn run(self: Box<Self>, ctx: &JobCtx) -> Result<usize, JobError> {
            for i in 0..self.0 {
                ctx.check()?;
                ctx.progress(i, self.0, format!("{i}"));
            }
            Ok(self.0)
        }
    }

    struct Boom;

    impl Job for Boom {
        type Output = ();
        fn name(&self) -> String {
            "boom".into()
        }
        fn run(self: Box<Self>, _ctx: &JobCtx) -> Result<(), JobError> {
            panic!("deliberate");
        }
    }

    struct Forever;

    impl Job for Forever {
        type Output = ();
        fn name(&self) -> String {
            "forever".into()
        }
        fn run(self: Box<Self>, ctx: &JobCtx) -> Result<(), JobError> {
            loop {
                ctx.check()?;
                std::thread::sleep(Duration::from_millis(1));
            }
        }
    }

    struct Fails;

    impl Job for Fails {
        type Output = ();
        fn name(&self) -> String {
            "fails".into()
        }
        fn run(self: Box<Self>, _ctx: &JobCtx) -> Result<(), JobError> {
            Err(JobError::failed("the input was not a volume"))
        }
    }

    struct ReportsStages;

    impl Job for ReportsStages {
        type Output = Vec<String>;
        fn name(&self) -> String {
            "stages".into()
        }
        fn run(self: Box<Self>, ctx: &JobCtx) -> Result<Vec<String>, JobError> {
            let mut seen = Vec::new();
            ctx.stage("load");
            ctx.progress(1, 2, "reading");
            seen.push(ctx.stage_name());
            ctx.stage("correlate");
            seen.push(ctx.stage_name());
            Ok(seen)
        }
    }

    #[test]
    fn a_job_runs_to_completion() {
        let mut handle = Runner::spawn(CountTo(50));
        let outcome = handle.wait().clone();
        assert_eq!(outcome, Outcome::Done);
        assert_eq!(handle.take_output(), Some(50));
        assert!(handle.is_finished());
    }

    #[test]
    fn progress_reaches_the_handle() {
        let mut handle = Runner::spawn(CountTo(200));
        // Poll while it runs, the way a UI frame would.
        let mut seen = 0usize;
        while !handle.is_finished() {
            seen += handle.poll().len();
        }
        seen += handle.poll().len();
        assert!(seen > 0, "no progress was ever reported");
        let latest = handle.latest().expect("a latest report");
        assert_eq!(latest.total, 200);
    }

    #[test]
    fn the_final_progress_report_is_not_lost() {
        // The race this guards: the result lands between the poll's drain and
        // its result check, so a bar that trusts one drain stops short.
        let mut handle = Runner::spawn(CountTo(500));
        let mut highest = 0usize;
        while !handle.is_finished() {
            for p in handle.poll() {
                highest = highest.max(p.done);
            }
        }
        for p in handle.poll() {
            highest = highest.max(p.done);
        }
        assert_eq!(highest, 499, "the last report was dropped");
    }

    #[test]
    fn a_cancelled_job_stops_and_says_so() {
        let mut handle = Runner::spawn(Forever);
        assert!(!handle.is_finished());
        handle.cancel();
        let outcome = handle.wait().clone();
        assert_eq!(outcome, Outcome::Cancelled);
        assert!(handle.is_cancelled());
        assert!(handle.output().is_none());
    }

    #[test]
    fn a_cancelled_job_stops_promptly() {
        let mut handle = Runner::spawn(Forever);
        std::thread::sleep(Duration::from_millis(20));
        let t0 = Instant::now();
        handle.cancel();
        handle.wait();
        let took = t0.elapsed();
        assert!(took < Duration::from_secs(2), "took {took:?} to stop");
    }

    #[test]
    fn a_job_that_returns_an_error_reports_it() {
        let mut handle = Runner::spawn(Fails);
        let outcome = handle.wait().clone();
        assert_eq!(
            outcome,
            Outcome::Failed("the input was not a volume".into())
        );
        assert!(outcome.label().contains("not a volume"));
    }

    #[test]
    fn a_panicking_job_does_not_take_the_caller_with_it() {
        let mut handle = Runner::spawn(Boom);
        let outcome = handle.wait().clone();
        match outcome {
            Outcome::Failed(message) => assert!(message.contains("deliberate"), "{message}"),
            other => panic!("expected a failure, got {other:?}"),
        }
    }

    #[test]
    fn the_stage_name_is_remembered_between_reports() {
        let mut handle = Runner::spawn(ReportsStages);
        handle.wait();
        assert_eq!(
            handle.take_output(),
            Some(vec!["load".to_string(), "correlate".to_string()])
        );
    }

    #[test]
    fn the_stage_starts_as_the_job_name() {
        let mut handle = Runner::spawn(CountTo(3));
        handle.wait();
        assert_eq!(handle.name(), "count");
    }

    #[test]
    fn the_eta_is_absent_until_there_is_something_to_extrapolate_from() {
        let handle = Runner::spawn(Forever);
        assert_eq!(handle.eta_label(), "--:--");
        assert_eq!(handle.fraction(), None);
        handle.cancel();
    }

    #[test]
    fn the_eta_appears_once_work_is_done() {
        let mut handle = Runner::spawn(CountTo(1_000_000));
        let mut saw_eta = false;
        while !handle.is_finished() {
            handle.poll();
            if handle.eta().is_some() {
                saw_eta = true;
                break;
            }
        }
        handle.cancel();
        assert!(saw_eta, "no estimate was ever produced");
    }

    #[test]
    fn the_thread_is_named_after_the_job() {
        struct Named;
        impl Job for Named {
            type Output = String;
            fn name(&self) -> String {
                "readable-name".into()
            }
            fn run(self: Box<Self>, _ctx: &JobCtx) -> Result<String, JobError> {
                Ok(std::thread::current()
                    .name()
                    .unwrap_or_default()
                    .to_string())
            }
        }
        let mut handle = Runner::spawn(Named);
        handle.wait();
        assert_eq!(
            handle.take_output().as_deref(),
            Some("hicorr-job:readable-name")
        );
    }

    #[test]
    fn a_job_can_hand_its_context_to_its_own_workers() {
        // The property that makes `JobCtx` `Sync`: a fan-out job reports from
        // several threads into one bar.
        struct FanOut;
        impl Job for FanOut {
            type Output = usize;
            fn name(&self) -> String {
                "fan".into()
            }
            fn run(self: Box<Self>, ctx: &JobCtx) -> Result<usize, JobError> {
                let counter = Arc::new(AtomicUsize::new(0));
                std::thread::scope(|scope| {
                    for _ in 0..4 {
                        let counter = Arc::clone(&counter);
                        scope.spawn(move || {
                            for _ in 0..25 {
                                ctx.progress(
                                    counter.fetch_add(1, Ordering::Relaxed),
                                    100,
                                    "worker",
                                );
                            }
                        });
                    }
                });
                Ok(counter.load(Ordering::Relaxed))
            }
        }
        let mut handle = Runner::spawn(FanOut);
        handle.wait();
        assert_eq!(handle.take_output(), Some(100));
    }
}
