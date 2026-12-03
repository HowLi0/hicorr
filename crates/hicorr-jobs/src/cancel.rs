//! Asking a running job to stop.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// A flag a job reads and a caller sets.
///
/// Cheap to clone -- it is one `Arc` -- and the read is a relaxed atomic load,
/// so a job may check it in its innermost loop without measuring the cost.
#[derive(Debug, Clone, Default)]
pub struct Canceller {
    flag: Arc<AtomicBool>,
}

impl Canceller {
    /// A fresh, un-cancelled flag.
    pub fn new() -> Self {
        Canceller::default()
    }

    /// Ask whatever is watching this flag to stop.
    ///
    /// Idempotent, and safe to call from any thread.  It does not wait: the job
    /// stops at its next check, which is why the caller should keep polling the
    /// handle rather than assume the work has already ended.
    pub fn cancel(&self) {
        self.flag.store(true, Ordering::Relaxed);
    }

    /// Whether a stop has been asked for.
    pub fn is_cancelled(&self) -> bool {
        self.flag.load(Ordering::Relaxed)
    }

    /// Clear the flag, for a canceller that is reused.
    pub fn reset(&self) {
        self.flag.store(false, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_new_canceller_is_not_cancelled() {
        assert!(!Canceller::new().is_cancelled());
    }

    #[test]
    fn cancelling_is_visible_through_a_clone() {
        let a = Canceller::new();
        let b = a.clone();
        assert!(!b.is_cancelled());
        a.cancel();
        assert!(b.is_cancelled(), "clones share the flag");
    }

    #[test]
    fn cancelling_twice_is_fine() {
        let c = Canceller::new();
        c.cancel();
        c.cancel();
        assert!(c.is_cancelled());
    }

    #[test]
    fn reset_clears_it() {
        let c = Canceller::new();
        c.cancel();
        c.reset();
        assert!(!c.is_cancelled());
    }

    #[test]
    fn another_thread_can_cancel() {
        let c = Canceller::new();
        let remote = c.clone();
        let t = std::thread::spawn(move || {
            while !remote.is_cancelled() {
                std::hint::spin_loop();
            }
        });
        c.cancel();
        t.join().unwrap();
    }
}
