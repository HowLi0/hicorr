//! The engine: one frame in, one field out.
//!
//! # The frame loop
//!
//! ```text
//!   target frame
//!        │
//!        ├─ 1. region      which POIs are measured this frame
//!        │
//!        ├─ 2. decision    reuse the previous seed, or acquire from scratch?
//!        │
//!        ├─ 3. seed        pyramid cascade, if acquiring from scratch
//!        │
//!        ├─ 4. correlate   FFT-CC (cold) or IC-GN only (warm), CPU or device
//!        │
//!        └─ 5. judge       did it work?  update tracking, latency, budget
//! ```
//!
//! Step 2 is the one that decides the frame rate.  A time series has small
//! frame-to-frame motion by construction, so the previous answer is a seed
//! inside the refinement's basin and the guess stage -- a whole pass over every
//! subset -- can be skipped.  Step 5 is what makes that safe: a seed is an
//! assumption, and the engine checks the assumption every frame rather than
//! assuming the check is unnecessary.
//!
//! # Why the results are borrowed rather than returned by value
//!
//! A 10 000-POI field is about 600 kB.  Handing that back by value every frame
//! at 100 fps is 60 MB/s of memcpy that produces no information, so
//! [`Engine::process`] returns a small [`FrameSummary`] and the field is read
//! through [`Engine::pois`].  The one place the POIs genuinely have to move is
//! into the correlation call, which takes them by value, and they move back
//! out of the report -- so even that is a move and not a copy.

use crate::budget::{FrameBudget, LatencyStats, Overrun};
use crate::error::{EngineError, Result};
use crate::reference::{Accumulation, ReferencePolicy};
use crate::roi::{Roi, RoiPolicy};
use crate::seed::{feasible_levels, pyramid_seed, Seeding};

use hicorr::pipeline::{correlate_2d, Dic2DPlan, Dic2DReport, InitialGuess, StageReport};
use hicorr_core::image::Image2D;
use hicorr_core::poi::{Poi2D, ShapeVector2D};

use std::sync::Arc;
use std::time::{Duration, Instant};

/// Which compute backend to use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum DeviceChoice {
    /// The CPU path, always available.
    Cpu,
    /// The device path, or a hard failure if there is none.
    ///
    /// Distinct from [`DeviceChoice::Auto`] on purpose: a caller who has
    /// validated a pipeline against the device and needs the frame rate should
    /// be told the device is missing, not silently given a slower run whose
    /// numbers look fine.
    Gpu,
    /// The device if one opens, the CPU otherwise.
    #[default]
    Auto,
}

/// What the engine did to acquire the frame it just measured.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Acquisition {
    /// FFT-CC over the full-resolution subset, with no prior knowledge.
    Cold,
    /// A cascade down a pyramid, then a full-resolution refinement.
    Pyramid {
        /// Levels actually used, after clamping to the geometry.
        levels: u32,
        /// The coarsest factor, `2^levels`.
        factor: usize,
    },
    /// The previous frame's answer, reused as the seed.  The steady state.
    Temporal,
    /// Tracking had been lost, so the frame was acquired from scratch.
    ///
    /// Worth distinguishing from [`Acquisition::Cold`] in a log: a run that
    /// re-acquires every few frames is losing track repeatedly, and that is a
    /// problem with the process or the parameters rather than with the machine.
    Reacquired,
}

/// Everything about a frame except the field itself.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameSummary {
    /// Frames the engine has processed, starting at zero.
    pub index: u64,
    /// The region measured.
    pub roi: Roi,
    /// How the frame was acquired.
    pub acquisition: Acquisition,
    /// POIs measured this frame.
    pub measured: usize,
    /// Of those, how many came back with a trustworthy result.
    pub valid: usize,
    /// Mean ZNCC over the measured POIs, with invalid results counted as zero.
    ///
    /// Zeroing the invalid ones rather than skipping them is what makes this a
    /// usable tracking signal: a frame where nine POIs in ten failed would
    /// otherwise report the tenth's excellent ZNCC as the frame's quality.
    pub mean_zncc: f32,
    /// Wall-clock time from the call to the result.
    pub latency: Duration,
    /// Whether the frame missed its budget.
    pub over_budget: bool,
    /// How far past the budget it went, when it did.
    pub overrun: Option<Duration>,
    /// Whether the region selected nothing and the whole field was measured
    /// instead.
    pub roi_fallback: bool,
    /// Whether this frame's target replaced the reference for the frames after
    /// it.
    ///
    /// Reported because it is the one thing about a frame that changes what the
    /// *next* frame's numbers mean: a field measured from a new reference is
    /// only comparable with the ones before it because
    /// [`EnginePolicy::accumulate`] put the offset back, and a caller reading a
    /// jump in the field wants to know whether the cause was the specimen or
    /// the reference.
    pub reference_swapped: bool,
}

/// Lifetime counters.
///
/// Separate from [`LatencyStats`] because these never age out: a re-acquisition
/// count over a shift is a property of the process, and a windowed one would
/// quietly forget a bad start.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EngineStats {
    /// Frames processed.
    pub frames: u64,
    /// Frames acquired from scratch because tracking had been lost.
    pub reacquisitions: u64,
    /// Frames where an overrun suppressed a re-acquisition.
    pub degradations: u64,
    /// Frames where the region selected no POIs and the full field ran instead.
    pub roi_fallbacks: u64,
    /// Frames that missed the budget.
    pub overruns: u64,
}

/// How the engine should behave.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnginePolicy {
    /// Which POIs to measure.
    pub roi: RoiPolicy,
    /// How to acquire a frame that has no seed.
    pub cold: Seeding,
    /// Whether to reuse the previous frame's answer as the seed.
    ///
    /// On by default, and the single most valuable setting here: it removes the
    /// guess stage from the steady state.  Turn it off when the frame-to-frame
    /// motion is large enough that the previous answer is not a seed -- a
    /// stroboscopic setup, or a sequence assembled from unrelated states.
    pub temporal: bool,
    /// Mean ZNCC below which the engine decides it has lost tracking.
    ///
    /// A well-tracked speckle frame sits above 0.95.  This is therefore not a
    /// quality bar but a *loss detector*, and it is set well below the working
    /// range on purpose: the cost of calling a good frame lost is one wasted
    /// re-acquisition, while the cost of calling a lost frame good is a
    /// plausible-looking wrong number in the result.
    pub reacquire_below: f32,
    /// How long a frame is allowed to take.
    pub budget: FrameBudget,
    /// What to do about a frame that misses it.
    pub overrun: Overrun,
    /// How many frames of latency to keep for the percentiles.
    pub stats_window: usize,
    /// When to replace the reference frame with a recent one.
    ///
    /// [`ReferencePolicy::Never`] by default, which is the behaviour the engine
    /// had before this field existed: one reference for the whole run.
    pub reference: ReferencePolicy,
    /// Whether to add the accumulated displacement back into the reported
    /// field after a swap.
    ///
    /// On by default, and it only has an effect once `reference` actually fires
    /// -- with [`ReferencePolicy::Never`] the two settings together are
    /// bit-identical to a run without either.
    ///
    /// Off is the honest choice when the caller *wants* each frame measured from
    /// the nearest reference and is tracking the swaps itself; what it is not is
    /// a way to get comparable numbers out of a run that swaps.
    pub accumulate: bool,
}

impl Default for EnginePolicy {
    fn default() -> Self {
        EnginePolicy {
            roi: RoiPolicy::Full,
            cold: Seeding::Cold,
            temporal: true,
            reacquire_below: 0.7,
            budget: FrameBudget::unlimited(),
            overrun: Overrun::Report,
            stats_window: 512,
            reference: ReferencePolicy::Never,
            accumulate: true,
        }
    }
}

/// Which compute path the engine ended up on.
#[derive(Debug)]
enum Backend {
    Cpu,
    /// A device with the reference frame resident.
    ///
    /// Not a bare `GpuPipeline2D`: the engine is a *series*, so the reference
    /// side belongs to the run rather than to the frame, and the type that
    /// encodes that is the one that uploads it once.  Holding the raw pipeline
    /// here would have meant calling the pair entry point per frame, which
    /// re-sends about 12 bytes per pixel of reference and its gradients every
    /// time -- measured at roughly 2.4 ms per megapixel per frame, more than
    /// the correlation itself.
    #[cfg(feature = "gpu")]
    Gpu(Box<hicorr::pipeline::DeviceSeries2D>),
}

/// The frame loop.
pub struct Engine {
    /// The correlation parameters.  The engine rewrites `initial_guess` per
    /// frame -- see [`Engine::plan`] -- because whether the guess stage runs is
    /// a property of the frame, not of the configuration.
    plan: Dic2DPlan,
    policy: EnginePolicy,
    /// Every POI, measured or not.
    pois: Vec<Poi2D>,
    /// Indices into `pois` for the region being measured this frame.  Reused so
    /// the region path does not allocate in the steady state.
    selected: Vec<usize>,
    /// Scratch for the region path's subset, and where the facade's returned
    /// vector is parked so its allocation is recycled rather than dropped.
    scratch: Vec<Poi2D>,
    /// The stages of the most recent frame, reused across frames.
    stages: Vec<StageReport>,
    reference: Option<Arc<Image2D>>,
    backend: Backend,
    /// Whether `pois` carry a seed worth reusing.
    seeded: bool,
    /// Whether the last frame's quality was acceptable.
    tracking: bool,
    /// One frame of suppressed re-acquisition, set by an overrun under
    /// [`Overrun::Degrade`].
    degraded: bool,
    summary: FrameSummary,
    stats: EngineStats,
    latency: LatencyStats,
    frame: u64,
    /// Whether any frame has been processed at all.
    ///
    /// Separate from `seeded`, which a frame that produced nothing valid
    /// clears.  Without this, the frame *after* a total failure looks like a
    /// first frame -- so the strongest possible loss of tracking would be
    /// reported as a routine cold start, and a run that lost track on every
    /// other frame would show no re-acquisitions at all.
    ever_ran: bool,
    /// How far the run's original reference is from the one in use, per POI.
    ///
    /// Empty of meaning until a swap happens: see [`crate::reference`].
    accumulated: Accumulation,
    /// Frames measured against the reference currently installed.
    since_reference: usize,
}

impl Engine {
    /// Open an engine over a POI set.
    ///
    /// The reference is set separately, with [`Engine::set_reference`], because
    /// a time series has exactly one reference for its whole life -- uploading
    /// it per frame would move the same bytes a hundred times a second for no
    /// reason.
    pub fn open(
        plan: Dic2DPlan,
        policy: EnginePolicy,
        pois: Vec<Poi2D>,
        device: DeviceChoice,
    ) -> Result<Self> {
        let backend = Self::open_backend(device, &plan)?;
        let window = policy.stats_window;
        let accumulated = Accumulation::new(pois.len());
        Ok(Engine {
            plan,
            policy,
            pois,
            selected: Vec::new(),
            scratch: Vec::new(),
            stages: Vec::new(),
            reference: None,
            backend,
            seeded: false,
            tracking: false,
            degraded: false,
            summary: FrameSummary {
                index: 0,
                roi: Roi::new(0, 0, 0, 0),
                acquisition: Acquisition::Cold,
                measured: 0,
                valid: 0,
                mean_zncc: 0.0,
                latency: Duration::ZERO,
                over_budget: false,
                overrun: None,
                roi_fallback: false,
                reference_swapped: false,
            },
            stats: EngineStats::default(),
            latency: LatencyStats::new(window),
            frame: 0,
            ever_ran: false,
            accumulated,
            since_reference: 0,
        })
    }

    /// Choose the back end for a plan.
    ///
    /// The plan is consulted only for [`DeviceChoice::Auto`], and that is the
    /// whole difference between it and [`DeviceChoice::Gpu`]: the device path
    /// enforces three restrictions on a plan (see
    /// [`Dic2DPlan::device_conflict`]) and refuses a plan that breaks them. So
    /// "the device if one opens, the CPU otherwise" has to mean "the device if
    /// one opens *and this plan can run on it*", or a caller who asked for a
    /// preference gets a run that fails on its first frame -- which is not the
    /// fallback the variant promises, and is a worse outcome than the CPU.
    ///
    /// Resolved here, before a device is opened, rather than after: opening one
    /// costs about a hundred milliseconds of driver work, and paying that to
    /// then throw the device away would make `Auto` slower than `Cpu`.
    fn open_backend(device: DeviceChoice, plan: &Dic2DPlan) -> Result<Backend> {
        // Without the feature there is no device to choose between, so the plan
        // cannot change the answer and the two arms below do not read it.
        #[cfg(not(feature = "gpu"))]
        let _ = plan;

        match device {
            DeviceChoice::Cpu => Ok(Backend::Cpu),
            // Opened through the device crate rather than through
            // `DeviceSeries2D::open`, so that a missing device stays a
            // `GpuError::Unavailable` and reaches the caller as
            // `EngineError::Device` -- the variant that exists for exactly this
            // distinction.  The facade's own error type flattens it.
            #[cfg(feature = "gpu")]
            DeviceChoice::Gpu => {
                let mut d = hicorr_gpu::GpuPipeline2D::new()?;
                // Paid here, not inside the first frame: it is a one-time
                // ~100 ms of driver work, and leaving it in the loop would
                // make the first frame's latency a number about the driver
                // rather than about the process.
                d.warm_up()?;
                Ok(Backend::Gpu(Box::new(
                    hicorr::pipeline::DeviceSeries2D::from_device(d),
                )))
            }
            #[cfg(feature = "gpu")]
            DeviceChoice::Auto if plan.device_conflict().is_some() => Ok(Backend::Cpu),
            #[cfg(feature = "gpu")]
            DeviceChoice::Auto => match hicorr_gpu::GpuPipeline2D::new() {
                Ok(mut d) => match d.warm_up() {
                    // A device that opens but cannot warm up is not usable, and
                    // falling back is better than failing: the caller asked for
                    // "prefer the device", not "require it".
                    Ok(_) => Ok(Backend::Gpu(Box::new(
                        hicorr::pipeline::DeviceSeries2D::from_device(d),
                    ))),
                    Err(_) => Ok(Backend::Cpu),
                },
                Err(_) => Ok(Backend::Cpu),
            },
            #[cfg(not(feature = "gpu"))]
            DeviceChoice::Gpu => Err(EngineError::Configuration(
                "the device was required, but this build has no device code in it".into(),
            )),
            #[cfg(not(feature = "gpu"))]
            DeviceChoice::Auto => Ok(Backend::Cpu),
        }
    }

    /// Set the reference frame.
    ///
    /// # What this resets, and why it is not a "re-acquisition"
    ///
    /// The POIs' displacements were measured against the previous reference, so
    /// against a new one they mean something different and every seed is
    /// invalid.  Clearing `ever_ran` along with them is the deliberate part: a
    /// new reference *starts a new series*, and reporting the next frame as a
    /// [`Acquisition::Reacquired`] would put a loss of tracking in the log that
    /// never happened.  Nothing was lost; the measurement restarted.
    ///
    /// The frame counter and the latency window are *not* reset, because they
    /// describe the run rather than the series.
    ///
    /// # Why this returns a `Result` on a device
    ///
    /// On the device path this is where the reference side is *uploaded*: the
    /// image, the gradients computed from it, and the target-independent setup
    /// the two stages need.  That is a real operation which can fail -- an
    /// image too large for the device, a lost context -- and the alternative,
    /// deferring it to the first frame, would put it inside the first frame's
    /// measured latency, where it would read as a slow frame rather than as a
    /// setup cost.
    ///
    /// # Errors
    ///
    /// Fails if the device refuses the upload.  On the CPU path this cannot
    /// fail; it returns `Ok` for every image the engine will accept.
    pub fn set_reference(&mut self, reference: Arc<Image2D>) -> Result<&mut Self> {
        // The field the caller can read is measured from the *old* reference;
        // against a new one it means something different, so the accumulated
        // offset is taken back off before it is forgotten.  Doing it in the
        // other order would leave the offsets subtracted from a field that no
        // longer has them added, and every POI would be wrong by the distance
        // the run had travelled.
        let Engine {
            pois, accumulated, ..
        } = self;
        accumulated.remove_from(pois);

        self.install_reference(reference)?;
        self.seeded = false;
        self.tracking = false;
        self.degraded = false;
        self.ever_ran = false;
        self.accumulated.clear();
        self.since_reference = 0;
        Ok(self)
    }

    /// Put `reference` in place, including on the device.
    ///
    /// Split out of [`Engine::set_reference`] because the automatic swap in
    /// [`Engine::process`] needs the upload without the "this is a new series,
    /// forget the accumulation" part -- there the accumulation is the whole
    /// point.  On failure nothing has changed: the device is the only thing
    /// that can refuse, and it refuses before `self.reference` is touched.
    fn install_reference(&mut self, reference: Arc<Image2D>) -> Result<()> {
        #[cfg(feature = "gpu")]
        if let Backend::Gpu(series) = &mut self.backend {
            series.set_reference(Arc::clone(&reference))?;
        }
        self.reference = Some(reference);
        Ok(())
    }

    /// Whether a reference has been set.
    pub fn has_reference(&self) -> bool {
        self.reference.is_some()
    }

    /// Process one target frame.
    ///
    /// Returns a small summary; the field itself is read through
    /// [`Engine::pois`].
    pub fn process(&mut self, target: Arc<Image2D>) -> Result<FrameSummary> {
        let reference = self.reference.clone().ok_or_else(|| {
            EngineError::Configuration(
                "set_reference must be called before the first frame".to_string(),
            )
        })?;
        let started = Instant::now();

        // --- 0. put the field back on the current reference ------------------
        // What the caller read after the last frame was measured from the
        // *series* reference.  The correlation needs it measured from the one
        // in use, so the offset goes back off here and on again on the way out.
        self.uncompensate();

        // --- 1. the region -------------------------------------------------
        let roi = self.policy.roi.resolve(&self.pois, reference.dims());
        let mut roi_fallback = false;
        self.selected.clear();
        for (i, p) in self.pois.iter().enumerate() {
            if roi.contains(p.location.x, p.location.y) {
                self.selected.push(i);
            }
        }
        // A region that selects nothing is a configuration mistake -- a box
        // drawn over empty space, or a `Fixed` region the grid has moved out of
        // -- and honouring it would stop the pipeline dead with no way to
        // recover, since the next frame would have nothing valid to track from
        // either.  Measuring the whole field instead is slower and recoverable.
        let measure_all = self.selected.is_empty() || self.selected.len() == self.pois.len();
        if self.selected.is_empty() && !self.pois.is_empty() {
            roi_fallback = true;
            self.stats.roi_fallbacks += 1;
        }

        // --- 2. how to acquire ---------------------------------------------
        // "Tracking was lost" is about whether there is a previous frame to
        // have lost it, not about whether a usable seed survived -- a frame
        // that produced nothing valid is the strongest loss there is.
        let lost = self.ever_ran && !self.tracking;
        // The one case where an overrun buys a frame by keeping a doubtful seed
        // -- see `Overrun::Degrade`.  It needs a seed to keep, so a frame whose
        // refinement produced nothing cannot be degraded; there is nothing left
        // to refine from.
        let suppress = lost && self.degraded && self.seeded;
        let temporal = self.policy.temporal && self.seeded && !(lost && !suppress);
        // Everything that is not reusing a seed is acquiring one, and the two
        // are exact complements.  Deriving this the other way round -- from
        // "is a seed needed" rather than "is a seed used" -- silently leaves
        // `initial_guess` at `None` when temporal seeding is switched off, so
        // the guess stage is skipped while the frame is still *reported* as
        // cold.  A measurement that says cold and runs warm is worse than
        // either.
        let reacquire = !temporal;
        let levels = match self.policy.cold {
            Seeding::Cold => 0,
            Seeding::Pyramid { levels } => {
                feasible_levels(reference.dims(), self.plan.subset_radius, levels)
            }
        };

        let acquisition = if temporal {
            Acquisition::Temporal
        } else if lost {
            // Reported ahead of `Pyramid` when both apply: that tracking was
            // lost is the operationally important fact, and which cold strategy
            // the re-acquisition used is a policy the caller configured.
            Acquisition::Reacquired
        } else if levels > 0 {
            Acquisition::Pyramid {
                levels,
                factor: 1usize << levels,
            }
        } else {
            Acquisition::Cold
        };

        // --- 3. seed, unless we are reusing one ----------------------------
        let mut from_pyramid = false;
        if reacquire {
            if self.ever_ran {
                // Start over.  A stale seed is not neutral here: FFT-CC offsets
                // the target window by the POI's current displacement, so a
                // large wrong seed can push that window off the image and get
                // the POI skipped before the search has run at all -- the
                // re-acquisition would then fail for a reason that has nothing
                // to do with the data.
                //
                // Gated on `ever_ran` so that a caller who seeded frame zero
                // from an analytical model or a previous measurement keeps that
                // estimate: on the first frame it is a deliberate input, not a
                // leftover.
                for p in self.pois.iter_mut() {
                    p.deformation = ShapeVector2D::ZERO;
                }
            }
            if levels > 0 {
                pyramid_seed(&reference, &target, &mut self.pois, levels, &self.plan)?;
                from_pyramid = true;
            }
        }
        // The guess stage runs only when nothing else produced a seed.  A
        // pyramid cascade *is* the guess stage, just spread over several
        // resolutions, so it replaces FFT-CC rather than preceding it.
        self.plan.initial_guess = if reacquire && !from_pyramid {
            InitialGuess::Fftcc
        } else {
            InitialGuess::None
        };

        // --- 4. correlate ---------------------------------------------------
        let work = if measure_all {
            std::mem::take(&mut self.pois)
        } else {
            let mut w = std::mem::take(&mut self.scratch);
            w.clear();
            w.extend(self.selected.iter().map(|&i| self.pois[i]));
            w
        };
        let report = self.correlate(reference, &target, work)?;

        if measure_all {
            self.pois = report.pois;
        } else {
            // The facade returns the POIs in the order they were given, which
            // is what makes an index-for-index write-back valid.
            debug_assert_eq!(report.pois.len(), self.selected.len());
            for (&slot, p) in self.selected.iter().zip(report.pois.iter()) {
                self.pois[slot] = *p;
            }
            // Recycle the allocation rather than dropping it; the next frame
            // wants exactly this buffer again.
            self.scratch = report.pois;
        }
        self.stages.clear();
        self.stages.extend(report.stages);

        // --- 5. judge -------------------------------------------------------
        let mut measured = 0usize;
        let mut valid = 0usize;
        let mut zncc_sum = 0.0f32;
        if measure_all {
            for p in &self.pois {
                measured += 1;
                valid += p.is_valid() as usize;
                zncc_sum += p.result.zncc.max(0.0);
            }
        } else {
            for &i in &self.selected {
                let p = &self.pois[i];
                measured += 1;
                valid += p.is_valid() as usize;
                zncc_sum += p.result.zncc.max(0.0);
            }
        }
        let mean_zncc = if measured == 0 {
            0.0
        } else {
            zncc_sum / measured as f32
        };

        if suppress {
            self.stats.degradations += 1;
        } else if lost {
            self.stats.reacquisitions += 1;
        }
        self.tracking = valid > 0 && mean_zncc >= self.policy.reacquire_below;
        self.seeded = valid > 0;
        self.degraded = false;
        self.ever_ran = true;

        let latency = started.elapsed();
        let overrun = self.policy.budget.overrun(latency);
        let over_budget = overrun.is_some();
        self.latency.record(latency, over_budget);
        if over_budget {
            self.stats.overruns += 1;
            if self.policy.overrun == Overrun::Degrade {
                self.degraded = true;
            }
        }

        // --- 6. the reference -----------------------------------------------
        // A swap makes the *next* frame's field relative to a different image,
        // so the offset is recorded before the field is handed out -- which is
        // what keeps a long run's numbers comparable with its first frame.
        self.since_reference += 1;
        let reference_swapped = self
            .policy
            .reference
            .should_swap(self.since_reference, mean_zncc);
        if reference_swapped {
            // Cloning the `Arc`, not the image: the frame the caller handed in
            // is the frame the next one is measured against, and an `Image2D`
            // is megabytes.
            self.swap_reference(Arc::clone(&target))?;
        }
        self.compensate();

        self.frame += 1;
        self.stats.frames += 1;
        self.summary = FrameSummary {
            index: self.frame - 1,
            roi,
            acquisition,
            measured,
            valid,
            mean_zncc,
            latency,
            over_budget,
            overrun,
            roi_fallback,
            reference_swapped,
        };
        Ok(self.summary)
    }

    /// Whether the reported field is currently offset from the raw one.
    #[inline]
    fn compensating(&self) -> bool {
        self.policy.accumulate && !self.accumulated.is_zero()
    }

    /// Take the accumulation back off the field the caller last read.
    fn uncompensate(&mut self) {
        if !self.compensating() {
            return;
        }
        let Engine {
            pois, accumulated, ..
        } = self;
        accumulated.remove_from(pois);
    }

    /// Put the accumulation onto the field the caller is about to read.
    fn compensate(&mut self) {
        if !self.compensating() {
            return;
        }
        let Engine {
            pois, accumulated, ..
        } = self;
        accumulated.add_to(pois);
    }

    /// Decide whether this frame's target becomes the next frame's reference.
    ///
    /// # Why it is judged after the frame is measured
    ///
    /// Because both policies that can fire read this frame's quality --
    /// [`ReferencePolicy::Below`] reads it directly, and
    /// [`ReferencePolicy::Every`] counts frames, which is only meaningful once
    /// the frame has happened.
    ///
    /// # What a swap has to leave behind
    ///
    /// The field goes from "measured from the old reference" to "measured from
    /// this frame", so the distance the old reference is away from this one --
    /// which is this frame's own field -- is folded into the accumulation and
    /// the raw displacements are cleared.  Clearing them is what makes the
    /// reported number come out right: the reported field is
    /// `raw + accumulated`, and leaving the old reference's 6 px in `raw` while
    /// the accumulation also holds 6 would report 12.
    ///
    /// # Why the seed is dropped but the tracking verdict is not
    ///
    /// `seeded` is cleared because the displacements describe a reference that
    /// is no longer in use, and reusing one as the next frame's seed would
    /// place the search window a whole displacement away from where the
    /// material is.  `tracking` is *kept*, because it is a fact about the frame
    /// that was just measured: a `Below` swap fires precisely because tracking
    /// was lost, and the next frame should be reported as
    /// [`Acquisition::Reacquired`] for the same reason any other lost frame is.
    ///
    /// # Why the device upload comes first
    ///
    /// Because it is the only step that can fail.  Attempting it before
    /// anything is recorded means a refused reference leaves the engine exactly
    /// as it was -- old reference installed, offsets untouched -- instead of
    /// half-swapped.
    fn swap_reference(&mut self, target: Arc<Image2D>) -> Result<()> {
        self.install_reference(target)?;

        if self.policy.accumulate {
            let Engine {
                pois, accumulated, ..
            } = self;
            accumulated.record(pois);
            for poi in pois.iter_mut() {
                poi.deformation = ShapeVector2D::ZERO;
            }
        }
        // Without the compensation the field stays as it was measured, which
        // is the setting's meaning: relative to whatever reference was in use
        // at the time.  The stale seed is cleared by the next frame's own
        // "acquiring from scratch clears the previous answer" step, which
        // `ever_ran` still gates on.

        self.seeded = false;
        self.since_reference = 0;
        Ok(())
    }

    /// Hand the POIs to the chosen backend.
    ///
    /// The device arm does not take `reference`: a series has exactly one, and
    /// it was uploaded by [`Engine::set_reference`].  Passing it again would be
    /// passing something the device already holds.
    ///
    /// `target` is borrowed rather than taken because the reference policy may
    /// need the very same frame afterwards, to become the next reference.  A
    /// clone at the call site would be an atomic increment on every frame of a
    /// run that almost never swaps.
    fn correlate(
        &mut self,
        reference: Arc<Image2D>,
        target: &Arc<Image2D>,
        pois: Vec<Poi2D>,
    ) -> Result<Dic2DReport> {
        let plan = &self.plan;
        match &mut self.backend {
            Backend::Cpu => Ok(correlate_2d(reference, Arc::clone(target), pois, plan)?),
            #[cfg(feature = "gpu")]
            Backend::Gpu(series) => Ok(series.correlate(Arc::clone(target), pois, plan)?),
        }
    }

    // --- accessors --------------------------------------------------------

    /// The POIs, with the most recent frame's results merged in.
    ///
    /// POIs outside the region keep their previous result, so a caller that
    /// needs to know which were measured this frame should test the region
    /// from [`Engine::summary`] rather than reading the field.
    pub fn pois(&self) -> &[Poi2D] {
        &self.pois
    }

    /// The POIs, mutably -- for setting up the grid, or for seeding frame zero
    /// from an external estimate.
    pub fn pois_mut(&mut self) -> &mut Vec<Poi2D> {
        &mut self.pois
    }

    /// The stages of the most recent frame.
    pub fn stages(&self) -> &[StageReport] {
        &self.stages
    }

    /// The most recent frame's summary.
    pub fn summary(&self) -> FrameSummary {
        self.summary
    }

    /// Lifetime counters.
    pub fn stats(&self) -> EngineStats {
        self.stats
    }

    /// Latency percentiles over the recent window.
    pub fn latency(&self) -> &LatencyStats {
        &self.latency
    }

    /// The correlation parameters.
    ///
    /// Note that `initial_guess` here is whatever the last frame set it to,
    /// because the engine decides per frame whether the guess stage runs.  It
    /// is a live field, not a configuration input; set it and the next frame
    /// will overwrite it.
    pub fn plan(&self) -> &Dic2DPlan {
        &self.plan
    }

    /// The policy in force.
    pub fn policy(&self) -> &EnginePolicy {
        &self.policy
    }

    /// Replace the policy.  Takes effect on the next frame.
    ///
    /// Resets the latency window, because mixing the latencies of two different
    /// workloads produces a percentile that describes neither.
    pub fn set_policy(&mut self, policy: EnginePolicy) {
        if policy.stats_window != self.policy.stats_window {
            self.latency = LatencyStats::new(policy.stats_window);
        } else {
            self.latency.reset_window();
        }
        self.policy = policy;
    }

    /// Whether the engine is on the device path.
    pub fn on_device(&self) -> bool {
        match self.backend {
            Backend::Cpu => false,
            #[cfg(feature = "gpu")]
            Backend::Gpu(_) => true,
        }
    }

    /// A human-readable name for the backend.
    pub fn backend_name(&self) -> &'static str {
        match self.backend {
            Backend::Cpu => "cpu",
            #[cfg(feature = "gpu")]
            Backend::Gpu(_) => "device",
        }
    }

    /// How many times the device path has sent the reference frame, or `None`
    /// on the CPU path.
    ///
    /// One for a whole series, however many frames it runs, and one more each
    /// time [`Engine::set_reference`] is called.  Exposed because it is the
    /// entire difference between the two device entry points and nothing else
    /// can see it: a run that re-sent the reference per frame would produce the
    /// same numbers, be slower, and look identical in every timing a busy
    /// machine can give.
    pub fn device_reference_uploads(&self) -> Option<usize> {
        match &self.backend {
            Backend::Cpu => None,
            #[cfg(feature = "gpu")]
            Backend::Gpu(series) => Some(series.device().reference_uploads()),
        }
    }

    /// How many times the device path has sent the guess stage's copy of the
    /// target, or `None` on the CPU path.
    ///
    /// The sibling of [`Engine::device_reference_uploads`], and exposed for the
    /// same reason.  A frame that reuses the previous frame's answer as its seed
    /// does not run the guess stage, and the target copy that stage would have
    /// read is then not uploaded -- four bytes per pixel that never cross the
    /// bus.  That is a claim about traffic, and traffic is invisible in the
    /// answer: the field is identical either way, and on a machine that is not
    /// idle a stopwatch will not separate them.
    pub fn device_guess_target_uploads(&self) -> Option<usize> {
        match &self.backend {
            Backend::Cpu => None,
            #[cfg(feature = "gpu")]
            Backend::Gpu(series) => Some(series.device().guess_target_uploads()),
        }
    }
}

impl std::fmt::Debug for Engine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Engine")
            .field("backend", &self.backend_name())
            .field("pois", &self.pois.len())
            .field("frames", &self.stats.frames)
            .field("seeded", &self.seeded)
            .field("tracking", &self.tracking)
            .field("summary", &self.summary)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hicorr_core::poi::grid_poi_2d;
    use hicorr_dic::testutil::{speckle_seeded, translate_subpixel};

    const W: usize = 320;
    const H: usize = 240;

    fn reference() -> Arc<Image2D> {
        Arc::new(speckle_seeded(W, H, 5))
    }

    /// A target at a known shift.
    fn shifted(reference: &Image2D, u: f32, v: f32) -> Arc<Image2D> {
        Arc::new(translate_subpixel(reference, u, v).unwrap())
    }

    /// An image with no relationship to the reference at all, for forcing a
    /// loss of tracking.
    fn unrelated() -> Arc<Image2D> {
        Arc::new(speckle_seeded(W, H, 999))
    }

    fn grid() -> Vec<Poi2D> {
        grid_poi_2d(60.0, 260.0, 40.0, 60.0, 180.0, 40.0)
    }

    fn engine(policy: EnginePolicy) -> Engine {
        let mut e = Engine::open(
            Dic2DPlan::with_subset(16, 16),
            policy,
            grid(),
            DeviceChoice::Cpu,
        )
        .unwrap();
        e.set_reference(reference()).unwrap();
        e
    }

    fn mean_u(engine: &Engine) -> f32 {
        let valid: Vec<f32> = engine
            .pois()
            .iter()
            .filter(|p| p.is_valid())
            .map(|p| p.deformation.u)
            .collect();
        assert!(!valid.is_empty(), "no POI came back valid");
        valid.iter().sum::<f32>() / valid.len() as f32
    }

    /// The stage names of the most recent frame, for asserting on what ran.
    fn stages(engine: &Engine) -> Vec<&'static str> {
        engine.stages().iter().map(|s| s.stage).collect()
    }

    #[test]
    fn a_frame_reported_cold_really_ran_the_guess_stage() {
        // The bug this pins: with temporal seeding switched off, the plan's
        // `initial_guess` was left at `None`, so the guess stage was skipped
        // while the frame was still *reported* as cold.  A measurement that
        // says one thing and does another is worse than either, because it
        // makes every comparison of the two paths meaningless.
        //
        // So the assertion is on the stage table -- the evidence -- and not on
        // the label.
        let mut e = engine(EnginePolicy {
            temporal: false,
            ..EnginePolicy::default()
        });
        let r = e.reference.clone().unwrap();
        let t = shifted(&r, 3.4, -2.1);

        let first = e.process(Arc::clone(&t)).unwrap();
        assert_eq!(first.acquisition, Acquisition::Cold);
        assert!(
            stages(&e).contains(&"fftcc"),
            "the first frame should have guessed: {:?}",
            stages(&e)
        );

        let second = e.process(Arc::clone(&t)).unwrap();
        assert_eq!(second.acquisition, Acquisition::Cold);
        assert!(
            stages(&e).contains(&"fftcc"),
            "frame 1 reported cold but skipped the guess stage: {:?}",
            stages(&e)
        );
    }

    #[test]
    fn a_temporal_frame_really_skipped_the_guess_stage() {
        // The other half: the saving is real, not just a label.
        let mut e = engine(EnginePolicy::default());
        let r = e.reference.clone().unwrap();
        let t = shifted(&r, 3.4, -2.1);

        e.process(Arc::clone(&t)).unwrap();
        let s = e.process(Arc::clone(&t)).unwrap();

        assert_eq!(s.acquisition, Acquisition::Temporal);
        assert!(
            !stages(&e).contains(&"fftcc"),
            "a temporal frame ran the guess stage anyway: {:?}",
            stages(&e)
        );
        assert!(
            stages(&e).contains(&"icgn1"),
            "no refinement ran: {:?}",
            stages(&e)
        );
    }

    #[test]
    fn a_reference_must_be_set_before_the_first_frame() {
        let mut e = Engine::open(
            Dic2DPlan::with_subset(16, 16),
            EnginePolicy::default(),
            grid(),
            DeviceChoice::Cpu,
        )
        .unwrap();
        let err = e.process(Arc::new(Image2D::new(W, H))).unwrap_err();
        assert!(
            matches!(err, EngineError::Configuration(_)),
            "expected a configuration error, got {err:?}"
        );
    }

    #[test]
    fn the_first_frame_is_acquired_cold_and_measures_the_known_shift() {
        let mut e = engine(EnginePolicy::default());
        let target = shifted(&e.reference.clone().unwrap(), 3.4, -2.1);
        let s = e.process(target).unwrap();

        assert_eq!(s.index, 0);
        assert_eq!(s.acquisition, Acquisition::Cold, "there is no seed yet");
        assert_eq!(s.measured, e.pois().len());
        assert!(s.valid > 0);
        assert!((mean_u(&e) - 3.4).abs() < 0.05, "mean u = {}", mean_u(&e));
    }

    #[test]
    fn the_second_frame_reuses_the_previous_answer() {
        let mut e = engine(EnginePolicy::default());
        let r = e.reference.clone().unwrap();
        let t = shifted(&r, 3.4, -2.1);

        e.process(Arc::clone(&t)).unwrap();
        let s = e.process(Arc::clone(&t)).unwrap();

        assert_eq!(
            s.acquisition,
            Acquisition::Temporal,
            "a tracked frame should not re-run the guess stage"
        );
        // And the answer must not have moved: seeding is an optimisation, so
        // turning it on must not change the result.
        assert!((mean_u(&e) - 3.4).abs() < 0.05, "mean u = {}", mean_u(&e));
    }

    #[test]
    fn turning_temporal_seeding_off_makes_every_frame_cold() {
        let policy = EnginePolicy {
            temporal: false,
            ..EnginePolicy::default()
        };
        let mut e = engine(policy);
        let r = e.reference.clone().unwrap();
        let t = shifted(&r, 3.4, -2.1);

        e.process(Arc::clone(&t)).unwrap();
        let s = e.process(Arc::clone(&t)).unwrap();
        assert_eq!(s.acquisition, Acquisition::Cold);
    }

    #[test]
    fn temporal_seeding_does_not_change_the_answer() {
        // The invariant that makes the optimisation safe: with and without it,
        // the field is the same.  A seeding bug that "only" moved the answer by
        // a hundredth of a pixel would be invisible in a timing table and
        // decisive in a strain field.
        let r = reference();
        let t = shifted(&r, 3.4, -2.1);

        let mut warm = engine(EnginePolicy::default());
        warm.set_reference(Arc::clone(&r)).unwrap();
        warm.process(Arc::clone(&t)).unwrap();
        warm.process(Arc::clone(&t)).unwrap();

        let mut cold = engine(EnginePolicy {
            temporal: false,
            ..EnginePolicy::default()
        });
        cold.set_reference(Arc::clone(&r)).unwrap();
        cold.process(Arc::clone(&t)).unwrap();
        cold.process(Arc::clone(&t)).unwrap();

        let worst = warm
            .pois()
            .iter()
            .zip(cold.pois().iter())
            .map(|(a, b)| (a.deformation.u - b.deformation.u).abs())
            .fold(0.0f32, f32::max);
        assert!(worst < 1e-3, "max |Δu| between the two paths = {worst:.3e}");
    }

    #[test]
    fn losing_tracking_is_detected_and_the_next_frame_re_acquires() {
        let mut e = engine(EnginePolicy::default());
        let r = e.reference.clone().unwrap();

        // A good frame, so the engine has a seed it trusts.
        let good = shifted(&r, 3.4, -2.1);
        e.process(Arc::clone(&good)).unwrap();
        assert!(e.tracking, "a clean frame should leave the engine tracking");

        // A frame with no relationship to the reference: the temporal seed is
        // now actively wrong, so the refinement converges to nothing.
        let lost = e.process(unrelated()).unwrap();
        assert!(
            lost.mean_zncc < 0.7,
            "an unrelated frame reported mean ZNCC {:.3}",
            lost.mean_zncc
        );
        assert!(!e.tracking, "the engine should have noticed");
        assert_eq!(
            e.stats().reacquisitions,
            0,
            "the loss is seen, not yet acted on"
        );

        // The next frame must acquire from scratch, and must find the shift
        // again -- which it can only do if the stale seed was cleared.
        let recovered = e.process(Arc::clone(&good)).unwrap();
        assert_eq!(recovered.acquisition, Acquisition::Reacquired);
        assert!(recovered.valid > 0, "re-acquisition found nothing");
        assert!((mean_u(&e) - 3.4).abs() < 0.05, "mean u = {}", mean_u(&e));
        assert_eq!(e.stats().reacquisitions, 1);
    }

    #[test]
    fn a_degrading_policy_suppresses_one_re_acquisition_after_an_overrun() {
        // `reacquire_below` above any achievable ZNCC, so every good frame is
        // judged to have lost tracking.  That isolates the *policy* difference
        // from the mechanism that detects a loss, which is tested separately --
        // and it keeps this test deterministic, since it no longer depends on
        // exactly how a decorrelated frame fails.
        let policy = EnginePolicy {
            reacquire_below: 1.1,
            budget: FrameBudget::from_period(Duration::from_nanos(1)),
            overrun: Overrun::Degrade,
            ..EnginePolicy::default()
        };
        let mut e = engine(policy);
        let r = e.reference.clone().unwrap();
        let t = shifted(&r, 3.4, -2.1);

        // Frame 0: cold, and it overruns, which arms the degraded state.
        let first = e.process(Arc::clone(&t)).unwrap();
        assert_eq!(first.acquisition, Acquisition::Cold);
        assert!(first.over_budget);

        // Frame 1: tracking is (by construction) considered lost, and the
        // overrun suppresses the re-acquisition to save the frame time.
        let second = e.process(Arc::clone(&t)).unwrap();
        assert_eq!(
            second.acquisition,
            Acquisition::Temporal,
            "the re-acquisition should have been suppressed"
        );
        assert_eq!(e.stats().degradations, 1);
        assert_eq!(e.stats().reacquisitions, 0);
    }

    #[test]
    fn a_reporting_policy_always_re_acquires() {
        // The same sequence with the other policy, so the difference between
        // the two tests is the policy and nothing else.
        let policy = EnginePolicy {
            reacquire_below: 1.1,
            budget: FrameBudget::from_period(Duration::from_nanos(1)),
            overrun: Overrun::Report,
            ..EnginePolicy::default()
        };
        let mut e = engine(policy);
        let r = e.reference.clone().unwrap();
        let t = shifted(&r, 3.4, -2.1);

        e.process(Arc::clone(&t)).unwrap();
        let second = e.process(Arc::clone(&t)).unwrap();

        assert_eq!(second.acquisition, Acquisition::Reacquired);
        assert_eq!(e.stats().reacquisitions, 1);
        assert_eq!(e.stats().degradations, 0);
    }

    #[test]
    fn a_degrading_policy_cannot_suppress_a_re_acquisition_with_no_seed() {
        // When the last frame produced nothing valid there is no seed to keep
        // refining from, so the re-acquisition has to happen whatever the
        // policy says.  Degradation trades accuracy for time; it cannot trade
        // away the absence of data.
        let policy = EnginePolicy {
            budget: FrameBudget::from_period(Duration::from_nanos(1)),
            overrun: Overrun::Degrade,
            ..EnginePolicy::default()
        };
        let mut e = engine(policy);
        let r = e.reference.clone().unwrap();

        e.process(shifted(&r, 3.4, -2.1)).unwrap();
        e.process(unrelated()).unwrap();
        let recovered = e.process(shifted(&r, 3.4, -2.1)).unwrap();

        assert_eq!(recovered.acquisition, Acquisition::Reacquired);
        assert_eq!(e.stats().reacquisitions, 1);
        assert_eq!(e.stats().degradations, 0);
    }

    #[test]
    fn the_budget_is_reported_rather_than_enforced() {
        let policy = EnginePolicy {
            budget: FrameBudget::from_period(Duration::from_nanos(1)),
            ..EnginePolicy::default()
        };
        let mut e = engine(policy);
        let r = e.reference.clone().unwrap();
        let s = e.process(shifted(&r, 3.4, -2.1)).unwrap();

        assert!(s.over_budget);
        assert!(s.overrun.unwrap() > Duration::ZERO);
        assert_eq!(e.stats().overruns, 1);
        // Reported, but the frame was still measured: a missed budget is not a
        // reason to throw a result away.
        assert!(s.valid > 0);
    }

    #[test]
    fn a_region_measures_only_the_pois_inside_it() {
        let policy = EnginePolicy {
            roi: RoiPolicy::Fixed(Roi::new(0, 0, 160, 240)),
            ..EnginePolicy::default()
        };
        let mut e = engine(policy);
        let r = e.reference.clone().unwrap();
        let s = e.process(shifted(&r, 3.4, -2.1)).unwrap();

        let inside = e.pois().iter().filter(|p| p.location.x < 160.0).count();
        assert!(
            inside > 0 && inside < e.pois().len(),
            "the grid should straddle the region"
        );
        assert_eq!(s.measured, inside, "measured count should be the region's");
        assert!(!s.roi_fallback);
        // And the POIs outside keep their previous (unset) result rather than
        // being given the inside's.
        let outside_valid = e
            .pois()
            .iter()
            .filter(|p| p.location.x >= 160.0)
            .filter(|p| p.is_valid())
            .count();
        assert_eq!(outside_valid, 0);
    }

    #[test]
    fn a_region_that_selects_nothing_falls_back_to_the_whole_field() {
        // A box over empty space.  Honouring it would measure nothing, forever,
        // with no way back.
        let policy = EnginePolicy {
            roi: RoiPolicy::Fixed(Roi::new(0, 0, 5, 5)),
            ..EnginePolicy::default()
        };
        let mut e = engine(policy);
        let r = e.reference.clone().unwrap();
        let s = e.process(shifted(&r, 3.4, -2.1)).unwrap();

        assert!(s.roi_fallback);
        assert_eq!(s.measured, e.pois().len());
        assert!(
            s.valid > 0,
            "the fallback should actually measure something"
        );
        assert_eq!(e.stats().roi_fallbacks, 1);
    }

    #[test]
    fn a_tracked_region_follows_the_specimen() {
        let policy = EnginePolicy {
            roi: RoiPolicy::Tracked { margin: 8 },
            ..EnginePolicy::default()
        };
        let mut e = engine(policy);
        let r = e.reference.clone().unwrap();
        let s = e.process(shifted(&r, 3.4, -2.1)).unwrap();

        // The first frame has no valid POIs to track from, so the policy falls
        // back to the full image -- which is the conservative direction.
        assert_eq!(s.roi, Roi::full(W, H));

        // The second frame has them, so the region is the grid's extent, plus
        // where it moved to, plus the margin.
        let s2 = e.process(shifted(&r, 3.4, -2.1)).unwrap();
        assert!(!s2.roi_fallback);
        // The grid's left edge is x = 60 and the margin is 8, so the region's
        // left edge should be 52 -- allowing a pixel either way for the
        // measured displacement rounding.
        assert!(
            (52..=54).contains(&s2.roi.x0),
            "the region should start at the grid less the margin: {:?}",
            s2.roi
        );
        // It has to contain the whole grid, at both ends of the motion.
        assert!(
            s2.roi.x1 >= 260 && s2.roi.y1 >= 180,
            "grid not contained: {:?}",
            s2.roi
        );
        assert!(s2.roi.y0 <= 60, "grid not contained: {:?}", s2.roi);
        // And the point of the exercise: it is materially smaller than the
        // frame, so the POI count -- and therefore the cost -- drops.
        assert!(
            s2.roi.area() * 2 < Roi::full(W, H).area(),
            "the region is barely narrower than the frame: {:?}",
            s2.roi
        );
    }

    #[test]
    fn the_pyramid_acquires_a_shift_a_cold_pass_cannot_reach() {
        // 30 px is nearly twice a 16 px subset radius, so a full-resolution
        // FFT-CC cannot see the peak.  On a 240-px-tall image a 16 px subset
        // allows a factor of 4 and no more.
        let policy = EnginePolicy {
            cold: Seeding::Pyramid { levels: 3 },
            ..EnginePolicy::default()
        };
        let mut e = engine(policy);
        let r = e.reference.clone().unwrap();
        let s = e.process(shifted(&r, 30.0, -24.0)).unwrap();

        assert_eq!(
            s.acquisition,
            Acquisition::Pyramid {
                levels: 2,
                factor: 4
            },
            "240 / 4 = 60 >= 33, but 240 / 8 = 30 < 33"
        );
        assert!(s.valid > 0, "the cascade produced no usable field");
        assert!(
            s.valid * 2 >= s.measured,
            "only {} of {} POIs converged from the cascade's seed",
            s.valid,
            s.measured
        );
        assert!((mean_u(&e) - 30.0).abs() < 0.2, "mean u = {}", mean_u(&e));
    }

    #[test]
    fn a_pyramid_the_geometry_cannot_support_behaves_as_cold() {
        // A 110 px radius needs a 221-px image at the coarsest level, which a
        // 240-px image cannot provide once halved -- so there is no pyramid to
        // build and the frame is a plain cold acquisition.
        let mut e = Engine::open(
            Dic2DPlan::with_subset(110, 110),
            EnginePolicy {
                cold: Seeding::Pyramid { levels: 4 },
                ..EnginePolicy::default()
            },
            vec![Poi2D::new(160.0, 120.0)],
            DeviceChoice::Cpu,
        )
        .unwrap();
        e.set_reference(reference()).unwrap();
        let r = e.reference.clone().unwrap();
        let s = e.process(shifted(&r, 1.0, -0.5)).unwrap();
        assert_eq!(s.acquisition, Acquisition::Cold);
    }

    #[test]
    fn changing_the_reference_invalidates_the_seed() {
        let mut e = engine(EnginePolicy::default());
        let r = e.reference.clone().unwrap();
        e.process(shifted(&r, 3.4, -2.1)).unwrap();

        // A different reference: the POIs' displacements no longer mean
        // anything, so the next frame must not reuse them.
        e.set_reference(Arc::new(speckle_seeded(W, H, 42))).unwrap();
        assert!(e.has_reference());
        let s = e.process(shifted(&r, 3.4, -2.1)).unwrap();
        assert_eq!(s.acquisition, Acquisition::Cold);
    }

    #[test]
    fn a_fixed_region_narrows_the_work_and_the_latency_window_records_it() {
        let policy = EnginePolicy {
            roi: RoiPolicy::Fixed(Roi::new(0, 0, 160, 240)),
            stats_window: 8,
            ..EnginePolicy::default()
        };
        let mut e = engine(policy);
        let r = e.reference.clone().unwrap();
        for _ in 0..4 {
            e.process(shifted(&r, 3.4, -2.1)).unwrap();
        }
        assert_eq!(e.latency().count(), 4);
        assert_eq!(e.latency().window(), 4);
        assert_eq!(e.stats().frames, 4);
        assert!(e.latency().worst() > Duration::ZERO);
    }

    #[test]
    fn the_engine_reports_which_backend_it_is_on() {
        let e = engine(EnginePolicy::default());
        assert_eq!(e.backend_name(), "cpu");
        assert!(!e.on_device());
        assert_eq!(
            e.device_reference_uploads(),
            None,
            "the CPU path sends nothing anywhere"
        );
    }

    /// The device backend must hold the reference for the whole series.
    ///
    /// # Why this is an engine test and not a facade test
    ///
    /// The facade already proves [`hicorr::pipeline::DeviceSeries2D`] uploads
    /// once.  What this checks is that the engine *uses* it -- that the wiring
    /// is the series entry point and not the pair one.  That is a claim about
    /// the engine and only the engine can be asked about it; a run through the
    /// pair path would produce the same field, and on a machine that is not
    /// idle the timings would not reliably separate them either.
    #[cfg(feature = "gpu")]
    #[test]
    fn the_device_engine_holds_one_reference_for_the_whole_series() {
        let mut e = match Engine::open(
            Dic2DPlan::with_subset(16, 16),
            EnginePolicy::default(),
            grid(),
            DeviceChoice::Auto,
        ) {
            Ok(e) => e,
            Err(e) => {
                eprintln!("skipping: {e}");
                return;
            }
        };
        if !e.on_device() {
            eprintln!("skipping: no usable device, the engine fell back to the CPU");
            return;
        }

        // Before any reference there is nothing resident to count.
        assert_eq!(e.device_reference_uploads(), Some(0));

        let r = reference();
        e.set_reference(Arc::clone(&r)).unwrap();
        assert_eq!(e.device_reference_uploads(), Some(1));

        for i in 0..6 {
            let s = e.process(shifted(&r, 3.4 + i as f32 * 0.2, -2.1)).unwrap();
            assert!(s.measured > 0, "frame {i} measured nothing");
        }
        assert_eq!(e.stats().frames, 6);
        assert_eq!(
            e.device_reference_uploads(),
            Some(1),
            "six frames, one reference: a per-frame upload is the cost this \
             entry point exists to remove"
        );

        // A new reference starts a new series, and that one does have to be
        // sent -- the count is of uploads, not of series.
        let r2 = Arc::new(speckle_seeded(W, H, 11));
        e.set_reference(Arc::clone(&r2)).unwrap();
        assert_eq!(e.device_reference_uploads(), Some(2));
        e.process(shifted(&r2, 2.0, 1.0)).unwrap();
        assert_eq!(e.device_reference_uploads(), Some(2));
    }

    /// The temporal saving has to be an upload that did not happen.
    ///
    /// # Why the stage list is not enough
    ///
    /// `a_temporal_frame_really_skipped_the_guess_stage` proves the stage does
    /// not run -- but a stage can be skipped and its inputs still sent, and
    /// that is exactly the failure this pins.  The guess stage's copy of the
    /// target is four bytes per pixel, and on a temporal frame nothing reads
    /// it.  The answer is identical whether it is sent or not, so no numerical
    /// test can see the difference and neither can a stopwatch on a machine
    /// that is not idle; only the count can.
    #[cfg(feature = "gpu")]
    #[test]
    fn a_temporal_frame_does_not_upload_the_guess_target() {
        let mut e = match Engine::open(
            Dic2DPlan::with_subset(16, 16),
            EnginePolicy::default(),
            grid(),
            DeviceChoice::Auto,
        ) {
            Ok(e) => e,
            Err(e) => {
                eprintln!("skipping: {e}");
                return;
            }
        };
        if !e.on_device() {
            eprintln!("skipping: no usable device, the engine fell back to the CPU");
            return;
        }

        let r = reference();
        e.set_reference(Arc::clone(&r)).unwrap();
        assert_eq!(e.device_guess_target_uploads(), Some(0));

        // Frame zero has nothing to reuse, so it acquires a seed -- and the
        // stage that acquires it reads the target, so both copies go up.
        let cold = e.process(shifted(&r, 3.4, -2.1)).unwrap();
        assert_eq!(cold.acquisition, Acquisition::Cold, "there is no seed yet");
        assert_eq!(
            e.device_guess_target_uploads(),
            Some(1),
            "a cold frame runs the guess, so the guess's copy is wanted"
        );

        // Frame one reuses frame zero's answer.  The guess does not run, and
        // the copy it would have read stays on the host.
        let warm = e.process(shifted(&r, 3.5, -2.0)).unwrap();
        assert_eq!(warm.acquisition, Acquisition::Temporal);
        assert_eq!(
            e.device_guess_target_uploads(),
            Some(1),
            "a temporal frame uploaded the guess's copy of the target: the \
             stage was skipped, the four bytes per pixel were not"
        );

        // And it comes back the moment a frame has to acquire again -- which
        // is what makes the zero above a decision rather than a dead code path.
        //
        // The loss is *seen* on the unrelated frame and *acted on* by the next
        // one, so the unrelated frame is still a temporal frame: it reuses a
        // seed that has just been judged wrong.  The count follows the decision
        // frame by frame, one frame behind the tracking flag.
        let bad = e.process(unrelated()).unwrap();
        assert!(
            bad.mean_zncc < 0.7,
            "an unrelated frame reported mean ZNCC {:.3}",
            bad.mean_zncc
        );
        assert!(!e.tracking, "the engine should have noticed the loss");
        assert_eq!(
            e.device_guess_target_uploads(),
            Some(1),
            "the frame that lost tracking had not re-acquired yet, so it still \
             did not run the guess"
        );

        let recovered = e.process(shifted(&r, 3.4, -2.1)).unwrap();
        assert_eq!(recovered.acquisition, Acquisition::Reacquired);
        assert_eq!(
            e.device_guess_target_uploads(),
            Some(2),
            "a re-acquisition runs the guess, so its copy has to be uploaded"
        );
    }

    /// `Auto` never puts a plan on a device that cannot run it.
    ///
    /// The promise, not the mechanism. On a machine with a device the guard in
    /// `open_backend` is what produces the CPU answer; on one without, the CPU
    /// answer arrives from the failed open instead. Both are the same promise to
    /// a caller -- "prefer the device" must not become "fail on the first
    /// frame" -- and the promise is the part a caller can rely on, so it is the
    /// part worth pinning. That the guard is checked *before* a device is opened
    /// is a comment in `open_backend` rather than a test, because the only way
    /// to observe it would be to count opens.
    #[cfg(feature = "gpu")]
    #[test]
    fn auto_never_uses_a_device_the_plan_cannot_run_on() {
        // A non-square subset: the device path needs square ones.
        let oblong = Dic2DPlan::with_subset(20, 24);
        assert!(
            oblong.device_conflict().is_some(),
            "the fixture has to actually conflict, or the test proves nothing"
        );

        let engine = Engine::open(oblong, EnginePolicy::default(), grid(), DeviceChoice::Auto)
            .expect("`Auto` falls back rather than failing");
        assert!(!engine.on_device(), "the device cannot run this plan");
    }

    /// The two backends must agree on the field, now that the device one holds
    /// its reference rather than being handed it per frame.
    ///
    /// A skipped test on a machine without a device: there is nothing to
    /// compare against.
    #[cfg(feature = "gpu")]
    #[test]
    fn the_device_engine_agrees_with_the_cpu_engine_frame_by_frame() {
        let open = |choice| {
            Engine::open(
                Dic2DPlan::with_subset(16, 16),
                EnginePolicy::default(),
                grid(),
                choice,
            )
        };
        let (mut cpu, mut gpu) = match (open(DeviceChoice::Cpu), open(DeviceChoice::Auto)) {
            (Ok(a), Ok(b)) => (a, b),
            (Err(e), _) | (_, Err(e)) => {
                eprintln!("skipping: {e}");
                return;
            }
        };
        if !gpu.on_device() {
            eprintln!("skipping: no usable device, the engine fell back to the CPU");
            return;
        }

        let r = reference();
        cpu.set_reference(Arc::clone(&r)).unwrap();
        gpu.set_reference(Arc::clone(&r)).unwrap();

        for i in 0..4 {
            let (u, v) = (3.4 + i as f32 * 0.3, -2.1 - i as f32 * 0.2);
            cpu.process(shifted(&r, u, v)).unwrap();
            gpu.process(shifted(&r, u, v)).unwrap();

            let a = cpu.pois();
            let b = gpu.pois();
            assert_eq!(a.len(), b.len(), "frame {i}");
            let mut worst = 0.0f32;
            for (p, q) in a.iter().zip(b) {
                assert_eq!(
                    p.is_valid(),
                    q.is_valid(),
                    "frame {i}: one engine rejected a POI the other accepted"
                );
                if p.is_valid() {
                    worst = worst.max(
                        ((p.deformation.u - q.deformation.u).powi(2)
                            + (p.deformation.v - q.deformation.v).powi(2))
                        .sqrt(),
                    );
                }
            }
            assert!(
                worst < 1e-3,
                "frame {i}: the two backends disagree by {worst} px -- the device \
                 is reading a reference the CPU is not"
            );
        }
    }

    #[test]
    fn the_plan_is_a_live_field_not_a_configuration_input() {
        // Documented behaviour, and worth pinning: the engine overwrites
        // `initial_guess` every frame, so a caller who sets it gets a surprise
        // unless this is true.
        let mut e = engine(EnginePolicy::default());
        let r = e.reference.clone().unwrap();
        e.process(shifted(&r, 3.4, -2.1)).unwrap();
        assert_eq!(e.plan().initial_guess, InitialGuess::Fftcc);

        e.process(shifted(&r, 3.4, -2.1)).unwrap();
        assert_eq!(
            e.plan().initial_guess,
            InitialGuess::None,
            "the tracked frame should have replaced the guess stage"
        );
    }

    // --- the reference policy ---------------------------------------------

    /// The default is the behaviour the engine had before the policy existed.
    #[test]
    fn the_default_policy_never_replaces_the_reference() {
        let mut e = engine(EnginePolicy::default());
        let r = e.reference.clone().unwrap();
        for i in 0..4 {
            let summary = e.process(shifted(&r, 2.0 + i as f32, 0.0)).unwrap();
            assert!(!summary.reference_swapped, "frame {i} swapped a reference");
        }
        assert_eq!(e.since_reference, 4);
    }

    /// `Every(n)` fires on its period and not before.
    #[test]
    fn an_every_policy_swaps_on_its_period() {
        let policy = EnginePolicy {
            reference: ReferencePolicy::Every(2),
            ..EnginePolicy::default()
        };
        let mut e = engine(policy);
        let r = e.reference.clone().unwrap();

        let swaps: Vec<bool> = (0..5)
            .map(|i| {
                e.process(shifted(&r, 2.0 + i as f32, 0.0))
                    .unwrap()
                    .reference_swapped
            })
            .collect();
        assert_eq!(swaps, vec![false, true, false, true, false]);
    }

    /// The gate for the whole feature: a swap changes what the field is
    /// measured *from*, and the accumulation is what keeps it comparable with
    /// the frames before the swap.
    ///
    /// Three frames at 3, 6 and 9 px from the run's reference, each measured
    /// against the one before it.  Every raw measurement is 3 px -- that is the
    /// point of swapping -- and every reported number has to be 3, 6, 9.
    #[test]
    fn a_swap_keeps_the_field_measured_from_the_run_reference() {
        let policy = EnginePolicy {
            reference: ReferencePolicy::Every(1),
            ..EnginePolicy::default()
        };
        let mut e = engine(policy);
        let r = e.reference.clone().unwrap();

        for (i, want) in [3.0f32, 6.0, 9.0].into_iter().enumerate() {
            let summary = e.process(shifted(&r, want, 0.0)).unwrap();
            assert!(summary.reference_swapped, "frame {i} should have swapped");
            let got = mean_u(&e);
            assert!(
                (got - want).abs() < 0.05,
                "frame {i}: reported u is {got}, and the frame is {want} px from the run's \
                 reference -- the accumulated offset is not being put back"
            );
        }
    }

    /// Turning the compensation off leaves each frame measured from whatever
    /// reference was in use, which is what the setting says.
    #[test]
    fn without_compensation_a_swap_restarts_the_field() {
        let policy = EnginePolicy {
            reference: ReferencePolicy::Every(1),
            accumulate: false,
            ..EnginePolicy::default()
        };
        let mut e = engine(policy);
        let r = e.reference.clone().unwrap();

        // Frame 0 is 6 px from the run's reference, and the swap makes it the
        // reference for frame 1 -- so frame 1's own field is zero.
        e.process(shifted(&r, 6.0, 0.0)).unwrap();
        assert!((mean_u(&e) - 6.0).abs() < 0.05);

        e.process(shifted(&r, 6.0, 0.0)).unwrap();
        assert!(
            mean_u(&e).abs() < 0.05,
            "uncompensated, the second frame is measured against the first and is 0 px from it"
        );
    }

    /// A swap starts a new series, so the next frame is a first frame -- not a
    /// re-acquisition, which would put a loss of tracking in the log that never
    /// happened.
    #[test]
    fn a_swap_does_not_report_a_loss_of_tracking() {
        let policy = EnginePolicy {
            reference: ReferencePolicy::Every(1),
            ..EnginePolicy::default()
        };
        let mut e = engine(policy);
        let r = e.reference.clone().unwrap();

        e.process(shifted(&r, 4.0, 0.0)).unwrap();
        let after = e.process(shifted(&r, 8.0, 0.0)).unwrap();
        assert_eq!(
            after.acquisition,
            Acquisition::Cold,
            "the frame after a swap is the first frame of a new series"
        );
        assert_eq!(e.stats().reacquisitions, 0);
    }

    /// A frame that is not measured against the reference it will replace keeps
    /// the number it was given.
    ///
    /// The swap happens *after* the measurement, and this pins that ordering: a
    /// field that changed retroactively would make the frame the user is
    /// looking at disagree with the frame the run recorded.
    #[test]
    fn the_swapping_frame_keeps_the_number_it_was_measured_with() {
        let policy = EnginePolicy {
            reference: ReferencePolicy::Every(1),
            ..EnginePolicy::default()
        };
        let mut e = engine(policy);
        let r = e.reference.clone().unwrap();

        e.process(shifted(&r, 7.0, 0.0)).unwrap();
        assert!(
            (mean_u(&e) - 7.0).abs() < 0.05,
            "the frame that triggered the swap is still 7 px from the old reference"
        );
    }

    /// A loss detector that fires on a specimen the correlation cannot match,
    /// and stays quiet on one it can.
    #[test]
    fn a_below_policy_swaps_only_when_tracking_is_gone() {
        let policy = EnginePolicy {
            reference: ReferencePolicy::Below(0.85),
            ..EnginePolicy::default()
        };

        let mut good = engine(policy);
        let r = good.reference.clone().unwrap();
        assert!(
            !good
                .process(shifted(&r, 2.0, 0.0))
                .unwrap()
                .reference_swapped,
            "a frame that tracks well must not re-reference"
        );

        let mut bad = engine(policy);
        assert!(
            bad.process(unrelated()).unwrap().reference_swapped,
            "an unrelated image measures nothing, and a run that has lost everything \
             is exactly the run that should re-reference"
        );
    }

    /// An explicit reference change is a new series, so the accumulation goes
    /// with it -- and the offset is taken back off the field before it is
    /// forgotten.
    #[test]
    fn an_explicit_reference_change_forgets_the_accumulation() {
        let policy = EnginePolicy {
            reference: ReferencePolicy::Every(1),
            ..EnginePolicy::default()
        };
        let mut e = engine(policy);
        let r = e.reference.clone().unwrap();
        let target = shifted(&r, 5.0, 0.0);

        e.process(Arc::clone(&target)).unwrap();
        assert!((mean_u(&e) - 5.0).abs() < 0.05);

        e.set_reference(Arc::clone(&target)).unwrap();
        assert!(
            mean_u(&e).abs() < 0.05,
            "the field is now measured from `target`, and `target` is 0 px from itself"
        );

        // And the next frame is measured from the new reference, cold.
        e.process(shifted(&r, 9.0, 0.0)).unwrap();
        assert!(
            (mean_u(&e) - 4.0).abs() < 0.05,
            "9 px from the run, 4 px from the new reference"
        );
    }

    /// A swap in the middle of a run does not disturb the shape terms, which is
    /// what makes a strain field survive one.
    #[test]
    fn a_swap_leaves_the_shape_terms_alone() {
        let policy = EnginePolicy {
            reference: ReferencePolicy::Every(1),
            ..EnginePolicy::default()
        };
        let mut e = engine(policy);
        let r = e.reference.clone().unwrap();

        e.process(shifted(&r, 3.0, 3.0)).unwrap();
        let after_swap: Vec<f32> = e.pois().iter().map(|p| p.deformation.ux).collect();
        e.process(shifted(&r, 6.0, 6.0)).unwrap();
        let later: Vec<f32> = e.pois().iter().map(|p| p.deformation.ux).collect();

        // A pure translation leaves `ux` at zero for both, and the point of the
        // assertion is that the compensation did not add anything to it.
        for (i, (a, b)) in after_swap.iter().zip(later.iter()).enumerate() {
            assert!(
                a.abs() < 1e-3,
                "POI {i}: ux is {a} after a pure translation"
            );
            assert!(
                b.abs() < 1e-3,
                "POI {i}: ux is {b} after a pure translation"
            );
        }
    }
}
