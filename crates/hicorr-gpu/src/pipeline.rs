//! The whole 2D correlation pipeline, resident on the device.
//!
//! # Why this type exists
//!
//! [`crate::icgn`] and [`crate::fftcc`] each accelerate one stage, and a caller
//! driving them by hand still pays for everything *between* the stages:
//!
//! * the reference image is uploaded once for the guess and again for the
//!   refinement (plus its gradients, which only the refinement needs);
//! * the guess's displacement is read back to the host, written into the POIs,
//!   and re-uploaded as the refinement's starting warp -- a round trip per
//!   image pair on top of the three floats per POI the guess already returns;
//! * the two stages compile their kernels separately, so a caller that builds
//!   them apart pays two NVRTC round trips and cannot share the upload at all.
//!
//! None of that is large next to the kernels, and all of it is avoidable. This
//! type owns both stages and keeps the images on the device across them, so the
//! only traffic in a run is the POI coordinates in and the results out.
//!
//! # What is still on the host
//!
//! One thing: the **gradient map** of the reference, once per pair, uploaded
//! and never read again.
//!
//! The **B-spline coefficient filter** for the target used to be here too, on
//! the argument that it is `O(w*h)` per pair while the iteration loop is
//! `O(iterations * subset_area * POIs)`, so it is a fixed cost the loop never
//! touches. That argument is sound and the measurement overruled it: on an RTX
//! 4070 Laptop with a 1024x1024 target it was **4.70 ms of a 10.72 ms frame** --
//! the largest single item, larger than the refinement it was feeding. The host
//! computed a number in order to upload it, and the device could have derived
//! that number from an image it already had. It now does; see
//! [`crate::prefilter`].
//!
//! What is left on the host is genuinely per-pair and genuinely small, and the
//! rule this crate follows still holds: anything *inside* the per-POI loop
//! belongs on the device, and anything `O(image)` per pair and read once may
//! stay on the host until a measurement says otherwise.
//!
//! # Accuracy
//!
//! Turning the pipeline on must not change the answer. Every number here comes
//! from the same kernels the standalone stages use, and
//! `the_pipeline_matches_running_the_stages_separately` pins that: it drives
//! the two paths over one POI set and requires identical results, not merely
//! close ones.
//!
//! The one thing that is *not* identical to the host path is the control net,
//! which the device now computes rather than receives. It differs from the
//! host's by about `1e-6` of the image's own range -- rounding, not
//! approximation; see [`crate::prefilter`] -- and
//! `the_device_prefilter_recovers_the_same_field_as_the_host` is the test that
//! says what that costs the answer, which is less than the answer's own
//! precision.

use std::time::{Duration, Instant};

use hicorr_core::poi::Poi2D;
use hicorr_dic::config::SubsetSizing;

use crate::device::DeviceInfo;
use crate::error::{GpuError, Result};
use crate::fftcc::{GpuFftcc2D, GpuFftccOutcome};
use crate::icgn::{GpuIcgn2D1, GpuIcgnConfig, GpuPoiResult};
use crate::resample::GpuResampler;

/// Everything the device needs to know about one image pair.
///
/// A struct rather than six positional arguments because four of them are
/// `&[f32]` and every one of them is wrong-but-plausible in the others' place:
/// swapping `gx` and `gy` compiles, produces a mirrored gradient, and shows up
/// as a slightly worse convergence rate rather than as a failure.
///
/// The four planes are uploaded once by [`GpuPipeline2D::set_pair`] and reused
/// for every POI and every stage.
///
/// The target's *control net* is deliberately not a field. It is derived from
/// `target` on the device, so accepting one here would let a caller pass a net
/// that does not belong to the image beside it -- a mismatch that produces a
/// slightly worse convergence rate rather than an error, which is the same
/// failure mode as swapping `gx` and `gy`.
#[derive(Debug, Clone, Copy)]
pub struct GpuPair2D<'a> {
    /// The reference image, `width * height`, row-major.
    pub reference: &'a [f32],
    /// The target image, same layout. The guess transforms these samples, and
    /// the refinement derives its control net from them.
    pub target: &'a [f32],
    /// Reference image gradient along x, same layout.
    pub gx: &'a [f32],
    /// Reference image gradient along y, same layout.
    pub gy: &'a [f32],
    /// Image width in pixels.
    pub width: usize,
    /// Image height in pixels.
    pub height: usize,
}

impl<'a> GpuPair2D<'a> {
    /// The number of values each `width * height` plane holds.
    fn plane(&self) -> usize {
        self.width * self.height
    }

    /// Check every plane is long enough, naming the short one.
    fn validate(&self) -> Result<()> {
        let n = self.plane();
        for (name, plane) in [
            ("reference", self.reference),
            ("target", self.target),
            ("gx", self.gx),
            ("gy", self.gy),
        ] {
            if plane.len() < n {
                return Err(GpuError::Invalid(format!(
                    "a {}x{} image pair needs {n} values in `{name}`; got {}",
                    self.width,
                    self.height,
                    plane.len()
                )));
            }
        }
        Ok(())
    }
}

/// What one run of [`GpuPipeline2D::correlate`] produced.
///
/// The two stages are timed separately because they are worth optimising
/// separately: on a 30 000-POI run the guess was 42% of the total once the
/// refinement moved to the device, which is exactly the split a single number
/// would have hidden.
#[derive(Debug)]
pub struct GpuPipelineReport {
    /// POIs for which the integer-pixel guess produced a displacement.
    ///
    /// A POI whose subset would leave the image is left untouched by the guess
    /// -- the same behaviour as the CPU's `Fftcc2D::compute_all` -- so this can
    /// be smaller than the POI count without anything being wrong.
    pub guessed: usize,
    /// The refinement's per-POI result, parallel to the input POI slice.
    pub results: Vec<GpuPoiResult>,
    /// Wall time in the guess stage.
    pub guess_time: Duration,
    /// Wall time in the refinement stage.
    pub refine_time: Duration,
}

impl GpuPipelineReport {
    /// The combined wall time of the two stages.
    pub fn total_time(&self) -> Duration {
        self.guess_time + self.refine_time
    }

    /// How many POIs the refinement finished, rather than rejecting.
    ///
    /// A rejected POI carries a negative sentinel in `zncc`; that is the same
    /// convention the CPU's `PoiResult` uses.
    pub fn refined(&self) -> usize {
        self.results.iter().filter(|r| r.zncc >= 0.0).count()
    }
}

/// Both stages of a 2D DIC run, sharing one device and one pair of images.
///
/// Constructing one opens the device and compiles every kernel; that cost is
/// tens of milliseconds, so build it once and reuse it across image pairs.
pub struct GpuPipeline2D {
    fftcc: GpuFftcc2D,
    icgn: GpuIcgn2D1,
    /// The image size both stages are currently holding, or `(0, 0)`.
    dims: (usize, usize),
    /// Total time this pipeline has spent building cuFFT plans.
    ///
    /// Accumulated rather than returned, because the caller that pays it is the
    /// facade (which knows the POIs) while the caller that reports it is the
    /// CLI, and threading a `Duration` back through `correlate_2d_on_device`
    /// would mean changing a public report struct to carry a number that is
    /// zero on every call after the first. A getter costs nothing and cannot be
    /// dropped on the floor by an intermediate layer.
    ///
    /// It is a *one-time* cost in the same sense the warm-up is: after the first
    /// run the plans are cached and this stops growing. A live pipeline pays it
    /// once and then never again.
    plan_build: Duration,
    /// How much of the target side is resident for those dimensions.
    ///
    /// Separate from `dims` because a time series uploads the reference once
    /// and a target every frame, so "the reference is resident" and "a pair is
    /// complete" are different states -- and both stages read the target.
    ///
    /// An enum rather than two flags because the two facts are ordered, not
    /// independent: a frame that will not run the guess has the refinement's
    /// copy and not the guess's, never the other way round. Two `bool`s would
    /// leave that invariant to be re-checked at every assignment.
    target: TargetSide,
    /// How many times the reference side has been sent.
    ///
    /// Counted so a test can assert the *claim* rather than a timing: a series
    /// that is supposed to upload the reference once and uploads it per frame
    /// would still produce correct numbers, and would still be the bug. Timings
    /// cannot see that difference on a fast machine; this can.
    reference_uploads: usize,
    /// How many times the *guess stage's* copy of the target has been sent.
    ///
    /// Counted for the same reason as `reference_uploads`, and it needs the
    /// same kind of evidence: a `set_target` that was told the guess would not
    /// run, recorded that, and uploaded anyway would pass every numerical test
    /// in the crate. This is what makes the saving a fact rather than a claim.
    guess_target_uploads: usize,
}

/// How much of the target side the pipeline currently holds.
///
/// The two stages keep separate copies -- the guess transforms raw samples and
/// the refinement resamples the control net -- and a temporal frame only needs
/// the second. This says which of them a subsequent [`GpuPipeline2D::guess`]
/// or [`GpuPipeline2D::refine`] may read.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum TargetSide {
    /// No target for the current reference.  Both stages would read the
    /// previous frame's pixels, so neither may run.
    Absent,
    /// The refinement's copy only.  The frame reuses the previous frame's
    /// answer as its seed, so the guess does not run and its copy -- four bytes
    /// per pixel -- never crosses the bus.
    RefinementOnly,
    /// Both stages' copies.
    Both,
}

impl GpuPipeline2D {
    /// Open the device and compile the kernels.
    pub fn new() -> Result<Self> {
        Ok(GpuPipeline2D {
            fftcc: GpuFftcc2D::new()?,
            icgn: GpuIcgn2D1::new()?,
            dims: (0, 0),
            target: TargetSide::Absent,
            plan_build: Duration::ZERO,
            reference_uploads: 0,
            guess_target_uploads: 0,
        })
    }

    /// What the device says about itself.
    pub fn device_info(&self) -> &DeviceInfo {
        self.icgn.device_info()
    }

    /// Pay the one-time cost of the first kernel launch, and report it.
    ///
    /// # Why this exists
    ///
    /// The first kernel launch in a process costs about 110 ms on an RTX 4070
    /// Laptop -- the driver JITs the PTX and initialises its launch path. Every
    /// launch after it costs microseconds. Measured breakdown of a cold
    /// `GpuFftcc2D::correlate` over 30 000 POIs:
    ///
    /// | | time |
    /// |---|---|
    /// | constructor (NVRTC compile + module load) | 542 ms |
    /// | image upload | 0.4 ms |
    /// | **one** POI | **112 ms** |
    /// | the full 30 000, cold | 143 ms |
    /// | the full 30 000, warm | 34 ms |
    ///
    /// A single POI costing 112 ms is the whole story: it is not the cuFFT plan
    /// (0.02 ms), not the buffer allocation, and not the batch size. Left alone,
    /// that 110 ms lands inside whichever stage happens to run first and makes
    /// its reported time meaningless -- a CLI run shows `fftcc-device` at
    /// 175 ms against a warm 21 ms for identical work.
    ///
    /// So a caller that reports or bounds per-stage latency should call this
    /// once after [`GpuPipeline2D::new`] and before its own timing, and report
    /// the returned duration as a separate line. It is not called automatically:
    /// hiding it inside the first correlation would make the stage timings look
    /// right while the total silently failed to add up.
    ///
    /// The work is done on a small internally generated image pair, so it needs
    /// no caller setup. It **invalidates any images already uploaded**: call it
    /// immediately after [`GpuPipeline2D::new`] and before
    /// [`GpuPipeline2D::set_pair`]. (The alternative -- keeping the caller's
    /// images resident and swapping the warm-up's in and out -- would cost two
    /// full uploads to save one line of ordering.)
    pub fn warm_up(&mut self) -> Result<Duration> {
        let t0 = Instant::now();
        let (w, h) = (64usize, 64usize);
        // A deterministic, non-degenerate pattern. A constant image would be
        // refused by the refinement's flat-reference check, so the setup kernel
        // would return before the iteration kernels ever ran and the warm-up
        // would miss exactly the launches it exists to pay for.
        let mut pattern = vec![0.0f32; w * h];
        let mut state = 0x9E37_79B9u32;
        for v in pattern.iter_mut() {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            *v = (state >> 8) as f32 / 16_777_216.0 * 255.0;
        }
        let gx = vec![0.0f32; w * h];
        let gy = vec![0.0f32; w * h];

        // The guess stage: gather, three transforms, cross-spectrum, argmax.
        self.fftcc.set_sizing(SubsetSizing::Fixed { rx: 4, ry: 4 });
        self.fftcc.set_images(&pattern, &pattern, w, h)?;
        let poi = vec![Poi2D::new(32.0, 32.0)];
        let _ = self.fftcc.correlate(&poi)?;

        // The refinement: the gradients are zero, so the Hessian is singular and
        // the POI is rejected -- but every kernel launches first, which is the
        // point. (`make_grids`, `setup`, `step` and `update` are all reached
        // before the rejection is acted on.)
        self.icgn.set_reference(&pattern, &gx, &gy, w, h)?;
        self.icgn.set_target_image(&pattern, w, h)?;
        let _ = self.icgn.correlate(&poi, 4, 4)?;

        // Those are not the caller's images and `dims` now describes them.
        // Clearing it forces the next `correlate` to be told again rather than
        // silently correlating a 64x64 pattern.
        self.dims = (0, 0);
        self.target = TargetSide::Absent;
        Ok(t0.elapsed())
    }

    /// The size of the images currently resident, or `(0, 0)` before any
    /// upload.
    pub fn dims(&self) -> (usize, usize) {
        self.dims
    }

    /// Upload one image pair, replacing whatever was resident.
    ///
    /// Every plane goes up once. The reference is shared by both stages -- the
    /// guess transforms the raw samples, the refinement reads them alongside
    /// the gradients -- so this is also the only place the two stages are
    /// guaranteed to be looking at the same image.
    ///
    /// For a time series, use [`GpuPipeline2D::set_reference`] once and
    /// [`GpuPipeline2D::set_target`] per frame instead: this sends the
    /// reference-side planes again every call.
    pub fn set_pair(&mut self, pair: GpuPair2D<'_>) -> Result<()> {
        pair.validate()?;
        // Order matters only in that the reference must reach the refinement
        // before the target does, which `set_target` checks.
        self.set_reference(pair.reference, pair.gx, pair.gy, pair.width, pair.height)?;
        // A one-shot pair is by definition a cold frame: there is no previous
        // frame to seed from, so the guess runs and wants its copy.
        self.set_target(pair.target, pair.width, pair.height, true)
    }

    /// Upload the reference side alone: the reference image and its gradients.
    ///
    /// # Why this exists
    ///
    /// A time series measures every frame against one reference, so the
    /// reference image, the gradients computed from it and its device copy are
    /// all properties of the *series* rather than of the frame.  Sending them
    /// again per frame costs about 12 bytes per pixel of pure upload, on top of
    /// recomputing the gradients -- measured on an RTX 4070 at roughly 2.4 ms
    /// per megapixel per frame, which is more than the correlation itself.
    ///
    /// Invalidates any resident target: the two have to be a pair, and a target
    /// uploaded against the previous reference is not.
    pub fn set_reference(
        &mut self,
        reference: &[f32],
        gx: &[f32],
        gy: &[f32],
        width: usize,
        height: usize,
    ) -> Result<()> {
        // Cleared before the uploads, not after.  A failed upload returns an
        // error the caller must not ignore, but a caller that ignores one
        // should still not be able to read the *previous* reference's pixels as
        // this reference's -- which is the same plausible-field-rather-than-
        // error failure the size check above exists to prevent.  Invalidating
        // first means every failure lands on a state that refuses to run.
        self.dims = (0, 0);
        self.target = TargetSide::Absent;
        self.icgn.set_reference(reference, gx, gy, width, height)?;
        self.fftcc.set_reference_image(reference, width, height)?;
        self.dims = (width, height);
        self.reference_uploads += 1;
        Ok(())
    }

    /// How many times the reference side has been uploaded.
    ///
    /// One per [`GpuPipeline2D::set_pair`] call, and one per series however many
    /// frames it processes.  See the field's comment for why this is a counter
    /// rather than a duration.
    pub fn reference_uploads(&self) -> usize {
        self.reference_uploads
    }

    /// Upload the target side, and say whether the guess stage will run.
    ///
    /// Only valid once [`GpuPipeline2D::set_reference`] has established the
    /// size.  A target of a different size is not a pair, and the two stages
    /// would read it index-for-index against the reference -- which produces a
    /// plausible-looking field rather than an error, so it is refused here.
    ///
    /// The image goes up once per stage that will read it, because the two
    /// stages keep separate copies: the guess transforms raw samples and the
    /// refinement resamples the control net.  `guess` is what says whether the
    /// guess's copy is needed, and it is not a micro-optimisation: on a frame
    /// that reuses the previous frame's answer as its seed -- which is the whole
    /// of what temporal seeding does -- the guess stage does not run, and its
    /// copy is four bytes per pixel of PCIe carrying data nothing reads.
    ///
    /// Only the caller can answer, because the decision lives in the plan's
    /// `initial_guess` and this type never sees a plan.  A caller that passes
    /// `false` and then asks for a guess is refused by
    /// [`GpuPipeline2D::guess`], not served the previous frame's pixels.
    ///
    /// # What the skip is worth
    ///
    /// Measured on an RTX 4070 Laptop, 1024x1024 frames, 40-frame series:
    ///
    /// | | steady-state frame |
    /// |---|---|
    /// | skip the guess's copy | 5.74 ms |
    /// | upload it every frame | 6.33 ms |
    ///
    /// **0.59 ms per frame, 10.3%.**  A standalone upload of the same 4 MiB
    /// plane measures 0.67 ms, so the copy is essentially fully exposed -- none
    /// of it hides behind the kernels, which is what makes it worth removing
    /// rather than merely worth not paying twice.
    ///
    /// The figure comes from an interleaved A/B: ten alternating pairs, one
    /// process per run, with the skip toggled at *run* time so both arms were
    /// the same binary.  All ten pairs ordered the same way, so the sign test
    /// is p ~ 1e-3.  A blocked A/B of the same two arms -- all of one, then all
    /// of the other -- was worthless here: the cold frame is identical work in
    /// both arms and it read 205 ms in one block against 116 ms in the other,
    /// which is a drift detector firing, not a result.
    pub fn set_target(
        &mut self,
        target: &[f32],
        width: usize,
        height: usize,
        guess: bool,
    ) -> Result<()> {
        if self.dims != (width, height) {
            return Err(GpuError::Invalid(format!(
                "the resident reference is {}x{} but this target is {width}x{height}",
                self.dims.0, self.dims.1
            )));
        }
        // Same ordering as `set_reference`, for the same reason: an upload that
        // fails must leave the pipeline refusing to run rather than holding a
        // mixture of this frame's and the previous frame's planes.
        self.target = TargetSide::Absent;
        if guess {
            self.fftcc.set_target_image(target, width, height)?;
            self.guess_target_uploads += 1;
        }
        self.icgn.set_target_image(target, width, height)?;
        self.target = if guess {
            TargetSide::Both
        } else {
            TargetSide::RefinementOnly
        };
        Ok(())
    }

    /// How many times the guess stage's copy of the target has been uploaded.
    ///
    /// One per [`GpuPipeline2D::set_target`] call that was told the guess would
    /// run -- so on a time series with temporal seeding, one for the first
    /// frame and zero for the rest. See the field's comment for why this is a
    /// counter rather than a duration.
    pub fn guess_target_uploads(&self) -> usize {
        self.guess_target_uploads
    }

    /// Check that a complete pair is resident before a stage reads it.
    ///
    /// The two failures are distinct on purpose: "nothing was uploaded" and "the
    /// reference is there but no target is" are different mistakes, and a
    /// series that forgets its per-frame `set_target` would otherwise be told
    /// only that it forgot everything.
    fn ready(&self) -> Result<()> {
        if self.dims == (0, 0) {
            return Err(GpuError::Invalid(
                "set_pair (or set_reference then set_target) must be called first".into(),
            ));
        }
        if self.target == TargetSide::Absent {
            return Err(GpuError::Invalid(
                "the reference is resident but no target has been uploaded".into(),
            ));
        }
        Ok(())
    }

    /// Build the cuFFT plans a run of `pois` at `(rx, ry)` will use, now.
    ///
    /// # Why `warm_up` is not enough
    ///
    /// [`GpuPipeline2D::warm_up`] warms the cuFFT library, the kernels and the
    /// refinement, but it does all of that with a *single* POI at an 8x8 subset.
    /// cuFFT caches a plan per `(shape, batch)`, so what it leaves behind is a
    /// plan for `(8, 8, 1)` -- while a real run asks for `(32, 32, 7710)` at a
    /// 16-pixel radius.  Both the shape and the batch miss, so the real run
    /// builds its own plan inside the stage that is being timed.
    ///
    /// That is not a small accounting error.  A plan costs on the order of a
    /// hundred milliseconds, and it does not shrink with the grid, so on an
    /// RTX 4070 the device's FFT-CC stage reported 109 ms for 729 POIs and
    /// 144 ms for 44944 -- a 61x range of work in a 1.3x range of time.  Below
    /// roughly a hundred thousand POIs that made the device *slower* than the
    /// CPU at this stage, which reads as "the GPU does not help here" rather
    /// than as a missing warm-up.  With the plan built here, the stage costs
    /// what the work costs.
    ///
    /// Call after [`GpuPipeline2D::set_pair`] and before
    /// [`GpuPipeline2D::guess`], with the radius `guess` will be given.
    pub fn prewarm(&mut self, pois: &[Poi2D], rx: i32, ry: i32) -> Result<()> {
        self.ready()?;
        // The same forcing `guess` does, for the same reason: the two stages
        // have to be solving the same problem, and a plan is only reusable if
        // the shape it was built for is the shape that gets asked for.
        self.fftcc.set_sizing(SubsetSizing::Fixed { rx, ry });
        let t0 = Instant::now();
        self.fftcc.prewarm(pois)?;
        // Timed even when every plan is already cached, so the number means
        // "time spent here" -- which is what a total that adds up needs -- and
        // not "time spent building plans", which would be a lie by omission
        // about the map lookups. The difference is microseconds either way.
        self.plan_build += t0.elapsed();
        Ok(())
    }

    /// Total time this pipeline has spent building cuFFT plans.
    ///
    /// Zero until [`GpuPipeline2D::prewarm`] is called. Reported by a caller
    /// that wants its timing to add up: the plans are a one-time cost that sits
    /// outside every stage, so a run that does not print this looks like it
    /// spent about a hundred milliseconds nowhere.
    pub fn plan_build_time(&self) -> Duration {
        self.plan_build
    }

    /// Stage 1: the integer-pixel guess, in place, at `(rx, ry)`.
    ///
    /// Returns how many POIs produced a displacement and how long it took. A
    /// POI is left untouched when its subset would leave the image, exactly as
    /// `Fftcc2D::compute_all` leaves it -- including the `ZNCC_OUT_OF_BOUNDS`
    /// sentinel for a radius that resolved below one pixel.
    ///
    /// # Why the radius is an argument here
    ///
    /// [`GpuFftcc2D`] can resolve a radius per POI, and the refinement cannot:
    /// the device derives every sample's row and column from one `nx`, so a
    /// batch with two subset shapes would scramble the lattices after the
    /// first. Running the guess at `Auto` and the refinement at a fixed pair
    /// would therefore mean the two stages are solving *different* problems,
    /// and the difference would read as a small numerical disagreement rather
    /// than as the configuration error it is.
    ///
    /// So the pipeline forces `Fixed { rx, ry }` on the guess. That is also
    /// what the CPU pipeline does -- `Fftcc2D::new(reference, target, rx, ry)`
    /// takes the plan's radius pair -- so the two paths stay comparable.
    /// Self-adaptive subset sizing is a CPU-only workflow until the refinement
    /// can follow it.
    ///
    /// # Why a stale target is refused rather than correlated
    ///
    /// [`GpuPipeline2D::set_target`] is told whether this frame will run the
    /// guess, and skips the upload when it will not.  A caller that then asks
    /// for a guess anyway would be correlating the *previous* frame's pixels
    /// against the current reference -- which does not fail, does not warn, and
    /// does not look wrong: it returns a plausible field built from data one
    /// frame out of date.  Refusing costs the caller a `set_target` call it
    /// already knows how to make.
    pub fn guess(&mut self, pois: &mut [Poi2D], rx: i32, ry: i32) -> Result<(usize, Duration)> {
        self.ready()?;
        if self.target != TargetSide::Both {
            return Err(GpuError::Invalid(
                "the guess stage's copy of the target is stale: set_target was told the \
                 guess would not run, so the guess's copy still holds the previous frame"
                    .into(),
            ));
        }
        self.fftcc.set_sizing(SubsetSizing::Fixed { rx, ry });
        let t0 = Instant::now();
        let outcomes = self.fftcc.correlate(pois)?;
        let elapsed = t0.elapsed();
        let mut found = 0usize;
        for (poi, outcome) in pois.iter_mut().zip(&outcomes) {
            outcome.apply(poi);
            if matches!(outcome, GpuFftccOutcome::Found { .. }) {
                found += 1;
            }
        }
        Ok((found, elapsed))
    }

    /// Stage 3: the sub-pixel refinement, on the POIs as the guess left them.
    pub fn refine(
        &mut self,
        pois: &[Poi2D],
        rx: i32,
        ry: i32,
    ) -> Result<(Vec<GpuPoiResult>, Duration)> {
        self.ready()?;
        let t0 = Instant::now();
        let results = self.icgn.correlate(pois, rx, ry)?;
        Ok((results, t0.elapsed()))
    }

    /// Both stages, with the guess's displacement written into the POIs before
    /// the refinement reads them.
    ///
    /// This is the entry point a DIC run uses. The split methods exist for a
    /// caller that wants to interleave something of its own between the stages
    /// -- a validity filter, a progress callback -- and for the benchmark.
    pub fn correlate(&mut self, pois: &mut [Poi2D], rx: i32, ry: i32) -> Result<GpuPipelineReport> {
        let (guessed, guess_time) = self.guess(pois, rx, ry)?;
        let (results, refine_time) = self.refine(pois, rx, ry)?;
        Ok(GpuPipelineReport {
            guessed,
            results,
            guess_time,
            refine_time,
        })
    }

    /// The iteration limits in force on the refinement.
    pub fn config(&self) -> GpuIcgnConfig {
        self.icgn.config()
    }

    /// Replace the refinement's iteration limits.
    pub fn config_mut(&mut self) -> &mut GpuIcgnConfig {
        self.icgn.config_mut()
    }

    /// The refinement stage, for a caller that wants to drive it directly.
    pub fn icgn(&mut self) -> &mut GpuIcgn2D1 {
        &mut self.icgn
    }

    /// The guess stage, for a caller that wants to drive it directly.
    pub fn fftcc(&mut self) -> &mut GpuFftcc2D {
        &mut self.fftcc
    }

    /// The resampler the refinement owns.
    pub fn resampler(&self) -> &GpuResampler {
        self.icgn.resampler()
    }
}

impl std::fmt::Debug for GpuPipeline2D {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuPipeline2D")
            .field("dims", &self.dims)
            .field("target", &self.target)
            .field("device", &self.device_info().name)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use hicorr_core::gradient::Gradient2D;
    use hicorr_core::image::Image2D;
    use hicorr_core::interp::{Bspline2D, Interpolation2D};
    use hicorr_core::poi::grid_poi_2d;
    use hicorr_dic::testutil::{speckle_seeded, translate_subpixel};

    macro_rules! pipeline_or_skip {
        () => {
            match GpuPipeline2D::new() {
                Ok(p) => p,
                Err(e) if e.is_unavailable() => {
                    eprintln!("skipping: {e}");
                    return;
                }
                Err(e) => panic!("opening the device failed: {e}"),
            }
        };
    }

    /// A pair and every plane the pipeline wants, built the way the facade
    /// builds them.
    ///
    /// The gradients are derived here rather than accepted as arguments so that
    /// the test cannot accidentally pair a reference with another image's
    /// gradients -- which is the one mistake the pipeline's API cannot catch.
    struct Fixture {
        reference: Arc<Image2D>,
        target: Arc<Image2D>,
        gx: Vec<f32>,
        gy: Vec<f32>,
        pois: Vec<Poi2D>,
    }

    impl Fixture {
        fn new(w: usize, h: usize, u: f32, v: f32) -> Self {
            let reference = Arc::new(speckle_seeded(w, h, 0x51ED));
            let target = Arc::new(translate_subpixel(&reference, u, v).unwrap());
            let g = Gradient2D::compute(&reference);
            Fixture {
                gx: g.gx,
                gy: g.gy,
                reference,
                target,
                pois: Vec::new(),
            }
        }

        fn pair(&self) -> GpuPair2D<'_> {
            let (w, h) = self.reference.dims();
            GpuPair2D {
                reference: self.reference.as_slice(),
                target: self.target.as_slice(),
                gx: &self.gx,
                gy: &self.gy,
                width: w,
                height: h,
            }
        }

        /// The control net the *host* would have computed, for the tests that
        /// compare against the old behaviour.
        ///
        /// Deliberately not cached on the struct: nothing on the normal path
        /// wants it, and a field that is only read by one test is a field the
        /// other tests keep in sync for no reason.
        fn host_coefficients(&self) -> Vec<f32> {
            let mut b = Bspline2D::new(Arc::clone(&self.target));
            b.prepare();
            b.coefficients().to_vec()
        }

        /// A grid that clears the border by `radius + |shift|`, so no POI is
        /// rejected for leaving the image and a comparison is over the same
        /// POIs on both paths.
        fn grid(&mut self, radius: i32, step: f32, shift: f32) -> &[Poi2D] {
            let (w, h) = self.reference.dims();
            let m = radius as f32 + shift.abs().ceil() + 1.0;
            self.pois = grid_poi_2d(m, w as f32 - m, step, m, h as f32 - m, step);
            &self.pois
        }
    }

    /// The pipeline's whole reason for existing: it must be the two stages,
    /// not a second implementation of them.
    ///
    /// Bit-identical rather than approximate. The kernels are the same ones and
    /// the inputs are the same floats, so anything short of equality would mean
    /// the pipeline changed what it was asked.
    ///
    /// # What this does and does not cover
    ///
    /// Both paths build the control net the same way -- on the device, from the
    /// raw target -- so this isolates the pipeline's own job: the ordering, the
    /// shared uploads, the guess-to-refinement handoff. It is not a claim that
    /// the device's filter equals the host's; that is
    /// `the_device_prefilter_recovers_the_same_field_as_the_host`, which is
    /// where the two filters are compared, and `crate::prefilter`, which is
    /// where they are compared array against array.
    ///
    /// Driving path B with the *host's* coefficients instead would make this
    /// test fail for a reason that has nothing to do with the pipeline, and
    /// loosening it to a tolerance would throw away the exactness that makes it
    /// worth having.
    #[test]
    fn the_pipeline_matches_running_the_stages_separately() {
        let mut full = pipeline_or_skip!();
        let mut fx = Fixture::new(160, 160, 2.4, -1.6);
        let (rx, ry) = (12, 12);
        let pois = fx.grid(rx, 8.0, 2.4).to_vec();
        assert!(
            pois.len() > 100,
            "the fixture is too small to mean anything"
        );

        // --- path A: the pipeline -----------------------------------------
        full.set_pair(fx.pair()).unwrap();
        let mut a = pois.clone();
        let report = full.correlate(&mut a, rx, ry).unwrap();

        // --- path B: the two stages, driven by hand ------------------------
        let mut guess_only = GpuFftcc2D::with_sizing(SubsetSizing::Fixed { rx, ry }, 4.0).unwrap();
        guess_only
            .set_images(
                fx.reference.as_slice(),
                fx.target.as_slice(),
                fx.reference.dims().0,
                fx.reference.dims().1,
            )
            .unwrap();
        let mut b = pois.clone();
        let outcomes = guess_only.correlate(&b).unwrap();
        for (poi, o) in b.iter_mut().zip(&outcomes) {
            o.apply(poi);
        }
        let mut refine_only = GpuIcgn2D1::new().unwrap();
        refine_only
            .set_reference(
                fx.reference.as_slice(),
                &fx.gx,
                &fx.gy,
                fx.reference.dims().0,
                fx.reference.dims().1,
            )
            .unwrap();
        refine_only
            .set_target_image(
                fx.target.as_slice(),
                fx.reference.dims().0,
                fx.reference.dims().1,
            )
            .unwrap();
        let plain = refine_only.correlate(&b, rx, ry).unwrap();

        // --- compare ------------------------------------------------------
        let guessed = outcomes
            .iter()
            .filter(|o| matches!(o, GpuFftccOutcome::Found { .. }))
            .count();
        assert_eq!(
            report.guessed, guessed,
            "the guess disagreed on how many POIs it found"
        );
        assert_eq!(report.results.len(), plain.len());
        for (i, (x, y)) in report.results.iter().zip(&plain).enumerate() {
            assert_eq!(x.zncc.to_bits(), y.zncc.to_bits(), "POI {i}: ZNCC differs");
            assert_eq!(x.iteration, y.iteration, "POI {i}: iteration count differs");
            for k in 0..6 {
                assert_eq!(
                    x.params[k].to_bits(),
                    y.params[k].to_bits(),
                    "POI {i}: shape coefficient {k} differs ({} vs {})",
                    x.params[k],
                    y.params[k]
                );
            }
        }
        // The guess, on its own, must apply exactly the outcomes the standalone
        // guess produced. The comparison above already implies it -- a
        // refinement seeded from zero would not have reproduced `plain` -- but
        // that is an argument, and this is the measurement.
        let mut g = pois.clone();
        let (found, _) = full.guess(&mut g, rx, ry).unwrap();
        assert_eq!(found, guessed);
        for (i, (p, o)) in g.iter().zip(&outcomes).enumerate() {
            match *o {
                GpuFftccOutcome::Found { u, v, zncc } => {
                    assert_eq!(p.deformation.u, u, "POI {i}: guess u not applied");
                    assert_eq!(p.deformation.v, v, "POI {i}: guess v not applied");
                    assert_eq!(p.result.zncc, zncc, "POI {i}: guess ZNCC not applied");
                }
                GpuFftccOutcome::BadRadius => assert!(
                    p.result.zncc < 0.0,
                    "POI {i}: a bad radius should carry the out-of-bounds sentinel"
                ),
                GpuFftccOutcome::Skipped => {}
            }
        }
    }

    /// The pipeline recovers a known sub-pixel translation.
    ///
    /// A weaker statement than the comparison above, and the one that would
    /// still fail if both paths were wrong in the same way -- which is exactly
    /// why both exist. This is also the test that says the *device's* control
    /// net is good enough to solve the problem, since it is the only one the
    /// pipeline now uses.
    #[test]
    fn a_translation_is_recovered_through_both_stages() {
        let mut full = pipeline_or_skip!();
        let (u, v) = (3.4f32, -2.6f32);
        let mut fx = Fixture::new(200, 200, u, v);
        let (rx, ry) = (16, 16);
        let pois = fx.grid(rx, 10.0, 4.0).to_vec();
        full.set_pair(fx.pair()).unwrap();
        let mut out = pois.clone();
        let report = full.correlate(&mut out, rx, ry).unwrap();

        assert_eq!(report.guessed, pois.len(), "every POI should have guessed");
        let mut worst = 0.0f32;
        for (i, r) in report.results.iter().enumerate() {
            assert!(r.zncc > 0.99, "POI {i}: ZNCC {} is too low", r.zncc);
            worst = worst
                .max((r.params[0] - u).abs())
                .max((r.params[3] - v).abs());
        }
        assert!(
            worst < 0.01,
            "worst displacement error {worst} px for an applied ({u}, {v})"
        );
    }

    /// Computing the control net on the device must not move the answer.
    ///
    /// # The claim, stated precisely
    ///
    /// The two control nets are **not** equal -- they differ by about `1e-6` of
    /// the image's range, which is `f32` rounding in a fifteen-tap two-pass
    /// sum, and `crate::prefilter` is where that is measured. What has to be
    /// true is that the *difference does not matter*: the refinement is a
    /// least-squares fit over a thousand samples per subset, so a perturbation
    /// that is a rounding error in each intensity should come out the other
    /// side as a displacement error far below the pixel.
    ///
    /// # Why this is a separate test from the prefilter's
    ///
    /// `crate::prefilter` asserts the arrays agree to within rounding. This
    /// asserts the *answer* survives it. A control net can be right and the
    /// pipeline still be wrong about it -- reading the wrong plane, resampling
    /// before the coefficients land, using a stale size -- and none of that
    /// shows up in an array comparison.
    ///
    /// # Why the iteration counts are allowed to differ
    ///
    /// The convergence test is `|delta| < tolerance` on a quantity that is
    /// continuous, so it flips at the same place almost always -- but "almost"
    /// is not "always", and a POI that stops one iteration early or late is
    /// still converged. The displacement and the ZNCC are the answer; the
    /// iteration count is how it was reached.
    #[test]
    fn the_device_prefilter_recovers_the_same_field_as_the_host() {
        let mut full = pipeline_or_skip!();
        let (u, v) = (2.4f32, -1.6f32);
        let mut fx = Fixture::new(240, 200, u, v);
        let (rx, ry) = (16, 16);
        let pois = fx.grid(rx, 10.0, 2.4).to_vec();
        assert!(
            pois.len() > 100,
            "the fixture is too small to mean anything"
        );

        // --- the device's control net --------------------------------------
        full.set_pair(fx.pair()).unwrap();
        let mut a = pois.clone();
        let device = full.correlate(&mut a, rx, ry).unwrap();

        // The same guess, on the same resident images, so the refinement below
        // starts from exactly where the pipeline's did.
        let mut b = pois.clone();
        full.guess(&mut b, rx, ry).unwrap();

        // --- the host's control net ----------------------------------------
        let host_coef = fx.host_coefficients();
        let mut refine_only = GpuIcgn2D1::new().unwrap();
        refine_only
            .set_reference(
                fx.reference.as_slice(),
                &fx.gx,
                &fx.gy,
                fx.reference.dims().0,
                fx.reference.dims().1,
            )
            .unwrap();
        refine_only
            .set_target(&host_coef, fx.reference.dims().0, fx.reference.dims().1)
            .unwrap();
        let host = refine_only.correlate(&b, rx, ry).unwrap();

        // --- compare --------------------------------------------------------
        assert_eq!(device.results.len(), host.len());
        let mut worst_u = 0.0f32;
        let mut worst_v = 0.0f32;
        let mut worst_zncc = 0.0f32;
        let mut differing_iterations = 0usize;
        let mut rejected = 0usize;
        for (i, (d, h)) in device.results.iter().zip(&host).enumerate() {
            if d.zncc < 0.0 || h.zncc < 0.0 {
                assert_eq!(
                    d.zncc < 0.0,
                    h.zncc < 0.0,
                    "POI {i}: one path rejected it and the other did not"
                );
                rejected += 1;
                continue;
            }
            worst_u = worst_u.max((d.params[0] - h.params[0]).abs());
            worst_v = worst_v.max((d.params[3] - h.params[3]).abs());
            worst_zncc = worst_zncc.max((d.zncc - h.zncc).abs());
            if d.iteration != h.iteration {
                differing_iterations += 1;
            }
        }
        let n = device.results.len() - rejected;
        assert!(n > 100, "only {n} POIs were refined");
        eprintln!(
            "{n} POIs ({rejected} rejected by both): worst |du| {worst_u:.3e} px, \
             worst |dv| {worst_v:.3e} px, worst |d ZNCC| {worst_zncc:.3e}, \
             {differing_iterations} stopped at a different iteration"
        );

        // A millipixel. The perturbation is a rounding error in an intensity
        // that spans 255, and the fit averages a thousand of them against a
        // gradient of order 0.5*255 per pixel, so the honest expectation is
        // ~1e-5 px; this bound is two orders above that to absorb the discrete
        // iteration count without becoming a bound that a real difference could
        // hide under. A wrong control net -- the host's filter with a tap
        // dropped, say -- moves the field by ~1e-3 px, well outside this.
        assert!(
            worst_u < 1e-3 && worst_v < 1e-3,
            "the device's control net moved the field by ({worst_u:.3e}, {worst_v:.3e}) px"
        );
        assert!(
            worst_zncc < 1e-4,
            "the device's control net moved the ZNCC by {worst_zncc:.3e}"
        );
    }

    /// The two stages must share one device, or "one upload" is a claim the
    /// type does not keep.
    #[test]
    fn both_stages_report_the_same_device() {
        let full = pipeline_or_skip!();
        assert_eq!(full.device_info().name, full.resampler().device_info().name);
    }

    /// A pipeline with no images is an error, not a silent run over a stale
    /// buffer.
    #[test]
    fn correlating_before_uploading_is_an_error() {
        let mut full = pipeline_or_skip!();
        let mut pois = vec![Poi2D::new(32.0, 32.0)];
        let err = full.correlate(&mut pois, 8, 8).unwrap_err();
        assert!(
            matches!(err, GpuError::Invalid(_)),
            "expected Invalid, got {err:?}"
        );
    }

    /// The warm-up must leave the pipeline unable to correlate until it is
    /// given images again.
    ///
    /// This is the property that makes `warm_up` safe to call before
    /// `set_pair` and dangerous to call after: it swaps the caller's images for
    /// its own 64x64 pattern, and a pipeline that still believed it held the
    /// caller's data would return correlations of the pattern.
    #[test]
    fn warming_up_invalidates_the_uploaded_images() {
        let mut full = pipeline_or_skip!();
        let mut fx = Fixture::new(96, 96, 1.5, 1.5);
        let pois = fx.grid(8, 16.0, 1.5).to_vec();
        full.set_pair(fx.pair()).unwrap();
        assert_ne!(full.dims(), (0, 0));

        let warm = full.warm_up().unwrap();
        assert!(
            warm.as_millis() < 5_000,
            "the warm-up took {warm:?}, which is not a warm-up"
        );
        assert_eq!(
            full.dims(),
            (0, 0),
            "the warm-up must not leave its own images resident"
        );
        let mut out = pois.clone();
        let err = full.correlate(&mut out, 8, 8).unwrap_err();
        assert!(
            matches!(err, GpuError::Invalid(_)),
            "expected Invalid after a warm-up with no images, got {err:?}"
        );

        // And re-uploading puts it back in working order.
        full.set_pair(fx.pair()).unwrap();
        let mut out = pois.clone();
        let report = full.correlate(&mut out, 8, 8).unwrap();
        assert_eq!(report.guessed, pois.len());
    }

    /// A frame that will not run the guess must not send the guess's copy of
    /// the target -- and must not be served it either.
    ///
    /// Two claims, and they need each other.  The skip is the saving, and it is
    /// invisible in the answer: such a frame never runs the guess, so whether
    /// that stage's buffer is current changes nothing anyone can measure.  The
    /// refusal is what makes the skip safe -- without it, a caller that changes
    /// its mind gets a plausible field built from the previous frame's pixels,
    /// which is the one failure mode this whole arrangement can produce.
    #[test]
    fn a_target_uploaded_for_a_temporal_frame_skips_the_guess_copy() {
        let mut full = pipeline_or_skip!();
        let mut fx = Fixture::new(240, 200, 2.4, -1.6);
        let (rx, ry) = (16, 16);
        let pois = fx.grid(rx, 10.0, 2.4).to_vec();
        let (w, h) = fx.reference.dims();

        full.set_reference(fx.reference.as_slice(), &fx.gx, &fx.gy, w, h)
            .unwrap();
        assert_eq!(full.guess_target_uploads(), 0);

        // This frame reuses the previous frame's answer, so it will not guess.
        full.set_target(fx.target.as_slice(), w, h, false).unwrap();
        assert_eq!(
            full.guess_target_uploads(),
            0,
            "the guess's copy went up for a frame that will never read it"
        );

        // The refinement still runs -- it is the stage that asked for a target.
        let (results, _) = full.refine(&pois, rx, ry).unwrap();
        assert_eq!(results.len(), pois.len());

        // Asking for the guess anyway is refused, not answered from the
        // previous frame's pixels.
        let mut stale = pois.clone();
        let err = full.guess(&mut stale, rx, ry).unwrap_err();
        assert!(
            matches!(err, GpuError::Invalid(_)) && err.to_string().contains("stale"),
            "expected the stale-target refusal, got {err:?}"
        );

        // And a frame that does guess sends the copy, exactly once.
        full.set_target(fx.target.as_slice(), w, h, true).unwrap();
        assert_eq!(full.guess_target_uploads(), 1);
        full.guess(&mut stale, rx, ry).unwrap();
    }

    /// A short plane is caught by name rather than read out of bounds.
    #[test]
    fn a_short_plane_is_named_in_the_error() {
        let mut full = pipeline_or_skip!();
        let (w, h) = (32usize, 32usize);
        let img = vec![0.0f32; w * h];
        let err = full
            .set_pair(GpuPair2D {
                reference: &img,
                target: &img,
                gx: &img,
                gy: &img[..10],
                width: w,
                height: h,
            })
            .unwrap_err();
        let text = err.to_string();
        assert!(
            text.contains("gy"),
            "the error should name the plane: {text}"
        );
    }
}
