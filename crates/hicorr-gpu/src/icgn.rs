//! A batched IC-GN driver.
//!
//! # What it does differently from the CPU
//!
//! `hicorr-dic`'s `Icgn2D1` iterates one POI to convergence, then moves to the
//! next. That is the right shape for a CPU -- it keeps one working set in cache
//! and lets rayon spread the POIs over cores -- and it is the wrong shape for a
//! device, for two reasons the benchmarks measure directly.
//!
//! The first is that a single 33x33 subset is far too small to fill a GPU. The
//! resample kernel runs at 22 G samples/s on an RTX 4070, so one subset's 1089
//! samples are 50 nanoseconds of work behind a five-microsecond launch.
//!
//! The second is fatal on its own: **the result must not come back to the
//! host.** Downloading 1089 samples per POI per iteration costs more than the
//! whole CPU computation. Measured over a 65 536-POI batch, the kernel took
//! 3.26 ms and the readback took 134 ms -- a 41x penalty that turns a 14.7x win
//! into a 3x loss.
//!
//! So this driver does four things the CPU loop does not:
//!
//! 1. **One launch for the whole batch.** Every POI advances together.
//! 2. **Nothing crosses the bus inside the loop.** The subsets stay on the
//!    device; the lattices are rebuilt there too, by `icgn_make_grids`, because
//!    reading the warp matrices back to compute them on the host would
//!    reintroduce exactly the round trip the design exists to avoid.
//! 3. **The setup happens on the device too.** This is the change that made the
//!    accelerator worth using. See the next section.
//! 4. **A fixed iteration count, with converged POIs skipped by a mask.** The
//!    alternative -- compacting an active list -- needs the device to report a
//!    count to the host every iteration, which is a synchronising readback and
//!    would undo point 2. So the loop runs `max_iterations` times regardless,
//!    and every per-iteration kernel is gated on `state`: a POI that is
//!    finished is skipped by `icgn_make_grids`, by the resampler and by
//!    `icgn_step`, and `icgn_update` refuses to move it. Its increment is zero,
//!    so it does not move, and the answer is identical.
//!
//!    "Gated" is load-bearing, and this is the part that was wrong for a long
//!    time. The kernels used to be launched over the whole batch with nothing
//!    but `icgn_update` consulting `state`, so a POI finished at iteration two
//!    still paid for its 1089-sample resample and its full `icgn_step`
//!    reduction on every one of the remaining eighteen iterations. The
//!    documentation claimed a frozen POI cost "one branch"; measured, it cost
//!    a full iteration. `icgn_bench`'s cap sweep shows it: the marginal cost of
//!    an iteration was flat from iteration 2 to iteration 20, when a loop that
//!    genuinely skipped finished work would have collapsed to launch overhead.
//!
//!    Gating `icgn_step` also *fixed* an agreement error rather than risking
//!    one. `Icgn2D1` stores the ZNSSD it computed *before* the final update, so
//!    the CPU's answer is evaluated one increment behind the deformation it
//!    reports. Re-running `icgn_step` for a frozen POI recomputed the ZNSSD at
//!    the frozen warp and put the device one increment *ahead*. Skipping leaves
//!    the value from the iteration that converged, which is the one the CPU
//!    reports.
//!
//! # Why the setup had to move
//!
//! The first version of this driver took its starting state from
//! `Icgn2D1::prepare_batch` -- the same code the serial CPU loop runs, which is
//! the obvious way to guarantee the two agree. It was the wrong call, and the
//! benchmark said so in one line:
//!
//! ```text
//! POIs     cpu total   gpu prepare  gpu correlate     gpu total     speedup
//! 3600       66.18ms       88.38ms       48.24ms      136.62ms       0.48x
//! ```
//!
//! `prepare_batch` cost more than the entire CPU run, because it is serial
//! where `compute_all` is parallel, and because its output -- 30 KiB per POI of
//! reference subset, six steepest-descent planes and inverse Hessian -- then had
//! to be uploaded. 110 MB of PCIe for a batch of 3600.
//!
//! None of that is independent information. The reference subset is a crop of
//! an image the device already has; the steepest-descent planes are
//! `(gx, gy) x (1, x, y)`; the Hessian is their Gram matrix. `icgn_setup`
//! recomputes all of it in place, and what crosses the bus per POI is two
//! floats of centre. Per-POI device state falls from 7635 floats to 59, which
//! is also why a 56 169-POI batch now runs instead of exhausting the card.
//!
//! # Equivalence with the CPU
//!
//! Sharing the setup code was the way to keep the two from drifting; that was
//! traded for a test that measures the drift instead. `the_gpu_icgn_agrees_with
//! _the_cpu` runs both paths over the same grid and bounds the disagreement in
//! displacement, ZNCC and iteration count. What genuinely cannot be shared is
//! the order of summation in the reductions -- unavoidable on any parallel
//! device, and the reason the test bounds the difference rather than asserting
//! equality.

use std::sync::Arc;

use cudarc::driver::sys;
use cudarc::driver::{CudaSlice, PushKernelArg};
use hicorr_core::poi::{Poi2D, ZNCC_NAN, ZNCC_NOT_CONVERGED, ZNCC_OUT_OF_BOUNDS};
use hicorr_dic::config::subset_centre;

use crate::device::{GpuDevice, Kernels};
use crate::error::{GpuError, Result};
use crate::kernels;
use crate::resample::GpuResampler;

/// Threads per block. Eight warps, so eight POIs per block.
const BLOCK: u32 = 256;

/// Device state values written by `icgn_setup` and read by `icgn_update`.
mod state {
    /// Not yet converged; still iterating.
    pub const RUNNING: i32 = 0;
    /// Converged, or out of iterations. Frozen.
    pub const DONE: i32 = 1;
    /// The warp became singular mid-iteration.
    pub const SINGULAR: i32 = 2;
    /// Rejected before iterating; `reject_zncc` holds the reason.
    pub const REJECTED: i32 = 3;
}

/// What one POI's correlation produced.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GpuPoiResult {
    /// The six first-order parameters, `[u, ux, uy, v, vx, vy]`.
    pub params: [f32; 6],
    /// The ZNCC, or a sentinel for a POI that did not finish.
    pub zncc: f32,
    /// The norm of the last increment.
    pub convergence: f32,
    /// How many iterations ran.
    pub iteration: i32,
}

impl GpuPoiResult {
    /// A rejected POI, reported with the sentinel that explains it.
    fn rejected(zncc: f32) -> Self {
        GpuPoiResult {
            params: [0.0; 6],
            zncc,
            convergence: 0.0,
            iteration: 0,
        }
    }
}

/// Iteration limits and tolerances, mirroring `Icgn2D1`'s defaults.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GpuIcgnConfig {
    /// Stop when the increment's norm falls below this.
    pub convergence: f32,
    /// Stop after this many iterations regardless.
    pub max_iterations: i32,
}

impl Default for GpuIcgnConfig {
    /// The same defaults the CPU solver uses, from the same constants.
    ///
    /// This is load-bearing rather than tidy. The two engines reduce in
    /// different orders, so a POI sitting on the convergence threshold can stop
    /// a step apart either way; if the thresholds themselves also differ, that
    /// becomes the *typical* case instead of the exception and the device looks
    /// like it is not solving the same problem.
    fn default() -> Self {
        GpuIcgnConfig {
            convergence: hicorr_core::defaults::ICGN_CONVERGENCE,
            max_iterations: hicorr_core::defaults::ICGN_MAX_ITERATIONS,
        }
    }
}

/// A device-resident batched IC-GN solver for 1st-order 2D DIC.
///
/// Owns every buffer a run needs, so correlating a fresh POI set reuses them.
/// Constructing one opens the device and compiles the kernels; that cost is
/// paid once, which is why the type is meant to be built outside any loop.
pub struct GpuIcgn2D1 {
    device: Arc<GpuDevice>,
    kernels: Arc<Kernels>,
    resampler: GpuResampler,
    config: GpuIcgnConfig,

    /// The reference image and its two gradient images, all `width * height`.
    ref_img: CudaSlice<f32>,
    ref_gx: CudaSlice<f32>,
    ref_gy: CudaSlice<f32>,
    dims: (usize, usize),

    // --- per-POI state, all sized to the current batch ---------------------
    ref_mean: CudaSlice<f32>,
    ref_norm: CudaSlice<f32>,
    inv_h: CudaSlice<f32>,
    center: CudaSlice<f32>,
    reject: CudaSlice<f32>,
    warp: CudaSlice<f32>,
    num: CudaSlice<f32>,
    znssd: CudaSlice<f32>,
    dp_norm: CudaSlice<f32>,
    iteration: CudaSlice<i32>,
    state: CudaSlice<i32>,

    /// The batch the buffers currently hold.
    n_poi: usize,
    /// Host-side packing scratch, reused so a correlation allocates nothing.
    staging: Vec<f32>,

    /// The iteration loop recorded into a graph, if one is currently valid.
    ///
    /// Dropped whenever a buffer the recording points at is replaced -- a
    /// larger batch, a new reference, a new target. See
    /// [`GpuIcgn2D1::invalidate_recording`].
    recorded: Option<RecordedLoop>,
    /// How many recordings have been made, and how many have been replayed.
    ///
    /// Two counters rather than one because they answer different questions,
    /// and a graph that is recorded on every call and replayed never is
    /// indistinguishable from a working one if you only time it.
    recordings: usize,
    replays: usize,
}

/// The iteration loop, recorded into a CUDA graph and instantiated.
///
/// This holds the raw `CUgraph`/`CUgraphExec` pair rather than cudarc's
/// `CudaGraph` for one reason: the graph is instantiated with `flags = 0`, and
/// cudarc's safe `end_capture` takes a `CUgraphInstantiate_flags` -- a C enum
/// with no zero variant, so the value this driver accepts is unreachable
/// through it. `flags = 0` rather than `UPLOAD` because this driver rejects
/// `UPLOAD` and `DEVICE_LAUNCH` with `CUDA_ERROR_INVALID_VALUE`; both ask for
/// device-side graph launch, which this GPU does not offer, and `UPLOAD` would
/// only pre-stage the graph at instantiate time instead of at first launch.
///
/// The graph holds **device pointers taken at recording time**. Any of them
/// moving makes the recording wrong rather than slow, which is why every
/// reallocation drops it.
struct RecordedLoop {
    graph: sys::CUgraph,
    exec: sys::CUgraphExec,
    /// The shape the recording was made against. Replaying it against a
    /// different batch or subset is refused rather than attempted.
    n: usize,
    nx: usize,
    ny: usize,
    /// The iteration limits the recording was made with.
    ///
    /// Pinned because both are baked in rather than read at replay: the
    /// iteration count is the loop's *unrolling*, and the tolerance is a kernel
    /// argument. Replaying a 20-iteration recording against a 4-iteration
    /// config would run 20 iterations and return them, which is a wrong answer
    /// rather than a slow one.
    config: GpuIcgnConfig,
}

impl Drop for RecordedLoop {
    fn drop(&mut self) {
        // Best effort, and in the right order: the exec references the graph.
        // There is nowhere to report a failure to, and context teardown
        // reclaims both regardless.
        unsafe {
            let _ = sys::cuGraphExecDestroy(self.exec);
            let _ = sys::cuGraphDestroy(self.graph);
        }
    }
}

impl GpuIcgn2D1 {
    /// Open the device and compile the kernels.
    ///
    /// Returns [`GpuError::Unavailable`] when there is no usable device.
    pub fn new() -> Result<Self> {
        Self::with_config(GpuIcgnConfig::default())
    }

    /// As [`GpuIcgn2D1::new`], with explicit iteration limits.
    pub fn with_config(config: GpuIcgnConfig) -> Result<Self> {
        let resampler = GpuResampler::new()?;
        let device = Arc::clone(resampler.device());
        // All five sources are compiled as one module, so a single NVRTC round
        // trip covers every kernel and one handle reaches all of them.
        let kernels = device.module(
            "icgn",
            &format!(
                "{}\n{}\n{}\n{}\n{}\n{}",
                kernels::RESAMPLE,
                kernels::ICGN_MAKE_GRIDS,
                kernels::ICGN_SETUP_HELPERS,
                kernels::ICGN_SETUP,
                kernels::ICGN_STEP,
                kernels::ICGN_UPDATE
            ),
        )?;
        let stream = Arc::clone(device.stream());
        let f = |what: &'static str| -> Result<CudaSlice<f32>> {
            stream
                .alloc_zeros::<f32>(1)
                .map_err(|e| GpuError::driver(what, e))
        };
        let i = |what: &'static str| -> Result<CudaSlice<i32>> {
            stream
                .alloc_zeros::<i32>(1)
                .map_err(|e| GpuError::driver(what, e))
        };
        Ok(GpuIcgn2D1 {
            device,
            kernels,
            resampler,
            config,
            ref_img: f("alloc ref_img")?,
            ref_gx: f("alloc ref_gx")?,
            ref_gy: f("alloc ref_gy")?,
            dims: (0, 0),
            ref_mean: f("alloc ref_mean")?,
            ref_norm: f("alloc ref_norm")?,
            inv_h: f("alloc inv_h")?,
            center: f("alloc center")?,
            reject: f("alloc reject")?,
            warp: f("alloc warp")?,
            num: f("alloc num")?,
            znssd: f("alloc znssd")?,
            dp_norm: f("alloc dp_norm")?,
            iteration: i("alloc iteration")?,
            state: i("alloc state")?,
            n_poi: 0,
            staging: Vec::new(),
            recorded: None,
            recordings: 0,
            replays: 0,
        })
    }

    /// Drop any recorded loop.
    ///
    /// Called wherever a buffer the recording points at is replaced. A graph
    /// bakes in the addresses its nodes read, so a reallocation does not make
    /// the recording slow -- it makes it wrong, by reading memory that has been
    /// freed or handed to something else.
    fn invalidate_recording(&mut self) {
        self.recorded = None;
    }

    /// Record the iteration loop into a CUDA graph, for replay by
    /// [`GpuIcgn2D1::correlate_recorded`].
    ///
    /// # Preconditions
    ///
    /// The buffers must be **warm**: every allocation the loop would make has to
    /// have happened already. An allocation inside a captured region is not
    /// capturable, so the recording would fail -- and the failure would be
    /// reported as a capture error rather than as a missing warm-up. Correlate
    /// the batch once, at the same `rx`/`ry`, before calling this.
    ///
    /// # Why this is a separate step rather than something `correlate` does
    ///
    /// A recording is only valid for one `(batch, rx, ry)`, and it holds the
    /// stream in recording mode while it is made. A caller that correlates many
    /// frames at one shape -- which is the case this exists for -- records once
    /// and replays per frame; a caller that changes shape would re-record every
    /// time and lose. Keeping it explicit puts that choice where it belongs.
    ///
    /// # It needs the device to itself
    ///
    /// A capture holds *the stream* in recording mode, and `GpuDevice` is a
    /// process-wide singleton backed by one stream -- so anything else issuing
    /// work on it while this runs has that work recorded into the graph instead
    /// of executed. The other caller gets a wrong answer, not an error, which is
    /// the worst way to find out.
    ///
    /// This is not a new constraint so much as the crate's existing one made
    /// load-bearing: [`crate::device`] already documents that `hicorr-gpu` uses
    /// exactly one stream and that anything adding a second must either re-enable
    /// event tracking or synchronise by hand. Recording is the one operation
    /// that *depends* on that, so a caller that shares the device across threads
    /// must not call it. A shipping version would capture on a stream of its own
    /// and bridge it to the caller's with events; that is a change to the stream
    /// model, so it is not attempted here.
    ///
    /// # What it is worth, measured
    ///
    /// Less than the shape of the loop suggests, and the reason is worth having
    /// before reaching for this. A graph removes the *host* cost of queueing the
    /// launches; it does not shorten a single kernel. The iteration's cost here
    /// turns out to be per-POI device work -- about 23 ns per POI -- against a
    /// host saving of roughly 20 us per iteration, so the fraction a graph
    /// removes shrinks as the batch grows:
    ///
    /// | POIs | plain | replayed | ratio |
    /// |---|---|---|---|
    /// | 3 600 | 2.52 ms | 2.22 ms | 1.14x |
    /// | 14 161 | 8.20 ms | 7.76 ms | 1.06x |
    /// | 56 169 | 33.09 ms | 33.20 ms | 1.00x |
    ///
    /// `icgn_bench`'s `graph_ab` reproduces that in one process, and
    /// `HICORR_GRAPH_STEP` moves the batch. So this is worth reaching for only
    /// when the batch is small and the iteration count is not -- and it is
    /// always worth reaching for the counter first, because a replayed loop that
    /// never replayed looks exactly like one that did not help.
    pub fn record_loop(&mut self, rx: i32, ry: i32) -> Result<()> {
        use cudarc::driver::result;
        use cudarc::driver::sys::CUstreamCaptureMode;

        if self.n_poi == 0 {
            return Err(GpuError::Invalid(
                "record_loop needs a batch; upload one first".into(),
            ));
        }
        let (nx, ny) = ((2 * rx + 1) as usize, (2 * ry + 1) as usize);

        // A new recording replaces the old one rather than stacking on it.
        self.invalidate_recording();

        let stream = Arc::clone(self.device.stream());
        stream
            .begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .map_err(|e| GpuError::driver("begin_capture", e))?;
        // Nothing in here executes; the launches are recorded.
        let ran = self.run(nx, ny, rx, ry);
        // Closed whether or not the loop recorded cleanly: a capture left open
        // poisons every later operation on the stream.
        let captured = unsafe { result::stream::end_capture(stream.cu_stream()) };
        let graph = match (ran, captured) {
            (Ok(()), Ok(graph)) => graph,
            (Ok(()), Err(e)) => return Err(GpuError::driver("end_capture", e)),
            (Err(e), Ok(graph)) => {
                // Unusable, so free it rather than leak it.
                unsafe { sys::cuGraphDestroy(graph) };
                return Err(e);
            }
            (Err(e), Err(_)) => return Err(e),
        };

        let mut exec = std::mem::MaybeUninit::<sys::CUgraphExec>::uninit();
        let inst = unsafe { sys::cuGraphInstantiateWithFlags(exec.as_mut_ptr(), graph, 0) };
        if let Err(e) = inst.result() {
            unsafe { sys::cuGraphDestroy(graph) };
            return Err(GpuError::driver("instantiate recorded loop", e));
        }

        self.recorded = Some(RecordedLoop {
            graph,
            exec: unsafe { exec.assume_init() },
            n: self.n_poi,
            nx,
            ny,
            config: self.config,
        });
        self.recordings += 1;
        Ok(())
    }

    /// As [`GpuIcgn2D1::correlate`], but replaying a loop recorded by
    /// [`GpuIcgn2D1::record_loop`] instead of issuing the launches directly.
    ///
    /// # This refuses rather than falls back
    ///
    /// With no recording, or one made for a different shape, this returns an
    /// error. Falling back to the plain loop would be convenient and is
    /// deliberately not done: a fallback makes "the graph did not help"
    /// indistinguishable from "the graph never ran", which is the failure this
    /// whole path was once lost to. Use [`GpuIcgn2D1::replays`] to confirm the
    /// fast path is the one being measured.
    pub fn correlate_recorded(
        &mut self,
        pois: &[Poi2D],
        rx: i32,
        ry: i32,
    ) -> Result<Vec<GpuPoiResult>> {
        let n = pois.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let (nx, ny) = ((2 * rx + 1) as usize, (2 * ry + 1) as usize);
        let exec = match self.recorded.as_ref() {
            Some(r) if (r.n, r.nx, r.ny) == (n, nx, ny) && r.config == self.config => r.exec,
            Some(r) if (r.n, r.nx, r.ny) != (n, nx, ny) => {
                return Err(GpuError::Invalid(format!(
                    "the recorded loop is for {} POIs at {}/{} radii, but this call is \
                     {n} at {rx}/{ry}; record_loop again",
                    r.n,
                    (r.nx - 1) / 2,
                    (r.ny - 1) / 2
                )));
            }
            Some(r) => {
                return Err(GpuError::Invalid(format!(
                    "the recorded loop was made with max_iterations {} / convergence {}, \
                     but the config is now {} / {}; record_loop again",
                    r.config.max_iterations,
                    r.config.convergence,
                    self.config.max_iterations,
                    self.config.convergence
                )));
            }
            None => {
                return Err(GpuError::Invalid(
                    "no recorded loop; call record_loop before correlate_recorded".into(),
                ));
            }
        };

        self.upload(pois)?;
        let stream = self.device.stream();
        unsafe { sys::cuGraphLaunch(exec, stream.cu_stream()) }
            .result()
            .map_err(|e| GpuError::driver("replay recorded loop", e))?;
        self.replays += 1;
        self.download(n)
    }

    /// How many times a recorded loop has been replayed.
    ///
    /// A recorded loop that never replays is the state this counter exists to
    /// make visible; see [`GpuIcgn2D1::correlate_recorded`].
    pub fn replays(&self) -> usize {
        self.replays
    }

    /// How many times the loop has been recorded.
    pub fn recordings(&self) -> usize {
        self.recordings
    }

    /// Upload the reference image and its gradients.
    ///
    /// All three are `width * height` and share a layout. The gradients are the
    /// same ones `Icgn2D1` builds -- whatever gradient operator the caller
    /// chose -- because the Hessian the device forms from them has to be the
    /// Hessian the CPU would have formed.
    pub fn set_reference(
        &mut self,
        image: &[f32],
        gx: &[f32],
        gy: &[f32],
        width: usize,
        height: usize,
    ) -> Result<()> {
        let n = width * height;
        if image.len() < n || gx.len() < n || gy.len() < n {
            return Err(GpuError::Invalid(format!(
                "a {width}x{height} reference needs {n} values per image; got {}, {}, {}",
                image.len(),
                gx.len(),
                gy.len()
            )));
        }
        let stream = Arc::clone(self.device.stream());
        if self.dims != (width, height) {
            // New buffers *and* new width/height baked into the graph's kernel
            // arguments: the recording is unusable either way.
            self.invalidate_recording();
            let alloc = |what: &'static str| -> Result<CudaSlice<f32>> {
                stream
                    .alloc_zeros::<f32>(n)
                    .map_err(|e| GpuError::driver(what, e))
            };
            self.ref_img = alloc("grow ref_img")?;
            self.ref_gx = alloc("grow ref_gx")?;
            self.ref_gy = alloc("grow ref_gy")?;
            self.dims = (width, height);
        }
        for (what, src, dst) in [
            ("upload ref_img", image, &mut self.ref_img),
            ("upload ref_gx", gx, &mut self.ref_gx),
            ("upload ref_gy", gy, &mut self.ref_gy),
        ] {
            let mut d = dst.slice_mut(0..n);
            stream
                .memcpy_htod(&src[..n], &mut d)
                .map_err(|e| GpuError::driver(what, e))?;
        }
        Ok(())
    }

    /// Upload the target image's B-spline coefficients.
    ///
    /// The target is the only image the iteration resamples.
    ///
    /// For a caller that has the raw target image rather than its control net,
    /// [`GpuIcgn2D1::set_target_image`] is the one to use: it costs the same
    /// upload and skips the host-side filter.  This entry point stays because a
    /// caller that already holds coefficients -- or that wants a control net
    /// computed somewhere else -- should not be forced through the device's
    /// filter, and because it is what makes the two comparable.
    pub fn set_target(&mut self, coef: &[f32], width: usize, height: usize) -> Result<()> {
        // The resampler owns the coefficient buffer the loop resamples from,
        // and a new control net may replace it. Dropping the recording is
        // conservative -- a same-size target overwrites in place and would
        // survive -- but it can never be wrong, and the intended use sets the
        // target once and correlates many frames against it.
        self.invalidate_recording();
        self.resampler.set_coefficients(coef, width, height)
    }

    /// Upload the target image and compute its control net on the device.
    ///
    /// Equivalent to `set_target` with the coefficients the host would have
    /// computed, minus the host's pass over every pixel.  See
    /// [`GpuResampler::set_target_image`] for the measurement and for why the
    /// result is not bit-identical to the host's.
    pub fn set_target_image(&mut self, image: &[f32], width: usize, height: usize) -> Result<()> {
        // See `set_target`: a new target may replace the coefficient buffer.
        self.invalidate_recording();
        self.resampler.set_target_image(image, width, height)
    }

    /// What the device says about itself.
    pub fn device_info(&self) -> &crate::device::DeviceInfo {
        self.resampler.device_info()
    }

    /// The resampler this solver drives.
    ///
    /// Exposed so that [`crate::pipeline::GpuPipeline2D`], which owns both
    /// stages, can hand a caller the same resampler it is using rather than a
    /// second one on the same device -- two resamplers would mean two copies of
    /// the target's coefficients and two grid buffers.
    pub fn resampler(&self) -> &GpuResampler {
        &self.resampler
    }

    /// The iteration limits in force.
    pub fn config(&self) -> GpuIcgnConfig {
        self.config
    }

    /// Replace the iteration limits. Used by the benchmark to separate the
    /// transfer cost from the per-iteration cost.
    pub fn config_mut(&mut self) -> &mut GpuIcgnConfig {
        &mut self.config
    }

    /// Correlate a batch of POIs.
    ///
    /// The returned vector is parallel to `pois`: entry `i` describes `pois[i]`,
    /// with a sentinel in `zncc` for a POI that was rejected. A caller writes
    /// them back with `deformation.set_first_order` and `result.zncc`, exactly
    /// as `compute_all` would have.
    ///
    /// `rx` and `ry` are the subset radii. They must be uniform across the
    /// batch: the device derives every sample's row and column from one `nx`,
    /// so a mixed batch would silently scramble the lattices after the first.
    pub fn correlate(&mut self, pois: &[Poi2D], rx: i32, ry: i32) -> Result<Vec<GpuPoiResult>> {
        let n = pois.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        if rx < 1 || ry < 1 {
            return Err(GpuError::Invalid(format!(
                "subset radii must be positive, got ({rx}, {ry})"
            )));
        }
        if self.dims == (0, 0) {
            return Err(GpuError::Invalid(
                "set_reference must be called before correlating".into(),
            ));
        }
        let (nx, ny) = ((2 * rx + 1) as usize, (2 * ry + 1) as usize);

        self.upload(pois)?;
        self.run(nx, ny, rx, ry)?;
        self.download(n)
    }

    /// Apply the checks that need no pixels, pack, and upload.
    fn upload(&mut self, pois: &[Poi2D]) -> Result<()> {
        let n = pois.len();
        // Owned rather than borrowed so that `invalidate_recording` below can
        // take `&mut self` while this is still live.
        let stream = Arc::clone(self.device.stream());
        if self.n_poi != n {
            // Every per-POI buffer is about to be replaced, and a recording
            // holds their addresses.
            self.invalidate_recording();
            let f = |what: &'static str, len: usize| -> Result<CudaSlice<f32>> {
                stream
                    .alloc_zeros::<f32>(len)
                    .map_err(|e| GpuError::driver(what, e))
            };
            let i = |what: &'static str, len: usize| -> Result<CudaSlice<i32>> {
                stream
                    .alloc_zeros::<i32>(len)
                    .map_err(|e| GpuError::driver(what, e))
            };
            self.ref_mean = f("grow ref_mean", n)?;
            self.ref_norm = f("grow ref_norm", n)?;
            self.inv_h = f("grow inv_h", 36 * n)?;
            self.center = f("grow center", 2 * n)?;
            self.reject = f("grow reject", n)?;
            self.warp = f("grow warp", 9 * n)?;
            self.num = f("grow num", 6 * n)?;
            self.znssd = f("grow znssd", n)?;
            self.dp_norm = f("grow dp_norm", n)?;
            self.iteration = i("grow iteration", n)?;
            self.state = i("grow state", n)?;
            self.n_poi = n;
        }

        let (w, h) = (self.dims.0 as f32, self.dims.1 as f32);

        // The host-side half of `Icgn2D1::compute`'s rejection rule: the parts
        // that need no pixels. A non-zero entry means "already rejected, report
        // this", and it doubles as the flag the setup kernel reads.
        let mut rejects = Vec::with_capacity(n);
        self.staging.clear();
        self.staging.reserve(9 * n);
        for poi in pois {
            let d = &poi.deformation;
            let rejected = d.u.abs() >= w
                || d.v.abs() >= h
                || poi.result.zncc < 0.0
                || !d.u.is_finite()
                || !d.v.is_finite();
            rejects.push(if rejected {
                // The CPU keeps an already-negative ZNCC as the reason; only a
                // non-negative one is replaced.
                if poi.result.zncc >= 0.0 {
                    ZNCC_OUT_OF_BOUNDS
                } else {
                    poi.result.zncc
                }
            } else {
                0.0
            });

            // The warp from the six first-order parameters, in the same
            // row-major 3x3 `AffineWarp2D::set_warp` builds. A rejected POI
            // gets zeros: the setup kernel skips it, and this keeps the buffer
            // deterministic rather than stale.
            let p = poi.deformation.first_order();
            if rejected {
                self.staging.extend_from_slice(&[0.0; 9]);
            } else {
                self.staging.extend_from_slice(&[
                    1.0 + p[1],
                    p[2],
                    p[0],
                    p[4],
                    1.0 + p[5],
                    p[3],
                    0.0,
                    0.0,
                    1.0,
                ]);
            }
        }
        let mut warp_dst = self.warp.slice_mut(0..9 * n);
        stream
            .memcpy_htod(&self.staging, &mut warp_dst)
            .map_err(|e| GpuError::driver("upload warp", e))?;

        // The reference slice is cut at integer coordinates -- both here and in
        // the `icgn_setup` kernel, which indexes `ref_img` from
        // `(int)(center - r)` -- so the lattice `icgn_make_grids` builds has to
        // be anchored on that same integer pixel.  Uploading the raw location
        // would anchor it half a pixel away on average and bias every
        // displacement by `-frac(location)`; `subset_centre` is the one
        // definition of the integer, and the CPU solvers use it too.
        let centers: Vec<f32> = pois
            .iter()
            .flat_map(|p| {
                let c = subset_centre(p.location);
                [c.x, c.y]
            })
            .collect();
        let mut center_dst = self.center.slice_mut(0..2 * n);
        stream
            .memcpy_htod(&centers, &mut center_dst)
            .map_err(|e| GpuError::driver("upload center", e))?;

        let mut reject_dst = self.reject.slice_mut(0..n);
        stream
            .memcpy_htod(&rejects, &mut reject_dst)
            .map_err(|e| GpuError::driver("upload reject", e))?;

        // A fresh run starts with every POI active at iteration zero. `state` is
        // written by the setup kernel, but `iteration` is not, so clear it.
        stream
            .memset_zeros(&mut self.iteration)
            .map_err(|e| GpuError::driver("clear iteration", e))?;
        Ok(())
    }

    /// The iteration loop: build lattices, resample, reduce, update -- with
    /// nothing leaving the device.
    fn run(&mut self, nx: usize, ny: usize, rx: i32, ry: i32) -> Result<()> {
        let n = self.n_poi;
        let per = nx * ny;
        let stream = Arc::clone(self.device.stream());
        let setup = self.kernels.function("icgn_setup")?;
        let make_grids = self.kernels.function("icgn_make_grids")?;
        let step = self.kernels.function("icgn_step")?;
        let update = self.kernels.function("icgn_update")?;

        let (rx2, ry2) = ((rx * rx) as f32, (ry * ry) as f32);
        let (rx_f, ry_f) = (rx as f32, ry as f32);
        let (width, height) = (self.dims.0 as i32, self.dims.1 as i32);
        let criterion = self.config.convergence;
        let max_iterations = self.config.max_iterations;

        // One warp per POI, so eight POIs per block.
        let warps_cfg = cudarc::driver::LaunchConfig {
            grid_dim: ((n as u32).div_ceil(8), 1, 1),
            block_dim: (BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };

        // Before the loop, not inside it: `icgn_make_grids` writes into the
        // resampler's grid buffer, so that buffer has to be big enough before
        // the first launch, not merely by the time the resampler runs.
        self.resampler.reserve_for_device_grids(n, nx, ny)?;

        // --- the setup, once ------------------------------------------------
        unsafe {
            stream
                .launch_builder(setup)
                .arg(&self.ref_img)
                .arg(&self.ref_gx)
                .arg(&self.ref_gy)
                .arg(&width)
                .arg(&height)
                .arg(&self.center)
                .arg(&mut self.reject)
                .arg(&mut self.ref_mean)
                .arg(&mut self.ref_norm)
                .arg(&mut self.inv_h)
                .arg(&mut self.state)
                .arg(&rx)
                .arg(&ry)
                .arg(&(nx as i32))
                .arg(&(ny as i32))
                .arg(&(n as i32))
                .launch(warps_cfg)
                .map_err(|e| GpuError::driver("launch icgn_setup", e))?;
        }

        // The mask every per-iteration kernel is gated on: `icgn_setup` fills
        // it, `icgn_update` flips a POI to finished, and the other three read
        // it. Passing it is what makes the fixed iteration count cheap -- see
        // the module note on the loop.
        for _ in 0..max_iterations {
            // Scoped so the mutable borrow of the resampler's grid buffer ends
            // before the resampler is used again below.
            {
                let grid = self.resampler.grid_buffer_mut();
                unsafe {
                    stream
                        .launch_builder(make_grids)
                        .arg(&self.warp)
                        .arg(&self.center)
                        .arg(grid)
                        .arg(&self.state)
                        .arg(&rx_f)
                        .arg(&ry_f)
                        .arg(&(n as i32))
                        .launch(warps_cfg)
                        .map_err(|e| GpuError::driver("launch icgn_make_grids", e))?;
                }
            }
            self.resampler
                .launch_resident(n, nx, ny, Some(&self.state))?;

            unsafe {
                stream
                    .launch_builder(step)
                    .arg(self.resampler.output())
                    .arg(&self.ref_img)
                    .arg(&self.ref_gx)
                    .arg(&self.ref_gy)
                    .arg(&self.ref_mean)
                    .arg(&self.ref_norm)
                    .arg(&self.center)
                    .arg(&self.state)
                    .arg(&mut self.num)
                    .arg(&mut self.znssd)
                    .arg(&width)
                    .arg(&height)
                    .arg(&rx)
                    .arg(&ry)
                    .arg(&(nx as i32))
                    .arg(&(ny as i32))
                    .arg(&(n as i32))
                    .launch(warps_cfg)
                    .map_err(|e| GpuError::driver("launch icgn_step", e))?;

                stream
                    .launch_builder(update)
                    .arg(&self.num)
                    .arg(&self.inv_h)
                    .arg(&mut self.warp)
                    .arg(&mut self.dp_norm)
                    .arg(&mut self.iteration)
                    .arg(&mut self.state)
                    .arg(&criterion)
                    .arg(&max_iterations)
                    .arg(&rx2)
                    .arg(&ry2)
                    .arg(&(n as i32))
                    .launch(warps_cfg)
                    .map_err(|e| GpuError::driver("launch icgn_update", e))?;
            }
        }
        let _ = per;
        Ok(())
    }

    /// Read the batch back and turn it into per-POI results.
    ///
    /// One round trip at the very end, not one per iteration. The ZNCC is
    /// derived from the ZNSSD exactly as the CPU derives it, and the same
    /// sentinels are applied in the same order.
    fn download(&mut self, n: usize) -> Result<Vec<GpuPoiResult>> {
        let stream = self.device.stream();
        let mut warps = vec![0.0f32; 9 * n];
        let mut rejects = vec![0.0f32; n];
        let mut znssd = vec![0.0f32; n];
        let mut dp_norm = vec![0.0f32; n];
        let mut iteration = vec![0i32; n];
        let mut state = vec![0i32; n];

        let copy = |src: &CudaSlice<f32>, dst: &mut [f32], what: &'static str| {
            stream
                .memcpy_dtoh(src, dst)
                .map_err(|e| GpuError::driver(what, e))
        };
        copy(&self.warp, &mut warps, "download warp")?;
        // The device owns this buffer: it overwrites the host's verdict with
        // the reason whenever `icgn_setup` refuses a POI itself, so reading it
        // back is the only way to see those refusals.
        copy(&self.reject, &mut rejects, "download reject")?;
        copy(&self.znssd, &mut znssd, "download znssd")?;
        copy(&self.dp_norm, &mut dp_norm, "download dp_norm")?;
        stream
            .memcpy_dtoh(&self.iteration, &mut iteration)
            .map_err(|e| GpuError::driver("download iteration", e))?;
        stream
            .memcpy_dtoh(&self.state, &mut state)
            .map_err(|e| GpuError::driver("download state", e))?;

        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            // A rejected POI never ran, so its warp and ZNSSD are whatever the
            // buffers held. The host's verdict is the answer, and it is the same
            // one the CPU would have produced.
            if state[i] == state::REJECTED {
                out.push(GpuPoiResult::rejected(rejects[i]));
                continue;
            }
            let w = &warps[i * 9..i * 9 + 9];
            let params = [w[2], w[0] - 1.0, w[1], w[5], w[3], w[4] - 1.0];
            let it = iteration[i];
            let dn = dp_norm[i];
            // `0.5 * (2 - ZNSSD)`, the same expression the CPU uses.
            let mut zncc = 0.5 * (2.0 - znssd[i]);
            match state[i] {
                state::SINGULAR => zncc = ZNCC_NAN,
                // Still running when the loop ended, which only happens with
                // `max_iterations <= 0`. Its ZNSSD is the buffer's initial
                // zero, which would read as a perfect match, so it must not be
                // reported as one.
                state::RUNNING => zncc = ZNCC_NOT_CONVERGED,
                state::DONE => {
                    if dn >= self.config.convergence && it >= self.config.max_iterations {
                        zncc = ZNCC_NOT_CONVERGED;
                    }
                }
                // Unreachable: the kernel writes only the four codes above.
                _ => zncc = ZNCC_NAN,
            }
            if !zncc.is_finite() || !params[0].is_finite() || !params[3].is_finite() {
                zncc = ZNCC_NAN;
            }
            out.push(GpuPoiResult {
                params,
                zncc,
                convergence: dn,
                iteration: it,
            });
        }
        Ok(out)
    }
}

#[cfg(test)]
impl GpuIcgn2D1 {
    /// The device's setup outputs, so a test can compare them with the CPU's
    /// rather than only with the final answer.
    fn peek_setup(&self, n: usize) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let stream = self.device.stream();
        let mut mean = vec![0.0f32; n];
        let mut norm = vec![0.0f32; n];
        let mut inv = vec![0.0f32; 36 * n];
        let copy = |src: &CudaSlice<f32>, dst: &mut [f32], what: &'static str| {
            stream
                .memcpy_dtoh(src, dst)
                .map_err(|e| GpuError::driver(what, e))
        };
        copy(&self.ref_mean, &mut mean, "peek ref_mean")?;
        copy(&self.ref_norm, &mut norm, "peek ref_norm")?;
        copy(&self.inv_h, &mut inv, "peek inv_h")?;
        Ok((mean, norm, inv))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hicorr_core::image::Image2D;
    use hicorr_core::interp::{Bspline2D, Interpolation2D};
    use hicorr_core::poi::grid_poi_2d;
    use hicorr_dic::config::Dic2D;
    use hicorr_dic::icgn::Icgn2D1;

    /// The device state codes must be distinct, or `download` would confuse a
    /// converged POI with a rejected one.
    #[test]
    fn the_state_codes_are_distinct() {
        let codes = [
            state::RUNNING,
            state::DONE,
            state::SINGULAR,
            state::REJECTED,
        ];
        for (i, a) in codes.iter().enumerate() {
            for b in &codes[i + 1..] {
                assert_ne!(a, b, "two device state codes collide");
            }
        }
    }

    /// The sentinels the kernels hard-code, checked against the Rust constants
    /// they are supposed to be.
    ///
    /// CUDA cannot see a Rust `const`, so `icgn_setup` spells `-3` and `-5` out.
    /// This is the thing that stops that from silently drifting.
    #[test]
    fn the_kernel_sentinels_match_the_library() {
        assert_eq!(ZNCC_OUT_OF_BOUNDS, -3.0);
        assert_eq!(ZNCC_NAN, -5.0);
        assert!(crate::kernels::ICGN_SETUP.contains("reject_zncc[poi] = -3.0f"));
        assert!(crate::kernels::ICGN_SETUP.contains("reject_zncc[poi] = -5.0f"));
    }

    /// A deterministic speckle field with spatial correlation.
    fn speckle(w: usize, h: usize, seed: u32) -> Image2D {
        let mut state = seed | 1;
        let mut rand = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state >> 8) as f32 / 16_777_216.0
        };
        let mut field = vec![0.0f32; w * h];
        for v in field.iter_mut() {
            *v = rand() * 255.0;
        }
        let src = field.clone();
        for y in 1..h - 1 {
            for x in 1..w - 1 {
                let mut s = 0.0;
                for dy in 0..3 {
                    for dx in 0..3 {
                        s += src[(y + dy - 1) * w + x + dx - 1];
                    }
                }
                field[y * w + x] = s / 9.0;
            }
        }
        Image2D::from_vec(w, h, field).unwrap()
    }

    /// Translate the image's *content* by `(dx, dy)`.
    ///
    /// `out(x, y) = in(x - dx, y - dy)`, so a feature that sits at `p` in the
    /// source sits at `p + dx` in the result and DIC measures a displacement of
    /// `+dx`. Sampling at `x + dx` instead would move the content the other way
    /// and make the measured displacement the negative of the argument, which is
    /// an easy way to write a test that passes while asserting the wrong sign.
    fn translate(src: &Image2D, dx: f32, dy: f32) -> Image2D {
        let (w, h) = src.dims();
        let mut b = Bspline2D::new(Arc::new(src.clone()));
        b.prepare();
        let mut out = vec![0.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                out[y * w + x] = b.sample(x as f32 - dx, y as f32 - dy);
            }
        }
        Image2D::from_vec(w, h, out).unwrap()
    }

    macro_rules! gpu_or_skip {
        () => {
            match GpuIcgn2D1::new() {
                Ok(g) => g,
                Err(e) if e.is_unavailable() => {
                    eprintln!("skipping: {e}");
                    return;
                }
                Err(e) => panic!("opening the device failed: {e}"),
            }
        };
    }

    fn grid(w: usize, h: usize, margin: f32, step: f32) -> Vec<Poi2D> {
        grid_poi_2d(
            margin,
            w as f32 - margin,
            step,
            margin,
            h as f32 - margin,
            step,
        )
    }

    /// Build a CPU solver and a matching GPU driver over the same images.
    fn pair(
        reference: &Arc<Image2D>,
        target: &Arc<Image2D>,
        rx: i32,
        ry: i32,
    ) -> (Icgn2D1, GpuIcgn2D1, Vec<f32>) {
        let mut cpu = Icgn2D1::builder()
            .images(Arc::clone(reference), Arc::clone(target))
            .subset(rx, ry)
            .interpolation(Box::new(Bspline2D::new(Arc::clone(target))))
            .build()
            .unwrap();
        // `prepare` is what builds the reference gradient map. Without it
        // `reference_gradient` hands back the empty default and the device gets
        // no gradients at all.
        cpu.prepare().unwrap();

        let (w, h) = reference.dims();
        let mut tar = Bspline2D::new(Arc::clone(target));
        tar.prepare();
        let coef = tar.coefficients().to_vec();

        let mut gpu = GpuIcgn2D1::new().unwrap();
        // The gradients the device needs are the ones the CPU solver built, so
        // the two Hessians are formed from identical data.
        let grad = cpu.reference_gradient();
        gpu.set_reference(reference.as_slice(), &grad.gx, &grad.gy, w, h)
            .unwrap();
        gpu.set_target(&coef, w, h).unwrap();
        (cpu, gpu, coef)
    }

    /// The iteration loop is statically capturable, and a captured loop replays
    /// to the identical answer.
    ///
    /// This is what the fixed iteration count buys, beyond simplicity: every
    /// launch in the loop has the same shape on every iteration, and per-POI
    /// termination is a mask on the device rather than a host-side count, so the
    /// *sequence of launches* does not depend on the data. That is exactly what
    /// a CUDA graph requires, and it is worth having because the loop is
    /// host-enqueue bound -- five queued ops per iteration, so recording it
    /// replaces `1 + 5 * max_iterations` host operations with one.
    ///
    /// # Why this test exists before the feature does
    ///
    /// Capturing this loop was tried once and failed in a way that cost a lot to
    /// diagnose. The capture began, was invalidated from inside the loop, and an
    /// invalidated capture *poisons the stream*: every later operation on it
    /// fails, so the symptom surfaced as a readback error (`download warp`) and
    /// pointed at the readback rather than at the launch that broke it. The
    /// cause was cudarc's event tracking, which `GpuDevice::open` now disables.
    ///
    /// So this pins the two things that have to hold before the feature is worth
    /// building: the capture completes at all, and replaying it produces the
    /// same field. The comparison is exact rather than approximate -- the same
    /// kernels over the same buffers, so any difference is a recording error and
    /// not a numerical one.
    ///
    /// # Why this is ignored by default, and what that implies for the feature
    ///
    /// A capture holds *the stream* in recording mode, so nothing else may issue
    /// work on it for the duration. `GpuDevice` is a process-wide singleton
    /// backed by one stream ([`crate::device`]), so this test and every other
    /// CUDA test in the binary contend for that same stream -- and the default
    /// harness runs them on parallel threads. When they overlap, the other
    /// tests' launches are swallowed by the recording instead of executing: run
    /// this test alongside the rest and 17 unrelated tests fail across `fft`,
    /// `fftcc`, `icgn` and `pipeline`, all with driver errors rather than
    /// assertion mismatches. Serially, or with this test skipped, everything is
    /// green. So it is `#[ignore]`d rather than deleted:
    ///
    /// ```text
    /// cargo test -p hicorr-gpu --lib -- --ignored the_iteration_loop_captures
    /// ```
    ///
    /// The constraint is the feature's, not the test's. Replaying a recorded
    /// loop is only sound for a caller that has the stream to itself, which a
    /// batch correlation does but a concurrent caller does not. A shipping
    /// version would have to capture on a stream of its own and bridge it to the
    /// caller's with events; that is a change to the single-stream design, so it
    /// is deliberately not attempted here.
    #[ignore = "captures the process-wide shared stream; run with --ignored, alone"]
    #[test]
    fn the_iteration_loop_captures_into_a_graph_and_replays_identically() {
        use cudarc::driver::sys::{CUstreamCaptureMode, CUstreamCaptureStatus};
        use cudarc::driver::{result, sys};

        let (w, h) = (256usize, 256usize);
        let reference = Arc::new(speckle(w, h, 7));
        let target = Arc::new(translate(&reference, 1.4, -0.9));
        let (rx, ry) = (12i32, 12i32);
        let (_, mut gpu, _) = pair(&reference, &target, rx, ry);
        let pois = grid(w, h, 24.0, 12.0);
        let (nx, ny) = ((2 * rx + 1) as usize, (2 * ry + 1) as usize);
        let n = pois.len();

        // A warm run first, for two reasons. It allocates the resampler's
        // buffers -- an allocation inside the recorded region invalidates a
        // capture, which is the trap `ensure_capacity` sets -- and it produces
        // the answer the replay has to match.
        let plain = gpu.correlate(&pois, rx, ry).unwrap();

        // The same frame again, with the loop recorded and then replayed.
        gpu.upload(&pois).unwrap();
        let stream = Arc::clone(gpu.device.stream());
        stream
            .begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .expect("begin_capture");
        // Nothing in here executes: capture records the launches.
        gpu.run(nx, ny, rx, ry).expect("recording the loop");
        assert_eq!(
            stream.capture_status().ok(),
            Some(CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_ACTIVE),
            "the loop invalidated the capture while recording it"
        );
        // Instantiated with `flags = 0` through the raw call, for two separate
        // reasons. cudarc's safe `end_capture` insists on a
        // `CUgraphInstantiate_flags`, and that enum has no zero variant, so the
        // value we want is unreachable through it. And zero is what we want
        // because this driver rejects `UPLOAD` and `DEVICE_LAUNCH` with
        // `CUDA_ERROR_INVALID_VALUE` -- both ask for device-side graph launch,
        // which this GPU does not offer. `UPLOAD` would only pre-stage the graph
        // at instantiate time instead of at first launch, a one-time cost either
        // way, so nothing is lost.
        let graph =
            unsafe { result::stream::end_capture(stream.cu_stream()) }.expect("ending the capture");
        let mut exec = std::mem::MaybeUninit::<sys::CUgraphExec>::uninit();
        unsafe { sys::cuGraphInstantiateWithFlags(exec.as_mut_ptr(), graph, 0) }
            .result()
            .expect("instantiating the recorded loop");
        let exec = unsafe { exec.assume_init() };

        unsafe { sys::cuGraphLaunch(exec, stream.cu_stream()) }
            .result()
            .expect("replaying the graph");
        unsafe { sys::cuStreamSynchronize(stream.cu_stream()) }
            .result()
            .expect("waiting for the replay");
        let graphed = gpu.download(n).unwrap();

        unsafe { sys::cuGraphExecDestroy(exec) }.result().unwrap();
        unsafe { sys::cuGraphDestroy(graph) }.result().unwrap();

        assert_eq!(graphed.len(), plain.len());
        for (i, (a, b)) in plain.iter().zip(&graphed).enumerate() {
            assert_eq!(
                a.iteration, b.iteration,
                "POI {i}: the replayed loop stopped at a different iteration"
            );
            assert_eq!(
                a.zncc.to_bits(),
                b.zncc.to_bits(),
                "POI {i}: ZNCC differs between the plain loop and the replay"
            );
            for k in 0..6 {
                assert_eq!(
                    a.params[k].to_bits(),
                    b.params[k].to_bits(),
                    "POI {i}: parameter {k} differs between the two"
                );
            }
        }
    }

    /// The load-bearing test: the batched device path must reproduce the
    /// per-POI CPU path.
    ///
    /// The tolerance is on the *displacement*, not on intermediate quantities,
    /// because that is what the library promises. A hundredth of a pixel is two
    /// orders of magnitude below the DIC noise floor for a 25x25 subset, and
    /// still tight enough that a wrong tap, a transposed plane or a missed
    /// composition step fails loudly.
    ///
    /// The iteration count is checked too, but asymmetrically: the *median*
    /// difference must be zero and the worst may be one. The two engines reduce
    /// in different orders, so a POI whose increment lands on the convergence
    /// threshold can cross it a step apart on one side; that is what "converged"
    /// means when two summations disagree in the last ulp, and the extra step
    /// moves the answer by less than the displacement bound anyway. Asserting a
    /// zero median is what keeps that the exception: if the two were solving
    /// subtly different problems, the offset would be typical, not rare.
    ///
    /// The displacement bound was deliberately *not* loosened when this was
    /// tuned. The first run showed a median iteration difference of 1 and a
    /// worst displacement of 1.1e-4 px, which passed; the cause turned out to
    /// be the two solvers defaulting to different convergence criteria (1e-4
    /// against 1e-3), so the device was honestly solving a looser problem. The
    /// fix was to share one constant, and the displacement improved by 3x as a
    /// side effect -- a good reminder that a tolerance loose enough to pass is
    /// not evidence that nothing is wrong.
    #[test]
    fn the_gpu_icgn_agrees_with_the_cpu() {
        let (w, h) = (256usize, 256usize);
        let reference = Arc::new(speckle(w, h, 7));
        // A rigid sub-pixel shift, which IC-GN should recover from a zero guess.
        let (dx, dy) = (1.4f32, -0.9f32);
        let target = Arc::new(translate(&reference, dx, dy));
        let (rx, ry) = (12i32, 12i32);
        let (cpu, mut gpu, _) = pair(&reference, &target, rx, ry);

        let mut cpu_pois = grid(w, h, 24.0, 12.0);
        let mut ws = cpu.workspace();
        for p in cpu_pois.iter_mut() {
            cpu.compute(p, &mut ws);
        }

        let gpu_pois = grid(w, h, 24.0, 12.0);
        let got = gpu.correlate(&gpu_pois, rx, ry).unwrap();
        assert_eq!(got.len(), cpu_pois.len());

        let mut worst_uv = 0.0f32;
        let mut worst_zncc = 0.0f32;
        let mut iter_diffs: Vec<i32> = Vec::with_capacity(got.len());
        let mut checked = 0usize;
        for (a, b) in cpu_pois.iter().zip(&got) {
            assert!(
                a.result.zncc > 0.0 && b.zncc > 0.0,
                "cpu zncc {} vs gpu zncc {} at ({}, {}); gpu iteration {} convergence {} params {:?}",
                a.result.zncc,
                b.zncc,
                a.location.x,
                a.location.y,
                b.iteration,
                b.convergence,
                b.params
            );
            let d = ((a.deformation.u - b.params[0]).powi(2)
                + (a.deformation.v - b.params[3]).powi(2))
            .sqrt();
            worst_uv = worst_uv.max(d);
            worst_zncc = worst_zncc.max((a.result.zncc - b.zncc).abs());
            iter_diffs.push((a.result.iteration as i32 - b.iteration).abs());
            checked += 1;
        }
        iter_diffs.sort_unstable();
        let worst_iter = *iter_diffs.last().unwrap();
        let median_iter = iter_diffs[iter_diffs.len() / 2];
        eprintln!(
            "checked {checked} POIs: worst |du,dv| {worst_uv:.6} px, \
             worst |dZNCC| {worst_zncc:.6}, |diteration| median {median_iter} worst {worst_iter}"
        );
        assert!(checked > 300, "only {checked} POIs were compared");
        assert!(
            worst_uv < 0.01,
            "worst displacement disagreement {worst_uv} px over {checked} POIs"
        );
        assert!(
            worst_zncc < 1e-3,
            "worst ZNCC disagreement {worst_zncc} over {checked} POIs"
        );
        assert_eq!(
            median_iter, 0,
            "the typical POI took a different number of iterations"
        );
        assert!(
            worst_iter <= 1,
            "an iteration count differed by {worst_iter}, more than a flat \
             optimum explains; the two paths are converging to different places"
        );

        // And the recovered shift must be the one that was applied.
        let mean_u: f32 = got.iter().map(|r| r.params[0]).sum::<f32>() / got.len() as f32;
        let mean_v: f32 = got.iter().map(|r| r.params[3]).sum::<f32>() / got.len() as f32;
        assert!((mean_u - dx).abs() < 0.05, "mean u {mean_u}, applied {dx}");
        assert!((mean_v - dy).abs() < 0.05, "mean v {mean_v}, applied {dy}");
    }

    /// The iteration cap must not change the answer.
    ///
    /// This is the invariant the gated loop exists to provide, and the one it
    /// did *not* provide for most of the project's life. A POI's answer is fixed
    /// the moment it converges: `Icgn2D1` stores the ZNSSD from *before* its
    /// final update, so nothing that happens afterwards may touch it. A kernel
    /// that keeps working on a frozen POI -- which is what `icgn_step` did, and
    /// the resampler with it -- recomputes that ZNSSD one increment further
    /// along, and the reported ZNCC then depends on how many iterations were
    /// *allowed* rather than on how many were *needed*.
    ///
    /// So: one POI, run at exactly the cap it converged at and again at one
    /// iteration past it, must agree bit for bit. `max_iterations` is a budget,
    /// not a parameter of the answer, and this is what says so.
    ///
    /// The convergence criterion is deliberately loose. It makes the final
    /// increment large, so the ZNSSD it moves by is orders of magnitude above
    /// f32 noise -- a tight criterion would leave the two runs differing in the
    /// last bit or two, and the test would pass on an ungated loop.
    #[test]
    fn the_iteration_cap_does_not_change_the_answer() {
        let (w, h) = (128usize, 128usize);
        let reference = Arc::new(speckle(w, h, 11));
        let target = Arc::new(translate(&reference, 1.4, -0.9));
        let (rx, ry) = (12i32, 12i32);
        let (_cpu, mut gpu, _) = pair(&reference, &target, rx, ry);

        // A single POI, far enough from the border that `icgn_setup` admits it.
        let mut pois = grid(w, h, 40.0, 20.0);
        pois.truncate(1);
        assert_eq!(pois.len(), 1);

        let saved = gpu.config();
        let loose = GpuIcgnConfig {
            convergence: 0.05,
            max_iterations: saved.max_iterations,
        };

        *gpu.config_mut() = loose;
        let k = gpu.correlate(&pois, rx, ry).unwrap()[0].iteration;
        assert!(
            k >= 2 && k < saved.max_iterations,
            "the POI needed {k} iterations, which leaves no room to run past it"
        );

        let mut at = |cap: i32| {
            *gpu.config_mut() = GpuIcgnConfig {
                max_iterations: cap,
                ..loose
            };
            gpu.correlate(&pois, rx, ry).unwrap().remove(0)
        };
        let exact = at(k);
        let past = at(k + 1);
        let way_past = at(saved.max_iterations);

        assert_eq!(
            exact.iteration, k,
            "the POI took {k} iterations but reported {}",
            exact.iteration
        );
        for (label, r) in [("cap = k + 1", &past), ("cap = max_iterations", &way_past)] {
            assert_eq!(
                exact.params, r.params,
                "{label} moved the deformation; the POI was not frozen"
            );
            assert_eq!(
                exact.zncc.to_bits(),
                r.zncc.to_bits(),
                "{label} changed the ZNCC from {} to {}; a finished POI was stepped again",
                exact.zncc,
                r.zncc
            );
            assert_eq!(
                exact.convergence.to_bits(),
                r.convergence.to_bits(),
                "{label} changed the final increment"
            );
            assert_eq!(exact.iteration, r.iteration, "{label} changed the count");
        }

        *gpu.config_mut() = saved;
    }

    /// The device's setup must reproduce the CPU's, quantity for quantity.
    ///
    /// The end-to-end test below would also catch a wrong Hessian, but only as
    /// a disagreement in the answer. This says *which* quantity diverged, and
    /// it is here because the Hessian was in fact wrong in a way that made
    /// every POI singular: the 21 accumulators are filled column by column --
    /// all pairs against `d0`, then all against `d1` -- and were being written
    /// into a row-major matrix, so the result was not even symmetric and
    /// Cholesky refused it. Nothing downstream could report that as anything
    /// more specific than "the device produced no results".
    #[test]
    fn the_device_setup_matches_the_cpu() {
        let (w, h) = (192usize, 192usize);
        let reference = Arc::new(speckle(w, h, 31));
        let target = Arc::new(translate(&reference, 0.7, -0.5));
        let (rx, ry) = (10i32, 10i32);
        let (cpu, mut gpu, _) = pair(&reference, &target, rx, ry);

        let pois = grid(w, h, 20.0, 24.0);
        let mut ws = cpu.workspace();
        let prepared = cpu.prepare_batch(&mut pois.clone(), &mut ws);
        // Run the device so its setup buffers are populated for this batch.
        gpu.correlate(&pois, rx, ry).unwrap();
        let (means, norms, inv_h) = gpu.peek_setup(pois.len()).unwrap();

        let (nx, ny) = ((2 * rx + 1) as usize, (2 * ry + 1) as usize);
        let per = nx * ny;
        let src = reference.as_slice();
        let mut checked = 0usize;
        for (i, p) in prepared.iter().enumerate() {
            let Some(p) = p else { continue };
            checked += 1;

            // The reference norm, which scales the whole error term.
            assert!(
                (norms[i] - p.ref_norm).abs() <= 1e-4 * p.ref_norm,
                "POI {i}: ref_norm {} vs {}",
                norms[i],
                p.ref_norm
            );

            // The reference mean, recomputed here from the image so that the
            // comparison does not go through the same code that produced it.
            let c0 = (pois[i].location.x - rx as f32) as i32;
            let r0 = (pois[i].location.y - ry as f32) as i32;
            let mut sum = 0.0f64;
            for r in 0..ny {
                let row = (r0 + r as i32) as usize * w + c0 as usize;
                for c in 0..nx {
                    sum += src[row + c] as f64;
                }
            }
            let mean = (sum / per as f64) as f32;
            assert!(
                (means[i] - mean).abs() < 1e-3,
                "POI {i}: ref_mean {} vs {mean}",
                means[i]
            );

            // The inverse Hessian. Compared relative to the largest entry,
            // because the Hessian's own scale is set by the gradient magnitude
            // and means nothing on its own. A transposed fill would give values
            // that differ by far more than this.
            let scale = p
                .inv_hessian
                .iter()
                .fold(0.0f32, |a, b| a.max(b.abs()))
                .max(f32::MIN_POSITIVE);
            let worst = inv_h[i * 36..i * 36 + 36]
                .iter()
                .zip(&p.inv_hessian)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                worst <= 1e-3 * scale,
                "POI {i}: inverse Hessian differs by {worst:e} against a scale of {scale:e}"
            );
        }
        assert!(checked > 20, "only {checked} POIs were compared");
    }

    /// A POI whose subset would run off the image must be reported, not read.
    ///
    /// The rule has to be the CPU's, because a caller switching accelerators
    /// should not see the POI count change. The grid here reaches the margin
    /// where the last row and column of POIs are refused.
    #[test]
    fn out_of_bounds_pois_are_reported_the_same_way() {
        let (w, h) = (128usize, 128usize);
        let reference = Arc::new(speckle(w, h, 19));
        let target = Arc::new(translate(&reference, 0.3, -0.4));
        let (rx, ry) = (12i32, 12i32);
        let (cpu, mut gpu, _) = pair(&reference, &target, rx, ry);

        // Radius 12 needs 12 pixels of margin; 8 does not have them.
        let mut cpu_pois = grid(w, h, 8.0, 16.0);
        let mut ws = cpu.workspace();
        for p in cpu_pois.iter_mut() {
            cpu.compute(p, &mut ws);
        }
        let gpu_pois = grid(w, h, 8.0, 16.0);
        let got = gpu.correlate(&gpu_pois, rx, ry).unwrap();

        let mut refused = 0usize;
        for (a, b) in cpu_pois.iter().zip(&got) {
            let cpu_ok = a.result.zncc > 0.0;
            let gpu_ok = b.zncc > 0.0;
            assert_eq!(
                cpu_ok, gpu_ok,
                "at ({}, {}) the CPU said {} and the device said {}",
                a.location.x, a.location.y, a.result.zncc, b.zncc
            );
            if !cpu_ok {
                assert_eq!(a.result.zncc, b.zncc, "different reasons for refusal");
                refused += 1;
            }
        }
        assert!(refused > 0, "the fixture did not reach the image margin");
    }

    /// A POI that the caller has already rejected must be passed through with
    /// its own sentinel rather than silently correlated.
    #[test]
    fn a_pre_rejected_poi_keeps_its_sentinel() {
        let (w, h) = (128usize, 128usize);
        let reference = Arc::new(speckle(w, h, 23));
        let target = Arc::new(translate(&reference, 0.0, 0.0));
        let (_, mut gpu, _) = pair(&reference, &target, 10, 10);

        let mut pois = grid(w, h, 20.0, 20.0);
        pois[0].result.zncc = ZNCC_NOT_CONVERGED;
        // A displacement larger than the image, which the CPU also refuses.
        pois[1].deformation.u = 1e6;

        let got = gpu.correlate(&pois, 10, 10).unwrap();
        assert_eq!(got[0].zncc, ZNCC_NOT_CONVERGED, "a prior sentinel was lost");
        assert_eq!(got[1].zncc, ZNCC_OUT_OF_BOUNDS);
        assert!(got[2..].iter().all(|r| r.zncc > 0.0));
    }

    /// A flat reference has no gradient to solve along. Both paths must say so
    /// rather than divide by zero and report a confident number.
    #[test]
    fn a_flat_reference_is_refused() {
        let (w, h) = (96usize, 96usize);
        let flat = Arc::new(Image2D::from_vec(w, h, vec![40.0f32; w * h]).unwrap());
        let target = Arc::new(translate(&flat, 0.5, 0.5));
        let (_, mut gpu, _) = pair(&flat, &target, 8, 8);

        let pois = grid(w, h, 16.0, 16.0);
        let got = gpu.correlate(&pois, 8, 8).unwrap();
        assert!(
            got.iter().all(|r| r.zncc < 0.0),
            "a flat reference produced a positive ZNCC"
        );
    }

    /// An empty batch is not an error; it is a batch with nothing to do.
    #[test]
    fn an_empty_batch_is_empty() {
        let mut gpu = gpu_or_skip!();
        assert!(gpu.correlate(&[], 8, 8).unwrap().is_empty());
    }

    /// Correlating before a reference has been uploaded must fail rather than
    /// read the initial one-element allocation.
    #[test]
    fn correlating_without_a_reference_is_an_error() {
        let mut gpu = gpu_or_skip!();
        let pois = vec![Poi2D::new(64.0, 64.0)];
        assert!(gpu.correlate(&pois, 8, 8).is_err());
    }

    /// Correlating the same POIs twice must give the same answer, so that a
    /// driver reused across a pipeline does not carry state between runs.
    ///
    /// This is what the `state` and `iteration` buffers are cleared for; a
    /// missing reset shows up as the second run reporting zero iterations.
    #[test]
    fn a_second_run_reproduces_the_first() {
        let (w, h) = (160usize, 160usize);
        let reference = Arc::new(speckle(w, h, 13));
        let target = Arc::new(translate(&reference, -1.2, 0.7));
        let (_, mut gpu, _) = pair(&reference, &target, 10, 10);

        let pois = grid(w, h, 20.0, 16.0);
        let first = gpu.correlate(&pois, 10, 10).unwrap();
        let second = gpu.correlate(&pois, 10, 10).unwrap();
        assert_eq!(first.len(), second.len());
        for (a, b) in first.iter().zip(&second) {
            assert_eq!(a.params, b.params, "a reused driver drifted between runs");
            assert_eq!(a.zncc, b.zncc);
            assert_eq!(a.iteration, b.iteration);
        }
        assert!(
            first.iter().any(|r| r.iteration > 1),
            "the fixture converged in one step, so this proves nothing"
        );
    }

    /// A batch larger than the initial buffers must grow them, and a smaller
    /// batch arriving afterwards must not read the larger one's leftovers.
    #[test]
    fn the_buffers_grow_and_shrink_correctly() {
        let (w, h) = (192usize, 192usize);
        let reference = Arc::new(speckle(w, h, 29));
        let target = Arc::new(translate(&reference, 0.8, 0.6));
        let (cpu, mut gpu, _) = pair(&reference, &target, 8, 8);

        let big = grid(w, h, 16.0, 8.0);
        let small = grid(w, h, 40.0, 24.0);
        let big_got = gpu.correlate(&big, 8, 8).unwrap();
        let small_got = gpu.correlate(&small, 8, 8).unwrap();

        for (pois, got) in [(&big, &big_got), (&small, &small_got)] {
            let mut cpu_pois: Vec<Poi2D> = pois.clone();
            let mut ws = cpu.workspace();
            for p in cpu_pois.iter_mut() {
                cpu.compute(p, &mut ws);
            }
            let worst = cpu_pois
                .iter()
                .zip(got)
                .map(|(a, b)| {
                    ((a.deformation.u - b.params[0]).powi(2)
                        + (a.deformation.v - b.params[3]).powi(2))
                    .sqrt()
                })
                .fold(0.0f32, f32::max);
            assert!(
                worst < 0.01,
                "worst {worst} px on a {} POI batch",
                pois.len()
            );
        }
    }
}
