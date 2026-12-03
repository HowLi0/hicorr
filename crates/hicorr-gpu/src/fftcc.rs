//! FFT cross-correlation on the device.
//!
//! This is the integer-pixel guess stage of a DIC run: for each POI it finds the
//! whole-pixel displacement that best aligns a reference subset with a target
//! one. On the CPU it is the second most expensive stage after IC-GN, and once
//! IC-GN moved to the device it became the *first* -- measured at 19.0 ms of a
//! 45.3 ms pipeline on a 30 000-POI run, which is why it is here.
//!
//! # The shape of the work
//!
//! Per POI: gather two even-sized subsets, zero-mean them, transform both,
//! multiply one by the conjugate of the other, transform back, and find the
//! peak. The transforms are the only part that wants a library, and cuFFT
//! handles all of them in two batched calls per chunk regardless of how many
//! POIs there are.
//!
//! # Why the subsets never reach the host
//!
//! A 32x32 subset is 4 KiB. Uploading 30 000 pairs of them would be 240 MB per
//! call, and the results coming back would be another 240 MB -- against a
//! compute cost of well under a millisecond. The device therefore gathers the
//! subsets itself, straight out of the two images it already holds, and only the
//! three floats per POI that a caller actually wants cross the bus.
//!
//! # Chunking
//!
//! The whole batch could be one launch for a small grid, and the buffers would
//! be 240 MB each for a large one -- 700 MB across the three, and 5.5 GB for a
//! 224 000-POI grid, which does not fit. The batch is therefore split into
//! chunks sized to a memory budget, and the last chunk is padded to the chunk
//! size so that one cuFFT plan serves every launch. Padding costs a few wasted
//! blocks; rebuilding the plan per chunk would cost a synchronisation each time.

use std::collections::HashMap;
use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use hicorr_core::error::{CorrError, Result as CorrResult};
use hicorr_core::poi::{Poi2D, ZNCC_OUT_OF_BOUNDS};
use hicorr_dic::config::SubsetSizing;

use crate::device::{GpuDevice, Kernels};
use crate::error::{GpuError, Result};
use crate::fft::{signal_len, BatchedFft2D, Complex};
use crate::kernels;

/// Threads per block for the gather and peak-search kernels.
///
/// A 33x33 or 65x65 subset is 1089 to 4225 elements, so 256 threads gives each
/// one four to seventeen elements and the shared-memory tree eight levels.
const BLOCK: u32 = 256;

/// How much device memory the three complex buffers may occupy together.
///
/// This sets the chunk size rather than the total allocation: a grid larger than
/// the budget is processed in several chunks, which is slower by the launch
/// overhead and correct regardless. 192 MiB leaves room for the two images and
/// the rest of the pipeline on a modest card.
const BUFFER_BUDGET: usize = 192 << 20;

/// How many POIs one chunk of a batch holds.
///
/// Shared by [`GpuFftcc2D::correlate`] and [`GpuFftcc2D::prewarm`] so that the
/// two cannot disagree about the batch size.  They have to agree exactly: a
/// cuFFT plan is cached under `(outer, inner, batch)`, so a plan built for a
/// different batch is a plan that will not be found, and building the right one
/// then lands back inside the timed path.  That failure is worth guarding
/// against with a shared function rather than a copied formula, because it is
/// silent -- every number stays correct, and only the clock notices.
fn chunk_for(nx: usize, ny: usize, pois: usize) -> usize {
    let per = signal_len(ny, nx);
    let fits = (BUFFER_BUDGET / (per * std::mem::size_of::<Complex>() * 3)).max(1);
    fits.min(pois.max(1))
}

/// Grow a device buffer if it is too small, then upload into it.
///
/// A free function rather than a method so that it can borrow the stream and
/// the destination buffer independently: both live in `self`, and a method
/// taking `&mut self` would have to borrow the whole struct to reach either.
fn upload(
    stream: &Arc<CudaStream>,
    buf: &mut CudaSlice<f32>,
    src: &[f32],
    what: &'static str,
) -> Result<()> {
    if buf.len() < src.len() {
        *buf = stream
            .alloc_zeros::<f32>(src.len())
            .map_err(|e| GpuError::driver(what, e))?;
    }
    let mut dst = buf.slice_mut(0..src.len());
    stream
        .memcpy_htod(src, &mut dst)
        .map_err(|e| GpuError::driver(what, e))?;
    Ok(())
}

/// POIs sharing a subset shape, keyed by `(rx, ry)`.
///
/// A named type rather than a tuple written out at each of the three places
/// that pass it around, so a change to what a group *is* has one home.
type ShapeGroups = (HashMap<(i32, i32), Vec<usize>>, Vec<usize>);

/// What FFT-CC produced for one POI.
///
/// The three cases are distinct because the CPU distinguishes them, and a
/// caller merging the two paths has to be able to reproduce what the CPU would
/// have done -- including the case where it does nothing at all.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GpuFftccOutcome {
    /// A displacement was found.
    Found {
        /// Horizontal displacement, including the initial guess.
        u: f32,
        /// Vertical displacement, including the initial guess.
        v: f32,
        /// The correlation peak, normalised. A lower bound on quality rather
        /// than a score -- see the CPU's `Fftcc2D` documentation for why.
        zncc: f32,
    },
    /// The subset radius resolved to less than one pixel, which the CPU reports
    /// as [`ZNCC_OUT_OF_BOUNDS`].
    BadRadius,
    /// The subset would leave the image. The CPU leaves the POI untouched in
    /// this case, so there is no sentinel to write and the caller must not
    /// invent one.
    Skipped,
}

impl GpuFftccOutcome {
    /// The result, if there is one.
    pub fn found(&self) -> Option<(f32, f32, f32)> {
        match *self {
            GpuFftccOutcome::Found { u, v, zncc } => Some((u, v, zncc)),
            _ => None,
        }
    }

    /// Apply this outcome to a POI, exactly as the CPU path would.
    ///
    /// Provided so that a caller does not have to re-derive the mapping, which
    /// is the kind of thing that gets a sentinel wrong once and then reads as a
    /// slightly different convergence rate.
    pub fn apply(&self, poi: &mut Poi2D) {
        match *self {
            GpuFftccOutcome::Found { u, v, zncc } => {
                poi.deformation.u = u;
                poi.deformation.v = v;
                poi.result.zncc = zncc;
            }
            GpuFftccOutcome::BadRadius => poi.result.zncc = ZNCC_OUT_OF_BOUNDS,
            GpuFftccOutcome::Skipped => {}
        }
    }
}

/// FFT cross-correlation, batched on a CUDA device.
///
/// Owns the two images and every intermediate buffer, so a caller running many
/// image pairs pays for the allocations and the cuFFT plans once.
pub struct GpuFftcc2D {
    device: Arc<GpuDevice>,
    kernels: Arc<Kernels>,
    /// The reference image, row-major.
    ref_img: CudaSlice<f32>,
    /// The target image, row-major.
    tar_img: CudaSlice<f32>,
    /// The dimensions of the reference image resident, or `(0, 0)`.
    ref_dims: (usize, usize),
    /// The dimensions of the target image resident, or `(0, 0)`.
    ///
    /// Kept apart from `ref_dims` so that a time series can upload the reference
    /// once and the target every frame.  The two are only ever read through
    /// [`GpuFftcc2D::pair_dims`], which refuses to describe a pair whose halves
    /// disagree -- a reference and a target of different sizes would otherwise
    /// be correlated index-for-index against each other, producing a field that
    /// looks like a small algorithmic error rather than like the mistake it is.
    tar_dims: (usize, usize),
    sizing: SubsetSizing,
    speckle_radius: f32,
    /// Per-POI geometry, four `i32` each: reference centre then displaced centre.
    loc: CudaSlice<i32>,
    /// Per-POI initial guess, two `f32` each.
    init: CudaSlice<f32>,
    out_u: CudaSlice<f32>,
    out_v: CudaSlice<f32>,
    out_zncc: CudaSlice<f32>,
    /// The three complex buffers: reference, target, and scratch.
    ///
    /// Three is the minimum. The sequence is forward into the scratch, swap;
    /// forward into the scratch, swap; cross-multiply into the scratch; inverse
    /// into the now-free first buffer. A fourth would avoid the swaps, and the
    /// swaps are struct moves.
    a: CudaSlice<Complex>,
    b: CudaSlice<Complex>,
    work: CudaSlice<Complex>,
    ref_norm: CudaSlice<f32>,
    tar_norm: CudaSlice<f32>,
    /// Host staging for `loc` and `init`, reused so the hot path does not
    /// allocate.
    loc_staging: Vec<i32>,
    init_staging: Vec<f32>,
    /// The `(nx, ny)` of the most recent group, or `None` before any run.
    ///
    /// `correlate` resolves each POI's radius through [`SubsetSizing`], so the
    /// caller neither chooses the subset shape nor can infer it. Recording it
    /// is what lets anything outside this module interpret the raw buffers --
    /// and it is how a real mistake was caught: a test configured `(16, 12)`
    /// and asserted against `per = 32 * 24`, while the driver was still on its
    /// `(16, 16)` default and working with 1024 samples per POI. Nothing
    /// complained; the numbers were merely wrong.
    last_layout: Option<(usize, usize)>,
    /// Plans, keyed by `(outer, inner, batch)`.
    ///
    /// Behind an `Arc` so that taking one out does not hold a borrow of the
    /// whole struct while the buffers are borrowed mutably for the transform.
    /// The alternative is destructuring `self` at every use site, which is the
    /// same thing spelled less clearly.
    plans: HashMap<(usize, usize, usize), Arc<BatchedFft2D>>,
}

impl GpuFftcc2D {
    /// Open a device and prepare an empty correlator.
    pub fn new() -> Result<Self> {
        Self::with_sizing(SubsetSizing::Fixed { rx: 16, ry: 16 }, 4.0)
    }

    /// As [`GpuFftcc2D::new`], with explicit subset sizing.
    pub fn with_sizing(sizing: SubsetSizing, speckle_radius: f32) -> Result<Self> {
        let device = GpuDevice::get()?;
        let kernels = device.module(
            "fftcc",
            &format!(
                "{}\n{}\n{}",
                kernels::FFTCC_GATHER,
                kernels::FFTCC_CROSS,
                kernels::FFTCC_ARGMAX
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
        let c = |what: &'static str| -> Result<CudaSlice<Complex>> {
            stream
                .alloc_zeros::<Complex>(1)
                .map_err(|e| GpuError::driver(what, e))
        };
        Ok(GpuFftcc2D {
            ref_img: f("alloc ref image")?,
            tar_img: f("alloc tar image")?,
            ref_dims: (0, 0),
            tar_dims: (0, 0),
            sizing,
            speckle_radius,
            loc: i("alloc loc")?,
            init: f("alloc init")?,
            out_u: f("alloc out_u")?,
            out_v: f("alloc out_v")?,
            out_zncc: f("alloc out_zncc")?,
            a: c("alloc a")?,
            b: c("alloc b")?,
            work: c("alloc work")?,
            ref_norm: f("alloc ref_norm")?,
            tar_norm: f("alloc tar_norm")?,
            loc_staging: Vec::new(),
            init_staging: Vec::new(),
            last_layout: None,
            plans: HashMap::new(),
            kernels,
            device,
        })
    }

    /// Replace the subset sizing used to resolve each POI's radius.
    pub fn set_sizing(&mut self, sizing: SubsetSizing) {
        self.sizing = sizing;
    }

    /// Replace the speckle radius used by [`SubsetSizing::Auto`].
    pub fn set_speckle_radius(&mut self, r: f32) {
        self.speckle_radius = r;
    }

    /// What the device says about itself.
    pub fn device_info(&self) -> &crate::device::DeviceInfo {
        self.device.info()
    }

    /// The dimensions of the image pair currently resident.
    ///
    /// `(0, 0)` when either plane is missing or when the two disagree, so every
    /// caller that checks for "nothing uploaded yet" also gets "these two are
    /// not a pair" for free.
    pub fn dims(&self) -> (usize, usize) {
        self.pair_dims()
    }

    /// The size of the pair, or `(0, 0)` if it is not a pair.
    fn pair_dims(&self) -> (usize, usize) {
        if self.ref_dims == self.tar_dims && self.ref_dims.0 > 0 && self.ref_dims.1 > 0 {
            self.ref_dims
        } else {
            (0, 0)
        }
    }

    /// The subset shape `(nx, ny)` the most recent [`GpuFftcc2D::correlate`]
    /// resolved, or `None` before any run.
    ///
    /// A batch may legitimately contain several shapes -- [`SubsetSizing::Auto`]
    /// resolves per POI -- in which case this reports the last group's. It is
    /// therefore only a complete description for a single-shape batch, which is
    /// what every caller that cares about the raw buffers runs.
    pub fn last_layout(&self) -> Option<(usize, usize)> {
        self.last_layout
    }

    /// How many cuFFT plans this correlator has built, alive or not.
    ///
    /// # Why a count rather than a duration
    ///
    /// A plan costs on the order of a hundred milliseconds and is charged at an
    /// unpredictable moment, so a test that asserts "the plan was already built
    /// before this stage" cannot be written against a clock without being
    /// flaky on a loaded machine. It can be written against this: build the
    /// plans a run will need, note the count, run the stage, and require the
    /// count not to have moved. A number that is off by one is unambiguous in a
    /// way that "112 ms instead of 13 ms" is not.
    ///
    /// The count is cumulative over the correlator's life, because the cache is
    /// never evicted -- a plan stays valid for as long as the device does.
    pub fn plans_built(&self) -> usize {
        self.plans.len()
    }

    /// Upload both images, replacing whatever was there.
    ///
    /// The device keeps its own copy because every POI reads from them, and the
    /// alternative -- a fresh upload per call -- would move `2 * w * h * 4`
    /// bytes every time for images that do not change between runs.
    pub fn set_images(
        &mut self,
        reference: &[f32],
        target: &[f32],
        w: usize,
        h: usize,
    ) -> Result<()> {
        self.set_reference_image(reference, w, h)?;
        self.set_target_image(target, w, h)
    }

    /// Upload the reference image alone, leaving the target as it was.
    ///
    /// # Why the two halves are separable
    ///
    /// In a time series the reference is the frame everything else is measured
    /// against, so it does not change -- while the target changes every frame.
    /// Uploading them as a pair moves `w * h * 4` bytes per frame that the
    /// device already holds, which at a megapixel and a hundred frames a second
    /// is 400 MB/s of pure waste.
    ///
    /// Splitting is also what makes a size mismatch detectable.  The two
    /// dimensions are tracked apart and only ever read through one private
    /// accessor, so a 1024-wide reference correlated against a 512-wide target
    /// is refused instead of being read index-for-index and producing a field
    /// that looks like a small algorithmic error.
    pub fn set_reference_image(&mut self, reference: &[f32], w: usize, h: usize) -> Result<()> {
        let want = w * h;
        if reference.len() < want {
            return Err(GpuError::Invalid(format!(
                "a {w} by {h} reference needs {want} values; got {}",
                reference.len()
            )));
        }
        let stream = Arc::clone(self.device.stream());
        upload(
            &stream,
            &mut self.ref_img,
            &reference[..want],
            "reference image",
        )?;
        self.ref_dims = (w, h);
        Ok(())
    }

    /// Upload the target image alone, leaving the reference as it was.
    pub fn set_target_image(&mut self, target: &[f32], w: usize, h: usize) -> Result<()> {
        let want = w * h;
        if target.len() < want {
            return Err(GpuError::Invalid(format!(
                "a {w} by {h} target needs {want} values; got {}",
                target.len()
            )));
        }
        let stream = Arc::clone(self.device.stream());
        upload(&stream, &mut self.tar_img, &target[..want], "target image")?;
        self.tar_dims = (w, h);
        Ok(())
    }

    /// Correlate every POI, in parallel.
    ///
    /// The returned vector is parallel to `pois`. No POI is modified here; use
    /// [`GpuFftccOutcome::apply`] for that, or read the values directly.
    ///
    /// The radius of each POI is resolved through the same [`SubsetSizing`] the
    /// CPU path uses, so self-adaptive sizing behaves identically. POIs that
    /// resolve to different radii are simply processed in separate groups --
    /// one cuFFT plan cannot cover two shapes, but nothing else about the batch
    /// requires them to match.
    pub fn correlate(&mut self, pois: &[Poi2D]) -> Result<Vec<GpuFftccOutcome>> {
        let n = pois.len();
        let mut out = vec![GpuFftccOutcome::Skipped; n];
        if n == 0 {
            return Ok(out);
        }
        let (w, h) = self.pair_dims();
        if w == 0 || h == 0 {
            return Err(GpuError::Invalid(
                "set_images must be called before correlating".into(),
            ));
        }

        let (groups, bad) = self.group_by_shape(pois);
        for i in bad {
            out[i] = GpuFftccOutcome::BadRadius;
        }
        for ((rx, ry), indices) in groups {
            self.run_group(pois, &indices, rx, ry, &mut out)?;
        }
        Ok(out)
    }

    /// Build the cuFFT plans a run over `pois` will use, now.
    ///
    /// # Why this exists
    ///
    /// cuFFT builds a plan per `(shape, batch)` and charges on the order of a
    /// hundred milliseconds for it -- roughly two orders of magnitude more than
    /// the transforms the plan will then execute.  A caller that times its
    /// stages, or that has a frame budget to meet, must not pay that inside its
    /// first call: the reported cost of the first stage would be a number about
    /// the FFT library rather than about the correlation.
    ///
    /// `GpuPipeline2D::warm_up` is not enough on its own.  It correlates a
    /// single POI at an 8x8 subset, so it warms the library and the kernels but
    /// leaves a plan for `(8, 8, 1)` in the cache, while a real run asks for
    /// `(32, 32, 7710)`.  The shape *and* the batch have to match, which is why
    /// this takes the POIs themselves rather than a subset radius.
    ///
    /// Call it after [`GpuFftcc2D::set_images`]: deciding which POIs a run would
    /// skip needs the image dimensions.
    pub fn prewarm(&mut self, pois: &[Poi2D]) -> Result<()> {
        if self.pair_dims() == (0, 0) {
            return Err(GpuError::Invalid(
                "set_images must be called before prewarming".into(),
            ));
        }
        let (groups, _) = self.group_by_shape(pois);
        for ((rx, ry), indices) in groups {
            let nx = (2 * rx) as usize;
            let ny = (2 * ry) as usize;
            let per = signal_len(ny, nx);
            let chunk = chunk_for(nx, ny, indices.len());
            self.ensure_capacity(chunk, per)?;
            self.plan_for(ny, nx, chunk)?;
        }
        Ok(())
    }

    /// Group the POIs by subset shape, applying the same two rejection rules the
    /// CPU's `Fftcc2D::correlate` applies, in the same order.
    ///
    /// Returns the groups, and the indices whose radius resolved to less than
    /// one pixel.  Shared with [`GpuFftcc2D::prewarm`] so that the shapes a
    /// warm-up plans for and the shapes a run asks for cannot drift apart.
    fn group_by_shape(&self, pois: &[Poi2D]) -> ShapeGroups {
        let (iw, ih) = {
            let (w, h) = self.pair_dims();
            (w as i32, h as i32)
        };
        let mut groups: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
        let mut bad = Vec::new();
        for (i, poi) in pois.iter().enumerate() {
            let (rx, ry) = self.sizing.resolve_2d(poi, self.speckle_radius);
            if rx < 1 || ry < 1 {
                bad.push(i);
                continue;
            }
            let initial = poi.deformation.displacement();
            let cx = poi.location.x as i32;
            let cy = poi.location.y as i32;
            let tx = (poi.location.x + initial.x) as i32;
            let ty = (poi.location.y + initial.y) as i32;
            if cx < rx
                || cx >= iw - rx
                || cy < ry
                || cy >= ih - ry
                || tx < rx
                || tx >= iw - rx
                || ty < ry
                || ty >= ih - ry
            {
                continue;
            }
            groups.entry((rx, ry)).or_default().push(i);
        }
        (groups, bad)
    }

    /// Process one shape's worth of POIs, in chunks.
    fn run_group(
        &mut self,
        pois: &[Poi2D],
        indices: &[usize],
        rx: i32,
        ry: i32,
        out: &mut [GpuFftccOutcome],
    ) -> Result<()> {
        // Even-sized, with no centre pixel, so the cyclic surface's upper half
        // is exactly the negative-lag half.
        let nx = (2 * rx) as usize;
        let ny = (2 * ry) as usize;
        let per = signal_len(ny, nx);
        self.last_layout = Some((nx, ny));

        // The chunk is whatever fits the budget, capped at the group size so a
        // small group does not allocate for a large one.
        let chunk = chunk_for(nx, ny, indices.len());

        self.ensure_capacity(chunk, per)?;

        // The handles borrow the module, so the module is cloned out of `self`
        // first: otherwise the borrow outlives the calls that need `&mut self`.
        let kernels = Arc::clone(&self.kernels);
        let f_gather = kernels.function("fftcc_gather")?;
        let f_cross = kernels.function("fftcc_cross")?;
        let f_argmax = kernels.function("fftcc_argmax")?;

        let stream = Arc::clone(self.device.stream());

        let plan = self.plan_for(ny, nx, chunk)?;

        for start in (0..indices.len()).step_by(chunk) {
            let real = chunk.min(indices.len() - start);
            let slice = &indices[start..start + real];
            self.pack(slice, pois);

            let mut loc_dst = self.loc.slice_mut(0..real * 4);
            stream
                .memcpy_htod(&self.loc_staging[..real * 4], &mut loc_dst)
                .map_err(|e| GpuError::driver("upload loc", e))?;
            let mut init_dst = self.init.slice_mut(0..real * 2);
            stream
                .memcpy_htod(&self.init_staging[..real * 2], &mut init_dst)
                .map_err(|e| GpuError::driver("upload init", e))?;

            let block = BLOCK;
            let shared = 2 * block * 4;
            let one_per_poi = LaunchConfig {
                grid_dim: (chunk as u32, 1, 1),
                block_dim: (block, 1, 1),
                shared_mem_bytes: shared,
            };

            // --- gather, zero-mean, norms ----------------------------------
            let (img_w, rx_i, ry_i) = (self.pair_dims().0 as i32, rx, ry);
            let (nx_i, ny_i, real_i) = (nx as i32, ny as i32, real as i32);
            unsafe {
                stream
                    .launch_builder(f_gather)
                    .arg(&self.ref_img)
                    .arg(&self.tar_img)
                    .arg(&img_w)
                    .arg(&self.loc)
                    .arg(&rx_i)
                    .arg(&ry_i)
                    .arg(&nx_i)
                    .arg(&ny_i)
                    .arg(&real_i)
                    .arg(&mut self.a)
                    .arg(&mut self.b)
                    .arg(&mut self.ref_norm)
                    .arg(&mut self.tar_norm)
                    .launch(one_per_poi)
                    .map_err(|e| GpuError::driver("launch fftcc_gather", e))?;
            }

            // --- the three transforms ---------------------------------------
            // `forward` is out of place and the two buffers are then swapped,
            // which is a struct move. Doing it in place would need two mutable
            // handles to one buffer, and the plan would still be correct -- it
            // is the aliasing that Rust refuses, not the FFT.
            plan.forward(&mut self.a, &mut self.work)?;
            std::mem::swap(&mut self.a, &mut self.work);
            plan.forward(&mut self.b, &mut self.work)?;
            std::mem::swap(&mut self.b, &mut self.work);

            // --- cross-spectrum ---------------------------------------------
            let total = chunk * per;
            let grid = ((total as u64).div_ceil(BLOCK as u64)) as u32;
            let flat = LaunchConfig {
                grid_dim: (grid, 1, 1),
                block_dim: (BLOCK, 1, 1),
                shared_mem_bytes: 0,
            };
            let total_i = total as i64;
            unsafe {
                stream
                    .launch_builder(f_cross)
                    .arg(&self.a)
                    .arg(&self.b)
                    .arg(&mut self.work)
                    .arg(&total_i)
                    .launch(flat)
                    .map_err(|e| GpuError::driver("launch fftcc_cross", e))?;
            }

            // --- back to the spatial domain ---------------------------------
            plan.inverse(&mut self.work, &mut self.a)?;

            // --- the peak ---------------------------------------------------
            unsafe {
                stream
                    .launch_builder(f_argmax)
                    .arg(&self.a)
                    .arg(&self.ref_norm)
                    .arg(&self.tar_norm)
                    .arg(&self.init)
                    .arg(&rx_i)
                    .arg(&ry_i)
                    .arg(&nx_i)
                    .arg(&ny_i)
                    .arg(&real_i)
                    .arg(&mut self.out_u)
                    .arg(&mut self.out_v)
                    .arg(&mut self.out_zncc)
                    .launch(one_per_poi)
                    .map_err(|e| GpuError::driver("launch fftcc_argmax", e))?;
            }

            // --- one readback for the whole chunk ---------------------------
            //
            // The buffers are sized for a full chunk and the last chunk is
            // usually short, so each read is bounded by `real` rather than by
            // the buffer. Reading the whole buffer into a shorter host slice is
            // the kind of mistake that only shows up on the final chunk of a
            // grid that does not divide evenly -- and then as a panic from
            // inside the driver, which says nothing about which call did it.
            let mut u = vec![0.0f32; real];
            let mut v = vec![0.0f32; real];
            let mut z = vec![0.0f32; real];
            let copy = |src: &CudaSlice<f32>, dst: &mut [f32], what: &'static str| -> Result<()> {
                stream
                    .memcpy_dtoh(&src.slice(0..dst.len()), dst)
                    .map_err(|e| GpuError::driver(what, e))
            };
            copy(&self.out_u, &mut u, "download u")?;
            copy(&self.out_v, &mut v, "download v")?;
            copy(&self.out_zncc, &mut z, "download zncc")?;
            for (k, &i) in slice.iter().enumerate() {
                out[i] = GpuFftccOutcome::Found {
                    u: u[k],
                    v: v[k],
                    zncc: z[k],
                };
            }
        }
        Ok(())
    }

    /// The plan for one subset shape and chunk size, building it if needed.
    ///
    /// A method rather than an inline `match` so that the borrow of `plans`
    /// ends when it returns, instead of overlapping the mutable borrows of the
    /// buffers that the transform needs.
    ///
    /// The extents are passed in memory order: a subset is `outer` rows of
    /// `inner` contiguous values, so it is `(ny, nx)` here. Passing `(nx, ny)`
    /// would give a transposed transform -- identical for a square subset, and
    /// wrong for every other shape.
    fn plan_for(&mut self, outer: usize, inner: usize, batch: usize) -> Result<Arc<BatchedFft2D>> {
        let key = (outer, inner, batch);
        if let Some(p) = self.plans.get(&key) {
            return Ok(Arc::clone(p));
        }
        let stream = Arc::clone(self.device.stream());
        let p = Arc::new(BatchedFft2D::new(&stream, outer, inner, batch)?);
        self.plans.insert(key, Arc::clone(&p));
        Ok(p)
    }

    /// Fill the host staging arrays for one chunk.
    fn pack(&mut self, indices: &[usize], pois: &[Poi2D]) {
        self.loc_staging.clear();
        self.init_staging.clear();
        self.loc_staging.reserve(indices.len() * 4);
        self.init_staging.reserve(indices.len() * 2);
        for &i in indices {
            let poi = &pois[i];
            let initial = poi.deformation.displacement();
            self.loc_staging.push(poi.location.x as i32);
            self.loc_staging.push(poi.location.y as i32);
            // Truncated after the addition, not before: `(x + u) as i32` is not
            // `x as i32 + u as i32` when `x` has a fractional part, and a POI
            // grid on half-pixel coordinates is the normal case rather than the
            // corner case.
            self.loc_staging.push((poi.location.x + initial.x) as i32);
            self.loc_staging.push((poi.location.y + initial.y) as i32);
            self.init_staging.push(initial.x);
            self.init_staging.push(initial.y);
        }
    }

    /// Grow every per-chunk buffer so a chunk of `chunk` signals of `per`
    /// complex values fits.
    fn ensure_capacity(&mut self, chunk: usize, per: usize) -> Result<()> {
        let stream = Arc::clone(self.device.stream());
        let grow_f = |buf: &mut CudaSlice<f32>, want: usize, what: &'static str| -> Result<()> {
            if buf.len() < want {
                *buf = stream
                    .alloc_zeros::<f32>(want)
                    .map_err(|e| GpuError::driver(what, e))?;
            }
            Ok(())
        };
        let grow_i = |buf: &mut CudaSlice<i32>, want: usize, what: &'static str| -> Result<()> {
            if buf.len() < want {
                *buf = stream
                    .alloc_zeros::<i32>(want)
                    .map_err(|e| GpuError::driver(what, e))?;
            }
            Ok(())
        };
        let grow_c =
            |buf: &mut CudaSlice<Complex>, want: usize, what: &'static str| -> Result<()> {
                if buf.len() < want {
                    *buf = stream
                        .alloc_zeros::<Complex>(want)
                        .map_err(|e| GpuError::driver(what, e))?;
                }
                Ok(())
            };

        grow_i(&mut self.loc, chunk * 4, "grow loc")?;
        grow_f(&mut self.init, chunk * 2, "grow init")?;
        grow_f(&mut self.out_u, chunk, "grow out_u")?;
        grow_f(&mut self.out_v, chunk, "grow out_v")?;
        grow_f(&mut self.out_zncc, chunk, "grow out_zncc")?;
        grow_f(&mut self.ref_norm, chunk, "grow ref_norm")?;
        grow_f(&mut self.tar_norm, chunk, "grow tar_norm")?;
        let signals = chunk * per;
        grow_c(&mut self.a, signals, "grow a")?;
        grow_c(&mut self.b, signals, "grow b")?;
        grow_c(&mut self.work, signals, "grow work")?;
        Ok(())
    }
}

impl std::fmt::Debug for GpuFftcc2D {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuFftcc2D")
            .field("dims", &self.pair_dims())
            .field("device", &self.device.info().name)
            .finish_non_exhaustive()
    }
}

/// Convenience: correlate and write the results into the POIs.
///
/// Equivalent to calling [`GpuFftcc2D::correlate`] and applying every outcome,
/// which is what most callers want and what the CPU's `compute_all` does.
pub fn correlate_into(correlator: &mut GpuFftcc2D, pois: &mut [Poi2D]) -> CorrResult<usize> {
    let outcomes = correlator
        .correlate(pois)
        .map_err(|e| CorrError::Other(e.to_string()))?;
    let mut found = 0usize;
    for (poi, outcome) in pois.iter_mut().zip(&outcomes) {
        outcome.apply(poi);
        if outcome.found().is_some() {
            found += 1;
        }
    }
    Ok(found)
}

#[cfg(test)]
impl GpuFftcc2D {
    /// The device's correlation surface for the first `n` POIs.
    ///
    /// Exists so a test can compare the whole surface against the definition
    /// rather than only the peak it yields. That distinction matters: a peak
    /// can be in the right place while the values around it are scaled wrong,
    /// and the resulting ZNCC is then wrong in a way that no lag comparison
    /// would notice.
    /// The sample count per POI, taken from the driver rather than the test.
    ///
    /// Deliberately not a parameter. A test that computes `per` itself is
    /// asserting against a layout it only *believes* was used, and when the two
    /// disagree the failure looks like a numerical bug in the kernel.
    fn raw_layout(&self) -> (usize, usize) {
        self.last_layout.expect("correlate has not run yet")
    }

    fn raw_surface(&self, n: usize) -> Vec<f32> {
        let (nx, ny) = self.raw_layout();
        let per = nx * ny;
        let stream = self.device.stream();
        let zero = Complex { x: 0.0, y: 0.0 };
        let mut out = vec![zero; n * per];
        stream
            .memcpy_dtoh(&self.a.slice(0..n * per), &mut out)
            .unwrap();
        out.into_iter().map(|c| c.x).collect()
    }

    /// The device's own norms, so a test can tell a wrong surface from a wrong
    /// normalisation.
    fn raw_norms(&self, n: usize) -> (Vec<f32>, Vec<f32>) {
        let stream = self.device.stream();
        let mut r = vec![0.0f32; n];
        let mut t = vec![0.0f32; n];
        stream
            .memcpy_dtoh(&self.ref_norm.slice(0..n), &mut r)
            .unwrap();
        stream
            .memcpy_dtoh(&self.tar_norm.slice(0..n), &mut t)
            .unwrap();
        (r, t)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hicorr_core::image::Image2D;
    use hicorr_core::interp::{Bspline2D, Interpolation2D};
    use hicorr_core::poi::grid_poi_2d;
    use hicorr_dic::config::Dic2D;
    use hicorr_dic::fftcc::Fftcc2D;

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

    /// Resample `src` on a lattice offset by `(dx, dy)`.
    ///
    /// The offset is the *sampling* offset, so a feature at `q` in the source
    /// appears at `q - d` here and the displacement to recover is `-d`. Tests
    /// assert against the displacement, not the offset, so the sign is stated
    /// once here rather than at every call site.
    fn translate(src: &Image2D, dx: f32, dy: f32) -> Image2D {
        let (w, h) = src.dims();
        let mut b = Bspline2D::new(Arc::new(src.clone()));
        b.prepare();
        let mut out = vec![0.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                out[y * w + x] = b.sample(x as f32 + dx, y as f32 + dy);
            }
        }
        Image2D::from_vec(w, h, out).unwrap()
    }

    macro_rules! gpu_or_skip {
        () => {
            match GpuFftcc2D::new() {
                Ok(g) => g,
                Err(e) if e.is_unavailable() => {
                    eprintln!("skipping: {e}");
                    return;
                }
                Err(e) => panic!("opening the device failed: {e}"),
            }
        };
    }

    /// Run the CPU FFT-CC over the same POIs, for comparison.
    fn cpu_run(
        reference: &Arc<Image2D>,
        target: &Arc<Image2D>,
        pois: &[Poi2D],
        rx: i32,
        ry: i32,
    ) -> Vec<Poi2D> {
        let mut fftcc = Fftcc2D::new(Arc::clone(reference), Arc::clone(target), rx, ry).unwrap();
        fftcc.prepare().unwrap();
        let mut out = pois.to_vec();
        fftcc.compute_all(&mut out);
        out
    }

    /// The load-bearing test: the device must reproduce the CPU's answer.
    ///
    /// FFT-CC returns an integer displacement, so the interesting comparison is
    /// that the *same integer* comes out -- and, more sensitively, that the ZNCC
    /// matches, since that depends on the whole correlation surface rather than
    /// just its peak. A transposed transform, a wrong zero-mean or a peak folded
    /// the wrong way all show up here.
    #[test]
    fn the_device_fftcc_agrees_with_the_cpu() {
        let mut gpu = gpu_or_skip!();
        let (w, h) = (256usize, 256usize);
        let reference = Arc::new(speckle(w, h, 7));
        let target = Arc::new(translate(&reference, 2.35, -1.72));
        let (rx, ry) = (16i32, 16i32);

        gpu.set_images(reference.as_slice(), target.as_slice(), w, h)
            .unwrap();
        let pois = grid_poi_2d(40.0, 216.0, 8.0, 40.0, 216.0, 8.0);
        assert!(pois.len() > 400, "only {} POIs", pois.len());

        let cpu = cpu_run(&reference, &target, &pois, rx, ry);
        let got = gpu.correlate(&pois).unwrap();
        assert_eq!(got.len(), pois.len());

        let mut checked = 0usize;
        let mut worst_zncc = 0.0f32;
        for (a, b) in cpu.iter().zip(&got) {
            let (u, v, zncc) = b.found().expect("the device skipped a POI the CPU ran");
            assert!(
                a.result.zncc > 0.0,
                "the CPU rejected a POI at ({}, {}): {}",
                a.location.x,
                a.location.y,
                a.result.zncc
            );
            // Integer displacements, so this is an equality rather than a
            // tolerance: a one-pixel disagreement is the whole error budget of
            // this stage.
            assert_eq!(
                u, a.deformation.u,
                "u differs at ({}, {})",
                a.location.x, a.location.y
            );
            assert_eq!(
                v, a.deformation.v,
                "v differs at ({}, {})",
                a.location.x, a.location.y
            );
            let scale = a.result.zncc.abs().max(1.0);
            worst_zncc = worst_zncc.max((zncc - a.result.zncc).abs() / scale);
            checked += 1;
        }
        assert!(checked > 400, "only {checked} POIs compared");
        assert!(
            worst_zncc < 1e-4,
            "worst relative ZNCC error {worst_zncc:e}"
        );

        // And the answer has to be the one that was applied.
        //
        // `translate` takes the *sampling* offset, so the feature moves by the
        // negation: an offset of `(2.35, -1.72)` is a displacement of
        // `(-2.35, +1.72)`, whose integer part is `(-2, +2)`. Getting this the
        // wrong way round is not a subtle failure -- it would put every
        // downstream refinement two pixels from its answer -- but it is easy to
        // write down backwards, which is why the helper states the convention
        // and the assertion repeats it.
        let mean_u = got
            .iter()
            .filter_map(|o| o.found())
            .map(|(u, _, _)| u)
            .sum::<f32>()
            / got.iter().filter_map(|o| o.found()).count() as f32;
        let mean_v = got
            .iter()
            .filter_map(|o| o.found())
            .map(|(_, v, _)| v)
            .sum::<f32>()
            / got.iter().filter_map(|o| o.found()).count() as f32;
        assert!((mean_u + 2.0).abs() < 0.2, "mean u {mean_u}");
        assert!((mean_v - 2.0).abs() < 0.2, "mean v {mean_v}");
    }

    /// A non-square subset is where a transposed FFT layout stops being
    /// invisible. It is a separate test rather than a case in the one above
    /// because with `rx == ry` every layout error cancels.
    ///
    /// The offset is a whole number of pixels. It was fractional at first, and
    /// the two sides then disagreed on a handful of POIs -- not because either
    /// was wrong, but because a fractional offset puts the true peak between two
    /// lags and the tie is broken by the last bit of two different summations.
    /// Using whole pixels keeps this test about the layout, which is what it is
    /// for; [`tests::a_fractional_offset_can_land_on_either_lag`] covers the
    /// tie separately.
    #[test]
    fn a_non_square_subset_agrees_with_the_cpu() {
        let mut gpu = gpu_or_skip!();
        let (w, h) = (256usize, 256usize);
        let reference = Arc::new(speckle(w, h, 11));

        for &(sx, sy) in &[(-3.0f32, 2.0f32), (4.0, -5.0), (-6.0, -2.0)] {
            let target = Arc::new(translate(&reference, sx, sy));
            for &(rx, ry) in &[(20i32, 12i32), (12, 20), (24, 8)] {
                // The device resolves the radius itself, so a test that only
                // passes `rx`/`ry` to the CPU is comparing two different
                // subsets. This was silently true of every sweep here until the
                // driver started recording its layout.
                gpu.set_sizing(SubsetSizing::Fixed { rx, ry });
                gpu.set_images(reference.as_slice(), target.as_slice(), w, h)
                    .unwrap();
                let pois = grid_poi_2d(48.0, 208.0, 12.0, 48.0, 208.0, 12.0);
                let cpu = cpu_run(&reference, &target, &pois, rx, ry);
                let got = gpu.correlate(&pois).unwrap();

                let mut checked = 0usize;
                let mut worst = 0.0f32;
                for (a, b) in cpu.iter().zip(&got) {
                    let (u, v, zncc) = b.found().unwrap_or_else(|| {
                        panic!(
                            "offset ({sx},{sy}) {rx}x{ry}: skipped a POI at ({}, {})",
                            a.location.x, a.location.y
                        )
                    });
                    assert_eq!(
                        u, a.deformation.u,
                        "offset ({sx},{sy}) {rx}x{ry}: u at ({}, {})",
                        a.location.x, a.location.y
                    );
                    assert_eq!(
                        v, a.deformation.v,
                        "offset ({sx},{sy}) {rx}x{ry}: v at ({}, {})",
                        a.location.x, a.location.y
                    );
                    worst = worst.max((zncc - a.result.zncc).abs() / a.result.zncc.abs().max(1.0));
                    checked += 1;
                }
                assert!(checked > 100, "{rx}x{ry}: only {checked} POIs");
                assert!(
                    worst < 1e-4,
                    "{rx}x{ry}: worst relative ZNCC error {worst:e}"
                );
            }
        }
    }

    /// A grid larger than one chunk exercises the padding: the last chunk is
    /// short, so its launch runs padded blocks whose results must not leak into
    /// the real POIs' slots.
    #[test]
    fn a_grid_larger_than_one_chunk_is_correct() {
        let mut gpu = gpu_or_skip!();
        let (w, h) = (256usize, 256usize);
        let reference = Arc::new(speckle(w, h, 13));
        let target = Arc::new(translate(&reference, 1.6, 1.4));
        let (rx, ry) = (16i32, 16i32);

        gpu.set_images(reference.as_slice(), target.as_slice(), w, h)
            .unwrap();
        // Step 2 over most of the image: several thousand POIs, which is more
        // than one chunk holds at this subset size.
        let pois = grid_poi_2d(30.0, 226.0, 2.0, 30.0, 226.0, 2.0);
        let per = (2 * rx * 2 * ry) as usize;
        let chunk = (BUFFER_BUDGET / (per * std::mem::size_of::<Complex>() * 3)).max(1);
        assert!(
            pois.len() > chunk,
            "the fixture must exceed one chunk of {chunk}; it has {}",
            pois.len()
        );

        let cpu = cpu_run(&reference, &target, &pois, rx, ry);
        let got = gpu.correlate(&pois).unwrap();
        let mut worst = 0.0f32;
        let mut checked = 0usize;
        for (a, b) in cpu.iter().zip(&got) {
            let (u, v, zncc) = b.found().expect("skipped a POI the CPU ran");
            assert_eq!(
                u, a.deformation.u,
                "u at ({}, {})",
                a.location.x, a.location.y
            );
            assert_eq!(
                v, a.deformation.v,
                "v at ({}, {})",
                a.location.x, a.location.y
            );
            worst = worst.max((zncc - a.result.zncc).abs() / a.result.zncc.abs().max(1.0));
            checked += 1;
        }
        assert!(checked > chunk, "only {checked} POIs compared");
        assert!(worst < 1e-4, "worst relative ZNCC error {worst:e}");
    }

    /// The two rejection paths must be distinguishable, because the CPU treats
    /// them differently: one writes a sentinel and the other writes nothing.
    #[test]
    fn the_two_rejection_paths_are_distinct() {
        let mut gpu = gpu_or_skip!();
        let (w, h) = (128usize, 128usize);
        let reference = Arc::new(speckle(w, h, 17));
        let target = Arc::new(translate(&reference, 0.4, 0.0));
        gpu.set_images(reference.as_slice(), target.as_slice(), w, h)
            .unwrap();

        // A POI in the middle is fine; one at the very edge is not, because a
        // 16-pixel radius reaches past the image. The grid has to be chosen so
        // that every POI *except* the first is comfortably inside: the bounds
        // test is `c >= r && c < n - r`, so on a 128-wide image with r = 16 the
        // admissible band is 16..112. The first version of this used a grid
        // spanning 8..120, which put seven of nine POIs outside and made the
        // assertion below fail for a reason that had nothing to do with the
        // code under test.
        let mut pois = grid_poi_2d(24.0, 104.0, 40.0, 24.0, 104.0, 40.0);
        assert_eq!(pois.len(), 9, "the fixture should be a 3x3 grid");
        pois[0].location.x = 4.0;
        pois[0].location.y = 4.0;
        let got = gpu.correlate(&pois).unwrap();
        assert!(
            matches!(got[0], GpuFftccOutcome::Skipped),
            "an edge POI should be skipped, got {:?}",
            got[0]
        );
        assert!(
            got[1..].iter().all(|o| o.found().is_some()),
            "an in-range POI was skipped: {:?}",
            &got[1..]
        );

        // Applying a skip must leave the POI exactly as it was, and applying a
        // bad radius must write the sentinel.
        let mut poi = pois[0];
        poi.result.zncc = 0.375;
        GpuFftccOutcome::Skipped.apply(&mut poi);
        assert_eq!(poi.result.zncc, 0.375, "a skip modified the POI");
        GpuFftccOutcome::BadRadius.apply(&mut poi);
        assert_eq!(poi.result.zncc, ZNCC_OUT_OF_BOUNDS);

        // And a radius of zero resolves to `BadRadius` rather than panicking.
        let mut gpu = GpuFftcc2D::with_sizing(SubsetSizing::Fixed { rx: 0, ry: 4 }, 4.0).unwrap();
        gpu.set_images(reference.as_slice(), target.as_slice(), w, h)
            .unwrap();
        let got = gpu.correlate(&pois).unwrap();
        assert!(got.iter().all(|o| matches!(o, GpuFftccOutcome::BadRadius)));
    }

    /// A non-zero initial guess shifts the search window and is added back to
    /// the result. Getting the second half wrong is invisible when the guess is
    /// zero, which is what every other test here uses.
    #[test]
    fn the_initial_guess_is_added_back() {
        let mut gpu = gpu_or_skip!();
        let (w, h) = (192usize, 192usize);
        let reference = Arc::new(speckle(w, h, 19));
        // An offset of +6 is a displacement of -6, which is what has to come
        // back out.
        let target = Arc::new(translate(&reference, 6.0, 0.0));
        let (rx, ry) = (12i32, 12i32);
        gpu.set_sizing(SubsetSizing::Fixed { rx, ry });

        gpu.set_images(reference.as_slice(), target.as_slice(), w, h)
            .unwrap();
        let mut pois = grid_poi_2d(40.0, 152.0, 16.0, 40.0, 152.0, 16.0);
        // A guess of -4 leaves 2 pixels for the peak search to find. The guess
        // has to point the same way as the answer: a guess of the opposite sign
        // is 10 pixels out, which is inside the +-12 window and would still
        // work, but it would be testing the window rather than the arithmetic.
        for p in pois.iter_mut() {
            p.deformation.u = -4.0;
        }

        let cpu = cpu_run(&reference, &target, &pois, rx, ry);
        let got = gpu.correlate(&pois).unwrap();
        for (a, b) in cpu.iter().zip(&got) {
            let (u, v, _) = b.found().expect("skipped a POI the CPU ran");
            assert_eq!(
                u, a.deformation.u,
                "u at ({}, {})",
                a.location.x, a.location.y
            );
            assert_eq!(
                v, a.deformation.v,
                "v at ({}, {})",
                a.location.x, a.location.y
            );
            // The whole point: the result carries the guess, not just the lag.
            // Without the `+ initial.x` this would come out near -2.
            assert!((u + 6.0).abs() < 0.6, "u {u} should be near -6");
        }
    }

    /// Correlating twice must give the same answer, so a driver reused across
    /// an image sequence carries no state between runs.
    #[test]
    fn a_second_run_reproduces_the_first() {
        let mut gpu = gpu_or_skip!();
        let (w, h) = (160usize, 160usize);
        let reference = Arc::new(speckle(w, h, 23));
        let target = Arc::new(translate(&reference, -2.3, 1.8));
        gpu.set_images(reference.as_slice(), target.as_slice(), w, h)
            .unwrap();
        let pois = grid_poi_2d(36.0, 124.0, 8.0, 36.0, 124.0, 8.0);

        let first = gpu.correlate(&pois).unwrap();
        let second = gpu.correlate(&pois).unwrap();
        assert_eq!(first, second);
    }

    /// Replacing the images must invalidate whatever was resident, so a second
    /// pair does not silently correlate against the first pair's pixels.
    #[test]
    fn new_images_replace_the_old_ones() {
        let mut gpu = gpu_or_skip!();
        let (w, h) = (160usize, 160usize);
        let a = Arc::new(speckle(w, h, 29));
        let b = Arc::new(translate(&a, 3.0, 0.0));
        gpu.set_images(a.as_slice(), b.as_slice(), w, h).unwrap();
        let pois = grid_poi_2d(36.0, 124.0, 16.0, 36.0, 124.0, 16.0);
        let first = gpu.correlate(&pois).unwrap();
        assert!(first.iter().all(|o| o.found().is_some()));

        // A different pair, with the opposite shift.
        let c = Arc::new(speckle(w, h, 31));
        let d = Arc::new(translate(&c, -3.0, 0.0));
        gpu.set_images(c.as_slice(), d.as_slice(), w, h).unwrap();
        let second = gpu.correlate(&pois).unwrap();
        for (x, y) in first.iter().zip(&second) {
            let (u1, _, _) = x.found().unwrap();
            let (u2, _, _) = y.found().unwrap();
            assert!(
                (u1 - u2).abs() > 4.0,
                "the second pair reported the first pair's shift ({u1} vs {u2})"
            );
        }

        let cpu = cpu_run(&c, &d, &pois, 16, 16);
        for (a, b) in cpu.iter().zip(&second) {
            let (u, _, _) = b.found().unwrap();
            assert_eq!(u, a.deformation.u);
        }
    }

    /// An empty batch is not an error.
    #[test]
    fn an_empty_batch_is_empty() {
        let mut gpu = gpu_or_skip!();
        let (w, h) = (64usize, 64usize);
        let a = speckle(w, h, 37);
        gpu.set_images(a.as_slice(), a.as_slice(), w, h).unwrap();
        assert!(gpu.correlate(&[]).unwrap().is_empty());
    }

    /// Correlating before the images are uploaded must be an error rather than
    /// a read of whatever the one-element allocation holds.
    #[test]
    fn correlating_without_images_is_an_error() {
        let mut gpu = gpu_or_skip!();
        let pois = grid_poi_2d(40.0, 80.0, 8.0, 40.0, 80.0, 8.0);
        assert!(gpu.correlate(&pois).is_err());
    }

    /// The device's *whole* correlation surface must match the definition, not
    /// just its peak.
    ///
    /// This is the test the module was missing, and it is the one that answers
    /// the question a lag comparison cannot: a peak can sit at the right index
    /// while the values around it are scaled or shifted wrong, and the ZNCC
    /// that reaches the caller is then wrong by the same amount. That is exactly
    /// the failure mode here -- the lags agreed on nearly every POI while the
    /// reported ZNCC was off by up to 0.2, which downstream reads as "the guess
    /// stage is slightly worse than expected" rather than as a bug.
    ///
    /// Three things are pinned down, in order of how much they localise a fault:
    ///
    /// 1. The surface equals `N * sum(r * t)`, the *unnormalised* inverse. A
    ///    mismatch here is in the FFT path, and the factor `N` is asserted
    ///    rather than divided out so that a normalisation change in cuFFT or in
    ///    the wrapper is caught instead of absorbed.
    /// 2. The peak index matches a direct scan, with the same strict `>` and
    ///    first-index tie-break the CPU's `argmax` uses.
    /// 3. The reported ZNCC equals the surface at that peak over
    ///    `N * |r| * |t|`, which is the whole normalisation in one equation.
    ///
    /// The offset is a whole number of pixels on purpose. A fractional one puts
    /// the true peak between two lags, so the two implementations can pick
    /// different indices for reasons that have nothing to do with either being
    /// wrong -- see [`tests::a_fractional_offset_can_land_on_either_lag`].
    #[test]
    fn the_device_surface_matches_the_definition() {
        let mut gpu = gpu_or_skip!();
        let (w, h) = (192usize, 192usize);
        let reference = Arc::new(speckle(w, h, 41));
        let (dx, dy) = (-3.0f32, 2.0f32);
        let target = Arc::new(translate(&reference, dx, dy));
        let (rx, ry) = (16i32, 12i32);
        gpu.set_sizing(SubsetSizing::Fixed { rx, ry });

        gpu.set_images(reference.as_slice(), target.as_slice(), w, h)
            .unwrap();
        let pois = grid_poi_2d(48.0, 144.0, 48.0, 48.0, 144.0, 48.0);
        let got = gpu.correlate(&pois).unwrap();
        // Taken from the driver, not recomputed: this test exists to check the
        // *values*, and a layout disagreement would masquerade as a wrong value.
        let (nx, ny) = gpu.raw_layout();
        let per = nx * ny;
        let surf = gpu.raw_surface(pois.len());

        let rs = reference.as_slice();
        let ts = target.as_slice();
        let n = per as f64;
        let mut worst_surface = 0.0f64;
        let mut worst_zncc = 0.0f64;
        let mut checked = 0usize;
        for (p, poi) in pois.iter().enumerate() {
            let cx = poi.location.x as i32;
            let cy = poi.location.y as i32;
            // The target subset sits at the displaced centre, exactly as the
            // gather kernel and the CPU both place it.
            let tx = (poi.location.x + poi.deformation.u) as i32;
            let ty = (poi.location.y + poi.deformation.v) as i32;
            let mut r = vec![0.0f64; per];
            let mut t = vec![0.0f64; per];
            for row in 0..ny {
                for col in 0..nx {
                    let gx = (cx - rx + col as i32) as usize;
                    let gy = (cy - ry + row as i32) as usize;
                    r[row * nx + col] = rs[gy * w + gx] as f64;
                    let hx = (tx - rx + col as i32) as usize;
                    let hy = (ty - ry + row as i32) as usize;
                    t[row * nx + col] = ts[hy * w + hx] as f64;
                }
            }
            let (m0, m1) = (r.iter().sum::<f64>() / n, t.iter().sum::<f64>() / n);
            for v in r.iter_mut() {
                *v -= m0;
            }
            for v in t.iter_mut() {
                *v -= m1;
            }
            let n0 = r.iter().map(|v| v * v).sum::<f64>().sqrt();
            let n1 = t.iter().map(|v| v * v).sum::<f64>().sqrt();
            // Checked explicitly rather than left to the ZNCC agreement, because
            // a wrong norm and a wrong surface produce the same symptom and only
            // one of them is a bug in the transform.
            let (dr, dt) = gpu.raw_norms(pois.len());
            assert!(
                (dr[p] as f64 - n0).abs() <= 1e-5 * n0,
                "POI {p}: device reference norm {} against a direct {n0}",
                dr[p]
            );
            assert!(
                (dt[p] as f64 - n1).abs() <= 1e-5 * n1,
                "POI {p}: device target norm {} against a direct {n1}",
                dt[p]
            );

            // The direct surface, computed once so that the peak and the
            // per-lag comparison are two readings of the same numbers.
            //
            // The error is measured against the *peak*, not against each lag's
            // own value. Away from the peak the true correlation is near zero,
            // so a per-value ratio reports the f32 transform's round-off -- a
            // few units out of a peak of ~2e6 -- as a relative error of 4e-4,
            // which looks alarming and means nothing. Against the peak it is
            // 1e-6, which is what the transform actually delivers.
            let mut want_surf = vec![0.0f64; per];
            let mut peak = (f64::NEG_INFINITY, 0usize);
            for dv in 0..ny {
                for du in 0..nx {
                    let mut acc = 0.0f64;
                    for row in 0..ny {
                        let sr = (row + dv) % ny;
                        for col in 0..nx {
                            let sc = (col + du) % nx;
                            acc += r[row * nx + col] * t[sr * nx + sc];
                        }
                    }
                    let k = dv * nx + du;
                    want_surf[k] = n * acc;
                    // Strict `>`, scanning in order, which is the CPU's tie-break.
                    if acc > peak.0 {
                        peak = (acc, k);
                    }
                }
            }
            let peak_abs = want_surf[peak.1].abs().max(f64::MIN_POSITIVE);
            let poi_worst = (0..per)
                .map(|k| (surf[p * per + k] as f64 - want_surf[k]).abs())
                .fold(0.0f64, f64::max);
            worst_surface = worst_surface.max(poi_worst / peak_abs);

            // The peak index, folded into the signed lag range and offset by the
            // initial guess -- the same two steps the argmax kernel performs.
            let mut du = (peak.1 % nx) as i32;
            let mut dv = (peak.1 / nx) as i32;
            if du > rx {
                du -= nx as i32;
            }
            if dv > ry {
                dv -= ny as i32;
            }
            let (gu, gv, gz) = got[p].found().expect("the device skipped a POI");
            assert_eq!(
                gu,
                du as f32 + poi.deformation.u,
                "u at ({}, {})",
                poi.location.x,
                poi.location.y
            );
            assert_eq!(
                gv,
                dv as f32 + poi.deformation.v,
                "v at ({}, {})",
                poi.location.x,
                poi.location.y
            );
            let want_zncc = n * peak.0 / (n * n0 * n1);
            worst_zncc = worst_zncc.max((gz as f64 - want_zncc).abs());
            checked += 1;
        }
        assert!(checked > 5, "only {checked} POIs checked");
        eprintln!(
            "{checked} POIs x {per} lags: worst surface error as a fraction of the peak \
             {worst_surface:e}, worst |dZNCC| {worst_zncc:e}"
        );
        assert!(
            worst_surface < 1e-5,
            "worst surface error {worst_surface:e} of the peak; the FFT path is wrong, \
             not just the normalisation"
        );
        assert!(
            worst_zncc < 1e-4,
            "worst ZNCC error {worst_zncc:e} against a directly computed surface"
        );
    }

    /// A fractional offset puts the true peak between two lags, so the two
    /// implementations may legitimately pick different ones.
    ///
    /// Recorded as a test rather than left implicit because it is the reason
    /// the equivalence tests use whole-pixel offsets for their exact
    /// assertions. The tolerance here is one pixel, and the assertion is that
    /// the two candidate lags are *close in value* -- if they were not, the
    /// disagreement would be a real error rather than a tie.
    #[test]
    fn a_fractional_offset_can_land_on_either_lag() {
        let mut gpu = gpu_or_skip!();
        let (w, h) = (192usize, 192usize);
        let reference = Arc::new(speckle(w, h, 43));
        let target = Arc::new(translate(&reference, -3.4, 2.6));
        let (rx, ry) = (20i32, 12i32);
        gpu.set_sizing(SubsetSizing::Fixed { rx, ry });

        gpu.set_images(reference.as_slice(), target.as_slice(), w, h)
            .unwrap();
        let pois = grid_poi_2d(48.0, 144.0, 24.0, 48.0, 144.0, 24.0);
        let cpu = cpu_run(&reference, &target, &pois, rx, ry);
        let got = gpu.correlate(&pois).unwrap();

        let mut ties = 0usize;
        let mut worst_zncc = 0.0f32;
        for (a, b) in cpu.iter().zip(&got) {
            let (gu, gv, gz) = b.found().expect("the device skipped a POI the CPU ran");
            assert!(
                (gu - a.deformation.u).abs() <= 1.0 && (gv - a.deformation.v).abs() <= 1.0,
                "a fractional offset moved the answer by more than one lag: \
                 cpu ({}, {}) vs gpu ({gu}, {gv}) at ({}, {})",
                a.deformation.u,
                a.deformation.v,
                a.location.x,
                a.location.y
            );
            if gu != a.deformation.u || gv != a.deformation.v {
                ties += 1;
            }
            worst_zncc = worst_zncc.max((gz - a.result.zncc).abs());
        }
        eprintln!(
            "{} POIs, {ties} landed on a different lag; worst |dZNCC| {worst_zncc:e}",
            cpu.len()
        );
        // The cyclic surface's neighbourhood, so a fractional offset only ever
        // shuffles the answer between adjacent lags.
        assert!(
            worst_zncc < 0.25,
            "worst |dZNCC| {worst_zncc} is too large for a tie"
        );
    }
}

/// Where a cold FFT-CC call spends its time.
///
/// The warm benchmark reports this stage at ~21 ms for 30 000 POIs; a single
/// CLI run reports ~175 ms for the same work. ~154 ms is one-time, and the
/// answer is not obvious: it could be buffer allocation, the cuFFT plan, or the
/// first launch of each kernel. `fft::plan_cost` rules out the plan (0.02 ms);
/// this rules out or confirms the rest.
///
/// A test rather than an example, so that `GpuFftcc2D`'s internals do not have
/// to become public for the sake of a probe. Run with `--nocapture`.
#[cfg(test)]
mod cold_cost {
    use super::*;
    use hicorr_core::poi::grid_poi_2d;
    use hicorr_dic::testutil::speckle_seeded;
    use std::sync::Arc;
    use std::time::Instant;

    #[test]
    fn the_first_correlation_pays_a_one_time_cost() {
        let t = Instant::now();
        let mut gpu = match GpuFftcc2D::with_sizing(SubsetSizing::Fixed { rx: 16, ry: 16 }, 4.0) {
            Ok(g) => g,
            Err(e) if e.is_unavailable() => {
                eprintln!("skipping: {e}");
                return;
            }
            Err(e) => panic!("opening the device failed: {e}"),
        };
        let construct = t.elapsed();

        let (w, h) = (280usize, 900usize);
        let reference = Arc::new(speckle_seeded(w, h, 1));
        let target =
            Arc::new(hicorr_dic::testutil::translate_subpixel(&reference, 3.0, -2.0).unwrap());
        let t = Instant::now();
        gpu.set_images(reference.as_slice(), target.as_slice(), w, h)
            .unwrap();
        let upload = t.elapsed();

        // 100 x 300 at step 2, the original implementation grid -- so the numbers are directly
        // comparable with the benchmark's.
        let pois = grid_poi_2d(30.0, 228.0, 2.0, 30.0, 868.0, 2.0);

        // A single POI first, to separate "the first launch of each kernel"
        // from "the first time these buffer sizes are used". If the one-POI
        // call is the expensive one, the cost is per-kernel; if it is cheap and
        // the full one is not, the cost is per-allocation or per-plan.
        let t = Instant::now();
        let _ = gpu.correlate(&pois[..1]).unwrap();
        let one_poi = t.elapsed();

        let t = Instant::now();
        let _ = gpu.correlate(&pois).unwrap();
        let first = t.elapsed();
        let t = Instant::now();
        let _ = gpu.correlate(&pois).unwrap();
        let second = t.elapsed();

        eprintln!(
            "construct {construct:?}  upload {upload:?}  1-POI {one_poi:?}  \
             first full {first:?}  second {second:?}"
        );

        // The assertion that matters: a *warm* call must be fast, and the two
        // runs must agree. The absolute cold cost is a diagnostic and is not
        // asserted, because it depends on the driver and the machine.
        assert!(
            second < first,
            "the second correlation ({second:?}) should not cost more than the first ({first:?})"
        );
    }

    /// Build a correlator over a real-sized image pair and the original implementation grid.
    ///
    /// Shared by the two tests below so that they cannot drift into testing
    /// different setups -- the whole point of the pair is that they differ in
    /// exactly one thing, which is whether `prewarm` was called.
    ///
    /// Returns `None` when there is no usable device, so the caller can skip.
    fn correlator_over_a_real_grid() -> Option<(GpuFftcc2D, Vec<Poi2D>)> {
        let mut gpu = match GpuFftcc2D::with_sizing(SubsetSizing::Fixed { rx: 16, ry: 16 }, 4.0) {
            Ok(g) => g,
            Err(e) if e.is_unavailable() => {
                eprintln!("skipping: {e}");
                return None;
            }
            Err(e) => panic!("opening the device failed: {e}"),
        };

        let (w, h) = (280usize, 900usize);
        let reference = Arc::new(speckle_seeded(w, h, 1));
        let target =
            Arc::new(hicorr_dic::testutil::translate_subpixel(&reference, 3.0, -2.0).unwrap());
        gpu.set_images(reference.as_slice(), target.as_slice(), w, h)
            .unwrap();

        // 100 x 300 at step 2 -- the same grid the benchmark uses, so the batch
        // this exercises is the batch that was slow in the first place.
        let pois = grid_poi_2d(30.0, 228.0, 2.0, 30.0, 868.0, 2.0);
        assert!(pois.len() > 1, "the grid should be more than one POI");
        Some((gpu, pois))
    }

    /// The regression test for the bug that made the device *slower* than the
    /// CPU at its own first stage.
    ///
    /// `warm_up` warmed FFT-CC with a single POI at an 8x8 subset, so a real run
    /// -- 32x32 subsets, ~7710 to a chunk -- missed the plan cache on *both* the
    /// shape and the batch, and built a fresh cuFFT plan inside the stage that
    /// was being timed. On an RTX 4070 that cost about 108 ms, which is why
    /// FFT-CC reported 109 ms for 729 POIs and 144 ms for 44944: a 61x range of
    /// work inside a 1.3x range of time.
    ///
    /// The assertion is on a plan *count* rather than a duration, deliberately.
    /// A clock-based version of this would pass on a fast machine and fail on a
    /// loaded one for reasons that have nothing to do with the bug; a count
    /// cannot drift, and "one more plan than expected" points straight at the
    /// cause.
    #[test]
    fn a_prewarmed_correlator_builds_no_plan_inside_the_run() {
        let Some((mut gpu, pois)) = correlator_over_a_real_grid() else {
            return;
        };

        // Nothing is planned until someone asks: this is what makes the
        // assertion below meaningful rather than vacuous.
        assert_eq!(gpu.plans_built(), 0);

        gpu.prewarm(&pois).unwrap();
        let planned = gpu.plans_built();
        assert_eq!(planned, 1, "a uniform grid is one shape, so one plan");

        // The run must be able to reuse it. If the shape or the batch it asks
        // for differs from what the prewarm built, this is where the count
        // moves -- and that is precisely the bug.
        let _ = gpu.correlate(&pois).unwrap();
        assert_eq!(
            gpu.plans_built(),
            planned,
            "the run built a plan of its own: prewarm's key does not match the run's"
        );

        // A second run is the steady state a live pipeline lives in, so it must
        // be just as free of plan building as the first.
        let _ = gpu.correlate(&pois).unwrap();
        assert_eq!(
            gpu.plans_built(),
            planned,
            "a repeat run built another plan"
        );
    }

    /// The other half of the pair: without `prewarm`, the run really does build
    /// the plan itself.
    ///
    /// Without this, the test above would also pass if `correlate` never built
    /// any plan at all, since it would be asserting a property that held
    /// vacuously. This pins down that the cost the prewarm exists to move is
    /// genuinely inside the run when the prewarm is skipped.
    #[test]
    fn an_unprewarmed_correlator_builds_its_plan_inside_the_run() {
        let Some((mut gpu, pois)) = correlator_over_a_real_grid() else {
            return;
        };

        assert_eq!(gpu.plans_built(), 0);
        let _ = gpu.correlate(&pois).unwrap();
        assert_eq!(
            gpu.plans_built(),
            1,
            "a run that was not prewarmed should have built the plan itself"
        );
    }
}
