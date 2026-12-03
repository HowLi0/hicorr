//! The batched affine-lattice resampler.
//!
//! # Why this kernel, first
//!
//! Profiling an IC-GN iteration on the CPU put **94.7%** of it in
//! `sample_affine_grid`: 18.35 ns per sample for the resample against 1.0 ns for
//! zero-meaning, the scaled difference, the sum of squares and all six
//! steepest-descent dot products *combined*. Whatever else is accelerated, the
//! resample is the one that matters.
//!
//! # Why it is batched, and why that is not an optimisation detail
//!
//! A single 33x33 subset is 1089 samples. A kernel launch costs on the order of
//! five microseconds, so launching one kernel per subset per iteration would
//! spend 4.6 ns *per sample* on launch overhead alone -- more than the CPU's
//! entire 8.45 ns budget. Accelerating one POI at a time is strictly worse than
//! not accelerating at all.
//!
//! The win comes from batching: 10 000 POIs x 1089 samples is 10.9 million
//! samples in one launch, and the overhead amortises to 0.0005 ns per sample.
//! This is a real constraint on the caller, not a stylistic choice -- which is
//! why the IC-GN driver in [`crate::icgn`] is structured around a batch of POIs
//! rather than wrapping the existing per-POI loop.
//!
//! # Matching the CPU
//!
//! The kernel reproduces `cubic_bspline_basis` term for term and uses the same
//! `[1, width-3]` validity window, so the two paths agree to within float
//! rounding. That equivalence is what the tests in this module check, and it is
//! the property that makes the accelerator safe to switch on: a result that
//! changes when you enable the GPU is not a result.

use std::sync::Arc;

use cudarc::driver::PushKernelArg;
use hicorr_core::interp::AffineGrid;

use crate::device::{GpuDevice, Kernels};
use crate::error::{GpuError, Result};
use crate::kernels;
use crate::prefilter::GpuBsplinePrefilter;

/// Threads per block. 256 keeps a 33x33 subset's rows within a block, so the
/// coalescing described in [`kernels::RESAMPLE`] survives the block boundary.
const BLOCK: u32 = 256;

/// A device-resident affine-lattice resampler.
///
/// Owns its device buffers and reuses them across calls, growing only when a
/// larger batch arrives. Allocating per call would put a `cuMemAlloc` -- which
/// synchronises the device -- on the hot path of every IC-GN iteration.
pub struct GpuResampler {
    device: Arc<GpuDevice>,
    kernels: Arc<Kernels>,
    /// The B-spline coefficient image, and its dimensions.
    coef: cudarc::driver::CudaSlice<f32>,
    dims: (usize, usize),
    /// Computes `coef` from a raw target image, on the device.
    ///
    /// Owned here rather than by the pipeline because `coef` and `dims` are
    /// here: whoever fills the buffer has to set the size, and splitting those
    /// two across objects is how a resampler ends up reading a 1024-wide
    /// lattice out of a 512-wide image -- which is not an error, it is a
    /// plausible-looking field.
    prefilter: GpuBsplinePrefilter,
    /// Six floats per POI: `x0, y0, du.0, du.1, dv.0, dv.1`.
    grid: cudarc::driver::CudaSlice<f32>,
    /// Indices of the POIs to process. The batched IC-GN driver leaves this as
    /// the identity `0..n` for the whole run: it skips finished POIs with
    /// `frozen` instead, because compacting this list would need the new count
    /// back on the host every iteration.
    active: cudarc::driver::CudaSlice<i32>,
    out: cudarc::driver::CudaSlice<f32>,
    /// Non-zero once a POI has produced an out-of-range sample.
    status: cudarc::driver::CudaSlice<i32>,
    /// All zeros, for the entry points that have no notion of a frozen POI.
    ///
    /// The kernel takes the mask unconditionally, so something has to be passed;
    /// this is allocated once and never written. It is one int per POI against
    /// the six floats `grid` already spends, and it keeps `launch_resident` from
    /// needing a second kernel or a null-pointer argument.
    frozen_zero: cudarc::driver::CudaSlice<i32>,
    /// Scratch for the host-side packing of `grid`, reused across calls.
    staging: Vec<f32>,
    /// `(pois, samples_per_poi)` of the most recent launch, so that `download`
    /// and `status` know how much of the resident buffers is meaningful.
    last: (usize, usize),
}

impl GpuResampler {
    /// Open the device and compile the kernel.
    ///
    /// Returns [`GpuError::Unavailable`] when there is no usable device, which
    /// callers should treat as "use the CPU" rather than as a failure.
    pub fn new() -> Result<Self> {
        let device = GpuDevice::get()?;
        let kernels = device.module("resample", kernels::RESAMPLE)?;
        let stream = device.stream();
        Ok(GpuResampler {
            device: Arc::clone(&device),
            kernels,
            coef: stream
                .alloc_zeros::<f32>(1)
                .map_err(|e| GpuError::driver("alloc coef", e))?,
            dims: (0, 0),
            prefilter: GpuBsplinePrefilter::new()?,
            grid: stream
                .alloc_zeros::<f32>(6)
                .map_err(|e| GpuError::driver("alloc grid", e))?,
            active: stream
                .alloc_zeros::<i32>(1)
                .map_err(|e| GpuError::driver("alloc active", e))?,
            out: stream
                .alloc_zeros::<f32>(1)
                .map_err(|e| GpuError::driver("alloc out", e))?,
            status: stream
                .alloc_zeros::<i32>(1)
                .map_err(|e| GpuError::driver("alloc status", e))?,
            frozen_zero: stream
                .alloc_zeros::<i32>(1)
                .map_err(|e| GpuError::driver("alloc frozen mask", e))?,
            staging: Vec::new(),
            last: (0, 0),
        })
    }

    /// What the device says about itself.
    pub fn device_info(&self) -> &crate::device::DeviceInfo {
        self.device.info()
    }

    /// Block until every launch on this device's stream has finished.
    ///
    /// Only needed by callers timing the kernel in isolation; every other entry
    /// point synchronises implicitly when it copies a result back.
    pub fn synchronize(&self) -> Result<()> {
        self.device
            .stream()
            .synchronize()
            .map_err(|e| GpuError::driver("synchronize", e))
    }

    /// Upload the coefficient image, or reuse the resident one if it is already
    /// the right size.
    ///
    /// The coefficients never change during a correlation -- the reference
    /// subset and the steepest-descent images are fixed, which is the whole
    /// point of the inverse-compositional formulation -- so this is called once
    /// per image, not once per iteration.
    pub fn set_coefficients(&mut self, coef: &[f32], width: usize, height: usize) -> Result<()> {
        if width == 0 || height == 0 || coef.len() < width * height {
            return Err(GpuError::Invalid(format!(
                "coefficient image {width}x{height} does not fit {} values",
                coef.len()
            )));
        }
        let stream = self.device.stream();
        let n = width * height;
        if self.coef.len() < n {
            self.coef = stream
                .alloc_zeros::<f32>(n)
                .map_err(|e| GpuError::driver("grow coef", e))?;
        }
        // A view of the resident buffer, so a smaller image arriving after a
        // larger one does not reallocate.
        let mut dst = self.coef.slice_mut(0..n);
        stream
            .memcpy_htod(&coef[..n], &mut dst)
            .map_err(|e| GpuError::driver("upload coef", e))?;
        self.dims = (width, height);
        Ok(())
    }

    /// Compute the control net from a raw target image, on the device.
    ///
    /// # What this replaces
    ///
    /// The same thing, computed on the host and uploaded.  On an RTX 4070
    /// Laptop with a 1024x1024 target the host's pass cost **4.70 ms of a
    /// 10.72 ms frame** -- the largest single item in it, larger than the
    /// refinement it was feeding -- and the 4 bytes per pixel it then uploaded
    /// are exactly the 4 bytes per pixel this uploads instead.  So the bus sees
    /// the same traffic and the host does none of the arithmetic.
    ///
    /// # Why not share the upload with the guess stage
    ///
    /// The FFT-CC stage uploads the same target image, so the two stages hold
    /// two device copies of it.  Sharing would save 4 bytes per pixel, or about
    /// 0.7 ms per megapixel -- at the cost of a buffer owned by one stage and
    /// read by another, which is the kind of coupling that turns "the guess and
    /// the refinement are looking at different frames" into a silent numerical
    /// difference.  A third of the saving that motivated this change is not
    /// worth that; if the traffic ever matters, the fix is for one stage to own
    /// both planes, not for two stages to share one.
    ///
    /// The coefficients differ from the host's by about `1e-6` of the image's
    /// own range -- see [`crate::prefilter`] for what that is and is not -- so
    /// this is not bit-identical to the host path.  The test that matters is
    /// `the_device_prefilter_recovers_the_same_field_as_the_host`, which
    /// compares the answer rather than the intermediate.
    pub fn set_target_image(&mut self, image: &[f32], width: usize, height: usize) -> Result<()> {
        if width == 0 || height == 0 || image.len() < width * height {
            return Err(GpuError::Invalid(format!(
                "target image {width}x{height} does not fit {} values",
                image.len()
            )));
        }
        let n = width * height;
        if self.coef.len() < n {
            self.coef = self
                .device
                .stream()
                .alloc_zeros::<f32>(n)
                .map_err(|e| GpuError::driver("grow coef", e))?;
        }
        // The whole buffer, not a view of its first `n`: the kernel writes
        // exactly `width * height` values from offset zero and reads none of
        // them, so a buffer that is still larger than this image -- because a
        // bigger one came before -- is written into its prefix and the rest is
        // left alone. `dims` is what says how much of it is meaningful.
        //
        // `prefilter` and `coef` are separate fields, so this is two disjoint
        // borrows of `self` and not a conflict.
        self.prefilter
            .compute_into(image, &mut self.coef, width, height)?;
        self.dims = (width, height);
        Ok(())
    }

    /// Resample every lattice in `grids` in one launch, and copy the result
    /// back.
    ///
    /// All grids must share a shape. `out` receives `grids.len() * nx * ny`
    /// values, row-major within each lattice.
    ///
    /// Returns `Ok(false)` when any sample fell outside the valid window, in
    /// which case the offending lattice's entries hold `-1`. The CPU path
    /// reports this as a single boolean per lattice; so does this, and for the
    /// same reason -- a warped subset that has left the image is not partially
    /// usable.
    pub fn resample(&mut self, grids: &[AffineGrid], out: &mut [f32]) -> Result<bool> {
        self.launch(grids)?;
        self.download(out)
    }

    /// Upload and launch, leaving the subsets on the device.
    ///
    /// Nothing is copied back, so this costs one launch and no round trip. It
    /// is the entry point a batched IC-GN driver uses: the next kernel consumes
    /// the subsets in place, and downloading 1089 samples per POI only to
    /// upload them again would dominate everything else.
    ///
    /// Call [`GpuResampler::download`] to bring the result back, or
    /// [`GpuResampler::status`] for just the validity flags -- the latter is
    /// four bytes per POI rather than four kilobytes.
    pub fn launch(&mut self, grids: &[AffineGrid]) -> Result<()> {
        let n = grids.len();
        self.last = (0, 0);
        if n == 0 {
            return Ok(());
        }
        let (nx, ny) = (grids[0].nx, grids[0].ny);
        if nx == 0 || ny == 0 {
            return Err(GpuError::Invalid("a lattice with no samples".into()));
        }
        for g in grids {
            if g.nx != nx || g.ny != ny {
                return Err(GpuError::Invalid(format!(
                    "lattices must share a shape; got {}x{} and {}x{}",
                    nx, ny, g.nx, g.ny
                )));
            }
        }
        let per = nx * ny;
        if self.dims == (0, 0) {
            return Err(GpuError::Invalid(
                "set_coefficients must be called before resampling".into(),
            ));
        }

        self.ensure_capacity(n, per)?;
        self.pack_grids(grids);
        self.upload_grid(n)?;
        // No frozen mask: this entry point is handed an explicit list of
        // lattices to sample, and every one of them is wanted.
        self.launch_resident(n, nx, ny, None)
    }

    /// Prepare the resident buffers for `n` lattices of `nx * ny` samples whose
    /// grid is going to be written **by a kernel**.
    ///
    /// This must be called before the kernel that fills the grid buffer, not
    /// after. [`GpuResampler::launch_resident`] also grows the buffers, but by
    /// then a kernel has already written into them -- so a batch larger than the
    /// previous one would have its grid kernel scribble past the end of the
    /// allocation. That is not a hypothetical: it is what made the *first*
    /// correlation of a fresh driver return nonsense and the second one work,
    /// because the first call was the one that grew the buffers.
    ///
    /// The active list needs no separate upload: it is filled by
    /// [`GpuResampler::ensure_capacity`] at the moment the buffer is created,
    /// so a freshly grown buffer already holds the identity list rather than
    /// zeros. That is what keeps this call free of host traffic once the
    /// buffers are warm, and therefore safe to make from inside a captured
    /// region.
    pub fn reserve_for_device_grids(&mut self, n: usize, nx: usize, ny: usize) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        self.ensure_capacity(n, nx * ny)
    }

    /// Launch against whatever the resident grid and active buffers already
    /// hold.
    ///
    /// This is the entry point the batched IC-GN driver uses. It computes the
    /// lattices with a device kernel, so calling [`GpuResampler::launch`] in the
    /// loop instead would cost a host round trip per iteration just to read the
    /// warp matrices back -- several times the cost of the kernels it feeds, and
    /// precisely the round trip the batched design exists to avoid.
    ///
    /// [`GpuResampler::reserve_for_device_grids`] must have been called for this
    /// batch first.
    ///
    /// `frozen` is the per-POI skip mask, one int per POI, where a non-zero
    /// entry means "this POI is finished -- do not resample it". The batched
    /// IC-GN driver passes its device state array, which is what stops a POI
    /// that converged at iteration two from being re-sampled for the remaining
    /// eighteen. `None` means nothing is frozen.
    ///
    /// The mask is read on the device and never written, so a frozen POI keeps
    /// the subset it was last sampled with, and its `status` entry stays clear
    /// because the launch that would have raised it never touched the POI. That
    /// is safe only because every consumer of `out` is gated on the same mask;
    /// [`GpuResampler::status`] after a gated launch describes the POIs that
    /// were actually sampled, not the whole batch.
    pub fn launch_resident(
        &mut self,
        n: usize,
        nx: usize,
        ny: usize,
        frozen: Option<&cudarc::driver::CudaSlice<i32>>,
    ) -> Result<()> {
        if n == 0 {
            self.last = (0, 0);
            return Ok(());
        }
        let per = nx * ny;
        self.ensure_capacity(n, per)?;

        let stream = self.device.stream();
        let (width, height) = (self.dims.0 as i32, self.dims.1 as i32);
        let total = (n * per) as u32;
        let cfg = launch_config(total);

        // Resolved before the launch so the kernel always gets a real pointer.
        // Borrowing two disjoint fields here is why this is a `match` on the
        // caller's mask rather than a null argument: cudarc 0.19 has no
        // `DevicePtr` impl for `Option<&CudaSlice<_>>`, and a null pointer would
        // mean a branch in the kernel on every sample.
        let mask: &cudarc::driver::CudaSlice<i32> = match frozen {
            Some(m) => m,
            None => &self.frozen_zero,
        };

        // The status array is a per-POI "went out of range" flag, so it has to
        // start clear on every launch. `memset_zeros` is asynchronous, so it
        // costs a queued operation rather than a round trip.
        stream
            .memset_zeros(&mut self.status)
            .map_err(|e| GpuError::driver("clear status", e))?;

        let func = self.kernels.function("resample_affine_batch")?;
        unsafe {
            stream
                .launch_builder(func)
                .arg(&self.coef)
                .arg(&width)
                .arg(&height)
                .arg(&self.grid)
                .arg(&self.active)
                .arg(&mut self.out)
                .arg(&mut self.status)
                .arg(mask)
                .arg(&(nx as i32))
                .arg(&(ny as i32))
                .arg(&(n as i32))
                .launch(cfg)
                .map_err(|e| GpuError::driver("launch resample", e))?;
        }
        self.last = (n, per);
        Ok(())
    }

    /// Copy the most recent [`GpuResampler::launch`] back to the host.
    ///
    /// Returns `false` when any POI produced an out-of-range sample. The two
    /// arrays are downloaded together rather than in separate calls so that the
    /// round trip is paid once.
    pub fn download(&mut self, out: &mut [f32]) -> Result<bool> {
        let (n, per) = self.last;
        if n == 0 {
            return Ok(true);
        }
        if out.len() < n * per {
            return Err(GpuError::Invalid(format!(
                "output holds {} values but {} are needed",
                out.len(),
                n * per
            )));
        }
        let stream = self.device.stream();
        let got = stream
            .clone_dtoh(&self.out)
            .map_err(|e| GpuError::driver("download subsets", e))?;
        out[..n * per].copy_from_slice(&got[..n * per]);
        let flags = stream
            .clone_dtoh(&self.status)
            .map_err(|e| GpuError::driver("download status", e))?;
        Ok(flags[..n].iter().all(|&f| f == 0))
    }

    /// The validity flags of the most recent launch, without the subsets.
    ///
    /// Four bytes per POI instead of four kilobytes, which is the difference
    /// between a status check that fits in a single cache line's worth of PCIe
    /// traffic and one that costs as much as the data itself.
    pub fn status(&mut self) -> Result<bool> {
        let (n, _) = self.last;
        if n == 0 {
            return Ok(true);
        }
        let stream = self.device.stream();
        let flags = stream
            .clone_dtoh(&self.status)
            .map_err(|e| GpuError::driver("download status", e))?;
        Ok(flags[..n].iter().all(|&f| f == 0))
    }

    /// The resident grid buffer, so a driver can fill it from a kernel instead
    /// of from the host.
    pub(crate) fn grid_buffer_mut(&mut self) -> &mut cudarc::driver::CudaSlice<f32> {
        &mut self.grid
    }

    /// The resident output buffer, for a kernel that consumes the subsets
    /// without them ever reaching the host.
    pub(crate) fn output(&self) -> &cudarc::driver::CudaSlice<f32> {
        &self.out
    }

    /// The device this resampler belongs to, so that a driver can share one
    /// context rather than opening a second.
    pub(crate) fn device(&self) -> &Arc<GpuDevice> {
        &self.device
    }

    fn ensure_capacity(&mut self, n: usize, per: usize) -> Result<()> {
        let stream = self.device.stream();
        if self.grid.len() < n * 6 {
            self.grid = stream
                .alloc_zeros::<f32>(n * 6)
                .map_err(|e| GpuError::driver("grow grid", e))?;
        }
        if self.active.len() < n {
            // The identity list is uploaded as the buffer is created, not on
            // every launch. It never changes -- nothing on the device writes
            // it -- so re-copying it per launch was pure overhead, and worse:
            // the source used to be a host temporary built inside the upload,
            // which made the copy a dangling pointer if a stream capture
            // recorded it. Populating at allocation keeps that copy outside
            // the iteration loop by construction, because an allocation can
            // never happen inside a capture in the first place.
            let ids: Vec<i32> = (0..n as i32).collect();
            let mut fresh = stream
                .alloc_zeros::<i32>(n)
                .map_err(|e| GpuError::driver("grow active", e))?;
            stream
                .memcpy_htod(&ids, &mut fresh)
                .map_err(|e| GpuError::driver("upload active", e))?;
            self.active = fresh;
        }
        if self.out.len() < n * per {
            self.out = stream
                .alloc_zeros::<f32>(n * per)
                .map_err(|e| GpuError::driver("grow out", e))?;
        }
        if self.status.len() < n {
            self.status = stream
                .alloc_zeros::<i32>(n)
                .map_err(|e| GpuError::driver("grow status", e))?;
        }
        if self.frozen_zero.len() < n {
            // `alloc_zeros` is the whole initialisation: nothing ever writes
            // this, so a fresh allocation is a correct one.
            self.frozen_zero = stream
                .alloc_zeros::<i32>(n)
                .map_err(|e| GpuError::driver("grow frozen mask", e))?;
        }
        Ok(())
    }

    /// Flatten the lattices into the six-floats-per-POI form the kernel reads.
    ///
    /// `AffineGrid` stores `du` and `dv` as tuples, so the packing is not a
    /// `memcpy`; it is done into a reused host buffer to keep the allocation out
    /// of the iteration.
    fn pack_grids(&mut self, grids: &[AffineGrid]) {
        self.staging.clear();
        self.staging.reserve(grids.len() * 6);
        for g in grids {
            self.staging
                .extend_from_slice(&[g.x0, g.y0, g.du.0, g.du.1, g.dv.0, g.dv.1]);
        }
    }

    fn upload_grid(&mut self, n: usize) -> Result<()> {
        let stream = self.device.stream();
        let mut grid_dst = self.grid.slice_mut(0..n * 6);
        stream
            .memcpy_htod(&self.staging[..n * 6], &mut grid_dst)
            .map_err(|e| GpuError::driver("upload grid", e))?;
        Ok(())
    }
}

/// The most blocks a one-dimensional launch will ask for.
///
/// One thread per work item is the obvious sizing and it is the wrong one. A
/// 223 729-POI iteration is 243 M samples, or 951 700 blocks -- 26 000 times the
/// 36 SMs this was measured on -- and the cost of dispatching a block that
/// immediately returns is paid in full. The kernel already carries a
/// grid-stride loop, so bounding the grid costs nothing in coverage: the same
/// warps walk the range instead.
///
/// This is safe at any bound because every work item writes a distinct location
/// and reads only its own inputs, so which thread computes a sample cannot
/// change it. The answer is bit-identical at every grid size, which is why
/// `resample`'s comparison against the CPU is unaffected.
///
/// Measured on the RTX 4070 Laptop, `icgn_bench` at the 20-iteration cap,
/// against the same binary with the grid left unbounded (two and three runs
/// respectively, so the ranges are run-to-run spread and not a tolerance):
///
/// | POIs | unbounded | bounded at 4096 |
/// |---|---|---|
/// | 3 600 | 2.78-2.95 ms | 2.17-2.99 ms |
/// | 14 161 | 9.86-10.05 ms | 7.13-8.66 ms |
/// | 56 169 | 37.39-38.58 ms | 27.14-31.80 ms |
/// | 223 729 | 135.60-138.97 ms | 106.27-112.67 ms |
///
/// The 3 600-POI row is fixed-cost dominated and the two are indistinguishable;
/// everything larger is 20-25% faster. The `iteration_cap_sweep` at 2 116 POIs
/// is likewise unchanged, because the cap binds only 2.2x there and the natural
/// grid is already close to it.
///
/// 4096 blocks is 1 M threads, about 910 warps per SM on this device: ample
/// parallelism to saturate the memory system, and few enough that a launch in
/// which every POI is frozen is nearly free.
const MAX_BLOCKS: u32 = 4096;

/// A grid/block shape for `total` one-dimensional work items.
pub(crate) fn launch_config(total: u32) -> cudarc::driver::LaunchConfig {
    let blocks = total.div_ceil(BLOCK).clamp(1, MAX_BLOCKS);
    cudarc::driver::LaunchConfig {
        grid_dim: (blocks, 1, 1),
        block_dim: (BLOCK, 1, 1),
        shared_mem_bytes: 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hicorr_core::image::Image2D;
    use hicorr_core::interp::{Bspline2D, Interpolation2D};
    use std::sync::Arc;

    /// A deterministic speckle field, the same xorshift the rest of the
    /// workspace's fixtures use so that a failure here is reproducible.
    fn speckle(width: usize, height: usize, seed: u32) -> Image2D {
        let mut state = seed | 1;
        let mut rand = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state >> 8) as f32 / 16_777_216.0
        };
        let mut field = vec![0.0f32; width * height];
        for v in field.iter_mut() {
            *v = rand() * 255.0;
        }
        // Two box passes give the field some spatial correlation, so the
        // B-spline prefilter is exercised rather than fed white noise.
        let src = field.clone();
        for y in 1..height - 1 {
            for x in 1..width - 1 {
                let mut s = 0.0;
                for dy in 0..3 {
                    for dx in 0..3 {
                        s += src[(y + dy - 1) * width + x + dx - 1];
                    }
                }
                field[y * width + x] = s / 9.0;
            }
        }
        Image2D::from_vec(width, height, field).unwrap()
    }

    /// Open the device, or skip the test where there is none.
    ///
    /// A machine without a GPU is not a failing machine. The alternative --
    /// `#[ignore]` -- would mean these never run anywhere by default, which is
    /// exactly backwards: they are the tests that make the accelerator safe.
    macro_rules! gpu_or_skip {
        () => {
            match GpuResampler::new() {
                Ok(r) => r,
                Err(e) if e.is_unavailable() => {
                    eprintln!("skipping: {e}");
                    return;
                }
                Err(e) => panic!("opening the device failed: {e}"),
            }
        };
    }

    /// The lattices used by the equivalence tests: a spread of deformations and
    /// sub-pixel phases, all comfortably inside the image.
    ///
    /// Positions are wrapped into a fixed 8..120 box. Walking them by a fixed
    /// step instead -- the obvious thing -- runs off the bottom of a 160-row
    /// image after a few hundred lattices, so the large-batch test would fail
    /// for a reason that has nothing to do with the buffer growth it exists to
    /// exercise. The box is chosen so that the largest subset used here (34x32)
    /// plus its four taps still fits inside the smallest image (192x160).
    fn lattices(nx: usize, ny: usize, n: usize) -> Vec<AffineGrid> {
        const SPAN: f32 = 112.0;
        (0..n)
            .map(|i| {
                let f = i as f32;
                // A sub-pixel phase that never repeats exactly.
                let ux = 0.02 * (f * 0.7).sin();
                let uy = 0.01 * (f * 0.3).cos();
                AffineGrid {
                    x0: 8.0 + (0.37 * f) % SPAN,
                    y0: 8.0 + (0.61 * f) % SPAN,
                    du: (1.0 + ux, uy),
                    dv: (-uy, 1.0 + ux),
                    nx,
                    ny,
                }
            })
            .collect()
    }

    /// The load-bearing test: for the same lattice, the GPU must produce what
    /// the CPU produces.
    ///
    /// A relative tolerance rather than an exact match, because the CPU's own
    /// vector path already differs from its scalar path by a few ulps and the
    /// GPU's FMA contraction differs again. `1e-5` is far tighter than any
    /// downstream use -- IC-GN's convergence criterion is on the *increment*,
    /// and a sample error of one part in 100 000 moves the Hessian by less than
    /// its own conditioning -- while still being tight enough that a genuine
    /// mistake (a transposed tap, a wrong basis term) fails loudly.
    #[test]
    fn the_gpu_matches_the_cpu_sample_for_sample() {
        let mut gpu = gpu_or_skip!();
        let (w, h) = (192usize, 160usize);
        let mut interp = Bspline2D::new(Arc::new(speckle(w, h, 7)));
        interp.prepare();
        gpu.set_coefficients(interp.coefficients(), w, h).unwrap();

        let mut cases = 0usize;
        let mut worst = 0.0f32;
        for &(nx, ny) in &[(8usize, 8usize), (17, 17), (33, 33), (34, 32)] {
            let grids = lattices(nx, ny, 24);
            let mut got = vec![0.0f32; grids.len() * nx * ny];
            let ok = gpu.resample(&grids, &mut got).unwrap();
            assert!(ok, "{nx}x{ny}: the device reported an out-of-range sample");

            let mut want = vec![0.0f32; grids.len() * nx * ny];
            for (g, chunk) in grids.iter().zip(want.chunks_mut(nx * ny)) {
                assert!(
                    interp.sample_affine_grid(g, chunk),
                    "{nx}x{ny}: the CPU refused a lattice the device accepted"
                );
            }
            for (a, b) in got.iter().zip(&want) {
                let scale = a.abs().max(1.0);
                worst = worst.max((a - b).abs() / scale);
                cases += 1;
            }
        }
        assert!(cases > 5000, "the sweep degenerated to {cases} samples");
        assert!(
            worst < 1e-5,
            "worst relative disagreement {worst:e} over {cases} samples"
        );
    }

    /// The device's resampled subsets differ from the host's by less than a
    /// thousandth of a grey level -- and why they do not match bit for bit.
    ///
    /// # The question
    ///
    /// `f32` addition is not associative, so two reductions of the same sixteen
    /// taps differ in the last bit unless they are performed in the same order.
    /// Is there a way to get exactness without serialising?
    ///
    /// Yes: make the order part of the specification. A fixed reduction tree is
    /// parallel *and* order-independent -- every sample stays independent of
    /// every other, so nothing serialises -- and it costs nothing at run time.
    /// The prefilter proves it: `prefilter::tests::
    /// the_device_control_net_is_the_host_one_bit_for_bit` compares every
    /// coefficient and finds zero differing, because both sides sum the same
    /// eight taps in the same order without contraction.
    ///
    /// # Why the resampler is not held to that standard
    ///
    /// Because the host does not have *one* definition to match. This crate's CPU
    /// path contains three formulations of the same cubic interpolant:
    ///
    /// | Where | Formulation |
    /// |---|---|
    /// | `bspline::cubic_bspline_basis` | scalar, plain mul/add |
    /// | `affine_simd::basis4` | vector, `fmsub`, algebraically rewritten |
    /// | this kernel | scalar, plain mul/add |
    ///
    /// The vector path is deliberately different: `w1 = SIXTH*(4 + t2*(3t - 6))`
    /// is cheaper to evaluate than `SIXTH*(4 - t2*(6 - 3t))` and the two are the
    /// same real number. Unifying all three means dropping FMA and the rewritten
    /// forms from the CPU's hottest loop -- a measured few percent of every IC-GN
    /// iteration -- to buy a property that only matters when two engines are
    /// compared on the same frame.
    ///
    /// # What to do instead
    ///
    /// Do not compare engines bit for bit; run each stage wholly on one of them.
    /// The difference here is bounded and tiny -- `1e-4` of a grey level, which
    /// is `1e-6` of the image range -- and it is stable, not accumulating: it is
    /// a rounding of the same real number, so a thousand iterations of it stay a
    /// thousand times a rounding rather than drifting. The test pins the bound.
    #[test]
    fn the_device_subsets_match_the_host_within_a_grey_level_thousandth() {
        let mut gpu = gpu_or_skip!();
        let (w, h) = (192usize, 160usize);
        let mut interp = Bspline2D::new(Arc::new(speckle(w, h, 21)));
        interp.prepare();
        gpu.set_coefficients(interp.coefficients(), w, h).unwrap();

        let mut worst = 0.0f32;
        let mut total = 0usize;
        for &(nx, ny) in &[(8usize, 8usize), (17, 17), (33, 33)] {
            let grids = lattices(nx, ny, 24);
            let mut got = vec![0.0f32; grids.len() * nx * ny];
            assert!(gpu.resample(&grids, &mut got).unwrap());
            let mut want = vec![0.0f32; grids.len() * nx * ny];
            for (g, chunk) in grids.iter().zip(want.chunks_mut(nx * ny)) {
                assert!(interp.sample_affine_grid(g, chunk));
            }
            for (a, b) in got.iter().zip(&want) {
                total += 1;
                worst = worst.max((a - b).abs());
            }
        }
        assert!(total > 5000, "the sweep degenerated to {total} samples");
        assert!(
            worst < 1e-3,
            "worst disagreement {worst:e} over {total} samples; a rounding of the \
             same interpolant cannot be this large, so the stencil itself differs"
        );
    }

    /// A lattice that leaves the image must be refused, and the refusal must
    /// reach the caller as `false` rather than as a silently wrong number.
    #[test]
    fn a_lattice_that_leaves_the_image_is_refused() {
        let mut gpu = gpu_or_skip!();
        let (w, h) = (64usize, 64usize);
        let mut interp = Bspline2D::new(Arc::new(speckle(w, h, 11)));
        interp.prepare();
        gpu.set_coefficients(interp.coefficients(), w, h).unwrap();

        // The second lattice starts half a pixel from the corner, so its first
        // tap needs the control point at index -1.
        let mut grids = lattices(9, 9, 2);
        grids[1].x0 = 0.5;
        grids[1].y0 = 0.5;
        let mut got = vec![0.0f32; 2 * 81];
        let ok = gpu.resample(&grids, &mut got).unwrap();
        assert!(!ok, "the device accepted a lattice outside the image");
        // Only the samples whose own taps reach past the border are sentinels.
        // The contract is per-*subset* -- one bad sample invalidates the whole
        // lattice for the caller -- but the kernel still writes a value per
        // sample, so asserting that the entire lattice is negative would be
        // asserting the wrong thing.
        assert!(
            got[81] < 0.0,
            "the out-of-range corner sample is not a sentinel: {}",
            got[81]
        );
        assert!(
            got[81..].iter().any(|&v| v >= 0.0),
            "the whole lattice was sentinelled; only the border should be"
        );
        assert!(
            got[..81].iter().all(|&v| v >= 0.0),
            "the in-range lattice was spoiled by its neighbour"
        );

        // And the CPU must agree that it is refused.
        let mut want = vec![0.0f32; 81];
        assert!(!interp.sample_affine_grid(&grids[1], &mut want));
    }

    /// Grids of different shapes in one batch are a caller error, not
    /// something to paper over: the kernel derives each sample's row and
    /// column from a single `nx`, so a mixed batch would silently scramble
    /// every lattice after the first.
    #[test]
    fn a_batch_of_mixed_shapes_is_rejected() {
        let mut gpu = gpu_or_skip!();
        let (w, h) = (64usize, 64usize);
        let mut interp = Bspline2D::new(Arc::new(speckle(w, h, 13)));
        interp.prepare();
        gpu.set_coefficients(interp.coefficients(), w, h).unwrap();

        let mut grids = lattices(8, 8, 3);
        grids[2].nx = 9;
        let mut got = vec![0.0f32; 8 * 8 * 3];
        let err = gpu.resample(&grids, &mut got).unwrap_err();
        assert!(
            matches!(err, GpuError::Invalid(_)),
            "expected an invalid-argument error, got {err}"
        );
    }

    /// Resampling before an image has been uploaded must fail rather than read
    /// whatever the initial one-element allocation happens to contain.
    #[test]
    fn resampling_without_coefficients_is_an_error() {
        let mut gpu = gpu_or_skip!();
        let grids = lattices(8, 8, 1);
        let mut got = vec![0.0f32; 64];
        assert!(gpu.resample(&grids, &mut got).is_err());
    }

    /// The device must survive a batch larger than its initial buffers, which
    /// exercises the growth path in `ensure_capacity`.
    #[test]
    fn a_large_batch_grows_the_buffers() {
        let mut gpu = gpu_or_skip!();
        let (w, h) = (256usize, 256usize);
        let mut interp = Bspline2D::new(Arc::new(speckle(w, h, 17)));
        interp.prepare();
        gpu.set_coefficients(interp.coefficients(), w, h).unwrap();

        // Small first, then large: the second call has to reallocate.
        for n in [3usize, 400] {
            let grids = lattices(11, 11, n);
            let mut got = vec![0.0f32; n * 121];
            assert!(gpu.resample(&grids, &mut got).unwrap());
            let mut want = vec![0.0f32; n * 121];
            for (g, chunk) in grids.iter().zip(want.chunks_mut(121)) {
                assert!(interp.sample_affine_grid(g, chunk));
            }
            let worst = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
                .fold(0.0f32, f32::max);
            assert!(worst < 1e-5, "n = {n}: worst {worst:e}");
        }
    }

    /// A smaller image arriving after a larger one must not read stale
    /// coefficients from beyond the new image.
    #[test]
    fn a_smaller_image_after_a_larger_one_is_correct() {
        let mut gpu = gpu_or_skip!();
        let big = {
            let mut i = Bspline2D::new(Arc::new(speckle(128, 128, 19)));
            i.prepare();
            i
        };
        gpu.set_coefficients(big.coefficients(), 128, 128).unwrap();

        let small = {
            let mut i = Bspline2D::new(Arc::new(speckle(48, 48, 23)));
            i.prepare();
            i
        };
        gpu.set_coefficients(small.coefficients(), 48, 48).unwrap();

        let grids = lattices(9, 9, 4);
        let mut got = vec![0.0f32; 4 * 81];
        assert!(gpu.resample(&grids, &mut got).unwrap());
        let mut want = vec![0.0f32; 4 * 81];
        for (g, chunk) in grids.iter().zip(want.chunks_mut(81)) {
            assert!(small.sample_affine_grid(g, chunk));
        }
        let worst = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
            .fold(0.0f32, f32::max);
        assert!(worst < 1e-5, "worst {worst:e}");
    }

    /// The reported device must be a real one, so that a caller logging it is
    /// not told `unknown device (sm_00, 0.0 GiB, 0 SMs)`.
    #[test]
    fn the_device_reports_itself() {
        let gpu = gpu_or_skip!();
        let info = gpu.device_info();
        assert!(!info.name.is_empty(), "the device has no name");
        assert!(
            info.compute_capability.0 >= 5,
            "implausible compute capability {:?}",
            info.compute_capability
        );
        assert!(info.total_memory > 0, "the device reports no memory");
        assert!(info.multiprocessors > 0, "the device reports no SMs");
        eprintln!("device: {}", info.summary());
    }
}
