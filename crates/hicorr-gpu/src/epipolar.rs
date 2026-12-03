//! Batched epipolar trial scoring.
//!
//! # What the stage does and where the time goes
//!
//! A stereo search does not know where a point is in the second view; it knows
//! which *line* it is on. So it scores a handful of integer positions along that
//! line and refines only the winner. With the default radius and step that is
//! thirteen trials per POI, and at 184 161 points it was 24 s of a reference
//! match -- nine tenths of it spent on trials that lose.
//!
//! Every trial is a plain integer-offset ZNCC: no interpolation, no
//! sub-pixel arithmetic, just a subset of pixels correlated with a subset of
//! pixels. That is the cheapest possible shape of GPU work -- a gather and five
//! reductions -- and there are `POIs x trials` of them, which is exactly the
//! batch size a GPU needs.
//!
//! # Why the reference subset is loaded once
//!
//! Every trial of a POI correlates the *same* reference subset against a
//! different target window. The kernel therefore maps one block to one POI and
//! holds the reference subset in shared memory for the whole trial loop. One
//! block per (POI, trial) would re-read and re-sum it thirteen times, which is
//! more work than the target reads it is trying to accelerate.
//!
//! # The contract
//!
//! [`score_trials`] is the CPU twin, and the test compares the two score by
//! score and, more importantly, *rank* by rank: the search only consumes the
//! argmax, so a kernel that reproduced the scores but swapped two near-ties
//! would still be wrong. See `the_device_ranks_the_trials_the_way_the_cpu_does`.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, PushKernelArg};

use crate::device::{GpuDevice, Kernels};
use crate::error::{GpuError, Result};
use crate::kernels;

/// Threads per block. A power of two, because the reduction halves the block
/// each step.
const BLOCK: usize = 128;

/// The shared memory this kernel can ask for without an opt-in.
///
/// 48 KiB is the default per-block limit on every architecture this crate
/// targets. Above it a launch needs `cudaFuncSetAttribute`, which cudarc does not
/// expose in the version pinned here -- so a subset large enough to exceed it
/// declines the device rather than failing at launch.
const SHARED_LIMIT: usize = 48 * 1024;

/// Score every trial of every POI on the device.
///
/// Returns `Ok(false)` when the batch is too large for the kernel's shared-memory
/// budget, which is a "use the CPU" answer rather than an error: a 65-pixel
/// subset radius is a legitimate configuration that this kernel cannot serve.
pub struct GpuEpipolar {
    device: Arc<GpuDevice>,
    kernels: Arc<Kernels>,
    reference: CudaSlice<f32>,
    target: CudaSlice<f32>,
    dims: (usize, usize),
    centres: CudaSlice<f32>,
    offsets: CudaSlice<i32>,
    score: CudaSlice<f32>,
    status: CudaSlice<i32>,
    /// `(pois, trials)` of the most recent launch.
    last: (usize, usize),
}

impl GpuEpipolar {
    /// Open the device and compile the kernel.
    ///
    /// Returns [`GpuError::Unavailable`] on a machine with no usable device.
    pub fn new() -> Result<Self> {
        let device = GpuDevice::get()?;
        let kernels = device.module("epipolar", kernels::EPIPOLAR_ZNCC)?;
        let stream = device.stream();
        Ok(GpuEpipolar {
            device: Arc::clone(&device),
            kernels,
            reference: stream
                .alloc_zeros::<f32>(1)
                .map_err(|e| GpuError::driver("alloc reference", e))?,
            target: stream
                .alloc_zeros::<f32>(1)
                .map_err(|e| GpuError::driver("alloc target", e))?,
            dims: (0, 0),
            centres: stream
                .alloc_zeros::<f32>(2)
                .map_err(|e| GpuError::driver("alloc centres", e))?,
            offsets: stream
                .alloc_zeros::<i32>(2)
                .map_err(|e| GpuError::driver("alloc offsets", e))?,
            score: stream
                .alloc_zeros::<f32>(1)
                .map_err(|e| GpuError::driver("alloc score", e))?,
            status: stream
                .alloc_zeros::<i32>(1)
                .map_err(|e| GpuError::driver("alloc status", e))?,
            last: (0, 0),
        })
    }

    /// What the device says about itself.
    pub fn device_info(&self) -> &crate::device::DeviceInfo {
        self.device.info()
    }

    /// Upload the pair. Both images are plain pixels, not coefficients: every
    /// trial reads at an integer offset, so there is nothing to interpolate.
    pub fn set_images(
        &mut self,
        reference: &[f32],
        target: &[f32],
        width: usize,
        height: usize,
    ) -> Result<()> {
        if width == 0 || height == 0 {
            return Err(GpuError::Invalid("an image with no pixels".into()));
        }
        let n = width * height;
        if reference.len() < n || target.len() < n {
            return Err(GpuError::Invalid(format!(
                "{width}x{height} needs {n} values; got {} and {}",
                reference.len(),
                target.len()
            )));
        }
        let stream = self.device.stream();
        if self.reference.len() < n {
            self.reference = stream
                .alloc_zeros::<f32>(n)
                .map_err(|e| GpuError::driver("grow reference", e))?;
        }
        if self.target.len() < n {
            self.target = stream
                .alloc_zeros::<f32>(n)
                .map_err(|e| GpuError::driver("grow target", e))?;
        }
        let mut dst = self.reference.slice_mut(0..n);
        stream
            .memcpy_htod(&reference[..n], &mut dst)
            .map_err(|e| GpuError::driver("upload reference", e))?;
        let mut dst = self.target.slice_mut(0..n);
        stream
            .memcpy_htod(&target[..n], &mut dst)
            .map_err(|e| GpuError::driver("upload target", e))?;
        self.dims = (width, height);
        Ok(())
    }

    /// Score `centres.len() * (offsets.len() / centres.len())` trials.
    ///
    /// `offsets` is per POI -- `poi * trials + t` -- because the trial layout
    /// follows each point's own epipolar line. `out` is indexed the same way. A
    /// trial whose subset leaves the image scores `-inf`, so a caller that takes
    /// the maximum never picks it.
    pub fn score(
        &mut self,
        centres: &[[f32; 2]],
        offsets: &[[i32; 2]],
        rx: i32,
        ry: i32,
        out: &mut [f32],
    ) -> Result<bool> {
        let n = centres.len();
        self.last = (0, 0);
        if n == 0 || offsets.is_empty() {
            return Ok(true);
        }
        if offsets.len() % n != 0 {
            return Err(GpuError::Invalid(format!(
                "{} offsets do not divide into {n} POIs",
                offsets.len()
            )));
        }
        let trials = offsets.len() / n;
        if rx < 1 || ry < 1 {
            return Err(GpuError::Invalid(format!(
                "a subset needs a positive radius, got {rx} x {ry}"
            )));
        }
        if self.dims == (0, 0) {
            return Err(GpuError::Invalid(
                "set_images must be called before scoring".into(),
            ));
        }
        if out.len() < n * trials {
            return Err(GpuError::Invalid(format!(
                "output holds {} values but {n} POIs x {trials} trials need {}",
                out.len(),
                n * trials
            )));
        }
        let samples = (2 * rx as usize + 1) * (2 * ry as usize + 1);
        let shared = 5 * BLOCK * std::mem::size_of::<f64>() + samples * std::mem::size_of::<f32>();
        if shared > SHARED_LIMIT {
            return Ok(false);
        }

        self.ensure(n, trials)?;
        let stream = self.device.stream();

        let mut packed = Vec::with_capacity(2 * n);
        for c in centres {
            packed.push(c[0]);
            packed.push(c[1]);
        }
        let mut dst = self.centres.slice_mut(0..2 * n);
        stream
            .memcpy_htod(&packed, &mut dst)
            .map_err(|e| GpuError::driver("upload centres", e))?;
        if offsets.len() != n * trials {
            return Err(GpuError::Invalid(format!(
                "{} offsets for {n} POIs x {trials} trials",
                offsets.len()
            )));
        }
        let mut packed = Vec::with_capacity(2 * offsets.len());
        for o in offsets {
            packed.push(o[0]);
            packed.push(o[1]);
        }
        let mut dst = self.offsets.slice_mut(0..2 * offsets.len());
        stream
            .memcpy_htod(&packed, &mut dst)
            .map_err(|e| GpuError::driver("upload offsets", e))?;

        let (width, height) = (self.dims.0 as i32, self.dims.1 as i32);
        let trials_i = trials as i32;
        let f = self.kernels.function("epipolar_zncc")?;
        let config = cudarc::driver::LaunchConfig {
            grid_dim: (n as u32, 1, 1),
            block_dim: (BLOCK as u32, 1, 1),
            shared_mem_bytes: shared as u32,
        };
        unsafe {
            stream
                .launch_builder(f)
                .arg(&self.reference)
                .arg(&self.target)
                .arg(&width)
                .arg(&height)
                .arg(&self.centres)
                .arg(&self.offsets)
                .arg(&trials_i)
                .arg(&rx)
                .arg(&ry)
                .arg(&mut self.score)
                .arg(&mut self.status)
                .launch(config)
                .map_err(|e| GpuError::driver("launch epipolar_zncc", e))?;
        }

        let got = stream
            .clone_dtoh(&self.score)
            .map_err(|e| GpuError::driver("download scores", e))?;
        out[..n * trials].copy_from_slice(&got[..n * trials]);
        self.last = (n, trials);
        Ok(true)
    }

    /// `(pois, trials)` of the most recent scoring pass.
    pub fn last_batch(&self) -> (usize, usize) {
        self.last
    }

    /// Block until the device has finished.
    pub fn synchronize(&self) -> Result<()> {
        self.device
            .stream()
            .synchronize()
            .map_err(|e| GpuError::driver("synchronize", e))
    }

    fn ensure(&mut self, n: usize, trials: usize) -> Result<()> {
        let stream = self.device.stream();
        if self.centres.len() < 2 * n {
            self.centres = stream
                .alloc_zeros::<f32>(2 * n)
                .map_err(|e| GpuError::driver("grow centres", e))?;
        }
        if self.offsets.len() < 2 * n * trials {
            self.offsets = stream
                .alloc_zeros::<i32>(2 * n * trials)
                .map_err(|e| GpuError::driver("grow offsets", e))?;
        }
        if self.score.len() < n * trials {
            self.score = stream
                .alloc_zeros::<f32>(n * trials)
                .map_err(|e| GpuError::driver("grow score", e))?;
        }
        if self.status.len() < n {
            self.status = stream
                .alloc_zeros::<i32>(n)
                .map_err(|e| GpuError::driver("grow status", e))?;
        }
        Ok(())
    }
}

/// The CPU twin of [`GpuEpipolar::score`].
///
/// Same formula, same accumulation width, same `-inf` for a trial that does not
/// fit. Exposed rather than hidden in a test because it is also the fallback: a
/// caller that has a device but a subset too large for the kernel's shared
/// memory uses this, and the two are then guaranteed to agree on what "the best
/// trial" means.
pub fn score_trials(
    reference: &[f32],
    target: &[f32],
    width: usize,
    height: usize,
    centres: &[[f32; 2]],
    offsets: &[[i32; 2]],
    rx: i32,
    ry: i32,
    out: &mut [f32],
) {
    if centres.is_empty() {
        return;
    }
    let trials = offsets.len() / centres.len();
    for (i, c) in centres.iter().enumerate() {
        let ax = c[0] as i32;
        let ay = c[1] as i32;
        for t in 0..trials {
            let o = &offsets[i * trials + t];
            let bx = ax + o[0];
            let by = ay + o[1];
            let fits = bx - rx >= 0
                && bx + rx < width as i32
                && by - ry >= 0
                && by + ry < height as i32;
            out[i * trials + t] = if fits {
                hicorr_core::simd::zncc_window(
                    reference,
                    width,
                    ax as usize,
                    ay as usize,
                    target,
                    width,
                    bx as usize,
                    by as usize,
                    rx as usize,
                    ry as usize,
                )
            } else {
                f32::NEG_INFINITY
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A deterministic speckle-like pattern.
    fn pattern(w: usize, h: usize, seed: u32) -> Vec<f32> {
        let mut s = seed | 1;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s as f32 / u32::MAX as f32
        };
        (0..w * h).map(|_| 60.0 + 140.0 * next()).collect()
    }

    /// The device reproduces the CPU's scores, and ranks the trials the same way.
    ///
    /// The ranking is the part that matters: the search consumes the argmax and
    /// nothing else, so a kernel that matched every score to five decimals but
    /// swapped two near-ties would still be a different algorithm.
    #[test]
    fn the_device_ranks_the_trials_the_way_the_cpu_does() {
        let mut gpu = match GpuEpipolar::new() {
            Ok(g) => g,
            Err(e) if e.is_unavailable() => {
                eprintln!("skipping: {e}");
                return;
            }
            Err(e) => panic!("opening the device failed: {e}"),
        };
        let (w, h) = (192usize, 160usize);
        let reference = pattern(w, h, 0x1234_5678);
        let mut target = pattern(w, h, 0x9abc_def0);
        // The target is the reference moved *right* by four pixels:
        // `target(x) = reference(x - 4)`, so matching `reference(ax + i)` needs
        // `bx = ax + 4` and the winning trial is +4. Four, not three, because the
        // trial list steps by two and a shift the list does not contain would
        // make the expectation -- "the best trial is the true shift" -- a claim
        // about interpolation the search never does.
        for y in 0..h {
            for x in 0..w {
                target[y * w + x] = reference[y * w + x.saturating_sub(4)];
            }
        }
        gpu.set_images(&reference, &target, w, h).expect("upload");

        let centres: Vec<[f32; 2]> = vec![
            [40.0, 40.0],
            [80.0, 60.0],
            [120.0, 100.0],
            [60.0, 120.0],
        ];
        // Trials every two pixels from -6 to +6, which includes the true +4.
        // The same layout for every POI here, so it is expanded to the per-POI
        // form the API takes.
        let layout: Vec<[i32; 2]> = (-6..=6).step_by(2).map(|d| [d, 0]).collect();
        let offsets: Vec<[i32; 2]> = (0..centres.len())
            .flat_map(|_| layout.iter().copied())
            .collect();
        let per = layout.len();
        let (rx, ry) = (12i32, 12i32);

        let mut cpu = vec![0.0f32; centres.len() * offsets.len()];
        score_trials(
            &reference, &target, w, h, &centres, &offsets, rx, ry, &mut cpu,
        );
        let mut device = vec![0.0f32; cpu.len()];
        let ran = gpu
            .score(&centres, &offsets, rx, ry, &mut device)
            .expect("score");
        assert!(ran, "the kernel declined a 12-pixel subset");

        for (i, (c, d)) in cpu.iter().zip(&device).enumerate() {
            assert!(
                (c - d).abs() < 1e-5,
                "trial {i}: cpu {c}, device {d}"
            );
        }

        // The argmax of each POI must agree, and must be the true shift.
        for poi in 0..centres.len() {
            let cpu_best = (0..per)
                .max_by(|&a, &b| cpu[poi * per + a].total_cmp(&cpu[poi * per + b]))
                .unwrap();
            let gpu_best = (0..per)
                .max_by(|&a, &b| device[poi * per + a].total_cmp(&device[poi * per + b]))
                .unwrap();
            assert_eq!(cpu_best, gpu_best, "POI {poi} ranked differently");
            assert_eq!(
                layout[cpu_best],
                [4, 0],
                "POI {poi} picked {} rather than the true shift",
                layout[cpu_best][0]
            );
        }
    }

    /// A trial that leaves the image scores `-inf` on both paths, so it can
    /// never win.
    #[test]
    fn an_out_of_range_trial_scores_minus_infinity() {
        let (w, h) = (64usize, 64usize);
        let reference = pattern(w, h, 7);
        let target = pattern(w, h, 11);
        let centres = [[30.0f32, 30.0f32]];
        let offsets = [[0i32, 0], [100, 0]];
        let mut out = [0.0f32; 2];
        score_trials(&reference, &target, w, h, &centres, &offsets, 8, 8, &mut out);
        assert!(out[0].is_finite());
        assert_eq!(out[1], f32::NEG_INFINITY);
    }

    /// A subset too large for the shared-memory budget is declined, not failed.
    #[test]
    fn a_subset_beyond_the_shared_budget_is_declined() {
        let mut gpu = match GpuEpipolar::new() {
            Ok(g) => g,
            Err(e) if e.is_unavailable() => {
                eprintln!("skipping: {e}");
                return;
            }
            Err(e) => panic!("opening the device failed: {e}"),
        };
        let (w, h) = (256usize, 256usize);
        let reference = pattern(w, h, 3);
        let target = pattern(w, h, 5);
        gpu.set_images(&reference, &target, w, h).expect("upload");
        let mut out = [0.0f32; 1];
        // 129 x 129 samples is 66 KiB of shared memory, over the 48 KiB limit.
        let ran = gpu
            .score(&[[128.0, 128.0]], &[[0, 0]], 64, 64, &mut out)
            .expect("a decline is not an error");
        assert!(!ran, "a 64-pixel subset should be declined");
    }
}
