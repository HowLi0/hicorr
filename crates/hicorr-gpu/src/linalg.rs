//! Small dense linear algebra on the device.
//!
//! # What this is for
//!
//! Every iterative solver here inverts the same matrix: the Gram matrix of the
//! reference subset's steepest-descent planes, `6x6` for a first-order shape
//! function and `12x12` for a second-order one.
//!
//! IC-GN needs that inverse **once** per POI, because the inverse-compositional
//! trick keeps the reference side fixed; the existing kernel therefore inlines
//! it. IC-LM needs it **every iteration**, with a different diagonal shift each
//! time (`H + lambda I`), so it cannot be inlined into setup -- and a host round
//! trip per iteration would cost several times what the inverse does. Hence a
//! kernel.
//!
//! # Why it is exposed rather than hidden inside a solver
//!
//! Because the same kernel serves the first-order and second-order solvers, and
//! writing it twice is how two implementations of one formula start to disagree.
//! It is also the piece that is worth testing on its own: an inverse that is
//! slightly wrong produces a solver that converges slowly rather than one that
//! fails, which is the hardest kind of bug to see from the outside.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, PushKernelArg};

use crate::device::{GpuDevice, Kernels};
use crate::error::{GpuError, Result};
use crate::kernels;

/// Threads per block.
const BLOCK: u32 = 128;

/// The largest matrix the kernel handles.
///
/// A second-order 2D shape function has twelve parameters and a volumetric
/// first-order one has twelve as well, so twelve is the ceiling for every solver
/// in this crate. It is also the size of the kernel's local array, so raising it
/// costs local memory in every thread.
pub const MAX_SIZE: usize = 12;

/// Invert small symmetric matrices in a batch.
pub struct GpuLinAlg {
    device: Arc<GpuDevice>,
    kernels: Arc<Kernels>,
    input: CudaSlice<f32>,
    output: CudaSlice<f32>,
    singular: CudaSlice<i32>,
    last: (usize, usize),
}

impl GpuLinAlg {
    /// Open the device and compile the kernel.
    pub fn new() -> Result<Self> {
        let device = GpuDevice::get()?;
        let kernels = device.module("linalg", kernels::INVERT_SQUARE)?;
        let stream = device.stream();
        Ok(GpuLinAlg {
            device: Arc::clone(&device),
            kernels,
            input: stream
                .alloc_zeros::<f32>(1)
                .map_err(|e| GpuError::driver("alloc inverse input", e))?,
            output: stream
                .alloc_zeros::<f32>(1)
                .map_err(|e| GpuError::driver("alloc inverse output", e))?,
            singular: stream
                .alloc_zeros::<i32>(1)
                .map_err(|e| GpuError::driver("alloc inverse flag", e))?,
            last: (0, 0),
        })
    }

    /// What the device says about itself.
    pub fn device_info(&self) -> &crate::device::DeviceInfo {
        self.device.info()
    }

    /// Invert `batch` matrices of `n x n`, row-major and contiguous.
    ///
    /// Returns `Ok(false)` when any matrix was singular, which is a normal
    /// outcome for a subset with a straight edge in it rather than an error: the
    /// caller decides whether that POI is unusable. The corresponding output
    /// block is zeros, so a caller that ignores the flag gets a zero step rather
    /// than a NaN one.
    pub fn invert(
        &mut self,
        matrices: &[f32],
        n: usize,
        out: &mut [f32],
    ) -> Result<bool> {
        if n == 0 || n > MAX_SIZE {
            return Err(GpuError::Invalid(format!(
                "the kernel inverts 1..={MAX_SIZE} squared, got {n}"
            )));
        }
        let per = n * n;
        if matrices.len() % per != 0 {
            return Err(GpuError::Invalid(format!(
                "{} values do not divide into {n}x{n} matrices",
                matrices.len()
            )));
        }
        let batch = matrices.len() / per;
        self.last = (0, 0);
        if batch == 0 {
            return Ok(true);
        }
        if out.len() < matrices.len() {
            return Err(GpuError::Invalid(format!(
                "output holds {} values but {} are needed",
                out.len(),
                matrices.len()
            )));
        }

        let stream = self.device.stream();
        if self.input.len() < matrices.len() {
            self.input = stream
                .alloc_zeros::<f32>(matrices.len())
                .map_err(|e| GpuError::driver("grow inverse input", e))?;
        }
        if self.output.len() < matrices.len() {
            self.output = stream
                .alloc_zeros::<f32>(matrices.len())
                .map_err(|e| GpuError::driver("grow inverse output", e))?;
        }
        if self.singular.len() < batch {
            self.singular = stream
                .alloc_zeros::<i32>(batch)
                .map_err(|e| GpuError::driver("grow inverse flag", e))?;
        }
        let zeros = vec![0i32; batch];
        {
            let mut dst = self.singular.slice_mut(0..batch);
            stream
                .memcpy_htod(&zeros, &mut dst)
                .map_err(|e| GpuError::driver("clear inverse flag", e))?;
        }
        {
            let mut dst = self.input.slice_mut(0..matrices.len());
            stream
                .memcpy_htod(matrices, &mut dst)
                .map_err(|e| GpuError::driver("upload matrices", e))?;
        }

        let (n_i, batch_i) = (n as i32, batch as i32);
        let f = self.kernels.function("invert_square")?;
        let config = cudarc::driver::LaunchConfig {
            grid_dim: ((batch as u32).div_ceil(BLOCK), 1, 1),
            block_dim: (BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            stream
                .launch_builder(f)
                .arg(&self.input)
                .arg(&mut self.output)
                .arg(&mut self.singular)
                .arg(&n_i)
                .arg(&batch_i)
                .launch(config)
                .map_err(|e| GpuError::driver("launch invert_square", e))?;
        }

        let got = stream
            .clone_dtoh(&self.output)
            .map_err(|e| GpuError::driver("download inverse", e))?;
        out[..matrices.len()].copy_from_slice(&got[..matrices.len()]);
        let flags = stream
            .clone_dtoh(&self.singular)
            .map_err(|e| GpuError::driver("download inverse flag", e))?;
        self.last = (batch, n);
        Ok(flags[..batch].iter().all(|&f| f == 0))
    }

    /// `(matrices, order)` of the most recent call.
    pub fn last_batch(&self) -> (usize, usize) {
        self.last
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A well-conditioned symmetric matrix of the shape the solvers produce.
    ///
    /// The real ones are Gram matrices of image gradients, so they are symmetric
    /// positive semi-definite and their scale is set by the gradient magnitude.
    /// This fixture has the same character without needing an image.
    fn gram(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed | 1;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s as f32 / u32::MAX as f32) - 0.5
        };
        let mut a = vec![0.0f32; n * n];
        // A' A + I: symmetric positive definite by construction, and the
        // identity keeps it away from the singular case the next test covers.
        let rows = n + 3;
        for r in 0..rows {
            let v: Vec<f32> = (0..n).map(|_| next()).collect();
            for i in 0..n {
                for j in 0..n {
                    a[i * n + j] += v[i] * v[j];
                }
            }
        }
        for i in 0..n {
            a[i * n + i] += 1.0;
        }
        a
    }

    fn identity_residual(a: &[f32], inv: &[f32], n: usize) -> f32 {
        let mut worst = 0.0f32;
        for i in 0..n {
            for j in 0..n {
                let mut acc = 0.0f32;
                for k in 0..n {
                    acc += a[i * n + k] * inv[k * n + j];
                }
                let want = if i == j { 1.0 } else { 0.0 };
                worst = worst.max((acc - want).abs());
            }
        }
        worst
    }

    /// The device inverse is the CPU's, to the precision the product can show.
    #[test]
    fn the_device_inverse_matches_the_cpu_one() {
        let mut gpu = match GpuLinAlg::new() {
            Ok(g) => g,
            Err(e) if e.is_unavailable() => {
                eprintln!("skipping: {e}");
                return;
            }
            Err(e) => panic!("opening the device failed: {e}"),
        };
        for n in [6usize, 12] {
            let a = gram(n, 0x1234_5678 ^ n as u32);
            let mut device = vec![0.0f32; n * n];
            assert!(gpu.invert(&a, n, &mut device).expect("invert"));

            // The CPU twin: `sym_inverse` on the same matrix.
            let cpu = hicorr_core::linalg::sym_inverse(&a, n).expect("a CPU inverse");

            let residual_device = identity_residual(&a, &device, n);
            let residual_cpu = identity_residual(&a, &cpu, n);
            assert!(
                residual_device < 1e-3,
                "{n}x{n}: the device inverse leaves A*A^-1 off the identity by \
                 {residual_device:e} (the CPU's is {residual_cpu:e})"
            );
            assert!(
                residual_device < residual_cpu * 50.0 + 1e-4,
                "{n}x{n}: the device is much worse than the CPU: \
                 {residual_device:e} vs {residual_cpu:e}"
            );
        }
    }

    /// A singular matrix is reported, and its output block is zeros.
    ///
    /// This is the case a real subset produces whenever it contains a straight
    /// edge: one direction of the shape function is unconstrained, the Gram
    /// matrix has a zero eigenvalue, and a solver that divided by it would
    /// produce a step of infinity with a healthy-looking ZNCC behind it.
    #[test]
    fn a_singular_matrix_is_reported_rather_than_divided_by() {
        let mut gpu = match GpuLinAlg::new() {
            Ok(g) => g,
            Err(e) if e.is_unavailable() => {
                eprintln!("skipping: {e}");
                return;
            }
            Err(e) => panic!("opening the device failed: {e}"),
        };
        let n = 6usize;
        // Two identical rows: exactly singular.
        let mut a = gram(n, 7);
        for j in 0..n {
            a[n + j] = a[j];
        }
        let mut out = vec![1.0f32; n * n];
        let ok = gpu.invert(&a, n, &mut out).expect("invert");
        assert!(!ok, "a singular matrix must be reported");
        assert!(
            out.iter().all(|v| *v == 0.0),
            "a singular matrix must leave zeros, not a partial inverse"
        );
    }

    /// A batch is inverted independently, not as one matrix.
    #[test]
    fn a_batch_is_inverted_per_matrix() {
        let mut gpu = match GpuLinAlg::new() {
            Ok(g) => g,
            Err(e) if e.is_unavailable() => {
                eprintln!("skipping: {e}");
                return;
            }
            Err(e) => panic!("opening the device failed: {e}"),
        };
        let n = 6usize;
        let mut batch = Vec::new();
        for k in 0..5u32 {
            batch.extend(gram(n, 0x51ed_2701 + k));
        }
        let mut out = vec![0.0f32; batch.len()];
        assert!(gpu.invert(&batch, n, &mut out).expect("invert"));
        for k in 0..5 {
            let a = &batch[k * n * n..(k + 1) * n * n];
            let inv = &out[k * n * n..(k + 1) * n * n];
            assert!(
                identity_residual(a, inv, n) < 1e-3,
                "matrix {k} of the batch is wrong"
            );
        }
        assert_eq!(gpu.last_batch(), (5, n));
    }
}
