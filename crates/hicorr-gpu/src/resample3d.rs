//! Batched tricubic B-spline resampling of a volume, for volumetric DIC.
//!
//! # What it replaces
//!
//! A DVC iteration resamples one 21x21x21 subset per POI per iteration, which is
//! 9261 samples of sixty-four coefficients each. On the CPU that is the same
//! 94.7 % of the iteration that the 2D resampler is, with four times the
//! arithmetic per sample -- so it is the single largest item in a volumetric run
//! and the most obvious thing to batch.
//!
//! # The contract
//!
//! [`resample_cpu`] is the twin, and the test compares the two sample by sample
//! against `TricubicBspline`, which is what the CPU pipeline actually uses. A
//! device path that differed here would make every volumetric answer depend on
//! which machine produced it.
//!
//! # What is *not* here
//!
//! The prefilter. The coefficient volume is computed on the host by
//! [`hicorr_core::interp::TricubicBspline::prepare`] and uploaded; that pass is
//! once per frame rather than once per iteration, and it is a separable filter
//! over three axes, which is a different kernel with a different bottleneck.
//! Doing it on the device would be a separate change with its own measurement,
//! and pretending otherwise would mean shipping a prefilter nobody had compared.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, PushKernelArg};

use crate::device::{GpuDevice, Kernels};
use crate::error::{GpuError, Result};
use crate::kernels;

/// One POI's lattice: the origin and three basis vectors, twelve floats.
///
/// The same packing the 2D resampler uses. Written as a type rather than a bare
/// slice so that a caller cannot pass a `[f32; 6]` by mistake and get a lattice
/// with a missing dimension -- which would not be an error, it would be a
/// volume's worth of samples read from the wrong place.
pub type Lattice3D = [f32; 12];

/// Resample volumes on the device.
pub struct GpuResampler3D {
    device: Arc<GpuDevice>,
    kernels: Arc<Kernels>,
    coef: CudaSlice<f32>,
    dims: (usize, usize, usize),
    grid: CudaSlice<f32>,
    out: CudaSlice<f32>,
    status: CudaSlice<i32>,
    last: (usize, usize),
}

impl GpuResampler3D {
    /// Open the device and compile the kernel.
    pub fn new() -> Result<Self> {
        let device = GpuDevice::get()?;
        let kernels = device.module("resample3d", kernels::RESAMPLE3D)?;
        let stream = device.stream();
        Ok(GpuResampler3D {
            device: Arc::clone(&device),
            kernels,
            coef: stream
                .alloc_zeros::<f32>(1)
                .map_err(|e| GpuError::driver("alloc coef3d", e))?,
            dims: (0, 0, 0),
            grid: stream
                .alloc_zeros::<f32>(12)
                .map_err(|e| GpuError::driver("alloc grid3d", e))?,
            out: stream
                .alloc_zeros::<f32>(1)
                .map_err(|e| GpuError::driver("alloc out3d", e))?,
            status: stream
                .alloc_zeros::<i32>(1)
                .map_err(|e| GpuError::driver("alloc status3d", e))?,
            last: (0, 0),
        })
    }

    /// What the device says about itself.
    pub fn device_info(&self) -> &crate::device::DeviceInfo {
        self.device.info()
    }

    /// The volume this resampler is working on, as `(width, height, depth)`.
    pub fn dims(&self) -> (usize, usize, usize) {
        self.dims
    }

    /// Upload the control volume.
    ///
    /// The coefficients, not the image: see the module docs for why the prefilter
    /// stays on the host.
    pub fn set_coefficients(
        &mut self,
        coef: &[f32],
        width: usize,
        height: usize,
        depth: usize,
    ) -> Result<()> {
        if width == 0 || height == 0 || depth == 0 {
            return Err(GpuError::Invalid("a volume with no voxels".into()));
        }
        let n = width * height * depth;
        if coef.len() < n {
            return Err(GpuError::Invalid(format!(
                "a {width}x{height}x{depth} volume needs {n} coefficients, got {}",
                coef.len()
            )));
        }
        let stream = self.device.stream();
        if self.coef.len() < n {
            self.coef = stream
                .alloc_zeros::<f32>(n)
                .map_err(|e| GpuError::driver("grow coef3d", e))?;
        }
        let mut dst = self.coef.slice_mut(0..n);
        stream
            .memcpy_htod(&coef[..n], &mut dst)
            .map_err(|e| GpuError::driver("upload coef3d", e))?;
        self.dims = (width, height, depth);
        Ok(())
    }

    /// Resample one lattice per POI, `nx * ny * nz` samples each.
    ///
    /// Returns `Ok(false)` when any sample fell outside the volume, which
    /// invalidates its whole subset -- the same per-subset contract the CPU
    /// resampler has, because one bad sample makes the subset's statistics
    /// meaningless rather than merely noisy.
    pub fn resample(
        &mut self,
        lattices: &[Lattice3D],
        nx: usize,
        ny: usize,
        nz: usize,
        out: &mut [f32],
    ) -> Result<bool> {
        let n = lattices.len();
        self.last = (0, 0);
        if n == 0 {
            return Ok(true);
        }
        if nx == 0 || ny == 0 || nz == 0 {
            return Err(GpuError::Invalid("a lattice with no samples".into()));
        }
        if self.dims == (0, 0, 0) {
            return Err(GpuError::Invalid(
                "set_coefficients must be called before resampling".into(),
            ));
        }
        let per = nx * ny * nz;
        if out.len() < n * per {
            return Err(GpuError::Invalid(format!(
                "output holds {} values but {n} lattices x {per} samples need {}",
                out.len(),
                n * per
            )));
        }

        let stream = self.device.stream();
        if self.grid.len() < 12 * n {
            self.grid = stream
                .alloc_zeros::<f32>(12 * n)
                .map_err(|e| GpuError::driver("grow grid3d", e))?;
        }
        if self.out.len() < n * per {
            self.out = stream
                .alloc_zeros::<f32>(n * per)
                .map_err(|e| GpuError::driver("grow out3d", e))?;
        }
        if self.status.len() < n {
            self.status = stream
                .alloc_zeros::<i32>(n)
                .map_err(|e| GpuError::driver("grow status3d", e))?;
        }
        // The status flags are per launch: a POI that failed last time must not
        // make this launch look failed.
        let zeros = vec![0i32; n];
        {
            let mut dst = self.status.slice_mut(0..n);
            stream
                .memcpy_htod(&zeros, &mut dst)
                .map_err(|e| GpuError::driver("clear status3d", e))?;
        }
        let mut packed = Vec::with_capacity(12 * n);
        for l in lattices {
            packed.extend_from_slice(l);
        }
        {
            let mut dst = self.grid.slice_mut(0..12 * n);
            stream
                .memcpy_htod(&packed, &mut dst)
                .map_err(|e| GpuError::driver("upload grid3d", e))?;
        }

        let (w, h, d) = (self.dims.0 as i32, self.dims.1 as i32, self.dims.2 as i32);
        let (nx_i, ny_i, nz_i) = (nx as i32, ny as i32, nz as i32);
        let n_i = n as i32;
        let total = (n * per) as u32;
        let block = 256u32;
        let config = cudarc::driver::LaunchConfig {
            grid_dim: (total.div_ceil(block), 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let f = self.kernels.function("resample3d_batch")?;
        unsafe {
            stream
                .launch_builder(f)
                .arg(&self.coef)
                .arg(&w)
                .arg(&h)
                .arg(&d)
                .arg(&self.grid)
                .arg(&mut self.out)
                .arg(&mut self.status)
                .arg(&nx_i)
                .arg(&ny_i)
                .arg(&nz_i)
                .arg(&n_i)
                .launch(config)
                .map_err(|e| GpuError::driver("launch resample3d_batch", e))?;
        }

        let got = stream
            .clone_dtoh(&self.out)
            .map_err(|e| GpuError::driver("download subsets3d", e))?;
        out[..n * per].copy_from_slice(&got[..n * per]);
        let flags = stream
            .clone_dtoh(&self.status)
            .map_err(|e| GpuError::driver("download status3d", e))?;
        self.last = (n, per);
        Ok(flags[..n].iter().all(|&f| f == 0))
    }

    /// Block until the device has finished.
    pub fn synchronize(&self) -> Result<()> {
        self.device
            .stream()
            .synchronize()
            .map_err(|e| GpuError::driver("synchronize", e))
    }
}

/// The CPU twin of [`GpuResampler3D::resample`].
///
/// Written against the same coefficient volume and the same lattice packing, so
/// that the test compares the kernels rather than two different formulations.
/// `-1` marks a sample that fell outside the volume, matching the device's
/// sentinel.
pub fn resample_cpu(
    coef: &[f32],
    dims: (usize, usize, usize),
    lattices: &[Lattice3D],
    nx: usize,
    ny: usize,
    nz: usize,
    out: &mut [f32],
) {
    let (w, h, d) = dims;
    let per = nx * ny * nz;
    for (poi, g) in lattices.iter().enumerate() {
        for m in 0..nz {
            for l in 0..ny {
                for k in 0..nx {
                    let x = g[0] + k as f32 * g[3] + l as f32 * g[6] + m as f32 * g[9];
                    let y = g[1] + k as f32 * g[4] + l as f32 * g[7] + m as f32 * g[10];
                    let z = g[2] + k as f32 * g[5] + l as f32 * g[8] + m as f32 * g[11];
                    let s = (m * ny + l) * nx + k;
                    out[poi * per + s] = sample(coef, w, h, d, x, y, z);
                }
            }
        }
    }
}

/// One tricubic sample, matching `TricubicBspline::sample`.
fn sample(coef: &[f32], w: usize, h: usize, d: usize, x: f32, y: f32, z: f32) -> f32 {
    let (xf, yf, zf) = (x.floor(), y.floor(), z.floor());
    let (xi, yi, zi) = (xf as i64, yf as i64, zf as i64);
    if xi - 1 < 0
        || yi - 1 < 0
        || zi - 1 < 0
        || xi + 2 >= w as i64
        || yi + 2 >= h as i64
        || zi + 2 >= d as i64
    {
        return -1.0;
    }
    let wx = hicorr_core::interp::cubic_bspline_basis(x - xf);
    let wy = hicorr_core::interp::cubic_bspline_basis(y - yf);
    let wz = hicorr_core::interp::cubic_bspline_basis(z - zf);
    let mut acc = 0.0f32;
    for c in 0..4 {
        let mut sy = 0.0f32;
        for b in 0..4 {
            let mut sx = 0.0f32;
            for a in 0..4 {
                let idx = (zi - 1 + c as i64) as usize * w * h
                    + (yi - 1 + b as i64) as usize * w
                    + (xi - 1 + a as i64) as usize;
                sx += wx[a] * coef[idx];
            }
            sy += wy[b] * sx;
        }
        acc += wz[c] * sy;
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;

    fn volume(w: usize, h: usize, d: usize) -> Vec<f32> {
        let mut s = 0x2468_ace1u32;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s as f32 / u32::MAX as f32
        };
        (0..w * h * d).map(|_| 40.0 + 160.0 * next()).collect()
    }

    /// The device matches the CPU sample for sample, against the interpolant the
    /// pipeline actually uses.
    #[test]
    fn the_device_matches_the_cpu_volume_interpolant() {
        use hicorr_core::image::Image3D;
        use hicorr_core::interp::{Interpolation3D, TricubicBspline};

        let mut gpu = match GpuResampler3D::new() {
            Ok(g) => g,
            Err(e) if e.is_unavailable() => {
                eprintln!("skipping: {e}");
                return;
            }
            Err(e) => panic!("opening the device failed: {e}"),
        };
        let (w, h, d) = (24usize, 20usize, 16usize);
        let raw = volume(w, h, d);
        let image = Arc::new(Image3D::from_vec(w, h, d, raw.clone()).expect("a volume"));
        let mut spline = TricubicBspline::new(image);
        spline.prepare();
        assert!(spline.is_ready(), "the prefilter did not run");

        gpu.set_coefficients(spline.coefficients(), w, h, d)
            .expect("upload");

        // Two lattices, one axis-aligned and one sheared, so the basis vectors
        // are actually used rather than degenerating to a stride.
        let lattices: [Lattice3D; 2] = [
            [4.0, 3.0, 2.0, 0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5],
            [6.0, 5.0, 3.0, 0.4, 0.05, 0.0, -0.05, 0.4, 0.0, 0.0, 0.02, 0.4],
        ];
        let (nx, ny, nz) = (4usize, 3usize, 3usize);
        let per = nx * ny * nz;
        let mut cpu = vec![0.0f32; lattices.len() * per];
        resample_cpu(
            spline.coefficients(),
            (w, h, d),
            &lattices,
            nx,
            ny,
            nz,
            &mut cpu,
        );
        let mut device = vec![0.0f32; cpu.len()];
        let ok = gpu
            .resample(&lattices, nx, ny, nz, &mut device)
            .expect("resample");
        assert!(ok, "the lattices should be inside the volume");

        let mut worst = 0.0f32;
        for (a, b) in cpu.iter().zip(&device) {
            worst = worst.max((a - b).abs());
        }
        assert!(
            worst < 1e-4,
            "the device and the CPU differ by {worst} grey levels"
        );

        // And both agree with the interpolant the pipeline calls directly.
        let mut worst_spline = 0.0f32;
        for (poi, g) in lattices.iter().enumerate() {
            for m in 0..nz {
                for l in 0..ny {
                    for k in 0..nx {
                        let x = g[0] + k as f32 * g[3] + l as f32 * g[6] + m as f32 * g[9];
                        let y = g[1] + k as f32 * g[4] + l as f32 * g[7] + m as f32 * g[10];
                        let z = g[2] + k as f32 * g[5] + l as f32 * g[8] + m as f32 * g[11];
                        let want = spline.sample(x, y, z);
                        let got = device[poi * per + (m * ny + l) * nx + k];
                        worst_spline = worst_spline.max((want - got).abs());
                    }
                }
            }
        }
        assert!(
            worst_spline < 1e-4,
            "the device disagrees with TricubicBspline by {worst_spline}"
        );
    }

    /// A lattice that leaves the volume is reported, not silently clamped.
    #[test]
    fn a_lattice_outside_the_volume_is_reported() {
        let mut gpu = match GpuResampler3D::new() {
            Ok(g) => g,
            Err(e) if e.is_unavailable() => {
                eprintln!("skipping: {e}");
                return;
            }
            Err(e) => panic!("opening the device failed: {e}"),
        };
        let (w, h, d) = (16usize, 16usize, 16usize);
        let coef = volume(w, h, d);
        gpu.set_coefficients(&coef, w, h, d).expect("upload");
        let mut out = [0.0f32; 8];
        // A lattice starting one voxel from the edge: its first tap is outside.
        let ok = gpu
            .resample(&[[0.5, 8.0, 8.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]], 2, 2, 2, &mut out)
            .expect("resample");
        assert!(!ok, "a sample outside the volume must be reported");
        assert_eq!(out[0], -1.0, "the sentinel is -1, not a clamped value");
    }
}
