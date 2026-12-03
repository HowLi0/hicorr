//! Multi-dimensional real-input FFTs, built from 1-D plans.
//!
//! `realfft`'s planner only exposes 1-D plans, so the 2-D and 3-D transforms
//! used by FFT-CC are assembled here from a real-to-complex pass along the
//! contiguous axis plus complex passes along the remaining axes.
//!
//! # Why not just do a full complex transform?
//!
//! A complex transform of a real array costs roughly twice the floating-point
//! work of the real-input equivalent.  FFT-CC is the *initial guess* stage of
//! the pipeline, so it is not the dominant cost -- but it runs once per POI over
//! potentially millions of POIs, and paying 2x there for no reason is exactly
//! the kind of waste this port exists to remove.  The real-input path keeps the
//! arithmetic at the FFTW `r2c`/`c2r` level.
//!
//! # Layouts
//!
//! Both transforms store the half-spectrum along the *first* index, which is
//! the axis the real-to-complex pass ran on:
//!
//! * [`RealFft2D`]: `[kx][ky]`, `kx` in `0..nx/2+1`, `ky` in `0..ny`.
//! * [`RealFft3D`]: `[kx][kz][ky]`, `kx` in `0..nx/2+1`, `kz` in `0..nz`,
//!   `ky` in `0..ny`.
//!
//! The exact ordering is irrelevant to FFT-CC -- it multiplies two spectra
//! elementwise -- as long as the forward and inverse passes agree, which they do
//! because they share the same code path.

use hicorr_core::error::{CorrError, Result};
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use rustfft::num_complex::Complex32;
use rustfft::{Fft, FftPlanner};
use std::sync::Arc;

/// A 2-D real-input FFT of a fixed `nx * ny` geometry.
///
/// Every buffer and plan is allocated once, so repeated `forward`/`inverse`
/// calls in the correlation loop never touch the allocator.
pub struct RealFft2D {
    nx: usize,
    ny: usize,
    /// `nx / 2 + 1`
    half_x: usize,
    r2c_x: Arc<dyn RealToComplex<f32>>,
    c2r_x: Arc<dyn ComplexToReal<f32>>,
    fft_y: Arc<dyn Fft<f32>>,
    ifft_y: Arc<dyn Fft<f32>>,
    /// Row-wise half-spectra, layout `[y][kx]`.
    rows: Vec<Complex32>,
    /// Transposed half-spectra, layout `[kx][y]`.
    cols: Vec<Complex32>,
    scratch_c: Vec<Complex32>,
}

impl RealFft2D {
    /// Build the transform pair for an `nx` by `ny` real array.
    ///
    /// `nx` must be even so that the half-spectrum has the usual `nx/2 + 1`
    /// layout; FFT-CC subsets always satisfy this (`nx = 2 * radius`).
    pub fn new(nx: usize, ny: usize) -> Result<Self> {
        if nx == 0 || ny == 0 || nx % 2 != 0 {
            return Err(CorrError::Other(format!(
                "RealFft2D needs a non-zero even width, got {nx}x{ny}"
            )));
        }
        let mut real = RealFftPlanner::<f32>::new();
        let r2c_x = real.plan_fft_forward(nx);
        let c2r_x = real.plan_fft_inverse(nx);

        let mut complex = FftPlanner::<f32>::new();
        let fft_y = complex.plan_fft_forward(ny);
        let ifft_y = complex.plan_fft_inverse(ny);

        let half_x = nx / 2 + 1;
        let n = half_x * ny;
        let scratch_len = fft_y
            .get_inplace_scratch_len()
            .max(ifft_y.get_inplace_scratch_len());

        Ok(RealFft2D {
            nx,
            ny,
            half_x,
            r2c_x,
            c2r_x,
            fft_y,
            ifft_y,
            rows: vec![Complex32::new(0.0, 0.0); n],
            cols: vec![Complex32::new(0.0, 0.0); n],
            scratch_c: vec![Complex32::new(0.0, 0.0); scratch_len],
        })
    }

    /// Length of the spectrum produced by [`RealFft2D::forward`].
    #[inline]
    pub fn spectrum_len(&self) -> usize {
        self.half_x * self.ny
    }

    /// Transform `input` (length `nx * ny`, row-major, **clobbered**) into
    /// `output` (length [`RealFft2D::spectrum_len`], layout `[kx][ky]`).
    pub fn forward(&mut self, input: &mut [f32], output: &mut [Complex32]) -> Result<()> {
        debug_assert_eq!(input.len(), self.nx * self.ny);
        debug_assert_eq!(output.len(), self.spectrum_len());

        // 1. real-to-complex along x, one row at a time (contiguous on both sides)
        let mut row_scratch = vec![Complex32::new(0.0, 0.0); self.r2c_x.get_scratch_len()];
        for y in 0..self.ny {
            let src = &mut input[y * self.nx..(y + 1) * self.nx];
            let dst = &mut self.rows[y * self.half_x..(y + 1) * self.half_x];
            self.r2c_x
                .process_with_scratch(src, dst, &mut row_scratch)
                .map_err(|e| CorrError::Other(format!("r2c failed: {e}")))?;
        }

        // 2. transpose [y][kx] -> [kx][y] so the y-transforms read contiguous data
        for y in 0..self.ny {
            let base = y * self.half_x;
            for kx in 0..self.half_x {
                self.cols[kx * self.ny + y] = self.rows[base + kx];
            }
        }

        // 3. complex along y, one column at a time, in place
        for kx in 0..self.half_x {
            let seg = &mut self.cols[kx * self.ny..(kx + 1) * self.ny];
            self.fft_y.process_with_scratch(seg, &mut self.scratch_c);
        }

        output.copy_from_slice(&self.cols);
        Ok(())
    }

    /// Inverse of [`RealFft2D::forward`].  `output` has length `nx * ny` and is
    /// **unnormalised** -- divide by `nx * ny` to recover the original samples.
    pub fn inverse(&mut self, input: &[Complex32], output: &mut [f32]) -> Result<()> {
        debug_assert_eq!(input.len(), self.spectrum_len());
        debug_assert_eq!(output.len(), self.nx * self.ny);

        self.cols.copy_from_slice(input);

        // 1. complex inverse along y, in place
        for kx in 0..self.half_x {
            let seg = &mut self.cols[kx * self.ny..(kx + 1) * self.ny];
            self.ifft_y.process_with_scratch(seg, &mut self.scratch_c);
        }

        // 2. transpose [kx][y] -> [y][kx]
        for y in 0..self.ny {
            let base = y * self.half_x;
            for kx in 0..self.half_x {
                self.rows[base + kx] = self.cols[kx * self.ny + y];
            }
        }

        // 3. complex-to-real along x, one row at a time
        //
        // The DC (kx = 0) and Nyquist (kx = nx/2) bins of a real-input spectrum
        // are exactly real.  The complex inverse along y leaves a rounding-level
        // imaginary residue there, which `realfft` reports as an input warning
        // (and would otherwise fold noise into the result), so pin them to zero.
        let mut row_scratch = vec![Complex32::new(0.0, 0.0); self.c2r_x.get_scratch_len()];
        for y in 0..self.ny {
            let src = &mut self.rows[y * self.half_x..(y + 1) * self.half_x];
            src[0].im = 0.0;
            src[self.half_x - 1].im = 0.0;
            let dst = &mut output[y * self.nx..(y + 1) * self.nx];
            self.c2r_x
                .process_with_scratch(src, dst, &mut row_scratch)
                .map_err(|e| CorrError::Other(format!("c2r failed: {e}")))?;
        }
        Ok(())
    }
}

/// A 3-D real-input FFT of a fixed `nx * ny * nz` geometry.
///
/// Same structure as [`RealFft2D`], with the y and z complex passes carried out
/// on transposed copies so that every transform reads contiguous memory.
pub struct RealFft3D {
    nx: usize,
    ny: usize,
    nz: usize,
    half_x: usize,
    r2c_x: Arc<dyn RealToComplex<f32>>,
    c2r_x: Arc<dyn ComplexToReal<f32>>,
    fft_y: Arc<dyn Fft<f32>>,
    ifft_y: Arc<dyn Fft<f32>>,
    fft_z: Arc<dyn Fft<f32>>,
    ifft_z: Arc<dyn Fft<f32>>,
    /// `[y][z][kx]`
    a: Vec<Complex32>,
    /// `[kx][y][z]`
    b: Vec<Complex32>,
    /// `[kx][z][y]`
    c: Vec<Complex32>,
    scratch_c: Vec<Complex32>,
}

impl RealFft3D {
    /// Build the transform pair for an `nx` by `ny` by `nz` real volume.
    pub fn new(nx: usize, ny: usize, nz: usize) -> Result<Self> {
        if nx == 0 || ny == 0 || nz == 0 || nx % 2 != 0 {
            return Err(CorrError::Other(format!(
                "RealFft3D needs a non-zero even width, got {nx}x{ny}x{nz}"
            )));
        }
        let mut real = RealFftPlanner::<f32>::new();
        let r2c_x = real.plan_fft_forward(nx);
        let c2r_x = real.plan_fft_inverse(nx);

        let mut complex = FftPlanner::<f32>::new();
        let fft_y = complex.plan_fft_forward(ny);
        let ifft_y = complex.plan_fft_inverse(ny);
        let fft_z = complex.plan_fft_forward(nz);
        let ifft_z = complex.plan_fft_inverse(nz);

        let half_x = nx / 2 + 1;
        let n = half_x * ny * nz;
        let scratch_len = fft_y
            .get_inplace_scratch_len()
            .max(ifft_y.get_inplace_scratch_len())
            .max(fft_z.get_inplace_scratch_len())
            .max(ifft_z.get_inplace_scratch_len());

        Ok(RealFft3D {
            nx,
            ny,
            nz,
            half_x,
            r2c_x,
            c2r_x,
            fft_y,
            ifft_y,
            fft_z,
            ifft_z,
            a: vec![Complex32::new(0.0, 0.0); n],
            b: vec![Complex32::new(0.0, 0.0); n],
            c: vec![Complex32::new(0.0, 0.0); n],
            scratch_c: vec![Complex32::new(0.0, 0.0); scratch_len],
        })
    }

    /// Length of the spectrum produced by [`RealFft3D::forward`].
    #[inline]
    pub fn spectrum_len(&self) -> usize {
        self.half_x * self.ny * self.nz
    }

    /// Transform `input` (length `nx * ny * nz`, layout `[z][y][x]`,
    /// **clobbered**) into `output` (layout `[kx][kz][ky]`).
    pub fn forward(&mut self, input: &mut [f32], output: &mut [Complex32]) -> Result<()> {
        debug_assert_eq!(input.len(), self.nx * self.ny * self.nz);
        debug_assert_eq!(output.len(), self.spectrum_len());

        let (ny, nz, hw, nx) = (self.ny, self.nz, self.half_x, self.nx);

        // 1. real-to-complex along x for every (y, z) line -> a[y][z][kx]
        let mut row_scratch = vec![Complex32::new(0.0, 0.0); self.r2c_x.get_scratch_len()];
        for yz in 0..ny * nz {
            let src = &mut input[yz * nx..(yz + 1) * nx];
            let dst = &mut self.a[yz * hw..(yz + 1) * hw];
            self.r2c_x
                .process_with_scratch(src, dst, &mut row_scratch)
                .map_err(|e| CorrError::Other(format!("r2c failed: {e}")))?;
        }

        // 2. transpose [y][z][kx] -> b[kx][y][z]
        for y in 0..ny {
            for z in 0..nz {
                let src = (y * nz + z) * hw;
                for kx in 0..hw {
                    self.b[kx * ny * nz + y * nz + z] = self.a[src + kx];
                }
            }
        }

        // 3. complex along z: b[kx][y][*] is contiguous
        for kx in 0..hw {
            let base = kx * ny * nz;
            for y in 0..ny {
                let seg = &mut self.b[base + y * nz..base + (y + 1) * nz];
                self.fft_z.process_with_scratch(seg, &mut self.scratch_c);
            }
        }

        // 4. transpose [kx][y][z] -> c[kx][z][y]
        for kx in 0..hw {
            let base = kx * ny * nz;
            for y in 0..ny {
                for z in 0..nz {
                    self.c[base + z * ny + y] = self.b[base + y * nz + z];
                }
            }
        }

        // 5. complex along y: c[kx][z][*] is contiguous
        for kx in 0..hw {
            let base = kx * nz * ny;
            for z in 0..nz {
                let seg = &mut self.c[base + z * ny..base + (z + 1) * ny];
                self.fft_y.process_with_scratch(seg, &mut self.scratch_c);
            }
        }

        output.copy_from_slice(&self.c);
        Ok(())
    }

    /// Inverse of [`RealFft3D::forward`].  Unnormalised: divide by
    /// `nx * ny * nz`.
    pub fn inverse(&mut self, input: &[Complex32], output: &mut [f32]) -> Result<()> {
        debug_assert_eq!(input.len(), self.spectrum_len());
        debug_assert_eq!(output.len(), self.nx * self.ny * self.nz);

        let (ny, nz, hw, nx) = (self.ny, self.nz, self.half_x, self.nx);
        self.c.copy_from_slice(input);

        // 1. complex inverse along y
        for kx in 0..hw {
            let base = kx * nz * ny;
            for z in 0..nz {
                let seg = &mut self.c[base + z * ny..base + (z + 1) * ny];
                self.ifft_y.process_with_scratch(seg, &mut self.scratch_c);
            }
        }

        // 2. transpose c[kx][z][y] -> b[kx][y][z]
        for kx in 0..hw {
            let base = kx * ny * nz;
            for y in 0..ny {
                for z in 0..nz {
                    self.b[base + y * nz + z] = self.c[base + z * ny + y];
                }
            }
        }

        // 3. complex inverse along z
        for kx in 0..hw {
            let base = kx * ny * nz;
            for y in 0..ny {
                let seg = &mut self.b[base + y * nz..base + (y + 1) * nz];
                self.ifft_z.process_with_scratch(seg, &mut self.scratch_c);
            }
        }

        // 4. transpose b[kx][y][z] -> a[y][z][kx]
        for y in 0..ny {
            for z in 0..nz {
                let dst = (y * nz + z) * hw;
                for kx in 0..hw {
                    self.a[dst + kx] = self.b[kx * ny * nz + y * nz + z];
                }
            }
        }

        // 5. complex-to-real along x
        //
        // As in the 2-D case, the DC and Nyquist bins must be exactly real.
        let mut row_scratch = vec![Complex32::new(0.0, 0.0); self.c2r_x.get_scratch_len()];
        for yz in 0..ny * nz {
            let src = &mut self.a[yz * hw..(yz + 1) * hw];
            src[0].im = 0.0;
            src[hw - 1].im = 0.0;
            let dst = &mut output[yz * nx..(yz + 1) * nx];
            self.c2r_x
                .process_with_scratch(src, dst, &mut row_scratch)
                .map_err(|e| CorrError::Other(format!("c2r failed: {e}")))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Naive O(n^2) DFT used as the ground truth for the 2-D transform.
    fn dft2_reference(input: &[f32], nx: usize, ny: usize) -> Vec<Complex32> {
        let mut out = vec![Complex32::new(0.0, 0.0); nx * ny];
        for ky in 0..ny {
            for kx in 0..nx {
                let mut acc = Complex32::new(0.0, 0.0);
                for y in 0..ny {
                    for x in 0..nx {
                        let phase = -2.0
                            * std::f32::consts::PI
                            * ((kx * x) as f32 / nx as f32 + (ky * y) as f32 / ny as f32);
                        let v = Complex32::new(phase.cos(), phase.sin());
                        acc += v * input[y * nx + x];
                    }
                }
                out[ky * nx + kx] = acc;
            }
        }
        out
    }

    fn sample(nx: usize, ny: usize) -> Vec<f32> {
        (0..nx * ny)
            .map(|i| {
                let x = (i % nx) as f32;
                let y = (i / nx) as f32;
                (0.7 * x + 1.3 * y).sin() + 0.3 * (2.1 * x - 0.4 * y).cos()
            })
            .collect()
    }

    #[test]
    fn forward_matches_a_naive_dft() {
        let (nx, ny) = (8usize, 4usize);
        let data = sample(nx, ny);
        let reference = dft2_reference(&data, nx, ny);

        let mut fft = RealFft2D::new(nx, ny).unwrap();
        let mut input = data.clone();
        let mut spec = vec![Complex32::new(0.0, 0.0); fft.spectrum_len()];
        fft.forward(&mut input, &mut spec).unwrap();

        // Our layout is [kx][ky]; the reference is [ky][kx].
        for kx in 0..nx / 2 + 1 {
            for ky in 0..ny {
                let got = spec[kx * ny + ky];
                let want = reference[ky * nx + kx];
                assert!(
                    (got.re - want.re).abs() < 1e-3 && (got.im - want.im).abs() < 1e-3,
                    "kx={kx} ky={ky}: got {got:?}, want {want:?}"
                );
            }
        }
    }

    #[test]
    fn roundtrip_restores_the_input_2d() {
        let (nx, ny) = (16usize, 12usize);
        let data = sample(nx, ny);

        let mut fft = RealFft2D::new(nx, ny).unwrap();
        let mut input = data.clone();
        let mut spec = vec![Complex32::new(0.0, 0.0); fft.spectrum_len()];
        fft.forward(&mut input, &mut spec).unwrap();

        let mut back = vec![0.0f32; nx * ny];
        fft.inverse(&spec, &mut back).unwrap();
        let scale = 1.0 / (nx * ny) as f32;
        for (i, (&a, &b)) in data.iter().zip(back.iter()).enumerate() {
            assert!(
                (a - b * scale).abs() < 1e-3,
                "index {i}: {} != {}",
                a,
                b * scale
            );
        }
    }

    #[test]
    fn roundtrip_restores_the_input_3d() {
        let (nx, ny, nz) = (8usize, 6usize, 4usize);
        let data: Vec<f32> = (0..nx * ny * nz)
            .map(|i| {
                let x = (i % nx) as f32;
                let y = ((i / nx) % ny) as f32;
                let z = (i / (nx * ny)) as f32;
                (0.5 * x + 1.1 * y - 0.9 * z).sin() + 0.2 * (1.7 * z).cos()
            })
            .collect();

        let mut fft = RealFft3D::new(nx, ny, nz).unwrap();
        let mut input = data.clone();
        let mut spec = vec![Complex32::new(0.0, 0.0); fft.spectrum_len()];
        fft.forward(&mut input, &mut spec).unwrap();

        let mut back = vec![0.0f32; nx * ny * nz];
        fft.inverse(&spec, &mut back).unwrap();
        let scale = 1.0 / (nx * ny * nz) as f32;
        for (i, (&a, &b)) in data.iter().zip(back.iter()).enumerate() {
            assert!(
                (a - b * scale).abs() < 1e-3,
                "index {i}: {} != {}",
                a,
                b * scale
            );
        }
    }

    #[test]
    fn odd_width_is_rejected() {
        assert!(RealFft2D::new(7, 8).is_err());
        assert!(RealFft3D::new(9, 4, 4).is_err());
    }
}
